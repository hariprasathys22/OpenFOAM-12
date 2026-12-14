/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2026 OpenFOAM Foundation
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "gpuLduSystem.H"
#include "gpuReadback.H"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#define GPU_CHECK(call)                                                        \
    do                                                                         \
    {                                                                          \
        const cudaError_t err_ = (call);                                       \
        if (err_ != cudaSuccess)                                               \
        {                                                                      \
            throw std::runtime_error                                           \
            (                                                                  \
                std::string(#call) + " failed: " + cudaGetErrorString(err_)    \
              + " (" __FILE__ ":" + std::to_string(__LINE__) + ")"             \
            );                                                                 \
        }                                                                      \
    } while (false)

#define GPU_CHECK_LAUNCH() GPU_CHECK(cudaGetLastError())

#define GRID_STRIDE(i, n)                                                      \
    for                                                                        \
    (                                                                          \
        int i = blockIdx.x*blockDim.x + threadIdx.x;                           \
        i < (n);                                                               \
        i += blockDim.x*gridDim.x                                              \
    )


namespace gpuLinearSolvers
{
namespace
{

// * * * * * * * * * * * * * * * Local definitions * * * * * * * * * * * * * //

constexpr int blockSize = 256;

constexpr double small = 1e-20;


//- Solver scalars kept on the device so that the Krylov iterations only need
//  one host synchronisation per iteration (to check convergence)
struct Scalars
{
    // Outer (double precision) quantities
    double sumX;
    double normFactor;

    // Inner L1 residual norm
    double l1;

    // PCG
    double rz;
    double rzNew;
    double pq;

    // PBiCGStab
    double rho;
    double rhoNew;
    double rv;
    double ts;
    double tt;
    double alpha;
    double omega;
    double beta;

    int breakdown;
};


template<class T>
class DeviceArray
{
    T* ptr_;
    std::size_t size_;

public:

    DeviceArray()
    :
        ptr_(nullptr),
        size_(0)
    {}

    DeviceArray(const DeviceArray&) = delete;

    ~DeviceArray()
    {
        clear();
    }

    void operator=(const DeviceArray&) = delete;

    void clear()
    {
        // Errors ignored: may be called after the CUDA context is destroyed
        if (ptr_) cudaFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }

    void resize(const std::size_t n)
    {
        if (n == size_) return;
        clear();
        if (n)
        {
            GPU_CHECK(cudaMalloc(&ptr_, n*sizeof(T)));
            size_ = n;
        }
    }

    void upload(const T* host, const std::size_t n)
    {
        copyFrom(host, n, false);
    }

    //- Copy n values from host or device memory
    void copyFrom(const T* src, const std::size_t n, const bool onDevice)
    {
        resize(n);
        if (n)
        {
            GPU_CHECK
            (
                cudaMemcpy
                (
                    ptr_, src, n*sizeof(T),
                    onDevice
                  ? cudaMemcpyDeviceToDevice
                  : cudaMemcpyHostToDevice
                )
            );
        }
    }

    //- Copy n values to host or device memory
    void copyTo(T* dst, const std::size_t n, const bool onDevice) const
    {
        if (n)
        {
            GPU_CHECK
            (
                cudaMemcpy
                (
                    dst, ptr_, n*sizeof(T),
                    onDevice
                  ? cudaMemcpyDeviceToDevice
                  : cudaMemcpyDeviceToHost
                )
            );
        }
    }

    void download(T* host, const std::size_t n) const
    {
        if (n)
        {
            GPU_CHECK
            (
                readback(host, ptr_, n*sizeof(T))
            );
        }
    }

    void zero()
    {
        if (size_) GPU_CHECK(cudaMemset(ptr_, 0, size_*sizeof(T)));
    }

    T* get() const
    {
        return ptr_;
    }

    std::size_t size() const
    {
        return size_;
    }
};


// * * * * * * * * * * * * * * * * Reductions  * * * * * * * * * * * * * * * //

template<class T>
__device__ inline T warpSum(T v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}


//- Sum v over the block and atomically add the result to *out.
//  Must be called by all threads of the block.
__device__ inline void blockAtomicAdd(double v, double* out)
{
    __shared__ double partial[32];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    v = warpSum(v);

    // Protect partial from a previous call in the same kernel
    __syncthreads();

    if (lane == 0) partial[warp] = v;

    __syncthreads();

    if (warp == 0)
    {
        const int nWarps = (blockDim.x + 31) >> 5;
        v = lane < nWarps ? partial[lane] : 0.0;
        v = warpSum(v);
        if (lane == 0) atomicAdd(out, v);
    }
}


__device__ inline bool firstThread()
{
    return blockIdx.x == 0 && threadIdx.x == 0;
}


// * * * * * * * * * * * * * * Matrix set-up kernels * * * * * * * * * * * * //

__global__ void scatterDiagKernel
(
    const int n,
    const double* __restrict__ diag,
    const int* __restrict__ diagPos,
    double* __restrict__ vals
)
{
    GRID_STRIDE(i, n)
    {
        vals[diagPos[i]] = diag[i];
    }
}


__global__ void scatterFacesKernel
(
    const int nFaces,
    const double* __restrict__ upper,
    const double* __restrict__ lower,
    const int* __restrict__ upperPos,
    const int* __restrict__ lowerPos,
    double* __restrict__ vals
)
{
    GRID_STRIDE(f, nFaces)
    {
        vals[upperPos[f]] = upper[f];
        vals[lowerPos[f]] = lower[f];
    }
}


//- Convert the matrix to single precision preserving the double precision row
//  sums: the off-diagonals are rounded and the diagonal adjusted to
//      d' = sum_j a_ij - sum_{j != i} float(a_ij)
//  so that the rounding perturbation has zero row sums. This avoids the
//  condition-number amplification of the rounding error for Laplacian-like
//  matrices (e.g. pressure) whose row sums nearly cancel.
//  As d' needs double precision it is applied as the correction
//  diagCorr = d' - float(a_ii) to the single precision matrix.
__global__ void toSingleKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const double* __restrict__ vals64,
    float* __restrict__ vals32,
    float* __restrict__ invD32,
    double* __restrict__ diagCorr
)
{
    GRID_STRIDE(i, n)
    {
        double rowSum = 0;
        double offDiagRounded = 0;
        double diag = 0;

        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            const double v = vals64[k];
            const float vf = static_cast<float>(v);
            vals32[k] = vf;
            rowSum += v;

            if (col[k] == i)
            {
                diag = v;
            }
            else
            {
                offDiagRounded += static_cast<double>(vf);
            }
        }

        const double diagAdj = rowSum - offDiagRounded;

        diagCorr[i] = diagAdj - static_cast<double>(static_cast<float>(diag));
        invD32[i] = static_cast<float>(diagAdj != 0 ? 1.0/diagAdj : 1.0);
    }
}


//- Gershgorin bound of the largest eigenvalue of D^-1 A:
//      max_i sum_j |a_ij|/|a_ii|
//  as the bit pattern of the non-negative double, which orders as an integer
__global__ void gershgorinKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const double* __restrict__ vals,
    unsigned long long* __restrict__ maxBits
)
{
    double bound = 0;

    GRID_STRIDE(i, n)
    {
        double absSum = 0;
        double absDiag = 0;
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            absSum += fabs(vals[k]);
            if (col[k] == i) absDiag = fabs(vals[k]);
        }

        // Rows with a zero diagonal are preconditioned with 1
        bound = fmax(bound, absDiag != 0 ? absSum/absDiag : absSum);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        bound = fmax(bound, __shfl_down_sync(0xffffffff, bound, offset));
    }

    if ((threadIdx.x & 31) == 0)
    {
        atomicMax
        (
            maxBits,
            static_cast<unsigned long long>(__double_as_longlong(bound))
        );
    }
}


template<class T>
__global__ void invDiagKernel
(
    const int n,
    const double* __restrict__ diag,
    T* __restrict__ invD
)
{
    GRID_STRIDE(i, n)
    {
        const double d = diag[i];
        invD[i] = static_cast<T>(d != 0 ? 1.0/d : 1.0);
    }
}


// * * * * * * * * * * * * * * * Interface kernels * * * * * * * * * * * * * //

//- send_j = x(cell_j) of the interface faces
template<class T>
__global__ void gatherGhostKernel
(
    const int nGhost,
    const int* __restrict__ cells,
    const T* __restrict__ x,
    double* __restrict__ send
)
{
    GRID_STRIDE(j, nGhost)
    {
        send[j] = static_cast<double>(x[cells[j]]);
    }
}


//- xGhost_j = recv_j: the neighbour values in the ghost entries n + j
template<class T>
__global__ void scatterGhostKernel
(
    const int nGhost,
    const double* __restrict__ recv,
    T* __restrict__ xGhost
)
{
    GRID_STRIDE(j, nGhost)
    {
        xGhost[j] = static_cast<T>(recv[j]);
    }
}


//- Copy the local CSR values into the CSR with ghost columns
__global__ void localToFullKernel
(
    const int nnz,
    const int* __restrict__ pos,
    const double* __restrict__ vals,
    double* __restrict__ valsF
)
{
    GRID_STRIDE(k, nnz)
    {
        valsF[pos[k]] = vals[k];
    }
}


//- Ghost column coefficients: -interfaceBouCoeffs
__global__ void ghostCoeffsKernel
(
    const int nGhost,
    const int* __restrict__ pos,
    const double* __restrict__ coeffs,
    double* __restrict__ valsF
)
{
    GRID_STRIDE(j, nGhost)
    {
        valsF[pos[j]] = -coeffs[j];
    }
}


// * * * * * * * * * * * * * Double precision kernels  * * * * * * * * * * * //

__global__ void sumKernel
(
    const int n,
    const double* __restrict__ x,
    double* __restrict__ sum
)
{
    double s = 0;
    GRID_STRIDE(i, n)
    {
        s += x[i];
    }
    blockAtomicAdd(s, sum);
}


//- r = b - A x, plus the OpenFOAM normalisation factor
//      sum(|A x - A xRef| + |b - A xRef|),  xRef = average(x)
//  and the L1 norm of r. nTotal: the number of cells of all processes.
__global__ void initialResidualKernel
(
    const int n,
    const double nTotal,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    const double* __restrict__ b,
    double* __restrict__ r,
    Scalars* s
)
{
    const double xRef = s->sumX/nTotal;

    double normFactor = 0;
    double l1 = 0;

    GRID_STRIDE(i, n)
    {
        double Ax = 0;
        double rowSum = 0;
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            const double a = vals[k];
            Ax += a*x[col[k]];
            rowSum += a;
        }

        const double ri = b[i] - Ax;
        r[i] = ri;

        const double AxRef = rowSum*xRef;
        normFactor += fabs(Ax - AxRef) + fabs(b[i] - AxRef);
        l1 += fabs(ri);
    }

    blockAtomicAdd(normFactor, &s->normFactor);
    blockAtomicAdd(l1, &s->l1);
}


//- r = b - A x and the L1 norm of r
__global__ void residualKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    const double* __restrict__ b,
    double* __restrict__ r,
    double* __restrict__ l1Sum
)
{
    double l1 = 0;

    GRID_STRIDE(i, n)
    {
        double Ax = 0;
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            Ax += vals[k]*x[col[k]];
        }

        const double ri = b[i] - Ax;
        r[i] = ri;
        l1 += fabs(ri);
    }

    blockAtomicAdd(l1, l1Sum);
}


template<class T>
__global__ void scaleResidualKernel
(
    const int n,
    const double* __restrict__ r,
    const double invScale,
    T* __restrict__ rr,
    T* __restrict__ rHat
)
{
    GRID_STRIDE(i, n)
    {
        const T v = static_cast<T>(r[i]*invScale);
        rr[i] = v;
        if (rHat) rHat[i] = v;
    }
}


template<class T>
__global__ void addCorrectionKernel
(
    const int n,
    const double scale,
    const T* __restrict__ e,
    double* __restrict__ x
)
{
    GRID_STRIDE(i, n)
    {
        x[i] += scale*static_cast<double>(e[i]);
    }
}


// * * * * * * * * * * * * * * Krylov vector kernels * * * * * * * * * * * * //

// TA: matrix and preconditioner coefficient type
// TV: Krylov vector type

//- y = A x, acc += w.y
//  diagCorr (optional): diagonal correction of a single precision matrix
template<class TA, class TV>
__global__ void spmvDotKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const TA* __restrict__ vals,
    const TV* __restrict__ diagCorr,
    const TV* __restrict__ x,
    TV* __restrict__ y,
    const TV* __restrict__ w,
    double* __restrict__ acc
)
{
    double dot = 0;

    GRID_STRIDE(i, n)
    {
        TV sum = diagCorr ? diagCorr[i]*x[i] : TV(0);
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            sum += static_cast<TV>(vals[k])*x[col[k]];
        }
        y[i] = sum;
        dot += static_cast<double>(w[i])*static_cast<double>(sum);
    }

    blockAtomicAdd(dot, acc);
}


//- y = A x, accWY += w.y, accYY += y.y
template<class TA, class TV>
__global__ void spmvDot2Kernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const TA* __restrict__ vals,
    const TV* __restrict__ diagCorr,
    const TV* __restrict__ x,
    TV* __restrict__ y,
    const TV* __restrict__ w,
    double* __restrict__ accWY,
    double* __restrict__ accYY
)
{
    double wy = 0;
    double yy = 0;

    GRID_STRIDE(i, n)
    {
        TV sum = diagCorr ? diagCorr[i]*x[i] : TV(0);
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            sum += static_cast<TV>(vals[k])*x[col[k]];
        }
        y[i] = sum;

        const double yi = static_cast<double>(sum);
        wy += static_cast<double>(w[i])*yi;
        yy += yi*yi;
    }

    blockAtomicAdd(wy, accWY);
    blockAtomicAdd(yy, accYY);
}


// PCG

template<class TA, class TV>
__global__ void pcgInitKernel
(
    const int n,
    const TA* __restrict__ invD,
    const TV* __restrict__ rr,
    TV* __restrict__ z,
    TV* __restrict__ p,
    Scalars* s
)
{
    double rz = 0;

    GRID_STRIDE(i, n)
    {
        const TV zi = static_cast<TV>(invD[i])*rr[i];
        z[i] = zi;
        p[i] = zi;
        rz += static_cast<double>(rr[i])*static_cast<double>(zi);
    }

    blockAtomicAdd(rz, &s->rzNew);
}


__global__ void pcgScalarKernel(Scalars* s)
{
    s->rz = s->rzNew;
    s->rzNew = 0;
    s->pq = 0;
    s->l1 = 0;
}


//- e += alpha p, r -= alpha q and, if invD is not null, the Jacobi
//  preconditioned z = D^-1 r and r.z
template<class TA, class TV>
__global__ void pcgUpdateKernel
(
    const int n,
    const TA* __restrict__ invD,
    const TV* __restrict__ p,
    const TV* __restrict__ q,
    TV* __restrict__ e,
    TV* __restrict__ rr,
    TV* __restrict__ z,
    Scalars* s
)
{
    const double pq = s->pq;
    const TV alpha = static_cast<TV>(pq != 0 ? s->rz/pq : 0);

    if (firstThread() && pq == 0) s->breakdown = 1;

    double rz = 0;
    double l1 = 0;

    GRID_STRIDE(i, n)
    {
        e[i] += alpha*p[i];
        const TV ri = rr[i] - alpha*q[i];
        rr[i] = ri;

        const double rid = static_cast<double>(ri);
        l1 += fabs(rid);

        if (invD)
        {
            const TV zi = static_cast<TV>(invD[i])*ri;
            z[i] = zi;
            rz += rid*static_cast<double>(zi);
        }
    }

    if (invD) blockAtomicAdd(rz, &s->rzNew);
    blockAtomicAdd(l1, &s->l1);
}


// Chebyshev preconditioner: z ~= (D^-1 A)^-1 D^-1 r by the Chebyshev
// iteration (Saad, Iterative Methods for Sparse Linear Systems, Alg. 12.1)
// from z = 0, with the residual of each step evaluated explicitly

//- d = D^-1 r/theta, z = d and, if rzAcc is not null, rzAcc += r.z
template<class TA, class TV>
__global__ void chebyshevInitKernel
(
    const int n,
    const TA* __restrict__ invD,
    const TV* __restrict__ r,
    const TV invTheta,
    TV* __restrict__ d,
    TV* __restrict__ z,
    double* __restrict__ rzAcc
)
{
    double rz = 0;

    GRID_STRIDE(i, n)
    {
        const TV di = static_cast<TV>(invD[i])*r[i]*invTheta;
        d[i] = di;
        z[i] = di;
        rz += static_cast<double>(r[i])*static_cast<double>(di);
    }

    if (rzAcc) blockAtomicAdd(rz, rzAcc);
}


//- d = c1 d + c2 D^-1 (r - A zIn), zOut = zIn + d and, if rzAcc is not null,
//  rzAcc += r.zOut
template<class TA, class TV>
__global__ void chebyshevStepKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const TA* __restrict__ vals,
    const TV* __restrict__ diagCorr,
    const TA* __restrict__ invD,
    const TV* __restrict__ r,
    const TV* __restrict__ zIn,
    TV* __restrict__ zOut,
    TV* __restrict__ d,
    const TV c1,
    const TV c2,
    double* __restrict__ rzAcc
)
{
    double rz = 0;

    GRID_STRIDE(i, n)
    {
        TV Az = diagCorr ? diagCorr[i]*zIn[i] : TV(0);
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            Az += static_cast<TV>(vals[k])*zIn[col[k]];
        }

        const TV di = c1*d[i] + c2*static_cast<TV>(invD[i])*(r[i] - Az);
        d[i] = di;
        const TV zi = zIn[i] + di;
        zOut[i] = zi;
        rz += static_cast<double>(r[i])*static_cast<double>(zi);
    }

    if (rzAcc) blockAtomicAdd(rz, rzAcc);
}


template<class T>
__global__ void pcgDirectionKernel
(
    const int n,
    const T* __restrict__ z,
    T* __restrict__ p,
    const Scalars* s
)
{
    const T beta = static_cast<T>(s->rz != 0 ? s->rzNew/s->rz : 0);

    GRID_STRIDE(i, n)
    {
        p[i] = z[i] + beta*p[i];
    }
}


// PBiCGStab (right Jacobi preconditioning)

__global__ void bicgSetupKernel(Scalars* s)
{
    s->rho = 1;
    s->alpha = 1;
    s->omega = 1;
    s->rhoNew = 0;
    s->breakdown = 0;
}


template<class T>
__global__ void dotKernel
(
    const int n,
    const T* __restrict__ a,
    const T* __restrict__ b,
    double* __restrict__ acc
)
{
    double dot = 0;
    GRID_STRIDE(i, n)
    {
        dot += static_cast<double>(a[i])*static_cast<double>(b[i]);
    }
    blockAtomicAdd(dot, acc);
}


__global__ void bicgScalarKernel(Scalars* s)
{
    if (s->rho == 0 || s->omega == 0)
    {
        s->beta = 0;
        s->breakdown = 1;
    }
    else
    {
        s->beta = (s->rhoNew/s->rho)*(s->alpha/s->omega);
    }

    s->rho = s->rhoNew;
    s->rhoNew = 0;
    s->rv = 0;
    s->ts = 0;
    s->tt = 0;
    s->l1 = 0;
}


//- p = r + beta (p - omega v), y = M^-1 p
template<class TA, class TV>
__global__ void bicgDirectionKernel
(
    const int n,
    const TA* __restrict__ invD,
    const TV* __restrict__ rr,
    const TV* __restrict__ v,
    TV* __restrict__ p,
    TV* __restrict__ y,
    const Scalars* s
)
{
    const TV beta = static_cast<TV>(s->beta);
    const TV omega = static_cast<TV>(s->omega);

    GRID_STRIDE(i, n)
    {
        const TV pi = rr[i] + beta*(p[i] - omega*v[i]);
        p[i] = pi;
        y[i] = static_cast<TV>(invD[i])*pi;
    }
}


//- alpha = rho/(rHat.v), e += alpha y, s = r - alpha v (in rr), z = M^-1 s
template<class TA, class TV>
__global__ void bicgHalfStepKernel
(
    const int n,
    const TA* __restrict__ invD,
    const TV* __restrict__ y,
    const TV* __restrict__ v,
    TV* __restrict__ e,
    TV* __restrict__ rr,
    TV* __restrict__ z,
    Scalars* s
)
{
    const double rv = s->rv;
    const double alphaD = rv != 0 ? s->rho/rv : 0;

    if (firstThread())
    {
        s->alpha = alphaD;
        if (rv == 0) s->breakdown = 1;
    }

    const TV alpha = static_cast<TV>(alphaD);

    GRID_STRIDE(i, n)
    {
        e[i] += alpha*y[i];
        const TV si = rr[i] - alpha*v[i];
        rr[i] = si;
        z[i] = static_cast<TV>(invD[i])*si;
    }
}


//- omega = (t.s)/(t.t), e += omega z, r = s - omega t
template<class T>
__global__ void bicgFullStepKernel
(
    const int n,
    const T* __restrict__ rHat,
    const T* __restrict__ z,
    const T* __restrict__ t,
    T* __restrict__ e,
    T* __restrict__ rr,
    Scalars* s
)
{
    const double tt = s->tt;
    const double omegaD = tt != 0 ? s->ts/tt : 0;

    if (firstThread()) s->omega = omegaD;

    const T omega = static_cast<T>(omegaD);

    double rho = 0;
    double l1 = 0;

    GRID_STRIDE(i, n)
    {
        e[i] += omega*z[i];
        const T ri = rr[i] - omega*t[i];
        rr[i] = ri;

        const double rid = static_cast<double>(ri);
        rho += static_cast<double>(rHat[i])*rid;
        l1 += fabs(rid);
    }

    blockAtomicAdd(rho, &s->rhoNew);
    blockAtomicAdd(l1, &s->l1);
}


// * * * * * * * * * * * * * * * * AMG kernels * * * * * * * * * * * * * * * //

//- out_i = sum_{k = ptr_i}^{ptr_(i+1) - 1} in_(idx_k)
//  Used for the Galerkin coarse matrices and the restriction
template<class T>
__global__ void gatherSumKernel
(
    const int n,
    const int* __restrict__ ptr,
    const int* __restrict__ idx,
    const T* __restrict__ in,
    T* __restrict__ out
)
{
    GRID_STRIDE(i, n)
    {
        T sum = 0;
        for (int k = ptr[i]; k < ptr[i + 1]; k++)
        {
            sum += in[idx[k]];
        }
        out[i] = sum;
    }
}


//- r = b - A x
template<class TA, class TV>
__global__ void residualVecKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const TA* __restrict__ vals,
    const TV* __restrict__ diagCorr,
    const TV* __restrict__ x,
    const TV* __restrict__ b,
    TV* __restrict__ r
)
{
    GRID_STRIDE(i, n)
    {
        TV Ax = diagCorr ? diagCorr[i]*x[i] : TV(0);
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            Ax += static_cast<TV>(vals[k])*x[col[k]];
        }
        r[i] = b[i] - Ax;
    }
}


//- x_i += xc_(agg_i): piecewise constant prolongation
template<class T>
__global__ void prolongAddKernel
(
    const int n,
    const int* __restrict__ agg,
    const T* __restrict__ xc,
    T* __restrict__ x
)
{
    GRID_STRIDE(i, n)
    {
        x[i] += xc[agg[i]];
    }
}


//- First Chebyshev step from the iterate x with residual r:
//  d = D^-1 r/theta, z = x + d. z may be x.
template<class TA, class TV>
__global__ void chebyshevInitFromKernel
(
    const int n,
    const TA* __restrict__ invD,
    const TV* __restrict__ r,
    const TV invTheta,
    const TV* x,
    TV* __restrict__ d,
    TV* z
)
{
    GRID_STRIDE(i, n)
    {
        const TV di = static_cast<TV>(invD[i])*r[i]*invTheta;
        d[i] = di;
        z[i] = x[i] + di;
    }
}


//- x = Ainv b with the dense row-major n x n matrix Ainv
template<class TA, class TV>
__global__ void denseMatVecKernel
(
    const int n,
    const TA* __restrict__ Ainv,
    const TV* __restrict__ b,
    TV* __restrict__ x
)
{
    GRID_STRIDE(i, n)
    {
        const TA* row = Ainv + static_cast<std::size_t>(i)*n;
        TV sum = 0;
        for (int j = 0; j < n; j++)
        {
            sum += static_cast<TV>(row[j])*b[j];
        }
        x[i] = sum;
    }
}


// Combined AMG kernels: the operations of the kernels above with fewer kernel
// launches and memory passes, for the degree 2 smoother. They evaluate the same
// expressions as the separate kernels. The row functions are shared with the
// single kernel for the coarse levels.

//- Residual b - A x, row i
template<class TA, class TV>
__device__ inline TV residualRow
(
    const int i,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const TA* __restrict__ vals,
    const TV* __restrict__ diagCorr,
    const TV* __restrict__ x,
    const TV* __restrict__ b
)
{
    TV Ax = diagCorr ? diagCorr[i]*x[i] : TV(0);
    for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
    {
        Ax += static_cast<TV>(vals[k])*x[col[k]];
    }
    return b[i] - Ax;
}


//- Restriction of the residual r to aggregate I
template<class TV>
__device__ inline TV restrictRow
(
    const int I,
    const int* __restrict__ aggPtr,
    const int* __restrict__ aggCells,
    const TV* __restrict__ r
)
{
    TV sum = 0;
    for (int m = aggPtr[I]; m < aggPtr[I + 1]; m++)
    {
        sum += r[aggCells[m]];
    }
    return sum;
}


//- Prolongation, residual and first Chebyshev step, row i:
//  prolongAddKernel, residualVecKernel and chebyshevInitFromKernel.
//  Returns the iterate and sets the correction di.
template<class TA, class TV>
__device__ inline TV prolongSmoothRow
(
    const int i,
    const int* __restrict__ agg,
    const TV* __restrict__ xc,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const TA* __restrict__ vals,
    const TV* __restrict__ diagCorr,
    const TA* __restrict__ invD,
    const TV* __restrict__ b,
    const TV* __restrict__ x,
    const TV invTheta,
    TV& di
)
{
    const TV xi = x[i] + xc[agg[i]];

    TV Ax = diagCorr ? diagCorr[i]*xi : TV(0);
    for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
    {
        const int j = col[k];
        const TV xj = x[j] + xc[agg[j]];
        Ax += static_cast<TV>(vals[k])*xj;
    }

    di = static_cast<TV>(invD[i])*(b[i] - Ax)*invTheta;
    return xi + di;
}


//- Second and last step of the degree 2 Chebyshev iteration from zero, where
//  z0 = d0 = D^-1 b/theta is the first iterate and correction
template<class TA, class TV>
__global__ void chebyshevSecondKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const TA* __restrict__ vals,
    const TV* __restrict__ diagCorr,
    const TA* __restrict__ invD,
    const TV* __restrict__ b,
    const TV* __restrict__ z0,
    const TV c1,
    const TV c2,
    TV* __restrict__ x
)
{
    GRID_STRIDE(i, n)
    {
        const TV r = residualRow(i, rowPtr, col, vals, diagCorr, z0, b);
        x[i] = z0[i] + (c1*z0[i] + c2*static_cast<TV>(invD[i])*r);
    }
}


//- Restriction of the residual and first Chebyshev step of the coarse level:
//  gatherSumKernel and chebyshevInitKernel
template<class TA, class TV>
__global__ void restrictInitKernel
(
    const int nc,
    const int* __restrict__ aggPtr,
    const int* __restrict__ aggCells,
    const TV* __restrict__ r,
    const TA* __restrict__ invDc,
    const TV invTheta,
    TV* __restrict__ bc,
    TV* __restrict__ z0
)
{
    GRID_STRIDE(I, nc)
    {
        const TV b = restrictRow(I, aggPtr, aggCells, r);
        bc[I] = b;
        z0[I] = static_cast<TV>(invDc[I])*b*invTheta;
    }
}


template<class TA, class TV>
__global__ void prolongSmoothKernel
(
    const int n,
    const int* __restrict__ agg,
    const TV* __restrict__ xc,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const TA* __restrict__ vals,
    const TV* __restrict__ diagCorr,
    const TA* __restrict__ invD,
    const TV* __restrict__ b,
    const TV* __restrict__ x,
    const TV invTheta,
    TV* __restrict__ d,
    TV* __restrict__ z
)
{
    GRID_STRIDE(i, n)
    {
        TV di;
        z[i] = prolongSmoothRow
        (
            i, agg, xc, rowPtr, col, vals, diagCorr, invD, b, x, invTheta, di
        );
        d[i] = di;
    }
}


//- Inverse diagonal, single precision form (see toSingleKernel) and Gershgorin
//  bound (see gershgorinKernel) of a coarse matrix
__global__ void updateLevelKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const double* __restrict__ vals64,
    double* __restrict__ invD64,
    float* __restrict__ vals32,
    float* __restrict__ invD32,
    double* __restrict__ diagCorr,
    unsigned long long* __restrict__ maxBits
)
{
    double bound = 0;

    GRID_STRIDE(i, n)
    {
        double rowSum = 0;
        double offDiagRounded = 0;
        double absSum = 0;
        double diag = 0;

        for (int k = rowPtr[i]; k < rowPtr[i + 1]; k++)
        {
            const double v = vals64[k];
            const float vf = static_cast<float>(v);
            vals32[k] = vf;

            rowSum += v;
            absSum += fabs(v);

            if (col[k] == i)
            {
                diag = v;
            }
            else
            {
                offDiagRounded += static_cast<double>(vf);
            }
        }

        const double diagAdj = rowSum - offDiagRounded;

        invD64[i] = diag != 0 ? 1.0/diag : 1.0;
        diagCorr[i] = diagAdj - static_cast<double>(static_cast<float>(diag));
        invD32[i] = static_cast<float>(diagAdj != 0 ? 1.0/diagAdj : 1.0);

        bound = fmax(bound, diag != 0 ? absSum/fabs(diag) : absSum);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        bound = fmax(bound, __shfl_down_sync(0xffffffff, bound, offset));
    }

    if ((threadIdx.x & 31) == 0)
    {
        atomicMax
        (
            maxBits,
            static_cast<unsigned long long>(__double_as_longlong(bound))
        );
    }
}


//- Largest level handled by the single coarse level kernel, its block size
//  and its maximum number of levels
constexpr int tailMaxCells = 2048;
constexpr int tailBlockSize = 1024;
constexpr int tailMaxLevels = 8;


//- One level of the coarse part of the V-cycle
template<class TA, class TV>
struct TailLevel
{
    int n;
    const int* rowPtr;
    const int* col;
    const TA* vals;
    const TA* invD;
    const TV* diagCorr;
    const int* agg;
    const int* aggPtr;
    const int* aggCells;
    const TV* b;
    TV* bMutable;
    TV* x;
    TV* t;
    TV* d;
    TV invTheta, c1, c2;
};


//- Coarse part of the V-cycle, passed to the kernel by value
template<class TA, class TV>
struct Tail
{
    int nLevels;

    //- Dense inverse of the last level, null if it is only smoothed
    const TA* Ainv;

    TailLevel<TA, TV> level[tailMaxLevels];
};


//- V-cycle of the small coarse levels in one block, given b and the first
//  Chebyshev iterate d of its finest level. The levels are too small to use
//  the GPU, so that the cost of separate kernels is that of their launches.
template<class TA, class TV>
__global__ void tailKernel(const Tail<TA, TV> T)
{
    const int last = T.nLevels - 1;

    #define TAIL_FOR(i, n)                                                     \
        for (int i = threadIdx.x; i < (n); i += blockDim.x)

    for (int l = 0; l <= last; l++)
    {
        const TailLevel<TA, TV>& L = T.level[l];

        if (l == last && T.Ainv)
        {
            // One row per warp, the columns distributed over its lanes
            const int lane = threadIdx.x & 31;
            const int nWarps = blockDim.x >> 5;

            for (int i = threadIdx.x >> 5; i < L.n; i += nWarps)
            {
                const TA* row = T.Ainv + static_cast<std::size_t>(i)*L.n;
                TV sum = 0;
                for (int j = lane; j < L.n; j += 32)
                {
                    sum += static_cast<TV>(row[j])*L.b[j];
                }
                sum = warpSum(sum);
                if (lane == 0) L.x[i] = sum;
            }
            __syncthreads();
            break;
        }

        TAIL_FOR(i, L.n)
        {
            const TV r = residualRow
            (
                i, L.rowPtr, L.col, L.vals, L.diagCorr,
                static_cast<const TV*>(L.d), L.b
            );
            L.x[i] =
                L.d[i]
              + (L.c1*L.d[i] + L.c2*static_cast<TV>(L.invD[i])*r);
        }
        __syncthreads();

        if (l < last)
        {
            const TailLevel<TA, TV>& C = T.level[l + 1];

            TAIL_FOR(i, L.n)
            {
                L.t[i] = residualRow
                (
                    i, L.rowPtr, L.col, L.vals, L.diagCorr,
                    static_cast<const TV*>(L.x), L.b
                );
            }
            __syncthreads();

            TAIL_FOR(I, C.n)
            {
                const TV b = restrictRow
                (
                    I, L.aggPtr, L.aggCells, static_cast<const TV*>(L.t)
                );
                C.bMutable[I] = b;
                C.d[I] = static_cast<TV>(C.invD[I])*b*C.invTheta;
            }
            __syncthreads();
        }
    }

    for (int l = last - 1; l >= 0; l--)
    {
        const TailLevel<TA, TV>& L = T.level[l];
        const TV* xc = T.level[l + 1].x;

        TAIL_FOR(i, L.n)
        {
            TV di;
            L.t[i] = prolongSmoothRow
            (
                i, L.agg, xc, L.rowPtr, L.col, L.vals, L.diagCorr, L.invD,
                L.b, static_cast<const TV*>(L.x), L.invTheta, di
            );
            L.d[i] = di;
        }
        __syncthreads();

        TAIL_FOR(i, L.n)
        {
            const TV r = residualRow
            (
                i, L.rowPtr, L.col, L.vals, L.diagCorr,
                static_cast<const TV*>(L.t), L.b
            );
            L.x[i] =
                L.t[i]
              + (L.c1*L.d[i] + L.c2*static_cast<TV>(L.invD[i])*r);
        }
        __syncthreads();
    }

    #undef TAIL_FOR
}


//- b = r in single precision
__global__ void toSingleVectorKernel
(
    const int n,
    const double* __restrict__ r,
    float* __restrict__ b
)
{
    GRID_STRIDE(i, n)
    {
        b[i] = static_cast<float>(r[i]);
    }
}


//- z = x in double precision, rzAcc += r.z
__global__ void toDoubleDotKernel
(
    const int n,
    const double* __restrict__ r,
    const float* __restrict__ x,
    double* __restrict__ z,
    double* __restrict__ rzAcc
)
{
    double rz = 0;

    GRID_STRIDE(i, n)
    {
        const double zi = static_cast<double>(x[i]);
        z[i] = zi;
        rz += r[i]*zi;
    }

    blockAtomicAdd(rz, rzAcc);
}


// * * * * * * * * * * * * * * * * Workspace * * * * * * * * * * * * * * * * //

template<class T>
struct Workspace
{
    DeviceArray<T> rr, rHat, p, v, y, z, t, e;

    //- Resize for method. The Chebyshev preconditioner uses y and t, unused
    //  by PCG, as work space.
    void resize(const int n, const Method method, const bool chebyshev)
    {
        rr.resize(n);
        p.resize(n);
        v.resize(n);
        z.resize(n);
        e.resize(n);

        if (method == Method::PBiCGStab || chebyshev)
        {
            y.resize(n);
            t.resize(n);
        }

        if (method == Method::PBiCGStab)
        {
            rHat.resize(n);
        }
    }
};


//- Coefficients of the Chebyshev preconditioner
struct ChebyshevCoeffs
{
    int degree = 0;
    double invTheta = 0;

    // Coefficients of step j = 1 .. degree - 1 (index 0 unused)
    std::vector<double> c1, c2;

    //- Set for the eigenvalue interval [lambdaMin, lambdaMax]
    void set(const int k, const double lambdaMin, const double lambdaMax)
    {
        const double theta = (lambdaMax + lambdaMin)/2;
        const double delta = (lambdaMax - lambdaMin)/2;
        const double sigma = theta/delta;

        degree = k;
        invTheta = 1/theta;
        c1.assign(k, 0);
        c2.assign(k, 0);

        double rhoOld = 1/sigma;
        for (int j = 1; j < k; j++)
        {
            const double rho = 1/(2*sigma - rhoOld);
            c1[j] = rho*rhoOld;
            c2[j] = 2*rho/delta;
            rhoOld = rho;
        }
    }
};


//- Matrix of one level as seen by the kernels
template<class TA, class TV>
struct MatrixView
{
    int n;
    const int* rowPtr;
    const int* col;
    const TA* vals;
    const TA* invD;

    //- Diagonal correction of a single precision matrix applied with double
    //  precision vectors, otherwise null
    const TV* diagCorr;
};


//- Host CSR matrix pattern with off-diagonal connection weights, used to
//  build the AMG hierarchy
struct HostCsr
{
    int n = 0;
    std::vector<int> rowPtr, col;

    //- Connection weights; diagonal entries are not used
    std::vector<double> w;
};


//- Pairwise aggregation as OpenFOAM's pairGAMGAgglomeration: each cell is
//  paired with its unaggregated neighbour with the largest weight. Cells
//  without one join the aggregate of their neighbour with the largest weight,
//  or are left as singletons. Returns the number of aggregates.
int pairAggregate(const HostCsr& A, std::vector<int>& agg)
{
    agg.assign(A.n, -1);
    int nc = 0;

    for (int i = 0; i < A.n; i++)
    {
        if (agg[i] >= 0) continue;

        int freeNbr = -1;
        double freeW = -1;
        int nbrAgg = -1;
        double nbrW = -1;

        for (int k = A.rowPtr[i]; k < A.rowPtr[i + 1]; k++)
        {
            const int j = A.col[k];
            if (j == i) continue;

            if (agg[j] < 0)
            {
                if (A.w[k] > freeW)
                {
                    freeW = A.w[k];
                    freeNbr = j;
                }
            }
            else if (A.w[k] > nbrW)
            {
                nbrW = A.w[k];
                nbrAgg = agg[j];
            }
        }

        if (freeNbr >= 0)
        {
            agg[i] = agg[freeNbr] = nc++;
        }
        else if (nbrAgg >= 0)
        {
            agg[i] = nbrAgg;
        }
        else
        {
            agg[i] = nc++;
        }
    }

    return nc;
}


//- Coarse matrix pattern and connection weights of A for the aggregation agg
//  into nc aggregates, the Galerkin map (coarse entry p is the sum of the fine
//  entries galIdx[galPtr[p] .. galPtr[p + 1] - 1]) and the aggregate members
//  (aggCells[aggPtr[I] .. aggPtr[I + 1] - 1])
void coarsen
(
    const HostCsr& A,
    const std::vector<int>& agg,
    const int nc,
    HostCsr& C,
    std::vector<int>& galPtr,
    std::vector<int>& galIdx,
    std::vector<int>& aggPtr,
    std::vector<int>& aggCells
)
{
    aggPtr.assign(nc + 1, 0);
    for (int i = 0; i < A.n; i++) aggPtr[agg[i] + 1]++;
    for (int I = 0; I < nc; I++) aggPtr[I + 1] += aggPtr[I];

    aggCells.resize(A.n);
    {
        std::vector<int> fill(aggPtr.begin(), aggPtr.end() - 1);
        for (int i = 0; i < A.n; i++) aggCells[fill[agg[i]]++] = i;
    }

    C.n = nc;
    C.rowPtr.assign(nc + 1, 0);
    C.col.clear();
    C.w.clear();

    galPtr.assign(1, 0);
    galIdx.clear();
    galIdx.reserve(A.col.size());

    std::vector<int> mark(nc, -1);
    std::vector<int> pos(nc, 0);
    std::vector<int> cols;
    std::vector<int> count;

    for (int I = 0; I < nc; I++)
    {
        cols.clear();

        for (int m = aggPtr[I]; m < aggPtr[I + 1]; m++)
        {
            const int i = aggCells[m];
            for (int k = A.rowPtr[i]; k < A.rowPtr[i + 1]; k++)
            {
                const int J = agg[A.col[k]];
                if (mark[J] != I)
                {
                    mark[J] = I;
                    cols.push_back(J);
                }
            }
        }

        std::sort(cols.begin(), cols.end());

        const int start = static_cast<int>(C.col.size());
        const int nRow = static_cast<int>(cols.size());

        for (int c = 0; c < nRow; c++)
        {
            pos[cols[c]] = start + c;
            C.col.push_back(cols[c]);
            C.w.push_back(0);
        }
        C.rowPtr[I + 1] = start + nRow;

        // Counting sort of the fine entries of this coarse row by entry
        count.assign(nRow + 1, 0);
        for (int m = aggPtr[I]; m < aggPtr[I + 1]; m++)
        {
            const int i = aggCells[m];
            for (int k = A.rowPtr[i]; k < A.rowPtr[i + 1]; k++)
            {
                count[pos[agg[A.col[k]]] - start + 1]++;
            }
        }
        for (int c = 0; c < nRow; c++) count[c + 1] += count[c];

        const int base = static_cast<int>(galIdx.size());
        galIdx.resize(base + count[nRow]);

        for (int m = aggPtr[I]; m < aggPtr[I + 1]; m++)
        {
            const int i = aggCells[m];
            for (int k = A.rowPtr[i]; k < A.rowPtr[i + 1]; k++)
            {
                const int p = pos[agg[A.col[k]]];
                galIdx[base + count[p - start]++] = k;
                if (A.col[k] != i) C.w[p] += A.w[k];
            }
        }

        // count[c] is now the end of entry c
        for (int c = 0; c < nRow; c++) galPtr.push_back(base + count[c]);
    }
}


//- Invert the dense row-major n x n matrix a by Gauss-Jordan elimination with
//  partial pivoting. Columns with negligible pivots (singular matrices) are
//  skipped, leaving zeros in the corresponding rows of the inverse.
std::vector<double> invertDense(const int n, const std::vector<double>& a)
{
    const int w = 2*n;
    std::vector<double> m(static_cast<std::size_t>(n)*w, 0);

    double scale = 0;
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            m[i*w + j] = a[i*n + j];
            scale = std::max(scale, std::abs(a[i*n + j]));
        }
        m[i*w + n + i] = 1;
    }

    std::vector<bool> singular(n, false);

    for (int c = 0; c < n; c++)
    {
        int p = c;
        for (int r = c + 1; r < n; r++)
        {
            if (std::abs(m[r*w + c]) > std::abs(m[p*w + c])) p = r;
        }

        if (!(std::abs(m[p*w + c]) > 1e-13*scale))
        {
            singular[c] = true;
            continue;
        }

        if (p != c)
        {
            for (int j = 0; j < w; j++) std::swap(m[p*w + j], m[c*w + j]);
        }

        const double invPivot = 1/m[c*w + c];
        for (int j = 0; j < w; j++) m[c*w + j] *= invPivot;

        for (int r = 0; r < n; r++)
        {
            const double f = m[r*w + c];
            if (r == c || f == 0) continue;
            for (int j = 0; j < w; j++) m[r*w + j] -= f*m[c*w + j];
        }
    }

    std::vector<double> inv(static_cast<std::size_t>(n)*n);
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            inv[i*n + j] = singular[i] ? 0 : m[i*w + n + j];
        }
    }

    return inv;
}


//- Work vectors of one AMG level
template<class T>
struct AmgVectors
{
    // Right-hand side, solution, residual and Chebyshev work space
    DeviceArray<T> b, x, r, t, d;

    void resize(const int n)
    {
        b.resize(n);
        x.resize(n);
        r.resize(n);
        t.resize(n);
        d.resize(n);
    }
};


//- One level of the AMG hierarchy. The matrix of level 0 is the system
//  matrix, so only the coarse levels store their matrices.
struct AmgLevel
{
    int n = 0;
    int nnz = 0;

    // Coarse level matrix
    DeviceArray<int> rowPtr, col;
    DeviceArray<double> vals64, invD64, diagCorr;
    DeviceArray<float> vals32, invD32;

    // Host copy of the pattern, kept for the coarsest level only
    std::vector<int> hostRowPtr, hostCol;

    // Galerkin map from the coefficients of the next finer level
    DeviceArray<int> galPtr, galIdx;

    // Aggregation into the next coarser level
    DeviceArray<int> agg, aggPtr, aggCells;

    // Chebyshev smoother
    ChebyshevCoeffs smoother;

    AmgVectors<float> vec32;
    AmgVectors<double> vec64;

    AmgVectors<float>& vec(float*)
    {
        return vec32;
    }

    AmgVectors<double>& vec(double*)
    {
        return vec64;
    }
};


int deviceSMCount()
{
    int device = 0;
    GPU_CHECK(cudaGetDevice(&device));
    int nSM = 0;
    GPU_CHECK
    (
        cudaDeviceGetAttribute(&nSM, cudaDevAttrMultiProcessorCount, device)
    );
    return nSM;
}

} // End anonymous namespace


// * * * * * * * * * * * * * * * * * * Impl  * * * * * * * * * * * * * * * * //

struct LduSystem::Impl
{
    int nCells = 0;
    int nFaces = 0;
    int nnz = 0;
    int maxGrid = 1;

    // Host copy of the addressing, used to detect changes
    std::vector<int> hostLower;
    std::vector<int> hostUpper;

    // CSR pattern and LDU -> CSR maps
    DeviceArray<int> rowPtr, col, diagPos, upperPos, lowerPos;

    // Coefficients
    DeviceArray<double> diag, upper, lower, vals64, invD64, diagCorr;
    DeviceArray<float> vals32, invD32;
    bool coeffs32Valid = false;

    // Double precision solution vectors
    DeviceArray<double> x, b, r;

    // Solution and source of the current solve: x and b or, if possible, the
    // device arrays of the caller
    double* xs = nullptr;
    const double* bs = nullptr;

    DeviceArray<Scalars> scalars;

    // Gershgorin bound of the eigenvalues of D^-1 A, < 0 if not evaluated
    double lambdaMax = -1;
    DeviceArray<unsigned long long> maxBits;

    // Chebyshev preconditioner coefficients, degree 0 for Jacobi
    ChebyshevCoeffs chebyshev;

    // Preconditioner of the current solve
    Preconditioner preconditioner = Preconditioner::Jacobi;

    // AMG hierarchy: pattern built once per addressing with the controls
    // amgBuiltFor = {coarsestSize, pairPasses}; coefficients updated once per
    // set of matrix coefficients and smoother controls
    std::vector<std::unique_ptr<AmgLevel>> amg;
    bool amgBuilt = false;
    std::pair<int, int> amgBuiltFor;
    bool amgValuesValid = false;
    std::pair<int, double> amgValuesFor;

    // Dense inverse of the coarsest matrix, if it is the direct solver
    bool amgDense = false;
    //  and its device copies, uploaded when first used
    std::vector<double> hostDense;
    bool dense64Valid = false;
    bool dense32Valid = false;
    DeviceArray<double> amgDense64;
    DeviceArray<float> amgDense32;

    Workspace<float> work32;
    Workspace<double> work64;

    // Processor interfaces: ghost columns n + j of the Krylov matrix hold the
    // neighbour values of interface face j
    int nGhost = 0;
    const Communicator* comm = nullptr;
    double nTotal = 0;
    std::vector<int> hostRowPtr, hostCol, hostFaceCells;
    DeviceArray<int> ghostCells, rowPtrF, colF, localPosF, ghostPosF;
    DeviceArray<double> ghostCoeffs, vals64F, diagCorrF, ghostSend, ghostRecv;
    DeviceArray<float> vals32F, invD32F;
    bool fullValid = false;
    bool full32Valid = false;
    std::vector<double> hostSend, hostRecv;


    //- Number of cells of all processes
    double nAll() const
    {
        return comm ? nTotal : static_cast<double>(nCells);
    }

    //- CSR pattern with the ghost columns appended to each row
    void buildFull()
    {
        const int n = nCells;
        std::vector<int> count(n, 0);
        for (const int c : hostFaceCells)
        {
            if (c < 0 || c >= n)
            {
                throw std::runtime_error("Interface face cell out of range");
            }
            count[c]++;
        }

        std::vector<int> ptr(n + 1, 0);
        for (int i = 0; i < n; i++)
        {
            ptr[i + 1] =
                ptr[i] + (hostRowPtr[i + 1] - hostRowPtr[i]) + count[i];
        }

        std::vector<int> colH(ptr[n]), localPos(nnz), ghostPos(nGhost);
        std::vector<int> fill(n);
        for (int i = 0; i < n; i++)
        {
            int k = ptr[i];
            for (int kl = hostRowPtr[i]; kl < hostRowPtr[i + 1]; kl++)
            {
                colH[k] = hostCol[kl];
                localPos[kl] = k++;
            }
            fill[i] = k;
        }
        for (int j = 0; j < nGhost; j++)
        {
            const int k = fill[hostFaceCells[j]]++;
            colH[k] = n + j;
            ghostPos[j] = k;
        }

        rowPtrF.upload(ptr.data(), n + 1);
        colF.upload(colH.data(), colH.size());
        localPosF.upload(localPos.data(), nnz);
        ghostPosF.upload(ghostPos.data(), nGhost);
        ghostCells.upload(hostFaceCells.data(), nGhost);

        vals64F.resize(colH.size());
        vals32F.clear();
        diagCorrF.resize(n);
        invD32F.resize(n);
        ghostCoeffs.resize(nGhost);
        ghostSend.resize(nGhost);
        ghostRecv.resize(nGhost);
        hostSend.resize(nGhost);
        hostRecv.resize(nGhost);

        fullValid = false;
        full32Valid = false;
    }

    // Krylov matrix: the local matrix or the matrix with ghost columns

    const int* rowPtrK() const
    {
        return nGhost ? rowPtrF.get() : rowPtr.get();
    }

    const int* colK() const
    {
        return nGhost ? colF.get() : col.get();
    }

    const double* vals64K() const
    {
        return nGhost ? vals64F.get() : vals64.get();
    }

    const double* valsK(double*)
    {
        return vals64K();
    }

    const float* valsK(float*)
    {
        ensureCoeffs32();
        if (!nGhost) return vals32.get();
        ensureFull32();
        return vals32F.get();
    }

    template<class TA, class TV>
    const TV* diagCorrectionK()
    {
        if (!nGhost) return diagCorrection<TA, TV>();

        if (std::is_same<TA, float>::value && std::is_same<TV, double>::value)
        {
            ensureFull32();
            return reinterpret_cast<const TV*>(diagCorrF.get());
        }

        return nullptr;
    }

    void ensureFull32()
    {
        if (full32Valid) return;

        vals32F.resize(vals64F.size());

        toSingleKernel<<<grid(nCells), blockSize>>>
        (
            nCells, rowPtrF.get(), colF.get(), vals64F.get(),
            vals32F.get(), invD32F.get(), diagCorrF.get()
        );
        GPU_CHECK_LAUNCH();

        full32Valid = true;
    }

    //- Fill the ghost entries of x with the neighbour values
    template<class T>
    void exchange(T* x)
    {
        if (!comm) return;

        if (nGhost)
        {
            gatherGhostKernel<T><<<grid(nGhost), blockSize>>>
            (
                nGhost, ghostCells.get(), x, ghostSend.get()
            );
            GPU_CHECK_LAUNCH();
            ghostSend.download(hostSend.data(), nGhost);
        }

        comm->exchange(hostSend.data(), hostRecv.data());

        if (nGhost)
        {
            ghostRecv.upload(hostRecv.data(), nGhost);
            scatterGhostKernel<T><<<grid(nGhost), blockSize>>>
            (
                nGhost, ghostRecv.get(), x + nCells
            );
            GPU_CHECK_LAUNCH();
        }
    }

    //- Sum the given solver scalars over all processes
    void reduce(std::initializer_list<double Scalars::*> fields)
    {
        if (!comm) return;

        Scalars h = readScalars();

        double v[16];
        int k = 0;
        for (const auto f : fields) v[k++] = h.*f;

        comm->sum(v, k);

        k = 0;
        for (const auto f : fields) h.*f = v[k++];

        scalars.upload(&h, 1);
    }


    Impl()
    {
        maxGrid = std::max(1, 8*deviceSMCount());
        scalars.resize(1);
    }

    int grid(const int n) const
    {
        return std::max(1, std::min((n + blockSize - 1)/blockSize, maxGrid));
    }

    Scalars* s() const
    {
        return scalars.get();
    }

    Scalars readScalars() const
    {
        Scalars h;
        scalars.download(&h, 1);
        return h;
    }

    void buildPattern
    (
        const int n,
        const int nf,
        const int* l,
        const int* u
    )
    {
        std::vector<int> rowPtrH(n + 1, 0);

        for (int i = 0; i < n; i++) rowPtrH[i + 1] = 1;

        for (int f = 0; f < nf; f++)
        {
            if (l[f] < 0 || l[f] >= n || u[f] < 0 || u[f] >= n)
            {
                throw std::runtime_error("LDU addressing out of range");
            }
            rowPtrH[l[f] + 1]++;
            rowPtrH[u[f] + 1]++;
        }

        for (int i = 0; i < n; i++) rowPtrH[i + 1] += rowPtrH[i];

        const int nz = rowPtrH[n];

        // (column, tag): tag -1 = diagonal, 2f = upper[f], 2f + 1 = lower[f]
        std::vector<std::pair<int, int>> entries(nz);
        std::vector<int> fill(rowPtrH.begin(), rowPtrH.end() - 1);

        for (int i = 0; i < n; i++)
        {
            entries[fill[i]++] = std::make_pair(i, -1);
        }

        for (int f = 0; f < nf; f++)
        {
            entries[fill[l[f]]++] = std::make_pair(u[f], 2*f);
            entries[fill[u[f]]++] = std::make_pair(l[f], 2*f + 1);
        }

        std::vector<int> colH(nz), diagPosH(n), upperPosH(nf), lowerPosH(nf);

        for (int i = 0; i < n; i++)
        {
            std::sort
            (
                entries.begin() + rowPtrH[i],
                entries.begin() + rowPtrH[i + 1]
            );

            for (int k = rowPtrH[i]; k < rowPtrH[i + 1]; k++)
            {
                colH[k] = entries[k].first;

                const int tag = entries[k].second;
                if (tag < 0)
                {
                    diagPosH[i] = k;
                }
                else if (tag % 2 == 0)
                {
                    upperPosH[tag/2] = k;
                }
                else
                {
                    lowerPosH[tag/2] = k;
                }
            }
        }

        rowPtr.upload(rowPtrH.data(), n + 1);
        col.upload(colH.data(), nz);
        diagPos.upload(diagPosH.data(), n);
        upperPos.upload(upperPosH.data(), nf);
        lowerPos.upload(lowerPosH.data(), nf);

        hostRowPtr = rowPtrH;
        hostCol = colH;

        // Interfaces are set again after a change of the addressing
        nGhost = 0;
        comm = nullptr;
        hostFaceCells.clear();
        fullValid = false;
        full32Valid = false;

        nCells = n;
        nFaces = nf;
        nnz = nz;

        diag.resize(n);
        upper.resize(nf);
        lower.resize(nf);
        vals64.resize(nz);
        invD64.resize(n);
        vals32.clear();
        invD32.clear();
        coeffs32Valid = false;
        lambdaMax = -1;
        amg.clear();
        amgBuilt = false;
        amgValuesValid = false;

        x.resize(n);
        b.resize(n);
        r.resize(n);
    }

    void ensureCoeffs32()
    {
        if (coeffs32Valid) return;

        vals32.resize(nnz);
        invD32.resize(nCells);
        diagCorr.resize(nCells);

        toSingleKernel<<<grid(nCells), blockSize>>>
        (
            nCells, rowPtr.get(), col.get(), vals64.get(),
            vals32.get(), invD32.get(), diagCorr.get()
        );
        GPU_CHECK_LAUNCH();

        coeffs32Valid = true;
    }

    //- Diagonal correction for a single precision matrix applied with
    //  double precision vectors, otherwise null
    template<class TA, class TV>
    const TV* diagCorrection()
    {
        if (std::is_same<TA, float>::value && std::is_same<TV, double>::value)
        {
            ensureCoeffs32();
            return reinterpret_cast<const TV*>(diagCorr.get());
        }

        return nullptr;
    }

    Workspace<float>& work(float*)
    {
        return work32;
    }

    Workspace<double>& work(double*)
    {
        return work64;
    }

    const float* vals(float*)
    {
        ensureCoeffs32();
        return vals32.get();
    }

    const double* vals(double*)
    {
        return vals64.get();
    }

    const float* invD(float*)
    {
        ensureCoeffs32();
        return invD32.get();
    }

    const double* invD(double*)
    {
        return invD64.get();
    }


    //- Gershgorin bound of the eigenvalues of D^-1 A, evaluated once per
    //  set of coefficients
    double gershgorinBound()
    {
        if (lambdaMax < 0)
        {
            maxBits.resize(1);
            maxBits.zero();

            gershgorinKernel<<<grid(nCells), blockSize>>>
            (
                nCells, rowPtr.get(), col.get(), vals64.get(), maxBits.get()
            );
            GPU_CHECK_LAUNCH();

            unsigned long long bits = 0;
            maxBits.download(&bits, 1);
            std::memcpy(&lambdaMax, &bits, sizeof(double));
        }

        return lambdaMax;
    }


    //- Matrix of AMG level l (0: the system matrix)
    template<class TA, class TV>
    MatrixView<TA, TV> levelView(const int l)
    {
        const bool corr =
            std::is_same<TA, float>::value && std::is_same<TV, double>::value;

        MatrixView<TA, TV> m;

        if (l == 0)
        {
            m.n = nCells;
            m.rowPtr = rowPtr.get();
            m.col = col.get();
            m.vals = vals(static_cast<TA*>(nullptr));
            m.invD = invD(static_cast<TA*>(nullptr));
            m.diagCorr = diagCorrection<TA, TV>();
        }
        else
        {
            AmgLevel& L = *amg[l];
            m.n = L.n;
            m.rowPtr = L.rowPtr.get();
            m.col = L.col.get();
            m.vals = levelVals(L, static_cast<TA*>(nullptr));
            m.invD = levelInvD(L, static_cast<TA*>(nullptr));
            m.diagCorr =
                corr ? reinterpret_cast<const TV*>(L.diagCorr.get()) : nullptr;
        }

        return m;
    }

    static const float* levelVals(AmgLevel& L, float*)
    {
        return L.vals32.get();
    }

    static const double* levelVals(AmgLevel& L, double*)
    {
        return L.vals64.get();
    }

    static const float* levelInvD(AmgLevel& L, float*)
    {
        return L.invD32.get();
    }

    static const double* levelInvD(AmgLevel& L, double*)
    {
        return L.invD64.get();
    }

    const float* denseInverse(float*)
    {
        if (!dense32Valid)
        {
            const std::vector<float> inv32(hostDense.begin(), hostDense.end());
            amgDense32.upload(inv32.data(), inv32.size());
            dense32Valid = true;
        }
        return amgDense32.get();
    }

    const double* denseInverse(double*)
    {
        if (!dense64Valid)
        {
            amgDense64.upload(hostDense.data(), hostDense.size());
            dense64Valid = true;
        }
        return amgDense64.get();
    }


    //- Chebyshev iteration for M x = b with coefficients c, using t and d as
    //  work space (x and t alternate as the iterate):
    //  - r null: from x = 0, and if rzAcc is not null rzAcc += b.x
    //  - r = b - M x: from the current x
    template<class TA, class TV>
    void chebyshevIterate
    (
        const MatrixView<TA, TV>& M,
        const ChebyshevCoeffs& c,
        const TV* b,
        const TV* r,
        TV* x,
        TV* t,
        TV* d,
        double* rzAcc
    )
    {
        const int g = grid(M.n);
        const int k = c.degree;

        // Choose the first iterate buffer so that the last one is x
        TV* buf[2] = {x, t};
        int cur = (k - 1) % 2;

        if (r)
        {
            rzAcc = nullptr;

            chebyshevInitFromKernel<TA, TV><<<g, blockSize>>>
            (
                M.n, M.invD, r, static_cast<TV>(c.invTheta),
                x, d, buf[cur]
            );
        }
        else
        {
            chebyshevInitKernel<TA, TV><<<g, blockSize>>>
            (
                M.n, M.invD, b, static_cast<TV>(c.invTheta),
                d, buf[cur], k == 1 ? rzAcc : nullptr
            );
        }

        for (int j = 1; j < k; j++)
        {
            chebyshevStepKernel<TA, TV><<<g, blockSize>>>
            (
                M.n, M.rowPtr, M.col, M.vals, M.diagCorr, M.invD, b,
                buf[cur], buf[1 - cur], d,
                static_cast<TV>(c.c1[j]),
                static_cast<TV>(c.c2[j]),
                j == k - 1 ? rzAcc : nullptr
            );
            cur = 1 - cur;
        }
    }


    //- Build the AMG hierarchy pattern from the current coefficients:
    //  levels of pairPasses pairwise aggregations each until the coarsest
    //  level has at most coarsestSize cells
    void buildAmg(const int coarsestSize, const int pairPasses)
    {
        amg.clear();
        amgValuesValid = false;

        // Fine level pattern and weights |a_ij|
        HostCsr fine;
        fine.n = nCells;
        fine.rowPtr.resize(nCells + 1);
        fine.col.resize(nnz);
        fine.w.resize(nnz);
        rowPtr.download(fine.rowPtr.data(), nCells + 1);
        col.download(fine.col.data(), nnz);
        vals64.download(fine.w.data(), nnz);
        for (double& w : fine.w) w = std::abs(w);

        amg.emplace_back(new AmgLevel());
        amg[0]->n = nCells;
        amg[0]->nnz = nnz;

        constexpr int maxLevels = 50;

        HostCsr cur(std::move(fine));
        std::vector<int> galPtr, galIdx, aggPtr, aggCells;

        while
        (
            cur.n > coarsestSize
         && static_cast<int>(amg.size()) < maxLevels
        )
        {
            // Compose pairPasses pairwise aggregations
            std::vector<int> agg(cur.n);
            for (int i = 0; i < cur.n; i++) agg[i] = i;
            int nc = cur.n;

            HostCsr passMatrix;
            const HostCsr* P = &cur;

            for (int pass = 0; pass < pairPasses && nc > coarsestSize; pass++)
            {
                std::vector<int> passAgg;
                const int ncPass = pairAggregate(*P, passAgg);

                for (int& a : agg) a = passAgg[a];
                nc = ncPass;

                if (pass < pairPasses - 1)
                {
                    HostCsr next;
                    coarsen(*P, passAgg, ncPass, next, galPtr, galIdx, aggPtr, aggCells);
                    passMatrix = std::move(next);
                    P = &passMatrix;
                }
            }

            // Stop if the aggregation no longer coarsens
            if (nc > 0.8*cur.n) break;

            HostCsr coarse;
            coarsen(cur, agg, nc, coarse, galPtr, galIdx, aggPtr, aggCells);

            AmgLevel& F = *amg.back();
            F.agg.upload(agg.data(), agg.size());
            F.aggPtr.upload(aggPtr.data(), aggPtr.size());
            F.aggCells.upload(aggCells.data(), aggCells.size());

            amg.emplace_back(new AmgLevel());
            AmgLevel& C = *amg.back();
            C.n = coarse.n;
            C.nnz = static_cast<int>(coarse.col.size());
            C.rowPtr.upload(coarse.rowPtr.data(), coarse.rowPtr.size());
            C.col.upload(coarse.col.data(), coarse.col.size());
            C.galPtr.upload(galPtr.data(), galPtr.size());
            C.galIdx.upload(galIdx.data(), galIdx.size());
            C.vals64.resize(C.nnz);
            C.invD64.resize(C.n);
            C.diagCorr.resize(C.n);
            C.vals32.resize(C.nnz);
            C.invD32.resize(C.n);

            cur = std::move(coarse);
        }

        amgDense = amg.back()->n <= coarsestSize;
        if (amgDense)
        {
            amg.back()->hostRowPtr = cur.rowPtr;
            amg.back()->hostCol = cur.col;
        }
        amgBuilt = true;
        amgBuiltFor = std::make_pair(coarsestSize, pairPasses);
    }


    //- Update the AMG coarse matrices, smoothers and coarsest level inverse
    //  for the current coefficients
    void updateAmg(const int smootherDegree, const double smootherRatio)
    {
        const int nLevels = static_cast<int>(amg.size());

        // Gershgorin bounds of all levels, read with a single download
        maxBits.resize(nLevels);
        maxBits.zero();

        gershgorinKernel<<<grid(nCells), blockSize>>>
        (
            nCells, rowPtr.get(), col.get(), vals64.get(), maxBits.get()
        );

        for (int l = 1; l < nLevels; l++)
        {
            AmgLevel& C = *amg[l];
            const double* fineVals =
                l == 1 ? vals64.get() : amg[l - 1]->vals64.get();

            gatherSumKernel<double><<<grid(C.nnz), blockSize>>>
            (
                C.nnz, C.galPtr.get(), C.galIdx.get(), fineVals,
                C.vals64.get()
            );

            updateLevelKernel<<<grid(C.n), blockSize>>>
            (
                C.n, C.rowPtr.get(), C.col.get(), C.vals64.get(),
                C.invD64.get(),
                C.vals32.get(), C.invD32.get(), C.diagCorr.get(),
                maxBits.get() + l
            );
        }
        GPU_CHECK_LAUNCH();

        std::vector<unsigned long long> bits(nLevels);
        maxBits.download(bits.data(), nLevels);

        for (int l = 0; l < nLevels; l++)
        {
            double lambda = 0;
            std::memcpy(&lambda, &bits[l], sizeof(double));

            // Fall back to Jacobi-like smoothing with an invalid bound
            if (!(lambda > 0) || !std::isfinite(lambda)) lambda = 2;

            amg[l]->smoother.set(smootherDegree, lambda/smootherRatio, lambda);
        }

        if (amgDense)
        {
            AmgLevel& C = *amg.back();

            const std::vector<int>& rp = C.hostRowPtr;
            const std::vector<int>& cl = C.hostCol;
            std::vector<double> v(C.nnz);

            (nLevels == 1 ? vals64 : C.vals64).download(v.data(), C.nnz);

            std::vector<double> dense(static_cast<std::size_t>(C.n)*C.n, 0);
            for (int i = 0; i < C.n; i++)
            {
                for (int k = rp[i]; k < rp[i + 1]; k++)
                {
                    dense[static_cast<std::size_t>(i)*C.n + cl[k]] = v[k];
                }
            }

            hostDense = invertDense(C.n, dense);
            dense64Valid = false;
            dense32Valid = false;
        }

        amgValuesValid = true;
        amgValuesFor = std::make_pair(smootherDegree, smootherRatio);
    }


    //- The V-cycle from level l0 in a single kernel, for small levels and the
    //  degree 2 smoother. b and x are the vectors of level l0, with the first
    //  Chebyshev iterate in its work vector d.
    template<class TA, class TV>
    void tailCycle(const int l0, const TV* b, TV* x)
    {
        const int nLevels = static_cast<int>(amg.size());

        Tail<TA, TV> T;
        T.nLevels = nLevels - l0;
        T.Ainv =
            amgDense ? denseInverse(static_cast<TA*>(nullptr)) : nullptr;

        for (int l = l0; l < nLevels; l++)
        {
            AmgLevel& L = *amg[l];
            const MatrixView<TA, TV> M = levelView<TA, TV>(l);
            AmgVectors<TV>& v = L.vec(static_cast<TV*>(nullptr));
            v.resize(M.n);

            TailLevel<TA, TV>& t = T.level[l - l0];
            t.n = M.n;
            t.rowPtr = M.rowPtr;
            t.col = M.col;
            t.vals = M.vals;
            t.invD = M.invD;
            t.diagCorr = M.diagCorr;
            t.agg = L.agg.get();
            t.aggPtr = L.aggPtr.get();
            t.aggCells = L.aggCells.get();
            t.bMutable = l == l0 ? nullptr : v.b.get();
            t.b = l == l0 ? b : v.b.get();
            t.x = l == l0 ? x : v.x.get();
            t.t = v.t.get();
            t.d = v.d.get();
            t.invTheta = static_cast<TV>(L.smoother.invTheta);
            t.c1 = static_cast<TV>(L.smoother.c1[1]);
            t.c2 = static_cast<TV>(L.smoother.c2[1]);
        }

        tailKernel<TA, TV><<<1, tailThreads<TA, TV>()>>>(T);
    }


    //- Block size of the tail kernel, limited by its register use
    template<class TA, class TV>
    static int tailThreads()
    {
        static int nThreads = 0;

        if (!nThreads)
        {
            cudaFuncAttributes attr;
            GPU_CHECK(cudaFuncGetAttributes(&attr, tailKernel<TA, TV>));
            nThreads =
                std::max(32, std::min(tailBlockSize, attr.maxThreadsPerBlock))
               /32*32;
        }

        return nThreads;
    }


    //- x = M^-1 b by the AMG V-cycle from level l and, if rzAcc is not null,
    //  rzAcc += b.x
    template<class TA, class TV>
    void vCycle(const int l, const TV* b, TV* x, double* rzAcc = nullptr)
    {
        AmgLevel& L = *amg[l];
        const int nLevels = static_cast<int>(amg.size());

        if (L.smoother.degree == 2 && l < nLevels - 1)
        {
            // First Chebyshev step from x = 0
            AmgVectors<TV>& v = L.vec(static_cast<TV*>(nullptr));
            v.resize(L.n);

            chebyshevInitKernel<TA, TV><<<grid(L.n), blockSize>>>
            (
                L.n, levelView<TA, TV>(l).invD, b,
                static_cast<TV>(L.smoother.invTheta),
                v.d.get(), v.t.get(), nullptr
            );

            combinedCycle<TA, TV>(l, b, x, rzAcc);
            return;
        }

        separateCycle<TA, TV>(l, b, x);
        if (rzAcc) addDot(L.n, b, x, rzAcc);
    }


    //- acc += a.b
    template<class TV>
    void addDot(const int n, const TV* a, const TV* b, double* acc)
    {
        dotKernel<TV><<<grid(n), blockSize>>>(n, a, b, acc);
    }


    //- V-cycle from level l with the degree 2 smoother, given the first
    //  Chebyshev iterate in the work vector d of the level
    template<class TA, class TV>
    void combinedCycle(const int l, const TV* b, TV* x, double* rzAcc)
    {
        AmgLevel& L = *amg[l];
        const int nLevels = static_cast<int>(amg.size());
        const bool coarsest = l == nLevels - 1;

        if (L.n <= tailMaxCells && nLevels - l <= tailMaxLevels)
        {
            tailCycle<TA, TV>(l, b, x);
            if (rzAcc) addDot(L.n, b, x, rzAcc);
            return;
        }

        const MatrixView<TA, TV> M = levelView<TA, TV>(l);
        const ChebyshevCoeffs& c = L.smoother;
        const int g = grid(M.n);

        if (coarsest && amgDense)
        {
            separateCycle<TA, TV>(l, b, x);
            return;
        }

        AmgVectors<TV>& v = L.vec(static_cast<TV*>(nullptr));
        v.resize(M.n);

        const TV c1 = static_cast<TV>(c.c1[1]);
        const TV c2 = static_cast<TV>(c.c2[1]);

        // Pre-smoothing
        chebyshevSecondKernel<TA, TV><<<g, blockSize>>>
        (
            M.n, M.rowPtr, M.col, M.vals, M.diagCorr, M.invD, b,
            v.d.get(), c1, c2, x
        );

        if (coarsest) return;

        // Coarse grid correction
        AmgLevel& C = *amg[l + 1];
        AmgVectors<TV>& vc = C.vec(static_cast<TV*>(nullptr));
        vc.resize(C.n);

        residualVecKernel<TA, TV><<<g, blockSize>>>
        (
            M.n, M.rowPtr, M.col, M.vals, M.diagCorr, x, b, v.r.get()
        );

        restrictInitKernel<TA, TV><<<grid(C.n), blockSize>>>
        (
            C.n, L.aggPtr.get(), L.aggCells.get(), v.r.get(),
            levelView<TA, TV>(l + 1).invD,
            static_cast<TV>(C.smoother.invTheta), vc.b.get(), vc.d.get()
        );

        combinedCycle<TA, TV>(l + 1, vc.b.get(), vc.x.get(), nullptr);

        // Prolongation and post-smoothing
        prolongSmoothKernel<TA, TV><<<g, blockSize>>>
        (
            M.n, L.agg.get(), vc.x.get(),
            M.rowPtr, M.col, M.vals, M.diagCorr, M.invD, b, x,
            static_cast<TV>(c.invTheta), v.d.get(), v.t.get()
        );

        chebyshevStepKernel<TA, TV><<<g, blockSize>>>
        (
            M.n, M.rowPtr, M.col, M.vals, M.diagCorr, M.invD, b,
            v.t.get(), x, v.d.get(), c1, c2, rzAcc
        );
    }


    //- V-cycle from level l with a kernel per operation, for any smoother
    //  degree and the coarsest level
    template<class TA, class TV>
    void separateCycle(const int l, const TV* b, TV* x)
    {
        AmgLevel& L = *amg[l];
        const MatrixView<TA, TV> M = levelView<TA, TV>(l);
        const int g = grid(M.n);
        const bool coarsest = l == static_cast<int>(amg.size()) - 1;

        if (coarsest && amgDense)
        {
            denseMatVecKernel<TA, TV><<<g, blockSize>>>
            (
                M.n, denseInverse(static_cast<TA*>(nullptr)), b, x
            );
            return;
        }

        AmgVectors<TV>& v = L.vec(static_cast<TV*>(nullptr));
        v.resize(M.n);

        // Pre-smoothing from x = 0
        chebyshevIterate<TA, TV>
        (
            M, L.smoother, b, nullptr, x, v.t.get(), v.d.get(), nullptr
        );

        if (coarsest) return;

        // Coarse grid correction
        residualVecKernel<TA, TV><<<g, blockSize>>>
        (
            M.n, M.rowPtr, M.col, M.vals, M.diagCorr, x, b, v.r.get()
        );

        AmgLevel& C = *amg[l + 1];
        AmgVectors<TV>& vc = C.vec(static_cast<TV*>(nullptr));
        vc.resize(C.n);

        gatherSumKernel<TV><<<grid(C.n), blockSize>>>
        (
            C.n, L.aggPtr.get(), L.aggCells.get(), v.r.get(), vc.b.get()
        );

        vCycle<TA, TV>(l + 1, vc.b.get(), vc.x.get());

        prolongAddKernel<TV><<<g, blockSize>>>
        (
            M.n, L.agg.get(), vc.x.get(), x
        );

        // Post-smoothing
        residualVecKernel<TA, TV><<<g, blockSize>>>
        (
            M.n, M.rowPtr, M.col, M.vals, M.diagCorr, x, b, v.r.get()
        );

        chebyshevIterate<TA, TV>
        (
            M, L.smoother, b, v.r.get(), x, v.t.get(), v.d.get(), nullptr
        );
    }


    //- z = M^-1 r by an AMG V-cycle with matrix coefficients and vectors of
    //  the same precision, rzAcc += r.z
    template<class TA>
    void amgPrecondition(const float* r, float* z, double* rzAcc)
    {
        vCycle<TA, float>(0, r, z, rzAcc);
    }


    //- As above for a double precision Krylov iteration. With the single
    //  precision matrix the whole V-cycle is in single precision: it only
    //  approximates the inverse, so this does not limit the accuracy of the
    //  iteration, and the double precision throughput of most GPUs is low.
    template<class TA>
    void amgPrecondition(const double* r, double* z, double* rzAcc)
    {
        if (std::is_same<TA, double>::value)
        {
            vCycle<double, double>(0, r, z, rzAcc);
            return;
        }

        AmgVectors<float>& v = amg[0]->vec32;
        v.resize(nCells);

        toSingleVectorKernel<<<grid(nCells), blockSize>>>
        (
            nCells, r, v.b.get()
        );

        vCycle<float, float>(0, v.b.get(), v.x.get());

        toDoubleDotKernel<<<grid(nCells), blockSize>>>
        (
            nCells, r, v.x.get(), z, rzAcc
        );
    }


    //- z = M^-1 r with the Chebyshev or AMG preconditioner, rzAcc += r.z
    template<class TA, class TV>
    void precondition(const TV* r, Workspace<TV>& w, double* rzAcc)
    {
        if (preconditioner == Preconditioner::Chebyshev)
        {
            chebyshevIterate<TA, TV>
            (
                levelView<TA, TV>(0), chebyshev, r, nullptr,
                w.z.get(), w.t.get(), w.y.get(), rzAcc
            );
        }
        else
        {
            amgPrecondition<TA>(r, w.z.get(), rzAcc);
        }
    }


    //- Read the residual norm of the Krylov iteration. Returns true if the
    //  iteration has to stop: zero residual or breakdown.
    bool stop(double& l1, bool& breakdown) const
    {
        const Scalars h = readScalars();
        l1 = h.l1;
        breakdown = !std::isfinite(l1) || (l1 != 0 && h.breakdown);
        return breakdown || l1 == 0;
    }


    //- Solve A e = r/scale from e = 0 with matrix/preconditioner
    //  coefficients of type TA and Krylov vectors of type TV.
    //  The scaled residual has L1 norm startL1. Iterates until the L1 norm
    //  of the recursive residual is below targetL1 and at least minIt
    //  iterations are done, or maxIt is reached.
    //  Returns the number of iterations; the correction is left in work.e.
    template<class TA, class TV>
    int innerSolve
    (
        const Method method,
        const double invScale,
        const double startL1,
        const double targetL1,
        const int maxIt,
        const int minIt,
        bool& breakdown,
        double& finalL1
    )
    {
        const int n = nCells;
        const int g = grid(n);

        Workspace<TV>& w = work(static_cast<TV*>(nullptr));
        w.resize
        (
            n + nGhost, method, preconditioner == Preconditioner::Chebyshev
        );

        const TA* A = valsK(static_cast<TA*>(nullptr));
        const TA* iD = invD(static_cast<TA*>(nullptr));
        const TV* dC = diagCorrectionK<TA, TV>();

        Scalars* sp = s();

        breakdown = false;
        finalL1 = startL1;

        w.e.zero();
        scalars.zero();

        scaleResidualKernel<TV><<<g, blockSize>>>
        (
            n,
            r.get(),
            invScale,
            w.rr.get(),
            method == Method::PBiCGStab ? w.rHat.get() : nullptr
        );

        if (method == Method::PCG)
        {
            if (preconditioner != Preconditioner::Jacobi)
            {
                precondition<TA, TV>(w.rr.get(), w, &sp->rzNew);

                GPU_CHECK
                (
                    cudaMemcpyAsync
                    (
                        w.p.get(), w.z.get(), n*sizeof(TV),
                        cudaMemcpyDeviceToDevice
                    )
                );
            }
            else
            {
                pcgInitKernel<TA, TV><<<g, blockSize>>>
                (
                    n, iD, w.rr.get(), w.z.get(), w.p.get(), sp
                );
            }

            reduce({&Scalars::rzNew});
        }
        else
        {
            w.p.zero();
            w.v.zero();
            bicgSetupKernel<<<1, 1>>>(sp);
            dotKernel<TV><<<g, blockSize>>>
            (
                n, w.rHat.get(), w.rr.get(), &sp->rhoNew
            );

            reduce({&Scalars::rhoNew});
        }
        GPU_CHECK_LAUNCH();

        int it = 0;

        while (it < maxIt && (finalL1 > targetL1 || it < minIt))
        {
            if (method == Method::PCG)
            {
                pcgScalarKernel<<<1, 1>>>(sp);

                exchange(w.p.get());

                spmvDotKernel<TA, TV><<<g, blockSize>>>
                (
                    n, rowPtrK(), colK(), A, dC,
                    w.p.get(), w.v.get(), w.p.get(), &sp->pq
                );

                reduce({&Scalars::pq});

                const bool jacobi = preconditioner == Preconditioner::Jacobi;

                pcgUpdateKernel<TA, TV><<<g, blockSize>>>
                (
                    n, jacobi ? iD : nullptr,
                    w.p.get(), w.v.get(),
                    w.e.get(), w.rr.get(), w.z.get(), sp
                );

                GPU_CHECK_LAUNCH();

                it++;

                // Check convergence before the preconditioner, which only
                // serves the next iteration
                if (jacobi)
                {
                    reduce({&Scalars::rzNew, &Scalars::l1});
                }
                else
                {
                    reduce({&Scalars::l1});
                }

                if
                (
                    stop(finalL1, breakdown)
                 || !(it < maxIt && (finalL1 > targetL1 || it < minIt))
                )
                {
                    break;
                }

                if (!jacobi)
                {
                    precondition<TA, TV>(w.rr.get(), w, &sp->rzNew);
                    reduce({&Scalars::rzNew});
                }

                pcgDirectionKernel<TV><<<g, blockSize>>>
                (
                    n, w.z.get(), w.p.get(), sp
                );
                GPU_CHECK_LAUNCH();
            }
            else
            {
                bicgScalarKernel<<<1, 1>>>(sp);

                bicgDirectionKernel<TA, TV><<<g, blockSize>>>
                (
                    n, iD, w.rr.get(), w.v.get(), w.p.get(), w.y.get(), sp
                );

                exchange(w.y.get());

                spmvDotKernel<TA, TV><<<g, blockSize>>>
                (
                    n, rowPtrK(), colK(), A, dC,
                    w.y.get(), w.v.get(), w.rHat.get(), &sp->rv
                );

                reduce({&Scalars::rv});

                bicgHalfStepKernel<TA, TV><<<g, blockSize>>>
                (
                    n, iD, w.y.get(), w.v.get(),
                    w.e.get(), w.rr.get(), w.z.get(), sp
                );

                exchange(w.z.get());

                spmvDot2Kernel<TA, TV><<<g, blockSize>>>
                (
                    n, rowPtrK(), colK(), A, dC,
                    w.z.get(), w.t.get(), w.rr.get(), &sp->ts, &sp->tt
                );

                reduce({&Scalars::ts, &Scalars::tt});

                bicgFullStepKernel<TV><<<g, blockSize>>>
                (
                    n, w.rHat.get(), w.z.get(), w.t.get(),
                    w.e.get(), w.rr.get(), sp
                );

                reduce({&Scalars::rhoNew, &Scalars::l1});
                GPU_CHECK_LAUNCH();

                it++;

                if (stop(finalL1, breakdown)) break;
            }
        }

        return it;
    }


    template<class T>
    void addCorrection(const double scale)
    {
        addCorrectionKernel<T><<<grid(nCells), blockSize>>>
        (
            nCells, scale, work(static_cast<T*>(nullptr)).e.get(), xs
        );
        GPU_CHECK_LAUNCH();
    }


    double residualL1()
    {
        exchange(xs);

        scalars.zero();
        residualKernel<<<grid(nCells), blockSize>>>
        (
            nCells, rowPtrK(), colK(), vals64K(),
            xs, bs, r.get(), &s()->l1
        );
        GPU_CHECK_LAUNCH();

        reduce({&Scalars::l1});

        return readScalars().l1;
    }
};


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

LduSystem::LduSystem()
:
    impl_(new Impl())
{}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

LduSystem::~LduSystem()
{
    delete impl_;
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void LduSystem::setAddressing
(
    const int nCells,
    const int nFaces,
    const int* lowerAddr,
    const int* upperAddr
)
{
    Impl& d = *impl_;

    const bool unchanged =
        nCells == d.nCells
     && nFaces == static_cast<int>(d.hostLower.size())
     && d.rowPtr.size() == static_cast<std::size_t>(nCells + 1)
     && (
            nFaces == 0
         || (
                std::memcmp
                (
                    lowerAddr, d.hostLower.data(), nFaces*sizeof(int)
                ) == 0
             && std::memcmp
                (
                    upperAddr, d.hostUpper.data(), nFaces*sizeof(int)
                ) == 0
            )
        );

    if (unchanged) return;

    d.hostLower.assign(lowerAddr, lowerAddr + nFaces);
    d.hostUpper.assign(upperAddr, upperAddr + nFaces);

    d.buildPattern(nCells, nFaces, lowerAddr, upperAddr);
}


void LduSystem::setInterfaces
(
    const int nInterfaceFaces,
    const int* faceCells,
    const Communicator* comm
)
{
    Impl& d = *impl_;

    if (nInterfaceFaces < 0 || (nInterfaceFaces && !comm))
    {
        throw std::runtime_error
        (
            "setInterfaces: interface faces require a communicator"
        );
    }

    d.comm = comm;

    if (comm)
    {
        double n = d.nCells;
        comm->sum(&n, 1);
        d.nTotal = n;
    }

    const bool unchanged =
        nInterfaceFaces == d.nGhost
     && (
            nInterfaceFaces == 0
         || std::memcmp
            (
                faceCells, d.hostFaceCells.data(), nInterfaceFaces*sizeof(int)
            ) == 0
        );

    if (unchanged) return;

    d.nGhost = nInterfaceFaces;
    d.hostFaceCells.assign(faceCells, faceCells + nInterfaceFaces);

    if (d.nGhost) d.buildFull();

    d.x.resize(d.nCells + d.nGhost);
}


void LduSystem::setInterfaceCoeffs(const double* coeffs, const bool onDevice)
{
    Impl& d = *impl_;

    if (!d.nGhost) return;

    d.ghostCoeffs.copyFrom(coeffs, d.nGhost, onDevice);

    localToFullKernel<<<d.grid(d.nnz), blockSize>>>
    (
        d.nnz, d.localPosF.get(), d.vals64.get(), d.vals64F.get()
    );
    ghostCoeffsKernel<<<d.grid(d.nGhost), blockSize>>>
    (
        d.nGhost, d.ghostPosF.get(), d.ghostCoeffs.get(), d.vals64F.get()
    );
    GPU_CHECK_LAUNCH();

    d.fullValid = true;
    d.full32Valid = false;
}


void LduSystem::setCoeffs
(
    const double* diag,
    const double* upper,
    const double* lower,
    const bool onDevice
)
{
    Impl& d = *impl_;

    // The coefficients are only read here: use device arrays directly
    const double* diagDev = diag;
    const double* upperDev = upper;
    const double* lowerDev = lower ? lower : upper;

    if (!onDevice)
    {
        d.diag.copyFrom(diag, d.nCells, false);
        d.upper.copyFrom(upper, d.nFaces, false);
        diagDev = d.diag.get();
        upperDev = lowerDev = d.upper.get();

        if (lower)
        {
            d.lower.copyFrom(lower, d.nFaces, false);
            lowerDev = d.lower.get();
        }
    }

    scatterDiagKernel<<<d.grid(d.nCells), blockSize>>>
    (
        d.nCells, diagDev, d.diagPos.get(), d.vals64.get()
    );

    if (d.nFaces)
    {
        scatterFacesKernel<<<d.grid(d.nFaces), blockSize>>>
        (
            d.nFaces, upperDev, lowerDev,
            d.upperPos.get(), d.lowerPos.get(), d.vals64.get()
        );
    }

    invDiagKernel<double><<<d.grid(d.nCells), blockSize>>>
    (
        d.nCells, diagDev, d.invD64.get()
    );

    GPU_CHECK_LAUNCH();

    d.coeffs32Valid = false;
    d.lambdaMax = -1;
    d.amgValuesValid = false;
    d.fullValid = false;
    d.full32Valid = false;
}


Result LduSystem::solve
(
    const Method method,
    double* xIn,
    const double* bIn,
    const Controls& c,
    const bool onDevice
)
{
    Impl& d = *impl_;
    const int n = d.nCells;

    Result res;
    res.initialResidual = 0;
    res.finalResidual = 0;
    res.nIterations = 0;
    res.nRefinements = 0;
    res.converged = true;

    if (n == 0) return res;

    if (c.preconditioner != Preconditioner::Jacobi && method != Method::PCG)
    {
        throw std::runtime_error
        (
            "Chebyshev and AMG preconditioning require a symmetric matrix"
            " and the PCG method"
        );
    }

    if (c.preconditioner == Preconditioner::Chebyshev)
    {
        if (c.chebyshevDegree < 1 || !(c.chebyshevRatio > 1))
        {
            throw std::runtime_error
            (
                "Chebyshev preconditioning requires chebyshevDegree >= 1"
                " and chebyshevRatio > 1"
            );
        }
    }

    if (c.preconditioner == Preconditioner::AMG)
    {
        if
        (
            c.amgSmootherDegree < 1
         || !(c.amgSmootherRatio > 1)
         || c.amgCoarsestSize < 1
         || c.amgCoarsestSize > 1024
         || c.amgPairPasses < 1
        )
        {
            throw std::runtime_error
            (
                "AMG preconditioning requires amgSmootherDegree >= 1,"
                " amgSmootherRatio > 1, 1 <= amgCoarsestSize <= 1024 and"
                " amgPairPasses >= 1"
            );
        }
    }

    if (d.nGhost && !d.fullValid)
    {
        throw std::runtime_error
        (
            "solve: setInterfaceCoeffs must follow setCoeffs for a system"
            " with interfaces"
        );
    }

    // Device arrays are used in place, except x if it needs ghost entries
    const bool copyX = !onDevice || d.nGhost;

    if (copyX)
    {
        d.x.resize(n + d.nGhost);
        GPU_CHECK
        (
            cudaMemcpy
            (
                d.x.get(), xIn, n*sizeof(double),
                onDevice ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice
            )
        );
    }
    if (!onDevice) d.b.copyFrom(bIn, n, false);

    d.xs = copyX ? d.x.get() : xIn;
    d.bs = onDevice ? bIn : d.b.get();

    d.preconditioner = c.preconditioner;

    if (c.preconditioner == Preconditioner::Chebyshev)
    {
        const double lambdaMax = d.gershgorinBound();

        if (lambdaMax > 0 && std::isfinite(lambdaMax))
        {
            d.chebyshev.set
            (
                c.chebyshevDegree, lambdaMax/c.chebyshevRatio, lambdaMax
            );
        }
        else
        {
            d.preconditioner = Preconditioner::Jacobi;
        }
    }
    else if (c.preconditioner == Preconditioner::AMG)
    {
        if
        (
            !d.amgBuilt
         || d.amgBuiltFor != std::make_pair(c.amgCoarsestSize, c.amgPairPasses)
        )
        {
            d.buildAmg(c.amgCoarsestSize, c.amgPairPasses);
        }

        if
        (
            !d.amgValuesValid
         || d.amgValuesFor
         != std::make_pair(c.amgSmootherDegree, c.amgSmootherRatio)
        )
        {
            d.updateAmg(c.amgSmootherDegree, c.amgSmootherRatio);
        }
    }

    // Initial residual and normalisation factor
    d.scalars.zero();

    sumKernel<<<d.grid(n), blockSize>>>(n, d.xs, &d.s()->sumX);
    GPU_CHECK_LAUNCH();

    d.reduce({&Scalars::sumX});

    d.exchange(d.xs);

    initialResidualKernel<<<d.grid(n), blockSize>>>
    (
        n, d.nAll(), d.rowPtrK(), d.colK(), d.vals64K(),
        d.xs, d.bs, d.r.get(), d.s()
    );
    GPU_CHECK_LAUNCH();

    d.reduce({&Scalars::normFactor, &Scalars::l1});

    const Scalars h = d.readScalars();

    const double normFactor = h.normFactor + small;
    double l1 = h.l1;

    res.initialResidual = l1/normFactor;
    res.finalResidual = res.initialResidual;

    auto converged = [&](const double residual)
    {
        return
            residual < c.tolerance
         || (c.relTol > small && residual < c.relTol*res.initialResidual);
    };

    res.converged = converged(res.initialResidual);

    if (c.minIter > 0 || !res.converged)
    {
        const double goal =
            std::max
            (
                c.tolerance,
                c.relTol > small ? c.relTol*res.initialResidual : 0.0
            );

        Precision precision = c.precision;

        while
        (
            res.nIterations < c.maxIter
         && res.nRefinements < c.maxRefinements
         && l1 > 0
        )
        {
            // Scale so that the correction equation is O(1) to avoid
            // single precision under/overflow
            const double scale = l1/d.nAll();
            const double invScale = 1/scale;

            const double targetL1 =
                std::max(c.innerRelTol*l1, 0.5*goal*normFactor)*invScale;

            const int maxIt = c.maxIter - res.nIterations;
            const int minIt = std::max(0, c.minIter - res.nIterations);

            bool breakdown = false;
            double innerL1 = 0;
            int it = 0;

            switch (precision)
            {
                case Precision::single:
                    it = d.innerSolve<float, float>
                    (
                        method, invScale, l1*invScale, targetL1,
                        maxIt, minIt, breakdown, innerL1
                    );
                    break;

                case Precision::mixed:
                    it = d.innerSolve<float, double>
                    (
                        method, invScale, l1*invScale, targetL1,
                        maxIt, minIt, breakdown, innerL1
                    );
                    break;

                case Precision::full:
                    it = d.innerSolve<double, double>
                    (
                        method, invScale, l1*invScale, targetL1,
                        maxIt, minIt, breakdown, innerL1
                    );
                    break;
            }

            res.nIterations += it;
            res.nRefinements++;

            double newL1 = l1;

            if (it > 0 && std::isfinite(innerL1))
            {
                if (precision == Precision::single)
                {
                    d.addCorrection<float>(scale);
                }
                else
                {
                    d.addCorrection<double>(scale);
                }

                newL1 = d.residualL1();
            }

            const bool progress = std::isfinite(newL1) && newL1 < l1;

            l1 = newL1;
            res.finalResidual = l1/normFactor;
            res.converged =
                converged(res.finalResidual) && res.nIterations >= c.minIter;

            if (res.converged || it == 0) break;

            if (!progress || breakdown)
            {
                // Reduced precision has stalled: continue in higher precision
                if (precision == Precision::single)
                {
                    precision = Precision::mixed;
                }
                else if (precision == Precision::mixed)
                {
                    precision = Precision::full;
                }
                else if (!progress)
                {
                    break;
                }
            }
        }
    }

    if (copyX) d.x.copyTo(xIn, n, onDevice);

    return res;
}


std::string deviceDescription()
{
    int device = 0;
    GPU_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop;
    GPU_CHECK(cudaGetDeviceProperties(&prop, device));

    return
        std::string(prop.name)
      + " (device " + std::to_string(device)
      + ", sm_" + std::to_string(prop.major) + std::to_string(prop.minor)
      + ", " + std::to_string(prop.totalGlobalMem >> 20) + " MiB)";
}


int setDevice(const int index)
{
    int count = 0;
    GPU_CHECK(cudaGetDeviceCount(&count));

    if (count < 1)
    {
        throw std::runtime_error("No CUDA device");
    }

    const int device = (index % count + count) % count;
    GPU_CHECK(cudaSetDevice(device));

    return device;
}

} // End namespace gpuLinearSolvers


// ************************************************************************* //
