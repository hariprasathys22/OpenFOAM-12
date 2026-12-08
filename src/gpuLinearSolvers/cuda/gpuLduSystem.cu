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

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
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
        resize(n);
        if (n)
        {
            GPU_CHECK
            (
                cudaMemcpy(ptr_, host, n*sizeof(T), cudaMemcpyHostToDevice)
            );
        }
    }

    void download(T* host, const std::size_t n) const
    {
        if (n)
        {
            GPU_CHECK
            (
                cudaMemcpy(host, ptr_, n*sizeof(T), cudaMemcpyDeviceToHost)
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

__device__ inline double warpSum(double v)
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
//  and the L1 norm of r
__global__ void initialResidualKernel
(
    const int n,
    const int* __restrict__ rowPtr,
    const int* __restrict__ col,
    const double* __restrict__ vals,
    const double* __restrict__ x,
    const double* __restrict__ b,
    double* __restrict__ r,
    Scalars* s
)
{
    const double xRef = s->sumX/n;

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

    DeviceArray<Scalars> scalars;

    // Gershgorin bound of the eigenvalues of D^-1 A, < 0 if not evaluated
    double lambdaMax = -1;
    DeviceArray<unsigned long long> maxBits;

    // Chebyshev preconditioner coefficients, degree 0 for Jacobi
    ChebyshevCoeffs chebyshev;

    Workspace<float> work32;
    Workspace<double> work64;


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


    //- z = M^-1 r with the Chebyshev preconditioner, rzAcc += r.z.
    //  Uses w.y and w.t as work space.
    template<class TA, class TV>
    void applyChebyshev
    (
        const TA* A,
        const TA* iD,
        const TV* dC,
        const TV* r,
        Workspace<TV>& w,
        double* rzAcc
    )
    {
        const int n = nCells;
        const int g = grid(n);
        const int k = chebyshev.degree;

        // Alternate the iterate between z and t so that it ends in z
        TV* buf[2] = {w.z.get(), w.t.get()};
        int cur = (k - 1) % 2;

        chebyshevInitKernel<TA, TV><<<g, blockSize>>>
        (
            n, iD, r, static_cast<TV>(chebyshev.invTheta),
            w.y.get(), buf[cur], k == 1 ? rzAcc : nullptr
        );

        for (int j = 1; j < k; j++)
        {
            chebyshevStepKernel<TA, TV><<<g, blockSize>>>
            (
                n, rowPtr.get(), col.get(), A, dC, iD, r,
                buf[cur], buf[1 - cur], w.y.get(),
                static_cast<TV>(chebyshev.c1[j]),
                static_cast<TV>(chebyshev.c2[j]),
                j == k - 1 ? rzAcc : nullptr
            );
            cur = 1 - cur;
        }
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
        w.resize(n, method, chebyshev.degree > 0);

        const TA* A = vals(static_cast<TA*>(nullptr));
        const TA* iD = invD(static_cast<TA*>(nullptr));
        const TV* dC = diagCorrection<TA, TV>();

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
            if (chebyshev.degree > 0)
            {
                applyChebyshev<TA, TV>(A, iD, dC, w.rr.get(), w, &sp->rzNew);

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
        }
        GPU_CHECK_LAUNCH();

        int it = 0;

        while (it < maxIt && (finalL1 > targetL1 || it < minIt))
        {
            if (method == Method::PCG)
            {
                pcgScalarKernel<<<1, 1>>>(sp);

                spmvDotKernel<TA, TV><<<g, blockSize>>>
                (
                    n, rowPtr.get(), col.get(), A, dC,
                    w.p.get(), w.v.get(), w.p.get(), &sp->pq
                );

                pcgUpdateKernel<TA, TV><<<g, blockSize>>>
                (
                    n, chebyshev.degree > 0 ? nullptr : iD,
                    w.p.get(), w.v.get(),
                    w.e.get(), w.rr.get(), w.z.get(), sp
                );

                if (chebyshev.degree > 0)
                {
                    applyChebyshev<TA, TV>
                    (
                        A, iD, dC, w.rr.get(), w, &sp->rzNew
                    );
                }

                pcgDirectionKernel<TV><<<g, blockSize>>>
                (
                    n, w.z.get(), w.p.get(), sp
                );
            }
            else
            {
                bicgScalarKernel<<<1, 1>>>(sp);

                bicgDirectionKernel<TA, TV><<<g, blockSize>>>
                (
                    n, iD, w.rr.get(), w.v.get(), w.p.get(), w.y.get(), sp
                );

                spmvDotKernel<TA, TV><<<g, blockSize>>>
                (
                    n, rowPtr.get(), col.get(), A, dC,
                    w.y.get(), w.v.get(), w.rHat.get(), &sp->rv
                );

                bicgHalfStepKernel<TA, TV><<<g, blockSize>>>
                (
                    n, iD, w.y.get(), w.v.get(),
                    w.e.get(), w.rr.get(), w.z.get(), sp
                );

                spmvDot2Kernel<TA, TV><<<g, blockSize>>>
                (
                    n, rowPtr.get(), col.get(), A, dC,
                    w.z.get(), w.t.get(), w.rr.get(), &sp->ts, &sp->tt
                );

                bicgFullStepKernel<TV><<<g, blockSize>>>
                (
                    n, w.rHat.get(), w.z.get(), w.t.get(),
                    w.e.get(), w.rr.get(), sp
                );
            }
            GPU_CHECK_LAUNCH();

            it++;

            const Scalars h = readScalars();
            finalL1 = h.l1;

            if (!std::isfinite(finalL1))
            {
                breakdown = true;
                break;
            }

            if (finalL1 == 0) break;

            if (h.breakdown)
            {
                breakdown = true;
                break;
            }
        }

        return it;
    }


    template<class T>
    void addCorrection(const double scale)
    {
        addCorrectionKernel<T><<<grid(nCells), blockSize>>>
        (
            nCells, scale, work(static_cast<T*>(nullptr)).e.get(), x.get()
        );
        GPU_CHECK_LAUNCH();
    }


    double residualL1()
    {
        scalars.zero();
        residualKernel<<<grid(nCells), blockSize>>>
        (
            nCells, rowPtr.get(), col.get(), vals64.get(),
            x.get(), b.get(), r.get(), &s()->l1
        );
        GPU_CHECK_LAUNCH();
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


void LduSystem::setCoeffs
(
    const double* diag,
    const double* upper,
    const double* lower
)
{
    Impl& d = *impl_;

    d.diag.upload(diag, d.nCells);
    d.upper.upload(upper, d.nFaces);

    const double* lowerDev = d.upper.get();
    if (lower)
    {
        d.lower.upload(lower, d.nFaces);
        lowerDev = d.lower.get();
    }

    scatterDiagKernel<<<d.grid(d.nCells), blockSize>>>
    (
        d.nCells, d.diag.get(), d.diagPos.get(), d.vals64.get()
    );

    if (d.nFaces)
    {
        scatterFacesKernel<<<d.grid(d.nFaces), blockSize>>>
        (
            d.nFaces, d.upper.get(), lowerDev,
            d.upperPos.get(), d.lowerPos.get(), d.vals64.get()
        );
    }

    invDiagKernel<double><<<d.grid(d.nCells), blockSize>>>
    (
        d.nCells, d.diag.get(), d.invD64.get()
    );

    GPU_CHECK_LAUNCH();

    d.coeffs32Valid = false;
    d.lambdaMax = -1;
}


Result LduSystem::solve
(
    const Method method,
    double* xHost,
    const double* bHost,
    const Controls& c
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

    if (c.preconditioner == Preconditioner::Chebyshev)
    {
        if (method != Method::PCG)
        {
            throw std::runtime_error
            (
                "Chebyshev preconditioning requires a symmetric matrix"
                " and the PCG method"
            );
        }

        if (c.chebyshevDegree < 1 || !(c.chebyshevRatio > 1))
        {
            throw std::runtime_error
            (
                "Chebyshev preconditioning requires chebyshevDegree >= 1"
                " and chebyshevRatio > 1"
            );
        }
    }

    d.x.upload(xHost, n);
    d.b.upload(bHost, n);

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
            d.chebyshev.degree = 0;
        }
    }
    else
    {
        d.chebyshev.degree = 0;
    }

    // Initial residual and normalisation factor
    d.scalars.zero();

    sumKernel<<<d.grid(n), blockSize>>>(n, d.x.get(), &d.s()->sumX);

    initialResidualKernel<<<d.grid(n), blockSize>>>
    (
        n, d.rowPtr.get(), d.col.get(), d.vals64.get(),
        d.x.get(), d.b.get(), d.r.get(), d.s()
    );
    GPU_CHECK_LAUNCH();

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
            const double scale = l1/n;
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

    d.x.download(xHost, n);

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

} // End namespace gpuLinearSolvers


// ************************************************************************* //
