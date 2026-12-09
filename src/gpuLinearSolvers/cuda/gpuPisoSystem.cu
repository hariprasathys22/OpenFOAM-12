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

#include "gpuPisoSystem.H"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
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

// OpenFOAM small and vSmall for double precision
constexpr double small = 1e-15;
constexpr double vSmall = 1e-300;

constexpr int fixedValue = static_cast<int>(BoundaryType::fixedValue);


template<class T>
class DevArray
{
    T* ptr_;
    std::size_t size_;

public:

    DevArray()
    :
        ptr_(nullptr),
        size_(0)
    {}

    DevArray(const DevArray&) = delete;

    ~DevArray()
    {
        // Errors ignored: may be called after the CUDA context is destroyed
        if (ptr_) cudaFree(ptr_);
    }

    void operator=(const DevArray&) = delete;

    void resize(const std::size_t n)
    {
        if (n == size_) return;
        if (ptr_) cudaFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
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

    void upload(const std::vector<T>& host)
    {
        upload(host.data(), host.size());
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

    void copy(const DevArray& a)
    {
        resize(a.size_);
        if (size_)
        {
            GPU_CHECK
            (
                cudaMemcpy
                (
                    ptr_, a.ptr_, size_*sizeof(T), cudaMemcpyDeviceToDevice
                )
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


//- Vector field stored as separate component arrays
struct DevVector
{
    DevArray<double> c[3];

    void resize(const std::size_t n)
    {
        for (int d = 0; d < 3; d++) c[d].resize(n);
    }

    void copy(const DevVector& v)
    {
        for (int d = 0; d < 3; d++) c[d].copy(v.c[d]);
    }

    double* operator[](const int d) const
    {
        return c[d].get();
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


__device__ inline double warpMax(double v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        v = fmax(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}


//- Sum v over the block and atomically add the result to *out.
//  Must be called by all threads of the block.
__device__ inline void blockSum(double v, double* out)
{
    __shared__ double partial[32];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    v = warpSum(v);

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


//- Maximum of the non-negative v as the bit pattern in *out, which orders as
//  an integer. Must be called by all threads of the block.
__device__ inline void warpMaxBits(double v, unsigned long long* out)
{
    v = warpMax(v);
    if ((threadIdx.x & 31) == 0)
    {
        atomicMax
        (
            out,
            static_cast<unsigned long long>(__double_as_longlong(v))
        );
    }
}


// * * * * * * * * * * * * * * * * Face access * * * * * * * * * * * * * * * //

// The faces of each cell are listed in cellFace as codes:
//     f >= 0: face f with the cell on the owner side (or a boundary face)
//     ~f < 0: internal face f with the cell on the neighbour side

__device__ inline int faceOf(const int code)
{
    return code >= 0 ? code : ~code;
}


__device__ inline double faceSign(const int code)
{
    return code >= 0 ? 1.0 : -1.0;
}


//- Linear interpolate of v to internal face f, or the boundary value vb of
//  boundary face f (surfaceInterpolationScheme::interpolate)
__device__ inline double faceValue
(
    const int f,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ v,
    const double* __restrict__ vb
)
{
    if (f < nf)
    {
        const double vN = v[nei[f]];
        return w[f]*(v[own[f]] - vN) + vN;
    }
    return vb[f - nf];
}


// * * * * * * * * * * * * * * * * * Kernels * * * * * * * * * * * * * * * * //

//- Gauss linear gradient of v (gaussGrad::gradf of the linear interpolate);
//  the face sum is divided by V if divideV
__global__ void gradKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ Sf,
    const double* __restrict__ v,
    const double* __restrict__ vb,
    const double* __restrict__ V,
    const bool divideV,
    double* __restrict__ gx,
    double* __restrict__ gy,
    double* __restrict__ gz
)
{
    GRID_STRIDE(c, n)
    {
        double x = 0, y = 0, z = 0;

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);
            const double sv = faceSign(code)*faceValue(f, nf, own, nei, w, v, vb);

            x += Sf[3*f]*sv;
            y += Sf[3*f + 1]*sv;
            z += Sf[3*f + 2]*sv;
        }

        if (divideV)
        {
            x /= V[c];
            y /= V[c];
            z /= V[c];
        }

        gx[c] = x;
        gy[c] = y;
        gz[c] = z;
    }
}


//- Explicit non-orthogonal correction flux of the corrected snGrad:
//  gamma*magSf*(nonOrthCorrectionVectors & linear interpolate(grad)),
//  gamma = gammaF[f] if not null, otherwise the uniform gamma
__global__ void corrFluxKernel
(
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ corrVec,
    const double* __restrict__ magSf,
    const double* __restrict__ gammaF,
    const double gamma,
    const double* __restrict__ gx,
    const double* __restrict__ gy,
    const double* __restrict__ gz,
    double* __restrict__ out
)
{
    GRID_STRIDE(f, nf)
    {
        const int o = own[f];
        const int nb = nei[f];
        const double wf = w[f];

        const double fx = wf*(gx[o] - gx[nb]) + gx[nb];
        const double fy = wf*(gy[o] - gy[nb]) + gy[nb];
        const double fz = wf*(gz[o] - gz[nb]) + gz[nb];

        const double corr =
            corrVec[3*f]*fx + corrVec[3*f + 1]*fy + corrVec[3*f + 2]*fz;

        out[f] = ((gammaF ? gammaF[f] : gamma)*magSf[f])*corr;
    }
}


//- Off-diagonal coefficients of div(phi, U) - laplacian(nu, U)
//  (gaussConvectionScheme::fvmDiv, gaussLaplacianScheme::fvmLaplacian)
__global__ void momentumFaceKernel
(
    const int nf,
    const double* __restrict__ w,
    const double* __restrict__ phi,
    const double* __restrict__ magSf,
    const double* __restrict__ nonOrthDC,
    const double nu,
    double* __restrict__ upper,
    double* __restrict__ lower
)
{
    GRID_STRIDE(f, nf)
    {
        const double lowerDiv = -w[f]*phi[f];
        const double upperDiv = lowerDiv + phi[f];
        const double lap = nonOrthDC[f]*(nu*magSf[f]);

        lower[f] = lowerDiv - lap;
        upper[f] = upperDiv - lap;
    }
}


//- Boundary coefficients of div(phi, U) - laplacian(nu, U). The internal
//  coefficients are the same for all components of the supported conditions.
__global__ void momentumBoundaryKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ type,
    const double* __restrict__ phi,
    const double* __restrict__ magSf,
    const double* __restrict__ bDC,
    const double nu,
    const double* __restrict__ Ubx,
    const double* __restrict__ Uby,
    const double* __restrict__ Ubz,
    double* __restrict__ ic,
    double* __restrict__ bcx,
    double* __restrict__ bcy,
    double* __restrict__ bcz
)
{
    GRID_STRIDE(b, nb)
    {
        const double phib = phi[nf + b];

        if (type[b] == fixedValue)
        {
            // div: valueInternalCoeffs 0, valueBoundaryCoeffs Ub
            // laplacian: gradientInternalCoeffs -deltaCoeffs,
            //            gradientBoundaryCoeffs deltaCoeffs*Ub
            const double gm = nu*magSf[nf + b];
            const double dc = bDC[b];

            ic[b] = gm*dc;
            bcx[b] = -phib*Ubx[b] + gm*(dc*Ubx[b]);
            bcy[b] = -phib*Uby[b] + gm*(dc*Uby[b]);
            bcz[b] = -phib*Ubz[b] + gm*(dc*Ubz[b]);
        }
        else
        {
            // zeroGradient: valueInternalCoeffs 1, others 0
            ic[b] = phib;
            bcx[b] = 0;
            bcy[b] = 0;
            bcz[b] = 0;
        }
    }
}


//- Diagonal and source of UEqn = ddt(U) + div(phi, U) - laplacian(nu, U)
//  (EulerDdtScheme::fvmDdt, lduMatrix::negSumDiag) and the boundary
//  diagonal and source (fvMatrix::addBoundaryDiag, addBoundarySource)
__global__ void momentumCellKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ upper,
    const double* __restrict__ lower,
    const double* __restrict__ corrX,
    const double* __restrict__ corrY,
    const double* __restrict__ corrZ,
    const double* __restrict__ ic,
    const double* __restrict__ bcx,
    const double* __restrict__ bcy,
    const double* __restrict__ bcz,
    const double* __restrict__ V,
    const double* __restrict__ U0x,
    const double* __restrict__ U0y,
    const double* __restrict__ U0z,
    const double rDeltaT,
    double* __restrict__ diagTot,
    double* __restrict__ srcx,
    double* __restrict__ srcy,
    double* __restrict__ srcz,
    double* __restrict__ bsrcx,
    double* __restrict__ bsrcy,
    double* __restrict__ bsrcz
)
{
    GRID_STRIDE(c, n)
    {
        double d = rDeltaT*V[c];
        double sx = rDeltaT*U0x[c]*V[c];
        double sy = rDeltaT*U0y[c]*V[c];
        double sz = rDeltaT*U0z[c]*V[c];

        double bd = 0, bsx = 0, bsy = 0, bsz = 0;

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);

            if (f < nf)
            {
                // negSumDiag: Diag[l] -= Lower, Diag[u] -= Upper
                d -= code >= 0 ? lower[f] : upper[f];

                if (corrX)
                {
                    // -laplacian: source += V*div(gammaMagSf*correction)
                    const double s = faceSign(code);
                    sx += s*corrX[f];
                    sy += s*corrY[f];
                    sz += s*corrZ[f];
                }
            }
            else
            {
                const int b = f - nf;
                bd += ic[b];
                bsx += bcx[b];
                bsy += bcy[b];
                bsz += bcz[b];
            }
        }

        diagTot[c] = d + bd;
        srcx[c] = sx;
        srcy[c] = sy;
        srcz[c] = sz;
        bsrcx[c] = bsx;
        bsrcy[c] = bsy;
        bsrcz[c] = bsz;
    }
}


//- Source of component of UEqn == -grad(p) including the boundary source
__global__ void momentumRhsKernel
(
    const int n,
    const double* __restrict__ src,
    const double* __restrict__ bsrc,
    const double* __restrict__ VgradP,
    double* __restrict__ rhs
)
{
    GRID_STRIDE(c, n)
    {
        rhs[c] = (src[c] - VgradP[c]) + bsrc[c];
    }
}


//- Evaluate the zeroGradient boundary values of v
__global__ void zeroGradientKernel
(
    const int nb,
    const int* __restrict__ type,
    const int* __restrict__ bCells,
    const double* __restrict__ v,
    double* __restrict__ vb
)
{
    GRID_STRIDE(b, nb)
    {
        if (type[b] != fixedValue) vb[b] = v[bCells[b]];
    }
}


//- rAU = 1/UEqn.A() and HbyA = rAU*UEqn.H() (fvMatrix::A, fvMatrix::H)
__global__ void HbyAKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ upper,
    const double* __restrict__ lower,
    const double* __restrict__ Ux,
    const double* __restrict__ Uy,
    const double* __restrict__ Uz,
    const double* __restrict__ srcx,
    const double* __restrict__ srcy,
    const double* __restrict__ srcz,
    const double* __restrict__ bsrcx,
    const double* __restrict__ bsrcy,
    const double* __restrict__ bsrcz,
    const double* __restrict__ diagTot,
    const double* __restrict__ V,
    const bool validX,
    const bool validY,
    const bool validZ,
    double* __restrict__ rAU,
    double* __restrict__ HbyAx,
    double* __restrict__ HbyAy,
    double* __restrict__ HbyAz
)
{
    GRID_STRIDE(c, n)
    {
        // lduMatrix::H: Hpsi[u] -= lower*psi[l], Hpsi[l] -= upper*psi[u]
        double hx = 0, hy = 0, hz = 0;

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);

            if (f < nf)
            {
                double a;
                int j;

                if (code >= 0)
                {
                    a = upper[f];
                    j = nei[f];
                }
                else
                {
                    a = lower[f];
                    j = own[f];
                }

                hx -= a*Ux[j];
                hy -= a*Uy[j];
                hz -= a*Uz[j];
            }
        }

        const double Vc = V[c];
        const double rA = 1.0/(diagTot[c]/Vc);

        rAU[c] = rA;
        HbyAx[c] = validX ? rA*(((hx + srcx[c]) + bsrcx[c])/Vc) : 0;
        HbyAy[c] = validY ? rA*(((hy + srcy[c]) + bsrcy[c])/Vc) : 0;
        HbyAz[c] = validZ ? rA*(((hz + srcz[c]) + bsrcz[c])/Vc) : 0;
    }
}


//- phiHbyA = flux(HbyA) + interpolate(rAU)*ddtCorr(U, phi) and the
//  interpolate(rAU) used by the pressure Laplacian
//  (constrainHbyA, EulerDdtScheme::fvcDdtPhiCorr, ddtScheme::fvcDdtPhiCoeff)
__global__ void phiHbyAKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ bCells,
    const int* __restrict__ UType,
    const double* __restrict__ w,
    const double* __restrict__ Sf,
    const double* __restrict__ Hx,
    const double* __restrict__ Hy,
    const double* __restrict__ Hz,
    const double* __restrict__ Ubx,
    const double* __restrict__ Uby,
    const double* __restrict__ Ubz,
    const double* __restrict__ U0x,
    const double* __restrict__ U0y,
    const double* __restrict__ U0z,
    const double* __restrict__ phi0,
    const double* __restrict__ rAU,
    const double rDeltaT,
    double* __restrict__ phiHbyA,
    double* __restrict__ rAUf
)
{
    GRID_STRIDE(f, nAll)
    {
        const double Sx = Sf[3*f], Sy = Sf[3*f + 1], Sz = Sf[3*f + 2];

        if (f < nf)
        {
            const int o = own[f];
            const int nb = nei[f];
            const double wf = w[f];

            const double flux =
                Sx*(wf*(Hx[o] - Hx[nb]) + Hx[nb])
              + Sy*(wf*(Hy[o] - Hy[nb]) + Hy[nb])
              + Sz*(wf*(Hz[o] - Hz[nb]) + Hz[nb]);

            const double phiCorr =
                phi0[f]
              - (
                    Sx*(wf*(U0x[o] - U0x[nb]) + U0x[nb])
                  + Sy*(wf*(U0y[o] - U0y[nb]) + U0y[nb])
                  + Sz*(wf*(U0z[o] - U0z[nb]) + U0z[nb])
                );

            const double coeff =
                1.0 - fmin(fabs(phiCorr)/(fabs(phi0[f]) + small), 1.0);

            const double rAf = wf*(rAU[o] - rAU[nb]) + rAU[nb];

            phiHbyA[f] = flux + rAf*((coeff*rDeltaT)*phiCorr);
            rAUf[f] = rAf;
        }
        else
        {
            // The ddtCorr coupling coefficient is 0 on the boundary
            const int b = f - nf;
            const int c = bCells[b];

            double hx, hy, hz;

            if (UType[b] == fixedValue)
            {
                hx = Ubx[b];
                hy = Uby[b];
                hz = Ubz[b];
            }
            else
            {
                hx = Hx[c];
                hy = Hy[c];
                hz = Hz[c];
            }

            phiHbyA[f] = Sx*hx + Sy*hy + Sz*hz;
            rAUf[f] = rAU[c];
        }
    }
}


//- Boundary in- and outflow sums of adjustPhi
__global__ void adjustSumsKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ UType,
    const double* __restrict__ phi,
    double* __restrict__ sums
)
{
    double massIn = 0, fixedOut = 0, adjustableOut = 0;

    GRID_STRIDE(b, nb)
    {
        const double p = phi[nf + b];

        if (p < 0)
        {
            massIn -= p;
        }
        else if (UType[b] == fixedValue)
        {
            fixedOut += p;
        }
        else
        {
            adjustableOut += p;
        }
    }

    blockSum(massIn, sums);
    blockSum(fixedOut, sums + 1);
    blockSum(adjustableOut, sums + 2);
}


__global__ void sumMagKernel
(
    const int n,
    const double* __restrict__ v,
    double* __restrict__ sum
)
{
    double s = 0;
    GRID_STRIDE(i, n)
    {
        s += fabs(v[i]);
    }
    blockSum(s, sum);
}


__global__ void scaleOutflowKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ UType,
    const double massCorr,
    double* __restrict__ phi
)
{
    GRID_STRIDE(b, nb)
    {
        if (UType[b] != fixedValue && phi[nf + b] > 0)
        {
            phi[nf + b] *= massCorr;
        }
    }
}


//- Upper coefficients of laplacian(rAU, p)
__global__ void pressureFaceKernel
(
    const int nf,
    const double* __restrict__ rAUf,
    const double* __restrict__ magSf,
    const double* __restrict__ nonOrthDC,
    double* __restrict__ upper
)
{
    GRID_STRIDE(f, nf)
    {
        upper[f] = nonOrthDC[f]*(rAUf[f]*magSf[f]);
    }
}


//- Boundary coefficients of laplacian(rAU, p)
__global__ void pressureBoundaryKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ type,
    const double* __restrict__ rAUf,
    const double* __restrict__ magSf,
    const double* __restrict__ bDC,
    const double* __restrict__ pb,
    double* __restrict__ ic,
    double* __restrict__ bc
)
{
    GRID_STRIDE(b, nb)
    {
        if (type[b] == fixedValue)
        {
            const double gm = rAUf[nf + b]*magSf[nf + b];
            const double dc = bDC[b];
            ic[b] = gm*(-dc);
            bc[b] = -gm*(dc*pb[b]);
        }
        else
        {
            ic[b] = 0;
            bc[b] = 0;
        }
    }
}


//- Diagonal and source of laplacian(rAU, p) == div(phiHbyA) including the
//  reference level (fvMatrix::setReference) and boundary contributions
__global__ void pressureCellKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ upper,
    const double* __restrict__ corr,
    const double* __restrict__ phiHbyA,
    const double* __restrict__ ic,
    const double* __restrict__ bc,
    const int refCell,
    const double refValue,
    double* __restrict__ diagTot,
    double* __restrict__ rhs
)
{
    GRID_STRIDE(c, n)
    {
        double d = 0, sCorr = 0, sDiv = 0, bd = 0, bs = 0;

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);
            const double s = faceSign(code);

            sDiv += s*phiHbyA[f];

            if (f < nf)
            {
                d -= upper[f];
                if (corr) sCorr += s*corr[f];
            }
            else
            {
                bd += ic[f - nf];
                bs += bc[f - nf];
            }
        }

        // laplacian source -V*div(correction), then == V*div(phiHbyA)
        double src = -sCorr + sDiv;

        if (c == refCell)
        {
            src += d*refValue;
            d += d;
        }

        diagTot[c] = d + bd;
        rhs[c] = src + bs;
    }
}


//- phi = phiHbyA - pEqn.flux() (fvMatrix::flux)
__global__ void pressureFluxKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ bCells,
    const double* __restrict__ upper,
    const double* __restrict__ corr,
    const double* __restrict__ p,
    const double* __restrict__ ic,
    const double* __restrict__ bc,
    const double* __restrict__ phiHbyA,
    double* __restrict__ phi
)
{
    GRID_STRIDE(f, nAll)
    {
        double flux;

        if (f < nf)
        {
            // faceH: upper*psi[u] - lower*psi[l]
            flux = upper[f]*p[nei[f]] - upper[f]*p[own[f]];
            if (corr) flux += corr[f];
        }
        else
        {
            const int b = f - nf;
            flux = ic[b]*p[bCells[b]] - bc[b];
        }

        phi[f] = phiHbyA[f] - flux;
    }
}


//- Sums of V*mag(div(phi)) and V*div(phi) (continuityErrs.H)
__global__ void contErrKernel
(
    const int n,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ phi,
    const double* __restrict__ V,
    double* __restrict__ sums
)
{
    double sumMag = 0, sum = 0;

    GRID_STRIDE(c, n)
    {
        double s = 0;
        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            s += faceSign(code)*phi[faceOf(code)];
        }

        const double div = s/V[c];
        sumMag += V[c]*fabs(div);
        sum += V[c]*div;
    }

    blockSum(sumMag, sums);
    blockSum(sum, sums + 1);
}


//- Sum and maximum over cells of surfaceSum(mag(phi))/V (CourantNo.H)
__global__ void courantKernel
(
    const int n,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ phi,
    const double* __restrict__ V,
    double* __restrict__ sum,
    unsigned long long* __restrict__ maxBits
)
{
    double s = 0, m = 0;

    GRID_STRIDE(c, n)
    {
        double sumPhi = 0;
        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            sumPhi += fabs(phi[faceOf(cellFace[k])]);
        }

        s += sumPhi;
        m = fmax(m, sumPhi/V[c]);
    }

    blockSum(s, sum);
    warpMaxBits(m, maxBits);
}


//- U = HbyA - rAU*grad(p)
__global__ void correctUKernel
(
    const int n,
    const double* __restrict__ Hx,
    const double* __restrict__ Hy,
    const double* __restrict__ Hz,
    const double* __restrict__ rAU,
    const double* __restrict__ gx,
    const double* __restrict__ gy,
    const double* __restrict__ gz,
    double* __restrict__ Ux,
    double* __restrict__ Uy,
    double* __restrict__ Uz
)
{
    GRID_STRIDE(c, n)
    {
        Ux[c] = Hx[c] - rAU[c]*gx[c];
        Uy[c] = Hy[c] - rAU[c]*gy[c];
        Uz[c] = Hz[c] - rAU[c]*gz[c];
    }
}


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

struct PisoSystem::Impl
{
    int n = 0;
    int nf = 0;
    int nb = 0;
    int nAll = 0;
    int maxGrid = 1;
    bool valid[3] = {true, true, true};
    double sumV = 0;

    // Addressing
    DevArray<int> own, nei, bCells, cellFacePtr, cellFace, UType, pType;

    // Geometry
    DevArray<double> V, Sf, magSf, w, nonOrthDC, corrVec, bDC;

    // Fields
    DevVector U, Ub, U0;
    DevArray<double> p, pb, phi, phi0;

    // Momentum equation
    DevArray<double> upperU, lowerU, diagTotU, icU, rhs;
    DevVector srcU, bsrcU, bcU, VgradP, corrU, grad;

    // PISO
    DevArray<double> rAU, phiHbyA, rAUf;
    DevVector HbyA;

    // Pressure equation
    DevArray<double> upperP, corrP, icP, bcP, diagTotP, rhsP;

    // Reductions
    DevArray<double> sums;
    DevArray<unsigned long long> maxBits;

    LduSystem UEqn, pEqn;


    int grid(const int size) const
    {
        return std::max(1, std::min((size + blockSize - 1)/blockSize, maxGrid));
    }

    std::vector<double> readSums(const int count) const
    {
        std::vector<double> h(count);
        sums.download(h.data(), count);
        return h;
    }

    //- Gauss linear gradient of v with boundary values vb into grad
    void gradient
    (
        const double* v,
        const double* vb,
        const bool divideV
    )
    {
        gradKernel<<<grid(n), blockSize>>>
        (
            n, nf, cellFacePtr.get(), cellFace.get(), own.get(), nei.get(),
            w.get(), Sf.get(), v, vb, V.get(), divideV,
            grad[0], grad[1], grad[2]
        );
        GPU_CHECK_LAUNCH();
    }

    void zeroGradient(const DevArray<int>& type, const double* v, double* vb)
    {
        if (nb)
        {
            zeroGradientKernel<<<grid(nb), blockSize>>>
            (
                nb, type.get(), bCells.get(), v, vb
            );
            GPU_CHECK_LAUNCH();
        }
    }
};


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

PisoSystem::PisoSystem(const PisoMesh& m)
:
    impl_(new Impl())
{
    Impl& d = *impl_;

    d.n = m.nCells;
    d.nf = m.nInternalFaces;
    d.nb = m.nBoundaryFaces;
    d.nAll = d.nf + d.nb;
    d.maxGrid = std::max(1, 8*deviceSMCount());

    for (int c = 0; c < 3; c++) d.valid[c] = m.validComponents[c];

    // Faces of each cell in increasing face order
    std::vector<int> ptr(d.n + 1, 0);

    for (int f = 0; f < d.nf; f++)
    {
        if
        (
            m.owner[f] < 0 || m.owner[f] >= d.n
         || m.neighbour[f] < 0 || m.neighbour[f] >= d.n
        )
        {
            throw std::runtime_error("Face addressing out of range");
        }
        ptr[m.owner[f] + 1]++;
        ptr[m.neighbour[f] + 1]++;
    }
    for (int b = 0; b < d.nb; b++)
    {
        if (m.boundaryCells[b] < 0 || m.boundaryCells[b] >= d.n)
        {
            throw std::runtime_error("Boundary face addressing out of range");
        }
        ptr[m.boundaryCells[b] + 1]++;
    }
    for (int c = 0; c < d.n; c++) ptr[c + 1] += ptr[c];

    std::vector<int> faces(ptr[d.n]);
    {
        std::vector<int> fill(ptr.begin(), ptr.end() - 1);
        for (int f = 0; f < d.nf; f++)
        {
            faces[fill[m.owner[f]]++] = f;
            faces[fill[m.neighbour[f]]++] = ~f;
        }
        for (int b = 0; b < d.nb; b++)
        {
            faces[fill[m.boundaryCells[b]]++] = d.nf + b;
        }
    }

    // Faces sharing the same cells are already in increasing order apart
    // from the internal/boundary interleaving: sort each cell by face index
    for (int c = 0; c < d.n; c++)
    {
        std::sort
        (
            faces.begin() + ptr[c],
            faces.begin() + ptr[c + 1],
            [](const int a, const int b)
            {
                return (a >= 0 ? a : ~a) < (b >= 0 ? b : ~b);
            }
        );
    }

    d.cellFacePtr.upload(ptr);
    d.cellFace.upload(faces);

    d.own.upload(m.owner, d.nf);
    d.nei.upload(m.neighbour, d.nf);
    d.bCells.upload(m.boundaryCells, d.nb);

    std::vector<int> UType(d.nb), pType(d.nb);
    for (int b = 0; b < d.nb; b++)
    {
        UType[b] = static_cast<int>(m.UType[b]);
        pType[b] = static_cast<int>(m.pType[b]);
    }
    d.UType.upload(UType);
    d.pType.upload(pType);

    d.V.upload(m.V, d.n);
    d.Sf.upload(m.Sf, 3*std::size_t(d.nAll));
    d.magSf.upload(m.magSf, d.nAll);
    d.w.upload(m.weights, d.nf);
    d.nonOrthDC.upload(m.nonOrthDeltaCoeffs, d.nAll);
    d.corrVec.upload(m.nonOrthCorrectionVectors, 3*std::size_t(d.nf));
    d.bDC.upload(m.boundaryDeltaCoeffs, d.nb);

    d.sumV = 0;
    for (int c = 0; c < d.n; c++) d.sumV += m.V[c];

    d.U.resize(d.n);
    d.U0.resize(d.n);
    d.Ub.resize(d.nb);
    d.p.resize(d.n);
    d.pb.resize(d.nb);
    d.phi.resize(d.nAll);
    d.phi0.resize(d.nAll);

    d.upperU.resize(d.nf);
    d.lowerU.resize(d.nf);
    d.diagTotU.resize(d.n);
    d.icU.resize(d.nb);
    d.rhs.resize(d.n);
    d.srcU.resize(d.n);
    d.bsrcU.resize(d.n);
    d.bcU.resize(d.nb);
    d.VgradP.resize(d.n);
    d.corrU.resize(d.nf);
    d.grad.resize(d.n);

    d.rAU.resize(d.n);
    d.phiHbyA.resize(d.nAll);
    d.rAUf.resize(d.nAll);
    d.HbyA.resize(d.n);

    d.upperP.resize(d.nf);
    d.corrP.resize(d.nf);
    d.icP.resize(d.nb);
    d.bcP.resize(d.nb);
    d.diagTotP.resize(d.n);
    d.rhsP.resize(d.n);

    d.sums.resize(8);
    d.maxBits.resize(1);

    d.UEqn.setAddressing(d.n, d.nf, m.owner, m.neighbour);
    d.pEqn.setAddressing(d.n, d.nf, m.owner, m.neighbour);
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

PisoSystem::~PisoSystem()
{
    delete impl_;
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void PisoSystem::setFields
(
    const double* U,
    const double* Ub,
    const double* p,
    const double* pb,
    const double* phi
)
{
    Impl& d = *impl_;

    std::vector<double> c(std::max(d.n, d.nb));

    for (int dir = 0; dir < 3; dir++)
    {
        for (int i = 0; i < d.n; i++) c[i] = U[3*i + dir];
        d.U.c[dir].upload(c.data(), d.n);

        for (int b = 0; b < d.nb; b++) c[b] = Ub[3*b + dir];
        d.Ub.c[dir].upload(c.data(), d.nb);
    }

    d.p.upload(p, d.n);
    d.pb.upload(pb, d.nb);
    d.phi.upload(phi, d.nAll);
}


void PisoSystem::getFields
(
    double* U,
    double* Ub,
    double* p,
    double* pb,
    double* phi
) const
{
    const Impl& d = *impl_;

    std::vector<double> c(std::max(d.n, d.nb));

    for (int dir = 0; dir < 3; dir++)
    {
        d.U.c[dir].download(c.data(), d.n);
        for (int i = 0; i < d.n; i++) U[3*i + dir] = c[i];

        d.Ub.c[dir].download(c.data(), d.nb);
        for (int b = 0; b < d.nb; b++) Ub[3*b + dir] = c[b];
    }

    d.p.download(p, d.n);
    d.pb.download(pb, d.nb);
    d.phi.download(phi, d.nAll);
}


void PisoSystem::storeOldTime()
{
    Impl& d = *impl_;
    d.U0.copy(d.U);
    d.phi0.copy(d.phi);
}


void PisoSystem::courantNumber(const double deltaT, double& mean, double& max)
{
    Impl& d = *impl_;

    d.sums.zero();
    d.maxBits.zero();

    courantKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.cellFacePtr.get(), d.cellFace.get(), d.phi.get(), d.V.get(),
        d.sums.get(), d.maxBits.get()
    );
    GPU_CHECK_LAUNCH();

    const double sumPhi = d.readSums(1)[0];

    unsigned long long bits = 0;
    d.maxBits.download(&bits, 1);
    double maxPhiByV = 0;
    std::memcpy(&maxPhiByV, &bits, sizeof(double));

    max = 0.5*maxPhiByV*deltaT;
    mean = 0.5*(sumPhi/d.sumV)*deltaT;
}


void PisoSystem::assembleMomentum
(
    const double deltaT,
    const double nu,
    const bool corrected
)
{
    Impl& d = *impl_;
    const double rDeltaT = 1.0/deltaT;

    if (d.nf)
    {
        momentumFaceKernel<<<d.grid(d.nf), blockSize>>>
        (
            d.nf, d.w.get(), d.phi.get(), d.magSf.get(), d.nonOrthDC.get(),
            nu, d.upperU.get(), d.lowerU.get()
        );
        GPU_CHECK_LAUNCH();
    }

    if (corrected && d.nf)
    {
        for (int dir = 0; dir < 3; dir++)
        {
            d.gradient(d.U[dir], d.Ub[dir], true);

            corrFluxKernel<<<d.grid(d.nf), blockSize>>>
            (
                d.nf, d.own.get(), d.nei.get(), d.w.get(), d.corrVec.get(),
                d.magSf.get(), nullptr, nu,
                d.grad[0], d.grad[1], d.grad[2], d.corrU[dir]
            );
            GPU_CHECK_LAUNCH();
        }
    }

    if (d.nb)
    {
        momentumBoundaryKernel<<<d.grid(d.nb), blockSize>>>
        (
            d.nb, d.nf, d.UType.get(), d.phi.get(), d.magSf.get(),
            d.bDC.get(), nu, d.Ub[0], d.Ub[1], d.Ub[2],
            d.icU.get(), d.bcU[0], d.bcU[1], d.bcU[2]
        );
        GPU_CHECK_LAUNCH();
    }

    const bool corr = corrected && d.nf;

    momentumCellKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.nf, d.cellFacePtr.get(), d.cellFace.get(),
        d.upperU.get(), d.lowerU.get(),
        corr ? d.corrU[0] : nullptr,
        corr ? d.corrU[1] : nullptr,
        corr ? d.corrU[2] : nullptr,
        d.icU.get(), d.bcU[0], d.bcU[1], d.bcU[2],
        d.V.get(), d.U0[0], d.U0[1], d.U0[2], rDeltaT,
        d.diagTotU.get(), d.srcU[0], d.srcU[1], d.srcU[2],
        d.bsrcU[0], d.bsrcU[1], d.bsrcU[2]
    );
    GPU_CHECK_LAUNCH();

    // V*grad(p) of the momentum predictor source
    gradKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.nf, d.cellFacePtr.get(), d.cellFace.get(), d.own.get(),
        d.nei.get(), d.w.get(), d.Sf.get(), d.p.get(), d.pb.get(), d.V.get(),
        false, d.VgradP[0], d.VgradP[1], d.VgradP[2]
    );
    GPU_CHECK_LAUNCH();

    d.UEqn.setCoeffs
    (
        d.diagTotU.get(), d.upperU.get(), d.lowerU.get(), true
    );
}


Result PisoSystem::solveMomentum(const int cmpt, const Controls& controls)
{
    Impl& d = *impl_;

    momentumRhsKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.srcU[cmpt], d.bsrcU[cmpt], d.VgradP[cmpt], d.rhs.get()
    );
    GPU_CHECK_LAUNCH();

    return d.UEqn.solve
    (
        Method::PBiCGStab, d.U[cmpt], d.rhs.get(), controls, true
    );
}


void PisoSystem::correctVelocityBoundary()
{
    Impl& d = *impl_;
    for (int dir = 0; dir < 3; dir++)
    {
        d.zeroGradient(d.UType, d.U[dir], d.Ub[dir]);
    }
}


void PisoSystem::predictFlux(const double deltaT)
{
    Impl& d = *impl_;

    HbyAKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.nf, d.cellFacePtr.get(), d.cellFace.get(), d.own.get(),
        d.nei.get(), d.upperU.get(), d.lowerU.get(),
        d.U[0], d.U[1], d.U[2],
        d.srcU[0], d.srcU[1], d.srcU[2],
        d.bsrcU[0], d.bsrcU[1], d.bsrcU[2],
        d.diagTotU.get(), d.V.get(), d.valid[0], d.valid[1], d.valid[2],
        d.rAU.get(), d.HbyA[0], d.HbyA[1], d.HbyA[2]
    );
    GPU_CHECK_LAUNCH();

    phiHbyAKernel<<<d.grid(d.nAll), blockSize>>>
    (
        d.nAll, d.nf, d.own.get(), d.nei.get(), d.bCells.get(),
        d.UType.get(), d.w.get(), d.Sf.get(),
        d.HbyA[0], d.HbyA[1], d.HbyA[2],
        d.Ub[0], d.Ub[1], d.Ub[2],
        d.U0[0], d.U0[1], d.U0[2],
        d.phi0.get(), d.rAU.get(), 1.0/deltaT,
        d.phiHbyA.get(), d.rAUf.get()
    );
    GPU_CHECK_LAUNCH();
}


void PisoSystem::adjustFlux()
{
    Impl& d = *impl_;

    d.sums.zero();

    if (d.nb)
    {
        adjustSumsKernel<<<d.grid(d.nb), blockSize>>>
        (
            d.nb, d.nf, d.UType.get(), d.phiHbyA.get(), d.sums.get()
        );
    }

    sumMagKernel<<<d.grid(d.nf), blockSize>>>
    (
        d.nf, d.phiHbyA.get(), d.sums.get() + 3
    );
    GPU_CHECK_LAUNCH();

    const std::vector<double> s = d.readSums(4);
    const double massIn = s[0];
    const double fixedMassOut = s[1];
    const double adjustableMassOut = s[2];
    const double totalFlux = vSmall + s[3];

    double massCorr = 1.0;
    const double magAdjustableMassOut = std::abs(adjustableMassOut);

    if
    (
        magAdjustableMassOut > vSmall
     && magAdjustableMassOut/totalFlux > small
    )
    {
        massCorr = (massIn - fixedMassOut)/adjustableMassOut;
    }
    else if (std::abs(fixedMassOut - massIn)/totalFlux > 1e-8)
    {
        throw std::runtime_error
        (
            "Continuity error cannot be removed by adjusting the outflow."
            " Please check the velocity boundary conditions."
            " Total flux: " + std::to_string(totalFlux)
          + ", specified mass inflow: " + std::to_string(massIn)
          + ", specified mass outflow: " + std::to_string(fixedMassOut)
          + ", adjustable mass outflow: " + std::to_string(adjustableMassOut)
        );
    }

    if (massCorr != 1.0 && d.nb)
    {
        scaleOutflowKernel<<<d.grid(d.nb), blockSize>>>
        (
            d.nb, d.nf, d.UType.get(), massCorr, d.phiHbyA.get()
        );
        GPU_CHECK_LAUNCH();
    }
}


Result PisoSystem::solvePressure
(
    const Controls& controls,
    const bool corrected,
    const bool needReference,
    const int refCell,
    const double refValue,
    const bool finalNonOrth
)
{
    Impl& d = *impl_;

    if (d.nf)
    {
        pressureFaceKernel<<<d.grid(d.nf), blockSize>>>
        (
            d.nf, d.rAUf.get(), d.magSf.get(), d.nonOrthDC.get(),
            d.upperP.get()
        );
        GPU_CHECK_LAUNCH();
    }

    const bool corr = corrected && d.nf;

    if (corr)
    {
        d.gradient(d.p.get(), d.pb.get(), true);

        corrFluxKernel<<<d.grid(d.nf), blockSize>>>
        (
            d.nf, d.own.get(), d.nei.get(), d.w.get(), d.corrVec.get(),
            d.magSf.get(), d.rAUf.get(), 0,
            d.grad[0], d.grad[1], d.grad[2], d.corrP.get()
        );
        GPU_CHECK_LAUNCH();
    }

    if (d.nb)
    {
        pressureBoundaryKernel<<<d.grid(d.nb), blockSize>>>
        (
            d.nb, d.nf, d.pType.get(), d.rAUf.get(), d.magSf.get(),
            d.bDC.get(), d.pb.get(), d.icP.get(), d.bcP.get()
        );
        GPU_CHECK_LAUNCH();
    }

    pressureCellKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.nf, d.cellFacePtr.get(), d.cellFace.get(), d.upperP.get(),
        corr ? d.corrP.get() : nullptr, d.phiHbyA.get(),
        d.icP.get(), d.bcP.get(),
        needReference ? refCell : -1, refValue,
        d.diagTotP.get(), d.rhsP.get()
    );
    GPU_CHECK_LAUNCH();

    d.pEqn.setCoeffs(d.diagTotP.get(), d.upperP.get(), nullptr, true);

    const Result res = d.pEqn.solve
    (
        Method::PCG, d.p.get(), d.rhsP.get(), controls, true
    );

    d.zeroGradient(d.pType, d.p.get(), d.pb.get());

    if (finalNonOrth)
    {
        pressureFluxKernel<<<d.grid(d.nAll), blockSize>>>
        (
            d.nAll, d.nf, d.own.get(), d.nei.get(), d.bCells.get(),
            d.upperP.get(), corr ? d.corrP.get() : nullptr, d.p.get(),
            d.icP.get(), d.bcP.get(), d.phiHbyA.get(), d.phi.get()
        );
        GPU_CHECK_LAUNCH();
    }

    return res;
}


void PisoSystem::continuityErrors
(
    const double deltaT,
    double& sumLocal,
    double& global
)
{
    Impl& d = *impl_;

    d.sums.zero();

    contErrKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.cellFacePtr.get(), d.cellFace.get(), d.phi.get(), d.V.get(),
        d.sums.get()
    );
    GPU_CHECK_LAUNCH();

    const std::vector<double> s = d.readSums(2);

    sumLocal = deltaT*(s[0]/d.sumV);
    global = deltaT*(s[1]/d.sumV);
}


void PisoSystem::correctVelocity()
{
    Impl& d = *impl_;

    d.gradient(d.p.get(), d.pb.get(), true);

    correctUKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.HbyA[0], d.HbyA[1], d.HbyA[2], d.rAU.get(),
        d.grad[0], d.grad[1], d.grad[2], d.U[0], d.U[1], d.U[2]
    );
    GPU_CHECK_LAUNCH();

    correctVelocityBoundary();
}

} // End namespace gpuLinearSolvers


// ************************************************************************* //
