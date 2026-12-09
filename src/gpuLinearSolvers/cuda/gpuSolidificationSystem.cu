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

#include "gpuSolidificationSystem.H"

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

constexpr int bcFixedValue = static_cast<int>(EnergyBc::fixedValue);
constexpr int bcZeroGradient = static_cast<int>(EnergyBc::zeroGradient);
constexpr int bcCoupled = static_cast<int>(EnergyBc::coupled);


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

__device__ inline void atomicMaxDouble(double* addr, const double v)
{
    unsigned long long* p = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *p;

    while (v > __longlong_as_double(static_cast<long long>(old)))
    {
        const unsigned long long assumed = old;
        old = atomicCAS
        (
            p,
            assumed,
            static_cast<unsigned long long>(__double_as_longlong(v))
        );
        if (old == assumed) break;
    }
}


__device__ inline void atomicMinDouble(double* addr, const double v)
{
    unsigned long long* p = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *p;

    while (v < __longlong_as_double(static_cast<long long>(old)))
    {
        const unsigned long long assumed = old;
        old = atomicCAS
        (
            p,
            assumed,
            static_cast<unsigned long long>(__double_as_longlong(v))
        );
        if (old == assumed) break;
    }
}


__device__ inline double warpMax(double v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        v = fmax(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}


__device__ inline double warpMin(double v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        v = fmin(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}


//- Reduce v over the warp and atomically combine into *out by lane 0.
//  Must be called by all threads of the warp.
__device__ inline void reduceMax(const double v, double* out)
{
    const double m = warpMax(v);
    if ((threadIdx.x & 31) == 0) atomicMaxDouble(out, m);
}


__device__ inline void reduceMin(const double v, double* out)
{
    const double m = warpMin(v);
    if ((threadIdx.x & 31) == 0) atomicMinDouble(out, m);
}


__global__ void initMinMaxKernel(const int n, double* r)
{
    // Even slots: max (initialised to -inf), odd slots: min (+inf)
    GRID_STRIDE(i, n)
    {
        r[i] = (i % 2 == 0) ? -INFINITY : INFINITY;
    }
}


// * * * * * * * * * * * * * * * * Face access * * * * * * * * * * * * * * * //

// The faces of each cell are listed in cellFace in increasing face order:
//     f >= 0: face f with the cell on the owner side (or a boundary face,
//             f >= nf, boundary face f - nf)
//     ~f < 0: internal face f with the cell on the neighbour side

__device__ inline int faceOf(const int code)
{
    return code >= 0 ? code : ~code;
}


// OpenFOAM's min and max of two scalars
__device__ inline double foamMin(const double a, const double b)
{
    return a < b ? a : b;
}


__device__ inline double foamMax(const double a, const double b)
{
    return a > b ? a : b;
}


//- Function1s::Table::value with linear interpolation and clamped bounds
//  (linearInterpolationWeights::valueWeights with findLower)
__device__ inline double tableValue
(
    const int n,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const double t
)
{
    // findLower: largest i with x[i] < t, or -1
    int low = 0;
    int high = n - 1;
    while (high - low > 1)
    {
        const int mid = (low + high)/2;
        if (x[mid] < t) low = mid;
        else high = mid;
    }

    int i;
    if (x[high] < t) i = high;
    else if (x[low] < t) i = low;
    else i = -1;

    double r = 0;

    if (i == -1)
    {
        r += 1.0*y[0];
    }
    else if (i == n - 1)
    {
        r += 1.0*y[n - 1];
    }
    else
    {
        const double f = (t - x[i])/(x[i + 1] - x[i]);
        r += (1 - f)*y[i];
        r += f*y[i + 1];
    }

    return r;
}


//- fs(T) = max(0, min(1, table(T)))
__device__ inline double solidFraction
(
    const int n,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const double T
)
{
    return foamMax(0.0, foamMin(1.0, tableValue(n, x, y, T)));
}


// * * * * * * * * * * * * * * * * Fluid kernels * * * * * * * * * * * * * * //

//- coupledTemperature refValue from the neighbour cell temperatures:
//  (sumKappaTByDelta + sumq)/sumKappaByDelta with sumq = 0
__global__ void coupledRefValueKernel
(
    const int nb,
    const int* __restrict__ type,
    const int* __restrict__ nbrCell,
    const double* __restrict__ kdN,
    const double* __restrict__ Tnbr,
    double* __restrict__ refValue
)
{
    GRID_STRIDE(b, nb)
    {
        if (type[b] == bcCoupled)
        {
            const double k = kdN[b];
            refValue[b] = ((k*Tnbr[nbrCell[b]]) + 0.0)/k;
        }
    }
}


//- Boundary coefficients of
//  ddt(C, T) + div(0, T) - Sp(0, T) - laplacian(kappaEff, T) + Sp(Kint, T)
//  (zero contributions of the flux terms omitted)
__global__ void fluidBoundaryKernel
(
    const int nb,
    const int* __restrict__ type,
    const double* __restrict__ gammaB,
    const double* __restrict__ dcB,
    const double* __restrict__ Tb,
    const double* __restrict__ vf,
    const double* __restrict__ refValue,
    double* __restrict__ ic,
    double* __restrict__ bc
)
{
    GRID_STRIDE(b, nb)
    {
        const double pG = gammaB[b];
        const double dc = dcB[b];

        switch (type[b])
        {
            case bcFixedValue:
            {
                // -(pG*(-dc)), -((-pG)*(dc*Tb))
                ic[b] = pG*dc;
                bc[b] = pG*(dc*Tb[b]);
                break;
            }
            case bcCoupled:
            {
                // mixed: gradientInternalCoeffs -vf*dc,
                // gradientBoundaryCoeffs vf*dc*refValue + (1 - vf)*refGrad
                const double v = vf[b];
                ic[b] = pG*(v*dc);
                bc[b] = pG*((v*dc)*refValue[b] + (1.0 - v)*0.0);
                break;
            }
            default:
            {
                ic[b] = 0;
                bc[b] = 0;
            }
        }
    }
}


//- Diagonal and source of the phase temperature equation including the
//  latent heat (phase 0), fvMatrix::relax and the boundary diagonal and
//  source of fvMatrix::solve
__global__ void fluidAssembleKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ V,
    const double* __restrict__ C,
    const double* __restrict__ T0,
    const double* __restrict__ lapDiag,
    const double* __restrict__ lapUpper,
    const double* __restrict__ KintV,
    const double* __restrict__ Kint,
    const double* __restrict__ Tother,
    const double* __restrict__ ic,
    const double* __restrict__ bc,
    const double* __restrict__ psi,
    const double rDeltaT,
    const double relax,
    // Latent heat (w == nullptr: none)
    const double* __restrict__ w,
    const double* __restrict__ fsOld,
    const int nTable,
    const double* __restrict__ tX,
    const double* __restrict__ tY,
    const double dTslope,
    const double rhoLbyDt,
    double* __restrict__ Tstar,
    double* __restrict__ fsStar,
    double* __restrict__ slope,
    double* __restrict__ stats,
    // Result
    double* __restrict__ diagTot,
    double* __restrict__ source
)
{
    double maxSolid = -INFINITY, maxLiquid = -INFINITY;
    double Qmin = INFINITY, Qmax = -INFINITY;

    GRID_STRIDE(c, n)
    {
        const double Vc = V[c];

        // EulerDdtScheme::fvmDdt(rho, vf), C.oldTime() == C
        const double rC = rDeltaT*C[c];
        double D = rC*Vc;
        double S = (rC*T0[c])*Vc;

        // - fvm::laplacian(kappaEff, T): diag -= negSumDiag
        D = D - lapDiag[c];

        // + fvm::Sp(Kint, T)
        D = D + KintV[c];

        // == Kint*Tother
        S = S + Vc*(Kint[c]*Tother[c]);

        if (w)
        {
            // tabulatedSolidificationMelting::addSup, linearised about T
            const double Ti = psi[c];
            const double fS = solidFraction(nTable, tX, tY, Ti);
            const double sl =
                (
                    solidFraction(nTable, tX, tY, Ti + dTslope)
                  - solidFraction(nTable, tX, tY, Ti - dTslope)
                )/(2*dTslope);

            Tstar[c] = Ti;
            fsStar[c] = fS;
            slope[c] = sl;

            const double rw = rhoLbyDt*w[c];
            const double Su = rw*((fS - sl*Ti) - fsOld[c]);
            const double Sp = rw*sl;

            // negate(); eqn += Su; eqn += fvm::Sp(Sp, T); negate()
            S = S + Vc*Su;
            D = D - Vc*Sp;

            maxSolid = fmax(maxSolid, w[c]*fS);
            maxLiquid = fmax(maxLiquid, w[c]*(1 - fS));
            const double Q = rw*(fS - fsOld[c]);
            Qmin = fmin(Qmin, Q);
            Qmax = fmax(Qmax, Q);
        }

        const int k0 = cellFacePtr[c];
        const int k1 = cellFacePtr[c + 1];

        if (relax > 0)
        {
            // fvMatrix::relax(alpha)
            const double D0 = D;

            // lduMatrix::sumMagOffDiag, off-diagonal = -lapUpper
            double sumOff = 0;
            for (int k = k0; k < k1; k++)
            {
                const int f = faceOf(cellFace[k]);
                if (f < nf) sumOff += fabs(-lapUpper[f]);
            }

            for (int k = k0; k < k1; k++)
            {
                const int f = faceOf(cellFace[k]);
                if (f >= nf) D += fabs(ic[f - nf]);
            }

            D = foamMax(fabs(D), sumOff);
            D /= relax;

            for (int k = k0; k < k1; k++)
            {
                const int f = faceOf(cellFace[k]);
                if (f >= nf) D -= ic[f - nf];
            }

            S += (D - D0)*psi[c];
        }

        // fvMatrix::solve: addBoundaryDiag, addBoundarySource
        double dTot = D;
        double sTot = S;
        for (int k = k0; k < k1; k++)
        {
            const int f = faceOf(cellFace[k]);
            if (f >= nf)
            {
                dTot += ic[f - nf];
                sTot += bc[f - nf];
            }
        }

        diagTot[c] = dTot;
        source[c] = sTot;
    }

    if (w)
    {
        reduceMax(maxSolid, stats);
        reduceMax(maxLiquid, stats + 2);
        reduceMin(Qmin, stats + 5);
        reduceMax(Qmax, stats + 4);
    }
}


//- Evaluate the boundary values of a phase temperature
//  (mixed: vf*refValue + (1 - vf)*(Tc + refGrad/deltaCoeffs))
__global__ void fluidEvaluateKernel
(
    const int nb,
    const int* __restrict__ type,
    const int* __restrict__ bCells,
    const double* __restrict__ dcB,
    const double* __restrict__ vf,
    const double* __restrict__ refValue,
    const double* __restrict__ T,
    double* __restrict__ Tb
)
{
    GRID_STRIDE(b, nb)
    {
        switch (type[b])
        {
            case bcZeroGradient:
            {
                Tb[b] = T[bCells[b]];
                break;
            }
            case bcCoupled:
            {
                const double v = vf[b];
                Tb[b] =
                    v*refValue[b]
                  + (1.0 - v)*(T[bCells[b]] + 0.0/dcB[b]);
                break;
            }
            default:
            {}
        }
    }
}


//- Minimum of the cell and boundary values below the lower bound of the
//  bound fvConstraint: sets flag
__global__ void boundCheckKernel
(
    const int n,
    const int nb,
    const double* __restrict__ T,
    const double* __restrict__ Tb,
    const double lowerBound,
    int* __restrict__ flag
)
{
    bool below = false;

    GRID_STRIDE(i, n + nb)
    {
        const double v = i < n ? T[i] : Tb[i - n];
        if (v < lowerBound) below = true;
    }

    if (below) atomicOr(flag, 1);
}


//- Phase temperature fix-ups of cells (almost) free of a phase
__global__ void fixupKernel
(
    const int n,
    const unsigned char* __restrict__ mask,
    double* __restrict__ T1,
    double* __restrict__ T2
)
{
    GRID_STRIDE(c, n)
    {
        const unsigned char m = mask[c];
        if (m & 1) T1[c] = T2[c];
        if (m & 2) T2[c] = T1[c];
    }
}


__global__ void minMaxKernel
(
    const int n,
    const double* __restrict__ T1,
    const double* __restrict__ T2,
    double* __restrict__ r
)
{
    double max1 = -INFINITY, min1 = INFINITY;
    double max2 = -INFINITY, min2 = INFINITY;

    GRID_STRIDE(c, n)
    {
        max1 = fmax(max1, T1[c]);
        min1 = fmin(min1, T1[c]);
        max2 = fmax(max2, T2[c]);
        min2 = fmin(min2, T2[c]);
    }

    reduceMax(max1, r);
    reduceMin(min1, r + 1);
    reduceMax(max2, r + 2);
    reduceMin(min2, r + 3);
}


//- Start of a time step: tabulatedSolidificationMelting::update at a new
//  time index (fsOld = linearised fs of the last solve at the current T,
//  or fs(T) at the first call)
__global__ void latentNewTimeKernel
(
    const int n,
    const bool init,
    const bool starsValid,
    const int nTable,
    const double* __restrict__ tX,
    const double* __restrict__ tY,
    const double* __restrict__ T,
    const double* __restrict__ Tstar,
    const double* __restrict__ fsStar,
    const double* __restrict__ slope,
    double* __restrict__ fsOld
)
{
    GRID_STRIDE(c, n)
    {
        if (init)
        {
            fsOld[c] = solidFraction(nTable, tX, tY, T[c]);
        }
        else if (starsValid)
        {
            fsOld[c] = foamMax
            (
                0.0,
                foamMin(1.0, fsStar[c] + slope[c]*(T[c] - Tstar[c]))
            );
        }
    }
}


__global__ void solidFractionKernel
(
    const int n,
    const int nTable,
    const double* __restrict__ tX,
    const double* __restrict__ tY,
    const double* __restrict__ w,
    const double* __restrict__ T,
    double* __restrict__ alphaSolid,
    double* __restrict__ alphaLiquid
)
{
    GRID_STRIDE(c, n)
    {
        const double f = solidFraction(nTable, tX, tY, T[c]);
        alphaSolid[c] = w[c]*f;
        alphaLiquid[c] = w[c]*(1 - f);
    }
}


// * * * * * * * * * * * * * * * * Solid kernels * * * * * * * * * * * * * * //

//- Boundary update at the construction of the energy equation:
//  mixedEnergy (coupledTemperature T updated from the fluid T and
//  evaluated, e coefficients) and fixedEnergy (e = Cv*T)
__global__ void solidBoundaryKernel
(
    const int nb,
    const int* __restrict__ type,
    const int* __restrict__ bCells,
    const int* __restrict__ nbrCell,
    const double* __restrict__ kdN,
    const double* __restrict__ vf,
    const double* __restrict__ dcB,
    const double* __restrict__ CvB,
    const double* __restrict__ Tnbr,
    const double* __restrict__ Ts,
    double* __restrict__ Tsb,
    double* __restrict__ esb,
    double* __restrict__ refValueT,
    double* __restrict__ refValueE
)
{
    GRID_STRIDE(b, nb)
    {
        if (type[b] == bcCoupled)
        {
            const double k = kdN[b];
            const double rv = ((k*Tnbr[nbrCell[b]]) + 0.0)/k;
            const double v = vf[b];

            refValueT[b] = rv;
            Tsb[b] = v*rv + (1.0 - v)*(Ts[bCells[b]] + 0.0/dcB[b]);
            refValueE[b] = CvB[b]*rv;
        }
        else
        {
            esb[b] = CvB[b]*Tsb[b];
        }
    }
}


//- Diagonal and source of
//  ddt(rho, e) - fvc::laplacian(kappa, T)
//  - correction(fvm::laplacian(kappa/Cv, e)),
//  fvMatrix::relax and the boundary diagonal and source of fvMatrix::solve
__global__ void solidAssembleKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ type,
    const double* __restrict__ V,
    const double* __restrict__ rho,
    const double* __restrict__ e0,
    const double* __restrict__ e,
    const double* __restrict__ esb,
    const double* __restrict__ Ts,
    const double* __restrict__ Tsb,
    const double* __restrict__ refValueT,
    const double* __restrict__ refValueE,
    const double* __restrict__ vf,
    const double* __restrict__ dcB,
    const double* __restrict__ kappaF,
    const double* __restrict__ magSf,
    const double* __restrict__ dcI,
    const double* __restrict__ uE,
    const double* __restrict__ Dm,
    const double* __restrict__ gammaB,
    const double rDeltaT,
    const double relax,
    double* __restrict__ diagTot,
    double* __restrict__ source
)
{
    GRID_STRIDE(c, n)
    {
        const double Vc = V[c];
        const int k0 = cellFacePtr[c];
        const int k1 = cellFacePtr[c + 1];

        // fvc::laplacian(kappa, T) = surfaceIntegrate(kappa*snGrad(T)*magSf)
        double lap = 0;
        for (int k = k0; k < k1; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);

            if (f < nf)
            {
                const double s =
                    (kappaF[f]*(dcI[f]*(Ts[nei[f]] - Ts[own[f]])))*magSf[f];

                if (code >= 0) lap += s;
                else lap -= s;
            }
            else
            {
                const int b = f - nf;
                const double dc = dcB[b];
                double snGrad;

                if (type[b] == bcCoupled)
                {
                    const double v = vf[b];
                    snGrad = (v*(refValueT[b] - Ts[c]))*dc + (1.0 - v)*0.0;
                }
                else
                {
                    snGrad = dc*(Tsb[b] - Ts[c]);
                }

                lap += (kappaF[f]*snGrad)*magSf[f];
            }
        }
        const double lapT = lap/Vc;

        // Laplacian of e and its boundary coefficients:
        //   internalCoeffs = gammaB*gradientInternalCoeffs
        //   boundaryCoeffs = -gammaB*gradientBoundaryCoeffs
        // M & e = -((diag + boundaryDiag)*e + H(e) + boundarySource)/V
        double bd = Dm[c];
        for (int k = k0; k < k1; k++)
        {
            const int f = faceOf(cellFace[k]);
            if (f >= nf)
            {
                const int b = f - nf;
                const double pG = gammaB[b];
                bd += type[b] == bcCoupled ? pG*((-vf[b])*dcB[b]) : pG*(-dcB[b]);
            }
        }

        double Mphi = (-bd)*e[c];

        double H = 0;
        for (int k = k0; k < k1; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);
            if (f < nf)
            {
                H -= uE[f]*e[code >= 0 ? nei[f] : own[f]];
            }
        }
        Mphi += H + 0.0;

        for (int k = k0; k < k1; k++)
        {
            const int f = faceOf(cellFace[k]);
            if (f >= nf)
            {
                const int b = f - nf;
                const double mpG = -gammaB[b];
                const double dc = dcB[b];
                Mphi +=
                    type[b] == bcCoupled
                  ? mpG*((vf[b]*dc)*refValueE[b] + (1.0 - vf[b])*0.0)
                  : mpG*(dc*esb[b]);
            }
        }
        Mphi /= -Vc;

        // fvm::ddt(rho, e) + divq(e):
        //   divq = -fvc::laplacian(kappa, T) - correction(M)
        //   correction(M) = M - (M & e), source V*(M & e)
        const double rr = rDeltaT*rho[c];
        double D = rr*Vc + (-Dm[c]);
        double S = (rr*e0[c])*Vc + ((-(Vc*Mphi)) - (Vc*(-lapT)));

        // Boundary coefficients of the energy equation: -internalCoeffs(M),
        // -boundaryCoeffs(M)
        auto icE = [&](const int b)
        {
            const double pG = gammaB[b];
            return -(type[b] == bcCoupled ? pG*((-vf[b])*dcB[b]) : pG*(-dcB[b]));
        };

        auto bcE = [&](const int b)
        {
            const double mpG = -gammaB[b];
            const double dc = dcB[b];
            return
                -(
                    type[b] == bcCoupled
                  ? mpG*((vf[b]*dc)*refValueE[b] + (1.0 - vf[b])*0.0)
                  : mpG*(dc*esb[b])
                );
        };

        if (relax > 0)
        {
            const double D0 = D;

            double sumOff = 0;
            for (int k = k0; k < k1; k++)
            {
                const int f = faceOf(cellFace[k]);
                if (f < nf) sumOff += fabs(-uE[f]);
            }

            for (int k = k0; k < k1; k++)
            {
                const int f = faceOf(cellFace[k]);
                if (f >= nf) D += fabs(icE(f - nf));
            }

            D = foamMax(fabs(D), sumOff);
            D /= relax;

            for (int k = k0; k < k1; k++)
            {
                const int f = faceOf(cellFace[k]);
                if (f >= nf) D -= icE(f - nf);
            }

            S += (D - D0)*e[c];
        }

        double dTot = D;
        double sTot = S;
        for (int k = k0; k < k1; k++)
        {
            const int f = faceOf(cellFace[k]);
            if (f >= nf)
            {
                dTot += icE(f - nf);
                sTot += bcE(f - nf);
            }
        }

        diagTot[c] = dTot;
        source[c] = sTot;
    }
}


//- e.correctBoundaryConditions() and thermo.correct(): T = e/Cv
__global__ void solidCorrectKernel
(
    const int n,
    const int nb,
    const int* __restrict__ type,
    const int* __restrict__ bCells,
    const double* __restrict__ vf,
    const double* __restrict__ dcB,
    const double* __restrict__ refValueE,
    const double* __restrict__ Cv,
    const double* __restrict__ CvB,
    const double* __restrict__ e,
    double* __restrict__ esb,
    double* __restrict__ Ts,
    double* __restrict__ Tsb
)
{
    GRID_STRIDE(i, n + nb)
    {
        if (i < n)
        {
            Ts[i] = e[i]/Cv[i];
        }
        else
        {
            const int b = i - n;

            if (type[b] == bcCoupled)
            {
                const double v = vf[b];
                esb[b] =
                    v*refValueE[b]
                  + (1.0 - v)*(e[bCells[b]] + 0.0/dcB[b]);
            }

            Tsb[b] = esb[b]/CvB[b];
        }
    }
}


__global__ void negateKernel
(
    const int n,
    const double* __restrict__ a,
    double* __restrict__ r
)
{
    GRID_STRIDE(i, n)
    {
        r[i] = -a[i];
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


//- Region mesh on the GPU with the cell-face gather addressing
struct DevMesh
{
    int n = 0;
    int nf = 0;
    int nb = 0;

    DevArray<int> own, nei, bCells, cellFacePtr, cellFace;
    DevArray<double> V, dcB;

    void set(const EnergyMesh& m)
    {
        n = m.nCells;
        nf = m.nInternalFaces;
        nb = m.nBoundaryFaces;

        std::vector<int> ptr(n + 1, 0);

        for (int f = 0; f < nf; f++)
        {
            if
            (
                m.owner[f] < 0 || m.owner[f] >= n
             || m.neighbour[f] < 0 || m.neighbour[f] >= n
            )
            {
                throw std::runtime_error("Face addressing out of range");
            }
            ptr[m.owner[f] + 1]++;
            ptr[m.neighbour[f] + 1]++;
        }
        for (int b = 0; b < nb; b++)
        {
            if (m.boundaryCells[b] < 0 || m.boundaryCells[b] >= n)
            {
                throw std::runtime_error
                (
                    "Boundary face addressing out of range"
                );
            }
            ptr[m.boundaryCells[b] + 1]++;
        }
        for (int c = 0; c < n; c++) ptr[c + 1] += ptr[c];

        std::vector<int> faces(ptr[n]);
        {
            std::vector<int> fill(ptr.begin(), ptr.end() - 1);
            for (int f = 0; f < nf; f++)
            {
                faces[fill[m.owner[f]]++] = f;
                faces[fill[m.neighbour[f]]++] = ~f;
            }
            for (int b = 0; b < nb; b++)
            {
                faces[fill[m.boundaryCells[b]]++] = nf + b;
            }
        }

        // Increasing face order within each cell: the order in which
        // OpenFOAM's face loops (negSumDiag, H, sumMagOffDiag,
        // surfaceIntegrate, addBoundaryDiag, ...) accumulate into the cell
        for (int c = 0; c < n; c++)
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

        cellFacePtr.upload(ptr);
        cellFace.upload(faces);

        own.upload(m.owner, nf);
        nei.upload(m.neighbour, nf);
        bCells.upload(m.boundaryCells, nb);
        V.upload(m.V, n);
        dcB.upload(m.boundaryDeltaCoeffs, nb);
    }
};


std::vector<int> bcTypes(const EnergyBc* t, const int nb)
{
    std::vector<int> r(nb);
    for (int b = 0; b < nb; b++) r[b] = static_cast<int>(t[b]);
    return r;
}

} // End anonymous namespace


// * * * * * * * * * * * * * * * * * * Impl  * * * * * * * * * * * * * * * * //

struct SolidificationSystem::Impl
{
    int maxGrid = 1;

    // Fluid
    DevMesh fm;
    DevArray<int> fType[2];
    DevArray<double> C[2], lapUpper[2], negUpper[2], lapDiag[2], gammaB[2];
    DevArray<double> KintV, Kint;
    DevArray<unsigned char> fixMask;
    DevArray<double> fVf, fKdN;
    DevArray<int> fNbrCell;
    double fRelax[2] = {0, 0};
    double fLowerBound[2] = {-1e300, -1e300};

    DevArray<double> T[2], Tb[2], T0[2], refValue1;
    DevArray<double> ic, bc, diagTot, source;

    // Latent heat
    bool latentInit = false;
    bool starsValid = false;
    int nTable = 0;
    double rhoRef = 0, L = 0, dTslope = 0.5;
    DevArray<double> w, tableX, tableY, fsOld, Tstar, fsStar, slope;

    // Solid
    DevMesh sm;
    DevArray<int> sType;
    DevArray<double> rho, Cv, CvB, uE, negUE, Dm, gammaBE, kappaF, magSf, dcI;
    DevArray<double> sVf, sKdN;
    DevArray<int> sNbrCell;
    double sRelax = 0;

    DevArray<double> e, esb, e0, Ts, Tsb, refValueT, refValueE;
    DevArray<double> sDiagTot, sSource;

    // Reductions
    DevArray<double> red;
    DevArray<int> flag;

    double deltaT = 0;

    LduSystem eqn[2], eEqn;


    int grid(const int size) const
    {
        return std::max(1, std::min((size + blockSize - 1)/blockSize, maxGrid));
    }

    void initRed(const int count)
    {
        initMinMaxKernel<<<1, 32>>>(count, red.get());
        GPU_CHECK_LAUNCH();
    }

    void coupledRefValue1()
    {
        if (!fm.nb) return;
        coupledRefValueKernel<<<grid(fm.nb), blockSize>>>
        (
            fm.nb, fType[0].get(), fNbrCell.get(), fKdN.get(), Ts.get(),
            refValue1.get()
        );
        GPU_CHECK_LAUNCH();
    }

    void evaluateFluid(const int k)
    {
        if (!fm.nb) return;
        fluidEvaluateKernel<<<grid(fm.nb), blockSize>>>
        (
            fm.nb, fType[k].get(), fm.bCells.get(), fm.dcB.get(),
            fVf.get(), refValue1.get(), T[k].get(), Tb[k].get()
        );
        GPU_CHECK_LAUNCH();
    }
};


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

SolidificationSystem::SolidificationSystem
(
    const FluidEnergySetup& f,
    const SolidEnergySetup& s
)
:
    impl_(new Impl())
{
    Impl& d = *impl_;

    d.maxGrid = std::max(1, 8*deviceSMCount());

    // Fluid
    d.fm.set(f.mesh);
    const int n = d.fm.n, nf = d.fm.nf, nb = d.fm.nb;

    for (int k = 0; k < 2; k++)
    {
        const std::vector<int> t(bcTypes(f.bc[k], nb));
        if (k == 1)
        {
            for (int b = 0; b < nb; b++)
            {
                if (t[b] == bcCoupled)
                {
                    throw std::runtime_error
                    (
                        "coupledTemperature is only supported for the"
                        " temperature of the first phase"
                    );
                }
            }
        }
        d.fType[k].upload(t);
        d.C[k].upload(f.C[k], n);
        d.lapUpper[k].upload(f.lapUpper[k], nf);
        d.negUpper[k].resize(nf);
        if (nf)
        {
            negateKernel<<<d.grid(nf), blockSize>>>
            (
                nf, d.lapUpper[k].get(), d.negUpper[k].get()
            );
            GPU_CHECK_LAUNCH();
        }
        d.lapDiag[k].upload(f.lapDiag[k], n);
        d.gammaB[k].upload(f.lapGammaB[k], nb);
        d.fRelax[k] = f.relax[k];
        d.fLowerBound[k] = f.lowerBound[k];

        d.T[k].resize(n);
        d.T0[k].resize(n);
        d.Tb[k].resize(nb);

        d.eqn[k].setAddressing(n, nf, f.mesh.owner, f.mesh.neighbour);
    }

    d.fVf.upload(f.coupling.valueFraction, nb);
    d.fKdN.upload(f.coupling.kappaDeltaNbr, nb);
    d.fNbrCell.upload(f.coupling.nbrCell, nb);
    d.refValue1.resize(nb);

    d.KintV.upload(f.KintV, n);
    d.Kint.upload(f.Kint, n);
    d.fixMask.upload(f.fixMask, n);

    d.ic.resize(nb);
    d.bc.resize(nb);
    d.diagTot.resize(n);
    d.source.resize(n);

    if (f.nTable < 1)
    {
        throw std::runtime_error("Empty solid fraction table");
    }
    d.nTable = f.nTable;
    d.rhoRef = f.rhoRef;
    d.L = f.L;
    d.dTslope = f.dTslope;
    d.w.upload(f.w, n);
    d.tableX.upload(f.tableX, f.nTable);
    d.tableY.upload(f.tableY, f.nTable);
    d.fsOld.resize(n);
    d.Tstar.resize(n);
    d.fsStar.resize(n);
    d.slope.resize(n);

    // Solid
    d.sm.set(s.mesh);
    const int ns = d.sm.n, nfs = d.sm.nf, nbs = d.sm.nb;

    d.sType.upload(bcTypes(s.bc, nbs));
    for (int b = 0; b < nbs; b++)
    {
        if (static_cast<int>(s.bc[b]) == bcZeroGradient)
        {
            throw std::runtime_error
            (
                "zeroGradient solid temperature boundaries are not supported"
            );
        }
    }
    d.rho.upload(s.rho, ns);
    d.Cv.upload(s.Cv, ns);
    d.CvB.upload(s.CvB, nbs);
    d.uE.upload(s.lapCorrUpper, nfs);
    d.negUE.resize(nfs);
    if (nfs)
    {
        negateKernel<<<d.grid(nfs), blockSize>>>
        (
            nfs, d.uE.get(), d.negUE.get()
        );
        GPU_CHECK_LAUNCH();
    }
    d.Dm.upload(s.lapCorrDiag, ns);
    d.gammaBE.upload(s.lapCorrGammaB, nbs);
    d.kappaF.upload(s.kappaF, nfs + nbs);
    d.magSf.upload(s.magSf, nfs + nbs);
    d.dcI.upload(s.nonOrthDeltaCoeffs, nfs);
    d.sVf.upload(s.coupling.valueFraction, nbs);
    d.sKdN.upload(s.coupling.kappaDeltaNbr, nbs);
    d.sNbrCell.upload(s.coupling.nbrCell, nbs);
    d.sRelax = s.relax;

    d.e.resize(ns);
    d.e0.resize(ns);
    d.esb.resize(nbs);
    d.Ts.resize(ns);
    d.Tsb.resize(nbs);
    d.refValueT.resize(nbs);
    d.refValueE.resize(nbs);
    d.sDiagTot.resize(ns);
    d.sSource.resize(ns);

    d.eEqn.setAddressing(ns, nfs, s.mesh.owner, s.mesh.neighbour);

    // Coupled neighbour cells in range
    {
        std::vector<int> t(bcTypes(f.bc[0], nb));
        for (int b = 0; b < nb; b++)
        {
            if
            (
                t[b] == bcCoupled
             && (f.coupling.nbrCell[b] < 0 || f.coupling.nbrCell[b] >= ns)
            )
            {
                throw std::runtime_error("Fluid coupling cell out of range");
            }
        }
        std::vector<int> ts(bcTypes(s.bc, nbs));
        for (int b = 0; b < nbs; b++)
        {
            if
            (
                ts[b] == bcCoupled
             && (s.coupling.nbrCell[b] < 0 || s.coupling.nbrCell[b] >= n)
            )
            {
                throw std::runtime_error("Solid coupling cell out of range");
            }
        }
    }

    d.red.resize(8);
    d.flag.resize(1);
    GPU_CHECK(cudaMemset(d.flag.get(), 0, sizeof(int)));
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

SolidificationSystem::~SolidificationSystem()
{
    delete impl_;
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void SolidificationSystem::setFields
(
    const double* T1, const double* T1b,
    const double* T2, const double* T2b,
    const double* Ts, const double* Tsb,
    const double* es, const double* esb,
    const double* refValue1, const double* refValueS
)
{
    Impl& d = *impl_;

    d.T[0].upload(T1, d.fm.n);
    d.Tb[0].upload(T1b, d.fm.nb);
    d.T[1].upload(T2, d.fm.n);
    d.Tb[1].upload(T2b, d.fm.nb);
    d.refValue1.upload(refValue1, d.fm.nb);

    d.Ts.upload(Ts, d.sm.n);
    d.Tsb.upload(Tsb, d.sm.nb);
    d.e.upload(es, d.sm.n);
    d.esb.upload(esb, d.sm.nb);
    d.refValueT.upload(refValueS, d.sm.nb);
}


void SolidificationSystem::getFields
(
    double* T1, double* T1b,
    double* T2, double* T2b,
    double* Ts, double* Tsb,
    double* es, double* esb,
    double* refValue1, double* refValueS
) const
{
    const Impl& d = *impl_;

    d.T[0].download(T1, d.fm.n);
    d.Tb[0].download(T1b, d.fm.nb);
    d.T[1].download(T2, d.fm.n);
    d.Tb[1].download(T2b, d.fm.nb);
    d.refValue1.download(refValue1, d.fm.nb);

    d.Ts.download(Ts, d.sm.n);
    d.Tsb.download(Tsb, d.sm.nb);
    d.e.download(es, d.sm.n);
    d.esb.download(esb, d.sm.nb);
    d.refValueT.download(refValueS, d.sm.nb);
}


void SolidificationSystem::setFluidBoundaryValues(const int k, const double* Tb)
{
    Impl& d = *impl_;

    // Only the fixedValue faces are taken from Tb
    std::vector<double> cur(d.fm.nb);
    std::vector<int> type(d.fm.nb);
    d.Tb[k].download(cur.data(), d.fm.nb);
    d.fType[k].download(type.data(), d.fm.nb);

    for (int b = 0; b < d.fm.nb; b++)
    {
        if (type[b] == bcFixedValue) cur[b] = Tb[b];
    }

    d.Tb[k].upload(cur);
}


void SolidificationSystem::solidFractions
(
    double* alphaSolid,
    double* alphaLiquid
) const
{
    const Impl& d = *impl_;
    const int n = d.fm.n;

    DevArray<double> as, al;
    as.resize(n);
    al.resize(n);

    solidFractionKernel<<<d.grid(n), blockSize>>>
    (
        n, d.nTable, d.tableX.get(), d.tableY.get(), d.w.get(), d.T[0].get(),
        as.get(), al.get()
    );
    GPU_CHECK_LAUNCH();

    as.download(alphaSolid, n);
    al.download(alphaLiquid, n);
}


void SolidificationSystem::beginTimeStep(const double deltaT)
{
    Impl& d = *impl_;

    d.deltaT = deltaT;

    d.T0[0].copy(d.T[0]);
    d.T0[1].copy(d.T[1]);
    d.e0.copy(d.e);

    latentNewTimeKernel<<<d.grid(d.fm.n), blockSize>>>
    (
        d.fm.n, !d.latentInit, d.starsValid, d.nTable,
        d.tableX.get(), d.tableY.get(), d.T[0].get(),
        d.Tstar.get(), d.fsStar.get(), d.slope.get(), d.fsOld.get()
    );
    GPU_CHECK_LAUNCH();

    d.latentInit = true;
}


Result SolidificationSystem::solveFluidPhase
(
    const int k,
    const Method method,
    const Controls& controls,
    LatentStats& stats
)
{
    Impl& d = *impl_;
    const int n = d.fm.n, nf = d.fm.nf, nb = d.fm.nb;
    const bool latent = k == 0;

    if (k == 0)
    {
        // coupledTemperature::updateCoeffs at the matrix construction
        d.coupledRefValue1();
    }

    if (nb)
    {
        fluidBoundaryKernel<<<d.grid(nb), blockSize>>>
        (
            nb, d.fType[k].get(), d.gammaB[k].get(), d.fm.dcB.get(),
            d.Tb[k].get(), d.fVf.get(), d.refValue1.get(),
            d.ic.get(), d.bc.get()
        );
        GPU_CHECK_LAUNCH();
    }

    if (latent) d.initRed(6);

    fluidAssembleKernel<<<d.grid(n), blockSize>>>
    (
        n, nf, d.fm.cellFacePtr.get(), d.fm.cellFace.get(), d.fm.V.get(),
        d.C[k].get(), d.T0[k].get(), d.lapDiag[k].get(), d.lapUpper[k].get(),
        d.KintV.get(), d.Kint.get(), d.T[1 - k].get(),
        d.ic.get(), d.bc.get(), d.T[k].get(),
        1.0/d.deltaT, d.fRelax[k],
        latent ? d.w.get() : nullptr, d.fsOld.get(),
        d.nTable, d.tableX.get(), d.tableY.get(), d.dTslope,
        d.rhoRef*d.L/d.deltaT,
        d.Tstar.get(), d.fsStar.get(), d.slope.get(), d.red.get(),
        d.diagTot.get(), d.source.get()
    );
    GPU_CHECK_LAUNCH();

    if (latent)
    {
        d.starsValid = true;

        double r[6];
        d.red.download(r, 6);
        stats.maxSolid = r[0];
        stats.maxLiquid = r[2];
        stats.Qmax = r[4];
        stats.Qmin = r[5];
    }

    d.eqn[k].setCoeffs
    (
        d.diagTot.get(), d.negUpper[k].get(), d.negUpper[k].get(), true
    );

    const Result res = d.eqn[k].solve
    (
        method, d.T[k].get(), d.source.get(), controls, true
    );

    // fvMatrix::solve: psi.correctBoundaryConditions()
    d.evaluateFluid(k);

    // fvConstraints().constrain(T): bound
    if (d.fLowerBound[k] > -1e300)
    {
        boundCheckKernel<<<d.grid(n + nb), blockSize>>>
        (
            n, nb, d.T[k].get(), d.Tb[k].get(), d.fLowerBound[k],
            d.flag.get()
        );
        GPU_CHECK_LAUNCH();
    }

    return res;
}


FluidDiagnostics SolidificationSystem::finishFluid()
{
    Impl& d = *impl_;
    const int n = d.fm.n;

    fixupKernel<<<d.grid(n), blockSize>>>
    (
        n, d.fixMask.get(), d.T[0].get(), d.T[1].get()
    );
    GPU_CHECK_LAUNCH();

    // T1.correctBoundaryConditions(): coupledTemperature updated again
    d.coupledRefValue1();
    d.evaluateFluid(0);
    d.evaluateFluid(1);

    d.initRed(4);
    minMaxKernel<<<d.grid(n), blockSize>>>
    (
        n, d.T[0].get(), d.T[1].get(), d.red.get()
    );
    GPU_CHECK_LAUNCH();

    double r[4];
    d.red.download(r, 4);

    int flag = 0;
    d.flag.download(&flag, 1);

    FluidDiagnostics diag;
    diag.T1max = r[0];
    diag.T1min = r[1];
    diag.T2max = r[2];
    diag.T2min = r[3];
    diag.boundViolated = flag != 0;

    return diag;
}


Result SolidificationSystem::solveSolid
(
    const Method method,
    const Controls& controls
)
{
    Impl& d = *impl_;
    const int n = d.sm.n, nf = d.sm.nf, nb = d.sm.nb;

    if (nb)
    {
        solidBoundaryKernel<<<d.grid(nb), blockSize>>>
        (
            nb, d.sType.get(), d.sm.bCells.get(), d.sNbrCell.get(),
            d.sKdN.get(), d.sVf.get(), d.sm.dcB.get(), d.CvB.get(),
            d.T[0].get(), d.Ts.get(), d.Tsb.get(), d.esb.get(),
            d.refValueT.get(), d.refValueE.get()
        );
        GPU_CHECK_LAUNCH();
    }

    solidAssembleKernel<<<d.grid(n), blockSize>>>
    (
        n, nf, d.sm.cellFacePtr.get(), d.sm.cellFace.get(),
        d.sm.own.get(), d.sm.nei.get(), d.sType.get(), d.sm.V.get(),
        d.rho.get(), d.e0.get(), d.e.get(), d.esb.get(),
        d.Ts.get(), d.Tsb.get(), d.refValueT.get(), d.refValueE.get(),
        d.sVf.get(), d.sm.dcB.get(), d.kappaF.get(), d.magSf.get(),
        d.dcI.get(), d.uE.get(), d.Dm.get(), d.gammaBE.get(),
        1.0/d.deltaT, d.sRelax,
        d.sDiagTot.get(), d.sSource.get()
    );
    GPU_CHECK_LAUNCH();

    d.eEqn.setCoeffs(d.sDiagTot.get(), d.negUE.get(), nullptr, true);

    const Result res = d.eEqn.solve
    (
        method, d.e.get(), d.sSource.get(), controls, true
    );

    solidCorrectKernel<<<d.grid(n + nb), blockSize>>>
    (
        n, nb, d.sType.get(), d.sm.bCells.get(), d.sVf.get(),
        d.sm.dcB.get(), d.refValueE.get(), d.Cv.get(), d.CvB.get(),
        d.e.get(), d.esb.get(), d.Ts.get(), d.Tsb.get()
    );
    GPU_CHECK_LAUNCH();

    return res;
}

} // End namespace gpuLinearSolvers


// ************************************************************************* //
