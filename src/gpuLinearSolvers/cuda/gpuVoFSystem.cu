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

#include "gpuVoFSystem.H"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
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

    void download(T* host) const
    {
        if (size_)
        {
            GPU_CHECK
            (
                cudaMemcpy(host, ptr_, size_*sizeof(T), cudaMemcpyDeviceToHost)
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


//- Vector field stored as separate component arrays
struct DevVector
{
    DevArray<double> c[3];

    void resize(const std::size_t n)
    {
        for (int d = 0; d < 3; d++) c[d].resize(n);
    }

    //- Upload interleaved (x y z) host values
    void upload(const double* v, const std::size_t n)
    {
        std::vector<double> h(n);
        for (int d = 0; d < 3; d++)
        {
            for (std::size_t i = 0; i < n; i++) h[i] = v[3*i + d];
            c[d].upload(h);
        }
    }

    //- Download as interleaved (x y z) host values
    void download(double* v) const
    {
        const std::size_t n = c[0].size();
        std::vector<double> h(n);
        for (int d = 0; d < 3; d++)
        {
            c[d].download(h.data());
            for (std::size_t i = 0; i < n; i++) v[3*i + d] = h[i];
        }
    }

    double* operator[](const int d) const
    {
        return c[d].get();
    }
};


// * * * * * * * * * * * * * * * * Face access * * * * * * * * * * * * * * * //

// The faces of each cell are listed in cellFace in increasing face order
// (the order of the OpenFOAM face loops) as codes:
//     f >= 0: face f with the cell on the owner side (or a boundary face)
//     ~f < 0: internal face f with the cell on the neighbour side

__device__ inline int faceOf(const int code)
{
    return code >= 0 ? code : ~code;
}


// OpenFOAM scalar functions

__device__ inline double signOf(const double s)
{
    return (s >= 0) ? 1 : -1;
}


__device__ inline double pos0Of(const double s)
{
    return (s >= 0) ? 1 : 0;
}


//- Linear interpolate of v to internal face f:
//  lambda*(vP - vN) + vN (surfaceInterpolationScheme::dotInterpolate)
__device__ inline double linearFace
(
    const int f,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ v
)
{
    const double vN = v[nei[f]];
    return w[f]*(v[own[f]] - vN) + vN;
}


constexpr int bcFixedValue = static_cast<int>(VoFBc::fixedValue);
constexpr int bcMixed = static_cast<int>(VoFBc::mixed);


//- Boundary condition of the boundary faces of a scalar field
struct BcView
{
    const int* type;
    const double* valueFraction;
    const double* refValue;
    const double* refGrad;
};


//- fvPatchField::snGrad() of boundary face b: dc the patch deltaCoeffs,
//  vb the patch value and vi the internal value
__device__ inline double patchSnGrad
(
    const BcView& bc,
    const int b,
    const double dc,
    const double vb,
    const double vi
)
{
    const int t = bc.type[b];

    if (t == bcFixedValue)
    {
        return dc*(vb - vi);
    }
    else if (t == bcMixed)
    {
        const double vf = bc.valueFraction[b];
        return vf*(bc.refValue[b] - vi)*dc + (1.0 - vf)*bc.refGrad[b];
    }

    return 0;
}


// * * * * * * * * * * * * * * * * * Kernels * * * * * * * * * * * * * * * * //

//- gaussGrad::gradf of the linear interpolate of v (boundary values vb):
//  the face sum of Sf*vf divided by V
__global__ void gaussGradKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ Sf,
    const double* __restrict__ V,
    const double* __restrict__ v,
    const double* __restrict__ vb,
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
            const double vf = f < nf ? linearFace(f, own, nei, w, v) : vb[f - nf];

            const double sx = Sf[3*f]*vf;
            const double sy = Sf[3*f + 1]*vf;
            const double sz = Sf[3*f + 2]*vf;

            if (code >= 0)
            {
                x += sx;
                y += sy;
                z += sz;
            }
            else
            {
                x -= sx;
                y -= sy;
                z -= sz;
            }
        }

        gx[c] = x/V[c];
        gy[c] = y/V[c];
        gz[c] = z/V[c];
    }
}


//- gaussGrad::correctBoundaryConditions: boundary values of the gradient
//  g = gc + n*(snGrad - (n & gc)), n = Sf/magSf
__global__ void gradBoundaryKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ bCells,
    const double* __restrict__ Sf,
    const double* __restrict__ magSf,
    const double* __restrict__ bDC,
    const BcView bc,
    const double* __restrict__ v,
    const double* __restrict__ vb,
    const double* __restrict__ gx,
    const double* __restrict__ gy,
    const double* __restrict__ gz,
    double* __restrict__ gbx,
    double* __restrict__ gby,
    double* __restrict__ gbz
)
{
    GRID_STRIDE(b, nb)
    {
        const int f = nf + b;
        const int c = bCells[b];

        const double nx = Sf[3*f]/magSf[f];
        const double ny = Sf[3*f + 1]/magSf[f];
        const double nz = Sf[3*f + 2]/magSf[f];

        const double x = gx[c], y = gy[c], z = gz[c];

        const double snGrad = patchSnGrad(bc, b, bDC[b], vb[b], v[c]);
        const double s = snGrad - (nx*x + ny*y + nz*z);

        gbx[b] = x + nx*s;
        gby[b] = y + ny*s;
        gbz[b] = z + nz*s;
    }
}


//- nHatf = (gradAlphaf/(mag(gradAlphaf) + deltaN)) & Sf of all faces,
//  gradAlphaf the linear interpolate of grad(alpha)
__global__ void nHatfKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ Sf,
    const double* __restrict__ gx,
    const double* __restrict__ gy,
    const double* __restrict__ gz,
    const double* __restrict__ gbx,
    const double* __restrict__ gby,
    const double* __restrict__ gbz,
    const double deltaN,
    double* __restrict__ nHatf
)
{
    GRID_STRIDE(f, nAll)
    {
        double x, y, z;

        if (f < nf)
        {
            x = linearFace(f, own, nei, w, gx);
            y = linearFace(f, own, nei, w, gy);
            z = linearFace(f, own, nei, w, gz);
        }
        else
        {
            x = gbx[f - nf];
            y = gby[f - nf];
            z = gbz[f - nf];
        }

        const double d = ::sqrt(x*x + y*y + z*z) + deltaN;

        nHatf[f] = (x/d)*Sf[3*f] + (y/d)*Sf[3*f + 1] + (z/d)*Sf[3*f + 2];
    }
}


//- K = -div(nHatf) (surfaceIntegrate: face sum divided by V, negated)
__global__ void curvatureKernel
(
    const int n,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ V,
    const double* __restrict__ nHatf,
    double* __restrict__ K
)
{
    GRID_STRIDE(c, n)
    {
        double s = 0;

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];

            if (code >= 0)
            {
                s += nHatf[code];
            }
            else
            {
                s -= nHatf[~code];
            }
        }

        K[c] = -(s/V[c]);
    }
}


//- surfaceTensionForce = interpolate(sigma*K)*snGrad(alpha). The boundary
//  values of K are those of the adjacent cells (extrapolated div).
__global__ void surfaceTensionForceKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ bCells,
    const double* __restrict__ w,
    const double* __restrict__ nonOrthDC,
    const double* __restrict__ bDC,
    const double* __restrict__ K,
    const double* __restrict__ alpha,
    const double* __restrict__ alphab,
    const BcView bc,
    const double sigma,
    double* __restrict__ stf
)
{
    GRID_STRIDE(f, nAll)
    {
        if (f < nf)
        {
            const int o = own[f];
            const int nb = nei[f];

            const double sKN = sigma*K[nb];
            const double sKf = w[f]*(sigma*K[o] - sKN) + sKN;

            stf[f] = sKf*(nonOrthDC[f]*(alpha[nb] - alpha[o]));
        }
        else
        {
            const int b = f - nf;
            const int c = bCells[b];

            stf[f] =
                (sigma*K[c])*patchSnGrad(bc, b, bDC[b], alphab[b], alpha[c]);
        }
    }
}


//- phi*interpolate(alpha) with the interfaceCompression scheme:
//  vanLeer (LimitedScheme, NVDTVD::r) plus the compression
//  cAlpha*sign(phi)*vff*(1 - vff)*nHatf/magSf (internal faces only),
//  limited to [0, 1] (interfaceCompressionNew::interpolate)
__global__ void alphaFluxKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ C,
    const double* __restrict__ magSf,
    const double* __restrict__ phi,
    const double* __restrict__ nHatf,
    const double* __restrict__ alpha,
    const double* __restrict__ alphab,
    const double* __restrict__ gx,
    const double* __restrict__ gy,
    const double* __restrict__ gz,
    const double cAlpha,
    double* __restrict__ alphaPhi
)
{
    GRID_STRIDE(f, nAll)
    {
        double af;

        if (f < nf)
        {
            const int o = own[f];
            const int nb = nei[f];
            const double flux = phi[f];
            const double aP = alpha[o];
            const double aN = alpha[nb];

            // vanLeer limiter
            const double dx = C[3*nb] - C[3*o];
            const double dy = C[3*nb + 1] - C[3*o + 1];
            const double dz = C[3*nb + 2] - C[3*o + 2];

            const double gradf = aN - aP;
            const int c = flux > 0 ? o : nb;
            const double gradcf = dx*gx[c] + dy*gy[c] + dz*gz[c];

            double r;
            if (fabs(gradcf) >= 1000*fabs(gradf))
            {
                r = 2*1000*signOf(gradcf)*signOf(gradf) - 1;
            }
            else
            {
                r = 2*(gradcf/gradf) - 1;
            }

            const double lim = (r + fabs(r))/(1 + fabs(r));

            // limitedSurfaceInterpolationScheme::weights
            const double wl = lim*w[f] + (1.0 - lim)*pos0Of(flux);
            const double avl = wl*(aP - aN) + aN;

            // Compression
            const double vff = w[f]*(aP - aN) + aN;
            const double vfc =
                ((((cAlpha*signOf(flux))*vff)*(1 - vff))*nHatf[f])/magSf[f];

            af = avl + vfc;
        }
        else
        {
            af = alphab[f - nf];
        }

        af = fmax(fmin(af, 1.0), 0.0);

        alphaPhi[f] = phi[f]*af;
    }
}


// * * * * * * * * * * * * * * * * MULES kernels * * * * * * * * * * * * * * //

// OpenFOAM double precision constants (doubleScalar.H), evaluated on the
// host as OpenFOAM: rootVSmall = sqrt(vSmall), small*small
const double ofVSmall = std::numeric_limits<double>::min();
const double ofSmall = std::numeric_limits<double>::epsilon();


//- inletOutletFvPatchField::updateCoeffs: valueFraction = neg(phi) of the
//  mixed faces
__global__ void inletOutletKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ type,
    const double* __restrict__ phi,
    double* __restrict__ vf
)
{
    GRID_STRIDE(b, nb)
    {
        if (type[b] == bcMixed)
        {
            vf[b] = (phi[nf + b] < 0) ? 1 : 0;
        }
    }
}


//- fvPatchField::evaluate of the boundary values of a scalar field:
//  fixedValue: the fixed value, zeroGradient: the internal value,
//  mixed: vf*refValue + (1 - vf)*(internal + refGrad/deltaCoeffs)
__global__ void evaluateKernel
(
    const int nb,
    const int* __restrict__ bCells,
    const double* __restrict__ bDC,
    const BcView bc,
    const double* __restrict__ fixedValues,
    const double* __restrict__ v,
    double* __restrict__ vb
)
{
    GRID_STRIDE(b, nb)
    {
        const int t = bc.type[b];
        const double vi = v[bCells[b]];

        if (t == bcFixedValue)
        {
            vb[b] = fixedValues[b];
        }
        else if (t == bcMixed)
        {
            const double f = bc.valueFraction[b];
            vb[b] = f*bc.refValue[b] + (1.0 - f)*(vi + bc.refGrad[b]/bDC[b]);
        }
        else
        {
            vb[b] = vi;
        }
    }
}


//- Off-diagonal coefficients of the upwind fvmDiv(phi, alpha)
//  (gaussConvectionScheme::fvmDiv with upwind weights pos0(phi))
__global__ void upwindFaceKernel
(
    const int nf,
    const double* __restrict__ phi,
    double* __restrict__ upper,
    double* __restrict__ lower
)
{
    GRID_STRIDE(f, nf)
    {
        const double l = (-pos0Of(phi[f]))*phi[f];
        lower[f] = l;
        upper[f] = l + phi[f];
    }
}


//- Boundary coefficients of the upwind fvmDiv(phi, alpha):
//  internalCoeffs = phi*valueInternalCoeffs,
//  boundaryCoeffs = -phi*valueBoundaryCoeffs
__global__ void upwindBoundaryKernel
(
    const int nb,
    const int nf,
    const double* __restrict__ phi,
    const double* __restrict__ bDC,
    const BcView bc,
    const double* __restrict__ vb,
    double* __restrict__ ic,
    double* __restrict__ bcoeff
)
{
    GRID_STRIDE(b, nb)
    {
        const int t = bc.type[b];
        const double pf = phi[nf + b];

        double vic, vbc;

        if (t == bcFixedValue)
        {
            vic = 0;
            vbc = vb[b];
        }
        else if (t == bcMixed)
        {
            const double f = bc.valueFraction[b];
            vic = 1.0 - f;
            vbc = f*bc.refValue[b] + (1.0 - f)*bc.refGrad[b]/bDC[b];
        }
        else
        {
            vic = 1;
            vbc = 0;
        }

        ic[b] = pf*vic;
        bcoeff[b] = (-pf)*vbc;
    }
}


//- Diagonal and source of ddt(alpha) + div(phi, alpha) (Euler, upwind)
//  including the boundary contributions in the order of
//  fvMatrix::addBoundaryDiag and addBoundarySource
__global__ void upwindCellKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ upper,
    const double* __restrict__ lower,
    const double* __restrict__ ic,
    const double* __restrict__ bcoeff,
    const double* __restrict__ V,
    const double* __restrict__ alpha0,
    const double rDeltaT,
    double* __restrict__ diag,
    double* __restrict__ source
)
{
    GRID_STRIDE(c, n)
    {
        // lduMatrix::negSumDiag of the convection matrix
        double dDiv = 0;
        int k = cellFacePtr[c];
        const int kEnd = cellFacePtr[c + 1];

        for (; k < kEnd; k++)
        {
            const int code = cellFace[k];
            if (faceOf(code) >= nf) break;

            if (code >= 0)
            {
                dDiv -= lower[code];
            }
            else
            {
                dDiv -= upper[~code];
            }
        }

        // EulerDdtScheme::fvmDdt + convection
        double d = rDeltaT*V[c] + dDiv;
        double s = (rDeltaT*alpha0[c])*V[c];

        for (; k < kEnd; k++)
        {
            const int b = cellFace[k] - nf;
            d += ic[b];
            s += bcoeff[b];
        }

        diag[c] = d;
        source[c] = s;
    }
}


//- fvMatrix::flux of the upwind matrix: faceH on the internal faces,
//  internalCoeffs*psi - boundaryCoeffs on the boundary faces
__global__ void matrixFluxKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ bCells,
    const double* __restrict__ upper,
    const double* __restrict__ lower,
    const double* __restrict__ ic,
    const double* __restrict__ bcoeff,
    const double* __restrict__ psi,
    double* __restrict__ flux
)
{
    GRID_STRIDE(f, nAll)
    {
        if (f < nf)
        {
            flux[f] = upper[f]*psi[nei[f]] - lower[f]*psi[own[f]];
        }
        else
        {
            const int b = f - nf;
            flux[f] = ic[b]*psi[bCells[b]] - bcoeff[b];
        }
    }
}


//- c = a - b
__global__ void subtractKernel
(
    const int n,
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ c
)
{
    GRID_STRIDE(i, n)
    {
        c[i] = a[i] - b[i];
    }
}


//- a += s*b, s = 1 exactly as a += b
__global__ void addScaledKernel
(
    const int n,
    const double s,
    const double* __restrict__ b,
    double* __restrict__ a
)
{
    GRID_STRIDE(i, n)
    {
        a[i] += (s == 1.0 ? b[i] : s*b[i]);
    }
}


//- alpha2 = 1 - alpha1 (cells or boundary values)
__global__ void oneMinusKernel
(
    const int n,
    const double* __restrict__ a,
    double* __restrict__ b
)
{
    GRID_STRIDE(i, n)
    {
        b[i] = 1 - a[i];
    }
}


//- MULES::limiterCorr set-up with rho = 1, Sp = Su = 0, psiMin = 0,
//  psiMax = 1: local extrema (with the boundary values of the patches that
//  fix the value) and the sums of the positive and negative corrections,
//  converted to the allowed in- and outflows
__global__ void limiterSetupKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const BcView bc,
    const double* __restrict__ V,
    const double* __restrict__ psi,
    const double* __restrict__ psib,
    const double* __restrict__ phiCorr,
    const double rDeltaT,
    double* __restrict__ psiMaxn,
    double* __restrict__ psiMinn,
    double* __restrict__ sumPhip,
    double* __restrict__ mSumPhim
)
{
    GRID_STRIDE(c, n)
    {
        double pMax = 0, pMin = 1, sp = 0, sm = 0;

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);
            const double pc = phiCorr[f];

            if (f < nf)
            {
                const double other = psi[code >= 0 ? nei[f] : own[f]];
                pMax = fmax(pMax, other);
                pMin = fmin(pMin, other);

                if (code >= 0)
                {
                    if (pc > 0) sp += pc; else sm -= pc;
                }
                else
                {
                    if (pc > 0) sm += pc; else sp -= pc;
                }
            }
            else
            {
                const int b = f - nf;
                if (bc.type[b] != static_cast<int>(VoFBc::zeroGradient))
                {
                    pMax = fmax(pMax, psib[b]);
                    pMin = fmin(pMin, psib[b]);
                }

                if (pc > 0) sp += pc; else sm -= pc;
            }
        }

        pMax = fmin(pMax, 1.0);
        pMin = fmax(pMin, 0.0);

        const double p = psi[c];

        psiMaxn[c] = V[c]*(rDeltaT*pMax - p*rDeltaT);
        psiMinn[c] = V[c]*((-(rDeltaT*pMin)) + p*rDeltaT);
        sumPhip[c] = sp;
        mSumPhim[c] = sm;
    }
}


//- MULES::limiterCorr: cell limiters lambdam, lambdap from the limited
//  correction sums
__global__ void limiterCellKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ lambda,
    const double* __restrict__ phiCorr,
    const double* __restrict__ psiMaxn,
    const double* __restrict__ psiMinn,
    const double* __restrict__ sumPhip,
    const double* __restrict__ mSumPhim,
    const double rootVSmall,
    double* __restrict__ lambdam,
    double* __restrict__ lambdap
)
{
    GRID_STRIDE(c, n)
    {
        double slp = 0, mslm = 0;

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);
            const double lpc = lambda[f]*phiCorr[f];

            if (code >= 0)
            {
                if (lpc > 0) slp += lpc; else mslm -= lpc;
            }
            else
            {
                if (lpc > 0) mslm += lpc; else slp -= lpc;
            }
        }

        lambdam[c] = fmax
        (
            fmin((slp + psiMaxn[c])/(mSumPhim[c] + rootVSmall), 1.0),
            0.0
        );
        lambdap[c] = fmax
        (
            fmin((mslm + psiMinn[c])/(sumPhip[c] + rootVSmall), 1.0),
            0.0
        );
    }
}


//- MULES::limiterCorr: face limiter update. On non-coupled boundary faces
//  only outlet faces (phi + phiCorr > small^2) are limited.
__global__ void limiterFaceKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ bCells,
    const double* __restrict__ phi,
    const double* __restrict__ phiCorr,
    const double* __restrict__ lambdam,
    const double* __restrict__ lambdap,
    const double smallSqr,
    double* __restrict__ lambda
)
{
    GRID_STRIDE(f, nAll)
    {
        const double pc = phiCorr[f];

        if (f < nf)
        {
            if (pc > 0)
            {
                lambda[f] =
                    fmin(lambda[f], fmin(lambdap[own[f]], lambdam[nei[f]]));
            }
            else
            {
                lambda[f] =
                    fmin(lambda[f], fmin(lambdam[own[f]], lambdap[nei[f]]));
            }
        }
        else if ((phi[f] + pc) > smallSqr)
        {
            const int c = bCells[f - nf];
            lambda[f] = fmin(lambda[f], pc > 0 ? lambdap[c] : lambdam[c]);
        }
    }
}


__global__ void multiplyKernel
(
    const int n,
    const double* __restrict__ b,
    double* __restrict__ a
)
{
    GRID_STRIDE(i, n)
    {
        a[i] *= b[i];
    }
}


__global__ void fillKernel(const int n, const double v, double* __restrict__ a)
{
    GRID_STRIDE(i, n)
    {
        a[i] = v;
    }
}


//- MULES::correct with rho = 1, Sp = Su = 0:
//  psi = (psi*rDeltaT - surfaceIntegrate(phiCorr))/rDeltaT
__global__ void mulesCorrectKernel
(
    const int n,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ V,
    const double* __restrict__ phiCorr,
    const double rDeltaT,
    double* __restrict__ psi
)
{
    GRID_STRIDE(c, n)
    {
        double s = 0;

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            if (code >= 0)
            {
                s += phiCorr[code];
            }
            else
            {
                s -= phiCorr[~code];
            }
        }

        psi[c] = (psi[c]*rDeltaT - s/V[c])/rDeltaT;
    }
}


//- alpha1 = 0.5*alpha1 + 0.5*alpha10 of the cells
__global__ void averageKernel
(
    const int n,
    const double* __restrict__ a0,
    double* __restrict__ a
)
{
    GRID_STRIDE(i, n)
    {
        a[i] = 0.5*a[i] + 0.5*a0[i];
    }
}


//- Boundary values of alpha1 = 0.5*alpha1 + 0.5*alpha10: fixedValue faces
//  are not assigned, inletOutlet faces assign vf*refValue + (1 - vf)*value
__global__ void averageBoundaryKernel
(
    const int nb,
    const BcView bc,
    const double* __restrict__ a0,
    double* __restrict__ a
)
{
    GRID_STRIDE(b, nb)
    {
        const int t = bc.type[b];
        const double v = 0.5*a[b] + 0.5*a0[b];

        if (t == bcMixed)
        {
            const double f = bc.valueFraction[b];
            a[b] = f*bc.refValue[b] + (1 - f)*v;
        }
        else if (t != bcFixedValue)
        {
            a[b] = v;
        }
    }
}


//- fixedValue updateCoeffs: assign the fixed values of the current time
__global__ void setFixedKernel
(
    const int nb,
    const int* __restrict__ type,
    const double* __restrict__ fixedValues,
    double* __restrict__ vb
)
{
    GRID_STRIDE(b, nb)
    {
        if (type[b] == bcFixedValue)
        {
            vb[b] = fixedValues[b];
        }
    }
}


void copyDevice(DevArray<double>& dst, const DevArray<double>& src)
{
    dst.resize(src.size());
    if (src.size())
    {
        GPU_CHECK
        (
            cudaMemcpy
            (
                dst.get(), src.get(), src.size()*sizeof(double),
                cudaMemcpyDeviceToDevice
            )
        );
    }
}

} // End anonymous namespace


// * * * * * * * * * * * * * * * * * * Impl  * * * * * * * * * * * * * * * * //

struct VoFSystem::Impl
{
    int n = 0;
    int nf = 0;
    int nb = 0;
    int nAll = 0;
    int maxGrid = 1;

    // Addressing
    DevArray<int> own, nei, bCells, cellFacePtr, cellFace;

    // Geometry
    DevArray<double> V, C, Sf, magSf, w, nonOrthDC, bDC;

    // Fields
    DevArray<double> alpha, alphab, phi;

    // alpha boundary conditions
    DevArray<int> alphaBcType;
    DevArray<double> alphaBcVf, alphaBcRef, alphaBcRefGrad;

    BcView alphaBc() const
    {
        return BcView
        {
            alphaBcType.get(),
            alphaBcVf.get(),
            alphaBcRef.get(),
            alphaBcRefGrad.get()
        };
    }

    // Interface
    DevVector gradAlpha, gradAlphab;
    DevArray<double> nHatf, K, stf;

    // Alpha transport
    DevArray<double> alphaPhi;

    // MULES alpha predictor
    DevArray<double> alpha0, alphaFixed, alpha10, alpha10b, alpha2, alpha2b;
    DevArray<double> upper, lower, ic, bcoeff, diag, source;
    DevArray<double> alphaPhi1, alphaPhi2, corr, lambda;
    DevArray<double> psiMaxn, psiMinn, sumPhip, mSumPhim, lambdam, lambdap;
    LduSystem alphaEqn;


    int grid(const int size) const
    {
        return std::max(1, std::min((size + blockSize - 1)/blockSize, maxGrid));
    }

    //- fvPatchField::evaluate of the alpha1 boundary values
    void evaluateAlpha()
    {
        evaluateKernel<<<grid(nb), blockSize>>>
        (
            nb, bCells.get(), bDC.get(), alphaBc(), alphaFixed.get(),
            alpha.get(), alphab.get()
        );
        GPU_CHECK_LAUNCH();
    }

    //- alpha2 = 1 - alpha1, alphaPhi2 = phi - alphaPhi1
    void updatePhase2()
    {
        oneMinusKernel<<<grid(n), blockSize>>>(n, alpha.get(), alpha2.get());
        oneMinusKernel<<<grid(nb), blockSize>>>
        (
            nb, alphab.get(), alpha2b.get()
        );
        subtractKernel<<<grid(nAll), blockSize>>>
        (
            nAll, phi.get(), alphaPhi1.get(), alphaPhi2.get()
        );
        GPU_CHECK_LAUNCH();
    }

    //- MULES::limitCorr and MULES::correct of alpha1 with the unlimited flux
    //  Un = alphaPhi and the correction corr (rho = 1, no sources, bounds
    //  [0, 1])
    void mulesCorrect(const double rDeltaT, const int nLimiterIter)
    {
        fillKernel<<<grid(nAll), blockSize>>>(nAll, 1.0, lambda.get());

        limiterSetupKernel<<<grid(n), blockSize>>>
        (
            n, nf, cellFacePtr.get(), cellFace.get(), own.get(), nei.get(),
            alphaBc(), V.get(), alpha.get(), alphab.get(), corr.get(),
            rDeltaT, psiMaxn.get(), psiMinn.get(), sumPhip.get(),
            mSumPhim.get()
        );

        const double rootVSmall = std::sqrt(ofVSmall);
        const double smallSqr = ofSmall*ofSmall;

        for (int j = 0; j < nLimiterIter; j++)
        {
            limiterCellKernel<<<grid(n), blockSize>>>
            (
                n, nf, cellFacePtr.get(), cellFace.get(), lambda.get(),
                corr.get(), psiMaxn.get(), psiMinn.get(), sumPhip.get(),
                mSumPhim.get(), rootVSmall, lambdam.get(), lambdap.get()
            );

            limiterFaceKernel<<<grid(nAll), blockSize>>>
            (
                nAll, nf, own.get(), nei.get(), bCells.get(), alphaPhi.get(),
                corr.get(), lambdam.get(), lambdap.get(), smallSqr,
                lambda.get()
            );
        }

        multiplyKernel<<<grid(nAll), blockSize>>>
        (
            nAll, lambda.get(), corr.get()
        );

        mulesCorrectKernel<<<grid(n), blockSize>>>
        (
            n, cellFacePtr.get(), cellFace.get(), V.get(), corr.get(),
            rDeltaT, alpha.get()
        );
        GPU_CHECK_LAUNCH();

        evaluateAlpha();
    }

    //- Gauss linear gradient of the cells and boundary faces of v
    void gradient
    (
        const DevArray<double>& v,
        const DevArray<double>& vb,
        const BcView& bc,
        DevVector& g,
        DevVector& gb
    )
    {
        gaussGradKernel<<<grid(n), blockSize>>>
        (
            n, nf, cellFacePtr.get(), cellFace.get(), own.get(), nei.get(),
            w.get(), Sf.get(), V.get(), v.get(), vb.get(),
            g[0], g[1], g[2]
        );

        if (nb)
        {
            gradBoundaryKernel<<<grid(nb), blockSize>>>
            (
                nb, nf, bCells.get(), Sf.get(), magSf.get(), bDC.get(), bc,
                v.get(), vb.get(), g[0], g[1], g[2], gb[0], gb[1], gb[2]
            );
        }
        GPU_CHECK_LAUNCH();
    }
};


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

VoFSystem::VoFSystem(const VoFMesh& m)
:
    impl_(new Impl())
{
    Impl& d = *impl_;

    d.n = m.nCells;
    d.nf = m.nInternalFaces;
    d.nb = m.nBoundaryFaces;
    d.nAll = d.nf + d.nb;

    {
        int device = 0, nSM = 0;
        GPU_CHECK(cudaGetDevice(&device));
        GPU_CHECK
        (
            cudaDeviceGetAttribute
            (
                &nSM, cudaDevAttrMultiProcessorCount, device
            )
        );
        d.maxGrid = std::max(1, 8*nSM);
    }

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

    // Filling in face order lists the faces of each cell in increasing
    // order: internal faces first, then the boundary faces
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

    d.cellFacePtr.upload(ptr);
    d.cellFace.upload(faces);

    d.own.upload(m.owner, d.nf);
    d.nei.upload(m.neighbour, d.nf);
    d.bCells.upload(m.boundaryCells, d.nb);

    d.V.upload(m.V, d.n);
    d.C.upload(m.C, 3*std::size_t(d.n));
    d.Sf.upload(m.Sf, 3*std::size_t(d.nAll));
    d.magSf.upload(m.magSf, d.nAll);
    d.w.upload(m.weights, d.nf);
    d.nonOrthDC.upload(m.nonOrthDeltaCoeffs, d.nAll);
    d.bDC.upload(m.boundaryDeltaCoeffs, d.nb);

    d.alpha.resize(d.n);
    d.alphab.resize(d.nb);
    d.phi.resize(d.nAll);

    // Default alpha boundary conditions: fixedValue
    {
        const std::vector<int> types(d.nb, bcFixedValue);
        const std::vector<double> zero(d.nb, 0.0);
        d.alphaBcType.upload(types);
        d.alphaBcVf.upload(zero);
        d.alphaBcRef.upload(zero);
        d.alphaBcRefGrad.upload(zero);
    }

    d.gradAlpha.resize(d.n);
    d.gradAlphab.resize(d.nb);
    d.nHatf.resize(d.nAll);
    d.K.resize(d.n);
    d.stf.resize(d.nAll);
    d.alphaPhi.resize(d.nAll);

    for (DevArray<double>* a : {&d.alpha0, &d.alpha10, &d.alpha2, &d.diag,
        &d.source, &d.psiMaxn, &d.psiMinn, &d.sumPhip, &d.mSumPhim,
        &d.lambdam, &d.lambdap})
    {
        a->resize(d.n);
    }
    for (DevArray<double>* a : {&d.alphaFixed, &d.alpha10b, &d.alpha2b,
        &d.ic, &d.bcoeff})
    {
        a->resize(d.nb);
    }
    for (DevArray<double>* a : {&d.upper, &d.lower})
    {
        a->resize(d.nf);
    }
    for (DevArray<double>* a : {&d.alphaPhi1, &d.alphaPhi2, &d.corr,
        &d.lambda})
    {
        a->resize(d.nAll);
    }

    d.alphaEqn.setAddressing(d.n, d.nf, m.owner, m.neighbour);
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

VoFSystem::~VoFSystem()
{
    delete impl_;
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void VoFSystem::setAlpha(const double* alpha, const double* alphab)
{
    Impl& d = *impl_;
    d.alpha.upload(alpha, d.n);
    d.alphab.upload(alphab, d.nb);
    copyDevice(d.alphaFixed, d.alphab);
}


void VoFSystem::setAlphaBoundary
(
    const VoFBc* types,
    const double* valueFraction,
    const double* refValue,
    const double* refGrad
)
{
    Impl& d = *impl_;

    std::vector<int> t(d.nb);
    bool mixed = false;
    for (int b = 0; b < d.nb; b++)
    {
        t[b] = static_cast<int>(types[b]);
        mixed = mixed || types[b] == VoFBc::mixed;
    }

    if (mixed && !(valueFraction && refValue && refGrad))
    {
        throw std::runtime_error
        (
            "setAlphaBoundary: mixed faces require valueFraction, refValue"
            " and refGrad"
        );
    }

    d.alphaBcType.upload(t);

    if (mixed)
    {
        d.alphaBcVf.upload(valueFraction, d.nb);
        d.alphaBcRef.upload(refValue, d.nb);
        d.alphaBcRefGrad.upload(refGrad, d.nb);
    }
}


void VoFSystem::setPhi(const double* phi)
{
    Impl& d = *impl_;
    d.phi.upload(phi, d.nAll);
}


void VoFSystem::correctInterface(const double deltaN)
{
    Impl& d = *impl_;

    d.gradient(d.alpha, d.alphab, d.alphaBc(), d.gradAlpha, d.gradAlphab);

    nHatfKernel<<<d.grid(d.nAll), blockSize>>>
    (
        d.nAll, d.nf, d.own.get(), d.nei.get(), d.w.get(), d.Sf.get(),
        d.gradAlpha[0], d.gradAlpha[1], d.gradAlpha[2],
        d.gradAlphab[0], d.gradAlphab[1], d.gradAlphab[2],
        deltaN, d.nHatf.get()
    );

    curvatureKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.cellFacePtr.get(), d.cellFace.get(), d.V.get(),
        d.nHatf.get(), d.K.get()
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::surfaceTensionForce(const double sigma)
{
    Impl& d = *impl_;

    surfaceTensionForceKernel<<<d.grid(d.nAll), blockSize>>>
    (
        d.nAll, d.nf, d.own.get(), d.nei.get(), d.bCells.get(), d.w.get(),
        d.nonOrthDC.get(), d.bDC.get(), d.K.get(), d.alpha.get(),
        d.alphab.get(), d.alphaBc(), sigma, d.stf.get()
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::alphaFlux(const double cAlpha)
{
    Impl& d = *impl_;

    // The vanLeer limiter uses grad(alpha) (Gauss linear) of the cells, the
    // same as the interface normal: recalculated for the current alpha
    d.gradient(d.alpha, d.alphab, d.alphaBc(), d.gradAlpha, d.gradAlphab);

    alphaFluxKernel<<<d.grid(d.nAll), blockSize>>>
    (
        d.nAll, d.nf, d.own.get(), d.nei.get(), d.w.get(), d.C.get(),
        d.magSf.get(), d.phi.get(), d.nHatf.get(), d.alpha.get(),
        d.alphab.get(), d.gradAlpha[0], d.gradAlpha[1], d.gradAlpha[2],
        cAlpha, d.alphaPhi.get()
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::getGradAlpha(double* gradAlpha) const
{
    impl_->gradAlpha.download(gradAlpha);
}


void VoFSystem::getNHatf(double* nHatf) const
{
    impl_->nHatf.download(nHatf);
}


void VoFSystem::getK(double* K) const
{
    impl_->K.download(K);
}


void VoFSystem::getSurfaceTensionForce(double* stf) const
{
    impl_->stf.download(stf);
}


void VoFSystem::getAlphaPhi(double* alphaPhi) const
{
    impl_->alphaPhi.download(alphaPhi);
}


void VoFSystem::setAlphaFixedValues(const double* alphab)
{
    Impl& d = *impl_;
    d.alphaFixed.upload(alphab, d.nb);
}


void VoFSystem::storeAlphaOld()
{
    Impl& d = *impl_;
    copyDevice(d.alpha0, d.alpha);
}


Result VoFSystem::alphaPredictor
(
    const double deltaT,
    const double cAlpha,
    const double deltaN,
    const int nAlphaCorr,
    const int nLimiterIter,
    const Controls& predictorControls
)
{
    Impl& d = *impl_;
    const int n = d.n, nf = d.nf, nb = d.nb, nAll = d.nAll;

    const double rDeltaT = 1.0/deltaT;

    // fvMatrix construction: updateCoeffs of the alpha1 boundary conditions
    inletOutletKernel<<<d.grid(nb), blockSize>>>
    (
        nb, nf, d.alphaBcType.get(), d.phi.get(), d.alphaBcVf.get()
    );
    setFixedKernel<<<d.grid(nb), blockSize>>>
    (
        nb, d.alphaBcType.get(), d.alphaFixed.get(), d.alphab.get()
    );

    // Euler fvmDdt(alpha1) + upwind fvmDiv(phi, alpha1)
    upwindFaceKernel<<<d.grid(nf), blockSize>>>
    (
        nf, d.phi.get(), d.upper.get(), d.lower.get()
    );
    upwindBoundaryKernel<<<d.grid(nb), blockSize>>>
    (
        nb, nf, d.phi.get(), d.bDC.get(), d.alphaBc(), d.alphab.get(),
        d.ic.get(), d.bcoeff.get()
    );
    upwindCellKernel<<<d.grid(n), blockSize>>>
    (
        n, nf, d.cellFacePtr.get(), d.cellFace.get(), d.upper.get(),
        d.lower.get(), d.ic.get(), d.bcoeff.get(), d.V.get(),
        d.alpha0.get(), rDeltaT, d.diag.get(), d.source.get()
    );
    GPU_CHECK_LAUNCH();

    d.alphaEqn.setCoeffs(d.diag.get(), d.upper.get(), d.lower.get(), true);

    const Result res = d.alphaEqn.solve
    (
        Method::PBiCGStab, d.alpha.get(), d.source.get(), predictorControls,
        true
    );

    d.evaluateAlpha();

    // alphaPhi1 = alpha1Eqn.flux()
    matrixFluxKernel<<<d.grid(nAll), blockSize>>>
    (
        nAll, nf, d.own.get(), d.nei.get(), d.bCells.get(), d.upper.get(),
        d.lower.get(), d.ic.get(), d.bcoeff.get(), d.alpha.get(),
        d.alphaPhi1.get()
    );
    GPU_CHECK_LAUNCH();

    d.updatePhase2();
    correctInterface(deltaN);

    for (int aCorr = 0; aCorr < nAlphaCorr; aCorr++)
    {
        // Unlimited compressive flux Un in alphaPhi
        alphaFlux(cAlpha);

        subtractKernel<<<d.grid(nAll), blockSize>>>
        (
            nAll, d.alphaPhi.get(), d.alphaPhi1.get(), d.corr.get()
        );
        GPU_CHECK_LAUNCH();

        copyDevice(d.alpha10, d.alpha);
        copyDevice(d.alpha10b, d.alphab);

        d.mulesCorrect(rDeltaT, nLimiterIter);

        if (aCorr == 0)
        {
            addScaledKernel<<<d.grid(nAll), blockSize>>>
            (
                nAll, 1.0, d.corr.get(), d.alphaPhi1.get()
            );
        }
        else
        {
            averageKernel<<<d.grid(n), blockSize>>>
            (
                n, d.alpha10.get(), d.alpha.get()
            );
            averageBoundaryKernel<<<d.grid(nb), blockSize>>>
            (
                nb, d.alphaBc(), d.alpha10b.get(), d.alphab.get()
            );
            addScaledKernel<<<d.grid(nAll), blockSize>>>
            (
                nAll, 0.5, d.corr.get(), d.alphaPhi1.get()
            );
        }
        GPU_CHECK_LAUNCH();

        d.updatePhase2();
        correctInterface(deltaN);
    }

    return res;
}


void VoFSystem::getAlpha(double* alpha, double* alphab) const
{
    impl_->alpha.download(alpha);
    impl_->alphab.download(alphab);
}


void VoFSystem::getAlphaPhi1(double* alphaPhi1) const
{
    impl_->alphaPhi1.download(alphaPhi1);
}

} // End namespace gpuLinearSolvers


// ************************************************************************* //
