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
#include "gpuReadback.H"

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
                readback(host, ptr_, size_*sizeof(T))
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
constexpr int bcCoupled = static_cast<int>(VoFBc::coupled);


//- Processor (coupled) boundary faces: flag (1 for coupled faces), patch
//  weights and patch delta vectors of the boundary faces. The boundary
//  values of the coupled faces are the neighbour cell values.
struct CoupledView
{
    const int* flag;
    const double* w;
    const double* delta;
};


//- Interpolate across a coupled face: w*vP + (1 - w)*vN
//  (surfaceInterpolationScheme::interpolate on coupled patches)
__device__ inline double coupledFace
(
    const double w,
    const double vP,
    const double vN
)
{
    return w*vP + (1.0 - w)*vN;
}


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
    const CoupledView cp,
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
            double vf;
            if (f < nf)
            {
                vf = linearFace(f, own, nei, w, v);
            }
            else
            {
                const int b = f - nf;
                vf = cp.flag[b] ? coupledFace(cp.w[b], v[c], vb[b]) : vb[b];
            }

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
//  g = gc + n*(snGrad - (n & gc)), n = Sf/magSf, on the non-coupled faces
//  (the coupled faces take the neighbour cell gradient by exchange)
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
        if (bc.type[b] == bcCoupled) continue;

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
    const int* __restrict__ bCells,
    const CoupledView cp,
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
            const int b = f - nf;

            if (cp.flag[b])
            {
                const int c = bCells[b];
                const double wb = cp.w[b];
                x = coupledFace(wb, gx[c], gbx[b]);
                y = coupledFace(wb, gy[c], gby[b]);
                z = coupledFace(wb, gz[c], gbz[b]);
            }
            else
            {
                x = gbx[b];
                y = gby[b];
                z = gbz[b];
            }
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
//  values of K are those of the adjacent cells (extrapolated div), on the
//  coupled faces those of the neighbour cells (Kb).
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
    const double* __restrict__ Kb,
    const double* __restrict__ alpha,
    const double* __restrict__ alphab,
    const BcView bc,
    const CoupledView cp,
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

            if (cp.flag[b])
            {
                // processorFvPatchField::snGrad with the snGrad scheme
                // deltaCoeffs
                const double sKf =
                    coupledFace(cp.w[b], sigma*K[c], sigma*Kb[b]);
                stf[f] = sKf*(nonOrthDC[f]*(alphab[b] - alpha[c]));
            }
            else
            {
                stf[f] =
                    (sigma*K[c])
                   *patchSnGrad(bc, b, bDC[b], alphab[b], alpha[c]);
            }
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
    const double* __restrict__ gbx,
    const double* __restrict__ gby,
    const double* __restrict__ gbz,
    const int* __restrict__ bCells,
    const CoupledView cp,
    const double cAlpha,
    double* __restrict__ alphaPhi
)
{
    GRID_STRIDE(f, nAll)
    {
        double af;

        if (f >= nf && cp.flag[f - nf])
        {
            // Coupled face (LimitedScheme::calcLimiter coupled branch with
            // the patch delta, compression kept on coupled faces)
            const int b = f - nf;
            const int c = bCells[b];
            const double flux = phi[f];
            const double aP = alpha[c];
            const double aN = alphab[b];
            const double wb = cp.w[b];

            const double dx = cp.delta[3*b];
            const double dy = cp.delta[3*b + 1];
            const double dz = cp.delta[3*b + 2];

            const double gradf = aN - aP;
            const double gradcf =
                flux > 0
              ? dx*gx[c] + dy*gy[c] + dz*gz[c]
              : dx*gbx[b] + dy*gby[b] + dz*gbz[b];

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

            const double wl = lim*wb + (1.0 - lim)*pos0Of(flux);
            const double avl = coupledFace(wl, aP, aN);

            const double vff = coupledFace(wb, aP, aN);
            const double vfc =
                ((((cAlpha*signOf(flux))*vff)*(1 - vff))*nHatf[f])/magSf[f];

            af = avl + vfc;
        }
        else if (f < nf)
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

        if (t == bcCoupled)
        {
            // Neighbour value, set by exchange
        }
        else if (t == bcFixedValue)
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

        if (t == bcCoupled)
        {
            // coupledFvPatchField::value*Coeffs with the upwind weights
            const double wu = pos0Of(pf);
            vic = 1.0*wu;
            vbc = 1.0*(1.0 - wu);
        }
        else if (t == bcFixedValue)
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
    const int* __restrict__ cpl,
    const double rDeltaT,
    double* __restrict__ diag,
    double* __restrict__ source
)
{
    // The boundaryCoeffs of coupled faces are the interface coefficients of
    // the solver, not sources (fvMatrix::addBoundarySource without couples)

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
            if (!cpl[b]) s += bcoeff[b];
        }

        diag[c] = d;
        source[c] = s;
    }
}


//- fvMatrix::flux of the upwind matrix: faceH on the internal faces,
//  internalCoeffs*psi - boundaryCoeffs on the boundary faces, times the
//  neighbour value psib on the coupled faces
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
    const double* __restrict__ psib,
    const int* __restrict__ cpl,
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
            flux[f] =
                cpl[b]
              ? ic[b]*psi[bCells[b]] - bcoeff[b]*psib[b]
              : ic[b]*psi[bCells[b]] - bcoeff[b];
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
    const int* __restrict__ cpl,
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
        else if (cpl[f - nf] || (phi[f] + pc) > smallSqr)
        {
            const int c = bCells[f - nf];
            lambda[f] = fmin(lambda[f], pc > 0 ? lambdap[c] : lambdam[c]);
        }
    }
}


//- MULES::limiterCorr: minimum of the limiter across the coupled faces,
//  nbr the limiter of the same faces on the neighbour process
__global__ void coupledMinKernel
(
    const int nc,
    const int nf,
    const int* __restrict__ coupledFaces,
    const double* __restrict__ nbr,
    double* __restrict__ lambda
)
{
    GRID_STRIDE(k, nc)
    {
        const int f = nf + coupledFaces[k];
        lambda[f] = fmin(lambda[f], nbr[k]);
    }
}


//- Gather the values of the cells of the coupled faces (send buffer)
__global__ void gatherCellsKernel
(
    const int nc,
    const int* __restrict__ coupledFaces,
    const int* __restrict__ bCells,
    const double* __restrict__ v,
    double* __restrict__ buf
)
{
    GRID_STRIDE(k, nc)
    {
        buf[k] = v[bCells[coupledFaces[k]]];
    }
}


//- Gather the values of the coupled boundary faces of a face or boundary
//  field (offset nf for a field of all faces, 0 for boundary values)
__global__ void gatherFacesKernel
(
    const int nc,
    const int offset,
    const int* __restrict__ coupledFaces,
    const double* __restrict__ v,
    double* __restrict__ buf
)
{
    GRID_STRIDE(k, nc)
    {
        buf[k] = v[offset + coupledFaces[k]];
    }
}


//- Scatter the received neighbour values to the coupled boundary faces
__global__ void scatterFacesKernel
(
    const int nc,
    const int* __restrict__ coupledFaces,
    const double* __restrict__ buf,
    double* __restrict__ vb
)
{
    GRID_STRIDE(k, nc)
    {
        vb[coupledFaces[k]] = buf[k];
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


// * * * * * * * * * * * * * * * Momentum kernels  * * * * * * * * * * * * * //

//- Tensor field stored as 9 component arrays in OpenFOAM order
//  (xx xy xz yx yy yz zx zy zz)
struct TensorView
{
    double* c[9];
};


//- Mixture viscosity nu = mu/(a*rho1 + (1 - a)*rho2),
//  mu = a*rho1*nu1 + (1 - a)*rho2*nu2, a = min(max(alpha1, 0), 1)
__global__ void mixtureNuKernel
(
    const int n,
    const double* __restrict__ alpha,
    const double rho1,
    const double nu1,
    const double rho2,
    const double nu2,
    double* __restrict__ nu
)
{
    GRID_STRIDE(i, n)
    {
        const double a = fmin(fmax(alpha[i], 0.0), 1.0);
        const double mu = a*rho1*nu1 + (1.0 - a)*rho2*nu2;
        nu[i] = mu/(a*rho1 + (1.0 - a)*rho2);
    }
}


//- rhoPhi = alphaPhi1*rho1 + alphaPhi2*rho2
__global__ void rhoPhiKernel
(
    const int nAll,
    const double* __restrict__ alphaPhi1,
    const double* __restrict__ alphaPhi2,
    const double rho1,
    const double rho2,
    double* __restrict__ rhoPhi
)
{
    GRID_STRIDE(f, nAll)
    {
        rhoPhi[f] = alphaPhi1[f]*rho1 + alphaPhi2[f]*rho2;
    }
}


//- c = a*b
__global__ void productKernel
(
    const int n,
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ c
)
{
    GRID_STRIDE(i, n)
    {
        c[i] = a[i]*b[i];
    }
}


//- Function1s::Table::value with linear interpolation and clamped bounds
//  (as gpuSolidificationSystem)
__device__ inline double tableValue
(
    const int n,
    const double* __restrict__ x,
    const double* __restrict__ y,
    const double t
)
{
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


//- Density model of a phase
struct DensityModel
{
    int nTable;
    const double* x;
    const double* y;
    double rho;
    double beta;
    double TRef;
};


__device__ inline double phaseRho(const DensityModel& m, const double T)
{
    return
        m.nTable > 0
      ? tableValue(m.nTable, m.x, m.y, T)
      : m.rho*(1.0 - m.beta*(T - m.TRef));
}


//- Mixture density alpha1*rho1(T1) + alpha2*rho2(T2), alpha2 = 1 - alpha1
__global__ void mixtureDensityKernel
(
    const int n,
    const double* __restrict__ alpha1,
    const double* __restrict__ T1,
    const double* __restrict__ T2,
    const DensityModel m1,
    const DensityModel m2,
    const bool TDependent,
    double* __restrict__ rho
)
{
    GRID_STRIDE(i, n)
    {
        const double a1 = alpha1[i];
        const double a2 = 1 - a1;

        rho[i] =
            TDependent
          ? a1*phaseRho(m1, T1[i]) + a2*phaseRho(m2, T2[i])
          : a1*m1.rho + a2*m2.rho;
    }
}


//- devTauCorr = -(gamma)*dev2(T(grad(U))), gamma = rho*nu
__global__ void devTauCorrKernel
(
    const int n,
    const double* __restrict__ gamma,
    const TensorView G,
    TensorView Td
)
{
    GRID_STRIDE(c, n)
    {
        const double m = -gamma[c];
        const double tr = G.c[0][c] + G.c[4][c] + G.c[8][c];
        const double tt = (2.0/3.0)*tr;

        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                // Transpose: component ij of T(G) is G_ji
                double t = G.c[3*j + i][c];
                if (i == j) t = t - tt;
                Td.c[3*i + j][c] = m*t;
            }
        }
    }
}


//- Explicit sources of the momentum matrix of each cell:
//    Sdiv:  the linearUpwind correction of fvm::div(rhoPhi, U),
//           -V*surfaceIntegrate(rhoPhi*((Cf - C) & grad(U)_upwind))
//    Sdivc: fvm::divc(fvc::flux(devTauCorr), U),
//           -V*surfaceIntegrate(Sf & interpolate(devTauCorr))
__global__ void momentumExplicitKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ Sf,
    const double* __restrict__ Cf,
    const double* __restrict__ C,
    const double* __restrict__ V,
    const double* __restrict__ rhoPhi,
    const TensorView G,
    const TensorView Td,
    const TensorView Tdb,
    const TensorView Gb,
    const CoupledView cp,
    double* __restrict__ Sdivx,
    double* __restrict__ Sdivy,
    double* __restrict__ Sdivz,
    double* __restrict__ Sdivcx,
    double* __restrict__ Sdivcy,
    double* __restrict__ Sdivcz
)
{
    GRID_STRIDE(c, n)
    {
        double sd[3] = {0, 0, 0};
        double sc[3] = {0, 0, 0};

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);

            const double sx = Sf[3*f], sy = Sf[3*f + 1], sz = Sf[3*f + 2];

            if (f < nf)
            {
                const int o = own[f], ne = nei[f];
                const double F = rhoPhi[f];

                // linearUpwind::correction: upwind cell for faceFlux > 0
                const int u = (F > 0) ? o : ne;
                const double dx = Cf[3*f] - C[3*u];
                const double dy = Cf[3*f + 1] - C[3*u + 1];
                const double dz = Cf[3*f + 2] - C[3*u + 2];

                const double wf = w[f];

                for (int j = 0; j < 3; j++)
                {
                    const double corr =
                        dx*G.c[j][u] + dy*G.c[3 + j][u] + dz*G.c[6 + j][u];
                    const double flux = F*corr;

                    const double tx =
                        wf*(Td.c[j][o] - Td.c[j][ne]) + Td.c[j][ne];
                    const double ty =
                        wf*(Td.c[3 + j][o] - Td.c[3 + j][ne]) + Td.c[3 + j][ne];
                    const double tz =
                        wf*(Td.c[6 + j][o] - Td.c[6 + j][ne]) + Td.c[6 + j][ne];
                    const double tf = sx*tx + sy*ty + sz*tz;

                    if (code >= 0)
                    {
                        sd[j] += flux;
                        sc[j] += tf;
                    }
                    else
                    {
                        sd[j] -= flux;
                        sc[j] -= tf;
                    }
                }
            }
            else if (cp.flag[f - nf])
            {
                // Coupled face: linearUpwind::correction with the neighbour
                // gradient (Gb) and the patch delta for faceFlux <= 0, and
                // the coupled interpolate of devTauCorr (Tdb: neighbour)
                const int b = f - nf;
                const double F = rhoPhi[f];
                const double wb = cp.w[b];

                double dx, dy, dz;
                if (F > 0)
                {
                    dx = Cf[3*f] - C[3*c];
                    dy = Cf[3*f + 1] - C[3*c + 1];
                    dz = Cf[3*f + 2] - C[3*c + 2];
                }
                else
                {
                    dx = (Cf[3*f] - cp.delta[3*b]) - C[3*c];
                    dy = (Cf[3*f + 1] - cp.delta[3*b + 1]) - C[3*c + 1];
                    dz = (Cf[3*f + 2] - cp.delta[3*b + 2]) - C[3*c + 2];
                }

                for (int j = 0; j < 3; j++)
                {
                    const double corr =
                        F > 0
                      ? dx*G.c[j][c] + dy*G.c[3 + j][c] + dz*G.c[6 + j][c]
                      : dx*Gb.c[j][b] + dy*Gb.c[3 + j][b] + dz*Gb.c[6 + j][b];

                    const double tx = coupledFace(wb, Td.c[j][c], Tdb.c[j][b]);
                    const double ty =
                        coupledFace(wb, Td.c[3 + j][c], Tdb.c[3 + j][b]);
                    const double tz =
                        coupledFace(wb, Td.c[6 + j][c], Tdb.c[6 + j][b]);

                    sd[j] += F*corr;
                    sc[j] += sx*tx + sy*ty + sz*tz;
                }
            }
            else
            {
                // The linearUpwind correction is zero on non-coupled patches
                const int b = f - nf;
                for (int j = 0; j < 3; j++)
                {
                    sc[j] +=
                        sx*Tdb.c[j][b] + sy*Tdb.c[3 + j][b] + sz*Tdb.c[6 + j][b];
                }
            }
        }

        const double Vc = V[c];

        Sdivx[c] = -(Vc*(sd[0]/Vc));
        Sdivy[c] = -(Vc*(sd[1]/Vc));
        Sdivz[c] = -(Vc*(sd[2]/Vc));
        Sdivcx[c] = -(Vc*(sc[0]/Vc));
        Sdivcy[c] = -(Vc*(sc[1]/Vc));
        Sdivcz[c] = -(Vc*(sc[2]/Vc));
    }
}


//- Off-diagonal coefficients of the momentum matrix:
//  upwind fvm::div(rhoPhi, U) and -fvm::laplacian(gamma, U)
__global__ void momentumFaceKernel
(
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ w,
    const double* __restrict__ magSf,
    const double* __restrict__ nonOrthDC,
    const double* __restrict__ rhoPhi,
    const double* __restrict__ gamma,
    double* __restrict__ divUpper,
    double* __restrict__ divLower,
    double* __restrict__ lapUpper,
    double* __restrict__ upper,
    double* __restrict__ lower
)
{
    GRID_STRIDE(f, nf)
    {
        const double F = rhoPhi[f];
        const double l = (-pos0Of(F))*F;
        const double u = l + F;

        const double gf = linearFace(f, own, nei, w, gamma);
        const double lap = nonOrthDC[f]*(gf*magSf[f]);

        divUpper[f] = u;
        divLower[f] = l;
        lapUpper[f] = lap;
        upper[f] = u + (-lap);
        lower[f] = l + (-lap);
    }
}


//- Boundary coefficients of the momentum matrix (fixedValue and
//  zeroGradient U): div internal/boundary coefficients plus those of the
//  negated laplacian
__global__ void momentumBoundaryKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ type,
    const double* __restrict__ magSf,
    const double* __restrict__ bDC,
    const double* __restrict__ rhoPhi,
    const double* __restrict__ gammab,
    const double* __restrict__ Ubx,
    const double* __restrict__ Uby,
    const double* __restrict__ Ubz,
    const int* __restrict__ bCells,
    const double* __restrict__ gamma,
    const double* __restrict__ nonOrthDC,
    const CoupledView cp,
    double* __restrict__ icx,
    double* __restrict__ icy,
    double* __restrict__ icz,
    double* __restrict__ bcx,
    double* __restrict__ bcy,
    double* __restrict__ bcz
)
{
    GRID_STRIDE(b, nb)
    {
        const double F = rhoPhi[nf + b];
        const bool coupled = cp.flag[b];

        // Coupled faces: interpolated gamma and the laplacian deltaCoeffs
        const double dc = coupled ? nonOrthDC[nf + b] : bDC[b];
        const double pGamma =
            coupled
          ? coupledFace(cp.w[b], gamma[bCells[b]], gammab[b])*magSf[nf + b]
          : gammab[b]*magSf[nf + b];
        const bool fixed = type[b] == bcFixedValue;
        const double wu = pos0Of(F);

        const double vb[3] = {Ubx[b], Uby[b], Ubz[b]};
        double ic[3], bc[3];

        for (int k = 0; k < 3; k++)
        {
            double icDiv, bcDiv, icLap, bcLap;

            if (coupled)
            {
                // coupledFvPatchField value and gradient coefficients
                icDiv = F*(1.0*wu);
                bcDiv = (-F)*(1.0*(1.0 - wu));
                icLap = pGamma*(-dc);
                bcLap = (-pGamma)*dc;
            }
            else if (fixed)
            {
                icDiv = F*0.0;
                bcDiv = (-F)*vb[k];
                icLap = pGamma*(-dc);
                bcLap = (-pGamma)*(dc*vb[k]);
            }
            else
            {
                icDiv = F*1.0;
                bcDiv = (-F)*0.0;
                icLap = pGamma*0.0;
                bcLap = (-pGamma)*0.0;
            }

            ic[k] = icDiv + (-icLap);
            bc[k] = bcDiv + (-bcLap);
        }

        icx[b] = ic[0]; icy[b] = ic[1]; icz[b] = ic[2];
        bcx[b] = bc[0]; bcy[b] = bc[1]; bcz[b] = bc[2];
    }
}


//- Diagonal and source of the momentum matrix, fvMatrix::relax(alpha),
//  A() and H() of each cell
__global__ void momentumCellKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ V,
    const double* __restrict__ rho,
    const double* __restrict__ rho0,
    const double* __restrict__ divUpper,
    const double* __restrict__ divLower,
    const double* __restrict__ lapUpper,
    const double* __restrict__ upper,
    const double* __restrict__ lower,
    const TensorView U3,
    const TensorView ib,
    const TensorView S3,
    const int* __restrict__ cpl,
    const double rDeltaT,
    const double relax,
    double* __restrict__ diag,
    double* __restrict__ A,
    TensorView out
)
{
    // fvMatrix::relax on coupled faces: the x internalCoeff is added to the
    // diagonal and |x boundaryCoeff| to the off-diagonal sum, and the
    // internalCoeff removed again after relaxation

    // U3:  U (c[0..2]) and U0 (c[3..5]) of the cells
    // ib:  internalCoeffs (c[0..2]) and boundaryCoeffs (c[3..5])
    // S3:  Sdiv (c[0..2]) and Sdivc (c[3..5])
    // out: source (c[0..2])

    GRID_STRIDE(c, n)
    {
        const int kBegin = cellFacePtr[c];
        const int kEnd = cellFacePtr[c + 1];
        const double Vc = V[c];

        double divD = 0, lapD = 0, sumOff = 0;
        int kb = kBegin;

        for (; kb < kEnd; kb++)
        {
            const int code = cellFace[kb];
            if (faceOf(code) >= nf) break;

            if (code >= 0)
            {
                divD -= divLower[code];
                lapD -= lapUpper[code];
                sumOff += fabs(upper[code]);
            }
            else
            {
                divD -= divUpper[~code];
                lapD -= lapUpper[~code];
                sumOff += fabs(lower[~code]);
            }
        }

        const double D0 = (rDeltaT*rho[c])*Vc + divD + (-lapD);

        double S[3];
        for (int j = 0; j < 3; j++)
        {
            S[j] = (rDeltaT*rho0[c])*U3.c[3 + j][c]*Vc + S3.c[j][c];
            S[j] = S[j] + S3.c[3 + j][c];
        }

        // fvMatrix::relax
        double D = D0;
        if (relax > 0)
        {
            for (int k = kb; k < kEnd; k++)
            {
                const int b = cellFace[k] - nf;

                if (cpl[b])
                {
                    D += ib.c[0][b];
                    sumOff += fabs(ib.c[3][b]);
                }
                else
                {
                    const double m = fmax
                    (
                        fmax(fabs(ib.c[0][b]), fabs(ib.c[1][b])),
                        fabs(ib.c[2][b])
                    );
                    D += m;
                }
            }

            D = fmax(fabs(D), sumOff);
            D /= relax;

            for (int k = kb; k < kEnd; k++)
            {
                const int b = cellFace[k] - nf;

                if (cpl[b])
                {
                    D -= ib.c[0][b];
                }
                else
                {
                    D -= fmin(fmin(ib.c[0][b], ib.c[1][b]), ib.c[2][b]);
                }
            }

            for (int j = 0; j < 3; j++)
            {
                S[j] += (D - D0)*U3.c[j][c];
            }
        }

        diag[c] = D;

        // A = (diag + sum cmptAv(internalCoeffs))/V
        double DA = D;
        for (int k = kb; k < kEnd; k++)
        {
            const int b = cellFace[k] - nf;
            DA += (ib.c[0][b] + ib.c[1][b] + ib.c[2][b])/3;
        }
        A[c] = DA/Vc;

        for (int j = 0; j < 3; j++)
        {
            out.c[j][c] = S[j];
        }
    }
}


//- fvMatrix::H() of the momentum matrix for the current U
__global__ void momentumHKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const double* __restrict__ V,
    const double* __restrict__ upper,
    const double* __restrict__ lower,
    const TensorView U3,
    const TensorView ib,
    const TensorView S3,
    const int* __restrict__ cpl,
    TensorView H3
)
{
    // U3: U (c[0..2]) and boundary values (c[3..5]), ib: internalCoeffs
    // (c[0..2]) and boundaryCoeffs (c[3..5]), S3: source (c[0..2]),
    // H3: H (c[0..2]). The coupled faces add boundaryCoeffs times the
    // neighbour value (fvMatrix::addBoundarySource with couples).

    GRID_STRIDE(c, n)
    {
        const int kBegin = cellFacePtr[c];
        const int kEnd = cellFacePtr[c + 1];

        int kb = kBegin;
        while (kb < kEnd && faceOf(cellFace[kb]) < nf) kb++;

        for (int j = 0; j < 3; j++)
        {
            double bd = 0;
            for (int k = kb; k < kEnd; k++)
            {
                bd += ib.c[j][cellFace[k] - nf];
            }
            bd = -bd;
            for (int k = kb; k < kEnd; k++)
            {
                const int b = cellFace[k] - nf;
                bd += (ib.c[0][b] + ib.c[1][b] + ib.c[2][b])/3;
            }

            double Hl = 0;
            for (int k = kBegin; k < kb; k++)
            {
                const int code = cellFace[k];
                if (code >= 0)
                {
                    Hl -= upper[code]*U3.c[j][nei[code]];
                }
                else
                {
                    Hl -= lower[~code]*U3.c[j][own[~code]];
                }
            }

            double H = bd*U3.c[j][c];
            H += Hl + S3.c[j][c];

            for (int k = kb; k < kEnd; k++)
            {
                const int b = cellFace[k] - nf;
                H += cpl[b] ? ib.c[3 + j][b]*U3.c[3 + j][b] : ib.c[3 + j][b];
            }

            H3.c[j][c] = H/V[c];
        }
    }
}


// * * * * * * * * * * * * * * Pressure kernels  * * * * * * * * * * * * * * //

constexpr int pbcFixedFlux = static_cast<int>(VoFPressureBc::fixedFluxPressure);
constexpr int pbcPrghTotal = static_cast<int>(VoFPressureBc::prghTotalPressure);
constexpr int pbcFixedValue = static_cast<int>(VoFPressureBc::fixedValue);
constexpr int pbcCoupled = static_cast<int>(VoFPressureBc::coupled);
constexpr int pbcZeroGradient = static_cast<int>(VoFPressureBc::zeroGradient);


//- rAU = 1/A of the cells and of the boundary faces (A extrapolated), its
//  linear interpolate rAUf and rho*rAU of the cells
__global__ void rAUKernel
(
    const int n,
    const double* __restrict__ A,
    const double* __restrict__ rho,
    double* __restrict__ rAU,
    double* __restrict__ rhorAU
)
{
    GRID_STRIDE(c, n)
    {
        rAU[c] = 1.0/A[c];
        rhorAU[c] = rho[c]*rAU[c];
    }
}


__global__ void rAUfKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ bCells,
    const double* __restrict__ w,
    const double* __restrict__ A,
    const double* __restrict__ rAU,
    const double* __restrict__ rAUb,
    const CoupledView cp,
    double* __restrict__ rAUf
)
{
    GRID_STRIDE(f, nAll)
    {
        if (f < nf)
        {
            rAUf[f] = linearFace(f, own, nei, w, rAU);
        }
        else
        {
            const int b = f - nf;
            const int c = bCells[b];
            rAUf[f] =
                cp.flag[b]
              ? coupledFace(cp.w[b], rAU[c], rAUb[b])
              : 1.0/A[c];
        }
    }
}


//- HbyA = constrainHbyA(rAU*H, U, p_rgh) of the cells and boundary faces
__global__ void HbyAKernel
(
    const int n,
    const int nb,
    const int* __restrict__ bCells,
    const int* __restrict__ UType,
    const double* __restrict__ A,
    const double* __restrict__ rAU,
    const TensorView H3,
    TensorView HbyA3
)
{
    // H3: H (c[0..2]) and U boundary values (c[3..5])
    // HbyA3: HbyA of the cells (c[0..2]) and boundary faces (c[3..5])

    GRID_STRIDE(i, n + nb)
    {
        if (i < n)
        {
            for (int j = 0; j < 3; j++)
            {
                HbyA3.c[j][i] = rAU[i]*H3.c[j][i];
            }
        }
        else
        {
            const int b = i - n;
            const int c = bCells[b];

            // Coupled faces: the neighbour HbyA, set by exchange
            if (UType[b] == bcCoupled) continue;

            for (int j = 0; j < 3; j++)
            {
                HbyA3.c[3 + j][b] =
                    UType[b] == bcFixedValue
                  ? H3.c[3 + j][b]
                  : (1.0/A[c])*H3.c[j][c];
            }
        }
    }
}


//- phiHbyA = flux(HbyA) + interpolate(rho*rAU)*ddtCorr(U, phi) + phig,
//  phig = (stf - ghf*snGrad(rho))*rAUf*magSf
__global__ void phiHbyAKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ bCells,
    const double* __restrict__ w,
    const double* __restrict__ Sf,
    const double* __restrict__ magSf,
    const double* __restrict__ nonOrthDC,
    const double* __restrict__ bDC,
    const TensorView HbyA3,
    const TensorView U03,
    const double* __restrict__ phi0,
    const double* __restrict__ rhorAU,
    const double* __restrict__ rho,
    const double* __restrict__ rhob,
    const double* __restrict__ stf,
    const double* __restrict__ ghf,
    const double* __restrict__ rAUf,
    const double* __restrict__ rAUb,
    const CoupledView cp,
    const double rDeltaT,
    const double small,
    double* __restrict__ phig,
    double* __restrict__ phiHbyA
)
{
    // HbyA3: HbyA of the cells (c[0..2]) and boundary faces (c[3..5])
    // U03: U0 of the cells (c[0..2]) and boundary faces (c[3..5])

    GRID_STRIDE(f, nAll)
    {
        const double sx = Sf[3*f], sy = Sf[3*f + 1], sz = Sf[3*f + 2];

        double ph, snRho;

        if (f < nf)
        {
            const int o = own[f], ne = nei[f];
            const double wf = w[f];

            double h[3], u0[3];
            for (int j = 0; j < 3; j++)
            {
                h[j] = wf*(HbyA3.c[j][o] - HbyA3.c[j][ne]) + HbyA3.c[j][ne];
                u0[j] = wf*(U03.c[j][o] - U03.c[j][ne]) + U03.c[j][ne];
            }

            const double fluxH = sx*h[0] + sy*h[1] + sz*h[2];

            // EulerDdtScheme::fvcDdtPhiCorr with the flux normalised
            // ddtCouplingCoeff
            const double phiCorr = phi0[f] - (sx*u0[0] + sy*u0[1] + sz*u0[2]);
            const double coeff =
                1 - fmin(fabs(phiCorr)/(fabs(phi0[f]) + small), 1.0);
            const double ddtCorr = (coeff*rDeltaT)*phiCorr;

            const double rrf = linearFace(f, own, nei, w, rhorAU);

            ph = fluxH + rrf*ddtCorr;
            snRho = nonOrthDC[f]*(rho[ne] - rho[o]);
        }
        else if (cp.flag[f - nf])
        {
            // Coupled face: the neighbour values are the boundary values,
            // rho*rAU of the neighbour = rhob*rAUb, ddtCouplingCoeff kept
            const int b = f - nf;
            const int c = bCells[b];
            const double wb = cp.w[b];

            double h[3], u0[3];
            for (int j = 0; j < 3; j++)
            {
                h[j] = coupledFace(wb, HbyA3.c[j][c], HbyA3.c[3 + j][b]);
                u0[j] = coupledFace(wb, U03.c[j][c], U03.c[3 + j][b]);
            }

            const double fluxH = sx*h[0] + sy*h[1] + sz*h[2];

            const double phiCorr = phi0[f] - (sx*u0[0] + sy*u0[1] + sz*u0[2]);
            const double coeff =
                1 - fmin(fabs(phiCorr)/(fabs(phi0[f]) + small), 1.0);
            const double ddtCorr = (coeff*rDeltaT)*phiCorr;

            const double rrf = coupledFace(wb, rhorAU[c], rhob[b]*rAUb[b]);

            ph = fluxH + rrf*ddtCorr;
            snRho = nonOrthDC[f]*(rhob[b] - rho[c]);
        }
        else
        {
            // ddtCouplingCoeff is zero on non-coupled patches
            const int b = f - nf;
            ph = sx*HbyA3.c[3][b] + sy*HbyA3.c[4][b] + sz*HbyA3.c[5][b];
            snRho = bDC[b]*(rhob[b] - rho[bCells[b]]);
        }

        const double pg = ((stf[f] - ghf[f]*snRho)*rAUf[f])*magSf[f];

        phig[f] = pg;
        phiHbyA[f] = ph + pg;
    }
}


//- Update the p_rgh boundary conditions for the corrector:
//  fixedFluxPressure (constrainPressure): gradient =
//      (phiHbyA - (Sf & U))/(magSf*rAUf)
//  prghTotalPressure: p0 - 0.5*rho*neg(phi)*magSqr(U) - rho*ghf
__global__ void pressureBcKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ type,
    const double* __restrict__ Sf,
    const double* __restrict__ magSf,
    const double* __restrict__ phiHbyA,
    const double* __restrict__ phi,
    const double* __restrict__ rAUf,
    const double* __restrict__ rhob,
    const double* __restrict__ ghf,
    const double* __restrict__ p0,
    const double* __restrict__ Ubx,
    const double* __restrict__ Uby,
    const double* __restrict__ Ubz,
    double* __restrict__ grad,
    double* __restrict__ pb
)
{
    GRID_STRIDE(b, nb)
    {
        const int f = nf + b;
        const int t = type[b];

        if (t == pbcFixedFlux)
        {
            const double SfU =
                Sf[3*f]*Ubx[b] + Sf[3*f + 1]*Uby[b] + Sf[3*f + 2]*Ubz[b];
            grad[b] = (phiHbyA[f] - SfU)/(magSf[f]*rAUf[f]);
        }
        else if (t == pbcPrghTotal)
        {
            const double negPhi = (phi[f] < 0) ? 1 : 0;
            const double magSqrU = Ubx[b]*Ubx[b] + Uby[b]*Uby[b] + Ubz[b]*Ubz[b];
            const double K0mKp = (-0.5*negPhi)*magSqrU;
            const double p = p0[b] + rhob[b]*K0mKp;
            pb[b] = p - rhob[b]*ghf[f];
        }
    }
}


//- Coefficients of the p_rgh equation div(phiHbyA) - laplacian(rAUf, p_rgh)
//  (the negated laplacian): upper of the internal faces
__global__ void pressureFaceKernel
(
    const int nf,
    const double* __restrict__ magSf,
    const double* __restrict__ nonOrthDC,
    const double* __restrict__ rAUf,
    double* __restrict__ lapUpper,
    double* __restrict__ pUpper
)
{
    GRID_STRIDE(f, nf)
    {
        const double lap = nonOrthDC[f]*(rAUf[f]*magSf[f]);
        lapUpper[f] = lap;
        pUpper[f] = -lap;
    }
}


//- internalCoeffs and boundaryCoeffs of the p_rgh equation
__global__ void pressureBoundaryKernel
(
    const int nb,
    const int nf,
    const int* __restrict__ type,
    const double* __restrict__ magSf,
    const double* __restrict__ bDC,
    const double* __restrict__ rAUf,
    const double* __restrict__ grad,
    const double* __restrict__ pb,
    const double* __restrict__ nonOrthDC,
    double* __restrict__ ic,
    double* __restrict__ bc
)
{
    GRID_STRIDE(b, nb)
    {
        const int f = nf + b;
        const int t = type[b];
        const double pGamma = rAUf[f]*magSf[f];

        double i, k;

        if (t == pbcCoupled)
        {
            // coupledFvPatchField gradient coefficients with the laplacian
            // deltaCoeffs; bc is the processor interface coefficient
            const double dc = nonOrthDC[f];
            i = pGamma*(-dc);
            k = (-pGamma)*dc;
        }
        else if (t == pbcFixedFlux)
        {
            i = pGamma*0.0;
            k = (-pGamma)*grad[b];
        }
        else if (t == pbcPrghTotal || t == pbcFixedValue)
        {
            const double dc = bDC[b];
            i = pGamma*(-dc);
            k = (-pGamma)*(dc*pb[b]);
        }
        else
        {
            i = pGamma*0.0;
            k = (-pGamma)*0.0;
        }

        ic[b] = -i;
        bc[b] = -k;
    }
}


//- Diagonal (including the boundary contributions) and source (including
//  div(phiHbyA) and the boundary contributions) of the p_rgh equation
__global__ void pressureCellKernel
(
    const int n,
    const int nf,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ V,
    const double* __restrict__ lapUpper,
    const double* __restrict__ phiHbyA,
    const double* __restrict__ ic,
    const double* __restrict__ bc,
    const int* __restrict__ cpl,
    double* __restrict__ diag,
    double* __restrict__ source
)
{
    GRID_STRIDE(c, n)
    {
        double lapD = 0, s = 0;

        const int kEnd = cellFacePtr[c + 1];
        int k = cellFacePtr[c];

        for (; k < kEnd; k++)
        {
            const int code = cellFace[k];
            const int f = faceOf(code);
            if (f >= nf) break;

            lapD -= lapUpper[f];

            if (code >= 0)
            {
                s += phiHbyA[f];
            }
            else
            {
                s -= phiHbyA[f];
            }
        }

        const int kb = k;
        for (; k < kEnd; k++)
        {
            s += phiHbyA[cellFace[k]];
        }

        const double Vc = V[c];
        double d = -lapD;
        double src = -(Vc*(s/Vc));

        for (k = kb; k < kEnd; k++)
        {
            const int b = cellFace[k] - nf;
            d += ic[b];
            if (!cpl[b]) src += bc[b];
        }

        diag[c] = d;
        source[c] = src;
    }
}


//- p_rgh.correctBoundaryConditions(): fixedFluxPressure and zeroGradient
__global__ void pressureEvaluateKernel
(
    const int nb,
    const int* __restrict__ type,
    const int* __restrict__ bCells,
    const double* __restrict__ bDC,
    const double* __restrict__ grad,
    const double* __restrict__ p,
    double* __restrict__ pb
)
{
    GRID_STRIDE(b, nb)
    {
        const int t = type[b];
        const double pc = p[bCells[b]];

        if (t == pbcFixedFlux)
        {
            pb[b] = pc + grad[b]/bDC[b];
        }
        else if (t == pbcZeroGradient)
        {
            pb[b] = pc;
        }
    }
}


//- phi = phiHbyA + p_rghEqn.flux() and ssf = (phig + flux)/rAUf
__global__ void pressureFluxKernel
(
    const int nAll,
    const int nf,
    const int* __restrict__ own,
    const int* __restrict__ nei,
    const int* __restrict__ bCells,
    const double* __restrict__ pUpper,
    const double* __restrict__ ic,
    const double* __restrict__ bc,
    const double* __restrict__ p,
    const double* __restrict__ phiHbyA,
    const double* __restrict__ phig,
    const double* __restrict__ rAUf,
    const double* __restrict__ pb,
    const int* __restrict__ cpl,
    double* __restrict__ phi,
    double* __restrict__ ssf
)
{
    GRID_STRIDE(f, nAll)
    {
        double flux;

        if (f < nf)
        {
            flux = pUpper[f]*p[nei[f]] - pUpper[f]*p[own[f]];
        }
        else
        {
            const int b = f - nf;
            flux =
                cpl[b]
              ? ic[b]*p[bCells[b]] - bc[b]*pb[b]
              : ic[b]*p[bCells[b]] - bc[b];
        }

        phi[f] = phiHbyA[f] + flux;
        ssf[f] = (phig[f] + flux)/rAUf[f];
    }
}


//- U = HbyA + rAU*reconstruct(ssf) of the cells,
//  reconstruct = inv(surfaceSum(SfHat*Sf)) & surfaceSum(SfHat*ssf)
__global__ void reconstructUKernel
(
    const int n,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ SfHat,
    const double* __restrict__ ssf,
    const TensorView invT,
    const double* __restrict__ rAU,
    const TensorView HbyA3,
    TensorView U3
)
{
    GRID_STRIDE(c, n)
    {
        double v[3] = {0, 0, 0};

        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            const int f = faceOf(cellFace[k]);
            const double s = ssf[f];
            v[0] += SfHat[3*f]*s;
            v[1] += SfHat[3*f + 1]*s;
            v[2] += SfHat[3*f + 2]*s;
        }

        for (int i = 0; i < 3; i++)
        {
            const double rec =
                invT.c[3*i][c]*v[0]
              + invT.c[3*i + 1][c]*v[1]
              + invT.c[3*i + 2][c]*v[2];

            U3.c[i][c] = HbyA3.c[i][c] + rAU[c]*rec;
        }
    }
}


//- U.correctBoundaryConditions(): zeroGradient faces take the cell value
__global__ void UEvaluateKernel
(
    const int nb,
    const int* __restrict__ type,
    const int* __restrict__ bCells,
    const TensorView U3
)
{
    // U3: U of the cells (c[0..2]) and boundary faces (c[3..5])

    GRID_STRIDE(b, nb)
    {
        // Coupled faces: neighbour values, set by exchange
        if (type[b] != bcFixedValue && type[b] != bcCoupled)
        {
            const int c = bCells[b];
            for (int j = 0; j < 3; j++)
            {
                U3.c[3 + j][b] = U3.c[j][c];
            }
        }
    }
}


//- p = p_rgh + rho*gh of the cells and boundary faces
__global__ void pKernel
(
    const int n,
    const double* __restrict__ prgh,
    const double* __restrict__ rho,
    const double* __restrict__ gh,
    double* __restrict__ p
)
{
    GRID_STRIDE(i, n)
    {
        p[i] = prgh[i] + rho[i]*gh[i];
    }
}


//- flowRateInletVelocity with a mass flow rate and the rho field, no
//  profile: avgU = flowRate/sum(rho*magSf) (in face order)
__global__ void flowRateSumKernel
(
    const int start,
    const int size,
    const int nf,
    const double* __restrict__ rhob,
    const double* __restrict__ magSf,
    const double flowRate,
    const bool divide,
    double* __restrict__ avgU
)
{
    // divide false: the local sum only (summed over the processes and
    // divided on the host)

    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        double s = 0;
        for (int b = start; b < start + size; b++)
        {
            s += rhob[b]*magSf[nf + b];
        }
        *avgU = divide ? flowRate/s : s;
    }
}


//- U = -avgU*nf of the flowRateInletVelocity faces
__global__ void flowRateValueKernel
(
    const int start,
    const int size,
    const int nf,
    const double* __restrict__ SfHat,
    const double* __restrict__ avgU,
    double* __restrict__ Ubx,
    double* __restrict__ Uby,
    double* __restrict__ Ubz
)
{
    GRID_STRIDE(i, size)
    {
        const int b = start + i;
        const int f = nf + b;
        const double s = (-*avgU)*1.0;
        Ubx[b] = s*SfHat[3*f];
        Uby[b] = s*SfHat[3*f + 1];
        Ubz[b] = s*SfHat[3*f + 2];
    }
}


//- SfHat = Sf/magSf
__global__ void SfHatKernel
(
    const int nAll,
    const double* __restrict__ Sf,
    const double* __restrict__ magSf,
    double* __restrict__ SfHat
)
{
    GRID_STRIDE(f, nAll)
    {
        for (int j = 0; j < 3; j++)
        {
            SfHat[3*f + j] = Sf[3*f + j]/magSf[f];
        }
    }
}


//- Atomic max of non-negative doubles (ordered as their bit patterns)
__device__ inline void atomicMaxNonNeg(double* addr, const double v)
{
    atomicMax
    (
        reinterpret_cast<unsigned long long*>(addr),
        static_cast<unsigned long long>(__double_as_longlong(v))
    );
}


//- Courant numbers: r[0] = max(sumPhi/V), r[1] = max(nearInterface*sumPhi/V),
//  r[2] = sum(sumPhi), r[3] = sum(nearInterface*sumPhi), r[4] = sum(V)
__global__ void courantKernel
(
    const int n,
    const int* __restrict__ cellFacePtr,
    const int* __restrict__ cellFace,
    const double* __restrict__ V,
    const double* __restrict__ alpha,
    const double* __restrict__ phi,
    double* __restrict__ r
)
{
    // Reduced over the cells of the thread, then the warp
    double m0 = 0, m1 = 0, s2 = 0, s3 = 0, s4 = 0;

    GRID_STRIDE(c, n)
    {
        double s = 0;
        for (int k = cellFacePtr[c]; k < cellFacePtr[c + 1]; k++)
        {
            s += fabs(phi[faceOf(cellFace[k])]);
        }

        const double a = alpha[c];
        const double ni =
            ((a - 0.01) >= 0 ? 1.0 : 0.0)*((0.99 - a) >= 0 ? 1.0 : 0.0);
        const double sa = ni*s;

        m0 = fmax(m0, s/V[c]);
        m1 = fmax(m1, sa/V[c]);
        s2 += s;
        s3 += sa;
        s4 += V[c];
    }

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        m0 = fmax(m0, __shfl_down_sync(0xffffffff, m0, offset));
        m1 = fmax(m1, __shfl_down_sync(0xffffffff, m1, offset));
        s2 += __shfl_down_sync(0xffffffff, s2, offset);
        s3 += __shfl_down_sync(0xffffffff, s3, offset);
        s4 += __shfl_down_sync(0xffffffff, s4, offset);
    }

    if ((threadIdx.x & 31) == 0)
    {
        atomicMaxNonNeg(r, m0);
        atomicMaxNonNeg(r + 1, m1);
        atomicAdd(r + 2, s2);
        atomicAdd(r + 3, s3);
        atomicAdd(r + 4, s4);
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

    // Reductions of courantNumbers
    DevArray<double> courant;

    // Alpha transport
    DevArray<double> alphaPhi;

    // MULES alpha predictor
    DevArray<double> alpha0, alphaFixed, alpha10, alpha10b, alpha2, alpha2b;
    DevArray<double> upper, lower, ic, bcoeff, diag, source;
    DevArray<double> alphaPhi1, alphaPhi2, corr, lambda;
    DevArray<double> psiMaxn, psiMinn, sumPhip, mSumPhim, lambdam, lambdap;
    LduSystem alphaEqn;

    // Mixture
    DevArray<double> nu, nub, rho, rhob, rho0, gamma, gammab, rhoPhiF;
    DevArray<double> rhoTableX[2], rhoTableY[2];
    DensityModel densityModel[2] =
    {
        {0, nullptr, nullptr, 0, 0, 0},
        {0, nullptr, nullptr, 0, 0, 0}
    };

    // Momentum
    DevArray<double> Cf;
    DevArray<int> UBcType;
    DevVector U, Ub, U0, Sdiv, Sdivc, mSource, mIc, mBc, H;
    DevArray<double> G[9], Gb[9], Td[9], Tdb[9];
    DevArray<double> divUpper, divLower, lapUpper, mUpper, mLower, mDiag, A;

    // Pressure
    DevArray<double> SfHat, invT[9], gh, ghb, ghf, phi0;
    DevArray<int> pType;
    DevArray<double> prgh, prghb, pp, ppb, p0, pGrad;
    DevArray<double> rAU, rhorAU, rAUf, phiHbyA, phig, ssf;
    DevArray<double> pLapUpper, pUpper, pIc, pBc, pDiag, pSource, avgU;
    DevVector HbyA, HbyAb;
    LduSystem pEqn;

    // Processor (coupled) faces
    const Communicator* comm = nullptr;
    int nc = 0;
    std::vector<int> coupledHost;
    DevArray<int> coupledFaces, cplFlag;
    DevArray<double> bW, bDelta;
    DevArray<double> sendBuf, recvBuf, ifCoeffs;
    std::vector<double> sendHost, recvHost;

    // Neighbour values of the coupled faces
    DevArray<double> Kb, rAUb;
    DevVector U0b;

    CoupledView coupled() const
    {
        return CoupledView{cplFlag.get(), bW.get(), bDelta.get()};
    }

    //- Is boundary face b coupled
    bool cplFlagHost(const int b) const
    {
        return std::binary_search(coupledHost.begin(), coupledHost.end(), b);
    }

    //- Set the boundary condition type of the coupled faces
    void applyCoupledTypes(std::vector<int>& types, const int t) const
    {
        for (const int b : coupledHost) types[b] = t;
    }

    void applyCoupledTypes(DevArray<int>& types, const int t) const
    {
        if (coupledHost.empty()) return;
        std::vector<int> h(nb);
        types.download(h.data());
        applyCoupledTypes(h, t);
        types.upload(h);
    }

    //- Host to host exchange of the gathered send buffer
    void exchangeBuffers()
    {
        if (nc)
        {
            GPU_CHECK
            (
                cudaMemcpy
                (
                    sendHost.data(), sendBuf.get(), nc*sizeof(double),
                    cudaMemcpyDeviceToHost
                )
            );
        }

        comm->exchange(sendHost.data(), recvHost.data());

        if (nc)
        {
            GPU_CHECK
            (
                cudaMemcpy
                (
                    recvBuf.get(), recvHost.data(), nc*sizeof(double),
                    cudaMemcpyHostToDevice
                )
            );
        }
    }

    //- Processor patch evaluate: the boundary values vb of the coupled
    //  faces = the neighbour cell values of v. Collective: no-op in serial.
    void exchangeCells(const double* v, double* vb)
    {
        if (!comm) return;

        if (nc)
        {
            gatherCellsKernel<<<grid(nc), blockSize>>>
            (
                nc, coupledFaces.get(), bCells.get(), v, sendBuf.get()
            );
            GPU_CHECK_LAUNCH();
        }

        exchangeBuffers();

        if (nc)
        {
            scatterFacesKernel<<<grid(nc), blockSize>>>
            (
                nc, coupledFaces.get(), recvBuf.get(), vb
            );
            GPU_CHECK_LAUNCH();
        }
    }

    void exchangeCells(const DevVector& v, DevVector& vb)
    {
        for (int j = 0; j < 3; j++) exchangeCells(v[j], vb[j]);
    }

    //- Gather the values of the coupled faces of a boundary field (nb)
    //  into ifCoeffs (the interface coefficients of a matrix)
    void gatherInterfaceCoeffs(const double* vb)
    {
        if (nc)
        {
            gatherFacesKernel<<<grid(nc), blockSize>>>
            (
                nc, 0, coupledFaces.get(), vb, ifCoeffs.get()
            );
            GPU_CHECK_LAUNCH();
        }
    }

    //- U.correctBoundaryConditions()
    void evaluateU()
    {
        TensorView t;
        for (int j = 0; j < 3; j++)
        {
            t.c[j] = U[j];
            t.c[3 + j] = Ub[j];
            t.c[6 + j] = nullptr;
        }
        UEvaluateKernel<<<grid(nb), blockSize>>>
        (
            nb, UBcType.get(), bCells.get(), t
        );
        GPU_CHECK_LAUNCH();

        exchangeCells(U, Ub);
    }

    //- H() of the momentum matrix for the current U
    void momentumH()
    {
        momentumHKernel<<<grid(n), blockSize>>>
        (
            n, nf, cellFacePtr.get(), cellFace.get(), own.get(), nei.get(),
            V.get(), mUpper.get(), mLower.get(), view(U, Ub), view(mIc, mBc),
            view(mSource, mSource), cplFlag.get(), view(H, H)
        );
        GPU_CHECK_LAUNCH();
    }

    static TensorView view(const DevArray<double>* a)
    {
        TensorView t;
        for (int i = 0; i < 9; i++) t.c[i] = a[i].get();
        return t;
    }

    static TensorView view(const DevVector& a, const DevVector& b)
    {
        TensorView t;
        for (int i = 0; i < 3; i++)
        {
            t.c[i] = a[i];
            t.c[3 + i] = b[i];
            t.c[6 + i] = nullptr;
        }
        return t;
    }

    BcView UBc() const
    {
        return BcView{UBcType.get(), nullptr, nullptr, nullptr};
    }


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

        exchangeCells(alpha.get(), alphab.get());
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
                corr.get(), lambdam.get(), lambdap.get(), cplFlag.get(),
                smallSqr, lambda.get()
            );
            GPU_CHECK_LAUNCH();

            // Minimum of the limiter across the processor faces
            if (comm)
            {
                if (nc)
                {
                    gatherFacesKernel<<<grid(nc), blockSize>>>
                    (
                        nc, nf, coupledFaces.get(), lambda.get(),
                        sendBuf.get()
                    );
                    GPU_CHECK_LAUNCH();
                }

                exchangeBuffers();

                if (nc)
                {
                    coupledMinKernel<<<grid(nc), blockSize>>>
                    (
                        nc, nf, coupledFaces.get(), recvBuf.get(),
                        lambda.get()
                    );
                    GPU_CHECK_LAUNCH();
                }
            }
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
            w.get(), Sf.get(), V.get(), v.get(), vb.get(), coupled(),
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

        // gGrad.correctBoundaryConditions(): processor patch values
        exchangeCells(g, gb);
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

    // Mixture and momentum
    d.Cf.upload(m.Cf, 3*std::size_t(d.nAll));
    {
        const std::vector<int> types(d.nb, bcFixedValue);
        d.UBcType.upload(types);
    }
    for (DevArray<double>* a : {&d.nu, &d.rho, &d.rho0, &d.gamma,
        &d.mDiag, &d.A})
    {
        a->resize(d.n);
    }
    for (DevArray<double>* a : {&d.nub, &d.rhob, &d.gammab})
    {
        a->resize(d.nb);
    }
    for (DevArray<double>* a : {&d.divUpper, &d.divLower, &d.lapUpper,
        &d.mUpper, &d.mLower})
    {
        a->resize(d.nf);
    }
    d.rhoPhiF.resize(d.nAll);
    for (DevVector* v : {&d.U, &d.U0, &d.Sdiv, &d.Sdivc, &d.mSource, &d.H})
    {
        v->resize(d.n);
    }
    for (DevVector* v : {&d.Ub, &d.mIc, &d.mBc})
    {
        v->resize(d.nb);
    }
    for (int i = 0; i < 9; i++)
    {
        d.G[i].resize(d.n);
        d.Td[i].resize(d.n);
        d.Gb[i].resize(d.nb);
        d.Tdb[i].resize(d.nb);
    }

    // Pressure
    d.SfHat.resize(3*std::size_t(d.nAll));
    SfHatKernel<<<d.grid(d.nAll), blockSize>>>
    (
        d.nAll, d.Sf.get(), d.magSf.get(), d.SfHat.get()
    );
    GPU_CHECK_LAUNCH();
    {
        std::vector<double> h(d.n);
        for (int i = 0; i < 9; i++)
        {
            for (int c = 0; c < d.n; c++) h[c] = m.reconstructInv[9*c + i];
            d.invT[i].upload(h);
        }
    }
    {
        const std::vector<int> types
        (
            d.nb, static_cast<int>(VoFPressureBc::zeroGradient)
        );
        d.pType.upload(types);
    }
    for (DevArray<double>* a : {&d.gh, &d.prgh, &d.pp, &d.rAU, &d.rhorAU,
        &d.pDiag, &d.pSource})
    {
        a->resize(d.n);
    }
    for (DevArray<double>* a : {&d.ghb, &d.prghb, &d.ppb, &d.p0, &d.pGrad,
        &d.pIc, &d.pBc})
    {
        a->resize(d.nb);
    }
    for (DevArray<double>* a : {&d.pLapUpper, &d.pUpper})
    {
        a->resize(d.nf);
    }
    for (DevArray<double>* a : {&d.ghf, &d.phi0, &d.rAUf, &d.phiHbyA,
        &d.phig, &d.ssf})
    {
        a->resize(d.nAll);
    }
    d.avgU.resize(1);
    d.HbyA.resize(d.n);
    d.HbyAb.resize(d.nb);
    d.pEqn.setAddressing(d.n, d.nf, m.owner, m.neighbour);

    // Processor faces: none until setCoupled
    d.cplFlag.upload(std::vector<int>(d.nb, 0));
    d.bW.upload(std::vector<double>(d.nb, 1.0));
    d.bDelta.upload(std::vector<double>(3*std::size_t(d.nb), 0.0));
    d.Kb.resize(d.nb);
    d.rAUb.resize(d.nb);
    d.U0b.resize(d.nb);
}


void VoFSystem::setCoupled
(
    const int nCoupled,
    const int* faces,
    const double* weights,
    const double* delta,
    const Communicator* comm
)
{
    Impl& d = *impl_;

    if (d.comm)
    {
        throw std::runtime_error("setCoupled: already set");
    }
    if (nCoupled < 0 || (nCoupled && !(faces && weights && delta)))
    {
        throw std::runtime_error("setCoupled: invalid arguments");
    }
    if (!comm)
    {
        if (nCoupled)
        {
            throw std::runtime_error
            (
                "setCoupled: coupled faces require a communicator"
            );
        }
        return;
    }

    std::vector<int> flag(d.nb, 0);
    std::vector<double> w(d.nb, 1.0), dl(3*std::size_t(d.nb), 0.0);
    std::vector<int> faceCells(nCoupled);

    std::vector<int> bCellsHost(d.nb);
    d.bCells.download(bCellsHost.data());

    for (int k = 0; k < nCoupled; k++)
    {
        const int b = faces[k];
        if (b < 0 || b >= d.nb || (k && b <= faces[k - 1]))
        {
            throw std::runtime_error
            (
                "setCoupled: faces out of range or not increasing"
            );
        }
        flag[b] = 1;
        w[b] = weights[k];
        for (int j = 0; j < 3; j++) dl[3*b + j] = delta[3*k + j];
        faceCells[k] = bCellsHost[b];
    }

    d.comm = comm;
    d.nc = nCoupled;
    d.coupledHost.assign(faces, faces + nCoupled);
    d.coupledFaces.upload(d.coupledHost);
    d.cplFlag.upload(flag);
    d.bW.upload(w);
    d.bDelta.upload(dl);
    d.sendBuf.resize(nCoupled);
    d.recvBuf.resize(nCoupled);
    d.ifCoeffs.resize(nCoupled);
    d.sendHost.assign(nCoupled, 0.0);
    d.recvHost.assign(nCoupled, 0.0);

    // Boundary condition types of the coupled faces
    d.applyCoupledTypes(d.alphaBcType, bcCoupled);
    d.applyCoupledTypes(d.UBcType, bcCoupled);
    d.applyCoupledTypes(d.pType, pbcCoupled);

    // Processor interfaces of the alpha and p_rgh equations
    d.alphaEqn.setInterfaces(nCoupled, faceCells.data(), comm);
    d.pEqn.setInterfaces(nCoupled, faceCells.data(), comm);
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
    for (int b = 0; b < d.nb; b++)
    {
        t[b] = static_cast<int>(types[b]);
    }
    d.applyCoupledTypes(t, bcCoupled);

    bool mixed = false;
    for (int b = 0; b < d.nb; b++)
    {
        if (t[b] == bcCoupled && !d.cplFlagHost(b))
        {
            throw std::runtime_error
            (
                "setAlphaBoundary: coupled type on a face not given to"
                " setCoupled"
            );
        }
        mixed = mixed || t[b] == bcMixed;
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
        d.bCells.get(), d.coupled(), deltaN, d.nHatf.get()
    );

    curvatureKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.cellFacePtr.get(), d.cellFace.get(), d.V.get(),
        d.nHatf.get(), d.K.get()
    );
    GPU_CHECK_LAUNCH();

    // K boundary values (processor patches: neighbour K)
    d.exchangeCells(d.K.get(), d.Kb.get());
}


void VoFSystem::surfaceTensionForce(const double sigma)
{
    Impl& d = *impl_;

    surfaceTensionForceKernel<<<d.grid(d.nAll), blockSize>>>
    (
        d.nAll, d.nf, d.own.get(), d.nei.get(), d.bCells.get(), d.w.get(),
        d.nonOrthDC.get(), d.bDC.get(), d.K.get(), d.Kb.get(), d.alpha.get(),
        d.alphab.get(), d.alphaBc(), d.coupled(), sigma, d.stf.get()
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
        d.gradAlphab[0], d.gradAlphab[1], d.gradAlphab[2], d.bCells.get(),
        d.coupled(), cAlpha, d.alphaPhi.get()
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
        d.alpha0.get(), d.cplFlag.get(), rDeltaT, d.diag.get(),
        d.source.get()
    );
    GPU_CHECK_LAUNCH();

    d.alphaEqn.setCoeffs(d.diag.get(), d.upper.get(), d.lower.get(), true);

    if (d.comm)
    {
        d.gatherInterfaceCoeffs(d.bcoeff.get());
        d.alphaEqn.setInterfaceCoeffs(d.ifCoeffs.get(), true);
    }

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
        d.alphab.get(), d.cplFlag.get(), d.alphaPhi1.get()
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


void VoFSystem::setAlphaPhi1(const double* alphaPhi1)
{
    Impl& d = *impl_;
    d.alphaPhi1.upload(alphaPhi1, d.nAll);
    subtractKernel<<<d.grid(d.nAll), blockSize>>>
    (
        d.nAll, d.phi.get(), d.alphaPhi1.get(), d.alphaPhi2.get()
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::mixtureViscosity
(
    const double rho1,
    const double nu1,
    const double rho2,
    const double nu2
)
{
    Impl& d = *impl_;

    mixtureNuKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.alpha.get(), rho1, nu1, rho2, nu2, d.nu.get()
    );
    mixtureNuKernel<<<d.grid(d.nb), blockSize>>>
    (
        d.nb, d.alphab.get(), rho1, nu1, rho2, nu2, d.nub.get()
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::rhoPhi(const double rho1, const double rho2)
{
    Impl& d = *impl_;

    rhoPhiKernel<<<d.grid(d.nAll), blockSize>>>
    (
        d.nAll, d.alphaPhi1.get(), d.alphaPhi2.get(), rho1, rho2,
        d.rhoPhiF.get()
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::setRho(const double* rho, const double* rhob)
{
    Impl& d = *impl_;
    d.rho.upload(rho, d.n);
    d.rhob.upload(rhob, d.nb);
}


void VoFSystem::setRhoOld(const double* rho0)
{
    Impl& d = *impl_;
    d.rho0.upload(rho0, d.n);
}


void VoFSystem::setDensityModel
(
    const int k,
    const double rho,
    const double beta,
    const double TRef,
    const int nTable,
    const double* tableT,
    const double* tableRho
)
{
    Impl& d = *impl_;

    if (k < 0 || k > 1)
    {
        throw std::runtime_error("setDensityModel: phase index out of range");
    }

    DensityModel& m = d.densityModel[k];
    m.rho = rho;
    m.beta = beta;
    m.TRef = TRef;
    m.nTable = std::max(nTable, 0);

    if (m.nTable)
    {
        d.rhoTableX[k].upload(tableT, m.nTable);
        d.rhoTableY[k].upload(tableRho, m.nTable);
    }

    m.x = d.rhoTableX[k].get();
    m.y = d.rhoTableY[k].get();
}


void VoFSystem::mixtureDensity
(
    const double* T1,
    const double* T1b,
    const double* T2,
    const double* T2b
)
{
    Impl& d = *impl_;

    // As incompressibleThermalTwoPhaseVoFMixture::correct()
    const double small = ofSmall;
    const bool TDependent =
        d.densityModel[0].nTable > 0
     || d.densityModel[1].nTable > 0
     || std::fabs(d.densityModel[0].beta) > small
     || std::fabs(d.densityModel[1].beta) > small;

    mixtureDensityKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.alpha.get(), T1, T2, d.densityModel[0], d.densityModel[1],
        TDependent, d.rho.get()
    );
    mixtureDensityKernel<<<d.grid(d.nb), blockSize>>>
    (
        d.nb, d.alphab.get(), T1b, T2b, d.densityModel[0],
        d.densityModel[1], TDependent, d.rhob.get()
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::flowFields(const double* ptrs[8]) const
{
    const Impl& d = *impl_;
    ptrs[0] = d.alpha.get();
    ptrs[1] = d.alphab.get();
    ptrs[2] = d.alphaPhi1.get();
    ptrs[3] = d.alphaPhi2.get();
    ptrs[4] = d.phi.get();
    ptrs[5] = d.gradAlpha[0];
    ptrs[6] = d.gradAlpha[1];
    ptrs[7] = d.gradAlpha[2];
}


void VoFSystem::getRho(double* rho, double* rhob) const
{
    impl_->rho.download(rho);
    impl_->rhob.download(rhob);
}


void VoFSystem::storeRhoOld()
{
    Impl& d = *impl_;
    copyDevice(d.rho0, d.rho);
}


void VoFSystem::zeroFluxes()
{
    Impl& d = *impl_;
    for (DevArray<double>* a : {&d.phi, &d.alphaPhi1, &d.alphaPhi2,
        &d.rhoPhiF})
    {
        fillKernel<<<d.grid(d.nAll), blockSize>>>(d.nAll, 0.0, a->get());
    }
    GPU_CHECK_LAUNCH();
}


void VoFSystem::courantNumbers
(
    double& CoMax,
    double& CoMean,
    double& alphaCoMax,
    double& alphaCoMean
) const
{
    Impl& d = *impl_;

    DevArray<double>& r = d.courant;
    r.upload(std::vector<double>(5, 0.0));

    courantKernel<<<d.grid(d.n), blockSize>>>
    (
        d.n, d.cellFacePtr.get(), d.cellFace.get(), d.V.get(),
        d.alpha.get(), d.phi.get(), r.get()
    );
    GPU_CHECK_LAUNCH();

    double h[5];
    GPU_CHECK
    (
        readback(h, r.get(), 5*sizeof(double))
    );

    if (d.comm)
    {
        d.comm->max(h, 2);
        d.comm->sum(h + 2, 3);
    }

    CoMax = h[0];
    alphaCoMax = h[1];
    CoMean = h[2]/h[4];
    alphaCoMean = h[3]/h[4];
}


void VoFSystem::setU(const double* U, const double* Ub)
{
    Impl& d = *impl_;
    d.U.upload(U, d.n);
    d.Ub.upload(Ub, d.nb);
}


void VoFSystem::setUOld(const double* U0)
{
    Impl& d = *impl_;
    d.U0.upload(U0, d.n);

    // Old-time values of the processor patches: neighbour U0
    d.exchangeCells(d.U0, d.U0b);
}


void VoFSystem::storeMomentumOld()
{
    Impl& d = *impl_;
    for (int i = 0; i < 3; i++)
    {
        copyDevice(d.U0.c[i], d.U.c[i]);
        copyDevice(d.U0b.c[i], d.Ub.c[i]);
    }
    copyDevice(d.rho0, d.rho);
    copyDevice(d.phi0, d.phi);
}


void VoFSystem::setUBoundary(const VoFBc* types)
{
    Impl& d = *impl_;

    std::vector<int> t(d.nb);
    for (int b = 0; b < d.nb; b++)
    {
        if
        (
            types[b] == VoFBc::mixed
         || (types[b] == VoFBc::coupled && !d.cplFlagHost(b))
        )
        {
            throw std::runtime_error
            (
                "setUBoundary: only fixedValue, zeroGradient and the"
                " processor faces are supported"
            );
        }
        t[b] = static_cast<int>(types[b]);
    }
    d.applyCoupledTypes(t, bcCoupled);

    d.UBcType.upload(t);
}


void VoFSystem::momentumMatrix
(
    const double deltaT,
    const double relaxationFactor
)
{
    Impl& d = *impl_;
    const int n = d.n, nf = d.nf, nb = d.nb;

    // gamma = rho*nuEff of the cells and boundary faces
    productKernel<<<d.grid(n), blockSize>>>
    (
        n, d.rho.get(), d.nu.get(), d.gamma.get()
    );
    productKernel<<<d.grid(nb), blockSize>>>
    (
        nb, d.rhob.get(), d.nub.get(), d.gammab.get()
    );

    // grad(U) (Gauss linear) component by component: G_ij = d(U_j)/dx_i
    for (int j = 0; j < 3; j++)
    {
        gaussGradKernel<<<d.grid(n), blockSize>>>
        (
            n, nf, d.cellFacePtr.get(), d.cellFace.get(), d.own.get(),
            d.nei.get(), d.w.get(), d.Sf.get(), d.V.get(), d.U[j], d.Ub[j],
            d.coupled(), d.G[j].get(), d.G[3 + j].get(), d.G[6 + j].get()
        );

        if (nb)
        {
            gradBoundaryKernel<<<d.grid(nb), blockSize>>>
            (
                nb, nf, d.bCells.get(), d.Sf.get(), d.magSf.get(),
                d.bDC.get(), d.UBc(), d.U[j], d.Ub[j],
                d.G[j].get(), d.G[3 + j].get(), d.G[6 + j].get(),
                d.Gb[j].get(), d.Gb[3 + j].get(), d.Gb[6 + j].get()
            );
        }
    }

    // grad(U) of the processor patches: neighbour cell gradient
    for (int i = 0; i < 9; i++)
    {
        d.exchangeCells(d.G[i].get(), d.Gb[i].get());
    }

    devTauCorrKernel<<<d.grid(n), blockSize>>>
    (
        n, d.gamma.get(), Impl::view(d.G), Impl::view(d.Td)
    );
    devTauCorrKernel<<<d.grid(nb), blockSize>>>
    (
        nb, d.gammab.get(), Impl::view(d.Gb), Impl::view(d.Tdb)
    );

    momentumExplicitKernel<<<d.grid(n), blockSize>>>
    (
        n, nf, d.cellFacePtr.get(), d.cellFace.get(), d.own.get(),
        d.nei.get(), d.w.get(), d.Sf.get(), d.Cf.get(), d.C.get(),
        d.V.get(), d.rhoPhiF.get(), Impl::view(d.G), Impl::view(d.Td),
        Impl::view(d.Tdb), Impl::view(d.Gb), d.coupled(),
        d.Sdiv[0], d.Sdiv[1], d.Sdiv[2],
        d.Sdivc[0], d.Sdivc[1], d.Sdivc[2]
    );

    momentumFaceKernel<<<d.grid(nf), blockSize>>>
    (
        nf, d.own.get(), d.nei.get(), d.w.get(), d.magSf.get(),
        d.nonOrthDC.get(), d.rhoPhiF.get(), d.gamma.get(),
        d.divUpper.get(), d.divLower.get(), d.lapUpper.get(),
        d.mUpper.get(), d.mLower.get()
    );

    if (nb)
    {
        momentumBoundaryKernel<<<d.grid(nb), blockSize>>>
        (
            nb, nf, d.UBcType.get(), d.magSf.get(), d.bDC.get(),
            d.rhoPhiF.get(), d.gammab.get(), d.Ub[0], d.Ub[1], d.Ub[2],
            d.bCells.get(), d.gamma.get(), d.nonOrthDC.get(), d.coupled(),
            d.mIc[0], d.mIc[1], d.mIc[2], d.mBc[0], d.mBc[1], d.mBc[2]
        );
    }

    momentumCellKernel<<<d.grid(n), blockSize>>>
    (
        n, nf, d.cellFacePtr.get(), d.cellFace.get(), d.own.get(),
        d.nei.get(), d.V.get(), d.rho.get(), d.rho0.get(),
        d.divUpper.get(), d.divLower.get(), d.lapUpper.get(),
        d.mUpper.get(), d.mLower.get(),
        Impl::view(d.U, d.U0), Impl::view(d.mIc, d.mBc),
        Impl::view(d.Sdiv, d.Sdivc), d.cplFlag.get(), 1.0/deltaT,
        relaxationFactor,
        d.mDiag.get(), d.A.get(), Impl::view(d.mSource, d.H)
    );
    GPU_CHECK_LAUNCH();

    d.momentumH();
}


void VoFSystem::updateFlowRateInlet
(
    const int start,
    const int size,
    const double flowRate
)
{
    Impl& d = *impl_;

    if (start < 0 || size < 0 || start + size > d.nb)
    {
        throw std::runtime_error("updateFlowRateInlet: faces out of range");
    }

    // gSum(rho*magSf): local sum, then the sum over the processes
    flowRateSumKernel<<<1, 1>>>
    (
        start, size, d.nf, d.rhob.get(), d.magSf.get(), flowRate, !d.comm,
        d.avgU.get()
    );
    GPU_CHECK_LAUNCH();

    if (d.comm)
    {
        double s = 0;
        GPU_CHECK
        (
            readback(&s, d.avgU.get(), sizeof(double))
        );
        d.comm->sum(&s, 1);
        const double avgU = flowRate/s;
        GPU_CHECK
        (
            cudaMemcpy
            (
                d.avgU.get(), &avgU, sizeof(double), cudaMemcpyHostToDevice
            )
        );
    }

    flowRateValueKernel<<<d.grid(size), blockSize>>>
    (
        start, size, d.nf, d.SfHat.get(), d.avgU.get(),
        d.Ub[0], d.Ub[1], d.Ub[2]
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::setBuoyancy
(
    const double* gh,
    const double* ghb,
    const double* ghf
)
{
    Impl& d = *impl_;
    d.gh.upload(gh, d.n);
    d.ghb.upload(ghb, d.nb);
    d.ghf.upload(ghf, d.nAll);
}


void VoFSystem::setPrgh(const double* p_rgh, const double* p_rghb)
{
    Impl& d = *impl_;
    d.prgh.upload(p_rgh, d.n);
    d.prghb.upload(p_rghb, d.nb);
}


void VoFSystem::setPrghBoundary
(
    const VoFPressureBc* types,
    const double* p0
)
{
    Impl& d = *impl_;

    std::vector<int> t(d.nb);
    for (int b = 0; b < d.nb; b++)
    {
        t[b] = static_cast<int>(types[b]);
        if (t[b] == pbcCoupled && !d.cplFlagHost(b))
        {
            throw std::runtime_error
            (
                "setPrghBoundary: coupled type on a face not given to"
                " setCoupled"
            );
        }
    }
    d.applyCoupledTypes(t, pbcCoupled);

    bool total = false;
    double fixes = 0;
    for (int b = 0; b < d.nb; b++)
    {
        total = total || t[b] == pbcPrghTotal;
        if (t[b] == pbcPrghTotal || t[b] == pbcFixedValue) fixes = 1;
    }

    // The reference level is set if any process fixes the value
    if (d.comm) d.comm->max(&fixes, 1);
    const bool fixesValue = fixes > 0;

    if (!fixesValue)
    {
        throw std::runtime_error
        (
            "setPrghBoundary: p_rgh requires a reference level, which is not"
            " supported"
        );
    }
    if (total && !p0)
    {
        throw std::runtime_error
        (
            "setPrghBoundary: prghTotalPressure faces require p0"
        );
    }

    d.pType.upload(t);
    if (p0) d.p0.upload(p0, d.nb);
}


void VoFSystem::setPhiOld(const double* phi0)
{
    Impl& d = *impl_;
    d.phi0.upload(phi0, d.nAll);
}


void VoFSystem::pressureCorrector
(
    const double deltaT,
    const double sigma,
    const int nCorr,
    const Controls& controls,
    const Controls& finalControls,
    const bool finalIter,
    Result* results
)
{
    Impl& d = *impl_;
    const int n = d.n, nf = d.nf, nb = d.nb, nAll = d.nAll;

    const double rDeltaT = 1.0/deltaT;

    // The surface tension force of the current alpha1 and K
    surfaceTensionForce(sigma);

    // setrAU and rAUf
    rAUKernel<<<d.grid(n), blockSize>>>
    (
        n, d.A.get(), d.rho.get(), d.rAU.get(), d.rhorAU.get()
    );
    GPU_CHECK_LAUNCH();

    // rAU of the processor patches: 1/A of the neighbour cells
    d.exchangeCells(d.rAU.get(), d.rAUb.get());

    rAUfKernel<<<d.grid(nAll), blockSize>>>
    (
        nAll, nf, d.own.get(), d.nei.get(), d.bCells.get(), d.w.get(),
        d.A.get(), d.rAU.get(), d.rAUb.get(), d.coupled(), d.rAUf.get()
    );
    GPU_CHECK_LAUNCH();

    for (int corr = 1; corr <= nCorr; corr++)
    {
        // HbyA (H of the current U)
        if (corr > 1) d.momentumH();

        HbyAKernel<<<d.grid(n + nb), blockSize>>>
        (
            n, nb, d.bCells.get(), d.UBcType.get(), d.A.get(), d.rAU.get(),
            Impl::view(d.H, d.Ub), Impl::view(d.HbyA, d.HbyAb)
        );
        GPU_CHECK_LAUNCH();

        // HbyA of the processor patches: the neighbour cell values
        d.exchangeCells(d.HbyA, d.HbyAb);

        phiHbyAKernel<<<d.grid(nAll), blockSize>>>
        (
            nAll, nf, d.own.get(), d.nei.get(), d.bCells.get(), d.w.get(),
            d.Sf.get(), d.magSf.get(), d.nonOrthDC.get(), d.bDC.get(),
            Impl::view(d.HbyA, d.HbyAb), Impl::view(d.U0, d.U0b),
            d.phi0.get(), d.rhorAU.get(), d.rho.get(), d.rhob.get(),
            d.stf.get(), d.ghf.get(), d.rAUf.get(), d.rAUb.get(), d.coupled(),
            rDeltaT, ofSmall, d.phig.get(), d.phiHbyA.get()
        );

        // constrainPressure and the p_rgh boundary update
        pressureBcKernel<<<d.grid(nb), blockSize>>>
        (
            nb, nf, d.pType.get(), d.Sf.get(), d.magSf.get(),
            d.phiHbyA.get(), d.phi.get(), d.rAUf.get(), d.rhob.get(),
            d.ghf.get(), d.p0.get(), d.Ub[0], d.Ub[1], d.Ub[2],
            d.pGrad.get(), d.prghb.get()
        );

        // p_rgh equation
        pressureFaceKernel<<<d.grid(nf), blockSize>>>
        (
            nf, d.magSf.get(), d.nonOrthDC.get(), d.rAUf.get(),
            d.pLapUpper.get(), d.pUpper.get()
        );
        pressureBoundaryKernel<<<d.grid(nb), blockSize>>>
        (
            nb, nf, d.pType.get(), d.magSf.get(), d.bDC.get(),
            d.rAUf.get(), d.pGrad.get(), d.prghb.get(), d.nonOrthDC.get(),
            d.pIc.get(), d.pBc.get()
        );
        pressureCellKernel<<<d.grid(n), blockSize>>>
        (
            n, nf, d.cellFacePtr.get(), d.cellFace.get(), d.V.get(),
            d.pLapUpper.get(), d.phiHbyA.get(), d.pIc.get(), d.pBc.get(),
            d.cplFlag.get(), d.pDiag.get(), d.pSource.get()
        );
        GPU_CHECK_LAUNCH();

        // The matrix depends on rAUf only, so it is the same for all
        // correctors: keep it and its AMG hierarchy
        if (corr == 1)
        {
            d.pEqn.setCoeffs(d.pDiag.get(), d.pUpper.get(), nullptr, true);

            if (d.comm)
            {
                d.gatherInterfaceCoeffs(d.pBc.get());
                d.pEqn.setInterfaceCoeffs(d.ifCoeffs.get(), true);
            }
        }

        const bool isFinal = finalIter && corr == nCorr;

        const Result res = d.pEqn.solve
        (
            Method::PCG, d.prgh.get(), d.pSource.get(),
            isFinal ? finalControls : controls, true
        );
        if (results) results[corr - 1] = res;

        pressureEvaluateKernel<<<d.grid(nb), blockSize>>>
        (
            nb, d.pType.get(), d.bCells.get(), d.bDC.get(), d.pGrad.get(),
            d.prgh.get(), d.prghb.get()
        );
        GPU_CHECK_LAUNCH();

        // p_rgh of the processor patches: neighbour cell values
        d.exchangeCells(d.prgh.get(), d.prghb.get());

        // phi and U
        pressureFluxKernel<<<d.grid(nAll), blockSize>>>
        (
            nAll, nf, d.own.get(), d.nei.get(), d.bCells.get(),
            d.pUpper.get(), d.pIc.get(), d.pBc.get(), d.prgh.get(),
            d.phiHbyA.get(), d.phig.get(), d.rAUf.get(), d.prghb.get(),
            d.cplFlag.get(), d.phi.get(), d.ssf.get()
        );
        reconstructUKernel<<<d.grid(n), blockSize>>>
        (
            n, d.cellFacePtr.get(), d.cellFace.get(), d.SfHat.get(),
            d.ssf.get(), Impl::view(d.invT), d.rAU.get(),
            Impl::view(d.HbyA, d.HbyA), Impl::view(d.U, d.U)
        );
        GPU_CHECK_LAUNCH();

        d.evaluateU();
    }

    // p = p_rgh + rho*gh
    pKernel<<<d.grid(n), blockSize>>>
    (
        n, d.prgh.get(), d.rho.get(), d.gh.get(), d.pp.get()
    );
    pKernel<<<d.grid(nb), blockSize>>>
    (
        nb, d.prghb.get(), d.rhob.get(), d.ghb.get(), d.ppb.get()
    );
    GPU_CHECK_LAUNCH();
}


void VoFSystem::getU(double* U, double* Ub) const
{
    impl_->U.download(U);
    impl_->Ub.download(Ub);
}


void VoFSystem::getPhi(double* phi) const
{
    impl_->phi.download(phi);
}


void VoFSystem::getPressure
(
    double* p_rgh,
    double* p_rghb,
    double* p,
    double* pb
) const
{
    impl_->prgh.download(p_rgh);
    impl_->prghb.download(p_rghb);
    impl_->pp.download(p);
    impl_->ppb.download(pb);
}


void VoFSystem::getNu(double* nu, double* nub) const
{
    impl_->nu.download(nu);
    impl_->nub.download(nub);
}


void VoFSystem::getRhoPhi(double* rhoPhi) const
{
    impl_->rhoPhiF.download(rhoPhi);
}


void VoFSystem::getGradU(double* gradU) const
{
    const Impl& d = *impl_;
    std::vector<double> h(d.n);
    for (int i = 0; i < 9; i++)
    {
        d.G[i].download(h.data());
        for (int c = 0; c < d.n; c++) gradU[9*std::size_t(c) + i] = h[c];
    }
}


void VoFSystem::getMomentumMatrix
(
    double* diag,
    double* upper,
    double* lower,
    double* source,
    double* internalCoeffs,
    double* boundaryCoeffs
) const
{
    const Impl& d = *impl_;
    d.mDiag.download(diag);
    d.mUpper.download(upper);
    d.mLower.download(lower);
    d.mSource.download(source);
    d.mIc.download(internalCoeffs);
    d.mBc.download(boundaryCoeffs);
}


void VoFSystem::getAH(double* A, double* H) const
{
    impl_->A.download(A);
    impl_->H.download(H);
}

} // End namespace gpuLinearSolvers


// ************************************************************************* //
