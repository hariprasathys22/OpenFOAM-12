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


    int grid(const int size) const
    {
        return std::max(1, std::min((size + blockSize - 1)/blockSize, maxGrid));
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

} // End namespace gpuLinearSolvers


// ************************************************************************* //
