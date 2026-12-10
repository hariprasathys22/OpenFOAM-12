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

Class
    gpuLinearSolvers::VoFSystem

Description
    Plain C++ interface to the GPU implementation of the two-phase VoF
    operators of the filling phase (incompressibleVoFEnergy, Phase 1).
    The mesh geometry and the fields are held on the GPU; every operator
    follows the corresponding OpenFOAM code in the same order of floating
    point operations so that the results agree to round-off:

      - interface properties (interfaceProperties::calculateK):
        grad(alpha) (Gauss linear, gaussGrad boundary correction), the face
        unit normal flux nHatf and the curvature K = -div(nHatf)
      - surfaceTensionForce = interpolate(sigma*K)*snGrad(alpha)
      - the compressive alpha flux
        fvc::flux(phi, alpha, Gauss interfaceCompression vanLeer cAlpha)

    Faces are numbered internal faces first, followed by the faces of all
    non-empty patches. Vectors are passed as interleaved (x y z) triplets.

    All errors are reported by throwing std::runtime_error.

SourceFiles
    gpuVoFSystem.cu

\*---------------------------------------------------------------------------*/

#ifndef gpuVoFSystem_H
#define gpuVoFSystem_H

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace gpuLinearSolvers
{

//- Boundary condition of a boundary face of a VoF scalar field
enum class VoFBc : int
{
    //- fixedValue: snGrad = deltaCoeffs*(value - internal)
    fixedValue = 0,

    //- zeroGradient: snGrad = 0, value = internal
    zeroGradient = 1,

    //- mixed (e.g. inletOutlet):
    //  snGrad = valueFraction*(refValue - internal)*deltaCoeffs
    //         + (1 - valueFraction)*refGrad
    mixed = 2
};


//- Mesh geometry of a VoF region (host arrays, copied)
struct VoFMesh
{
    int nCells;
    int nInternalFaces;
    int nBoundaryFaces;

    //- Owner and neighbour cells of the internal faces
    const int* owner;
    const int* neighbour;

    //- Cells adjacent to the boundary faces
    const int* boundaryCells;

    //- Cell volumes and centres
    const double* V;
    const double* C;

    //- Face area vectors and magnitudes of all faces
    const double* Sf;
    const double* magSf;

    //- Linear interpolation weights of the internal faces
    const double* weights;

    //- nonOrthDeltaCoeffs of all faces (uncorrected snGrad and Laplacian)
    const double* nonOrthDeltaCoeffs;

    //- fvPatch::deltaCoeffs of the boundary faces (patch field snGrad)
    const double* boundaryDeltaCoeffs;
};


/*---------------------------------------------------------------------------*\
                          Class VoFSystem Declaration
\*---------------------------------------------------------------------------*/

class VoFSystem
{
    struct Impl;

    Impl* impl_;


public:

    explicit VoFSystem(const VoFMesh& mesh);

    VoFSystem(const VoFSystem&) = delete;

    ~VoFSystem();

    void operator=(const VoFSystem&) = delete;


    // Fields

        //- Upload alpha1 of the cells and of the boundary faces
        void setAlpha(const double* alpha, const double* alphab);

        //- Set the boundary condition types of alpha1 (nBoundaryFaces) and,
        //  for the mixed faces, valueFraction, refValue and refGrad (may be
        //  null if there are none)
        void setAlphaBoundary
        (
            const VoFBc* types,
            const double* valueFraction,
            const double* refValue,
            const double* refGrad
        );

        //- Upload the volumetric flux phi of all faces
        void setPhi(const double* phi);


    // Interface properties

        //- interfaceProperties::correct(): grad(alpha), nHatf and K
        void correctInterface(const double deltaN);

        //- interpolate(sigma*K)*snGrad(alpha1) of all faces
        void surfaceTensionForce(const double sigma);


    // Alpha transport

        //- phi*interpolate(alpha) with the interfaceCompression scheme
        //  (vanLeer, cAlpha) of all faces
        void alphaFlux(const double cAlpha);


    // Results (host arrays)

        void getGradAlpha(double* gradAlpha) const;

        void getNHatf(double* nHatf) const;

        void getK(double* K) const;

        void getSurfaceTensionForce(double* stf) const;

        void getAlphaPhi(double* alphaPhi) const;
};


} // End namespace gpuLinearSolvers

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
