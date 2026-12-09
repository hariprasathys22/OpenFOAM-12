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
    gpuLinearSolvers::PisoSystem

Description
    Plain C++ interface to the GPU implementation of the incompressible,
    laminar PISO algorithm of icoFoam. The mesh geometry, U, p and phi are
    held on the GPU; the matrices are assembled on the GPU with the same
    discretisation as OpenFOAM and solved with LduSystem:

      - ddt: Euler
      - div(phi,U): Gauss linear
      - laplacian: Gauss linear corrected, uncorrected or orthogonal
      - grad: Gauss linear
      - interpolation: linear
      - U boundaries: fixedValue, zeroGradient
      - p boundaries: fixedValue, zeroGradient

    Each operation follows the corresponding OpenFOAM code (fvMatrix, the
    Gauss convection and Laplacian schemes, EulerDdtScheme::fvcDdtPhiCorr,
    adjustPhi, ...) so that the results agree with icoFoam to round-off and
    linear solver tolerance. Sums over the faces of each cell are gathered in
    a fixed order, so results are reproducible.

    Vectors are passed as interleaved (x y z) triplets as in OpenFOAM
    vectorFields. Faces are numbered internal faces first, followed by the
    faces of all non-empty patches.

    All errors are reported by throwing std::runtime_error.

SourceFiles
    gpuPisoSystem.cu

\*---------------------------------------------------------------------------*/

#ifndef gpuPisoSystem_H
#define gpuPisoSystem_H

#include "gpuLduSystem.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace gpuLinearSolvers
{

//- Boundary condition of a boundary face
enum class BoundaryType : int
{
    fixedValue = 0,
    zeroGradient = 1
};


//- Mesh geometry and boundary condition types (host arrays, copied)
struct PisoMesh
{
    int nCells;
    int nInternalFaces;
    int nBoundaryFaces;

    //- Owner and neighbour cells of the internal faces
    const int* owner;
    const int* neighbour;

    //- Cells adjacent to the boundary faces
    const int* boundaryCells;

    //- Cell volumes
    const double* V;

    //- Face area vectors and magnitudes of all faces
    const double* Sf;
    const double* magSf;

    //- Linear interpolation weights of the internal faces
    const double* weights;

    //- Delta coefficients of the Laplacian snGrad scheme of all faces:
    //  nonOrthDeltaCoeffs, or deltaCoeffs for the orthogonal scheme
    const double* nonOrthDeltaCoeffs;

    //- Non-orthogonal correction vectors of the internal faces
    const double* nonOrthCorrectionVectors;

    //- Delta coefficients of the boundary faces (fvPatch::deltaCoeffs)
    const double* boundaryDeltaCoeffs;

    //- U and p boundary condition types of the boundary faces
    const BoundaryType* UType;
    const BoundaryType* pType;

    //- Solved velocity components (false for the empty direction of 2D)
    bool validComponents[3];
};


/*---------------------------------------------------------------------------*\
                         Class PisoSystem Declaration
\*---------------------------------------------------------------------------*/

class PisoSystem
{
    struct Impl;

    Impl* impl_;


public:

    explicit PisoSystem(const PisoMesh& mesh);

    PisoSystem(const PisoSystem&) = delete;

    ~PisoSystem();

    void operator=(const PisoSystem&) = delete;


    //- Upload U and p (cells and boundary faces) and phi (all faces).
    //  The fixedValue boundary values are kept until the next setFields.
    void setFields
    (
        const double* U,
        const double* Ub,
        const double* p,
        const double* pb,
        const double* phi
    );

    //- Download U, p and phi
    void getFields
    (
        double* U,
        double* Ub,
        double* p,
        double* pb,
        double* phi
    ) const;

    //- Store U and phi as the old-time values (start of a time step)
    void storeOldTime();

    //- Mean and maximum Courant number of phi (as CourantNo.H)
    void courantNumber(const double deltaT, double& mean, double& max);

    //- Assemble UEqn = ddt(U) + div(phi, U) - laplacian(nu, U) and the
    //  pressure gradient source of the momentum predictor
    void assembleMomentum
    (
        const double deltaT,
        const double nu,
        const bool corrected
    );

    //- Solve component cmpt of UEqn == -grad(p)
    Result solveMomentum(const int cmpt, const Controls& controls);

    //- Evaluate the zeroGradient U boundary values
    void correctVelocityBoundary();

    //- Calculate rAU, HbyA and
    //  phiHbyA = flux(HbyA) + interpolate(rAU)*ddtCorr(U, phi)
    void predictFlux(const double deltaT);

    //- adjustPhi(phiHbyA, U, p) for a pressure needing a reference level
    void adjustFlux();

    //- Assemble and solve laplacian(rAU, p) == div(phiHbyA) and, if
    //  finalNonOrth, set phi = phiHbyA - pEqn.flux()
    Result solvePressure
    (
        const Controls& controls,
        const bool corrected,
        const bool needReference,
        const int refCell,
        const double refValue,
        const bool finalNonOrth
    );

    //- Continuity errors of phi (as continuityErrs.H)
    void continuityErrors
    (
        const double deltaT,
        double& sumLocal,
        double& global
    );

    //- U = HbyA - rAU*grad(p) and evaluate the U boundary values
    void correctVelocity();
};


} // End namespace gpuLinearSolvers

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
