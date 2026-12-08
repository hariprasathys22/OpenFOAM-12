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
    Foam::gpuLduSolver

Description
    Base class for the CUDA lduMatrix solvers.

    The matrix is copied to the GPU in CSR form (the sparsity pattern is cached
    per mesh) and solved by iterative refinement: residuals, the OpenFOAM
    normalisation factor and convergence checks are evaluated in double
    precision, the correction equation is solved with a Jacobi-, Chebyshev-
    or AMG-preconditioned Krylov method in one of the precisions:
      - double: double precision matrix and vectors
      - mixed:  single precision matrix and preconditioner, double precision
                vectors; reduces memory traffic while retaining the double
                precision Krylov convergence
      - single: single precision matrix and vectors

    Cases the GPU path does not yet support (parallel runs and matrices with
    coupled interfaces, e.g. cyclic patches) fall back to the equivalent CPU
    solver, with a warning.

    Controls in addition to the standard maxIter, minIter, tolerance, relTol:
    \table
        Property       | Description                       | Default
        precision      | double, mixed or single           | mixed
        innerRelTol    | Inner solve relative L1 reduction | 1e-3 (single), 0
        maxRefinements | Maximum iterative refinement steps | 50
        gpuPreconditioner | Jacobi, Chebyshev or AMG (GPUPCG only) | AMG (GPUPCG), Jacobi (GPUPBiCGStab)
        chebyshevDegree | Chebyshev polynomial degree      | 4
        chebyshevRatio | Chebyshev eigenvalue interval ratio | 30
        amgSmootherDegree | AMG Chebyshev smoother degree   | 2
        amgSmootherRatio | AMG smoother eigenvalue interval ratio | 10
        amgCoarsestSize | Max cells of the directly solved coarsest level | 64
        amgPairPasses  | Pairwise aggregation passes per level | 2
    \endtable

    The Chebyshev preconditioner is a polynomial in the Jacobi-scaled matrix
    D^-1 A over the eigenvalue interval [lambdaMax/chebyshevRatio, lambdaMax],
    with lambdaMax the Gershgorin bound. Each application costs
    chebyshevDegree - 1 matrix-vector products.

    The AMG preconditioner is a V-cycle of an aggregation hierarchy built with
    pairwise agglomeration (as pairGAMGAgglomeration) of the matrix
    connection strengths when first used for a mesh. The Galerkin coarse
    matrices are updated on the GPU for every matrix, smoothed with the
    Chebyshev polynomial of amgSmootherDegree and the coarsest level is
    solved directly.

    The preconditioner keyword remains that of the CPU fallback solver.

SourceFiles
    gpuLduSolver.C

\*---------------------------------------------------------------------------*/

#ifndef gpuLduSolver_H
#define gpuLduSolver_H

#include "lduMatrix.H"
#include "gpuLduSystem.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                        Class gpuLduSolver Declaration
\*---------------------------------------------------------------------------*/

class gpuLduSolver
:
    public lduMatrix::solver
{
protected:

    // Protected Data

        //- Precision of the correction solve
        gpuLinearSolvers::Precision precision_;

        //- Relative L1 residual reduction requested from each inner solve
        scalar innerRelTol_;

        //- Maximum number of iterative refinement steps
        label maxRefinements_;

        //- Preconditioner of the correction solve
        gpuLinearSolvers::Preconditioner preconditioner_;

        //- Whether gpuPreconditioner is specified; otherwise AMG is used for
        //  PCG and Jacobi for PBiCGStab
        bool preconditionerSpecified_;

        //- Degree of the Chebyshev preconditioner polynomial
        label chebyshevDegree_;

        //- Eigenvalue ratio targeted by the Chebyshev preconditioner
        scalar chebyshevRatio_;

        //- Degree of the AMG Chebyshev smoother
        label amgSmootherDegree_;

        //- Eigenvalue ratio of the AMG Chebyshev smoother
        scalar amgSmootherRatio_;

        //- Maximum number of cells of the coarsest AMG level
        label amgCoarsestSize_;

        //- Number of pairwise aggregation passes per AMG level
        label amgPairPasses_;


    // Protected Member Functions

        //- Read the control parameters from the controlDict_
        virtual void readControls();

        //- Return true if the GPU path supports this matrix
        bool gpuSupported() const;

        //- Solve on the GPU with the given Krylov method
        solverPerformance solveGpu
        (
            const gpuLinearSolvers::Method method,
            scalarField& psi,
            const scalarField& source
        ) const;

        //- Solve with the CPU solver fallbackSolver, using
        //  fallbackPreconditioner if none is specified
        solverPerformance solveCpu
        (
            const word& fallbackSolver,
            const word& fallbackPreconditioner,
            scalarField& psi,
            const scalarField& source,
            const direction cmpt
        ) const;


public:

    // Constructors

        //- Construct from matrix components and solver controls
        gpuLduSolver
        (
            const word& fieldName,
            const lduMatrix& matrix,
            const FieldField<Field, scalar>& interfaceBouCoeffs,
            const FieldField<Field, scalar>& interfaceIntCoeffs,
            const lduInterfaceFieldPtrsList& interfaces,
            const dictionary& solverControls
        );

        //- Disallow default bitwise copy construction
        gpuLduSolver(const gpuLduSolver&) = delete;


    //- Destructor
    virtual ~gpuLduSolver()
    {}


    // Member Operators

        //- Disallow default bitwise assignment
        void operator=(const gpuLduSolver&) = delete;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
