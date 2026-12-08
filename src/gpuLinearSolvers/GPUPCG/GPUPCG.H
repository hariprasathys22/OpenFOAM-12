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
    Foam::GPUPCG

Description
    CUDA Jacobi-preconditioned conjugate gradient solver for symmetric
    lduMatrices, with mixed-precision iterative refinement.

    Falls back to the CPU PCG solver (DIC preconditioner unless specified) for
    parallel runs and matrices with coupled interfaces.

    Example:
    \verbatim
    p
    {
        solver          GPUPCG;
        precision       mixed;  // or double, single
        tolerance       1e-7;
        relTol          0.01;
    }
    \endverbatim

    See also Foam::gpuLduSolver for the additional controls.

SourceFiles
    GPUPCG.C

\*---------------------------------------------------------------------------*/

#ifndef GPUPCG_H
#define GPUPCG_H

#include "gpuLduSolver.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                           Class GPUPCG Declaration
\*---------------------------------------------------------------------------*/

class GPUPCG
:
    public gpuLduSolver
{

public:

    //- Runtime type information
    TypeName("GPUPCG");


    // Constructors

        //- Construct from matrix components and solver controls
        GPUPCG
        (
            const word& fieldName,
            const lduMatrix& matrix,
            const FieldField<Field, scalar>& interfaceBouCoeffs,
            const FieldField<Field, scalar>& interfaceIntCoeffs,
            const lduInterfaceFieldPtrsList& interfaces,
            const dictionary& solverControls
        );


    //- Destructor
    virtual ~GPUPCG()
    {}


    // Member Functions

        //- Solve the matrix with this solver
        virtual solverPerformance solve
        (
            scalarField& psi,
            const scalarField& source,
            const direction cmpt=0
        ) const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
