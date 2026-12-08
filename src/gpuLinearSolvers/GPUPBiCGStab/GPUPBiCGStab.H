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
    Foam::GPUPBiCGStab

Description
    CUDA Jacobi-preconditioned stabilised bi-conjugate gradient solver for
    asymmetric (and symmetric) lduMatrices, with mixed-precision iterative
    refinement.

    Falls back to the CPU PBiCGStab solver (DILU preconditioner unless
    specified) for parallel runs and matrices with coupled interfaces.

    Example:
    \verbatim
    "(U|k|epsilon)"
    {
        solver          GPUPBiCGStab;
        precision       mixed;  // or double, single
        tolerance       1e-5;
        relTol          0.1;
    }
    \endverbatim

    See also Foam::gpuLduSolver for the additional controls.

SourceFiles
    GPUPBiCGStab.C

\*---------------------------------------------------------------------------*/

#ifndef GPUPBiCGStab_H
#define GPUPBiCGStab_H

#include "gpuLduSolver.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                        Class GPUPBiCGStab Declaration
\*---------------------------------------------------------------------------*/

class GPUPBiCGStab
:
    public gpuLduSolver
{

public:

    //- Runtime type information
    TypeName("GPUPBiCGStab");


    // Constructors

        //- Construct from matrix components and solver controls
        GPUPBiCGStab
        (
            const word& fieldName,
            const lduMatrix& matrix,
            const FieldField<Field, scalar>& interfaceBouCoeffs,
            const FieldField<Field, scalar>& interfaceIntCoeffs,
            const lduInterfaceFieldPtrsList& interfaces,
            const dictionary& solverControls
        );


    //- Destructor
    virtual ~GPUPBiCGStab()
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
