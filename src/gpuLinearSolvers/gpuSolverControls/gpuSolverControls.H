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

Function
    Foam::gpuSolverControls

Description
    Read the controls of a GPU linear solve from a solver dictionary, e.g. an
    fvSolution solvers entry: the standard maxIter, minIter, tolerance and
    relTol and the GPU controls precision, innerRelTol, maxRefinements,
    gpuPreconditioner and the Chebyshev and AMG parameters.

    gpuPreconditioner defaults to AMG for PCG and Jacobi for PBiCGStab, which
    supports only Jacobi. Invalid controls are fatal errors.

SourceFiles
    gpuSolverControls.C

\*---------------------------------------------------------------------------*/

#ifndef gpuSolverControls_H
#define gpuSolverControls_H

#include "dictionary.H"
#include "gpuLduSystem.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

//- Return the controls of a GPU solve of fieldName with the given method
gpuLinearSolvers::Controls gpuSolverControls
(
    const dictionary& dict,
    const word& fieldName,
    const gpuLinearSolvers::Method method
);

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
