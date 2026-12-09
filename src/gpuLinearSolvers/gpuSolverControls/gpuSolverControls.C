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

#include "gpuSolverControls.H"
#include "error.H"

// * * * * * * * * * * * * * * * Global Functions  * * * * * * * * * * * * * //

gpuLinearSolvers::Controls Foam::gpuSolverControls
(
    const dictionary& dict,
    const word& fieldName,
    const gpuLinearSolvers::Method method
)
{
    using namespace gpuLinearSolvers;

    Controls c;

    // As lduMatrix::solver::readControls
    c.maxIter = dict.lookupOrDefault<label>("maxIter", 1000);
    c.minIter = dict.lookupOrDefault<label>("minIter", 0);
    c.tolerance = dict.lookupOrDefault<scalar>("tolerance", 1e-6);
    c.relTol = dict.lookupOrDefault<scalar>("relTol", 0);

    const word precision(dict.lookupOrDefault<word>("precision", "mixed"));

    if (precision == "double")
    {
        c.precision = Precision::full;
    }
    else if (precision == "mixed")
    {
        c.precision = Precision::mixed;
    }
    else if (precision == "single")
    {
        c.precision = Precision::single;
    }
    else
    {
        FatalIOErrorInFunction(dict)
            << "Unknown precision " << precision
            << " for field " << fieldName << nl
            << "Valid precisions are: (double mixed single)"
            << exit(FatalIOError);
    }

    c.innerRelTol = dict.lookupOrDefault<scalar>
    (
        "innerRelTol",
        c.precision == Precision::single ? 1e-3 : 0
    );

    c.maxRefinements = dict.lookupOrDefault<label>("maxRefinements", 50);

    const word preconditioner
    (
        dict.lookupOrDefault<word>
        (
            "gpuPreconditioner",
            method == Method::PCG ? "AMG" : "Jacobi"
        )
    );

    if (preconditioner == "Jacobi")
    {
        c.preconditioner = Preconditioner::Jacobi;
    }
    else if (preconditioner == "Chebyshev")
    {
        c.preconditioner = Preconditioner::Chebyshev;
    }
    else if (preconditioner == "AMG")
    {
        c.preconditioner = Preconditioner::AMG;
    }
    else
    {
        FatalIOErrorInFunction(dict)
            << "Unknown gpuPreconditioner " << preconditioner
            << " for field " << fieldName << nl
            << "Valid gpuPreconditioners are: (Jacobi Chebyshev AMG)"
            << exit(FatalIOError);
    }

    if (c.preconditioner != Preconditioner::Jacobi && method != Method::PCG)
    {
        FatalIOErrorInFunction(dict)
            << "gpuPreconditioner Chebyshev and AMG are only supported by"
            << " GPUPCG (field " << fieldName << ")"
            << exit(FatalIOError);
    }

    c.chebyshevDegree = dict.lookupOrDefault<label>("chebyshevDegree", 4);
    c.chebyshevRatio = dict.lookupOrDefault<scalar>("chebyshevRatio", 30);

    if (c.chebyshevDegree < 1 || c.chebyshevRatio <= 1)
    {
        FatalIOErrorInFunction(dict)
            << "Invalid Chebyshev controls for field " << fieldName << nl
            << "chebyshevDegree must be >= 1 and chebyshevRatio > 1"
            << exit(FatalIOError);
    }

    c.amgSmootherDegree = dict.lookupOrDefault<label>("amgSmootherDegree", 2);
    c.amgSmootherRatio = dict.lookupOrDefault<scalar>("amgSmootherRatio", 10);
    c.amgCoarsestSize = dict.lookupOrDefault<label>("amgCoarsestSize", 64);
    c.amgPairPasses = dict.lookupOrDefault<label>("amgPairPasses", 2);

    if
    (
        c.amgSmootherDegree < 1
     || c.amgSmootherRatio <= 1
     || c.amgCoarsestSize < 1
     || c.amgCoarsestSize > 1024
     || c.amgPairPasses < 1
    )
    {
        FatalIOErrorInFunction(dict)
            << "Invalid AMG controls for field " << fieldName << nl
            << "amgSmootherDegree must be >= 1, amgSmootherRatio > 1,"
            << " 1 <= amgCoarsestSize <= 1024 and amgPairPasses >= 1"
            << exit(FatalIOError);
    }

    return c;
}


// ************************************************************************* //
