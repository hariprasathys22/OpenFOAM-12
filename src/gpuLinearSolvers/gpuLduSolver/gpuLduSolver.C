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

#include "gpuLduSolver.H"
#include "HashSet.H"

#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>

// * * * * * * * * * * * * * * * Local Functions * * * * * * * * * * * * * * //

namespace Foam
{

static_assert
(
    std::is_same<scalar, double>::value,
    "gpuLinearSolvers requires double precision (WM_PRECISION_OPTION=DP)"
);

static_assert
(
    std::is_same<label, int>::value,
    "gpuLinearSolvers requires 32-bit labels (WM_LABEL_SIZE=32)"
);


//- GPU matrix storage, one per LDU addressing (i.e. per mesh/region).
//  The addressing contents are checked on every solve so a recycled pointer
//  cannot result in a stale sparsity pattern.
static gpuLinearSolvers::LduSystem& gpuSystem(const lduAddressing& addr)
{
    static std::map<const lduAddressing*, std::unique_ptr<gpuLinearSolvers::LduSystem>>
        systems;

    std::unique_ptr<gpuLinearSolvers::LduSystem>& sys = systems[&addr];

    if (!sys)
    {
        if (systems.size() == 1)
        {
            Info<< "GPU linear solvers: using "
                << gpuLinearSolvers::deviceDescription().c_str() << endl;
        }

        sys.reset(new gpuLinearSolvers::LduSystem());
    }

    return *sys;
}

}


// * * * * * * * * * * * * Protected Member Functions  * * * * * * * * * * * //

void Foam::gpuLduSolver::readControls()
{
    lduMatrix::solver::readControls();

    const word precision
    (
        controlDict_.lookupOrDefault<word>("precision", "mixed")
    );

    if (precision == "double")
    {
        precision_ = gpuLinearSolvers::Precision::full;
    }
    else if (precision == "mixed")
    {
        precision_ = gpuLinearSolvers::Precision::mixed;
    }
    else if (precision == "single")
    {
        precision_ = gpuLinearSolvers::Precision::single;
    }
    else
    {
        FatalIOErrorInFunction(controlDict_)
            << "Unknown precision " << precision
            << " for field " << fieldName_ << nl
            << "Valid precisions are: (double mixed single)"
            << exit(FatalIOError);
    }

    innerRelTol_ = controlDict_.lookupOrDefault<scalar>
    (
        "innerRelTol",
        precision_ == gpuLinearSolvers::Precision::single ? 1e-3 : 0
    );

    maxRefinements_ = controlDict_.lookupOrDefault<label>
    (
        "maxRefinements",
        50
    );

    const word preconditioner
    (
        controlDict_.lookupOrDefault<word>("gpuPreconditioner", "Jacobi")
    );

    preconditionerSpecified_ = controlDict_.found("gpuPreconditioner");

    if (preconditioner == "Jacobi")
    {
        preconditioner_ = gpuLinearSolvers::Preconditioner::Jacobi;
    }
    else if (preconditioner == "Chebyshev")
    {
        preconditioner_ = gpuLinearSolvers::Preconditioner::Chebyshev;
    }
    else if (preconditioner == "AMG")
    {
        preconditioner_ = gpuLinearSolvers::Preconditioner::AMG;
    }
    else
    {
        FatalIOErrorInFunction(controlDict_)
            << "Unknown gpuPreconditioner " << preconditioner
            << " for field " << fieldName_ << nl
            << "Valid gpuPreconditioners are: (Jacobi Chebyshev AMG)"
            << exit(FatalIOError);
    }

    chebyshevDegree_ = controlDict_.lookupOrDefault<label>
    (
        "chebyshevDegree",
        4
    );

    chebyshevRatio_ = controlDict_.lookupOrDefault<scalar>
    (
        "chebyshevRatio",
        30
    );

    if (chebyshevDegree_ < 1 || chebyshevRatio_ <= 1)
    {
        FatalIOErrorInFunction(controlDict_)
            << "Invalid Chebyshev controls for field " << fieldName_ << nl
            << "chebyshevDegree must be >= 1 and chebyshevRatio > 1"
            << exit(FatalIOError);
    }

    amgSmootherDegree_ =
        controlDict_.lookupOrDefault<label>("amgSmootherDegree", 2);
    amgSmootherRatio_ =
        controlDict_.lookupOrDefault<scalar>("amgSmootherRatio", 10);
    amgCoarsestSize_ =
        controlDict_.lookupOrDefault<label>("amgCoarsestSize", 64);
    amgPairPasses_ =
        controlDict_.lookupOrDefault<label>("amgPairPasses", 2);

    if
    (
        amgSmootherDegree_ < 1
     || amgSmootherRatio_ <= 1
     || amgCoarsestSize_ < 1
     || amgCoarsestSize_ > 1024
     || amgPairPasses_ < 1
    )
    {
        FatalIOErrorInFunction(controlDict_)
            << "Invalid AMG controls for field " << fieldName_ << nl
            << "amgSmootherDegree must be >= 1, amgSmootherRatio > 1,"
            << " 1 <= amgCoarsestSize <= 1024 and amgPairPasses >= 1"
            << exit(FatalIOError);
    }
}


bool Foam::gpuLduSolver::gpuSupported() const
{
    if (Pstream::parRun())
    {
        return false;
    }

    forAll(interfaces_, patchi)
    {
        if (interfaces_.set(patchi))
        {
            return false;
        }
    }

    return true;
}


Foam::solverPerformance Foam::gpuLduSolver::solveGpu
(
    const gpuLinearSolvers::Method method,
    scalarField& psi,
    const scalarField& source
) const
{
    solverPerformance solverPerf(type(), fieldName_);

    const lduAddressing& addr = matrix_.lduAddr();

    gpuLinearSolvers::Controls controls;
    controls.maxIter = maxIter_;
    controls.minIter = minIter_;
    controls.tolerance = tolerance_;
    controls.relTol = relTol_;
    controls.innerRelTol = innerRelTol_;
    controls.maxRefinements = maxRefinements_;
    controls.precision = precision_;
    controls.preconditioner =
        preconditionerSpecified_ ? preconditioner_
      : method == gpuLinearSolvers::Method::PCG
      ? gpuLinearSolvers::Preconditioner::AMG
      : gpuLinearSolvers::Preconditioner::Jacobi;
    controls.chebyshevDegree = chebyshevDegree_;
    controls.chebyshevRatio = chebyshevRatio_;
    controls.amgSmootherDegree = amgSmootherDegree_;
    controls.amgSmootherRatio = amgSmootherRatio_;
    controls.amgCoarsestSize = amgCoarsestSize_;
    controls.amgPairPasses = amgPairPasses_;

    if
    (
        controls.preconditioner != gpuLinearSolvers::Preconditioner::Jacobi
     && method != gpuLinearSolvers::Method::PCG
    )
    {
        FatalIOErrorInFunction(controlDict_)
            << "gpuPreconditioner Chebyshev and AMG are only supported by"
            << " GPUPCG (field " << fieldName_ << ")"
            << exit(FatalIOError);
    }

    gpuLinearSolvers::Result result;

    try
    {
        gpuLinearSolvers::LduSystem& sys = gpuSystem(addr);

        sys.setAddressing
        (
            psi.size(),
            addr.lowerAddr().size(),
            addr.lowerAddr().begin(),
            addr.upperAddr().begin()
        );

        sys.setCoeffs
        (
            matrix_.diag().begin(),
            matrix_.upper().begin(),
            matrix_.hasLower() ? matrix_.lower().begin() : nullptr
        );

        result = sys.solve
        (
            method,
            psi.begin(),
            source.begin(),
            controls
        );
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU solution of " << fieldName_ << " failed:" << nl
            << "    " << e.what()
            << exit(FatalError);
    }

    solverPerf.initialResidual() = result.initialResidual;
    solverPerf.finalResidual() = result.finalResidual;
    solverPerf.nIterations() = result.nIterations;
    solverPerf.checkConvergence(tolerance_, relTol_);

    if (lduMatrix::debug >= 2)
    {
        Info<< "    " << type() << ": " << fieldName_
            << " refinements = " << result.nRefinements << endl;
    }

    return solverPerf;
}


Foam::solverPerformance Foam::gpuLduSolver::solveCpu
(
    const word& fallbackSolver,
    const word& fallbackPreconditioner,
    scalarField& psi,
    const scalarField& source,
    const direction cmpt
) const
{
    // Warn once per solver type
    static wordHashSet warned;

    if (warned.insert(type()))
    {
        WarningInFunction
            << type() << " does not yet support parallel runs or coupled "
            << "interfaces; falling back to " << fallbackSolver
            << " for these solves (first: " << fieldName_ << ")" << endl;
    }

    dictionary cpuControls(controlDict_);
    cpuControls.set("solver", fallbackSolver);

    if (!cpuControls.found("preconditioner"))
    {
        cpuControls.add("preconditioner", fallbackPreconditioner);
    }

    return lduMatrix::solver::New
    (
        fieldName_,
        matrix_,
        interfaceBouCoeffs_,
        interfaceIntCoeffs_,
        interfaces_,
        cpuControls
    )->solve(psi, source, cmpt);
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::gpuLduSolver::gpuLduSolver
(
    const word& fieldName,
    const lduMatrix& matrix,
    const FieldField<Field, scalar>& interfaceBouCoeffs,
    const FieldField<Field, scalar>& interfaceIntCoeffs,
    const lduInterfaceFieldPtrsList& interfaces,
    const dictionary& solverControls
)
:
    lduMatrix::solver
    (
        fieldName,
        matrix,
        interfaceBouCoeffs,
        interfaceIntCoeffs,
        interfaces,
        solverControls
    ),
    precision_(gpuLinearSolvers::Precision::mixed),
    innerRelTol_(0),
    maxRefinements_(50),
    preconditioner_(gpuLinearSolvers::Preconditioner::Jacobi),
    preconditionerSpecified_(false),
    chebyshevDegree_(4),
    chebyshevRatio_(30),
    amgSmootherDegree_(2),
    amgSmootherRatio_(10),
    amgCoarsestSize_(64),
    amgPairPasses_(2)
{
    // The base-class constructor cannot dispatch to this readControls
    readControls();
}


// ************************************************************************* //
