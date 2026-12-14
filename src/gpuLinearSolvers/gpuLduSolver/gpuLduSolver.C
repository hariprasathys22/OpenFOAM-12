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
#include "gpuSolverControls.H"
#include "processorLduInterface.H"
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


//- Pstream implementation of the GPU solver communication: global sums
//  and the exchange of the processor interface values
class gpuPstreamCommunicator
:
    public gpuLinearSolvers::Communicator
{
    const lduInterfaceFieldPtrsList& interfaces_;

    //- Interfaces (indices into interfaces_) and the start of their faces
    const labelList& patches_;
    const labelList& starts_;

    const label comm_;

public:

    gpuPstreamCommunicator
    (
        const lduInterfaceFieldPtrsList& interfaces,
        const labelList& patches,
        const labelList& starts,
        const label comm
    )
    :
        interfaces_(interfaces),
        patches_(patches),
        starts_(starts),
        comm_(comm)
    {}

    virtual void sum(double* values, const int n) const
    {
        for (int i = 0; i < n; i++)
        {
            reduce(values[i], sumOp<scalar>(), Pstream::msgType(), comm_);
        }
    }

    virtual void max(double* values, const int n) const
    {
        for (int i = 0; i < n; i++)
        {
            reduce(values[i], maxOp<scalar>(), Pstream::msgType(), comm_);
        }
    }

    virtual void exchange(const double* send, double* receive) const
    {
        const Pstream::commsTypes commsType =
            Pstream::commsTypes::nonBlocking;

        forAll(patches_, i)
        {
            const processorLduInterface& pi =
                refCast<const processorLduInterface>
                (
                    interfaces_[patches_[i]].interface()
                );

            pi.send
            (
                commsType,
                UList<scalar>
                (
                    const_cast<double*>(send) + starts_[i],
                    starts_[i + 1] - starts_[i]
                )
            );
        }

        UPstream::waitRequests();

        forAll(patches_, i)
        {
            const processorLduInterface& pi =
                refCast<const processorLduInterface>
                (
                    interfaces_[patches_[i]].interface()
                );

            UList<scalar> r
            (
                receive + starts_[i],
                starts_[i + 1] - starts_[i]
            );
            pi.receive(commsType, r);
        }
    }
};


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
            // One device per process, by rank, in parallel runs
            if (Pstream::parRun())
            {
                gpuLinearSolvers::setDevice(Pstream::myProcNo());
            }

            Info<< "GPU linear solvers: using "
                << gpuLinearSolvers::deviceDescription().c_str() << endl;
        }

        sys.reset(new gpuLinearSolvers::LduSystem());
    }

    return *sys;
}

}


// * * * * * * * * * * * * Protected Member Functions  * * * * * * * * * * * //

bool Foam::gpuLduSolver::gpuSupported() const
{
    // Processor interfaces only; the decision is the same on all processes
    bool supported = true;

    forAll(interfaces_, patchi)
    {
        if
        (
            interfaces_.set(patchi)
         && !isA<processorLduInterface>(interfaces_[patchi].interface())
        )
        {
            supported = false;
        }
    }

    if (Pstream::parRun())
    {
        reduce(supported, andOp<bool>());
    }

    return supported;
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

    gpuLinearSolvers::Controls controls
    (
        gpuSolverControls(controlDict_, fieldName_, method)
    );
    controls.maxIter = maxIter_;
    controls.minIter = minIter_;
    controls.tolerance = tolerance_;
    controls.relTol = relTol_;

    gpuLinearSolvers::Result result;

    // Processor interfaces: face cells and coefficients
    labelList patches;
    labelList starts(1, 0);
    DynamicList<label> faceCells;
    DynamicList<scalar> coeffs;

    forAll(interfaces_, patchi)
    {
        if (interfaces_.set(patchi))
        {
            const labelUList& fc = interfaces_[patchi].interface().faceCells();
            const scalarField& bc = interfaceBouCoeffs_[patchi];

            patches.append(patchi);
            faceCells.append(fc);
            coeffs.append(bc);
            starts.append(faceCells.size());
        }
    }

    const gpuPstreamCommunicator comm
    (
        interfaces_,
        patches,
        starts,
        matrix_.mesh().comm()
    );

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

        sys.setInterfaces
        (
            faceCells.size(),
            faceCells.begin(),
            Pstream::parRun() ? &comm : nullptr
        );

        sys.setCoeffs
        (
            matrix_.diag().begin(),
            matrix_.upper().begin(),
            matrix_.hasLower() ? matrix_.lower().begin() : nullptr
        );

        sys.setInterfaceCoeffs(coeffs.begin());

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
            << type() << " does not yet support coupled interfaces other"
            << " than processor patches (e.g. cyclic); falling back to "
            << fallbackSolver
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
    )
{}


// ************************************************************************* //
