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

Application
    gpuIcoFoam

Description
    Transient solver for incompressible, laminar flow of Newtonian fluids
    running entirely on an NVIDIA GPU: the icoFoam PISO algorithm with the
    mesh, U, p and phi held on the GPU and the matrices assembled and solved
    there. Fields are transferred to the host only to be written.

    Uses the same case set-up as icoFoam. Supported:
      - ddtSchemes:           Euler
      - div(phi,U):           Gauss linear
      - laplacianSchemes:     Gauss linear corrected, uncorrected or
                              orthogonal
      - gradSchemes:          Gauss linear
      - interpolationSchemes: linear
      - U boundaries:         fixedValue, noSlip, movingWallVelocity,
                              zeroGradient, empty
      - p boundaries:         fixedValue, zeroGradient, empty
      - serial runs of static meshes without coupled patches

    The p and U solver entries of fvSolution take the GPUPCG and GPUPBiCGStab
    controls (tolerance, relTol, maxIter, precision, gpuPreconditioner, ...);
    p is solved with GPUPCG and U with GPUPBiCGStab whatever the solver
    keyword.

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "pisoControl.H"
#include "findRefCell.H"
#include "OStringStream.H"
#include "emptyFvPatch.H"
#include "fixedValueFvPatchFields.H"
#include "zeroGradientFvPatchFields.H"
#include "noSlipFvPatchVectorField.H"
#include "movingWallVelocityFvPatchVectorField.H"

#include "fvcFlux.H"
#include "solverPerformance.H"
#include "HashSet.H"

#include "gpuPisoSystem.H"
#include "gpuSolverControls.H"

#include <type_traits>
#include <vector>

using namespace Foam;

static_assert
(
    std::is_same<scalar, double>::value && std::is_same<label, int>::value,
    "gpuIcoFoam requires WM_PRECISION_OPTION=DP and WM_LABEL_SIZE=32"
);

// * * * * * * * * * * * * * * * Local Functions * * * * * * * * * * * * * * //

namespace
{

//- Scheme specification as a single string, e.g. "Gauss linear corrected"
string schemeString(ITstream& is)
{
    OStringStream os;
    forAll(is, i)
    {
        if (i) os << ' ';
        os << is[i];
    }
    return os.str();
}


void checkScheme
(
    ITstream& is,
    const word& name,
    const wordList& supported
)
{
    const string s(schemeString(is));

    forAll(supported, i)
    {
        if (s == supported[i]) return;
    }

    FatalErrorInFunction
        << "Scheme " << name << " = " << s << " is not supported by "
        << "gpuIcoFoam" << nl << "Supported: " << supported
        << exit(FatalError);
}


//- Check the schemes and return the snGrad scheme of the Laplacians:
//  corrected, uncorrected or orthogonal
word checkSchemes(const fvMesh& mesh)
{
    const fvSchemes& s = mesh.schemes();

    checkScheme(s.ddt("ddt(U)"), "ddt(U)", {"Euler"});
    checkScheme(s.div("div(phi,U)"), "div(phi,U)", {"Gauss linear"});

    checkScheme(s.grad("grad(p)"), "grad(p)", {"Gauss linear"});
    for (direction d = 0; d < vector::nComponents; d++)
    {
        const word name("grad(U.component(" + Foam::name(d) + "))");
        checkScheme(s.grad(name), name, {"Gauss linear"});
    }

    const wordList interp({"flux(HbyA)", "interpolate((1|A(U)))"});
    forAll(interp, i)
    {
        checkScheme(s.interpolation(interp[i]), interp[i], {"linear"});
    }
    checkScheme
    (
        s.interpolation("dotInterpolate(S,U_0)"),
        "dotInterpolate(S,U_0)",
        {"linear"}
    );

    const wordList laplacians({"laplacian(nu,U)", "laplacian((1|A(U)),p)"});
    const wordList laplacianSchemes
    ({
        "Gauss linear corrected",
        "Gauss linear uncorrected",
        "Gauss linear orthogonal"
    });

    checkScheme(s.laplacian(laplacians[0]), laplacians[0], laplacianSchemes);
    checkScheme(s.laplacian(laplacians[1]), laplacians[1], laplacianSchemes);

    const string scheme0(schemeString(s.laplacian(laplacians[0])));

    if (scheme0 != schemeString(s.laplacian(laplacians[1])))
    {
        FatalErrorInFunction
            << laplacians[0] << " and " << laplacians[1]
            << " must use the same scheme in gpuIcoFoam"
            << exit(FatalError);
    }

    return word(scheme0.substr(scheme0.rfind(' ') + 1));
}


gpuLinearSolvers::BoundaryType UBoundaryType(const fvPatchVectorField& Up)
{
    if
    (
        isType<fixedValueFvPatchVectorField>(Up)
     || isType<noSlipFvPatchVectorField>(Up)
     || isType<movingWallVelocityFvPatchVectorField>(Up)
    )
    {
        return gpuLinearSolvers::BoundaryType::fixedValue;
    }
    else if (isType<zeroGradientFvPatchVectorField>(Up))
    {
        return gpuLinearSolvers::BoundaryType::zeroGradient;
    }

    FatalErrorInFunction
        << "U boundary condition " << Up.type() << " of patch "
        << Up.patch().name() << " is not supported by gpuIcoFoam" << nl
        << "Supported: fixedValue noSlip movingWallVelocity zeroGradient empty"
        << exit(FatalError);

    return gpuLinearSolvers::BoundaryType::fixedValue;
}


gpuLinearSolvers::BoundaryType pBoundaryType(const fvPatchScalarField& pp)
{
    if (isType<fixedValueFvPatchScalarField>(pp))
    {
        return gpuLinearSolvers::BoundaryType::fixedValue;
    }
    else if (isType<zeroGradientFvPatchScalarField>(pp))
    {
        return gpuLinearSolvers::BoundaryType::zeroGradient;
    }

    FatalErrorInFunction
        << "p boundary condition " << pp.type() << " of patch "
        << pp.patch().name() << " is not supported by gpuIcoFoam" << nl
        << "Supported: fixedValue zeroGradient empty"
        << exit(FatalError);

    return gpuLinearSolvers::BoundaryType::fixedValue;
}


void append(DynamicList<scalar>& l, const vector& v)
{
    l.append(v.x());
    l.append(v.y());
    l.append(v.z());
}


//- Solver name to print, warning once if a CPU solver is specified
word solverName
(
    const dictionary& dict,
    const word& fieldName,
    const word& gpuSolver
)
{
    static wordHashSet warned;

    const word solver(dict.lookup<word>("solver"));

    if (solver != gpuSolver && warned.insert(fieldName))
    {
        WarningInFunction
            << "gpuIcoFoam solves " << fieldName << " with " << gpuSolver
            << "; ignoring solver " << solver << endl;
    }

    return gpuSolver;
}


void print
(
    const fvMesh& mesh,
    const word& solver,
    const word& fieldName,
    const gpuLinearSolvers::Result& r
)
{
    if (solverPerformance::debug)
    {
        solverPerformance
        (
            solver,
            fieldName,
            r.initialResidual,
            r.finalResidual,
            r.nIterations,
            r.converged
        ).print(Info(mesh.comm()));
    }
}

} // End anonymous namespace


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    pisoControl piso(mesh);

    #include "createFields.H"
    #include "initContinuityErrs.H"

    if (Pstream::parRun())
    {
        FatalErrorInFunction
            << "gpuIcoFoam does not support parallel runs" << exit(FatalError);
    }

    if (mesh.moving())
    {
        FatalErrorInFunction
            << "gpuIcoFoam does not support moving meshes" << exit(FatalError);
    }

    const word snGrad(checkSchemes(mesh));
    const bool corrected = snGrad == "corrected";

    // Internal face delta coefficients of the snGrad scheme
    const surfaceScalarField& laplacianDeltaCoeffs =
        snGrad == "orthogonal"
      ? mesh.deltaCoeffs()
      : mesh.nonOrthDeltaCoeffs();

    // Mesh geometry and boundary conditions, faces of the non-empty patches
    // appended to the internal faces

    const label nInternalFaces = mesh.nInternalFaces();

    DynamicList<label> boundaryCells;
    DynamicList<scalar> Sf, magSf, nonOrthDeltaCoeffs, boundaryDeltaCoeffs;
    DynamicList<scalar> Ub, pb, phiAll;
    std::vector<gpuLinearSolvers::BoundaryType> UType, pType;

    forAll(mesh.Sf().primitiveField(), facei)
    {
        append(Sf, mesh.Sf()[facei]);
        magSf.append(mesh.magSf()[facei]);
        nonOrthDeltaCoeffs.append(laplacianDeltaCoeffs[facei]);
        phiAll.append(phi[facei]);
    }

    labelList patches;

    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fp = mesh.boundary()[patchi];

        if (isA<emptyFvPatch>(fp)) continue;

        if (fp.coupled())
        {
            FatalErrorInFunction
                << "Coupled patch " << fp.name() << " of type " << fp.type()
                << " is not supported by gpuIcoFoam" << exit(FatalError);
        }

        const gpuLinearSolvers::BoundaryType Ut =
            UBoundaryType(U.boundaryField()[patchi]);
        const gpuLinearSolvers::BoundaryType pt =
            pBoundaryType(p.boundaryField()[patchi]);

        patches.append(patchi);

        forAll(fp, i)
        {
            boundaryCells.append(fp.faceCells()[i]);
            append(Sf, mesh.Sf().boundaryField()[patchi][i]);
            magSf.append(mesh.magSf().boundaryField()[patchi][i]);
            nonOrthDeltaCoeffs.append
            (
                laplacianDeltaCoeffs.boundaryField()[patchi][i]
            );
            boundaryDeltaCoeffs.append(fp.deltaCoeffs()[i]);
            append(Ub, U.boundaryField()[patchi][i]);
            pb.append(p.boundaryField()[patchi][i]);
            phiAll.append(phi.boundaryField()[patchi][i]);
            UType.push_back(Ut);
            pType.push_back(pt);
        }
    }

    DynamicList<scalar> corrVecs;
    forAll(mesh.nonOrthCorrectionVectors().primitiveField(), facei)
    {
        append(corrVecs, mesh.nonOrthCorrectionVectors()[facei]);
    }

    const Vector<label> validComponents(mesh.validComponents<vector>());

    gpuLinearSolvers::PisoMesh gpuMesh;
    gpuMesh.nCells = mesh.nCells();
    gpuMesh.nInternalFaces = nInternalFaces;
    gpuMesh.nBoundaryFaces = boundaryCells.size();
    gpuMesh.owner = mesh.owner().begin();
    gpuMesh.neighbour = mesh.neighbour().begin();
    gpuMesh.boundaryCells = boundaryCells.begin();
    gpuMesh.V = mesh.V().begin();
    gpuMesh.Sf = Sf.begin();
    gpuMesh.magSf = magSf.begin();
    gpuMesh.weights = mesh.weights().primitiveField().begin();
    gpuMesh.nonOrthDeltaCoeffs = nonOrthDeltaCoeffs.begin();
    gpuMesh.nonOrthCorrectionVectors = corrVecs.begin();
    gpuMesh.boundaryDeltaCoeffs = boundaryDeltaCoeffs.begin();
    gpuMesh.UType = UType.data();
    gpuMesh.pType = pType.data();
    for (direction d = 0; d < vector::nComponents; d++)
    {
        gpuMesh.validComponents[d] = validComponents[d] != -1;
    }

    autoPtr<gpuLinearSolvers::PisoSystem> gpuPtr;

    try
    {
        Info<< "Using GPU " << gpuLinearSolvers::deviceDescription().c_str()
            << nl << endl;

        gpuPtr.reset(new gpuLinearSolvers::PisoSystem(gpuMesh));

        gpuPtr->setFields
        (
            reinterpret_cast<const scalar*>(U.primitiveField().begin()),
            Ub.begin(),
            p.primitiveField().begin(),
            pb.begin(),
            phiAll.begin()
        );
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU initialisation failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    gpuLinearSolvers::PisoSystem& gpu = gpuPtr();

    // Download the GPU fields into U, p and phi
    auto getFields = [&]()
    {
        List<scalar> Ui(3*mesh.nCells()), Ubi(Ub.size()), pbi(pb.size());
        List<scalar> phii(phiAll.size());

        gpu.getFields
        (
            Ui.begin(),
            Ubi.begin(),
            p.primitiveFieldRef().begin(),
            pbi.begin(),
            phii.begin()
        );

        vectorField& Uif = U.primitiveFieldRef();
        forAll(Uif, celli)
        {
            Uif[celli] =
                vector(Ui[3*celli], Ui[3*celli + 1], Ui[3*celli + 2]);
        }
        U.correctBoundaryConditions();
        p.correctBoundaryConditions();

        scalarField& phiIf = phi.primitiveFieldRef();
        forAll(phiIf, facei)
        {
            phiIf[facei] = phii[facei];
        }

        label bfi = nInternalFaces;
        forAll(patches, i)
        {
            scalarField& phip = phi.boundaryFieldRef()[patches[i]];
            forAll(phip, facei)
            {
                phip[facei] = phii[bfi++];
            }
        }
    };

    const scalar nu0 = nu.value();
    const bool steady = mesh.schemes().steady();

    // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

    Info<< "\nStarting time loop\n" << endl;

    try
    {
        while (runTime.loop())
        {
            Info<< "Time = " << runTime.userTimeName() << nl << endl;

            const scalar deltaT = runTime.deltaTValue();

            gpu.storeOldTime();

            {
                scalar meanCoNum = 0, CoNum = 0;
                gpu.courantNumber(deltaT, meanCoNum, CoNum);

                Info<< "Courant Number mean: " << meanCoNum
                    << " max: " << CoNum << endl;
            }

            // Momentum predictor

            gpu.assembleMomentum(deltaT, nu0, corrected);

            if (piso.momentumPredictor())
            {
                const dictionary& dict = mesh.solution().solverDict
                (
                    U.select
                    (
                        !steady && solutionControl::finalIteration(mesh)
                    )
                );

                if (dict.lookupOrDefault<label>("maxIter", 1) != 0)
                {
                    const word solver
                    (
                        solverName(dict, U.name(), "GPUPBiCGStab")
                    );

                    const gpuLinearSolvers::Controls controls
                    (
                        gpuSolverControls
                        (
                            dict,
                            U.name(),
                            gpuLinearSolvers::Method::PBiCGStab
                        )
                    );

                    for (direction d = 0; d < vector::nComponents; d++)
                    {
                        if (validComponents[d] == -1) continue;

                        print
                        (
                            mesh,
                            solver,
                            U.name() + vector::componentNames[d],
                            gpu.solveMomentum(d, controls)
                        );
                    }

                    gpu.correctVelocityBoundary();
                }
            }

            // --- PISO loop
            while (piso.correct())
            {
                gpu.predictFlux(deltaT);

                if (p.needReference())
                {
                    gpu.adjustFlux();
                }

                // Non-orthogonal pressure corrector loop
                while (piso.correctNonOrthogonal())
                {
                    const dictionary& dict = mesh.solution().solverDict
                    (
                        p.select
                        (
                            !steady && solutionControl::finalIteration(mesh)
                        )
                    );

                    const word solver(solverName(dict, p.name(), "GPUPCG"));

                    print
                    (
                        mesh,
                        solver,
                        p.name(),
                        gpu.solvePressure
                        (
                            gpuSolverControls
                            (
                                dict,
                                p.name(),
                                gpuLinearSolvers::Method::PCG
                            ),
                            corrected,
                            p.needReference(),
                            pRefCell,
                            pRefValue,
                            piso.finalNonOrthogonalIter()
                        )
                    );
                }

                {
                    scalar sumLocalContErr = 0, globalContErr = 0;
                    gpu.continuityErrors
                    (
                        deltaT,
                        sumLocalContErr,
                        globalContErr
                    );
                    cumulativeContErr += globalContErr;

                    Info<< "time step continuity errors : sum local = "
                        << sumLocalContErr
                        << ", global = " << globalContErr
                        << ", cumulative = " << cumulativeContErr
                        << endl;
                }

                gpu.correctVelocity();
            }

            if (runTime.writeTime())
            {
                getFields();
            }

            runTime.write();

            Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
                << "  ClockTime = " << runTime.elapsedClockTime() << " s"
                << nl << endl;
        }
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU solution failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    Info<< "End\n" << endl;

    return 0;
}


// ************************************************************************* //
