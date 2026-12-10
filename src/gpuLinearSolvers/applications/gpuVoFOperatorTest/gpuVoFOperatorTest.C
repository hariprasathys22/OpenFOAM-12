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
    gpuVoFOperatorTest

Description
    Compares the GPU VoF operators (gpuVoFSystem) with OpenFOAM on the state
    of a foamMultiRun case with an incompressibleVoFEnergy region at the
    start time. The region solvers are constructed as by foamMultiRun and the
    OpenFOAM results are taken from the solver's own objects where they are
    registered (nHatf, interfaceProperties:K) or computed with the same calls
    as the solver (fvc::flux with the div(phi,alpha) scheme).

    Prints the relative L2 and maximum differences of each operator; they
    should be at round-off level.

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "regionSolvers.H"
#include "VoFSolver.H"
#include "emptyFvPatch.H"
#include "fixedValueFvPatchFields.H"
#include "zeroGradientFvPatchFields.H"
#include "mixedFvPatchFields.H"
#include "fvcGrad.H"
#include "fvcFlux.H"
#include "fvcSnGrad.H"
#include "surfaceInterpolate.H"

#include "gpuVoFSystem.H"
#include "gpuLduSystem.H"
#include "gpuSolverControls.H"

#include <memory>
#include <type_traits>
#include <vector>

using namespace Foam;

static_assert
(
    std::is_same<scalar, double>::value && std::is_same<label, int>::value,
    "gpuVoFOperatorTest requires WM_PRECISION_OPTION=DP and WM_LABEL_SIZE=32"
);

// * * * * * * * * * * * * * * * Local Functions * * * * * * * * * * * * * * //

namespace
{

//- Access to the momentum matrix cached by VoFSolver::momentumPredictor
struct UEqnAccess
:
    public solvers::VoFSolver
{
    static fvVectorMatrix& UEqn(const solver& s)
    {
        const VoFSolver& v = static_cast<const VoFSolver&>(s);
        return const_cast<fvVectorMatrix&>((v.*(&UEqnAccess::tUEqn))());
    }
};


//- Read the density and kinematic viscosity of a phase
void readPhaseProperties
(
    const fvMesh& mesh,
    const word& phase,
    scalar& rho,
    scalar& nu
)
{
    const IOdictionary dict
    (
        IOobject
        (
            IOobject::groupName("physicalProperties", phase),
            mesh.time().constant(),
            mesh,
            IOobject::MUST_READ,
            IOobject::NO_WRITE,
            false
        )
    );

    if (dict.lookup<word>("viscosityModel") != "constant")
    {
        FatalIOErrorInFunction(dict)
            << "Only the constant viscosityModel is supported"
            << exit(FatalIOError);
    }

    rho = dict.lookup<scalar>("rho");
    nu = dict.lookup<scalar>("nu");
}


//- Non-empty patches, whose faces follow the internal faces on the GPU
labelList gpuPatches(const fvMesh& mesh)
{
    labelList patches;

    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fp = mesh.boundary()[patchi];

        if (isA<emptyFvPatch>(fp)) continue;

        if (fp.coupled())
        {
            FatalErrorInFunction
                << "Coupled patch " << fp.name() << " of type " << fp.type()
                << " is not supported" << exit(FatalError);
        }

        patches.append(patchi);
    }

    return patches;
}


//- Values of a surface field: internal faces followed by the GPU patches
template<class Type>
std::vector<Type> allFaces
(
    const SurfaceField<Type>& sf,
    const labelList& patches
)
{
    std::vector<Type> v(sf.primitiveField().begin(), sf.primitiveField().end());

    forAll(patches, i)
    {
        const fvsPatchField<Type>& pf = sf.boundaryField()[patches[i]];
        v.insert(v.end(), pf.begin(), pf.end());
    }

    return v;
}


//- Boundary values of a vol field on the GPU patches
template<class Type>
std::vector<Type> boundaryValues
(
    const VolField<Type>& vf,
    const labelList& patches
)
{
    std::vector<Type> v;

    forAll(patches, i)
    {
        const fvPatchField<Type>& pf = vf.boundaryField()[patches[i]];
        v.insert(v.end(), pf.begin(), pf.end());
    }

    return v;
}


const double* ptr(const std::vector<vector>& v)
{
    return reinterpret_cast<const double*>(v.data());
}


const double* ptr(const UList<vector>& v)
{
    return reinterpret_cast<const double*>(v.begin());
}


const double* ptr(const UList<tensor>& v)
{
    return reinterpret_cast<const double*>(v.begin());
}


//- Boundary condition types of U on the GPU patches
std::vector<gpuLinearSolvers::VoFBc> vectorBcTypes
(
    const volVectorField& vf,
    const labelList& patches
)
{
    std::vector<gpuLinearSolvers::VoFBc> types;

    forAll(patches, i)
    {
        const fvPatchVectorField& pf = vf.boundaryField()[patches[i]];

        gpuLinearSolvers::VoFBc t = gpuLinearSolvers::VoFBc::fixedValue;

        if (isA<zeroGradientFvPatchVectorField>(pf))
        {
            t = gpuLinearSolvers::VoFBc::zeroGradient;
        }
        else if (!isA<fixedValueFvPatchVectorField>(pf))
        {
            FatalErrorInFunction
                << vf.name() << " boundary condition " << pf.type()
                << " of patch " << pf.patch().name()
                << " is not supported" << exit(FatalError);
        }

        types.insert(types.end(), pf.size(), t);
    }

    return types;
}


//- Values of the patch fields of a FieldField (e.g. fvMatrix
//  internalCoeffs) on the GPU patches
template<class Type>
std::vector<Type> patchValues
(
    const FieldField<Field, Type>& ff,
    const labelList& patches
)
{
    std::vector<Type> v;

    forAll(patches, i)
    {
        const Field<Type>& pf = ff[patches[i]];
        v.insert(v.end(), pf.begin(), pf.end());
    }

    return v;
}


//- Boundary condition types and mixed coefficients of a scalar field on the
//  GPU patches
struct ScalarBc
{
    std::vector<gpuLinearSolvers::VoFBc> types;
    std::vector<scalar> valueFraction, refValue, refGrad;

    ScalarBc(const volScalarField& vf, const labelList& patches)
    {
        forAll(patches, i)
        {
            const fvPatchScalarField& pf = vf.boundaryField()[patches[i]];

            gpuLinearSolvers::VoFBc t = gpuLinearSolvers::VoFBc::fixedValue;
            scalarField pvf(pf.size(), 0), pref(pf.size(), 0);
            scalarField pgrad(pf.size(), 0);

            if (isA<mixedFvPatchScalarField>(pf))
            {
                const mixedFvPatchScalarField& mpf =
                    refCast<const mixedFvPatchScalarField>(pf);
                t = gpuLinearSolvers::VoFBc::mixed;
                pvf = mpf.valueFraction();
                pref = mpf.refValue();
                pgrad = mpf.refGrad();
            }
            else if (isA<zeroGradientFvPatchScalarField>(pf))
            {
                t = gpuLinearSolvers::VoFBc::zeroGradient;
            }
            else if (!isA<fixedValueFvPatchScalarField>(pf))
            {
                FatalErrorInFunction
                    << vf.name() << " boundary condition " << pf.type()
                    << " of patch " << pf.patch().name()
                    << " is not supported" << exit(FatalError);
            }

            types.insert(types.end(), pf.size(), t);
            valueFraction.insert(valueFraction.end(), pvf.begin(), pvf.end());
            refValue.insert(refValue.end(), pref.begin(), pref.end());
            refGrad.insert(refGrad.end(), pgrad.begin(), pgrad.end());
        }
    }
};


//- Print the relative L2 and maximum absolute difference of a and b;
//  returns the relative difference
scalar compare
(
    const word& name,
    const double* a,
    const double* b,
    const label n
)
{
    scalar sumA = 0, sumD = 0, maxD = 0;
    label iMax = -1;

    for (label i = 0; i < n; i++)
    {
        const scalar d = mag(a[i] - b[i]);
        sumA += sqr(a[i]);
        sumD += sqr(d);
        if (d > maxD)
        {
            maxD = d;
            iMax = i;
        }
    }

    const scalar rel = Foam::sqrt(sumD)/max(Foam::sqrt(sumA), vSmall);

    Info<< "    " << name.c_str() << ": relative L2 " << rel
        << ", max |difference| " << maxD;
    if (iMax >= 0)
    {
        Info<< " (OpenFOAM " << a[iMax] << ", GPU " << b[iMax] << ")";
    }
    Info<< endl;

    return rel;
}

} // End anonymous namespace


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    argList::addOption
    (
        "tolerance",
        "scalar",
        "maximum relative difference to pass (default 1e-12)"
    );
    argList::addOption
    (
        "mulesTolerance",
        "scalar",
        "maximum relative difference of the alpha time step to pass, which"
        " includes the difference of the linear solvers (default 1e-10)"
    );

    #include "setRootCase.H"
    #include "createTime.H"

    const scalar tolerance = args.optionLookupOrDefault<scalar>
    (
        "tolerance",
        1e-12
    );
    const scalar mulesTolerance = args.optionLookupOrDefault<scalar>
    (
        "mulesTolerance",
        1e-10
    );

    // Create the region meshes and solvers as foamMultiRun
    regionSolvers solvers(runTime);

    label fluidi = -1;
    for (label i = 0; i < solvers.size(); i++)
    {
        if (solvers[i].type() == "incompressibleVoFEnergy")
        {
            fluidi = i;
        }
    }

    if (fluidi < 0)
    {
        FatalErrorInFunction
            << "No incompressibleVoFEnergy region" << exit(FatalError);
    }

    const fvMesh& mesh = solvers[fluidi].mesh;

    const IOdictionary phaseProperties
    (
        IOobject
        (
            "phaseProperties",
            runTime.constant(),
            mesh,
            IOobject::MUST_READ,
            IOobject::NO_WRITE,
            false
        )
    );
    const wordList phases(phaseProperties.lookup("phases"));
    const scalar sigma = phaseProperties.lookup<scalar>("sigma");

    const volScalarField& alpha1 =
        mesh.lookupObject<volScalarField>(IOobject::groupName("alpha", phases[0]));
    const surfaceScalarField& phi =
        mesh.lookupObject<surfaceScalarField>("phi");
    const surfaceScalarField& nHatf =
        mesh.lookupObject<surfaceScalarField>("nHatf");
    const volScalarField& K =
        mesh.lookupObject<volScalarField>("interfaceProperties:K");

    // Interface compression coefficient of the div(phi,alpha) scheme
    ITstream& alphaScheme = mesh.schemes().div("div(phi,alpha)");
    scalar cAlpha = 0;
    {
        ITstream is(alphaScheme);
        const word gauss(is);
        const word compression(is);
        const word base(is);
        is >> cAlpha;

        if
        (
            gauss != "Gauss"
         || compression != "interfaceCompression"
         || base != "vanLeer"
        )
        {
            FatalErrorInFunction
                << "Only div(phi,alpha) Gauss interfaceCompression vanLeer"
                << " <cAlpha> is supported" << exit(FatalError);
        }
    }

    const labelList patches(gpuPatches(mesh));

    // Mesh
    const std::vector<vector> Sf(allFaces(mesh.Sf(), patches));
    const std::vector<vector> Cf(allFaces(mesh.Cf(), patches));
    const std::vector<scalar> magSf(allFaces(mesh.magSf(), patches));
    const std::vector<scalar> nonOrthDC
    (
        allFaces(mesh.nonOrthDeltaCoeffs(), patches)
    );

    std::vector<label> bCells;
    std::vector<scalar> bDeltaCoeffs;
    forAll(patches, i)
    {
        const fvPatch& fp = mesh.boundary()[patches[i]];
        bCells.insert(bCells.end(), fp.faceCells().begin(), fp.faceCells().end());
        bDeltaCoeffs.insert
        (
            bDeltaCoeffs.end(),
            fp.deltaCoeffs().begin(),
            fp.deltaCoeffs().end()
        );
    }

    gpuLinearSolvers::VoFMesh gm;
    gm.nCells = mesh.nCells();
    gm.nInternalFaces = mesh.nInternalFaces();
    gm.nBoundaryFaces = bCells.size();
    gm.owner = mesh.owner().begin();
    gm.neighbour = mesh.neighbour().begin();
    gm.boundaryCells = bCells.data();
    gm.V = mesh.V().begin();
    gm.C = ptr(mesh.C().primitiveField());
    gm.Cf = ptr(Cf);
    gm.Sf = ptr(Sf);
    gm.magSf = magSf.data();
    gm.weights = mesh.weights().primitiveField().begin();
    gm.nonOrthDeltaCoeffs = nonOrthDC.data();
    gm.boundaryDeltaCoeffs = bDeltaCoeffs.data();

    const label n = mesh.nCells();
    const label nAll = Sf.size();

    Info<< nl << "Region " << mesh.name() << ": " << n << " cells, "
        << nAll << " faces (" << mesh.nInternalFaces() << " internal)" << nl
        << "Using GPU " << gpuLinearSolvers::deviceDescription().c_str()
        << nl << endl;

    // OpenFOAM results
    const volVectorField gradAlphaRef(fvc::grad(alpha1, "nHat"));
    const surfaceScalarField stfRef
    (
        fvc::interpolate(sigma*K)*fvc::snGrad(alpha1)
    );
    const surfaceScalarField alphaPhiRef
    (
        fvc::flux(phi, alpha1, alphaScheme)
    );

    // As interfaceProperties::deltaN_
    const scalar deltaN =
        (1e-8/Foam::pow(average(mesh.V()), 1.0/3.0)).value();

    // GPU results
    std::vector<scalar> gradAlpha(3*n), K_gpu(n), nHatf_gpu(nAll);
    std::vector<scalar> stf(nAll), alphaPhi(nAll);

    // GPU results of the alpha time step
    const label nb = bCells.size();
    std::vector<scalar> alpha_gpu(n), alphab_gpu(nb), alphaPhi1_gpu(nAll);
    std::vector<scalar> K1_gpu(n), nHatf1_gpu(nAll);
    gpuLinearSolvers::Result predictorResult = {0, 0, 0, 0, false};

    const dictionary& alphaControls =
        mesh.solution().solverDict(alpha1.name());
    const label nAlphaCorr = alphaControls.lookup<label>("nAlphaCorr");
    const label nLimiterIter = alphaControls.lookup<label>("nLimiterIter");

    if
    (
        alphaControls.lookup<label>("nAlphaSubCycles") != 1
     || !alphaControls.lookupOrDefault<Switch>("MULESCorr", false)
     || alphaControls.lookupOrDefault<Switch>("alphaApplyPrevCorr", false)
     || alphaControls.lookupOrDefault<scalar>("extremaCoeff", 0) != 0
     || alphaControls.lookupOrDefault<scalar>("smoothLimiter", 0) != 0
     || word(mesh.schemes().ddt("ddt(alpha)")) != "Euler"
    )
    {
        FatalErrorInFunction
            << "Only Euler, MULESCorr yes, nAlphaSubCycles 1 without"
            << " alphaApplyPrevCorr, extremaCoeff and smoothLimiter are"
            << " supported" << exit(FatalError);
    }

    const gpuLinearSolvers::Controls predictorControls
    (
        gpuSolverControls
        (
            alphaControls,
            alpha1.name(),
            gpuLinearSolvers::Method::PBiCGStab
        )
    );

    const word startTime(runTime.name());

    std::unique_ptr<gpuLinearSolvers::VoFSystem> gpuPtr;

    try
    {
        gpuPtr.reset(new gpuLinearSolvers::VoFSystem(gm));
        gpuLinearSolvers::VoFSystem& gpu = *gpuPtr;

        gpu.setAlpha
        (
            alpha1.primitiveField().begin(),
            boundaryValues(alpha1, patches).data()
        );
        {
            const ScalarBc bc(alpha1, patches);
            gpu.setAlphaBoundary
            (
                bc.types.data(),
                bc.valueFraction.data(),
                bc.refValue.data(),
                bc.refGrad.data()
            );
        }
        gpu.setPhi(allFaces(phi, patches).data());

        gpu.correctInterface(deltaN);
        gpu.surfaceTensionForce(sigma);
        gpu.alphaFlux(cAlpha);

        gpu.getGradAlpha(gradAlpha.data());
        gpu.getK(K_gpu.data());
        gpu.getNHatf(nHatf_gpu.data());
        gpu.getSurfaceTensionForce(stf.data());
        gpu.getAlphaPhi(alphaPhi.data());

        // Alpha time step: the fixed values of alpha1 are those of the new
        // time, as set by updateCoeffs in the alpha1Eqn construction
        gpu.storeAlphaOld();

        runTime++;

        volScalarField::Boundary& alpha1Bf =
            const_cast<volScalarField&>(alpha1).boundaryFieldRef();
        forAll(patches, i)
        {
            fvPatchScalarField& pf = alpha1Bf[patches[i]];
            if (isA<fixedValueFvPatchScalarField>(pf))
            {
                pf.updateCoeffs();
            }
        }
        gpu.setAlphaFixedValues(boundaryValues(alpha1, patches).data());

        predictorResult = gpu.alphaPredictor
        (
            runTime.deltaTValue(),
            cAlpha,
            deltaN,
            nAlphaCorr,
            nLimiterIter,
            predictorControls
        );

        gpu.getAlpha(alpha_gpu.data(), alphab_gpu.data());
        gpu.getAlphaPhi1(alphaPhi1_gpu.data());
        gpu.getK(K1_gpu.data());
        gpu.getNHatf(nHatf1_gpu.data());
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU operator evaluation failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    Info<< "Time = " << startTime << ", alpha range "
        << gMin(alpha1.primitiveField()) << " .. "
        << gMax(alpha1.primitiveField()) << ", deltaN " << deltaN
        << ", sigma " << sigma << ", cAlpha " << cAlpha << nl << endl;

    scalar worst = 0;

    Info<< "Interface properties" << endl;
    worst = max
    (
        worst,
        compare
        (
            "grad(alpha)",
            ptr(gradAlphaRef.primitiveField()),
            gradAlpha.data(),
            3*n
        )
    );
    {
        const std::vector<scalar> ref(allFaces(nHatf, patches));
        worst = max(worst, compare("nHatf", ref.data(), nHatf_gpu.data(), nAll));
    }
    worst = max
    (
        worst,
        compare("K", K.primitiveField().begin(), K_gpu.data(), n)
    );
    {
        const std::vector<scalar> ref(allFaces(stfRef, patches));
        worst = max
        (
            worst,
            compare("surfaceTensionForce", ref.data(), stf.data(), nAll)
        );
    }

    Info<< nl << "Alpha transport" << endl;
    {
        const std::vector<scalar> ref(allFaces(alphaPhiRef, patches));
        worst = max
        (
            worst,
            compare
            (
                "alphaPhi (interfaceCompression)",
                ref.data(),
                alphaPhi.data(),
                nAll
            )
        );
    }

    Info<< nl << (worst <= tolerance ? "PASSED" : "FAILED")
        << ": largest relative difference " << worst
        << " (tolerance " << tolerance << ")" << nl << endl;

    // OpenFOAM alpha time step: incompressibleVoFEnergy::prePredictor
    // (twoPhaseSolver::alphaPredictor, mixture.correct and rhoPhi)
    Info<< "Alpha time step to " << runTime.name() << ", deltaT "
        << runTime.deltaTValue() << nl << endl;

    solvers[fluidi].prePredictor();

    Info<< nl << "GPU predictor solve: initial residual "
        << predictorResult.initialResidual << ", final residual "
        << predictorResult.finalResidual << ", iterations "
        << predictorResult.nIterations << nl << endl;

    scalar worstMules = 0;

    // alpha1 differs by the linear solver tolerance, which the interface
    // normal amplifies where |grad(alpha)| ~ deltaN: nHatf and K of the step
    // are reported only. The interface operators are checked on the
    // OpenFOAM alpha1 of the new time instead.
    Info<< "MULES alpha time step (nAlphaCorr " << nAlphaCorr
        << ", nLimiterIter " << nLimiterIter << ")" << endl;
    worstMules = max
    (
        worstMules,
        compare
        (
            "alpha1",
            alpha1.primitiveField().begin(),
            alpha_gpu.data(),
            n
        )
    );
    {
        const std::vector<scalar> ref(boundaryValues(alpha1, patches));
        worstMules = max
        (
            worstMules,
            compare("alpha1 boundary", ref.data(), alphab_gpu.data(), nb)
        );
    }
    {
        const surfaceScalarField& alphaPhi1 =
            mesh.lookupObject<surfaceScalarField>
            (
                IOobject::groupName("alphaPhi", phases[0])
            );
        const std::vector<scalar> ref(allFaces(alphaPhi1, patches));
        worstMules = max
        (
            worstMules,
            compare("alphaPhi1", ref.data(), alphaPhi1_gpu.data(), nAll)
        );
    }

    Info<< "  (not checked)" << endl;
    {
        const std::vector<scalar> ref(allFaces(nHatf, patches));
        compare("nHatf", ref.data(), nHatf1_gpu.data(), nAll);
    }
    compare("K", K.primitiveField().begin(), K1_gpu.data(), n);

    Info<< nl << (worstMules <= mulesTolerance ? "PASSED" : "FAILED")
        << ": largest relative difference " << worstMules
        << " (tolerance " << mulesTolerance << ")" << nl << endl;

    // Interface of the OpenFOAM alpha1 of the new time
    scalar worstInterface = 0;
    try
    {
        gpuLinearSolvers::VoFSystem& gpu = *gpuPtr;

        gpu.setAlpha
        (
            alpha1.primitiveField().begin(),
            boundaryValues(alpha1, patches).data()
        );
        {
            const ScalarBc bc(alpha1, patches);
            gpu.setAlphaBoundary
            (
                bc.types.data(),
                bc.valueFraction.data(),
                bc.refValue.data(),
                bc.refGrad.data()
            );
        }
        gpu.correctInterface(deltaN);
        gpu.getK(K1_gpu.data());
        gpu.getNHatf(nHatf1_gpu.data());
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU operator evaluation failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    Info<< "Interface properties of the new OpenFOAM alpha1" << endl;
    {
        const std::vector<scalar> ref(allFaces(nHatf, patches));
        worstInterface = max
        (
            worstInterface,
            compare("nHatf", ref.data(), nHatf1_gpu.data(), nAll)
        );
    }
    worstInterface = max
    (
        worstInterface,
        compare("K", K.primitiveField().begin(), K1_gpu.data(), n)
    );

    Info<< nl << (worstInterface <= tolerance ? "PASSED" : "FAILED")
        << ": largest relative difference " << worstInterface
        << " (tolerance " << tolerance << ")" << nl << endl;

    // Momentum matrix: OpenFOAM incompressibleVoFEnergy::momentumPredictor
    // (momentumPredictor no: assembled, relaxed and cached as tUEqn) and the
    // GPU assembly from the same alpha1, alphaPhi1, rho and U
    solvers[fluidi].momentumPredictor();

    fvVectorMatrix& UEqn = UEqnAccess::UEqn(solvers[fluidi]);
    const volVectorField& U = mesh.lookupObject<volVectorField>("U");
    const volScalarField& rho = mesh.lookupObject<volScalarField>("rho");

    scalar rho1, nu1, rho2, nu2;
    readPhaseProperties(mesh, phases[0], rho1, nu1);
    readPhaseProperties(mesh, phases[1], rho2, nu2);

    const label nf = mesh.nInternalFaces();
    std::vector<scalar> nu_gpu(n), nub_gpu(nb), rhoPhi_gpu(nAll);
    std::vector<scalar> gradU_gpu(9*n), diag_gpu(n), upper_gpu(nf);
    std::vector<scalar> lower_gpu(nf), source_gpu(3*n), ic_gpu(3*nb);
    std::vector<scalar> bc_gpu(3*nb), A_gpu(n), H_gpu(3*n);

    try
    {
        gpuLinearSolvers::VoFSystem& gpu = *gpuPtr;

        // alpha1 (cells and boundary) is OpenFOAM's from the interface check
        gpu.setAlphaPhi1
        (
            allFaces
            (
                mesh.lookupObject<surfaceScalarField>
                (
                    IOobject::groupName("alphaPhi", phases[0])
                ),
                patches
            ).data()
        );
        gpu.mixtureViscosity(rho1, nu1, rho2, nu2);
        gpu.rhoPhi(rho1, rho2);

        gpu.setRho
        (
            rho.primitiveField().begin(),
            boundaryValues(rho, patches).data()
        );
        gpu.setRhoOld(rho.oldTime().primitiveField().begin());

        gpu.setU
        (
            ptr(U.primitiveField()),
            ptr(boundaryValues(U, patches))
        );
        gpu.setUOld(ptr(U.oldTime().primitiveField()));
        gpu.setUBoundary(vectorBcTypes(U, patches).data());

        gpu.momentumMatrix(runTime.deltaTValue(), UEqn.relaxationFactor());

        gpu.getNu(nu_gpu.data(), nub_gpu.data());
        gpu.getRhoPhi(rhoPhi_gpu.data());
        gpu.getGradU(gradU_gpu.data());
        gpu.getMomentumMatrix
        (
            diag_gpu.data(),
            upper_gpu.data(),
            lower_gpu.data(),
            source_gpu.data(),
            ic_gpu.data(),
            bc_gpu.data()
        );
        gpu.getAH(A_gpu.data(), H_gpu.data());
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU momentum assembly failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    scalar worstMomentum = 0;

    Info<< "Momentum matrix (relaxation factor "
        << UEqn.relaxationFactor() << ")" << endl;

    if (mesh.foundObject<volScalarField>("nu"))
    {
        const volScalarField& nuRef = mesh.lookupObject<volScalarField>("nu");
        worstMomentum = max
        (
            worstMomentum,
            compare("nu", nuRef.primitiveField().begin(), nu_gpu.data(), n)
        );
        const std::vector<scalar> ref(boundaryValues(nuRef, patches));
        worstMomentum = max
        (
            worstMomentum,
            compare("nu boundary", ref.data(), nub_gpu.data(), nb)
        );
    }
    {
        const std::vector<scalar> ref
        (
            allFaces(mesh.lookupObject<surfaceScalarField>("rhoPhi"), patches)
        );
        worstMomentum = max
        (
            worstMomentum,
            compare("rhoPhi", ref.data(), rhoPhi_gpu.data(), nAll)
        );
    }
    {
        const volTensorField gradURef(fvc::grad(U));
        worstMomentum = max
        (
            worstMomentum,
            compare
            (
                "grad(U)",
                ptr(gradURef.primitiveField()),
                gradU_gpu.data(),
                9*n
            )
        );
    }
    worstMomentum = max
    (
        worstMomentum,
        compare("diag", UEqn.diag().begin(), diag_gpu.data(), n)
    );
    worstMomentum = max
    (
        worstMomentum,
        compare("upper", UEqn.upper().begin(), upper_gpu.data(), nf)
    );
    worstMomentum = max
    (
        worstMomentum,
        compare("lower", UEqn.lower().begin(), lower_gpu.data(), nf)
    );
    worstMomentum = max
    (
        worstMomentum,
        compare("source", ptr(UEqn.source()), source_gpu.data(), 3*n)
    );
    {
        const std::vector<vector> ref
        (
            patchValues(UEqn.internalCoeffs(), patches)
        );
        worstMomentum = max
        (
            worstMomentum,
            compare("internalCoeffs", ptr(ref), ic_gpu.data(), 3*nb)
        );
    }
    {
        const std::vector<vector> ref
        (
            patchValues(UEqn.boundaryCoeffs(), patches)
        );
        worstMomentum = max
        (
            worstMomentum,
            compare("boundaryCoeffs", ptr(ref), bc_gpu.data(), 3*nb)
        );
    }
    {
        const volScalarField ARef(UEqn.A());
        worstMomentum = max
        (
            worstMomentum,
            compare("A", ARef.primitiveField().begin(), A_gpu.data(), n)
        );
    }
    {
        const volVectorField HRef(UEqn.H());
        worstMomentum = max
        (
            worstMomentum,
            compare("H", ptr(HRef.primitiveField()), H_gpu.data(), 3*n)
        );
    }

    Info<< nl << (worstMomentum <= tolerance ? "PASSED" : "FAILED")
        << ": largest relative difference " << worstMomentum
        << " (tolerance " << tolerance << ")" << nl << endl;

    const bool passed =
        worst <= tolerance
     && worstMules <= mulesTolerance
     && worstInterface <= tolerance
     && worstMomentum <= tolerance;

    return passed ? 0 : 1;
}


// ************************************************************************* //
