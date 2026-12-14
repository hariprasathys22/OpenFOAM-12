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

    In parallel (-parallel) each process runs the GPU operators on its
    subdomain with the processor patches as coupled faces, against
    OpenFOAM's parallel results; the differences are global.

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
#include "fvcSurfaceIntegrate.H"
#include "surfaceInterpolate.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "flowRateInletVelocityFvPatchVectorField.H"
#include "Function1.H"
#include "OStringStream.H"
#include "IStringStream.H"

#include "processorFvPatch.H"

#include "gpuVoFSystem.H"
#include "gpuLduSystem.H"
#include "gpuSolverControls.H"
#include "gpuProcessorCommunicator.H"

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

        if (fp.coupled() && !isA<processorFvPatch>(fp))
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

        if (isA<processorFvPatch>(pf.patch()))
        {
            t = gpuLinearSolvers::VoFBc::coupled;
        }
        else if (isA<zeroGradientFvPatchVectorField>(pf))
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


//- Dictionary of the entries written by a patch field
template<class PatchField>
dictionary patchDict(const PatchField& pf)
{
    OStringStream os;
    pf.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}


//- Boundary condition types of p_rgh and p0 of the prghTotalPressure
//  faces on the GPU patches
void pressureBc
(
    const volScalarField& p,
    const labelList& patches,
    std::vector<gpuLinearSolvers::VoFPressureBc>& types,
    std::vector<scalar>& p0
)
{
    forAll(patches, i)
    {
        const fvPatchScalarField& pf = p.boundaryField()[patches[i]];

        gpuLinearSolvers::VoFPressureBc t =
            gpuLinearSolvers::VoFPressureBc::zeroGradient;
        scalarField pp0(pf.size(), 0);

        if (isA<processorFvPatch>(pf.patch()))
        {
            t = gpuLinearSolvers::VoFPressureBc::coupled;
        }
        else if (isA<fixedFluxPressureFvPatchScalarField>(pf))
        {
            t = gpuLinearSolvers::VoFPressureBc::fixedFluxPressure;
        }
        else if (pf.type() == "prghTotalPressure")
        {
            const dictionary dict(patchDict(pf));
            if
            (
                dict.lookupOrDefault<word>("psi", "none") != "none"
             || dict.lookupOrDefault<word>("rho", "rho") != "rho"
             || dict.lookupOrDefault<word>("U", "U") != "U"
             || dict.lookupOrDefault<word>("phi", "phi") != "phi"
            )
            {
                FatalErrorInFunction
                    << "prghTotalPressure of patch " << pf.patch().name()
                    << " must use psi none, rho, U and phi"
                    << exit(FatalError);
            }
            t = gpuLinearSolvers::VoFPressureBc::prghTotalPressure;
            pp0 = scalarField("p0", dict, pf.size());
        }
        else if (isA<fixedValueFvPatchScalarField>(pf))
        {
            t = gpuLinearSolvers::VoFPressureBc::fixedValue;
        }
        else if (!isA<zeroGradientFvPatchScalarField>(pf))
        {
            FatalErrorInFunction
                << p.name() << " boundary condition " << pf.type()
                << " of patch " << pf.patch().name()
                << " is not supported" << exit(FatalError);
        }

        types.insert(types.end(), pf.size(), t);
        p0.insert(p0.end(), pp0.begin(), pp0.end());
    }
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

            if (isA<processorFvPatch>(pf.patch()))
            {
                t = gpuLinearSolvers::VoFBc::coupled;
            }
            else if (isA<mixedFvPatchScalarField>(pf))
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

    // Global norms in parallel; the values at the maximum are printed by
    // the process holding it
    const scalar localMaxD = maxD;
    reduce(sumA, sumOp<scalar>());
    reduce(sumD, sumOp<scalar>());
    reduce(maxD, maxOp<scalar>());

    const scalar rel = Foam::sqrt(sumD)/max(Foam::sqrt(sumA), vSmall);

    Info<< "    " << name.c_str() << ": relative L2 " << rel
        << ", max |difference| " << maxD;
    if (!Pstream::parRun() && iMax >= 0)
    {
        Info<< " (OpenFOAM " << a[iMax] << ", GPU " << b[iMax] << ")";
    }
    Info<< endl;

    if (Pstream::parRun() && iMax >= 0 && localMaxD == maxD && maxD > 0)
    {
        Pout<< "        at index " << iMax << " of " << n << ": OpenFOAM "
            << a[iMax] << ", GPU " << b[iMax] << endl;
    }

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

    argList::addOption
    (
        "pressureTolerance",
        "scalar",
        "maximum relative difference of the pressure corrector to pass,"
        " which includes the difference of the p_rgh solvers (default 5e-8)"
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
    const scalar pressureTolerance = args.optionLookupOrDefault<scalar>
    (
        "pressureTolerance",
        5e-8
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

    // As fvc::reconstruct
    const volTensorField reconstructInv
    (
        inv(fvc::surfaceSum((mesh.Sf()/mesh.magSf())*mesh.Sf()))
    );
    gm.reconstructInv = ptr(reconstructInv.primitiveField());

    const label n = mesh.nCells();
    const label nAll = Sf.size();

    // One device per process, by rank, in parallel runs
    if (Pstream::parRun())
    {
        gpuLinearSolvers::setDevice(Pstream::myProcNo());
    }

    // Processor patch faces and their communication
    const gpuProcessorCommunicator comm(mesh, patches);

    Info<< nl << "Region " << mesh.name() << ": " << n << " cells, "
        << nAll << " faces (" << mesh.nInternalFaces() << " internal)" << nl
        << "Using GPU " << gpuLinearSolvers::deviceDescription().c_str()
        << nl << endl;

    if (Pstream::parRun())
    {
        Pout<< "Region " << mesh.name() << ": " << n << " cells, "
            << comm.nCoupled() << " processor faces" << endl;
    }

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
    double Co_gpu[4] = {0, 0, 0, 0};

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

        if (Pstream::parRun())
        {
            gpu.setCoupled
            (
                comm.nCoupled(),
                comm.faces(),
                comm.weights(),
                comm.delta(),
                &comm
            );
        }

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

        gpu.courantNumbers(Co_gpu[0], Co_gpu[1], Co_gpu[2], Co_gpu[3]);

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

    // Courant numbers as fluidSolver and twoPhaseVoFSolver::correctCoNum
    // without 0.5*deltaT (global max and means)
    {
        const scalarField sumPhi
        (
            fvc::surfaceSum(mag(phi))().primitiveField()
        );
        const scalarField& a = alpha1.primitiveField();
        const scalarField nearInterface
        (
            pos0(a - 0.01)*pos0(0.99 - a)
        );
        const scalarField& V = mesh.V();
        const scalar sumV = gSum(V);

        const double CoRef[4] =
        {
            gMax(sumPhi/V),
            gSum(sumPhi)/sumV,
            gMax(nearInterface*sumPhi/V),
            gSum(nearInterface*sumPhi)/sumV
        };

        // compare() reduces: evaluate on the master only
        const label nCo = Pstream::master() ? 4 : 0;
        worst = max
        (
            worst,
            compare("Courant numbers (max, mean, alpha)", CoRef, Co_gpu, nCo)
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

    // Pressure corrector: GPU from the state after momentumPredictor, then
    // OpenFOAM incompressibleVoFEnergy::pressureCorrector
    const volScalarField& p_rgh = mesh.lookupObject<volScalarField>("p_rgh");
    const volScalarField& pRef = mesh.lookupObject<volScalarField>("p");

    // The old-time phi as created by ddtCorr in the pressure corrector
    const_cast<surfaceScalarField&>(phi).oldTime();

    const label nCorr =
        mesh.solution().dict().subDict("PIMPLE").lookup<label>("nCorrectors");

    std::vector<gpuLinearSolvers::Result> pResults(nCorr);
    std::vector<scalar> Uin_gpu(3*n), Ubin_gpu(3*nb);
    std::vector<scalar> U_gpu(3*n), Ub_gpu(3*nb), phi_gpu(nAll);
    std::vector<scalar> prgh_gpu(n), prghb_gpu(nb), p_gpu(n), pb_gpu(nb);

    try
    {
        gpuLinearSolvers::VoFSystem& gpu = *gpuPtr;

        // flowRateInletVelocity (mass flow rate) on the GPU
        label start = 0;
        forAll(patches, i)
        {
            const fvPatchVectorField& Up = U.boundaryField()[patches[i]];

            if (isA<flowRateInletVelocityFvPatchVectorField>(Up))
            {
                const dictionary dict(patchDict(Up));

                if
                (
                    !dict.found("massFlowRate")
                 || dict.found("profile")
                 || dict.found("alpha")
                )
                {
                    FatalErrorInFunction
                        << "flowRateInletVelocity of patch "
                        << Up.patch().name()
                        << " must specify a massFlowRate without profile"
                        << " or alpha" << exit(FatalError);
                }

                const autoPtr<Function1<scalar>> flowRate
                (
                    Function1<scalar>::New
                    (
                        "massFlowRate",
                        dimTime,
                        dimMass/dimTime,
                        dict
                    )
                );

                gpu.updateFlowRateInlet
                (
                    start,
                    Up.size(),
                    flowRate->value(runTime.value())
                );
            }

            start += Up.size();
        }
        gpu.getU(Uin_gpu.data(), Ubin_gpu.data());

        std::vector<gpuLinearSolvers::VoFPressureBc> pTypes;
        std::vector<scalar> p0;
        pressureBc(p_rgh, patches, pTypes, p0);

        gpu.setPhiOld(allFaces(phi.oldTime(), patches).data());
        gpu.setPrgh
        (
            p_rgh.primitiveField().begin(),
            boundaryValues(p_rgh, patches).data()
        );
        gpu.setPrghBoundary(pTypes.data(), p0.data());
        {
            const volScalarField& gh = mesh.lookupObject<volScalarField>("gh");
            const surfaceScalarField& ghf =
                mesh.lookupObject<surfaceScalarField>("ghf");
            gpu.setBuoyancy
            (
                gh.primitiveField().begin(),
                boundaryValues(gh, patches).data(),
                allFaces(ghf, patches).data()
            );
        }

        const dictionary& pDict = mesh.solution().solverDict("p_rgh");
        const dictionary& pFinalDict =
            mesh.solution().solverDict("p_rghFinal");

        gpu.pressureCorrector
        (
            runTime.deltaTValue(),
            sigma,
            nCorr,
            gpuSolverControls(pDict, "p_rgh", gpuLinearSolvers::Method::PCG),
            gpuSolverControls
            (
                pFinalDict,
                "p_rghFinal",
                gpuLinearSolvers::Method::PCG
            ),
            false,
            pResults.data()
        );

        gpu.getU(U_gpu.data(), Ub_gpu.data());
        gpu.getPhi(phi_gpu.data());
        gpu.getPressure
        (
            prgh_gpu.data(),
            prghb_gpu.data(),
            p_gpu.data(),
            pb_gpu.data()
        );
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU pressure corrector failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    Info<< "Inlet velocity (flowRateInletVelocity)" << endl;
    scalar worstInlet = compare
    (
        "U boundary",
        ptr(boundaryValues(U, patches)),
        Ubin_gpu.data(),
        3*nb
    );

    Info<< nl << "Pressure corrector" << nl << endl;
    solvers[fluidi].pressureCorrector();

    Info<< nl;
    for (label i = 0; i < nCorr; i++)
    {
        Info<< "GPU p_rgh corrector " << i + 1 << ": initial residual "
            << pResults[i].initialResidual << ", final residual "
            << pResults[i].finalResidual << ", iterations "
            << pResults[i].nIterations << endl;
    }

    Info<< nl << "Pressure corrector (nCorrectors " << nCorr << ")" << endl;
    scalar worstPressure = 0;
    worstPressure = max
    (
        worstPressure,
        compare("U", ptr(U.primitiveField()), U_gpu.data(), 3*n)
    );
    worstPressure = max
    (
        worstPressure,
        compare
        (
            "U boundary",
            ptr(boundaryValues(U, patches)),
            Ub_gpu.data(),
            3*nb
        )
    );
    {
        const std::vector<scalar> ref(allFaces(phi, patches));
        worstPressure = max
        (
            worstPressure,
            compare("phi", ref.data(), phi_gpu.data(), nAll)
        );
    }
    worstPressure = max
    (
        worstPressure,
        compare("p_rgh", p_rgh.primitiveField().begin(), prgh_gpu.data(), n)
    );
    {
        const std::vector<scalar> ref(boundaryValues(p_rgh, patches));
        worstPressure = max
        (
            worstPressure,
            compare("p_rgh boundary", ref.data(), prghb_gpu.data(), nb)
        );
    }
    worstPressure = max
    (
        worstPressure,
        compare("p", pRef.primitiveField().begin(), p_gpu.data(), n)
    );
    {
        const std::vector<scalar> ref(boundaryValues(pRef, patches));
        worstPressure = max
        (
            worstPressure,
            compare("p boundary", ref.data(), pb_gpu.data(), nb)
        );
    }

    Info<< nl << (worstPressure <= pressureTolerance ? "PASSED" : "FAILED")
        << ": largest relative difference " << worstPressure
        << " (tolerance " << pressureTolerance << ")" << nl << endl;

    const bool passed =
        worst <= tolerance
     && worstMules <= mulesTolerance
     && worstInterface <= tolerance
     && worstMomentum <= tolerance
     && worstInlet <= tolerance
     && worstPressure <= pressureTolerance;

    return passed ? 0 : 1;
}


// ************************************************************************* //
