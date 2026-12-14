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
    gpuCastingFoam

Description
    Filling and solidification of a foamMultiRun casting case on an NVIDIA
    GPU: an incompressibleVoFEnergy region (two-phase VoF flow, two phase
    temperatures, tabulatedSolidificationMelting) coupled by
    coupledTemperature to a solid region (constSolidThermo).

    The region solvers are constructed as by foamMultiRun, so all fields,
    boundary conditions and the written output are the same; every time step
    runs on the GPU in the foamMultiRun sequence:

      Phase 1 (filling, t < fillingTime):
        Courant numbers and time step, alpha (MULES), mixture, momentum
        matrix, energy (nEnergyCorrectors x (fluid T/T.<phase2>
        nTemperatureCorrectors times, solid e)), mixture density, pressure
        corrector (nCorrectors)
      Phase 2 (solidification, t >= fillingTime): frozen flow (zero
        fluxes), energy with the latent heat

    Supported (anything else is a fatal error naming the entry): those of
    gpuSolidificationFoam and, for the flow, laminar (Stokes) flow,
    div(phi,alpha) Gauss interfaceCompression vanLeer, div(rhoPhi,U) Gauss
    linearUpwind grad(U), Gauss upwind energy convection, Gauss linear
    gradients, MULESCorr with nAlphaSubCycles 1, momentumPredictor no,
    nNonOrthogonalCorrectors 0, alpha: fixedValue, uniformFixedValue,
    zeroGradient, inletOutlet; U: flowRateInletVelocity (massFlowRate),
    fixedValue, noSlip, zeroGradient; p_rgh: fixedFluxPressure,
    prghTotalPressure, fixedValue, zeroGradient.

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "regionSolvers.H"
#include "setDeltaT.H"
#include "solid.H"

#include "fvModels.H"
#include "fvConstraints.H"
#include "fvcGrad.H"
#include "fvcSurfaceIntegrate.H"
#include "surfaceInterpolate.H"
#include "lduMatrix.H"
#include "Function1.H"
#include "Tuple2.H"
#include "OStringStream.H"
#include "IStringStream.H"
#include "solverPerformance.H"

#include "thermophysicalTransportModel.H"
#include "mappedFvPatchBaseBase.H"
#include "coupledTemperatureFvPatchScalarField.H"
#include "mixedFvPatchFields.H"
#include "fixedValueFvPatchFields.H"
#include "zeroGradientFvPatchFields.H"
#include "inletOutletFvPatchFields.H"
#include "uniformFixedValueFvPatchFields.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "flowRateInletVelocityFvPatchVectorField.H"
#include "noSlipFvPatchVectorField.H"
#include "emptyFvPatch.H"
#include "twoPhaseMixture.H"

#include "gpuSolidificationSystem.H"
#include "gpuVoFSystem.H"
#include "gpuSolverControls.H"

#include <memory>
#include <type_traits>
#include <vector>

using namespace Foam;

static_assert
(
    std::is_same<scalar, double>::value && std::is_same<label, int>::value,
    "gpuCastingFoam requires WM_PRECISION_OPTION=DP and WM_LABEL_SIZE=32"
);

typedef gpuLinearSolvers::EnergyBc EnergyBc;
typedef gpuLinearSolvers::VoFBc VoFBc;
typedef gpuLinearSolvers::VoFPressureBc VoFPressureBc;

#include "gpuCastingTools.H"

// * * * * * * * * * * * * * * * Local Functions * * * * * * * * * * * * * * //

namespace
{

//- Values of a surface field: internal faces followed by the region patches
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


//- Boundary values of a vol field on the region patches
template<class Type>
std::vector<Type> bValues(const VolField<Type>& vf, const labelList& patches)
{
    std::vector<Type> v;
    forAll(patches, i)
    {
        const fvPatchField<Type>& pf = vf.boundaryField()[patches[i]];
        v.insert(v.end(), pf.begin(), pf.end());
    }
    return v;
}


//- Set the internal and boundary values of a vol field
template<class Type>
void setValues
(
    VolField<Type>& vf,
    const labelList& patches,
    const std::vector<Type>& internal,
    const std::vector<Type>& boundary
)
{
    forAll(vf, i) vf.primitiveFieldRef()[i] = internal[i];
    label k = 0;
    forAll(patches, i)
    {
        Field<Type>& pf = vf.boundaryFieldRef()[patches[i]];
        forAll(pf, j) pf[j] = boundary[k++];
    }
}


//- Set a surface field from the values of all faces
void setFaces
(
    surfaceScalarField& sf,
    const labelList& patches,
    const std::vector<scalar>& v
)
{
    label k = 0;
    forAll(sf, i) sf.primitiveFieldRef()[i] = v[k++];
    forAll(patches, i)
    {
        fvsPatchScalarField& pf = sf.boundaryFieldRef()[patches[i]];
        forAll(pf, j) pf[j] = v[k++];
    }
}


double* dptr(std::vector<vector>& v)
{
    return reinterpret_cast<double*>(v.data());
}


const double* cptr(const std::vector<vector>& v)
{
    return reinterpret_cast<const double*>(v.data());
}


template<class Type>
const double* cptr(const UList<Type>& v)
{
    return reinterpret_cast<const double*>(v.begin());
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


//- Require the scheme entry of a fvSchemes section
void requireScheme
(
    const fvMesh& mesh,
    const word& section,
    const word& key,
    const string& required
)
{
    const dictionary& d = mesh.schemes().dict().subDict(section);

    string s;
    if (d.found(key))
    {
        s = schemeString(d.lookup(key));
    }
    else if (d.found("default"))
    {
        s = schemeString(d.lookup("default"));
    }

    if (s != required)
    {
        FatalErrorInFunction
            << section << " " << key << " " << s << " of region "
            << mesh.name() << " is not supported by gpuCastingFoam; required: "
            << required << exit(FatalError);
    }
}


//- Table of a Function1 table entry "name table (...)"
void readTable
(
    const dictionary& dict,
    const word& name,
    List<scalar>& x,
    List<scalar>& y
)
{
    ITstream& is = dict.lookup(name);
    const word type(is);
    if (type != "table")
    {
        FatalIOErrorInFunction(dict)
            << name << " must be an inline table" << exit(FatalIOError);
    }
    const List<Tuple2<scalar, scalar>> table(is);
    x.setSize(table.size());
    y.setSize(table.size());
    forAll(table, i)
    {
        x[i] = table[i].first();
        y[i] = table[i].second();
    }

    // Check the GPU table evaluation against OpenFOAM's Function1
    const autoPtr<Function1<scalar>> f
    (
        Function1<scalar>::New(name, unitAny, unitAny, dict)
    );
    DynamicList<scalar> samples;
    forAll(x, i)
    {
        samples.append(x[i]);
        samples.append(x[i]*(1 + 1e-12));
        samples.append(x[i]*(1 - 1e-12));
        if (i) samples.append(0.5*(x[i] + x[i - 1]));
    }
    samples.append(x.first() - 1);
    samples.append(x.last() + 1);
    forAll(samples, i)
    {
        if (tableValue(x, y, samples[i]) != f->value(samples[i]))
        {
            FatalIOErrorInFunction(dict)
                << "The GPU evaluation of " << name << " differs from"
                << " Function1 at " << samples[i] << exit(FatalIOError);
        }
    }
}


//- Scalar entry that must not be dimensioned
scalar readPlainScalar
(
    const dictionary& dict,
    const word& name,
    const scalar defaultValue
)
{
    if (!dict.found(name)) return defaultValue;
    ITstream& is = dict.lookup(name);
    if (is.size() != 1 || !is[0].isNumber())
    {
        FatalIOErrorInFunction(dict)
            << name << " must be a plain number for gpuCastingFoam"
            << exit(FatalIOError);
    }
    return is[0].number();
}


//- Boundary condition types and mixed coefficients of alpha1
struct AlphaBc
{
    std::vector<VoFBc> types;
    std::vector<scalar> valueFraction, refValue, refGrad;

    //- Patches with time-dependent fixed values
    labelList timeDependent;

    AlphaBc(const volScalarField& vf, const labelList& patches)
    {
        forAll(patches, i)
        {
            const fvPatchScalarField& pf = vf.boundaryField()[patches[i]];

            VoFBc t = VoFBc::fixedValue;
            scalarField pvf(pf.size(), 0), pref(pf.size(), 0);
            scalarField pgrad(pf.size(), 0);

            if (isType<inletOutletFvPatchScalarField>(pf))
            {
                const mixedFvPatchScalarField& mpf =
                    refCast<const mixedFvPatchScalarField>(pf);
                if (patchDict(pf).lookupOrDefault<word>("phi", "phi") != "phi")
                {
                    FatalErrorInFunction
                        << "inletOutlet of " << vf.name() << " on patch "
                        << pf.patch().name() << " must use phi"
                        << exit(FatalError);
                }
                t = VoFBc::mixed;
                pvf = mpf.valueFraction();
                pref = mpf.refValue();
                pgrad = mpf.refGrad();
            }
            else if (isType<zeroGradientFvPatchScalarField>(pf))
            {
                t = VoFBc::zeroGradient;
            }
            else if (isType<uniformFixedValueFvPatchScalarField>(pf))
            {
                timeDependent.append(patches[i]);
            }
            else if (!isType<fixedValueFvPatchScalarField>(pf))
            {
                FatalErrorInFunction
                    << vf.name() << " boundary condition " << pf.type()
                    << " of patch " << pf.patch().name()
                    << " is not supported by gpuCastingFoam"
                    << exit(FatalError);
            }

            types.insert(types.end(), pf.size(), t);
            valueFraction.insert(valueFraction.end(), pvf.begin(), pvf.end());
            refValue.insert(refValue.end(), pref.begin(), pref.end());
            refGrad.insert(refGrad.end(), pgrad.begin(), pgrad.end());
        }
    }
};


//- flowRateInletVelocity patch with a mass flow rate
struct FlowRateInlet
{
    label start;
    label size;
    autoPtr<Function1<scalar>> flowRate;
};


//- Boundary condition types of p_rgh and p0 of the prghTotalPressure faces
void pressureBc
(
    const volScalarField& p,
    const labelList& patches,
    std::vector<VoFPressureBc>& types,
    std::vector<scalar>& p0
)
{
    forAll(patches, i)
    {
        const fvPatchScalarField& pf = p.boundaryField()[patches[i]];

        VoFPressureBc t = VoFPressureBc::zeroGradient;
        scalarField pp0(pf.size(), 0);

        if (isA<fixedFluxPressureFvPatchScalarField>(pf))
        {
            t = VoFPressureBc::fixedFluxPressure;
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
            t = VoFPressureBc::prghTotalPressure;
            pp0 = scalarField("p0", dict, pf.size());
        }
        else if (isType<fixedValueFvPatchScalarField>(pf))
        {
            t = VoFPressureBc::fixedValue;
        }
        else if (!isType<zeroGradientFvPatchScalarField>(pf))
        {
            FatalErrorInFunction
                << p.name() << " boundary condition " << pf.type()
                << " of patch " << pf.patch().name()
                << " is not supported by gpuCastingFoam" << exit(FatalError);
        }

        types.insert(types.end(), pf.size(), t);
        p0.insert(p0.end(), pp0.begin(), pp0.end());
    }
}

} // End anonymous namespace


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"

    if (Pstream::parRun())
    {
        FatalErrorInFunction
            << "gpuCastingFoam does not support parallel runs"
            << exit(FatalError);
    }

    // Create the region meshes and solvers as foamMultiRun
    regionSolvers solvers(runTime);

    setDeltaT(runTime, solvers);

    label fluidi = -1, solidi = -1;
    for (label i = 0; i < solvers.size(); i++)
    {
        if (solvers[i].type() == "incompressibleVoFEnergy")
        {
            fluidi = i;
        }
        else if (isA<solvers::solid>(solvers[i]))
        {
            solidi = i;
        }
    }

    if (solvers.size() != 2 || fluidi < 0 || solidi < 0)
    {
        FatalErrorInFunction
            << "gpuCastingFoam requires exactly one incompressibleVoFEnergy"
            << " and one solid region" << exit(FatalError);
    }

    const solver& fluidSolver = solvers[fluidi];
    const solvers::solid& solidSolver =
        refCast<const solvers::solid>(solvers[solidi]);

    const fvMesh& fm = fluidSolver.mesh;
    const fvMesh& sm = solidSolver.mesh;

    checkSchemes(fm);
    checkSchemes(sm);
    checkDefaultScheme
    (
        fm,
        "gradSchemes",
        fm.schemes().dict().subDict("gradSchemes"),
        "Gauss linear"
    );


    // * * * * * * * * * * * * * * * Controls  * * * * * * * * * * * * * * * //

    label nEcorr = 1;
    {
        const IOdictionary fvSolution
        (
            IOobject
            (
                "fvSolution",
                runTime.system(),
                runTime,
                IOobject::MUST_READ,
                IOobject::NO_WRITE,
                false
            )
        );
        const dictionary& pimpleDict = fvSolution.subDict("PIMPLE");

        nEcorr = pimpleDict.lookupOrDefault<label>("nEnergyCorrectors", 1);

        if (pimpleDict.lookupOrDefault<label>("nOuterCorrectors", 1) != 1)
        {
            FatalErrorInFunction
                << "gpuCastingFoam requires nOuterCorrectors 1"
                << exit(FatalError);
        }
    }

    if
    (
        sm.solution().dict().subDict("PIMPLE")
       .lookupOrDefault<label>("nNonOrthogonalCorrectors", 0) != 0
    )
    {
        FatalErrorInFunction
            << "gpuCastingFoam requires nNonOrthogonalCorrectors 0"
            << " in region " << sm.name() << exit(FatalError);
    }

    const dictionary& fluidPimple = fm.solution().dict().subDict("PIMPLE");

    const label nTCorr =
        fluidPimple.lookupOrDefault<label>("nTemperatureCorrectors", 3);
    const label nCorr = fluidPimple.lookup<label>("nCorrectors");

    if
    (
        fluidPimple.lookupOrDefault<Switch>("momentumPredictor", true)
     || fluidPimple.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0) != 0
     || fluidPimple.lookupOrDefault<Switch>("correctPhi", false)
    )
    {
        FatalErrorInFunction
            << "gpuCastingFoam requires momentumPredictor no,"
            << " nNonOrthogonalCorrectors 0 and no correctPhi in region "
            << fm.name() << exit(FatalError);
    }

    if (fm.solution().relaxField("p_rgh"))
    {
        FatalErrorInFunction
            << "Field relaxation of p_rgh is not supported by gpuCastingFoam"
            << exit(FatalError);
    }

    // Laminar Stokes momentum transport
    {
        const IOdictionary mt
        (
            IOobject
            (
                "momentumTransport",
                runTime.constant(),
                fm,
                IOobject::MUST_READ,
                IOobject::NO_WRITE,
                false
            )
        );
        if
        (
            mt.lookup<word>("simulationType") != "laminar"
         || (
                mt.found("laminar")
             && mt.subDict("laminar").lookupOrDefault<word>("model", "Stokes")
             != "Stokes"
            )
        )
        {
            FatalErrorInFunction
                << "gpuCastingFoam requires laminar Stokes momentum transport"
                << " in region " << fm.name() << exit(FatalError);
        }
    }

    const scalar maxCo =
        runTime.controlDict().lookupOrDefault<scalar>("maxCo", vGreat);
    const scalar maxAlphaCo =
        runTime.controlDict().lookup<scalar>("maxAlphaCo");
    const scalar maxDi =
        runTime.controlDict().lookupOrDefault<scalar>("maxDi", 1.0);
    const scalar maxDeltaT =
        runTime.controlDict().found("maxDeltaT")
      ? runTime.controlDict().lookup<scalar>("maxDeltaT", runTime.userUnits())
      : vGreat;
    const bool adjustTimeStep =
        runTime.controlDict().lookupOrDefault("adjustTimeStep", false);


    // * * * * * * * * * * * * * Fluid region data * * * * * * * * * * * * * //

    const IOdictionary phaseProperties
    (
        IOobject
        (
            "phaseProperties",
            runTime.constant(),
            fm,
            IOobject::MUST_READ,
            IOobject::NO_WRITE,
            false
        )
    );
    const wordList phases(phaseProperties.lookup("phases"));
    const word phase1(phases[0]), phase2(phases[1]);
    const scalar sigma = phaseProperties.lookup<scalar>("sigma");

    auto readProps = [&](const word& phase)
    {
        return IOdictionary
        (
            IOobject
            (
                IOobject::groupName("physicalProperties", phase),
                runTime.constant(),
                fm,
                IOobject::MUST_READ,
                IOobject::NO_WRITE,
                false
            )
        );
    };
    const IOdictionary props1(readProps(phase1));
    const IOdictionary props2(readProps(phase2));

    const IOdictionary* props[2] = {&props1, &props2};
    scalar rhoP[2], nuP[2], CpP[2], kappaP[2], betaP[2], TRefP[2];
    List<scalar> rhoTX[2], rhoTY[2];
    for (label k = 0; k < 2; k++)
    {
        const dictionary& d = *props[k];
        if (d.lookup<word>("viscosityModel") != "constant")
        {
            FatalIOErrorInFunction(d)
                << "gpuCastingFoam requires viscosityModel constant"
                << exit(FatalIOError);
        }
        rhoP[k] = readPlainScalar(d, "rho", 0);
        nuP[k] = readPlainScalar(d, "nu", 0);
        CpP[k] = readPlainScalar(d, "Cp", 0);
        kappaP[k] = readPlainScalar(d, "kappa", 0);
        betaP[k] = readPlainScalar(d, "beta", 0);
        TRefP[k] = readPlainScalar(d, "TRef", 300);
        if (d.found("rhoTable"))
        {
            readTable(d, "rhoTable", rhoTX[k], rhoTY[k]);
        }
    }

    const dimensionedScalar kappa1
    (
        "kappa", dimPower/dimLength/dimTemperature, props1
    );
    const dimensionedScalar kappa2
    (
        "kappa", dimPower/dimLength/dimTemperature, props2
    );
    const dimensionedScalar hInterface
    (
        "hInterface",
        dimPower/dimArea/dimTemperature,
        lookupFirst(props1, props2, "hInterface", 50)
    );
    const scalar alphaSmall = lookupFirst(props1, props2, "alphaSmallT", 1e-6);

    const volScalarField& alpha1 =
        fm.lookupObject<volScalarField>(IOobject::groupName("alpha", phase1));
    volScalarField& alpha2 =
        fm.lookupObjectRef<volScalarField>(IOobject::groupName("alpha", phase2));

    volScalarField& T1 = fm.lookupObjectRef<volScalarField>("T");
    volScalarField& T2 =
        fm.lookupObjectRef<volScalarField>(IOobject::groupName("T", phase2));

    const volScalarField& C1 =
        fm.lookupObject<volScalarField>
        (
            IOobject::groupName("alphaRhoCp", phase1)
        );
    const volScalarField& C2 =
        fm.lookupObject<volScalarField>
        (
            IOobject::groupName("alphaRhoCp", phase2)
        );

    volVectorField& U = fm.lookupObjectRef<volVectorField>("U");
    volScalarField& p_rgh = fm.lookupObjectRef<volScalarField>("p_rgh");
    volScalarField& p = fm.lookupObjectRef<volScalarField>("p");
    surfaceScalarField& phi = fm.lookupObjectRef<surfaceScalarField>("phi");
    surfaceScalarField& alphaPhi1 =
        fm.lookupObjectRef<surfaceScalarField>
        (
            IOobject::groupName("alphaPhi", phase1)
        );
    const volScalarField& rho = fm.lookupObject<volScalarField>("rho");

    // Schemes of the filling phase
    scalar cAlpha = 0;
    {
        ITstream is(fm.schemes().div("div(phi,alpha)"));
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
                << "gpuCastingFoam requires div(phi,alpha) Gauss"
                << " interfaceCompression vanLeer <cAlpha>"
                << exit(FatalError);
        }
    }
    requireScheme(fm, "divSchemes", "div(rhoPhi,U)", "Gauss linearUpwind grad(U)");
    requireScheme
    (
        fm,
        "divSchemes",
        "div(alphaRhoCpPhi." + phase1 + ",T)",
        "Gauss upwind"
    );
    requireScheme
    (
        fm,
        "divSchemes",
        "div(alphaRhoCpPhi." + phase2 + ",T." + phase2 + ")",
        "Gauss upwind"
    );

    // Alpha controls
    const dictionary& alphaControls =
        fm.solution().solverDict(alpha1.name());
    const label nAlphaCorr = alphaControls.lookup<label>("nAlphaCorr");
    const label nLimiterIter = alphaControls.lookup<label>("nLimiterIter");

    if
    (
        alphaControls.lookup<label>("nAlphaSubCycles") != 1
     || !alphaControls.lookupOrDefault<Switch>("MULESCorr", false)
     || alphaControls.lookupOrDefault<Switch>("alphaApplyPrevCorr", false)
     || alphaControls.lookupOrDefault<scalar>("extremaCoeff", 0) != 0
     || alphaControls.lookupOrDefault<scalar>("boundaryExtremaCoeff", 0) != 0
     || alphaControls.lookupOrDefault<scalar>("smoothLimiter", 0) != 0
    )
    {
        FatalErrorInFunction
            << "gpuCastingFoam requires MULESCorr yes and nAlphaSubCycles 1"
            << " without alphaApplyPrevCorr, extremaCoeff and smoothLimiter"
            << exit(FatalError);
    }

    // Latent heat model
    const Foam::fvModels& fluidModels = fluidSolver.fvModels();

    if
    (
        fluidModels.size() != 1
     || fluidModels[0].type() != "tabulatedSolidificationMelting"
    )
    {
        FatalErrorInFunction
            << "gpuCastingFoam requires exactly one fvModel of type"
            << " tabulatedSolidificationMelting in region " << fm.name()
            << exit(FatalError);
    }

    const dictionary& modelDict = fluidModels[0].coeffs();

    if
    (
        modelDict.lookup<word>("phase") != phase1
     || modelDict.lookupOrDefault<word>("T", "T") != "T"
     || modelDict.lookupOrDefault<word>("select", "all") != "all"
     || !modelDict.found("fillingTime")
     || !modelDict.lookupOrDefault<Switch>("freezeFlowAfterFilling", true)
     || modelDict.lookupOrDefault<Switch>("liquidOneBeforeFilling", false)
     || modelDict.found("alphaSolidTableCoeffs")
    )
    {
        FatalErrorInFunction
            << "tabulatedSolidificationMelting " << fluidModels[0].name()
            << ": gpuCastingFoam requires phase " << phase1
            << ", T T, select all, fillingTime, freezeFlowAfterFilling true,"
            << " liquidOneBeforeFilling false and no alphaSolidTableCoeffs"
            << exit(FatalError);
    }

    const scalar fillingTime = modelDict.lookup<scalar>("fillingTime");

    List<scalar> tableX, tableY;
    readTable(modelDict, "alphaSolidTable", tableX, tableY);

    const scalar L = modelDict.lookup<scalar>("L");
    const scalar rhoRef = modelDict.lookup<scalar>("rhoRef");
    const scalar dTslope = modelDict.lookupOrDefault<scalar>("dTslope", 0.5);

    scalarField w(fm.nCells());
    forAll(w, celli)
    {
        w[celli] = max(scalar(0), min(scalar(1), alpha1[celli]));
    }

    // Coefficients of the start time (recomputed on the GPU each step)
    const volScalarField aEff1("aEff." + phase1, max(alpha1, alphaSmall));
    const volScalarField aEff2("aEff." + phase2, max(alpha2, alphaSmall));

    const surfaceScalarField kappaEff1
    (
        IOobject::groupName("kappaEff", phase1),
        kappa1*faceMin(aEff1, "aFaceMin." + phase1)
    );
    const surfaceScalarField kappaEff2
    (
        IOobject::groupName("kappaEff", phase2),
        kappa2*faceMin(aEff2, "aFaceMin." + phase2)
    );

    const volScalarField Kint
    (
        "Kinterface",
        hInterface*mag(fvc::grad(alpha1))
    );

    const RegionData fr(fm);

    auto laplacian = [&]
    (
        const fvMesh& mesh,
        const surfaceScalarField& gammaMagSf,
        scalarField& upper,
        scalarField& diag
    )
    {
        upper =
            mesh.nonOrthDeltaCoeffs().primitiveField()
           *gammaMagSf.primitiveField();

        lduMatrix m(mesh);
        m.upper() = upper;
        m.negSumDiag();
        diag = m.diag();
    };

    const surfaceScalarField gammaMagSf1(kappaEff1*fm.magSf());
    const surfaceScalarField gammaMagSf2(kappaEff2*fm.magSf());

    scalarField lapUpper1, lapDiag1, lapUpper2, lapDiag2;
    laplacian(fm, gammaMagSf1, lapUpper1, lapDiag1);
    laplacian(fm, gammaMagSf2, lapUpper2, lapDiag2);

    const std::vector<scalar> gammaB1(fr.boundaryValues(gammaMagSf1));
    const std::vector<scalar> gammaB2(fr.boundaryValues(gammaMagSf2));

    scalarField KintV(fm.nCells());
    forAll(KintV, celli) KintV[celli] = fm.V()[celli]*Kint[celli];

    List<unsigned char> fixMask(fm.nCells(), static_cast<unsigned char>(0));
    forAll(fixMask, celli)
    {
        if (alpha1[celli] < alphaSmall) fixMask[celli] |= 1;
        if (alpha2[celli] < alphaSmall) fixMask[celli] |= 2;
    }

    scalarList fluidBounds;
    boundConstraints(fm, wordList({T1.name(), T2.name()}), fluidBounds);
    {
        scalarList solidBounds;
        boundConstraints(sm, wordList(), solidBounds);
    }

    if (solidSolver.fvModels().size())
    {
        FatalErrorInFunction
            << "fvModels in region " << sm.name()
            << " are not supported by gpuCastingFoam" << exit(FatalError);
    }


    // * * * * * * * * * * * * * Solid region data * * * * * * * * * * * * * //

    const solidThermo& thermo = solidSolver.thermo;

    if (thermo.type() != "constSolidThermo" || !thermo.isotropic())
    {
        FatalErrorInFunction
            << "gpuCastingFoam requires an isotropic constSolidThermo"
            << " in region " << sm.name() << "; found " << thermo.type()
            << exit(FatalError);
    }

    volScalarField& Ts = const_cast<volScalarField&>(thermo.T());
    volScalarField& es = const_cast<volScalarField&>(thermo.he());

    const RegionData sr(sm);

    const volScalarField& Cv = thermo.Cv();
    const surfaceScalarField gammaMagSfE
    (
        fvc::interpolate(thermo.kappa()/Cv)*sm.magSf()
    );
    scalarField lapCorrUpper, lapCorrDiag;
    laplacian(sm, gammaMagSfE, lapCorrUpper, lapCorrDiag);
    const std::vector<scalar> gammaBE(sr.boundaryValues(gammaMagSfE));

    const surfaceScalarField kappaSf(fvc::interpolate(thermo.kappa()));
    std::vector<scalar> kappaF
    (
        kappaSf.primitiveField().begin(),
        kappaSf.primitiveField().end()
    );
    std::vector<scalar> magSfS
    (
        sm.magSf().primitiveField().begin(),
        sm.magSf().primitiveField().end()
    );
    {
        const std::vector<scalar> kb(sr.boundaryValues(thermo.kappa()));
        kappaF.insert(kappaF.end(), kb.begin(), kb.end());
        const std::vector<scalar> mb(sr.boundaryValues(sm.magSf()));
        magSfS.insert(magSfS.end(), mb.begin(), mb.end());
    }

    const std::vector<scalar> CvB(sr.boundaryValues(Cv));

    const scalarField DiByDeltaT
    (
        fvc::surfaceSum
        (
            sm.magSf()
           *fvc::interpolate(thermo.kappa())
           *sm.surfaceInterpolation::deltaCoeffs()
        )()()
       /(sm.V()*thermo.rho()()*thermo.Cp()())
    );
    const scalar DiByDeltaTMax = gMax(DiByDeltaT);
    const scalar DiByDeltaTMean = gAverage(DiByDeltaT);


    // * * * * * * * * * * * * Energy boundary conditions * * * * * * * * * * //

    const thermophysicalTransportModel& fluidTtm =
        fm.lookupType<thermophysicalTransportModel>();
    const thermophysicalTransportModel& solidTtm =
        sm.lookupType<thermophysicalTransportModel>();

    std::vector<EnergyBc> bc1(fr.nb), bc2(fr.nb), bcS(sr.nb);
    std::vector<scalar> fVf(fr.nb, 0), fKdN(fr.nb, 1);
    std::vector<scalar> sVf(sr.nb, 0), sKdN(sr.nb, 1), sKd(sr.nb, 1);
    std::vector<label> fNbr(fr.nb, -1), sNbr(sr.nb, -1), sNbrFace(sr.nb, -1);
    std::vector<scalar> refValue1(fr.nb, 0), refValueS(sr.nb, 0);
    std::vector<scalar> inletValue[2] =
    {
        std::vector<scalar>(fr.nb, 0),
        std::vector<scalar>(fr.nb, 0)
    };

    List<Pair<label>> timeDependent;

    for (label k = 0; k < 2; k++)
    {
        const volScalarField& T = k == 0 ? T1 : T2;
        std::vector<EnergyBc>& types = k == 0 ? bc1 : bc2;

        forAll(fr.patches, i)
        {
            const label patchi = fr.patches[i];
            const fvPatchScalarField& pf = T.boundaryField()[patchi];
            const label start = fr.patchStart[patchi];

            EnergyBc t = EnergyBc::fixedValue;

            if (isType<fixedValueFvPatchScalarField>(pf))
            {
                t = EnergyBc::fixedValue;
            }
            else if (isType<uniformFixedValueFvPatchScalarField>(pf))
            {
                t = EnergyBc::fixedValue;
                timeDependent.append(Pair<label>(k, patchi));
            }
            else if (isType<zeroGradientFvPatchScalarField>(pf))
            {
                t = EnergyBc::zeroGradient;
            }
            else if (isType<inletOutletFvPatchScalarField>(pf))
            {
                if (patchDict(pf).lookupOrDefault<word>("phi", "phi") != "phi")
                {
                    FatalErrorInFunction
                        << "inletOutlet of " << T.name() << " on patch "
                        << pf.patch().name() << " must use phi"
                        << exit(FatalError);
                }
                t = EnergyBc::inletOutlet;
                const scalarField& rv =
                    refCast<const mixedFvPatchScalarField>(pf).refValue();
                forAll(rv, j) inletValue[k][start + j] = rv[j];
            }
            else if (k == 0 && isType<coupledTemperatureFvPatchScalarField>(pf))
            {
                t = EnergyBc::coupled;
                checkCoupledOptions(pf);
                coupling(pf, fluidTtm, sm, solidTtm, start, fVf, fKdN, fNbr);

                const scalarField& rv =
                    refCast<const mixedFvPatchScalarField>(pf).refValue();
                forAll(rv, j) refValue1[start + j] = rv[j];
            }
            else
            {
                FatalErrorInFunction
                    << "Boundary condition " << pf.type() << " of "
                    << T.name() << " on patch " << pf.patch().name()
                    << " is not supported by gpuCastingFoam"
                    << exit(FatalError);
            }

            forAll(pf, j) types[start + j] = t;
        }
    }

    forAll(sr.patches, i)
    {
        const label patchi = sr.patches[i];
        const fvPatchScalarField& pf = Ts.boundaryField()[patchi];
        const label start = sr.patchStart[patchi];

        EnergyBc t = EnergyBc::fixedValue;

        if (isType<fixedValueFvPatchScalarField>(pf))
        {
            t = EnergyBc::fixedValue;
        }
        else if (isType<coupledTemperatureFvPatchScalarField>(pf))
        {
            t = EnergyBc::coupled;
            checkCoupledOptions(pf);
            coupling
            (
                pf, solidTtm, fm, fluidTtm, start, sVf, sKdN, sNbr,
                &fr.patchStart, &sNbrFace, &sKd
            );

            const scalarField& rv =
                refCast<const mixedFvPatchScalarField>(pf).refValue();
            forAll(rv, j) refValueS[start + j] = rv[j];

            const scalarField& Cvp = Cv.boundaryField()[patchi];
            forAll(pf, j)
            {
                if (Cvp[j] != Cv[pf.patch().faceCells()[j]])
                {
                    FatalErrorInFunction
                        << "Non-uniform Cv on patch " << pf.patch().name()
                        << " is not supported" << exit(FatalError);
                }
            }
        }
        else
        {
            FatalErrorInFunction
                << "Boundary condition " << pf.type() << " of "
                << Ts.name() << " on patch " << pf.patch().name()
                << " in region " << sm.name()
                << " is not supported by gpuCastingFoam" << exit(FatalError);
        }

        forAll(pf, j) bcS[start + j] = t;
    }


    // * * * * * * * * * * * * * * Energy system * * * * * * * * * * * * * * //

    gpuLinearSolvers::FluidEnergySetup fs;
    fs.mesh = fr.energyMesh();
    fs.C[0] = C1.primitiveField().begin();
    fs.C[1] = C2.primitiveField().begin();
    fs.lapUpper[0] = lapUpper1.begin();
    fs.lapUpper[1] = lapUpper2.begin();
    fs.lapDiag[0] = lapDiag1.begin();
    fs.lapDiag[1] = lapDiag2.begin();
    fs.lapGammaB[0] = gammaB1.data();
    fs.lapGammaB[1] = gammaB2.data();
    fs.bc[0] = bc1.data();
    fs.bc[1] = bc2.data();
    fs.coupling.valueFraction = fVf.data();
    fs.coupling.kappaDeltaNbr = fKdN.data();
    fs.coupling.nbrCell = fNbr.data();
    fs.KintV = KintV.begin();
    fs.Kint = Kint.primitiveField().begin();
    fs.fixMask = fixMask.begin();
    fs.relax[0] = relaxationFactor(fm, T1.name());
    fs.relax[1] = relaxationFactor(fm, T2.name());
    fs.lowerBound[0] = fluidBounds[0];
    fs.lowerBound[1] = fluidBounds[1];
    fs.w = w.begin();
    fs.rhoRef = rhoRef;
    fs.L = L;
    fs.dTslope = dTslope;
    fs.nTable = tableX.size();
    fs.tableX = tableX.begin();
    fs.tableY = tableY.begin();

    gpuLinearSolvers::SolidEnergySetup ss;
    ss.mesh = sr.energyMesh();
    const volScalarField rhoS(thermo.rho());
    ss.rho = rhoS.primitiveField().begin();
    ss.Cv = Cv.primitiveField().begin();
    ss.CvB = CvB.data();
    ss.lapCorrUpper = lapCorrUpper.begin();
    ss.lapCorrDiag = lapCorrDiag.begin();
    ss.lapCorrGammaB = gammaBE.data();
    ss.kappaF = kappaF.data();
    ss.magSf = magSfS.data();
    ss.nonOrthDeltaCoeffs = sm.nonOrthDeltaCoeffs().primitiveField().begin();
    ss.bc = bcS.data();
    ss.coupling.valueFraction = sVf.data();
    ss.coupling.kappaDeltaNbr = sKdN.data();
    ss.coupling.nbrCell = sNbr.data();
    ss.relax = relaxationFactor(sm, es.name());

    const std::vector<scalar> fMagSf(allFaces(fm.magSf(), fr.patches));

    gpuLinearSolvers::FillingEnergySetup fill;
    fill.magSf = fMagSf.data();
    fill.nonOrthDeltaCoeffs = fm.nonOrthDeltaCoeffs().primitiveField().begin();
    for (label k = 0; k < 2; k++)
    {
        fill.rho[k] = rhoP[k];
        fill.Cp[k] = CpP[k];
        fill.kappa[k] = kappaP[k];
        fill.inletValue[k] = inletValue[k].data();
    }
    fill.alphaSmall = alphaSmall;
    fill.hInterface = hInterface.value();
    fill.solidKappaDelta = sKd.data();
    fill.solidNbrFace = sNbrFace.data();


    // * * * * * * * * * * * * * * Linear solvers  * * * * * * * * * * * * * //

    word T1Solver, T2Solver, eSolver;
    const word alphaSolver("GPUPBiCGStab"), pSolver("GPUPCG");
    const dictionary& T1Dict = fm.solution().solverDict(T1.select(true));
    const dictionary& T2Dict = fm.solution().solverDict(T2.select(true));
    const dictionary& eDict = sm.solution().solverDict(es.select(true));
    const dictionary& alphaDict =
        fm.solution().solverDict(alpha1.select(true));
    const dictionary& pDict = fm.solution().solverDict(p_rgh.name());
    const dictionary& pFinalDict =
        fm.solution().solverDict(p_rgh.select(true));

    const gpuLinearSolvers::Method T1Method = solverMethod
    (
        T1Dict, T1.name(), gpuLinearSolvers::Method::PBiCGStab, T1Solver
    );
    const gpuLinearSolvers::Method T2Method = solverMethod
    (
        T2Dict, T2.name(), gpuLinearSolvers::Method::PBiCGStab, T2Solver
    );
    const gpuLinearSolvers::Method eMethod =
        solverMethod(eDict, es.name(), gpuLinearSolvers::Method::PCG, eSolver);

    const gpuLinearSolvers::Controls T1Controls
    (
        gpuSolverControls(T1Dict, T1.name(), T1Method)
    );
    const gpuLinearSolvers::Controls T2Controls
    (
        gpuSolverControls(T2Dict, T2.name(), T2Method)
    );
    const gpuLinearSolvers::Controls eControls
    (
        gpuSolverControls(eDict, es.name(), eMethod)
    );
    const gpuLinearSolvers::Controls alphaSolverControls
    (
        gpuSolverControls
        (
            alphaDict,
            alpha1.name(),
            gpuLinearSolvers::Method::PBiCGStab
        )
    );
    const gpuLinearSolvers::Controls pControls
    (
        gpuSolverControls(pDict, p_rgh.name(), gpuLinearSolvers::Method::PCG)
    );
    const gpuLinearSolvers::Controls pFinalControls
    (
        gpuSolverControls
        (
            pFinalDict,
            p_rgh.select(true),
            gpuLinearSolvers::Method::PCG
        )
    );

    const scalar URelax = relaxationFactor(fm, U.name());


    // * * * * * * * * * * * * * * * Flow data  * * * * * * * * * * * * * * * //

    const labelList& patches = fr.patches;
    const label n = fm.nCells();
    const label nb = fr.nb;
    const label nAll = fm.nInternalFaces() + nb;

    const std::vector<vector> Sf(allFaces(fm.Sf(), patches));
    const std::vector<vector> Cf(allFaces(fm.Cf(), patches));
    const std::vector<scalar> nonOrthDC
    (
        allFaces(fm.nonOrthDeltaCoeffs(), patches)
    );
    const volTensorField reconstructInv
    (
        inv(fvc::surfaceSum((fm.Sf()/fm.magSf())*fm.Sf()))
    );

    gpuLinearSolvers::VoFMesh gm;
    gm.nCells = n;
    gm.nInternalFaces = fm.nInternalFaces();
    gm.nBoundaryFaces = nb;
    gm.owner = fm.owner().begin();
    gm.neighbour = fm.neighbour().begin();
    gm.boundaryCells = fr.boundaryCells.begin();
    gm.V = fm.V().begin();
    gm.C = cptr(fm.C().primitiveField());
    gm.Cf = cptr(Cf);
    gm.Sf = cptr(Sf);
    gm.magSf = fMagSf.data();
    gm.weights = fm.weights().primitiveField().begin();
    gm.nonOrthDeltaCoeffs = nonOrthDC.data();
    gm.boundaryDeltaCoeffs = fr.boundaryDeltaCoeffs.begin();
    gm.reconstructInv = cptr(reconstructInv.primitiveField());

    const scalar deltaN =
        (1e-8/Foam::pow(average(fm.V()), 1.0/3.0)).value();

    const AlphaBc alphaBc(alpha1, patches);

    // U boundary conditions
    std::vector<VoFBc> UTypes;
    PtrList<FlowRateInlet> flowRateInlets;
    {
        label start = 0;
        forAll(patches, i)
        {
            const fvPatchVectorField& pf = U.boundaryField()[patches[i]];
            VoFBc t = VoFBc::fixedValue;

            if (isType<flowRateInletVelocityFvPatchVectorField>(pf))
            {
                const dictionary dict(patchDict(pf));
                if
                (
                    !dict.found("massFlowRate")
                 || dict.found("profile")
                 || dict.found("alpha")
                 || dict.lookupOrDefault<word>("rho", "rho") != "rho"
                 || !fm.foundObject<volScalarField>("rho")
                )
                {
                    FatalErrorInFunction
                        << "flowRateInletVelocity of patch "
                        << pf.patch().name() << " must specify a"
                        << " massFlowRate with the rho field, without"
                        << " profile or alpha" << exit(FatalError);
                }

                FlowRateInlet* fri = new FlowRateInlet;
                fri->start = start;
                fri->size = pf.size();
                fri->flowRate = Function1<scalar>::New
                (
                    "massFlowRate",
                    dimTime,
                    dimMass/dimTime,
                    dict
                );
                flowRateInlets.append(fri);
            }
            else if (isType<zeroGradientFvPatchVectorField>(pf))
            {
                t = VoFBc::zeroGradient;
            }
            else if
            (
                !isType<fixedValueFvPatchVectorField>(pf)
             && !isType<noSlipFvPatchVectorField>(pf)
            )
            {
                FatalErrorInFunction
                    << "U boundary condition " << pf.type() << " of patch "
                    << pf.patch().name() << " is not supported by"
                    << " gpuCastingFoam" << exit(FatalError);
            }

            UTypes.insert(UTypes.end(), pf.size(), t);
            start += pf.size();
        }
    }

    std::vector<VoFPressureBc> pTypes;
    std::vector<scalar> p0;
    pressureBc(p_rgh, patches, pTypes, p0);

    solvers.setGlobalPrefix();

    Info<< "Casting on the GPU: " << fm.name() << " " << fm.nCells()
        << " cells, " << sm.name() << " " << sm.nCells() << " cells" << nl
        << "    fillingTime " << fillingTime
        << ", nCorrectors " << nCorr
        << ", nEnergyCorrectors " << nEcorr
        << ", nTemperatureCorrectors " << nTCorr << nl
        << "    relaxation U " << URelax << ", " << T1.name() << " "
        << fs.relax[0] << ", " << T2.name() << " " << fs.relax[1] << ", "
        << es.name() << " " << ss.relax << nl
        << "    solvers " << alpha1.name() << " " << alphaSolver << ", "
        << p_rgh.name() << " " << pSolver << ", " << T1Solver << " "
        << T2Solver << " " << eSolver << nl << endl;


    // * * * * * * * * * * * * * * * GPU systems  * * * * * * * * * * * * * * //

    std::unique_ptr<gpuLinearSolvers::SolidificationSystem> energyPtr;
    std::unique_ptr<gpuLinearSolvers::VoFSystem> vofPtr;

    try
    {
        Info<< "Using GPU " << gpuLinearSolvers::deviceDescription().c_str()
            << nl << endl;

        energyPtr.reset(new gpuLinearSolvers::SolidificationSystem(fs, ss));
        gpuLinearSolvers::SolidificationSystem& energy = *energyPtr;

        const std::vector<scalar> T1b0(fr.boundaryValues(T1));
        const std::vector<scalar> T2b0(fr.boundaryValues(T2));
        const std::vector<scalar> Tsb0(sr.boundaryValues(Ts));
        const std::vector<scalar> esb0(sr.boundaryValues(es));

        energy.setFields
        (
            T1.primitiveField().begin(), T1b0.data(),
            T2.primitiveField().begin(), T2b0.data(),
            Ts.primitiveField().begin(), Tsb0.data(),
            es.primitiveField().begin(), esb0.data(),
            refValue1.data(), refValueS.data()
        );
        energy.enableFilling(fill);

        vofPtr.reset(new gpuLinearSolvers::VoFSystem(gm));
        gpuLinearSolvers::VoFSystem& vof = *vofPtr;

        vof.setAlpha
        (
            alpha1.primitiveField().begin(),
            bValues(alpha1, patches).data()
        );
        vof.setAlphaBoundary
        (
            alphaBc.types.data(),
            alphaBc.valueFraction.data(),
            alphaBc.refValue.data(),
            alphaBc.refGrad.data()
        );
        vof.setPhi(allFaces(phi, patches).data());
        vof.setAlphaPhi1(allFaces(alphaPhi1, patches).data());

        // grad(alpha1), nHatf and K of the start time (Kint of a start in
        // the solidification phase)
        vof.correctInterface(deltaN);

        vof.setU(cptr(U.primitiveField()), cptr(bValues(U, patches)));
        vof.setUBoundary(UTypes.data());

        vof.setRho
        (
            rho.primitiveField().begin(),
            bValues(rho, patches).data()
        );
        vof.mixtureViscosity(rhoP[0], nuP[0], rhoP[1], nuP[1]);

        vof.setPrgh
        (
            p_rgh.primitiveField().begin(),
            bValues(p_rgh, patches).data()
        );
        vof.setPrghBoundary(pTypes.data(), p0.data());
        {
            const volScalarField& gh = fm.lookupObject<volScalarField>("gh");
            const surfaceScalarField& ghf =
                fm.lookupObject<surfaceScalarField>("ghf");
            vof.setBuoyancy
            (
                gh.primitiveField().begin(),
                bValues(gh, patches).data(),
                allFaces(ghf, patches).data()
            );
        }

        for (label k = 0; k < 2; k++)
        {
            vof.setDensityModel
            (
                k, rhoP[k], betaP[k], TRefP[k], rhoTX[k].size(),
                rhoTX[k].begin(), rhoTY[k].begin()
            );
        }
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU initialisation failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    gpuLinearSolvers::SolidificationSystem& energy = *energyPtr;
    gpuLinearSolvers::VoFSystem& vof = *vofPtr;

    auto flowFields = [&]()
    {
        const double* ptrs[8];
        vof.flowFields(ptrs);
        gpuLinearSolvers::FlowFields f;
        f.alpha1 = ptrs[0];
        f.alpha1b = ptrs[1];
        f.alphaPhi1 = ptrs[2];
        f.alphaPhi2 = ptrs[3];
        f.phi = ptrs[4];
        f.gradAlpha[0] = ptrs[5];
        f.gradAlpha[1] = ptrs[6];
        f.gradAlpha[2] = ptrs[7];
        return f;
    };

    auto mixtureDensity = [&]()
    {
        const gpuLinearSolvers::FluidTemperatures t =
            energy.fluidTemperatures();
        vof.mixtureDensity(t.T1, t.T1b, t.T2, t.T2b);
    };

    bool solidifying = false;
    bool firstStep = true;


    // * * * * * * * * * * * * * * * Output  * * * * * * * * * * * * * * * * //

    auto getFields = [&]()
    {
        // Flow
        {
            std::vector<scalar> a(n), ab(nb);
            vof.getAlpha(a.data(), ab.data());
            setValues(const_cast<volScalarField&>(alpha1), patches, a, ab);
            alpha2 = scalar(1) - alpha1;

            std::vector<vector> Uc(n), Ub(nb);
            vof.getU(dptr(Uc), dptr(Ub));
            setValues(U, patches, Uc, Ub);

            std::vector<scalar> f(nAll);
            vof.getPhi(f.data());
            setFaces(phi, patches, f);
            vof.getAlphaPhi1(f.data());
            setFaces(alphaPhi1, patches, f);

            std::vector<scalar> pr(n), prb(nb), pc(n), pcb(nb);
            vof.getPressure(pr.data(), prb.data(), pc.data(), pcb.data());
            setValues(p_rgh, patches, pr, prb);
            setValues(p, patches, pc, pcb);
        }

        // Energy
        scalarField T1b(fr.nb), T2b(fr.nb), Tsb(sr.nb), esb(sr.nb);
        scalarField rv1(fr.nb), rvS(sr.nb);

        energy.getFields
        (
            T1.primitiveFieldRef().begin(), T1b.begin(),
            T2.primitiveFieldRef().begin(), T2b.begin(),
            Ts.primitiveFieldRef().begin(), Tsb.begin(),
            es.primitiveFieldRef().begin(), esb.begin(),
            rv1.begin(), rvS.begin()
        );

        fr.setBoundaryValues(T1, T1b);
        fr.setBoundaryValues(T2, T2b);
        sr.setBoundaryValues(Ts, Tsb);
        sr.setBoundaryValues(es, esb);

        std::vector<scalar> fVfNow(fr.nb), sVfNow(sr.nb), sKdNNow(sr.nb);
        energy.getCoupling(fVfNow.data(), sVfNow.data(), sKdNNow.data());

        auto setMixed = [&]
        (
            const RegionData& r,
            volScalarField& T,
            const std::vector<EnergyBc>& types,
            const std::vector<scalar>& vf,
            const scalarField& rv
        )
        {
            forAll(r.patches, i)
            {
                const label patchi = r.patches[i];
                const label start = r.patchStart[patchi];
                fvPatchScalarField& pf = T.boundaryFieldRef()[patchi];

                if (pf.size() && types[start] == EnergyBc::coupled)
                {
                    mixedFvPatchScalarField& mp =
                        refCast<mixedFvPatchScalarField>(pf);
                    forAll(mp, j)
                    {
                        mp.refValue()[j] = rv[start + j];
                        mp.valueFraction()[j] = vf[start + j];
                        mp.refGrad()[j] = 0;
                    }
                }
            }
        };

        setMixed(fr, T1, bc1, fVfNow, rv1);
        setMixed(sr, Ts, bcS, sVfNow, rvS);

        // Solid fractions of the latent heat model
        volScalarField& alphaSolid =
            fm.lookupObjectRef<volScalarField>
            (
                IOobject::groupName(alpha1.name(), "solid")
            );
        volScalarField& alphaLiquid =
            fm.lookupObjectRef<volScalarField>
            (
                IOobject::groupName(alpha1.name(), "liquid")
            );
        if (solidifying)
        {
            energy.solidFractions
            (
                alphaSolid.primitiveFieldRef().begin(),
                alphaLiquid.primitiveFieldRef().begin()
            );
        }
        else
        {
            forAll(alphaSolid, celli)
            {
                alphaSolid[celli] = 0;
                alphaLiquid[celli] =
                    max(scalar(0), min(scalar(1), alpha1[celli]));
            }
        }
        alphaSolid.correctBoundaryConditions();
        alphaLiquid.correctBoundaryConditions();

        // Mixture density, viscosity, mixture temperature etc.
        fm.lookupObjectRef<twoPhaseMixture>("phaseProperties").correct();
    };

    // Host values of the time-dependent fixed-value boundaries
    std::vector<scalar> Tbk[2] =
    {
        fr.boundaryValues(T1),
        fr.boundaryValues(T2)
    };

    auto updateTemperatureBoundaries = [&]()
    {
        bool changed[2] = {false, false};

        forAll(timeDependent, i)
        {
            const label k = timeDependent[i].first();
            const label patchi = timeDependent[i].second();
            volScalarField& T = k == 0 ? T1 : T2;
            fvPatchScalarField& pf = T.boundaryFieldRef()[patchi];

            pf.updateCoeffs();
            const label start = fr.patchStart[patchi];
            forAll(pf, j)
            {
                if (Tbk[k][start + j] != pf[j])
                {
                    Tbk[k][start + j] = pf[j];
                    changed[k] = true;
                }
            }
            pf.evaluate();
        }

        for (label k = 0; k < 2; k++)
        {
            if (changed[k]) energy.setFluidBoundaryValues(k, Tbk[k].data());
        }
    };

    auto updateAlphaBoundaries = [&]()
    {
        if (alphaBc.timeDependent.empty()) return;

        volScalarField::Boundary& abf =
            const_cast<volScalarField&>(alpha1).boundaryFieldRef();

        std::vector<scalar> ab(nb, 0);
        label k = 0;
        forAll(patches, i)
        {
            fvPatchScalarField& pf = abf[patches[i]];
            if (findIndex(alphaBc.timeDependent, patches[i]) >= 0)
            {
                pf.updateCoeffs();
                forAll(pf, j) ab[k + j] = pf[j];
                pf.evaluate();
            }
            else
            {
                forAll(pf, j) ab[k + j] = pf[j];
            }
            k += pf.size();
        }

        vof.setAlphaFixedValues(ab.data());
    };

    std::vector<gpuLinearSolvers::Result> pResults(nCorr);


    // * * * * * * * * * * * * * * * Time loop * * * * * * * * * * * * * * * //

    Info<< nl << "Starting time loop\n" << endl;

    try
    {
        while (runTime.run())
        {
            // preSolve: Courant numbers (fluid), diffusion number (solid)
            scalar CoNum = 0, alphaCoNum = 0, DiNum = 0;
            {
                double CoMax, CoMean, aCoMax, aCoMean;
                vof.courantNumbers(CoMax, CoMean, aCoMax, aCoMean);

                const scalar dt = runTime.deltaTValue();
                CoNum = 0.5*CoMax*dt;
                alphaCoNum = 0.5*aCoMax*dt;

                solvers.setPrefix(fluidi);
                Info<< "Courant Number mean: " << 0.5*CoMean*dt
                    << " max: " << CoNum << nl
                    << "Interface Courant Number mean: " << 0.5*aCoMean*dt
                    << " max: " << alphaCoNum << endl;

                DiNum = DiByDeltaTMax*dt;
                solvers.setPrefix(solidi);
                Info<< "Diffusion Number mean: " << DiByDeltaTMean*dt
                    << " max: " << DiNum << endl;
                solvers.setGlobalPrefix();
            }

            // adjustDeltaT
            if (adjustTimeStep)
            {
                // Fluid: VoFSolver::maxDeltaT
                scalar fluidDeltaT =
                    min(fluidSolver.fvModels().maxDeltaT(), maxDeltaT);
                if (maxCo < vGreat && CoNum > small)
                {
                    fluidDeltaT = min
                    (
                        fluidDeltaT,
                        maxCo/CoNum*runTime.deltaTValue()
                    );
                }
                if (alphaCoNum > small)
                {
                    fluidDeltaT = min
                    (
                        fluidDeltaT,
                        maxAlphaCo/alphaCoNum*runTime.deltaTValue()
                    );
                }

                // Solid: solid::maxDeltaT
                scalar solidDeltaT =
                    min(solidSolver.fvModels().maxDeltaT(), maxDeltaT);
                if (DiNum > small)
                {
                    solidDeltaT = min
                    (
                        solidDeltaT,
                        maxDi/DiNum*runTime.deltaTValue()
                    );
                }

                scalar deltaT = min(fluidDeltaT, solidDeltaT);
                deltaT = min(deltaT, runTime.functionObjects().maxDeltaT());

                if (deltaT < rootVGreat)
                {
                    runTime.setDeltaT
                    (
                        min(solver::deltaTFactor*runTime.deltaTValue(), deltaT)
                    );
                    Info<< "deltaT = " <<  runTime.deltaTValue() << endl;
                }
            }

            runTime++;

            Info<< "Time = " << runTime.userTimeName() << nl << endl;

            const scalar deltaT = runTime.deltaTValue();

            // tabulatedSolidificationMelting::solidificationActive
            if
            (
                !solidifying
             && runTime.value() >= fillingTime - 1e-6*deltaT
            )
            {
                solidifying = true;
                vof.zeroFluxes();
                energy.setLatentHeat(true);

                solvers.setPrefix(fluidi);
                Info<< "    " << fluidModels[0].name()
                    << ": filling finished, Phase 2 (solidification)"
                    << " switched ON at t = " << runTime.value()
                    << " s; flow solution frozen" << nl
                    << "incompressibleVoFEnergy: Phase 2 (solidification),"
                    << " alpha, momentum and pressure are no longer solved"
                    << endl;
                solvers.setGlobalPrefix();
            }
            else if (!solidifying)
            {
                energy.setLatentHeat(false);
            }

            // Start of the time step: old-time fields
            if (!solidifying)
            {
                vof.storeAlphaOld();
                vof.storeMomentumOld();
            }
            energy.beginTimeStep(deltaT);

            if (!solidifying)
            {
                solvers.setPrefix(fluidi);

                // prePredictor: alpha, mixture.correct(), rhoPhi
                updateAlphaBoundaries();

                const gpuLinearSolvers::Result ar = vof.alphaPredictor
                (
                    deltaT,
                    cAlpha,
                    deltaN,
                    nAlphaCorr,
                    nLimiterIter,
                    alphaSolverControls
                );
                print(fm, alphaSolver, alpha1.name(), ar);

                vof.mixtureViscosity(rhoP[0], nuP[0], rhoP[1], nuP[1]);
                mixtureDensity();

                // rho.oldTime() is created at its first use, after the
                // mixture update of the first time step
                if (firstStep) vof.storeRhoOld();

                vof.rhoPhi(rhoP[0], rhoP[1]);

                // momentumPredictor (U inlet values at the matrix
                // construction)
                forAll(flowRateInlets, i)
                {
                    vof.updateFlowRateInlet
                    (
                        flowRateInlets[i].start,
                        flowRateInlets[i].size,
                        flowRateInlets[i].flowRate->value(runTime.value())
                    );
                }
                vof.momentumMatrix(deltaT, URelax);

                solvers.setGlobalPrefix();
            }

            // Energy (thermophysicalPredictor of the regions)
            updateTemperatureBoundaries();

            auto fluidPredictor = [&]()
            {
                solvers.setPrefix(fluidi);

                // mixture.correct() at the start of the predictor
                energy.updateFlow(flowFields());

                for (label corr = 0; corr < nTCorr; corr++)
                {
                    gpuLinearSolvers::LatentStats stats;

                    const gpuLinearSolvers::Result r1 =
                        energy.solveFluidPhase(0, T1Method, T1Controls, stats);

                    if (solidifying)
                    {
                        Info<< "    " << fluidModels[0].name() << ": "
                            << IOobject::groupName(alpha1.name(), "solid")
                            << " max = " << stats.maxSolid << ", "
                            << IOobject::groupName(alpha1.name(), "liquid")
                            << " max = " << stats.maxLiquid
                            << ", latent heat min/max [W/m^3] = "
                            << stats.Qmin << " / " << stats.Qmax << endl;
                    }

                    print(fm, T1Solver, T1.name(), r1);

                    print
                    (
                        fm,
                        T2Solver,
                        T2.name(),
                        energy.solveFluidPhase(1, T2Method, T2Controls, stats)
                    );
                }

                const gpuLinearSolvers::FluidDiagnostics d =
                    energy.finishFluid();

                if (d.boundViolated)
                {
                    FatalErrorInFunction
                        << "A bound fvConstraint would modify " << T1.name()
                        << " or " << T2.name() << ", which is not supported"
                        << " by gpuCastingFoam" << exit(FatalError);
                }

                // mixture.correct() at the end of the predictor
                mixtureDensity();

                Info<< T1.name() << " min/max = " << d.T1min << " / "
                    << d.T1max << " K,  " << T2.name() << " min/max = "
                    << d.T2min << " / " << d.T2max << " K" << endl;
            };

            auto solidPredictor = [&]()
            {
                solvers.setPrefix(solidi);
                print
                (
                    sm,
                    eSolver,
                    es.name(),
                    energy.solveSolid(eMethod, eControls)
                );
            };

            for (label Ecorr = 0; Ecorr < nEcorr; Ecorr++)
            {
                if (fluidi < solidi)
                {
                    fluidPredictor();
                    solidPredictor();
                }
                else
                {
                    solidPredictor();
                    fluidPredictor();
                }
            }

            // pressureCorrector
            if (!solidifying)
            {
                solvers.setPrefix(fluidi);

                vof.pressureCorrector
                (
                    deltaT,
                    sigma,
                    nCorr,
                    pControls,
                    pFinalControls,
                    true,
                    pResults.data()
                );

                for (label i = 0; i < nCorr; i++)
                {
                    print
                    (
                        fm,
                        pSolver,
                        i == nCorr - 1 ? p_rgh.select(true) : p_rgh.name(),
                        pResults[i]
                    );
                }
            }

            solvers.setGlobalPrefix();

            firstStep = false;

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
