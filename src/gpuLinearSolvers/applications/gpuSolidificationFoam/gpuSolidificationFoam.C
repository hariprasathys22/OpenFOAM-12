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
    gpuSolidificationFoam

Description
    Solidification phase (Phase 2) of a foamMultiRun casting case running on
    an NVIDIA GPU: an incompressibleVoFEnergy region (two phase temperatures,
    tabulatedSolidificationMelting latent heat, frozen flow) coupled by
    coupledTemperature to a solid region (constSolidThermo, isotropic
    conduction).

    Uses the foamMultiRun case set-up unchanged and continues a run from a
    time at or after the fillingTime of the tabulatedSolidificationMelting
    fvModel, typically written by the CPU filling run. The region solvers are
    constructed as by foamMultiRun so that all fields, boundary conditions
    and the written output are the same; the time-independent coefficients
    are computed by OpenFOAM on the host, the energy equations are assembled
    and solved on the GPU in the same sequence as foamMultiRun:

        for each energy corrector (nEnergyCorrectors):
            fluid:  nTemperatureCorrectors x (T, T.<phase2>),
                    phase fix-ups, boundary update
            solid:  e equation, T = e/Cv

    Supported (anything else is a fatal error naming the entry):
      - serial runs of static meshes without coupled (cyclic, processor)
        patches, nOuterCorrectors 1, solid nNonOrthogonalCorrectors 0
      - Euler ddt, Gauss linear uncorrected Laplacians, linear interpolation
      - fluid T: fixedValue, uniformFixedValue, zeroGradient, inletOutlet,
        coupledTemperature; T.<phase2>: the same without coupledTemperature
      - solid T: fixedValue, coupledTemperature on conformal mapped patches
        (no qs, qr or thickness layers)
      - fvConstraints: bound of T and T.<phase2>

    The linear solver entries TFinal, T.<phase2>Final and eFinal take the
    GPUPCG/GPUPBiCGStab controls; T uses GPUPBiCGStab and e GPUPCG unless
    the solver keyword names the other GPU solver.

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
#include "emptyFvPatch.H"
#include "twoPhaseMixture.H"

#include "gpuSolidificationSystem.H"
#include "gpuSolverControls.H"

#include <type_traits>
#include <vector>

using namespace Foam;

static_assert
(
    std::is_same<scalar, double>::value && std::is_same<label, int>::value,
    "gpuSolidificationFoam requires WM_PRECISION_OPTION=DP and WM_LABEL_SIZE=32"
);

typedef gpuLinearSolvers::EnergyBc EnergyBc;

// * * * * * * * * * * * * * * * Local Functions * * * * * * * * * * * * * * //

namespace
{

//- Scheme specification as a single string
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


void checkDefaultScheme
(
    const fvMesh& mesh,
    const word& group,
    const dictionary& dict,
    const string& required
)
{
    if (!dict.found("default"))
    {
        FatalErrorInFunction
            << "No default " << group << " in the fvSchemes of region "
            << mesh.name() << ": gpuSolidificationFoam requires default "
            << required << exit(FatalError);
    }

    const string s(schemeString(dict.lookup("default")));

    if (s != required)
    {
        FatalErrorInFunction
            << "Default " << group << " " << s << " of region " << mesh.name()
            << " is not supported by gpuSolidificationFoam; required: "
            << required << exit(FatalError);
    }

    // Field-specific entries could select another scheme
    forAllConstIter(dictionary, dict, iter)
    {
        if (iter().keyword() != "default")
        {
            const string si(schemeString(iter().stream()));
            if (si != required)
            {
                FatalErrorInFunction
                    << group << " " << iter().keyword() << " " << si
                    << " of region " << mesh.name() << " is not supported"
                    << " by gpuSolidificationFoam; required: " << required
                    << exit(FatalError);
            }
        }
    }
}


void checkSchemes(const fvMesh& mesh)
{
    const dictionary& d = mesh.schemes().dict();

    checkDefaultScheme(mesh, "ddtSchemes", d.subDict("ddtSchemes"), "Euler");
    checkDefaultScheme
    (
        mesh,
        "laplacianSchemes",
        d.subDict("laplacianSchemes"),
        "Gauss linear uncorrected"
    );
    checkDefaultScheme
    (
        mesh,
        "interpolationSchemes",
        d.subDict("interpolationSchemes"),
        "linear"
    );
    checkDefaultScheme
    (
        mesh,
        "snGradSchemes",
        d.subDict("snGradSchemes"),
        "uncorrected"
    );
}


//- Face value = min(owner, neighbour) of a vol field, patch value on the
//  boundary (as in incompressibleVoFEnergy::thermophysicalPredictor)
tmp<surfaceScalarField> faceMin(const volScalarField& a, const word& name)
{
    const fvMesh& mesh = a.mesh();

    tmp<surfaceScalarField> tf
    (
        surfaceScalarField::New(name, mesh, dimensionedScalar(dimless, 0))
    );
    surfaceScalarField& f = tf.ref();

    const labelUList& own = mesh.owner();
    const labelUList& nei = mesh.neighbour();

    forAll(own, facei)
    {
        f[facei] = min(a[own[facei]], a[nei[facei]]);
    }

    surfaceScalarField::Boundary& fb = f.boundaryFieldRef();

    forAll(fb, patchi)
    {
        const fvPatchScalarField& ap = a.boundaryField()[patchi];

        if (ap.coupled())
        {
            FatalErrorInFunction
                << "Coupled patch " << ap.patch().name()
                << " is not supported" << exit(FatalError);
        }

        forAll(fb[patchi], i)
        {
            fb[patchi][i] = ap[i];
        }
    }

    return tf;
}


//- Read a scalar from the first dictionary containing it, else the default
scalar lookupFirst
(
    const dictionary& d1,
    const dictionary& d2,
    const word& name,
    const scalar defaultValue
)
{
    if (d1.found(name)) return d1.lookup<scalar>(name);
    if (d2.found(name)) return d2.lookup<scalar>(name);
    return defaultValue;
}


//- Equation relaxation factor of fvMatrix::relaxationFactor() in the final
//  iteration
scalar relaxationFactor(const fvMesh& mesh, const word& name)
{
    const solution& s = mesh.solution();

    if (s.relaxEquation(name + "Final"))
    {
        return s.equationRelaxationFactor(name + "Final");
    }
    else if (s.relaxEquation(name))
    {
        return s.equationRelaxationFactor(name);
    }

    return 0;
}


//- GPU method for a solver dictionary, warning once if not a GPU solver
gpuLinearSolvers::Method solverMethod
(
    const dictionary& dict,
    const word& fieldName,
    const gpuLinearSolvers::Method defaultMethod,
    word& solverName
)
{
    static wordHashSet warned;

    const word solver(dict.lookup<word>("solver"));

    if (solver == "GPUPCG")
    {
        solverName = solver;
        return gpuLinearSolvers::Method::PCG;
    }
    else if (solver == "GPUPBiCGStab")
    {
        solverName = solver;
        return gpuLinearSolvers::Method::PBiCGStab;
    }

    solverName =
        defaultMethod == gpuLinearSolvers::Method::PCG
      ? "GPUPCG"
      : "GPUPBiCGStab";

    if (warned.insert(fieldName))
    {
        WarningInFunction
            << "gpuSolidificationFoam solves " << fieldName << " with "
            << solverName << "; ignoring solver " << solver << endl;
    }

    return defaultMethod;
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


//- Check that a coupledTemperature patch field has no options the GPU
//  implementation does not support
void checkCoupledOptions(const fvPatchScalarField& pf)
{
    OStringStream os;
    pf.write(os);
    IStringStream is(os.str());
    const dictionary dict(is);

    const wordList unsupported({"Tnbr", "qr", "qrNbr", "qs", "Qs", "thicknessLayers"});

    forAll(unsupported, i)
    {
        if (dict.found(unsupported[i]))
        {
            FatalErrorInFunction
                << "coupledTemperature option " << unsupported[i]
                << " of patch " << pf.patch().name() << " of "
                << pf.internalField().name()
                << " is not supported by gpuSolidificationFoam"
                << exit(FatalError);
        }
    }
}


//- Mesh and boundary face lists of a region (non-empty patches appended to
//  the internal faces)
struct RegionData
{
    const fvMesh& mesh;
    labelList patches;
    labelList patchStart;
    DynamicList<label> boundaryCells;
    DynamicList<scalar> boundaryDeltaCoeffs;
    label nb;

    explicit RegionData(const fvMesh& m)
    :
        mesh(m),
        patchStart(m.boundary().size(), -1),
        nb(0)
    {
        if (m.moving() || m.topoChanging())
        {
            FatalErrorInFunction
                << "Region " << m.name() << ": moving or topology changing"
                << " meshes are not supported" << exit(FatalError);
        }

        forAll(m.boundary(), patchi)
        {
            const fvPatch& fp = m.boundary()[patchi];

            if (isA<emptyFvPatch>(fp)) continue;

            if (fp.coupled())
            {
                FatalErrorInFunction
                    << "Coupled patch " << fp.name() << " of type "
                    << fp.type() << " of region " << m.name()
                    << " is not supported by gpuSolidificationFoam"
                    << exit(FatalError);
            }

            patches.append(patchi);
            patchStart[patchi] = boundaryCells.size();

            forAll(fp, i)
            {
                boundaryCells.append(fp.faceCells()[i]);
                boundaryDeltaCoeffs.append(fp.deltaCoeffs()[i]);
            }
        }

        nb = boundaryCells.size();
    }

    gpuLinearSolvers::EnergyMesh energyMesh() const
    {
        gpuLinearSolvers::EnergyMesh em;
        em.nCells = mesh.nCells();
        em.nInternalFaces = mesh.nInternalFaces();
        em.nBoundaryFaces = nb;
        em.owner = mesh.owner().begin();
        em.neighbour = mesh.neighbour().begin();
        em.boundaryCells = boundaryCells.begin();
        em.V = mesh.V().begin();
        em.boundaryDeltaCoeffs = boundaryDeltaCoeffs.begin();
        return em;
    }

    //- Boundary values of a surface or vol field, concatenated
    template<class GeoField>
    std::vector<scalar> boundaryValues(const GeoField& f) const
    {
        std::vector<scalar> r;
        r.reserve(nb);
        forAll(patches, i)
        {
            const auto& pf = f.boundaryField()[patches[i]];
            forAll(pf, j) r.push_back(pf[j]);
        }
        return r;
    }

    //- Set the boundary values of f from the concatenated values
    void setBoundaryValues(volScalarField& f, const scalarField& b) const
    {
        forAll(patches, i)
        {
            scalarField& pf = f.boundaryFieldRef()[patches[i]];
            const label start = patchStart[patches[i]];
            forAll(pf, j) pf[j] = b[start + j];
        }
    }
};


//- Neighbour data of a coupledTemperature patch: the neighbour cells and the
//  mapped neighbour kappaEff*deltaCoeffs, and the valueFraction
void coupling
(
    const fvPatchScalarField& Tp,
    const thermophysicalTransportModel& ttm,
    const fvMesh& nbrMesh,
    const thermophysicalTransportModel& nbrTtm,
    const label start,
    std::vector<scalar>& vf,
    std::vector<scalar>& kdN,
    std::vector<label>& nbrCell
)
{
    const fvPatch& fp = Tp.patch();
    const mappedFvPatchBaseBase& mapper = mappedFvPatchBaseBase::getMap(fp);
    const fvPatch& nbrPatch = mapper.nbrFvPatch();

    if (&mapper.nbrMesh() != &nbrMesh)
    {
        FatalErrorInFunction
            << "coupledTemperature patch " << fp.name() << " of region "
            << fp.boundaryMesh().mesh().name() << " is not coupled to region "
            << nbrMesh.name() << exit(FatalError);
    }

    // Map of the faces: conformal patches only
    scalarField index(nbrPatch.size());
    forAll(index, i) index[i] = i;
    const scalarField mapped(mapper.fromNeighbour(index));

    if (mapped.size() != fp.size() || nbrPatch.size() != fp.size())
    {
        FatalErrorInFunction
            << "Patches " << fp.name() << " and " << nbrPatch.name()
            << " are not conformal" << exit(FatalError);
    }

    boolList used(nbrPatch.size(), false);
    labelList faceMap(fp.size());
    forAll(mapped, i)
    {
        const label j = label(mapped[i] + 0.5);
        if (mag(mapped[i] - j) > 1e-6 || j < 0 || j >= nbrPatch.size() || used[j])
        {
            FatalErrorInFunction
                << "The mapping of patch " << fp.name() << " from "
                << nbrPatch.name() << " is not a one-to-one face map,"
                << " which gpuSolidificationFoam requires" << exit(FatalError);
        }
        used[j] = true;
        faceMap[i] = j;
    }

    // As coupledTemperatureFvPatchScalarField::updateCoeffs
    const scalarField kdNbr
    (
        mapper.fromNeighbour
        (
            nbrTtm.kappaEff(nbrPatch.index())*nbrPatch.deltaCoeffs()
        )
    );
    const scalarField kappa(ttm.kappaEff(fp.index()));
    const scalarField valueFraction
    (
        kdNbr/(kappa*fp.deltaCoeffs() + kdNbr)
    );

    forAll(fp, i)
    {
        vf[start + i] = valueFraction[i];
        kdN[start + i] = kdNbr[i];
        nbrCell[start + i] = nbrPatch.faceCells()[faceMap[i]];
    }
}


//- Lower bounds of the bound fvConstraints of a region for the fields
void boundConstraints
(
    const fvMesh& mesh,
    const wordList& fields,
    scalarList& lowerBounds
)
{
    lowerBounds.setSize(fields.size(), -1e300);

    typeIOobject<IOdictionary> io
    (
        "fvConstraints",
        mesh.time().system(),
        mesh,
        IOobject::MUST_READ,
        IOobject::NO_WRITE,
        false
    );

    if (!io.headerOk()) return;

    const IOdictionary dict(io);

    forAllConstIter(dictionary, dict, iter)
    {
        if (!iter().isDict()) continue;

        const dictionary& c = iter().dict();
        const word type(c.lookup<word>("type"));

        if (type != "bound")
        {
            FatalErrorInFunction
                << "fvConstraint " << iter().keyword() << " of type " << type
                << " in region " << mesh.name()
                << " is not supported by gpuSolidificationFoam"
                << exit(FatalError);
        }

        const word field(c.lookup<word>("field"));
        const label i = findIndex(fields, field);

        if (i < 0)
        {
            FatalErrorInFunction
                << "bound fvConstraint " << iter().keyword() << " of field "
                << field << " in region " << mesh.name()
                << " is not supported by gpuSolidificationFoam"
                << exit(FatalError);
        }

        lowerBounds[i] = c.lookup<scalar>("min");
    }
}


//- Host copy of the GPU table evaluation, for validation against
//  Function1::value
scalar tableValue(const List<scalar>& x, const List<scalar>& y, const scalar t)
{
    const label n = x.size();
    label low = 0, high = n - 1;
    while (high - low > 1)
    {
        const label mid = (low + high)/2;
        if (x[mid] < t) low = mid;
        else high = mid;
    }

    label i;
    if (x[high] < t) i = high;
    else if (x[low] < t) i = low;
    else i = -1;

    scalar r = 0;
    if (i == -1)
    {
        r += 1.0*y[0];
    }
    else if (i == n - 1)
    {
        r += 1.0*y[n - 1];
    }
    else
    {
        const scalar f = (t - x[i])/(x[i + 1] - x[i]);
        r += (1 - f)*y[i];
        r += f*y[i + 1];
    }

    return r;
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
            << "gpuSolidificationFoam does not support parallel runs"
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
            << "gpuSolidificationFoam requires exactly one"
            << " incompressibleVoFEnergy and one solid region"
            << exit(FatalError);
    }

    const solver& fluidSolver = solvers[fluidi];
    const solvers::solid& solidSolver =
        refCast<const solvers::solid>(solvers[solidi]);

    const fvMesh& fm = fluidSolver.mesh;
    const fvMesh& sm = solidSolver.mesh;

    checkSchemes(fm);
    checkSchemes(sm);

    // Multi-region PIMPLE controls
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
                << "gpuSolidificationFoam requires nOuterCorrectors 1"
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
            << "gpuSolidificationFoam requires nNonOrthogonalCorrectors 0"
            << " in region " << sm.name() << exit(FatalError);
    }

    const label nTCorr =
        fm.solution().dict().subDict("PIMPLE")
       .lookupOrDefault<label>("nTemperatureCorrectors", 3);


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
    const volScalarField& alpha2 =
        fm.lookupObject<volScalarField>(IOobject::groupName("alpha", phase2));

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

    // The flow must be frozen: Phase 2 of the filling switch
    {
        const surfaceScalarField& phi = fm.lookupObject<surfaceScalarField>("phi");
        scalar maxPhi = gMax(mag(phi.primitiveField())());
        forAll(phi.boundaryField(), patchi)
        {
            maxPhi = max(maxPhi, gMax(mag(phi.boundaryField()[patchi])()));
        }

        if (maxPhi != 0)
        {
            FatalErrorInFunction
                << "phi is not zero in region " << fm.name() << " at time "
                << runTime.userTimeName() << ": the start time must be in"
                << " the solidification phase (after fillingTime) of the"
                << " filling run" << exit(FatalError);
        }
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
            << "gpuSolidificationFoam requires exactly one fvModel of type"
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
    )
    {
        FatalErrorInFunction
            << "tabulatedSolidificationMelting " << fluidModels[0].name()
            << ": gpuSolidificationFoam requires phase " << phase1
            << ", T T, select all, fillingTime and"
            << " freezeFlowAfterFilling true" << exit(FatalError);
    }

    const scalar fillingTime = modelDict.lookup<scalar>("fillingTime");

    if (runTime.value() < fillingTime - 1e-6*runTime.deltaTValue())
    {
        FatalErrorInFunction
            << "Start time " << runTime.userTimeName()
            << " is before the fillingTime " << fillingTime
            << ": run the filling phase with foamMultiRun first"
            << exit(FatalError);
    }

    if (modelDict.found("alphaSolidTableCoeffs"))
    {
        FatalErrorInFunction
            << "alphaSolidTableCoeffs (interpolation or bounds options) are"
            << " not supported by gpuSolidificationFoam" << exit(FatalError);
    }

    List<scalar> tableX, tableY;
    {
        ITstream& is = modelDict.lookup("alphaSolidTable");
        const word tableType(is);
        if (tableType != "table")
        {
            FatalErrorInFunction
                << "alphaSolidTable must be an inline table"
                << exit(FatalError);
        }
        const List<Tuple2<scalar, scalar>> table(is);
        tableX.setSize(table.size());
        tableY.setSize(table.size());
        forAll(table, i)
        {
            tableX[i] = table[i].first();
            tableY[i] = table[i].second();
        }
    }

    // Check the GPU table evaluation against OpenFOAM's Function1
    {
        const autoPtr<Function1<scalar>> fsTable
        (
            Function1<scalar>::New("alphaSolidTable", unitAny, unitAny, modelDict)
        );

        DynamicList<scalar> samples(T1.primitiveField());
        forAll(tableX, i)
        {
            samples.append(tableX[i]);
            samples.append(tableX[i]*(1 + 1e-12));
            samples.append(tableX[i]*(1 - 1e-12));
            if (i) samples.append(0.5*(tableX[i] + tableX[i - 1]));
        }
        samples.append(tableX.first() - 1);
        samples.append(tableX.last() + 1);

        forAll(samples, i)
        {
            if (tableValue(tableX, tableY, samples[i]) != fsTable->value(samples[i]))
            {
                FatalErrorInFunction
                    << "The GPU evaluation of alphaSolidTable differs from"
                    << " Function1 at " << samples[i] << exit(FatalError);
            }
        }
    }

    const scalar L = modelDict.lookup<scalar>("L");
    const scalar rhoRef = modelDict.lookup<scalar>("rhoRef");
    const scalar dTslope = modelDict.lookupOrDefault<scalar>("dTslope", 0.5);

    scalarField w(fm.nCells());
    forAll(w, celli)
    {
        w[celli] = max(scalar(0), min(scalar(1), alpha1[celli]));
    }

    // Time-independent fields of thermophysicalPredictor (frozen alpha)
    const volScalarField aEff1
    (
        "aEff." + phase1,
        max(alpha1, alphaSmall)
    );
    const volScalarField aEff2
    (
        "aEff." + phase2,
        max(alpha2, alphaSmall)
    );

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

    // Laplacian coefficients as gaussLaplacianScheme::fvmLaplacianUncorrected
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

    // Lower bounds of the temperatures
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
            << " are not supported by gpuSolidificationFoam"
            << exit(FatalError);
    }


    // * * * * * * * * * * * * * Solid region data * * * * * * * * * * * * * //

    const solidThermo& thermo = solidSolver.thermo;

    if (thermo.type() != "constSolidThermo" || !thermo.isotropic())
    {
        FatalErrorInFunction
            << "gpuSolidificationFoam requires an isotropic constSolidThermo"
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
    std::vector<scalar> kappaF(kappaSf.primitiveField().begin(), kappaSf.primitiveField().end());
    std::vector<scalar> magSfS(sm.magSf().primitiveField().begin(), sm.magSf().primitiveField().end());
    {
        const std::vector<scalar> kb(sr.boundaryValues(thermo.kappa()));
        kappaF.insert(kappaF.end(), kb.begin(), kb.end());
        const std::vector<scalar> mb(sr.boundaryValues(sm.magSf()));
        magSfS.insert(magSfS.end(), mb.begin(), mb.end());
    }

    const std::vector<scalar> CvB(sr.boundaryValues(Cv));

    // Diffusion number of solid::correctDiNum without the time step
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

    const scalar maxDi =
        runTime.controlDict().lookupOrDefault<scalar>("maxDi", 1.0);
    const scalar maxDeltaT =
        runTime.controlDict().found("maxDeltaT")
      ? runTime.controlDict().lookup<scalar>("maxDeltaT", runTime.userUnits())
      : vGreat;


    // * * * * * * * * * * * * Boundary conditions * * * * * * * * * * * * * //

    const thermophysicalTransportModel& fluidTtm =
        fm.lookupType<thermophysicalTransportModel>();
    const thermophysicalTransportModel& solidTtm =
        sm.lookupType<thermophysicalTransportModel>();

    std::vector<EnergyBc> bc1(fr.nb), bc2(fr.nb), bcS(sr.nb);
    std::vector<scalar> fVf(fr.nb, 0), fKdN(fr.nb, 1), sVf(sr.nb, 0), sKdN(sr.nb, 1);
    std::vector<label> fNbr(fr.nb, -1), sNbr(sr.nb, -1);
    std::vector<scalar> refValue1(fr.nb, 0), refValueS(sr.nb, 0);

    // Fixed-value patches with time-dependent values: (phase, patch)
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
                // Zero flux: valueFraction 0, the same as zeroGradient
                t = EnergyBc::zeroGradient;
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
                    << " is not supported by gpuSolidificationFoam"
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
            coupling(pf, solidTtm, fm, fluidTtm, start, sVf, sKdN, sNbr);

            const scalarField& rv =
                refCast<const mixedFvPatchScalarField>(pf).refValue();
            forAll(rv, j) refValueS[start + j] = rv[j];

            // mixedEnergy refGrad = Cv*refGrad + deltaCoeffs*(Cv_b - Cv_c)*T
            // is zero only for a uniform Cv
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
                << " is not supported by gpuSolidificationFoam"
                << exit(FatalError);
        }

        forAll(pf, j) bcS[start + j] = t;
    }


    // * * * * * * * * * * * * * * GPU system * * * * * * * * * * * * * * * //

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

    // Solver controls of the final iteration
    word T1Solver, T2Solver, eSolver;
    const dictionary& T1Dict = fm.solution().solverDict(T1.select(true));
    const dictionary& T2Dict = fm.solution().solverDict(T2.select(true));
    const dictionary& eDict = sm.solution().solverDict(es.select(true));

    const gpuLinearSolvers::Method T1Method =
        solverMethod
        (
            T1Dict, T1.name(), gpuLinearSolvers::Method::PBiCGStab, T1Solver
        );
    const gpuLinearSolvers::Method T2Method =
        solverMethod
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

    solvers.setGlobalPrefix();

    Info<< "Solidification phase on the GPU: " << fm.name() << " "
        << fm.nCells() << " cells, " << sm.name() << " " << sm.nCells()
        << " cells" << nl
        << "    nEnergyCorrectors " << nEcorr
        << ", nTemperatureCorrectors " << nTCorr << nl
        << "    relaxation " << T1.name() << " " << fs.relax[0] << ", "
        << T2.name() << " " << fs.relax[1] << ", " << es.name() << " "
        << ss.relax << nl
        << "    solvers " << T1Solver << " " << T2Solver << " " << eSolver
        << nl << endl;

    autoPtr<gpuLinearSolvers::SolidificationSystem> gpuPtr;

    // Host buffers for the transfers
    const std::vector<scalar> T1b0(fr.boundaryValues(T1));
    const std::vector<scalar> T2b0(fr.boundaryValues(T2));
    const std::vector<scalar> Tsb0(sr.boundaryValues(Ts));
    const std::vector<scalar> esb0(sr.boundaryValues(es));

    try
    {
        Info<< "Using GPU " << gpuLinearSolvers::deviceDescription().c_str()
            << nl << endl;

        gpuPtr.reset(new gpuLinearSolvers::SolidificationSystem(fs, ss));

        gpuPtr->setFields
        (
            T1.primitiveField().begin(), T1b0.data(),
            T2.primitiveField().begin(), T2b0.data(),
            Ts.primitiveField().begin(), Tsb0.data(),
            es.primitiveField().begin(), esb0.data(),
            refValue1.data(), refValueS.data()
        );
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU initialisation failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    gpuLinearSolvers::SolidificationSystem& gpu = gpuPtr();

    // Download the GPU fields into the OpenFOAM fields for writing
    auto getFields = [&]()
    {
        scalarField T1b(fr.nb), T2b(fr.nb), Tsb(sr.nb), esb(sr.nb);
        scalarField rv1(fr.nb), rvS(sr.nb);

        gpu.getFields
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

        // coupledTemperature coefficients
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

                if
                (
                    pf.size()
                 && types[start] == EnergyBc::coupled
                )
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

        setMixed(fr, T1, bc1, fVf, rv1);
        setMixed(sr, Ts, bcS, sVf, rvS);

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
        gpu.solidFractions
        (
            alphaSolid.primitiveFieldRef().begin(),
            alphaLiquid.primitiveFieldRef().begin()
        );
        alphaSolid.correctBoundaryConditions();
        alphaLiquid.correctBoundaryConditions();

        // Mixture density, mixture temperature etc.
        fm.lookupObjectRef<twoPhaseMixture>("phaseProperties").correct();
    };

    // Host values of the time-dependent fixed-value boundaries
    std::vector<scalar> Tbk[2] = {T1b0, T2b0};

    auto updateTimeDependentBoundaries = [&]()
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
            if (changed[k]) gpu.setFluidBoundaryValues(k, Tbk[k].data());
        }
    };


    // * * * * * * * * * * * * * * * Time loop * * * * * * * * * * * * * * * //

    Info<< nl << "Starting time loop\n" << endl;

    try
    {
        while (runTime.run())
        {
            // solid::preSolve: Diffusion number with the current time step
            scalar DiNum = 0;
            {
                const scalarField DiNumvf(DiByDeltaT*runTime.deltaTValue());
                const scalar meanDiNum = gAverage(DiNumvf);
                DiNum = gMax(DiNumvf);

                solvers.setPrefix(fluidi);
                Info<< "Courant Number mean: 0 max: 0" << nl
                    << "Interface Courant Number mean: 0 max: 0" << endl;
                solvers.setPrefix(solidi);
                Info<< "Diffusion Number mean: " << meanDiNum
                    << " max: " << DiNum << endl;
                solvers.setGlobalPrefix();
            }

            // adjustDeltaT: fluid limited by maxDeltaT and its fvModels
            // (zero Courant numbers), solid by the diffusion number
            {
                scalar deltaT = vGreat;

                deltaT = min
                (
                    deltaT,
                    min(fluidSolver.fvModels().maxDeltaT(), maxDeltaT)
                );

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
                deltaT = min(deltaT, solidDeltaT);

                deltaT = min(deltaT, runTime.functionObjects().maxDeltaT());

                if
                (
                    runTime.controlDict().lookupOrDefault("adjustTimeStep", false)
                 && deltaT < rootVGreat
                )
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

            updateTimeDependentBoundaries();

            gpu.beginTimeStep(runTime.deltaTValue());

            auto fluidPredictor = [&]()
            {
                solvers.setPrefix(fluidi);

                for (label corr = 0; corr < nTCorr; corr++)
                {
                    gpuLinearSolvers::LatentStats stats;

                    const gpuLinearSolvers::Result r1 =
                        gpu.solveFluidPhase(0, T1Method, T1Controls, stats);

                    Info<< "    " << fluidModels[0].name() << ": "
                        << IOobject::groupName(alpha1.name(), "solid")
                        << " max = " << stats.maxSolid << ", "
                        << IOobject::groupName(alpha1.name(), "liquid")
                        << " max = " << stats.maxLiquid
                        << ", latent heat min/max [W/m^3] = "
                        << stats.Qmin << " / " << stats.Qmax << endl;

                    print(fm, T1Solver, T1.name(), r1);

                    print
                    (
                        fm,
                        T2Solver,
                        T2.name(),
                        gpu.solveFluidPhase(1, T2Method, T2Controls, stats)
                    );
                }

                const gpuLinearSolvers::FluidDiagnostics d = gpu.finishFluid();

                if (d.boundViolated)
                {
                    FatalErrorInFunction
                        << "A bound fvConstraint would modify " << T1.name()
                        << " or " << T2.name() << ", which is not supported"
                        << " by gpuSolidificationFoam" << exit(FatalError);
                }

                Info<< T1.name() << " min/max = " << d.T1min << " / "
                    << d.T1max << " K,  " << T2.name() << " min/max = "
                    << d.T2min << " / " << d.T2max << " K" << endl;
            };

            auto solidPredictor = [&]()
            {
                solvers.setPrefix(solidi);
                print(sm, eSolver, es.name(), gpu.solveSolid(eMethod, eControls));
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

            solvers.setGlobalPrefix();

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
