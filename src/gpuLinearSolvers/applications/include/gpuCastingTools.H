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

Description
    Host helpers shared by the GPU casting applications (gpuSolidificationFoam,
    gpuCastingFoam): scheme and option checks, the region face lists, the
    coupledTemperature coupling data, bound constraints and the table
    evaluation of the GPU kernels. Included once by each application.

\*---------------------------------------------------------------------------*/

#ifndef gpuCastingTools_H
#define gpuCastingTools_H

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
            << mesh.name() << ": the GPU solver requires default "
            << required << exit(FatalError);
    }

    const string s(schemeString(dict.lookup("default")));

    if (s != required)
    {
        FatalErrorInFunction
            << "Default " << group << " " << s << " of region " << mesh.name()
            << " is not supported by the GPU solver; required: "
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
                    << " by the GPU solver; required: " << required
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
            << "the GPU solver solves " << fieldName << " with "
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
                << " is not supported by the GPU solver"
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
                    << " is not supported by the GPU solver"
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
//  mapped neighbour kappaEff*deltaCoeffs, and the valueFraction. Optionally
//  the neighbour region boundary face (from the neighbour patch start
//  offsets) and the own kappaEff*deltaCoeffs of each face.
void coupling
(
    const fvPatchScalarField& Tp,
    const thermophysicalTransportModel& ttm,
    const fvMesh& nbrMesh,
    const thermophysicalTransportModel& nbrTtm,
    const label start,
    std::vector<scalar>& vf,
    std::vector<scalar>& kdN,
    std::vector<label>& nbrCell,
    const labelList* nbrPatchStart = nullptr,
    std::vector<label>* nbrFace = nullptr,
    std::vector<scalar>* kd = nullptr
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
                << " which the GPU solver requires" << exit(FatalError);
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

        // Neighbour region boundary face of the mapped face and the own
        // kappaEff*deltaCoeffs
        if (nbrFace)
        {
            (*nbrFace)[start + i] =
                (*nbrPatchStart)[nbrPatch.index()] + faceMap[i];
        }
        if (kd)
        {
            (*kd)[start + i] = kappa[i]*fp.deltaCoeffs()[i];
        }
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
                << " is not supported by the GPU solver"
                << exit(FatalError);
        }

        const word field(c.lookup<word>("field"));
        const label i = findIndex(fields, field);

        if (i < 0)
        {
            FatalErrorInFunction
                << "bound fvConstraint " << iter().keyword() << " of field "
                << field << " in region " << mesh.name()
                << " is not supported by the GPU solver"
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

#endif

// ************************************************************************* //
