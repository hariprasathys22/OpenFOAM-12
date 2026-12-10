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

    #include "setRootCase.H"
    #include "createTime.H"

    const scalar tolerance = args.optionLookupOrDefault<scalar>
    (
        "tolerance",
        1e-12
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

    try
    {
        gpuLinearSolvers::VoFSystem gpu(gm);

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
    }
    catch (const std::exception& e)
    {
        FatalErrorInFunction
            << "GPU operator evaluation failed:" << nl << "    " << e.what()
            << exit(FatalError);
    }

    Info<< "Time = " << runTime.name() << ", alpha range "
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

    return worst <= tolerance ? 0 : 1;
}


// ************************************************************************* //
