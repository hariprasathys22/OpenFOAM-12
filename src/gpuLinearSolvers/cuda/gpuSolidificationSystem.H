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

Class
    gpuLinearSolvers::SolidificationSystem

Description
    Plain C++ interface to the GPU implementation of the solidification
    phase (Phase 2) of the incompressibleVoFEnergy + solid conjugate heat
    transfer casting solver run by foamMultiRun:

      - fluid region: the two phase temperature equations of
        incompressibleVoFEnergy::thermophysicalPredictor with frozen flow
        (zero fluxes, constant phase fractions)

            ddt(C_k, T_k) - laplacian(kappaEff_k, T_k) + Kint T_k
          = Kint T_other (+ latent heat for T_1)

        with the latent heat of fv::tabulatedSolidificationMelting
        (linearised fs(T) table, implicit slope);

      - solid region: the energy equation of the solid module with
        constSolidThermo (e = Cv T) and isotropic conduction

            ddt(rho, e) - fvc::laplacian(kappa, T)
          - correction(fvm::laplacian(kappa/Cv, e)) = 0

      - coupledTemperature boundaries between the regions on conformal
        mapped patches, updated in the same sequence as OpenFOAM.

    Every kernel mirrors the corresponding OpenFOAM operation (EulerDdtScheme,
    gaussLaplacianScheme uncorrected, fvMatrix relax/solve, the mixed boundary
    coefficients, surfaceIntegrate, ...) in the same order of operations, so
    that results agree with the CPU solver to round-off when the same linear
    solvers are used. The time-independent coefficients (phase heat
    capacities, face conductivities, Laplacian upper and negSumDiag, ...) are
    computed by OpenFOAM on the host and uploaded once.

    Faces are numbered internal faces first, followed by the faces of all
    non-empty patches. All errors are reported by throwing std::runtime_error.

SourceFiles
    gpuSolidificationSystem.cu

\*---------------------------------------------------------------------------*/

#ifndef gpuSolidificationSystem_H
#define gpuSolidificationSystem_H

#include "gpuLduSystem.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace gpuLinearSolvers
{

//- Temperature boundary condition of a boundary face
enum class EnergyBc : int
{
    //- fixedValue (values set with setBoundaryValues)
    fixedValue = 0,

    //- zeroGradient (also inletOutlet with zero flux)
    zeroGradient = 1,

    //- coupledTemperature to the other region
    coupled = 2,

    //- inletOutlet (mixed, valueFraction = 1 - pos0(phi), refValue =
    //  inletValue); filling mode only
    inletOutlet = 3
};


//- Mesh addressing of a region (host arrays, copied)
struct EnergyMesh
{
    int nCells;
    int nInternalFaces;
    int nBoundaryFaces;

    const int* owner;
    const int* neighbour;
    const int* boundaryCells;

    //- Cell volumes
    const double* V;

    //- fvPatch::deltaCoeffs of the boundary faces
    const double* boundaryDeltaCoeffs;
};


//- coupledTemperature data of the boundary faces of a region (nb arrays,
//  used only for faces of type coupled)
struct EnergyCoupling
{
    //- valueFraction = kdNbr/(kappa*deltaCoeffs + kdNbr), constant
    const double* valueFraction;

    //- Mapped neighbour kappaEff*deltaCoeffs (kdNbr), constant
    const double* kappaDeltaNbr;

    //- Neighbour region cell of the mapped neighbour face
    const int* nbrCell;
};


//- Fluid region set-up. Phase 0 is T (phase 1, carries the latent heat),
//  phase 1 is T.<phase2>.
struct FluidEnergySetup
{
    EnergyMesh mesh;

    //- Phase heat capacities per volume, alphaRhoCp.<phase> (n)
    const double* C[2];

    //- Laplacian upper coefficients deltaCoeffs*kappaEff*magSf (nf)
    const double* lapUpper[2];

    //- Laplacian negSumDiag (n)
    const double* lapDiag[2];

    //- kappaEff*magSf of the boundary faces (nb)
    const double* lapGammaB[2];

    //- Boundary condition types (nb). Only phase 0 may be coupled.
    const EnergyBc* bc[2];

    //- Coupling of phase 0
    EnergyCoupling coupling;

    //- V*Kint and Kint, Kint = hInterface*mag(grad(alpha1)) (n)
    const double* KintV;
    const double* Kint;

    //- Cells in which a phase temperature follows the other:
    //  bit 0: alpha1 < alphaSmallT (T1 = T2), bit 1: alpha2 < alphaSmallT
    const unsigned char* fixMask;

    //- Equation relaxation factors (0: none)
    double relax[2];

    //- Lower bound of the bound fvConstraint of each phase temperature
    //  (-1e300: none)
    double lowerBound[2];

    //- Latent heat: clipped phase fraction weight (n), rhoRef, L, the
    //  central difference half-width and the fs(T) table
    const double* w;
    double rhoRef;
    double L;
    double dTslope;
    int nTable;
    const double* tableX;
    const double* tableY;
};


//- Solid region set-up
struct SolidEnergySetup
{
    EnergyMesh mesh;

    //- Density and heat capacity of the cells (n) and Cv of the boundary
    //  faces (nb)
    const double* rho;
    const double* Cv;
    const double* CvB;

    //- Laplacian of the energy correction: upper deltaCoeffs*(kappa/Cv)*magSf
    //  (nf), negSumDiag (n) and (kappa/Cv)*magSf of the boundary faces (nb)
    const double* lapCorrUpper;
    const double* lapCorrDiag;
    const double* lapCorrGammaB;

    //- Interpolated kappa of the internal faces followed by the boundary
    //  kappa (nf + nb), face areas (nf + nb) and the internal face
    //  nonOrthDeltaCoeffs (nf) for fvc::laplacian(kappa, T)
    const double* kappaF;
    const double* magSf;
    const double* nonOrthDeltaCoeffs;

    //- Temperature boundary condition types (nb)
    const EnergyBc* bc;

    EnergyCoupling coupling;

    //- Equation relaxation factor (0: none)
    double relax;
};


//- Output of the latent heat model of one T assembly
struct LatentStats
{
    double maxSolid;
    double maxLiquid;
    double Qmin;
    double Qmax;
};


//- Diagnostics of the end of a fluid predictor
struct FluidDiagnostics
{
    double T1min, T1max, T2min, T2max;

    //- A bound fvConstraint would have modified a temperature
    bool boundViolated;
};


//- Fluid fields of the filling phase on the GPU (device pointers, e.g.
//  from VoFSystem::flowFields), faces numbered as the fluid region
struct FlowFields
{
    //- alpha1 of the cells (n) and boundary faces (nb)
    const double* alpha1;
    const double* alpha1b;

    //- Phase volumetric fluxes and phi of all faces (nf + nb)
    const double* alphaPhi1;
    const double* alphaPhi2;
    const double* phi;

    //- grad(alpha1) (Gauss linear) of the cells, by component (n)
    const double* gradAlpha[3];
};


//- Fluid temperatures on the GPU (device pointers)
struct FluidTemperatures
{
    const double* T1;
    const double* T1b;
    const double* T2;
    const double* T2b;
};


//- Set-up of the filling (moving flow) mode, in which the alpha-dependent
//  coefficients are recomputed on the GPU each time step from FlowFields
//  and the energy equations include convection and the continuity error
struct FillingEnergySetup
{
    //- Fluid face areas (nf + nb) and internal face nonOrthDeltaCoeffs (nf)
    const double* magSf;
    const double* nonOrthDeltaCoeffs;

    //- Phase reference densities, heat capacities and conductivities
    double rho[2];
    double Cp[2];
    double kappa[2];

    //- alphaSmallT and hInterface of the mixture
    double alphaSmall;
    double hInterface;

    //- inletValue of the inletOutlet faces of each phase temperature (nb,
    //  may be null if there are none)
    const double* inletValue[2];

    //- Solid region coupledTemperature faces (nb of the solid): own
    //  kappaEff*deltaCoeffs and the fluid boundary face mapped to the face
    const double* solidKappaDelta;
    const int* solidNbrFace;
};


/*---------------------------------------------------------------------------*\
                   Class SolidificationSystem Declaration
\*---------------------------------------------------------------------------*/

class SolidificationSystem
{
    struct Impl;

    Impl* impl_;


public:

    SolidificationSystem
    (
        const FluidEnergySetup& fluid,
        const SolidEnergySetup& solid
    );

    SolidificationSystem(const SolidificationSystem&) = delete;

    ~SolidificationSystem();

    void operator=(const SolidificationSystem&) = delete;


    // Fields

        //- Upload the fluid phase temperatures (cells, boundary faces), the
        //  solid T and e and the coupledTemperature refValues of fluid T and
        //  solid T (nb arrays, used on coupled faces)
        void setFields
        (
            const double* T1, const double* T1b,
            const double* T2, const double* T2b,
            const double* Ts, const double* Tsb,
            const double* es, const double* esb,
            const double* refValue1, const double* refValueS
        );

        //- Download the fields set by setFields
        void getFields
        (
            double* T1, double* T1b,
            double* T2, double* T2b,
            double* Ts, double* Tsb,
            double* es, double* esb,
            double* refValue1, double* refValueS
        ) const;

        //- Set the fixedValue boundary values of fluid phase k (nb array,
        //  used on fixedValue faces)
        void setFluidBoundaryValues(const int k, const double* Tb);

        //- alpha.<phase1>.solid = w*fs(T1), alpha.<phase1>.liquid
        //  = w*(1 - fs(T1)) of the cells
        void solidFractions(double* alphaSolid, double* alphaLiquid) const;

        //- Device pointers of the fluid temperatures
        FluidTemperatures fluidTemperatures() const;


    // Filling mode

        //- Enable the filling mode
        void enableFilling(const FillingEnergySetup& setup);

        //- Enable or disable the latent heat source (default enabled)
        void setLatentHeat(const bool active);

        //- Recompute the alpha- and flux-dependent coefficients of the
        //  fluid energy equations (mixture.correct() of the
        //  thermophysicalPredictor) and of the coupledTemperature
        //  boundaries for the time step started by beginTimeStep
        void updateFlow(const FlowFields& flow);

        //- coupledTemperature data of the fluid and solid faces (nb and
        //  solid nb arrays): valueFraction and kappaDeltaNbr
        void getCoupling
        (
            double* fluidValueFraction,
            double* solidValueFraction,
            double* solidKappaDeltaNbr
        ) const;


    // Time step

        //- Start a time step: store the old-time fields and the old solid
        //  fraction of the latent heat model
        void beginTimeStep(const double deltaT);

        //- Assemble, relax and solve the equation of fluid phase k, evaluate
        //  its boundary values and check the bound constraint. For k = 0 the
        //  coupledTemperature coefficients are updated from the solid T and
        //  the latent heat is linearised (stats returned).
        Result solveFluidPhase
        (
            const int k,
            const Method method,
            const Controls& controls,
            LatentStats& stats
        );

        //- End of the fluid predictor: phase temperature fix-ups, boundary
        //  re-evaluation (coupledTemperature updated from the solid T)
        //  and min/max diagnostics
        FluidDiagnostics finishFluid();

        //- Update the coupledTemperature/mixedEnergy coefficients from the
        //  fluid T, assemble, relax and solve the solid energy equation,
        //  then T = e/Cv
        Result solveSolid(const Method method, const Controls& controls);
};


} // End namespace gpuLinearSolvers

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
