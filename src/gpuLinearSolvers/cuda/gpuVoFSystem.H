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
    gpuLinearSolvers::VoFSystem

Description
    Plain C++ interface to the GPU implementation of the two-phase VoF
    operators of the filling phase (incompressibleVoFEnergy, Phase 1).
    The mesh geometry and the fields are held on the GPU; every operator
    follows the corresponding OpenFOAM code in the same order of floating
    point operations so that the results agree to round-off:

      - interface properties (interfaceProperties::calculateK):
        grad(alpha) (Gauss linear, gaussGrad boundary correction), the face
        unit normal flux nHatf and the curvature K = -div(nHatf)
      - surfaceTensionForce = interpolate(sigma*K)*snGrad(alpha)
      - the compressive alpha flux
        fvc::flux(phi, alpha, Gauss interfaceCompression vanLeer cAlpha)
      - the alpha time step of twoPhaseSolver::alphaSolve with MULESCorr:
        implicit upwind predictor and the limited MULES corrections
      - the mixture viscosity, rhoPhi and the relaxed momentum matrix
        (VoFSolver::momentumPredictor) of the laminar incompressible
        mixture: Euler ddt(rho, U), Gauss linearUpwind grad(U)
        div(rhoPhi, U), Stokes divDevTau(rho, U) with Gauss linear
        uncorrected laplacian, and its A() and H()

    Faces are numbered internal faces first, followed by the faces of all
    non-empty patches. Vectors are passed as interleaved (x y z) triplets.

    Parallel runs: the faces of the processor patches are boundary faces
    declared with setCoupled. As in OpenFOAM their boundary values are the
    neighbour cell values, refreshed by an exchange through the
    Communicator wherever OpenFOAM evaluates the processor patch fields,
    and every operator uses OpenFOAM's coupled patch expressions on them
    (w*vP + (1 - w)*vN interpolation, processor interface coefficients of
    the alpha and p_rgh equations, the MULES limiter across the patches).
    Reductions (Courant numbers, flow rate) are global.

    All errors are reported by throwing std::runtime_error.

SourceFiles
    gpuVoFSystem.cu

\*---------------------------------------------------------------------------*/

#ifndef gpuVoFSystem_H
#define gpuVoFSystem_H

#include "gpuLduSystem.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace gpuLinearSolvers
{

//- Boundary condition of a boundary face of a VoF scalar field
enum class VoFBc : int
{
    //- fixedValue: snGrad = deltaCoeffs*(value - internal)
    fixedValue = 0,

    //- zeroGradient: snGrad = 0, value = internal
    zeroGradient = 1,

    //- mixed (e.g. inletOutlet):
    //  snGrad = valueFraction*(refValue - internal)*deltaCoeffs
    //         + (1 - valueFraction)*refGrad
    mixed = 2,

    //- processor: the value is the neighbour cell value (the faces given
    //  to setCoupled; their type is set automatically)
    coupled = 3
};


//- Boundary condition of a boundary face of p_rgh
enum class VoFPressureBc : int
{
    //- fixedFluxPressure: gradient set by constrainPressure
    fixedFluxPressure = 0,

    //- prghTotalPressure (incompressible, psi none):
    //  p0 - 0.5*rho*neg(phi)*magSqr(U) - rho*ghf
    prghTotalPressure = 1,

    //- fixedValue (value set with setPrgh)
    fixedValue = 2,

    //- zeroGradient
    zeroGradient = 3,

    //- processor (the faces given to setCoupled; set automatically)
    coupled = 4
};


//- Mesh geometry of a VoF region (host arrays, copied)
struct VoFMesh
{
    int nCells;
    int nInternalFaces;
    int nBoundaryFaces;

    //- Owner and neighbour cells of the internal faces
    const int* owner;
    const int* neighbour;

    //- Cells adjacent to the boundary faces
    const int* boundaryCells;

    //- Cell volumes and centres
    const double* V;
    const double* C;

    //- Face centres of all faces
    const double* Cf;

    //- Face area vectors and magnitudes of all faces
    const double* Sf;
    const double* magSf;

    //- Linear interpolation weights of the internal faces
    const double* weights;

    //- nonOrthDeltaCoeffs of all faces (uncorrected snGrad and Laplacian)
    const double* nonOrthDeltaCoeffs;

    //- fvPatch::deltaCoeffs of the boundary faces (patch field snGrad)
    const double* boundaryDeltaCoeffs;

    //- inv(surfaceSum(Sf/magSf*Sf)) of the cells (fvc::reconstruct),
    //  9 components per cell
    const double* reconstructInv;
};


/*---------------------------------------------------------------------------*\
                          Class VoFSystem Declaration
\*---------------------------------------------------------------------------*/

class VoFSystem
{
    struct Impl;

    Impl* impl_;


public:

    explicit VoFSystem(const VoFMesh& mesh);

    VoFSystem(const VoFSystem&) = delete;

    ~VoFSystem();

    void operator=(const VoFSystem&) = delete;


    // Parallel

        //- Declare the processor patch faces: their indices into the
        //  boundary faces (increasing; the order of the Communicator
        //  exchange), their patch weights and patch delta vectors
        //  (fvPatch::delta(), interleaved) and the communicator, which must
        //  outlive the VoFSystem. Call once, before setting fields and
        //  boundary conditions: the boundary condition types of these faces
        //  are coupled.
        void setCoupled
        (
            const int nCoupled,
            const int* faces,
            const double* weights,
            const double* delta,
            const Communicator* comm
        );


    // Fields

        //- Upload alpha1 of the cells and of the boundary faces
        void setAlpha(const double* alpha, const double* alphab);

        //- Set the boundary condition types of alpha1 (nBoundaryFaces) and,
        //  for the mixed faces, valueFraction, refValue and refGrad (may be
        //  null if there are none)
        void setAlphaBoundary
        (
            const VoFBc* types,
            const double* valueFraction,
            const double* refValue,
            const double* refGrad
        );

        //- Upload the volumetric flux phi of all faces
        void setPhi(const double* phi);


    // Interface properties

        //- interfaceProperties::correct(): grad(alpha), nHatf and K
        void correctInterface(const double deltaN);

        //- interpolate(sigma*K)*snGrad(alpha1) of all faces
        void surfaceTensionForce(const double sigma);


    // Alpha transport

        //- phi*interpolate(alpha) with the interfaceCompression scheme
        //  (vanLeer, cAlpha) of all faces
        void alphaFlux(const double cAlpha);

        //- Set the values of the fixedValue faces of alpha1 for the current
        //  time (nBoundaryFaces values; only the fixedValue faces are used)
        void setAlphaFixedValues(const double* alphab);

        //- Store alpha1 as the old-time value (start of a time step)
        void storeAlphaOld();

        //- twoPhaseSolver::alphaSolve with MULESCorr, Euler and no sources:
        //  implicit upwind predictor, then nAlphaCorr MULES corrections of
        //  the interfaceCompression flux limited with nLimiterIter
        //  iterations, updating alpha1, alpha2, alphaPhi1, alphaPhi2 and the
        //  interface. The mixed faces of alpha1 are inletOutlet.
        //  Returns the result of the predictor solve.
        Result alphaPredictor
        (
            const double deltaT,
            const double cAlpha,
            const double deltaN,
            const int nAlphaCorr,
            const int nLimiterIter,
            const Controls& predictorControls
        );

        //- Set alphaPhi1 of all faces and alphaPhi2 = phi - alphaPhi1
        void setAlphaPhi1(const double* alphaPhi1);


    // Mixture

        //- incompressibleThermalTwoPhaseVoFMixture viscosity of the cells and
        //  boundary faces: nu = mu/(a*rho1 + (1 - a)*rho2),
        //  mu = a*rho1*nu1 + (1 - a)*rho2*nu2, a = alpha1 limited to [0, 1]
        void mixtureViscosity
        (
            const double rho1,
            const double nu1,
            const double rho2,
            const double nu2
        );

        //- rhoPhi = alphaPhi1*rho1 + alphaPhi2*rho2
        void rhoPhi(const double rho1, const double rho2);

        //- Upload the mixture density of the cells and boundary faces
        void setRho(const double* rho, const double* rhob);

        //- Upload the old-time mixture density of the cells
        void setRhoOld(const double* rho0);

        //- Set the density model of phase k (0: alpha1 phase): a rho(T)
        //  table (Function1 table, linear, clamped; nTable > 0) or
        //  rho*(1 - beta*(T - TRef))
        void setDensityModel
        (
            const int k,
            const double rho,
            const double beta,
            const double TRef,
            const int nTable,
            const double* tableT,
            const double* tableRho
        );

        //- incompressibleThermalTwoPhaseVoFMixture::correct() density of the
        //  cells and boundary faces from the phase temperatures (device
        //  pointers): alpha1*rho1(T1) + alpha2*rho2(T2), or with the
        //  reference densities if neither phase depends on T
        void mixtureDensity
        (
            const double* T1,
            const double* T1b,
            const double* T2,
            const double* T2b
        );

        //- Device pointers of alpha1, the phase fluxes, phi and grad(alpha1)
        //  for the energy equations: alpha1, alpha1b, alphaPhi1, alphaPhi2,
        //  phi, gradAlpha x, y, z
        void flowFields(const double* ptrs[8]) const;

        //- Store the current rho as the old-time rho (the lazily created
        //  rho.oldTime() of the first time step)
        void storeRhoOld();

        //- Set phi, alphaPhi1, alphaPhi2 and rhoPhi to zero (frozen flow)
        void zeroFluxes();

        //- Courant numbers of fluidSolver::correctCoNum and
        //  twoPhaseVoFSolver::correctCoNum without the factor 0.5*deltaT:
        //  max and mean (sum/sum) of surfaceSum(mag(phi))/V and of the same
        //  times nearInterface. The means are for reporting only.
        void courantNumbers
        (
            double& CoMax,
            double& CoMean,
            double& alphaCoMax,
            double& alphaCoMean
        ) const;


    // Momentum

        //- Upload U of the cells and boundary faces
        void setU(const double* U, const double* Ub);

        //- Upload the old-time U of the cells
        void setUOld(const double* U0);

        //- Store U and rho as the old-time values
        void storeMomentumOld();

        //- Set the boundary condition types of U (fixedValue or
        //  zeroGradient)
        void setUBoundary(const VoFBc* types);

        //- Assemble the momentum matrix
        //      ddt(rho, U) + div(rhoPhi, U) + divDevTau(rho, U)
        //  relax it by relaxationFactor and evaluate A() and H()
        void momentumMatrix
        (
            const double deltaT,
            const double relaxationFactor
        );

        //- Set the U values of the flowRateInletVelocity faces
        //  [start, start + size) of the boundary faces for the mass flow
        //  rate: -flowRate/sum(rho*magSf)*nf
        void updateFlowRateInlet
        (
            const int start,
            const int size,
            const double flowRate
        );


    // Pressure

        //- Upload buoyancy gh of the cells and boundary faces and ghf of all
        //  faces
        void setBuoyancy
        (
            const double* gh,
            const double* ghb,
            const double* ghf
        );

        //- Upload p_rgh of the cells and boundary faces
        void setPrgh(const double* p_rgh, const double* p_rghb);

        //- Set the boundary condition types of p_rgh and p0 of the
        //  prghTotalPressure faces (nBoundaryFaces, may be null if none)
        void setPrghBoundary(const VoFPressureBc* types, const double* p0);

        //- Upload the old-time phi of all faces
        void setPhiOld(const double* phi0);

        //- twoPhaseSolver::incompressiblePressureCorrector (static mesh, no
        //  reference, no field relaxation): nCorr correctors of p_rgh,
        //  updating phi, U, p_rgh and p. The last corrector uses
        //  finalControls if finalIter. results holds nCorr entries.
        void pressureCorrector
        (
            const double deltaT,
            const double sigma,
            const int nCorr,
            const Controls& controls,
            const Controls& finalControls,
            const bool finalIter,
            Result* results
        );


    // Results (host arrays)

        void getGradAlpha(double* gradAlpha) const;

        void getNHatf(double* nHatf) const;

        void getK(double* K) const;

        void getSurfaceTensionForce(double* stf) const;

        void getAlphaPhi(double* alphaPhi) const;

        //- alpha1 of the cells and boundary faces
        void getAlpha(double* alpha, double* alphab) const;

        //- alphaPhi1 of all faces after alphaPredictor
        void getAlphaPhi1(double* alphaPhi1) const;

        //- Mixture viscosity of the cells and boundary faces
        void getNu(double* nu, double* nub) const;

        //- rhoPhi of all faces
        void getRhoPhi(double* rhoPhi) const;

        //- Mixture density of the cells and boundary faces
        void getRho(double* rho, double* rhob) const;

        //- grad(U) of the cells (9 components per cell, OpenFOAM order)
        void getGradU(double* gradU) const;

        //- The relaxed momentum matrix: diag, upper, lower (internal faces)
        //  and source of the cells, internalCoeffs and boundaryCoeffs of
        //  the boundary faces (vectors interleaved)
        void getMomentumMatrix
        (
            double* diag,
            double* upper,
            double* lower,
            double* source,
            double* internalCoeffs,
            double* boundaryCoeffs
        ) const;

        //- A() and H() of the momentum matrix of the cells
        void getAH(double* A, double* H) const;

        //- U of the cells and boundary faces
        void getU(double* U, double* Ub) const;

        //- phi of all faces
        void getPhi(double* phi) const;

        //- p_rgh and p of the cells and boundary faces
        void getPressure
        (
            double* p_rgh,
            double* p_rghb,
            double* p,
            double* pb
        ) const;
};


} // End namespace gpuLinearSolvers

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
