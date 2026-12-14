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

Namespace
    gpuLinearSolvers

Description
    Plain C++ interface to the CUDA implementation of the GPU linear solvers.

    This header is deliberately free of OpenFOAM and CUDA types so that it can
    be included both by the nvcc-compiled CUDA library and the g++-compiled
    OpenFOAM solver classes.

    An LduSystem holds a CSR copy of an LDU matrix on the GPU. The sparsity
    pattern is cached and only rebuilt when the LDU addressing changes.

    Solution uses iterative refinement: the residual, normalisation factor and
    convergence checks are evaluated in double precision on the GPU, while the
    correction equation is solved with a Jacobi-, Chebyshev- or
    AMG-preconditioned Krylov method in full, mixed (single precision matrix)
    or single precision.

    Distributed (MPI) systems: the caller provides a Communicator for the
    global sums and the exchange of the processor interface values, and the
    interface face cells and coefficients. The interface coefficients enter
    the Krylov matrix as ghost columns holding the neighbour values (OpenFOAM
    updateMatrixInterfaces: result -= coeffs*psiNeighbour); the Chebyshev and
    AMG preconditioners act on the local matrix of each process (block
    Jacobi). All processes must call solve collectively.

    All errors are reported by throwing std::runtime_error.

SourceFiles
    gpuLduSystem.cu

\*---------------------------------------------------------------------------*/

#ifndef gpuLduSystem_H
#define gpuLduSystem_H

#include <string>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace gpuLinearSolvers
{

//- Krylov method used for the correction equation
enum class Method
{
    PCG,
    PBiCGStab
};


//- Precision of the correction (inner) solve. The residual, normalisation
//  and convergence checks are always double precision.
enum class Precision
{
    //- Double precision matrix and vectors
    full,

    //- Single precision matrix and preconditioner, double precision vectors:
    //  reduces memory traffic while retaining double precision Krylov
    //  convergence
    mixed,

    //- Single precision matrix and vectors
    single
};


//- Preconditioner of the correction solve
enum class Preconditioner
{
    //- Diagonal (Jacobi) preconditioning
    Jacobi,

    //- Chebyshev polynomial of the Jacobi-scaled matrix D^-1 A over the
    //  eigenvalue interval [lambdaMax/chebyshevRatio, lambdaMax], with
    //  lambdaMax the Gershgorin bound. Symmetric positive definite matrices
    //  (PCG) only. Each application costs chebyshevDegree - 1 matrix-vector
    //  products.
    Chebyshev,

    //- Aggregation AMG V-cycle: pairwise aggregation (as OpenFOAM's
    //  pairGAMGAgglomeration, built once per addressing), Galerkin coarse
    //  matrices updated on the GPU for every matrix, Chebyshev smoothing and
    //  a dense direct solve on the coarsest level. Symmetric positive
    //  definite matrices (PCG) only.
    AMG
};


//- Solver controls
struct Controls
{
    int maxIter;
    int minIter;
    double tolerance;
    double relTol;

    //- Relative L1 residual reduction requested from each inner solve
    double innerRelTol;

    //- Maximum number of iterative refinement (outer) steps
    int maxRefinements;

    //- Precision of the correction solve
    Precision precision;

    //- Preconditioner of the correction solve
    Preconditioner preconditioner;

    //- Degree of the Chebyshev polynomial (>= 1)
    int chebyshevDegree;

    //- Ratio of the largest to the smallest eigenvalue targeted by the
    //  Chebyshev polynomial (> 1)
    double chebyshevRatio;

    //- Degree of the AMG Chebyshev smoother (>= 1)
    int amgSmootherDegree;

    //- Eigenvalue ratio of the AMG Chebyshev smoother interval (> 1)
    double amgSmootherRatio;

    //- Maximum number of cells of the coarsest AMG level, which is inverted
    //  densely on the host for every matrix (1 .. 1024)
    int amgCoarsestSize;

    //- Number of pairwise aggregation passes per AMG level
    int amgPairPasses;
};


//- Solver result, residuals normalised as in OpenFOAM
struct Result
{
    double initialResidual;
    double finalResidual;
    int nIterations;
    int nRefinements;
    bool converged;
};


/*---------------------------------------------------------------------------*\
                       Class Communicator Declaration
\*---------------------------------------------------------------------------*/

//- Interprocess communication of a distributed LduSystem, implemented by the
//  caller (e.g. with OpenFOAM's Pstream)
class Communicator
{
public:

    virtual ~Communicator()
    {}

    //- Sum the n values over all processes, in place
    virtual void sum(double* values, const int n) const = 0;

    //- Maximum of the n values over all processes, in place
    virtual void max(double* values, const int n) const = 0;

    //- Send the values of the interface face cells (in the order given to
    //  setInterfaces) and receive the neighbour values of the same faces
    virtual void exchange(const double* send, double* receive) const = 0;
};


/*---------------------------------------------------------------------------*\
                         Class LduSystem Declaration
\*---------------------------------------------------------------------------*/

class LduSystem
{
    struct Impl;

    Impl* impl_;


public:

    LduSystem();

    LduSystem(const LduSystem&) = delete;

    ~LduSystem();

    void operator=(const LduSystem&) = delete;


    //- Set the LDU addressing, rebuilding the CSR pattern only if changed
    void setAddressing
    (
        const int nCells,
        const int nFaces,
        const int* lowerAddr,
        const int* upperAddr
    );

    //- Set the processor interfaces after setAddressing: the cells of the
    //  nInterfaceFaces interface faces and the communicator, or none
    //  (nInterfaceFaces 0 and comm null) for a serial system. The pattern is
    //  rebuilt only if the face cells change.
    void setInterfaces
    (
        const int nInterfaceFaces,
        const int* faceCells,
        const Communicator* comm
    );

    //- Upload the matrix coefficients. lower may be null if symmetric.
    //  If onDevice the arrays are device pointers, otherwise host arrays.
    void setCoeffs
    (
        const double* diag,
        const double* upper,
        const double* lower,
        const bool onDevice = false
    );

    //- Upload the interface coefficients (OpenFOAM interfaceBouCoeffs) of
    //  the interface faces, after setCoeffs
    void setInterfaceCoeffs(const double* coeffs, const bool onDevice = false);

    //- Solve A x = b. x holds the initial guess on entry.
    //  If onDevice x and b are device pointers, otherwise host arrays.
    Result solve
    (
        const Method method,
        double* x,
        const double* b,
        const Controls& controls,
        const bool onDevice = false
    );
};


//- Description of the active CUDA device
std::string deviceDescription();

//- Select the CUDA device index modulo the number of devices (e.g. the
//  local MPI rank); returns the device used
int setDevice(const int index);


} // End namespace gpuLinearSolvers

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
