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
    gpuProcessorCommunicator

Description
    Pstream implementation of gpuLinearSolvers::Communicator for the GPU
    systems of a region (VoFSystem): global sums and maxima, and the
    exchange of the values of the processor patch faces with the neighbour
    processes.

    The processor patches are those among the GPU patches (the non-empty
    patches whose faces follow the internal faces on the GPU, in order);
    their faces are exchanged in this order. coupledFaces() returns the
    indices of these faces into the GPU boundary faces, their patch weights
    and delta vectors, as VoFSystem::setCoupled takes them.

\*---------------------------------------------------------------------------*/

#ifndef gpuProcessorCommunicator_H
#define gpuProcessorCommunicator_H

#include "gpuLduSystem.H"
#include "fvMesh.H"
#include "processorFvPatch.H"

#include <vector>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace
{

class gpuProcessorCommunicator
:
    public gpuLinearSolvers::Communicator
{
    const Foam::fvMesh& mesh_;

    //- Processor patches and the start of their faces in the exchange
    Foam::labelList patches_;
    Foam::labelList starts_;

    //- Indices into the GPU boundary faces, weights and delta vectors
    std::vector<int> faces_;
    std::vector<double> weights_;
    std::vector<double> delta_;


public:

    //- Construct from the mesh and its GPU patches
    gpuProcessorCommunicator
    (
        const Foam::fvMesh& mesh,
        const Foam::labelList& gpuPatches
    )
    :
        mesh_(mesh),
        starts_(1, 0)
    {
        using namespace Foam;

        label offset = 0;

        forAll(gpuPatches, i)
        {
            const fvPatch& fp = mesh.boundary()[gpuPatches[i]];

            if (isA<processorFvPatch>(fp))
            {
                patches_.append(gpuPatches[i]);
                starts_.append(starts_.last() + fp.size());

                const scalarField& w = mesh.weights().boundaryField()[fp.index()];
                const vectorField d(fp.delta());

                forAll(fp, facei)
                {
                    faces_.push_back(offset + facei);
                    weights_.push_back(w[facei]);
                    for (direction j = 0; j < 3; j++)
                    {
                        delta_.push_back(d[facei][j]);
                    }
                }
            }

            offset += fp.size();
        }
    }


    // Member Functions

        int nCoupled() const
        {
            return faces_.size();
        }

        const int* faces() const
        {
            return faces_.data();
        }

        const double* weights() const
        {
            return weights_.data();
        }

        const double* delta() const
        {
            return delta_.data();
        }

        virtual void sum(double* values, const int n) const
        {
            for (int i = 0; i < n; i++)
            {
                Foam::reduce
                (
                    values[i],
                    Foam::sumOp<Foam::scalar>(),
                    Foam::Pstream::msgType(),
                    mesh_.comm()
                );
            }
        }

        virtual void max(double* values, const int n) const
        {
            for (int i = 0; i < n; i++)
            {
                Foam::reduce
                (
                    values[i],
                    Foam::maxOp<Foam::scalar>(),
                    Foam::Pstream::msgType(),
                    mesh_.comm()
                );
            }
        }

        //- As the stage 1 solver communicator: non-blocking sends and
        //  receives of all patches, wait, then copy the received values
        virtual void exchange(const double* send, double* receive) const
        {
            using namespace Foam;

            const Pstream::commsTypes commsType =
                Pstream::commsTypes::nonBlocking;

            forAll(patches_, i)
            {
                const processorFvPatch& pp =
                    refCast<const processorFvPatch>
                    (
                        mesh_.boundary()[patches_[i]]
                    );

                pp.send
                (
                    commsType,
                    UList<scalar>
                    (
                        const_cast<double*>(send) + starts_[i],
                        starts_[i + 1] - starts_[i]
                    )
                );
            }

            UPstream::waitRequests();

            forAll(patches_, i)
            {
                const processorFvPatch& pp =
                    refCast<const processorFvPatch>
                    (
                        mesh_.boundary()[patches_[i]]
                    );

                UList<scalar> r
                (
                    receive + starts_[i],
                    starts_[i + 1] - starts_[i]
                );
                pp.receive(commsType, r);
            }
        }
};

} // End anonymous namespace

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
