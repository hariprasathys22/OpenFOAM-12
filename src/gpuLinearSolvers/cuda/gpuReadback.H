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
    Low latency download of small device arrays, for inclusion in .cu files.

    The host waits for a blocking cudaMemcpy through the driver, which takes
    several times longer than the kernels of a Krylov iteration (about 80 us
    under WSL2). Here a kernel copies the data to page-locked host memory,
    followed by a sequence number for which the host polls.

    Like cudaMemcpy, a download completes after all previous work of the
    default stream. Not thread safe.

\*---------------------------------------------------------------------------*/

#ifndef gpuReadback_H
#define gpuReadback_H

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstring>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace gpuLinearSolvers
{
namespace
{

//- Largest download by polling, in 4-byte words
constexpr int readbackMaxWords = 2048;


//- Copy n words to page-locked host memory
__global__ void readbackKernel
(
    const int n,
    const unsigned int* __restrict__ src,
    unsigned int* __restrict__ dst
)
{
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        dst[i] = src[i];
    }

    // The data must be visible to the host before the sequence number
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0)
    {
        *const_cast<volatile unsigned int*>(dst + readbackMaxWords) =
            dst[readbackMaxWords + 1];
        __threadfence_system();
    }
}


//- Copy bytes from device memory to host memory, blocking
inline cudaError_t readback
(
    void* host,
    const void* device,
    const std::size_t bytes
)
{
    if (bytes == 0) return cudaSuccess;

    if
    (
        bytes % sizeof(unsigned int)
     || bytes > readbackMaxWords*sizeof(unsigned int)
    )
    {
        return cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost);
    }

    // The data, the sequence number of the last completed download and that
    // of the requested one. Not freed: it is used until the process exits.
    static unsigned int* buffer = nullptr;
    static unsigned int sequence = 0;

    if (!buffer)
    {
        const cudaError_t err = cudaMallocHost
        (
            &buffer, (readbackMaxWords + 2)*sizeof(unsigned int)
        );
        if (err != cudaSuccess)
        {
            buffer = nullptr;
            return err;
        }
        buffer[readbackMaxWords] = sequence;
    }

    // No download is in progress, so the device does not access the buffer
    buffer[readbackMaxWords + 1] = ++sequence;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    const int nWords = static_cast<int>(bytes/sizeof(unsigned int));

    readbackKernel<<<1, nWords <= 32 ? 32 : 256>>>
    (
        nWords, static_cast<const unsigned int*>(device), buffer
    );
    const cudaError_t launchErr = cudaGetLastError();
    if (launchErr != cudaSuccess) return launchErr;

    const volatile unsigned int* completed = buffer + readbackMaxWords;

    for (unsigned int spin = 1; *completed != sequence; spin++)
    {
        // Occasionally check for errors, after which the sequence number would
        // never arrive
        if (spin % (1u << 22) == 0)
        {
            const cudaError_t err = cudaStreamQuery(nullptr);
            if (err == cudaSuccess) break;
            if (err != cudaErrorNotReady) return err;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    std::memcpy(host, buffer, bytes);

    return cudaSuccess;
}

} // End anonymous namespace
} // End namespace gpuLinearSolvers

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
