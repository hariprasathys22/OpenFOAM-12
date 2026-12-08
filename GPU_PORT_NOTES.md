# OpenFOAM-12 GPU port: working notes

Knowledge carried over from the initial work (Ubuntu 26.04 → migrated to
Ubuntu 24.04). Read this first when continuing the GPU port.

- Repo: `hariprasathys22/OpenFOAM-12`, branch `gpu-linear-solvers`
  (commit `4aaf09f`)
- Library: [`src/gpuLinearSolvers/`](src/gpuLinearSolvers/) (user docs in its
  [`README.org`](src/gpuLinearSolvers/README.org))
- Target: `foamMultiRun` + `incompressibleFluid` module, NVIDIA RTX 5060

---

## 1. Machine and environment

| Item | Value |
|---|---|
| CPU | AMD Threadripper PRO 7985WX, 64 cores / 128 threads, 251 GB RAM |
| GPU | NVIDIA GeForce RTX 5060, 8 GB, compute capability 12.0 (`sm_120`), Windows driver 610.88 |
| WSL distro | `Ubuntu-24.04` (glibc 2.39), user `hariprasathys` |
| Compiler | GCC 13.3 (OpenFOAM uses `-std=c++14`) |
| CUDA | 13.1 at `/usr/local/cuda-13.1` (NVIDIA `wsl-ubuntu` repo package `cuda-toolkit-13-1`) |
| MPI | System Open MPI (`WM_MPLIB=SYSTEMOPENMPI`) |
| OpenFOAM build | `linux64GccDPInt32Opt` (double precision, 32-bit labels) |

The RTX 5060 is a consumer card: **FP64 throughput is ~1/64 of FP32**. Memory
bandwidth (~448 GB/s) is the real limit for sparse solvers.

### Environment files

`~/.OpenFOAM/12/prefs.sh` (uses system libraries, no ThirdParty-12 needed):

```sh
export SCOTCH_TYPE=system
export METIS_TYPE=system
export PARMETIS_TYPE=none
export ZOLTAN_TYPE=none
export ParaView_TYPE=none
```

End of `~/.bashrc`:

```sh
export PATH=/usr/local/cuda-13.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:$LD_LIBRARY_PATH
source $HOME/cuda/OpenFOAM-12/etc/bashrc
```

### System packages

```sh
sudo apt-get install build-essential flex bison cmake git wget zlib1g-dev \
  libboost-system-dev libboost-thread-dev libopenmpi-dev openmpi-bin \
  libreadline-dev libncurses-dev libxt-dev libscotch-dev libptscotch-dev \
  libmetis-dev libfl-dev python3-numpy
```

---

## 2. Building

```sh
cd $WM_PROJECT_DIR
./Allwmake -j 128 > log.Allwmake 2>&1     # full build, ~30-40 min
```

Only the GPU library:

```sh
src/gpuLinearSolvers/Allwmake              # rebuild
src/gpuLinearSolvers/Allwclean             # clean
CUDA_ARCH=sm_120 src/gpuLinearSolvers/Allwmake   # explicit arch (default: native)
```

How it is built (see [`src/gpuLinearSolvers/Allwmake`](src/gpuLinearSolvers/Allwmake)):

1. `nvcc` compiles `cuda/gpuLduSystem.cu` → `$FOAM_LIBBIN/libgpuLinearSolversCuda.so`
   (`-std=c++17 -O3 --cudart static`). wmake has no `.cu` rule, so this is done
   in the script and only rebuilt when the `.cu`/`.H` is newer than the `.so`.
2. `wmake` builds the OpenFOAM classes → `libgpuLinearSolvers.so`, linked to
   the CUDA library via `Make/options`.
3. `src/Allwmake` calls `gpuLinearSolvers/Allwmake` at the end; it is skipped
   if `nvcc` is not found.

### The glibc / CUDA `rsqrt` problem (only on Ubuntu 26.04)

glibc ≥ 2.41 declares `rsqrt`/`rsqrtf` `noexcept`, which clashes with CUDA
13.1's `crt/math_functions.h`, so nvcc can't compile `<cmath>`. `Allwmake`
test-compiles `<cmath>` and, only if that fails, builds a symlinked shadow of
the CUDA include tree with a patched header in
`platforms/$WM_OPTIONS/src/gpuLinearSolvers/cudaInclude`. **On 24.04 (glibc
2.39) it is not needed and is skipped automatically.**

---

## 3. Code architecture

```
src/gpuLinearSolvers/
├── cuda/gpuLduSystem.H        plain C++ interface (no OpenFOAM, no CUDA types)
├── cuda/gpuLduSystem.cu       all CUDA code (compiled by nvcc)
├── gpuLduSolver/              base class: controls, GPU cache, CPU fallback
├── GPUPCG/                    symmetric solver (registered in symMatrix table)
├── GPUPBiCGStab/              sym + asym solver
├── Make/{files,options}
├── Allwmake, Allwclean
└── README.org
```

### Key design decisions

- **Firewall header.** `gpuLduSystem.H` is pure C++ so OpenFOAM headers never
  go through nvcc and CUDA headers never go through OpenFOAM's
  `-Wold-style-cast` C++14 build. Keep it this way.
- **Runtime selection, no solver changes.** The classes register in
  `lduMatrix::solver` run-time tables exactly like `PCG`/`PBiCGStab`. Any
  module/solver picks them up from `fvSolution` + `libs (...)`.
- **LDU → CSR on the GPU.** `LduSystem::setAddressing` builds the CSR pattern
  on the host plus maps `diagPos`, `upperPos`, `lowerPos` (LDU index → CSR
  slot). It is cached per `lduAddressing*` (i.e. per mesh/region) in
  `gpuSystem()` in `gpuLduSolver.C`, and the addressing is compared with
  `memcmp` every solve so a changed mesh rebuilds it. Per solve only
  `diag/upper/lower` are uploaded and scattered by kernels.
- **Iterative refinement (outer loop, `LduSystem::solve`).** Always FP64:
  initial residual, OpenFOAM's normalisation factor
  `sum(|Ax − A·xRef| + |b − A·xRef|)`, convergence test against
  `tolerance`/`relTol`. Reported residuals therefore mean the same as CPU
  OpenFOAM. The correction equation is solved by `Impl::innerSolve<TA, TV>`,
  with the residual scaled to O(1) to avoid FP32 under/overflow.
- **Precision modes** (`precision` keyword):
  - `double` → `innerSolve<double,double>`
  - `mixed` (default) → `innerSolve<float,double>`: FP32 matrix +
    preconditioner, FP64 vectors.
  - `single` → `innerSolve<float,float>`: unreliable, avoid.
  - If an inner solve stalls, precision escalates single → mixed → double.
- **Row-sum preserving FP32 rounding (`toSingleKernel`).** Naively rounding
  the pressure matrix to FP32 broke its near-zero row sums and cost +50% PCG
  iterations (8829 vs 5881). Fix: round off-diagonals, recompute the diagonal
  so row sums are exact, keep the FP64 difference as `diagCorr` applied in the
  SpMV. After the fix `mixed` = `double` iteration count (5882 vs 5881).
- **Few host syncs.** Solver scalars live in a device `Scalars` struct;
  reductions use warp shuffles + one `atomicAdd` per block; tiny
  `<<<1,1>>>` kernels update α/β. One `cudaMemcpy` D2H per iteration to test
  convergence.
- **CPU fallback.** `gpuSupported()` returns false for `Pstream::parRun()` or
  any set interface (cyclic, AMI, processor…). Then `solveCpu()` builds the
  CPU `PCG`/`PBiCGStab` with DIC/DILU and warns once per solver type.
- **Hard requirements.** `static_assert` on `scalar == double` and
  `label == int` (DP, Int32 builds only).

---

## 4. Running

### foamMultiRun with a single region

`region0` is the default mesh, so any single-region tutorial runs through
`foamMultiRun` by editing `system/controlDict`:

```c++
application     foamMultiRun;      // and remove the "solver ..." entry

regionSolvers
{
    region0     incompressibleFluid;
}

libs            ("libgpuLinearSolvers.so");
```

### `system/fvSolution`

```c++
p
{
    solver          GPUPCG;
    precision       mixed;
    tolerance       1e-7;
    relTol          0.01;
    maxIter         20000;      // Jacobi PCG needs many iterations on big meshes
}
pFinal { $p; relTol 0; }

"(U|k|epsilon)"
{
    solver          GPUPBiCGStab;
    precision       mixed;
    tolerance       1e-05;
    relTol          0.1;
}
"(U|k|epsilon)Final" { $U; relTol 0; }
```

Extra controls: `innerRelTol` (default 0; 1e-3 for `single`),
`maxRefinements` (default 50). `DebugSwitches { lduMatrix 2; }` in the
controlDict prints the refinement count per solve.

### Test cases (already set up in this distro)

`~/cuda/runs/pitzDaily_x1/` (12,225 cells) and `~/cuda/runs/pitzDaily_x8/`
(782,400 cells, cell counts ×8 in x and y, fixed Δt = 1e-5, 5 steps, no
writes). Each has `base/`, `cpuRef/`, `gpuMixed/`, `gpuDouble/`.

```sh
cd ~/cuda/runs/pitzDaily_x8/gpuMixed && foamMultiRun > log.foamMultiRun 2>&1
```

The pitzDaily tutorial's mesh comes from
`$FOAM_TUTORIALS/resources/blockMesh/pitzDaily` (copy it to
`system/blockMeshDict`, or `blockMesh -dict <that file>`).

---

## 5. Results so far

| 782k cells, 5 steps (24.04) | Avg p iterations | Time |
|---|---|---|
| CPU GAMG, 1 core (tutorial default) | 46 | 121 s |
| CPU PCG + DIC, 1 core (on 26.04) | 1610 | 183 s |
| GPU `double` | 5881 | 31.0 s |
| **GPU `mixed`** | 5882 | **30.5 s** |

- 12k cells: GPU 37–39 s vs CPU 9.5 s. Too small; launch latency + one sync
  per iteration dominate.
- Accuracy: GPU vs CPU fields relative L2 ≈ 1e-3 (same spread as two CPU
  solver choices). 24.04 vs 26.04: CPU bit-identical, GPU ≈ 1e-5 (atomic
  reduction order).

### Nsight Systems profile (782k, `mixed`)

```sh
nsys profile -t cuda -o prof foamMultiRun
nsys stats -r cuda_gpu_kern_sum,cuda_api_sum prof.nsys-rep
```

- `spmvDotKernel` 50%, `pcgUpdateKernel` 37%, `pcgDirectionKernel` 9% of GPU
  time. Kernels are at roughly 87–100% of the card's memory bandwidth, so
  kernel tuning gains little.
- ~8 s of the 30 s is CPU-side matrix assembly + transfers.
- **The bottleneck is the Jacobi preconditioner**: ~5,900 PCG iterations vs
  46 for GAMG.

---

## 6. Gotchas learned

- **Use git from WSL, not Windows.** Windows git on
  `\\wsl.localhost\...` shows ~660 bogus changes (file modes 755→644 and
  symlinks). Committing those breaks every `Allwmake`/`Allrun`. Open the repo
  with VS Code's *WSL* extension ("Connect to WSL") so it uses Linux git.
  Don't paper over it with `core.filemode`/`core.autocrlf`.
- **Line endings.** Files created from Windows tools may get CRLF; convert
  with `sed -i 's/\r$//' file` before building (shell scripts fail with CRLF).
- **`foamDictionary`**: syntax is `foamDictionary -entry <key> -set <value>
  <file>`. Scoped keys containing regex names (`solvers/"(U|k|epsilon)"/x`)
  can't be addressed in nested form; edit with `sed` instead.
- **`foamMultiRun` has no `-debugSwitches` option**; use a `DebugSwitches`
  block in `controlDict`.
- **MPI under WSL2 is erratic**: 32-rank runs had random 70–170 s stalls in
  single time steps (with `--bind-to core` and `--mca btl self,sm` too).
  Don't trust MPI timings on WSL2 for benchmarks.
- **Courant number**: the ×8 mesh with Δt = 1e-5 runs at Co ≈ 11, which makes
  the CPU smoothSolver U solves heavy. Use a smaller Δt or `adjustTimeStep`
  for physically meaningful comparisons.
- **WSL + systemd**: `/tmp` written from Windows isn't visible to the distro
  in some cases; put scratch scripts in `$HOME`.
- **Don't install a Linux NVIDIA driver inside WSL**; the GPU comes from the
  Windows driver. Install only the `wsl-ubuntu` CUDA toolkit.

---

## 7. Roadmap

1. **GPU AMG preconditioner for p** (biggest win, expect 50–100× fewer
   iterations). Either:
   - write a GPU smoothed/aggregation AMG (pairwise agglomeration like
     OpenFOAM's `pairGAMGAgglomeration`, Jacobi/Chebyshev smoothers, V-cycle
     as PCG preconditioner), or
   - wrap NVIDIA AmgX as another `lduMatrix::solver` (needs AmgX built from
     source against CUDA 13.1).
   Cheaper interim options: Chebyshev polynomial or block-Jacobi/ILU(0)
   (cuSPARSE) preconditioning.
2. **Reduce host syncs**: check convergence every k iterations instead of
   every iteration; use CUDA Graphs for the iteration kernel sequence. Matters
   most for small meshes.
3. **Keep data resident**: avoid re-uploading `psi`/`source`; then move
   `incompressibleFluid` matrix assembly (`fvm::laplacian`, `fvm::div`, flux
   interpolation) to the GPU.
4. **Coupled interfaces**: handle cyclic patches on the GPU (interface
   coefficients in the SpMV) so cases like `pipeCyclic` don't fall back.
5. **Multi-GPU / MPI**: processor-boundary halo exchange in the SpMV.
6. **Regression tests**: script the pitzDaily x1/x8 comparison (field
   relative L2 vs `cpuRef`, iteration counts, timings) so every change is
   checked the same way.
