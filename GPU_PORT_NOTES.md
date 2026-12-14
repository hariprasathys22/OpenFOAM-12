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
├── cuda/gpuLduSystem.cu       linear solvers (CUDA, compiled by nvcc)
├── cuda/gpuPisoSystem.H       plain C++ interface of the GPU PISO algorithm
├── cuda/gpuPisoSystem.cu      GPU mesh/fields + icoFoam matrix assembly
├── gpuSolverControls/         reads fvSolution GPU controls (shared)
├── gpuLduSolver/              base class: GPU cache, CPU fallback
├── GPUPCG/                    symmetric solver (registered in symMatrix table)
├── GPUPBiCGStab/              sym + asym solver
├── applications/gpuIcoFoam/   full-GPU icoFoam (built by Allwmake after lib)
├── test/gpuRegression         pitzDaily x1/x8 solver regression
├── test/gpuIcoFoamTest        icoFoam vs gpuIcoFoam round-off check
├── Make/{files,options}
├── Allwmake, Allwclean
└── README.org
```

Both `.cu` files go into `libgpuLinearSolversCuda.so` (one nvcc command,
rebuilt when any `cuda/*` file is newer). `gpuIcoFoam` lives under the
library, not `applications/legacy`, because `wmake -all legacy` would try to
build it on machines without CUDA.

### gpuIcoFoam design (template for the VoF port)

- **Geometry from OpenFOAM, uploaded once**: V, Sf, magSf, weights,
  (nonOrth)deltaCoeffs, nonOrthCorrectionVectors, patch deltaCoeffs. Faces
  numbered internal first, then all non-empty patch faces concatenated.
- **Cell-face CSR gather** (`cellFacePtr/cellFace`, code `f` = owner or
  boundary, `~f` = neighbour): every per-cell sum (negSumDiag, H, grad,
  surfaceIntegrate, boundary diag/source) loops over the cell's faces in a
  fixed order → deterministic, no atomics.
- **Every kernel mirrors one OpenFOAM function**, same operation order
  (e.g. interpolation `w*(vP - vN) + vN`, ddtCorr coefficient
  `1 - min(|phiCorr|/(|phi0| + small), 1)`). Result: icoFoam vs gpuIcoFoam
  differ by 1e-11 (cavity) / 1e-12–1e-15 (elbow) with identical iteration
  counts, i.e. round-off.
- **U as 3 component arrays**, U matrix coefficients shared; boundary
  internalCoeffs stored as one scalar (same for all components for the
  supported BCs).
- **LduSystem device API** (`setCoeffs(..., onDevice)`, `solve(...,
  onDevice)`): matrices built on the GPU go straight into the solver.
- **Strict start-up checks**: unsupported schemes/BCs/parallel/moving mesh
  are fatal errors naming the offending entry (no silent wrong answers).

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
  `<<<1,1>>>` kernels update α/β. One small download per iteration to test
  convergence, before the preconditioner so that no V-cycle is wasted.
- **Fast readback** (`cuda/gpuReadback.H`). Under WSL2 a blocking D2H
  `cudaMemcpy` (pageable, pinned or async + wait) costs ~80 µs per call; a
  kernel writing to pinned memory that the host polls costs ~23 µs. Used for
  all downloads ≤ 8 KB.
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
    gpuPreconditioner AMG;      // the GPUPCG default (since 8 Dec); see section 5
    tolerance       1e-7;
    relTol          0.01;
    maxIter         20000;      // only needed with Jacobi/Chebyshev on big meshes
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
`maxRefinements` (default 50), `gpuPreconditioner`
(`Jacobi`/`Chebyshev`/`AMG`; default `AMG` for GPUPCG, `Jacobi` for
GPUPBiCGStab, which supports only Jacobi), `chebyshevDegree` (4),
`chebyshevRatio` (30), `amgSmootherDegree` (2), `amgSmootherRatio` (10),
`amgCoarsestSize` (64, max 1024), `amgPairPasses` (2).
`DebugSwitches { lduMatrix 2; }` in the
controlDict prints the refinement count per solve.

### Test cases (already set up in this distro)

**Use the regression script** (builds the cases from the tutorial, caches the
mesh, reuses finished runs, prints a table with time, p iterations and field
relative L2 vs the CPU reference):

```sh
src/gpuLinearSolvers/test/gpuRegression -help
src/gpuLinearSolvers/test/gpuRegression                  # x1 + x8, default variants
src/gpuLinearSolvers/test/gpuRegression -mesh x8 gpuChebyshev \
    cheb8="precision mixed; gpuPreconditioner Chebyshev; chebyshevDegree 8;"
```

Runs go to `~/cuda/runs/regression/pitzDaily_{x1,x8}/<variant>`, table in
`summary`. x1: 12,225 cells to t = 0.05 (adjustable Δt). x8: 782,400 cells,
**5 fixed steps of Δt = 1e-6** (max Co ≈ 1.4).

Older hand-made cases: `~/cuda/runs/pitzDaily_x1/` and
`~/cuda/runs/pitzDaily_x8/` (Δt = 1e-5, 5 steps, no writes). Each has
`base/`, `cpuRef/`, `gpuMixed/`, `gpuDouble/`. **The old x8 setup is
unstable**: max Co goes 0.25 → 11 → 114 → 239 over the 5 steps, so its
fields can't be compared (kept for timing history in
`~/cuda/runs/regression/pitzDaily_x8_dt1e-5_unstable`).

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

### Chebyshev preconditioner (`gpuPreconditioner Chebyshev`)

Polynomial in D⁻¹A over [λmax/`chebyshevRatio`, λmax], λmax = Gershgorin
bound (one GPU reduction per new matrix). Fused kernel per degree:
SpMV + residual + Chebyshev update + (last step) r·z. Uses the PCG `y`/`t`
work vectors. GPUPCG only (fatal error for GPUPBiCGStab). Default stays
`Jacobi`; defaults when enabled: degree 4, ratio 30.

Regression results (`gpuRegression`, all `precision mixed`):

| x1 (12k), t = 0.05 | avg p it | time |
|---|---|---|
| CPU GAMG (ref) | 10.6 | 8.6 s |
| GPU Jacobi | 693 | 40.6 s |
| GPU Chebyshev deg 2 | 345 | 21.4 s |
| **GPU Chebyshev deg 4** | 180 | **14.0 s** |
| GPU Chebyshev deg 8 | 105 | 10.8 s |

| x8 (782k), 5 × Δt 1e-6 | avg p it | time |
|---|---|---|
| CPU GAMG (ref) | 41.8 | 45.8 s |
| CPU PCG + DIC | 1643 | 178.7 s |
| GPU Jacobi (double / mixed) | 5803 | 29.6 / 30.4 s |
| **GPU Chebyshev deg 4** (ratio 30) | 1546 | **21.9 s** |
| GPU Chebyshev deg 4, ratio 10 / 100 | 1737 / 1469 | 24.1 / 21.3 s |
| GPU Chebyshev deg 8 / 16 | 909 / 607 | 23.5 / 27.7 s |

- Small meshes gain most (fewer outer iterations = fewer host syncs).
- On x8 degree 4 is the sweet spot: higher degrees cut iterations but add
  SpMVs. ~8 s of the x8 time is still assembly + transfers.
- Accuracy (x8): all GPU variants agree to 3 digits. p differs from GAMG by
  13.9% L2, **but CPU PCG+DIC differs from GAMG by the same 13.9%**: it is the
  sensitivity of the impulsive start to the solver/tolerances, not a GPU
  error. GPU vs CPU PCG: p 2.7%, U 0.3%.

### AMG preconditioner (`gpuPreconditioner AMG`)

Unsmoothed-aggregation AMG V-cycle as the PCG preconditioner, all in
`gpuLduSystem.cu`:

- **Setup (host, once per `lduAddressing`)**: `pairAggregate` = OpenFOAM's
  pairGAMG rule (pair with the strongest free neighbour, else join the
  strongest neighbour's aggregate) on weights |aᵢⱼ| of the *first* matrix.
  `amgPairPasses` (2) passes per level (≈4 cells/aggregate), until
  ≤ `amgCoarsestSize` (64) cells, or stop if a level coarsens < 20%.
  `coarsen` builds the coarse CSR pattern, the Galerkin map (coarse entry ←
  list of fine CSR entries) and aggregate member lists. All uploaded once.
- **Per matrix (GPU)**: coarse values = `gatherSumKernel` over the Galerkin
  map (deterministic, no atomics), `updateLevelKernel` (inverse diagonal, same
  row-sum preserving FP32 copy as the fine level, Gershgorin bound; one
  download for all levels). The coarsest matrix is downloaded, inverted
  by Gauss-Jordan on the host (`invertDense`) and uploaded (FP64 + FP32).
- **V-cycle**: Chebyshev pre-smoothing from 0 (degree `amgSmootherDegree`,
  interval [λ/`amgSmootherRatio`, λ]), residual, restriction = gather over
  aggregate members, recurse, prolongation = `x += xc[agg]`, residual,
  Chebyshev post-smoothing from x (`chebyshevInitFromKernel`). Coarsest:
  dense mat-vec. Same polynomial pre/post + exact coarse solve → symmetric,
  valid for CG. Then `dotKernel` for r·z.
  With the default degree 2 the operations are combined (`combinedCycle`), and
  the levels ≤ 2048 cells run in one kernel (`tailKernel`). With `mixed` the
  V-cycle is FP32 inside the FP64 PCG (same iteration counts; FP64 throughput
  is the limit of `tailKernel` on GeForce GPUs).
- Validation: `amgCoarsestSize` ≤ 1024 (host dense inverse is O(n³) per
  matrix); Chebyshev/AMG with GPUPBiCGStab is a fatal error.

Results (`gpuRegression`, mixed precision):

| Case | CPU GAMG | GPU Jacobi | GPU Chebyshev | **GPU AMG** |
|---|---|---|---|---|
| x1 avg p it / time | 10.6 / 8.6 s | 693 / 40.6 s | 180 / 14.0 s | **27.2 / 9.2 s** |
| x8 avg p it / time | 41.8 / 45.8 s | 5803 / 30.4 s | 1546 / 21.9 s | **89 / 9.7 s** |

- Accuracy unchanged (x8 L2 vs GAMG: p 0.134, U 0.003, same as other
  variants). `double` and `single` AMG give the same iterations as `mixed`.
- Closed domain check (cavity 200×200, all walls + pRefCell, `foamRun`):
  26.6 avg p it vs 9.1 GAMG, 3.6 s vs 4.0 s, p L2 vs CPU 2e-3, U 2e-4.
- x8 sweep (all 9.3–11.1 s, so defaults kept): degree 1/2/3/4 → 116/89/78/72
  iterations; ratio 4/10/30 → 92/89/89; passes 1/2/3 → 76/89/96 (3 passes
  fastest, 9.3 s); coarsest 16/64/256 → 94/89/78 (both slower).
- **nsys (x8 AMG, 5 steps)**: GPU kernels total only ~1.3 s
  (`chebyshevStepKernel` 34%, `residualVecKernel` 26%, PCG SpMV 11%);
  ~0.4 s in 57k kernel launches. Steady state ≈1.1 s/step vs ≈7.5 s/step
  for CPU GAMG; **the p solve is no longer the bottleneck — CPU assembly and
  transfers (~0.9 s/step) are.** First step includes startup + AMG build
  (~0.6 s).

### gpuIcoFoam (full GPU icoFoam)

Validation (`test/gpuIcoFoamTest`, both apps with the same GPU solvers,
tolerance 1e-10, writePrecision 17): cavity U 1.5e-12, p 2.1e-11, phi
1.6e-12; elbow (non-orthogonal, corrected) U 4.7e-15, p 1.7e-12, phi 3.3e-15
— round-off. Identical p iteration counts on elbow (26220).

Cavity 1000×1000 (1M cells), nu 1e-4 (Re 1000), Δt 5e-5 (Co 0.45), 20 steps:

| Solver | ms/step | avg p it |
|---|---|---|
| icoFoam PCG+DIC (1 core) | 33,400 | 919 |
| icoFoam GAMG (1 core) | 5,900 | 22.6 |
| icoFoam + GPUPCG/GPUPBiCGStab | 940 | 110 |
| **gpuIcoFoam** | **590** | 108 |

nsys: GPU assembly ≈ 5 ms/step (1% of GPU time); linear solvers 99%;
~15k kernel launches/step. Next levers are solver-side: AMG iteration count
(108 vs GAMG 22.6) and launch/sync overhead (CUDA Graphs).

Note: the first 1M-cavity attempt (nu 0.01, Δt 1e-4, diffusion number 100)
diverged for **all** solvers including CPU (smoothSolver U hit maxIter);
use a physically sensible setup for benchmarks.

### Customer casting case (NovaDesign `cases/flow/simulation`)

foamMultiRun: `demonf1` = custom `incompressibleVoFEnergy` (metal/air VoF,
MULES + interfaceCompression vanLeer, surface tension, p_rgh, T and T.air,
custom `tabulatedSolidificationMelting` fvModel, laminar), `mold` = `solid`
(e), coupled by `coupledTemperature`. Mesh 3,172 + 8,638 cells, run with
**62 MPI ranks** on blueCFD (Windows, MinGW) → 4,095 steps in ~33 min,
430–500 ms/step even when every solve takes 1 iteration (cooling phase):
MPI overhead (~50 cells/rank) + ASCII writes every 0.1 s (~640k files). The
GPU cannot help at this size; run on 1–4 cores with binary writes first.
Source of the two custom pieces was not in the case folder.

### Casting on the GPU: demo-2 (NovaDesign, 72,526 metal/air + 116,709 mould cells)

Same case on one CPU core (`foamMultiRun`) and on the RTX 5060, the
original tolerances (`p_rgh` GAMG 1e-7/relTol 0.05, `T` 1e-7/relTol 0.01):

| Phase | Steps | CPU (1 core) | GPU | Speed-up |
|---|---|---|---|---|
| Filling 0 → 6.5 s (`gpuCastingFoam`) | 10,054 / 9,551 | 2,537 s | 187 s | 13.6× |
| Cooling 6.5 → 348 s (`gpuSolidificationFoam`) | 11,278 | 2,303 s | 225 s | 10.2× |

The filling time was 331 s (10,265 steps, 32.2 → 19.6 ms/step) before the
launch/sync optimisation: fast readback, combined FP32 V-cycle, convergence
test before the preconditioner, pressure matrix and AMG hierarchy kept over the
correctors (rAUf is fixed), device arrays used in place. The cooling time above
is from before it; a 652-step cooling benchmark went from 10.0 to 6.8 s.

**Known issue**: filling runs occasionally stop with "A bound fvConstraint
would modify T or T.air" (2 of 8 runs from t = 0, one before and one after the
optimisation; the CPU run never bounds). The bound is not implemented on the
GPU, only checked. Both stops followed a T solve that ended near 4e-8, so the
1e-7 tolerance is a likely cause (not confirmed).

Exactness was checked with all linear solvers converged to 1e-13..1e-14:

- each filling operator against OpenFOAM with `gpuVoFOperatorTest`
  (interface, MULES step, momentum matrix, pressure corrector): round-off,
  or the linear solver tolerance where a solve is involved;
- 4 `gpuCastingFoam` steps from t = 1 against `foamMultiRun`: identical
  time steps, energy initial residuals equal to 11–14 digits, U/phi 7e-10,
  T 5e-11, alpha 2e-12;
- the Phase 2 switch at the same step and time; Phase 2 equal to
  `gpuSolidificationFoam` to round-off (T 1e-14).

The case is chaotic: differences at the solver tolerance grow through the
sloshing free surface (filling) and the steep fs(T) table (cooling). Two
CPU runs that differ only in the `p_rgh` solver (GAMG vs PCG) differ as
much as CPU vs GPU: alpha 50–56% relative L2 at t = 0.5–1 s with the
original tolerances, metal volume 341.7 / 352.2 cm³ (CPU) vs 348.2 (GPU) at
t = 0.5 s. Compare GPU and CPU runs by integral quantities (metal volume,
mean temperatures, solidification time), not pointwise.

### Filling operators in parallel (stage 2)

`gpuVoFSystem` handles processor patches. A processor face is a boundary
face whose value is the **neighbour cell value**: that is what OpenFOAM's
`processorFvPatchField` stores after `evaluate()`. It is not the
interpolated value that `coupledFvPatchField` stores. The GPU refreshes it
by a host-staged exchange wherever OpenFOAM evaluates the field (alpha
after each solve/correction, grad(alpha), K, grad(U), rAU, HbyA, p_rgh, U,
U.oldTime()). On these faces each kernel uses OpenFOAM's coupled formula:

- interpolation `w*vP + (1 - w)*vN` (not the internal `w*(vP - vN) + vN`);
- `snGrad` with `nonOrthDeltaCoeffs`;
- the vanLeer limiter and the linearUpwind correction with
  `fvPatch::delta()` and the neighbour gradient;
- interface compression kept on coupled faces;
- MULES: neighbour extrema, no outlet test, and `min(lambda, lambdaNbr)`
  exchanged after each limiter iteration;
- upwind/laplacian coupled coefficients as processor interface
  coefficients of the alpha and p_rgh solves (not in the source);
- `relax()`: `D += ic.x`, `sumOff += |bc.x|`;
- `H()` and `flux()` with `bc*vN`;
- `ddtCouplingCoeff` kept.

The Courant numbers and the flow-rate inlet sum are global. Test case:
`~/cuda/runs/parVoF/np{1,2,4}` (vofTest at t = 3, scotch), set up and run
by `~/parvof_setup.sh` and `~/parvof_run.sh`.

| `gpuVoFOperatorTest` | serial | 2 ranks | 4 ranks |
|---|---|---|---|
| interface + alphaPhi + Courant | 1.1e-15 | 4.5e-15 | 2.3e-15 |
| MULES alpha step | 3.4e-13 | 1.5e-12 | 3.7e-13 |
| interface of new alpha | 9.3e-16 | 7.4e-16 | 5.7e-15 |
| momentum matrix, A, H | 1.1e-16 | 1.1e-16 | 1.1e-16 |
| pressure corrector (solver tol.) | 2.1e-9 | 6.3e-10 | 1.4e-9 |

The serial results are unchanged; the solver residuals vary in their last
digits from run to run (atomicAdd reductions).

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
- **Courant number**: the old ×8 setup (Δt = 1e-5) is unstable (Co 11 at
  step 2, 239 at step 5). The regression x8 case uses Δt = 1e-6 (Co ≈ 1.4).
- **Files created from Windows tools get CRLF** (editing existing files keeps
  LF). Check with `grep -c $'\r' file`.
- **`/usr/local/cuda` is a symlink to the toolkit**, so `Allwmake` finds
  `nvcc` even in non-interactive shells where `~/.bashrc` isn't sourced. For
  scripts run via `wsl.exe bash script.sh`, source the OpenFOAM `etc/bashrc`
  explicitly.
- **`foamMultiRun` indents its log lines** (`        ExecutionTime = ...`,
  `        End`); anchor greps with `^\s*`.
- **`wsl.exe -- bash -c "..."` quoting** breaks on `$`, `'` and `(`; write a
  script to `~/x.sh` (LF endings) and run `wsl.exe -- bash ~/x.sh`.
- **The Windows view of `\\wsl.localhost` files can be stale** right after an
  edit; verify with `grep` from WSL.
- **WSL + systemd**: `/tmp` written from Windows isn't visible to the distro
  in some cases; put scratch scripts in `$HOME`.
- **Don't install a Linux NVIDIA driver inside WSL**; the GPU comes from the
  Windows driver. Install only the `wsl-ubuntu` CUDA toolkit.

---

## 7. Roadmap

1. **GPU AMG preconditioner for p**: *done* and the GPUPCG default
   (`gpuPreconditioner AMG`, section 5): 65× fewer iterations than Jacobi on
   x8, 4.7× faster than CPU GAMG overall. Possible improvements, now second
   order:
   - K-cycle / scaled coarse correction (needs flexible CG) to bring the
     iteration count (89) closer to GAMG's (42);
   - CUDA Graph for the V-cycle (its kernels are already combined; fusing
     residual + restriction into one kernel was slower);
   - GPU dense inverse or Cholesky for the coarsest level;
   - AMG for `GPUPBiCGStab` (U, k, epsilon) with a nonsymmetric smoother.
   Also done: Chebyshev polynomial preconditioning.
2. **Reduce host syncs**: check convergence every k iterations instead of
   every iteration; use CUDA Graphs for the iteration kernel sequence. Matters
   most for small meshes.
3. **Keep data resident / GPU assembly**: *done* for icoFoam (`gpuIcoFoam`)
   and for the whole casting workflow: `gpuSolidificationFoam` (cooling) and
   `gpuCastingFoam` (filling + cooling, `cuda/gpuVoFSystem` +
   `cuda/gpuSolidificationSystem` in filling mode), validated stage by
   stage with `gpuVoFOperatorTest` and against `foamMultiRun` (section 5).
   Remaining for the casting solver: a solidification stop criterion
   (fraction solid of the metal cells, s/min(alpha, 1) ≥ 1), binary or less
   frequent writes, fewer host syncs per step (residual checks, Courant
   numbers).
4. **Coupled interfaces**: handle cyclic patches on the GPU (interface
   coefficients in the SpMV) so cases like `pipeCyclic` don't fall back.
5. **Multi-GPU / MPI**: processor-boundary halo exchange in the SpMV and in
   the face loops of the VoF, momentum, pressure and energy kernels, for
   both casting phases.
   - Stage 1 *done*: `GPUPCG`/`GPUPBiCGStab` in parallel (ghost columns +
     host-staged `Pstream` exchange, global sums; block-Jacobi AMG).
     pitzDaily on 2/4 ranks sharing the RTX 5060: Ux solves identical to
     serial, fields equal to serial at tight tolerances, production results
     as close to the CPU reference as serial GPU. Much slower on one GPU
     (8 s serial, 39 s on 2 ranks, 89 s on 4: ranks take turns on the card
     and each iteration has several GPU-host-MPI round trips).
   - Stage 2 *done*: `gpuVoFSystem` (interface, MULES, momentum matrix,
     pressure corrector, Courant numbers) with processor patches
     (`VoFSystem::setCoupled`, `applications/include/gpuProcessorCommunicator.H`);
     `gpuVoFOperatorTest -parallel` at round-off on 2 and 4 ranks (section 5).
     Exchanges are per field component (9 for grad(U)); batch them later.
   - Next: stage 3, energy (`gpuSolidificationSystem`) and the metal-mould
     coupling, whose matching faces can sit on different ranks; stage 4,
     gpuCastingFoam in parallel against parallel foamMultiRun. Speed-up
     needs 2+ GPUs; then CUDA-aware MPI and fewer reductions per iteration.
6. **Regression tests**: *done*, `src/gpuLinearSolvers/test/gpuRegression`
   and `test/gpuIcoFoamTest`. Run them before/after every change.
