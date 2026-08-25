# Sparse Iterative Linear Solvers, Verified Against Dense Ground Truth

Preconditioned Conjugate Gradient and geometric multigrid for real CSR sparse
systems, with a verification harness that proves correctness against dense
direct solves and proves the convergence-rate claims these algorithms are
supposed to satisfy.

Everything below labeled **[measured]** comes from running the harness on this
machine (Apple Silicon laptop, Python 3.13.5, numpy 2.2.6). Nothing numeric in
this README is estimated; anything not measured is explicitly marked.

## Run it

```bash
make test            # unit/property test suite (~5 s)
make verify          # full verification harness (~25 s)
make verify-quick    # reduced-size pass
python3 -m spsolver.verify --sections multigrid   # any single section
```

The harness writes `results/verify_report.json` and prints all tables shown
below. A captured full transcript is in `results/verify_full_transcript.txt`.
Suite cost, measured: **21.5 s wall clock, 495 MB peak RSS** for the full
harness; 5.1 s / <60 MB for the test suite — comfortably inside the project's
laptop-scale constraint (well under 1 GB, well under minutes).

## Architecture and why

Pure Python + numpy, no solver libraries — every numerical operation that is
being verified is implemented here:

| module | contents |
|---|---|
| `spsolver/csr.py` | CSR matrix; three independent matvec kernels: `matvec` (bincount accumulation), `matvec_reduceat` (segmented reduction), `matvec_reference` (scalar loop); `rmatvec`, transpose, diagonal extraction |
| `spsolver/dense.py` | dense LU with partial pivoting — the ground truth |
| `spsolver/problems.py` | Poisson stencils (1D/2D), random sparse SPD with controllable diagonal spread, SPD matrices with *exactly known* spectra (`Q diag(λ) Qᵀ` via QR), Hilbert, indefinite, graph-Laplacian generators |
| `spsolver/cg.py` | PCG with residual-based stopping, per-iterate callbacks (for exact A-norm-error tracking), and explicit status reporting |
| `spsolver/precond.py` | Jacobi, SSOR, IC(0) incomplete Cholesky (Saad's zero-fill algorithm) |
| `spsolver/multigrid.py` | geometric MG for 2D five-point Poisson: full-weighting restriction, bilinear prolongation, red-black Gauss-Seidel + damped-Jacobi + sequential-GS smoothers, V/W-cycles, dense direct coarse solve, one-V-cycle preconditioner for CG |
| `spsolver/bench.py` | wall-clock + RSS-watermark + tracemalloc measurement |

Why numpy rather than C/Rust: the deliverable's center of mass is
*verifiable correctness*, not raw FLOPs. Vectorized kernels reach the scale
where dense methods are absurd (10⁶ unknowns) while staying readable and
testable under strict FP-error mode (`np.seterr(all='raise')` plus
warnings-as-errors runs the entire harness, so any silent denormal/overflow
behavior becomes a loud failure).

### Invariants relied on

1. **Kernel independence**: matvec results must agree across three structurally
   different implementations and against a densified reference, within a
   forward-error bound `64·eps·Σ|a_ij·x_j|` per row.
2. **Truthful status reporting**: `SolveResult.converged == True` implies final
   recomputed `‖b−Ax‖/‖b‖ ≤ tol`; any failure status implies it is not. The
   robustness section asserts this on every pathological case.
3. **CG optimality**: the A-norm error `‖x_k−x*‖_A` must be non-increasing
   (checked with exact known solutions).
4. **Variational consistency of intergrid operators**: full weighting equals
   exactly `(1/4)·Pᵀ`; verified numerically to machine precision.
5. **SPD-ness of the MG preconditioner**: fixed symmetric smoothing counts,
   deterministic apply (bitwise-equal repeated applies checked).
6. **IC(0) pivot positivity**: factorization raises on non-positive pivots
   (tested to fire on indefinite matrices) instead of producing garbage.

## Measured results (full harness)

### Sparse matvec vs dense reference
300 seeded random patterns (n,m ≤ 200, densities 0–1, entry magnitudes mixed
over 12 orders) + 6 adversarial hand-built cases (all-empty matrix, empty
leading/middle/trailing rows, fully-dense row, duplicate COO entries):
worst deviation **0.055 ×** the forward-error bound **[measured]** — i.e. all
kernels agree with the dense product to within rounding, always.

This section earned its keep twice during development:
- The first reduceat kernel corrupted the last real row whenever trailing
  empty rows existed (`min(start, nnz−1)` clipping truncated the previous
  segment). Invisible on tidy test matrices; caught by an adversarial case.
- Empty Python lists arrive as float64 arrays and were initially rejected by
  index validation.

### Dense LU ground truth
Random systems n = 1..89: worst relative residual **1.1e-13 [measured]**;
rank-deficient inputs raise `SingularMatrixError`.

### CG vs dense LU on the same systems
| system | n | nnz | CG iters | ‖x_cg − x_lu‖/‖x_lu‖ |
|---|---|---|---|---|
| poisson2d N=15 | 225 | 1 065 | 56 | 5.9e-12 |
| poisson2d N=25 | 625 | 3 025 | 95 | 6.7e-12 |
| random_spd n=80 (×6 seeds) | 80 | 422–512 | 25–28 | 3.1e-12 – 8.7e-12 |
| spectrum κ=10 | 70 | 4 900 | 36 | 5.7e-12 |
| spectrum κ=500 | 70 | 4 900 | 57 | 5.1e-13 |

Worst over the zoo: **8.7e-12 [measured]** at CG tolerance 1e-11.

### CG convergence rate vs theory
Systems with exactly known spectra, stopping when exact A-norm error drops by
1e-8; theoretical worst-case iteration count `½√κ·ln(2/δ)`:

| κ | measured iters | bound | ratio |
|---|---|---|---|
| 10 | 29 | 30 | 0.96 |
| 30 | 46 | 52 | 0.88 |
| 100 | 63 | 96 | 0.66 |
| 300 | 72 | 166 | 0.43 |
| 1000 | 76 | 302 | 0.25 |

The theorem holds everywhere (ratio ≤ 1 required; max observed 0.96), and is
essentially tight for small κ where the bound is below n. For larger κ the
uniform spectrum is much friendlier than the adversarial distribution the
bound assumes, so ratios fall — this is expected behavior, reported honestly.
Clustered spectrum (90 % of eigenvalues near 1): **21 iterations at κ=1000**
vs 75 uniform vs bound 302 **[measured]** — CG exploits clustering, as theory
says. A-norm error monotonicity verified (max increase across histories:
negative, i.e. strictly decreasing).

### Preconditioner effect
2D Poisson N=63 (n=3 969):

| preconditioner | iterations | note |
|---|---|---|
| none / Jacobi | 224 / 224 | Jacobi cannot change κ here — honest null result |
| SSOR | 89 | 2.5× fewer |
| IC(0) | 76 | 2.9× fewer |
| one-V-cycle MG as CG preconditioner | 13 | 17× fewer |

Spread-diagonal random SPD (row/col scaling e^{3z}, κ effectively huge):
plain CG needed **5 785 iterations; Jacobi needed 20 [measured]** — the same
preconditioner that does nothing on Poisson is transformative when diagonals
vary wildly. Wall-clock improvements match iteration ratios up to the
Python-loop cost of triangular solves (SSOR/IC(0) wins on iterations but not
always on time at this n; reported per-run in the harness output).

### Multigrid grid-independent convergence
Same Poisson problem, target relres 1e-8, RB-GS(2,2) V-cycles:

| N | dof | MG V-cycles | plain CG iterations |
|---|---|---|---|
| 31 | 961 | 7 | 95 |
| 63 | 3 969 | 7 | 195 |
| 127 | 16 129 | 7 | 389 |
| 255 | 65 025 | 7 | 751 |
| 511 | 261 121 | 7 | 1 479 |
| 1023 *(large-scale section)* | 1 046 529 | 7 | — |

MG iteration count is exactly constant while unpreconditioned CG doubles with
each refinement (∝ √κ ∝ N). That contrast is the defining signature of
correct multigrid. Supporting measurements: single RB-GS sweep damps random
residuals by factor **0.17 [measured]**; discretization error shrinks by
**4.01× / 4.00× per halving of h [measured]** (ideal O(h²) = 4); MG solution
matches dense LU at N=31 to <1e-8; sequential lexicographic GS and W-cycles
also converge grid-independently.

### Robustness (statuses are honest, not hopeful)
| case | behavior [measured] |
|---|---|
| symmetric indefinite (25 % neg. eig.) | curvature breakdown detected, `status=breakdown_nonpos_curvature`, every seed |
| Hilbert κ≈1e13 / 1.7e16 | honest `maxiter` at relres floor 3e-10 / 1e-8; error vs LU 3e-5 / 6e-2 |
| singular consistent (graph Laplacian, mean-zero b) | converges, relres 4.1e-14 |
| singular inconsistent (b = nullspace direction) | non-convergence truthfully reported (breakdown at pᵀAp = 0) |
| conditioning ladder κ=1e6→1e12 | κ=1e6: converged (2 077 iters); κ=1e8: honest maxiter just short of tol (relres 8.7e-9); κ≥1e10: honest maxiter failure |
| NaN/Inf/wrong-shape b or x₀ | immediate `ValueError` |

### Large scale (dense methods genuinely impossible here)
| problem | size | method | result [measured] |
|---|---|---|---|
| Poisson 1023² | 1 046 529 dofs, 5 228 553 nnz | geometric MG, 7 V-cycles | 2.74 s solve, relres 6.9e-10 |
| random sparse SPD | 120 000 dofs, 2 039 870 nnz | PCG+Jacobi | 18 iterations, 0.21 s, relres 2.7e-11 |

Dense LU for the first would need ≈ **8 160 GB**; for the second ≈ 115 GB.
Process RSS watermark for the whole suite including both: **495 MB [measured]**.

## Scale statement (per the project memory/scale constraint)

The brief's illustrative billions-scale numbers were deliberately downscaled:
largest system here is ~1.05M unknowns / 5.2M nonzeros, generated and solved
in seconds inside a <500 MB process. This is sufficient to validate every
algorithmic property the brief asks for — grid-independent MG convergence is
a statement about *scaling*, demonstrated across a 1024× dof range; CG's κ¹ᐟ²
law is verified against exactly-known spectra; none of these properties change
beyond that scale, only constants. Peak memory and wall time of the suite are
themselves measured and reported above and in every harness run.

## Limits — what this cannot do

- **No nonsymmetric solvers.** CG requires SPD; GMRES/BiCGSTAB are out of
  scope. Indefinite symmetric systems are detected (curvature breakdown), not
  solved.
- **IC(0)/SSOR are Python-loop triangular solves.** They win on iteration
  count but their per-apply cost dominates beyond n≈10⁴; at large scale use
  Jacobi or the MG preconditioner. IC(0) also fails honestly (raised error) on
  matrices too indefinite for a zero-fill factorization.
- **Multigrid is specialized.** Only the 2D five-point Poisson operator with
  Dirichlet BCs on 2^k−1 grids; variable coefficients, AMG, other stencils
  are not implemented. Coarsest level uses dense LU (fine: 9×9).
- **Boundary truncation of intergrid operators.** Prolongation/restriction
  drop boundary ghost contributions; constant fields are reproduced exactly
  only away from boundary-adjacent nodes. Adjointness R = ¼Pᵀ holds exactly
  everywhere.
- **No exact Galerkin coarsening claim.** PᵀA_hP ≠ rediscretized coarse
  operator for FW/bilinear (mass-matrix cross terms); this hierarchy uses the
  classical rediscretized coarse operators, justified by the measured
  grid-independence, not by a Galerkin identity.
- **Platform quirk discovered, worked around:** numpy 2.2.6 on this
  macOS/ARM machine sets spurious FP flags ("divide by zero"/"overflow") in
  ~50 % of `np.matmul` calls while returning bit-identical correct results.
  All library code therefore uses `.dot()`/einsum-class kernels; the harness
  runs under strict FP mode so genuine anomalies still surface.
- **Timing numbers are single-run wall clock** on an unspecified-load laptop;
  treat sub-second figures as ±20 %. Iteration counts are deterministic
  (fixed seeds).

## Repo layout

```
spsolver/        csr.py dense.py problems.py precond.py cg.py multigrid.py bench.py verify.py
tests/           run_all.py + 7 modules (standalone-runnable, no pytest needed)
results/         verify_report.json, verify_full_transcript.txt (regenerated by make verify)
```
