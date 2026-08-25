# SCALE & MEMORY CONSTRAINT — read this before writing any test

This whole project — building it AND verifying it — must run comfortably on a single
laptop with well under 1GB of RAM and well under a few minutes of wall-clock time for
the full test suite, even at maximum verification thoroughness. This is a hard
constraint, not a suggestion: a previous run of this exact harness crashed the host
machine (kernel panic from memory exhaustion) because verification harnesses were
generating and holding huge numbers of test cases, huge synthetic datasets, or huge
in-memory corpora simultaneously.

Wherever the brief below names a large scale — hundreds of thousands of fuzz cases,
millions of rows, billion-scale data, tens of thousands of benchmark instances — treat
that number as illustrative of the KIND of adversarial/thorough testing intended, not
a literal target. Replace it with a small, sharply chosen set: tens to a few hundred
cases is almost always enough if they're the right cases. Rigor comes from how well
you've targeted real edge cases and failure modes, not from statistical volume.

Concretely:
- Any generated test corpus must be small (KBs, not GBs) and should stream or be
  discarded rather than held entirely in memory when there's any chance it's large.
- Prefer a fixed, small, seeded set of adversarial/boundary cases over large random
  sampling. If you do randomized/property-based testing, cap it at a few hundred
  trials, not thousands or more.
- Never spawn more than a couple of heavy child processes (compilers, solvers,
  simulators) concurrently from within your own test harness.
- If a requirement below is only meaningful at large scale (e.g. "billion-scale
  storage", "10 million rows"), explicitly downscale it in your README (state the
  scale you actually tested at, e.g. "10,000 rows" or "50MB dataset") and explain why
  that's sufficient to validate the same algorithmic properties — the point is
  proving the mechanism is correct, not literally reproducing production scale.
- Your test suite's peak memory usage and wall-clock time are themselves things to
  measure and report in the README, the same way you report other metrics.

Everything else in this brief still applies at full rigor — this constraint governs
*scale*, not *correctness standards*.

---

# Build: a sparse iterative linear solver (CG/multigrid) verified against dense ground truth and for real convergence-rate behavior

Implement sparse iterative linear system solvers: a preconditioned Conjugate Gradient method (for symmetric positive-definite systems) and a geometric or algebraic multigrid solver, operating on real sparse matrix representations (CSR or similar), with correctness verified against dense direct solves and convergence behavior verified against the theoretical properties these methods are supposed to have.

## Why brutal
- Sparse matrix implementations have real correctness pitfalls independent of the algorithm itself: sparse matrix-vector products, especially with formats optimized for performance (CSR with careful memory layout), are easy to get subtly wrong (an off-by-one in the column index array corrupts results for specific matrix structures but not others, invisible on simple test matrices).
- Conjugate Gradient's convergence rate has a real, provable relationship to the condition number of the (preconditioned) system — verifying your implementation isn't just "produces an approximately correct answer eventually" but actually converges at the rate the theory predicts is a meaningful, checkable claim most people never actually verify.
- Multigrid's effectiveness depends entirely on correct implementation of the intergrid transfer operators (restriction and prolongation) and the smoother; a subtly wrong restriction operator still often "sort of works" (multigrid can be surprisingly forgiving) while performing far below its theoretical potential (which for a correct multigrid method is convergence essentially independent of problem size) — you must specifically measure whether convergence rate stays constant as you refine the grid, which is the actual signature of correct multigrid.
- Preconditioning (at least one real preconditioner: incomplete Cholesky or a simple algebraic multigrid preconditioner) interacts with numerical stability in ways that can silently degrade or destroy convergence on certain matrices, and must be verified across a range of problem conditioning, not just one easy test case.

## Requirements
1. Sparse matrix representation (CSR or equivalent) with correct, tested sparse matrix-vector multiplication.
2. Preconditioned Conjugate Gradient for SPD systems, with at least one real preconditioner (incomplete Cholesky, or Jacobi/SSOR as a simpler but still real baseline, plus one stronger option).
3. A multigrid solver (geometric multigrid for a structured problem like a discretized Poisson equation is an acceptable and expected target) with correct restriction/prolongation operators and a real smoother (Gauss-Seidel or similar).
4. Correctness verified against dense direct solves (e.g., via LU decomposition on the same system in dense form) for problems small enough to do both.
5. Convergence rate measurement and reporting: iteration count to reach a target residual, as a function of problem size and (for CG) condition number, and (for multigrid) verification of grid-size-independent convergence.
6. Support for problems large enough that dense methods are genuinely infeasible (demonstrating the actual point of using sparse iterative methods), with performance (time, memory) reported at that scale.
7. Robustness: correct behavior (convergence, or honest failure-to-converge reporting) across a range of problem conditioning, not just well-behaved test cases.

## Harness and tests
- **Dense ground-truth verification, the centerpiece:** for a range of problem sizes small enough to also solve directly and exactly via dense LU decomposition, solve the same systems with your CG and multigrid implementations and verify the iterative solution converges to the dense direct solution within a tight, stated tolerance. Do this across many randomly generated (but appropriately structured — SPD for CG, discretized-PDE-like for multigrid) test systems, not a handful of hand-picked easy cases.
- **CG convergence rate verification:** construct test systems with known, controlled condition numbers (e.g., via a matrix with a specified eigenvalue distribution) and verify your CG implementation's actual iteration count to convergence matches the theoretical bound (a function of the condition number) within a reasonable constant factor — this directly tests whether your implementation (and preconditioner) is actually achieving the algorithm's real convergence properties, not just eventually getting close.
- **Multigrid grid-independent convergence, the key multigrid claim:** solve the same underlying problem (e.g., a discretized Poisson equation) at multiple grid resolutions and verify the number of multigrid iterations (V-cycles) needed to reach a target residual reduction stays roughly constant across resolutions — this is the defining property of correct multigrid, and a naive or buggy implementation typically fails to show it (iteration count grows with problem size instead).
- **Sparse matrix-vector product correctness:** independently verify sparse matvec against a dense reference computation across many randomly generated sparse matrices with varied sparsity patterns, including edge cases (empty rows, fully dense rows in an otherwise sparse matrix).
- **Preconditioner effect measurement:** solve the same systems with and without your preconditioner, reporting the actual iteration-count and wall-clock improvement, across a range of problem conditioning, to demonstrate the preconditioner is genuinely earning its complexity.
- **Scale and performance:** solve large sparse systems (large enough that dense solving is infeasible) and report solve time, memory usage, and iteration count, demonstrating the practical payoff of the sparse iterative approach.

## Deliverable
A complete, buildable implementation plus the verification harness as a runnable CLI. Use git and commit incrementally so progress is inspectable. Write a README stating: the architecture and why you chose it, the invariants you rely on, your measured results against ground truth or the reference implementation, and an explicit limits section — what this cannot do, and why. Any number in the README you did not actually measure must be labeled unmeasured. Never report a metric you did not compute.

Scope note: this is a multi-day-sized problem for a human team. Do not deliver a sketch, a skeleton, a subset, or a "production-ready foundation". Build the real thing, run the harness, fix what it finds, and iterate until the numbers are genuinely good.

DO NOT ASK ME ANY QUESTIONS. MAKE ASSUMPTIONS. DO NOT STOP UNTIL YOU ARE CONVICTED OF THE PERFECTION OF YOUR WORK
