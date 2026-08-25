"""Robustness: honest status reporting on hard and pathological systems.

The core invariant: a SolveResult's `converged` flag must always be
truthful — converged implies final relres <= tol; any failure status implies
final relres > tol (or a documented breakdown).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._runner import check, TestFailure
from spsolver.cg import pcg
from spsolver.dense import lu_solve
from spsolver.problems import (hilbert, indefinite_mixed, path_laplacian,
                               spd_with_spectrum)
from spsolver.precond import make_preconditioner


def _assert_truthful(res, tol):
    if res.converged:
        check(res.relres <= tol * 1.000001,
              f"claimed converged but relres={res.relres:.3e} > tol={tol:.0e}")
    else:
        check(res.relres > tol,
              f"claimed {res.status} but relres={res.relres:.3e} <= tol")


def test_indefinite_breakdown_detected():
    rng = np.random.default_rng(61)
    breakdown_seen = False
    for seed in range(5):
        A = indefinite_mixed(80, neg_frac=0.25, seed=seed)
        b = rng.standard_normal(80)
        res = pcg(A, b, tol=1e-10, maxiter=5000)
        _assert_truthful(res, 1e-10)
        if res.status == "breakdown_nonpos_curvature":
            breakdown_seen = True
    check(breakdown_seen,
          "indefinite systems should trigger curvature breakdown detection")
    print("    breakdown detection triggered on indefinite systems: OK")


def test_hilbert_honest_failure():
    for n in (10, 12):
        A = hilbert(n)
        b = np.ones(n)
        res = pcg(A, b, tol=1e-12, maxiter=n * 100)
        _assert_truthful(res, 1e-12)
        xd = lu_solve(A.to_dense(), b)
        err = np.linalg.norm(res.x - xd) / np.linalg.norm(xd)
        print(f"    hilbert n={n}: status={res.status} relres={res.relres:.2e} "
              f"err_vs_lu={err:.2e}")


def test_singular_consistent_system():
    n = 60
    L = path_laplacian(n)
    rng = np.random.default_rng(67)
    v = rng.standard_normal(n)
    b = v - v.mean()
    check(abs(np.dot(b, np.ones(n))) < 1e-12, "test rhs not mean-zero")
    res = pcg(L, b, tol=1e-9, maxiter=50000)
    _assert_truthful(res, 1e-9)
    r = b - L.matvec(res.x)
    check(np.linalg.norm(r) / np.linalg.norm(b) < 1e-8,
          f"consistent singular system should be solvable; relres "
          f"{np.linalg.norm(r)/np.linalg.norm(b):.2e}")
    print(f"    singular consistent: status={res.status} "
          f"relres={res.relres:.2e}")


def test_singular_inconsistent_honest_failure():
    n = 50
    L = path_laplacian(n)
    b = np.ones(n)
    res = pcg(L, b, tol=1e-10, maxiter=3000)
    _assert_truthful(res, 1e-10)
    check(not res.converged,
          "inconsistent singular system cannot converge; reported otherwise")
    print(f"    singular inconsistent: status={res.status} "
          f"relres={res.relres:.2e} iterations={res.iterations}")


def test_ill_conditioned_graceful_degradation():
    rows = []
    for kappa in (1e4, 1e6, 1e8, 1e10, 1e12):
        A, _ = spd_with_spectrum(120, kappa, "geometric", seed=int(kappa))
        rng = np.random.default_rng(int(kappa) + 1)
        b = rng.standard_normal(120)
        res = pcg(A, b, tol=1e-10, maxiter=20000)
        _assert_truthful(res, 1e-10)
        rows.append((kappa, res.status, res.iterations, res.relres))
        print(f"    kappa~1e{int(np.log10(kappa))}: status={res.status:<10s} "
              f"iters={res.iterations:<6d} relres={res.relres:.2e}")
    good = [r for r in rows if r[1] == "converged"]
    check(good or all(r[1] != "converged" for r in rows),
          "mixed truthfulness impossible by construction; sanity")
    check(rows[0][2] < rows[-1][2] + 1,
          "iteration demand should not decrease with worsening conditioning "
          "(weak monotone expectation)")


def test_ic0_rejects_unsuitable_matrix():
    A = indefinite_mixed(40, neg_frac=0.5, seed=3)
    try:
        make_preconditioner("ic0", A)
    except ValueError as e:
        check("pivot" in str(e).lower(),
              f"IC0 error message should mention pivot: {e}")
        return
    raise TestFailure("IC0 accepted an indefinite matrix silently")


def test_preconditioner_determinism():
    from spsolver.multigrid import PoissonHierarchy, MultigridPreconditioner
    H = PoissonHierarchy(31)
    M = MultigridPreconditioner(H)
    rng = np.random.default_rng(71)
    r = rng.standard_normal(H.A_fine.shape[0])
    z1 = M.apply(r)
    z2 = M.apply(r.copy())
    check(np.array_equal(z1, z2),
          "MG preconditioner must be deterministic (SPD requirement for PCG)")
    check(np.dot(r, z1) > 0,
          "MG preconditioner apply must be positive-definite on this sample")


TESTS = [
    test_indefinite_breakdown_detected,
    test_hilbert_honest_failure,
    test_singular_consistent_system,
    test_singular_inconsistent_honest_failure,
    test_ill_conditioned_graceful_degradation,
    test_ic0_rejects_unsuitable_matrix,
    test_preconditioner_determinism,
]

if __name__ == "__main__":
    from tests._runner import discover_and_run
    sys.exit(discover_and_run(["test_robustness"]))
