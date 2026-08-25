"""PCG correctness vs dense ground truth across a zoo of SPD systems."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._runner import check, check_close, TestFailure
from spsolver.csr import CSR
from spsolver.cg import pcg
from spsolver.dense import lu_solve
from spsolver.problems import (poisson1d, poisson2d, random_spd,
                               spd_with_spectrum)
from spsolver.precond import make_preconditioner


def _assert_vs_dense(A, b, res, xd, tol_err):
    check(res.status == "converged",
          f"expected convergence, got {res.status} after {res.iterations}")
    err = np.linalg.norm(res.x - xd) / max(np.linalg.norm(xd), 1e-300)
    if err > tol_err:
        raise TestFailure(f"iterative solution off by rel {err:.2e} "
                          f"(tol {tol_err:.0e})")
    return err


def test_cg_matches_dense_zoo():
    rng = np.random.default_rng(99)
    cases = []
    for N in (10, 25):
        A, _ = poisson2d(N)
        cases.append((A, f"poisson2d N={N}"))
    for N in (40, 120):
        A, _ = poisson1d(N)
        cases.append((A, f"poisson1d N={N}"))
    for seed in range(5):
        A = random_spd(80, density=0.06, seed=seed)
        cases.append((A, f"random_spd n=80 seed={seed}"))
    for kappa in (10.0, 500.0):
        A, _ = spd_with_spectrum(70, kappa, "uniform", seed=int(kappa))
        cases.append((A, f"spectrum kappa={kappa:.0f}"))

    worst = 0.0
    for A, name in cases:
        b = rng.standard_normal(A.shape[0])
        xd = lu_solve(A.to_dense(), b)
        for pname in ("none", "jacobi", "ssor", "ic0"):
            try:
                M = make_preconditioner(pname, A)
            except ValueError as e:
                if pname == "ic0":
                    continue
                raise
            res = pcg(A, b, M, tol=1e-11, maxiter=20000)
            worst = max(worst, _assert_vs_dense(
                A, b, res, xd,
                tol_err=1e-6 if kappa < 100 else 3e-6))
    print(f"    worst relative error vs dense LU over zoo: {worst:.2e}")


def test_zero_rhs():
    A, _ = poisson1d(15)
    res = pcg(A, np.zeros(15))
    check(res.converged and res.iterations == 0 and
          np.array_equal(res.x, np.zeros(15)), "b=0 must converge instantly")


def test_warm_start_consistency():
    rng = np.random.default_rng(4)
    A = random_spd(60, 0.1, seed=8)
    b = rng.standard_normal(60)
    full = pcg(A, b, tol=1e-12)
    half = pcg(A, b, tol=1e-4)
    warm = pcg(A, b, x0=half.x, tol=1e-12)
    check_close(warm.x, full.x, 1e-6, "warm start reaches same solution")
    check(warm.iterations <= full.iterations, "warm start not slower")


def test_history_monotone_anorm_error():
    rng = np.random.default_rng(6)
    A = random_spd(50, 0.12, seed=21)
    b = rng.standard_normal(50)
    xs = lu_solve(A.to_dense(), b)

    errs = []

    def cb(k, xk, relres):
        r = b - A.matvec(xk)
        errs.append(np.sqrt(max(np.dot(xk - xs, A.matvec(xk - xs)), 0.0)))

    res = pcg(A, b, tol=1e-12, on_iterate=cb)
    check(len(errs) == res.iterations, "callback count mismatch")
    increases = np.diff(errs)
    bad = increases > 1e-8 * errs[0]
    if np.any(bad):
        raise TestFailure("A-norm error increased significantly; CG is not "
                          f"minimizing over Krylov spaces: {increases[bad]}")


def test_input_validation():
    A, _ = poisson1d(8)
    for bad_b in (np.full(8, np.nan), np.full(7, 1.0),
                  np.full(8, np.inf)):
        try:
            pcg(A, bad_b)
        except ValueError:
            pass
        else:
            raise TestFailure("invalid b accepted")
    try:
        pcg(A, np.zeros(8), x0=np.full(8, np.nan))
    except ValueError:
        pass
    else:
        raise TestFailure("invalid x0 accepted")


TESTS = [
    test_cg_matches_dense_zoo,
    test_zero_rhs,
    test_warm_start_consistency,
    test_history_monotone_anorm_error,
    test_input_validation,
]

if __name__ == "__main__":
    from tests._runner import discover_and_run
    sys.exit(discover_and_run(["test_cg"]))
