"""CG convergence-rate vs the kappa^1/2 theoretical bound, with exact
A-norm error tracking against a known solution."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._runner import check, TestFailure
from spsolver.cg import pcg
from spsolver.problems import spd_with_spectrum, random_spd
from spsolver.precond import JacobiPrecond


def _iters_to_anorm_reduction(A, b, delta=1e-8):
    res0 = pcg(A, b, tol=1e-13, maxiter=20 * A.shape[0] + 2000)
    if not res0.converged:
        raise TestFailure("reference solve did not converge")
    xs = res0.x
    errs = []

    def cb(k, xk, rr):
        e = xk - xs
        errs.append(np.sqrt(max(np.dot(e, A.matvec(e)), 0.0)))

    res = pcg(A, b, tol=1e-13, maxiter=20 * A.shape[0] + 2000,
              on_iterate=cb)
    e0 = errs[0]
    ks = [k for k, e in enumerate(errs, start=1) if e / e0 <= delta]
    return ks[0] if ks else None


def test_bound_respected_and_tracking():
    delta = 1e-8
    rows = []
    for kappa in (10.0, 30.0, 100.0, 300.0, 1000.0):
        n = 150 if kappa <= 1000 else 400
        A, _lam = spd_with_spectrum(n, kappa, "uniform", seed=0)
        rng = np.random.default_rng(77 + int(kappa))
        b = rng.standard_normal(n)
        k = _iters_to_anorm_reduction(A, b, delta)
        check(k is not None, f"kappa={kappa}: never reached {delta} reduction")
        bound = 0.5 * np.sqrt(kappa) * np.log(2.0 / delta)
        ratio = k / bound
        rows.append((kappa, k, bound, ratio))
        if ratio > 1.15:
            raise TestFailure(
                f"THEOREM VIOLATION: kappa={kappa} needed {k} iters, "
                f"bound allows {bound:.0f}")
        if kappa <= 30 and not (0.65 <= ratio <= 1.15):
            raise TestFailure(
                f"kappa={kappa}: expected near-bound behavior "
                f"(ratio ~1), got {ratio:.2f}")
        print(f"    kappa={kappa:6.0f}: iters={k:4d}  "
              f"bound={bound:6.0f}  ratio={ratio:.2f}")


def test_cluster_beats_uniform():
    delta = 1e-8
    for kappa in (100.0, 1000.0):
        n = 150
        kc = _iters_to_anorm_reduction(
            spd_with_spectrum(n, kappa, "cluster", seed=0)[0],
            np.random.default_rng(77).standard_normal(n), delta)
        ku = _iters_to_anorm_reduction(
            spd_with_spectrum(n, kappa, "uniform", seed=5)[0],
            np.random.default_rng(77).standard_normal(n), delta)
        bound = 0.5 * np.sqrt(kappa) * np.log(2 / delta)
        check(kc < 0.35 * bound,
              f"clustered kappa={kappa}: {kc} iters not clearly faster than "
              f"worst-case bound {bound:.0f}")
        check(kc < 0.55 * ku,
              f"clustered ({kc}) should beat uniform ({ku}) at same kappa")
        print(f"    kappa={kappa:.0f}: cluster={kc} uniform={ku} "
              f"bound={bound:.0f}")


def test_anorm_error_monotone():
    A, _ = spd_with_spectrum(120, 100.0, "uniform", seed=3)
    rng = np.random.default_rng(9)
    b = rng.standard_normal(120)
    xs = pcg(A, b, tol=1e-13, maxiter=30000).x
    errs = []
    pcg(A, b, tol=1e-13, maxiter=30000,
        on_iterate=lambda k, xk, rr: errs.append(
            np.sqrt(max(np.dot(xk - xs, A.matvec(xk - xs)), 0.0))))
    inc = np.diff(errs) / errs[:-1]
    check(np.all(inc <= 1e-10),
          f"A-norm error increased by {inc.max():.2e}; CG optimality broken")


def test_jacobi_shrinks_effective_kappa():
    rng = np.random.default_rng(50)
    A = random_spd(200, density=0.03, seed=11, diag_spread=3.0, shift=1.0)
    b = rng.standard_normal(200)
    r_plain = pcg(A, b, tol=1e-10, maxiter=50000)
    r_jac = pcg(A, b, JacobiPrecond(A), tol=1e-10, maxiter=50000)
    check(r_plain.converged and r_jac.converged, "both must converge")
    check(r_jac.iterations < 0.35 * r_plain.iterations,
          f"Jacobi should slash iterations on spread-diagonal system: "
          f"{r_jac.iterations} vs {r_plain.iterations}")
    print(f"    plain={r_plain.iterations} iters, jacobi={r_jac.iterations}")

TESTS = [
    test_bound_respected_and_tracking,
    test_cluster_beats_uniform,
    test_anorm_error_monotone,
    test_jacobi_shrinks_effective_kappa,
]

if __name__ == "__main__":
    from tests._runner import discover_and_run
    sys.exit(discover_and_run(["test_cg_theory"]))
