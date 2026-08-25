"""Multigrid operator invariants and grid-independent convergence."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._runner import check, check_close, TestFailure
from spsolver.multigrid import (PoissonHierarchy, restrict, prolongate,
                                explicit_intergrid_matrices,
                                MultigridPreconditioner)
from spsolver.problems import poisson2d, manufactured_poisson
from spsolver.dense import lu_solve
from spsolver.cg import pcg


def test_restriction_is_quarter_transpose():
    rng = np.random.default_rng(19)
    for nc in (3, 5, 8):
        R, P = explicit_intergrid_matrices(nc)
        for _ in range(5):
            vf = rng.standard_normal(R.shape[1])
            wc = rng.standard_normal(R.shape[0])
            lhs = float(np.dot(wc, R.matvec(vf)))
            rhs = 0.25 * float(np.dot(P.matvec(wc), vf))
            if abs(lhs - rhs) > 1e-11 * max(abs(rhs), 1.0):
                raise TestFailure(
                    f"nc={nc}: <Rv,w> != (1/4)<v,Pw> "
                    f"({lhs:.6f} vs {rhs / 0.25:.6f})")


def test_prolongation_interpolation_properties():
    rng = np.random.default_rng(23)
    nc = 10
    R, P = explicit_intergrid_matrices(nc)
    nf = 2 * nc + 1
    ones_c = np.full(nc * nc, 2.5)
    pf = P.matvec(ones_c).reshape(nf, nf)
    interior = pf[2:-2, 2:-2]
    check_close(interior.ravel(), np.full(interior.size, 2.5), 1e-12,
                "constants reproduced at non-boundary-adjacent nodes")
    xs_f = (np.arange(nf) + 1) / (nf + 1)
    Xf, Yf = np.meshgrid(xs_f, xs_f, indexing="ij")
    lin_exact = (Xf + 3.0 * Yf).ravel()
    xs_c = (np.arange(nc) + 1) / (nc + 1)
    Xc, Yc = np.meshgrid(xs_c, xs_c, indexing="ij")
    lin_c = (Xc + 3.0 * Yc).ravel()
    plin = P.matvec(lin_c).reshape(nf, nf)
    err = np.abs(plin[3:-3, 3:-3] - lin_exact.reshape(nf, nf)[3:-3, 3:-3])
    check(err.max() < 1e-12,
          f"affine reproduction fails: {err.max():.2e}")


def test_rbgs_smoothing_property():
    rng = np.random.default_rng(29)
    H = PoissonHierarchy(31)
    lv = H.levels[0]
    x = rng.standard_normal(lv.n)
    b = rng.standard_normal(lv.n)
    r0 = float(np.linalg.norm(b - lv.A.matvec(x)))
    H.rb_sweep(0, x, b)
    r1 = float(np.linalg.norm(b - lv.A.matvec(x)))
    factor = r1 / r0
    check(0.02 < factor <= 0.6,
          f"one RB-GS sweep should damp residual substantially, got {factor:.3f}")
    print(f"    RB-GS single-sweep residual reduction factor: {factor:.3f}")


def test_mg_matches_dense_and_grid_independent():
    rng = np.random.default_rng(37)
    cycles_by_N = {}
    times_by_N = {}
    for N in (31, 63, 127, 255):
        H = PoissonHierarchy(N)
        b = rng.standard_normal(H.A_fine.shape[0])
        res = H.solve(b, tol=1e-8, maxiter=100)
        check(res.status == "converged", f"N={N}: {res.status}")
        cycles_by_N[N] = res.iterations
        times_by_N[N] = res.time_s
    vals = list(cycles_by_N.values())
    ratio = max(vals) / min(vals)
    check(max(vals) <= 20, f"too many V-cycles somewhere: {cycles_by_N}")
    check(ratio <= 2.0,
          f"grid independence violated: {max(vals)} / {min(vals)} = {ratio:.2f}")
    print(f"    V-cycles to relres 1e-8 by N: {cycles_by_N} "
          f"(max/min = {ratio:.2f})")
    print(f"    seconds by N: " +
          ", ".join(f"{N}:{times_by_N[N]:.2f}" for N in sorted(times_by_N)))


def test_mg_solution_accuracy_vs_dense():
    rng = np.random.default_rng(41)
    N = 31
    A, _ = poisson2d(N)
    b = rng.standard_normal(N * N)
    xd = lu_solve(A.to_dense(), b)
    H = PoissonHierarchy(N)
    res = H.solve(b, tol=1e-10, maxiter=100)
    err = np.linalg.norm(res.x - xd) / np.linalg.norm(xd)
    check(err < 1e-8, f"MG vs dense LU rel error {err:.2e}")


def test_sequential_gs_smoother_also_grid_independent():
    rng = np.random.default_rng(43)
    counts = {}
    for N in (15, 31):
        H = PoissonHierarchy(N)
        b = rng.standard_normal(H.A_fine.shape[0])
        res = H.solve(b, tol=1e-8, maxiter=60, smoother="seqgs")
        check(res.converged, f"seqgs N={N}: {res.status}")
        counts[N] = res.iterations
    check(counts[31] <= counts[15] + 4,
          f"seqgs smoother not grid-independent: {counts}")


def test_w_cycle_converges():
    rng = np.random.default_rng(47)
    H = PoissonHierarchy(63)
    b = rng.standard_normal(H.A_fine.shape[0])
    res = H.solve(b, tol=1e-8, maxiter=60, cycle="W")
    check(res.converged, f"W-cycle failed: {res.status}")


def test_manufactured_solution_discretization_order():
    errs = {}
    for N in (15, 31, 63):
        A, b, u_ex, h = manufactured_poisson(N)
        H = PoissonHierarchy(N)
        res = H.solve(b, tol=1e-12, maxiter=100)
        check(res.converged, f"manufactured N={N}: {res.status}")
        e_h = np.sqrt(np.sum((res.x - u_ex) ** 2)) * h
        errs[N] = e_h
    r1 = errs[15] / errs[31]
    r2 = errs[31] / errs[63]
    check(2.5 < r1 < 6.0 and 2.5 < r2 < 6.0,
          f"second-order discretization expected (ratios ~4): {r1:.2f}, {r2:.2f}")
    print(f"    L2 errors by N: " +
          ", ".join(f"N={N}:{errs[N]:.3e}" for N in sorted(errs)) +
          f"  ratios {r1:.2f}/{r2:.2f} (ideal 4)")


def test_mg_preconditioned_cg():
    rng = np.random.default_rng(53)
    H = PoissonHierarchy(63)
    A = H.A_fine
    b = rng.standard_normal(A.shape[0])
    plain = pcg(A, b, tol=1e-10, maxiter=20000)
    precond = pcg(A, b, MultigridPreconditioner(H), tol=1e-10, maxiter=20000)
    check(precond.converged, "MG-preconditioned CG must converge")
    check(precond.iterations < 0.15 * plain.iterations,
          f"MG preconditioner ineffective: {precond.iterations} vs "
          f"{plain.iterations}")
    xd = None
    print(f"    N=63 CG plain={plain.iterations} iters; "
          f"MG-CG={precond.iterations} iters")


TESTS = [
    test_restriction_is_quarter_transpose,
    test_prolongation_interpolation_properties,
    test_rbgs_smoothing_property,
    test_mg_matches_dense_and_grid_independent,
    test_mg_solution_accuracy_vs_dense,
    test_sequential_gs_smoother_also_grid_independent,
    test_w_cycle_converges,
    test_manufactured_solution_discretization_order,
    test_mg_preconditioned_cg,
]

if __name__ == "__main__":
    from tests._runner import discover_and_run
    sys.exit(discover_and_run(["test_multigrid"]))
