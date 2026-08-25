"""Dense LU ground-truth solver correctness."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._runner import check, check_close, TestFailure
from spsolver.dense import lu_solve, lu_factor, rel_residual, SingularMatrixError


def test_random_systems():
    rng = np.random.default_rng(31)
    worst = 0.0
    for n in list(range(1, 25)) + [40, 60, 80]:
        A = rng.standard_normal((n, n))
        b = rng.standard_normal(n)
        x = lu_solve(A, b)
        r = rel_residual(A, x, b)
        worst = max(worst, r)
        if r > 1e-11:
            raise TestFailure(f"LU residual {r:.2e} at n={n}")
    print(f"    worst relative residual over sizes 1..80: {worst:.2e}")


def test_pivoting_zero_diagonal():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    x = lu_solve(A, np.array([2.0, 3.0]))
    check_close(x, np.array([3.0, 2.0]), 1e-12, "swap-needed system")


def test_scaled_matrix_stability():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((30, 30)) * np.logspace(0, 8, 30)[None, :]
    b = rng.standard_normal(30)
    x = lu_solve(A, b)
    r = rel_residual(A, x, b)
    check(r < 1e-9, f"column-scaled LU residual too large: {r:.2e}")


def test_singular_detection():
    rng = np.random.default_rng(3)
    u = rng.standard_normal(20)
    v = rng.standard_normal(20)
    A = np.outer(u, v)
    try:
        lu_solve(A, rng.standard_normal(20))
    except SingularMatrixError:
        return
    raise TestFailure("rank-1 matrix not detected as singular")


TESTS = [
    test_random_systems,
    test_pivoting_zero_diagonal,
    test_scaled_matrix_stability,
    test_singular_detection,
]

if __name__ == "__main__":
    from tests._runner import discover_and_run
    sys.exit(discover_and_run(["test_dense"]))
