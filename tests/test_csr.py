"""CSR sparse matrix: matvec correctness across adversarial and random cases."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._runner import check, check_close, TestFailure
from spsolver.csr import CSR, SparseMatrixError


def _quad(a, b, c=None):
    return np.allclose(a, b), a


def test_empty_and_degenerate():
    A = CSR((0, 0), np.zeros(0), np.zeros(0, np.int32), np.zeros(1, np.int64))
    x = np.zeros(0)
    check(A.matvec(x).shape == (0,), "empty matvec shape")
    check(A.matvec_bincount(x).shape == (0,), "empty bincount shape")
    B = CSR.from_coo((3, 2), [], [], [])
    xb = np.array([1.0, 2.0])
    check(np.array_equal(B.matvec(xb), np.zeros(3)), "all-empty rows -> 0")
    check(np.array_equal(B.matvec_bincount(xb), np.zeros(3)), "bincount empty")


def test_edge_patterns():
    rng = np.random.default_rng(7)
    cases = [
        ((4, 4), [0, 1, 2, 3], [0, 1, 2, 3], [1.0, 2.0, 3.0, 4.0]),
        ((3, 5), [1], [4], [9.0]),
        ((5, 5), [], [], []),
        ((3, 3), [0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 1, 2, 0, 1, 2, 0, 1, 2], list(range(1, 10))),
    ]
    for shape, r, c, v in cases:
        A = CSR.from_coo(shape, r, c, v)
        x = rng.standard_normal(shape[1])
        ref = A.to_dense().dot(x)
        check_close(A.matvec(x), ref, 1e-13, f"matvec {shape}")
        check_close(A.matvec_reduceat(x), ref, 1e-13, f"reduceat {shape}")
        y = rng.standard_normal(shape[0])
        check_close(A.rmatvec(y), A.to_dense().T.dot(y), 1e-13,
                    f"rmatvec {shape}")


def test_empty_row_positions():
    for placement in ("leading", "middle", "trailing"):
        n = 6
        rows, cols, vals = [], [], []
        entries = {i: (i % n, float(i + 1)) for i in range(n)}
        del entries[1]
        del entries[3]
        del entries[5]
        for i, (c, v) in entries.items():
            rows.append(i)
            cols.append(c)
            vals.append(v)
        A = CSR.from_coo((n, n), rows, cols, vals)
        x = np.arange(n, dtype=float) + 1
        ref = A.to_dense().dot(x)
        check_close(A.matvec(x), ref, 1e-14, f"empty rows {placement}")
        check_close(A.matvec_reduceat(x), ref, 1e-14,
                    f"empty rows reduceat {placement}")


def test_duplicates_summed():
    A = CSR.from_coo((2, 2), [0, 0, 1], [1, 1, 0], [1.0, 2.0, 5.0])
    D = A.to_dense()
    check(D[0, 1] == 3.0 and D[1, 0] == 5.0 and D[0, 0] == 0.0,
          "duplicate COO entries must be summed")


def test_validation_errors():
    bad_calls = [
        lambda: CSR((2, 2), [1.0], [0, 1], [0, 1, 2]),
        lambda: CSR((2, 2), [1.0, 2.0], [0, 5], [0, 1, 2]),
        lambda: CSR((2, 2), [np.nan, 1.0], [0, 1], [0, 1, 2]),
        lambda: CSR((2, 2), [1.0, 2.0], [0, 1], [0, 2, 1]),
        lambda: CSR((-1, 2), [], [], [0]),
        lambda: CSR.from_coo((2, 2), [0], [0], [np.inf]),
        lambda: CSR.from_coo((2, 2), [0], [7], [1.0]),
        lambda: CSR.from_coo((2, 2), [0], [0], [1.0, 2.0]),
    ]
    for i, call in enumerate(bad_calls):
        try:
            call()
        except SparseMatrixError:
            pass
        else:
            raise TestFailure(f"bad construction #{i} did not raise")


def test_transpose_roundtrip():
    rng = np.random.default_rng(11)
    for trial in range(20):
        n, m = int(rng.integers(1, 40)), int(rng.integers(1, 40))
        density = rng.uniform(0.05, 1.0)
        k = max(int(density * n * m), 1)
        rr = rng.integers(0, n, k)
        cc = rng.integers(0, m, k)
        vv = rng.standard_normal(k)
        A = CSR.from_coo((n, m), rr, cc, vv)
        At = A.transpose()
        x = rng.standard_normal(m)
        y = rng.standard_normal(n)
        check_close(A.matvec(x), At.rmatvec(x), 1e-12, "A@x vs (A^T)^T@x")
        check_close(At.matvec(y), A.rmatvec(y), 1e-12, "At@y vs A^T@y")
        D = A.to_dense()
        check_close(At.to_dense(), D.T, 1e-12, "transpose dense")


def test_diagonal_extraction():
    rng = np.random.default_rng(13)
    for density in (0.15, 0.95):
        n = 37
        rr, cc = np.triu_indices(n, k=0)
        mask = (rr == cc) | (rng.random(len(rr)) < density * 0.5)
        v = rng.standard_normal(mask.sum())
        A = CSR.from_coo((n, n), rr[mask], cc[mask], v)
        A = CSR.from_coo((n, n),
                         np.concatenate([A.row_ids(), cc[mask]]),
                         np.concatenate([A.indices.astype(np.int64), rr[mask]]),
                         np.concatenate([v, v]))
        d1 = A.diagonal_vectorized()
        d2 = np.diag(A.to_dense())
        check_close(d1, d2, 1e-13, "diagonal vs dense")


def test_property_random_patterns():
    rng = np.random.default_rng(2024)
    eps = np.finfo(np.float64).eps
    worst_ratio = 0.0
    for trial in range(200):
        n = int(rng.integers(1, 60))
        m = int(rng.integers(1, 60))
        density = float(rng.uniform(0.0, 1.0))
        k = rng.binomial(n * m, density)
        rr = rng.integers(0, n, k)
        cc = rng.integers(0, m, k)
        vv = rng.standard_normal(k) * rng.choice([1.0, 1e6, 1e-6])
        A = CSR.from_coo((n, m), rr, cc, vv)
        x = rng.standard_normal(m)
        ref_dense = A.to_dense().dot(x)
        ref_scalar = A.matvec_reference(x)
        got_reduceat = A.matvec_reduceat(x)
        got_bincount = A.matvec(x)
        row_abs = CSR.from_coo((n, m), rr, cc, np.abs(vv)).matvec(np.abs(x))
        bound = 64.0 * eps * np.maximum(row_abs, np.max(row_abs, initial=0.0))
        bound = np.maximum(bound, 64.0 * eps)
        for name, got in (("reduceat", got_reduceat),
                          ("bincount", got_bincount),
                          ("scalar-vs-dense", ref_scalar)):
            err = np.abs(got - ref_dense)
            ratio = float(np.max(err / bound, initial=0.0)) if n else 0.0
            worst_ratio = max(worst_ratio, ratio)
            if ratio > 4.0:
                raise TestFailure(
                    f"property trial {trial} [{name}]: err/bound {ratio:.1f} "
                    f"(n={n}, m={m}, density={density:.2f})")
    print(f"    worst err/forward-error-bound over 200 trials: "
          f"{worst_ratio:.2f} (bound = 64*eps*sum|a_ij x_j|)")


TESTS = [
    test_empty_and_degenerate,
    test_edge_patterns,
    test_empty_row_positions,
    test_duplicates_summed,
    test_validation_errors,
    test_transpose_roundtrip,
    test_diagonal_extraction,
    test_property_random_patterns,
]


if __name__ == "__main__":
    from tests._runner import discover_and_run
    sys.exit(discover_and_run(["test_csr"]))
