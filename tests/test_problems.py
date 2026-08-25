"""Problem generators: structure, spectra, and stated properties."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._runner import check, check_close, TestFailure
from spsolver.problems import (poisson1d, poisson2d, random_spd,
                               spd_with_spectrum, path_laplacian,
                               manufactured_poisson)


def test_poisson_structure():
    for N in (5, 8, 13):
        A, h = poisson2d(N)
        D = A.to_dense()
        check_close(D, D.T, 1e-14, f"poisson2d({N}) symmetry")
        check(np.allclose(np.diag(D), 4.0 / h ** 2), "diagonal 4/h^2")
        off = D - np.diag(np.diag(D))
        check(set(np.unique(off)) <= {0.0, -1.0 / h ** 2},
              "off-diagonals are 0 or -1/h^2")
        check(A.nnz == 5 * N * N - 4 * N, f"nnz of 5-point stencil N={N}")
    A1, h1 = poisson1d(10)
    ev = np.linalg.eigvalsh(A1.to_dense())
    k_expected = (2.0 / h1) ** 2 * np.sin(np.pi * h1 / 2.0 / (1.0 / (11))) ** 0 \
        if False else None
    ks = np.array([(2.0 / h1 ** 2) * (1 - np.cos(np.pi * k / 11))
                   for k in range(1, 11)])
    check_close(ev, ks, 1e-9, "1D Laplacian eigenvalues")


def test_random_spd_properties():
    rng = np.random.default_rng(17)
    for seed in range(6):
        n = 40
        A = random_spd(n, density=0.08, seed=seed)
        D = A.to_dense()
        check_close(D, D.T, 1e-12, f"random_spd seed={seed} symmetry")
        ev = np.linalg.eigvalsh(D)
        check(ev.min() > 0, f"random_spd seed={seed} not PD: min eig {ev.min()}")
        dom = np.abs(D).sum(axis=1) - 2 * np.abs(np.diag(D))
        check(np.all(np.diag(D) >= dom),
              f"random_spd seed={seed} not diagonally dominant")
    A = random_spd(30, density=0.1, seed=0, diag_spread=3.0)
    d = A.diagonal_vectorized()
    check(np.log10(d.max() / d.min()) > 3,
          "diag_spread should create wide diagonal scale variation")


def test_controlled_spectra():
    for dist in ("uniform", "geometric", "cluster"):
        n, kappa = 60, 1000.0
        A, lam = spd_with_spectrum(n, kappa, dist=dist, seed=42)
        ev = np.linalg.eigvalsh(A.to_dense())
        check(abs(ev.max() - lam.max()) < 1e-6 * kappa and
              abs(ev.min() - lam.min()) < 1e-6 * kappa + 1e-9,
              f"{dist}: eigenvalue range mismatch")
        if dist != "cluster":
            sorted_lam = np.sort(lam)
            check_close(ev, sorted_lam, 1e-7, f"{dist} full spectrum")
            cond = ev.max() / ev.min()
            check(abs(cond - kappa) / kappa < 1e-6, f"{dist} condition number")
        else:
            nc = int(0.9 * n)
            lo = np.sort(ev)[:nc]
            check(np.all((lo > 0.95) & (lo < 1.05)),
                  "cluster: 90% of eigenvalues should sit near 1")


def test_path_laplacian_singular():
    n = 25
    L = path_laplacian(n).to_dense()
    ev = np.linalg.eigvalsh(L)
    check(abs(ev.min()) < 1e-10, "path Laplacian must have zero eigenvalue")
    ones = np.ones(n)
    check(np.linalg.norm(L.dot(ones)) < 1e-10, "constant vector in nullspace")


def test_manufactured_rhs_consistency():
    N = 20
    A, b, u_exact, h = manufactured_poisson(N)
    disc_err = np.linalg.norm(A.matvec(u_exact) - b) / np.linalg.norm(b)
    check(disc_err < 5e-2,
          f"discrete operator applied to sampled solution should nearly "
          f"match f; rel diff {disc_err:.3f}")


TESTS = [
    test_poisson_structure,
    test_random_spd_properties,
    test_controlled_spectra,
    test_path_laplacian_singular,
    test_manufactured_rhs_consistency,
]

if __name__ == "__main__":
    from tests._runner import discover_and_run
    sys.exit(discover_and_run(["test_problems"]))
