"""Test-problem generators: Poisson stencils, controlled-spectra SPD matrices,
random sparse SPD systems, and adversarial cases."""

from __future__ import annotations

import numpy as np

from .csr import CSR


def poisson1d(N: int):
    """1D Laplacian -u'' with Dirichlet BCs on [0,1]; N interior points."""
    h = 1.0 / (N + 1)
    main = np.full(N, 2.0)
    off = np.full(N - 1, -1.0)
    rows = np.concatenate([np.arange(N), np.arange(N - 1), np.arange(1, N)])
    cols = np.concatenate([np.arange(N), np.arange(1, N), np.arange(N - 1)])
    vals = np.concatenate([main, off, off]) / h ** 2
    return CSR.from_coo((N, N), rows, cols, vals), h


def poisson2d(N: int):
    """2D five-point Laplacian on unit square, Dirichlet BCs, N x N interior."""
    h = 1.0 / (N + 1)
    invh2 = 1.0 / h ** 2
    jj, ii = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    jj, ii = jj.ravel(), ii.ravel()
    idx = (jj * N + ii).astype(np.int64)

    rows = [idx]
    cols = [idx]
    vals = [np.full(len(idx), 4.0)]
    for dc, dj, cond in (
        (-1, 0, ii > 0),
        (+1, 0, ii < N - 1),
        (0, -1, jj > 0),
        (0, +1, jj < N - 1),
    ):
        rows.append(idx[cond])
        cols.append((idx + dj * N + dc)[cond])
        vals.append(np.full(int(cond.sum()), -1.0))

    all_rows = np.concatenate(rows)
    all_cols = np.concatenate(cols)
    all_vals = np.concatenate(vals) * invh2
    return CSR.from_coo((N * N, N * N), all_rows, all_cols, all_vals), h


def path_laplacian(N: int) -> CSR:
    """Graph Laplacian of the path graph P_N: symmetric PSD, rank N-1."""
    deg = np.full(N, 2.0)
    deg[0] = deg[-1] = 1.0
    rows = np.concatenate([np.arange(N), np.arange(N - 1), np.arange(1, N)])
    cols = np.concatenate([np.arange(N), np.arange(1, N), np.arange(N - 1)])
    vals = np.concatenate([deg, np.full(N - 1, -1.0), np.full(N - 1, -1.0)])
    return CSR.from_coo((N, N), rows, cols, vals)


def random_spd(n: int, density: float, seed: int, shift: float = 1.0,
               diag_spread: float = 0.0) -> CSR:
    """Random sparse SPD matrix, strictly diagonally dominant after boosting.

    diag_spread > 0 scales row/col i by exp(spread*z_i), creating widely
    varying diagonal magnitudes (hard for plain CG, easy for Jacobi).
    """
    rng = np.random.default_rng(seed)
    iu, ju = np.triu_indices(n, k=1)
    m = len(iu)
    mask = rng.random(m) < density
    iu, ju = iu[mask], ju[mask]
    half = len(iu)
    v = rng.standard_normal(half)
    rows = np.concatenate([iu, ju, np.arange(n)])
    cols = np.concatenate([ju, iu, np.arange(n)])
    vals = np.concatenate([v, v, rng.uniform(1.0, 2.0, n)])
    if diag_spread > 0.0:
        s = np.exp(diag_spread * rng.standard_normal(n))
        sc = s[iu] * s[ju]
        vals[:half] = v * sc
        vals[half: 2 * half] = v * sc
        vals[2 * half:] = vals[2 * half:] * s[np.arange(n)] ** 2
    A = CSR.from_coo((n, n), rows, cols, vals)
    rowsum = np.bincount(A.row_ids(), weights=np.abs(A.data), minlength=n)
    boost = 0.5 * rowsum + shift
    d = np.arange(n)
    A = CSR.from_coo(
        (n, n),
        np.concatenate([A.row_ids(), d]),
        np.concatenate([A.indices.astype(np.int64), d]),
        np.concatenate([A.data, boost]),
    )
    return A


def spd_with_spectrum(n: int, kappa: float, dist: str = "uniform",
                      seed: int = 0):
    """SPD matrix A = Q diag(lam) Q^T with exactly known spectrum in [1, kappa].

    dist: 'uniform' | 'geometric' | 'cluster'
    Returns (CSR, lam).
    """
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        lam = np.linspace(1.0, kappa, n)
    elif dist == "geometric":
        lam = np.logspace(0.0, np.log10(kappa), n)
    elif dist == "cluster":
        nc = max(int(0.9 * n), 1)
        lam = np.concatenate([
            1.0 + 0.02 * (rng.random(nc) - 0.5) * 2.0,
            np.linspace(2.0, kappa, max(n - nc, 1)),
        ])
        rng.shuffle(lam)
    else:
        raise ValueError(f"unknown dist {dist}")
    Qraw = rng.standard_normal((n, n))
    Q, _ = np.linalg.qr(Qraw)
    A = (Q * lam).dot(Q.T)
    A = 0.5 * (A + A.T)
    return CSR.from_dense(A), lam


def indefinite_mixed(n: int, neg_frac: float, seed: int = 0) -> CSR:
    """Symmetric indefinite matrix with known inertia (breakdown tests)."""
    rng = np.random.default_rng(seed)
    lam = np.linspace(1.0, 10.0, n)
    signs = np.ones(n)
    signs[rng.permutation(n)[: int(neg_frac * n)]] = -1.0
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (Q * (lam * signs)).dot(Q.T)
    return CSR.from_dense(0.5 * (A + A.T))


def hilbert(n: int) -> CSR:
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return CSR.from_dense(1.0 / (i + j + 1.0))


def manufactured_poisson(N: int):
    """Poisson problem with exact solution u = sin(pi x) sin(pi y).

    Returns (A, b, u_exact_flat, h); f = -lap(u) = 2 pi^2 sin sin > 0.
    """
    A, h = poisson2d(N)
    xs = (np.arange(N) + 1) * h
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    u = np.sin(np.pi * X) * np.sin(np.pi * Y)
    b = (2.0 * np.pi ** 2) * u.ravel()
    return A, b, u.ravel(), h
