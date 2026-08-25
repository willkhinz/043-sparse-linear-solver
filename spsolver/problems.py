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
    """2D five-point Laplacian on unit square, Dirichlet BCs, N x N interior.

    Memory-lean assembly: slot-major triplets compressed by a validity mask,
    then one stable sort by row (column order within rows is preserved).
    """
    h = 1.0 / (N + 1)
    invh2 = 1.0 / h ** 2
    n = N * N
    jj, ii = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    jj, ii = jj.ravel(), ii.ravel()
    idx = (jj * N + ii).astype(np.int32)

    dirs = (
        (-N, jj > 0),
        (-1, ii > 0),
        (None, None),
        (+1, ii < N - 1),
        (+N, jj < N - 1),
    )
    slot_cols = np.empty((5, n), dtype=np.int32)
    slot_valid = np.empty((5, n), dtype=bool)
    slot_vals = np.empty((5, n), dtype=np.float64)
    for s_i, (off, cond) in enumerate(dirs):
        if off is None:
            slot_valid[s_i] = True
            slot_cols[s_i] = idx
            slot_vals[s_i] = 4.0
        else:
            slot_valid[s_i] = cond
            slot_cols[s_i] = idx + off
            slot_vals[s_i] = -1.0
    del ii, jj

    keep = slot_valid.ravel()
    del slot_valid
    rows = np.tile(idx, 5)[keep]
    cols_all = slot_cols.ravel()[keep]
    del slot_cols
    vals_all = slot_vals.ravel()[keep]
    del slot_vals, keep

    order = np.argsort(rows, kind="stable")
    counts = np.bincount(rows, minlength=n)
    del rows
    indices = cols_all[order]
    del cols_all
    data = vals_all[order]
    del vals_all, order
    data *= invh2
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    A = CSR((n, n), data, indices.astype(np.int32, copy=False),
            indptr, skip_validation=True)
    return A, h


def path_laplacian(N: int) -> CSR:
    """Graph Laplacian of the path graph P_N: symmetric PSD, rank N-1."""
    deg = np.full(N, 2.0)
    deg[0] = deg[-1] = 1.0
    rows = np.concatenate([np.arange(N), np.arange(N - 1), np.arange(1, N)])
    cols = np.concatenate([np.arange(N), np.arange(1, N), np.arange(N - 1)])
    vals = np.concatenate([deg, np.full(N - 1, -1.0), np.full(N - 1, -1.0)])
    return CSR.from_coo((N, N), rows, cols, vals)


def random_spd(n: int, density: float | None = None, seed: int = 0,
               shift: float = 1.0, diag_spread: float = 0.0,
               avg_degree: float | None = None) -> CSR:
    """Random sparse SPD matrix, strictly diagonally dominant after boosting.

    Entry sampling is O(nnz): either give avg_degree (off-diagonal partners
    per row, scales to millions of rows) or density (fraction of the upper
    triangle, only sensible for moderate n).
    diag_spread > 0 scales row/col i by exp(spread*z_i), creating widely
    varying diagonal magnitudes (hard for plain CG, easy for Jacobi).
    """
    rng = np.random.default_rng(seed)
    if avg_degree is not None:
        T = max(int(avg_degree * n), 2)
        iu = rng.integers(0, n, T, dtype=np.int32)
        ju = rng.integers(0, n, T, dtype=np.int32)
        keep = iu != ju
        iu, ju = iu[keep], ju[keep]
        del keep
    else:
        d = density if density is not None else 0.05
        m = n * (n - 1) // 2
        mask = rng.random(m) < d
        iu_all, ju_all = np.triu_indices(n, k=1)
        iu, ju = iu_all[mask].astype(np.int32), ju_all[mask].astype(np.int32)
    half = len(iu)
    v = rng.standard_normal(half)
    m_tot = 2 * half + n
    rows = np.empty(m_tot, dtype=np.int32)
    cols = np.empty(m_tot, dtype=np.int32)
    vals = np.empty(m_tot, dtype=np.float64)
    ar = np.arange(n, dtype=np.int32)
    rows[:half] = iu
    rows[half: 2 * half] = ju
    rows[2 * half:] = ar
    cols[:half] = ju
    cols[half: 2 * half] = iu
    cols[2 * half:] = ar
    vals[:half] = v
    vals[half: 2 * half] = v
    vals[2 * half:] = rng.uniform(1.0, 2.0, n)
    del iu, ju, v
    if diag_spread > 0.0:
        s = np.exp(diag_spread * rng.standard_normal(n))
        sc = s[rows[:half]] * s[cols[:half]]
        vals[:half] *= sc
        vals[half: 2 * half] *= sc
        vals[2 * half:] *= s[np.arange(n)] ** 2
        del s, sc
    off_rowsum = np.bincount(rows[: 2 * half],
                             weights=np.abs(vals[: 2 * half]),
                             minlength=n)
    vals[2 * half:] += off_rowsum + shift
    return CSR.from_coo((n, n), rows, cols, vals)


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
