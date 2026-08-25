"""Dense direct solver used as ground truth: LU with partial pivoting."""

from __future__ import annotations

import numpy as np


class SingularMatrixError(ValueError):
    pass


def lu_factor(A: np.ndarray):
    """In-place-style Doolittle LU with partial pivoting.

    Returns (LU, piv) where L and U are packed into LU and piv maps rows.
    Raises SingularMatrixError when a pivot column is numerically zero.
    """
    A = np.array(A, dtype=np.float64, copy=True)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError("A must be square")
    if not np.all(np.isfinite(A)):
        raise ValueError("non-finite entry in A")
    scale = np.max(np.abs(A)) if n else 0.0
    tiny = max(scale, 1.0) * n * np.finfo(np.float64).eps
    piv = np.arange(n)
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if abs(A[p, k]) <= tiny:
            raise SingularMatrixError(
                f"singular at pivot {k}: |pivot|={abs(A[p, k]):.3e} <= {tiny:.3e}"
            )
        if p != k:
            A[[k, p], :] = A[[p, k], :]
            piv[[k, p]] = piv[[p, k]]
        A[k + 1:, k] /= A[k, k]
        A[k + 1:, k + 1:] -= np.outer(A[k + 1:, k], A[k, k + 1:])
    if n and abs(A[n - 1, n - 1]) <= tiny:
        raise SingularMatrixError(f"singular last pivot {A[n-1, n-1]:.3e}")
    return A, piv


def lu_solve_factored(LU, piv, b: np.ndarray) -> np.ndarray:
    n = LU.shape[0]
    x = np.asarray(b, dtype=np.float64)[piv].copy()
    for i in range(1, n):
        x[i] -= LU[i, :i].dot(x[:i])
    for i in range(n - 1, -1, -1):
        x[i] = (x[i] - LU[i, i + 1:].dot(x[i + 1:])) / LU[i, i]
    return x


def lu_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A x = b exactly-ish via dense LU; ground truth for small n."""
    LU, piv = lu_factor(A)
    return lu_solve_factored(LU, piv, b)


def rel_residual(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    r = np.asarray(b, dtype=np.float64) - np.asarray(A, dtype=np.float64).dot(
        np.asarray(x, dtype=np.float64))
    denom = float(np.linalg.norm(np.asarray(b, dtype=np.float64)))
    if denom == 0.0:
        return float(np.linalg.norm(r))
    return float(np.linalg.norm(r) / denom)


def apply_permutation(piv, b: np.ndarray) -> np.ndarray:
    return np.asarray(b, dtype=np.float64)[piv]
