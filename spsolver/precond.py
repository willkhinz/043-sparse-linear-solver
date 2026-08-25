"""Preconditioners for PCG: identity, Jacobi, SSOR, incomplete Cholesky (IC(0)).

All preconditioners expose `.apply(r)` approximating M^{-1} r for an SPD M.
Scalar multiples of M do not change PCG iterates, so scale factors are omitted.
Triangular operations are Python-loop based: these preconditioners target
moderate n (up to a few thousand); Jacobi is fully vectorized at any scale.
"""

from __future__ import annotations

import numpy as np

from .csr import CSR


class IdentityPrecond:
    def __init__(self, n: int):
        self.n = n

    def apply(self, r: np.ndarray) -> np.ndarray:
        return np.asarray(r, dtype=np.float64).copy()


class JacobiPrecond:
    def __init__(self, A: CSR):
        diag = A.diagonal_vectorized()
        self.n_zero_diag = int(np.sum(diag == 0.0))
        diag = np.where(diag == 0.0, 1.0, diag)
        if not np.all(np.isfinite(diag)):
            raise ValueError("Jacobi: non-finite diagonal")
        self.inv_diag = 1.0 / diag

    def apply(self, r: np.ndarray) -> np.ndarray:
        return self.inv_diag * np.asarray(r, dtype=np.float64)


def _strict_lower(A: CSR) -> CSR:
    mask = A.row_ids() > A.indices.astype(np.int64)
    return CSR.from_coo((A.shape[0], A.shape[1]),
                        A.row_ids()[mask],
                        A.indices[mask].astype(np.int64),
                        A.data[mask])


class _TriSolveMixin:
    _L: CSR
    _diag: np.ndarray

    def _forward(self, b: np.ndarray, omega: float,
                 unit: bool = False) -> np.ndarray:
        L, d = self._L, self._diag
        y = np.empty(len(b))
        indptr = L.indptr.tolist()
        indices = L.indices.tolist()
        data = L.data.tolist()
        bl = b.tolist()
        if not unit:
            dl = d.tolist()
        else:
            dl = [1.0] * len(b)
        for i in range(len(b)):
            s = bl[i]
            for k in range(indptr[i], indptr[i + 1]):
                s -= omega * data[k] * y[indices[k]]
            y[i] = s / dl[i]
        return y

    def _backward(self, b: np.ndarray, omega: float,
                  unit: bool = False) -> np.ndarray:
        Lt = self._Lt
        d = self._diag
        y = np.empty(len(b))
        indptr = Lt.indptr.tolist()
        indices = Lt.indices.tolist()
        data = Lt.data.tolist()
        bl = b.tolist()
        dl = [1.0] * len(b) if unit else d.tolist()
        for i in range(len(b) - 1, -1, -1):
            s = bl[i]
            for k in range(indptr[i], indptr[i + 1]):
                s -= omega * data[k] * y[indices[k]]
            y[i] = s / dl[i]
        return y


class SSORPrecond(_TriSolveMixin):
    """Symmetric SOR preconditioner M ~ (D+wL) D^-1 (D+wL)^T."""

    def __init__(self, A: CSR, omega: float = 1.0):
        if not (0.0 < omega < 2.0):
            raise ValueError("omega must be in (0, 2)")
        self.omega = omega
        self._L = _strict_lower(A)
        self._Lt = self._L.transpose()
        self._diag = A.diagonal_vectorized()
        if np.any(self._diag == 0.0):
            raise ValueError("SSOR requires nonzero diagonal")

    def apply(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        t = self._forward(r, self.omega)
        s = t / self._diag
        return self._backward(s, self.omega)


class IC0Precond(_TriSolveMixin):
    """Incomplete Cholesky with zero fill-in: M = (I+Lt) D (I+Lt)^T.

    Factorization follows Saad, Iterative Methods for Sparse Linear Systems,
    algorithm IC(0). Raises ValueError on a non-positive pivot, which happens
    exactly when A is not SPD-enough for the pattern-restricted factorization.
    """

    def __init__(self, A: CSR):
        n = A.shape[0]
        if A.shape[0] != A.shape[1]:
            raise ValueError("IC0 requires square matrix")
        diag_in = A.diagonal_vectorized()
        rows = []
        d = np.zeros(n)
        factor_rows: list[tuple[np.ndarray, np.ndarray]] = []
        indptr = A.indptr.tolist()
        indices_l = A.indices.tolist()
        data_l = A.data.tolist()
        for i in range(n):
            lo, hi = indptr[i], indptr[i + 1]
            cols_i = [indices_l[k] for k in range(lo, hi)]
            work = {}
            a_ii = None
            for k in range(lo, hi):
                c = indices_l[k]
                if c < i:
                    work[c] = data_l[k]
                elif c == i:
                    a_ii = data_l[k]
            if a_ii is None:
                raise ValueError(f"IC0: zero diagonal entry at row {i}")
            left_cols = sorted(work.keys())
            for k in left_cols:
                work[k] /= d[k]
                fk_cols, fk_vals = factor_rows[k]
                fk = dict(zip(fk_cols.tolist(), fk_vals.tolist()))
                for m in left_cols:
                    if m > k and m in fk:
                        work[m] -= work[k] * fk[m]
            acc = 0.0
            for k in left_cols:
                acc += work[k] * work[k] * d[k]
            piv = a_ii - acc
            if not np.isfinite(piv) or piv <= 0.0:
                raise ValueError(
                    f"IC0 failed: non-positive pivot {piv:.3e} at row {i}; "
                    "matrix may not be SPD or may be too indefinite "
                    "for a zero-fill factorization"
                )
            d[i] = piv
            fcols = np.array(left_cols, dtype=np.int32)
            fvals = np.array([work[c] for c in left_cols], dtype=np.float64)
            factor_rows.append((fcols, fvals))
        self._diag = d
        self.n = n
        lc = [len(fr[0]) for fr in factor_rows]
        indptr_f = np.concatenate(([0], np.cumsum(lc))).astype(np.int64)
        cols_f = (np.concatenate([fr[0] for fr in factor_rows])
                  if lc else np.zeros(0, np.int32))
        vals_f = (np.concatenate([fr[1] for fr in factor_rows])
                  if lc else np.zeros(0))
        self._L = CSR((n, n), vals_f, cols_f, indptr_f, skip_validation=True)
        self._Lt = self._L.transpose()

    def apply(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        t = self._forward(r, 1.0, unit=True)
        s = t / self._diag
        return self._backward(s, 1.0, unit=True)


def make_preconditioner(name: str, A: CSR, **kw):
    if name == "none":
        return IdentityPrecond(A.shape[0])
    if name == "jacobi":
        return JacobiPrecond(A)
    if name == "ssor":
        return SSORPrecond(A, kw.get("omega", 1.0))
    if name == "ic0":
        return IC0Precond(A)
    raise ValueError(f"unknown preconditioner {name!r}")
