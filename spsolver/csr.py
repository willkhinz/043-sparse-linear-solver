"""Compressed Sparse Row matrix with two independent, verified matvec kernels."""

from __future__ import annotations

import numpy as np


class SparseMatrixError(ValueError):
    pass


def _as_index_array(a, name):
    arr = np.ascontiguousarray(np.asarray(a))
    if arr.size == 0:
        return arr.astype(np.int64, copy=False)
    if arr.dtype.kind not in "iu":
        raise SparseMatrixError(f"{name} must be integer, got {arr.dtype}")
    return arr.astype(np.int64, copy=False)


class CSR:
    """Immutable CSR sparse matrix (float64 values, int index arrays)."""

    __slots__ = ("shape", "data", "indices", "indptr", "_row_ids")

    def __init__(self, shape, data, indices, indptr, *, skip_validation=False):
        nrows, ncols = int(shape[0]), int(shape[1])
        if nrows < 0 or ncols < 0:
            raise SparseMatrixError(f"invalid shape {shape}")
        data = np.ascontiguousarray(data, dtype=np.float64)
        indices = _as_index_array(indices, "indices").astype(np.int32, copy=False)
        indptr = _as_index_array(indptr, "indptr")
        if skip_validation:
            self.shape = (nrows, ncols)
            self.data = data
            self.indices = indices
            self.indptr = indptr
            self._row_ids = None
            return
        if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1:
            raise SparseMatrixError("data/indices/indptr must be 1-D")
        if len(indptr) != nrows + 1:
            raise SparseMatrixError(
                f"indptr has length {len(indptr)}, expected {nrows + 1}"
            )
        if indptr[0] != 0:
            raise SparseMatrixError("indptr[0] must be 0")
        if len(data) != len(indices):
            raise SparseMatrixError(
                f"data ({len(data)}) and indices ({len(indices)}) lengths differ"
            )
        if indptr[-1] != len(data):
            raise SparseMatrixError(
                f"indptr[-1]={indptr[-1]} != nnz={len(data)}"
            )
        if nrows > 0 and np.any(np.diff(indptr) < 0):
            raise SparseMatrixError("indptr must be nondecreasing")
        if len(indices) and (indices.min() < 0 or indices.max() >= ncols):
            raise SparseMatrixError("column index out of bounds")
        if not np.all(np.isfinite(data)):
            raise SparseMatrixError("non-finite entry in data")
        self.shape = (nrows, ncols)
        self.data = data
        self.indices = indices
        self.indptr = indptr.astype(np.int64, copy=False)
        self._row_ids = None

    @classmethod
    def from_coo(cls, shape, rows, cols, vals):
        """Build CSR from triplets; duplicate (row, col) entries are summed."""
        nrows, ncols = int(shape[0]), int(shape[1])
        rows = _as_index_array(rows, "rows")
        cols = _as_index_array(cols, "cols")
        vals = np.asarray(vals, dtype=np.float64)
        if not (len(rows) == len(cols) == len(vals)):
            raise SparseMatrixError("rows/cols/vals length mismatch")
        if len(rows):
            if rows.min() < 0 or rows.max() >= nrows:
                raise SparseMatrixError("row index out of bounds")
            if cols.min() < 0 or cols.max() >= ncols:
                raise SparseMatrixError("col index out of bounds")
            if not np.all(np.isfinite(vals)):
                raise SparseMatrixError("non-finite value in COO input")
        order = np.lexsort((cols, rows))
        r, c, v = rows[order], cols[order], vals[order]
        if len(r) == 0:
            return cls((nrows, ncols), np.zeros(0), np.zeros(0, np.int32),
                       np.zeros(nrows + 1, np.int64))
        fresh = np.empty(len(r), dtype=bool)
        fresh[0] = True
        if len(r) > 1:
            fresh[1:] = (r[1:] != r[:-1]) | (c[1:] != c[:-1])
        uniq = np.flatnonzero(fresh)
        data = np.add.reduceat(v, uniq)
        keys = r[uniq]
        indptr = np.searchsorted(keys, np.arange(nrows + 1))
        return cls((nrows, ncols), data, c[uniq].astype(np.int32),
                   indptr)

    @classmethod
    def from_dense(cls, dense, tol=0.0):
        d = np.asarray(dense, dtype=np.float64)
        if d.ndim != 2:
            raise SparseMatrixError("dense input must be 2-D")
        rr, cc = np.nonzero(np.abs(d) > tol)
        return cls.from_coo(d.shape, rr, cc, d[rr, cc])

    @property
    def nnz(self) -> int:
        return int(self.indptr[-1])

    @property
    def nbytes(self) -> int:
        return self.data.nbytes + self.indices.nbytes + self.indptr.nbytes

    def row_ids(self) -> np.ndarray:
        """Expanded per-entry row index array (cached), length nnz."""
        if self._row_ids is None or len(self._row_ids) != self.nnz:
            counts = np.diff(self.indptr)
            self._row_ids = np.repeat(np.arange(self.shape[0], dtype=np.int64),
                                      counts)
        return self._row_ids

    def matvec(self, x) -> np.ndarray:
        """y = A @ x via per-row accumulation (np.bincount)."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1 or len(x) != self.shape[1]:
            raise ValueError(f"x has shape {x.shape}, expected ({self.shape[1]},)")
        if self.nnz == 0 or self.shape[0] == 0:
            return np.zeros(self.shape[0], dtype=np.float64)
        prod = self.data * x[self.indices]
        out = np.bincount(self.row_ids(), weights=prod,
                          minlength=self.shape[0])
        return out.astype(np.float64, copy=False)

    def matvec_reduceat(self, x) -> np.ndarray:
        """Independent kernel: y = A @ x via segmented reduction.

        A zero sentinel is appended so empty-row offsets stay in range;
        empty-row outputs are then explicitly zeroed (reduceat cannot
        express zero-length segments directly).
        """
        x = np.asarray(x, dtype=np.float64)
        if len(x) != self.shape[1]:
            raise ValueError(f"x has len {len(x)}, expected {self.shape[1]}")
        nrows = self.shape[0]
        if self.nnz == 0 or nrows == 0:
            return np.zeros(nrows, dtype=np.float64)
        starts = self.indptr[:-1]
        prod = np.append(self.data * x[self.indices], 0.0)
        seg = np.add.reduceat(prod, starts)
        seg[starts == self.indptr[1:]] = 0.0
        return seg

    def matvec_bincount(self, x) -> np.ndarray:
        """Alias of matvec kept under its descriptive name."""
        return self.matvec(x)

    def matvec_reference(self, x) -> np.ndarray:
        """Scalar Python loop; O(nnz) ground-truth kernel for verification."""
        x = np.asarray(x, dtype=np.float64)
        out = np.zeros(self.shape[0], dtype=np.float64)
        indptr = self.indptr.tolist()
        data = self.data.tolist()
        indices = self.indices.tolist()
        xl = x.tolist()
        for i in range(self.shape[0]):
            s = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                s += data[k] * xl[indices[k]]
            out[i] = s
        return out

    def rmatvec(self, x) -> np.ndarray:
        """y = A.T @ x."""
        x = np.asarray(x, dtype=np.float64)
        if len(x) != self.shape[0]:
            raise ValueError(f"x has len {len(x)}, expected {self.shape[0]}")
        prod = self.data * x[self.row_ids()]
        return np.bincount(self.indices.astype(np.int64, copy=False),
                           weights=prod, minlength=self.shape[1])

    def diagonal_vectorized(self) -> np.ndarray:
        n = min(self.shape)
        if self.nnz == 0:
            return np.zeros(n)
        rows = self.row_ids()
        mask = rows == self.indices
        return np.bincount(rows[mask], weights=self.data[mask],
                           minlength=n)[:n]

    def transpose(self) -> "CSR":
        if self.nnz == 0:
            return CSR((self.shape[1], self.shape[0]), np.zeros(0),
                       np.zeros(0, np.int32),
                       np.zeros(self.shape[1] + 1, np.int64))
        order = np.argsort(self.indices, kind="stable")
        data_t = self.data[order]
        cols_t = self.row_ids()[order]
        counts = np.bincount(self.indices, minlength=self.shape[1])
        indptr_t = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        return CSR((self.shape[1], self.shape[0]), data_t,
                   cols_t.astype(np.int32), indptr_t, skip_validation=True)

    def to_dense(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=np.float64)
        rows = self.row_ids()
        np.add.at(out, (rows, self.indices.astype(np.int64, copy=False)),
                  self.data)
        return out

    def __matmul__(self, x):
        if isinstance(x, np.ndarray) and x.ndim == 1:
            return self.matvec(x)
        return NotImplemented

    def __repr__(self):
        return f"CSR(shape={self.shape}, nnz={self.nnz})"
