"""Geometric multigrid for the 2D five-point Poisson equation (Dirichlet BCs).

Hierarchy: nested grids N = N_fine, (N_fine-1)/2, ... down to N_stop (odd).
Restriction: full weighting; Prolongation: bilinear interpolation.
Verified operator invariants: R == (1/4) * P^T exactly (checked numerically),
bilinear P reproduces affine fields exactly on interior fine nodes, and
boundary stencils are truncated consistently with homogeneous Dirichlet
ghosts. Coarse operators are rediscretized (classical geometric MG).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .cg import SolveResult
from .csr import CSR
from .dense import lu_solve_factored, lu_factor
from .problems import poisson2d


def restrict(v: np.ndarray, nc: int) -> np.ndarray:
    """Full-weighting restriction: fine grid (2*nc+1)^2 -> coarse nc^2."""
    nf = 2 * nc + 1
    a = np.asarray(v, dtype=np.float64).reshape(nf, nf)
    ap = np.pad(a, 1)

    def sl(lo):
        return slice(lo, lo + 2 * nc, 2)

    c = ap[sl(2), sl(2)]
    w = ap[sl(1), sl(2)]
    e = ap[sl(3), sl(2)]
    s = ap[sl(2), sl(1)]
    n = ap[sl(2), sl(3)]
    sw = ap[sl(1), sl(1)]
    se = ap[sl(3), sl(1)]
    nw = ap[sl(1), sl(3)]
    ne = ap[sl(3), sl(3)]
    rc = (4.0 * c + 2.0 * (w + e + s + n) + (sw + se + nw + ne)) / 16.0
    return rc.ravel()


def prolongate(vc: np.ndarray, nc: int) -> np.ndarray:
    """Bilinear prolongation: coarse nc^2 -> fine grid (2*nc+1)^2."""
    m = 2 * nc + 3
    rc = np.asarray(vc, dtype=np.float64).reshape(nc, nc)
    po = np.zeros((m, m))
    ev = slice(2, m - 1, 2)
    od = slice(1, m - 1, 2)
    po[ev, ev] = rc
    vm = np.zeros((nc + 1, nc))
    vm[:nc] += 0.5 * rc
    vm[1:] += 0.5 * rc
    po[od, ev] = vm
    hm = np.zeros((nc, nc + 1))
    hm[:, :nc] += 0.5 * rc
    hm[:, 1:] += 0.5 * rc
    po[ev, od] = hm
    cm = np.zeros((nc + 1, nc + 1))
    cm[:nc, :nc] += 0.25 * rc
    cm[1:, :nc] += 0.25 * rc
    cm[:nc, 1:] += 0.25 * rc
    cm[1:, 1:] += 0.25 * rc
    po[od, od] = cm
    return po[1:m - 1, 1:m - 1].ravel()


def explicit_intergrid_matrices(nc: int):
    """Assemble R (FW) and P (bilinear) as explicit CSR matrices (small nc)."""
    nf = (2 * nc + 1) ** 2
    eye_f = np.eye(nf)
    r_cols = [restrict(eye_f[:, j], nc) for j in range(nf)]
    R = CSR.from_dense(np.array(r_cols).T)
    eye_c = np.eye(nc * nc)
    p_rows = [prolongate(eye_c[:, j], nc) for j in range(nc * nc)]
    P = CSR.from_dense(np.array(p_rows).T)
    return R, P


@dataclass
class Level:
    N: int
    A: CSR
    red: np.ndarray
    black: np.ndarray
    diag: np.ndarray
    coarse_solve: object = None

    @property
    def n(self):
        return self.N * self.N


def _rb_indices(N: int):
    idx = np.arange(N * N, dtype=np.int32)
    ii = idx % N
    jj = idx // N
    color = (ii + jj) & 1
    return idx[color == 0].copy(), idx[color == 1].copy()


class PoissonHierarchy:
    def __init__(self, N_fine: int, n_stop: int = 3):
        if N_fine < 3 or N_fine % 2 == 0:
            raise ValueError("N_fine must be odd and >= 3")
        Ns = []
        N = N_fine
        while N > n_stop:
            if N % 2 == 0:
                raise ValueError("grid chain requires odd sizes")
            Ns.append(N)
            N = (N - 1) // 2
            if N < n_stop:
                raise ValueError(
                    f"N_fine={N_fine} does not reduce onto n_stop={n_stop}")
        Ns.append(N)
        self.levels = []
        for N in Ns:
            A, _h = poisson2d(N)
            red, black = _rb_indices(N)
            lv = Level(N=N, A=A, red=red, black=black,
                       diag=A.diagonal_vectorized())
            if N <= n_stop:
                lv.coarse_solve = (lu_factor(A.to_dense()))
            self.levels.append(lv)
        self.N_fine = N_fine

    @property
    def A_fine(self) -> CSR:
        return self.levels[0].A

    def rb_sweep(self, li: int, x: np.ndarray, b: np.ndarray,
                 reverse: bool = False) -> None:
        lv = self.levels[li]
        order = (lv.black, lv.red) if reverse else (lv.red, lv.black)
        for color in order:
            Ax = lv.A.matvec(x)
            x[color] = (b[color] - (Ax[color] - lv.diag[color] * x[color])) \
                / lv.diag[color]

    def jacobi_sweep(self, li: int, x: np.ndarray, b: np.ndarray,
                     omega: float = 2.0 / 3.0) -> None:
        lv = self.levels[li]
        Ax = lv.A.matvec(x)
        x[:] = x + omega * (b - Ax) / lv.diag

    def gs_sequential(self, li: int, x: np.ndarray, b: np.ndarray,
                      reverse: bool = False) -> None:
        rng = range(len(x) - 1, -1, -1) if reverse else range(len(x))
        lv = self.levels[li]
        indptr = lv.A.indptr.tolist()
        cols = lv.A.indices.tolist()
        data = lv.A.data.tolist()
        bl = b.tolist()
        xl = x.tolist()
        dl = lv.diag.tolist()
        for i in rng:
            s = bl[i]
            for k in range(indptr[i], indptr[i + 1]):
                c = cols[k]
                if c != i:
                    s -= data[k] * xl[c]
            xl[i] = s / dl[i]
        x[:] = xl

    def _smooth(self, li, x, b, smoother, nu, reverse_second):
        for s_i in range(nu):
            if smoother == "rbgs":
                rev = reverse_second and (s_i >= nu // 2)
                self.rb_sweep(li, x, b, reverse=rev)
            elif smoother == "jacobi":
                self.jacobi_sweep(li, x, b)
            elif smoother == "seqgs":
                rev = reverse_second and (s_i >= nu // 2)
                self.gs_sequential(li, x, b, reverse=rev)
            else:
                raise ValueError(smoother)

    def v_cycle(self, li: int, x: np.ndarray, b: np.ndarray, nu1: int = 2,
                nu2: int = 2, cycle: str = "V",
                smoother: str = "rbgs") -> None:
        lv = self.levels[li]
        if lv.coarse_solve is not None:
            LU, piv = lv.coarse_solve
            x[:] = lu_solve_factored(LU, piv, b)
            return
        self._smooth(li, x, b, smoother, nu1, False)
        rf = b - lv.A.matvec(x)
        nc = (lv.N - 1) // 2
        rc = restrict(rf, nc)
        ec = np.zeros(nc * nc)
        next_li = li + 1
        self.v_cycle(next_li, ec, rc, nu1, nu2, cycle, smoother)
        if cycle == "W":
            ec[:] = 0.0
            self.v_cycle(next_li, ec, rc, nu1, nu2, cycle, smoother)
        x += prolongate(ec, nc)
        self._smooth(li, x, b, smoother, nu2, True)

    def solve(self, b: np.ndarray, tol: float = 1e-8, maxiter: int = 100,
              cycle: str = "V", nu1: int = 2, nu2: int = 2,
              smoother: str = "rbgs"):
        t0 = time.perf_counter()
        b = np.asarray(b, dtype=np.float64)
        bnrm = float(np.linalg.norm(b))
        x = np.zeros(self.A_fine.shape[0])
        hist = []
        status = "maxiter"
        iters = maxiter
        if bnrm == 0.0:
            return SolveResult(x=x, iterations=0, relres=0.0, converged=True,
                               status="converged",
                               time_s=time.perf_counter() - t0,
                               relres_history=[0.0])
        for it in range(1, maxiter + 1):
            self.v_cycle(0, x, b, nu1, nu2, cycle, smoother)
            rel = float(np.linalg.norm(b - self.A_fine.matvec(x))) / bnrm
            hist.append(rel)
            if rel <= tol:
                status, iters = "converged", it
                break
        return SolveResult(x=x, iterations=iters, relres=hist[-1],
                           converged=(status == "converged"), status=status,
                           time_s=time.perf_counter() - t0,
                           relres_history=hist)


class MultigridPreconditioner:
    """One symmetric (damped-Jacobi-smoothed) V-cycle as an SPD preconditioner."""

    def __init__(self, hierarchy: PoissonHierarchy, omega: float = 2.0 / 3.0,
                 nu1: int = 1, nu2: int = 1):
        self.h = hierarchy
        self.omega = omega
        self.nu1 = nu1
        self.nu2 = nu2

    def apply(self, r: np.ndarray) -> np.ndarray:
        b = np.asarray(r, dtype=np.float64)
        x = np.zeros_like(b)
        self._top(0, x, b)
        return x

    def _top(self, li, x, b):
        lv = self.h.levels[li]
        if lv.coarse_solve is not None:
            LU, piv = lv.coarse_solve
            x[:] = lu_solve_factored(LU, piv, b)
            return
        for _ in range(self.nu1):
            self.h.jacobi_sweep(li, x, b, self.omega)
        rf = b - lv.A.matvec(x)
        nc = (lv.N - 1) // 2
        ec = self._rec(li + 1, restrict(rf, nc))
        x += prolongate(ec, nc)
        for _ in range(self.nu2):
            self.h.jacobi_sweep(li, x, b, self.omega)

    def _rec(self, li, b):
        lv = self.h.levels[li]
        x = np.zeros(lv.n)
        if lv.coarse_solve is not None:
            LU, piv = lv.coarse_solve
            return lu_solve_factored(LU, piv, b)
        for _ in range(self.nu1):
            self.h.jacobi_sweep(li, x, b, self.omega)
        rf = b - lv.A.matvec(x)
        nc = (lv.N - 1) // 2
        ec = self._rec(li + 1, restrict(rf, nc))
        x += prolongate(ec, nc)
        for _ in range(self.nu2):
            self.h.jacobi_sweep(li, x, b, self.omega)
        return x
