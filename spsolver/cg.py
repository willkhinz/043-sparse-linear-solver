"""Preconditioned Conjugate Gradient with honest convergence reporting."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SolveResult:
    x: np.ndarray
    iterations: int
    relres: float
    converged: bool
    status: str
    time_s: float
    relres_history: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def _check_system(A, b: np.ndarray) -> np.ndarray:
    n, m = A.shape
    if n != m:
        raise ValueError(f"matrix must be square, got {A.shape}")
    b = np.asarray(b, dtype=np.float64)
    if b.ndim != 1 or len(b) != n:
        raise ValueError(f"b has shape {b.shape}, expected ({n},)")
    if not np.all(np.isfinite(b)):
        raise ValueError("non-finite entries in b")
    return b


def pcg(A, b, M=None, *, tol=1e-10, maxiter=None, x0=None,
        track_history=False, on_iterate=None) -> SolveResult:
    """Solve A x = b for SPD A via preconditioned conjugate gradients.

    Convergence test: ||b - A x||_2 <= tol * ||b||_2 (or absolute if b == 0).
    Never silently claims success: `status` distinguishes converged,
    maxiter exhaustion, and breakdown (non-positive curvature detected).
    """
    t0 = time.perf_counter()
    b = _check_system(A, b)
    n = A.shape[0]
    bnrm = float(np.linalg.norm(b))
    if maxiter is None:
        maxiter = int(min(max(200, 5 * n), 20000))
    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.asarray(x0, dtype=np.float64).copy()
        if x.shape != (n,):
            raise ValueError("x0 has wrong shape")
        if not np.all(np.isfinite(x)):
            raise ValueError("non-finite entries in x0")
    if M is None:
        M = _Identity(n)

    r = b - A.matvec(x)
    history = [float(np.linalg.norm(r)) / bnrm] if track_history else []
    def finish(iters, status):
        rel = float(np.linalg.norm(b - A.matvec(x))) / bnrm if bnrm > 0 else 0.0
        converged = rel <= tol
        if status == "converged" and not converged:
            status = "maxiter"
        return SolveResult(x=x, iterations=iters, relres=rel,
                           converged=converged, status=status,
                           time_s=time.perf_counter() - t0,
                           relres_history=history)

    if bnrm == 0.0:
        r[:] = 0.0
        return finish(0, "converged")
    if float(np.linalg.norm(r)) <= tol * bnrm:
        return finish(0, "converged")

    z = M.apply(r)
    p = z.copy()
    rz = float(np.dot(r, z))
    for it in range(1, maxiter + 1):
        Ap = A.matvec(p)
        pap = float(np.dot(p, Ap))
        if pap <= 0.0:
            res = finish(it - 1, "breakdown_nonpos_curvature")
            res.extra["pap"] = pap
            return res
        alpha = rz / pap
        x += alpha * p
        r -= alpha * Ap
        rn = float(np.linalg.norm(r))
        if track_history:
            history.append(rn / bnrm)
        if on_iterate is not None:
            on_iterate(it, x.copy(), rn / bnrm)
        if rn <= tol * bnrm:
            return finish(it, "converged")
        z = M.apply(r)
        rz_new = float(np.dot(r, z))
        if rz_new <= 0.0 and rn > tol * bnrm:
            res = finish(it, "breakdown_nonpos_curvature")
            res.extra["rz"] = rz_new
            return res
        beta = rz_new / rz
        rz = rz_new
        p = z + beta * p
    return finish(maxiter, "maxiter")


class _Identity:
    def __init__(self, n):
        self.n = n

    def apply(self, r):
        return np.asarray(r, dtype=np.float64)


def a_norm(A, v: np.ndarray) -> float:
    return float(np.sqrt(max(np.dot(v, A.matvec(v)), 0.0)))
