"""Sparse iterative linear solvers with a dense-ground-truth verification harness.

Modules:
    csr       - CSR matrix, dual matvec kernels + scalar reference
    dense     - dense LU direct solver (ground truth)
    problems  - structured/adversarial test problem generators
    precond   - Jacobi / SSOR / IC(0) preconditioners
    cg        - preconditioned conjugate gradient with honest status reporting
    multigrid - geometric multigrid for the 2D Poisson equation
    bench     - wall-clock and memory measurement helpers
    verify    - the full verification harness CLI
"""

from .csr import CSR, SparseMatrixError
from .cg import pcg, SolveResult

__all__ = ["CSR", "SparseMatrixError", "pcg", "SolveResult"]
