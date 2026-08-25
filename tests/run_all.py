"""Run the full test suite without any external test-framework dependency."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._runner import discover_and_run

MODULES = [
    "test_csr",
    "test_dense",
    "test_problems",
    "test_cg",
    "test_cg_theory",
    "test_multigrid",
    "test_robustness",
]

if __name__ == "__main__":
    t0 = time.perf_counter()
    code = discover_and_run(MODULES)
    print(f"total suite wall time: {time.perf_counter() - t0:.1f}s")
    sys.exit(code)
