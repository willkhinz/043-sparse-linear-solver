"""Shared test infrastructure: strict FP-error mode, assertion helpers, runner."""

from __future__ import annotations

import sys
import time
import warnings
import traceback

import numpy as np

np.seterr(all="raise")
warnings.simplefilter("error")


class TestFailure(AssertionError):
    pass


def check(cond, msg):
    if not cond:
        raise TestFailure(msg)


def check_close(actual, expected, rtol, msg):
    if not np.allclose(actual, expected, rtol=rtol, atol=0):
        err = np.max(np.abs(np.asarray(actual) - np.asarray(expected)))
        raise TestFailure(f"{msg}: max abs err {err:.3e} exceeds rtol {rtol}")


def run_functions(funcs):
    failures = []
    t_start = time.perf_counter()
    for fn in funcs:
        t0 = time.perf_counter()
        try:
            fn()
            dt = time.perf_counter() - t0
            print(f"  PASS {fn.__name__} ({dt:.2f}s)")
        except Exception:
            dt = time.perf_counter() - t0
            tb = traceback.format_exc(limit=3)
            failures.append((fn.__name__, tb))
            print(f"  FAIL {fn.__name__} ({dt:.2f}s)")
    return failures, time.perf_counter() - t_start


def discover_and_run(module_names):
    overall_failures = []
    print("strict FP mode: np.seterr(all='raise'), warnings->errors")
    for mod_name in module_names:
        full = mod_name if "." in mod_name else f"tests.{mod_name}"
        mod = __import__(full, fromlist=["TESTS"])
        funcs = getattr(mod, "TESTS", [])
        print(f"[{mod_name}] {len(funcs)} tests")
        fails, dt = run_functions(funcs)
        overall_failures.extend((f"{mod_name}.{n}", tb) for n, tb in fails)
    print()
    if overall_failures:
        print(f"FAILURES ({len(overall_failures)}):")
        for name, tb in overall_failures:
            print(f"--- {name}")
            print(tb)
        return 1
    print("ALL TESTS PASSED")
    return 0
