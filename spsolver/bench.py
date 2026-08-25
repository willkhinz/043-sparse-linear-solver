"""Wall-clock / memory measurement helpers used by the verification harness."""

from __future__ import annotations

import contextlib
import resource
import sys
import time
import tracemalloc


def peak_rss_mb() -> float:
    """Process-wide peak RSS so far, in MB (watermark; monotone nondecreasing)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


class _Info(dict):
    pass


@contextlib.contextmanager
def measure(deep=False):
    """Context manager yielding an info dict filled on exit.

    deep=True enables tracemalloc for a precise Python-allocation peak
    (slower; use only around allocation-heavy sections).
    """
    info = _Info(wall_s=0.0, py_peak_mb=None)
    t0 = time.perf_counter()
    tm_on = False
    if deep:
        tracemalloc.start()
        tm_on = True
    try:
        yield info
    finally:
        info["wall_s"] = time.perf_counter() - t0
        info["peak_rss_mb"] = peak_rss_mb()
        if tm_on:
            cur, peak = tracemalloc.get_traced_memory()
            info["py_cur_mb"] = cur / (1024.0 ** 2)
            info["py_peak_mb"] = peak / (1024.0 ** 2)
            tracemalloc.stop()


def mb(nbytes: int) -> float:
    return nbytes / (1024.0 ** 2)
