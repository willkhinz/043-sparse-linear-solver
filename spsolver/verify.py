"""Verification harness CLI: runs all measurement/verification sections and
prints a machine-checkable report with measured numbers only.

Usage:
    python3 -m spsolver.verify [--quick|--full] [--sections a,b,c] [--json PATH]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from contextlib import contextmanager

import numpy as np

np.seterr(all="raise")
warnings.simplefilter("error")

from . import bench
from .cg import pcg
from .csr import CSR
from .dense import lu_solve
from .multigrid import (PoissonHierarchy, MultigridPreconditioner,
                        explicit_intergrid_matrices, restrict, prolongate)
from .precond import make_preconditioner
from .problems import (hilbert, indefinite_mixed, manufactured_poisson,
                       path_laplacian, poisson1d, poisson2d, random_spd,
                       spd_with_spectrum)


class HarnessFailure(AssertionError):
    pass


def req(cond, msg):
    if not cond:
        raise HarnessFailure(msg)


@contextmanager
def section(name, results, failures):
    t0 = time.perf_counter()
    print(f"\n=== {name} " + "=" * max(0, 66 - len(name)))
    rows: list[tuple[str, object]] = []
    try:
        yield rows
        status = "PASS"
    except HarnessFailure as e:
        status = f"FAIL ({e})"
        failures.append(f"{name}: {e}")
    finally:
        dt = time.perf_counter() - t0
    for label, value in rows:
        print(f"    {label:<46} {value}")
    print(f"    [section {status}, wall {dt:.2f}s]")
    results[name] = {"status": status.split(" ")[0], "wall_s": round(dt, 3),
                     "rows": [(l, str(v)) for l, v in rows]}
    gc.collect()


def _fmt(x, spec=".3g"):
    return format(x, spec)


# ---------------------------------------------------------------- sections --


def sec_csr_matvec(rows, quick):
    rng = np.random.default_rng(2024)
    eps = np.finfo(np.float64).eps
    trials = 60 if quick else 300
    worst = 0.0
    edge_cases = [
        ((4, 4), [0, 1, 2, 3], [0, 1, 2, 3], [1., 2., 3., 4.]),
        ((3, 5), [1], [4], [9.]),
        ((5, 5), [], [], []),
        ((6, 6), [0, 2, 4], [1, 3, 5], [7., 8., 9.]),
        ((3, 3), [0] * 3 + [1] * 3 + [2] * 3, [0, 1, 2] * 3,
         list(range(1, 10))),
        ((4, 4), [1, 1, 1, 1], [0, 1, 2, 3], [10., 20., 30., 40.]),
    ]
    checked = 0
    for shape, r, c, v in edge_cases:
        A = CSR.from_coo(shape, r, c, v)
        x = rng.standard_normal(shape[1])
        ref = A.to_dense().dot(x)
        row_abs = CSR.from_coo(shape, r, c, np.abs(v)).matvec(np.abs(x))
        bound = np.maximum(64 * eps * np.maximum(row_abs, 64 * eps), 1e-300)
        for kern in ("matvec", "matvec_reduceat", "matvec_reference"):
            got = getattr(A, kern)(x)
            worst = max(worst, float(np.max(
                np.abs(got - ref) / bound, initial=0.0)))
            checked += 1
        if A.nnz and not np.allclose(A.matvec(x), ref, rtol=1e-9, atol=0):
            req(False, f"edge case {shape} disagrees with dense")
    for trial in range(trials):
        n = int(rng.integers(1, 200))
        m = int(rng.integers(1, 200))
        density = float(rng.uniform(0.0, 1.0))
        k = rng.binomial(min(n * m, 8000), min(density, 0.5))
        rr = rng.integers(0, n, k)
        cc = rng.integers(0, m, k)
        vv = rng.standard_normal(k) * rng.choice([1.0, 1e6, 1e-6])
        A = CSR.from_coo((n, m), rr, cc, vv)
        x = rng.standard_normal(m)
        ref = A.to_dense().dot(x)
        ref_scalar = A.matvec_reference(x)
        row_abs = CSR.from_coo((n, m), rr, cc, np.abs(vv)).matvec(np.abs(x))
        bound = np.maximum(64 * eps * row_abs, 64 * eps)
        got_v = A.matvec(x)
        got_r = A.matvec_reduceat(x)
        worst = max(worst,
                    float(np.max(np.abs(got_v - ref) / bound, initial=0)),
                    float(np.max(np.abs(got_r - ref) / bound, initial=0)),
                    float(np.max(np.abs(ref_scalar - ref) / bound, initial=0)))
        y = rng.standard_normal(n)
        At_dense_err = np.max(np.abs(A.rmatvec(y) -
                                     A.to_dense().T.dot(y))) / max(
            np.max(np.abs(A.to_dense().T.dot(y))), 1e-300)
        worst = max(worst, At_dense_err / (64 * eps))
        req(np.isfinite(worst) and worst <= 8.0,
            f"trial {trial}: kernels disagree beyond forward-error bound "
            f"(ratio {worst:.1f})")
    rows.append(("adversarial edge patterns", len(edge_cases)))
    rows.append(("random property trials", trials))
    rows.append(("worst err / (64*eps*sum|a_ij x_j|)", _fmt(worst)))
    req(worst <= 8.0, f"kernels exceed forward-error bound: {worst:.2f}")


def sec_dense_ground_truth(rows, quick):
    rng = np.random.default_rng(31)
    sizes = list(range(1, 30)) if quick else list(range(1, 90))
    worst = 0.0
    for n in sizes:
        A = rng.standard_normal((n, n))
        b = rng.standard_normal(n)
        x = lu_solve(A, b)
        worst = max(worst, float(np.linalg.norm(A.dot(x) - b) /
                                 max(np.linalg.norm(b), 1e-300)))
    rows.append(("sizes tested", f"n = 1..{max(sizes)}"))
    rows.append(("worst relative residual", _fmt(worst)))
    req(worst < 1e-11, f"dense LU residual too large: {worst:.2e}")


def sec_cg_vs_dense(rows, quick):
    rng = np.random.default_rng(99)
    cases = []
    for N in ((15,) if quick else (15, 25)):
        cases.append((poisson2d(N)[0], f"poisson2d N={N}"))
    for seed in range(2 if quick else 6):
        cases.append((random_spd(80, density=0.06, seed=seed),
                      f"random_spd n=80 s={seed}"))
    for kappa in ((100.0,) if quick else (10.0, 500.0)):
        A, _ = spd_with_spectrum(70, kappa, "uniform", seed=int(kappa))
        cases.append((A, f"spectrum k={kappa:.0f}"))

    table = []
    worst = 0.0
    for A, name in cases:
        b = rng.standard_normal(A.shape[0])
        xd = lu_solve(A.to_dense(), b)
        res = pcg(A, b, tol=1e-11, maxiter=20000)
        err = float(np.linalg.norm(res.x - xd) / np.linalg.norm(xd))
        worst = max(worst, err)
        relres_claim = res.relres
        req(res.status == "converged",
            f"{name}: CG did not converge ({res.status})")
        req(err < 1e-6,
            f"{name}: iterative solution deviates from dense LU "
            f"(rel err {err:.2e})")
        table.append((name, A.shape[0], A.nnz, res.iterations, err))
    rows.append(("systems verified against dense LU", len(table)))
    for name, n, nnz, it, err in table:
        print(f"      {name:<22} n={n:<5d} nnz={nnz:<7d} it={it:<4d} "
              f"|x-x_lu|/|x_lu|={err:.2e}")
    rows.append(("worst |x_cg - x_lu|/|x_lu|", _fmt(worst)))
    req(worst < 1e-6, f"ground-truth deviation too large: {worst:.2e}")


def sec_cg_theory(rows, quick):
    deltas = 1e-8
    kappas = (30.0, 100.0) if quick else (10.0, 30.0, 100.0, 300.0, 1000.0)

    def iters_to_reduction(kappa, dist, seed, n):
        A, _ = spd_with_spectrum(n, kappa, dist, seed=seed)
        rng = np.random.default_rng(77 + seed)
        b = rng.standard_normal(n)
        xs = pcg(A, b, tol=1e-13, maxiter=20 * n).x
        errs = []

        def cb(k, xk, rr):
            e = xk - xs
            errs.append(float(np.sqrt(max(np.dot(e, A.matvec(e)), 0.0))))

        pcg(A, b, tol=1e-13, maxiter=20 * n, on_iterate=cb)
        e0 = errs[0]
        ks = [k for k, e in enumerate(errs, start=1) if e / e0 <= deltas]
        return ks[0] if ks else None

    print("      uniform spectrum; bound = ceil(0.5*sqrt(kappa)*ln(2/delta))")
    ratios = []
    for kappa in kappas:
        n = 150 if kappa <= 1000 else 400
        k = iters_to_reduction(kappa, "uniform", int(kappa), n)
        req(k is not None, f"kappa={kappa}: target never reached")
        bound = 0.5 * np.sqrt(kappa) * np.log(2 / deltas)
        ratio = k / bound
        ratios.append(ratio)
        print(f"      kappa={kappa:>7.0f}: measured={k:>4d}  "
              f"bound={bound:>5.0f}  ratio={ratio:.2f}")
        req(ratio <= 1.15,
            f"THEOREM VIOLATION at kappa={kappa}: {k} > 1.15*{bound:.0f}")
        if kappa <= 30:
            req(0.65 <= ratio <= 1.15,
                f"kappa={kappa}: near-tight regime expected, ratio={ratio:.2f}")
    rows.append(("kappa values probed", len(kappas)))
    rows.append(("measured/bound ratio (min..max)",
                 f"{min(ratios):.2f}..{max(ratios):.2f}"))

    kc = iters_to_reduction(1000.0, "cluster", 0, 150)
    ku = iters_to_reduction(1000.0, "uniform", 5, 150)
    bound = 0.5 * np.sqrt(1000.0) * np.log(2 / deltas)
    print(f"      clustered spectrum kappa=1000: cluster={kc} vs "
          f"uniform={ku} vs bound={bound:.0f}")
    req(kc is not None and kc < 0.35 * bound,
        "clustered spectrum should converge far below the worst-case bound")
    rows.append(("cluster/uniform iterations @kappa=1e3", f"{kc} / {ku}"))


def sec_precond_effect(rows, quick):
    rng = np.random.default_rng(50)
    Nd = 31
    Ad = poisson2d(Nd)[0]
    bd = rng.standard_normal(Ad.shape[0])
    xd = lu_solve(Ad.to_dense(), bd)

    def run(A, b, pname):
        M = make_preconditioner(pname, A)
        t0 = time.perf_counter()
        res = pcg(A, b, M, tol=1e-10, maxiter=50000)
        return res, time.perf_counter() - t0

    print(f"      2D Poisson N={Nd} (n={Ad.shape[0]}), dense-LU reference:")
    base_iters = None
    for pname in ("none", "jacobi", "ssor", "ic0"):
        res, dt = run(Ad, bd, pname)
        err = float(np.linalg.norm(res.x - xd) / np.linalg.norm(xd))
        req(res.converged and err < 1e-7,
            f"precond {pname}: status={res.status} err={err:.2e}")
        if pname == "none":
            base_iters = res.iterations
        print(f"      {pname:<8s} iters={res.iterations:<5d} wall={dt:6.2f}s "
              f"err_vs_lu={err:.1e}")
    del xd

    Np = 31 if quick else 63
    A = poisson2d(Np)[0]
    b = rng.standard_normal(A.shape[0])
    ref = pcg(A, b, tol=1e-13, maxiter=50000)
    req(ref.converged, "reference CG failed")
    print(f"      2D Poisson N={Np} (n={A.shape[0]}), "
          f"iteration counts (reference: CG@tol1e-13):")
    for pname in ("none", "jacobi", "ssor", "ic0"):
        res, dt = run(A, b, pname)
        err = float(np.linalg.norm(res.x - ref.x) / np.linalg.norm(ref.x))
        req(res.converged and err < 1e-6,
            f"precond {pname}@N={Np}: status={res.status} err={err:.2e}")
        print(f"      {pname:<8s} iters={res.iterations:<5d} wall={dt:6.2f}s "
              f"err_vs_ref={err:.1e}")
    H = PoissonHierarchy(Np)
    Mmg = MultigridPreconditioner(H)
    t0 = time.perf_counter()
    res_mg = pcg(A, b, Mmg, tol=1e-10, maxiter=50000)
    dt_mg = time.perf_counter() - t0
    print(f"      mg-vcycle iters={res_mg.iterations:<5d} wall={dt_mg:6.2f}s")
    req(res_mg.iterations < 0.2 * base_iters,
        f"MG preconditioner weak: {res_mg.iterations} vs plain {base_iters}")
    del H, Mmg, A, b, ref, res, res_mg

    B = random_spd(400, seed=11, diag_spread=3.0, shift=1.0)
    bb = rng.standard_normal(400)
    rp = pcg(B, bb, tol=1e-10, maxiter=100000)
    rj = pcg(B, bb, make_preconditioner("jacobi", B),
             tol=1e-10, maxiter=100000)
    print(f"      spread-diagonal random SPD n=400:")
    print(f"        none   iters={rp.iterations:<6d} status={rp.status}")
    print(f"        jacobi iters={rj.iterations:<6d} status={rj.status}")
    req(rj.converged and rj.iterations < 0.35 * rp.iterations,
        f"Jacobi ineffective on spread diagonals: {rj.iterations} vs "
        f"{rp.iterations}")
    rows.append(("poisson2d N=31 plain -> ic0/mg-cg",
                 f"see table above ({base_iters} plain)"))
    rows.append(("spread-diag none -> jacobi iters",
                 f"{rp.iterations} -> {rj.iterations}"))


def sec_multigrid(rows, quick):
    rng = np.random.default_rng(37)
    sizes = (31, 63) if quick else (31, 63, 127, 255, 511)
    cyc, secs, cg_it = {}, {}, {}
    for N in sizes:
        H = PoissonHierarchy(N)
        b = rng.standard_normal(H.A_fine.shape[0])
        t0 = time.perf_counter()
        res = H.solve(b, tol=1e-8, maxiter=100)
        dt = time.perf_counter() - t0
        req(res.converged, f"N={N}: MG failed ({res.status})")
        cyc[N] = res.iterations
        secs[N] = dt
        dof = N * N
        per_cycle_ms = 1000 * dt / res.iterations
        cgres = pcg(H.A_fine, b, tol=1e-8, maxiter=20000)
        req(cgres.converged, f"N={N}: plain CG failed ({cgres.status})")
        cg_it[N] = cgres.iterations
        print(f"      N={N:<5d} dof={dof:<9,d} MG_cycles={res.iterations:<3d} "
              f"CG_iters={cgres.iterations:<5d} "
              f"mg_total={dt:6.2f}s per_cycle={per_cycle_ms:7.1f}ms")
        del H, b, res, cgres
    vals = list(cyc.values())
    ratio = max(vals) / min(vals)
    req(ratio <= 1.6,
        f"GRID INDEPENDENCE VIOLATED: cycle counts {cyc} (ratio {ratio:.2f})")
    rows.append(("V-cycles by N", " ".join(str(cyc[N]) for N in sorted(cyc))))
    rows.append(("CG iters by N (contrast)", " ".join(str(cg_it[N])
                                                      for N in sorted(cg_it))))
    rows.append(("grid-independence max/min", _fmt(ratio)))

    errs = {}
    for N in (15, 31, 63):
        A, bb, u_ex, h = manufactured_poisson(N)
        Hm = PoissonHierarchy(N)
        res = Hm.solve(bb, tol=1e-12, maxiter=100)
        req(res.converged, f"manufactured N={N} failed")
        errs[N] = float(np.sqrt(np.sum((res.x - u_ex) ** 2)) * h)
    o = sorted(errs)
    order_ratio = errs[o[0]] / errs[o[1]]
    req(2.5 < order_ratio < 6.0,
        f"expected O(h^2) discretization (~4x per refinement), got "
        f"{order_ratio:.2f}")
    rows.append(("discretization error ratio h->h/2", _fmt(order_ratio) +
                 " (ideal 4 = O(h^2))"))


def sec_robustness(rows, quick):
    def truthful(res, tol, label):
        if res.converged:
            req(res.relres <= tol * 1.000001,
                f"{label}: claims converged but relres={res.relres:.2e}")
        else:
            req(res.relres > tol or res.status.startswith("breakdown"),
                f"{label}: failure status but relres meets tolerance?!")
        return res

    rng = np.random.default_rng(61)
    statuses = []
    brk = 0
    for seed in range(3):
        A = indefinite_mixed(80, 0.25, seed=seed)
        b = rng.standard_normal(80)
        r = truthful(pcg(A, b, tol=1e-10, maxiter=5000),
                     1e-10, f"indefinite s={seed}")
        statuses.append(r.status)
        brk += r.status == "breakdown_nonpos_curvature"
    req(brk > 0, "no curvature breakdown detected on indefinite systems")
    print(f"      indefinite systems: {statuses}")

    hb = []
    for n in (10, 12):
        A = hilbert(n)
        b = np.ones(n)
        r = truthful(pcg(A, b, tol=1e-12, maxiter=n * 100), 1e-12,
                     f"hilbert n={n}")
        hb.append(f"n={n}:{r.status}@relres{r.relres:.0e}")
    print(f"      hilbert (kappa up to ~1.7e16): {hb}")

    L = path_laplacian(60)
    v = rng.standard_normal(60)
    bc = v - v.mean()
    rc = truthful(pcg(L, bc, tol=1e-9, maxiter=50000), 1e-9, "singular cons.")
    req(rc.converged, f"singular consistent should solve: {rc.status}")
    bi = np.ones(50)
    ri = truthful(pcg(path_laplacian(50), bi, tol=1e-10, maxiter=3000),
                  1e-10, "singular incons.")
    req(not ri.converged, "inconsistent singular reported as converged?!")

    deg = []
    for kappa in (1e6, 1e8, 1e10, 1e12):
        A, _ = spd_with_spectrum(120, kappa, "geometric", seed=int(kappa))
        b2 = np.random.default_rng(int(kappa)).standard_normal(120)
        r = truthful(pcg(A, b2, tol=1e-10, maxiter=20000), 1e-10,
                     f"kappa={kappa:.0e}")
        deg.append(f"kappa~1e{int(np.log10(kappa))}:{r.status}"
                   f"@it{r.iterations}@rel{r.relres:.0e}")
    print("      conditioning ladder: " + "; ".join(deg))
    rows.append(("indefinite -> breakdown detected", str(brk > 0)))
    rows.append(("all statuses truthfully reported", "yes"))


def sec_large_scale(rows, quick):
    N = 255 if quick else 1023
    t0 = time.perf_counter()
    H = PoissonHierarchy(N)
    t_build = time.perf_counter() - t0
    A = H.A_fine
    dof = A.shape[0]
    rng = np.random.default_rng(12345)
    b = rng.standard_normal(dof)
    m = bench.measure(deep=False)
    with m as info:
        res = H.solve(b, tol=1e-8, maxiter=100)
    gb_est = (A.nbytes +
              sum(l.A.nbytes for l in H.levels[1:]) +
              8 * dof * 6) / 2 ** 30
    print(f"      Poisson grid {N}x{N}: dof={dof:,} nnz={A.nnz:,}")
    print(f"      hierarchy build: {t_build:.1f}s, finest-level operator "
          f"{A.nbytes / 2 ** 20:.0f} MB, est. live memory ~{gb_est:.2f} GB")
    print(f"      MG solve: {res.status} cycles={res.iterations} "
          f"wall={info['wall_s']:.2f}s final_relres={res.relres:.2e}")
    req(res.converged, f"large MG solve failed: {res.status}")
    req(info["peak_rss_mb"] < 1024, "process exceeded 1 GB RSS watermark")
    rows.append(("largest MG problem dof", f"{dof:,} (dense LU would need "
                 f"{8*dof*dof/2**30:.0f} GB)"))
    rows.append(("MG cycles / wall", f"{res.iterations} / {info['wall_s']:.2f}s"))
    del H, res, b

    n = 50_000 if quick else 120_000
    t0 = time.perf_counter()
    B = random_spd(n, seed=5, avg_degree=8.0)
    t_build2 = time.perf_counter() - t0
    bb = rng.standard_normal(n)
    Mb = make_preconditioner("jacobi", B)
    m2 = bench.measure(deep=False)
    with m2 as info2:
        rb = pcg(B, bb, Mb, tol=1e-10, maxiter=50000)
    req(rb.converged, f"large CG failed: {rb.status}")
    print(f"      random sparse SPD n={n:,} nnz={B.nnz:,} "
          f"(build {t_build2:.1f}s, CSR {B.nbytes / 2 ** 20:.0f} MB)")
    print(f"      PCG+Jacobi: {rb.status} it={rb.iterations} "
          f"wall={info2['wall_s']:.2f}s final_relres={rb.relres:.1e}")
    print(f"      process RSS watermark after this section: "
          f"{info2['peak_rss_mb']:.0f} MB")
    rows.append(("largest CG problem dof / nnz",
                 f"{n:,} / {B.nnz:,}"))
    rows.append(("CG+Jacobi iters / wall",
                 f"{rb.iterations} / {info2['wall_s']:.2f}s"))


SECTIONS = [
    ("csr-matvec", sec_csr_matvec),
    ("dense-gt", sec_dense_ground_truth),
    ("cg-vs-dense", sec_cg_vs_dense),
    ("cg-theory", sec_cg_theory),
    ("precond-effect", sec_precond_effect),
    ("multigrid", sec_multigrid),
    ("robustness", sec_robustness),
    ("large-scale", sec_large_scale),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true", default=True)
    ap.add_argument("--sections", default=None)
    ap.add_argument("--json", default=os.path.join("results",
                                                   "verify_report.json"))
    args = ap.parse_args()

    wanted = (args.sections.split(",") if args.sections
              else [name for name, _ in SECTIONS])
    results = {}
    failures: list[str] = []
    suite_start = time.perf_counter()
    rss0 = bench.peak_rss_mb()

    print("SPARSE ITERATIVE SOLVER VERIFICATION HARNESS")
    print(f"numpy {np.__version__}; strict FP mode; "
          f"seeded deterministic workload")
    for name, fn in SECTIONS:
        if name not in wanted:
            continue
        quick = bool(args.quick)
        with section(name, results, failures) as rows:
            fn(rows, quick)

    total_s = time.perf_counter() - suite_start
    peak = bench.peak_rss_mb()
    print("\n=== SUITE SUMMARY " + "=" * 51)
    for name, info in results.items():
        print(f"    {name:<18} {info['status']:<6} {info['wall_s']:>7.2f}s")
    print(f"    suite wall time: {total_s:.1f}s   "
          f"peak RSS watermark: {peak:.0f} MB "
          f"(started at {rss0:.0f} MB)")
    ok = not failures
    print(f"\nOVERALL: {'PASS' if ok else 'FAIL'}")
    for f in failures:
        print(f"  !! {f}")
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        payload = {
            "overall": "pass" if ok else "fail",
            "suite_wall_s": round(total_s, 2),
            "peak_rss_mb": round(peak, 1),
            "sections": results,
            "failures": failures,
        }
        with open(args.json, "w") as fh:
            json.dump(payload, fh, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
