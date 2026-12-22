"""Unified zero-regression CVRP solver: MERA + bidirectional Rust<->HGS exchange."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

import np_opt_core
from np_opt.oracles.cvrp_oracle import compute_cvrp_cost
from np_opt.puzzles import hgs_session_ffi as _sf
from np_opt.puzzles.hgs_bridge_ffi import load_bridge
from np_opt.puzzles.hybrid_runner import RoutingConfig, build_routing_csr
from np_opt.registry import SOLVERS
from np_opt.types import CVRPInstance, SolveResult, compute_gap_pct


def _run_concurrent(
    inst: CVRPInstance, coords: Any, dem: Any, ip: Any, idx: Any,
    sessions: list[_sf.HgsSession], mera_r: list[list[int]] | None,
    cands: list[tuple[float, list[list[int]]]], t_rust: int,
    time_limit_s: float, t0: float, seed: int, init_pop: int,
) -> int:
    p1_bud = 0.54 * max(0.06, time_limit_s - (time.perf_counter() - t0))
    with ThreadPoolExecutor(max_workers=len(sessions) + 1) as ex:
        rf = ex.submit(
            np_opt_core.solve_cvrp_elites_rust, coords, dem, int(inst.capacity), ip, idx,
            inst.round_int, p1_bud, seed, t_rust, mera_r is None, mera_r,
        )
        h_seed = [mera_r] if mera_r else []
        hfs = [ex.submit(_sf.hgs_worker, s, h_seed, p1_bud, init_pop) for s in sessions]
        rr1, rc1, ri1, p1_elites = rf.result()
        hp1 = [f.result() for f in hfs]
    cands.extend([(float(rc1), rr1), *((hc, hr) for hr, hc, _ in hp1 if hr is not None)])
    _, p1_r = min(cands, key=lambda x: x[0])
    bh1 = min((x for x in hp1 if x[0] is not None), key=lambda x: x[1], default=None)
    inj = p1_elites[:2] + ([bh1[0]] if bh1 and bh1[0] is not None else [])
    p2_bud = max(0.04, max(0.04, time_limit_s - (time.perf_counter() - t0)) - 0.025)
    with ThreadPoolExecutor(max_workers=len(sessions) + 1) as ex:
        rf2 = ex.submit(_sf.rust_phase2, inst, coords, dem, ip, idx, p1_r, t_rust, p2_bud, seed)
        hfs2 = [ex.submit(_sf.hgs_worker, s, inj, p2_bud, 2) for s in sessions]
        rr2, rc2, ri2 = rf2.result()
        hp2 = [f.result() for f in hfs2]
    cands.extend([(rc2, rr2), *((hc, hr) for hr, hc, _ in hp2 if hr is not None)])
    return int(ri1) + ri2 + sum(x[2] for x in (*hp1, *hp2))


@SOLVERS.register("mera_unified")
def solve_cvrp_unified(
    instance: CVRPInstance, time_limit_s: float = 2.0, seed: int | None = None,
    n_threads: int = 5, solver_name: str = "+mera_unified",
) -> SolveResult:
    """Unified zero-regression CVRP: MERA + persistent HGS<->Rust elite exchange."""
    try:
        lib = load_bridge()
    except (FileNotFoundError, OSError):
        lib = None
    t0, n = time.perf_counter(), instance.n_nodes
    eff_s = (42 if instance.seed is None else int(instance.seed)) if seed is None else int(seed)
    th = int(np_opt_core.detect_pcores_rust()) if n_threads <= 0 else max(1, int(n_threads))
    coords = np.ascontiguousarray(instance.coords, dtype=np.float64)
    dem, cap = np.ascontiguousarray(instance.demands, dtype=np.int64), int(instance.capacity)
    small = n <= 300
    cfg = RoutingConfig(k_neighbors=24, use_alpha_nearness=True, use_physarum=True, use_mera=True)
    ip, idx, csr_m = None, None, {"gromov_delta": 0.0, "ffi_calls": 0}
    if not (small and th == 1 and lib is not None):
        ip, idx, _, csr_m = build_routing_csr(coords, instance.round_int, cfg, eff_s, dem)
    mera_r = np_opt_core.run_mera_warmstart_rust(
        coords, dem, cap, ip, idx, instance.round_int, min(0.12, 0.08 * time_limit_s), eff_s,
    ) if (n >= 800 and time_limit_s >= 0.4 and ip is not None) else None
    cands: list[tuple[float, list[list[int]]]] = (
        [(compute_cvrp_cost(instance, mera_r), mera_r)] if mera_r else []
    )
    t_rust = 1 if (th == 1 or small) else max(1, ((3 if n < 1500 else 2) * th) // 5)
    t_hgs = 1 if th == 1 else max(1, th - t_rust)
    min_v = max(len(mera_r or ()), math.ceil(1.3 * int(dem.sum()) / cap) + 3)
    h_ip, h_idx = (None, None) if small else (ip, idx)
    sessions, fallback = _sf.open_hgs_sessions(
        lib, t_hgs, n, coords, dem, cap, instance.round_int, eff_s, min_v, h_ip, h_idx,
    )
    tot_it = 0
    try:
        if fallback and ip is None:
            ip, idx, _, csr_m = build_routing_csr(coords, instance.round_int, cfg, eff_s, dem)
        rem = max(0.05, time_limit_s - (time.perf_counter() - t0))
        if fallback:
            rr, rc, ri, _ = np_opt_core.solve_cvrp_elites_rust(
                coords, dem, cap, ip, idx, instance.round_int,
                rem, eff_s, th, mera_r is None, mera_r,
            )
            cands.append((float(rc), rr))
            tot_it = int(ri)
        elif th == 1 and small:
            hr, hc, tot_it = _sf.hgs_worker(sessions[0], [], rem, 100)
            if hr is not None:
                cands.append((hc, hr))
        elif th == 1:
            rr, rc, ri, el = np_opt_core.solve_cvrp_elites_rust(
                coords, dem, cap, ip, idx, instance.round_int,
                0.40 * rem, eff_s, 1, mera_r is None, mera_r,
            )
            cands.append((float(rc), rr))
            rem2 = max(0.03, time_limit_s - (time.perf_counter() - t0))
            hr, hc, hi = _sf.hgs_worker(sessions[0], ([mera_r] if mera_r else []) + el[:2], rem2, 3)
            tot_it = int(ri) + hi
            if hr is not None:
                cands.append((hc, hr))
        else:
            tot_it = _run_concurrent(
                instance, coords, dem, ip, idx, sessions, mera_r, cands,
                t_rust, time_limit_s, t0, eff_s, 40 if small else 6,
            )
    finally:
        for s in sessions:
            s.close()
    elapsed, win = time.perf_counter() - t0, _sf.verify_best(instance, cands)
    if win is None:
        return SolveResult(
            instance.name, "CVRP", solver_name, "ERROR", None, False, elapsed,
            bks=instance.bks, proof_status="UNIFIED_ERROR",
        )
    tc, routes, msg = win
    meta = {
        "n_routes": len(routes), "iterations": tot_it, "n_threads": th,
        "rust_fallback": fallback, "warm_seeded": mera_r is not None, **csr_m,
    }
    return SolveResult(
        instance.name, "CVRP", solver_name, "FEASIBLE", tc, True, elapsed,
        routes=routes, bks=instance.bks, gap_pct=compute_gap_pct(tc, instance.bks),
        proof_status=msg, metadata=meta,
    )
