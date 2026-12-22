"""Zero-IO 1t/5t HGS-CVRP Endosymbiosis runner (Rust MERA + Physarum CSR -> C++ HGS)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

import np_opt_core
from np_opt.oracles.cvrp_oracle import verify_cvrp_routes
from np_opt.puzzles.hgs_bridge_ffi import (
    bridge_lib_filename,
    find_hgs_bridge_lib,
    load_bridge,
    run_hgs_worker,
)
from np_opt.puzzles.hybrid_runner import RoutingConfig, build_routing_csr
from np_opt.registry import SOLVERS
from np_opt.types import CVRPInstance, SolveResult, compute_gap_pct

__all__ = ["bridge_lib_filename", "find_hgs_bridge_lib", "solve_cvrp_hgs_bridge"]


@SOLVERS.register("mera_hgs_bridge")
def solve_cvrp_hgs_bridge(
    instance: CVRPInstance,
    time_limit_s: float = 1.0,
    seed: int = 42,
    use_physarum: bool = True,
    use_mera_warm: bool = True,
    solver_name: str = "+mera_hgs_bridge_1t",
    n_threads: int = 1,
) -> SolveResult:
    """Inject Rust Physarum/alpha CSR + MERA warm-start into 1t/5t GIL-free C++ HGS-CVRP."""
    lib, t0, n = load_bridge(), time.perf_counter(), instance.n_nodes
    threads = np_opt_core.detect_pcores_rust() if n_threads == 0 else max(1, int(n_threads))
    dem_i64 = np.ascontiguousarray(instance.demands, dtype=np.int64)
    cfg = RoutingConfig(k_neighbors=24, use_physarum=use_physarum, use_mera=use_mera_warm)
    indptr, indices, _, csr_m = build_routing_csr(
        instance.coords, instance.round_int, cfg, seed, dem_i64
    )

    warm_arr: np.ndarray[Any, Any] | None = None
    if use_mera_warm and n >= 800:
        w_routes, _, _ = np_opt_core.solve_cvrp_rust(
            np.ascontiguousarray(instance.coords, dtype=np.float64), dem_i64,
            int(instance.capacity), indptr, indices, instance.round_int,
            min(0.25, time_limit_s * 0.16), seed, True, True, True, True, threads, 0, True,
        )
        csr_m["ffi_calls"] = int(csr_m["ffi_calls"]) + 1
        if len(flat := [int(c) for r in w_routes for c in r]) == n - 1:
            warm_arr = np.ascontiguousarray(flat, dtype=np.int32)

    rem_s = max(0.05, time_limit_s - (time.perf_counter() - t0))
    xs = np.ascontiguousarray(instance.coords[:, 0], dtype=np.float64)
    ys = np.ascontiguousarray(instance.coords[:, 1], dtype=np.float64)
    ds = np.ascontiguousarray(instance.demands, dtype=np.float64)
    base = (lib, n, xs, ys, ds, float(instance.capacity), instance.round_int, rem_s)

    if threads == 1:
        raw = [run_hgs_worker(*base, int(seed), indptr, indices, warm_arr)]
    else:
        warms = [
            warm_arr
            if (warm_arr is None or w == 0)
            else np.ascontiguousarray(
                np.roll(warm_arr, (w * (n - 1)) // threads), dtype=np.int32
            )
            for w in range(threads)
        ]
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futs = [
                ex.submit(run_hgs_worker, *base, int(seed) + w * 101, indptr, indices, warms[w])
                for w in range(threads)
            ]
            raw = [f.result() for f in futs]

    elapsed = time.perf_counter() - t0
    total_iters = sum(it for _, _, _, it in raw)
    best: tuple[float, list[list[int]], str, int] | None = None
    cands = sorted(
        ((cost, wid, routes) for wid, (rc, routes, cost, _) in enumerate(raw) if rc == 0),
        key=lambda x: x[0],
    )
    for cost, wid, routes in cands:
        ok, tc, msg = verify_cvrp_routes(instance, routes, claimed_objective=cost, tol=1e-1)
        if ok:
            best = (tc, routes, msg, wid)
            break
    if best is None:
        return SolveResult(
            instance.name, "CVRP", solver_name, "ERROR", None, False, elapsed,
            bks=instance.bks, proof_status="BRIDGE_ERROR",
        )
    tc, routes, msg, winner = best
    meta = {
        "n_routes": len(routes), "iterations": total_iters, "n_threads": threads,
        "winner_worker": winner, "warm_seeded": warm_arr is not None, **csr_m,
    }
    return SolveResult(
        instance.name, "CVRP", solver_name, "FEASIBLE", tc, True, elapsed, routes=routes,
        bks=instance.bks, gap_pct=compute_gap_pct(tc, instance.bks),
        proof_status=msg, metadata=meta,
    )
