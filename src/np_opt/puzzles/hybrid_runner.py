"""Composable hybrid solvers (SAT native IPASIR, TSP, CVRP) with strict time budgets."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import np_opt_core
from np_opt.device import check_finite, select_backend
from np_opt.oracles.cvrp_oracle import verify_cvrp_routes
from np_opt.oracles.sat_oracle import audit_sat_result
from np_opt.oracles.tsp_oracle import verify_tsp_tour
from np_opt.puzzles.sat_phase_oracle import pack_cnf
from np_opt.registry import SOLVERS, SPARSIFIERS
from np_opt.types import CVRPInstance, SATInstance, SolveResult, TSPInstance, compute_gap_pct


@dataclass(frozen=True, slots=True)
class RoutingConfig:
    """Ablation toggles for the Rust+Python hybrid routing pipeline."""

    k_neighbors: int = 24
    use_alpha_nearness: bool = True
    use_physarum: bool = False
    use_dlb: bool = True
    use_nogood: bool = True
    use_eax: bool = True
    use_thermostat: bool = True
    n_threads: int = 1
    max_iters: int = 0
    use_mera: bool = True


@SPARSIFIERS.register("rust_csr_alpha_physarum")
def build_routing_csr(
    coords: NDArray[np.float64], round_int: bool, cfg: RoutingConfig, seed: int,
    demands: NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.float64], dict[str, Any]]:
    """Build 2D KD-tree + Held-Karp 1-tree CSR in Rust (1-2 FFI crossings total)."""
    c = np.ascontiguousarray(check_finite(coords, "coords"), dtype=np.float64)
    indptr, indices, dists, alpha_w, g_delta = np_opt_core.build_sparse_csr(
        c, cfg.k_neighbors, cfg.use_alpha_nearness, round_int
    )
    meta: dict[str, Any] = {"gromov_delta": round(float(g_delta), 4), "ffi_calls": 1}
    if cfg.use_physarum:
        dem_c = None if demands is None else np.ascontiguousarray(demands, dtype=np.int64)
        cond, p_iters, jacc = np_opt_core.run_physarum_csr(
            indptr, indices, dists, c.shape[0], 12, 0.25, 0.95, seed, dem_c)
        new_idx = indices.copy()
        for u in range(c.shape[0]):
            s, e = int(indptr[u]), int(indptr[u + 1])
            new_idx[s:e] = indices[s:e][np.argsort(-(cond[s:e] / (alpha_w[s:e] + 1.0)))]
        indices = np.ascontiguousarray(new_idx, dtype=np.uint32)
        meta.update(physarum_iters=int(p_iters), physarum_jaccard=round(float(jacc), 4), ffi_calls=2)
    return indptr, indices, dists, meta


def _route_meta(backend: str, th: int, cm: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    return {"backend": backend, "n_threads": th, **cm, "ffi_calls": int(cm["ffi_calls"]) + 1, **st}


@SOLVERS.register("tsp_hybrid")
def solve_tsp_hybrid(
    instance: TSPInstance, time_limit_s: float = 0.25, seed: int = 42,
    config: RoutingConfig | None = None, solver_name: str = "hybrid_tsp",
) -> SolveResult:
    """Solve TSP via Rust KD-tree CSR + DLB + true 2-pass EAX + native thermostat."""
    cfg = config or RoutingConfig()
    backend, t0 = select_backend(instance.n_nodes, "local_search"), time.perf_counter()
    indptr, indices, _, csr_m = build_routing_csr(instance.coords, instance.round_int, cfg, seed)
    rem_s = max(0.02, time_limit_s - (time.perf_counter() - t0))
    tour, r_cost, st = np_opt_core.solve_tsp_rust(
        np.ascontiguousarray(instance.coords, dtype=np.float64), indptr, indices,
        instance.round_int, rem_s, seed, cfg.use_dlb, cfg.use_nogood,
        cfg.use_eax, cfg.use_thermostat, cfg.n_threads, cfg.max_iters,
    )
    ok, true_c, msg = verify_tsp_tour(instance, tour, claimed_objective=r_cost, tol=1e-2)
    return SolveResult(
        instance.name, "TSP", solver_name, "FEASIBLE" if ok else "ERROR", true_c if ok else None,
        ok, time.perf_counter() - t0, tour=[int(v) for v in tour], bks=instance.bks,
        gap_pct=compute_gap_pct(true_c, instance.bks) if ok else None, proof_status=msg,
        metadata=_route_meta(backend, cfg.n_threads, csr_m, dict(st)))


@SOLVERS.register("cvrp_hybrid")
def solve_cvrp_hybrid(
    instance: CVRPInstance, time_limit_s: float = 0.35, seed: int = 42,
    config: RoutingConfig | None = None, solver_name: str = "hybrid_cvrp",
) -> SolveResult:
    """Solve CVRP via zero-alloc Rust MERA + 6D tunneling + SWAP* + strict wall-clock guard."""
    cfg = config or RoutingConfig()
    backend, t0 = select_backend(instance.n_nodes, "local_search"), time.perf_counter()
    dem_c = np.ascontiguousarray(instance.demands, dtype=np.int64)
    indptr, indices, _, csr_m = build_routing_csr(instance.coords, instance.round_int, cfg, seed, dem_c)
    rem_s = max(0.03, time_limit_s - (time.perf_counter() - t0))
    routes, r_cost, st = np_opt_core.solve_cvrp_rust(
        np.ascontiguousarray(instance.coords, dtype=np.float64), dem_c, int(instance.capacity),
        indptr, indices, instance.round_int, rem_s, seed, cfg.use_dlb, cfg.use_nogood,
        cfg.use_eax, cfg.use_thermostat, cfg.n_threads, cfg.max_iters, cfg.use_mera,
    )
    clean = [[int(c) for c in r] for r in routes if r]
    ok, true_c, msg = verify_cvrp_routes(instance, clean, claimed_objective=r_cost, tol=1e-1)
    meta = {"n_routes": len(clean), **_route_meta(backend, cfg.n_threads, csr_m, dict(st))}
    return SolveResult(
        instance.name, "CVRP", solver_name, "FEASIBLE" if ok else "ERROR", true_c if ok else None,
        ok, time.perf_counter() - t0, routes=clean, bks=instance.bks,
        gap_pct=compute_gap_pct(true_c, instance.bks) if ok else None, proof_status=msg,
        metadata=meta)


@SOLVERS.register("sat_hybrid")
def solve_sat_hybrid(
    instance: SATInstance, time_limit_s: float = 3.0, use_sp_kuramoto: bool = True,
    use_knee_governor: bool = True, solver_name: str = "kissat_hybrid", n_threads: int = 1,
    drat_proof_path: str | Path | None = None,
) -> SolveResult:
    """Solve SAT via zero-subprocess lock-free Kissat C/IPASIR (1t or 5-core portfolio)."""
    t0, (c_ptr, c_lits) = time.perf_counter(), pack_cnf(instance)
    sat_seed = 42 if instance.seed is None else int(instance.seed)
    proof_s = None if drat_proof_path is None else str(drat_proof_path)
    rc, model, info = np_opt_core.solve_sat_native_rust(
        instance.n_vars, c_ptr, c_lits, time_limit_s, use_sp_kuramoto,
        use_knee_governor, sat_seed, n_threads, proof_s)
    elapsed, asgn = time.perf_counter() - t0, ([int(v) for v in model] if rc == 10 else None)
    meta = {"native_ipasir": True, "knee_governor": use_knee_governor, **dict(info)}
    res = SolveResult(
        instance.name, "SAT", solver_name,
        "SAT" if rc == 10 else ("UNSAT" if rc == 20 else "TIMEOUT"),
        wall_time_s=elapsed, assignment=asgn, metadata=meta)
    return audit_sat_result(instance, res, drat_proof_path=drat_proof_path)
