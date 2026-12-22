"""Air-gapped < 10 s deterministic micro-benchmark suite (6 SAT + 3 TSP + 3 CVRP, GS-5)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

from np_opt.generators.routing_gen import generate_cvrp, generate_tsp
from np_opt.generators.sat_gen import generate_planted_3sat, generate_random_ksat
from np_opt.io.dimacs import read_dimacs
from np_opt.io.vrplib_io import read_vrp
from np_opt.puzzles.hybrid_runner import (
    RoutingConfig,
    solve_cvrp_hybrid,
    solve_sat_hybrid,
    solve_tsp_hybrid,
)
from np_opt.telemetry import AtomicJsonlLogger
from np_opt.types import CVRPInstance, SATInstance, SolveResult, TSPInstance


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[4]


@dataclass(slots=True)
class MicroSuiteReport:
    """Summary of a full deterministic micro-benchmark run."""

    results: list[SolveResult]
    total_wall_time_s: float
    all_valid: bool
    n_sat: int
    n_tsp: int
    n_cvrp: int


def build_micro_instances() -> tuple[list[SATInstance], list[TSPInstance], list[CVRPInstance]]:
    """Construct the exact 12 air-gapped instances: 6 SAT, 3 TSP, 3 CVRP."""
    ph6_path = _pkg_root() / "vendor" / "kissat-hybrid" / "test" / "cnf" / "ph6.cnf"
    default_cvrp = _pkg_root() / ".cache" / "external_bench" / "cvrplib"
    cvrp_dir = Path(os.environ.get("NP_OPT_CVRP_DIR", str(default_cvrp)))
    cmt1_p, x101_p = cvrp_dir / "CMT1.vrp", cvrp_dir / "X-n101-k25.vrp"

    planted50, _ = generate_planted_3sat(50, ratio=4.26, seed=101, name="sat_n50_planted")
    planted75, _ = generate_planted_3sat(75, ratio=4.26, seed=102, name="sat_n75_planted")
    sat_instances = [
        generate_random_ksat(50, ratio=4.26, seed=42, name="sat_n50_r426"),
        planted50,
        generate_random_ksat(75, ratio=4.26, seed=43, name="sat_n75_r426"),
        planted75,
        generate_random_ksat(100, ratio=4.26, seed=44, name="sat_n100_r426"),
        read_dimacs(ph6_path, name="ph6"),
    ]
    tsp_instances = [
        generate_tsp(50, seed=42, clustered=False, name="tsp_n50"),
        generate_tsp(100, seed=43, clustered=False, name="tsp_n100"),
        generate_tsp(100, seed=44, clustered=True, name="tsp_n100_clustered"),
    ]
    cmt1 = (
        read_vrp(cmt1_p, round_int=False)
        if cmt1_p.is_file()
        else generate_cvrp(50, seed=100, capacity=120, round_int=False, name="CMT1-sim")
    )
    x101 = (
        read_vrp(x101_p, round_int=True)
        if x101_p.is_file()
        else generate_cvrp(100, seed=101, capacity=200, name="X-n101-sim")
    )
    cvrp_instances = [
        generate_cvrp(50, seed=42, capacity=100, name="cvrp_syn_n50"),
        cmt1,
        x101,
    ]
    return sat_instances, tsp_instances, cvrp_instances


def run_micro_suite(
    log_path: str | Path | None = None,
    tsp_budget_s: float = 2.0,
    cvrp_budget_s: float = 2.0,
    sat_budget_s: float = 1.5,
    deterministic_iters: int = 40,
) -> MicroSuiteReport:
    """Execute all 12 micro-benchmark instances deterministically in < 10 s."""
    sat_insts, tsp_insts, cvrp_insts = build_micro_instances()
    cfg = RoutingConfig(
        k_neighbors=24, use_alpha_nearness=True, use_physarum=False,
        use_dlb=True, use_nogood=True, use_eax=True, use_thermostat=True,
        n_threads=1, max_iters=deterministic_iters,
    )
    logger = AtomicJsonlLogger(log_path, run_id="micro_suite") if log_path else None
    results: list[SolveResult] = []
    t0 = time.perf_counter()

    for s_inst in sat_insts:
        results.append(solve_sat_hybrid(s_inst, time_limit_s=sat_budget_s, solver_name="kissat_hybrid"))
    for t_inst in tsp_insts:
        results.append(solve_tsp_hybrid(t_inst, time_limit_s=tsp_budget_s, seed=42, config=cfg))
    for c_inst in cvrp_insts:
        results.append(solve_cvrp_hybrid(c_inst, time_limit_s=cvrp_budget_s, seed=42, config=cfg))

    total_s = time.perf_counter() - t0
    if logger is not None:
        logger.write_all_atomic([r.to_record() for r in results])
    return MicroSuiteReport(
        results=results, total_wall_time_s=total_s, all_valid=all(r.valid for r in results),
        n_sat=len(sat_insts), n_tsp=len(tsp_insts), n_cvrp=len(cvrp_insts),
    )
