"""Fair 1:1 SOTA comparison (n_threads=1 & 5 P-cores) & hard SAT (n=150..300) harness."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from np_opt.baselines.hgs_runner import solve_hgs
from np_opt.baselines.kissat_runner import solve_kissat
from np_opt.bench.micro_suite import build_micro_instances
from np_opt.generators.sat_gen import generate_planted_3sat, generate_random_ksat
from np_opt.io.vrplib_io import read_vrp
from np_opt.puzzles.hybrid_runner import (
    RoutingConfig,
    solve_cvrp_hybrid,
    solve_sat_hybrid,
    solve_tsp_hybrid,
)
from np_opt.telemetry import AtomicJsonlLogger
from np_opt.types import SolveResult


def _rc(
    k: int = 24, alpha: bool = True, phys: bool = False, dlb: bool = True,
    ng: bool = True, eax: bool = True, th: bool = True, nt: int = 1, mera: bool = False,
) -> RoutingConfig:
    return RoutingConfig(
        k_neighbors=k, use_alpha_nearness=alpha, use_physarum=phys, use_dlb=dlb,
        use_nogood=ng, use_eax=eax, use_thermostat=th, n_threads=nt, max_iters=0, use_mera=mera,
    )


ABLATION_ROUTING: dict[str, RoutingConfig] = {
    "hybrid_bare_1t": _rc(16, False, False, False, False, False, False, 1, False),
    "+sparse_alpha_1t": _rc(24, True, False, True, True, False, False, 1, False),
    "+physarum_1t": _rc(24, True, True, True, True, False, False, 1, False),
    "+eax_thermo_1t": _rc(24, True, False, True, True, True, True, 1, False),
    "+eax_thermo_5t": _rc(24, True, False, True, True, True, True, 5, False),
    "+full_hybrid_1t": _rc(24, True, True, True, True, True, True, 1, False),
    "+full_hybrid_5t": _rc(24, True, True, True, True, True, True, 5, False),
    "+mera_rust_1t": _rc(24, True, True, True, True, True, True, 1, True),
    "+mera_rust_5t": _rc(24, True, True, True, True, True, True, 5, True),
}


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[4]


def run_sota_ablation_suite(
    log_path: str | Path | None = None,
    cvrp_budget_s: float = 0.5,
    tsp_budget_s: float = 0.25,
    sat_budget_s: float = 2.0,
) -> list[SolveResult]:
    """Run 1:1 SOTA vs ablated hybrid matrix across SAT, TSP, and CVRP."""
    sat_insts, tsp_insts, cvrp_insts = build_micro_instances()
    default_t = Path(__file__).resolve().parents[3] / "runs" / "sota_ablation.jsonl"
    logger = AtomicJsonlLogger(Path(log_path) if log_path else default_t, run_id="sota_ablation")
    results: list[SolveResult] = []
    for s_inst in sat_insts:
        results.append(solve_kissat(s_inst, time_limit_s=sat_budget_s, solver_name="SOTA_kissat"))
        results.append(solve_sat_hybrid(s_inst, time_limit_s=sat_budget_s))
    for t_inst in tsp_insts:
        for label, cfg in ABLATION_ROUTING.items():
            results.append(solve_tsp_hybrid(t_inst, tsp_budget_s, 42, cfg, label))
    for c_inst in cvrp_insts:
        results.append(solve_hgs(c_inst, cvrp_budget_s, 42, solver_name="SOTA_hgs_cvrp"))
        for label, cfg in ABLATION_ROUTING.items():
            results.append(solve_cvrp_hybrid(c_inst, cvrp_budget_s, 42, cfg, label))
    logger.write_all_atomic([r.to_record() for r in results])
    return results


def run_heldout_cvrp(
    log_path: str | Path | None = None, time_limit_s: float = 1.0
) -> list[SolveResult]:
    """Secondary GS-3 held-out CVRP benchmark on X-n200-k36, X-n502-k39, X-n1001-k43."""
    pkg_root = Path(__file__).resolve().parents[3]
    default_cvrp = pkg_root / ".cache" / "external_bench" / "cvrplib"
    cvrp_dir = Path(os.environ.get("NP_OPT_CVRP_DIR", str(default_cvrp)))
    names = ["X-n200-k36.vrp", "X-n502-k39.vrp", "X-n1001-k43.vrp"]
    target = Path(log_path) if log_path else pkg_root / "runs" / "heldout_gs3.jsonl"
    logger = AtomicJsonlLogger(target, run_id="heldout_gs3")
    results: list[SolveResult] = []
    for fname in names:
        c_inst = read_vrp(cvrp_dir / fname, round_int=True)
        results.append(solve_hgs(c_inst, time_limit_s, 42, solver_name="SOTA_hgs_cvrp"))
        for label in ("+sparse_alpha_1t", "+physarum_1t", "+eax_thermo_1t", "+eax_thermo_5t"):
            cfg = replace(ABLATION_ROUTING[label], max_iters=0)
            results.append(solve_cvrp_hybrid(c_inst, time_limit_s, 42, cfg, label))
    logger.write_all_atomic([r.to_record() for r in results])
    return results


def run_hard_sat_comparison(
    log_path: str | Path | None = None, time_limit_s: float = 4.0
) -> list[SolveResult]:
    """Benchmark stock kissat vs kissat-hybrid on non-trivial n=150..300 (alpha=4.26) SAT."""
    pkg_root = Path(__file__).resolve().parents[3]
    target = Path(log_path) if log_path else pkg_root / "runs" / "sat_hard.jsonl"
    logger = AtomicJsonlLogger(target, run_id="sat_hard")
    p200, _ = generate_planted_3sat(200, ratio=4.26, seed=201, name="sat_n200_planted")
    p250, _ = generate_planted_3sat(250, ratio=4.26, seed=251, name="sat_n250_planted")
    p300, _ = generate_planted_3sat(300, ratio=4.26, seed=301, name="sat_n300_planted")
    hard_insts = [
        generate_random_ksat(150, ratio=4.26, seed=151, name="sat_n150_r426"),
        p200,
        generate_random_ksat(200, ratio=4.26, seed=202, name="sat_n200_r426"),
        p250,
        p300,
    ]
    results: list[SolveResult] = []
    for s_inst in hard_insts:
        results.append(solve_kissat(s_inst, time_limit_s, solver_name="SOTA_kissat"))
        results.append(solve_sat_hybrid(s_inst, time_limit_s, False, True, "kissat_hybrid+knee"))
        results.append(solve_sat_hybrid(s_inst, time_limit_s, True, True, "kissat_hybrid+all"))
    logger.write_all_atomic([r.to_record() for r in results])
    return results
