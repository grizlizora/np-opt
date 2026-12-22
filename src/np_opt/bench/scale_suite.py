"""Large-scale CVRP (N=502..5000), Hard-10 SAT & Ultra-Hard n=400/425 SAT suites."""

from __future__ import annotations

import os
from pathlib import Path
from statistics import mean, median

from np_opt.baselines.hgs_runner import solve_hgs
from np_opt.baselines.kissat_runner import solve_kissat
from np_opt.bench.compare_sota import ABLATION_ROUTING
from np_opt.generators.routing_gen import generate_cvrp
from np_opt.generators.sat_gen import generate_planted_3sat, generate_random_ksat
from np_opt.io.vrplib_io import read_vrp
from np_opt.puzzles.hgs_bridge_runner import solve_cvrp_hgs_bridge
from np_opt.puzzles.hybrid_runner import solve_cvrp_hybrid, solve_sat_hybrid
from np_opt.puzzles.unified_cvrp_runner import solve_cvrp_unified
from np_opt.telemetry import AtomicJsonlLogger
from np_opt.types import CVRPInstance, SATInstance, SolveResult

SatSuiteOut = tuple[list[SolveResult], dict[str, dict[str, float | int]]]


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[4]


def run_scale_cvrp_suite(log_path: str | Path | None = None) -> list[SolveResult]:
    """Scale CVRP suite (N=502..5000): SOTA_hgs vs Rust, HGS-bridge & Unified."""
    pkg_root = Path(__file__).resolve().parents[3]
    default_cvrp = pkg_root / ".cache" / "external_bench" / "cvrplib"
    cvrp_dir = Path(os.environ.get("NP_OPT_CVRP_DIR", str(default_cvrp)))
    target = Path(log_path) if log_path else pkg_root / "runs" / "scale_cvrp.jsonl"
    logger = AtomicJsonlLogger(target, run_id=target.stem)
    jobs: list[tuple[CVRPInstance, float]] = [
        (read_vrp(cvrp_dir / "X-n502-k39.vrp", round_int=True), 1.0),
        (read_vrp(cvrp_dir / "X-n1001-k43.vrp", round_int=True), 1.0),
        (generate_cvrp(2000, seed=2001, capacity=200, name="cvrp_syn_n2000_2s"), 2.0),
        (generate_cvrp(3000, seed=3001, capacity=250, name="cvrp_syn_n3000_2s"), 2.0),
        (generate_cvrp(5000, seed=5001, capacity=300, name="cvrp_syn_n5000_3s"), 3.0),
    ]
    results: list[SolveResult] = []
    for inst, budget_s in jobs:
        results.append(solve_hgs(inst, time_limit_s=budget_s, seed=42, solver_name="SOTA_hgs_cvrp"))
        results.extend(
            solve_cvrp_hybrid(inst, budget_s, 42, ABLATION_ROUTING[lb], lb)
            for lb in ("+mera_rust_1t", "+mera_rust_5t")
        )
        results.extend(
            solve_cvrp_hgs_bridge(inst, budget_s, 42, solver_name=nm, n_threads=nt)
            for nm, nt in (("+mera_hgs_bridge_1t", 1), ("+mera_hgs_bridge_5t", 5))
        )
        results.append(solve_cvrp_unified(inst, budget_s, 42, n_threads=5, solver_name="+mera_unified"))
    logger.write_all_atomic([r.to_record() for r in results])
    return results


def build_hard10_sat_instances() -> list[SATInstance]:
    """Build 10 deterministic hard planted/random 3-SAT instances (n=250, 300, 350; alpha=4.26)."""
    specs = [
        ("planted", 250, 301), ("planted", 250, 302), ("random", 250, 303),
        ("planted", 300, 304), ("planted", 300, 305), ("planted", 300, 306),
        ("random", 300, 307), ("planted", 350, 308), ("planted", 350, 309),
        ("planted", 350, 310),
    ]
    return [
        generate_planted_3sat(n, ratio=4.26, seed=s, name=f"sat_n{n}_p_s{s}")[0] if k == "planted"
        else generate_random_ksat(n, ratio=4.26, seed=s, name=f"sat_n{n}_r_s{s}")
        for k, n, s in specs
    ]


def summarize_sat_solver(results: list[SolveResult], budget_s: float) -> dict[str, float | int]:
    """Compute solved count, median, mean, and PAR-2 (2 * budget penalty)."""
    solved = [r for r in results if r.status in {"SAT", "UNSAT"} and r.valid]
    times = [r.wall_time_s for r in solved]
    par2 = [
        r.wall_time_s if (r.status in {"SAT", "UNSAT"} and r.valid) else 2.0 * budget_s
        for r in results
    ]
    return {
        "total": len(results), "solved": len(solved),
        "valid_solved": sum(r.valid for r in solved),
        "median_s": round(median(times), 4) if times else 2.0 * budget_s,
        "mean_s": round(mean(times), 4) if times else 2.0 * budget_s,
        "par2_s": round(mean(par2), 4) if par2 else 0.0,
    }


def _run_sat_portfolio_suite(insts: list[SATInstance], target: Path, time_limit_s: float) -> SatSuiteOut:
    logger = AtomicJsonlLogger(target, run_id=target.stem)
    solvers = ("SOTA_kissat", "kissat_hybrid_1t", "kissat_portfolio_5t")
    by_solver: dict[str, list[SolveResult]] = {k: [] for k in solvers}
    all_res: list[SolveResult] = []
    for inst in insts:
        for r in (
            solve_kissat(inst, time_limit_s=time_limit_s, solver_name=solvers[0]),
            solve_sat_hybrid(inst, time_limit_s, True, True, solvers[1], n_threads=1),
            solve_sat_hybrid(inst, time_limit_s, True, True, solvers[2], n_threads=5),
        ):
            by_solver[r.solver_name].append(r)
            all_res.append(r)
    logger.write_all_atomic([r.to_record() for r in all_res])
    return all_res, {k: summarize_sat_solver(v, time_limit_s) for k, v in by_solver.items()}


def run_sat_hard10_suite(log_path: str | Path | None = None, time_limit_s: float = 5.0) -> SatSuiteOut:
    """Benchmark SOTA_kissat vs kissat_hybrid_1t vs kissat_portfolio_5t on Hard-10 SAT."""
    default_t = Path(__file__).resolve().parents[3] / "runs" / "sat_hard10.jsonl"
    target = Path(log_path) if log_path else default_t
    return _run_sat_portfolio_suite(build_hard10_sat_instances(), target, time_limit_s)


def run_sat_planted_suite(
    n_vars: int, seeds: range, default_name: str,
    log_path: str | Path | None = None, time_limit_s: float = 5.0,
) -> SatSuiteOut:
    """Benchmark planted 3-SAT instances across SOTA_kissat vs 1t/5t hybrid."""
    target = Path(log_path) if log_path else _workspace_root() / "np_opt" / "runs" / default_name
    insts = [generate_planted_3sat(n_vars, 4.26, s, f"sat_n{n_vars}_p_s{s}")[0] for s in seeds]
    return _run_sat_portfolio_suite(insts, target, time_limit_s)


def run_sat_n400_suite(log_path: str | Path | None = None, time_limit_s: float = 5.0) -> SatSuiteOut:
    return run_sat_planted_suite(
        400, range(4001, 4006), "sat_planted_n400.jsonl", log_path, time_limit_s
    )


def run_sat_n425_suite(log_path: str | Path | None = None, time_limit_s: float = 5.0) -> SatSuiteOut:
    return run_sat_planted_suite(
        425, range(4251, 4254), "sat_planted_n425.jsonl", log_path, time_limit_s
    )
