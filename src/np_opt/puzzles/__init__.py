"""Verified pluggable optimization puzzles (SP-y/Kuramoto, hybrid, unified CVRP)."""

from np_opt.puzzles.hybrid_runner import (
    RoutingConfig,
    solve_cvrp_hybrid,
    solve_sat_hybrid,
    solve_tsp_hybrid,
)
from np_opt.puzzles.sat_phase_oracle import PhaseOracleOutput, run_gated_phase_oracle
from np_opt.puzzles.unified_cvrp_runner import solve_cvrp_unified

__all__ = [
    "PhaseOracleOutput",
    "RoutingConfig",
    "run_gated_phase_oracle",
    "solve_cvrp_hybrid",
    "solve_cvrp_unified",
    "solve_sat_hybrid",
    "solve_tsp_hybrid",
]
