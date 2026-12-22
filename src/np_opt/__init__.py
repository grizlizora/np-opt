"""Verified Hybrid Core for NP-Hard Optimization (SAT, TSP, CVRP)."""

from np_opt.device import HardwareProfile, check_finite, get_hardware_profile, select_backend
from np_opt.registry import ROUTING_PUZZLES, SAT_PUZZLES, SOLVERS, SPARSIFIERS, Registry
from np_opt.telemetry import AtomicJsonlLogger, read_jsonl, write_atomic_json
from np_opt.types import CVRPInstance, SATInstance, SolveResult, TSPInstance, compute_gap_pct

__version__ = "0.1.0"

__all__ = [
    "AtomicJsonlLogger",
    "CVRPInstance",
    "HardwareProfile",
    "ROUTING_PUZZLES",
    "Registry",
    "SATInstance",
    "SAT_PUZZLES",
    "SOLVERS",
    "SPARSIFIERS",
    "SolveResult",
    "TSPInstance",
    "__version__",
    "check_finite",
    "compute_gap_pct",
    "get_hardware_profile",
    "read_jsonl",
    "select_backend",
    "write_atomic_json",
]
