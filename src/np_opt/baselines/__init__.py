"""Local offline SOTA baseline runners (Kissat, HGS-CVRP)."""

from np_opt.baselines.hgs_runner import find_hgs_binary, solve_hgs
from np_opt.baselines.kissat_runner import find_kissat_binary, solve_kissat

__all__ = [
    "find_hgs_binary",
    "find_kissat_binary",
    "solve_hgs",
    "solve_kissat",
]
