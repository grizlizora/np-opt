"""Deterministic PCG64 generators for SAT, TSP, and CVRP benchmarks."""

from np_opt.generators.routing_gen import generate_cvrp, generate_tsp
from np_opt.generators.sat_gen import generate_planted_3sat, generate_random_ksat

__all__ = [
    "generate_cvrp",
    "generate_planted_3sat",
    "generate_random_ksat",
    "generate_tsp",
]
