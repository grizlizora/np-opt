"""Zero-trust validity oracles for SAT, TSP, and CVRP (GS-1, K15)."""

from np_opt.oracles.cvrp_oracle import compute_cvrp_cost, verify_cvrp_routes
from np_opt.oracles.sat_oracle import audit_sat_result, verify_sat_assignment, verify_unsat_proof
from np_opt.oracles.tsp_oracle import compute_tsp_cost, edge_distance, verify_tsp_tour

__all__ = [
    "audit_sat_result",
    "compute_cvrp_cost",
    "compute_tsp_cost",
    "edge_distance",
    "verify_cvrp_routes",
    "verify_sat_assignment",
    "verify_tsp_tour",
    "verify_unsat_proof",
]
