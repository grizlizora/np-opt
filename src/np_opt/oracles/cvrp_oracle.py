"""Zero-trust CVRP verifier on raw coordinates and exact int64 demands (GS-1)."""

from __future__ import annotations

import math

import numpy as np

from np_opt.oracles.tsp_oracle import edge_distance
from np_opt.types import CVRPInstance


def compute_cvrp_cost(instance: CVRPInstance, routes: list[list[int]]) -> float:
    """Compute exact CVRP cost directly from raw coordinates (depot=0)."""
    coords = instance.coords
    total = 0.0
    for route in routes:
        if not route:
            continue
        prev = 0
        for cust in route:
            total += edge_distance(coords, prev, cust, round_int=instance.round_int)
            prev = cust
        total += edge_distance(coords, prev, 0, round_int=instance.round_int)
    return total


def ceil_quantize_drift(val: float, scale: float = 1e6) -> int:
    """Quantize non-negative drift with ceil so any positive drift > 1e-12 is >= 1."""
    return 0 if val <= 1e-12 else int(math.ceil(val * scale))


def verify_cvrp_routes(
    instance: CVRPInstance,
    routes: list[list[int]],
    claimed_objective: float | None = None,
    tol: float = 1e-2,
) -> tuple[bool, float, str]:
    """Verify exact customer bijection 1..N, zero subtours, int64 capacity, and finite cost."""
    n_cust = instance.n_customers
    demands = instance.demands
    cap = int(instance.capacity)
    if cap <= 0:
        return False, math.inf, f"invalid non-positive capacity: {cap}"
    if not np.all(np.isfinite(instance.coords)):
        return False, math.inf, "instance coordinates contain non-finite values"
    if demands.shape[0] != instance.n_nodes or int(demands[0]) != 0 or np.any(demands < 0):
        return False, math.inf, "invalid demands vector (negative or non-zero depot demand)"

    seen: set[int] = set()
    clean_routes: list[list[int]] = []
    for r_idx, route in enumerate(routes):
        load: int = 0
        clean_r: list[int] = []
        for raw_node in route:
            if isinstance(raw_node, bool) or not isinstance(raw_node, (int, np.integer)):
                return False, math.inf, f"route {r_idx}: invalid node type {raw_node!r}"
            cust = int(raw_node)
            if cust == 0:
                return False, math.inf, f"route {r_idx}: depot 0 must not appear inside route"
            if cust < 1 or cust > n_cust:
                return False, math.inf, f"route {r_idx}: customer {cust} out of range 1..{n_cust}"
            if cust in seen:
                return False, math.inf, f"duplicate customer {cust} across routes"
            seen.add(cust)
            load += int(demands[cust])
            clean_r.append(cust)
        if load > cap:
            return False, math.inf, f"route {r_idx}: load {load} exceeds capacity {cap}"
        if clean_r:
            clean_routes.append(clean_r)

    if len(seen) != n_cust:
        missing = sorted(set(range(1, n_cust + 1)) - seen)[:5]
        return False, math.inf, f"missing {n_cust - len(seen)} customers (e.g. {missing})"

    true_cost = compute_cvrp_cost(instance, clean_routes)
    if not math.isfinite(true_cost):
        return False, true_cost, "non-finite CVRP cost"
    if claimed_objective is not None:
        if isinstance(claimed_objective, bool) or not math.isfinite(claimed_objective):
            return False, true_cost, f"non-finite claimed_objective: {claimed_objective!r}"
        drift = abs(true_cost - claimed_objective)
        mismatch = (ceil_quantize_drift(drift) > 0) if instance.round_int else (drift > tol)
        if mismatch:
            return (
                False,
                true_cost,
                f"objective mismatch: true={true_cost:.4f} vs claimed={claimed_objective:.4f}",
            )
    return True, true_cost, "CVRP_VERIFIED"
