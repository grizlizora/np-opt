"""Deterministic PCG64 generators for 2D Euclidean TSP and CVRP instances."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from np_opt.types import CVRPInstance, TSPInstance


def _generate_coords(
    n_nodes: int,
    rng: np.random.Generator,
    clustered: bool,
    n_clusters: int,
    scale: float,
) -> NDArray[np.float64]:
    if not clustered:
        return rng.uniform(0.0, scale, size=(n_nodes, 2)).astype(np.float64)
    k = max(2, min(n_clusters, n_nodes // 4))
    centers = rng.uniform(0.15 * scale, 0.85 * scale, size=(k, 2))
    sigma = 0.06 * scale
    labels = rng.integers(0, k, size=n_nodes)
    coords = centers[labels] + rng.normal(0.0, sigma, size=(n_nodes, 2))
    return np.clip(coords, 0.0, scale).astype(np.float64)


def generate_tsp(
    n_nodes: int,
    seed: int = 42,
    clustered: bool = False,
    n_clusters: int = 5,
    scale: float = 1000.0,
    round_int: bool = False,
    name: str | None = None,
) -> TSPInstance:
    """Generate a reproducible 2D Euclidean TSP instance."""
    if n_nodes < 4:
        raise ValueError(f"n_nodes ({n_nodes}) must be >= 4")
    rng = np.random.Generator(np.random.PCG64(seed))
    coords = _generate_coords(n_nodes, rng, clustered=clustered, n_clusters=n_clusters, scale=scale)
    tag = "clustered" if clustered else "uniform"
    return TSPInstance(
        name=name or f"tsp_n{n_nodes}_{tag}_s{seed}",
        coords=coords,
        round_int=round_int,
        seed=seed,
    )


def generate_cvrp(
    n_customers: int,
    seed: int = 42,
    capacity: int = 100,
    demand_range: tuple[int, int] = (5, 25),
    clustered: bool = False,
    n_clusters: int = 5,
    scale: float = 1000.0,
    round_int: bool = True,
    name: str | None = None,
) -> CVRPInstance:
    """Generate a reproducible 2D Euclidean CVRP instance (depot at index 0)."""
    if n_customers < 3:
        raise ValueError(f"n_customers ({n_customers}) must be >= 3")
    lo, hi = demand_range
    if lo <= 0 or hi > capacity or lo > hi:
        raise ValueError(f"Invalid demand_range {demand_range} for capacity {capacity}")
    rng = np.random.Generator(np.random.PCG64(seed))
    cust_coords = _generate_coords(
        n_customers, rng, clustered=clustered, n_clusters=n_clusters, scale=scale
    )
    depot = np.array([[0.5 * scale, 0.5 * scale]], dtype=np.float64)
    coords = np.vstack([depot, cust_coords]).astype(np.float64)
    demands = np.zeros(n_customers + 1, dtype=np.int64)
    demands[1:] = rng.integers(lo, hi + 1, size=n_customers, dtype=np.int64)

    return CVRPInstance(
        name=name or f"cvrp_n{n_customers}_s{seed}",
        coords=coords,
        demands=demands,
        capacity=capacity,
        round_int=round_int,
        seed=seed,
    )
