"""Zero-trust 2D Euclidean TSP tour verifier on raw FP64 coordinates (GS-1)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from np_opt.types import TSPInstance


def edge_distance(
    coords: NDArray[np.float64], i: int, j: int, round_int: bool = False
) -> float:
    """Compute exact 2D Euclidean distance matching C++ std::round half-away-from-zero."""
    dx = float(coords[i, 0] - coords[j, 0])
    dy = float(coords[i, 1] - coords[j, 1])
    dist = math.hypot(dx, dy)
    return float(math.floor(dist + 0.5)) if round_int else dist


def compute_tsp_cost(instance: TSPInstance, tour: list[int] | tuple[int, ...]) -> float:
    """Compute closed Hamiltonian cycle length directly from raw coordinates."""
    n = len(tour)
    if n == 0:
        return 0.0
    coords = instance.coords
    return sum(
        edge_distance(coords, tour[idx], tour[(idx + 1) % n], round_int=instance.round_int)
        for idx in range(n)
    )


def verify_tsp_tour(
    instance: TSPInstance,
    tour: list[int] | tuple[int, ...],
    claimed_objective: float | None = None,
    tol: float = 1e-4,
) -> tuple[bool, float, str]:
    """Verify exact bijection over 0..N-1, zero subtours, and finite exact objective match."""
    n = instance.n_nodes
    if len(tour) != n:
        return False, math.inf, f"tour length {len(tour)} != n_nodes {n}"
    if not np.all(np.isfinite(instance.coords)):
        return False, math.inf, "instance coordinates contain non-finite values"

    seen: set[int] = set()
    clean: list[int] = []
    for node in tour:
        if isinstance(node, bool) or not isinstance(node, (int, np.integer)):
            return False, math.inf, f"invalid node type: {node!r}"
        inode = int(node)
        if inode < 0 or inode >= n:
            return False, math.inf, f"node out of range: {inode}"
        if inode in seen:
            return False, math.inf, f"duplicate node (subtour/invalid): {inode}"
        seen.add(inode)
        clean.append(inode)

    true_cost = compute_tsp_cost(instance, clean)
    if not math.isfinite(true_cost):
        return False, true_cost, "non-finite tour cost"
    if claimed_objective is not None:
        if isinstance(claimed_objective, bool) or not math.isfinite(claimed_objective):
            return False, true_cost, f"non-finite claimed_objective: {claimed_objective!r}"
        if abs(true_cost - claimed_objective) > tol:
            return (
                False,
                true_cost,
                f"objective mismatch: true={true_cost:.6f} vs claimed={claimed_objective:.6f}",
            )
    return True, true_cost, "TSP_VERIFIED"
