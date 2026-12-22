"""Core immutable data contracts for SAT, TSP, CVRP instances and solve results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

ProblemType = Literal["SAT", "TSP", "CVRP"]
SolveStatus = Literal["SAT", "UNSAT", "FEASIBLE", "OPTIMAL", "UNKNOWN", "TIMEOUT", "ERROR"]


@dataclass(frozen=True, slots=True)
class SATInstance:
    """CNF formula in 1-indexed DIMACS literal representation."""

    name: str
    n_vars: int
    clauses: tuple[tuple[int, ...], ...]
    seed: int | None = None
    source_path: str | None = None

    @property
    def n_clauses(self) -> int:
        return len(self.clauses)

    @property
    def clause_ratio(self) -> float:
        return self.n_clauses / max(self.n_vars, 1)


@dataclass(frozen=True, slots=True)
class TSPInstance:
    """2D Euclidean TSP instance with raw FP64 coordinates."""

    name: str
    coords: NDArray[np.float64]
    round_int: bool = False
    bks: float | None = None
    seed: int | None = None
    source_path: str | None = None

    @property
    def n_nodes(self) -> int:
        return int(self.coords.shape[0])


@dataclass(frozen=True, slots=True)
class CVRPInstance:
    """Capacitated VRP instance: index 0 is depot, 1..n are customers."""

    name: str
    coords: NDArray[np.float64]
    demands: NDArray[np.int64]
    capacity: int
    round_int: bool = True
    bks: float | None = None
    seed: int | None = None
    source_path: str | None = None

    @property
    def n_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def n_customers(self) -> int:
        return int(self.coords.shape[0]) - 1


@dataclass(slots=True)
class SolveResult:
    """Canonical solver output audited by zero-trust validity oracles."""

    instance_name: str
    problem_type: ProblemType
    solver_name: str
    status: SolveStatus
    objective: float | None = None
    valid: bool = False
    wall_time_s: float = 0.0
    assignment: list[int] | None = None
    tour: list[int] | None = None
    routes: list[list[int]] | None = None
    bks: float | None = None
    gap_pct: float | None = None
    proof_status: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        """Serialize scalar telemetry fields to JSON-safe dictionary."""
        return {
            "instance_name": self.instance_name,
            "problem_type": self.problem_type,
            "solver_name": self.solver_name,
            "status": self.status,
            "objective": self.objective,
            "valid": self.valid,
            "wall_time_s": round(self.wall_time_s, 6),
            "bks": self.bks,
            "gap_pct": None if self.gap_pct is None else round(self.gap_pct, 4),
            "proof_status": self.proof_status,
            "metadata": self.metadata,
        }


def compute_gap_pct(objective: float | None, bks: float | None) -> float | None:
    """Compute percentage optimality gap relative to Best Known Solution."""
    if objective is None or bks is None or bks <= 0.0:
        return None
    return 100.0 * (objective - bks) / bks
