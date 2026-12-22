"""Deterministic PCG64 random and planted 3-SAT generators (alpha=4.26)."""

from __future__ import annotations

import numpy as np

from np_opt.types import SATInstance


def generate_random_ksat(
    n_vars: int,
    ratio: float = 4.26,
    k: int = 3,
    seed: int = 42,
    name: str | None = None,
) -> SATInstance:
    """Generate a reproducible random k-SAT instance at the phase transition."""
    if n_vars < k:
        raise ValueError(f"n_vars ({n_vars}) must be >= k ({k})")
    n_clauses = max(1, int(round(n_vars * ratio)))
    rng = np.random.Generator(np.random.PCG64(seed))
    clauses: list[tuple[int, ...]] = []

    for _ in range(n_clauses):
        chosen = rng.choice(n_vars, size=k, replace=False) + 1
        signs = rng.choice(np.array([-1, 1], dtype=np.int64), size=k)
        lits = tuple(int(v * s) for v, s in zip(chosen, signs, strict=True))
        clauses.append(lits)

    inst_name = name or f"sat_n{n_vars}_r{ratio:.2f}_s{seed}"
    return SATInstance(
        name=inst_name,
        n_vars=n_vars,
        clauses=tuple(clauses),
        seed=seed,
    )


def generate_planted_3sat(
    n_vars: int,
    ratio: float = 4.26,
    seed: int = 42,
    name: str | None = None,
) -> tuple[SATInstance, list[int]]:
    """Generate a deterministic 3-SAT instance guaranteed satisfiable by a planted witness."""
    if n_vars < 3:
        raise ValueError(f"n_vars ({n_vars}) must be >= 3")
    n_clauses = max(1, int(round(n_vars * ratio)))
    rng = np.random.Generator(np.random.PCG64(seed))
    truth = rng.choice(np.array([-1, 1], dtype=np.int64), size=n_vars)
    witness = [int((i + 1) * truth[i]) for i in range(n_vars)]
    clauses: list[tuple[int, ...]] = []

    for _ in range(n_clauses):
        chosen = rng.choice(n_vars, size=3, replace=False)
        signs = rng.choice(np.array([-1, 1], dtype=np.int64), size=3)
        if not any(int(signs[j]) == int(truth[chosen[j]]) for j in range(3)):
            flip_idx = int(rng.integers(0, 3))
            signs[flip_idx] = truth[chosen[flip_idx]]
        lits = tuple(int((chosen[j] + 1) * signs[j]) for j in range(3))
        clauses.append(lits)

    inst_name = name or f"planted_3sat_n{n_vars}_s{seed}"
    inst = SATInstance(name=inst_name, n_vars=n_vars, clauses=tuple(clauses), seed=seed)
    return inst, witness
