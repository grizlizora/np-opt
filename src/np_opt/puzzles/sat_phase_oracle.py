"""Rust-backed per-edge Log-Domain SP-y & fixed Kuramoto XY phase oracle for rephase."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

import np_opt_core
from np_opt.device import check_finite
from np_opt.registry import SAT_PUZZLES
from np_opt.types import SATInstance


@dataclass(frozen=True, slots=True)
class PhaseOracleOutput:
    """Per-variable rephase polarity hints and convergence diagnostics."""

    polarities: NDArray[np.int8]
    sp_bias: NDArray[np.float64]
    kuramoto_order: float
    sp_residual: float
    polarized_frac: float
    sp_converged: bool
    gate_open: bool
    sp_iters: int


def pack_cnf(instance: SATInstance) -> tuple[NDArray[np.uint32], NDArray[np.int32]]:
    ptr = np.empty(len(instance.clauses) + 1, dtype=np.uint32)
    ptr[0] = 0
    lits: list[int] = []
    for idx, cl in enumerate(instance.clauses):
        lits.extend(cl)
        ptr[idx + 1] = len(lits)
    return ptr, np.asarray(lits, dtype=np.int32)


@SAT_PUZZLES.register("sp_kuramoto_rephase")
def run_gated_phase_oracle(
    instance: SATInstance, sp_iters: int = 16, kuramoto_steps: int = 16
) -> PhaseOracleOutput:
    """Compute per-edge Log-Domain SP-y + Kuramoto XY phases in Rust (< 1 ms)."""
    c_ptr, c_lits = pack_cnf(instance)
    sat_seed = 42 if instance.seed is None else int(instance.seed)
    pol, bias, info = np_opt_core.run_sat_phase_oracle_rust(
        instance.n_vars, c_ptr, c_lits, sp_iters, kuramoto_steps, sat_seed
    )
    check_finite(bias, "sp_bias")
    return PhaseOracleOutput(
        polarities=np.asarray(pol, dtype=np.int8),
        sp_bias=np.asarray(bias, dtype=np.float64),
        kuramoto_order=float(info["kuramoto_order"]),
        sp_residual=float(info["sp_residual"]),
        polarized_frac=float(info["polarized_frac"]),
        sp_converged=bool(info["sp_converged"]),
        gate_open=bool(info["gate_open"]),
        sp_iters=int(info["sp_iters"]),
    )
