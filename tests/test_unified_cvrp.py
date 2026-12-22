"""Unit tests: unified CVRP (1t/5t), seed=0, [0,1]^2 fallback & FFI guards."""

from __future__ import annotations

import numpy as np
import pytest

import np_opt_core
from np_opt.generators.routing_gen import generate_cvrp
from np_opt.oracles.cvrp_oracle import verify_cvrp_routes
from np_opt.puzzles.unified_cvrp_runner import solve_cvrp_unified
from np_opt.types import CVRPInstance


def test_unified_cvrp_1t_5t_and_seed_zero() -> None:
    """solve_cvrp_unified produces CVRP_VERIFIED solutions on 1t/5t and preserves seed=0."""
    inst = generate_cvrp(60, seed=0, capacity=100, name="cvrp_u60")
    res1 = solve_cvrp_unified(inst, time_limit_s=0.25, n_threads=1)
    assert res1.valid and res1.proof_status == "CVRP_VERIFIED"
    assert res1.metadata.get("rust_fallback") is False
    ok1, _, _ = verify_cvrp_routes(inst, res1.routes or [], tol=1e-2)
    assert ok1

    res5 = solve_cvrp_unified(inst, time_limit_s=0.30, n_threads=5)
    assert res5.valid and res5.proof_status == "CVRP_VERIFIED"
    assert res5.metadata.get("n_threads") == 5
    ok5, _, _ = verify_cvrp_routes(inst, res5.routes or [], tol=1e-2)
    assert ok5


def test_unified_cvrp_unit_square_clean_rust_fallback() -> None:
    """On [0, 1]^2 scale (< 0.1 HGS maxDist guardrail), HgsSession fails & Rust takes over."""
    base = generate_cvrp(32, seed=77, capacity=50, name="cvrp_tiny_unit")
    unit_inst = CVRPInstance(
        name="cvrp_tiny_unit",
        coords=base.coords / 1_000_000.0,
        demands=base.demands,
        capacity=base.capacity,
        round_int=False,
        seed=0,
    )
    res = solve_cvrp_unified(unit_inst, time_limit_s=0.20, n_threads=5)
    assert res.valid and res.proof_status == "CVRP_VERIFIED"
    assert res.metadata.get("rust_fallback") is True
    assert res.objective is not None and 0.0 < res.objective < 1.0


def test_rust_elites_seed_routes_validation_and_mera_wrapper() -> None:
    """FFI rejects NaN coords, Inf budgets, and duplicate-customer seed_routes."""
    inst = generate_cvrp(30, seed=1601, capacity=60, name="cvrp_ffi_seed")
    coords = np.ascontiguousarray(inst.coords, dtype=np.float64)
    dem = np.ascontiguousarray(inst.demands, dtype=np.int64)
    ip, idx, _, _, _ = np_opt_core.build_sparse_csr(coords, 12, True, True)

    bad_coords = coords.copy()
    bad_coords[1, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        np_opt_core.solve_cvrp_elites_rust(bad_coords, dem, 60, ip, idx, True, 0.1, 42, 1)

    with pytest.raises(ValueError, match="time_limit_s"):
        np_opt_core.solve_cvrp_elites_rust(coords, dem, 60, ip, idx, True, float("inf"), 42, 1)

    dup_routes = [[1, 1, 2], list(range(3, 31))]
    with pytest.raises(ValueError, match="duplicate"):
        np_opt_core.solve_cvrp_elites_rust(
            coords, dem, 60, ip, idx, True, 0.1, 42, 1, False, dup_routes,
        )

    mera_r = np_opt_core.run_mera_warmstart_rust(coords, dem, 60, ip, idx, True, 0.06, 42)
    flat = [c for r in mera_r for c in r]
    assert sorted(flat) == list(range(1, 31))
