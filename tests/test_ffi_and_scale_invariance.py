"""Regression & audit tests: FFI guards, scale invariance, HGS N>=800, ablation & IO."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import np_opt_core
from np_opt.bench.compare_sota import ABLATION_ROUTING
from np_opt.generators.routing_gen import generate_cvrp, generate_tsp
from np_opt.io.vrplib_io import read_vrp
from np_opt.puzzles.hgs_bridge_runner import solve_cvrp_hgs_bridge
from np_opt.puzzles.hybrid_runner import (
    RoutingConfig,
    solve_cvrp_hybrid,
    solve_sat_hybrid,
    solve_tsp_hybrid,
)
from np_opt.puzzles.sat_phase_oracle import run_gated_phase_oracle
from np_opt.types import CVRPInstance, SATInstance, TSPInstance


def test_ffi_guards_reject_non_finite_inputs() -> None:
    """Non-finite budgets and NaN CSR distances must raise ValueError cleanly (no panic)."""
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    demands = np.array([0, 1, 1, 1], dtype=np.int64)
    ip, idx, dists, _, _ = np_opt_core.build_sparse_csr(coords, 3, False, False)

    bad_dists = dists.copy()
    bad_dists[0] = float("nan")
    with pytest.raises(ValueError, match="distances"):
        np_opt_core.run_physarum_csr(ip, idx, bad_dists, 4, 5, 0.25, 0.95, 42, demands)

    with pytest.raises(ValueError, match="time_limit_s"):
        np_opt_core.solve_tsp_rust(coords, ip, idx, False, float("inf"), 42)
    with pytest.raises(ValueError, match="time_limit_s"):
        np_opt_core.solve_cvrp_rust(coords, demands, 5, ip, idx, False, float("nan"), 42)
    with pytest.raises(ValueError, match="budget_s"):
        np_opt_core.gauge_sector_pass_rust([[1, 2, 3]], coords, demands, 5, False, 2, 0.0, float("inf"))
    with pytest.raises(ValueError, match="phase_shift"):
        np_opt_core.gauge_sector_pass_rust([[1, 2, 3]], coords, demands, 5, False, 2, float("nan"), 0.05)

    c_ptr = np.array([0, 2], dtype=np.uint32)
    c_lits = np.array([1, -2], dtype=np.int32)
    with pytest.raises(ValueError, match="time_limit_s"):
        np_opt_core.solve_sat_native_rust(2, c_ptr, c_lits, float("inf"), False, True, 42, 1)


def test_unit_square_scale_invariance_tsp_and_cvrp() -> None:
    """[0, 1]^2 TSP and CVRP must run cleanly without clamping thermostat/penalties to 1.0."""
    base_tsp = generate_tsp(40, seed=111, name="tsp_unit")
    unit_tsp = TSPInstance(
        name="tsp_unit", coords=base_tsp.coords / 1000.0, round_int=False, bks=None
    )
    res_t = solve_tsp_hybrid(unit_tsp, time_limit_s=0.12, seed=42)
    assert res_t.valid and res_t.objective is not None and 0.0 < res_t.objective < 20.0

    base_cvrp = generate_cvrp(40, seed=112, capacity=40, name="cvrp_unit")
    unit_cvrp = CVRPInstance(
        name="cvrp_unit",
        coords=base_cvrp.coords / 1000.0,
        demands=base_cvrp.demands,
        capacity=base_cvrp.capacity,
        round_int=False,
    )
    cfg = RoutingConfig(k_neighbors=16, use_physarum=True, use_mera=False, n_threads=1)
    res_c = solve_cvrp_hybrid(unit_cvrp, time_limit_s=0.15, seed=42, config=cfg)
    assert res_c.valid and res_c.objective is not None and 0.0 < res_c.objective < 40.0


def test_hgs_bridge_mera_and_onthefly_dist_n820() -> None:
    """End-to-end 5t HGS bridge on N=820 exercises MERA warm-start and on-the-fly dist."""
    inst = generate_cvrp(820, seed=8201, capacity=120, name="cvrp_n820_audit")
    res = solve_cvrp_hgs_bridge(
        inst, time_limit_s=0.5, seed=42, use_mera_warm=True,
        solver_name="+mera_hgs_bridge_5t", n_threads=5,
    )
    assert res.valid and res.objective is not None and res.objective > 0.0
    assert res.metadata.get("warm_seeded") is True
    assert int(res.metadata.get("iterations", 0)) > 0


def test_ablation_use_mera_flags_and_seed_zero() -> None:
    """All 7 non-MERA ablation presets must set use_mera=False, and seed=0 must be preserved."""
    non_mera = [
        "hybrid_bare_1t", "+sparse_alpha_1t", "+physarum_1t", "+eax_thermo_1t",
        "+eax_thermo_5t", "+full_hybrid_1t", "+full_hybrid_5t",
    ]
    for name in non_mera:
        assert ABLATION_ROUTING[name].use_mera is False, f"{name} unexpectedly enabled MERA"
    assert ABLATION_ROUTING["+mera_rust_1t"].use_mera is True
    assert ABLATION_ROUTING["+mera_rust_5t"].use_mera is True

    sat0 = SATInstance(name="sat_seed0", n_vars=4, clauses=((1, 2), (-1, 3), (2, -3, 4)), seed=0)
    oracle = run_gated_phase_oracle(sat0, sp_iters=6, kuramoto_steps=4)
    assert len(oracle.polarities) == 4
    res = solve_sat_hybrid(sat0, time_limit_s=0.5, use_sp_kuramoto=True, use_knee_governor=True)
    assert res.status == "SAT" and res.valid


def test_vrplib_io_rejects_missing_demands_or_zero_capacity(tmp_path: Path) -> None:
    """read_vrp must raise ValueError on incomplete DEMAND_SECTION or CAPACITY <= 0."""
    missing_dem = tmp_path / "missing_dem.vrp"
    missing_dem.write_text(
        "NAME : bad1\nDIMENSION : 3\nCAPACITY : 10\nNODE_COORD_SECTION\n"
        "1 0 0\n2 1 0\n3 0 1\nDEMAND_SECTION\n1 0\n2 5\nDEPOT_SECTION\n1\n-1\nEOF\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="demands="):
        read_vrp(missing_dem)

    zero_cap = tmp_path / "zero_cap.vrp"
    zero_cap.write_text(
        "NAME : bad2\nDIMENSION : 2\nCAPACITY : 0\nNODE_COORD_SECTION\n"
        "1 0 0\n2 1 0\nDEMAND_SECTION\n1 0\n2 5\nDEPOT_SECTION\n1\n-1\nEOF\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cap=0"):
        read_vrp(zero_cap)
