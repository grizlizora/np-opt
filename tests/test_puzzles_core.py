"""Tests for Rust PyO3 core, FFI guards, puzzles, P-core mode, and ablation schema."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import np_opt_core
from np_opt.bench.compare_sota import ABLATION_ROUTING
from np_opt.generators.routing_gen import generate_cvrp, generate_tsp
from np_opt.generators.sat_gen import generate_planted_3sat
from np_opt.io.dimacs import read_dimacs
from np_opt.puzzles.hybrid_runner import (
    RoutingConfig,
    solve_cvrp_hybrid,
    solve_sat_hybrid,
    solve_tsp_hybrid,
)
from np_opt.puzzles.sat_phase_oracle import pack_cnf, run_gated_phase_oracle
from np_opt.types import SATInstance


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_rust_sparse_csr_wedge_physarum_and_ffi_guards() -> None:
    assert np_opt_core.wedge_crossing_2d(0.0, 0.0, 10.0, 10.0, 0.0, 10.0, 10.0, 0.0) is True
    assert np_opt_core.wedge_crossing_2d(0.0, 0.0, 10.0, 0.0, 0.0, 5.0, 10.0, 5.0) is False

    # FFI boundary rejects invalid shapes/NaNs/OOB CSR with ValueError (never SIGABRT)
    with pytest.raises(ValueError, match="shape"):
        np_opt_core.build_sparse_csr(np.zeros((5, 3), dtype=np.float64), 4, True, False)
    with pytest.raises(ValueError, match="NaN"):
        np_opt_core.build_sparse_csr(np.array([[0.0, np.nan], [1.0, 1.0]]), 2, True, False)
    with pytest.raises(ValueError, match="CSR"):
        np_opt_core.run_physarum_csr(
            np.array([0, 1, 2], dtype=np.uint32), np.array([0, 99], dtype=np.uint32),
            np.array([1.0, 1.0], dtype=np.float64), 2,
        )
    with pytest.raises(ValueError, match="n_nodes > 0"):
        np_opt_core.run_physarum_csr(
            np.array([0], dtype=np.uint32), np.array([], dtype=np.uint32),
            np.array([], dtype=np.float64), 0,
        )
    with pytest.raises(ValueError, match="monotonic"):
        np_opt_core.run_sat_phase_oracle_rust(
            3, np.array([0, 2, 1, 3], dtype=np.uint32), np.array([1, -2, 3], dtype=np.int32)
        )

    tsp = generate_tsp(40, seed=5, scale=1.0)
    indptr, indices, dists, alpha_w, g_delta = np_opt_core.build_sparse_csr(tsp.coords, 12, True, False)
    assert indptr.shape == (41,) and indices.shape == dists.shape == alpha_w.shape
    assert 0.0 <= g_delta <= 1.0
    cond, iters, jacc = np_opt_core.run_physarum_csr(indptr, indices, dists, 40, 10, 0.25, 0.95, 42)
    assert cond.shape == dists.shape and np.all(np.isfinite(cond)) and 1 <= iters <= 10
    assert 0.0 <= jacc <= 1.0


def test_rust_sat_phase_oracle_and_kissat_hybrid() -> None:
    ph6_p = _pkg_root() / "vendor" / "kissat-hybrid" / "test" / "cnf" / "ph6.cnf"
    po_ph6 = run_gated_phase_oracle(read_dimacs(ph6_p))
    assert po_ph6.kuramoto_order < 0.99  # Non-degenerate init (no spurious order=1.0)

    inst, _ = generate_planted_3sat(40, ratio=4.26, seed=11)
    res_sat = solve_sat_hybrid(inst, time_limit_s=2.0)
    assert res_sat.status == "SAT" and res_sat.valid is True
    assert res_sat.metadata.get("native_ipasir") is True


def test_mera_and_cpp_hgs_bridge() -> None:
    from np_opt.puzzles.hgs_bridge_runner import solve_cvrp_hgs_bridge

    cvrp = generate_cvrp(50, seed=42, capacity=100)
    res_b = solve_cvrp_hgs_bridge(cvrp, time_limit_s=0.2, seed=42, use_mera_warm=False)
    assert res_b.valid is True and res_b.objective is not None
    assert res_b.metadata.get("iterations", 0) > 0 and res_b.wall_time_s <= 0.28

    big = generate_cvrp(820, seed=82, capacity=150)
    cfg_m = RoutingConfig(use_physarum=True, use_mera=True, n_threads=1)
    res_m = solve_cvrp_hybrid(big, time_limit_s=0.35, seed=82, config=cfg_m)
    assert res_m.valid is True and res_m.wall_time_s < 0.75


def test_eax_crossover_recombines_distinct_valid_tour() -> None:
    tsp = generate_tsp(24, seed=7)
    parent_a = list(range(24))
    parent_b = [0, 3, 6, 9, 12, 15, 18, 21, 1, 4, 7, 10, 13, 16, 19, 22, 2, 5, 8, 11, 14, 17, 20, 23]
    child = np_opt_core.eax_crossover_tsp(parent_a, parent_b, tsp.coords, False, 42)
    assert len(child) == 24 and sorted(child) == list(range(24))
    # Rotate both to start at 0 and verify non-trivial recombination (not parent_a fallback)
    ia, ic = parent_a.index(0), child.index(0)
    rot_a = parent_a[ia:] + parent_a[:ia]
    rot_c = child[ic:] + child[:ic]
    assert rot_c != rot_a and rot_c != [rot_a[0], *reversed(rot_a[1:])]


def test_hybrid_pcore_mode_and_ablation_schema() -> None:
    expected = {
        "hybrid_bare_1t", "+sparse_alpha_1t", "+physarum_1t",
        "+eax_thermo_1t", "+eax_thermo_5t", "+full_hybrid_1t", "+full_hybrid_5t",
    }
    assert expected <= set(ABLATION_ROUTING)
    tsp = generate_tsp(35, seed=12)
    cfg5 = RoutingConfig(
        k_neighbors=16, use_physarum=True, use_eax=True, use_thermostat=True, n_threads=5
    )
    res_t = solve_tsp_hybrid(tsp, time_limit_s=0.1, seed=12, config=cfg5)
    assert res_t.valid is True and res_t.metadata["ffi_calls"] <= 10
    cvrp = generate_cvrp(30, seed=13, capacity=100)
    res_c = solve_cvrp_hybrid(cvrp, time_limit_s=0.12, seed=13, config=cfg5)
    assert res_c.valid is True and res_c.metadata["ffi_calls"] <= 10


def test_sat_bva_extension_and_unit_sharing_no_false_unsat() -> None:
    cls = [(-a, b) for a in range(1, 9) for b in range(9, 17)]
    cls += [(1, 2), (-1, 2), (2, 17), (-2, 17), (17, 18), (-17, 18)]
    sat_bva = SATInstance("bva_unit_sound", 18, tuple(cls))
    cp, cl = pack_cnf(sat_bva)
    rc, model, _ = np_opt_core.solve_sat_native_rust(18, cp, cl, 2.0, True, True, 42, 5)
    assert rc == 10 and len(model) == 18 and {2, 17, 18} <= set(model)
    assert all(any(lit in set(model) for lit in c) for c in sat_bva.clauses)
