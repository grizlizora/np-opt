"""Unit tests: 5-core SAT portfolio, Quorum Backbone, CVRP EAX & L1 sparse HGS bridge."""

from __future__ import annotations

import numpy as np
import pytest

import np_opt_core
from np_opt.generators.routing_gen import generate_cvrp
from np_opt.generators.sat_gen import generate_planted_3sat
from np_opt.puzzles.hgs_bridge_runner import bridge_lib_filename, solve_cvrp_hgs_bridge
from np_opt.puzzles.hybrid_runner import solve_sat_hybrid
from np_opt.types import SATInstance


def test_sat_portfolio_5core_solves_planted_and_unsat() -> None:
    inst, _ = generate_planted_3sat(140, ratio=4.26, seed=701, name="sat_p140_5t")
    res = solve_sat_hybrid(
        inst, time_limit_s=3.0, use_sp_kuramoto=True, use_knee_governor=True,
        solver_name="kissat_portfolio_5t", n_threads=5,
    )
    assert res.status == "SAT" and res.valid is True
    assert res.metadata["n_threads"] == 5
    assert 0 <= int(res.metadata["winner_worker"]) < 5

    # Small UNSAT instance certified via Z3 oracle
    unsat = SATInstance(
        name="unsat_pigeon2", n_vars=3,
        clauses=((1, 2), (-1, 2), (1, -2), (-1, -2), (3,)),
    )
    res_u = solve_sat_hybrid(
        unsat, time_limit_s=2.0, use_sp_kuramoto=True, use_knee_governor=True,
        solver_name="kissat_portfolio_5t", n_threads=5,
    )
    assert res_u.status == "UNSAT" and res_u.valid is True


def test_cvrp_eax_edge_preservation_and_bijection() -> None:
    cvrp = generate_cvrp(24, seed=77, capacity=100)
    pa = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18], [19, 20, 21, 22, 23, 24]]
    pb = [[1, 2, 3, 10, 11, 12], [7, 8, 9, 4, 5, 6], [13, 14, 15, 22, 23, 24], [19, 20, 21, 16, 17, 18]]
    child = np_opt_core.cvrp_eax_giant(pa, pb, np.ascontiguousarray(cvrp.coords), 42)
    assert len(child) == 24 and sorted(child) == list(range(1, 25))
    # Shared edges (1,2), (2,3), (7,8), (13,14), (19,20) must be preserved adjacent in child
    adj = {frozenset((child[i], child[i + 1])) for i in range(len(child) - 1)}
    for u, v in [(1, 2), (2, 3), (7, 8), (13, 14), (19, 20)]:
        assert frozenset((u, v)) in adj

    with pytest.raises(ValueError):
        np_opt_core.cvrp_eax_giant([[0, 1]], pb, np.ascontiguousarray(cvrp.coords), 42)


def test_quorum_backbone_locks_consensus_chains() -> None:
    cvrp = generate_cvrp(20, seed=88, capacity=200)
    r_base = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15], [16, 17, 18, 19, 20]]
    r_alt = [[1, 2, 3, 10, 9], [6, 7, 8, 5, 4], [11, 12, 13, 20, 19], [16, 17, 18, 15, 14]]
    # 4 identical + 1 divergent -> quorum 4/5 locks every edge in r_base (16 edges -> 4 super-nodes)
    islands = [r_base, r_base, r_base, r_base, r_alt]
    n_super, locked = np_opt_core.quorum_backbone_summary(
        islands, np.ascontiguousarray(cvrp.coords), np.ascontiguousarray(cvrp.demands),
        int(cvrp.capacity), 4,
    )
    assert locked == 16 and n_super == 4


def test_l1_onthefly_hgs_bridge_large_n() -> None:
    # Triggers L1 flat-coords on-the-fly dist (N >= 1500, no 200 MB timeCost matrix)
    big = generate_cvrp(1520, seed=152, capacity=200)
    res = solve_cvrp_hgs_bridge(big, time_limit_s=0.45, seed=42, use_mera_warm=False)
    assert res.valid is True and res.objective is not None
    assert res.metadata.get("iterations", 0) > 0 and res.wall_time_s <= 0.65


def test_cross_platform_lib_names_and_pcore_autodetect() -> None:
    assert bridge_lib_filename("darwin") == "libhgs_bridge.dylib"
    assert bridge_lib_filename("linux") == "libhgs_bridge.so"
    assert bridge_lib_filename("win32") == "hgs_bridge.dll"
    pcores = np_opt_core.detect_pcores_rust()
    assert 1 <= pcores <= 64
    # n_threads=0 auto-detects P-cores/CPUs dynamically
    inst, _ = generate_planted_3sat(80, ratio=4.26, seed=709, name="sat_p80_auto")
    res = solve_sat_hybrid(inst, time_limit_s=2.0, n_threads=0)
    assert res.status == "SAT" and res.valid is True and res.metadata["n_threads"] == pcores
