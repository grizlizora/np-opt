"""Unit tests: Lattice Gauge Shifting sectors & SAT unit-clause sharing soundness."""

from __future__ import annotations

import math

import numpy as np

import np_opt_core
from np_opt.generators.routing_gen import generate_cvrp
from np_opt.generators.sat_gen import generate_planted_3sat
from np_opt.oracles.cvrp_oracle import verify_cvrp_routes
from np_opt.puzzles.hgs_bridge_runner import solve_cvrp_hgs_bridge
from np_opt.puzzles.hybrid_runner import RoutingConfig, solve_cvrp_hybrid, solve_sat_hybrid
from np_opt.types import SATInstance


def test_gauge_sectors_preserves_feasibility_and_monotonic_cost() -> None:
    cvrp = generate_cvrp(120, seed=808, capacity=100)
    base = solve_cvrp_hybrid(
        cvrp, time_limit_s=0.12, seed=808,
        config=RoutingConfig(n_threads=1, max_iters=15, use_mera=False),
    )
    assert base.valid and base.routes and base.objective is not None
    coords_c = np.ascontiguousarray(cvrp.coords, dtype=np.float64)
    dem_c = np.ascontiguousarray(cvrp.demands, dtype=np.int64)

    # Pass 1 (shift=0) + Pass 2 (shift=pi/4): must remain 100% valid and non-worsening
    r1, c1 = np_opt_core.gauge_sector_pass_rust(
        base.routes, coords_c, dem_c, int(cvrp.capacity), True, 4, 0.0, 0.08, 42
    )
    ok1, true1, _ = verify_cvrp_routes(cvrp, r1, claimed_objective=c1, tol=1e-1)
    assert ok1 and true1 <= base.objective + 1e-6

    r2, c2 = np_opt_core.gauge_sector_pass_rust(
        r1, coords_c, dem_c, int(cvrp.capacity), True, 4, math.pi / 4.0, 0.08, 43
    )
    ok2, true2, _ = verify_cvrp_routes(cvrp, r2, claimed_objective=c2, tol=1e-1)
    assert ok2 and true2 <= true1 + 1e-6


def test_sat_unit_sharing_portfolio_soundness_sat_and_unsat() -> None:
    # Planted 3-SAT solved with 5-core unit-clause sharing must verify 100% against raw clauses
    inst, _ = generate_planted_3sat(220, ratio=4.26, seed=811, name="sat_p220_share")
    res = solve_sat_hybrid(inst, time_limit_s=3.0, n_threads=5)
    assert res.status == "SAT" and res.valid is True
    assert "units_shared" in res.metadata and int(res.metadata["units_shared"]) >= 0

    # PHP(5,4) UNSAT (20 vars, 45 clauses) — triggers conflicts/restarts and Z3 certifies UNSAT
    clauses: list[tuple[int, ...]] = []
    for p in range(5):
        clauses.append(tuple(p * 4 + h + 1 for h in range(4)))
    for h in range(4):
        for p1 in range(5):
            for p2 in range(p1 + 1, 5):
                clauses.append((-(p1 * 4 + h + 1), -(p2 * 4 + h + 1)))
    php = SATInstance(name="php54_share", n_vars=20, clauses=tuple(clauses))
    res_u = solve_sat_hybrid(php, time_limit_s=3.0, n_threads=5)
    assert res_u.status == "UNSAT" and res_u.valid is True


def test_hgs_bridge_5core_parallel_endosymbiosis() -> None:
    cvrp = generate_cvrp(80, seed=101, capacity=100)
    res = solve_cvrp_hgs_bridge(
        cvrp, time_limit_s=0.25, seed=42, use_mera_warm=False,
        solver_name="+mera_hgs_bridge_5t", n_threads=5,
    )
    assert res.valid is True and res.objective is not None
    assert res.metadata["n_threads"] == 5 and res.metadata["iterations"] > 0
    assert 0 <= int(res.metadata["winner_worker"]) < 5
