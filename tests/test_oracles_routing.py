"""Zero-trust TSP and CVRP oracle tests including NaN/Inf/bool/negative guards."""

from __future__ import annotations

import numpy as np

from np_opt.oracles.cvrp_oracle import compute_cvrp_cost, verify_cvrp_routes
from np_opt.oracles.tsp_oracle import compute_tsp_cost, verify_tsp_tour
from np_opt.types import CVRPInstance, TSPInstance


def _square_tsp() -> TSPInstance:
    coords = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float64)
    return TSPInstance(name="sq4", coords=coords, round_int=False)


def _tiny_cvrp() -> CVRPInstance:
    coords = np.array(
        [[0.0, 0.0], [3.0, 4.0], [6.0, 8.0], [0.0, 5.0], [5.0, 0.0]], dtype=np.float64
    )
    demands = np.array([0, 40, 40, 30, 50], dtype=np.int64)
    return CVRPInstance(name="tiny4", coords=coords, demands=demands, capacity=80, round_int=True)


def test_tsp_oracle_valid_and_exact_cost() -> None:
    inst = _square_tsp()
    ok, cost, msg = verify_tsp_tour(inst, [0, 1, 2, 3], claimed_objective=40.0)
    assert ok is True and abs(cost - 40.0) < 1e-9 and msg == "TSP_VERIFIED"
    assert abs(compute_tsp_cost(inst, [0, 1, 2, 3]) - 40.0) < 1e-9


def test_tsp_oracle_rejects_nan_inf_bool_subtour_and_oob() -> None:
    inst = _square_tsp()
    for bad_obj in (float("nan"), float("inf"), float("-inf")):
        ok, _, msg = verify_tsp_tour(inst, [0, 1, 2, 3], claimed_objective=bad_obj)
        assert ok is False and "non-finite" in msg
    ok_bool, _, msg_bool = verify_tsp_tour(inst, [False, True, 2, 3])
    assert ok_bool is False and "invalid node type" in msg_bool
    ok_oob, _, msg_oob = verify_tsp_tour(inst, [0, 1, 2, 99])
    assert ok_oob is False and "out of range" in msg_oob
    ok_dup, _, msg_dup = verify_tsp_tour(inst, [0, 1, 1, 3])
    assert ok_dup is False and "duplicate" in msg_dup
    ok_cost, _, msg_cost = verify_tsp_tour(inst, [0, 1, 2, 3], claimed_objective=10.0)
    assert ok_cost is False and "mismatch" in msg_cost


def test_cvrp_oracle_valid_and_negative_guards() -> None:
    inst = _tiny_cvrp()
    routes = [[1, 2], [3, 4]]
    expected = compute_cvrp_cost(inst, routes)
    ok, cost, msg = verify_cvrp_routes(inst, routes, claimed_objective=expected)
    assert ok is True and abs(cost - expected) < 1e-9 and msg == "CVRP_VERIFIED"

    for bad_obj in (float("nan"), float("inf"), float("-inf")):
        ok_n, _, msg_n = verify_cvrp_routes(inst, routes, claimed_objective=bad_obj)
        assert ok_n is False and "non-finite" in msg_n
    ok_bool, _, msg_b = verify_cvrp_routes(inst, [[True, 2], [3, 4]])
    assert ok_bool is False and "invalid node type" in msg_b
    ok_oob, _, msg_oob = verify_cvrp_routes(inst, [[1, 2], [3, 9]])
    assert ok_oob is False and "out of range" in msg_oob

    bad_cap = CVRPInstance("bc", inst.coords, inst.demands, capacity=-5)
    assert verify_cvrp_routes(bad_cap, routes)[0] is False
    bad_dem = CVRPInstance("bd", inst.coords, np.array([0, -1, 40, 30, 50], dtype=np.int64), 80)
    assert verify_cvrp_routes(bad_dem, routes)[0] is False


def test_cvrp_oracle_rejects_overload_depot_missing_duplicate() -> None:
    inst = _tiny_cvrp()
    assert "exceeds capacity" in verify_cvrp_routes(inst, [[1, 2, 3], [4]])[2]
    assert "depot 0" in verify_cvrp_routes(inst, [[0, 1, 2], [3, 4]])[2]
    assert "duplicate" in verify_cvrp_routes(inst, [[1, 2], [2, 3, 4]])[2]
    assert "missing" in verify_cvrp_routes(inst, [[1, 2], [3]])[2]
    assert "mismatch" in verify_cvrp_routes(inst, [[1, 2], [3, 4]], claimed_objective=1.0)[2]
