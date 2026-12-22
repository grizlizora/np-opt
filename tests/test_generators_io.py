"""Determinism, round-trip DIMACS/CVRPLIB I/O, telemetry, and registry tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from np_opt.device import check_finite, get_hardware_profile, select_backend
from np_opt.generators.routing_gen import generate_cvrp, generate_tsp
from np_opt.generators.sat_gen import generate_planted_3sat, generate_random_ksat
from np_opt.io.dimacs import read_dimacs, write_dimacs
from np_opt.io.vrplib_io import read_vrp, write_vrp
from np_opt.registry import Registry
from np_opt.telemetry import AtomicJsonlLogger, read_jsonl, write_atomic_json


def test_sat_generator_deterministic_and_dimacs_roundtrip(tmp_path: Path) -> None:
    a = generate_random_ksat(40, ratio=4.26, seed=123)
    b = generate_random_ksat(40, ratio=4.26, seed=123)
    assert a.clauses == b.clauses
    p = write_dimacs(a, tmp_path / "r.cnf")
    loaded = read_dimacs(p)
    assert loaded.n_vars == a.n_vars
    assert loaded.clauses == a.clauses

    planted, witness = generate_planted_3sat(25, seed=77)
    assert len(witness) == 25 and planted.n_vars == 25


def test_routing_generators_deterministic_and_vrp_roundtrip(tmp_path: Path) -> None:
    t1 = generate_tsp(40, seed=19, clustered=True)
    t2 = generate_tsp(40, seed=19, clustered=True)
    assert np.array_equal(t1.coords, t2.coords)

    c1 = generate_cvrp(30, seed=21, capacity=100)
    c2 = generate_cvrp(30, seed=21, capacity=100)
    assert np.array_equal(c1.coords, c2.coords)
    assert np.array_equal(c1.demands, c2.demands)

    vrp_path = write_vrp(c1, tmp_path / "c1.vrp")
    loaded = read_vrp(vrp_path, round_int=True)
    assert loaded.capacity == c1.capacity
    assert np.allclose(loaded.coords, c1.coords, atol=1e-5)
    assert np.array_equal(loaded.demands, c1.demands)


def test_device_policy_nan_guard_registry_and_telemetry(tmp_path: Path) -> None:
    prof = get_hardware_profile()
    assert prof.p_cores >= 1
    assert select_backend(500, "local_search") == "cpu"
    assert select_backend(5000, "sparse_csr") == "cpu"
    with pytest.raises(ValueError, match="Non-finite"):
        check_finite(np.array([1.0, np.nan]), "bad")

    reg: Registry[Callable[..., Any]] = Registry("test_reg")
    reg.register_instance("k1", lambda x: x)
    assert "k1" in reg and reg.keys() == ["k1"]
    with pytest.raises(KeyError, match="duplicate"):
        reg.register_instance("k1", lambda x: x)

    jl = AtomicJsonlLogger(tmp_path / "run.jsonl", run_id="t1")
    jl.log({"metric": 1.5})
    jl.log({"metric": 2.5})
    rows = read_jsonl(tmp_path / "run.jsonl")
    assert len(rows) == 2 and rows[0]["run_id"] == "t1"
    jp = write_atomic_json(tmp_path / "summary.json", {"ok": True})
    assert jp.exists()
