"""Zero-mock SOTA baseline execution tests on bundled Kissat & HGS-CVRP instances (K15)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from np_opt.baselines.hgs_runner import find_hgs_binary, solve_hgs
from np_opt.baselines.kissat_runner import find_kissat_binary, solve_kissat
from np_opt.generators.sat_gen import generate_planted_3sat
from np_opt.io.dimacs import read_dimacs
from np_opt.io.vrplib_io import read_vrp


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ext_cvrp_dir() -> Path:
    default_dir = Path(__file__).resolve().parents[1] / ".cache" / "external_bench" / "cvrplib"
    return Path(os.environ.get("NP_OPT_CVRP_DIR", str(default_dir)))


def test_kissat_binary_solves_bundled_ph6_and_planted_sat() -> None:
    try:
        assert find_kissat_binary().is_file()
    except FileNotFoundError:
        pytest.skip("external SOTA baseline not present")
    ph6_p = Path(__file__).resolve().parents[1] / "vendor" / "kissat-hybrid" / "test" / "cnf" / "ph6.cnf"
    ph6 = read_dimacs(ph6_p, name="ph6")
    res_u = solve_kissat(ph6, time_limit_s=2.0)
    assert res_u.status == "UNSAT"
    assert res_u.valid is True
    assert res_u.proof_status == "UNSAT_CERTIFIED_Z3"

    sat_inst, _ = generate_planted_3sat(50, ratio=4.26, seed=99)
    res_s = solve_kissat(sat_inst, time_limit_s=2.0)
    assert res_s.status == "SAT"
    assert res_s.valid is True
    assert res_s.proof_status == "SAT_VERIFIED"


def test_hgs_binary_solves_bundled_cmt1_and_x_n101() -> None:
    cvrp_dir = _ext_cvrp_dir()
    try:
        assert find_hgs_binary().is_file()
    except FileNotFoundError:
        pytest.skip("external SOTA baseline not present")
    if not (cvrp_dir / "CMT1.vrp").is_file() or not (cvrp_dir / "X-n101-k25.vrp").is_file():
        pytest.skip("external SOTA baseline not present")

    cmt1 = read_vrp(cvrp_dir / "CMT1.vrp", round_int=False)
    res_cmt1 = solve_hgs(cmt1, time_limit_s=0.35, seed=1)
    assert res_cmt1.valid is True
    assert res_cmt1.objective is not None and res_cmt1.objective < 560.0
    assert res_cmt1.gap_pct is not None and res_cmt1.gap_pct < 5.0

    x101 = read_vrp(cvrp_dir / "X-n101-k25.vrp", round_int=True)
    res_x101 = solve_hgs(x101, time_limit_s=0.45, seed=1)
    assert res_x101.valid is True
    assert res_x101.objective is not None and res_x101.objective < 29000.0
