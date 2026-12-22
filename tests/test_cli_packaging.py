"""Regression tests: standard CLI (`np-opt` & `python -m np_opt`) and packaging."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from np_opt import cli
from np_opt.generators.routing_gen import generate_cvrp
from np_opt.io.vrplib_io import write_vrp


def _run_module_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "np_opt", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_sat_cli_sat_and_unsat_exit_codes(tmp_path: Path) -> None:
    """SAT CLI emits SAT Competition 10/20 exit codes, s/v lines, and valid --json."""
    sat_cnf = tmp_path / "sat_ok.cnf"
    sat_cnf.write_text("p cnf 3 3\n1 2 0\n-1 3 0\n2 -3 0\n", encoding="utf-8")

    p_sat = _run_module_cli("sat", str(sat_cnf), "--time", "1.0", "--threads", "1")
    assert p_sat.returncode == 10, p_sat.stderr
    lines = [ln.strip() for ln in p_sat.stdout.splitlines() if ln.strip()]
    assert lines[0] == "s SATISFIABLE"
    assert lines[1].startswith("v ") and lines[1].endswith(" 0")

    p_sat_json = _run_module_cli("sat", str(sat_cnf), "--time", "1.0", "--threads", "1", "--json")
    assert p_sat_json.returncode == 10
    rec = json.loads(p_sat_json.stdout)
    assert rec["status"] == "SAT" and rec["valid"] is True

    unsat_cnf = tmp_path / "unsat.cnf"
    unsat_cnf.write_text("p cnf 2 4\n1 2 0\n1 -2 0\n-1 2 0\n-1 -2 0\n", encoding="utf-8")
    p_unsat = _run_module_cli("sat", str(unsat_cnf), "--time", "1.0", "--threads", "1")
    assert p_unsat.returncode == 20, p_unsat.stderr
    assert "s UNSATISFIABLE" in p_unsat.stdout


def test_cvrp_cli_json_and_vrplib_format(tmp_path: Path) -> None:
    """CVRP CLI emits valid JSON telemetry and standard Route #k + Cost output."""
    inst = generate_cvrp(24, seed=1201, capacity=40, name="cli_cvrp_24")
    vrp_path = write_vrp(inst, tmp_path / "cli_cvrp_24.vrp")

    p_json = _run_module_cli("cvrp", str(vrp_path), "--time", "0.2", "--threads", "1", "--json")
    assert p_json.returncode == 0, p_json.stderr
    rec = json.loads(p_json.stdout)
    assert rec["valid"] is True and rec["objective"] is not None and rec["objective"] > 0

    p_txt = _run_module_cli(
        "cvrp", str(vrp_path), "--time", "0.2", "--threads", "1", "--engine", "hgs"
    )
    assert p_txt.returncode == 0, p_txt.stderr
    assert "Route #1:" in p_txt.stdout
    assert "Cost " in p_txt.stdout
    assert "Time " in p_txt.stdout


def test_tsp_cli_inprocess_and_help(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """cli.main(['tsp', ...]) outputs TSPLIB TOUR_SECTION / JSON and `np-opt --help` works."""
    tsp_path = tmp_path / "mini.tsp"
    tsp_path.write_text(
        "NAME : mini6\nTYPE : TSP\nDIMENSION : 6\nEDGE_WEIGHT_TYPE : EUC_2D\n"
        "NODE_COORD_SECTION\n"
        "1 0 0\n2 10 0\n3 20 0\n4 20 10\n5 10 10\n6 0 10\nEOF\n",
        encoding="utf-8",
    )
    rc = cli.main(["tsp", str(tsp_path), "--time", "0.1", "--threads", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "TOUR_SECTION" in out and "\n-1\nEOF" in out

    rc_json = cli.main(["tsp", str(tsp_path), "--time", "0.1", "--threads", "1", "--json"])
    rec = json.loads(capsys.readouterr().out)
    assert rc_json == 0 and rec["valid"] is True and rec["objective"] == pytest.approx(60.0)

    np_opt_bin = Path(sys.executable).with_name("np-opt")
    assert np_opt_bin.exists(), f"Missing installed console script: {np_opt_bin}"
    p_help = subprocess.run([str(np_opt_bin), "--help"], capture_output=True, text=True, check=False)
    assert p_help.returncode == 0
    assert "sat" in p_help.stdout and "cvrp" in p_help.stdout and "tsp" in p_help.stdout
