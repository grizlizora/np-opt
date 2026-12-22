"""Audit regression tests: I/O guards, .cnf.gz, DRAT i32::MIN, CLI defaults."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

import np_opt_core
from np_opt import __version__, cli
from np_opt.baselines.kissat_runner import find_kissat_binary
from np_opt.io.dimacs import read_dimacs, to_dimacs_str
from np_opt.io.tsplib_io import read_tsp
from np_opt.io.vrplib_io import read_vrp
from np_opt.puzzles.sat_phase_oracle import pack_cnf
from np_opt.types import SATInstance


def test_tsplib_and_vrplib_reject_unsupported_edge_weight_and_depot(tmp_path: Path) -> None:
    for ewt in ("GEO", "EXPLICIT", "ATT", "CEIL_2D"):
        tsp_p = tmp_path / f"bad_{ewt}.tsp"
        tsp_p.write_text(
            f"NAME : bad\nTYPE : TSP\nDIMENSION : 3\nEDGE_WEIGHT_TYPE : {ewt}\n"
            "NODE_COORD_SECTION\n1 0 0\n2 1 0\n3 0 1\nEOF\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unsupported EDGE_WEIGHT_TYPE"):
            read_tsp(tsp_p)

        vrp_p = tmp_path / f"bad_{ewt}.vrp"
        vrp_p.write_text(
            f"NAME : bad\nTYPE : CVRP\nDIMENSION : 3\nEDGE_WEIGHT_TYPE : {ewt}\nCAPACITY : 10\n"
            "NODE_COORD_SECTION\n1 0 0\n2 1 0\n3 0 1\n"
            "DEMAND_SECTION\n1 0\n2 3\n3 4\nDEPOT_SECTION\n1\n-1\nEOF\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unsupported EDGE_WEIGHT_TYPE"):
            read_vrp(vrp_p)

    bad_depot = tmp_path / "depot2.vrp"
    bad_depot.write_text(
        "NAME : d2\nTYPE : CVRP\nDIMENSION : 3\nEDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 10\n"
        "NODE_COORD_SECTION\n1 0 0\n2 1 0\n3 0 1\n"
        "DEMAND_SECTION\n1 0\n2 3\n3 4\nDEPOT_SECTION\n2\n-1\nEOF\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported DEPOT_SECTION"):
        read_vrp(bad_depot)


def test_dimacs_reads_gzipped_cnf(tmp_path: Path) -> None:
    inst = SATInstance("gz_test", 3, ((1, -2), (2, 3), (-1, -3)))
    gz_p = tmp_path / "sample.cnf.gz"
    with gzip.open(gz_p, "wt", encoding="utf-8") as fh:
        fh.write(to_dimacs_str(inst))
    loaded = read_dimacs(gz_p)
    assert loaded.n_vars == inst.n_vars
    assert loaded.clauses == inst.clauses


def test_drat_verifier_rejects_i32_min_without_panic(tmp_path: Path) -> None:
    inst = SATInstance("tiny", 2, ((1,), (-1,)))
    cp, cl = pack_cnf(inst)
    bad = tmp_path / "min_i32.drat"
    bad.write_text("-2147483648 0\n0\n", encoding="utf-8")
    ok, msg = np_opt_core.verify_drat_rust(inst.n_vars, cp, cl, str(bad))
    assert ok is False and msg == "DRAT_LITERAL_OVERFLOW"


def test_cli_defaults_version_and_time_guard(capsys: pytest.CaptureFixture[str]) -> None:
    args = cli.build_parser().parse_args(["cvrp", "dummy.vrp"])
    assert args.engine == "unified"
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
    for bad_t in ("0", "-1.5", "nan"):
        with pytest.raises(SystemExit) as bad_exc:
            cli.main(["cvrp", "dummy.vrp", "--time", bad_t])
        assert bad_exc.value.code == 2


def test_find_kissat_binary_works_standalone() -> None:
    assert find_kissat_binary().is_file()
