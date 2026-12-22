"""Tests: native DRAT UNSAT proof emission, zero-dep verification, and cleanup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import np_opt_core
from np_opt import cli
from np_opt.generators.sat_gen import generate_planted_3sat, generate_random_ksat
from np_opt.io.dimacs import write_dimacs
from np_opt.oracles.sat_oracle import verify_unsat_proof
from np_opt.puzzles.hybrid_runner import solve_sat_hybrid
from np_opt.puzzles.sat_phase_oracle import pack_cnf
from np_opt.types import SATInstance


def _php_5_4() -> SATInstance:
    clauses: list[tuple[int, ...]] = [
        tuple(i * 4 + j + 1 for j in range(4)) for i in range(5)
    ]
    for j in range(4):
        for i1 in range(5):
            for i2 in range(i1 + 1, 5):
                clauses.append((-(i1 * 4 + j + 1), -(i2 * 4 + j + 1)))
    return SATInstance("php_5_4", 20, tuple(clauses), seed=17)


def _assert_unsat_certified(inst: SATInstance, proof_p: Path, n_threads: int) -> None:
    res = solve_sat_hybrid(inst, time_limit_s=5.0, n_threads=n_threads, drat_proof_path=proof_p)
    assert res.status == "UNSAT"
    assert res.valid is True
    assert res.proof_status in {"UNSAT_CERTIFIED_DRAT", "UNSAT_CERTIFIED_DRAT_NATIVE"}
    assert proof_p.exists() and proof_p.stat().st_size > 0
    assert not list(proof_p.parent.glob(f"{proof_p.name}.w*.tmp"))
    cp, cl = pack_cnf(inst)
    ok, msg = np_opt_core.verify_drat_rust(inst.n_vars, cp, cl, str(proof_p))
    assert ok is True and msg == "UNSAT_CERTIFIED_DRAT_NATIVE"


def test_drat_php_and_large_unsat_single_and_parallel(tmp_path: Path) -> None:
    php = _php_5_4()
    _assert_unsat_certified(php, tmp_path / "php_1t.drat", n_threads=1)
    _assert_unsat_certified(php, tmp_path / "php_4t.drat", n_threads=4)
    large = generate_random_ksat(150, ratio=5.2, seed=1701, name="unsat_150")
    _assert_unsat_certified(large, tmp_path / "large_1t.drat", n_threads=1)
    _assert_unsat_certified(large, tmp_path / "large_4t.drat", n_threads=4)


def test_drat_forged_and_corrupted_proofs_rejected(tmp_path: Path) -> None:
    large = generate_random_ksat(130, ratio=5.2, seed=1703, name="unsat_130")
    cp, cl = pack_cnf(large)
    for idx, payload in enumerate(("0\n", "1 2 0\n", "1 2", "d 99 0\n0\n")):
        bad = tmp_path / f"bad_{idx}.drat"
        bad.write_text(payload, encoding="utf-8")
        ok_rust, _ = np_opt_core.verify_drat_rust(large.n_vars, cp, cl, str(bad))
        ok_ora, status = verify_unsat_proof(large, drat_proof_path=bad)
        assert ok_rust is False
        assert ok_ora is False and status != "UNSAT_CERTIFIED_DRAT_NATIVE"
    missing = tmp_path / "does_not_exist.drat"
    assert np_opt_core.verify_drat_rust(large.n_vars, cp, cl, str(missing))[0] is False
    assert verify_unsat_proof(large, drat_proof_path=missing)[0] is False


def test_drat_sat_cleanup_and_ffi_validation(tmp_path: Path) -> None:
    sat_inst, _ = generate_planted_3sat(60, ratio=4.26, seed=1702, name="sat_60")
    proof_p = tmp_path / "sat_should_not_exist.drat"
    res = solve_sat_hybrid(sat_inst, time_limit_s=3.0, n_threads=2, drat_proof_path=proof_p)
    assert res.status == "SAT" and res.valid is True and res.proof_status == "SAT_VERIFIED"
    assert not proof_p.exists()
    assert not list(tmp_path.glob("*.tmp"))
    cp, cl = pack_cnf(sat_inst)
    with pytest.raises(ValueError):
        np_opt_core.verify_drat_rust(0, cp, cl, str(proof_p))
    with pytest.raises(ValueError):
        np_opt_core.verify_drat_rust(sat_inst.n_vars, cp, cl, "")


def test_drat_cli_proof_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    php = _php_5_4()
    cnf_p = write_dimacs(php, tmp_path / "php.cnf")
    proof_p = tmp_path / "cli_php.drat"
    rc = cli.main(["sat", str(cnf_p), "--proof", str(proof_p), "--threads", "2", "--json"])
    assert rc == 20
    rec = json.loads(capsys.readouterr().out)
    assert rec["status"] == "UNSAT" and rec["valid"] is True
    assert proof_p.exists() and not list(tmp_path.glob("*.tmp"))
