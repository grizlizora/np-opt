"""Zero-trust SAT oracle tests: valid SAT, malformed clauses, bools, and UNSAT."""

from __future__ import annotations

from np_opt.generators.sat_gen import generate_planted_3sat
from np_opt.oracles.sat_oracle import audit_sat_result, verify_sat_assignment, verify_unsat_proof
from np_opt.types import SATInstance, SolveResult


def test_planted_sat_verified() -> None:
    inst, witness = generate_planted_3sat(30, ratio=4.26, seed=7)
    ok, msg = verify_sat_assignment(inst, witness)
    assert ok is True and msg == "SAT_VERIFIED"


def test_sat_oracle_rejects_falsified_bool_and_malformed_clause() -> None:
    inst = SATInstance(name="tiny", n_vars=2, clauses=((1, 2), (-1, 2), (1, -2)))
    assert verify_sat_assignment(inst, [-1, -2])[0] is False
    assert "invalid literal type" in verify_sat_assignment(inst, [True, -2])[1]

    malformed = SATInstance(name="bad_cl", n_vars=2, clauses=((1, 99),))
    ok_m, msg_m = verify_sat_assignment(malformed, [-1, 2])
    assert ok_m is False and "out of range" in msg_m


def test_sat_oracle_rejects_contradictory_and_incomplete() -> None:
    inst = SATInstance(name="tiny", n_vars=3, clauses=((1, 2, 3),))
    assert "contradictory" in verify_sat_assignment(inst, [1, -1, 2, 3])[1]
    assert "incomplete" in verify_sat_assignment(inst, [1, 2])[1]
    assert "out of range" in verify_sat_assignment(inst, [1, 2, 4])[1]


def test_unsat_certified_by_z3() -> None:
    inst = SATInstance(name="unsat2", n_vars=2, clauses=((1, 2), (1, -2), (-1, 2), (-1, -2)))
    ok, msg = verify_unsat_proof(inst)
    assert ok is True and msg == "UNSAT_CERTIFIED_Z3"
    bad = SATInstance(name="bool_cl", n_vars=2, clauses=((True, 2),))
    ok_b, msg_b = verify_unsat_proof(bad)
    assert ok_b is False and "malformed" in msg_b


def test_unsat_oracle_rejects_sat_instance_claimed_unsat() -> None:
    inst, _ = generate_planted_3sat(12, ratio=3.5, seed=9)
    res = SolveResult(instance_name=inst.name, problem_type="SAT", solver_name="liar", status="UNSAT")
    audited = audit_sat_result(inst, res)
    assert audited.valid is False
    assert audited.proof_status is not None and "Z3_DISAGREED" in audited.proof_status


def test_large_uncertified_unsat_rejected_without_drat() -> None:
    inst = SATInstance(name="big_fake", n_vars=200, clauses=((1,), (-1,)))
    ok, msg = verify_unsat_proof(inst, drat_proof_path=None, max_z3_vars=120)
    assert ok is False and "UNCERTIFIED" in msg
