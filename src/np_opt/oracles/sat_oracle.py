"""Zero-trust SAT assignment checker and UNSAT proof/Z3 certifier (GS-1)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import np_opt_core
from np_opt.io.dimacs import write_dimacs
from np_opt.types import SATInstance, SolveResult


def verify_sat_assignment(
    instance: SATInstance, assignment: list[int] | tuple[int, ...]
) -> tuple[bool, str]:
    """Verify a SAT assignment directly against all raw DIMACS clauses."""
    vals: dict[int, bool] = {}
    for raw_lit in assignment:
        if isinstance(raw_lit, bool) or not isinstance(raw_lit, int):
            return False, f"invalid literal type in assignment: {raw_lit!r}"
        if raw_lit == 0:
            continue
        var = abs(raw_lit)
        if var < 1 or var > instance.n_vars:
            return False, f"literal out of range: {raw_lit} (n_vars={instance.n_vars})"
        sign = raw_lit > 0
        if var in vals and vals[var] != sign:
            return False, f"contradictory assignment for variable {var}"
        vals[var] = sign

    if len(vals) < instance.n_vars:
        missing = next(v for v in range(1, instance.n_vars + 1) if v not in vals)
        return False, f"incomplete assignment: missing variable {missing}"

    for idx, clause in enumerate(instance.clauses):
        satisfied = False
        for lit in clause:
            if isinstance(lit, bool) or not isinstance(lit, int) or lit == 0:
                return False, f"malformed literal {lit!r} in clause {idx}"
            var = abs(lit)
            if var > instance.n_vars:
                return False, f"clause {idx} literal out of range: {lit}"
            if (lit > 0 and vals[var]) or (lit < 0 and not vals[var]):
                satisfied = True
                break
        if not satisfied:
            return False, f"clause {idx} falsified: {clause}"
    return True, "SAT_VERIFIED"


def _certify_unsat_z3(instance: SATInstance, timeout_ms: int = 5000) -> tuple[bool, str]:
    import z3

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    bvars = {v: z3.Bool(f"x{v}") for v in range(1, instance.n_vars + 1)}
    for clause in instance.clauses:
        lits = []
        for lit in clause:
            if isinstance(lit, bool) or not isinstance(lit, int) or lit == 0:
                return False, f"malformed clause literal: {lit!r}"
            var = abs(lit)
            if var < 1 or var > instance.n_vars:
                return False, f"malformed clause literal: {lit}"
            lits.append(bvars[var] if lit > 0 else z3.Not(bvars[var]))
        solver.add(z3.Or(*lits))
    check = solver.check()
    if check == z3.unsat:
        return True, "UNSAT_CERTIFIED_Z3"
    return False, f"Z3_DISAGREED:{check}"


def verify_unsat_proof(
    instance: SATInstance,
    drat_proof_path: str | Path | None = None,
    max_z3_vars: int = 120,
) -> tuple[bool, str]:
    """Certify UNSAT via drat-trim, native Rust DRAT verifier, or Z3 (n <= 120)."""
    proof_p = Path(drat_proof_path) if drat_proof_path else None
    if proof_p is not None and proof_p.is_file():
        drat_bin = shutil.which("drat-trim")
        if drat_bin:
            with tempfile.TemporaryDirectory() as tmp:
                cnf_path = write_dimacs(instance, Path(tmp) / "formula.cnf")
                proc = subprocess.run(
                    [drat_bin, str(cnf_path), str(proof_p)],
                    capture_output=True, text=True, timeout=30.0, check=False,
                )
                if proc.returncode == 0 and "VERIFIED" in proc.stdout:
                    return True, "UNSAT_CERTIFIED_DRAT"
                return False, f"DRAT_REJECTED:rc={proc.returncode}"
        from np_opt.puzzles.sat_phase_oracle import pack_cnf

        c_ptr, c_lits = pack_cnf(instance)
        return tuple(np_opt_core.verify_drat_rust(instance.n_vars, c_ptr, c_lits, str(proof_p)))

    if instance.n_vars <= max_z3_vars:
        return _certify_unsat_z3(instance)
    return False, "UNSAT_UNCERTIFIED_NO_PROOF"


def audit_sat_result(
    instance: SATInstance,
    result: SolveResult,
    drat_proof_path: str | Path | None = None,
) -> SolveResult:
    """Mutate and return SolveResult with zero-trust SAT/UNSAT audit verdict."""
    if result.status == "SAT":
        if result.assignment is None:
            result.valid, result.proof_status = False, "MISSING_ASSIGNMENT"
        else:
            result.valid, result.proof_status = verify_sat_assignment(instance, result.assignment)
    elif result.status == "UNSAT":
        result.valid, result.proof_status = verify_unsat_proof(
            instance, drat_proof_path=drat_proof_path
        )
    else:
        result.valid, result.proof_status = False, f"UNVERIFIED_{result.status}"
    return result
