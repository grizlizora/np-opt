"""Formal & regression tests: Z3 SMT-LIB2 proofs/mutants, purity, offline gate."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import z3

from np_opt.generators.routing_gen import generate_cvrp
from np_opt.oracles.cvrp_oracle import ceil_quantize_drift, compute_cvrp_cost, verify_cvrp_routes
from np_opt.telemetry import AtomicJsonlLogger, write_atomic_json

ROOT = Path(__file__).resolve().parents[1]
SMT_PATH = ROOT / "formal" / "np_opt_invariants.smt2"


def _split_smt_theorems(src: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    title = ""
    cur: list[str] = []
    for line in src.splitlines():
        if line.startswith("; === Theorem "):
            if cur:
                blocks.append((title, "\n".join(cur)))
            title, cur = line.strip("; ="), [line]
        elif cur:
            cur.append(line)
    if cur:
        blocks.append((title, "\n".join(cur)))
    return blocks


def _clean_smt(block: str) -> str:
    return "\n".join(
        ln for ln in block.splitlines()
        if ln.strip() not in {"(reset)", "(push 1)", "(pop 1)", "(check-sat)"}
        and not ln.strip().startswith("(set-logic ")
    )


def test_smt2_universal_invariants_all_unsat() -> None:
    """Every negated universal theorem in formal/np_opt_invariants.smt2 MUST be unsat."""
    assert SMT_PATH.is_file()
    theorems = _split_smt_theorems(SMT_PATH.read_text(encoding="utf-8"))
    assert len(theorems) == 4
    for title, smt_block in theorems:
        solver = z3.Solver()
        solver.from_string(_clean_smt(smt_block))
        assert solver.check() == z3.unsat, f"SMT-LIB2 theorem failed: {title}"
    z3_bin = shutil.which("z3")
    if z3_bin is not None:
        proc = subprocess.run(
            [z3_bin, "-smt2", str(SMT_PATH)], capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()] == ["unsat"] * 4


def test_smt2_negative_mutants_all_sat() -> None:
    """Breaking one precondition/sign in each SMT-LIB2 theorem MUST yield a sat counterexample."""
    theorems = _split_smt_theorems(SMT_PATH.read_text(encoding="utf-8"))
    assert len(theorems) == 4
    mutations = [
        ("(assert (not (= a #x80000000)))", ""),
        ("(- (+ d_v_u d_u_nv) d_v_nv)", "(+ (+ d_v_u d_u_nv) d_v_nv)"),
        ("(assert (>= c0 (/ 1.0 10000.0)))", "(assert (>= c0 (- 1.0)))"),
        ("(assert (<= (* val 1000000.0) (to_real q_int)))",
         "(assert (<= (to_real q_int) (* val 1000000.0)))"),
    ]
    for (title, smt_block), (old, new) in zip(theorems, mutations, strict=True):
        original = _clean_smt(smt_block)
        mutated = original.replace(old, new)
        assert mutated != original, f"Stale mutation pattern for {title}"
        solver = z3.Solver()
        solver.from_string(mutated)
        assert solver.check() == z3.sat, f"Negative mutant stayed unsat (vacuous proof?): {title}"


def test_pyproject_runtime_dependencies_pure() -> None:
    """Verify v0.1.0 version hygiene and minimal runtime dependency footprint."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["version"] == "0.1.0"
    deps = {
        re.split(r"[<>=!~;\s\[]", dep, maxsplit=1)[0].strip().lower()
        for dep in project["dependencies"]
    }
    assert deps == {"numpy", "z3-solver"}


def test_verify_external_offline_missing_data(tmp_path: Path) -> None:
    """Fail-closed --offline mode passes canary and records MISSING_DATA without network/fakes."""
    summary = tmp_path / "summary.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "verify_external.py"),
            "--offline",
            "--cache-dir", str(tmp_path / "empty_cache"),
            "--out-dir", str(tmp_path / "out"),
            "--json-out", str(summary),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "ORACLE CANARY PASS" in proc.stdout
    assert "MISSING_DATA" in proc.stdout
    assert summary.is_file()
    rows = [json.loads(ln) for ln in summary.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 3
    assert {r["suite"] for r in rows} == {"cvrplib", "satlib", "tsplib"}
    assert all(r["status"] == "MISSING_DATA" and r["offline"] is True and r["valid"] is True
               for r in rows)


def test_ceil_quantized_drift_and_strict_json_telemetry(tmp_path: Path) -> None:
    assert ceil_quantize_drift(0.0) == 0
    assert ceil_quantize_drift(1e-13) == 0
    assert ceil_quantize_drift(1e-9) >= 1
    assert ceil_quantize_drift(0.05) == 50_000

    inst = generate_cvrp(6, seed=20, capacity=200, round_int=True, name="exact_int")
    routes = [[1, 2, 3], [4, 5, 6]]
    tc = compute_cvrp_cost(inst, routes)
    assert verify_cvrp_routes(inst, routes, claimed_objective=tc, tol=1e-1)[0] is True
    assert verify_cvrp_routes(inst, routes, claimed_objective=tc + 0.01, tol=1e-1)[0] is False

    with pytest.raises(ValueError):
        write_atomic_json(tmp_path / "bad.json", {"x": float("nan")})
    logger = AtomicJsonlLogger(tmp_path / "bad.jsonl")
    with pytest.raises(ValueError):
        logger.log({"x": float("inf")})
    with pytest.raises(ValueError):
        logger.write_all_atomic([{"x": float("-inf")}])
