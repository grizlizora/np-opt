"""Local compiled Kissat (stock SOTA & patched kissat-hybrid) runners."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from np_opt.io.dimacs import write_dimacs
from np_opt.oracles.sat_oracle import audit_sat_result
from np_opt.types import SATInstance, SolveResult, SolveStatus


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[4]


def find_kissat_binary() -> Path:
    """Locate a compiled kissat binary (env override, vendored build, or PATH)."""
    pkg_root = Path(__file__).resolve().parents[3]
    candidates = [
        *([Path(v)] if (v := os.environ.get("NP_OPT_KISSAT_BIN")) else []),
        pkg_root / "vendor" / "kissat-hybrid" / "build" / "kissat",
        *([Path(w)] if (w := shutil.which("kissat")) else []),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Compiled kissat binary not found in {candidates}")


def _parse_kissat_output(stdout: str, returncode: int) -> tuple[SolveStatus, list[int] | None]:
    status: SolveStatus = "UNKNOWN"
    assignment: list[int] = []
    for line in stdout.splitlines():
        if line.startswith("s "):
            if "UNSATISFIABLE" in line:
                status = "UNSAT"
            elif "SATISFIABLE" in line:
                status = "SAT"
        elif line.startswith("v "):
            for tok in line[2:].split():
                lit = int(tok)
                if lit != 0:
                    assignment.append(lit)
    if status == "UNKNOWN":
        if returncode == 10:
            status = "SAT"
        elif returncode == 20:
            status = "UNSAT"
    return status, (assignment if status == "SAT" else None)


def solve_kissat(
    instance: SATInstance,
    time_limit_s: float = 5.0,
    extra_args: list[str] | None = None,
    solver_name: str = "kissat_sota",
    binary_path: Path | None = None,
) -> SolveResult:
    """Execute compiled kissat (or kissat-hybrid) and audit via zero-trust SAT oracle."""
    binary = binary_path or find_kissat_binary()
    with tempfile.TemporaryDirectory() as tmp:
        cnf_path = (
            Path(instance.source_path)
            if instance.source_path and Path(instance.source_path).is_file()
            else write_dimacs(instance, Path(tmp) / f"{instance.name}.cnf")
        )
        cmd = [str(binary), f"--time={max(1, int(round(time_limit_s)))}"]
        if extra_args:
            cmd.extend(extra_args)
        cmd.append(str(cnf_path))

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=time_limit_s + 2.0, check=False
            )
            elapsed = time.perf_counter() - t0
        except subprocess.TimeoutExpired:
            return SolveResult(
                instance_name=instance.name, problem_type="SAT", solver_name=solver_name,
                status="TIMEOUT", valid=False, wall_time_s=time.perf_counter() - t0,
                proof_status="TIMEOUT",
            )

    status, assignment = _parse_kissat_output(proc.stdout, proc.returncode)
    res = SolveResult(
        instance_name=instance.name, problem_type="SAT", solver_name=solver_name,
        status=status, wall_time_s=elapsed, assignment=assignment,
        metadata={"returncode": proc.returncode, "extra_args": extra_args or []},
    )
    return audit_sat_result(instance, res)
