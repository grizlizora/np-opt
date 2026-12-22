"""Local compiled HGS-CVRP SOTA runner with zero-trust CVRP oracle auditing."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from np_opt.io.vrplib_io import read_vrp_solution, write_vrp
from np_opt.oracles.cvrp_oracle import verify_cvrp_routes
from np_opt.types import CVRPInstance, SolveResult, compute_gap_pct


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[4]


def find_hgs_binary() -> Path:
    """Locate the locally compiled offline HGS-CVRP binary."""
    pkg_root = Path(__file__).resolve().parents[3]
    candidates = [
        *([Path(v)] if (v := os.environ.get("NP_OPT_HGS_BIN")) else []),
        pkg_root / "build" / "hgs-cvrp" / "hgs",
        *([Path(w)] if (w := shutil.which("hgs")) else []),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Compiled HGS-CVRP binary not found in {candidates}")


def solve_hgs(
    instance: CVRPInstance,
    time_limit_s: float = 0.5,
    seed: int = 1,
    nb_iter: int = 20000,
    solver_name: str = "hgs_cvrp_sota",
) -> SolveResult:
    """Run compiled HGS-CVRP on CVRPInstance and verify solution on raw coordinates."""
    binary = find_hgs_binary()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        vrp_path = (
            Path(instance.source_path)
            if instance.source_path and Path(instance.source_path).is_file()
            else write_vrp(instance, tmp_dir / f"{instance.name}.vrp")
        )
        sol_path = tmp_dir / f"{instance.name}.sol"
        cmd = [
            str(binary),
            str(vrp_path),
            str(sol_path),
            "-t",
            f"{time_limit_s:.4f}",
            "-it",
            str(nb_iter),
            "-seed",
            str(seed),
            "-round",
            "1" if instance.round_int else "0",
            "-log",
            "0",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(5.0, time_limit_s + 5.0),
            check=False,
        )
        elapsed = time.perf_counter() - t0

        if proc.returncode != 0 or not sol_path.exists():
            return SolveResult(
                instance_name=instance.name,
                problem_type="CVRP",
                solver_name=solver_name,
                status="ERROR",
                valid=False,
                wall_time_s=elapsed,
                bks=instance.bks,
                metadata={"returncode": proc.returncode, "stderr": proc.stderr[:200]},
            )
        routes, claimed_cost = read_vrp_solution(sol_path)

    valid, true_cost, msg = verify_cvrp_routes(
        instance, routes, claimed_objective=claimed_cost, tol=1e-1
    )
    return SolveResult(
        instance_name=instance.name,
        problem_type="CVRP",
        solver_name=solver_name,
        status="FEASIBLE" if valid else "ERROR",
        objective=true_cost if valid else claimed_cost,
        valid=valid,
        wall_time_s=elapsed,
        routes=routes,
        bks=instance.bks,
        gap_pct=compute_gap_pct(true_cost, instance.bks) if valid else None,
        proof_status=msg,
        metadata={"seed": seed, "n_routes": len(routes), "claimed_cost": claimed_cost},
    )
