"""Standard industry CLI for np-opt: SAT Competition, CVRPLIB/VRPLIB, and TSPLIB."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import replace

import np_opt_core
from np_opt import __version__
from np_opt.bench.compare_sota import ABLATION_ROUTING
from np_opt.io.dimacs import read_dimacs
from np_opt.io.tsplib_io import read_tsp
from np_opt.io.vrplib_io import read_vrp
from np_opt.puzzles.hgs_bridge_runner import solve_cvrp_hgs_bridge
from np_opt.puzzles.hybrid_runner import solve_cvrp_hybrid, solve_sat_hybrid, solve_tsp_hybrid
from np_opt.puzzles.unified_cvrp_runner import solve_cvrp_unified
from np_opt.types import SolveResult


def _resolve_threads(threads: int) -> int:
    return int(np_opt_core.detect_pcores_rust()) if threads <= 0 else int(threads)


def _fmt_cost(val: float | None, round_int: bool) -> str:
    if val is None:
        return "NA"
    return str(int(round(val))) if round_int else f"{val:.4f}"


def _emit_sat(res: SolveResult, as_json: bool) -> int:
    code = 10 if (res.status == "SAT" and res.valid) else (
        20 if (res.status == "UNSAT" and res.valid) else 0
    )
    if as_json:
        print(json.dumps(res.to_record(), sort_keys=True))
    elif code == 10:
        print("s SATISFIABLE")
        lits = " ".join(str(v) for v in (res.assignment or []))
        print(f"v {lits} 0" if lits else "v 0")
    elif code == 20:
        print("s UNSATISFIABLE")
    else:
        print("s UNKNOWN")
    return code


def _emit_cvrp(res: SolveResult, round_int: bool, as_json: bool) -> int:
    if as_json:
        print(json.dumps(res.to_record(), sort_keys=True))
    elif res.valid and res.routes is not None:
        for idx, route in enumerate(res.routes, start=1):
            print(f"Route #{idx}: {' '.join(str(c) for c in route)}")
        print(f"Cost {_fmt_cost(res.objective, round_int)}")
        print(f"Time {res.wall_time_s:.3f}")
    else:
        print(f"ERROR {res.proof_status or res.status}", file=sys.stderr)
    return 0 if res.valid else 1


def _emit_tsp(res: SolveResult, round_int: bool, as_json: bool) -> int:
    if as_json:
        print(json.dumps(res.to_record(), sort_keys=True))
    elif res.valid and res.tour is not None:
        print(f"NAME : {res.instance_name}")
        print(f"COMMENT : Cost {_fmt_cost(res.objective, round_int)} Time {res.wall_time_s:.3f}")
        print(f"TYPE : TOUR\nDIMENSION : {len(res.tour)}\nTOUR_SECTION")
        for node in res.tour:
            print(node + 1)
        print("-1\nEOF")
    else:
        print(f"ERROR {res.proof_status or res.status}", file=sys.stderr)
    return 0 if res.valid else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="np-opt", description="Verified hybrid SAT/CVRP/TSP solver.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, default_t, arg_name in (
        ("sat", 5.0, "cnf_path"), ("cvrp", 2.0, "vrp_path"), ("tsp", 1.0, "tsp_path"),
    ):
        sp = sub.add_parser(name, help=f"Solve a {name.upper()} instance.")
        sp.add_argument(arg_name, help=f"Path to input {name.upper()} file.")
        sp.add_argument("--time", type=float, default=default_t, help="Time budget in seconds.")
        sp.add_argument("--threads", type=int, default=0, help="Worker threads (0 = auto P-cores).")
        sp.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
        if name == "sat":
            sp.add_argument("--proof", default=None, help="Output DRAT UNSAT proof path.")
        elif name == "cvrp":
            sp.add_argument("--engine", choices=("unified", "rust", "hgs"), default="unified")
        sp.add_argument("--json", action="store_true", help="Emit JSON telemetry record.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.time) or args.time <= 0.0:
        parser.error("--time must be a finite positive number")
    threads = _resolve_threads(args.threads)
    if args.cmd == "sat":
        inst = replace(read_dimacs(args.cnf_path), seed=args.seed)
        res = solve_sat_hybrid(
            inst, time_limit_s=args.time, n_threads=threads, drat_proof_path=args.proof,
        )
        return _emit_sat(res, args.json)
    if args.cmd == "cvrp":
        inst_c = read_vrp(args.vrp_path)
        if args.engine == "unified":
            res_c = solve_cvrp_unified(
                inst_c, time_limit_s=args.time, seed=args.seed,
                n_threads=threads, solver_name="+mera_unified",
            )
        elif args.engine == "hgs":
            res_c = solve_cvrp_hgs_bridge(
                inst_c, time_limit_s=args.time, seed=args.seed,
                n_threads=threads, solver_name=f"+mera_hgs_bridge_{threads}t",
            )
        else:
            cfg = replace(ABLATION_ROUTING["+mera_rust_5t"], n_threads=threads)
            res_c = solve_cvrp_hybrid(inst_c, args.time, args.seed, cfg, f"+mera_rust_{threads}t")
        return _emit_cvrp(res_c, inst_c.round_int, args.json)
    inst_t = read_tsp(args.tsp_path)
    cfg_t = replace(ABLATION_ROUTING["+full_hybrid_5t"], n_threads=threads)
    res_t = solve_tsp_hybrid(inst_t, args.time, args.seed, cfg_t, f"hybrid_tsp_{threads}t")
    return _emit_tsp(res_t, inst_t.round_int, args.json)
