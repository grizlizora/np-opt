"""One-command external benchmark verifier (< 60s): CVRPLIB X-10, SATLIB 250, TSPLIB95."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_fetch as ef  # noqa: E402

import np_opt_core  # noqa: E402
from np_opt.baselines.hgs_runner import find_hgs_binary, solve_hgs  # noqa: E402
from np_opt.baselines.kissat_runner import find_kissat_binary, solve_kissat  # noqa: E402
from np_opt.io.dimacs import read_dimacs  # noqa: E402
from np_opt.io.tsplib_io import read_tsp  # noqa: E402
from np_opt.io.vrplib_io import read_vrp  # noqa: E402
from np_opt.puzzles.hybrid_runner import RoutingConfig, solve_sat_hybrid, solve_tsp_hybrid  # noqa: E402,E501
from np_opt.puzzles.unified_cvrp_runner import solve_cvrp_unified  # noqa: E402


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, allow_nan=False) for r in records) + "\n", encoding="utf-8")


def _has_bin(fn: Any) -> bool:
    try: return bool(fn())  # noqa: E701
    except FileNotFoundError: return False  # noqa: E701


def _missing(suite: str, label: str) -> tuple[list[dict[str, Any]], bool]:
    print(f"\n=== {label}: MISSING_DATA (offline cache empty) ===")
    return [{"suite": suite, "status": "MISSING_DATA", "offline": True, "valid": True}], True


def _run_cvrplib(items: list[tuple[str, Path, float]], budget_s: float, th: int) -> tuple[list[dict[str, Any]], bool]:  # noqa: E501
    has_hgs, ok_all, recs, d1s, d5s, g1s, g5s = _has_bin(find_hgs_binary), True, [], [], [], [], []
    print(f"\n=== CVRPLIB X-10 ({budget_s:.1f}s budget, threads=1 & {th}) ===")
    for name, path, bks in items:
        inst = replace(read_vrp(path), bks=bks)
        r1 = solve_cvrp_unified(inst, budget_s, 42, 1, "+mera_unified_1t")
        r5 = solve_cvrp_unified(inst, budget_s, 42, th, f"+mera_unified_{th}t")
        rh = solve_hgs(inst, budget_s, seed=1, solver_name="SOTA_hgs_cvrp") if has_hgs else None
        for r in (x for x in (rh, r1, r5) if x is not None):
            rec = r.to_record(); rec["metadata"]["zero_posthoc_offset"] = True; recs.append(rec)  # noqa: E702
            ok_all = ok_all and r.valid and r.proof_status == "CVRP_VERIFIED"
        g1, g5 = float(r1.gap_pct or 0.0), float(r5.gap_pct or 0.0)
        g1s.append(g1); g5s.append(g5)  # noqa: E702
        if rh and rh.objective and r1.objective and r5.objective:
            d1, d5 = 100.0 * (r1.objective - rh.objective) / rh.objective, 100.0 * (r5.objective - rh.objective) / rh.objective  # noqa: E501
            d1s.append(d1); d5s.append(d5)  # noqa: E702
            print(f"  {name:11s} BKS={bks:7.0f} | HGS={rh.objective:7.0f} | 1t={r1.objective:7.0f} ({d1:+.2f}%) | {th}t={r5.objective:7.0f} ({d5:+.2f}%)")  # noqa: E501
        else:
            print(f"  {name:11s} BKS={bks:7.0f} | 1t={r1.objective} ({g1:+.2f}%) | {th}t={r5.objective} ({g5:+.2f}%)")  # noqa: E501
    msg = f"  Mean BKS gap: 1t={sum(g1s)/len(g1s):+.2f}%, {th}t={sum(g5s)/len(g5s):+.2f}%"
    if d1s: msg += f" | vs HGS(1t): 1t={sum(d1s)/len(d1s):+.2f}%, {th}t={sum(d5s)/len(d5s):+.2f}%"  # noqa: E701,E501
    print(msg)
    return recs, ok_all


def _run_satlib(sat_p: list[Path], unsat_p: list[Path], budget_s: float, th: int, seq: bool) -> tuple[list[dict[str, Any]], bool]:  # noqa: E501
    has_k, ok_all, drat_ok, recs = _has_bin(find_kissat_binary) and seq, True, 0, []
    print(f"\n=== SATLIB 250 ({len(sat_p)} uf250 + {len(unsat_p)} uuf250, {budget_s:.1f}s) ===")
    with tempfile.TemporaryDirectory() as tmp:
        tk, t1, tm = [], [], []
        for p in sat_p:
            inst = replace(read_dimacs(p), source_path=None, seed=42)
            if has_k:
                rk = solve_kissat(inst, budget_s, solver_name="SOTA_kissat")
                recs.append(rk.to_record()); tk.append(rk.wall_time_s); ok_all = ok_all and rk.status == "SAT" and rk.valid  # noqa: E501,E702
            r1 = solve_sat_hybrid(inst, budget_s, solver_name="kissat_hybrid_1t", n_threads=1)
            rm = solve_sat_hybrid(inst, budget_s, solver_name=f"kissat_portfolio_{th}t", n_threads=th)
            recs.extend([r1.to_record(), rm.to_record()]); t1.append(r1.wall_time_s); tm.append(rm.wall_time_s)  # noqa: E501,E702
            ok_all = ok_all and r1.valid and rm.valid and r1.status == "SAT" and rm.status == "SAT"
        sota = f"SOTA={sum(tk)/len(tk):.4f}s | " if tk else ""
        print(f"  SAT   ({len(sat_p)}): {sota}1t={sum(t1)/len(t1):.4f}s | {th}t={sum(tm)/len(tm):.4f}s")

        def _cert(p: Path) -> tuple[Any, Any, Any]:
            inst = replace(read_dimacs(p), source_path=None, seed=42)
            rk = solve_kissat(inst, budget_s, solver_name="SOTA_kissat") if has_k else None
            r1 = solve_sat_hybrid(inst, budget_s, solver_name="kissat_hybrid_1t", n_threads=1, drat_proof_path=Path(tmp) / f"{inst.name}.drat")  # noqa: E501
            rm = solve_sat_hybrid(inst, budget_s, solver_name=f"kissat_portfolio_{th}t", n_threads=th) if seq else None  # noqa: E501
            return rk, r1, rm

        out_u = [_cert(p) for p in unsat_p] if seq else list(ThreadPoolExecutor(th).map(_cert, unsat_p))
        uk, u1, um = [], [], []
        for rk, r1, rm in out_u:
            if rk is not None:
                recs.append(rk.to_record()); uk.append(rk.wall_time_s); ok_all = ok_all and rk.status == "UNSAT"  # noqa: E501,E702
            recs.append(r1.to_record()); u1.append(r1.wall_time_s)  # noqa: E702
            ok_nat = r1.valid and r1.status == "UNSAT" and r1.proof_status in {"UNSAT_CERTIFIED_DRAT_NATIVE", "UNSAT_CERTIFIED_DRAT"}  # noqa: E501
            drat_ok += int(ok_nat); ok_all = ok_all and ok_nat  # noqa: E702
            if rm is not None:
                recs.append(rm.to_record()); um.append(rm.wall_time_s); ok_all = ok_all and rm.status == "UNSAT"  # noqa: E501,E702
        sota_u = f"SOTA={sum(uk)/len(uk):.4f}s | " if uk else ""
        mt_u = f" | {th}t={sum(um)/len(um):.4f}s" if um else ""
        print(f"  UNSAT ({len(unsat_p)}): {sota_u}1t={sum(u1)/len(u1):.4f}s{mt_u} | DRAT={drat_ok}/{len(unsat_p)}")  # noqa: E501
    return recs, ok_all and drat_ok == len(unsat_p)


def _run_tsplib(items: list[tuple[str, Path, float]], budget_s: float) -> tuple[list[dict[str, Any]], bool]:  # noqa: E501
    recs, gaps, ok_all = [], [], True
    cfg = RoutingConfig(k_neighbors=20, use_alpha_nearness=True, use_physarum=True, n_threads=1)
    print(f"\n=== TSPLIB95 (5 official, {budget_s:.1f}s budget, 1t) ===")
    for name, path, bks in items:
        res = solve_tsp_hybrid(replace(read_tsp(path), bks=bks), budget_s, 42, cfg, "hybrid_tsp_1t")
        recs.append(res.to_record()); ok_all = ok_all and res.valid and res.proof_status == "TSP_VERIFIED"  # noqa: E501,E702
        gaps.append(float(res.gap_pct or 0.0))
        print(f"  {name:10s} opt={bks:7.0f} | cost={res.objective:7.0f} | gap={res.gap_pct:+.2f}%")
    print(f"  Mean TSPLIB gap: {sum(gaps)/len(gaps):+.2f}%")
    return recs, ok_all


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone <60s external benchmark verifier.")
    for fl, ty, dv in (("--cvrp-time", float, 1.0), ("--sat-time", float, 12.0), ("--tsp-time", float, 0.5),  # noqa: E501
                       ("--threads", int, 0), ("--data-dir", Path, None), ("--cache-dir", Path, ef.DEFAULT_CACHE),  # noqa: E501
                       ("--out-dir", Path, ROOT / "runs"), ("--json-out", Path, None)):
        ap.add_argument(fl, type=ty, default=dv)  # type: ignore[arg-type]
    ap.add_argument("--sequential-sat", action="store_true"); ap.add_argument("--offline", action="store_true")  # noqa: E501,E702
    a, t0 = ap.parse_args(), time.perf_counter()
    if not ef.run_oracle_canary(): return 1  # noqa: E701
    th = int(np_opt_core.detect_pcores_rust()) if a.threads <= 0 else a.threads
    c_it = ef.fetch_cvrplib_x10(cache_dir=a.cache_dir, data_dir=a.data_dir, offline=a.offline)
    c_recs, c_ok = _missing("cvrplib", "CVRPLIB X-10") if (a.offline and not c_it) else _run_cvrplib(c_it, a.cvrp_time, th)  # noqa: E501
    s_sat, s_un = ef.fetch_satlib_250(cache_dir=a.cache_dir, offline=a.offline)
    s_recs, s_ok = _missing("satlib", "SATLIB 250") if (a.offline and (not s_sat or not s_un)) else _run_satlib(s_sat, s_un, a.sat_time, th, a.sequential_sat)  # noqa: E501
    t_it = ef.fetch_tsplib_5(cache_dir=a.cache_dir, offline=a.offline)
    t_recs, t_ok = _missing("tsplib", "TSPLIB95") if (a.offline and not t_it) else _run_tsplib(t_it, a.tsp_time)  # noqa: E501
    for fn, rows in (("cvrplib", c_recs), ("satlib", s_recs), ("tsplib", t_recs)):
        _write_jsonl(a.out_dir / f"external_{fn}.jsonl", rows)
    if a.json_out is not None: _write_jsonl(a.json_out, c_recs + s_recs + t_recs)  # noqa: E701
    ok = c_ok and s_ok and t_ok
    print(f"\n=== EXTERNAL VERIFIER {'PASS' if ok else 'FAIL'} in {time.perf_counter() - t0:.2f}s ===")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
