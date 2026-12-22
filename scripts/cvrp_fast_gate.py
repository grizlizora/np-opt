"""Fast CVRP Regression Gate (< 10s, 2 hardest CVRP cases, exit code 1 on any regression)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_fetch as ef  # noqa: E402

from np_opt.generators.routing_gen import generate_cvrp  # noqa: E402
from np_opt.io.vrplib_io import read_vrp  # noqa: E402
from np_opt.oracles.cvrp_oracle import verify_cvrp_routes  # noqa: E402
from np_opt.puzzles.unified_cvrp_runner import solve_cvrp_unified  # noqa: E402


def main() -> int:
    x1001 = dict((n, p) for n, p, _ in ef.fetch_cvrplib_x10())["X-n1001-k43"]
    cases = [
        (read_vrp(x1001, round_int=True), 1.0, 77004.0, 75072.0),
        (
            generate_cvrp(5000, seed=5001, capacity=300, name="cvrp_syn_n5000_3s"),
            3.0, 236967.0, 231594.0,
        ),
    ]
    t0 = time.perf_counter()
    deltas: list[float] = []
    costs: list[float] = []
    for inst, budget_s, sota_c, ref_c in cases:
        res = solve_cvrp_unified(inst, time_limit_s=budget_s, seed=42, n_threads=5)
        ok, tc, msg = verify_cvrp_routes(inst, res.routes or [], tol=1e-2)
        delta_sota = 100.0 * (tc - sota_c) / sota_c
        print(
            f"{inst.name:18s}: cost={tc:.1f} (SOTA={sota_c:.0f} {delta_sota:+.2f}%, "
            f"ref={ref_c:.0f}) t={res.wall_time_s:.3f}s/{budget_s:.1f}s "
            f"routes={res.metadata.get('n_routes')} valid={res.valid} {msg}"
        )
        if not res.valid or res.proof_status != "CVRP_VERIFIED" or not ok:
            print(f"FAIL: verification failed on {inst.name}", file=sys.stderr)
            return 1
        if res.wall_time_s > budget_s + 0.35:
            print(f"FAIL: wall-clock overrun on {inst.name}: {res.wall_time_s:.3f}s", file=sys.stderr)
            return 1
        if tc > ref_c + 1e-6:
            print(f"FAIL: regression vs ref on {inst.name}: {tc:.1f} > {ref_c:.1f}", file=sys.stderr)
            return 1
        costs.append(tc)
        deltas.append(delta_sota)

    gate_s = time.perf_counter() - t0
    mean_delta = sum(deltas) / len(deltas)
    strict_both = costs[0] < 75072.0 and costs[1] < 231594.0
    print(
        f"Fast Gate summary: total_t={gate_s:.3f}s, "
        f"mean_delta={mean_delta:+.3f}%, strict_both={strict_both}"
    )
    if gate_s >= 10.0 or not (strict_both or mean_delta <= -2.54):
        print("NO-GO: CVRP Fast Gate target not met", file=sys.stderr)
        return 1
    print("GO: CVRP Fast Gate PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
