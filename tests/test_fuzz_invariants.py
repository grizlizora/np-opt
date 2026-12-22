"""Fuzz & invariant suite: 200x DRAT fuzz, 200x CVRP oracle fuzz, 1000x EUC_2D."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np

import np_opt_core
from np_opt.generators.routing_gen import generate_cvrp
from np_opt.oracles.cvrp_oracle import verify_cvrp_routes
from np_opt.puzzles.hybrid_runner import RoutingConfig, solve_cvrp_hybrid, solve_sat_hybrid
from np_opt.puzzles.sat_phase_oracle import pack_cnf
from np_opt.types import SATInstance


def _php_5_4() -> SATInstance:
    clauses: list[tuple[int, ...]] = [tuple(i * 4 + j + 1 for j in range(4)) for i in range(5)]
    for j in range(4):
        for i1 in range(5):
            for i2 in range(i1 + 1, 5):
                clauses.append((-(i1 * 4 + j + 1), -(i2 * 4 + j + 1)))
    return SATInstance("php_5_4", 20, tuple(clauses), seed=2026)


def test_drat_verifier_fuzz_200_mutations(tmp_path: Path) -> None:
    """200 deterministic corruptions of a real PHP(5,4) DRAT proof: 0 false positives."""
    php = _php_5_4()
    valid_p = tmp_path / "php_valid.drat"
    res = solve_sat_hybrid(php, time_limit_s=5.0, n_threads=1, drat_proof_path=valid_p)
    assert res.status == "UNSAT" and res.valid and valid_p.is_file()
    cp, cl = pack_cnf(php)
    assert np_opt_core.verify_drat_rust(php.n_vars, cp, cl, str(valid_p))[0] is True
    lines = [ln for ln in valid_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    adds = [i for i, ln in enumerate(lines) if not ln.startswith("d ") and ln != "0"]
    assert len(adds) >= 4
    rng, mut_p = random.Random(2026), tmp_path / "mut.drat"

    for trial in range(200):
        mode, mut = trial % 5, list(lines)
        if mode == 0:
            drop = set(adds[-rng.randint(max(2, len(adds) // 3), len(adds)):])
            mut = [ln for i, ln in enumerate(mut) if i not in drop]
        elif mode == 1:
            toks = [int(x) for x in mut[adds[rng.randrange(min(6, len(adds)))]].split() if x != "0"]
            pos = rng.randrange(len(toks))
            toks[pos] = -toks[pos]
            bad_ln = " ".join(str(x) for x in toks) + " 0"
            mut.insert(0, bad_ln if not any(-x in toks for x in toks) else f"{rng.randint(1, 20)} 0")
        elif mode == 2:
            mut.insert(0, f"{rng.randint(1, 20) * rng.choice((-1, 1))} 0")
        elif mode == 3:
            mut = mut[:rng.randint(1, max(1, len(mut) - 1))]
            if mut and mut[-1].strip() == "0":
                mut = mut[:-1]
        else:
            mut = ["0"]
        mut_p.write_text("\n".join(mut) + "\n", encoding="utf-8")
        assert np_opt_core.verify_drat_rust(php.n_vars, cp, cl, str(mut_p))[0] is False


def test_cvrp_oracle_fuzz_200_mutations() -> None:
    """200 deterministic CVRP route/objective corruptions: 100% rejected."""
    inst = generate_cvrp(32, seed=2026, capacity=50, name="fuzz_cvrp_32")
    cfg = RoutingConfig(k_neighbors=16, use_mera=False, n_threads=1)
    res = solve_cvrp_hybrid(inst, time_limit_s=0.15, seed=2026, config=cfg)
    assert res.valid and res.routes is not None and res.objective is not None
    base_routes, base_cost = [list(r) for r in res.routes], float(res.objective)
    rng = random.Random(2026)
    assert len(base_routes) >= 2

    for trial in range(200):
        mode, routes = trial % 5, [list(r) for r in base_routes]
        claimed: float | None = None
        if mode == 0:
            hi = max(range(len(routes)), key=lambda i: int(inst.demands[routes[i]].sum()))
            donors = [i for i in range(len(routes)) if i != hi and routes[i]]
            rng.shuffle(donors)
            load = int(inst.demands[routes[hi]].sum())
            for di in donors:
                while routes[di] and load <= inst.capacity:
                    c = routes[di].pop()
                    routes[hi].append(c)
                    load += int(inst.demands[c])
                if load > inst.capacity:
                    break
            routes = [r for r in routes if r]
        elif mode == 1:
            ri = rng.randrange(len(routes))
            routes[ri].append(routes[ri][rng.randrange(len(routes[ri]))])
        elif mode == 2:
            ri = rng.randrange(len(routes))
            routes[ri].pop(rng.randrange(len(routes[ri])))
        elif mode == 3:
            ri = rng.randrange(len(routes))
            routes[ri].insert(rng.randrange(len(routes[ri]) + 1), 0)
        else:
            claimed = base_cost + rng.choice((-1.0, 1.0)) * rng.uniform(0.5, 50.0)
        assert verify_cvrp_routes(inst, routes, claimed_objective=claimed, tol=1e-2)[0] is False


def test_euc2d_rounding_exactness_1000_pairs() -> None:
    """Compare Python floor(hypot+0.5) vs Rust CSR EUC_2D across 1,000+ boundary pairs."""
    rng, checked = random.Random(2026), 0

    def _check_batch(arr: np.ndarray[tuple[int, int], np.dtype[np.float64]], k: int) -> int:
        ip, idx, dists, _, _ = np_opt_core.build_sparse_csr(arr, k, False, True)
        cnt = 0
        for u in range(arr.shape[0]):
            for e in range(int(ip[u]), int(ip[u + 1])):
                v = int(idx[e])
                dx, dy = float(arr[u, 0] - arr[v, 0]), float(arr[u, 1] - arr[v, 1])
                assert float(dists[e]) == float(math.floor(math.hypot(dx, dy) + 0.5))
                cnt += 1
        return cnt

    for b in range(40):
        pts = [(0.0, 0.0)]
        for k in range(1, 6):
            h = b * 5 + k - 0.5
            odd = 2 * (b * 5 + k) - 1
            pts.append((h, 0.0) if (b + k) % 2 == 0 else (1.5 * odd, 2.0 * odd))
        checked += _check_batch(np.asarray(pts, dtype=np.float64), 5)
    rand_pts = [(rng.uniform(0.0, 1e4), rng.uniform(0.0, 1e4)) for _ in range(60)]
    checked += _check_batch(np.asarray(rand_pts, dtype=np.float64), 10)
    assert checked >= 1000
