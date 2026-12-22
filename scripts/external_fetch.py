"""Self-contained external benchmark fetcher & cache manager (CVRPLIB, SATLIB, TSPLIB95)."""

from __future__ import annotations

import os
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / ".cache" / "external_bench"

CVRPLIB_BKS: dict[str, float] = {
    "X-n101-k25": 27591.0, "X-n153-k22": 21220.0, "X-n200-k36": 58578.0,
    "X-n251-k28": 38684.0, "X-n303-k21": 21736.0, "X-n401-k29": 66154.0,
    "X-n502-k39": 69226.0, "X-n613-k62": 59535.0, "X-n801-k40": 73305.0,
    "X-n1001-k43": 72355.0,
}
TSPLIB_BKS: dict[str, float] = {
    "eil51": 426.0, "berlin52": 7542.0, "kroA100": 21282.0,
    "lin318": 42029.0, "pcb442": 50778.0,
}
CVRP_URL = "https://raw.githubusercontent.com/vidalt/HGS-CVRP/main/Instances/CVRP/{name}.vrp"
TSP_URL = "https://raw.githubusercontent.com/mastqe/tsplib/master/{name}.tsp"
SATLIB_BASE = "https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT/RND3SAT"
_ENV_CVRP = Path(v) if (v := os.environ.get("NP_OPT_CVRP_DIR")) else None


def _download(url: str, dst: Path, timeout_s: float = 30.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "np-opt-bench/0.1"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        tmp.write_bytes(resp.read())
    tmp.replace(dst)
    return dst


def fetch_cvrplib_x10(
    cache_dir: Path = DEFAULT_CACHE, data_dir: Path | None = None, offline: bool = False,
) -> list[tuple[str, Path, float]]:
    """Return 10 official Uchoa et al. (2017) CVRPLIB X-series .vrp paths & BKS."""
    out_dir = cache_dir / "cvrplib"
    fb = None if (offline and cache_dir != DEFAULT_CACHE and data_dir is None) else _ENV_CVRP
    local_dirs = [d for d in (data_dir, fb) if d is not None and d.is_dir()]
    result: list[tuple[str, Path, float]] = []
    for name, bks in CVRPLIB_BKS.items():
        dst = out_dir / f"{name}.vrp"
        if not dst.is_file():
            src = next((d / f"{name}.vrp" for d in local_dirs if (d / f"{name}.vrp").is_file()), None)
            if src is not None: out_dir.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)  # noqa: E701,E702
            elif offline: return []  # noqa: E701
            else: _download(CVRP_URL.format(name=name), dst)  # noqa: E701
        result.append((name, dst, bks))
    return result


def _nat_key(name: str) -> list[int | str]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def _extract_satlib_subset(
    archive_name: str, out_dir: Path, count: int, offline: bool = False,
) -> list[Path]:
    existing = sorted(out_dir.glob("*.cnf"), key=lambda p: _nat_key(p.name)) if out_dir.is_dir() else []
    if len(existing) >= count:
        return existing[:count]
    tgz = out_dir / archive_name
    if not tgz.is_file():
        if offline: return []  # noqa: E701
        _download(f"{SATLIB_BASE}/{archive_name}", tgz)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        members = sorted(
            (m for m in tf.getmembers() if m.isfile() and m.name.endswith(".cnf")),
            key=lambda m: _nat_key(Path(m.name).name),
        )
        selected: list[Path] = []
        for m in members[:count]:
            dst = out_dir / Path(m.name).name
            if not dst.is_file() and (ex := tf.extractfile(m)) is not None:
                dst.write_bytes(ex.read())
            selected.append(dst)
    return selected


def fetch_satlib_250(
    cache_dir: Path = DEFAULT_CACHE, count: int = 10, offline: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Return first `count` SATLIB uf250-1065 (SAT) and uuf250-1065 (UNSAT) CNFs."""
    sat_p = _extract_satlib_subset("uf250-1065.tar.gz", cache_dir / "satlib" / "uf250", count, offline)
    un_p = _extract_satlib_subset("uuf250-1065.tar.gz", cache_dir / "satlib" / "uuf250", count, offline)
    if len(sat_p) < count or len(un_p) < count:
        if offline: return [], []  # noqa: E701
        raise RuntimeError(f"Expected {count} SATLIB CNFs, got {len(sat_p)}/{len(un_p)}")
    return sat_p, un_p


def fetch_tsplib_5(cache_dir: Path = DEFAULT_CACHE, offline: bool = False) -> list[tuple[str, Path, float]]:  # noqa: E501
    """Return 5 official TSPLIB95 .tsp paths & exact optima."""
    out_dir, result = cache_dir / "tsplib", []
    for name, bks in TSPLIB_BKS.items():
        dst = out_dir / f"{name}.tsp"
        if not dst.is_file():
            if offline: return []  # noqa: E701
            _download(TSP_URL.format(name=name), dst)
        result.append((name, dst, bks))
    return result


def run_oracle_canary() -> bool:
    """Fast 5-mutation startup canary (4 CVRP + 1 forged DRAT) verifying zero-trust rejection."""
    import tempfile
    from dataclasses import replace

    import np_opt_core
    from np_opt.generators.routing_gen import generate_cvrp
    from np_opt.oracles.cvrp_oracle import compute_cvrp_cost, verify_cvrp_routes
    from np_opt.puzzles.sat_phase_oracle import pack_cnf
    from np_opt.types import SATInstance

    inst, base = generate_cvrp(6, seed=20, capacity=200, round_int=True, name="canary"), [[1, 2, 3], [4, 5, 6]]  # noqa: E501
    tc = compute_cvrp_cost(inst, base)
    if not verify_cvrp_routes(inst, base, claimed_objective=tc)[0]:
        raise RuntimeError("Canary baseline unexpectedly infeasible")
    over = replace(inst, demands=inst.demands.copy())
    over.demands[1] = 201
    r0, r3 = verify_cvrp_routes(over, base), verify_cvrp_routes(inst, base, tc + 0.05, tol=1e-1)
    checks = [
        (not r0[0]) and ("exceeds capacity" in r0[2]),
        not verify_cvrp_routes(inst, [[1, 2, 2], [4, 5, 6]])[0],
        not verify_cvrp_routes(inst, [[1, 2], [4, 5, 6]])[0],
        (not r3[0]) and ("objective mismatch" in r3[2]),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "forge.drat"
        fp.write_text("0\n", encoding="utf-8")
        cp, cl = pack_cnf(SATInstance("sat_c", 2, ((1, 2),)))
        checks.append(not np_opt_core.verify_drat_rust(2, cp, cl, str(fp))[0])
    ok = all(checks)
    print(f"=== ORACLE CANARY {'PASS' if ok else 'FAIL'} ({sum(checks)}/{len(checks)} rejected) ===")
    return ok


if __name__ == "__main__":
    c, (ss, su), t = fetch_cvrplib_x10(), fetch_satlib_250(), fetch_tsplib_5()
    print(f"Cached: CVRPLIB={len(c)}, SATLIB={len(ss)}+{len(su)}, TSPLIB={len(t)}")
