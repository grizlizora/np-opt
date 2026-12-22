"""Air-gapped < 10 s 2-run deterministic micro-benchmark gate (GS-1, GS-5)."""

from __future__ import annotations

from pathlib import Path

from np_opt.bench.micro_suite import run_micro_suite
from np_opt.telemetry import read_jsonl


def test_micro_benchmark_deterministic_two_runs_under_10s(tmp_path: Path) -> None:
    log1 = tmp_path / "micro_1.jsonl"
    log2 = tmp_path / "micro_2.jsonl"
    rep1 = run_micro_suite(log_path=log1)
    rep2 = run_micro_suite(log_path=log2)

    for rep in (rep1, rep2):
        assert rep.n_sat == 6 and rep.n_tsp == 3 and rep.n_cvrp == 3
        assert len(rep.results) == 12
        assert rep.all_valid is True, [
            (r.instance_name, r.status, r.proof_status) for r in rep.results if not r.valid
        ]
        assert rep.total_wall_time_s < 10.0, f"Exceeded 10s gate: {rep.total_wall_time_s:.3f}s"

    assert (rep1.total_wall_time_s + rep2.total_wall_time_s) < 10.0
    for r1, r2 in zip(rep1.results, rep2.results, strict=True):
        assert r1.instance_name == r2.instance_name
        assert r1.status == r2.status
        assert r1.valid == r2.valid is True
        assert r1.objective == r2.objective

    records = read_jsonl(log1)
    assert len(records) == 12
    assert all(rec["valid"] is True and "git_sha" in rec for rec in records)
