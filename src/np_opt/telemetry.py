"""Atomic JSONL telemetry logger with git_sha provenance (K8)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=1)
def detect_git_sha() -> str:
    """Return short HEAD git SHA if inside a git repository, else 'nogit'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.0,
        ).strip()
        return out or "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_atomic_json(path: str | Path, payload: dict[str, Any] | list[Any]) -> Path:
    """Write JSON payload atomically via same-directory temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, sort_keys=True, indent=2, default=_json_default, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read all JSON objects from a JSONL log file."""
    target = Path(path)
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


class AtomicJsonlLogger:
    """Crash-safe JSONL logger flushing and fsyncing every record with git_sha."""

    def __init__(self, path: str | Path, run_id: str | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or f"run_{int(time.time() * 1000)}"
        self.git_sha = detect_git_sha()

    def _enrich(self, record: dict[str, Any]) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "git_sha": self.git_sha,
            "ts_utc": round(time.time(), 6),
            **record,
        }

    def log(self, record: dict[str, Any]) -> dict[str, Any]:
        """Append one complete JSON line and fsync to disk."""
        enriched = self._enrich(record)
        line = json.dumps(enriched, sort_keys=True, default=_json_default, allow_nan=False) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return enriched

    def write_all_atomic(self, records: list[dict[str, Any]]) -> Path:
        """Rewrite the full JSONL file atomically via temp file + rename."""
        lines = [
            json.dumps(self._enrich(rec), sort_keys=True, default=_json_default, allow_nan=False)
            for rec in records
        ]
        body = ("\n".join(lines) + "\n") if lines else ""
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return self.path
