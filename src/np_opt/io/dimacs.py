"""Air-gapped DIMACS CNF parser and writer."""

from __future__ import annotations

import gzip
from pathlib import Path

from np_opt.types import SATInstance


def read_dimacs(path: str | Path, name: str | None = None) -> SATInstance:
    """Parse a standard DIMACS .cnf (or gzipped .cnf.gz) file into a SATInstance."""
    file_path = Path(path)
    n_vars = 0
    clauses: list[tuple[int, ...]] = []
    buf: list[int] = []
    opener = gzip.open if file_path.suffix == ".gz" else open

    with opener(file_path, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("c"):
                continue
            if line.startswith("%"):
                break
            if line.startswith("p"):
                parts = line.split()
                if len(parts) >= 4 and parts[1] == "cnf":
                    n_vars = int(parts[2])
                continue
            for tok in line.split():
                lit = int(tok)
                if lit == 0:
                    clauses.append(tuple(buf))
                    buf = []
                else:
                    n_vars = max(n_vars, abs(lit))
                    buf.append(lit)
    if buf:
        clauses.append(tuple(buf))

    return SATInstance(
        name=name or file_path.stem,
        n_vars=n_vars,
        clauses=tuple(clauses),
        source_path=str(file_path.resolve()),
    )


def to_dimacs_str(instance: SATInstance) -> str:
    """Serialize a SATInstance to canonical DIMACS CNF text."""
    lines = [
        f"c {instance.name}",
        f"p cnf {instance.n_vars} {len(instance.clauses)}",
    ]
    for clause in instance.clauses:
        lines.append(" ".join(str(lit) for lit in clause) + " 0")
    return "\n".join(lines) + "\n"


def write_dimacs(instance: SATInstance, path: str | Path) -> Path:
    """Write a SATInstance to a DIMACS .cnf file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(to_dimacs_str(instance), encoding="utf-8")
    return target
