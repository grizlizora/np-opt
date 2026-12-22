"""Air-gapped CVRPLIB .vrp and solution file parser/writer."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from np_opt.types import CVRPInstance

_SUPPORTED_EWT = frozenset({"EUC_2D", "EXACT_2D"})

KNOWN_BKS: dict[str, float] = {
    "CMT1": 524.61, "X-n101-k25": 27591.0, "X-n153-k22": 21220.0,
    "X-n200-k36": 58578.0, "X-n251-k28": 38684.0, "X-n303-k21": 21736.0,
    "X-n401-k29": 66154.0, "X-n502-k39": 69226.0, "X-n613-k62": 59535.0,
    "X-n801-k40": 73305.0, "X-n1001-k43": 72355.0,
}


def _parse_bks_comment(comment: str, name: str) -> float | None:
    if name in KNOWN_BKS:
        return KNOWN_BKS[name]
    match = re.search(r"Optimal value:\s*([0-9]+(?:\.[0-9]+)?)", comment)
    if match:
        return float(match.group(1))
    stripped = comment.strip()
    return float(stripped) if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", stripped) else None


def read_vrp(path: str | Path, round_int: bool | None = None) -> CVRPInstance:
    """Parse a CVRPLIB EUC_2D .vrp file into an immutable CVRPInstance."""
    file_path = Path(path)
    name, comment, dimension, capacity = file_path.stem, "", 0, 0
    ewt: str | None = None
    section = "HEADER"
    coords_map: dict[int, tuple[float, float]] = {}
    demands_map: dict[int, int] = {}
    depots: list[int] = []

    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line == "EOF":
            continue
        if line in {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}:
            section = line
            continue
        if section == "HEADER":
            if ":" in line:
                key, val = (p.strip() for p in line.split(":", 1))
                if key == "NAME":
                    name = val
                elif key == "COMMENT":
                    comment = val
                elif key == "DIMENSION":
                    dimension = int(val)
                elif key == "CAPACITY":
                    capacity = int(round(float(val)))
                elif key == "EDGE_WEIGHT_TYPE":
                    ewt = val.upper()
                    if ewt not in _SUPPORTED_EWT:
                        raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE {ewt!r} in {file_path}")
        elif section == "NODE_COORD_SECTION":
            parts = line.split()
            coords_map[int(parts[0])] = (float(parts[1]), float(parts[2]))
        elif section == "DEMAND_SECTION":
            parts = line.split()
            demands_map[int(parts[0])] = int(round(float(parts[1])))
        elif section == "DEPOT_SECTION":
            for tok in line.split():
                d_id = int(tok)
                if d_id == -1:
                    section = "DONE"
                    break
                depots.append(d_id)

    if depots and depots != [1]:
        raise ValueError(f"Unsupported DEPOT_SECTION {depots} in {file_path} (only depot 1)")
    if dimension <= 1 or len(coords_map) != dimension or len(demands_map) != dimension or capacity <= 0:
        raise ValueError(
            f"Invalid CVRPLIB file {file_path}: dim={dimension}, "
            f"coords={len(coords_map)}, demands={len(demands_map)}, cap={capacity}"
        )
    coords = np.array([coords_map[i] for i in range(1, dimension + 1)], dtype=np.float64)
    demands = np.array([demands_map[i] for i in range(1, dimension + 1)], dtype=np.int64)
    inferred_round = True if ewt is None else (ewt == "EUC_2D")
    use_round = inferred_round if round_int is None else round_int

    return CVRPInstance(
        name=name, coords=coords, demands=demands, capacity=capacity, round_int=use_round,
        bks=_parse_bks_comment(comment, name), source_path=str(file_path.resolve()),
    )


def write_vrp(instance: CVRPInstance, path: str | Path) -> Path:
    """Write a CVRPInstance in strict CVRPLIB format accepted by HGS-CVRP."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"NAME : {instance.name}",
        f"COMMENT : {instance.bks if instance.bks is not None else 'synthetic'}",
        "TYPE : CVRP", f"DIMENSION : {instance.n_nodes}",
        "EDGE_WEIGHT_TYPE : EUC_2D", f"CAPACITY : {instance.capacity}", "NODE_COORD_SECTION",
    ]
    for idx in range(instance.n_nodes):
        lines.append(f"{idx + 1} {float(instance.coords[idx, 0]):.6f} {float(instance.coords[idx, 1]):.6f}")  # noqa: E501
    lines.append("DEMAND_SECTION")
    for idx in range(instance.n_nodes):
        lines.append(f"{idx + 1} {int(instance.demands[idx])}")
    lines.extend(["DEPOT_SECTION", "1", "-1", "EOF"])
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def read_vrp_solution(path: str | Path) -> tuple[list[list[int]], float | None]:
    """Parse CVRPLIB solution file (`Route #k: ...` and `Cost ...`)."""
    routes: list[list[int]] = []
    cost: float | None = None
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("Route"):
            _, rhs = line.split(":", 1)
            route = [int(tok) for tok in rhs.split()]
            if route:
                routes.append(route)
        elif line.startswith("Cost"):
            cost = float(line.split()[1])
    return routes, cost
