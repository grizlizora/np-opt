"""Air-gapped TSPLIB / VRPLIB NODE_COORD_SECTION parser for TSP instances."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from np_opt.types import TSPInstance

_SUPPORTED_EWT = frozenset({"EUC_2D", "EXACT_2D"})


def read_tsp(path: str | Path) -> TSPInstance:
    """Parse a TSPLIB (.tsp) or CVRPLIB (.vrp) coordinate section into a TSPInstance."""
    file_path = Path(path)
    name, ewt, in_coords = file_path.stem, None, False
    coords_map: dict[int, tuple[float, float]] = {}
    for raw in file_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line == "EOF":
            continue
        if line == "NODE_COORD_SECTION":
            in_coords = True
            continue
        if in_coords and line.endswith("_SECTION"):
            in_coords = False
            continue
        if not in_coords:
            if ":" in line:
                key, val = (p.strip() for p in line.split(":", 1))
                if key == "NAME":
                    name = val
                elif key == "EDGE_WEIGHT_TYPE":
                    ewt = val.upper()
                    if ewt not in _SUPPORTED_EWT:
                        raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE {ewt!r} in {file_path}")
        else:
            parts = line.split()
            coords_map[int(parts[0])] = (float(parts[1]), float(parts[2]))
    if len(coords_map) < 3:
        raise ValueError(f"Invalid TSPLIB/VRPLIB file {file_path}: {len(coords_map)} coords")
    ordered = [coords_map[k] for k in sorted(coords_map)]
    round_int = True if ewt is None else (ewt == "EUC_2D")
    return TSPInstance(
        name=name,
        coords=np.asarray(ordered, dtype=np.float64),
        round_int=round_int,
        source_path=str(file_path.resolve()),
    )
