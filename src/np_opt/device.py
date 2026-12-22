"""Hardware detection, backend selection policy, and NaN/Inf numerical guards."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

BackendKind = Literal["cpu", "mps", "cuda"]


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Detected local CPU/accelerator profile for deterministic execution."""

    os_name: str
    arch: str
    total_cpus: int
    p_cores: int
    cache_line_bytes: int
    has_mps: bool
    has_cuda: bool


def _sysctl_int(name: str, default: int) -> int:
    if platform.system() != "Darwin":
        return default
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", name], stderr=subprocess.DEVNULL, text=True, timeout=1.0
        ).strip()
        val = int(out)
        return val if val > 0 else default
    except (OSError, ValueError, subprocess.SubprocessError):
        return default


def get_hardware_profile() -> HardwareProfile:
    """Inspect local CPU topology (P-cores, cache line) without heavy imports."""
    total = os.cpu_count() or 1
    p_cores = _sysctl_int("hw.perflevel0.logicalcpu", min(total, 5))
    cache_line = _sysctl_int("hw.cachelinesize", 128 if platform.machine() == "arm64" else 64)
    has_mps = platform.system() == "Darwin" and platform.machine() == "arm64"
    has_cuda = False
    return HardwareProfile(
        os_name=platform.system(),
        arch=platform.machine(),
        total_cpus=total,
        p_cores=max(1, p_cores),
        cache_line_bytes=cache_line,
        has_mps=has_mps,
        has_cuda=has_cuda,
    )


def select_backend(n_nodes: int, workload: str = "local_search") -> BackendKind:
    """Enforce CPU-only execution for N < 2000, sparse CSR, and local search."""
    if workload in {"local_search", "sparse_csr", "sat"} or n_nodes < 2000:
        return "cpu"
    profile = get_hardware_profile()
    if profile.has_cuda:
        return "cuda"
    return "cpu"


def check_finite(arr: NDArray[np.floating[Any]], label: str = "array") -> NDArray[np.floating[Any]]:
    """Fail-fast guard rejecting NaN or Inf values in numerical tensors."""
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
        raise ValueError(f"Non-finite values detected in {label}: {n_bad} NaN/Inf entries")
    return arr
