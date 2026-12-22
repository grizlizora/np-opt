"""Platform-native ctypes loader & worker FFI for libhgs_bridge (.dylib/.so/.dll)."""

from __future__ import annotations

import ctypes
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_DP, _U32P, _IP, _VP = (
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
)


def bridge_lib_filename(platform: str | None = None) -> str:
    """Resolve platform-native shared library filename (.dylib / .so / .dll)."""
    plat = sys.platform if platform is None else platform
    return {"darwin": "libhgs_bridge.dylib", "win32": "hgs_bridge.dll"}.get(
        plat, "libhgs_bridge.so"
    )


def find_hgs_bridge_lib() -> Path:
    """Locate the locally compiled native hgs_bridge shared library."""
    bdir = Path(__file__).resolve().parents[3] / "build" / "hgs-cvrp"
    fn = bridge_lib_filename()
    dirs = (bdir, bdir / "Release") if sys.platform == "win32" else (bdir,)
    for d in dirs:
        for name in ((fn, "libhgs_bridge.dll") if sys.platform == "win32" else (fn,)):
            if (p := d / name).is_file():
                return p
    raise FileNotFoundError(f"Compiled {fn} not found in {bdir}")


@lru_cache(maxsize=1)
def load_bridge() -> ctypes.CDLL:
    """Load libhgs_bridge once with explicit GIL-releasing C ABI signatures."""
    lib = ctypes.CDLL(str(find_hgs_bridge_lib()))
    ci, cd = ctypes.c_int, ctypes.c_double
    sigs: dict[str, tuple[list[Any], Any]] = {
        "solve_hgs_warm": ([
            ci, _DP, _DP, _DP, cd, ci, cd, ci, _U32P, _U32P, _IP, _IP, _IP, _DP, _IP,
        ], ci),
        "hgs_session_create": (
            [ci, _DP, _DP, _DP, cd, ci, ci, ci, _U32P, _U32P, _DP], _VP,
        ),
        "hgs_session_inject_routes": ([_VP, _IP, ci, ci, ci], ci),
        "hgs_session_step": ([_VP, cd, ci, _IP], ci),
        "hgs_session_get_best": ([_VP, _IP, _IP, _DP], ci),
        "hgs_session_destroy": ([_VP], None),
    }
    for name, (args, res) in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res
    return lib


def decode_flat_routes(buf: Any, length: int) -> list[list[int]]:
    """Decode zero-delimited flat customer ID buffer into CVRP route lists."""
    routes: list[list[int]] = []
    cur: list[int] = []
    for idx in range(length):
        if (val := int(buf[idx])) == 0:
            if cur:
                routes.append(cur)
                cur = []
        else:
            cur.append(val)
    return [*routes, cur] if cur else routes


def encode_flat_routes(routes: list[list[int]]) -> Any:
    """Encode CVRP route lists into zero-delimited flat int32 NumPy buffer."""
    return np.asarray([int(c) for r in routes if r for c in (*r, 0)], dtype=np.int32)


def run_hgs_worker(
    lib: ctypes.CDLL, n: int, xs: Any, ys: Any, ds: Any, cap: float, round_int: bool,
    rem_s: float, w_seed: int, indptr: Any, indices: Any, warm: Any,
) -> tuple[int, list[list[int]], float, int]:
    """Execute one GIL-free C++ solve_hgs_warm call on shared read-only buffers."""
    out_buf = np.zeros(2 * n + 16, dtype=np.int32)
    out_len, out_cost, out_iters = ctypes.c_int(0), ctypes.c_double(0.0), ctypes.c_int(0)
    w_ptr = warm.ctypes.data_as(_IP) if warm is not None else ctypes.cast(0, _IP)
    rc = int(lib.solve_hgs_warm(
        n, xs.ctypes.data_as(_DP), ys.ctypes.data_as(_DP), ds.ctypes.data_as(_DP),
        cap, int(round_int), rem_s, w_seed, indptr.ctypes.data_as(_U32P),
        indices.ctypes.data_as(_U32P), w_ptr, out_buf.ctypes.data_as(_IP),
        ctypes.byref(out_len), ctypes.byref(out_cost), ctypes.byref(out_iters),
    ))
    routes = decode_flat_routes(out_buf, out_len.value) if rc == 0 else []
    return rc, routes, float(out_cost.value), int(out_iters.value)
