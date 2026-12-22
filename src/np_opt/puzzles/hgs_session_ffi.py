"""Persistent HgsSession wrapper & Rust/HGS Phase-2 helpers for unified CVRP."""

from __future__ import annotations

import ctypes
import math
import time
from typing import Any

import numpy as np

import np_opt_core
from np_opt.oracles.cvrp_oracle import compute_cvrp_cost, verify_cvrp_routes
from np_opt.puzzles import hgs_bridge_ffi as _ffi
from np_opt.types import CVRPInstance


class HgsSession:
    """Managed persistent C++ HGS-CVRP session for multi-phase elite exchange."""

    def __init__(self, lib: ctypes.CDLL, handle: int, n: int) -> None:
        self.lib, self.handle, self.n = lib, handle, n

    @classmethod
    def create(
        cls, lib: ctypes.CDLL, n: int, xs: Any, ys: Any, ds: Any, cap: float,
        round_int: bool, seed: int, min_veh: int, ip: Any, idx: Any, flat_d: Any,
    ) -> HgsSession | None:
        d_ptr = flat_d.ctypes.data_as(_ffi._DP) if flat_d is not None else ctypes.cast(0, _ffi._DP)
        ip_p = ip.ctypes.data_as(_ffi._U32P) if ip is not None else ctypes.cast(0, _ffi._U32P)
        idx_p = idx.ctypes.data_as(_ffi._U32P) if idx is not None else ctypes.cast(0, _ffi._U32P)
        h = lib.hgs_session_create(
            n, xs.ctypes.data_as(_ffi._DP), ys.ctypes.data_as(_ffi._DP),
            ds.ctypes.data_as(_ffi._DP), cap, int(round_int), seed, min_veh, ip_p, idx_p, d_ptr,
        )
        return cls(lib, h, n) if h else None

    def inject(self, routes: list[list[int]], run_ls: bool = True, add_raw: bool = True) -> int:
        if not self.handle or len(arr := _ffi.encode_flat_routes(routes)) == 0:
            return -1
        return int(self.lib.hgs_session_inject_routes(
            self.handle, arr.ctypes.data_as(_ffi._IP), len(arr), int(run_ls), int(add_raw),
        ))

    def step(self, budget_s: float, target_init: int = 6) -> int:
        out_it = ctypes.c_int(0)
        rc = int(self.lib.hgs_session_step(self.handle, budget_s, target_init, ctypes.byref(out_it)))
        return int(out_it.value) if rc == 0 else 0

    def best(self) -> tuple[list[list[int]], float] | None:
        buf, ln, cost = np.zeros(2 * self.n + 16, dtype=np.int32), ctypes.c_int(0), ctypes.c_double(0.0)
        rc = int(self.lib.hgs_session_get_best(
            self.handle, buf.ctypes.data_as(_ffi._IP), ctypes.byref(ln), ctypes.byref(cost),
        ))
        return (_ffi.decode_flat_routes(buf, ln.value), float(cost.value)) if rc == 0 else None

    def close(self) -> None:
        if self.handle:
            self.lib.hgs_session_destroy(self.handle)
            self.handle = 0

    def __enter__(self) -> HgsSession:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def open_hgs_sessions(
    lib: ctypes.CDLL | None, count: int, n: int, coords: Any, dem: Any, cap: int,
    round_int: bool, seed: int, min_v: int, ip: Any, idx: Any,
) -> tuple[list[HgsSession], bool]:
    """Create `count` HgsSessions or signal clean fallback on any scale/missing-lib failure."""
    if lib is None:
        return [], True
    flat_d = precompute_dist(coords, round_int) if (n - 1 < 800 and not (count == 1 and n <= 300)) else None  # noqa: E501
    xs = np.ascontiguousarray(coords[:, 0], dtype=np.float64)
    ys = np.ascontiguousarray(coords[:, 1], dtype=np.float64)
    ds = np.ascontiguousarray(dem, dtype=np.float64)
    sessions: list[HgsSession] = []
    for w in range(count):
        s = HgsSession.create(lib, n, xs, ys, ds, float(cap), round_int, seed + w * 101, min_v, ip, idx, flat_d)  # noqa: E501
        if s is None:
            for prev in sessions: prev.close()  # noqa: E701
            return [], True
        sessions.append(s)
    return sessions, False


def precompute_dist(coords: Any, round_int: bool) -> Any:
    d = np.hypot(*(coords[:, None, :] - coords[None, :, :]).transpose(2, 0, 1))
    return np.floor(d + 0.5) if round_int else d

def hgs_worker(
    sess: HgsSession, seeds: list[list[list[int]]], budget_s: float, target_init: int,
) -> tuple[list[list[int]] | None, float, int]:
    t_w = time.perf_counter()
    for sr in seeds:
        sess.inject(sr, run_ls=True, add_raw=True)
    iters = sess.step(max(0.02, budget_s - (time.perf_counter() - t_w)), target_init)
    res = sess.best()
    return (res[0], res[1], iters) if res is not None else (None, math.inf, iters)


def rust_phase2(
    inst: CVRPInstance, coords: Any, dem: Any, ip: Any, idx: Any, seed_r: list[list[int]],
    t_rust: int, budget_s: float, seed: int,
) -> tuple[list[list[int]], float, int]:
    if inst.n_nodes < 1500:
        r2, c2, it2, _ = np_opt_core.solve_cvrp_elites_rust(
            coords, dem, int(inst.capacity), ip, idx, inst.round_int,
            budget_s, seed ^ 0x2222, t_rust, False, seed_r,
        )
        return r2, float(c2), int(it2)
    cur_r, cur_c = seed_r, compute_cvrp_cost(inst, seed_r)
    for idx_s, sh in enumerate((0.0, math.pi / max(1, t_rust))):
        if (bud := budget_s * (0.50 if idx_s == 0 else 0.44)) < 0.03: break  # noqa: E701
        gr, gc = np_opt_core.gauge_sector_pass_rust(
            cur_r, coords, dem, int(inst.capacity), inst.round_int, t_rust, sh, bud, seed ^ idx_s)
        if gc < cur_c - 1e-9: cur_r, cur_c = gr, float(gc)  # noqa: E701
    return cur_r, float(cur_c), 2


def verify_best(
    inst: CVRPInstance, cands: list[tuple[float, list[list[int]]]],
) -> tuple[float, list[list[int]], str] | None:
    best: tuple[float, list[list[int]], str] | None = None
    for cost, routes in sorted(cands, key=lambda x: x[0]):
        if best is not None and cost > best[0] + 1.0:
            break
        ok, tc, msg = verify_cvrp_routes(inst, routes, claimed_objective=cost, tol=1e-1)
        if ok and (best is None or tc < best[0]):
            best = (tc, routes, msg)
    return best
