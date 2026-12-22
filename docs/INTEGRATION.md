# Build, Integration & Usage Guide (`np-opt` v0.1.0)

## Prerequisites

- **Python** `>= 3.12` (runtime deps: `numpy>=1.26`, `z3-solver>=4.12`; build: `maturin>=1.7,<2.0`)
- **Rust toolchain** (`rustc` / `cargo`, edition 2021)
- **CMake** `>= 3.16` (plus Ninja or Make)
- **C / C++17 compiler** (`clang` on macOS, `gcc`/`g++` on Linux or Windows WSL2)

---

## Build & Install

All commands assume your working directory is `np_opt/`.

### macOS (`arm64` / `x86_64`)

```bash
# 1. Build static Kissat-Hybrid library (linked natively into np_opt_core)
(cd vendor/kissat-hybrid && ./configure --compact -fPIC && make -C build -j libkissat.a kissat)

# 2. Build C++17 sparse HGS-CVRP shared bridge (build/hgs-cvrp/libhgs_bridge.dylib)
cmake -G Ninja -S cpp_bridge -B /tmp/np_opt_hgs_bridge_build
cmake --build /tmp/np_opt_hgs_bridge_build -j

# 3. Build Rust PyO3 extension + install Python package & `np-opt` CLI entrypoint
python3 -m venv .venv
source .venv/bin/activate
pip install "maturin>=1.7,<2.0" numpy z3-solver
CARGO_TARGET_DIR=/tmp/np_opt_cargo_target RUSTFLAGS="-C target-cpu=native" \
  maturin develop --release
```

### Linux (`x86_64` / `aarch64`) & Windows (via WSL2 — Ubuntu)

`kissat-hybrid` uses a POSIX build (`./configure` + `make`). On Windows, run inside **WSL2 (Ubuntu)** (`wsl --install -d Ubuntu`) using the exact Linux build commands below (CI-verified on `ubuntu-latest` and `macos-latest`):

```bash
# 1. Build static Kissat-Hybrid library
(cd vendor/kissat-hybrid && ./configure --compact -fPIC && make -C build -j libkissat.a kissat)

# 2. Build C++17 sparse HGS-CVRP shared bridge (build/hgs-cvrp/libhgs_bridge.so)
cmake -S cpp_bridge -B /tmp/np_opt_hgs_bridge_build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/np_opt_hgs_bridge_build -j

# 3. Build Rust PyO3 extension + install Python package & `np-opt` CLI entrypoint
python3 -m venv .venv
source .venv/bin/activate
pip install "maturin>=1.7,<2.0" numpy z3-solver
RUSTFLAGS="-C target-cpu=native" maturin develop --release
```

> **Note:** If `np_opt_core` is already built, you can install the pure-Python metadata and CLI wrapper with `pip install -e . --no-build-isolation --no-deps`.

---

## CLI Usage (`np-opt` / `python -m np_opt`)

### SAT (DIMACS `.cnf` / `.cnf.gz` — Exit Codes `10` SAT / `20` UNSAT / `0` UNKNOWN)

```bash
# Auto-detect physical P-cores (--threads 0) and emit standard s/v lines
np-opt sat instance.cnf --time 5.0 --threads 0 --seed 42

# Emit & formally certify an ASCII DRAT proof for UNSAT (works at any n_vars; sets units_shared=0)
np-opt sat unsat.cnf --proof proof.drat --time 5.0 --threads 0

# Machine-readable JSON telemetry (preserves 10 / 20 / 0 exit codes)
python -m np_opt sat instance.cnf --time 5.0 --threads 1 --json
```

### CVRP (CVRPLIB `.vrp` — `Route #k` + `Cost` Output)

```bash
# Unified zero-regression Rust MERA + persistent C++17 HGS-CVRP session pipeline (default)
np-opt cvrp X-n1001-k43.vrp --time 1.0 --threads 0

# Pure Rust MERA + Gauge Shifting Sectors + Quorum Backbone + 6D PIMC
np-opt cvrp X-n1001-k43.vrp --time 1.0 --threads 0 --engine rust

# Rust MERA + Physarum CSR -> GIL-free multi-core C++17 HGS-CVRP sparse bridge
np-opt cvrp X-n1001-k43.vrp --time 1.0 --threads 0 --engine hgs --json
```

### TSP (TSPLIB `.tsp` or `.vrp` `NODE_COORD_SECTION` — `TOUR_SECTION` Output)

```bash
np-opt tsp problem.tsp --time 1.0 --threads 0 --seed 42
np-opt tsp problem.tsp --time 1.0 --threads 1 --json
```

---

## Python API Quickstart

```python
from np_opt.io.dimacs import read_dimacs
from np_opt.io.tsplib_io import read_tsp
from np_opt.io.vrplib_io import read_vrp
from np_opt.puzzles.hybrid_runner import solve_sat_hybrid, solve_tsp_hybrid
from np_opt.puzzles.unified_cvrp_runner import solve_cvrp_unified

# SAT with native Rust 2WL DRAT proof certification on UNSAT
sat_res = solve_sat_hybrid(
    read_dimacs("instance.cnf"), time_limit_s=5.0, n_threads=0, drat_proof_path="proof.drat"
)
print(sat_res.status, sat_res.valid, sat_res.proof_status, sat_res.wall_time_s)

# CVRP (+mera_unified: Rust MERA/CSR + persistent C++17 HGS-CVRP session)
cvrp_res = solve_cvrp_unified(read_vrp("X-n1001-k43.vrp"), time_limit_s=1.0, n_threads=0)
print(cvrp_res.objective, cvrp_res.valid, cvrp_res.metadata["n_routes"])

# TSP (sparse CSR + EAX + LKH-style local search)
tsp_res = solve_tsp_hybrid(read_tsp("eil51.tsp"), time_limit_s=0.5, seed=42)
print(tsp_res.objective, tsp_res.valid, tsp_res.proof_status)
```

---

## Native C / C++17 Bridges & Architecture

- **`vendor/kissat-hybrid/` (C, IPASIR-linked):** Statically linked into `np_opt_core` via `rust_core/src/kissat_bridge.rs`. Adds dynamic Knee-Point LBD governance (`reduce.c`), top-64 active-core Kuramoto XY rephasing, and lock-free `UnitClauseRing` sharing (`rust_core/src/sat_unit_ring.rs`, auto-disabled under `--proof` so DRAT proofs remain self-contained).
- **`cpp_bridge/` + `vendor/hgs-cvrp-sparse/` (C++17 shared library):** `hgs_bridge.cpp` and `hgs_session.cpp` expose a GIL-free C ABI (`src/np_opt/puzzles/hgs_session_ffi.py`) for persistent HGS-CVRP sessions with on-the-fly `dist(i,j)` (zero $O(N^2)$ matrix at `N >= 800`), CSR neighborhoods, and direct `chromR` route partition injection.
- **Rust DRAT Verifier (`rust_core/src/drat_verifier.rs`):** 128-line zero-dependency 2-watched-literal RUP+RAT checker with reusable trail buffers, invoked automatically whenever `--proof` is passed.
- **Optional Environment Overrides:** `NP_OPT_HGS_BIN`, `NP_OPT_KISSAT_BIN`, and `NP_OPT_CVRP_DIR` override baseline binary/instance discovery paths in benchmarks and smoke tests.
