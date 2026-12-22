# `np-opt` — Verified Hybrid Core for NP-Hard Optimization (SAT / CVRP / TSP)

[![CI](https://github.com/grizlizora/np-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/grizlizora/np-opt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v0.1.0-blue.svg)](https://github.com/grizlizora/np-opt/tree/v0.1.0)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Rust](https://img.shields.io/badge/Rust-PyO3%20%2B%20Rayon-DEA584?logo=rust&logoColor=black)](rust_core/Cargo.toml)
[![Z3 Proofs](https://img.shields.io/badge/Z3%20SMT--LIB2-4%2F4%20unsat-brightgreen.svg)](formal/np_opt_invariants.smt2)

**TL;DR:** `np-opt` is an MIT-licensed hybrid Rust (`PyO3` + `rayon`), C (`kissat-hybrid`), and C++17 (`hgs-cvrp-sparse`) solver for SAT, CVRP, and TSP under tight anytime CPU budgets (`0.5–5s`). For large routing (`N >= 800`), it replaces $O(N^2)$ distance matrices with L1-friendly sparse CSR neighborhoods and on-the-fly `dist(i,j)`, while every returned solution is independently audited from scratch by zero-trust FP64/integer route oracles or a built-in zero-dependency Rust 2WL DRAT (RUP + RAT) proof verifier.

![np-opt Zero-Matrix CVRP & SATLIB Benchmarks](docs/assets/np-opt-cvrp.gif)

---

## Documentation Index

| Document | Purpose |
|---|---|
| [VERIFY.md](VERIFY.md) | Step-by-step `< 60s` skeptic verification, DRAT proof checks, `--offline` mode, and Z3/Rust/Python gates |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Full CVRPLIB, SATLIB, TSPLIB95, and synthetic scale tables, hardware specs, and caveats |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | Build & install (macOS, Linux, WSL2), CLI (`np-opt sat/cvrp/tsp`), Python API, and C/C++17 bridges |
| [docs/FAQ.md](docs/FAQ.md) | High-intent technical FAQ covering benchmarks, DRAT certification, and input format limits |
| [llms.txt](llms.txt) | Concise machine-readable index of verified metrics, artifacts, and scope boundaries |
| [formal/np_opt_invariants.smt2](formal/np_opt_invariants.smt2) | 4 universal Z3 SMT-LIB2 proofs (`4/4 unsat`) paired with 4 negative-mutant `sat` checks |

---

## Architecture

```text
Input (.vrp / .tsp / .cnf / .cnf.gz)
  │
  ├── Routing (CVRP / TSP) ──► Rust MERA / Polar Coarsening + Sparse CSR
  │                              ◄── exact chromR elite exchange ──► Persistent C++17 hgs-cvrp-sparse
  │
  └── SAT (DIMACS CNF)     ──► Native IPASIR kissat-hybrid + Rayon Portfolio (UnitClauseRing; 0 under --proof)
                                 │
                                 ▼
                Zero-Trust FP64/Int Route Oracle  |  Built-in Rust 2WL DRAT Verifier (RUP + RAT)
                                 │
                                 ▼
              Verified Output (CVRP_VERIFIED / TSP_VERIFIED / SAT_VERIFIED / UNSAT_CERTIFIED_DRAT_NATIVE)
```

- **Zero-Matrix L1-Cache Routing (`N >= 800`):** Replaces $O(N^2)$ distance tables with a 2D KD-tree + Held-Karp $\alpha$-nearness + Physarum sparse CSR and on-the-fly `dist(i,j)` in `cpp_bridge/hgs_session.cpp`.
- **Bidirectional Rust $\leftrightarrow$ C++17 CVRP Exchange:** Rust MERA V-cycle + polar sectors run alongside persistent C++17 `hgs-cvrp-sparse` sessions, injecting exact `chromR` route partitions under a zero-regression guard.
- **Native IPASIR SAT Portfolio:** Statically linked `kissat-hybrid` with Rayon multi-core search (`detect_pcores_rust()`), automatically setting `units_shared=0` whenever `--proof` is enabled so DRAT proofs stay self-contained.
- **Zero-Trust Verification Layer:** No solver output is trusted by default — every tour, route set, SAT model, and UNSAT DRAT proof is checked from raw problem coordinates/clauses before returning.

---

## 1-Command Verification (`< 60s`)

On any clean clone, run the 5-mutation oracle canary and verify 10 official `CVRPLIB X-series`, 20 `SATLIB 250` (`10/10` native Rust DRAT UNSAT), and 5 `TSPLIB95` instances:

```bash
python scripts/verify_external.py --cvrp-time 1.0 --json-out runs/external_benchmarks.jsonl
python scripts/verify_external.py --sequential-sat   # isolated-core SATLIB timing
python scripts/verify_external.py --offline          # fail-closed air-gapped CI check (MISSING_DATA)
```

See [VERIFY.md](VERIFY.md) for the complete formal/fuzz gate checklist and [docs/INTEGRATION.md](docs/INTEGRATION.md) for build steps.

---

## Verified Highlights (Apple M3 Pro, Zero Post-Hoc Offsets)

All external runs use `zero_posthoc_offset=True`, isolated sequential execution, and 100% zero-trust certification. Same-core (`1t vs 1t`) and same-wall-clock (`5t vs 1t`) results are reported separately. Full per-instance tables live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Benchmark Suite | Baseline (`1t`) | `np-opt` Same-Core (`1t vs 1t`) | `np-opt` Same-Wall-Clock (`5t vs 1t`) | Verification / Log |
|---|---|---|---|---|
| **CVRPLIB X-10** (`10` official, `1.0s`) | `HGS-CVRP`: `+2.30%` BKS gap | **`+1.64%`** (`-0.63%` vs HGS, `6/10`, all `N >= 303`) | **`+1.44%`** (`-0.82%`, `9/10`, beats HGS on `X-n153-k22`) | `30/30 CVRP_VERIFIED` ([log](runs/external_benchmarks.jsonl)) |
| **SATLIB `uf250`** (`10` SAT, `n=250`) | `Kissat`: `0.365s` mean | **`0.226s`** (**`1.62×`**) | **`0.049s`** (**`7.44×`**) | `10/10 SAT_VERIFIED` ([log](runs/external_benchmarks.jsonl)) |
| **SATLIB `uuf250`** (`10` UNSAT, `n=250`) | `Kissat`: `2.447s` mean | `2.512s` *(+live DRAT, `+2.6%`)* | **`2.304s`** *(`1.06×`)* | `10/10 UNSAT_CERTIFIED_DRAT_NATIVE` ([log](runs/external_benchmarks.jsonl)) |
| **TSPLIB95** (`5` official, `0.5s`) | Exact Optima (`BKS`) | **`+0.20%`** mean gap (`0.00%` on `eil51`/`berlin52`/`kroA100`, `0.61%` `pcb442`) | — *(1t suite)* | `5/5 TSP_VERIFIED` ([log](runs/external_benchmarks.jsonl)) |
| **Synthetic CVRP** (`N=2k..5k`, `2–3s`) | `HGS-CVRP`: `140k–237k` | `-0.57%` to `-2.27%` vs HGS | **`-1.29%`** to **`-2.55%`** vs HGS | `CVRP_VERIFIED` ([log](runs/scale_cvrp.jsonl)) |
| **Synthetic 3-SAT** (`n=400..425`, `5s`) | `Kissat`: `4/5` (`n=400`), `3/3` (`n=425`) | `4/5` (`n=400`, trails `1t`), **`1.99×`** (`n=425`) | **`5/5` (`10.66×`)**, **`3/3` (`5.47×`)** | `SAT_VERIFIED` ([n400](runs/sat_planted_n400.jsonl), [n425](runs/sat_planted_n425.jsonl)) |
| **Formal & Automated Gates** | — | `4/4` Z3 `unsat` + `4/4` negative mutants `sat` | `58/58` pytest + `5/5` Rust PBT + `0` clippy/mypy/ruff errors | [np_opt_invariants.smt2](formal/np_opt_invariants.smt2) |

---

## Honest Scope & Limitations

- **Small CVRP (`N <= 251`):** On small instances where dense distance matrices already fit in L1/L2 cache, single-threaded `1t` trails stock `HGS-CVRP` slightly (`+0.01%` to `+0.40%`), and `5t` trails slightly on `X-n251-k28` (`+0.19%`), though `5t` now beats stock `HGS-CVRP` on `X-n153-k22` (`-0.16%`).
- **Random Phase-Transition UNSAT (`uuf250-1065`):** CDCL resolution proofs do not scale linearly across threads (`2.304s` on `5t` vs `2.447s` on `1t` stock `Kissat`), and live ASCII DRAT logging adds `+2.6%` on `1t` (`units_shared=0` under `--proof`).
- **Supported Formats:** Routing supports `EUC_2D` and `EXACT_2D` with single depot `1` (raises `ValueError` on `EXPLICIT`, `GEO`, `ATT`, `CEIL_2D`, or non-`1` depots). SAT supports DIMACS `.cnf` and `.cnf.gz`.
- **Platform & Hardware:** CPU-only (no GPU). CI is verified on `ubuntu-latest` and `macos-latest`; Windows is supported via **WSL2 (Ubuntu)** due to `kissat-hybrid`'s POSIX build. Full 400-instance `5000s` SAT Competition tracks are outside laptop CI scope.

---

## Design Inspirations & Mathematical Lineage

- **Sparse HGS-CVRP & Neighborhood Geometry:** Extends Thibaut Vidal's `HGS-CVRP` (`SWAP*` / `ThreeBestInsert`) with on-the-fly Euclidean distances, 2D KD-tree + Held-Karp 1-Tree $\alpha$-nearness, and Physarum-weighted CSR sparsification to avoid $O(N^2)$ memory bottlenecks at `N >= 800`.
- **Multiscale MERA Coarsening & PIMC Co-Search:** Adapts hierarchical MERA V-cycle coarsening, polar Lattice Gauge Shifting sectors, Quorum Backbone locks, and 6D Path-Integral Monte Carlo (`Regret-2` ruin-and-recreate) in Rust to generate diverse warm starts and exchange exact `chromR` partitions with persistent C++17 HGS sessions.
- **Allostatic CDCL Governance:** Extends Armin Biere's `Kissat` (`vendor/kissat-hybrid/src/reduce.c`) with dynamic Knee-Point LBD clause-database governance, top-64 active-core Kuramoto XY phase rephasing, and a lock-free `UnitClauseRing` for parallel SAT portfolios.
- **Zero-Trust Clausal & Formal Verification:** Implements Wetzler/Heule/Hunt's DRAT (RUP + RAT) semantics in a 128-line zero-dependency Rust 2WL checker (`rust_core/src/drat_verifier.rs`), backed by 4 universal Z3 SMT-LIB2 proofs and 4 negative-mutant non-vacuity checks.

---

## References & Primary Literature

Built on MIT-licensed upstream `Kissat` (A. Biere et al.) and `HGS-CVRP` (T. Vidal, *Comput. Oper. Res.* 2022), evaluated on `CVRPLIB` (Uchoa et al. 2017), `SATLIB` (Hoos & Stützle 2000), and `TSPLIB95` (Reinelt 1991), and verified against the `DRAT` standard (Wetzler, Heule & Hunt, *SAT* 2014). Full citations are listed in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#references--primary-literature).

Released under the [MIT License](LICENSE). Cite via [`CITATION.cff`](CITATION.cff) or [`codemeta.json`](codemeta.json).
