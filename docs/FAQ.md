# Frequently Asked Questions (`np-opt` v0.1.0)

## 1. What is `np-opt` and what problems does it solve?

`np-opt` is an MIT-licensed hybrid combinatorial optimization library and CLI for Boolean Satisfiability (SAT), Capacitated Vehicle Routing (CVRP), and the Traveling Salesman Problem (TSP). It pairs a Rust (`PyO3` + `rayon`) core with native IPASIR-linked C `kissat-hybrid` and a C++17 sparse `hgs-cvrp-sparse` bridge. Every returned solution is audited from scratch by independent zero-trust oracles before acceptance.

## 2. How do I run the external benchmark verification locally?

After building `libkissat.a`, `libhgs_bridge`, and `np_opt_core` (see [INTEGRATION.md](INTEGRATION.md)), run one command on any CPU in under 60 seconds (full checklist in [VERIFY.md](../VERIFY.md)):

```bash
python scripts/verify_external.py --cvrp-time 1.0
```

It automatically downloads and caches 10 official `CVRPLIB` `X-n*` instances, 20 `SATLIB` (`uf250` + `uuf250`) instances, and 5 `TSPLIB95` instances, runs a 5-mutation oracle canary first, and verifies every output (`CVRP_VERIFIED`, `SAT_VERIFIED`, `UNSAT_CERTIFIED_DRAT_NATIVE`, `TSP_VERIFIED`). Pass `--offline` for air-gapped CI runs (`MISSING_DATA` fail-closed mode).

## 3. How does `np-opt` compare to stock `HGS-CVRP` on CVRPLIB?

Across 10 official `CVRPLIB` `X-n*` instances (`X-n101-k25` through `X-n1001-k43`) under a `1.0s` anytime budget on an Apple M3 Pro (`runs/external_benchmarks.jsonl`, full table in [BENCHMARKS.md](BENCHMARKS.md)), stock `HGS-CVRP` (`1t`) averages `+2.30%` gap to official BKS. `np-opt` (`+mera_unified`) reaches `+1.64%` mean gap on the same 1 core (`-0.63%` vs HGS, winning all `N >= 303`) and `+1.44%` on 5 P-cores (`-0.82%`, beating/tying `9/10` including `X-n153-k22` at `-0.16%`). On small instances (`N <= 251`), stock `HGS-CVRP` remains slightly ahead on `1t` (`+0.01%` to `+0.40%`) and on `X-n251-k28` `5t` (`+0.19%`).

## 4. How does `np-opt` compare to stock `Kissat`, and how are UNSAT results verified?

On 10 official `SATLIB uf250-1065` SAT instances (`runs/external_benchmarks.jsonl`), `np-opt` averages `0.226s` on `1t` (`1.62x` faster than stock `Kissat` at `0.365s`) and `0.049s` on `5t` (`7.44x`). For `UNSAT`, pass `--proof proof.drat` to emit an ASCII DRAT certificate checked by a built-in zero-dependency Rust 2-watched-literal RUP+RAT verifier:

```bash
np-opt sat unsat.cnf --proof proof.drat --time 5.0 --threads 0
```

On 10 official `SATLIB uuf250-1065` UNSAT instances (`n = 250`), `1t` certifies `10/10 UNSAT_CERTIFIED_DRAT_NATIVE` at `2.512s` mean (`+2.6%` overhead vs uncertified `Kissat` at `2.447s`). When `--proof` is enabled in parallel mode, inter-worker unit sharing turns off (`units_shared=0`) so the winning proof stays self-contained.

## 5. How well does the TSP engine perform on TSPLIB95?

On 5 official `TSPLIB95` instances (`eil51`, `berlin52`, `kroA100`, `lin318`, `pcb442`) with a `0.5s` single-thread budget (`runs/external_benchmarks.jsonl`, see [BENCHMARKS.md](BENCHMARKS.md)), `np-opt` achieves `5/5 TSP_VERIFIED` and `+0.20%` mean gap to exact optimum (`0.00%` on `eil51`, `berlin52`, `kroA100`; `0.40%` on `lin318`; `0.61%` on `pcb442`). Run it via:

```bash
np-opt tsp problem.tsp --time 1.0 --threads 0 --seed 42
```

## 6. What formal verification and fuzz testing guarantees exist?

`np-opt` ships 4 universal Z3 SMT-LIB2 proofs in [formal/np_opt_invariants.smt2](../formal/np_opt_invariants.smt2) (`z3 -smt2 formal/np_opt_invariants.smt2` returns `4/4 unsat`, paired with 4 negative-mutant `sat` non-vacuity checks), 5 native Rust property-based test suites (`cargo test --offline --tests`), and `58/58` Python pytest tests including 200-mutation DRAT verifier fuzzing (`0` false positives), 200-mutation CVRP oracle fuzzing (`100%` rejection), and 1,000-pair `EUC_2D` rounding parity checks.

## 7. What input formats and limits should I know before using `np-opt`?

- **SAT:** Supports standard DIMACS `.cnf` and gzipped `.cnf.gz` files, emitting SAT Competition exit codes (`10` SAT, `20` UNSAT, `0` UNKNOWN).
- **CVRP / TSP:** Supports `EUC_2D` and `EXACT_2D` coordinates with depot `1`, and raises `ValueError` on unsupported `EDGE_WEIGHT_TYPE` values (`EXPLICIT`, `GEO`, `ATT`, `CEIL_2D`) or non-`1` depots instead of silently computing wrong distances.
- **Hardware:** Pure CPU (Linux, macOS, and Windows via WSL2; CI tested on `ubuntu-latest` and `macos-latest`); no GPU is required.
