# Skeptic Verification Guide (`< 60s`)

This guide lets any practitioner independently verify `np-opt` (`v0.1.0`) from scratch on a CPU without trusting pre-recorded tables or synthetic fixtures.

All commands assume your working directory is `np_opt/` with the build completed (see [docs/INTEGRATION.md](docs/INTEGRATION.md)).

---

## 1. One-Command External Benchmark Verification (`< 60s`)

Downloads and caches 10 official `CVRPLIB X-series`, 20 `SATLIB 250` (`10 uf250` SAT + `10 uuf250` UNSAT), and 5 `TSPLIB95` instances, runs a **5-mutation oracle canary** first (4 corrupted CVRP routes + 1 forged DRAT proof — exits `1` if any slip through), and independently audits every returned solution:

```bash
python scripts/verify_external.py --cvrp-time 1.0 --json-out runs/external_benchmarks.jsonl
```

Expected statuses: `30/30 CVRP_VERIFIED`, `10/10 SAT_VERIFIED`, `10/10 UNSAT_CERTIFIED_DRAT_NATIVE`, `5/5 TSP_VERIFIED`, exit code `0`.

### Strict Isolated-Core SATLIB Timing (`1t vs 1t` and `5t vs 1t`)

To prevent concurrent threads from skewing wall-clock timings during UNSAT certification, run SATLIB strictly sequentially:

```bash
python scripts/verify_external.py --sequential-sat
```

### Air-Gapped / Offline CI Mode (Fail-Closed)

Never hits the network and never substitutes synthetic data — runs the 5-mutation oracle canary, verifies any cached suites, and explicitly records `MISSING_DATA` for uncached suites:

```bash
python scripts/verify_external.py --offline
```

---

## 2. Native Rust 2WL DRAT Proof Verification (UNSAT)

Verify that `np-opt` emits a real ASCII DRAT certificate and audits it with the built-in zero-dependency Rust 2-watched-literal RUP+RAT checker (`rust_core/src/drat_verifier.rs`, `units_shared=0` under `--proof`):

```bash
np-opt sat vendor/kissat-hybrid/test/cnf/ph6.cnf --proof /tmp/ph6.drat --time 5.0 --threads 0
echo "SAT Competition exit code: $? (expected 20 for UNSAT)"
```

---

## 3. Fast CVRP Regression Gate (`< 10s`)

Checks the two hardest CVRP anchor instances (`X-n1001-k43` at `1.0s` and `cvrp_syn_n5000_3s` at `3.0s`) with strict cost, wall-clock, and `CVRP_VERIFIED` assertions:

```bash
python scripts/cvrp_fast_gate.py
```

---

## 4. Formal Z3 Proofs, Negative Mutants, Fuzzing & Static Gates

```bash
# 4 universal Z3 SMT-LIB2 proofs (must print exactly 4x "unsat")
z3 -smt2 formal/np_opt_invariants.smt2

# Full Python suite (58 tests: 4 Z3 negative mutants returning sat, 200x DRAT fuzz,
# 200x CVRP oracle fuzz, 1000x EUC_2D rounding parity, dependency purity, --offline gate)
.venv/bin/pytest -q

# Native Rust property-based tests (1,024+ cases) & zero-warning clippy
(cd rust_core && PYO3_PYTHON="$(pwd)/../.venv/bin/python" CARGO_TARGET_DIR=/tmp/np_opt_cargo_target \
  cargo test --offline --tests && \
 PYO3_PYTHON="$(pwd)/../.venv/bin/python" CARGO_TARGET_DIR=/tmp/np_opt_cargo_target \
  cargo clippy --offline --all-targets -- -D warnings)

# Lint & strict static typing
.venv/bin/ruff check --no-cache src tests scripts
.venv/bin/mypy --strict src tests
```
