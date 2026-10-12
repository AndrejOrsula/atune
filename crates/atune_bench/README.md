# atune_bench

Internal benchmark tooling (`publish = false`), not part of the public API.
It drives the real atune samplers and schedulers; it does not reimplement them.

<a id="the-self-contained-oracle-runs-in-the-normal-test-gate"></a>

## In-repository oracles

`cargo test --locked -p atune_bench` runs the self-contained regression and
per-algorithm oracles. The regression test checks determinism, established
quality orderings for `Random`, `Sobol`/`Qmc`, and `Tpe`, and a pinned TPE
baseline. The other integration tests each check one sampler or scheduler
claim, including its relevant ablation. `tests/open_range.rs` checks the
diagnose/widen/warm-start workflow; `tests/calibration.rs` checks pressure
thresholds. Problem definitions and harnesses live under `src/`.

Print the standard sampler curves and gap-to-optimum table with:

```console
cargo run --locked -p atune_bench --bin atune-bench -- [budget] [seeds]
```

Regenerate the TPE baseline only after an intentional TPE change; review the
resulting `tests/goldens/tpe_baseline.json` diff:

```console
ATUNE_BENCH_BLESS=1 cargo test --locked -p atune_bench --test regression
```

## The kurobako solver adapter (`atune-solver`)

`atune-solver` implements kurobako's newline-delimited JSON solver protocol.
Build it with `cargo build --locked --release -p atune_bench --bin atune-solver`;
the [`kurobako` module docs](src/kurobako.rs) define protocol translation,
capabilities, and live-verification limits. Captured inbound traffic is replayed
by `tests/kurobako_wire.rs`; `tests/solver_cli.rs` covers CLI framing.

The relevant flags are:

- `--sampler <random|sobol|qmc|tpe|gp|cmaes|auto>` (default `tpe`; `qmc` is a
  `sobol` alias).
- `--budget <trials>` (default 100). kurobako does not send a budget to a
  solver. Repeat the study budget here when using `auto`, whose picker depends
  on it; this flag is inert for other samplers.
- Repeatable `--opt-in <setting>` enables an off-by-default sampler setting
  per run. Supported settings and incompatible combinations are
  validated by the adapter; settings are recorded in the solver spec.
- `--gp-cost-budget <units>` sets the `auto` sampler's GP cost budget; the
  default binds only after about 256 completed trials.

CARBS is not an arm: kurobako problems cannot express its required cost
objective. `auto` may choose finite `Grid`; after it exhausts the space, the
adapter uses uniform `Random` for the rest of that study because kurobako has
no normal exhaustion reply. Such scores are mixtures, and the switch is logged
to stderr. The adapter does not advertise concurrency, conditionals,
multi-objective, or multi-step/pruning support.

For a basic live run, with kurobako installed:

```console
TARGET=$(cargo metadata --locked --format-version 1 --no-deps \
  | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')
SOLVER=$(kurobako solver --name atune-tpe command -- \
  "$TARGET/release/atune-solver" --sampler tpe)
ACKLEY=$(kurobako problem sigopt --dim 2 ackley)
kurobako studies --solvers "$SOLVER" "$(kurobako solver random)" \
  --problems "$ACKLEY" --budget 40 --repeats 3 --seed 7 \
  | kurobako run --quiet > result.json
cat result.json | kurobako report
```

The [`bench/` suite](bench/README.md) runs the full atune/Optuna comparison
matrix and documents its artifacts and reproduction.

## Storage ask/tell overhead (`atune-overhead`)

The `Random` arm measures real `Study` ask/suggest/tell bookkeeping with a
constant objective across memory, journal, and SQLite storage. Each
count/backend/repeat uses fresh owned storage. Run the 10³/10⁴/10⁵ scale case
from the workspace root:

```sh
cargo run --locked --release -p atune_bench --bin atune-overhead -- --trials 1000,10000,100000 --backends mem,journal,sqlite --seed 20261010 --repeats 3 --out target/benchmark-work/atune-overhead.json
```

The default `overhead` feature enables `system` and SQLite. The pinned Python
references and shared JSON protocol are documented in the
[bench README](bench/README.md#storage-overhead-references); Python timings
include binding/runtime cost, Rust timings do not.

### TPE per-ask scale arm

`--sampler tpe` uses default TPE and objective `x²`; it measures ask/suggest/
tell with a growing history. Its protocol is
`tpe-ask-suggest-tell-square-v1`; there is no Python reference. Small memory
smoke coverage is part of the normal test suite.

```sh
cargo run --locked --release -p atune_bench --bin atune-overhead -- --sampler tpe --trials 1000,10000,100000 --backends mem --seed 20261010 --repeats 3 --out target/atune-tpe-overhead.json
```

## Multi-objective measurement harness (`atune-mo-suite`)

This is a measurement harness, not a gate: it runs paired problem/arm/seed
cells, reports hypervolume, convergence, IGD and paired comparisons, and does
not commit verdicts. Default problems cover continuous ZDT and DTLZ families;
default arms are `random,tpe,tpe-hssp,nsga2,nsga3`.

```sh
cargo run --release -p atune_bench --bin atune-mo-suite -- --problems zdt1,zdt2,dtlz2:12 --arms random,tpe-hssp,nsga2 \
  --evaluations 200 --seeds 20260725,20 --population 16 --jobs 8 --out target/benchmark-work/atune-mo-suite.json
```

Use `NAME:DIM` to override a dimension. Output schema and metric definitions
are in `src/bin/atune_mo_suite.rs` and `src/nsga2_bench.rs`.
