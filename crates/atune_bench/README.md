# atune_bench

Unpublished benchmark tooling, not a public API. It runs the real atune
samplers and schedulers.

<a id="the-self-contained-oracle-runs-in-the-normal-test-gate"></a>

## In-repository oracles

`cargo test --locked -p atune_bench` runs deterministic regression,
per-algorithm, open-range, and calibration oracles. Problem definitions and
harnesses live under `src/`.

Print the standard sampler curves and gap-to-optimum table with:

```console
cargo run --locked -p atune_bench --bin atune-bench -- [budget] [seeds]
```

Regenerate the TPE baseline only after an intentional TPE change, then review
`tests/goldens/tpe_baseline.json`:

```console
ATUNE_BENCH_BLESS=1 cargo test --locked -p atune_bench --test regression
```

## The kurobako solver adapter (`atune-solver`)

`atune-solver` implements kurobako's newline-delimited JSON protocol. Build it
with `cargo build --locked --release -p atune_bench --bin atune-solver`.
Protocol limits are in [`kurobako` module docs](src/kurobako.rs); captured
traffic and CLI framing are tested by `tests/kurobako_wire.rs` and
`tests/solver_cli.rs`.

The relevant flags are:

- `--sampler <random|sobol|qmc|tpe|gp|cmaes|auto>` (default `tpe`; `qmc` is a
  `sobol` alias).
- `--budget <trials>` (default 100). kurobako does not send a budget to a
  solver. Repeat the study budget here when using `auto`, whose picker depends
  on it; this flag is inert for other samplers.
- Repeatable `--opt-in <setting>` enables an off-by-default sampler setting
  — `scramble` and `halton` for QMC, `ard` and `mixed-space`
  for GP, `active`, `separable`, and `margin` for CMA-ES, and `gp-cost-budget`
  for `auto`. Naming a setting that is already on by default is accepted as a
  no-op.
- Repeatable `--opt-out <setting>` disables an on-by-default setting,
  restoring that part of the sampler's earlier default: TPE's `log-scoring`,
  `multivariate`, `discrete-kernels`, `linear-split`, `optuna-bandwidth`, and
  `sharpening`; QMC's `schema-order` (declared-order dimensions; off maps them
  in sorted name order); GP's `optuna-search` (ten-trial independent startup
  and 2048-point Sobol/L-BFGS acquisition search; off is the QMC warmup and
  random-candidate search); and CMA-ES's `optuna-init` (Optuna's startup and
  initialization). The adapter validates settings, refuses one given to both
  flags and incompatible combinations, and records opt-ins and opt-outs in the
  solver spec.
- `--gp-cost-budget <units>` sets the `auto` sampler's GP cost budget; the
  default binds only after about 256 completed trials.

CARBS is unavailable because kurobako cannot express its cost objective. If
`auto` exhausts a finite `Grid`, the adapter uses uniform `Random` for remaining
trials (kurobako has no exhaustion reply) and logs the switch to stderr. It
does not advertise concurrency, conditionals, multi-objective, or pruning.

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

The [`bench/` suite](bench/README.md) documents the atune/Optuna comparison and
its reproduction.

## Storage ask/tell overhead (`atune-overhead`)

The `Random` arm measures ask/suggest/tell with a constant objective on memory,
journal, and SQLite, using fresh storage for each case. The large journal arm
sets benchmark-only byte and entry limits; production defaults do not change.
Run from the workspace root:

```sh
cargo run --locked --release -p atune_bench --bin atune-overhead -- --trials 1000,10000,100000 --backends mem,journal,sqlite --seed 20261010 --repeats 3 --out target/benchmark-work/atune-overhead.json
```

The default `overhead` feature enables `system` and SQLite. Python references
and the shared protocol are in the
[bench README](bench/README.md#storage-overhead-references); Python timings
include binding/runtime cost, Rust timings do not.

### TPE per-ask scale arm

`--sampler tpe` measures univariate TPE ask/suggest/tell on objective `x²` as
history grows. It does not measure the current multivariate default. Protocol:
`tpe-ask-suggest-tell-square-v1`; there is no Python reference. Small memory
smoke coverage is part of the normal test suite.

```sh
cargo run --locked --release -p atune_bench --bin atune-overhead -- --sampler tpe --trials 1000,10000,100000 --backends mem --seed 20261010 --repeats 3 --out target/atune-tpe-overhead.json
```

## Multi-objective measurement harness (`atune-mo-suite`)

This measurement harness runs paired problem/arm/seed cells and reports
hypervolume, convergence, IGD, and paired comparisons; it does not set
verdicts. Defaults cover ZDT and DTLZ problems with
`random,tpe,tpe-hssp,nsga2,nsga3` arms.

```sh
cargo run --release -p atune_bench --bin atune-mo-suite -- --problems zdt1,zdt2,dtlz2:12 --arms random,tpe-hssp,nsga2 \
  --evaluations 200 --seeds 20260725,20 --population 16 --jobs 8 --out target/benchmark-work/atune-mo-suite.json
```

Use `NAME:DIM` to override a dimension. Output schema and metric definitions
are in `src/nsga2_bench/mo_report.rs` and `src/nsga2_bench/mo_problem.rs`.
