# atune_bench

Benchmark tools for atune; not a public API. They run atune's samplers and
schedulers.

<a id="the-self-contained-oracle-runs-in-the-normal-test-gate"></a>
<a id="in-repository-oracles"></a>
<a id="in-repository-checks"></a>

## In-repository tests

`cargo test --locked -p atune_bench` runs regression and algorithm tests.
See the [contributor guide](../../docs/project/contributing.md#checks) for
all repository checks.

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
Protocol limits are in the [`kurobako` module docs](src/kurobako.rs).

The relevant flags are:

- `--sampler <random|sobol|qmc|tpe|gp|cmaes|auto>` (default `tpe`; `qmc` is a
  `sobol` alias).
- `--budget <trials>` (default 100). kurobako does not send a budget to a
  solver. Repeat the study budget here when using `auto`, whose picker depends
  on it; this flag is inert for other samplers.
- Repeatable `--opt-in <setting>` enables an off-by-default sampler setting:
  `scramble` and `halton` for QMC, `ard` and `mixed-space`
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

The `Random` sampler measures ask/suggest/tell with a constant objective on
memory, journal, and SQLite, using fresh storage for each case. The large
journal case sets benchmark-only byte and entry limits. Production defaults do
not change.
Run from the workspace root:

```sh
cargo run --locked --release -p atune_bench --bin atune-overhead -- --trials 1000,10000,100000 --backends mem,journal,sqlite --seed 20261010 --repeats 3 --out atune-overhead.json
```

The default `overhead` feature enables `system` and SQLite. Python references
and the shared protocol are in the
[bench README](bench/README.md#storage-overhead-references); Python timings
include binding/runtime cost, Rust timings do not.

<a id="tpe-per-ask-scale-arm"></a>

### TPE ask cost

`--sampler tpe` measures univariate TPE ask/suggest/tell on objective `x²` as
history grows. It does not measure the current multivariate default. Protocol:
`tpe-ask-suggest-tell-square-v1`; there is no Python reference.

```sh
cargo run --locked --release -p atune_bench --bin atune-overhead -- --sampler tpe --trials 1000,10000,100000 --backends mem --seed 20261010 --repeats 3 --out atune-tpe-overhead.json
```

<a id="multi-objective-measurement-harness-atune-mo-suite"></a>

## Multi-objective comparisons (`atune-mo-suite`)

The command compares sampler configurations on the same problems and seeds. It
reports hypervolume, convergence, IGD, and paired comparisons without ranking
the methods.
By default it uses ZDT and DTLZ problems with `random,tpe,tpe-hssp,nsga2,nsga3`.

```sh
cargo run --release -p atune_bench --bin atune-mo-suite -- --problems zdt1,zdt2,dtlz2:12 --arms random,tpe-hssp,nsga2 \
  --evaluations 200 --seeds 20260725,20 --population 16 --jobs 8 --out atune-mo-suite.json
```

Use `NAME:DIM` to override a dimension.
