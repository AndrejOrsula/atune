# The kurobako benchmark suite

This internal harness drives `atune-solver` and an Optuna reference solver
through kurobako on matched synthetic problems, budgets, and seeds. It is off
the shipped crate path. Workflow outputs are candidate artifacts until
reviewed; the committed `summary.json` is the reviewed source for
`benchmark.html` and the generated tables on
[Benchmarks](../../../docs/explanation/benchmarks.md#the-kurobako-suite).

| File | Role |
|---|---|
| `run_suite.sh` | Builds solvers, assembles and preflights the matrix, runs kurobako, summarizes results |
| `optuna_solver.py` | Optuna reference solver and compatibility checks |
| `summarize.py` | Renders `summary.json` and `benchmark.html`; checks generated documentation blocks |
| `summary.json`, `benchmark.html` | Reviewed artifacts from the last accepted run |
| `oracle.json` | In-repository oracle data used by guide tables |
| `overhead.py` | Pinned Python references for the separate storage-overhead protocol |

Raw `result.json` is not committed; it is large and regenerable. The summary
contains the curves and per-repeat finals needed to redraw the page.

## Running it

The workspace reproduction recipe and committed-run provenance live on the
[Benchmarks page](../../../docs/explanation/benchmarks.md#the-kurobako-suite).
Run `run_suite.sh` as one operation so artifact labels use the versions and
metadata collected for that run. The Python reference environment uses the
hash lock `.github/release/python-benchmark-requirements.txt`:

```sh
python -m pip install --require-hashes --only-binary=:all: -r .github/release/python-benchmark-requirements.txt
```

Native kurobako is a separate executable and is not pinned by that Python lock.

The generated documentation blocks derive from `summary.json`:

```console
python3 crates/atune_bench/bench/summarize.py \
  --summary crates/atune_bench/bench/summary.json --check
python3 crates/atune_bench/bench/summarize.py \
  --summary crates/atune_bench/bench/summary.json --write
```

`--check` is read-only and verifies the summary, HTML, and marked page blocks.
`--write` regenerates them while preserving surrounding narrative. `PYTHON` is
optional; without it the run includes atune and kurobako-random, but no Optuna
comparison. `KUROBAKO_PIN` optionally asks the script to warn on a native
harness version mismatch. `ARMS_ONLY` filters arm names by shell glob, while
retaining `kurobako-random`.

### Opt-in arms (`OPTIN_ARMS=1`)

Off by default. This adds selected atune sampler configurations and Optuna
counterparts; adapter details and supported flags are in the
[crate README](../README.md#the-kurobako-solver-adapter-atune-solver). The
default arms run each sampler's defaults: multivariate TPE with discrete
kernels, log scoring, the linear split, Optuna bandwidths, and sharpening;
declaration-order Sobol; GP-EI with Optuna startup and acquisition search; and
CMA-ES with Optuna initialization. Arms that predate those defaults keep their
meaning through `--opt-out`, and the `-legacy` arms run the earlier defaults.

| atune arm | Setting | Optuna counterpart |
|---|---|---|
| `atune-tpe-legacy` | earlier default: independent TPE, every promoted setting opted out | `optuna-tpe-independent` |
| `atune-tpe-optin` | TPE log scoring, multivariate, discrete kernels only | `optuna-tpe` |
| `atune-tpe-linear` | TPE linear split only | `optuna-tpe` |
| `atune-tpe-optin-linear` | `atune-tpe-optin` plus the linear split | `optuna-tpe` |
| `atune-tpe-optuna` | `atune-tpe-optin-linear` plus Optuna bandwidths | `optuna-tpe` |
| `atune-tpe-sharpen` | `atune-tpe-optuna` plus sharpening (atune's own); the same sampler as `atune-tpe`, kept so earlier results stay comparable by name | `optuna-tpe` |
| `atune-tpe-multivariate` | TPE multivariate only | `optuna-tpe-multivariate` |
| `atune-sobol-legacy` | earlier default: Sobol with sorted-name dimensions | — (compare with `atune-sobol`) |
| `atune-sobol-scrambled` | Sobol scramble | `optuna-qmc-scrambled` |
| `atune-halton` | Halton with declaration-order dimensions | `optuna-qmc-halton` |
| `atune-gp-legacy` | earlier default: GP-EI QMC warmup and random-candidate search | — (compare with `atune-gp`) |
| `atune-gp-ard` | GP ARD with the default Optuna startup and acquisition search | `optuna-gp` |
| `atune-cmaes-legacy` | earlier default: CMA-ES without Optuna initialization | — (compare with `atune-cmaes`) |
| `atune-cmaes-active` | active CMA-ES | `optuna-cmaes` |
| `atune-cmaes-separable` | separable CMA-ES with the default Optuna initialization and resampling | `optuna-cmaes-separable` |
| `atune-cmaes-margin` | CMA-ES margin | `optuna-cmaes-margin` |
| `atune-auto-cost` | auto GP cost budget | — (compare with `atune-auto`) |

Optuna solvers are probed and skipped with a note if their required APIs or
packages are unavailable. The lock pins Optuna 4.9.0, whose default TPE is
independent; explicit TPE arms keep comparisons meaningful with Optuna 5 too.
The GP cost budget binds only after about 256 completed trials by default.

## Scope and interpretation

The suite measures samplers on kurobako's built-in synthetic single-objective
evalset problems. It includes varied continuous landscapes, all-integer and
log-uniform cases. It does not measure schedulers or multi-fidelity behavior;
the per-algorithm oracles are listed in the
[crate README](../README.md#in-repository-oracles). Multi-objective studies
are refused by kurobako for this solver.

Cross-problem aggregates use scale-free scores because objective scales differ.
Repeats pair by seed; baseline is `kurobako-random`; ties share ranks; all-tied
cells are dropped; and comparisons use only problems all arms completed. A
log-transformed problem stays in per-problem results but counts once in the
aggregate. The summarizer reads seeds and versions from run records, not CLI
flags. See `summarize.py` for the executable calculation.

Beside the paired win rates, `summarize.py` runs a two-sided seed-paired
Wilcoxon signed-rank test per problem against the baseline and `optuna-tpe`
(a port of `atune-mo-suite`'s test) and reports the promotion verdict
verdict in `benchmark.html`: an arm is promoted over an opponent only if it
loses no problem (worse at p \< 0.05) and wins at least half of them (paired
win rate above one half). The opponents are the page's fixed arms, not each
setting's current default, so the page is evidence for a benchmark promotion decision rather
than the decision itself.

Before changing the run matrix, preserve these harness constraints:

- Several evalset functions require canonical dimensions (Rastrigin 8,
  RosenbrockLog 11, Shekel05 4); an invalid dimension aborts the run.
- One failed cell aborts the run and discards completed results. The script
  preflights the arm/problem matrix before the full run.
- A wrapper such as `ln(Ackley)` retains the underlying kurobako spec name;
  labels must come from the recipe so transformed and untransformed cases do
  not merge.
- Studies finish out of seed order, so repeats must be paired by seed.
- `kurobako plot` needs gnuplot; `summarize.py` renders inline SVG instead.

The bundled Optuna adapter documents the compatibility patch for kurobako's
built-in bridge in `optuna_solver.py`.

## Storage overhead references

`overhead.py` implements the native `atune-overhead` JSON protocol for Optuna
5.0.0 and rustuna 0.1.1. Both references run `RandomSampler`, one float
suggestion, and a constant objective against memory, journal, and SQLite
storage. Select references with `--arms optuna` or `--arms rustuna`; selected
package versions must match the lock. rustuna requires CPython 3.11 or newer.

Install and run from the workspace root:

```sh
python3.11 -m venv target/benchmark-work/overhead-venv
target/benchmark-work/overhead-venv/bin/python -m pip install --require-hashes --only-binary=:all: -r.github/release/python-overhead-requirements.txt
target/benchmark-work/overhead-venv/bin/python crates/atune_bench/bench/overhead.py --trials 1000,10000,100000 --backends mem,journal,sqlite --seed 20261010 --repeats 3 --out target/atune-python-overhead.json
```

The shared envelope is `schema = "atune.overhead"`, `version = 1`,
`protocol = "random-ask-suggest-tell-zero-v1"`, `identity`,
`cleanup_completed`, and `rows`. Rows contain arm/version, backend, trial
count, repeat/seed, trailing-window statistics, completed/stored counts, and
wall time. Setup, validation, and cleanup are outside wall time; per-trial time
covers ask/suggest/tell. Every reported row is validated against stored
completed records. Native TPE uses a separate square-objective protocol with
no Python reference; see the [crate README](../README.md#tpe-per-ask-scale-arm).

The trailing window is `min(N, max(100, N // 100))`; quartiles linearly
interpolate samples within each repeat. Scale ratios pair matching arm, seed,
repeat, backend, and count. Python includes binding/runtime overhead; native
Rust does not. The tiny storage smoke tests are `cargo test --locked -p atune_bench` and `python -m pytest crates/atune_bench/bench -q`.
