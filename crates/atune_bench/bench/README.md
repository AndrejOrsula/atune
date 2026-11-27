# The kurobako benchmark suite

This suite compares `atune-solver` with Optuna on the same synthetic
problems, budgets, and seeds. Review the reports before accepting a run.
`summary.json` contains the curves and per-repeat results used by `benchmark.html`
and the [Benchmarks page](../../../docs/explanation/benchmarks.md#the-kurobako-suite).
The committed results were measured on 2026-08-26 with `atune_bench` 0.1.0,
`kurobako_solvers` 0.2.2, `kurobako_problems` 0.1.14, and Optuna 4.9.0. The
native kurobako harness version was not recorded. The summary records the
solver and problem package versions, budget, and seeds. These records identify
the measured configuration. The generated provenance block on the Benchmarks
page includes the SHA-256 of `summary.json` to identify the exact committed
data.

| File | Role |
|---|---|
| `run_suite.sh` | Builds solvers, checks the comparisons, runs kurobako, summarizes results |
| `optuna_solver.py` | Optuna solver and compatibility checks |
| `summarize.py` | Creates `summary.json` and `benchmark.html`, and checks generated documentation blocks |
| `summary.json`, `benchmark.html` | Results from the last accepted run |
| `oracle.json` | Values used in guide tables |
| `overhead.py` | Pinned Python references for the separate storage-overhead protocol |

Raw `result.json` can be regenerated and is not committed.

## Running it

The [Benchmarks page](../../../docs/explanation/benchmarks.md#the-kurobako-suite)
has the reproduction steps and records the versions used. Run `run_suite.sh`
once so labels use the same run's versions and metadata. Python comparisons use
the hash lock
`.github/release/python-benchmark-requirements.txt`:

```sh
python -m pip install --require-hashes --only-binary=:all: -r .github/release/python-benchmark-requirements.txt
```

The lock does not pin the native kurobako version.

Update the generated documentation blocks from `summary.json`:

```console
python3 crates/atune_bench/bench/summarize.py \
  --summary crates/atune_bench/bench/summary.json --check
python3 crates/atune_bench/bench/summarize.py \
  --summary crates/atune_bench/bench/summary.json --write
```

`--check` verifies without writing; `--write` updates generated blocks and
preserves surrounding text. `PYTHON` enables Optuna, `KUROBAKO_PIN` checks the
native version, and `ARMS_ONLY` filters configurations but retains
`kurobako-random`.

<a id="opt-in-arms-optin_arms1"></a>

### Optional configurations (`OPTIN_ARMS=1`)

Off by default. This adds selected atune configurations and Optuna
counterparts. Adapter details and flags are in the
[crate README](../README.md#the-kurobako-solver-adapter-atune-solver). The
atune defaults include multivariate TPE with discrete kernels, log scoring,
the linear split, Optuna bandwidths, and sharpening; declaration-order Sobol;
GP-EI with Optuna startup and acquisition search; and CMA-ES with Optuna
initialization. `optuna-tpe` explicitly keeps independent TPE across Optuna
versions. Earlier atune configurations keep their meaning through `--opt-out`.
The `-legacy` entries use the earlier defaults.

| atune configuration | Setting | Optuna counterpart |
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

Optuna solvers are skipped with a note if required APIs or packages are absent.
The lock pins Optuna 5.1.0. Optuna 5 defaults TPE to multivariate, so the base
`optuna-tpe` configuration sets `multivariate=False` to match the independent-
TPE historical reference. Constant-liar has no effect in this sequential suite.
The multivariate configuration remains optional. GP cost budget binds after
about 256 completed trials by default.

## Scope and interpretation

The suite compares samplers on synthetic continuous, all-integer, and
log-uniform problems with one objective. It does not cover schedulers,
multi-fidelity, or multi-objective studies. Algorithm tests are in the
[crate README](../README.md#in-repository-oracles). The
[Benchmarks page](../../../docs/explanation/benchmarks.md#cross-problem-aggregate)
explains promotion criteria. Aggregates use scale-free scores, pair repeats by
seed, share ranks on ties, drop all-tied combinations, and include only problems
completed by every configuration. Transformed problems count once. Seeds and
versions come from run records.

Before changing the compared problems or configurations, keep these conditions:

- Several evalset functions require canonical dimensions (Rastrigin 8,
  RosenbrockLog 11, Shekel05 4); an invalid dimension aborts the run.
- A failed comparison aborts the run and discards completed results. The script
  checks every configuration/problem pair before the full run.
- A wrapper such as `ln(Ackley)` retains the underlying kurobako spec name;
  labels must come from the recipe so transformed and untransformed cases do
  not merge.
- Studies finish out of seed order, so repeats must be matched by seed.
- `kurobako plot` needs gnuplot; `summarize.py` renders inline SVG instead.

The bundled Optuna adapter documents the compatibility patch for kurobako's
built-in bridge in `optuna_solver.py`.

## Storage overhead references

`overhead.py` implements the native `atune-overhead` JSON protocol for Optuna
5.1.0 and rustuna 0.3.1. Both references run `RandomSampler`, one float
suggestion, and a constant objective against memory, journal, and SQLite
storage. Select comparisons with `--arms optuna` or `--arms rustuna`; selected
package versions must match the lock. rustuna requires CPython 3.11 or newer.

Install and run from the workspace root:

```sh
python3.11 -m venv .venv-overhead
.venv-overhead/bin/python -m pip install --require-hashes --only-binary=:all: -r .github/release/python-overhead-requirements.txt
.venv-overhead/bin/python crates/atune_bench/bench/overhead.py --trials 1000,10000,100000 --backends mem,journal,sqlite --seed 20261010 --repeats 3 --out atune-python-overhead.json
```

The shared envelope is `schema = "atune.overhead"`, `version = 1`,
`protocol = "random-ask-suggest-tell-zero-v1"`, `identity`,
`cleanup_completed`, and `rows`. Each row records the configuration name
(`arm`), version, backend, trial count, repeat/seed, trailing-window statistics,
completed/stored counts, and wall time. Setup, validation, and cleanup are
outside wall time; per-trial time covers ask/suggest/tell. Every reported row is
checked against stored completed records. Native TPE uses a separate
square-objective protocol with no Python reference; see the
[crate README](../README.md#tpe-per-ask-scale-arm).

The trailing window is `min(N, max(100, N // 100))`. Quartiles linearly
interpolate each repeat's samples. Ratios compare matching configurations,
seeds, repeats, backends, and trial counts. Python timings include binding and
runtime overhead. Rust timings do not. Quick storage checks:
`cargo test --locked -p atune_bench` and `python -m pytest crates/atune_bench/bench -q`.
