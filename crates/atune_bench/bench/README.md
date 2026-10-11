# The kurobako benchmark suite

Everything in this directory is **off the shipped crate path**: no crate
compiles it, and nothing here is a dependency of atune. Scheduled and manually
dispatched benchmark workflow jobs run it when the external harness is
available; their files remain candidate artifacts until a reviewed change
replaces the committed set. It exists to produce one artifact — the benchmark
page — by driving atune's samplers through
[kurobako](https://github.com/optuna/kurobako), *Optuna's own* benchmark
harness, against an Optuna reference arm on the same problems, budget and seeds.

| File | What it is |
|---|---|
| `run_suite.sh` | The reproduction script: builds `atune-solver`, assembles the arms and problems, preflights the matrix, runs it, writes `result.json` + kurobako's `report.md` |
| `optuna_solver.py` | The Optuna reference arm — a kurobako solver adapter for a *current* Optuna (see below) |
| `summarize.py` | Distils a run into `summary.json` and the self-contained `benchmark.html` |
| `summary.json`, `benchmark.html` | The committed artifacts of the last reviewed run |
| `oracle.json` | The in-repo oracle's committed numbers (`ATUNE_BENCH_JSON=… cargo run --locked --release -p atune_bench --bin atune-bench -- 120 8`) — the file the guide's oracle tables cite; deterministic for fixed source, lockfile and toolchain |
| `overhead.py`, `test_overhead.py` | Pinned sequential storage-overhead references and tiny smoke tests; separate from the kurobako artifacts |

The raw `result.json` is **not** committed: it is tens of megabytes and fully
regenerable. `summary.json` is the distilled record (mean curves + per-repeat
finals), and it alone is enough to redraw the page.

## Running it

The three-command recipe and the committed run's provenance are on
[Benchmarks](../../../docs/explanation/benchmarks.md#the-kurobako-suite). The
script distils its own run — `summary.json` and `benchmark.html`
land in `$ARTIFACTS` (default: the output directory). Running
the two halves by hand is how a page ends up captioned with default version
strings instead of the ones that ran, so they are one command.

The kurobako reference environment uses the existing hash lock:
`python -m pip install --require-hashes --only-binary=:all: -r .github/release/python-benchmark-requirements.txt`.

The cross-problem aggregate and Ackley(dim=6) tables quoted by
`docs/explanation/benchmarks.md` are marked blocks rendered from the committed
`summary.json`, not hand-maintained copies:

```console
$ python3 crates/atune_bench/bench/summarize.py \
    --summary crates/atune_bench/bench/summary.json --check
$ python3 crates/atune_bench/bench/summarize.py \
    --summary crates/atune_bench/bench/summary.json --write
```

`--check` is read-only and checks `summary.json`,
`benchmark.html`, and every marked generated block on the explanation page.
`--write` regenerates those outputs from the summary, preserving the
surrounding narrative. The block records the summary's SHA-256 and run stamp so
its source remains explicit.

`PYTHON` is optional: without it the suite runs atune's arms plus kurobako's own
random baseline and simply omits the Optuna comparison. The reproduction recipe
pins `optuna`, Python `kurobako`, `cmaes`, `scipy`, and `numpy`; the native
`kurobako` harness is **pinned** separately because its scheduling, seeding and
problem definitions are part of the measurement. Set `KUROBAKO_PIN` to have
the script warn if the installed harness version differs; otherwise it records
the installed version without asserting a historical one.

**Provenance.** `run_suite.sh` stamps the run date and measured commit (with
`+dirty` for an uncommitted worktree) into `summary.json`, plus an `environment` record (git SHA, UTC time, host, CPU, Rust
toolchain, Python interpreter, and exact package versions; uncollectable facts
are `null`, rendered `unavailable`). A `--summary` replay keeps the original
stamp and environment. The committed summary predates the environment record,
so its harness header reads `(unavailable)`.

## What the suite measures — and what it does not

It measures **samplers** on synthetic single-objective problems: sigopt's
evalset functions, which ship inside kurobako, so the run needs no downloaded
dataset and reproduces anywhere. The spread is deliberate — convex/separable
(Sphere), multimodal (Ackley, Rastrigin, Weierstrass, SixHumpCamel,
StyblinskiTang), an ill-conditioned valley (RosenbrockLog), the two classic BO
benchmarks (Branin02, Hartmann6) — at 2 to 11 dimensions, plus an all-integer
problem and a log-uniform one so the protocol's discrete and log domains are
exercised at suite scale.

What it does not measure, and how to read solver time and the missing
`GPSampler` arm, is on [Benchmarks](../../../docs/explanation/benchmarks.md);
the multi-fidelity path is guarded by the per-algorithm oracles in
[`../README.md`](../README.md).

## How the cross-problem aggregate is computed

Three scale-free statistics, because raw values are incomparable across problems
(Sphere lives near 0, Rastrigin in the tens). Each has a different failure mode,
so a claim that survives all three is not a normalization artifact. The rules
that matter:

- **Repeats are aligned by seed**, never by arrival order (see the kurobako facts
  below). Every per-repeat value is carried as a `(seed, value)` pair.
- **The baseline column is `kurobako-random`**, not atune's own random arm: a
  baseline supplied by the project being measured is a weak one to beat, and
  that arm shares no code with atune.
- **Ties share a rank.** Two unscrambled Sobol sequences are bit-identical on
  most problems; ordering them by solver name would manufacture a gap, and the
  alphabet favours `atune-*`.
- **A cell where every arm ties is dropped** from the normalized score rather
  than scored 0 (a free best place for everyone) or 1 (a free worst).
- **Arms are compared only where they all ran.** An arm that declines a problem
  — atune's CMA-ES refuses a space with no continuous axis — would otherwise be
  averaged over an easier subset. The excluded problems and who abstained are
  printed under the table.
- **A log-reparameterized problem is not a second problem.** `ln(P)` evaluates
  the same objective at `ln x`; it is protocol coverage, and counting it would
  give one landscape double weight. It stays in the per-problem tables and is
  excluded from the aggregate, with the measured agreement recorded.
- **Provenance comes from the run**, not from flags: versions, seeds and repeat
  counts are read out of the records kurobako stamped.

## kurobako facts worth knowing before you edit this

Learned by running it, each one having cost a failed run:

- **Several evalset functions are defined at one canonical dimension only**, and
  the problem side *asserts* when `--dim` disagrees: Rastrigin is 8, RosenbrockLog
  is 11, Shekel05 is 4. The assertion aborts the run, not the study.
- **One failing cell kills the entire run.** `kurobako run` aborts on the first
  study that errors and discards everything already finished — which is why
  `run_suite.sh` preflights the whole arm × problem matrix at three trials
  before starting the real one.
- **Wrapper recipes do not rename the problem.** `ln(Ackley(dim=2))` reports the
  spec name `sigopt/evalset/Ackley(dim=2)`, identical to the unwrapped problem,
  so anything keyed on the spec name merges two different runs and averages
  their curves. `summarize.py` labels from the recipe instead. (The `sigopt`
  recipe's own variants *are* distinguished — an all-integer Sphere reports
  `Sphere(dim=6, int=[0, 1, 2, 3, 4, 5])` — so only the wrappers need this.)
- **`kurobako run` writes studies as they finish**, not in seed order, so
  anything that pairs repeats across arms must key on the seed. Pairing by
  arrival order makes the whole table a function of machine timing.
- **`kurobako plot` needs gnuplot**, which is not assumed here; `summarize.py`
  draws the curves itself as inline SVG.

The bundled Optuna adapter documents the compatibility patch needed by
kurobako's built-in bridge in `optuna_solver.py`.

## Storage overhead references

`overhead.py` shares the native `atune-overhead` protocol, separately from the
kurobako suite. Optuna **5.0.0** uses `InMemoryStorage`,
`JournalStorage(JournalFileBackend)`, and `RDBStorage` with SQLite. rustuna
**0.1.1** exposes `InMemoryStorage`, `JournalFileStorage`, and `SQLite3Storage`;
all three are included directly. Both use `RandomSampler(seed=...)`, one
`suggest_float("x", -1.0, 1.0)` between ask and tell, and a constant `0.0`
objective. Optuna logging is silenced. `--arms optuna` or `--arms rustuna`
selects a subset; missing or mismatched selected package versions fail before
any study runs. CPython ≥ 3.11 is required by rustuna.

Full runs remain **pending owner authorization**. After authorization, install
the exact references and run from the workspace root:

```sh
python3.11 -m venv target/benchmark-work/overhead-venv
env -u LD_PRELOAD -u RUSTC_WRAPPER CARGO_BUILD_RUSTC_WRAPPER= CARGO_TARGET_DIR=target/benchmark-work/target-track3 CARGO_BUILD_JOBS=2 target/benchmark-work/overhead-venv/bin/python -m pip install --only-binary=:all: optuna==5.0.0 rustuna==0.1.1
env -u LD_PRELOAD -u RUSTC_WRAPPER CARGO_BUILD_RUSTC_WRAPPER= CARGO_TARGET_DIR=target/benchmark-work/target-track3 CARGO_BUILD_JOBS=2 target/benchmark-work/overhead-venv/bin/python crates/atune_bench/bench/overhead.py --trials 1000,10000,100000 --backends mem,journal,sqlite --seed 20261010 --repeats 3 --out target/benchmark-work/python-overhead.json
```

Lock follow-up: add `.github/release/python-overhead-requirements.in/.txt`
through the universal wheel/hash policy in
`.github/release/check_python_locks.py`, and register its pair there. Offline
universal resolution required an uncached rustuna registry download; no hashes
were invented.
The exact-version install above leaves transitive dependencies unlocked; the
existing kurobako lock remains unchanged.

Both commands require `--trials` and `--out`; there is no implicit measurement.
Defaults: all three backends, seed `20261010`, one repeat. Repeat `r` (zero
based) uses seed `seed + r`, bounded to U32 for both references. Each count,
backend, and repeat starts a fresh study, rather than continuing a smaller one.
Storage handles close and owned directories are removed before JSON is written.

Shared JSON envelope: `schema = "atune.overhead"`, `version = 1`,
`protocol = "random-ask-suggest-tell-zero-v1"` (the native binary's
`--sampler tpe` arm writes `tpe-ask-suggest-tell-square-v1` instead, which has
no Python reference; see the [crate README](../README.md#tpe-per-ask-scale-arm)), `identity`,
`cleanup_completed`, and `rows`. Identity records host name, OS, architecture, toolchain
(Python interpreter for references), full Git commit, and dirty state;
unavailable probes are `null`. Each row records `arm`, `tool_version`,
`backend`, `trials`, `repeat`, `seed`, `window`, `stored_trials`,
`completed_trials`, `median_ns`, `q1_ns`, `q3_ns`, `iqr_ns`, and
`total_wall_ns`. All timings are monotonic nanoseconds. Setup, final storage
validation, statistics, and cleanup are excluded from wall timing; wall time
covers the trial loop, including timer/sample bookkeeping. Per-trial time
covers ask/suggestion/tell only. Rows validate completed zero-objective records
with `x` present through storage before reporting success.

The trailing window ending at N is `min(N, max(100, N // 100))`. Quartiles
linearly interpolate the sorted samples at `(window - 1) * p` for
`p = 0.25, 0.5, 0.75`; IQR is Q3 − Q1. Medians/IQR describe trials within
one repeat, not uncertainty across repeats. For the scale quantity, divide a
backend's median at 10⁵ by its median at 10³ for each matched arm/seed/repeat;
retain the repeat spread. Python rows include binding/runtime overhead, while
native rows use Rust calls. Backend durability defaults are those of each
library; neither protocol changes them to force equivalence.

Normal verification includes tiny `20,60` storage smoke tests:
`cargo test --locked -p atune_bench` and
`python -m pytest crates/atune_bench/bench -q` (install pytest in the reference
environment). Python smoke tests skip missing imports with a reason and reject
wrong installed versions. No scale numbers or verdicts are committed.
