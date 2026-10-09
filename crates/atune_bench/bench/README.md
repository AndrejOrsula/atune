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
| `summarize.py` | Distils a run into `summary.json`, `RESULTS.md` and the self-contained `benchmark.html` |
| `summary.json`, `RESULTS.md`, `benchmark.html` | The committed artifacts of the last reviewed run |
| `oracle.json` | The in-repo oracle's committed numbers (`ATUNE_BENCH_JSON=… cargo run --locked --release -p atune_bench --bin atune-bench -- 120 8`) — the file the guide's oracle tables cite; deterministic for fixed source, lockfile and toolchain |

The raw `result.json` is **not** committed: it is tens of megabytes and fully
regenerable. `summary.json` is the distilled record (mean curves + per-repeat
finals), and it alone is enough to redraw the page.

## Running it

The committed artifacts were measured at commit
`an earlier source revision`, before the hash lock below existed;
run the recipe from a clean checkout that contains the lock.

```console
$ cargo install kurobako --version 0.2.10 --locked   # documented candidate recipe pin
$ python3 -m venv .venv
$ .venv/bin/pip install --require-hashes --only-binary=:all: \
    -r .github/release/python-benchmark-requirements.txt
$ BUDGET=100 REPEATS=20 PYTHON=$PWD/.venv/bin/python \
    ARTIFACTS=crates/atune_bench/bench \
    crates/atune_bench/bench/run_suite.sh ~/kurobako-out
```

The script distils its own run — `summary.json`, `RESULTS.md` and
`benchmark.html` land in `$ARTIFACTS` (default: the output directory). Running
the two halves by hand is how a page ends up captioned with default version
strings instead of the ones that ran, so they are one command.

The cross-problem aggregate and Ackley(dim=6) tables quoted by
`docs/explanation/benchmarks.md` are marked blocks rendered from the committed
`summary.json`, not hand-maintained copies:

```console
$ python3 crates/atune_bench/bench/summarize.py \
    --summary crates/atune_bench/bench/summary.json --check
$ python3 crates/atune_bench/bench/summarize.py \
    --summary crates/atune_bench/bench/summary.json --write
```

`--check` is read-only and checks `summary.json`, `RESULTS.md`,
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
`+dirty` for an uncommitted worktree) into `summary.json` and the `run:` line of
`RESULTS.md`, plus an `environment` record (git SHA, UTC time, host, CPU, Rust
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

It does **not** measure the multi-fidelity path: no pruning, no scheduler, no
RL workload. atune's multi-fidelity samplers and schedulers (ASHA, median, DEHB,
PBT, PB2, FreezeThaw) are
guarded by the in-repo oracles in `crates/atune_bench/tests/` and by the oniro
payoff study, not here. Solver wall-clock is reported per arm but never ranked
on: the reference arm pays a Python round-trip per protocol message that the
native arms do not.

Optuna's `GPSampler` is not an arm — it requires `torch`, which the benchmark
environment does not carry. atune's GP arm therefore has no direct Optuna
counterpart in the table; read it against `optuna-tpe` and `optuna-cmaes`.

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
