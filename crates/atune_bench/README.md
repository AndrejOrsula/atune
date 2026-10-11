# atune_bench

Where atune's algorithms are held to a number. Internal tooling
(`publish = false`), not part of the public API.

Its sampler-quality faces share one engine (the `harness` module, which drives the
real samplers and schedulers at their own seams — nothing here re-implements
one):

## 1. The self-contained oracle (runs in the normal test gate)

A set of standard problems (`sphere`, `shifted_sphere`, `rastrigin`, `ackley`,
`branin`) run against each built-in sampler (`Random`, Sobol/`Qmc`, `Tpe`) for a
fixed budget and seed, producing best-value curves. This is the face that runs
*in this repository*: it needs nothing installed, so it can be a normal test.
The kurobako face below is the external cross-check. Nightly CI attempts a
source install and runs the same suite script when that binary is available;
the self-contained oracle remains the required gate when installation is not.

- **`cargo test --locked -p atune_bench`** — the regression gate: determinism
  (byte-identical repeats), the quality **ordering** that must always hold, and
  a pinned TPE baseline. It is a normal test, so the release gate and the
  nightly job both run it.
- **`cargo run --locked -p atune_bench --bin atune-bench -- [budget] [seeds]`** — prints
  the curves and the gap-to-optimum table for a human to read.

The quality ordering it enforces (measured margins at budget 120, mean of 8
seeds, in parentheses):

| Claim | Where | Margin asserted |
|---|---|---|
| TPE beats Random | sphere-2D, shifted-sphere-2D, Branin | ≥ 0.05 (measured ~0.30 / 0.34 / 0.29) |
| Sobol beats Random | sphere-2D, shifted-sphere-2D | ≥ 0.05 / 0.03 (measured ~0.30 / 0.25) |
| TPE beats Sobol | shifted-sphere-2D, Branin | > 0 (measured ~0.08 / 0.25) |

The claims are **scoped to the comparisons the gate establishes**. Sobol's
low-discrepancy advantage is a coverage property that weakens with dimension;
the ordering gate asserts it only on the 2-D smooth problems.
A false ordering would be wrong in a way that looks right.

### Regenerating the pinned baseline

The TPE baseline curve lives in `tests/goldens/tpe_baseline.json`. It is pinned
with a one-directional relative tolerance (5% + 1e-6): the test fails if TPE
becomes *worse* than the baseline, never if it improves. Regenerate it
deliberately — never automatically — after an intentional change to TPE:

```console
ATUNE_BENCH_BLESS=1 cargo test --locked -p atune_bench --test regression
```

Review the diff; that file is the record of the sampler's quality.

## 2. One oracle per algorithm (also in the normal test gate)

The ordering gate above covers `Random`/`Sobol`/`Tpe` and deliberately nothing
else. Every other algorithm has its own oracle instead, because "TPE beats Random on a bowl" cannot say whether a *scheduler*
prunes the right trials or whether a **cost-aware** sampler is actually using the
cost:

`tests/scheduler_oracle.rs`, `pbt_oracle.rs`, `dehb_oracle.rs`,
`cmaes_oracle.rs`, `nsga2_oracle.rs`, `fanova_oracle.rs`, `online_oracle.rs`,
`freeze_thaw_oracle.rs`, `gp_oracle.rs`, `pb2_oracle.rs` and `carbs_oracle.rs`,
over the problem families in `src/synthetic.rs` and `src/problem.rs`.

The multi-objective problems live in `src/nsga2_bench.rs` (`MoProblem`). The
NSGA-II oracle gates on ZDT1, ZDT2, DTLZ2 and CONSTR; the rest of the
continuous ZDT/DTLZ family — ZDT3, ZDT4, ZDT6 and DTLZ1, DTLZ3–DTLZ7, all DTLZ
at three objectives — is in `src/nsga2_bench/suite.rs`, with the same analytic
front, reference point and front metrics, so any of them can be passed to
`run_multi_objective`. `MoProblem::suite()` lists all twelve at the papers'
canonical dimensions. Their unit tests check that Pareto-optimal decision
vectors evaluate onto the analytic front, along with dimensions, bounds, and
the numerical front constants; no oracle threshold is asserted on them:

```console
cargo test --locked -p atune_bench --lib nsga2_bench::suite
```

Two rules they share, and they are the point of the file count:

- **An exact assertion wherever one exists.** The scheduler oracle asserts the
  precise pruned set and the budget saved, not a summary statistic — a weakened
  scheduler fails it.
- **An honest ablation, contrasted against the arm that has the feature turned
  off**, on a problem chosen to punish its absence — and each one is
  *bite-checked*: crippling the mechanism must collapse the two arms together.
  An advantage that appears on every problem is a bug in the oracle, so where the
  advantage genuinely vanishes the test says so instead of hiding it.

One more benchmark in the same gate answers a product question:
`tests/open_range.rs` compares the manual diagnose → widen → warm-start loop,
a fixed range, and the automatic growth policy on misplaced-optimum and control
problems (one log-scaled), and asserts the outcomes that would falsify open
spaces. `cargo test --locked -p atune_bench --test open_range -- --nocapture`
prints the table. Its sibling `tests/calibration.rs` measures the pressure
threshold's detection and false-fire margins per problem and sampler, asserting
only established facts (`Tpe` detects a misplaced bound, `Random` never does,
smooth controls stay silent).

## 3. The kurobako solver adapter (`atune-solver`)

`atune-solver` speaks [kurobako](https://github.com/optuna/kurobako)'s
newline-delimited JSON *solver* protocol on stdin/stdout, so Optuna's kurobako
benchmark harness can drive atune as a solver on a machine that has kurobako.
kurobako `ask` becomes an atune sampler suggestion, kurobako `tell` becomes an
atune observation; the parameter domain is translated through atune's transform
layer (`CONTINUOUS`/`DISCRETE`/`CATEGORICAL`, `UNIFORM`/`LOG_UNIFORM`). See the
`kurobako` module docs for the exact message flow and translation table.

### Flags

- `--sampler <random|sobol|qmc|tpe|gp|cmaes|auto>` (default `tpe`; `qmc` is an
  alias of `sobol`). `gp` (GP-EI), `cmaes`, and `auto` (the rule-based picker)
  are reachable here so an external benchmark can rank them next to Optuna's
  solvers; the in-tree quality gate measures only `Random`/`Sobol`/`Tpe`. `auto` can resolve to a sampler with
  no flag of its own; see *Reading an `auto` result* below.
- `--budget <trials>` (default 100). kurobako **never transmits its budget to a
  solver** — the protocol has no field for it; kurobako simply stops calling
  `ask`. Only `--sampler auto` reads it (its rule ladder is budget-dependent),
  so a recipe that runs `kurobako studies --budget 200` must repeat
  `--budget 200` here or `auto` decides for the wrong study. For every other
  sampler the flag is inert.

`carbs` is deliberately **not** an arm: CARBS needs a declared cost objective
that no kurobako problem can express, so it would error on every `ask`.

### Reading an `auto` result: the exhausted-space substitution

`auto` is a *pick*, and its rule ladder can land on an exhaustive `Grid` (a
finite space of ≤ 256 points the declared budget covers) or, for a
multi-objective study, `Nsga2`. `Grid` **runs out**: once it has handed out every
point it reports `SpaceExhausted`, which atune's own study loop treats as a
normal stop but kurobako has no message for — a solver can only answer or send
an error, and kurobako treats an error as fatal for the **whole run**, discarding
every completed study of every other solver and problem in the recipe.

So the adapter keeps answering: on exhaustion the session permanently
substitutes uniform `Random` for the remainder of that study and writes one line
to stderr —

```text
atune-solver: the sampler exhausted the search space after 9 trials; the rest of
this study is answered with uniform Random draws (...)
```

This is a benchmark-harness accommodation, not a sampler. An `atune-auto` score
on a small finite domain is therefore a **mixture** of `auto`'s pick and random
search past that trial, and the stderr line is where the boundary is recorded.
The substitution deliberately happens *at exhaustion*, never at construction:
swapping `Grid` out up front would benchmark a sampler `auto` did not choose.

### Verified against kurobako 0.2.10

Live runs against the real binary (invocation under *Reproducing the live
run*) cover continuous `UNIFORM`, `LOG_UNIFORM` (the exact inverse of
kurobako's `problem ln` wrapper), `DISCRETE` (half-open `[low, high)` maps to
`Int(low, high - 1)`), and, through temporary external problems, `CATEGORICAL`
and `DISCRETE` + `LOG_UNIFORM` (protocol coverage only; no fixture). kurobako
itself refuses multi-objective problems. The adapter runs `after_trial` where
the study loop does, so stateful arms such as CMA-ES adapt, and an exhausted
search space does not abort the run.

Not covered: concurrency (the adapter does not advertise `CONCURRENT`),
conditionals (`CONDITIONAL`), and multi-step/pruning problems; the solver always
asks for evaluation to the last step.

The ordinary test gate has no kurobako binary, so `--test kurobako_wire` replays
the bytes captured in `tests/fixtures/kurobako-0.2.10/` through the real binary,
asserting the answers, the `exp` invariance, the half-open discrete boundary,
and byte-identical replay for every `--sampler` arm. It also closes the loop
(ask → evaluate → tell) to pin CMA-ES's dependence on told values and the
exhausted-space substitution. `--test solver_cli` covers argument handling and
framing.

### Reproducing the live run

```console
$ cargo build --locked --release -p atune_bench --bin atune-solver

# kurobako needs an absolute path, and the target directory is configurable
# (`CARGO_TARGET_DIR`, `.cargo/config.toml`), so ask cargo where it put the
# binary rather than assuming `./target`.
$ TARGET=$(cargo metadata --locked --format-version 1 --no-deps \
    | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')

# The `--` is required, or kurobako parses `--sampler tpe` as its own flags.
$ SOLVER=$(kurobako solver --name atune-tpe command -- \
    "$TARGET/release/atune-solver" --sampler tpe)
$ ACKLEY=$(kurobako problem sigopt --dim 2 ackley)
# The `--int=` form is required: `--int 0 1 2 sphere` lets the multi-value flag
# swallow the `sphere` subcommand.
$ SPHERE=$(kurobako problem sigopt --dim 3 --int=0 --int=1 --int=2 sphere)
$ LN_ACKLEY=$(kurobako problem ln "$ACKLEY")

$ kurobako studies --solvers "$SOLVER" "$(kurobako solver random)" \
    --problems "$ACKLEY" --budget 40 --repeats 3 --seed 7 \
  | kurobako run --quiet > result.json
$ cat result.json | kurobako report
```

Swap `"$ACKLEY"` for `"$LN_ACKLEY"` or `"$SPHERE"` for the log-uniform and
discrete runs; `kurobako problem zdt 1` is the multi-objective refusal.

## The committed benchmark suite

The single-solver invocation above is the adapter's own smoke test. The *full*
matrix — every atune arm against an Optuna reference arm on the same problems,
budget and seeds, distilled into the candidate benchmark page — lives in
[`bench/`](bench/README.md), whose README owns its reproduction, committed
artifacts, and candidate-review rule.

## Storage ask/tell overhead (`atune-overhead`)

This separate host arm drives the real `Study` API with `Random`: ask, suggest
one uniform float `x` in `[-1, 1]`, tell a constant `0.0`. It measures storage
and study bookkeeping with a zero-cost objective, including suggestion and
terminal persistence. Memory, native journal (`.atj`), and SQLite (`.db`) use
fresh owned temporary storage for every count/backend/repeat. Normal tests use
tiny counts and assert stored completed-trial counts and directory cleanup.
The default `overhead` feature enables `system` and SQLite; use
`--no-default-features` for the existing sampler-only seam.

Full 10³/10⁴/10⁵ measurements are **pending owner authorization**. No scale
numbers have been recorded. After authorization, from the workspace root:

```sh
env -u LD_PRELOAD -u RUSTC_WRAPPER CARGO_BUILD_RUSTC_WRAPPER= CARGO_TARGET_DIR=target/benchmark-work/target-track3 CARGO_BUILD_JOBS=2 cargo run --locked --release -p atune_bench --bin atune-overhead -- --trials 1000,10000,100000 --backends mem,journal,sqlite --seed 20261010 --repeats 3 --out target/benchmark-work/atune-overhead.json
```

The pinned Python reference command and shared JSON protocol live in the
[bench README](bench/README.md#storage-overhead-references). Reference calls pay
their Python binding/runtime cost; native calls run directly in Rust. Compare
matching backend/count/repeat rows with those surfaces stated. Published
results may be measured tables without verdicts; storage/view fixes wait for
the authorized measurement.

### TPE per-ask scale arm

`--sampler tpe` runs the same harness with atune's default `Tpe`
(Optuna-matching defaults: 10 startup trials, 24 EI candidates) and tells
`x²` rather than a constant. The report's `protocol` field is
`tpe-ask-suggest-tell-square-v1`, and storage validation checks that every
stored value is the square of its stored `x`. Each row's median covers the
trailing window of that count's study, so it gives the per-ask cost of TPE
with about N trials already in the history. The default `--sampler random`
leaves the storage arm unchanged. The normal tests run it only at 50 and 200
trials, with the memory backend.

Full 10³/10⁴/10⁵ TPE measurements are also **pending owner authorization**,
and no numbers have been recorded. TPE refits its densities to the study's
history on every decision, so expect the 10⁵ count to dominate the run time.
After authorization, from the workspace root:

```sh
env -u LD_PRELOAD -u RUSTC_WRAPPER CARGO_BUILD_RUSTC_WRAPPER= CARGO_TARGET_DIR=target/benchmark-work/target-track3 CARGO_BUILD_JOBS=2 cargo run --locked --release -p atune_bench --bin atune-overhead -- --sampler tpe --trials 1000,10000,100000 --backends mem --seed 20261010 --repeats 3 --out target/benchmark-work/atune-tpe-overhead.json
```

Smoke run (seconds; this is not a measurement):

```sh
cargo run --locked -p atune_bench --bin atune-overhead -- --sampler tpe --trials 200 --backends mem --out target/benchmark-work/atune-tpe-smoke.json
```

There is no Python reference for the TPE protocol yet. `overhead.py` emits
only `random-ask-suggest-tell-zero-v1`.
