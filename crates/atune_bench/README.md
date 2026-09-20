# atune_bench

Where atune's algorithms are held to a number. Internal tooling
(`publish = false`), not part of the public API.

It has three faces over one shared engine (the `harness` module, which drives the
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

The claims are **scoped to where they are genuinely true**. Sobol's
low-discrepancy advantage is a coverage property that weakens with dimension:
it loses to Random on the 5-D sphere and is only marginal on Branin, so the gate
does not assert it there. Asserting a false ordering would reproduce the failure mode this oracle is
designed to catch.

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
else. Every algorithm added after it brought its own oracle instead of being
folded in, because "TPE beats Random on a bowl" cannot say whether a *scheduler*
prunes the right trials or whether a **cost-aware** sampler is actually using the
cost:

`tests/scheduler_oracle.rs`, `pbt_oracle.rs`, `dehb_oracle.rs`,
`cmaes_oracle.rs`, `nsga2_oracle.rs`, `fanova_oracle.rs`, `online_oracle.rs`,
`freeze_thaw_oracle.rs`, `gp_oracle.rs`, `pb2_oracle.rs` and `carbs_oracle.rs`,
over the problem families in `src/synthetic.rs` and `src/problem.rs`.

Two rules they share, and they are the point of the file count:

- **An exact assertion wherever one exists.** The scheduler oracle asserts the
  precise pruned set and the budget saved, not a summary statistic — a weakened
  scheduler fails it.
- **An honest ablation, contrasted against the arm that has the feature turned
  off**, on a problem chosen to punish its absence — and each one is
  *bite-checked*: crippling the mechanism must collapse the two arms together.
  An advantage that appears on every problem is a bug in the oracle, so where the
  advantage genuinely vanishes the test says so instead of hiding it.

One more benchmark rides in the same gate but answers a *product* question
rather than an algorithm one: `tests/open_range.rs`, which compares the
manual diagnose → widen → warm-start loop with a fixed range on misplaced-optimum
and control problems (including a
log-scaled arm — the one shape `Var` grew its `log` flag for) and reports the
gap to each problem's known optimum. Its third arm drives the
same problems with the *automatic* growth policy, so the manual loop and the
policy are compared on trials-to-threshold under one harness.
`cargo test --locked -p atune_bench --test open_range -- --nocapture` prints the table.
Its sibling `tests/calibration.rs` is a calibration sweep: it measures
the pressure-threshold's detection and false-fire margins per problem and
sampler, printing medians and asserting only the established facts (`Tpe`
detects a misplaced bound, `Random` never does, smooth controls stay silent).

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
  alias of `sobol`). `gp` is the GP-EI sampler, `cmaes` the CMA-ES one,
  and `auto` the rule-based picker — three newer algorithm choices, reachable
  here so an *external* benchmark can rank them next to Optuna's own solvers.
  They are deliberately not part of the in-tree quality gate above, which keeps
  measuring exactly `Random`/`Sobol`/`Tpe`. `auto` can resolve to a sampler with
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

### Verified against kurobako 0.2.10 (2026-07-25)

This adapter has been run end to end against the real binary. `atune-tpe`
reached best **2.941616 ± 0.155291** against kurobako's own `random` at
**9.592990 ± 2.185300** on `sigopt` Ackley(dim=2), budget 40 × 3 repeats,
**`--seed 7`** — the exact invocation is in *Reproducing the live run* below.
The seed is part of the claim: every arm is reseeded from it, so seeds 3 and
20260725 give different (still TPE-favouring) numbers. What that run
established:

- **Continuous `UNIFORM`**, the create/ask/tell/drop flow, the id counter and
  the line framing — a full session runs and optimizes.
- **`LOG_UNIFORM` is exactly right.** kurobako's `problem ln` wrapper converts a
  `UNIFORM [a, b]` domain into `LOG_UNIFORM [eᵃ, eᵇ]` and evaluates `f(ln x)`.
  Running the same solver and seed on the plain and the wrapped problem produced
  **byte-identical objective values for every trial**, with the suggested
  parameters differing by exactly `exp` (`3.974182045260828` ↔
  `53.20657852888938`). Only a log transform that is the exact inverse of
  kurobako's does that.
- **`DISCRETE` is translated with the right off-by-one.** kurobako sends
  `{"type":"DISCRETE","low":-5,"high":2}` (half-open) and the adapter maps it to
  `Int(low, high - 1)`; the live session stayed in `[-5, 1]` and reached both
  ends.
- **Multi-objective is refused by kurobako itself** — `Error: Incapable (cause; assertion failed: incapables=[MultiObjective])` — because the solver spec does
  not advertise the capability. That refusal is the protection: a capability
  advertised without being implemented would not fail, it would report plausible
  wrong numbers.
- **The stateful arm adapts.** `atune-cmaes` reached **0.001012 ± 0.000584**
  against `atune-random` at **0.155862 ± 0.208828** on `sigopt` Sphere(dim=2),
  budget 100 × 3 repeats, `--seed 7`. The adapter runs the sampler's
  `after_trial` callback exactly where the real study loop does; without it
  CMA-ES's covariance never adapts and the same comparison is a tie (measured
  0.132 vs 0.161 before the callback was wired).
- **An exhausted search space does not abort the run** — see the substitution
  note under *Flags*. `--sampler auto --budget 100` on the 49-point
  `sigopt` Sphere(dim=2, int=\[0,1\]) completes, where it previously ended the
  whole recipe with `Error: Other (cause; search space exhausted)`.

**Not covered by that July 25 live run**:

- **`CATEGORICAL`.** No kurobako *built-in* problem offers a categorical domain
  without a multi-gigabyte dataset (`nasbench`, `hpobench`), so this row of the
  translation table then rested on the in-tree protocol tests alone.
- **`DISCRETE` + `LOG_UNIFORM`.** No built-in emits the pair either. The `ln`
  wrapper looks like the way to get one, but it converts only *continuous*
  variables: `kurobako problem ln "$(kurobako problem sigopt --dim 3 --int=0 --int=1 --int=2 sphere)"` still transmits `DISCRETE` + `UNIFORM`. The row is
  implemented because the wire format allows a third-party problem to pair them,
  not because that live run exercised it.
- **Concurrency** (the adapter does not advertise `CONCURRENT`), **conditionals**
  (`CONDITIONAL`), and **multi-step / pruning problems** — the solver always asks
  for evaluation to the last step.

On 2026-09-19, bounded live checks with real kurobako 0.2.10 and the `an earlier source revision`
TPE solver exercised both missing domain combinations through temporary external
problems: three categorical choices and discrete `[1,9)` with `LOG_UNIFORM`.
Each completed ten evaluations, one repeat and concurrency one, with in-domain
integer parameters and no protocol errors; the run recorded its commands, retained
study inputs, wire logs and result hashes. These twenty evaluations establish
the named protocol coverage, not comparative performance or full benchmark
certification. Concurrency, conditionals and multi-step/pruning remain outside
the live acceptance scope above; no published measurements changed.

The ordinary atune_bench test gate has no kurobako binary; the scheduled
benchmark job installs one separately. What the live run proved is held in
place by data rather than prose: `tests/fixtures/kurobako-0.2.10/` stores the
exact bytes kurobako sent (its `README.md` records the version, recipes and date), and
`--test kurobako_wire` replays them through the real binary — asserting the
message-for-message answers, the `exp` invariance between the plain and
`ln`-wrapped captures, the half-open discrete boundary, and byte-identical
replay for every `--sampler` arm. The same file also **closes the loop**
(ask → evaluate the point that came back → tell), which a replayed capture
cannot do and which is the only way to see a stateful sampler learn: it pins
CMA-ES's dependence on the values it is told and the exhausted-space
substitution above. `--test solver_cli` covers the binary's own argument
handling and framing.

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
[`bench/`](bench/README.md), with its own README, its reproduction script, and
the committed `summary.json` / `RESULTS.md` / `benchmark.html` of the last run.
Nothing in `bench/` is compiled into any crate. The scheduled and manually
dispatched benchmark workflow runs it when the external harness is available;
the resulting artifact is a candidate until a reviewed change replaces the
committed `summary.json`, `RESULTS.md`, `benchmark.html`, and generated docs
blocks. It can also be run on demand from the binary this crate builds.
