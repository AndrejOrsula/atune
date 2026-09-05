# Migrate from Optuna

**Goal: run the Optuna code you already have, and know the six places where it
means something else.**

Start with the reassuring part, because it is the true one: **pruning propagates by
exception in both frameworks, and the idiom transfers unchanged.**
{{ api("atune.Trial.report") }} raises `atune.Pruned` itself, `atune.TrialPruned` **is**
that same class object under Optuna's name, and a sentinel you raise yourself is
recorded as a *pruned* trial rather than a failed one. So
`if trial.should_prune(): raise atune.TrialPruned()` — Optuna's exact line — works
here, as does an objective that only reports and lets the exception fly.

{{ code_block("migrate", section="pruning", languages=["python"]) }}

Everything on this page is that snippet's file,
[`examples/python/migrate.py`](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py),
which `pytest examples/python` runs on every push. Each claim below is a call in it
and each refusal is caught there by type, so this page cannot drift from the
binding without a red gate. It is the **source-level** half of migration; the
storage-level half — moving a study you already have — is
[Optuna interop](optuna-interop.md).

## Four names accepted as they stand

The four mechanical edits a migrated script most often needs are not needed. Each
Optuna spelling is the *same* argument, method or class object, not a second one,
and atune's name is the canonical one the reference and the error messages use.
Passing both spellings of one argument raises rather than one of them silently
winning.

| Optuna | atune | Note |
|---|---|---|
| `create_study(pruner=…)` | {{ api("atune.create_study") }}`(scheduler=…)` | A scheduler is the superset: it can pause and fork as well as stop |
| `create_study(study_name=…)` | `create_study(name=…)` | Accepted by {{ api("atune.load_study") }} too |
| `optuna.TrialPruned` | {{ api("atune.Pruned") }} | `atune.TrialPruned is atune.Pruned` — one object, so `except` either catches both |
| `trial.should_prune()` | {{ api("atune.Trial.should_stop") }} | Identical, including answering `True` for a *paused* trial |

## Six traps

### `report` takes Optuna's order — but atune's own older code does not

`Trial.report(value, step)` is Optuna's order, unchanged, so a migrated
objective needs no edit here at all. The difference that remains is *between
languages*: Rust's `TrialCtx::report` takes `(step, value)`, because that is
what its own callers already write. Both forms appear side by side below.

The trap now points at **atune's own earlier Python code**, which took
`(step, value)`. With a float value such a call now raises `TypeError`, which is
how most of it will be found. When *both* arguments are integral — a reward
total, a token count, a count of correct predictions — the old call still
type-checks and **records the pair swapped**, with no warning and a study that
looks fine. Nothing in the call can distinguish the two orders, so this is not
something the binding can detect for you: read every pre-flip `report` call
once, by hand.

{{ code_block("migrate", section="report", languages=["python"]) }}

### One storage spec holds one study

Optuna's storage holds many studies keyed by name, so rerunning a script against
the same file resumes it. atune's spec holds exactly one study, so the same rerun
**raises** — a second study would renumber from zero and look like a resume until
you counted the trials. The reopen is `load_study(spec)`, or
`create_study(..., load_if_exists=True)` for a script that both creates and
resumes. See [Storage](../concepts/storage.md#one-storage-spec-one-study) for the
rule and what else follows from it.

{{ code_block("migrate", section="one_study", languages=["python"]) }}

### Determinism is the study seed

`TPESampler(seed=7)` is a line thousands of Optuna scripts contain, and here it
**raises**, naming the knob that works. Every per-trial sampler, scheduler and
objective seed is derived from `create_study(seed=…)`, so a per-sampler seed has
nothing left to govern — and being accepted-and-ignored is exactly the outcome
[Determinism](../concepts/determinism.md) exists to prevent.

{{ code_block("migrate", section="seed", languages=["python"]) }}

### A categorical reads back as its own type

`Model(**study.best_params)` is Optuna's most-copied final line, so the type a
categorical has inside the objective and the type it has when read back must agree.
They do: each choice records a stable label *and* its exact
bool / int / finite-float / string payload, and no label is ever parsed. Two
consequences: a numeric-looking string stays a string, and a choice that is none of
those four scalars is refused at `suggest_categorical` time where Optuna accepts any
object and warns.

**The one wrong case, stated plainly.** A categorical recorded as *labels only* —
by `atune import` from an Optuna study, by the CLI's `choice(a, b, c)` space DSL, or
by an older atune — reads back as `str`, because the source type was never written
down and cannot be recovered.

{{ code_block("migrate", section="categorical", languages=["python"]) }}

### `optimize`'s fourth argument is `n_jobs`

The positional order is Optuna's — objective, `n_trials`, `timeout`, `n_jobs`,
`catch`, `callbacks` — so pass `n_jobs` by keyword: `optimize(objective, 100, 4)`
sets a four-second `timeout`, not four workers. Three of those arguments differ in
meaning rather than in spelling:

- **`callbacks=` requires `n_jobs=1`** and raises otherwise. A callback runs on the
  thread that finished the trial and the `Study` handle is not thread-safe, so the
  combination is refused instead of failing inside your callback.
- **`catch=` only silences the re-raise.** atune's default is already stronger than
  Optuna's fail-fast: the run always completes, every raising trial is recorded
  `failed`, and the first exception is re-raised afterwards. `catch=` drops that
  final raise; it cannot make a study end sooner or later.
- **`timeout=` starts no new trial after the deadline**; a trial in flight always
  finishes and is recorded. `gc_after_trial=` and `show_progress_bar=` do not exist.

{{ code_block("migrate", section="loop", languages=["python"]) }}

### A storage spec is a path, not a URL

`sqlite:///study.db` is Optuna's SQLAlchemy URL; atune takes the plain path
`study.db`. `postgresql://…` and `mysql://…` name a server atune has no backend
for. Both are refused with a message naming what to do instead — for the RDB case
that is [Optuna interop](optuna-interop.md), which moves the study rather than
serving it.

{{ code_block("migrate", section="storage", languages=["python"]) }}

## Class names are not aliased

One name per concept, so the [catalogue](../reference/catalog.md) stays readable.
The samplers live in `atune.samplers` and the pruning/scheduling policies in
`atune.schedulers` (Optuna's `optuna.pruners`).

| Optuna | atune | Optuna | atune |
|---|---|---|---|
| `RandomSampler` | `Random` | `MedianPruner` | `Median` |
| `TPESampler` | `Tpe` | `PercentilePruner` | `Percentile` |
| `QMCSampler` | `Qmc` | `SuccessiveHalvingPruner` | `Asha` |
| `GridSampler` | `Grid` | `HyperbandPruner` | `Hyperband` |
| `CmaEsSampler` | `CmaEs` | `PatientPruner` | `Patient` |
| `NSGAIISampler` | `Nsga2` | `WilcoxonPruner` | `Wilcoxon` |

Where a **keyword** means exactly what Optuna's means it is spelled Optuna's way —
`sigma0`, `popsize`, `mutation_prob`, `population_size`, `n_startup_trials`,
`n_warmup_steps`, `n_min_trials`, `n_ei_candidates`. Three places keep atune's
spelling or defaults on purpose, because the quantity is *not* the same one:

- `Wilcoxon(min_pairs=)` counts paired observations, not Optuna's
  `n_startup_steps` steps;
- `Nsga2(crossover_eta=, mutation_eta=)` are keywords where Optuna configures SBX
  and polynomial mutation through operator *objects*;
- `Asha(min_resource, max_resource, reduction_factor=3)` requires both bounds
  positionally, where Optuna infers `min_resource="auto"`, and defaults the factor
  to 3 where Optuna defaults to 4. Pass `reduction_factor=4` for Optuna's ladder.

{{ code_block("migrate", section="names", languages=["python"]) }}

## Reading the study back

`study.trials` is a property as Optuna's is, `get_trials(states=…)` takes the
{{ api("atune.TrialState") }} members or their lowercase strings,
`intermediate_values` is the same `dict[int, float]`, and `set_user_attr` /
`user_attrs` work on both a study and a trial. A `FrozenTrial` is a **value** as
Optuna's is — two reads of one trial compare equal, hash alike, and work as a
`dict` key — and it has a short `repr`. Three differences:
`study.param_importance()` is a **method** where Optuna's is the free function
`optuna.importance.get_param_importances(study)`; `enqueue(params)` is Optuna's
`enqueue_trial`; and {{ api("atune.Study.trials_dataframe") }} returns one `numpy`
column per field rather than a `pandas.DataFrame`, because atune does not depend on
pandas — `pandas.DataFrame(study.trials_dataframe())` is the whole conversion.
[Inspect a study](inspect-a-study.md#the-same-study-in-a-dataframe) covers the read
path properly.

{{ code_block("migrate", section="read", languages=["python"]) }}

## What atune does not have

| Optuna | Here instead |
|---|---|
| `GPSampler` | A Gaussian-process sampler (`GpEi`) exists in Rust (facade, behind the `gp` feature) but is **not exposed to Python**; from Python, `Tpe` is the model-based answer |
| `BruteForceSampler`, `NSGAIIISampler`, `PartialFixedSampler` | Nothing equivalent. The seven Python samplers, and the two Rust-only ones, are in the [catalogue](../reference/catalog.md#samplers) |
| `ThresholdPruner`, a *named* `NopPruner` | Nothing equivalent; omitting `scheduler=` is the no-op |
| `optuna.visualization` | [`atune report`](../reference/cli.md#atune-report), [`atune top`](../reference/cli.md#atune-top) and the GUI — from outside Python, over the study file |
| `optuna.integration` | Nothing. A callback and `atune.Trial`'s own accessors are the seam |
| `optuna.logging.set_verbosity` | Nothing. The library emits `tracing` events; the binaries choose what to print |
| RDB-server storage (`postgresql://`, `mysql://`) | A journal or SQLite file, moved with [`atune export`](optuna-interop.md); or [`atune serve`](../reference/cli.md#atune-serve) for many machines |
| `delete_study`, `copy_study`, `get_all_study_names`, `get_all_study_summaries` | Nothing to enumerate: one spec, one study. Delete the file |
| Constructing or mutating a `FrozenTrial` | Read-only, and there is no constructor: a snapshot comes out of `study.trials` or `study.best_trial` and nothing else makes one |
| `suggest_uniform`, `suggest_loguniform`, `suggest_discrete_uniform` | Deliberately not carried over: `suggest_float(log=True)` and `suggest_float(step=…)` |

## What you gain by moving

These have no Optuna counterpart and no Optuna name to match, and they are why the
project exists: the **multi-seed CRN protocol**, whose
{{ api("atune.Study.reevaluate") }} re-runs the best configurations on *held-out*
seeds ([multi-seed RL protocol](multi-seed-rl-protocol.md)); schedulers that
**pause and fork** rather than only stopping, with the lineage recorded
([population-based training](population-based-training.md));
**open search spaces** — `trial.suggest_open_float(...)` declares a bound as a
guess and the range *grows during the study* when the evidence crowds it
([open search spaces](../concepts/search-spaces.md#open-search-spaces)); and a
[determinism contract](../concepts/determinism.md) that is asserted across both
language bindings on every push.

## Next

- [Optuna interop](optuna-interop.md) — move the study itself, in either direction.
- [Python API](../api/python.md) — every signature, generated from the module.
- [Prune and schedule](prune-and-schedule.md) — the schedulers, and the one curve
  mistake that silently ruins a pruning setup.
