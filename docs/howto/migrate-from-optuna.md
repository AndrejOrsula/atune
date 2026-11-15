# Migrate from Optuna

**Goal: run the Optuna code you already have, and know the places where it
means something else.**

There are two routes. Change one import and keep your Optuna script as it is
(below), or port the script to atune's own API (the rest of this page) to reach
what atune adds.

## One import: `atune.optuna`

```python
import atune.optuna as optuna  # was: import optuna
```

`atune.optuna` is a pure-Python facade over the native binding that
answers Optuna 5's names, keywords, enums and errors: `create_study`,
`load_study`, `delete_study`, `copy_study`, `get_all_study_names`,
`get_all_study_summaries`, `optimize`, `ask`/`tell`, `Trial`, `FrozenTrial`,
`TrialState`, `StudyDirection`, `TrialPruned`, the sampler and pruner classes,
distribution objects, `create_trial`, `MaxTrialsCallback`, `trials_dataframe`
(with pandas), `importance`, `logging`, `exceptions` and `storages`.
`from optuna.samplers import TPESampler` becomes
`from atune.optuna.samplers import TPESampler`. Importing the facade does not
import Optuna.

**atune when it can, Optuna when it must.** A study runs on atune's Rust
optimizer whenever atune has what it asks for. A study that needs something
atune lacks — a sampler you wrote yourself, an Optuna option with no atune
equivalent such as `TPESampler(gamma=…)`, `BruteForceSampler`, a PostgreSQL or
MySQL URL, Optuna's `JournalStorage`, or a database file Optuna wrote — runs on
an installed Optuna instead, behind the same `Study` interface. The facade
warns once per reason with `OptunaFallbackWarning` and names how to stay on
atune. Without Optuna installed, the same study raises `NotImplementedError`
with that advice. To make sure a script runs on atune or not at all, turn the
fallback off:

```python
import atune.optuna as optuna

optuna.set_fallback(False)  # a study atune cannot run now raises NotImplementedError
```

Names the facade does not define are forwarded to Optuna, so
`optuna.integration`, `optuna.artifacts`, `optuna.terminator` and imports such
as `from atune.optuna.storages.journal import JournalFileBackend` resolve to
Optuna's own objects. They need `atune[optuna]`, as do `visualization` and
evaluator-based `importance`, which hand Optuna an in-memory snapshot of the
study. Optuna's objects work with the facade's: `isinstance` accepts either,
`TrialState` and `StudyDirection` compare equal to Optuna's, distributions
compare equal across the two libraries, and an Optuna `TrialPruned` raised by
an integration callback prunes the trial.

{{ code_block("optuna_dropin", section="script", languages=["python"]) }}

The script is
[`examples/python/optuna_dropin.py`](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py),
which `pytest examples/python` runs. The installed-wheel gate
`crates/atune_py/tests/test_optuna_dropin.py` checks every Optuna 5.0.0
export and parameter against the facade, runs one script under both modules,
and pins each row below. `crates/atune_py/tests/test_optuna_corpus.py` runs
fifteen patterns from Optuna's tutorial (conditional and loop-built spaces,
batch ask-and-tell, define-and-run, Hyperband pruning, multi-objective,
constraints, resuming from `sqlite:///`, enqueueing, callbacks and `stop`,
`add_trial` and `FixedTrial`, importance and plots, study management, CMA-ES)
unchanged under both modules: each one gives Optuna's result and stays on atune.

| Optuna behavior | Under `atune.optuna` | Check |
|---|---|---|
| Default sampler and pruner | TPE and the median rule, as in Optuna | [example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py) |
| `report(value, step)` then `should_prune()` | `report` records and never raises; `should_prune` reports the pruner's decision. A pruned trial is recorded pruned even when the objective returns a value. Reporting a step twice warns and keeps the first value, as in Optuna | [example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py) |
| `TPESampler(seed=…)` and other sampler seeds | The seed becomes the study seed; atune derives every seed from it. Without a seed, the study draws one from the operating system, as an unseeded Optuna study is nondeterministic. `load_study` keeps the stored seed | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| Keywords | A keyword you pass keeps Optuna's meaning; one you omit keeps atune's default. A keyword atune cannot honor (`TPESampler(gamma=…)`, `MedianPruner(interval_steps=2)`, `NSGAIISampler(crossover_prob=…)`, …) runs the study on Optuna, as above | [example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py), [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| Custom `BaseSampler` subclasses, `BruteForceSampler`, `PartialFixedSampler`, Optuna's own sampler, pruner or storage objects | Run on Optuna, as above | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| Custom `BasePruner` subclasses, `ThresholdPruner` | Run on atune: `should_prune` calls the pruner's `prune(study, trial)` | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| `SuccessiveHalvingPruner(min_resource="auto")`, `HyperbandPruner(max_resource="auto")` | Resolved as Optuna does, from the completed trials' last steps; no trial is pruned before the first one completes | [example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py), [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| Exceptions in `optimize` | With `n_jobs=1`, the failing trial is recorded `FAIL`, no further trial starts and the exception propagates. With `n_jobs>1`, the remaining trials run first. `catch=`, NaN and non-float results record `FAIL` as Optuna does. An Optuna `TrialPruned` prunes | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| `sqlite:///path.db`, `RDBStorage`, `InMemoryStorage` | atune's own SQLite file at `path.db`, or memory. A file Optuna wrote, or an `RDBStorage` option only SQLAlchemy honors (`engine_kwargs`, heartbeats and their callbacks, `skip_compatibility_check`, `skip_table_creation`), runs on Optuna, unchanged; `copy_study(from_study_name=…, from_storage=<Optuna URL>, to_storage="sqlite:///atune.db")` moves its history to atune | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| Many studies per storage; `delete_study`, `get_all_study_names`, `get_all_study_summaries`, `copy_study` | An `InMemoryStorage` holds any number of named studies. An atune file holds one study; `delete_study` removes the file and its side files after checking the name | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| Several open `ask`s | Supported. The first time a second trial is asked, a study in memory moves to a private temporary SQLite file, which makes each later trial cost about 50 ms; a study in a file needs nothing | [example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py), [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| `CmaEsSampler`, `GPSampler`, `NSGAIISampler`, `NSGAIIISampler` | A study in memory takes its search space from the first completed trial. A study in a file records the space at creation: pass `create_study(search_space={name: distribution})`, or it samples each parameter independently and warns | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| `constraints_func=` | Evaluated for each completed trial and recorded as its constraints (`system_attrs["constraints"]`) | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| `enqueue_trial(params, user_attrs=…)` | Supported. atune numbers a trial when it is asked, so `study.trials` does not list an enqueued trial as `WAITING`; it appears once it starts. When atune has not recorded a categorical value yet, that trial runs in Python: the enqueued values are used and other parameters are drawn uniformly at random | [example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py), [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| `set_metric_names` | Rebuilds a study in memory with its history. Any other study keeps the names in the reserved study attribute `optuna:metric_names`, as Optuna keeps them in a system attribute; the facade hides it from `user_attrs` | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| `set_system_attr`, `create_trial(system_attrs=…)` | atune has no system attributes: `set_system_attr` warns and records a user attribute; `system_attrs` keys other than `constraints` warn and are dropped | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |
| `logging.set_verbosity` | Remembered and applied to real Optuna when plots or importance delegate to it; atune prints no per-trial lines | [example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py) |
| `callbacks=`, `show_progress_bar=` | Optuna's `(study, frozen_trial)` shape; the progress bar uses tqdm when it is installed. With `n_jobs>1` either one warns and the study runs on one worker | [gate](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_py/tests/test_optuna_dropin.py) |

Unknown attributes fall through to the wrapped atune objects, so
`trial.replicate_seed` or `study.param_importance()` remain reachable, and
`create_study` passes atune's own keywords (`n_seeds=`, `metric_names=`,
`seed=`, …) through. An `atune.samplers` or `atune.schedulers` handle is
accepted as `sampler=` or `pruner=`.

{{ code_block("optuna_dropin", section="differences", languages=["python"]) }}

## Port to atune's own API

The rest of this page maps Optuna code onto `import atune` directly.

`Trial.report(value, step)` takes Optuna's argument order, but **raises
`atune.Pruned` itself** when the scheduler stops a trial. Optuna's `report`
never raises `TrialPruned`. Let atune's exception propagate; a subsequent
`should_prune` check is unnecessary. The alias remains useful independently.

{{ code_block("migrate", section="pruning", languages=["python"]) }}

Everything on this page is that snippet's file,
[`examples/python/migrate.py`](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py),
which `pytest examples/python` runs in the documentation workflow (pushes to
`main` and pull requests). Most claims below are calls in
it and each refusal is caught there by type, so this page cannot drift from the
binding without a red gate. It is the **source-level** half of migration; the
storage-level half — moving a study you already have — is
[Optuna interop](optuna-interop.md).

## Familiar names and the raising report

These Optuna spellings name the same argument, method or class object,
and atune's name is the canonical one the reference and the error messages use.
Passing both spellings of one argument raises rather than one of them silently
winning.

| Optuna | atune | Note |
|---|---|---|
| `create_study(pruner=…)` | {{ api("atune.create_study") }}`(scheduler=…)` | A scheduler is the superset: it can pause and fork as well as stop |
| `create_study(study_name=…)` | `create_study(name=…)` | Accepted by {{ api("atune.load_study") }} too |
| `optuna.TrialPruned` | {{ api("atune.Pruned") }} | `atune.TrialPruned is atune.Pruned`; an already-imported Optuna class is also recognized ([optional example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py)) |
| `create_study(directions=[…])` | `create_study(direction=[…])` | Same meaning; passing both raises ([surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py)) |
| `trial.report(value, step)` | {{ api("atune.Trial.report") }} | atune raises `Pruned` itself; Optuna only records ([pruning example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py)) |
| `trial.should_prune()` | {{ api("atune.Trial.should_stop") }} | Identical, including answering `True` for a *paused* trial |

## Six traps

### `report` takes Optuna's order; Rust takes `(step, value)`

`Trial.report(value, step)` is Optuna's order, unchanged, so a migrated
objective keeps its argument order. atune also raises on a stop, as the first
table states. Rust's `TrialCtx::report` takes `(step, value)`, because that is
what its own callers already write. Both forms appear side by side below.

The trap is a call ported from Rust. In Python, `(step, value)` with a float
value raises `TypeError`; when *both* arguments are integral — a reward total, a
token count — it type-checks and **records the pair swapped**, with no warning.
Read every ported `report` call once, by hand.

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
by the CLI's `choice(a, b, c)` space DSL, or by an `atune import` from an
earlier release — reads back as `str`, because the source type was never
written down and cannot be recovered. `atune import` now keeps each choice's
type.

{{ code_block("migrate", section="categorical", languages=["python"]) }}

### `optimize`'s fourth argument is `n_jobs`

The positional order is Optuna's — objective, `n_trials`, `timeout`, `n_jobs`,
`catch`, `callbacks` — so pass `n_jobs` by keyword: `optimize(objective, 100, 4)`
sets a four-second `timeout`, not four workers. Two of those arguments differ in
meaning rather than in spelling:

- **`callbacks=` requires `n_jobs=1`** and raises otherwise. A callback runs on the
  thread that finished the trial and the `Study` handle is not thread-safe, so the
  combination is refused instead of failing inside your callback.
  If a callback raises, later callbacks for that trial are skipped, the run
  continues, and atune re-raises the first Python exception after the run; the
  already recorded trial state does not change.
- **`catch=` only silences the re-raise.** atune's default is already stronger than
  Optuna's fail-fast: the run always completes, every trial whose Python
  objective raises an exception is recorded `failed`, and the first exception
  is re-raised afterwards. `catch=` drops that final raise; it cannot make a
  study end sooner or later.

`gc_after_trial=` and `show_progress_bar=` do not exist.

{{ code_block("migrate", section="loop", languages=["python"]) }}

### A storage spec is a path, not a URL

`sqlite:///study.db` is Optuna's SQLAlchemy URL; atune takes the plain path
`study.db`. `postgresql://…` and `mysql://…` name a server atune has no backend
for. Both are refused with a message naming what to do instead — for the RDB case
that is [Optuna interop](optuna-interop.md), which moves the study rather than
serving it. The same holds for a SQLite file Optuna wrote: atune does not read
Optuna's database, and opening one as atune storage is refused without writing
to it, so give atune a new path and import the study from an Optuna journal.

{{ code_block("migrate", section="storage", languages=["python"]) }}

## Class names are not aliased

In `atune` itself, one name per concept, so the
[catalogue](../reference/catalog.md) stays readable. The Optuna class names
exist only in the `atune.optuna` facade.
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
| `NSGAIIISampler` | `Nsga3` | — | — |
| `GPSampler` | `GpEi` (own GP implementation) | — | — |

Where a **keyword** means exactly what Optuna's means it is spelled Optuna's way —
`sigma0`, `popsize`, `mutation_prob`, `population_size`, `n_startup_trials`,
`n_warmup_steps`, `n_min_trials`, `n_ei_candidates`, `Tpe(multivariate=)`,
`CmaEs(use_separable_cma=, with_margin=, source_trials=)`, `Qmc(qmc_type=, scramble=, seed=)`
and `Nsga3(dividing_parameter=)`. `Tpe(multivariate=)` is on by default here
(`multivariate=False` gives the univariate model); the other settings are off by
default, and a scrambled `Qmc` needs its own `seed`. Three places keep atune's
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
`dict` key — and it has a short `repr`. Two differences:
`study.param_importance()` is a **method** where Optuna's is the free function
`optuna.importance.get_param_importances(study)`, and it uses the original
PED-ANOVA unless you pass `conditional=True` (Optuna 5's default evaluator);
`enqueue(params)` is Optuna's `enqueue_trial`.

{{ code_block("migrate", section="read", languages=["python"]) }}

## Constraints, history, and trial-count stopping

| Optuna | atune | Executable example |
|---|---|---|
| `trial.set_constraint(key, value)` / `constraints` | Same names; finite float-castable values, duplicate keys warn; all declarations share one key set. `FrozenTrial.constraints` stays a canonical list, ordered numeric keys first then lexical names | [surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| Constraint-aware TPE / NSGA-II | `Tpe(constraints=True)`; `Nsga2` uses recorded constraints with a fixed `create_study(search_space=…)` | [surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| `create_trial`, `study.add_trial(s)` | Terminal immutable history; atune distribution dicts, new destination numbers/timestamps. A pruned trial keeps explicit values; without them its value derives from the last intermediate. Failed values are absent. `add_trials` is sequential, not atomic | [surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| `MaxTrialsCallback(n_trials, states=…)` | Same count semantics, including existing history; `states=None` counts all, default counts complete. Callbacks require `n_jobs=1` | [surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| GP sampler; automatic selection; cost-aware search | `GpEi`, `Auto(search_space, n_trials=…, directions=…)`, `Carbs`. Declare `create_study(search_space=…)` for GP-EI, CMA-ES and population models; Auto carries its explicit space and selects once, and its opt-in `gp_cost_budget=` hands GP-EI's asks to TPE once a deterministic per-ask cost estimate exceeds it. Carbs requires performance and an explicitly returned positive minimize cost | [surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| Optional analysis dependencies | NumPy loads only for `trials_dataframe`; install `atune[dataframe]`. Optuna loads when the snapshot adapter is called or your code imports it | [optional example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| Optuna reading tools and plots | `atune.optuna.to_optuna_study(study)` returns an independent in-memory `optuna.Study`; install `atune[optuna]`, plus Plotly for plots. Nothing written to the snapshot flows back | [snapshot example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| Lightning / Stable-Baselines3 / single-file training callbacks | Report metrics through `trial.report` and let pruning leave the objective; [CPU callback guide](training-callbacks.md) | [Lightning](https://github.com/AndrejOrsula/atune/blob/main/examples/python/lightning_callback.py), [Stable-Baselines3](https://github.com/AndrejOrsula/atune/blob/main/examples/python/sb3_callback.py), [single-file loop](https://github.com/AndrejOrsula/atune/blob/main/examples/python/cleanrl_loop.py) |

{{ code_block("migrate", section="surface", languages=["python"]) }}
{{ code_block("migrate", section="optional", languages=["python"]) }}

## What atune does not have

These are absent from `atune` itself. The `atune.optuna` facade provides
`logging`, the deprecated `suggest_*` spellings, `ThresholdPruner`,
`NopPruner` and the study-management functions (`delete_study`, `copy_study`,
`get_all_study_names`, `get_all_study_summaries`) on atune, and runs the rest
on an installed Optuna.

| Optuna | Here instead |
|---|---|
| `BruteForceSampler`, `PartialFixedSampler` | Nothing equivalent. The Python samplers and Rust-only schedulers are in the [catalogue](../reference/catalog.md#samplers) |
| `ThresholdPruner`, a *named* `NopPruner` | Nothing equivalent; omitting `scheduler=` is the no-op |
| `optuna.logging.set_verbosity` | Nothing. The library emits `tracing` events; the binaries choose what to print |
| RDB-server storage (`postgresql://`, `mysql://`) | A journal or SQLite file, moved with [`atune export`](optuna-interop.md); or [`atune serve`](../reference/cli.md#atune-serve) for many machines |
| `delete_study`, `copy_study`, `get_all_study_names`, `get_all_study_summaries` | Nothing to enumerate: one spec, one study. Delete the file |
| Mutating a `FrozenTrial` | Read-only; construct terminal history with `create_trial` instead ([surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py)) |
| `suggest_uniform`, `suggest_loguniform`, `suggest_discrete_uniform` | Deliberately not carried over: `suggest_float(log=True)` and `suggest_float(step=…)` |

## What you gain by moving

The capabilities with no Optuna counterpart (the multi-seed protocol with
held-out re-evaluation, pause-and-fork schedulers, open search spaces, and the
determinism contract) are in [Why atune](../explanation/why-atune.md).

## Next

- [Optuna interop](optuna-interop.md) — move the study itself, in either direction.
- [Python API](../api/python.md) — every signature, generated from the module.
- [Prune and schedule](prune-and-schedule.md) — the schedulers, and the one curve
  mistake that silently ruins a pruning setup.
