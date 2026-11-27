# Migrate from Optuna

Keep supported calls with `atune.optuna`; use atune's API for features beyond
the facade.

## One import: `atune.optuna`

```python
import atune.optuna as optuna  # was: import optuna
```

Supported Optuna 5 calls use atune's native binding. For example, import
`TPESampler` from `atune.optuna.samplers`; this does not load Optuna.

Unsupported samplers or options, Optuna storage or URLs, and Optuna-written
databases fall back to installed Optuna with one `OptunaFallbackWarning` per
reason. Without Optuna, they raise
`NotImplementedError`. Disable fallback to require atune:

```python
import atune.optuna as optuna

optuna.set_fallback(False)  # a study atune cannot run now raises NotImplementedError
```

Unknown names go to Optuna. Install `atune[optuna]` for integrations, artifacts,
journal storage, visualization, and evaluator-based importance; the last two
use an in-memory snapshot. Facade and Optuna states, directions, distributions,
and pruning exceptions interoperate.

{{ code_block("optuna_dropin", section="script", languages=["python"]) }}

The [executable example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/optuna_dropin.py)
demonstrates the facade:

| Optuna behavior | Under `atune.optuna` |
|---|---|
| Defaults and supported keywords | TPE and median pruner by default. Passed keywords keep Optuna's meaning. Omitted ones use atune defaults. Unsupported options fall back to Optuna |
| `report(value, step)` and `should_prune()` | `report` records without raising. `should_prune` returns the decision. A trial is pruned even if the objective returns a value |
| Unsupported samplers, options or Optuna objects | Delegate to installed Optuna. Unsupported options include sampler/pruner parameters atune cannot honor |
| Successive Halving and Hyperband `"auto"` bounds | Resolved from completed trials' last steps. No pruning happens before the first completion |
| Several open `ask`s | Supported. A memory study moves to a private SQLite file when a second trial is asked |
| CMA-ES, GP and NSGA samplers | For file storage, declare `search_space` at study creation. Otherwise parameters are sampled independently with a warning |
| `constraints_func=` | Recorded as `system_attrs["constraints"]` on completed trials |
| `enqueue_trial` | Enqueued trials appear only when they start. Until a categorical space is known, values run in Python and other parameters are uniform |
| System attributes and metric names | atune stores metric names in a reserved study attribute. Unsupported system attributes warn and are dropped |
| `callbacks=`, `show_progress_bar=` | With `n_jobs>1`, either warns and runs on one worker |

Unknown attributes reach wrapped atune objects. `create_study` also accepts
atune keywords (`n_seeds=`, `metric_names=`, `seed=`); pass atune handles as
`sampler=` and `pruner=`.

{{ code_block("optuna_dropin", section="differences", languages=["python"]) }}

## Port to atune's own API

`Trial.report(value, step)` keeps Optuna's argument order, but **raises
`atune.Pruned` itself** when the scheduler stops a trial. Optuna's `report`
does not raise `TrialPruned`. Let atune's exception propagate; you do not need
to call `should_prune` afterward. The alias remains useful independently.

{{ code_block("migrate", section="pruning", languages=["python"]) }}

The snippet comes from
[`examples/python/migrate.py`](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py).
It exercises source migration; [Optuna interop](optuna-interop.md) covers
moving stored studies.

## Familiar names and the raising report

These Optuna spellings alias atune arguments, methods, or classes. Atune's
names appear in references and errors. Passing both spellings of an argument
raises.

| Optuna | atune | Note |
|---|---|---|
| `create_study(pruner=…)` | {{ api("atune.create_study") }}`(scheduler=…)` | A scheduler is the superset: it can pause and fork as well as stop |
| `create_study(study_name=…)` | `create_study(name=…)` | Accepted by {{ api("atune.load_study") }} too |
| `optuna.TrialPruned` | {{ api("atune.Pruned") }} | `atune.TrialPruned is atune.Pruned`. An already-imported Optuna class is also recognized |
| `create_study(directions=[…])` | `create_study(direction=[…])` | Same meaning. Passing both raises |
| `trial.report(value, step)` | {{ api("atune.Trial.report") }} | atune raises `Pruned` itself. Optuna only records |
| `trial.should_prune()` | {{ api("atune.Trial.should_stop") }} | Identical, including answering `True` for a *paused* trial |

## Six traps

### `report` takes Optuna's order; Rust takes `(step, value)`

Python keeps Optuna's `Trial.report(value, step)` order. Rust's
`TrialCtx::report` uses `(step, value)`; both forms appear below.

This can happen when porting a call from Rust. In Python, `(step, value)` with a
float value raises `TypeError`. If both arguments are integers, such as a reward
total and a token count, the call succeeds but **records the pair swapped** with
no warning. Check each ported `report` call.

{{ code_block("migrate", section="report", languages=["python"]) }}

### One storage spec holds one study

One Optuna storage file can hold several named studies; an atune storage spec
holds one. Reusing it for a second study **raises**. Reopen with
`load_study(spec)`, or use `create_study(..., load_if_exists=True)` to create or
resume. See [Storage](../concepts/storage.md#one-storage-spec-one-study).

{{ code_block("migrate", section="one_study", languages=["python"]) }}

### Determinism is the study seed

`TPESampler(seed=7)` **raises** and names the supported setting:
`create_study(seed=…)`. Atune derives per-trial sampler, scheduler, and
objective seeds from the study seed, so a per-sampler seed is not used. See
[Determinism](../concepts/determinism.md).

{{ code_block("migrate", section="seed", languages=["python"]) }}

### A categorical reads back as its own type

Categoricals keep their types inside the objective and in `study.best_params`.
Each choice stores a stable label and its exact bool, int, finite-float, or
string value; labels are never parsed. Numeric-looking strings stay strings.
Other types are refused by `suggest_categorical`, while Optuna accepts them
with a warning.

**Legacy labels-only categories.** A categorical recorded as labels only by
the CLI's `choice(a, b, c)` space DSL, or by `atune import` from an earlier
release, reads back as `str`. The source type was not stored and cannot be
recovered. `atune import` now keeps each choice's type.

{{ code_block("migrate", section="categorical", languages=["python"]) }}

### `optimize`'s fourth argument is `n_jobs`

The positional order is Optuna's: objective, `n_trials`, `timeout`, `n_jobs`,
`catch`, `callbacks`. Pass `n_jobs` by keyword because
`optimize(objective, 100, 4)` sets a four-second timeout. Callback and exception
handling differ:

- **`callbacks=` requires `n_jobs=1`** because callbacks run on the finishing
  thread and `Study` is not thread-safe. If one raises, later callbacks for that
  trial are skipped; the run continues and re-raises the first callback error.
  The recorded trial state is unchanged.
- **`catch=` silences the final re-raise.** Atune runs all trials, records
  objective exceptions as `failed`, then re-raises the first. `catch=` suppresses
  that raise without changing when the study ends.

`gc_after_trial=` and `show_progress_bar=` do not exist.

{{ code_block("migrate", section="loop", languages=["python"]) }}

### A storage spec is a path, not a URL

Atune takes a path such as `study.db`, not Optuna's `sqlite:///study.db` URL.
It has no `postgresql://` or `mysql://` backend, and refuses Optuna-written
SQLite files without modifying them. To move those studies, export an Optuna
RDB to a journal and [import it](optuna-interop.md) into atune at a new path.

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

Keywords with Optuna's meaning keep its spelling: `sigma0`, `popsize`,
`mutation_prob`, `population_size`, `n_startup_trials`, `n_warmup_steps`,
`n_min_trials`, `n_ei_candidates`, `Tpe(multivariate=)`,
`CmaEs(use_separable_cma=, with_margin=, source_trials=)`,
`Qmc(qmc_type=, scramble=, seed=)`, and `Nsga3(dividing_parameter=)`.
`Tpe(multivariate=)` defaults to `True` (`False` selects the univariate model);
other settings are off by default. Scrambled `Qmc` needs its own `seed`.
Three settings keep atune's spelling or defaults because they mean something
different:

- `Wilcoxon(min_pairs=)` counts paired observations, not Optuna's
  `n_startup_steps` steps;
- `Nsga2(crossover_eta=, mutation_eta=)` are keywords where Optuna configures SBX
  and polynomial mutation through operator *objects*;
- `Asha(min_resource, max_resource, reduction_factor=3)` requires both bounds
  positionally, where Optuna infers `min_resource="auto"`, and defaults the factor
  to 3 where Optuna defaults to 4. Pass `reduction_factor=4` for Optuna's ladder.

{{ code_block("migrate", section="names", languages=["python"]) }}

## Reading the study back

`study.trials`, `intermediate_values` (`dict[int, float]`), and user attrs work
as in Optuna. `get_trials(states=…)` accepts {{ api("atune.TrialState") }}
members or lowercase strings. `FrozenTrial` is a value: reads compare equal,
hash alike, work as `dict` keys, and have a short `repr`. Atune's
`study.param_importance()` method uses the original PED-ANOVA unless
`conditional=True` (Optuna 5's default evaluator); Optuna's free function is
`optuna.importance.get_param_importances(study)`. Atune's `enqueue(params)` is
Optuna's `enqueue_trial`.

{{ code_block("migrate", section="read", languages=["python"]) }}

## Constraints, history, and trial-count stopping

| Optuna | atune |
|---|---|
| `trial.set_constraint(key, value)` / `constraints` | Same names. Values must cast to finite floats. Duplicate keys warn, and all declarations share one key set. `FrozenTrial.constraints` is a canonical list with numeric keys first, then lexical names |
| Constraint-aware TPE / NSGA-II | `Tpe(constraints=True)`. `Nsga2` uses recorded constraints with a fixed `create_study(search_space=…)` |
| `create_trial`, `study.add_trial(s)` | Terminal immutable history with atune distribution dicts and new destination numbers and timestamps. Pruned trials keep explicit values or use the last intermediate. Failed values are absent. `add_trials` is sequential, not atomic |
| `MaxTrialsCallback(n_trials, states=…)` | Same count semantics, including existing history. `states=None` counts all, the default counts complete trials. Callbacks require `n_jobs=1` |
| GP sampler, automatic selection and cost-aware search | `GpEi`, `Auto(search_space, n_trials=…, directions=…)`, `Carbs`. Declare `create_study(search_space=…)` for GP-EI, CMA-ES and population models. Auto keeps its explicit space and selects once. Its optional `gp_cost_budget=` switches asks from GP-EI to TPE when the deterministic per-ask cost estimate exceeds the budget. Carbs requires performance and an explicitly returned positive minimize cost |
| Optional analysis dependencies | Native `Study.trials_dataframe` uses NumPy from `atune[dataframe]`. The Optuna-compatible method returns a pandas DataFrame and requires `pandas`. The snapshot adapter loads Optuna when called |
| Optuna reading tools and plots | `atune.optuna.to_optuna_study(study)` returns an independent in-memory `optuna.Study`. Install `atune[optuna]` and Plotly for plots. Snapshot writes do not flow back |
| Lightning / Stable-Baselines3 / single-file training callbacks | Report metrics through `trial.report` and let pruning leave the objective; [CPU callback guide](training-callbacks.md) | [Lightning](https://github.com/AndrejOrsula/atune/blob/main/examples/python/lightning_callback.py), [Stable-Baselines3](https://github.com/AndrejOrsula/atune/blob/main/examples/python/sb3_callback.py), [single-file loop](https://github.com/AndrejOrsula/atune/blob/main/examples/python/cleanrl_loop.py) |

{{ code_block("migrate", section="surface", languages=["python"]) }}
{{ code_block("migrate", section="optional", languages=["python"]) }}

## What atune does not have

These features are not in `atune` itself. The facade provides `logging`,
deprecated `suggest_*` spellings, `ThresholdPruner`, `NopPruner`, and study
management (`delete_study`, `copy_study`, `get_all_study_names`,
`get_all_study_summaries`). Other unsupported operations use installed Optuna.

| Optuna | Here instead |
|---|---|
| `BruteForceSampler`, `PartialFixedSampler` | Nothing equivalent. The Python samplers and Rust-only schedulers are in the [catalogue](../reference/catalog.md#samplers) |
| `ThresholdPruner`, a *named* `NopPruner` | Nothing equivalent; omitting `scheduler=` is the no-op |
| `optuna.logging.set_verbosity` | Nothing. The library emits `tracing` events; the binaries choose what to print |
| RDB-server storage (`postgresql://`, `mysql://`) | A journal or SQLite file, moved with [`atune export`](optuna-interop.md); or [`atune serve`](../reference/cli.md#atune-serve) for many machines |
| `delete_study`, `copy_study`, `get_all_study_names`, `get_all_study_summaries` | Nothing to enumerate: one spec, one study. Delete the file |
| Mutating a `FrozenTrial` | Read-only. Construct terminal history with `create_trial` instead |
| `suggest_uniform`, `suggest_loguniform`, `suggest_discrete_uniform` | Deliberately not carried over: `suggest_float(log=True)` and `suggest_float(step=…)` |

<a id="what-you-gain-by-moving"></a>
## Features beyond Optuna

The multi-seed protocol, held-out re-evaluation, pause-and-fork schedulers,
open search spaces, and determinism contract have no Optuna counterpart. See
[Why atune](../explanation/why-atune.md).

## Next

- [Optuna interop](optuna-interop.md)
- [Python API](../api/python.md)
- [Prune and schedule](prune-and-schedule.md)
