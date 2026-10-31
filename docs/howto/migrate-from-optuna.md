# Migrate from Optuna

**Goal: run the Optuna code you already have, and know the six places where it
means something else.**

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
| `create_trial`, `study.add_trial(s)` | Terminal immutable history; atune distribution dicts, new destination numbers/timestamps. Pruned values derive from the last intermediate; failed values are absent. `add_trials` is sequential, not atomic | [surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| `MaxTrialsCallback(n_trials, states=…)` | Same count semantics, including existing history; `states=None` counts all, default counts complete. Callbacks require `n_jobs=1` | [surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| GP sampler; automatic selection; cost-aware search | `GpEi`, `Auto(search_space, n_trials=…, directions=…)`, `Carbs`. Declare `create_study(search_space=…)` for GP-EI, CMA-ES and population models; Auto carries its explicit space and selects once, and its opt-in `gp_cost_budget=` hands GP-EI's asks to TPE once a deterministic per-ask cost estimate exceeds it. Carbs requires performance and an explicitly returned positive minimize cost | [surface example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| Optional analysis dependencies | NumPy loads only for `trials_dataframe`; install `atune[dataframe]`. Optuna loads when the snapshot adapter is called or your code imports it | [optional example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| Optuna reading tools and plots | `atune.optuna.to_optuna_study(study)` returns an independent in-memory `optuna.Study`; install `atune[optuna]`, plus Plotly for plots. Nothing written to the snapshot flows back | [snapshot example](https://github.com/AndrejOrsula/atune/blob/main/examples/python/migrate.py) |
| Lightning / Stable-Baselines3 / single-file training callbacks | Report metrics through `trial.report` and let pruning leave the objective; [CPU callback guide](training-callbacks.md) | [Lightning](https://github.com/AndrejOrsula/atune/blob/main/examples/python/lightning_callback.py), [Stable-Baselines3](https://github.com/AndrejOrsula/atune/blob/main/examples/python/sb3_callback.py), [single-file loop](https://github.com/AndrejOrsula/atune/blob/main/examples/python/cleanrl_loop.py) |

{{ code_block("migrate", section="surface", languages=["python"]) }}
{{ code_block("migrate", section="optional", languages=["python"]) }}

## What atune does not have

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
