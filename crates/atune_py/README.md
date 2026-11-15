# atune (Python)

Python bindings for [atune](https://github.com/AndrejOrsula/atune), a
Rust-native, RL-first hyperparameter-optimization framework.

> **Nothing is on PyPI yet.** No version has been published and no API is
> stable. Build the wheel from a clone with
> [maturin](https://www.maturin.rs/) — the
> [install guide](https://andrejorsula.github.io/atune/latest/tutorial/install/)
> has the exact commands.

```python
import atune

study = atune.create_study(
    direction="minimize",
    sampler=atune.samplers.Tpe(),
    seed=42,
)

def objective(trial: atune.Trial) -> float:
    x = trial.suggest_float("x", -5.12, 5.12)
    return x * x

study.optimize(objective, n_trials=100, n_jobs=8)
best = study.best_trial  # None until a trial completes
if best is not None:
    print(best.value, best.params)
```

Existing Optuna 5 code can run unchanged apart from its import:

```python
import atune.optuna as optuna  # was: import optuna
```

The facade maps Optuna's names onto this package. A study that needs
something atune lacks runs on an installed Optuna and warns
(`OptunaFallbackWarning`); `atune.optuna.set_fallback(False)` turns that into
an error. See
[Migrate from Optuna](https://andrejorsula.github.io/atune/latest/howto/migrate-from-optuna/).

## Security boundary

Python objective callbacks are arbitrary operator code in the atune process.
They run with the same OS privileges, environment, filesystem, and network
access as the launcher; atune does not sandbox callbacks. For untrusted
workloads, run the whole tuner in an external OS/container/VM/job sandbox with
a dedicated unprivileged identity and explicit resource and network-egress
limits.

## Features

- **The live objective path**: `create_study`, `Study.optimize`/`ask`/`tell`,
  the `Trial` suggest API with `report`/`should_stop`/checkpoints, `best_trial`,
  `FrozenTrial`, and the `Pruned`/`Paused`/`AtuneError` exceptions. On
  GIL-enabled CPython, the GIL is released around Rust ask/tell bookkeeping and
  re-taken only for each objective call, so `n_jobs` gives real parallel
  bookkeeping while Python objective calls serialize on the GIL. Outside
  `optimize`, the study reads and the user-attribute accessors also release
  the GIL around storage, so other Python threads keep running while one of
  them waits on disk. `create_study` and `load_study` release it while they
  open storage, since a journal open can wait for another writer's lock; the
  recovery a load then performs keeps it. Selected `Trial` operations also
  detach during core context work; other trial accessors, `ask`, `tell`, and
  history import still hold the GIL. Free-threaded CPython builds are not shipped.
- **Run-loop behavior**: `n_trials=None` runs until something else stops the
  study; `timeout` means start no new trial after the deadline, while any
  in-flight trial finishes. `max_resource=` (keyword-only) stops starting
  trials once this call's trials have been charged that many units of the
  study's `create_study(resource_unit=...)` (environment steps by default),
  counted from `Trial.report` steps less any fork's inherited prefix; the
  crossing trial finishes. `Study.stop()` makes the same request from an
  objective or callback. Callbacks run once per finished trial and need `n_jobs=1`. `catch` only
  drops the final re-raise: a Python exception from an objective still records
  that trial as `failed`, and the run completes either way. `gc_after_trial`
  and `show_progress_bar` are absent.
- **Parked `ask`/`tell` cleanup**: Dropping an untold trial during normal cleanup
  finalizes it as `failed`. If Rust is already unwinding, atune defers
  finalization callbacks, then drops the parked context and lease; the trial can
  remain `running` until cleanup retries after unwind or stale-lease failover.
  PyO3's normal unraisable-error boundary handles panics during Python object
  deallocation; atune adds no panic catch there.
- **Samplers** (`atune.samplers`): `Random`, `Grid` (exhaustive over a
  `search_space` dict), `Tpe`, `Qmc`, `Dehb`, `Nsga2` (multi-objective),
  `Nsga3` (many-objective, with reference-point niching), `CmaEs`, `GpEi`,
  `Carbs`, and the `Auto` selection factory. `Auto` takes
  explicit distribution descriptions, a trial budget, and directions; it
  selects once using the facade's rule ladder. `Carbs` needs two objectives,
  performance and an explicitly returned positive minimize cost.
  Every sampler except a scrambled `Qmc` is seedless — determinism is the
  study seed passed to `create_study(seed=...)`, from which every per-trial
  sampler seed is derived. `Qmc(scramble=True)` needs its own `seed=`, because
  a sampler does not see the study seed. (`Random` and `Tpe` keep Optuna's `seed=` keyword in
  their signatures and **raise** if you pass it, naming
  `create_study(seed=...)` — a keyword that was accepted and ignored made those
  scripts quietly mean something else.)
- **Schedulers** (`atune.schedulers`): the `Median`/`Percentile` pruners (with a
  variance-aware variant), `Asha`, `Hyperband`, the `Wilcoxon` signed-rank
  pruner, the `Patient` decorator (which wraps another scheduler), and `Pbt`
  (which forks by default and restarts with `restart="fresh"` or
  `restart="shrink_perturb", shrink=..., noise=...`; the child reads
  `Trial.restart`), and `Pb2`, the same exploit with a time-varying GP-UCB
  explore step and six opt-in model fixes (`estimated_noise`, `round_time`,
  `segments`, `start_fitness`, `sibling_diversity`, `trust_region`), and
  `FreezeThaw(interval, *, min_points=4, reduction_factor=2, kappa=1.0, objective=0)`,
  which pauses a trial whose extrapolated learning-curve asymptote is not
  competitive (`Trial.report` raises `atune.Paused`) and later resumes the most
  promising paused trial, which continues from `Trial.parent_step`.
- **In-run populations** (`atune.pb2`): `InRunPopulation(search_space, members, seed=...)` schedules learners sharing one run, using `explore="pb2"` (default)
  or `explore="perturb"`. `Ipbt(search_space, members, budget, initial_step, seed=...)` adds oversampling, stagnation restarts and archived winners.
  Both take float/int distribution description dicts, default to maximizing
  fitness, and expose the Rust builder settings as keyword arguments. The host
  owns learners and checkpoints: apply returned exploit/action dicts before
  installing parameters. `snapshot()` returns UTF-8 JSON bytes of the complete
  Rust `StateBlob`; `restore(bytes)` requires matching space, seed and settings.
  GP decisions release the GIL; these controllers invoke no Python callbacks.
- **Online tuning**: `OnlineTuner(clusters, *, direction="maximize", seed=0, policy=None, flush_every=None)` returns an owned dict from each `suggest()`;
  call `observe(round_return)` once per round. `Mabc` supplies clustered UCB and
  `PbtLite` deterministic scalar perturbation. Snapshots use the same compact
  `StateBlob` bytes as Rust; `restore(bytes)` restores in place into a tuner
  with the same clusters and policy, and the snapshot's direction, seed and
  flush interval replace its own. Callback-driven `drive_round` and RNG-object
  `round_rng` are not exposed because Python has no counterpart to those Rust
  types.
- **Declared spaces**: `create_study(search_space={name: description, ...})`
  records a fixed space using the same dicts `FrozenTrial.distributions` returns.
  NSGA-II, GP-EI, CARBS, CMA-ES, and DEHB need this to run their joint models or
  population updates; an omitted space keeps their existing independent draw
  fallback. `Auto` carries its explicit space into the study automatically.
  Objective suggestions must match the declared distributions. A reopened
  study uses its stored space; a different explicit space or Auto input is refused.
- **Multi-objective and constraints**: `create_study(direction=[...])` or
  `directions=[...]`, `metric_names`, `Study.best_trials`/`pareto_front`.
  `Trial.set_constraint(key, value)` accepts float-castable finite values;
  repeated keys warn and keep their first value. `Trial.constraints` returns a
  dict copy. Values are buffered until evaluation ends or `tell` runs, then
  written through Rust's canonical `record_constraints` seam. Decimal keys
  sort first by numeric value (lexical ties), other keys lexically, matching
  Optuna import. Every declared vector must have the same key set.
  The Python-owned study/trial attribute `atune_py.constraint_keys` persists this
  ordering; Python setters reserve it. Canonical-only Rust/imported histories
  without this metadata use positional keys `"0"`, `"1"`, … . Establish the first declaration serially before
  independent processes write to the same study. `FrozenTrial.constraints`
  stays a canonical list, or `None` for no declaration. `Tpe(constraints=True)`
  opts into feasibility-first sampling; `Nsga2` always reads constraints.
  Unlike Optuna, infinities are refused because canonical JSON state requires
  finite values.
- **Durable studies**: `create_study(storage=...)` takes a spec string —
  `":memory:"` (the default), a `*.atj` journal file, a `*.db` SQLite
  database, or `atune://host:port` for a study served by the CLI's
  `atune serve --storage <spec>` on another process or machine (the binding is
  a client only and starts no server; the protocol is plaintext TCP with no
  authentication and no TLS). One storage spec holds exactly one study: `create_study` refuses to
  create a second one in a non-empty storage, `atune.load_study(spec)` reopens the
  one that is there, and `create_study(..., load_if_exists=True)` does either as
  needed — so rerunning the same script against the same file is a resume.
  The Rust read-only `StudyReader` observer is not exposed as a Python API;
  `load_study(...)` returns the regular, potentially mutating `Study` handle.
- **Multi-seed**: `create_study(n_seeds=..., n_test_seeds=..., aggregate=..., pairing=...)` and `Study.reevaluate`, the
  held-out-seed re-evaluation stage that exposes overfitting, with its two
  population-training siblings `Study.evaluate_checkpoints` (the latest
  checkpoint, evaluated without training) and `Study.replay_recipes` (the
  recipe, retrained), which the objective tells apart through
  `Trial.evaluation` and `Trial.recipe`.
- **Warm start**: `Study.enqueue({...})` fixes a configuration for the next
  trial, ahead of anything the sampler would have drawn.
  `create_trial` constructs immutable terminal history; `Study.add_trial(s)`
  validates and appends it without evaluation or consuming that queue. Use
  atune's distribution description dicts (the shape `FrozenTrial.distributions`
  returns), not Optuna distribution objects. Only complete, pruned, and failed
  trials are supported. A pruned trial keeps explicit values; without them its
  value comes from the last intermediate report. Failed trials have no values.
  Destination numbers and timestamps are assigned
  by the backend; the memory backend's default clock is deterministic.
  `add_trials` appends in iterable order and is not an atomic batch.
  `MaxTrialsCallback(n_trials, states=("complete",))` returns an opaque callable
  and counts existing history
  too; `states=None` counts all states. Callbacks require `n_jobs=1`.
- **Open search spaces**: `Trial.suggest_open_float(...)` /
  `Trial.suggest_open_int(...)` declare a bound as a guess — with the
  `around`/`times`/`plus`/`sides`/`limit` keywords — and the range then
  *grows during the study* whenever the best trials crowd its edge, bounded,
  journaled, and recorded per trial.
- **Optuna-familiar names**: five of Optuna's spellings are accepted for
  atune's, so the most common mechanical edits in a migrated script are not
  needed — `create_study(pruner=...)` for `scheduler=`, `directions=` for
  `direction=`, `study_name=` for
  `name=` (on `load_study` too), `atune.TrialPruned` **is** `atune.Pruned`, and
  `Trial.should_prune()` **is** `Trial.should_stop()`. The canonical names are
  atune's; passing both spellings of one argument raises rather than picking
  one. Class names are not aliased — the catalogue stays one name per concept —
  and constructor keywords use Optuna's spelling wherever the meaning is
  identical (`CmaEs(sigma0=, popsize=)`, `Median(n_min_trials=)`,
  `Nsga2(mutation_prob=)`).
  An already-imported `optuna.TrialPruned` is recognized lazily too; atune
  never imports Optuna itself.
- **Optuna-familiar types**: `atune.TrialState` and `atune.StudyDirection` are
  `str` enums, so `trial.state == "complete"` and
  `trial.state == atune.TrialState.COMPLETE` are both true and either may be
  used. `atune.__version__` is the crate version the wheel was built from.
- **Analysis**: `Study.trials_dataframe()` (a dict with NumPy arrays for numeric
  and objective columns and Python lists for `state` and categorical columns),
  `Study.param_importance()` (PED-ANOVA, deterministic and closed-form),
  `Study.lineage()` (each node's parent, fork and restart flags, restart mode,
  and fork step), `Study.recipe(trial_number)` (the trial's root-to-leaf
  population-training schedule as an `atune.recipe` dict),
  `Study.resource_ledger()` (each trial's trained, lineage, and age resource
  and its stored evaluation replicates), `Study.diagnose(sampler=None)` (the
  `atune doctor` engine: the same dict `atune doctor --format json` prints,
  with `sampler` spelled as the CLI's `--sampler`),
  `FrozenTrial.intermediates`, and manual
  `tell(..., state="pruned"/"failed")`.
  NumPy is optional: install `atune[dataframe]` for dataframe export. Importing
  atune and optimizing do not import NumPy.
- **Optuna reading snapshot**: install `atune[optuna]` and call
  `atune.optuna.to_optuna_study(study)` to copy trials into an independent
  in-memory `optuna.Study` for Optuna's reading tools and plots. atune storage
  stays the source of truth; nothing written to the copy flows back. Optuna
  imports only when the adapter is called. Plotting also needs Plotly, and
  the default importance evaluator needs scikit-learn. Small CPU Lightning,
  Stable-Baselines3 and CleanRL-style examples live in `examples/python/` and
  run against hash-pinned dependencies in private CI.
  `FrozenTrial.categorical_labels` exposes the exact stored choice labels and
  selected label used by the adapter, including custom Rust labels.
- **Optuna files** (no Optuna install needed): `Study.export_optuna_journal(path)`
  and `Study.export_optuna_rdb(path)` write the Optuna journal file and
  RDB-sqlite database `atune export --optuna` and `--optuna-rdb` write, and
  `atune.import_optuna_journal(path, storage, *, max_source_bytes=None, max_line_bytes=None, max_operations=None, max_model_entries=None)` is
  `atune import`: it
  replays an Optuna journal into a storage spec in one atomic batch and returns
  an `OptunaImportReport` (`parsed`, `attempted`, `committed`, `incompatible`,
  `studies`, `trials`, `skipped_total`, `skipped`). Categorical choices keep
  their scalar type both ways.

Every script in the repository's `examples/python/` runs as a test, and each
with a Rust twin is compared against it bit for bit.

Licensed under Apache-2.0 OR MIT.
