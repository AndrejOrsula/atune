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
print(study.best_trial.value, study.best_trial.params)
```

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
  `FrozenTrial`, and the `Pruned`/`Paused`/`AtuneError` exceptions. The GIL is
  released around the Rust ask/tell bookkeeping and re-taken only for each
  objective call, so `n_jobs` gives real parallel bookkeeping with objectives
  serialized on the GIL.
- **The run loop**: `optimize(objective, n_trials=None, timeout=None, n_jobs=1, catch=None, callbacks=None)` — Optuna's signature and positional order.
  `n_trials=None` runs until something else stops the study; `timeout` is a
  wall-clock budget in seconds meaning "start no new trial after the deadline"
  (a trial in flight always finishes); `Study.stop()` is the same request made
  by hand, from an objective or a callback; `callbacks` are Optuna's
  `callback(study, frozen_trial)`, one call per finished trial. `catch` is
  accepted and validated, and all it can change is the silence at the end: a
  raising trial is recorded `failed` and the run completes either way, which is
  already stronger than Optuna's fail-fast default. `gc_after_trial` and
  `show_progress_bar` are deliberately absent.
- **Samplers** (`atune.samplers`): `Random`, `Grid` (exhaustive over a
  `search_space` dict), `Tpe`, `Qmc`, `Dehb`, `Nsga2` (multi-objective) and
  `CmaEs`. Every sampler is seedless — determinism is the
  study seed passed to `create_study(seed=...)`, from which every per-trial
  sampler seed is derived. (`Random` and `Tpe` keep Optuna's `seed=` keyword in
  their signatures and **raise** if you pass it, naming
  `create_study(seed=...)` — a keyword that was accepted and ignored made those
  scripts quietly mean something else.)
- **Schedulers** (`atune.schedulers`): the `Median`/`Percentile` pruners (with a
  variance-aware variant), `Asha`, `Hyperband`, the `Wilcoxon` signed-rank
  pruner, the `Patient` decorator (which wraps another scheduler), and `Pbt`.
- **Multi-objective**: `create_study(direction=[...])`, `metric_names`,
  `Study.best_trials`/`pareto_front`. `FrozenTrial.constraints` is a read-only
  view of canonical constraint values when a producer recorded them; `None`
  means no declaration. Python's live `Trial` does not yet expose
  `record_constraints`, so a Python objective cannot declare post-evaluation
  constraints through that side-channel. Use a search-space restriction, fail a
  hard-violating trial, or model the violation as another objective (which is
  not equivalent to canonical feasibility-first ranking).
- **Durable studies**: `create_study(storage=...)` takes a spec string —
  `":memory:"` (the default), a `*.atj` journal file, or a `*.db` SQLite
  database. One storage spec holds exactly one study: `create_study` refuses to
  create a second one in a non-empty storage, `atune.load_study(spec)` reopens the
  one that is there, and `create_study(..., load_if_exists=True)` does either as
  needed — so rerunning the same script against the same file is a resume.
  The Rust read-only `StudyReader` observer is not exposed as a Python API;
  `load_study(...)` returns the regular, potentially mutating `Study` handle.
- **Multi-seed**: `create_study(n_seeds=..., n_test_seeds=..., aggregate=..., pairing=...)` and `Study.reevaluate`, the
  held-out-seed re-evaluation stage that exposes overfitting.
- **Warm start**: `Study.enqueue({...})` fixes a configuration for the next
  trial, ahead of anything the sampler would have drawn.
- **Open search spaces**: `Trial.suggest_open_float(...)` /
  `Trial.suggest_open_int(...)` declare a bound as a guess — with the
  `around`/`times`/`plus`/`sides`/`limit` keywords — and the range then
  *grows during the study* whenever the best trials crowd its edge, bounded,
  journaled, and recorded per trial.
- **Optuna-familiar names**: four of Optuna's spellings are accepted for
  atune's, so the most common mechanical edits in a migrated script are not
  needed — `create_study(pruner=...)` for `scheduler=`, `study_name=` for
  `name=` (on `load_study` too), `atune.TrialPruned` **is** `atune.Pruned`, and
  `Trial.should_prune()` **is** `Trial.should_stop()`. The canonical names are
  atune's; passing both spellings of one argument raises rather than picking
  one. Class names are not aliased — the catalogue stays one name per concept —
  and constructor keywords use Optuna's spelling wherever the meaning is
  identical (`CmaEs(sigma0=, popsize=)`, `Median(n_min_trials=)`,
  `Nsga2(mutation_prob=)`).
- **Optuna-familiar types**: `atune.TrialState` and `atune.StudyDirection` are
  `str` enums, so `trial.state == "complete"` and
  `trial.state == atune.TrialState.COMPLETE` are both true and either may be
  used. `atune.__version__` is the crate version the wheel was built from.
- **Analysis**: `Study.trials_dataframe()` (a dict with NumPy arrays for numeric
  and objective columns and Python lists for `state` and categorical columns),
  `Study.param_importance()` (PED-ANOVA, deterministic and closed-form),
  `Study.lineage()`, `FrozenTrial.intermediates`, and manual
  `tell(..., state="pruned"/"failed")`.

The Rust library carries more than this — the `GpEi` and `Carbs` samplers, the
`FreezeThaw` and `Pb2` schedulers, the Optuna journal/RDB interop, the network
storage backend and the `diagnose` study doctor have no Python binding yet.

`examples/python/` in the repository has `rastrigin.py`, `pruning.py`,
`multiseed.py`, `multiobjective.py`, `pbt.py`, `open_range.py`, `resume.py`
and `migrate.py`; each is run as a test, and each except `migrate.py` (an
Optuna-import walkthrough with no Rust twin) is compared against its Rust
twin float for float — `open_range.py` with the growth trajectory inside the
compared block.

Licensed under Apache-2.0 OR MIT.
