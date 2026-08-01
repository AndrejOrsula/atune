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

## Features

- **The live objective path**: `create_study`, `Study.optimize`/`ask`/`tell`,
  the `Trial` suggest API with `report`/`should_stop`/checkpoints, `best_trial`,
  `FrozenTrial`, and the `Pruned`/`Paused`/`AtuneError` exceptions. The GIL is
  released around the Rust ask/tell bookkeeping and re-taken only for each
  objective call, so `n_jobs` gives real parallel bookkeeping with objectives
  serialized on the GIL.
- **Samplers** (`atune.samplers`): `Random`, `Tpe`, `Qmc`, `Dehb`, `Nsga2`
  (multi-objective) and `CmaEs`. Every sampler is seedless — determinism is the
  study seed passed to `create_study(seed=...)`, from which every per-trial
  sampler seed is derived. (`Random` and `Tpe` accept a `seed=` for Optuna
  familiarity and ignore it.)
- **Schedulers** (`atune.schedulers`): the `Median`/`Percentile` pruners (with a
  variance-aware variant), `Asha`, `Hyperband`, the `Wilcoxon` signed-rank
  pruner, the `Patient` decorator (which wraps another scheduler), and `Pbt`.
- **Multi-objective**: `create_study(direction=[...])`, `metric_names`,
  `Study.best_trials`/`pareto_front`.
- **Durable studies**: `create_study(storage=...)` takes a spec string —
  `":memory:"` (the default), a `*.atj` journal file, or a `*.db` SQLite
  database. Each call creates a *new* study in that backend; resuming an
  existing one has no Python entry point yet.
- **Multi-seed**: `create_study(n_seeds=...,
  n_test_seeds=..., aggregate=..., pairing=...)` and `Study.reevaluate`, the
  held-out-seed re-evaluation stage that exposes overfitting.
- **Analysis**: `Study.trials_dataframe()` (a `dict` of `numpy` arrays),
  `Study.param_importance()` (PED-ANOVA, deterministic and closed-form),
  `Study.lineage()`, `FrozenTrial.intermediates`, and manual
  `tell(..., state="pruned"/"failed")`.

The Rust library carries more than this — the `Grid`, `GpEi` and `Carbs`
samplers, the `FreezeThaw` and `Pb2` schedulers, the Optuna journal/RDB interop
and the network storage backend have no Python binding yet.

`examples/python/` in the repository has `rastrigin.py`, `pruning.py`,
`multiseed.py`, `multiobjective.py` and `pbt.py`; each is run as a test, and the
Rastrigin one is compared against its Rust twin float for float.

Licensed under Apache-2.0 OR MIT.
