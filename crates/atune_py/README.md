# atune (Python)

Python bindings for [atune](https://github.com/AndrejOrsula/atune), a
Rust-native, RL-first hyperparameter-optimization framework.

```python
import atune

study = atune.create_study(
    direction="minimize",
    sampler=atune.samplers.Tpe(seed=7),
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
  study seed.
- **Schedulers** (`atune.schedulers`): the `Median`/`Percentile` pruners (with a
  variance-aware variant), `Asha`, `Hyperband`, the `Wilcoxon` signed-rank
  pruner, the `Patient` decorator (which wraps another scheduler), and `Pbt`.
- **Multi-objective**: `create_study(direction=[...])`, `metric_names`,
  `Study.best_trials`/`pareto_front`.
- **Multi-seed**: `create_study(n_seeds=...,
  n_test_seeds=..., aggregate=..., pairing=...)` and `Study.reevaluate`, the
  held-out-seed re-evaluation stage that exposes overfitting.
- **Analysis**: `Study.trials_dataframe()` (a `dict` of `numpy` arrays),
  `Study.lineage()`, `FrozenTrial.intermediates`, and manual
  `tell(..., state="pruned"/"failed")`.

See `python/examples/` for `rastrigin.py`, `pruning.py` and `multiseed.py`.

Licensed under Apache-2.0 OR MIT.
