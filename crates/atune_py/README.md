# atune (Python)

Python bindings for [atune](https://github.com/AndrejOrsula/atune), a Rust
hyperparameter optimizer.

> **Not published on PyPI.** The API may change before 1.0. Build a wheel from
> a clone with
> [maturin](https://www.maturin.rs/); the
> [install guide](https://andrejorsula.github.io/atune/latest/tutorial/install/)
> has the commands.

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

Optuna users can try the compatibility facade with an import change:

```python
import atune.optuna as optuna  # was: import optuna
```

It maps familiar names and warns (`OptunaFallbackWarning`) when calls fall
back to installed Optuna. `atune.optuna.set_fallback(False)` makes fallback an
error. See
[Migrate from Optuna](https://andrejorsula.github.io/atune/latest/howto/migrate-from-optuna/).

## Security boundary

Python objective callbacks are arbitrary operator code in the atune process.
They inherit the launcher's OS privileges, environment, filesystem, and network
access; atune does not sandbox them. Run untrusted workloads inside an
externally managed OS, container, VM, or job sandbox with a dedicated
unprivileged identity and explicit resource and network-egress limits.

## Features

- **Studies and trials:** create/load, optimize or use ask/tell, report values,
  stop runs, checkpoint, enqueue configurations, and add completed history.
  Objective exceptions fail a trial; `catch` controls re-raising. Callbacks
  require `n_jobs=1`.
- **Samplers and schedulers:** Random, Grid, TPE, QMC, DEHB, NSGA-II/III,
  CMA-ES, GP-EI, CARBS, and automatic selection; pruning, pause/resume, PBT,
  PB2, and freeze-thaw scheduling. The study seed drives sampler draws;
  scrambled QMC needs its own seed.
- **Population and online training:** `InRunPopulation`, `Ipbt`, and
  `OnlineTuner` expose controllers. The host applies actions and owns learners
  and checkpoints. UTF-8 JSON snapshots require matching settings to restore.
- **Search spaces and analysis:** fixed or growing distributions, multiple
  objectives and constraints, Pareto fronts, parameter importance, diagnosis,
  trial lineage, recipes, resource ledgers, and trial dataframes. NumPy is
  optional (`atune[dataframe]`).
- **Storage and interoperability:** memory, journal, SQLite, and remote
  `atune://host:port`; multi-seed evaluation; Optuna journal import and
  journal/RDB-SQLite export. Remote storage is unauthenticated plaintext TCP;
  this binding is a client and does not start a server.
- **Optuna access:** `atune.optuna.to_optuna_study(study)` makes an independent
  in-memory copy; edits do not affect atune. Install `atune[optuna]`; plotting
  may need Plotly and scikit-learn.

Supports GIL-enabled CPython; free-threaded builds are not shipped. Selected
Rust storage and bookkeeping calls release the GIL. Python objectives use it.

Licensed under Apache-2.0 OR MIT.
