# atune (Python)

Python bindings for [atune](https://github.com/AndrejOrsula/atune), a
Rust-native, reinforcement-learning-first hyperparameter optimizer.

> **Not published on PyPI.** No version has been released and the API may
> change before 1.0. Build a wheel from a clone with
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

It maps familiar names and warns (`OptunaFallbackWarning`) when a call falls
back to an installed Optuna. Set `atune.optuna.set_fallback(False)` to make
fallbacks errors. The compatibility tests pin Optuna 5.1.0. See
[Migrate from Optuna](https://andrejorsula.github.io/atune/latest/howto/migrate-from-optuna/).

## Security boundary

Python objective callbacks are arbitrary operator code in the atune process.
They inherit the launcher's OS privileges, environment, filesystem, and network
access; atune does not sandbox them. Run untrusted workloads inside an
externally managed OS, container, VM, or job sandbox with a dedicated
unprivileged identity and explicit resource and network-egress limits.

## Features

- **Studies and trials:** create/load studies, optimize or use ask/tell,
  report intermediate values, stop runs, checkpoint, enqueue configurations,
  and add completed history. A Python objective exception records a failed
  trial; `catch` controls only whether it is re-raised. Callbacks require
  `n_jobs=1`.
- **Samplers and schedulers:** Random, Grid, TPE, QMC, DEHB, NSGA-II/III,
  CMA-ES, GP-EI, CARBS, and automatic selection; pruning, pause/resume, PBT,
  PB2, and freeze-thaw scheduling. The study seed drives sampler draws;
  scrambled QMC needs its own seed.
- **Population and online training:** `InRunPopulation`, `Ipbt`, and
  `OnlineTuner` expose Rust controllers to Python. The host applies returned
  actions and owns learners and checkpoints. Snapshots are UTF-8 JSON bytes;
  restore requires matching controller settings.
- **Search spaces and analysis:** fixed or growing distributions, multiple
  objectives and constraints, Pareto fronts, parameter importance, diagnosis,
  trial lineage, recipes, resource ledgers, and trial dataframes. NumPy is
  optional (`atune[dataframe]`).
- **Storage and interoperability:** memory, journal, SQLite, and remote
  `atune://host:port` storage; multi-seed evaluation; Optuna journal import and
  journal/RDB-SQLite export. Remote storage uses plaintext TCP without
  authentication or TLS. The binding is a client and does not start a server.
- **Optuna access:** `atune.optuna.to_optuna_study(study)` makes an independent
  in-memory copy for Optuna analysis; edits to the copy do not affect atune.
  Install `atune[optuna]`; plotting may also need Plotly and scikit-learn.

GIL-enabled CPython is supported; free-threaded CPython builds are not shipped.
The GIL is released for selected Rust storage and bookkeeping operations, but
Python objective calls still use the GIL.

Every script under `examples/python/` runs as a test; examples with Rust twins
are compared bit for bit.

Licensed under Apache-2.0 OR MIT.
