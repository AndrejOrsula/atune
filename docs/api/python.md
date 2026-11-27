{# Jinja comment: `mkdocs-macros` strips it, unlike `<!-- -->`. `::: atune`
imports the installed module, so the build needs the wheel in its environment.
The three submodule sections stay hand-written: `#[pymodule]` creates them in Rust,
and their generated sibling stubs are typing artifacts, not documentation source.

    maturin develop -m crates/atune_py/Cargo.toml
    uv run --with-requirements docs/requirements.txt mkdocs build --strict #}

# Python API

Reference for the installed `atune` extension.

See the [Rust API](rust.md) for the implementation (`atune.Study` wraps
`atune::Study`). The [parity check](../project/contributing.md#the-parity-gate)
compares results across both APIs bit for bit.

The wheel includes the import shim, native extension, generated typing files
(`atune/__init__.pyi`, `atune/samplers.pyi`, `atune/schedulers.pyi`,
`atune/pb2.pyi`) and `atune/py.typed`. These stubs provide signatures to mypy
and pyright.

`Study.trials_dataframe()` returns numeric NumPy arrays and state or categorical
Python lists. Install `atune[dataframe]` to use it. Import and optimization do
not load NumPy.

!!! note "`seed=` on a sampler raises"
    `atune.samplers.Random(seed=…)` and `atune.samplers.Tpe(seed=…)` retain
    Optuna's keyword but raise `AtuneError` naming the effective setting. Set
    `atune.create_study(seed=…)`; atune derives each trial's sampler, scheduler
    and objective seeds from it. Raising prevents the unsupported keyword from
    being silently ignored.

## `atune`

::: atune

## `atune.samplers`

Sampler factories return opaque handles for `create_study(sampler=...)`:
`Sampler`, `Random`, `Grid`, `Tpe`, `Qmc`, `Dehb`, `Nsga2`, `Nsga3`, `CmaEs`,
`GpEi`, `Auto`, and `Carbs`. The sampler stubs list parameters and defaults.

## `atune.schedulers`

Scheduler factories return opaque handles for `create_study(scheduler=...)`:
`Scheduler`, `Median`, `Percentile`, `Asha`, `Hyperband`, `Patient`, `Wilcoxon`,
`Pbt`, `Pb2`, and `FreezeThaw`.

## `atune.pb2`

`InRunPopulation(search_space, members, *, ...)` and
`Ipbt(search_space, members, budget, initial_step, *, ...)` are storage-free
controllers for host-owned learners. They accept float/int distribution dicts
and Rust builder defaults as keywords, including `seed`; generated signatures
are in `atune/pb2.pyi`.

`InRunPopulation.report` records boundary progress and fitness. `decide` returns
exploit dicts with `recipient`, `donor`, and `params`. `Ipbt.round` returns
`slots`, `step`, and `evaluate_start`. Use `report_start` and `report` to submit
fitness. `decide` returns ordered actions (`copy`, `reinit`, `retire`, `archive`)
with action-specific fields. The host applies learner copies, reinitializations,
and archives before installing parameters. Both controllers support
`snapshot() -> bytes` and `restore(bytes)`, which use the full Rust `StateBlob`
as UTF-8 JSON. Save host learners and archives separately. See [Population-based
training](../howto/population-based-training.md#populations-inside-one-run) for
the protocol and snapshot timing.

## `atune.optuna`

`atune.optuna` is an Optuna 5 compatibility facade:
`import atune.optuna as optuna` runs Optuna-style scripts on atune. See
[Migrate from Optuna](../howto/migrate-from-optuna.md#one-import-atuneoptuna)
for differences. Importing the facade does not load Optuna. Unsupported
features fall back to an installed Optuna with `OptunaFallbackWarning`;
`set_fallback(False)` makes fallback an error, and `get_fallback()` reads the
setting. Undefined names are forwarded to Optuna.

The snapshot adapter requires `atune[optuna]` and accepts a native or facade
study. Its inline annotations ship in the wheel. The generator validates its
export and API link.

The adapter copies a study into an in-memory Optuna study. Compiled converters
handle Optuna's on-disk formats without a Python dependency:
`Study.export_optuna_journal(path)`,
`Study.export_optuna_rdb(path)` and `atune.import_optuna_journal(path,
storage)`, the bindings of `atune export --optuna`, `atune export --optuna-rdb`
and `atune import` ([Optuna interop](../howto/optuna-interop.md)).

::: atune.optuna.to_optuna_study
