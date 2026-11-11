{# Jinja comment: `mkdocs-macros` strips it, unlike `<!-- -->`. `::: atune`
imports the installed module, so the build needs the wheel in its environment.
The three submodule sections stay hand-written: `#[pymodule]` creates them in Rust,
and their generated sibling stubs are typing artifacts, not documentation source.

    maturin develop -m crates/atune_py/Cargo.toml
    uv run --with-requirements docs/requirements.txt mkdocs build --strict #}

# Python API

The reference for the `atune` package: every class, every method and every
factory, with the signatures and defaults the extension module actually
carries. It is generated from the installed module, so it cannot describe a
binding that is not there.

The same objects are documented one layer down in the [Rust API](rust.md) —
`atune.Study` is a handle on `atune::Study`. Both surfaces share one
implementation, and the [parity gate](../project/contributing.md#the-parity-gate) checks that
they produce bit-identical results.

The wheel uses a mixed package: the import shim and native extension sit beside
the generated typing files `atune/__init__.pyi`, `atune/samplers.pyi`,
`atune/schedulers.pyi`, `atune/pb2.pyi`, and the `atune/py.typed` marker.

`Study.trials_dataframe()` returns a column mapping: numeric columns are NumPy
arrays, while state and categorical columns are Python lists. NumPy is optional;
install `atune[dataframe]` for this operation. Import and optimization do not load it.

!!! note "`seed=` on a sampler raises"
    `atune.samplers.Random(seed=…)` and `atune.samplers.Tpe(seed=…)` keep
    Optuna's keyword in their signatures, and passing it raises `AtuneError`
    naming the knob that does work. Determinism comes from the **study** seed —
    `atune.create_study(seed=…)` — from which every per-trial sampler, scheduler
    and objective seed is derived, so a per-sampler seed has nothing left to
    govern. It raises rather than being ignored because a keyword that is
    accepted and does nothing makes the script run and mean something else.

## `atune`

::: atune

## `atune.samplers`

!!! note "Compiled submodule, generated sibling stub"
    `atune.samplers` is registered by Rust's `#[pymodule]`. The wheel also
    carries the generated `atune/samplers.pyi`, so mypy and pyright discover
    the factory signatures even though there is no `atune/samplers.py` source
    file. The factories are listed below because the API page imports the
    compiled module for its runtime reference.

    `Sampler`, `Random`, `Grid`, `Tpe`, `Qmc`, `Dehb`, `Nsga2`, `Nsga3`,
    `CmaEs`, `GpEi`, `Auto`, `Carbs` —
    each returns an opaque handle for `create_study(sampler=...)`. Their
    parameters and defaults are in
    [`crates/atune_dev/pystub_types.toml`](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_dev/pystub_types.toml),
    which `cargo dev generate-all --mode check` keeps in step with the module on
    every push.

## `atune.schedulers`

!!! note "Compiled submodule, generated sibling stub"
    `atune.schedulers` is registered by Rust's `#[pymodule]`. The wheel also
    carries the generated `atune/schedulers.pyi`, so mypy and pyright discover
    the factory signatures even though there is no `atune/schedulers.py` source
    file. The factories are listed below because the API page imports the
    compiled module for its runtime reference.

    `Scheduler`, `Median`, `Percentile`, `Asha`, `Hyperband`, `Patient`,
    `Wilcoxon`, `Pbt`, `Pb2`, `FreezeThaw` — each returns an opaque handle for
    `create_study(scheduler=...)`.

## `atune.pb2`

`InRunPopulation(search_space, members, *, ...)` and
`Ipbt(search_space, members, budget, initial_step, *, ...)` are storage-free
controllers for learners owned by the host. They accept float/int distribution
description dicts and expose Rust builder defaults as keywords, including their
own `seed`. The generated `atune/pb2.pyi` carries the complete constructor and
method signatures.

`InRunPopulation.report` records each member's boundary progress and fitness;
`decide` returns exploit dicts with `recipient`, `donor`, and `params`.
`Ipbt.round` returns `slots`, `step`, and `evaluate_start`; `report_start` and
`report` supply fitness, and `decide` returns ordered action dicts with `kind`
(`copy`, `reinit`, `retire`, `archive`) and the corresponding fields. The host
applies learner copies, reinitializations and archives before installing the
controller's new parameters. Both expose `snapshot() -> bytes` and
`restore(bytes)` using the complete Rust `StateBlob` as UTF-8 JSON; save host
learners and archives separately. See [Population-based
training](../howto/population-based-training.md#populations-inside-one-run) for
the host protocol and snapshot timing.

## `atune.optuna`

A pure-Python package with two parts. Most of it is an Optuna 5
source-compatibility facade: `import atune.optuna as optuna` runs an
Optuna script on atune, with Optuna's own API as its reference and the
differences listed in [Migrate from Optuna](../howto/migrate-from-optuna.md#one-import-atuneoptuna).
Importing it does not load Optuna. A study that needs something atune lacks
runs on an installed Optuna with an `OptunaFallbackWarning`;
`atune.optuna.set_fallback(False)` makes that an error, and
`atune.optuna.get_fallback()` reports the setting. Names the facade does not
define are forwarded to Optuna.

The other part is the snapshot adapter below. Its inline annotations ship in
the wheel; the generator validates its public export and generates its API
link. Calling it requires `atune[optuna]`; it accepts a native study or a
facade study.

The adapter copies a study into an in-memory Optuna study. Optuna's on-disk
formats are handled by the compiled converters in `atune` itself instead, and
those need no Python dependency: `Study.export_optuna_journal(path)`,
`Study.export_optuna_rdb(path)` and `atune.import_optuna_journal(path,
storage)`, the bindings of `atune export --optuna`, `atune export --optuna-rdb`
and `atune import` ([Optuna interop](../howto/optuna-interop.md)).

::: atune.optuna.to_optuna_study
