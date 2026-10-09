{# Jinja comment: `mkdocs-macros` strips it, unlike `<!-- -->`. `::: atune`
imports the installed module, so the build needs the wheel in its environment.
The two submodule sections stay hand-written: `#[pymodule]` creates them in Rust,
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
implementation, and the [parity gate](../project/parity-gate.md) checks that
they produce bit-identical results.

The wheel uses a mixed package: the import shim and native extension sit beside
the generated typing files `atune/__init__.pyi`, `atune/samplers.pyi`,
`atune/schedulers.pyi`, and the `atune/py.typed` marker.

`Study.trials_dataframe()` returns a column mapping: numeric columns are NumPy
arrays, while state and categorical columns are Python lists.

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

    `Sampler`, `Random`, `Grid`, `Tpe`, `Qmc`, `Dehb`, `Nsga2`, `CmaEs` —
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
    `Wilcoxon`, `Pbt` — each returns an opaque handle for
    `create_study(scheduler=...)`.
