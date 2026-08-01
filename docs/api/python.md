{# Jinja comment: `mkdocs-macros` strips it, unlike `<!-- -->`. `::: atune`
imports the installed module, so the build needs the wheel in its environment.

    maturin develop -m crates/atune_py/Cargo.toml
    uv run --with-requirements docs/requirements.txt mkdocs build --strict #}

# Python API

The reference for the `atune` package: every class, every method and every
factory, with the signatures and defaults the extension module actually
carries. It is generated from the installed module, so it cannot describe a
binding that is not there.

The same objects are documented one layer down in the [Rust API](rust.md) —
`atune.Study` is a handle on `atune::Study`, and the two cannot disagree,
because there is only one implementation.

!!! note "`seed=` on a sampler is accepted and ignored"

    `atune.samplers.Random(seed=…)` and `atune.samplers.Tpe(seed=…)` take a
    `seed` for familiarity with Optuna and do nothing with it. Determinism
    comes from the **study** seed — `atune.create_study(seed=…)` — from which
    every per-trial sampler, scheduler and objective seed is derived. A Python
    `Tpe(seed=7)` is therefore bit-identical to a `Tpe()`.

## `atune`

::: atune

## `atune.samplers`

!!! warning "Rendered from the module, and the module is not a file"

    `mkdocstrings` resolves `atune.samplers` by finding a file for it. The
    submodule is created in Rust by `#[pymodule]`, so there is no
    `atune/samplers.pyi` and no `atune/samplers.py` for it to find, and
    `griffe`'s dynamic fallback does not reach a submodule of a compiled
    package either — both measured. Until the wheel carries a sibling stub, the
    factories are documented by their signatures below and by `help()`.

    `Sampler`, `Random`, `Tpe`, `Qmc`, `Dehb`, `Nsga2`, `CmaEs` —
    each returns an opaque handle for `create_study(sampler=...)`. Their
    parameters and defaults are in
    [`crates/atune_dev/pystub_types.toml`](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_dev/pystub_types.toml),
    which `cargo dev generate-all --mode check` keeps in step with the module on
    every push.

## `atune.schedulers`

!!! warning "Rendered from the module, and the module is not a file"

    The same as `atune.samplers` above.

    `Scheduler`, `Median`, `Percentile`, `Asha`, `Hyperband`, `Patient`,
    `Wilcoxon`, `Pbt` — each returns an opaque handle for
    `create_study(scheduler=...)`.
