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

!!! note "`seed=` on a sampler raises"
    `atune.samplers.Random(seed=…)` and `atune.samplers.Tpe(seed=…)` keep
    Optuna's keyword in their signatures, and passing it raises `AtuneError`
    naming the knob that does work. Determinism comes from the **study** seed —
    `atune.create_study(seed=…)` — from which every per-trial sampler, scheduler
    and objective seed is derived, so a per-sampler seed has nothing left to
    govern. It raises rather than being ignored because a keyword that is
    accepted and does nothing makes the script run and mean something else.

!!! note "Four of Optuna's names are accepted for atune's"
    The four spellings a migrated script most often has to change are accepted
    as they stand: `create_study(pruner=…)` for `scheduler=`, `study_name=` for
    `name=` (on `atune.load_study` too), `atune.TrialPruned` for
    `atune.Pruned`, and `Trial.should_prune()` for `Trial.should_stop()`. The
    **canonical** names are atune's — they are what the reference below, the
    stub and the error messages use — and each Optuna spelling is the same
    argument, method or class object, not a second one. `TrialPruned` **is**
    `Pruned`, so `except atune.TrialPruned` catches what `report` raises and
    `raise atune.TrialPruned()` is recorded as a prune.

    Passing both spellings of one argument raises rather than one of them
    silently winning. **Class names are not aliased**: `Tpe`, `Nsga2`, `CmaEs`,
    `Qmc`, `Asha` and `Median` keep atune's names, so the catalogue stays one
    name per concept.

!!! note "Two Optuna-familiar enums, and where they differ"
    `atune.TrialState` and `atune.StudyDirection` are `str` enums, so every
    member **is** the lowercase string this binding has always returned:
    `trial.state == "complete"` and `trial.state == atune.TrialState.COMPLETE`
    are both true, and the members work anywhere a label does
    (`study.get_trials(states=[atune.TrialState.COMPLETE])`,
    `trials_dataframe()`'s `"state"` column). Member names are Optuna's where
    the state exists in both — including `FAIL`, Optuna's name for the state
    atune labels `"failed"`. `TrialState.PAUSED` is atune's own (Optuna has no
    paused state), and Optuna's `StudyDirection.NOT_SET` has no counterpart
    here, because an atune study always has a direction.

!!! note "Where the constructor keywords differ from Optuna's"
    Where a keyword means exactly what Optuna's means, it is spelled Optuna's
    way: `CmaEs(sigma0=, popsize=)`, `Median(n_min_trials=)` (and
    `Percentile`'s), `Nsga2(mutation_prob=)`. Three places deliberately keep
    atune's spelling or defaults, because the meaning is *not* the same:

    - `Wilcoxon(min_pairs=)` is a count of paired observations, not Optuna's
      `WilcoxonPruner(n_startup_steps=)` step count;
    - `Nsga2(crossover_eta=, mutation_eta=)` are sampler keywords where Optuna
      configures SBX and polynomial mutation through operator *objects*;
    - `Asha(min_resource, max_resource, reduction_factor=3)` requires both
      bounds positionally (Optuna infers them from the first completed trial)
      and defaults the factor to 3 where Optuna defaults to 4. Pass
      `reduction_factor=4` for Optuna's ladder.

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

    `Sampler`, `Random`, `Grid`, `Tpe`, `Qmc`, `Dehb`, `Nsga2`, `CmaEs` —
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
