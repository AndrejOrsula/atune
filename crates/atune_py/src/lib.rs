//! `atune` — Python bindings for the atune hyperparameter-optimization
//! framework.
//!
//! Hand-written bindings (a small, stable surface) over the `atune` facade,
//! re-exported here as `atune_facade` to avoid a name clash with this crate's
//! own `[lib] name = "atune"`. The bindings deliver the **live objective
//! path** end to end: `create_study`, `Study.optimize`/`ask`/`tell`, the `Trial` suggest API
//! with `report`/`should_stop`/checkpoints, `best_trial`, `FrozenTrial`, the
//! `Random`/`Tpe` samplers, and the `Pruned`/`Paused`/`AtuneError` exceptions.
//!
//! # GIL and parallelism
//!
//! `Study.optimize(objective, n_trials, ..., n_jobs, ...)` releases the GIL around the
//! Rust ask/tell bookkeeping and re-takes it only for each objective call, so
//! Python callers get real parallel bookkeeping even though the objectives
//! themselves serialize on the GIL. On a
//! free-threaded `CPython` that serialization disappears with no atune change,
//! because the Rust side already releases the GIL.
//!
//! # `cargo test --all-features` cannot build this crate
//!
//! Not a defect, and stated here rather than only on [`init_python`] because of
//! where the failure is met. The `extension-module` feature tells pyo3 to leave
//! every `Py*` symbol unresolved — a wheel gets them from the interpreter that
//! loads it — and a **test binary** has no such host: it is a program, and it
//! has to link. So `--all-features`, which turns the feature on, produces a
//! screen of `mold: error: undefined symbol: PySet_Type` naming an object file
//! in `target/debug/deps`, with no crate, no feature and no cause in it.
//!
//! `--all-features` is fine for `clippy`, `doc` and `check`, which build the
//! test targets without linking them, and the repository gates all three that
//! way. For tests, name the features, or pass `--exclude atune_py`.
//!
//! This cannot be turned into a `compile_error!` on
//! `cfg(all(test, feature = "extension-module"))`, which was tried: `cfg(test)`
//! is equally true for the check that works and the link that cannot, so the
//! guard fires during `clippy --all-targets --all-features` and takes two green
//! gates with it.
//!
//! # A note on `unsafe`
//!
//! The workspace's no-`unsafe` rule is relaxed for this crate from `forbid`
//! to `deny`: the live-objective bridge needs four tiny, isolated hand-written
//! `unsafe` operations in `ownership`: `Send`/`Sync` implementations for the
//! parked context, one guarded pointer dereference, and one lifetime erasure.
//! Each carries a `// SAFETY:` proof. Pyo3's own proc-macros also expand to
//! `unsafe` a crate-level `forbid` would reject.

use std::sync::Arc;

use atune_facade::atune_core::study::{StudyCreateOutcome, StudyLoadOutcome, StudyLocator};
use atune_facade::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune_facade::study::StudyConfig;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule};

mod callback;
mod constraints;
mod convert;
mod dto;
mod enums;
mod errors;
mod frozen;
mod history;
mod objective;
mod ownership;
mod pb2;
mod report;
mod sampler;
mod scheduler;
mod study;
mod trial;

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;

use convert::directions_from_py;
use errors::{AtuneError, Paused, Pruned, err_to_py};
use sampler::Sampler;
use scheduler::Scheduler;
use study::{HandleSettings, Study};

/// Creates a study.
///
/// `direction` is `"minimize"` (default) or `"maximize"`, **or a list of them**
/// for a multi-objective study; `metric_names` optionally names the objectives.
/// `search_space` optionally declares fixed atune distribution descriptions
/// (the dict shape `FrozenTrial.distributions` returns). Population and GP
/// models require a declared space; omission preserves their independent
/// fallback. `Auto` carries its explicit space into the study automatically.
///
/// `sampler` is an opaque handle from `atune.samplers` (default: uniform
/// `Random`); `scheduler` an opaque handle from `atune.schedulers` (default:
/// prune nothing). `storage` is a spec string opened through the facade's
/// `open_storage` (`":memory:"` by default, a `*.atj` journal or a `*.db`
/// `SQLite` file otherwise). `seed` is the root of every derived seed and is the
/// whole reproducibility story (see
/// [Determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)).
///
/// The [multi-seed
/// protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/) is configured
/// inline: `n_seeds` tune replicates per trial, `n_test_seeds` disjoint held-out
/// seeds for [`reevaluate`](study::Study::reevaluate), `aggregate` (`"mean"` /
/// `"median"` / `"iqm"` / `"mean_minus_std"`, the last using `risk_lambda`) and
/// `pairing` (`"paired"` common-random-numbers / `"independent"`). All-default
/// leaves the study single-seed, byte-for-byte as before.
///
/// `resource_unit` names what `Trial.report` steps count and is stored with the
/// study: `"steps"` (environment steps, the default), `"episodes"`,
/// `"walltime"` (milliseconds, labelled `"walltime_ms"`), or any other
/// non-empty name as a custom unit. The resource ledger and
/// [`optimize(max_resource=...)`](study::Study::optimize) count in it. A reopen
/// keeps the stored unit, and an explicit different one raises.
///
/// Two settings belong to the handle rather than to the stored study, so
/// [`load_study`] accepts them too and a reopened study needs them again.
/// `fan_sync_steps` makes a multi-seed fan rung-synchronous: every replicate
/// runs to each listed step before the scheduler decides on the aggregate, so
/// a pruner can cut the fan there (pass the pruner's rung steps). The objective
/// must then be resumable: record a checkpoint before `report`, let the
/// `atune.Paused` it raises at a sync step propagate, and continue from
/// `trial.parent_checkpoint` at `trial.parent_step`. `target_value` ends
/// `optimize` (and makes `ask` refuse) once a feasible best trial is at least
/// as good as it; it needs a single-objective study.
///
/// **One storage spec holds exactly one study.** Creating a study in a storage
/// that already holds one is an error, because a second study would renumber its
/// trials from zero and look like a resume until they were counted.
/// `load_if_exists=True` reopens the study that is there instead — the Optuna
/// idiom of rerunning the same script against the same file — and verifies that
/// its stored name is the `name` given here. [`load_study`] is the same reopen
/// without the create.
///
/// **Three arguments accept Optuna's spelling as well as atune's.**
/// `directions=` is accepted for `direction=`, `pruner=` for `scheduler=`,
/// and `study_name=` for `name=`, so
/// that the two most common mechanical edits in a migrated script do not have to
/// be made. The **canonical** names are atune's — `scheduler` (a scheduler
/// is the superset of a pruner: it can also pause and fork) and `name` — and
/// they are what the documentation, the stub and the error messages use.
/// Passing both spellings of the same argument raises rather than one of them
/// silently winning; passing neither keeps the default.
#[pyfunction]
#[pyo3(signature = (
    direction=None,
    *,
    directions=None,
    search_space=None,
    sampler=None,
    scheduler=None,
    pruner=None,
    storage=None,
    seed=0,
    name=None,
    study_name=None,
    metric_names=None,
    load_if_exists=false,
    n_seeds=1,
    n_test_seeds=0,
    aggregate="mean",
    pairing="paired",
    risk_lambda=1.0,
    fan_sync_steps=None,
    target_value=None,
    resource_unit=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "this is the single public entry point; each argument is an Optuna-familiar knob"
)]
fn create_study(
    direction: Option<&Bound<'_, PyAny>>,
    directions: Option<&Bound<'_, PyAny>>,
    search_space: Option<&Bound<'_, PyDict>>,
    sampler: Option<&Bound<'_, Sampler>>,
    scheduler: Option<PyRef<'_, Scheduler>>,
    pruner: Option<PyRef<'_, Scheduler>>,
    storage: Option<&str>,
    seed: u64,
    name: Option<&str>,
    study_name: Option<&str>,
    metric_names: Option<Vec<String>>,
    load_if_exists: bool,
    n_seeds: u32,
    n_test_seeds: u32,
    aggregate: &str,
    pairing: &str,
    risk_lambda: f64,
    fan_sync_steps: Option<Vec<u64>>,
    target_value: Option<f64>,
    resource_unit: Option<&str>,
) -> PyResult<Study> {
    let resource_unit = resource_unit.map(resource_unit_from_py).transpose()?;
    let settings = HandleSettings {
        fan_sync_steps: fan_sync_steps.unwrap_or_default(),
        target_value,
    };
    let scheduler = one_spelling("scheduler", scheduler, "pruner", pruner)?;
    // The default lives here rather than in the signature, so that "neither was
    // given" is distinguishable from "one was given" and the both-given case can
    // be refused.
    let name = one_spelling("name", name, "study_name", study_name)?.unwrap_or("study");
    // `direction` is one string (the default `"minimize"` when omitted), or a
    // sequence of them for multi-objective. A Python `str` is itself iterable of
    // characters, so a plain string must be tried *before* the sequence
    // extraction to avoid it lowering to a list of one-character directions.
    let direction = one_spelling("direction", direction, "directions", directions)?;
    let directions = directions_from_py(direction)?;

    settings.validate(n_seeds, directions.len())?;
    let explicit_space = search_space.map(history::space_from_py).transpose()?;
    let spec = storage.unwrap_or(":memory:");
    let backend = atune_facade::open_storage(spec).map_err(err_to_py)?;
    let sampler_handle = sampler.map(Bound::borrow);
    let sampler = sampler_or_default(sampler);
    let scheduler = scheduler_or_default(scheduler);
    let mut config = StudyConfig::new(name)
        .with_seed(seed)
        .with_directions(directions)
        .map_err(err_to_py)?;
    let automatic_space = sampler_handle
        .as_ref()
        .and_then(|handle| handle.declared_space())
        .cloned();
    if let (Some(explicit), Some(automatic)) = (&explicit_space, &automatic_space)
        && explicit != automatic
    {
        return Err(AtuneError::new_err(
            "search_space must match Auto's search_space",
        ));
    }
    let requested_space = explicit_space.or(automatic_space);
    if let Some(space) = &requested_space {
        config = config.with_space(space.clone());
    }
    if let Some(handle) = &sampler_handle {
        handle.validate_config(&config)?;
    }
    if let Some(names) = metric_names {
        config = config.with_metric_names(names).map_err(err_to_py)?;
    }
    if let Some(unit) = &resource_unit {
        config = config.with_resource_unit(unit.clone());
    }
    // Build a protocol only when a knob departs from the single-seed default, so
    // an ordinary study is byte-for-byte unchanged.
    if n_seeds != 1 || n_test_seeds != 0 || aggregate != "mean" || pairing != "paired" {
        let protocol = build_seed_protocol(n_seeds, n_test_seeds, aggregate, pairing, risk_lambda)?;
        config = config.with_seed_protocol(protocol);
    }
    config = config.with_scheduler_capability(scheduler.scripted_capability());

    // The catalog owns the empty check and insertion as one operation. A
    // preflight read followed by a separate creation call would let two
    // Python callers both observe an empty file and violate the one-study policy.
    let locator = StudyLocator::new(backend.as_ref());
    let created = create_if_empty(backend.as_ref(), config).map_err(err_to_py)?;
    let id = match created {
        StudyCreateOutcome::Created(id) => id,
        StudyCreateOutcome::Occupied if load_if_exists => {
            let id = resolve_load(locator, spec, Some(name))?;
            let stored_config = backend.study_config(id).map_err(err_to_py)?;
            if requested_space
                .as_ref()
                .is_some_and(|space| Some(space) != stored_config.space())
            {
                return Err(AtuneError::new_err(
                    "search_space must match the stored study search_space",
                ));
            }
            if let Some(unit) = &resource_unit
                && unit != stored_config.resource_unit()
            {
                return Err(AtuneError::new_err(format!(
                    "resource_unit={:?} must match the stored study resource_unit {:?}",
                    unit.label(),
                    stored_config.resource_unit().label()
                )));
            }
            if let Some(handle) = &sampler_handle {
                handle.validate_config(&stored_config)?;
            }
            return load_resolved(spec, backend, id, Some(name), sampler, scheduler, settings);
        }
        StudyCreateOutcome::Occupied => {
            return Err(AtuneError::new_err(format!(
                "storage {spec:?} already holds a study: one storage spec holds exactly one study, \
                 so a study cannot be created in it twice — reopen it with \
                 atune.load_study({spec:?}), pass create_study(..., load_if_exists=True) to reopen \
                 it when it is already there, or point `storage=` at a different file to start a new \
                 study"
            )));
        }
    };

    // Build the study unbounded and single-worker (`optimize` sets budget and
    // parallelism *per call* by resuming this study), and retain clones of the
    // three seams so `optimize` can rebuild a bounded, parallel resuming handle.
    let study = settings
        .apply(atune_facade::Study::builder())
        .storage(Arc::clone(&backend))
        .sampler(Arc::clone(&sampler))
        .scheduler(Arc::clone(&scheduler))
        .budget(atune_facade::Budget::unbounded())
        .parallelism(1)
        .load(id)
        .map_err(err_to_py)?;
    Ok(Study::new(study, backend, sampler, scheduler, settings))
}

/// The [`ResourceUnit`](atune_facade::study::ResourceUnit) a
/// `create_study(resource_unit=...)` string names: `"steps"` (environment
/// steps, the default), `"episodes"`, `"walltime"` (milliseconds; its label
/// `"walltime_ms"` is accepted too), or any other non-empty name as a custom
/// unit.
fn resource_unit_from_py(unit: &str) -> PyResult<atune_facade::study::ResourceUnit> {
    use atune_facade::study::ResourceUnit;
    Ok(match unit {
        "steps" => ResourceUnit::Steps,
        "episodes" => ResourceUnit::Episodes,
        "walltime" | "walltime_ms" => ResourceUnit::Walltime,
        "" => {
            return Err(AtuneError::new_err(
                "resource_unit= must be \"steps\", \"episodes\", \"walltime\", or a non-empty \
                 custom unit name",
            ));
        }
        custom => ResourceUnit::Custom(custom.to_owned()),
    })
}

/// Loads the one study `storage` holds.
///
/// The reopen half of the one-study-per-storage-spec model: `storage` is a spec
/// string [`create_study`] would accept (a `*.atj` journal or a `*.db` `SQLite`
/// file), it holds exactly one study, and this
/// returns a handle over it. The trial numbering, the seed, the direction, the
/// metric names and the multi-seed protocol all come back **out of storage**, so
/// a resumed study cannot silently disagree with the one it continues:
///
/// ```python
/// study = atune.load_study("study.atj")
/// study.optimize(objective, n_trials=20)   # trials 20..39, not 0..19
/// ```
///
/// Which is also why the recorded knobs are **not** accepted here.
/// `direction`, `metric_names`, `seed` and the multi-seed arguments are part of
/// the stored configuration; a `load_study(direction=...)` could only either be
/// ignored or contradict the study on disk, and both are worse than not offering
/// it. `fan_sync_steps=` and `target_value=` are accepted as [`create_study`]
/// accepts them, because the study does not record them. `sampler=` and
/// `scheduler=` *are* accepted, and default exactly as
/// [`create_study`]'s do (uniform `Random`, prune nothing), because a sampler is
/// a live object rather than something the study records — its persisted
/// *state* is restored regardless, so a `Tpe` handed to a loaded study continues
/// its model rather than restarting it.
///
/// `name` is optional. When supplied, the storage catalog resolves it; when no
/// exact named match exists, the one-study fallback still loads the sole study
/// so the compatibility check can report the stored and requested names. Omit
/// it to load whatever the catalog says is the sole study.
///
/// `study_name=` is accepted for `name=` and `pruner=` for `scheduler=`, exactly
/// as [`create_study`] accepts them and with the same rule: the canonical names
/// are atune's, the Optuna spellings are accepted so a migrated script needs no
/// edit, and passing both spellings of one argument raises. The two entry points
/// take the same keywords deliberately — a `study_name=` that worked on one and
/// not the other would be worse than not offering it at all.
#[pyfunction]
#[pyo3(signature = (
    storage,
    *,
    name=None,
    study_name=None,
    sampler=None,
    scheduler=None,
    pruner=None,
    fan_sync_steps=None,
    target_value=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "the reopen entry point mirrors create_study's keywords"
)]
fn load_study(
    storage: &str,
    name: Option<&str>,
    study_name: Option<&str>,
    sampler: Option<&Bound<'_, Sampler>>,
    scheduler: Option<PyRef<'_, Scheduler>>,
    pruner: Option<PyRef<'_, Scheduler>>,
    fan_sync_steps: Option<Vec<u64>>,
    target_value: Option<f64>,
) -> PyResult<Study> {
    let name = one_spelling("name", name, "study_name", study_name)?;
    let scheduler = one_spelling("scheduler", scheduler, "pruner", pruner)?;
    let backend = atune_facade::open_storage(storage).map_err(err_to_py)?;
    let locator = StudyLocator::new(backend.as_ref());
    let existing = resolve_load(locator, storage, name)?;
    if let Some(handle) = &sampler {
        handle
            .borrow()
            .validate_config(&backend.study_config(existing).map_err(err_to_py)?)?;
    }
    load_resolved(
        storage,
        backend,
        existing,
        name,
        sampler_or_default(sampler),
        scheduler_or_default(scheduler),
        HandleSettings {
            fan_sync_steps: fan_sync_steps.unwrap_or_default(),
            target_value,
        },
    )
}

/// Builds a [`Study`] handle over the already-resolved study `id` in `backend`.
///
/// The one reopen path, shared by [`load_study`] and
/// `create_study(load_if_exists=True)` so the two cannot drift in what they check
/// or how they build the handle. `expected` is the name to verify, if the caller
/// has one.
///
/// The handle is built unbounded and single-worker for the same reason
/// [`create_study`]'s is: `optimize` sets the budget and the parallelism per call
/// by resuming this study.
///
/// # Errors
///
/// [`AtuneError`] if the stored name differs from `expected`, or carrying the
/// backend's message if the study cannot be read or loaded.
fn load_resolved(
    spec: &str,
    backend: Arc<dyn atune_facade::storage::Storage>,
    id: atune_facade::id::StudyId,
    expected: Option<&str>,
    sampler: Arc<dyn atune_facade::sampler::Sampler>,
    scheduler: Arc<dyn atune_facade::scheduler::Scheduler>,
    settings: HandleSettings,
) -> PyResult<Study> {
    if let Some(expected) = expected {
        let stored = backend.study_config(id).map_err(err_to_py)?;
        if stored.name() != expected {
            return Err(AtuneError::new_err(format!(
                "storage {spec:?} holds the study {:?}, not {expected:?}: one storage spec holds \
                 exactly one study, so the name is a check rather than a lookup — drop `name=` to \
                 load whichever study is there",
                stored.name()
            )));
        }
    }
    let study = settings
        .apply(atune_facade::Study::builder())
        .storage(Arc::clone(&backend))
        .sampler(Arc::clone(&sampler))
        .scheduler(Arc::clone(&scheduler))
        .budget(atune_facade::Budget::unbounded())
        .parallelism(1)
        .load(id)
        .map_err(err_to_py)?;
    Ok(Study::new(study, backend, sampler, scheduler, settings))
}

/// Resolves atune's spelling of an argument and Optuna's accepted alias to one
/// value.
///
/// The alias rule, in one place so `create_study` and `load_study` cannot come to
/// disagree about it: either spelling may be used, **both** is an error rather
/// than a silent choice (an argument that is accepted and ignored makes
/// the script mean something else), and neither leaves the caller's default
/// alone as `None`.
///
/// # Errors
///
/// [`AtuneError`] naming both spellings when both are given.
fn one_spelling<T>(
    canonical: &str,
    canonical_value: Option<T>,
    optuna: &str,
    optuna_value: Option<T>,
) -> PyResult<Option<T>> {
    match (canonical_value, optuna_value) {
        (Some(_), Some(_)) => Err(AtuneError::new_err(format!(
            "{canonical}= and {optuna}= are the same argument — {optuna}= is Optuna's spelling, \
             accepted so a migrated script needs no edit — so passing both is ambiguous; pass \
             only {canonical}="
        ))),
        (value @ Some(_), None) | (None, value) => Ok(value),
    }
}

/// The core sampler an optional handle names, or the default uniform `Random`.
fn sampler_or_default(
    handle: Option<&Bound<'_, Sampler>>,
) -> Arc<dyn atune_facade::sampler::Sampler> {
    match handle {
        Some(handle) => handle.borrow().inner(),
        None => Arc::new(atune_facade::Random::new()),
    }
}

/// The core scheduler an optional handle names, or the default "prune nothing".
fn scheduler_or_default(
    handle: Option<PyRef<'_, Scheduler>>,
) -> Arc<dyn atune_facade::scheduler::Scheduler> {
    match handle {
        Some(handle) => handle.inner(),
        None => Arc::new(atune_facade::scheduler::NopScheduler::new()),
    }
}

/// Resolves the only study in a storage catalog.
fn resolve_one(locator: StudyLocator<'_>, spec: &str) -> PyResult<atune_facade::id::StudyId> {
    match locator.load_only().map_err(err_to_py)? {
        StudyLoadOutcome::Loaded(id) => Ok(id),
        StudyLoadOutcome::NotFound => Err(no_study(spec)),
        StudyLoadOutcome::Conflict => Err(AtuneError::new_err(format!(
            "storage {spec:?} contains multiple studies: this binding requires one study per \
             spec and refuses to choose an identity implicitly"
        ))),
    }
}

/// Resolves a named study, or the sole study when no name was supplied.
///
/// A missing named match falls back to typed one-study catalog resolution so the
/// existing name-mismatch diagnostic can still report the stored name.
fn resolve_load(
    locator: StudyLocator<'_>,
    spec: &str,
    expected: Option<&str>,
) -> PyResult<atune_facade::id::StudyId> {
    let Some(expected) = expected else {
        return resolve_one(locator, spec);
    };
    match locator.load_by_name(expected).map_err(err_to_py)? {
        StudyLoadOutcome::Loaded(id) => Ok(id),
        StudyLoadOutcome::Conflict => Err(AtuneError::new_err(format!(
            "storage {spec:?} has multiple studies named {expected:?}; refusing an ambiguous \
             load"
        ))),
        StudyLoadOutcome::NotFound => resolve_one(locator, spec),
    }
}

fn no_study(spec: &str) -> PyErr {
    AtuneError::new_err(format!(
        "no study in `{spec}` yet — create one with atune.create_study(storage=\"{spec}\") first"
    ))
}

/// The atomic identity operation shared with the Python create entry point.
fn create_if_empty(
    backend: &dyn atune_facade::storage::Storage,
    config: StudyConfig,
) -> atune_facade::Result<StudyCreateOutcome> {
    StudyLocator::new(backend).create_if_empty(config)
}

/// Builds a [`SeedProtocol`] from the `create_study` multi-seed kwargs.
///
/// # Errors
///
/// [`AtuneError`] for an unknown `aggregate` or `pairing` string.
fn build_seed_protocol(
    n_seeds: u32,
    n_test_seeds: u32,
    aggregate: &str,
    pairing: &str,
    risk_lambda: f64,
) -> PyResult<SeedProtocol> {
    let aggregate = match aggregate {
        "mean" => Aggregate::Mean,
        "median" => Aggregate::Median,
        "iqm" => Aggregate::Iqm,
        "mean_minus_std" => Aggregate::MeanMinusStd(risk_lambda),
        other => {
            return Err(AtuneError::new_err(format!(
                "unknown aggregate {other:?}: expected \"mean\", \"median\", \"iqm\" or \
                 \"mean_minus_std\""
            )));
        }
    };
    let pairing = match pairing {
        "paired" => Pairing::Paired,
        "independent" => Pairing::Independent,
        other => {
            return Err(AtuneError::new_err(format!(
                "unknown pairing {other:?}: expected \"paired\" or \"independent\""
            )));
        }
    };
    Ok(SeedProtocol::new()
        .with_tune_seeds(n_seeds)
        .with_test_seeds(n_test_seeds)
        .with_pairing(pairing)
        .with_aggregate(aggregate))
}

/// The dotted name the compiled module is imported under.
///
/// Hard-coded rather than read from `module.name()`, because the two are not
/// the same string. Maturin's mixed-package layout puts the extension beside
/// the Python shim at `atune/atune.abi3.so`, so the extension's own `__name__`
/// is `atune.atune`, while under the embedded interpreter the tests and the
/// `pystub` generator use (`append_to_inittab!`) it is plain `atune`. The name a
/// *user* imports is `atune` in both, and that is the prefix every submodule
/// must be registered under.
const PACKAGE: &str = "atune";

/// Registers `submodule` so `import atune.<name>` works, not only
/// `atune.<name>`.
///
/// `add_submodule` alone sets an *attribute* on the parent; it does not create
/// an entry in `sys.modules`, and Python's import machinery consults
/// `sys.modules` — which is why `atune.samplers.Tpe` resolved while `import
/// atune.samplers` raised `ModuleNotFoundError`. The submodule is
/// created with its **dotted** name so `__name__`, `repr()` and every
/// `#[pyclass(module = "atune.samplers")]` agree, and the parent attribute is
/// added explicitly under the bare `name` (`add_submodule` would derive the
/// attribute from the dotted `__name__` and give the parent an attribute called
/// `atune.samplers`).
fn add_registered_submodule<'py>(
    parent: &Bound<'py, PyModule>,
    name: &str,
    doc: &str,
) -> PyResult<Bound<'py, PyModule>> {
    let py = parent.py();
    let dotted = format!("{PACKAGE}.{name}");
    let submodule = PyModule::new(py, &dotted)?;
    submodule.setattr("__doc__", doc)?;
    parent.add(name, &submodule)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item(&dotted, &submodule)?;
    Ok(submodule)
}

/// The `atune` Python module.
///
/// Rust-native, RL-first hyperparameter optimization: typed search spaces,
/// deterministic seeded runs, pruning schedulers and a multi-seed protocol for
/// reinforcement learning. Start with [`create_study`]; the samplers live in
/// `atune.samplers` and the pruning/scheduling policies in `atune.schedulers`.
#[pymodule]
fn atune(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();

    // Sourced from the crate version at compile time, so the string a bug report
    // quotes cannot drift from the wheel it came out of: maturin builds the wheel
    // from this same manifest.
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;

    module.add("AtuneError", py.get_type::<AtuneError>())?;
    module.add("Pruned", py.get_type::<Pruned>())?;
    module.add("Paused", py.get_type::<Paused>())?;
    // The third Optuna alias, and the one that has to be an *identity* rather than a
    // second class: `except atune.TrialPruned` must catch what `report` raises,
    // and `raise atune.TrialPruned()` must be the sentinel `optimize` records as
    // a prune. Two classes with the same name would do neither.
    module.add("TrialPruned", py.get_type::<Pruned>())?;

    module.add("TrialState", enums::trial_state_type(py)?)?;
    module.add("StudyDirection", enums::study_direction_type(py)?)?;

    module.add_class::<Study>()?;
    module.add_class::<trial::Trial>()?;
    module.add_class::<frozen::FrozenTrial>()?;
    module.add_class::<report::ReevalReport>()?;
    module.add_class::<report::ReevalEntry>()?;
    module.add_class::<report::LineageNode>()?;
    module.add_class::<report::ResourceLedger>()?;
    module.add_class::<report::LedgerEntry>()?;
    module.add_function(wrap_pyfunction!(callback::max_trials_callback, module)?)?;
    module.add_function(wrap_pyfunction!(history::create_trial, module)?)?;
    module.add_function(wrap_pyfunction!(create_study, module)?)?;
    module.add_function(wrap_pyfunction!(load_study, module)?)?;

    let samplers = add_registered_submodule(
        module,
        "samplers",
        "Sampler factories.\n\nEach returns an opaque `Sampler` handle for \
         `atune.create_study(sampler=...)`. Every core sampler is seedless: \
         determinism comes from `create_study(seed=...)`, from which each \
         per-trial sampler seed is derived.",
    )?;
    samplers.add_class::<Sampler>()?;
    samplers.add_function(wrap_pyfunction!(sampler::random, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::grid, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::tpe, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::qmc, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::dehb, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::nsga2, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::nsga3, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::cmaes, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::gp_ei, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::carbs, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::auto, &samplers)?)?;

    let schedulers = add_registered_submodule(
        module,
        "schedulers",
        "Pruning and scheduling policies.\n\nEach returns an opaque `Scheduler` \
         handle for `atune.create_study(scheduler=...)`. A scheduler decides, \
         from the intermediate values a trial reports, whether it keeps \
         running, is pruned or is paused.",
    )?;
    schedulers.add_class::<Scheduler>()?;
    schedulers.add_function(wrap_pyfunction!(scheduler::median, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::percentile, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::asha, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::hyperband, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::patient, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::wilcoxon, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::pbt, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::pb2, &schedulers)?)?;

    let pb2 = add_registered_submodule(
        module,
        "pb2",
        "Storage-free population controllers. The host owns learners and checkpoints.",
    )?;
    pb2.add_class::<pb2::InRunPopulation>()?;
    pb2.add_class::<pb2::Ipbt>()?;

    Ok(())
}

/// Registers the `atune` module and initializes the embedded interpreter.
///
/// `append_to_inittab!` makes `import atune` resolve inside the embedded
/// interpreter, so a caller exercises the real FFI without a built wheel. It
/// must run before the interpreter is initialized and only once; the `Once`
/// guarantees both. `Python::initialize()` is pyo3 0.29's replacement for the
/// `prepare_freethreaded_python()` named in older docs.
///
/// Two callers, and the second is why this is `pub` rather than `#[cfg(test)]`:
/// this crate's own embedded-Python tests, and `atune_dev`'s `pystub`
/// generator, which reads the live module to write the four package stubs.
/// Building the wheel first would push that generator out of the fast `rust.yml`
/// gate, which is the one thing it must not need.
///
/// # Linking
///
/// Calling this requires `libpython`, so it only links when the
/// `extension-module` feature is **off** — the crate's default, and the reason
/// the feature is off by default (see `Cargo.toml`). Under
/// `--all-features` `pyo3/extension-module` suppresses the link and any target
/// that calls this fails to link; that was already true of this crate's own
/// test binary before `atune_dev` existed.
#[allow(
    unsafe_code,
    reason = "PyO3's module registration expands to a bare `unsafe` block; see the comment inside"
)]
pub fn init_python() {
    use std::sync::Once;
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        // The macro body is a bare `unsafe` block carrying our span, hence the
        // crate-level `deny(unsafe_code)` needs this explicit allow.
        pyo3::append_to_inittab!(atune);
    });
    Python::initialize();
}
