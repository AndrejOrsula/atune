//! Python factory functions for creating and reopening studies.

use std::num::NonZeroUsize;
use std::sync::Arc;

use atune_facade::atune_core::study::{StudyCreateOutcome, StudyLoadOutcome, StudyLocator};
use atune_facade::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune_facade::space::SpaceSchema;
use atune_facade::storage::{JournalOptions, Storage};
use atune_facade::study::{Direction, StudyConfig};
use pyo3::prelude::{Bound, PyErr, PyRef, PyResult, Python, pyfunction};
use pyo3::types::{PyAny, PyDict};

use crate::errors::AtuneError;
use crate::sampler::Sampler;
use crate::scheduler::Scheduler;
use crate::study::{HandleSettings, Study};
use crate::{convert, errors, history};
use atune_facade::id::StudyId;
use atune_facade::scheduler::NopScheduler;
use atune_facade::study::ResourceUnit;
use atune_facade::{Budget, Random, sampler, scheduler};

/// Creates a study. Defaults: minimize, in-memory storage, seed `0`, uniform
/// random sampling, no pruning, and one tuning seed.
///
/// `direction` accepts `"minimize"`, `"maximize"`, or a list for multiple
/// objectives; `metric_names` optionally names them. `search_space` is a dict
/// of atune distribution descriptions (the shape returned by
/// `FrozenTrial.distributions`). Population and GP samplers need it to sample
/// jointly; otherwise they use their independent fallback. `Auto` carries its
/// declared space into the study.
///
/// Pass sampler and scheduler handles from `atune.samplers` and
/// `atune.schedulers`. `storage` accepts `":memory:"`, a `*.atj` journal, a
/// `SQLite` file (`*.db`), or `atune://host:port` (plaintext TCP, without
/// authentication or TLS). Journal caps `journal_max_records` and
/// `journal_max_bytes` are positive integers, defaulting to 1,048,576 records
/// and 128 MiB. They apply only to journals, are not stored, and must be passed
/// again when reopening a journal that has grown beyond the defaults. Caps
/// apply between compactions.
/// Passing either cap for another storage spec raises.
/// `seed` roots all derived sampler seeds; see the
/// [determinism guide](https://andrejorsula.github.io/atune/latest/concepts/determinism/).
///
/// The [multi-seed protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)
/// uses `n_seeds` tuning replicates, `n_test_seeds` held-out seeds for
/// `Study.reevaluate`, `aggregate` (`"mean"`,
/// `"median"`, `"iqm"`, or `"mean_minus_std"` with `risk_lambda`), and
/// `pairing` (`"paired"` or `"independent"`). Defaults are one tuning seed, no
/// held-out seeds, mean aggregation, paired seeds, and `risk_lambda=1.0`.
/// `resource_unit` labels `Trial.report` steps: `"steps"` (default),
/// `"episodes"`, `"walltime"` (milliseconds, exposed as `"walltime_ms"`), or
/// any non-empty custom name. It is stored with the study; reopening with a
/// different unit raises. `Study.optimize(max_resource=...)` uses this unit.
///
/// `fan_sync_steps` and `target_value` belong to the handle, not stored study
/// state; pass them again to `load_study`. Positive `fan_sync_steps` require
/// `n_seeds >= 2` and make a fan wait at each listed step before scheduler
/// decisions. Objectives must save a
/// checkpoint before reporting and propagate `atune.Paused`, then resume from
/// `trial.parent_checkpoint` and `trial.parent_step`. A target ends `optimize`
/// and prevents `ask` once a feasible best result meets or passes it in the
/// study direction; it requires one objective.
///
/// Each storage spec holds one study. An occupied storage raises unless
/// `load_if_exists=True`, which reopens it and verifies `name`; `load_study`
/// reopens without creating. The aliases `directions`, `pruner`, and
/// `study_name` correspond to `direction`, `scheduler`, and `name`. Supplying
/// both names for one setting raises; use the atune names in new code.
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
    journal_max_records=None,
    journal_max_bytes=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "this is the single public entry point; each argument is an Optuna-familiar knob"
)]
pub(crate) fn create_study(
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
    journal_max_records: Option<NonZeroUsize>,
    journal_max_bytes: Option<NonZeroUsize>,
) -> PyResult<Study> {
    let prepared = prepare_create_study(CreateStudyInput {
        direction,
        directions,
        search_space,
        scheduler,
        pruner,
        resource_unit,
        fan_sync_steps,
        target_value,
        n_seeds,
        name,
        study_name,
    })?;
    let PreparedCreateStudy {
        resource_unit,
        settings,
        scheduler,
        name,
        directions,
        explicit_space,
    } = prepared;
    let spec = storage.unwrap_or(":memory:");
    let backend = open_backend(spec, journal_max_records, journal_max_bytes)?;
    let sampler_handle = sampler.map(Bound::borrow);
    let sampler = sampler_or_default(sampler);
    let scheduler = scheduler_or_default(scheduler);
    let (mut config, requested_space) = build_study_config(StudyConfigInput {
        name,
        seed,
        directions,
        explicit_space,
        sampler_handle: sampler_handle.as_ref(),
        metric_names,
        resource_unit: resource_unit.as_ref(),
        n_seeds,
        n_test_seeds,
        aggregate,
        pairing,
        risk_lambda,
    })?;
    config = config.with_scheduler_capability(scheduler.scripted_capability());
    finish_study_creation(ConfiguredStudy {
        spec,
        backend,
        config,
        load_if_exists,
        requested_space,
        resource_unit,
        sampler_handle,
        sampler,
        scheduler,
        settings,
        name,
    })
}

struct ConfiguredStudy<'a, 'py> {
    spec: &'a str,
    backend: Arc<dyn Storage>,
    config: StudyConfig,
    load_if_exists: bool,
    requested_space: Option<SpaceSchema>,
    resource_unit: Option<ResourceUnit>,
    sampler_handle: Option<PyRef<'py, Sampler>>,
    sampler: Arc<dyn sampler::Sampler>,
    scheduler: Arc<dyn scheduler::Scheduler>,
    settings: HandleSettings,
    name: &'a str,
}

fn finish_study_creation(input: ConfiguredStudy<'_, '_>) -> PyResult<Study> {
    // The catalog owns the empty check and insertion as one operation. A
    // preflight read followed by a separate creation call would let two
    // Python callers both observe an empty file and violate the one-study policy.
    let created =
        create_if_empty(input.backend.as_ref(), input.config.clone()).map_err(errors::err_to_py)?;
    match created {
        StudyCreateOutcome::Created(id) => create_new_study(input, id),
        StudyCreateOutcome::Occupied if input.load_if_exists => load_existing_study(input),
        StudyCreateOutcome::Occupied => Err(occupied_storage_error(input.spec)),
    }
}

fn create_new_study(input: ConfiguredStudy<'_, '_>, id: StudyId) -> PyResult<Study> {
    // Build the study unbounded and single-worker (`optimize` sets budget and
    // parallelism *per call* by resuming this study), and retain clones of the
    // three seams so `optimize` can rebuild a bounded, parallel resuming handle.
    let study = input
        .settings
        .apply(atune_facade::Study::builder())
        .storage(Arc::clone(&input.backend))
        .sampler(Arc::clone(&input.sampler))
        .scheduler(Arc::clone(&input.scheduler))
        .budget(Budget::new())
        .parallelism(1)
        .load(id)
        .map_err(errors::err_to_py)?;
    Ok(Study::new(
        study,
        input.backend,
        input.sampler,
        input.scheduler,
        input.settings,
    ))
}

fn load_existing_study(input: ConfiguredStudy<'_, '_>) -> PyResult<Study> {
    let locator = StudyLocator::new(input.backend.as_ref());
    let id = resolve_load(locator, input.spec, Some(input.name))?;
    let stored_config = input.backend.study_config(id).map_err(errors::err_to_py)?;
    if input
        .requested_space
        .as_ref()
        .is_some_and(|space| Some(space) != stored_config.space())
    {
        return Err(AtuneError::new_err(
            "search_space must match the stored study search_space",
        ));
    }
    validate_stored_resource_unit(input.resource_unit.as_ref(), &stored_config)?;
    if let Some(handle) = &input.sampler_handle {
        handle.validate_config(&stored_config)?;
    }
    load_resolved(
        input.spec,
        input.backend,
        id,
        Some(input.name),
        input.sampler,
        input.scheduler,
        input.settings,
    )
}

fn validate_stored_resource_unit(
    requested: Option<&ResourceUnit>,
    stored: &StudyConfig,
) -> PyResult<()> {
    if let Some(unit) = requested
        && unit != stored.resource_unit()
    {
        return Err(AtuneError::new_err(format!(
            "resource_unit={:?} must match the stored study resource_unit {:?}",
            unit.label(),
            stored.resource_unit().label()
        )));
    }
    Ok(())
}

fn occupied_storage_error(spec: &str) -> PyErr {
    AtuneError::new_err(format!(
        "storage {spec:?} already holds a study: one storage spec holds exactly one study, \
         so a study cannot be created in it twice — reopen it with \
         atune.load_study({spec:?}), pass create_study(..., load_if_exists=True) to reopen \
         it when it is already there, or point `storage=` at a different file to start a new \
         study"
    ))
}

struct CreateStudyInput<'a, 'py> {
    direction: Option<&'a Bound<'py, PyAny>>,
    directions: Option<&'a Bound<'py, PyAny>>,
    search_space: Option<&'a Bound<'py, PyDict>>,
    scheduler: Option<PyRef<'py, Scheduler>>,
    pruner: Option<PyRef<'py, Scheduler>>,
    resource_unit: Option<&'a str>,
    fan_sync_steps: Option<Vec<u64>>,
    target_value: Option<f64>,
    n_seeds: u32,
    name: Option<&'a str>,
    study_name: Option<&'a str>,
}

struct PreparedCreateStudy<'a, 'py> {
    resource_unit: Option<ResourceUnit>,
    settings: HandleSettings,
    scheduler: Option<PyRef<'py, Scheduler>>,
    name: &'a str,
    directions: Vec<Direction>,
    explicit_space: Option<SpaceSchema>,
}

fn prepare_create_study<'a, 'py>(
    input: CreateStudyInput<'a, 'py>,
) -> PyResult<PreparedCreateStudy<'a, 'py>> {
    let resource_unit = input.resource_unit.map(resource_unit_from_py).transpose()?;
    let settings = HandleSettings {
        fan_sync_steps: input.fan_sync_steps.unwrap_or_default(),
        target_value: input.target_value,
    };
    let scheduler = one_spelling("scheduler", input.scheduler, "pruner", input.pruner)?;
    // The default lives here rather than in the signature, so that "neither was
    // given" is distinguishable from "one was given" and the both-given case can
    // be refused.
    let name = one_spelling("name", input.name, "study_name", input.study_name)?.unwrap_or("study");
    // `direction` is one string (the default `"minimize"` when omitted), or a
    // sequence of them for multi-objective. A Python `str` is itself iterable of
    // characters, so a plain string must be tried *before* the sequence
    // extraction to avoid it lowering to a list of one-character directions.
    let direction = one_spelling("direction", input.direction, "directions", input.directions)?;
    let directions = convert::directions_from_py(direction)?;
    settings.validate(input.n_seeds, directions.len())?;
    let explicit_space = input.search_space.map(history::space_from_py).transpose()?;
    Ok(PreparedCreateStudy {
        resource_unit,
        settings,
        scheduler,
        name,
        directions,
        explicit_space,
    })
}

struct StudyConfigInput<'a, 'py> {
    name: &'a str,
    seed: u64,
    directions: Vec<Direction>,
    explicit_space: Option<SpaceSchema>,
    sampler_handle: Option<&'a PyRef<'py, Sampler>>,
    metric_names: Option<Vec<String>>,
    resource_unit: Option<&'a ResourceUnit>,
    n_seeds: u32,
    n_test_seeds: u32,
    aggregate: &'a str,
    pairing: &'a str,
    risk_lambda: f64,
}

fn build_study_config(
    input: StudyConfigInput<'_, '_>,
) -> PyResult<(StudyConfig, Option<SpaceSchema>)> {
    let mut config = StudyConfig::new(input.name)
        .with_seed(input.seed)
        .with_directions(input.directions)
        .map_err(errors::err_to_py)?;
    let automatic_space = input
        .sampler_handle
        .and_then(|handle| handle.declared_space())
        .cloned();
    if let (Some(explicit), Some(automatic)) = (&input.explicit_space, &automatic_space)
        && explicit != automatic
    {
        return Err(AtuneError::new_err(
            "search_space must match Auto's search_space",
        ));
    }
    let requested_space = input.explicit_space.or(automatic_space);
    if let Some(space) = &requested_space {
        config = config.with_space(space.clone());
    }
    if let Some(handle) = input.sampler_handle {
        handle.validate_config(&config)?;
    }
    config = with_metric_names_and_unit(config, input.metric_names, input.resource_unit)?;
    config = with_seed_protocol(
        config,
        input.n_seeds,
        input.n_test_seeds,
        input.aggregate,
        input.pairing,
        input.risk_lambda,
    )?;
    Ok((config, requested_space))
}

fn with_metric_names_and_unit(
    mut config: StudyConfig,
    metric_names: Option<Vec<String>>,
    resource_unit: Option<&ResourceUnit>,
) -> PyResult<StudyConfig> {
    if let Some(names) = metric_names {
        config = config.with_metric_names(names).map_err(errors::err_to_py)?;
    }
    if let Some(unit) = resource_unit {
        config = config.with_resource_unit(unit.clone());
    }
    Ok(config)
}

fn with_seed_protocol(
    mut config: StudyConfig,
    n_seeds: u32,
    n_test_seeds: u32,
    aggregate: &str,
    pairing: &str,
    risk_lambda: f64,
) -> PyResult<StudyConfig> {
    if let Some(protocol) =
        seed_protocol_if_requested(n_seeds, n_test_seeds, aggregate, pairing, risk_lambda)?
    {
        config = config.with_seed_protocol(protocol);
    }
    Ok(config)
}

fn seed_protocol_if_requested(
    n_seeds: u32,
    n_test_seeds: u32,
    aggregate: &str,
    pairing: &str,
    risk_lambda: f64,
) -> PyResult<Option<SeedProtocol>> {
    // Build a protocol only when a knob departs from the single-seed default, so
    // an ordinary study is byte-for-byte unchanged.
    if n_seeds == 1 && n_test_seeds == 0 && aggregate == "mean" && pairing == "paired" {
        return Ok(None);
    }
    build_seed_protocol(n_seeds, n_test_seeds, aggregate, pairing, risk_lambda).map(Some)
}

/// The [`ResourceUnit`](atune_facade::study::ResourceUnit) a
/// `create_study(resource_unit=...)` string names: `"steps"` (environment
/// steps, the default), `"episodes"`, `"walltime"` (milliseconds; its label
/// `"walltime_ms"` is accepted too), or any other non-empty name as a custom
/// unit.
fn resource_unit_from_py(unit: &str) -> PyResult<ResourceUnit> {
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
/// string [`create_study`] would accept (a `*.atj` journal, a `*.db` `SQLite`
/// file or an `atune://host:port` server), it holds exactly one study, and this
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
/// it. `fan_sync_steps=`, `target_value=`, `journal_max_records=` and
/// `journal_max_bytes=` are accepted as [`create_study`] accepts them, because
/// the study does not record them. `sampler=` and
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
    journal_max_records=None,
    journal_max_bytes=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "the reopen entry point mirrors create_study's keywords"
)]
pub(crate) fn load_study(
    storage: &str,
    name: Option<&str>,
    study_name: Option<&str>,
    sampler: Option<&Bound<'_, Sampler>>,
    scheduler: Option<PyRef<'_, Scheduler>>,
    pruner: Option<PyRef<'_, Scheduler>>,
    fan_sync_steps: Option<Vec<u64>>,
    target_value: Option<f64>,
    journal_max_records: Option<NonZeroUsize>,
    journal_max_bytes: Option<NonZeroUsize>,
) -> PyResult<Study> {
    let name = one_spelling("name", name, "study_name", study_name)?;
    let scheduler = one_spelling("scheduler", scheduler, "pruner", pruner)?;
    let backend = open_backend(storage, journal_max_records, journal_max_bytes)?;
    let locator = StudyLocator::new(backend.as_ref());
    let existing = resolve_load(locator, storage, name)?;
    if let Some(handle) = &sampler {
        handle
            .borrow()
            .validate_config(&backend.study_config(existing).map_err(errors::err_to_py)?)?;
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

/// Opens `spec` through the facade with the journal caps [`create_study`] and
/// [`load_study`] take: neither keeps the defaults, and either needs a
/// `*.atj` spec. `import_optuna_journal` opens with both `None`.
///
/// The open runs with the GIL released: a journal open waits for the
/// append lease, up to the lock timeout, and other Python threads keep running
/// meanwhile. Only the spec string and Rust options cross into the closure,
/// and the facade's open runs no Python. Recovery stays attached: it happens
/// in the later `load`, which `Study::detached` explains.
pub(crate) fn open_backend(
    spec: &str,
    max_records: Option<NonZeroUsize>,
    max_bytes: Option<NonZeroUsize>,
) -> PyResult<Arc<dyn Storage>> {
    let options = (max_records.is_some() || max_bytes.is_some()).then(|| {
        let mut options = JournalOptions::new();
        if let Some(records) = max_records {
            options = options.max_records(records.get());
        }
        if let Some(bytes) = max_bytes {
            options = options.max_journal_bytes(bytes.get());
        }
        options
    });
    // The callers hold the GIL; `attach` only hands back its token.
    Python::attach(|py| {
        py.detach(|| match options {
            None => atune_facade::open_storage(spec),
            Some(options) => atune_facade::open_storage_with_options(spec, options),
        })
    })
    .map_err(errors::err_to_py)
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
    backend: Arc<dyn Storage>,
    id: StudyId,
    expected: Option<&str>,
    sampler: Arc<dyn sampler::Sampler>,
    scheduler: Arc<dyn scheduler::Scheduler>,
    settings: HandleSettings,
) -> PyResult<Study> {
    if let Some(expected) = expected {
        let stored = backend.study_config(id).map_err(errors::err_to_py)?;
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
        .budget(Budget::new())
        .parallelism(1)
        .load(id)
        .map_err(errors::err_to_py)?;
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
fn sampler_or_default(handle: Option<&Bound<'_, Sampler>>) -> Arc<dyn sampler::Sampler> {
    match handle {
        Some(handle) => handle.borrow().inner(),
        None => Arc::new(Random::new()),
    }
}

/// The core scheduler an optional handle names, or the default "prune nothing".
fn scheduler_or_default(handle: Option<PyRef<'_, Scheduler>>) -> Arc<dyn scheduler::Scheduler> {
    match handle {
        Some(handle) => handle.inner(),
        None => Arc::new(NopScheduler::new()),
    }
}

/// Resolves the only study in a storage catalog.
fn resolve_one(locator: StudyLocator<'_>, spec: &str) -> PyResult<StudyId> {
    match locator.load_only().map_err(errors::err_to_py)? {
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
) -> PyResult<StudyId> {
    let Some(expected) = expected else {
        return resolve_one(locator, spec);
    };
    match locator.load_by_name(expected).map_err(errors::err_to_py)? {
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
pub(crate) fn create_if_empty(
    backend: &dyn Storage,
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
