//! `atune` — Python bindings for the atune hyperparameter-optimization
//! framework.
//!
//! Hand-written bindings (a small, stable surface) over the `atune` facade,
//! re-exported here as `atune_facade` to avoid a name clash with this crate's
//! own `[lib] name = "atune"`. This crate
//! delivers the **live objective path** end to
//! end: `create_study`, `Study.optimize`/`ask`/`tell`, the `Trial` suggest API
//! with `report`/`should_stop`/checkpoints, `best_trial`, `FrozenTrial`, the
//! `Random`/`Tpe` samplers, and the `Pruned`/`Paused`/`AtuneError` exceptions.
//!
//! # GIL and parallelism
//!
//! `Study.optimize(objective, n_trials, n_jobs)` releases the GIL around the
//! Rust ask/tell bookkeeping and re-takes it only for each objective call, so
//! Python callers get real parallel bookkeeping even though the objectives
//! themselves serialize on the GIL. On a
//! free-threaded `CPython` that serialization disappears with no atune change,
//! because the Rust side already releases the GIL.
//!
//! # A note on `unsafe`
//!
//! The no-unsafe rule is relaxed for this crate from `forbid` to `deny`
//! the live-objective bridge needs two tiny,
//! isolated hand-written `unsafe` operations — a lifetime erasure
//! (`study::erase_ctx_lifetime`) and one pointer dereference (`Trial::ctx_mut`),
//! each carrying a `// SAFETY:` proof — and pyo3's own proc-macros expand to
//! `unsafe` a crate-level `forbid` would reject.

use std::sync::Arc;

use atune_facade::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune_facade::study::StudyConfig;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};

mod convert;
mod errors;
mod frozen;
mod report;
mod sampler;
mod scheduler;
mod study;
mod trial;

#[cfg(test)]
mod tests;

use convert::direction_from_str;
use errors::{AtuneError, Paused, Pruned, err_to_py};
use sampler::Sampler;
use scheduler::Scheduler;
use study::Study;

/// Creates a study.
///
/// `direction` is `"minimize"` (default) or `"maximize"`, **or a list of them**
/// for a multi-objective study; `metric_names` optionally names the objectives.
/// `sampler` is an opaque handle from `atune.samplers` (default: uniform
/// `Random`); `scheduler` an opaque handle from `atune.schedulers` (default:
/// prune nothing). `storage` is a spec string opened through the facade's
/// `open_storage` (`":memory:"` by default, a `*.atj` journal or a `*.db`
/// `SQLite` file otherwise). `seed` is the root of every derived seed and is the
/// whole reproducibility story.
///
/// The multi-seed protocol is configured
/// inline: `n_seeds` tune replicates per trial, `n_test_seeds` disjoint held-out
/// seeds for [`reevaluate`](study::Study::reevaluate), `aggregate` (`"mean"` /
/// `"median"` / `"iqm"` / `"mean_minus_std"`, the last using `risk_lambda`) and
/// `pairing` (`"paired"` common-random-numbers / `"independent"`). All-default
/// leaves the study single-seed, byte-for-byte as before.
#[pyfunction]
#[pyo3(signature = (
    direction=None,
    *,
    sampler=None,
    scheduler=None,
    storage=None,
    seed=0,
    name="study",
    metric_names=None,
    n_seeds=1,
    n_test_seeds=0,
    aggregate="mean",
    pairing="paired",
    risk_lambda=1.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "this is the single public entry point; each argument is an Optuna-familiar knob"
)]
fn create_study(
    direction: Option<&Bound<'_, PyAny>>,
    sampler: Option<PyRef<'_, Sampler>>,
    scheduler: Option<PyRef<'_, Scheduler>>,
    storage: Option<&str>,
    seed: u64,
    name: &str,
    metric_names: Option<Vec<String>>,
    n_seeds: u32,
    n_test_seeds: u32,
    aggregate: &str,
    pairing: &str,
    risk_lambda: f64,
) -> PyResult<Study> {
    // `direction` is one string (the default `"minimize"` when omitted), or a
    // sequence of them for multi-objective. A Python `str` is itself iterable of
    // characters, so a plain string must be tried *before* the sequence
    // extraction to avoid it lowering to a list of one-character directions.
    let directions = match direction {
        None => vec![atune_facade::study::Direction::Minimize],
        Some(direction) => {
            if let Ok(single) = direction.extract::<String>() {
                vec![direction_from_str(&single)?]
            } else if let Ok(list) = direction.extract::<Vec<String>>() {
                if list.is_empty() {
                    return Err(AtuneError::new_err("direction list must not be empty"));
                }
                list.iter()
                    .map(|entry| direction_from_str(entry))
                    .collect::<PyResult<Vec<_>>>()?
            } else {
                return Err(AtuneError::new_err(
                    "direction must be a string or a sequence of strings",
                ));
            }
        }
    };

    let backend = atune_facade::open_storage(storage.unwrap_or(":memory:")).map_err(err_to_py)?;
    let sampler: Arc<dyn atune_facade::sampler::Sampler> = match sampler {
        Some(handle) => handle.inner(),
        None => Arc::new(atune_facade::Random::new()),
    };
    let scheduler: Arc<dyn atune_facade::scheduler::Scheduler> = match scheduler {
        Some(handle) => handle.inner(),
        None => Arc::new(atune_facade::scheduler::NopScheduler::new()),
    };

    let mut config = StudyConfig::new(name)
        .with_seed(seed)
        .with_directions(directions)
        .map_err(err_to_py)?;
    if let Some(names) = metric_names {
        config = config.with_metric_names(names).map_err(err_to_py)?;
    }
    // Build a protocol only when a knob departs from the single-seed default, so
    // an ordinary study is byte-for-byte unchanged.
    if n_seeds != 1 || n_test_seeds != 0 || aggregate != "mean" || pairing != "paired" {
        let protocol = build_seed_protocol(n_seeds, n_test_seeds, aggregate, pairing, risk_lambda)?;
        config = config.with_seed_protocol(protocol);
    }

    // Build the study unbounded and single-worker (`optimize` sets budget and
    // parallelism *per call* by resuming this study), and retain clones of the
    // three seams so `optimize` can rebuild a bounded, parallel resuming handle.
    let study = atune_facade::Study::builder()
        .storage(Arc::clone(&backend))
        .sampler(Arc::clone(&sampler))
        .scheduler(Arc::clone(&scheduler))
        .budget(atune_facade::Budget::unbounded())
        .parallelism(1)
        .create(config)
        .map_err(err_to_py)?;
    Ok(Study::new(study, backend, sampler, scheduler))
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

/// The `atune` Python module.
#[pymodule]
fn atune(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();

    module.add("AtuneError", py.get_type::<AtuneError>())?;
    module.add("Pruned", py.get_type::<Pruned>())?;
    module.add("Paused", py.get_type::<Paused>())?;

    module.add_class::<Study>()?;
    module.add_class::<trial::Trial>()?;
    module.add_class::<frozen::FrozenTrial>()?;
    module.add_class::<report::ReevalReport>()?;
    module.add_class::<report::ReevalEntry>()?;
    module.add_class::<report::LineageNode>()?;
    module.add_function(wrap_pyfunction!(create_study, module)?)?;

    let samplers = PyModule::new(py, "samplers")?;
    samplers.add_class::<Sampler>()?;
    samplers.add_function(wrap_pyfunction!(sampler::random, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::tpe, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::qmc, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::dehb, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::nsga2, &samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::cmaes, &samplers)?)?;
    module.add_submodule(&samplers)?;

    let schedulers = PyModule::new(py, "schedulers")?;
    schedulers.add_class::<Scheduler>()?;
    schedulers.add_function(wrap_pyfunction!(scheduler::median, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::percentile, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::asha, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::hyperband, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::patient, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::wilcoxon, &schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::pbt, &schedulers)?)?;
    module.add_submodule(&schedulers)?;

    Ok(())
}

/// Registers the `atune` module and initializes the embedded interpreter for
/// the crate's tests.
///
/// `append_to_inittab!` makes `import atune` resolve inside the embedded
/// interpreter, so the tests exercise the real FFI. It must run before the
/// interpreter is initialized and only once; the `Once` guarantees both.
/// `Python::initialize()` is pyo3 0.29's replacement for the
/// `prepare_freethreaded_python()` named in older docs.
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) fn init_python() {
    use std::sync::Once;
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        // The macro body is a bare `unsafe` block carrying our span, hence the
        // crate-level `deny(unsafe_code)` needs this explicit allow.
        pyo3::append_to_inittab!(atune);
    });
    Python::initialize();
}
