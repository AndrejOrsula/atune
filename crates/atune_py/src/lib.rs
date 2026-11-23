//! `atune` — Python bindings for the atune hyperparameter-optimization
//! framework.
//!
//! Hand-written bindings (a small, stable surface) over the `atune` facade,
//! re-exported here as `atune_facade` to avoid a name clash with this crate's
//! own `[lib] name = "atune"`. The bindings deliver the **live objective
//! path** end to end: `create_study`, `Study.optimize`/`ask`/`tell`, the `Trial` suggest API
//! with `report`/`should_stop`/checkpoints, `best_trial`, `FrozenTrial`, the
//! `Random`/`Tpe` samplers, and the `AtuneError` exception family (`Pruned`,
//! `Paused`, `RetryableError`, `OutcomeUncertainError`).
//!
//! # GIL and parallelism
//!
//! `Study.optimize(objective, n_trials, ..., n_jobs, ...)` releases the GIL around the
//! Rust ask/tell bookkeeping and re-takes it only for each objective call, so
//! Python callers get real parallel bookkeeping even though the objectives
//! themselves serialize on the GIL. Outside a run, the study reads and the
//! user-attribute accessors release the GIL around their storage round trips
//! too. Selected `Trial` operations detach during core context work; other
//! trial accessors, `ask`, `tell`, history import, `create_study` and `load_study`
//! still hold it. Free-threaded `CPython` builds are not shipped (`Cargo.toml`);
//! supporting them needs its own native install proof.
//!
//! # Extension builds and embedded tests
//!
//! `maturin` sets `PyO3`'s `PYO3_BUILD_EXTENSION_MODULE` environment variable for
//! wheel builds. It leaves the deprecated Cargo `extension-module` feature out
//! of workspace feature unification, so the embedded-Python test binary links
//! libpython even when Cargo builds all features.
//!
//! # A note on `unsafe`
//!
//! The workspace's no-`unsafe` rule is relaxed for this crate from `forbid`
//! to `deny`: the live-objective bridge needs four tiny, isolated hand-written
//! `unsafe` operations in `ownership`: `Send`/`Sync` implementations for the
//! live borrowed objective context, one guarded pointer dereference, and one
//! lifetime erasure.
//! Each carries a `// SAFETY:` proof. Pyo3's own proc-macros also expand to
//! `unsafe` a crate-level `forbid` would reject.
//!
//! Why not safe code: the core lends an objective its context as
//! `&mut TrialCtx<'_>`, a borrow of the running study
//! (`Objective::evaluate`), while a Python `Trial` is a `#[pyclass]`, which
//! `PyO3` requires to be `'static` and which Python may keep, share or drop
//! on any thread. No safe type lets a `'static`, shareable object reach a
//! borrow that ends when `evaluate` returns, and ask/tell parks a context that
//! borrows the study it is stored beside. The safe alternative is a core
//! that hands out owned, shareable contexts, a different API for every Rust
//! caller. The choice is not about speed, so no benchmark backs it.

use pyo3::prelude::{
    Bound, PyAnyMethods, PyModuleMethods, PyResult, Python, pymodule, wrap_pyfunction,
};
use pyo3::types::PyModule;

mod callback;
mod constraints;
mod convert;
mod dto;
mod enums;
mod errors;
mod frozen;
mod history;
mod objective;
mod online;
mod optuna_interop;
mod ownership;
mod pb2;
mod report;
mod sampler;
mod scheduler;
mod state_blob;
mod study;
mod study_factory;
mod trial;

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;

use errors::{AtuneError, OutcomeUncertainError, Paused, Pruned, RetryableError};
use frozen::FrozenTrial;
use online::{Mabc, OnlineTuner, PbtLite};
use optuna_interop::OptunaImportReport;
use pb2::{InRunPopulation, Ipbt};
use sampler::Sampler;
use scheduler::Scheduler;
use study::Study;
pub(crate) use study_factory::{create_study, load_study};
use trial::Trial;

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
    register_root_errors(module, py)?;
    register_root_enums(module, py)?;
    register_root_classes(module)?;
    register_root_functions(module)?;
    register_samplers(module)?;
    register_schedulers(module)?;
    register_pb2(module)?;
    Ok(())
}

fn register_root_errors(module: &Bound<'_, PyModule>, py: Python<'_>) -> PyResult<()> {
    // Sourced from the crate version at compile time, so the string a bug report
    // quotes cannot drift from the wheel it came out of: maturin builds the wheel
    // from this same manifest.
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("AtuneError", py.get_type::<AtuneError>())?;
    module.add("Pruned", py.get_type::<Pruned>())?;
    module.add("Paused", py.get_type::<Paused>())?;
    module.add("RetryableError", py.get_type::<RetryableError>())?;
    module.add(
        "OutcomeUncertainError",
        py.get_type::<OutcomeUncertainError>(),
    )?;
    // The third Optuna alias, and the one that has to be an *identity* rather than a
    // second class: `except atune.TrialPruned` must catch what `report` raises,
    // and `raise atune.TrialPruned()` must be the sentinel `optimize` records as
    // a prune. Two classes with the same name would do neither.
    module.add("TrialPruned", py.get_type::<Pruned>())?;
    Ok(())
}

fn register_root_enums(module: &Bound<'_, PyModule>, py: Python<'_>) -> PyResult<()> {
    module.add("TrialState", enums::trial_state_type(py)?)?;
    module.add("StudyDirection", enums::study_direction_type(py)?)?;
    Ok(())
}

fn register_root_classes(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Study>()?;
    module.add_class::<Trial>()?;
    module.add_class::<FrozenTrial>()?;
    module.add_class::<report::ReevalReport>()?;
    module.add_class::<report::ReevalEntry>()?;
    module.add_class::<report::LineageNode>()?;
    module.add_class::<report::ResourceLedger>()?;
    module.add_class::<report::LedgerEntry>()?;
    register_controller_classes(module)
}

fn register_controller_classes(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Mabc>()?;
    module.add_class::<PbtLite>()?;
    module.add_class::<OnlineTuner>()?;
    module.add_class::<OptunaImportReport>()?;
    Ok(())
}

fn register_root_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(callback::max_trials_callback, module)?)?;
    module.add_function(wrap_pyfunction!(history::create_trial, module)?)?;
    module.add_function(wrap_pyfunction!(create_study, module)?)?;
    module.add_function(wrap_pyfunction!(load_study, module)?)?;
    module.add_function(wrap_pyfunction!(
        optuna_interop::import_optuna_journal,
        module
    )?)?;
    Ok(())
}

fn register_samplers(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let samplers = add_registered_submodule(
        module,
        "samplers",
        "Sampler factories.\n\nEach returns an opaque `Sampler` handle for \
         `atune.create_study(sampler=...)`. Every sampler except a scrambled \
         `Qmc` is seedless: determinism comes from `create_study(seed=...)`, \
         from which each per-trial sampler seed is derived. \
         `Qmc(scramble=True)` needs its own `seed`, because a sampler does not \
         see the study seed.",
    )?;
    samplers.add_class::<Sampler>()?;
    register_sampler_factories(&samplers)
}

fn register_sampler_factories(samplers: &Bound<'_, PyModule>) -> PyResult<()> {
    samplers.add_function(wrap_pyfunction!(sampler::random, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::grid, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::tpe, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::qmc, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::dehb, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::nsga2, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::nsga3, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::cmaes, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::gp_ei, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::carbs, samplers)?)?;
    samplers.add_function(wrap_pyfunction!(sampler::auto, samplers)?)?;
    Ok(())
}

fn register_schedulers(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let schedulers = add_registered_submodule(
        module,
        "schedulers",
        "Pruning and scheduling policies.\n\nEach returns an opaque `Scheduler` \
         handle for `atune.create_study(scheduler=...)`. A scheduler decides, \
         from the intermediate values a trial reports, whether it keeps \
         running, is pruned or is paused.",
    )?;
    schedulers.add_class::<Scheduler>()?;
    register_scheduler_factories(&schedulers)
}

fn register_scheduler_factories(schedulers: &Bound<'_, PyModule>) -> PyResult<()> {
    schedulers.add_function(wrap_pyfunction!(scheduler::median, schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::percentile, schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::asha, schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::hyperband, schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::patient, schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::wilcoxon, schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::pbt, schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::pb2, schedulers)?)?;
    schedulers.add_function(wrap_pyfunction!(scheduler::freeze_thaw, schedulers)?)?;
    Ok(())
}

fn register_pb2(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let pb2 = add_registered_submodule(
        module,
        "pb2",
        "Storage-free population controllers. The host owns learners and checkpoints.",
    )?;
    pb2.add_class::<InRunPopulation>()?;
    pb2.add_class::<Ipbt>()?;
    Ok(())
}

/// Registers the `atune` module and initializes the embedded interpreter.
///
/// `append_to_inittab!` makes `import atune` resolve inside the embedded
/// interpreter, so a caller exercises the real FFI without a built wheel. It
/// must run before the interpreter is initialized and only once; the `Once`
/// guarantees both. `Python::initialize()` is `PyO3`'s replacement for the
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
/// Calling this requires `libpython`, which the default Cargo build links.
/// `maturin` sets `PYO3_BUILD_EXTENSION_MODULE` for wheel builds only, so that
/// setting does not leak into Cargo test binaries or all-feature builds.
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
