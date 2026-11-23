//! Python callback bridging for core objective and scheduler seams.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use atune_facade::clock::{Clock, SystemClock};
use atune_facade::objective::{Objective, Outcome, TrialCtx};
use atune_facade::scheduler::{Command, Decision, Scheduler, SchedulerState};
use pyo3::prelude::{
    Bound, Py, PyAnyMethods, PyDictMethods, PyErr, PyResult, PyTypeMethods, Python,
};
use pyo3::types::{PyAny, PyTuple, PyType};

use crate::convert;
use crate::errors::{AtuneError, Paused, Pruned};
use crate::frozen::FrozenTrial;
use crate::ownership::RunStop;
use crate::study::Study;
use crate::trial::Trial;
use atune_facade::scheduler::FanReportMode;
use atune_facade::trial::TrialMeta;
use atune_facade::{StudyView, trial};
use pyo3::exceptions::{PyBaseException, PyKeyboardInterrupt, PySystemExit};
use pyo3::types::PyDict;
use std::fmt::{Debug, Formatter};
use std::{fmt, io};

/// The deadline `timeout` seconds from now, or `u64::MAX` without a timeout.
pub(crate) fn deadline_millis(timeout: Option<f64>) -> PyResult<u64> {
    let Some(seconds) = timeout else {
        return Ok(u64::MAX);
    };
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(AtuneError::new_err(format!(
            "timeout= is a number of seconds and must be finite and positive; got {seconds}"
        )));
    }
    let millis = (seconds * 1000.0).round();
    let millis = if millis >= 9_007_199_254_740_992.0 {
        u64::MAX
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the value is checked finite and positive"
        )]
        {
            millis as u64
        }
    };
    Ok(SystemClock::new().now_millis().saturating_add(millis))
}

/// Validates and stores the exception types named by `catch=`.
pub(crate) fn validated_catch(catch: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Py<PyTuple>>> {
    let Some(catch) = catch else {
        return Ok(None);
    };
    let items: Vec<Bound<'_, PyAny>> = catch
        .try_iter()
        .map_err(|_| {
            AtuneError::new_err(
                "catch= takes a tuple (or any sequence) of exception types, like \
                 catch=(RuntimeError,)",
            )
        })?
        .collect::<PyResult<_>>()?;
    if items.is_empty() {
        return Ok(None);
    }
    for item in &items {
        let is_exception_type = item
            .cast::<PyType>()
            .is_ok_and(|class: &Bound<'_, PyType>| {
                class.is_subclass_of::<PyBaseException>().unwrap_or(false)
            });
        if !is_exception_type {
            return Err(AtuneError::new_err(format!(
                "catch= takes exception *types*, and {} is not one: pass the class itself, as in \
                 catch=(RuntimeError,)",
                item.repr()?
            )));
        }
    }
    Ok(Some(PyTuple::new(catch.py(), items)?.unbind()))
}

/// Validates callback callables before an optimize run starts.
pub(crate) fn validated_callbacks(
    callbacks: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let Some(callbacks) = callbacks else {
        return Ok(Vec::new());
    };
    let iter = callbacks.try_iter().map_err(|_| {
        AtuneError::new_err(
            "callbacks= takes a sequence of callables, each called as callback(study, trial)",
        )
    })?;
    let mut out = Vec::new();
    for item in iter {
        let item = item?;
        if !item.is_callable() {
            return Err(AtuneError::new_err(format!(
                "callbacks= takes callables, and {} is not one: each is called as \
                 callback(study, trial)",
                item.repr()?
            )));
        }
        out.push(item.unbind());
    }
    Ok(out)
}

/// One shared first-exception slot for objective and callback failures.
#[derive(Debug, Default)]
pub(crate) struct ErrSlot {
    err: OnceLock<PyErr>,
    /// The run whose exceptions land here; empty outside an `optimize` run.
    run: Option<RunStop>,
}

impl ErrSlot {
    /// The slot of one `optimize` run, which an interrupt recorded here stops.
    pub(crate) fn for_run(run: RunStop) -> Self {
        Self {
            err: OnceLock::new(),
            run: Some(run),
        }
    }

    pub(crate) fn record(&self, error: PyErr) {
        let _ = self.err.set(error);
    }

    /// Records an exception an objective or a callback raised. Process-control
    /// exceptions always escape `optimize`, even when `catch` names
    /// `BaseException`, and stop the run, whichever of the two raised them
    /// them; core still finalizes the trial in flight first. Any other
    /// exception is recorded unless `catch` matches it, and the run continues.
    pub(crate) fn record_raised(&self, py: Python<'_>, error: PyErr, catch: Option<&Py<PyTuple>>) {
        if error.is_instance_of::<PyKeyboardInterrupt>(py)
            || error.is_instance_of::<PySystemExit>(py)
        {
            if let Some(run) = &self.run {
                run.request();
            }
        } else if catch.is_some_and(|types| error.is_instance(py, types.bind(py).as_any())) {
            return;
        }
        self.record(error);
    }

    pub(crate) fn read(&self, py: Python<'_>) -> Option<PyErr> {
        self.err.get().map(|error| error.clone_ref(py))
    }
}

/// A scheduler wrapper that invokes Python callbacks after each terminal trial.
pub(crate) struct CallbackScheduler {
    inner: Arc<dyn Scheduler>,
    study: Py<Study>,
    callbacks: Vec<Py<PyAny>>,
    errors: Arc<ErrSlot>,
}

impl Debug for CallbackScheduler {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("CallbackScheduler")
            .field("callbacks", &self.callbacks.len())
            .finish_non_exhaustive()
    }
}

impl CallbackScheduler {
    pub(crate) fn new(
        inner: Arc<dyn Scheduler>,
        study: Py<Study>,
        callbacks: Vec<Py<PyAny>>,
        errors: Arc<ErrSlot>,
    ) -> Self {
        Self {
            inner,
            study,
            callbacks,
            errors,
        }
    }
}

impl Scheduler for CallbackScheduler {
    fn fan_report_mode(&self) -> FanReportMode {
        self.inner.fan_report_mode()
    }

    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> atune_facade::Result<Decision> {
        self.inner.on_report(study, trial, step, values)
    }

    fn on_trial_end(
        &self,
        study: &StudyView,
        trial: &trial::FrozenTrial,
    ) -> atune_facade::Result<Vec<Command>> {
        let commands = self.inner.on_trial_end(study, trial)?;
        Python::attach(|py| {
            let frozen = match Bound::new(py, FrozenTrial::new(trial.clone())) {
                Ok(frozen) => frozen,
                Err(error) => {
                    self.errors.record(error);
                    return;
                }
            };
            for callback in &self.callbacks {
                if let Err(error) = callback.call1(py, (self.study.clone_ref(py), frozen.clone())) {
                    self.errors.record_raised(py, error, None);
                    break;
                }
            }
        });
        Ok(commands)
    }

    fn resume_candidates(&self, study: &StudyView) -> atune_facade::Result<Vec<Command>> {
        self.inner.resume_candidates(study)
    }

    fn state(&self) -> atune_facade::Result<Option<SchedulerState>> {
        self.inner.state()
    }

    fn restore_state(&self, blob: &SchedulerState) -> atune_facade::Result<()> {
        self.inner.restore_state(blob)
    }
}

/// Adapts one Python callable to the core objective seam.
#[derive(Debug)]
pub(crate) struct PyObjective {
    obj: Py<PyAny>,
    errors: Arc<ErrSlot>,
    catch: Option<Py<PyTuple>>,
    study: Arc<atune_facade::Study>,
}

impl PyObjective {
    pub(crate) fn new(obj: Py<PyAny>, study: Arc<atune_facade::Study>) -> Self {
        Self::new_with_callbacks(obj, Arc::new(ErrSlot::default()), None, study)
    }

    pub(crate) fn new_with_callbacks(
        obj: Py<PyAny>,
        errors: Arc<ErrSlot>,
        catch: Option<Py<PyTuple>>,
        study: Arc<atune_facade::Study>,
    ) -> Self {
        Self {
            obj,
            errors,
            catch,
            study,
        }
    }

    pub(crate) fn read_err(&self, py: Python<'_>) -> Option<PyErr> {
        self.errors.read(py)
    }

    fn record_err(&self, py: Python<'_>, error: PyErr) {
        self.errors.record_raised(py, error, self.catch.as_ref());
    }
}

impl Objective for PyObjective {
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> atune_facade::Result<Outcome> {
        Python::attach(|py| {
            let (handle, active) = Trial::new(ctx, Arc::clone(&self.study));
            let bound = match Bound::new(py, handle) {
                Ok(bound) => bound,
                Err(error) => {
                    self.record_err(py, error);
                    return Err(objective_error("could not construct the Trial handle"));
                }
            };
            let call = self.obj.call1(py, (&bound,));
            finish_evaluation(self, py, &bound, &active, call)
        })
    }
}

fn finish_evaluation(
    objective: &PyObjective,
    py: Python<'_>,
    bound: &Bound<'_, Trial>,
    active: &Arc<AtomicBool>,
    mut call: PyResult<Py<PyAny>>,
) -> atune_facade::Result<Outcome> {
    // Schema and storage errors remain typed Python exceptions. An
    // objective's original failure remains authoritative if it raised.
    if let Err(error) = bound.borrow().flush_constraints()
        && (call.is_ok()
            || call
                .as_ref()
                .is_err_and(|error| is_pruned(py, error) || error.is_instance_of::<Paused>(py)))
    {
        call = Err(error);
    }
    // Retire the borrowed handle before core moves or drops its stack
    // context. The atomic flip is safe if Python holds the handle past
    // this objective call or releases it on another thread.
    active.store(false, Ordering::SeqCst);
    map_evaluation_call(objective, py, call)
}

fn map_evaluation_call(
    objective: &PyObjective,
    py: Python<'_>,
    call: PyResult<Py<PyAny>>,
) -> atune_facade::Result<Outcome> {
    match call {
        Ok(value) => match convert::outcome_from_py(value.bind(py)) {
            Ok(outcome) => Ok(outcome),
            Err(message) => Err(objective_error(&message)),
        },
        Err(error) if is_pruned(py, &error) => Err(atune_facade::Error::TrialPruned),
        Err(error) if error.is_instance_of::<Paused>(py) => Err(atune_facade::Error::TrialPaused),
        Err(error) => {
            let summary = pyerr_summary(py, &error);
            objective.record_err(py, error);
            Err(objective_error(&summary))
        }
    }
}

/// Optuna stays optional: consult only an already-imported module, and match
/// the actual exception class (including subclasses), never its name.
fn is_pruned(py: Python<'_>, error: &PyErr) -> bool {
    if error.is_instance_of::<Pruned>(py) {
        return true;
    }
    let resolved = || -> PyResult<bool> {
        let modules = py.import("sys")?.getattr("modules")?;
        let Some(optuna) = modules.cast::<PyDict>()?.get_item("optuna")? else {
            return Ok(false);
        };
        let class = optuna.getattr("TrialPruned")?;
        Ok(error.matches(py, class)?)
    };
    resolved().unwrap_or(false)
}

fn objective_error(message: &str) -> atune_facade::Error {
    atune_facade::Error::objective(io::Error::other(message.to_owned()))
}

fn pyerr_summary(py: Python<'_>, error: &PyErr) -> String {
    match error
        .value(py)
        .str()
        .and_then(|text| text.extract::<String>())
    {
        Ok(message) => message,
        Err(_) => "objective raised an exception".to_owned(),
    }
}
