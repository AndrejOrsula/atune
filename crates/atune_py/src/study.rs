//! The `Study` handle: `optimize`, the manual ask/tell path, and reads.
//!
//! `optimize(objective, n_trials, timeout, n_jobs, catch, callbacks)`
//! **delegates to core's
//! [`optimize_with`](atune_facade::Study::optimize_with)** through a
//! [`PyObjective`] adapter, rather than driving its own ask/tell loop. That is
//! what makes the two RL headline features work through the bindings: the
//! multi-seed **tune fan** (`n_seeds > 1`) and PBT
//! [`Fork`](atune_facade::Decision::Fork) children with their lineage — both
//! materialized by core's private `run_trial`/`run_fan`, which a hand-rolled
//! loop bypassed (fans collapsed to one evaluation; forks were dropped).
//!
//! Because the core study `create_study` builds is `unbounded` and
//! `parallelism(1)`, each `optimize` call **resumes** that same study through
//! [`builder().load(id)`](atune_facade::study::StudyBuilder::load) with a
//! bounded, parallel handle — which also restores sampler/scheduler state from
//! storage (the sampler/scheduler state seam), so DEHB/CMA-ES/PBT resume correctly. The
//! bound is `base + n_trials` trials, where `base` is the study's current trial
//! count; a fanned trial is **one** trial (its `k` replicates are sub-results),
//! so exactly `n_trials` new trials run regardless of fan width. With
//! `n_trials=None` there is no trial bound at all, and the run ends on
//! `timeout=`, on [`Study::stop`] or when an exhaustive sampler runs out.
//!
//! Both stop conditions are core's own, checked at the top of `ask`: the
//! wall-clock `timeout` is `Budget::deadline_millis`, and a cooperative
//! `stop()` is the loaded handle's `StopHandle`; the
//! `callbacks` are carried by [`CallbackScheduler`] on the scheduler seam's
//! trial-end hook. The loaded handle shares the wrapper's core template queue,
//! so enqueue calls made before or during a run are consumed in one FIFO stream.
//! The loaded handle also shares finalization admission and poisoning because
//! both handles retain the same mutable sampler and scheduler objects.
//!
//! The GIL is released around the whole core run (`py.detach`), and
//! [`PyObjective::evaluate`] re-attaches for each objective call — so under
//! `n_jobs > 1` core's worker threads get real parallel ask/tell bookkeeping
//! while the Python objectives serialize on the GIL. Outside a run, the
//! user-attribute accessors and every read that syncs or snapshots the study
//! release the GIL around their storage round trips (on the journal, each
//! write includes an `fsync`) through [`Study::detached`], whose
//! documentation carries the safety argument and says why `ask` and `tell`
//! still hold it. History import (`add_trial`/`add_trials`) holds it too;
//! [`Study::append_history`] says why. A raised
//! `atune.Pruned`/`Paused` maps to
//! the core prune/pause sentinel; any other exception is captured and re-raised
//! verbatim after the run unwinds. Core's `run_trial` also consults
//! `ctx.is_pruned()`/`is_paused()` itself, so a Python objective that *catches*
//! `atune.Pruned` and returns a value is still recorded pruned — the
//! swallowed-prune case, fixed here for free by the delegation.
//!
//! [`ask`](Study::ask)/[`tell`](Study::tell) stay the sequential,
//! single-evaluation path (no fan, no forks — Optuna's ask/tell does not fan
//! either); use `optimize` for the fan.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

use atune_facade::atune_core::study::StudySnapshot;
use atune_facade::id::TrialId;
use atune_facade::scheduler::Scheduler;
use atune_facade::space::{Assignment, CatChoices, Distribution, ParamValue, ValueKind};
use atune_facade::trial::TrialState;
use numpy::PyArray1;
use pyo3::prelude;
use pyo3::prelude::{
    Bound, Py, PyAnyMethods, PyDictMethods, PyListMethods, PyRef, PyResult, Python, pymethods,
};
use pyo3::types::{PyAny, PyBool, PyDict, PyList};

use crate::errors::{self, AtuneError};
use crate::frozen::FrozenTrial;
use crate::objective::{CallbackScheduler, ErrSlot, PyObjective};
use crate::ownership::{ActiveRunGuard, ActiveRunSlot, ParkedTrial, Term};
use crate::report::{LineageNode, ReevalReport, ResourceLedger};
use crate::trial::Trial;
use crate::{constraints, convert, dto, enums, history, objective, optuna_interop, ownership};
use atune_facade::diagnose::Diagnosis;
use atune_facade::objective::{Objective, TrialCtx};
use atune_facade::sampler::Sampler;
use atune_facade::storage::Storage;
use atune_facade::study::{FinalReport, StudyBuilder};
use atune_facade::trial::TrialTemplate;
use atune_facade::{Budget, PedAnova, optuna_compat, trial};
use std::fmt;
use std::fmt::{Debug, Formatter};
use std::path::PathBuf;

/// A Python-callable study handle.
#[prelude::pyclass(name = "Study", module = "atune")]
pub(crate) struct Study {
    // The parked owner is declared before the core handle it borrows. It also
    // retains an Arc of that core handle for its full context lifetime.
    /// The thread that created this Python handle. Live operations remain
    /// thread-bound even though cleanup is deliberately thread-safe.
    owner_thread: ThreadId,
    /// The live ask/tell owner, if one trial is between ask and tell.
    parked: Mutex<Option<Arc<ParkedTrial>>>,
    /// The core study; ask/tell and every read coordinate through it.
    inner: Arc<atune_facade::Study>,
    /// Owns one run-local stop flag and rejects nested/competing mutations.
    /// The slot itself retains no callback or handle graph.
    active_run: Arc<ActiveRunSlot>,
    /// The backend, sampler and scheduler `inner` was built from, retained so
    /// `optimize` can [`load`](atune_facade::study::StudyBuilder::load) a
    /// bounded, parallel handle that resumes the *same* study with the *same*
    /// seams (and their restored state). Independent `Arc` clones of what
    /// `inner` already holds, so their drop order relative to `inner` and the
    /// parked ctx is irrelevant.
    storage: Arc<dyn Storage>,
    sampler: Arc<dyn Sampler>,
    scheduler: Arc<dyn Scheduler>,
    /// The handle-local settings `inner` was built with, re-applied to every
    /// handle `optimize` rebuilds.
    settings: HandleSettings,
}

/// Handle-local study settings: they shape how this handle runs the study
/// but are not stored with it, so every handle over the study applies them.
#[derive(Debug, Clone, Default)]
pub(crate) struct HandleSettings {
    /// The rung-synchronous fan steps
    /// ([`fan_sync_steps`](atune_facade::study::StudyBuilder::fan_sync_steps)).
    pub(crate) fan_sync_steps: Vec<u64>,
    /// The stop target
    /// ([`target_value`](atune_facade::study::StudyBuilder::target_value)).
    pub(crate) target_value: Option<f64>,
}

impl HandleSettings {
    /// Refuses what the core would refuse when the handle is built, so
    /// `create_study` raises before it persists a study it cannot open.
    ///
    /// # Errors
    ///
    /// [`AtuneError`] for a zero sync step, sync steps without a fan of at
    /// least two seeds, or a non-finite target or one on a multi-objective
    /// study.
    pub(crate) fn validate(&self, tune_seeds: u32, objectives: usize) -> PyResult<()> {
        if self.fan_sync_steps.contains(&0) {
            return Err(AtuneError::new_err(
                "fan_sync_steps must be positive: step 0 is where every replicate starts",
            ));
        }
        if !self.fan_sync_steps.is_empty() && tune_seeds <= 1 {
            return Err(AtuneError::new_err(
                "fan_sync_steps needs a multi-seed fan: pass n_seeds of at least 2",
            ));
        }
        if let Some(target) = self.target_value {
            if !target.is_finite() {
                return Err(AtuneError::new_err(format!(
                    "target_value must be finite, got {target}"
                )));
            }
            if objectives != 1 {
                return Err(AtuneError::new_err(
                    "target_value needs a single-objective study",
                ));
            }
        }
        Ok(())
    }

    /// Applies these settings to a core study builder.
    pub(crate) fn apply(&self, builder: StudyBuilder) -> StudyBuilder {
        let builder = builder.fan_sync_steps(self.fan_sync_steps.iter().copied());
        match self.target_value {
            Some(target) => builder.target_value(target),
            None => builder,
        }
    }
}

impl Debug for Study {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Study")
            .field("owner_thread", &self.owner_thread)
            .field("parked", &self.parked)
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl Study {
    /// Wraps a freshly built core study, retaining the seams and settings it
    /// was built from so `optimize` can rebuild a resuming handle.
    pub(crate) fn new(
        inner: atune_facade::Study,
        storage: Arc<dyn Storage>,
        sampler: Arc<dyn Sampler>,
        scheduler: Arc<dyn Scheduler>,
        settings: HandleSettings,
    ) -> Self {
        Self {
            owner_thread: thread::current().id(),
            parked: Mutex::new(None),
            active_run: ActiveRunSlot::new(),
            inner: Arc::new(inner),
            storage,
            sampler,
            scheduler,
            settings,
        }
    }

    /// One enqueued dict entry as a core [`ParamValue`].
    ///
    /// # Errors
    ///
    /// [`AtuneError`] when the value is a categorical label the study has no
    /// recorded choice set to resolve against, or one that is not among its
    /// choices.
    fn enqueued_value(&self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<ParamValue> {
        if let Some(value) = self.enqueued_categorical_value(name, value)? {
            return Ok(value);
        }
        Self::enqueued_scalar_value(name, value)
    }

    fn enqueued_categorical_value(
        &self,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Option<ParamValue>> {
        // A recorded categorical wins before Python scalar classification. A
        // categorical integer is still ParamValue::Cat(index), not I64, and
        // both its stable label and exact payload must match.
        if let Some(choices) = self.categorical_choices(value.py(), name)? {
            let (label, payload) = convert::categorical_choice(value)?;
            let index = choices.index_of_typed(&label, &payload).ok_or_else(|| {
                AtuneError::new_err(format!(
                    "enqueue(): {label:?} with its recorded scalar type is not one of `{name}`'s \
                     recorded choices {:?}",
                    choices.as_slice()
                ))
            })?;
            return Ok(Some(ParamValue::Cat(index)));
        }
        Ok(None)
    }

    fn enqueued_scalar_value(name: &str, value: &Bound<'_, PyAny>) -> PyResult<ParamValue> {
        // `bool` before `int`, because Python's `bool` **is** an `int` subclass:
        // extracting an integer first would enqueue `True` as the integer `1` and a
        // `suggest_bool` would then reject it as the wrong kind.
        if value.is_instance_of::<PyBool>() {
            return Ok(ParamValue::Bool(value.extract::<bool>()?));
        }
        // Integers before floats for the same reason in the other direction: pyo3
        // will widen an `int` to `f64`, and an integer parameter enqueued as a
        // float is a different kind.
        if let Ok(int) = value.extract::<i64>() {
            return Ok(ParamValue::I64(int));
        }
        if let Ok(float) = value.extract::<f64>() {
            return Ok(ParamValue::F64(float));
        }
        // Anything else would need a categorical choice set, but none exists.
        let label = value.str()?.extract::<String>()?;
        Err(AtuneError::new_err(format!(
            "enqueue(): cannot resolve the choice {label:?} for `{name}`, because this study has \
             no recorded choices for it yet — a categorical is stored as an index into a choice \
             set, so enqueue one only for a parameter the study has already seen (suggest it in a \
             trial first, or enqueue the numeric parameters and let `{name}` be sampled)"
        )))
    }

    /// The categorical choice set this study knows for `name`.
    ///
    /// A categorical crosses the boundary as a label, but a core
    /// [`ParamValue::Cat`] is an **index** into a specific choice set, so the
    /// label has to be resolved against one. Two places can supply it: the study's
    /// declared space, or — for the define-by-run studies this binding creates —
    /// the choice set an earlier trial recorded under that name. Neither existing
    /// means the study has never seen the parameter, and no index can be invented
    /// for it: an index guessed from the dict's own ordering would enqueue a
    /// *different* choice than the caller wrote.
    ///
    /// # Errors
    ///
    /// [`AtuneError`] naming the parameter when no choice set is known, or naming
    /// the choices when `label` is not one of them.
    fn categorical_choices(&self, py: Python<'_>, name: &str) -> PyResult<Option<CatChoices>> {
        let declared = self
            .inner
            .config()
            .space()
            .and_then(|space| space.distribution(name))
            .cloned();
        match declared {
            Some(Distribution::Cat { choices }) => Ok(Some(choices)),
            Some(_) => Ok(None),
            None => {
                // A define-by-run study keeps the choice set on earlier trials.
                self.detached(py, |inner| {
                    Ok(inner
                        .view()?
                        .all()
                        .find_map(|trial| match trial.distributions.get(name) {
                            Some(Distribution::Cat { choices }) => Some(choices.clone()),
                            _ => None,
                        }))
                })
            }
        }
    }

    /// Every trial in the study, ordered by number.
    ///
    /// Shared by the [`trials`](Study::trials) property and an unfiltered
    /// [`get_trials`](Study::get_trials), so the two can never answer differently.
    ///
    /// # Errors
    ///
    /// Whatever opening the study's canonical snapshot surfaces.
    fn all_trials(&self, py: Python<'_>) -> PyResult<Vec<FrozenTrial>> {
        self.ensure_owner()?;
        self.detached(py, |inner| {
            let snapshot = inner.snapshot()?;
            Ok(snapshot
                .view()
                .all()
                .cloned()
                .map(FrozenTrial::new)
                .collect())
        })
    }

    /// The count used by a built-in callback; same canonical records as reads.
    pub(crate) fn callback_trial_count(
        &self,
        py: Python<'_>,
        states: Option<&[TrialState]>,
    ) -> PyResult<usize> {
        self.ensure_owner()?;
        self.detached(py, |inner| {
            Ok(inner
                .view()?
                .all()
                .filter(|trial| states.is_none_or(|states| states.contains(&trial.state)))
                .count())
        })
    }

    /// Validates and appends one immutable source without driving ask/tell.
    ///
    /// Unlike the study's other storage-touching paths, this one keeps the
    /// GIL for its whole length. It freezes the constraint-key schema through
    /// [`constraints::remember_keys`](crate::constraints::remember_keys): a
    /// read of the study's metadata, then a write only when the key is
    /// absent. That pair is atomic only because every caller holds the GIL
    /// (the other caller is a `Trial`'s constraint flush). The distribution
    /// compatibility scan has the same shape: it reads a snapshot, then
    /// appends. Releasing the GIL here would first need proof that neither
    /// sequence can interleave with another Python thread's write, and
    /// history import is not the per-trial path the release exists for.
    fn append_history(&self, trial: &FrozenTrial) -> PyResult<()> {
        let trial = &trial.inner;
        self.validate_history_shape(trial)?;
        let snapshot = self.inner.snapshot().map_err(errors::err_to_py)?;
        Self::validate_history_distributions(trial, &snapshot)?;
        let keys = history::constraint_keys(trial)?;
        constraints::validate_keys(&self.inner, &keys)?;
        constraints::remember_keys(&self.inner, &keys)?;
        self.inner
            .recover_finalizations()
            .map_err(errors::err_to_py)?;
        history::append(self.storage.as_ref(), self.inner.id(), trial).map_err(errors::err_to_py)
    }

    fn validate_history_shape(&self, trial: &trial::FrozenTrial) -> PyResult<()> {
        if !matches!(
            trial.state,
            TrialState::Complete | TrialState::Pruned | TrialState::Failed
        ) {
            return Err(AtuneError::new_err(
                "add_trial supports only complete, pruned, and failed terminal history",
            ));
        }
        if trial.state == TrialState::Complete
            && trial.values.as_ref().is_none_or(|values| {
                values.len() != self.inner.config().directions().len()
                    || values.iter().any(|value| value.is_nan())
            })
        {
            return Err(AtuneError::new_err(
                "trial objective values do not match the study directions",
            ));
        }
        if trial.params.len() != trial.distributions.len() {
            return Err(AtuneError::new_err(
                "trial params and distributions must have identical keys",
            ));
        }
        Ok(())
    }

    fn validate_history_distributions(
        trial: &trial::FrozenTrial,
        snapshot: &StudySnapshot,
    ) -> PyResult<()> {
        for (name, value) in &trial.params {
            let distribution = trial
                .distributions
                .get(name)
                .ok_or_else(|| AtuneError::new_err("trial parameter has no distribution"))?;
            if name.is_empty() {
                return Err(errors::err_to_py(atune_facade::Error::InvalidSpace(
                    "a parameter name cannot be empty".into(),
                )));
            }
            distribution.validate().map_err(errors::err_to_py)?;
            if !distribution.contains(value) {
                return Err(AtuneError::new_err(
                    "trial parameter is outside its distribution",
                ));
            }
            for previous in snapshot
                .view()
                .all()
                .filter_map(|trial| trial.distributions.get(name))
            {
                if !previous.is_compatible_with(distribution) {
                    return Err(AtuneError::new_err(format!(
                        "incompatible distribution for {name:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Rejects live operations from a thread other than the creating thread.
    fn ensure_owner(&self) -> PyResult<()> {
        if thread::current().id() == self.owner_thread {
            Ok(())
        } else {
            Err(ownership::wrong_thread("Study"))
        }
    }

    /// The scheduler one `optimize` run uses: this study's own, or it wrapped
    /// in a [`CallbackScheduler`] that runs the validated `callbacks` and
    /// records their first exception in `errors`.
    ///
    /// # Errors
    ///
    /// [`AtuneError`] for a callback that is not callable, or for callbacks
    /// under `workers > 1`.
    fn run_scheduler(
        &self,
        owner: &Bound<'_, Self>,
        callbacks: Option<&Bound<'_, PyAny>>,
        workers: usize,
        errors: &Arc<ErrSlot>,
    ) -> PyResult<Arc<dyn Scheduler>> {
        let callbacks = objective::validated_callbacks(callbacks)?;
        if callbacks.is_empty() {
            return Ok(Arc::clone(&self.scheduler));
        }
        if workers > 1 {
            return Err(AtuneError::new_err(format!(
                "callbacks= needs n_jobs=1, and n_jobs={workers} was requested: a callback runs on \
                 the worker thread that finished the trial, and the Study handle it is handed is \
                 not thread-safe — reading `study` (or calling `study.stop()`) from another thread \
                 cannot work, so it is refused here instead of failing inside your callback"
            )));
        }
        Ok(Arc::new(CallbackScheduler::new(
            Arc::clone(&self.scheduler),
            owner.clone().unbind(),
            callbacks,
            Arc::clone(errors),
        )))
    }

    /// The budget of one `optimize` call: `n_trials` and `max_resource` count
    /// from what the study already holds, and `timeout` is a wall-clock
    /// deadline. A cooperative `stop()` is not part of it; it reaches the run
    /// through the core handle's own stop.
    ///
    /// # Errors
    ///
    /// [`AtuneError`] for a non-positive `timeout` or `max_resource`, or the
    /// core error of the storage reads.
    fn run_budget(
        &self,
        py: Python<'_>,
        n_trials: Option<usize>,
        timeout: Option<f64>,
        max_resource: Option<u64>,
    ) -> PyResult<Budget> {
        // With no `timeout` the deadline is `u64::MAX`, which no real clock
        // reaches.
        let deadline = objective::deadline_millis(timeout)?;
        let mut budget = Budget::new().with_deadline_millis(deadline);
        if let Some(n_trials) = n_trials {
            let base = self.detached(py, atune_facade::Study::trial_count)?;
            budget.max_trials =
                Some(u64::try_from(base.saturating_add(n_trials)).unwrap_or(u64::MAX));
        }
        if let Some(max_resource) = max_resource {
            if max_resource == 0 {
                return Err(AtuneError::new_err(
                    "max_resource= must be a positive amount of the study's resource unit",
                ));
            }
            // Per call, like `n_trials`: what this run may add on top of what
            // the fidelity budget has already charged.
            let spent = self
                .detached(py, atune_facade::Study::resource_ledger)?
                .total;
            budget.max_fidelity_units = Some(spent.saturating_add(max_resource));
        }
        Ok(budget)
    }

    /// Runs one core study operation with the GIL released.
    ///
    /// The storage round trips of the user-attribute accessors and the study
    /// reads go through here, so other Python threads keep running while one
    /// of them waits on disk, a database or the network. Releasing the GIL is
    /// sound on these paths because nothing on them depends on it:
    ///
    /// - **What crosses.** `operation` and its result must be `Send`, which
    ///   is what `PyO3`'s `Ungil` bound on `Python::detach` means without its
    ///   `nightly` feature, so no `Python` token, `Bound`, `Borrowed` or
    ///   `PyRef` can be captured or returned. The callers pass only the core
    ///   study and Rust values; none of them passes a `Py` handle either.
    ///   The caller's own borrow of this `Study` stays in its frame and is
    ///   never dereferenced from another thread.
    /// - **Mutual exclusion.** The wrapper's mutable state is behind its own
    ///   mutexes, and live operations are bound to the creating thread by
    ///   [`ensure_owner`](Self::ensure_owner) and by the parked owner's
    ///   thread check, which compare thread identities rather than rely on
    ///   the GIL. Another thread that reaches this study or its live `Trial`
    ///   while the owner is detached is refused before it touches any state.
    ///   The one exception is a `Trial` the interpreter releases there: its
    ///   cleanup goes through the core's thread-safe owner-token path, as it
    ///   already does whenever a `Trial` is released on another thread. Owner
    ///   leases and fencing tokens are checked by the storage backend.
    /// - **No lock is held across the release.** Callers drop their guards
    ///   on the parked slot and the active-run slot before calling this, so a
    ///   thread holding the GIL never waits on a lock that a detached thread
    ///   holds while that thread waits for the GIL.
    /// - **No Python runs inside.** The base core handle carries only the
    ///   Rust sampler and scheduler the study was built with. The callback
    ///   scheduler and the Python objective exist only on the handles that
    ///   `optimize` and the final stages build, and they re-attach through
    ///   `Python::attach`, which also works from a detached thread.
    ///
    /// `ask` and `tell` remain attached because each can recover pending
    /// finalizations. On a GIL-enabled runtime, the GIL serializes handles in
    /// one process before they reach the study-wide recovery claim. Separate
    /// processes and free-threaded Python do not get that protection; a handle
    /// that loses the claim receives the core's retryable `Error::LeaseLost`,
    /// which this binding raises as `RetryableError`. `optimize` also loads its run
    /// handle while attached because loading performs recovery.
    ///
    /// # Errors
    ///
    /// The core error `operation` returns, mapped by [`errors::err_to_py`].
    fn detached<'s, T, F>(&'s self, py: Python<'_>, operation: F) -> PyResult<T>
    where
        F: Send + FnOnce(&'s atune_facade::Study) -> atune_facade::Result<T>,
        atune_facade::Result<T>: Send,
    {
        let inner: &'s atune_facade::Study = &self.inner;
        py.detach(move || operation(inner))
            .map_err(errors::err_to_py)
    }

    /// Refuses a new optimize/re-evaluation run while manual ask/tell owns a
    /// live trial on this wrapper.
    fn ensure_no_parked_trial(&self) -> PyResult<()> {
        let parked = self
            .parked
            .lock()
            .map_err(|_| ownership::poisoned_ownership_state())?;
        if let Some(owner) = parked.as_ref()
            && owner.is_active()?
        {
            Err(AtuneError::new_err(
                "a previous trial is still outstanding: call tell() before starting another Study mutation",
            ))
        } else {
            Ok(())
        }
    }
}

impl Drop for Study {
    fn drop(&mut self) {
        // PyO3 may run this destructor on a foreign thread for a sendable
        // pyclass. `ParkedTrial::close` uses only the copied owner token and
        // core's synchronized lifecycle path, so no borrowed context is
        // accessed here.
        let Ok(parked) = self.parked.get_mut() else {
            return;
        };
        if let Some(owner) = parked.take() {
            let _ = owner.close();
        }
    }
}

#[pymethods]
impl Study {
    /// Adds terminal history without re-evaluation. Source distributions,
    /// parameters, intermediates, JSON attributes, and canonical constraints
    /// are preserved; destination numbering and timestamps are new. Only
    /// complete, pruned, and failed trials are accepted. Existing queued
    /// configurations stay queued; sampler/scheduler hooks are not invoked.
    fn add_trial(&self, trial: &Bound<'_, FrozenTrial>) -> PyResult<()> {
        self.ensure_owner()?;
        self.ensure_no_parked_trial()?;
        let _run = self.active_run.acquire()?;
        self.append_history(&trial.borrow())
    }

    /// Adds terminal trials in iterable order. Like Optuna, this is not an
    /// atomic batch: a later invalid entry leaves earlier additions committed.
    /// A failed backend reconstruction leaves a diagnosable failed record.
    fn add_trials(&self, trials: &Bound<'_, PyAny>) -> PyResult<()> {
        self.ensure_owner()?;
        self.ensure_no_parked_trial()?;
        let _run = self.active_run.acquire()?;
        for trial in trials.try_iter()? {
            let trial = trial?;
            let trial = trial.extract::<PyRef<'_, FrozenTrial>>()?;
            self.append_history(&trial)?;
        }
        Ok(())
    }

    /// Optimizes by running `objective(trial)` for up to `n_trials` new trials
    /// with `n_jobs` workers (at least one). Resumed studies retain sampler and
    /// scheduler state. A multi-seed fan counts as one trial but calls the
    /// objective once per replicate. Objectives serialize on Python's GIL.
    /// Trial handles are live only during evaluation; using one after it ends
    /// or from another thread raises `AtuneError`.
    ///
    /// # `n_trials=None`
    ///
    /// Runs until `timeout`, [`stop`](Study::stop), or sampler exhaustion. With
    /// no stopping condition it can run forever.
    ///
    /// # `timeout=`
    ///
    /// Positive, finite wall-clock seconds. It prevents new trials after the
    /// deadline; in-flight trials finish. Non-positive or non-finite values
    /// raise `AtuneError`.
    ///
    /// # `max_resource=`
    ///
    /// A positive, keyword-only budget in the study's `resource_unit`
    /// (environment steps by default), counted per call. Each trial is charged
    /// its highest reported step minus any inherited fork prefix. A trial that
    /// crosses the limit finishes; parallel workers can overshoot by one
    /// charge per worker. Objectives that never call `report` are not charged,
    /// so also set `n_trials` or `timeout`. Non-positive values raise
    /// `AtuneError`.
    ///
    /// # `callbacks=`
    ///
    /// Calls each `callback(study, frozen_trial)` once per recorded terminal
    /// trial (`complete`, `pruned`, or `failed`), in order and before the next
    /// trial. Requires `n_jobs=1`. A callback exception skips later callbacks
    /// for that trial; the run continues and re-raises the first exception
    /// afterward. `catch` does not apply. Callback `KeyboardInterrupt` and
    /// `SystemExit` stop the run after the in-flight trial.
    ///
    /// # `catch=`
    ///
    /// A tuple or sequence of exception classes. Matching objective exceptions,
    /// including subclasses, mark trials failed and are suppressed; other
    /// exceptions mark trials failed and the first is re-raised after the run.
    /// An empty sequence is the same as `None`. Invalid entries raise
    /// `AtuneError`. `KeyboardInterrupt` and `SystemExit` are never caught and
    /// stop the run after the in-flight trial.
    ///
    /// # What is deliberately absent
    ///
    /// `gc_after_trial` and `show_progress_bar` are not provided.
    #[pyo3(signature = (objective, n_trials=None, timeout=None, n_jobs=1, catch=None, callbacks=None, *, max_resource=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "Optuna's positional run knobs plus atune's keyword-only resource budget"
    )]
    fn optimize(
        slf: &Bound<'_, Self>,
        objective: Py<PyAny>,
        n_trials: Option<usize>,
        timeout: Option<f64>,
        n_jobs: usize,
        catch: Option<&Bound<'_, PyAny>>,
        callbacks: Option<&Bound<'_, PyAny>>,
        max_resource: Option<u64>,
    ) -> PyResult<()> {
        let py = slf.py();
        let workers = n_jobs.max(1);
        let me = slf.borrow();
        me.ensure_owner()?;
        me.ensure_no_parked_trial()?;
        // One guard owns the whole run, including all setup that can perform
        // recovery or retain callbacks. Re-entry therefore fails before the
        // outer run's stop flag is touched.
        let run: ActiveRunGuard = me.active_run.acquire()?;
        // Validate every argument before a single trial runs, so a bad `catch`
        // element or a non-callable callback costs no evaluations.
        let catch = objective::validated_catch(catch)?;
        // One slot for the whole run: an objective's exception and a callback's
        // land in the same place, so "the first one wins" is true across both.
        let errors = Arc::new(ErrSlot::for_run(run.run_stop()));
        let scheduler = me.run_scheduler(slf, callbacks, workers, &errors)?;
        let budget = me.run_budget(py, n_trials, timeout, max_resource)?;
        // Resume the same study with a bounded, parallel handle. `load` restores
        // the persisted sampler/scheduler state, so a stateful seam (DEHB/CMA-ES/
        // PBT) continues rather than restarts; the seams are the *same* `Arc`s
        // `create_study` built. The load keeps the GIL: it recovers pending
        // finalizations, which `Study::detached` explains.
        let handle = me
            .settings
            .apply(atune_facade::Study::builder())
            .storage(Arc::clone(&me.storage))
            .sampler(Arc::clone(&me.sampler))
            .scheduler(scheduler)
            .budget(budget)
            .parallelism(workers)
            .share_queue_from(&me.inner)
            .share_finalization_runtime_from(&me.inner)
            .load(me.inner.id())
            .map_err(errors::err_to_py)?;
        // From here `study.stop()` reaches this handle's next `ask`.
        run.bind_stop(handle.stop_handle());
        // Released before the run: an objective or a callback that calls back
        // into this `Study` takes its own borrow, and holding one across the run
        // would make a future `&mut self` binding fail there instead of here.
        let objective_study = Arc::clone(&me.inner);
        drop(me);
        let pyobj =
            PyObjective::new_with_callbacks(objective, Arc::clone(&errors), catch, objective_study);
        // Release the outer GIL so core's worker threads can attach;
        // `PyObjective::evaluate` re-takes it per objective call.
        let result = py.detach(|| handle.optimize_with(&pyobj));
        // A raised Python exception is re-raised verbatim, ahead of any core
        // error the run surfaced from it (the faithful-propagation contract).
        if let Some(error) = errors.read(py) {
            return Err(error);
        }
        result.map_err(errors::err_to_py)
    }

    /// Asks the run in flight to stop: the trial in flight finishes, no new
    /// trial starts, [`optimize`](Study::optimize) returns normally.
    ///
    /// Optuna's cooperative stop, with the same meaning `timeout=` has here —
    /// "start no new trial after this" — and callable from the same two places:
    /// inside an objective and inside an
    /// [`optimize(callbacks=…)`](Study::optimize) callback.
    ///
    /// Like everything else on this handle it is a `n_jobs == 1` facility: live
    /// operations are owner-thread-bound, so a worker thread cannot touch the
    /// study at all (that is true of `study.best_value` in an objective today,
    /// and is not new here). The flag *itself* is read by every worker, so a stop raised on the
    /// sequential path ends the run whatever the worker count of the next one.
    ///
    /// ```python
    /// def objective(trial):
    ///     value = train(trial)
    ///     if value < 0.01:        # good enough — stop the search
    ///         study.stop()
    ///     return value
    ///
    /// study.optimize(objective, n_trials=None)   # ends at the first good trial
    /// ```
    ///
    /// Calling it **outside** a run is harmless and does nothing: each
    /// `optimize` owns a fresh run-local flag, so a stray `stop()` cannot make
    /// the next run end before it starts. (Optuna raises there instead. A
    /// no-op is this binding's answer because no active session exists, and
    /// nothing about the study is left changed by the call.)
    ///
    /// It is a request about *new* trials, not a cancellation: the objective in
    /// flight is not interrupted, and calling `stop()` from an objective does not
    /// abandon it — that trial is completed and recorded like any other, with
    /// whatever it returns.
    pub(crate) fn stop(&self) -> PyResult<()> {
        self.ensure_owner()?;
        self.active_run.stop()?;
        Ok(())
    }

    /// Asks for the next trial (one outstanding at a time).
    ///
    /// The sequential, **single-evaluation** path: one `ask`/`tell` round-trip is
    /// exactly one objective evaluation, with no multi-seed fan and no PBT forks
    /// (as in Optuna's ask/tell). Use [`optimize`](Study::optimize) when a study
    /// configured with `n_seeds > 1` or a forking scheduler must materialize its
    /// fan or its population.
    ///
    /// Errors if a previous trial has not been told yet.
    fn ask(&self, py: Python<'_>) -> PyResult<Py<Trial>> {
        self.ensure_owner()?;
        self.active_run.ensure_idle()?;
        self.clear_inactive_parked_trial()?;
        // Recovery and the claim keep the GIL; `Study::detached` explains why.
        self.inner
            .recover_finalizations()
            .map_err(errors::err_to_py)?;
        let Some(ctx) = self.inner.ask().map_err(errors::err_to_py)? else {
            return Err(AtuneError::new_err(
                "no trial is available (the study budget is exhausted or its target value is met)",
            ));
        };
        let owner =
            ParkedTrial::try_new(ctx, Arc::clone(&self.inner)).map_err(errors::err_to_py)?;
        let handle = Trial::new_with_parked(Arc::clone(&owner), Arc::clone(&self.inner));
        *self
            .parked
            .lock()
            .map_err(|_| ownership::poisoned_ownership_state())? = Some(owner);
        Ok(Bound::new(py, handle)?.unbind())
    }

    /// Tells the outstanding trial its terminal state.
    ///
    /// The default (`state=None`, or the explicit `state="complete"`)
    /// **completes** the trial with `values` (a float or a sequence of floats).
    /// `state="pruned"` records it
    /// [pruned](atune_facade::trial::TrialState::Pruned) — no values are written,
    /// its last intermediate becomes its objective. `state="failed"` records it
    /// [failed](atune_facade::trial::TrialState::Failed), with `values` (if given)
    /// used as the failure message string. This lets an ask/tell caller record a
    /// prune or a failure, which the `optimize` path did implicitly through raised
    /// sentinels.
    ///
    /// A default (`state=None`) or explicit `state="complete"` completion is
    /// **not** unconditionally recorded
    /// `Complete`: the trial's context is consulted first, and a scheduler
    /// decision is authoritative even on the manual path (the same rule core's
    /// `run_trial` follows). If a scheduler
    /// pruned or paused the trial through [`Trial.report`](crate::trial::Trial),
    /// the trial is recorded pruned/paused however the objective's `values` were
    /// computed. This path is single-evaluation — it never materializes a fan.
    ///
    /// `trial` must be the exact live handle returned by the outstanding
    /// [`ask`](Self::ask); passing another study's or an expired handle is an
    /// error and leaves the real operation recoverable.
    #[pyo3(signature = (trial, values=None, *, state=None))]
    fn tell(
        &self,
        trial: &Bound<'_, Trial>,
        values: Option<&Bound<'_, PyAny>>,
        state: Option<&str>,
    ) -> PyResult<()> {
        self.ensure_owner()?;
        self.active_run.ensure_idle()?;
        let (action, owner, trial_id) = self.prepare_tell(trial, values, state)?;
        // The terminal write keeps the GIL; `Study::detached` explains why.
        let result: PyResult<()> = owner
            .with_ctx(|ctx| tell_from_action(&self.inner, ctx, action).map_err(errors::err_to_py));
        self.finish_tell(&owner, trial_id, result.is_ok())?;
        result
    }

    /// Queues a configuration to be evaluated as the next trial (warm start).
    ///
    /// atune's spelling of Optuna's `enqueue_trial`: `params` is a dict of
    /// `name -> value`, and those values **outrank the sampler** for the trial
    /// that claims them — every `suggest_*` naming an enqueued parameter returns
    /// the enqueued value instead of a sampled one. Templates are consumed in FIFO
    /// order, so several `enqueue` calls run in the order they were made and the
    /// sampler takes over once the queue is empty. This is how a configuration you
    /// already trust gets evaluated first:
    ///
    /// ```python
    /// study.enqueue({"lr": 1e-3, "batch": 64})
    /// study.optimize(objective, n_trials=20)   # trial 0 is exactly that config
    /// ```
    ///
    /// It is not the same thing as *warm-starting from a prior study's history*
    /// (`atune::transfer`, which injects already-known values as finished trials
    /// and re-evaluates nothing); an enqueued configuration is one the loop runs.
    ///
    /// A `bool`, `int` or `float` value crosses as itself. Anything else crosses
    /// as its `str(x)` **label**, exactly as
    /// [`suggest_categorical`](crate::trial::Trial) stores it, and the label is
    /// resolved to its index in the choice set the study already knows for that
    /// parameter — its declared space, or a choice set an earlier trial recorded.
    /// A study that has never seen the parameter has no choice set to resolve
    /// against, and that raises rather than guessing an index.
    ///
    /// Everything else about the configuration is checked when the trial that
    /// claims it suggests its parameters, and surfaces there as the core's own
    /// error: a name the objective never suggests is simply unused, a value
    /// outside the distribution the objective declares raises then, faithfully.
    ///
    /// On determinism: an enqueued study is **replayable, not pre-determined**.
    /// Which trial number a template lands on depends on which `ask` claims it,
    /// and under `n_jobs > 1` that is thread scheduling. The values are of
    /// course exactly what was enqueued. Unconsumed templates remain in the
    /// in-process core queue after a stopped or failed run.
    fn enqueue(&self, params: &Bound<'_, PyDict>) -> PyResult<()> {
        self.ensure_owner()?;
        let mut fixed = Assignment::new();
        for (key, value) in params {
            let name = key.extract::<String>().map_err(|_| {
                AtuneError::new_err(
                    "enqueue() takes a dict keyed by parameter name, so every key must be a string",
                )
            })?;
            fixed.insert(name.clone(), self.enqueued_value(&name, &value)?);
        }
        self.inner
            .enqueue(TrialTemplate::new_with_fixed_params(fixed))
            .map_err(errors::err_to_py)
    }

    /// User-owned JSON metadata attached to this study.
    #[getter]
    fn user_attrs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.ensure_owner()?;
        let attrs = self.detached(py, atune_facade::Study::user_attrs)?;
        dto::user_attrs_dict(py, &attrs)
    }

    /// Inserts or replaces one JSON-compatible user attribute on this study.
    fn set_user_attr(&self, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if key == constraints::KEYS_ATTR {
            return Err(AtuneError::new_err(
                "atune_py.constraint_keys is binding-owned metadata",
            ));
        }
        self.ensure_owner()?;
        let py = value.py();
        let value = dto::json_from_py(value)?;
        self.detached(py, move |inner| inner.set_user_attr(key, value))
    }

    /// The best trial so far, or `None` if the study has none.
    ///
    /// `None` for a multi-objective study (there is no single best across a
    /// Pareto front — read [`best_trials`](Study::best_trials) instead).
    #[getter]
    fn best_trial(&self, py: Python<'_>) -> PyResult<Option<FrozenTrial>> {
        self.ensure_owner()?;
        Ok(self
            .detached(py, atune_facade::Study::best_trial)?
            .map(FrozenTrial::new))
    }

    /// The best trial's parameters as a dict, or `None` if the study has no best
    /// trial.
    ///
    /// `best_trial.params` in one step — Optuna's quickstart accessor. The `None`
    /// rather than an exception is this binding's own style, the same answer
    /// [`best_trial`](Study::best_trial) gives for the same situation (no
    /// completed trial yet, or a multi-objective study, where there is no single
    /// best across a Pareto front — read [`best_trials`](Study::best_trials)).
    /// Note that Optuna raises `ValueError` here instead.
    ///
    /// A categorical reads back as the type it was suggested as, under the rule
    /// [`FrozenTrial.params`](crate::frozen::FrozenTrial) documents, so
    /// `Model(**study.best_params)` is safe.
    #[getter]
    fn best_params<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.best_trial(py)?.map(|best| best.params(py)).transpose()
    }

    /// The best trial's single objective value, or `None` if the study has no
    /// best trial.
    ///
    /// `best_trial.value` in one step. `None` for the same three reasons that
    /// accessor gives it — no completed trial, a multi-objective study (read
    /// [`best_trials`](Study::best_trials)), or a best trial that carries no value
    /// — and, as with [`best_params`](Study::best_params), a `None` rather than
    /// the `ValueError` Optuna raises.
    #[getter]
    fn best_value(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        Ok(self.best_trial(py)?.and_then(|best| best.value()))
    }

    /// The best trials as a `list[FrozenTrial]`.
    ///
    /// For a multi-objective study this is the Pareto front; for a
    /// single-objective study it is `[best_trial]`, or `[]` when the study has no
    /// trial with a value yet (mirroring Optuna's `best_trials`).
    #[getter]
    fn best_trials(&self, py: Python<'_>) -> PyResult<Vec<FrozenTrial>> {
        self.front_or_best(py)
    }

    /// The Pareto front as a `list[FrozenTrial]`.
    ///
    /// For a multi-objective study, the feasible non-dominated trials; for a
    /// single-objective study, `[best_trial]` (or `[]`), so the accessor reads
    /// the same whatever the objective count.
    fn pareto_front(&self, py: Python<'_>) -> PyResult<Vec<FrozenTrial>> {
        self.front_or_best(py)
    }

    /// Every trial the study knows about, ordered by number.
    ///
    /// A **property**, as Optuna's `study.trials` is — `len(study.trials)`, not
    /// `len(study.trials())`. A property cannot take arguments, so the filtered
    /// read is [`get_trials`](Study::get_trials).
    // Named `trial_list` on the Rust side only because a `#[getter] fn trials`
    // expands to the same `__pymethod_get_trials__` symbol as the `get_trials`
    // method below; `#[getter(trials)]` keeps the Python name.
    #[getter(trials)]
    fn trial_list(&self, py: Python<'_>) -> PyResult<Vec<FrozenTrial>> {
        self.all_trials(py)
    }

    /// Every trial in one of `states`, ordered by number.
    ///
    /// `states` is a sequence of the lowercase state labels
    /// [`FrozenTrial.state`](crate::frozen::FrozenTrial) uses — `"waiting"`,
    /// `"running"`, `"paused"`, `"complete"`, `"pruned"`, `"failed"` — and
    /// `None` (the default) means every state, making
    /// `study.get_trials()` the same list as [`trials`](Study::trials):
    ///
    /// ```python
    /// done = study.get_trials(states=["complete"])
    /// done = study.get_trials(states=[atune.TrialState.COMPLETE])   # the same
    /// ```
    ///
    /// The [`atune.TrialState`](crate::enums) members are accepted because each
    /// one **is** its label — the enum subclasses `str` — so no separate code
    /// path is needed for them and the two spellings cannot answer differently.
    ///
    /// An unrecognised label raises, naming the valid ones; it does not return an
    /// empty list, because a typo that silently finds no trials reads exactly like
    /// a study that has none.
    ///
    /// Optuna's `get_trials` also takes `deepcopy=`, which has no meaning here:
    /// every trial this binding hands out is already an immutable snapshot.
    #[pyo3(signature = (states=None))]
    fn get_trials(
        &self,
        py: Python<'_>,
        states: Option<Vec<String>>,
    ) -> PyResult<Vec<FrozenTrial>> {
        let Some(states) = states else {
            return self.all_trials(py);
        };
        self.ensure_owner()?;
        // Parsed up front, so a bad label raises before any trial is read rather
        // than partway through a filter.
        let wanted: Vec<TrialState> = states
            .iter()
            .map(|state| convert::state_from_str(state))
            .collect::<PyResult<_>>()?;
        self.detached(py, |inner| {
            let snapshot = inner.snapshot()?;
            Ok(snapshot
                .view()
                .all()
                .filter(|trial| wanted.contains(&trial.state))
                .cloned()
                .map(FrozenTrial::new)
                .collect())
        })
    }

    /// The study's name.
    ///
    /// The `name=` `create_study` recorded, read back out of storage — so a
    /// study reopened with [`load_study`](crate::load_study) answers with the name
    /// it was created under. Optuna spells the keyword `study_name`; the property
    /// is `study.study_name` there and `study.name` here.
    #[getter]
    fn name(&self) -> PyResult<String> {
        self.ensure_owner()?;
        Ok(self.inner.config().name().to_owned())
    }

    /// The label of the unit `Trial.report` steps and the fidelity budget count
    /// in, as `create_study(resource_unit=...)` recorded it: `"steps"`
    /// (environment steps, the default), `"episodes"`, `"walltime_ms"`, or a
    /// custom name.
    #[getter]
    fn resource_unit(&self) -> PyResult<String> {
        self.ensure_owner()?;
        Ok(self.inner.config().resource_unit().label().to_owned())
    }

    /// The study's objective directions as a list of
    /// [`atune.StudyDirection`](crate::enums) members, one per objective.
    ///
    /// Always at least one entry, so `len(study.directions)` is the objective
    /// count. Each member **is** the lowercase label `create_study(direction=…)`
    /// accepts, because `StudyDirection` subclasses `str`, so
    /// `study.directions[0] == "minimize"` and
    /// `study.directions[0] == atune.StudyDirection.MINIMIZE` are both true.
    #[getter]
    fn directions<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.ensure_owner()?;
        self.inner
            .config()
            .directions()
            .iter()
            .map(|direction| enums::direction_member(py, *direction))
            .collect()
    }

    /// The study's single objective direction, `"minimize"` or `"maximize"`, as
    /// an [`atune.StudyDirection`](crate::enums) member.
    ///
    /// **Raises** for a multi-objective study, naming
    /// [`directions`](Study::directions) — unlike
    /// [`best_value`](Study::best_value), which answers `None` there. The
    /// difference is deliberate: "no best value yet" is a real answer about a
    /// real study, while a study with two directions has no single direction at
    /// all, and a `None` would let `if study.direction == "minimize"` read as
    /// "maximize" for it. Optuna raises here too.
    #[getter]
    fn direction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.ensure_owner()?;
        let directions = self.inner.config().directions();
        match directions {
            [single] => enums::direction_member(py, *single),
            _ => Err(AtuneError::new_err(format!(
                "this study has {} objectives, so it has no single direction: read `directions` \
                 instead",
                directions.len()
            ))),
        }
    }

    /// The objective names `create_study(metric_names=…)` recorded, or `None` if
    /// none were.
    ///
    /// One name per direction when present, in objective order — the labels
    /// reports and dashboards use for the columns
    /// [`trials_dataframe`](Study::trials_dataframe) calls `values_0`, `values_1`,
    /// ….
    #[getter]
    fn metric_names(&self) -> PyResult<Option<Vec<String>>> {
        self.ensure_owner()?;
        Ok(self.inner.config().metric_names().map(<[String]>::to_vec))
    }

    /// Hyperparameter importance as a `dict[str, float]`, most important first.
    ///
    /// The in-house **PED-ANOVA** evaluator: a closed-form, fully
    /// deterministic score over the study's completed trials answering "which
    /// hyperparameters mattered for reaching the good trials?". `objective`
    /// selects the objective for a multi-objective study (`0` = the usual
    /// single-objective case). With `normalize=True` (the default) the values
    /// sum to one and the dict is insertion-ordered most-important-first, exactly
    /// as Optuna's `get_param_importances` returns; `normalize=False` yields the
    /// raw PED-ANOVA values in the same order. `conditional=True` scores every
    /// parameter any completed trial recorded, treating a trial without it as
    /// its own group (conditional PED-ANOVA, Optuna 5's default); the default
    /// False keeps the original evaluator, which drops parameters some trials
    /// lack.
    #[pyo3(signature = (objective=0, *, normalize=true, conditional=false))]
    fn param_importance<'py>(
        &self,
        py: Python<'py>,
        objective: usize,
        normalize: bool,
        conditional: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.ensure_owner()?;
        let importances = self.detached(py, |inner| {
            let snapshot = inner.snapshot()?;
            let raw = PedAnova::new()
                .with_conditional(conditional)
                .param_importances_snapshot(&snapshot, objective)?;
            Ok(if normalize {
                atune_facade::normalized(&raw)
            } else {
                raw
            })
        })?;
        // A Python dict preserves insertion order, so inserting in the returned
        // descending-importance order matches Optuna's most-important-first dict.
        let dict = PyDict::new(py);
        for entry in importances {
            dict.set_item(entry.name, entry.importance)?;
        }
        Ok(dict)
    }

    /// `atune doctor`'s advisory findings for this study, as the parsed
    /// `atune doctor --format json` object.
    ///
    /// The dict has `completed`, `insufficient_data` and `findings` (each
    /// `{parameter, message, fix, rule}`, with the rule's measurements tagged
    /// by `rule["kind"]`), plus `unchecked` (`{kind, reason}`) when a rule did
    /// not run. Below 8 completed trials `insufficient_data` is `True` and no
    /// rule runs. Nothing is sampled, written or changed.
    ///
    /// `sampler` names the sampler the study runs with, spelled as `atune
    /// doctor --sampler` spells it: `"random"`, `"tpe"`, `"qmc"`, `"grid"`,
    /// `"nsga2"`, `"gp"` or `"cmaes"`. A study does not record its sampler, so
    /// with `None` the sampler-mismatch and budget-starved rules are listed in
    /// `unchecked` instead of guessed. Any other name raises `AtuneError`.
    #[pyo3(signature = (sampler=None))]
    fn diagnose<'py>(&self, py: Python<'py>, sampler: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
        self.ensure_owner()?;
        let sampler = sampler.map(convert::sampler_choice_from_str).transpose()?;
        let diagnosis = self.detached(py, |inner| Diagnosis::compute_study(inner, sampler))?;
        let json = serde_json::to_string(&diagnosis).map_err(|error| {
            AtuneError::new_err(format!("the diagnosis did not serialize: {error}"))
        })?;
        py.import("json")?.call_method1("loads", (json,))
    }

    /// Writes this study as an Optuna journal file at `path`, the file
    /// `atune export --optuna PATH` writes.
    ///
    /// `optuna.load_study(storage=JournalStorage(JournalFileBackend(path)))`
    /// and `optuna-dashboard` open it. Trials keep their numbers, states,
    /// values, per-trial distributions, typed categorical choices (`32` stays
    /// the integer `32`), intermediate values, user attributes and
    /// constraints; a paused trial becomes RUNNING. The file is written to a
    /// temporary sibling and published only once complete, and a `path` that
    /// is one of this study's own files raises `AtuneError`. Needs no Optuna
    /// install.
    fn export_optuna_journal(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        self.ensure_owner()?;
        self.detached(py, move |inner| {
            optuna_interop::export_journal(inner, &path)
        })
    }

    /// Writes this study as an Optuna RDB-sqlite database at `path`, the file
    /// `atune export --optuna-rdb PATH` writes.
    ///
    /// `optuna.load_study(storage="sqlite:///PATH")` and `optuna-dashboard
    /// sqlite:///PATH` open it; the trials map as
    /// [`export_optuna_journal`](Self::export_optuna_journal) maps them. An
    /// existing file at `path` is replaced once the new database is complete,
    /// and a `path` that is one of this study's own files raises `AtuneError`.
    fn export_optuna_rdb(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        self.ensure_owner()?;
        self.detached(py, move |inner| {
            optuna_compat::export_study_rdb(inner, path)
        })
    }

    /// The fork genealogy as a `list[LineageNode]`, in trial-number order.
    ///
    /// Each node exposes its `number`, its `parent` (the donor trial's
    /// **number**, or `None` for a root), whether it `is_fork` or `is_restart`,
    /// its `restart` mode and `fork_step`, and its single objective `value`.
    /// Reconstructed from parent links, recorded parameters and each child's
    /// lineage record, so a PBT study's population tree is fully recoverable
    /// from storage.
    fn lineage(&self, py: Python<'_>) -> PyResult<Vec<LineageNode>> {
        self.ensure_owner()?;
        // Reconstruct the lineage and resolve parent ids from one hydrated
        // presentation snapshot. The raw `StudyView` remains the sampler and
        // listing seam; reporting must not mix a later trial read with the
        // lineage it is explaining.
        self.detached(py, |inner| {
            let snapshot = inner.snapshot()?;
            let view = snapshot.view();
            let entries = snapshot.lineage();
            let all: Vec<trial::FrozenTrial> = view.all().cloned().collect();
            Ok(entries
                .iter()
                .map(|entry| {
                    let parent_number = entry
                        .parent
                        .and_then(|id| all.iter().find(|trial| trial.id == id))
                        .map(|trial| trial.number.get());
                    LineageNode::new(entry, parent_number)
                })
                .collect())
        })
    }

    /// The schedule that produced trial `trial_number`, as the parsed
    /// `atune.recipe` version-1 JSON object.
    ///
    /// `segments` run from the start of the trial's inherited training to the
    /// trial itself, each with its `trial` number, `start_step`, `end_step`,
    /// typed `params` and the fork or restart `event` that began it. Raises
    /// `AtuneError` naming the trial when a trial on the path is a fork without
    /// a lineage record or names a donor the study does not contain.
    fn recipe<'py>(&self, py: Python<'py>, trial_number: u64) -> PyResult<Bound<'py, PyAny>> {
        self.ensure_owner()?;
        // The read reports a trial number the study does not contain as
        // `None`, which is raised once the GIL is back.
        let json = self
            .detached(py, |inner| {
                let snapshot = inner.snapshot()?;
                let Some(trial) = snapshot
                    .view()
                    .all()
                    .find(|trial| trial.number.get() == trial_number)
                    .map(|trial| trial.id)
                else {
                    return Ok(None);
                };
                snapshot
                    .recipe(trial)
                    .and_then(|recipe| recipe.to_json())
                    .map(Some)
            })?
            .ok_or_else(|| {
                AtuneError::new_err(format!("trial {trial_number} is not in the study"))
            })?;
        py.import("json")?.call_method1("loads", (json,))
    }

    /// The held-out-seed re-evaluation stage (see [Re-evaluate on held-out
    /// seeds](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)).
    ///
    /// Re-runs `objective` under the disjoint **test** seeds for the top `top_k`
    /// tune-ranked trials and returns a report whose `best` is the *test*-ranked
    /// best (not necessarily the tune-ranked one — that gap is the point). Needs a
    /// single-objective study whose seed protocol declares test seeds
    /// (`create_study(n_test_seeds=...)`).
    ///
    /// The Python objective is adapted into a core `Objective`; an exception it
    /// raises during re-evaluation is captured and re-raised here after the stage
    /// unwinds.
    #[pyo3(signature = (objective, top_k))]
    fn reevaluate(
        &self,
        py: Python<'_>,
        objective: Py<PyAny>,
        top_k: usize,
    ) -> PyResult<ReevalReport> {
        self.final_stage(py, objective, |inner, objective| {
            inner.reevaluate_with(objective, top_k)
        })
    }

    /// The checkpoint estimand: evaluate each of the top `top_k` tune-ranked
    /// trials' **latest checkpoint** under the held-out test seeds, without
    /// training.
    ///
    /// The objective sees `trial.evaluation == "checkpoint"`, the checkpoint
    /// as `trial.parent_checkpoint` (its step as `trial.parent_step`), and the
    /// trial's configuration from `suggest_*`; it loads the checkpoint and
    /// evaluates it. A trial that never recorded a checkpoint is reported
    /// with a NaN `test_value` and the objective does not run for it. Returns
    /// the same report as `reevaluate`, and needs the same single-objective
    /// study with test seeds. Results are stored beside the trial and reused
    /// for the same checkpoint; the trial's own values are untouched.
    #[pyo3(signature = (objective, top_k))]
    fn evaluate_checkpoints(
        &self,
        py: Python<'_>,
        objective: Py<PyAny>,
        top_k: usize,
    ) -> PyResult<ReevalReport> {
        self.final_stage(py, objective, |inner, objective| {
            inner.evaluate_checkpoints_with(objective, top_k)
        })
    }

    /// The recipe estimand: train each of the top `top_k` tune-ranked trials
    /// afresh **following its recipe** under the held-out test seeds.
    ///
    /// The objective sees `trial.evaluation == "recipe"` and the schedule as
    /// `trial.recipe` (the `Study.recipe` dict); `suggest_*` returns the
    /// recipe's first-segment configuration, and there is no parent
    /// checkpoint. Returns the same report as `reevaluate`; a trial whose
    /// lineage is incomplete raises `AtuneError` before any objective runs.
    /// Results are stored beside the trial and reused for the same recipe.
    #[pyo3(signature = (objective, top_k))]
    fn replay_recipes(
        &self,
        py: Python<'_>,
        objective: Py<PyAny>,
        top_k: usize,
    ) -> PyResult<ReevalReport> {
        self.final_stage(py, objective, |inner, objective| {
            inner.replay_recipes_with(objective, top_k)
        })
    }

    /// The resource ledger: per trial, the resource it was charged for
    /// (`trained`), the resource its lineage represents (`lineage`), its
    /// training `age` since initialization or the last restart, and each
    /// stored evaluation stage's replicate count, plus the study `total` —
    /// what the fidelity budget has consumed — in the study's `unit`.
    fn resource_ledger(&self, py: Python<'_>) -> PyResult<ResourceLedger> {
        self.ensure_owner()?;
        let ledger = self.detached(py, atune_facade::Study::resource_ledger)?;
        ResourceLedger::try_new(py, &ledger)
    }

    /// The study's trials as a `dict[str, numpy.ndarray]`, one entry per column.
    ///
    /// Columns, all of equal length (the number of trials, in
    /// [`trials`](Study::trials) order): `"number"` (int64), `"state"` (an object
    /// column of `atune.TrialState` members, which are the lowercase state
    /// strings), `"value"` (float64, `NaN` where a trial has none)
    /// for a single-objective study or `"values_0".."values_{m-1}"` for a
    /// multi-objective one. A multi-objective trial whose value vector does not
    /// have exactly one entry per direction is treated as missing, so every
    /// `values_*` column contains `NaN` for that trial. There is also one
    /// `"param_<name>"` per distinct parameter —
    /// float64 (`NaN` for a trial missing it) for numeric parameters, `0.0`/`1.0`
    /// for booleans, and an object column for categoricals whose entries carry
    /// the same recorded type `FrozenTrial.params` gives them
    /// (`bool`/`int`/`float`/`str`), or `None` where a trial did not suggest the
    /// parameter.
    ///
    /// A dict of columns rather than a `pandas.DataFrame`, because atune does not
    /// depend on pandas — but the dict *is* a `DataFrame` constructor argument, so
    /// if you have pandas the frame is one line away:
    ///
    /// ```python
    /// import pandas as pd
    /// df = pd.DataFrame(study.trials_dataframe())
    /// ```
    ///
    /// The columns arrive flat, so there is no `multi_index=` to pass; group them
    /// yourself with `df.columns.str.split("_", n=1, expand=True)` if you want
    /// Optuna's two-level frame.
    fn trials_dataframe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.ensure_owner()?;
        // numpy's `from_vec` `.expect()`s the C-API capsule, so a missing numpy
        // would panic *across the FFI* (a `BaseException` that escapes
        // `except atune.AtuneError`). Probe first and surface a clean
        // `AtuneError` instead; the import failure returns as a Python error.
        // NumPy is optional; only this method loads its Python C-API.
        py.import("numpy").map_err(|_| {
            AtuneError::new_err(
                "trials_dataframe() requires numpy; install it with `pip install 'atune[dataframe]'`",
            )
        })?;
        let trials: Vec<trial::FrozenTrial> = self.detached(py, |inner| {
            Ok(inner.snapshot()?.view().all().cloned().collect())
        })?;
        let directions = self.inner.config().directions().len();
        let dict = PyDict::new(py);
        add_dataframe_numbers(py, &dict, &trials)?;
        add_dataframe_states(py, &dict, &trials)?;
        add_dataframe_objectives(py, &dict, &trials, directions)?;
        add_dataframe_params(py, &dict, &trials)?;
        Ok(dict)
    }
}

fn add_dataframe_numbers(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    trials: &[trial::FrozenTrial],
) -> PyResult<()> {
    // number
    let numbers: Vec<i64> = trials
        .iter()
        .map(|trial| i64::try_from(trial.number.get()).unwrap_or(i64::MAX))
        .collect();
    dict.set_item("number", PyArray1::<i64>::from_vec(py, numbers))
}

fn add_dataframe_states(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    trials: &[trial::FrozenTrial],
) -> PyResult<()> {
    // state (a pandas-friendly object column of `atune.TrialState` members,
    // which *are* the lowercase strings this column has always held — so
    // `df["state"] == "complete"` and `df["state"] == atune.TrialState.COMPLETE`
    // both select the same rows)
    let states = PyList::empty(py);
    for trial in trials {
        states.append(enums::state_member(py, trial.state)?)?;
    }
    dict.set_item("state", states)
}

fn add_dataframe_objectives(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    trials: &[trial::FrozenTrial],
    directions: usize,
) -> PyResult<()> {
    // objective value(s)
    if directions <= 1 {
        let values: Vec<f64> = trials
            .iter()
            .map(|trial| trial.single_objective_value().unwrap_or(f64::NAN))
            .collect();
        dict.set_item("value", PyArray1::<f64>::from_vec(py, values))?;
        return Ok(());
    }
    for objective in 0..directions {
        let column: Vec<f64> = trials
            .iter()
            .map(|trial| {
                trial
                    .objective_value()
                    .filter(|values| values.len() == directions)
                    .and_then(|values| values.get(objective).copied())
                    .unwrap_or(f64::NAN)
            })
            .collect();
        dict.set_item(
            format!("values_{objective}"),
            PyArray1::<f64>::from_vec(py, column),
        )?;
    }
    Ok(())
}

fn add_dataframe_params(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    trials: &[trial::FrozenTrial],
) -> PyResult<()> {
    // one column per distinct parameter name, across all trials
    let mut names: BTreeSet<&str> = BTreeSet::new();
    for trial in trials {
        for (name, _) in &trial.params {
            names.insert(name.as_str());
        }
    }
    for name in names {
        add_dataframe_param(py, dict, trials, name)?;
    }
    Ok(())
}

fn add_dataframe_param(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    trials: &[trial::FrozenTrial],
    name: &str,
) -> PyResult<()> {
    let key = format!("param_{name}");
    // The column kind is the kind of the first trial that carries the name;
    // storage's compatibility gate keeps it consistent across trials.
    let kind = trials
        .iter()
        .find_map(|trial| trial.params.get(name).map(ParamValue::kind));
    let column = match kind {
        Some(ValueKind::Cat) => dto::categorical_column(py, trials, name)?.into_any(),
        _ => dto::numeric_column(py, trials, name, kind),
    };
    dict.set_item(key, column)
}

fn tell_from_action(
    study: &atune_facade::Study,
    ctx: &mut TrialCtx<'_>,
    action: Term,
) -> atune_facade::Result<()> {
    match action {
        // A completion consults the context: a scheduler that pruned or
        // paused the trial via `report` is authoritative, so a caught-and-
        // returned prune is still recorded pruned (as core's `run_trial`
        // does). `state="complete"` arrives here too, so it follows the
        // same rule; an explicit `state="pruned"` or `"failed"` below is
        // the caller's own decision and is honoured verbatim.
        Term::Complete(_) if ctx.is_pruned() => study.tell_pruned_recoverable(ctx),
        Term::Complete(_) if ctx.is_paused() => study.tell_paused_recoverable(ctx),
        Term::Complete(outcome) => study.tell_recoverable(ctx, outcome),
        Term::Pruned => study.tell_pruned_recoverable(ctx),
        Term::Failed(message) => study.tell_failed_recoverable(ctx, &message),
    }
}

/// The best trials as a list: the Pareto front for a multi-objective study, or
/// the single best (or empty) for a single-objective one.
impl Study {
    fn clear_inactive_parked_trial(&self) -> PyResult<()> {
        let mut parked = self
            .parked
            .lock()
            .map_err(|_| ownership::poisoned_ownership_state())?;
        if let Some(owner) = parked.as_ref()
            && owner.is_active()?
        {
            return Err(AtuneError::new_err(
                "a previous trial is still outstanding: call tell() before ask() again",
            ));
        }
        // Dropping the Python Trial may have terminalized its owner while
        // this Study handle remained alive. Retire that inactive slot so
        // the next ask can recover finalization and continue.
        parked.take();
        Ok(())
    }

    fn prepare_tell(
        &self,
        trial: &Bound<'_, Trial>,
        values: Option<&Bound<'_, PyAny>>,
        state: Option<&str>,
    ) -> PyResult<(Term, Arc<ParkedTrial>, TrialId)> {
        // Decide (and parse) the terminal action first, so a bad argument leaves
        // the trial parked and recoverable rather than dropped mid-flight.
        let action = ownership::parse_term(values, state, self.inner.config().directions().len())?;
        let owner = self
            .parked
            .lock()
            .map_err(|_| ownership::poisoned_ownership_state())?
            .as_ref()
            .cloned()
            .ok_or_else(|| {
                AtuneError::new_err("tell() called with no outstanding trial; call ask() first")
            })?;
        if !trial.borrow().points_to(&owner)? {
            return Err(AtuneError::new_err(
                "tell() trial does not match this study's outstanding ask",
            ));
        }
        trial.borrow().flush_constraints()?;
        let trial_id = owner.with_ctx(|ctx| Ok(ctx.meta().id))?;
        Ok((action, owner, trial_id))
    }

    fn finish_tell(
        &self,
        owner: &Arc<ParkedTrial>,
        trial_id: TrialId,
        result_ok: bool,
    ) -> PyResult<()> {
        let committed = result_ok
            || self.inner.view().is_ok_and(|view| {
                view.all()
                    .find(|trial| trial.id == trial_id)
                    .is_some_and(|trial| trial.state != TrialState::Running)
            });
        if !committed {
            return Ok(());
        }
        owner.retire()?;
        let mut parked = self
            .parked
            .lock()
            .map_err(|_| ownership::poisoned_ownership_state())?;
        if parked
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, owner))
        {
            parked.take();
        }
        Ok(())
    }

    /// Runs one held-out final stage (`reevaluate` or an estimand) with a
    /// Python objective adapted into a core `Objective`.
    fn final_stage(
        &self,
        py: Python<'_>,
        objective: Py<PyAny>,
        stage: impl FnOnce(&atune_facade::Study, &dyn Objective) -> atune_facade::Result<FinalReport>
        + Send,
    ) -> PyResult<ReevalReport> {
        self.ensure_owner()?;
        self.ensure_no_parked_trial()?;
        let _run: ActiveRunGuard = self.active_run.acquire()?;
        let py_objective = PyObjective::new(objective, Arc::clone(&self.inner));
        let inner = &self.inner;
        // Release the GIL around the Rust re-evaluation loop; `PyObjective::evaluate`
        // re-attaches for each objective call, exactly as `optimize`'s detached
        // workers do.
        let result = py.detach(|| stage(inner, &py_objective));
        // A raised Python exception is re-raised verbatim, ahead of any core error
        // the stage surfaced from it.
        if let Some(error) = py_objective.read_err(py) {
            return Err(error);
        }
        let report = result.map_err(errors::err_to_py)?;
        ReevalReport::try_new(py, &report)
    }

    fn front_or_best(&self, py: Python<'_>) -> PyResult<Vec<FrozenTrial>> {
        self.ensure_owner()?;
        let trials = self.detached(py, |inner| {
            if inner.config().directions().len() > 1 {
                inner.pareto_front()
            } else {
                Ok(inner.best_trial()?.into_iter().collect())
            }
        })?;
        Ok(trials.into_iter().map(FrozenTrial::new).collect())
    }
}

#[cfg(test)]
mod dataframe_tests {
    use pyo3::prelude::{PyAnyMethods, Python};
    use pyo3::types::PyModule;
    use std::ffi::{CStr, CString};

    /// Returns an embedded Python module for a user-facing dataframe scenario.
    fn run<'py>(py: Python<'py>, name: &CStr, code: &CStr) -> pyo3::Bound<'py, PyModule> {
        PyModule::from_code(py, code, c"test.py", name)
            .unwrap_or_else(|error| panic!("python raised:\n{error}"))
    }

    /// Returns the column names of an empty study's dataframe for `direction`,
    /// a Python expression passed to `atune.create_study(direction=...)`.
    fn empty_dataframe_columns(direction: &str) -> Vec<String> {
        crate::init_python();
        let code = format!(
            "import atune\nstudy = atune.create_study(direction={direction})\ncolumns = list(study.trials_dataframe().keys())\n"
        );
        let code = CString::new(code).expect("scenario code has no NUL byte");
        Python::attach(|py| {
            run(py, c"empty_dataframe", &code)
                .getattr("columns")
                .and_then(|columns| columns.extract())
                .expect("dataframe columns are strings")
        })
    }

    #[test]
    fn an_empty_dataframe_names_one_value_column_per_objective() {
        // (direction, columns present, column absent)
        let cases = [
            ("'minimize'", &["value"][..], "values_0"),
            (
                "['minimize', 'maximize']",
                &["values_0", "values_1"][..],
                "value",
            ),
        ];
        for (direction, present, absent) in cases {
            let columns = empty_dataframe_columns(direction);
            for column in present {
                assert!(
                    columns.iter().any(|name| name == column),
                    "{direction}: {columns:?}"
                );
            }
            assert!(
                !columns.iter().any(|name| name == absent),
                "{direction}: {columns:?}"
            );
        }
    }

    #[test]
    fn complete_multi_objective_dataframe_keeps_each_value() {
        crate::init_python();
        Python::attach(|py| {
            let module = run(
                py,
                c"complete_multi_dataframe",
                c"import atune\nstudy = atune.create_study(direction=['minimize', 'maximize'])\nstudy.tell(study.ask(), [1.0, 2.0])\ndf = study.trials_dataframe()\nvalues_0 = df['values_0'].tolist()\nvalues_1 = df['values_1'].tolist()\n",
            );
            let values_0: Vec<f64> = module.getattr("values_0").unwrap().extract().unwrap();
            let values_1: Vec<f64> = module.getattr("values_1").unwrap().extract().unwrap();
            assert_eq!(values_0.len(), 1);
            assert_eq!(values_1.len(), 1);
            // These are the exact objective values passed to tell().
            assert_eq!(values_0[0].to_bits(), 1.0_f64.to_bits());
            assert_eq!(values_1[0].to_bits(), 2.0_f64.to_bits());
        });
    }
}
