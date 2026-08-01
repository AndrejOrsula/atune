//! The `Study` handle: `optimize`, the manual ask/tell path, and reads.
//!
//! `optimize(objective, n_trials, n_jobs)` **delegates to core's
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
//! storage (the state seam), so DEHB/CMA-ES/PBT resume correctly. The
//! bound is `base + n_trials` trials, where `base` is the study's current trial
//! count; a fanned trial is **one** trial (its `k` replicates are sub-results,
//! not separate trials), so exactly `n_trials` new trials run regardless of fan width.
//!
//! The GIL is released around the whole core run (`py.detach`), and
//! [`PyObjective::evaluate`] re-attaches for each objective call — so under
//! `n_jobs > 1` core's worker threads get real parallel ask/tell bookkeeping
//! while the Python objectives serialize on the GIL. A raised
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

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use atune_facade::objective::{Objective, Outcome, TrialCtx};
use atune_facade::space::{Distribution, ParamValue, ValueKind};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};

use crate::convert::{outcome_from_py, state_label};
use crate::errors::{AtuneError, Paused, Pruned, err_to_py};
use crate::frozen::FrozenTrial;
use crate::report::{LineageNode, ReevalReport};
use crate::trial::Trial;

/// Erases a `TrialCtx`'s borrow lifetime so it can be parked in the `'static`
/// [`Study`] pyclass between `ask` and `tell`.
#[allow(
    unsafe_code,
    clippy::useless_transmute,
    clippy::missing_transmute_annotations
)]
fn erase_ctx_lifetime(ctx: TrialCtx<'_>) -> TrialCtx<'static> {
    // SAFETY: the returned ctx is stored inside the same `Study` pyclass as the
    // `inner: atune_facade::Study` it borrows, in the `parked` field declared
    // *before* `inner`, so drop order drops the parked ctx first. PyO3 heap-pins
    // the pyclass and `inner` is never moved or replaced while the study lives,
    // so the erased borrow stays valid for exactly as long as the ctx is parked
    // — until `tell` takes it or `Study` is dropped, both of which happen before
    // `inner` goes away.
    unsafe { core::mem::transmute::<TrialCtx<'_>, TrialCtx<'static>>(ctx) }
}

/// A Python-callable study handle.
#[pyclass(unsendable, name = "Study", module = "atune")]
pub(crate) struct Study {
    // FIELD ORDER IS LOAD-BEARING: `parked` (a ctx that borrows `inner`) and the
    // liveness `token` are declared before `inner`, so on drop they are torn
    // down first and the parked ctx never outlives what it borrows.
    /// The live `TrialCtx` parked between `ask` and `tell`, boxed so its heap
    /// address (which a handed-out [`Trial`] points at) is stable across the
    /// move into this slot.
    parked: RefCell<Option<Box<TrialCtx<'static>>>>,
    /// The liveness token of the outstanding ask/tell [`Trial`]. Flipping it to
    /// `false` retires that handle before its ctx is moved or dropped.
    token: RefCell<Option<Rc<Cell<bool>>>>,
    /// The core study; ask/tell and every read coordinate through it.
    inner: atune_facade::Study,
    /// The backend, sampler and scheduler `inner` was built from, retained so
    /// `optimize` can [`load`](atune_facade::study::StudyBuilder::load) a
    /// bounded, parallel handle that resumes the *same* study with the *same*
    /// seams (and their restored state). Independent `Arc` clones of what
    /// `inner` already holds, so their drop order relative to `inner` and the
    /// parked ctx is irrelevant.
    storage: Arc<dyn atune_facade::storage::Storage>,
    sampler: Arc<dyn atune_facade::sampler::Sampler>,
    scheduler: Arc<dyn atune_facade::scheduler::Scheduler>,
}

impl Study {
    /// Wraps a freshly built core study, retaining the seams it was built from
    /// so `optimize` can rebuild a resuming handle.
    pub(crate) fn new(
        inner: atune_facade::Study,
        storage: Arc<dyn atune_facade::storage::Storage>,
        sampler: Arc<dyn atune_facade::sampler::Sampler>,
        scheduler: Arc<dyn atune_facade::scheduler::Scheduler>,
    ) -> Self {
        Self {
            parked: RefCell::new(None),
            token: RefCell::new(None),
            inner,
            storage,
            sampler,
            scheduler,
        }
    }

    /// Retires the outstanding ask/tell handle, if any.
    fn retire_outstanding(&self) {
        if let Some(token) = self.token.borrow_mut().take() {
            token.set(false);
        }
    }
}

impl Drop for Study {
    fn drop(&mut self) {
        // Invalidate any outstanding ask/tell handle before `inner` and the
        // parked ctx it borrows are dropped, so a Python-stashed `Trial` can
        // never dereference a dangling pointer. Runs on the owning thread (the
        // pyclass is `unsendable`), so touching the `Rc` token is sound.
        if let Some(token) = self.token.get_mut().take() {
            token.set(false);
        }
    }
}

#[pymethods]
impl Study {
    /// Optimizes `objective` for `n_trials` trials across `n_jobs` workers.
    ///
    /// Delegates to core's
    /// [`optimize_with`](atune_facade::Study::optimize_with): it builds a
    /// bounded (`base + n_trials`), `parallelism(n_jobs)` handle that **resumes**
    /// this study — restoring sampler/scheduler state from storage — and runs the
    /// Python callable through a [`PyObjective`] adapter. Everything core's loop
    /// does then happens for free: the multi-seed **tune fan** (`n_seeds > 1`),
    /// PBT [`Fork`](atune_facade::Decision::Fork) children and their lineage,
    /// pruning, the is-pruned/is-paused consult, worker threading, and
    /// stop-on-hard-error.
    ///
    /// A fanned trial counts as **one** trial, so `base + n_trials` yields
    /// exactly `n_trials` new trials whatever the fan width; the fan runs the
    /// objective `k` times *within* that one trial.
    ///
    /// The GIL is released around the whole run (`py.detach`) so core's worker
    /// threads can attach; each objective call re-takes it (single-evaluation
    /// bookkeeping is parallel, the objectives serialize on the GIL). With
    /// `n_jobs == 1` core spawns no thread and the objective runs on this thread,
    /// so a `Trial` the objective stashed is later touched on the same thread and
    /// raises `AtuneError` through its liveness guard rather than a cross-thread
    /// error.
    ///
    /// An exception the objective raises (other than `atune.Pruned`/`Paused`,
    /// which record the trial pruned/paused) does **not** fail-fast: core's
    /// contract is that one bad configuration cannot poison a study, so the run
    /// completes all `n_trials` (each raising trial recorded `failed`) and the
    /// **first** captured exception is re-raised verbatim after the run unwinds —
    /// ahead of any core error it produced. This is Optuna-familiar but not
    /// identical to Optuna's default fail-fast (familiar, not a drop-in).
    #[pyo3(signature = (objective, n_trials, n_jobs=1))]
    fn optimize(
        &self,
        py: Python<'_>,
        objective: Py<PyAny>,
        n_trials: usize,
        n_jobs: usize,
    ) -> PyResult<()> {
        let base = self.inner.trial_count().map_err(err_to_py)?;
        let budget = u64::try_from(base.saturating_add(n_trials)).unwrap_or(u64::MAX);
        // Resume the same study with a bounded, parallel handle. `load` restores
        // the persisted sampler/scheduler state, so a stateful seam (DEHB/CMA-ES/
        // PBT) continues rather than restarts; the seams are the *same* `Arc`s
        // `create_study` built.
        let handle = atune_facade::Study::builder()
            .storage(Arc::clone(&self.storage))
            .sampler(Arc::clone(&self.sampler))
            .scheduler(Arc::clone(&self.scheduler))
            .budget(atune_facade::Budget::trials(budget))
            .parallelism(n_jobs.max(1))
            .load(self.inner.id())
            .map_err(err_to_py)?;
        let pyobj = PyObjective::new(objective);
        // Release the outer GIL so core's worker threads can attach;
        // `PyObjective::evaluate` re-takes it per objective call.
        let result = py.detach(|| handle.optimize_with(&pyobj));
        // A raised Python exception is re-raised verbatim, ahead of any core
        // error the run surfaced from it (the faithful-propagation contract).
        if let Some(error) = pyobj.take_err() {
            return Err(error);
        }
        result.map_err(err_to_py)?;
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
        if self.parked.borrow().is_some() {
            return Err(AtuneError::new_err(
                "a previous trial is still outstanding: call tell() before ask() again",
            ));
        }
        let Some(ctx) = self.inner.ask().map_err(err_to_py)? else {
            return Err(AtuneError::new_err(
                "no trial is available (the study budget is exhausted)",
            ));
        };
        let mut boxed = Box::new(erase_ctx_lifetime(ctx));
        // Form the handle's pointer from the boxed ctx's stable heap address
        // *before* moving the box into `parked`.
        let (handle, token) = Trial::new(boxed.as_mut());
        *self.parked.borrow_mut() = Some(boxed);
        *self.token.borrow_mut() = Some(token);
        Ok(Bound::new(py, handle)?.unbind())
    }

    /// Tells the outstanding trial its terminal state.
    ///
    /// The default (`state=None`) **completes** the trial with `values` (a float
    /// or a sequence of floats). `state="pruned"` records it
    /// [pruned](atune_facade::trial::TrialState::Pruned) — no values are written,
    /// its last intermediate becomes its objective. `state="failed"` records it
    /// [failed](atune_facade::trial::TrialState::Failed), with `values` (if given)
    /// used as the failure message string. This lets an ask/tell caller record a
    /// prune or a failure, which the `optimize` path did implicitly through raised
    /// sentinels.
    ///
    /// A default (`state=None`) completion is **not** unconditionally recorded
    /// `Complete`: the trial's context is consulted first, and a scheduler
    /// decision is authoritative even on the manual path (the same rule core's
    /// `run_trial` follows). If a scheduler
    /// pruned or paused the trial through [`Trial.report`](crate::trial::Trial),
    /// the trial is recorded pruned/paused however the objective's `values` were
    /// computed. This path is single-evaluation — it never materializes a fan.
    ///
    /// `trial` is accepted for API symmetry; the outstanding trial is tracked
    /// internally, so retirement does not depend on which object is passed.
    #[pyo3(signature = (trial, values=None, *, state=None))]
    fn tell(
        &self,
        trial: &Bound<'_, Trial>,
        values: Option<&Bound<'_, PyAny>>,
        state: Option<&str>,
    ) -> PyResult<()> {
        let _ = trial;
        // Decide (and parse) the terminal action first, so a bad argument leaves
        // the trial parked and recoverable rather than dropped mid-flight.
        let action = match state {
            None => {
                let values = values.ok_or_else(|| {
                    AtuneError::new_err("tell() needs a value unless a terminal state= is given")
                })?;
                Term::Complete(outcome_from_py(values).map_err(AtuneError::new_err)?)
            }
            Some("pruned") => Term::Pruned,
            Some("failed") => {
                let message = match values {
                    Some(value) => value.str()?.extract::<String>()?,
                    None => "trial failed".to_owned(),
                };
                Term::Failed(message)
            }
            Some(other) => {
                return Err(AtuneError::new_err(format!(
                    "unknown tell state {other:?}: expected \"pruned\" or \"failed\""
                )));
            }
        };
        let Some(boxed) = self.parked.borrow_mut().take() else {
            return Err(AtuneError::new_err(
                "tell() called with no outstanding trial; call ask() first",
            ));
        };
        // Retire the handle before the ctx leaves its box.
        self.retire_outstanding();
        let ctx = *boxed;
        match action {
            // A completion consults the context: a scheduler that pruned or
            // paused the trial via `report` is authoritative, so a caught-and-
            // returned prune is still recorded pruned (as core's `run_trial`
            // does). An explicit `state=` below is the caller's own decision and
            // is honoured verbatim.
            Term::Complete(outcome) => {
                if ctx.is_pruned() {
                    self.inner.tell_pruned(ctx).map_err(err_to_py)
                } else if ctx.is_paused() {
                    self.inner.tell_paused(ctx).map_err(err_to_py)
                } else {
                    self.inner.tell(ctx, outcome).map_err(err_to_py)
                }
            }
            Term::Pruned => self.inner.tell_pruned(ctx).map_err(err_to_py),
            Term::Failed(message) => self.inner.tell_failed(ctx, &message).map_err(err_to_py),
        }
    }

    /// The best trial so far, or `None` if the study has none.
    ///
    /// `None` for a multi-objective study (there is no single best across a
    /// Pareto front — read [`best_trials`](Study::best_trials) instead).
    #[getter]
    fn best_trial(&self) -> PyResult<Option<FrozenTrial>> {
        Ok(self
            .inner
            .best_trial()
            .map_err(err_to_py)?
            .map(FrozenTrial::new))
    }

    /// The best trials as a `list[FrozenTrial]`.
    ///
    /// For a multi-objective study this is the Pareto front; for a
    /// single-objective study it is `[best_trial]`, or `[]` when the study has no
    /// trial with a value yet (mirroring Optuna's `best_trials`).
    #[getter]
    fn best_trials(&self) -> PyResult<Vec<FrozenTrial>> {
        self.front_or_best()
    }

    /// The Pareto front as a `list[FrozenTrial]`.
    ///
    /// For a multi-objective study, the feasible non-dominated trials; for a
    /// single-objective study, `[best_trial]` (or `[]`), so the accessor reads
    /// the same whatever the objective count.
    fn pareto_front(&self) -> PyResult<Vec<FrozenTrial>> {
        self.front_or_best()
    }

    /// Every trial the study knows about, ordered by number.
    fn trials(&self) -> PyResult<Vec<FrozenTrial>> {
        let view = self.inner.view().map_err(err_to_py)?;
        Ok(view.all().cloned().map(FrozenTrial::new).collect())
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
    /// raw PED-ANOVA values in the same order.
    #[pyo3(signature = (objective=0, *, normalize=true))]
    fn param_importance<'py>(
        &self,
        py: Python<'py>,
        objective: usize,
        normalize: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let view = self.inner.view().map_err(err_to_py)?;
        let raw =
            atune_facade::importance::param_importances(&view, objective).map_err(err_to_py)?;
        let importances = if normalize {
            atune_facade::normalized(&raw)
        } else {
            raw
        };
        // A Python dict preserves insertion order, so inserting in the returned
        // descending-importance order matches Optuna's most-important-first dict.
        let dict = PyDict::new(py);
        for (name, value) in importances {
            dict.set_item(name, value)?;
        }
        Ok(dict)
    }

    /// The fork genealogy as a `list[LineageNode]`, in trial-number order.
    ///
    /// Each node exposes its `number`, its `parent` (the parent trial's **number**,
    /// or `None` for a root), whether it `is_fork`, and its single objective
    /// `value`. Reconstructed from parent links + recorded parameters, so a PBT
    /// study's population tree is fully recoverable from storage.
    fn lineage(&self) -> PyResult<Vec<LineageNode>> {
        let entries = self.inner.lineage().map_err(err_to_py)?;
        // Resolve each parent id to a per-study number by scanning the view.
        let all: Vec<atune_facade::trial::FrozenTrial> = self
            .inner
            .view()
            .map_err(err_to_py)?
            .all()
            .cloned()
            .collect();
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
        let py_objective = PyObjective::new(objective);
        let inner = &self.inner;
        // Release the GIL around the Rust re-evaluation loop; `PyObjective::evaluate`
        // re-attaches for each objective call, exactly as `optimize`'s detached
        // workers do.
        let result = py.detach(|| inner.reevaluate_with(&py_objective, top_k));
        // A raised Python exception is re-raised verbatim, ahead of any core error
        // the stage surfaced from it.
        if let Some(error) = py_objective.take_err() {
            return Err(error);
        }
        let report = result.map_err(err_to_py)?;
        ReevalReport::new(py, &report)
    }

    /// The study's trials as a `dict[str, numpy.ndarray]`, one entry per column.
    ///
    /// Columns, all of equal length (the number of trials, in
    /// [`trials`](Study::trials) order): `"number"` (int64), `"state"` (the
    /// lowercase state strings), `"value"` (float64, `NaN` where a trial has none)
    /// for a single-objective study or `"values_0".."values_{m-1}"` for a
    /// multi-objective one, and one `"param_<name>"` per distinct parameter —
    /// float64 (`NaN` for a trial missing it) for numeric parameters, `0.0`/`1.0`
    /// for booleans, and an object column of **labels** for categoricals.
    #[allow(
        clippy::cast_precision_loss,
        reason = "an integer hyperparameter is tiny, far inside f64's exact-integer range; the dataframe is a display/analysis export, not a lossless round-trip"
    )]
    fn trials_dataframe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        // numpy's `from_vec` `.expect()`s the C-API capsule, so a missing numpy
        // would panic *across the FFI* (a `BaseException` that escapes
        // `except atune.AtuneError`). Probe first and surface a clean
        // `AtuneError` instead — safety rule (no panics on library paths.
        // numpy is a declared wheel dependency (`pyproject.toml`), so this only
        // bites in a hand-assembled environment without it.
        py.import("numpy").map_err(|_| {
            AtuneError::new_err(
                "trials_dataframe() requires numpy; install it with `pip install numpy`",
            )
        })?;
        let view = self.inner.view().map_err(err_to_py)?;
        let trials: Vec<atune_facade::trial::FrozenTrial> = view.all().cloned().collect();
        let directions = self.inner.config().directions().len();
        let dict = PyDict::new(py);

        // number
        let numbers: Vec<i64> = trials
            .iter()
            .map(|trial| i64::try_from(trial.number.get()).unwrap_or(i64::MAX))
            .collect();
        dict.set_item("number", PyArray1::<i64>::from_vec(py, numbers))?;

        // state (a pandas-friendly object column of strings)
        let states = PyList::empty(py);
        for trial in &trials {
            states.append(state_label(trial.state))?;
        }
        dict.set_item("state", states)?;

        // objective value(s)
        if directions <= 1 {
            let values: Vec<f64> = trials
                .iter()
                .map(|trial| trial.single_objective_value().unwrap_or(f64::NAN))
                .collect();
            dict.set_item("value", PyArray1::<f64>::from_vec(py, values))?;
        } else {
            for obj in 0..directions {
                let column: Vec<f64> = trials
                    .iter()
                    .map(|trial| {
                        trial
                            .objective_value()
                            .and_then(|values| values.get(obj).copied())
                            .unwrap_or(f64::NAN)
                    })
                    .collect();
                dict.set_item(
                    format!("values_{obj}"),
                    PyArray1::<f64>::from_vec(py, column),
                )?;
            }
        }

        // one column per distinct parameter name, across all trials
        let mut names: BTreeSet<&str> = BTreeSet::new();
        for trial in &trials {
            for (name, _) in &trial.params {
                names.insert(name.as_str());
            }
        }
        for name in names {
            let key = format!("param_{name}");
            // The column kind is the kind of the first trial that carries the name;
            // storage's compatibility gate keeps it consistent across trials.
            let kind = trials
                .iter()
                .find_map(|trial| trial.params.get(name).map(ParamValue::kind));
            match kind {
                Some(ValueKind::Cat) => {
                    let column = PyList::empty(py);
                    for trial in &trials {
                        match trial.params.get(name) {
                            Some(ParamValue::Cat(index)) => {
                                let label =
                                    trial.distributions.get(name).and_then(|dist| match dist {
                                        Distribution::Cat { choices } => choices.label(*index),
                                        _ => None,
                                    });
                                match label {
                                    Some(label) => column.append(label)?,
                                    // No recorded choice set: the raw index as an
                                    // int, matching `FrozenTrial.params`'
                                    // fallback (rather than dropping the value).
                                    None => column.append(*index)?,
                                }
                            }
                            // A trial missing the categorical param: an explicit
                            // Python `None`.
                            _ => column.append(py.None())?,
                        }
                    }
                    dict.set_item(key, column)?;
                }
                Some(ValueKind::Bool) => {
                    let column: Vec<f64> = trials
                        .iter()
                        .map(|trial| match trial.params.get(name) {
                            Some(ParamValue::Bool(value)) => f64::from(u8::from(*value)),
                            _ => f64::NAN,
                        })
                        .collect();
                    dict.set_item(key, PyArray1::<f64>::from_vec(py, column))?;
                }
                // F64 / I64 (or an empty study): a numeric float column.
                _ => {
                    let column: Vec<f64> = trials
                        .iter()
                        .map(|trial| match trial.params.get(name) {
                            Some(ParamValue::F64(value)) => *value,
                            Some(ParamValue::I64(value)) => *value as f64,
                            _ => f64::NAN,
                        })
                        .collect();
                    dict.set_item(key, PyArray1::<f64>::from_vec(py, column))?;
                }
            }
        }

        Ok(dict)
    }
}

/// The best trials as a list: the Pareto front for a multi-objective study, or
/// the single best (or empty) for a single-objective one.
impl Study {
    fn front_or_best(&self) -> PyResult<Vec<FrozenTrial>> {
        if self.inner.config().directions().len() > 1 {
            Ok(self
                .inner
                .pareto_front()
                .map_err(err_to_py)?
                .into_iter()
                .map(FrozenTrial::new)
                .collect())
        } else {
            Ok(self
                .inner
                .best_trial()
                .map_err(err_to_py)?
                .into_iter()
                .map(FrozenTrial::new)
                .collect())
        }
    }
}

/// The terminal state a `tell` call resolves to, parsed before the outstanding
/// trial is taken.
enum Term {
    /// Complete the trial with an outcome.
    Complete(Outcome),
    /// Record the trial pruned.
    Pruned,
    /// Record the trial failed, with a message.
    Failed(String),
}

/// Adapts a Python objective into a core [`Objective`], shared by
/// [`Study::optimize`](Study::optimize) and
/// [`Study::reevaluate`](Study::reevaluate).
///
/// [`evaluate`](Objective::evaluate) runs the Python callable under
/// [`Python::attach`] with a live [`Trial`] handle, then classifies the result:
///
/// - a returned value → an [`Outcome`] (or, for a bad return shape, a hard
/// failure of *this* trial, mirroring the shape check — no `PyErr` is
///   captured because the mistake is the return shape, not an exception);
/// - a raised `atune.Pruned`/`Paused` → the core prune/pause **sentinel**
///   ([`Error::TrialPruned`](atune_facade::Error::TrialPruned) /
///   [`Error::TrialPaused`](atune_facade::Error::TrialPaused)), so core's
///   `run_trial` records the trial pruned/paused rather than failed;
/// - any other exception → captured into `err` (first one wins) — so the caller
///   can re-raise the real `PyErr` after the core run unwinds — and reported to
///   core as the closest constructible variant,
///   [`Error::objective`](atune_facade::Error::objective) ("the user's objective
///   function failed"; see `crates/atune_core/src/error.rs` — no dedicated FFI
///   variant exists, and inventing one is out of scope), which records the
///   trial *failed*. Per core's contract a failing objective does **not** stop
///   the study — the loop continues to `n_trials`, recording each failure — so
///   the captured `PyErr` is re-raised once, after the whole run unwinds.
struct PyObjective {
    /// The Python callable under evaluation.
    obj: Py<PyAny>,
    /// The first non-sentinel exception it raised, held for re-raising after the
    /// run.
    err: Mutex<Option<PyErr>>,
}

impl PyObjective {
    /// Wraps a Python objective callable.
    const fn new(obj: Py<PyAny>) -> Self {
        Self {
            obj,
            err: Mutex::new(None),
        }
    }

    /// Records the first raised exception; later ones are dropped.
    fn record_err(&self, error: PyErr) {
        let mut guard = match self.err.lock() {
            Ok(guard) => guard,
            Err(poison) => poison.into_inner(),
        };
        if guard.is_none() {
            *guard = Some(error);
        }
    }

    /// Takes the captured exception, if any.
    fn take_err(&self) -> Option<PyErr> {
        match self.err.lock() {
            Ok(mut guard) => guard.take(),
            Err(poison) => poison.into_inner().take(),
        }
    }
}

impl Objective for PyObjective {
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> atune_facade::Result<Outcome> {
        Python::attach(|py| {
            let (handle, token) = Trial::new(ctx);
            let bound = match Bound::new(py, handle) {
                Ok(bound) => bound,
                Err(error) => {
                    self.record_err(error);
                    return Err(objective_error("could not construct the Trial handle"));
                }
            };
            let call = self.obj.call1(py, (bound,));
            // Retire the handle before its ctx can be touched again.
            token.set(false);
            match call {
                Ok(value) => match outcome_from_py(value.bind(py)) {
                    Ok(outcome) => Ok(outcome),
                    // A bad return shape is the objective's mistake: a hard
                    // failure of this trial, with no Python exception to
                    // re-raise (the shape-check semantics. Core itself
                    // then consults `ctx.is_pruned()`/`is_paused()` before
                    // recording the trial, so a caught-and-returned prune is
                    // still recorded pruned — the swallowed-prune fix.
                    Err(message) => Err(objective_error(&message)),
                },
                // A raised sentinel is a scheduler *decision*, not a failure:
                // map it to the core prune/pause error so `run_trial` records
                // the trial pruned/paused (and does not stop the study).
                Err(error) if error.is_instance_of::<Pruned>(py) => {
                    Err(atune_facade::Error::TrialPruned)
                }
                Err(error) if error.is_instance_of::<Paused>(py) => {
                    Err(atune_facade::Error::TrialPaused)
                }
                // Any other exception records the trial *failed*; core continues
                // to `n_trials` (it does not stop on a failing objective). The
                // real `PyErr` is captured for faithful re-raising afterwards.
                Err(error) => {
                    let summary = pyerr_summary(py, &error);
                    self.record_err(error);
                    Err(objective_error(&summary))
                }
            }
        })
    }
}

/// The core error a re-evaluation objective failure maps to.
///
/// [`Error::objective`](atune_facade::Error::objective) is the one variant that
/// carries an objective-side cause; a `std::io::Error` is the simplest owned,
/// `'static` error to hang the message on.
fn objective_error(message: &str) -> atune_facade::Error {
    atune_facade::Error::objective(std::io::Error::other(message.to_owned()))
}

/// A short one-line summary of a Python exception, for the failed-trial record.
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
