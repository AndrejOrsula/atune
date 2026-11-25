//! The live Python `Trial` facade.
//!
//! Parked ask/tell contexts are owned by [`crate::ownership::ParkedTrial`].
//! Objective-stack contexts use the same operation surface through a guarded
//! pointer, but their core study loop remains the owner and performs the
//! terminal transition. This module only exposes Python methods and delegates
//! context lifetime/thread decisions to the private ownership module.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

use atune_facade::objective::TrialCtx;
use atune_facade::scheduler::RestartMode;
use atune_facade::seed::Stream;
use atune_facade::space::{CatChoices, Distribution, Open, Scale, Spread};
use atune_facade::study::Evaluation;
use pyo3::prelude;
use pyo3::prelude::{Bound, Py, PyAnyMethods, PyDictMethods, PyErr, PyResult, Python, pymethods};
use pyo3::types::{PyAny, PyDict};

use crate::errors::{self, AtuneError};
use crate::ownership::{BorrowedCtx, ParkedTrial};
use crate::{constraints, convert, dto, ownership};
use atune_facade::Study;

/// The handle a Python objective receives for the trial under evaluation.
///
/// Every method borrows the underlying `TrialCtx` through the guarded owner,
/// which raises `AtuneError` after the trial has ended or from another thread.
#[prelude::pyclass(name = "Trial", module = "atune")]
#[derive(Debug)]
pub(crate) struct Trial {
    source: TrialSource,
    study: Arc<Study>,
    constraints: Mutex<BTreeMap<String, f64>>,
}

#[derive(Debug)]
enum TrialSource {
    /// The study-owned ask/tell context.
    Parked(Arc<ParkedTrial>),
    /// The core loop-owned context used during `optimize` and re-evaluation.
    Borrowed { ctx: BorrowedCtx, study: Arc<Study> },
}

impl Trial {
    /// Builds a handle over a core loop-owned context.
    pub(crate) fn new(ctx: &mut TrialCtx<'_>, study: Arc<Study>) -> (Self, Arc<AtomicBool>) {
        let (ctx, active) = BorrowedCtx::new(ctx);
        (
            Self {
                source: TrialSource::Borrowed {
                    ctx,
                    study: Arc::clone(&study),
                },
                study,
                constraints: Mutex::new(BTreeMap::new()),
            },
            active,
        )
    }

    /// Builds a handle over a study-owned parked context.
    pub(crate) fn new_with_parked(owner: Arc<ParkedTrial>, study: Arc<Study>) -> Self {
        Self {
            source: TrialSource::Parked(owner),
            study,
            constraints: Mutex::new(BTreeMap::new()),
        }
    }

    /// Whether this is the exact active parked operation.
    pub(crate) fn points_to(&self, owner: &Arc<ParkedTrial>) -> PyResult<bool> {
        match &self.source {
            TrialSource::Parked(candidate) if Arc::ptr_eq(candidate, owner) => {
                candidate.is_active()
            }
            _ => Ok(false),
        }
    }

    /// Runs a live-context operation through the appropriate owner.
    fn with_ctx<R>(&self, f: impl FnOnce(&mut TrialCtx<'static>) -> PyResult<R>) -> PyResult<R> {
        match &self.source {
            TrialSource::Parked(owner) => owner.with_ctx(f),
            TrialSource::Borrowed { ctx, .. } => ctx.with_ctx(f),
        }
    }

    /// Runs a Rust-only live-context operation with the GIL detached.
    ///
    /// `Python::detach` keeps this on the calling OS thread, preserving
    /// `BorrowedCtx`'s owner-thread check while storage waits release the GIL.
    fn with_ctx_detached<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut TrialCtx<'static>) -> PyResult<R> + Send,
    ) -> PyResult<R> {
        py.detach(|| self.with_ctx(f))
    }

    /// Commits one complete declaration before core finalizes or yields the
    /// evaluation. Never publish a partial vector: its arity is study-wide.
    pub(crate) fn flush_constraints(&self) -> PyResult<()> {
        self.with_ctx(|ctx| flush_constraints_ctx(self, ctx))
    }
}

fn flush_constraints_ctx(trial: &Trial, ctx: &mut TrialCtx<'static>) -> PyResult<()> {
    let values = lock_constraints(&trial.constraints)?.clone();
    let (keys, values) = constraints::ordered(&values);
    constraints::validate_keys(&trial.study, &keys)?;
    remember_trial_constraint_keys(&trial.study, ctx, &keys)?;
    if !keys.is_empty() {
        ctx.set_user_attr(constraints::KEYS_ATTR, serde_json::json!(keys))
            .map_err(errors::err_to_py)?;
    }
    ctx.record_constraints(&values).map_err(errors::err_to_py)
}

fn remember_trial_constraint_keys(
    study: &Study,
    ctx: &TrialCtx<'static>,
    keys: &[String],
) -> PyResult<()> {
    if keys.is_empty()
        || study
            .user_attrs()
            .map_err(errors::err_to_py)?
            .contains_key(constraints::KEYS_ATTR)
    {
        return Ok(());
    }
    // A held-out replay can declare test constraints, but must not
    // establish metadata on its finished source study.
    let snapshot = study.snapshot().map_err(errors::err_to_py)?;
    let replay = snapshot
        .view()
        .all()
        .any(|trial| trial.id == ctx.meta().id && trial.state.is_finished());
    if !replay {
        constraints::remember_keys(study, keys)?;
    }
    Ok(())
}

fn lock_constraints(
    constraints: &Mutex<BTreeMap<String, f64>>,
) -> PyResult<MutexGuard<'_, BTreeMap<String, f64>>> {
    constraints
        .lock()
        .map_err(|_| AtuneError::new_err("trial constraint state is poisoned"))
}

#[cfg(test)]
mod tests {
    use crate::errors::AtuneError;
    use crate::ownership::ParkedTrial;
    use atune_facade::id::{StudyId, TrialId};
    use atune_facade::storage::{
        Cursor, MemStorage, ParamWrite, Scope, SnapshotRequest, StateBlob, Storage,
        StorageSnapshot, StudyCatalog, SyncPage, TrialLifecycleStorage,
    };
    use atune_facade::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};
    use atune_facade::{Error, Result, Study, StudyConfig, UserAttrs};
    use pyo3::Python;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[derive(Debug, Default)]
    struct SnapshotFailingStorage {
        inner: MemStorage,
        fail_snapshot: Arc<AtomicBool>,
    }

    impl Storage for SnapshotFailingStorage {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
            self.inner.study_user_attrs(study)
        }

        fn set_study_user_attr(
            &self,
            study: StudyId,
            key: &str,
            value: serde_json::Value,
        ) -> Result<()> {
            self.inner.set_study_user_attr(study, key, value)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn set_trial_user_attr(
            &self,
            trial: TrialId,
            key: &str,
            value: serde_json::Value,
        ) -> Result<()> {
            self.inner.set_trial_user_attr(trial, key, value)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
            if self.fail_snapshot.load(Ordering::SeqCst) {
                return Err(Error::Storage("injected snapshot failure".to_owned()));
            }
            self.inner.read_snapshot(request)
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            self.inner.trial_lifecycle()
        }

        fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
            self.inner.study_catalog()
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    #[test]
    fn empty_trial_constraints_do_not_read_a_study_snapshot() {
        let fail_snapshot = Arc::new(AtomicBool::new(false));
        let storage: Arc<dyn Storage> = Arc::new(SnapshotFailingStorage {
            fail_snapshot: Arc::clone(&fail_snapshot),
            ..SnapshotFailingStorage::default()
        });
        let study = Arc::new(
            Study::builder()
                .storage(Arc::clone(&storage))
                .create(StudyConfig::new("empty-trial-constraints"))
                .expect("study creation succeeds before the snapshot fault"),
        );
        let ctx = study
            .ask()
            .expect("ask succeeds before the snapshot fault")
            .expect("the study yields a trial");
        let owner =
            ParkedTrial::try_new(ctx, Arc::clone(&study)).expect("the context hands off its token");
        fail_snapshot.store(true, Ordering::SeqCst);

        let result = owner.with_ctx(|ctx| super::remember_trial_constraint_keys(&study, ctx, &[]));

        assert!(
            result.is_ok(),
            "empty constraints must bypass snapshot reads, got {result:?}"
        );
    }

    #[test]
    fn poisoned_constraint_state_returns_typed_error() {
        let constraints = Mutex::new(BTreeMap::<String, f64>::new());
        let joined = thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _guard = constraints.lock().unwrap();
                    panic!("poison the test constraint map");
                })
                .join()
        });
        assert!(joined.is_err(), "the scoped worker must observe its panic");

        Python::attach(|py| {
            let error = super::lock_constraints(&constraints).unwrap_err();
            assert!(error.is_instance_of::<AtuneError>(py));
        });
    }
}

impl Drop for Trial {
    fn drop(&mut self) {
        match &self.source {
            TrialSource::Parked(owner) => {
                let _ = owner.close();
            }
            TrialSource::Borrowed { ctx, .. } => ctx.retire(),
        }
    }
}

#[pymethods]
impl Trial {
    /// The per-study trial number — the determinism key, and the identity Optuna
    /// objectives use constantly (checkpoint directories, run names, log lines).
    ///
    /// Stable: it is assigned when the trial is created, is what every derived
    /// seed comes from, and matches the `number` the finished
    /// [`FrozenTrial`](crate::frozen::FrozenTrial) carries. Numbering is
    /// per-study and continues across a resume, so the first trial of a reopened
    /// study is not `0`.
    #[getter]
    fn number(&self) -> PyResult<u64> {
        self.with_ctx(|ctx| Ok(ctx.meta().number.get()))
    }

    /// The parameters this trial has suggested **so far**, as a dict.
    ///
    /// A mid-objective read, so it grows as the objective calls `suggest_*`: a
    /// parameter not yet suggested is simply absent. Once the trial finishes, the
    /// same dict is what [`FrozenTrial.params`](crate::frozen::FrozenTrial)
    /// returns — and a categorical resolves through the very same helper, so
    /// `trial.params["opt"]` and `best_trial.params["opt"]` can never disagree
    /// about a choice's recorded scalar type.
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.with_ctx(|ctx| dto::params_dict(py, ctx))
    }

    /// User-owned JSON metadata attached to this live trial.
    #[getter]
    fn user_attrs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = match &self.source {
            TrialSource::Parked(owner) => owner.user_attrs()?,
            TrialSource::Borrowed { ctx, study } => {
                let id = ctx.with_ctx(|ctx| Ok(ctx.meta().id))?;
                ownership::trial_user_attrs(study, id).map_err(errors::err_to_py)?
            }
        };
        dto::user_attrs_dict(py, &attrs)
    }

    /// Inserts or replaces one JSON-compatible user attribute on this trial.
    ///
    /// The live `TrialCtx` performs the write, so core's ownership fence and
    /// reserved `atune:` namespace remain authoritative for both ask/tell and
    /// objective-created trials.
    fn set_user_attr(&self, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if key == constraints::KEYS_ATTR {
            return Err(AtuneError::new_err(
                "atune_py.constraint_keys is binding-owned metadata",
            ));
        }
        let py = value.py();
        let value = dto::json_from_py(value)?;
        let key = key.to_owned();
        self.with_ctx_detached(py, move |ctx| {
            ctx.set_user_attr(key, value).map_err(errors::err_to_py)
        })
    }

    /// Sets one named constraint (`<= 0` feasible). Values are float-castable
    /// and must be finite. A repeated key warns and retains its first value.
    /// Declared key sets must agree across the study. The vector is committed
    /// when evaluation finishes or `tell` runs, in numeric-then-lexical key
    /// order matching Optuna import. Infinities are refused unlike Optuna.
    fn set_constraint(&self, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let duplicate = self.with_ctx(|_| {
            let value = constraints::finite_float(value)?;
            let mut values = lock_constraints(&self.constraints)?;
            if values.contains_key(key) {
                return Ok(true);
            }
            values.insert(key.to_owned(), value);
            Ok(false)
        })?;
        if duplicate {
            value.py().import("warnings")?.call_method1(
                "warn",
                (format!(
                    "constraint value ignored: key {key:?} is already set"
                ),),
            )?;
        }
        Ok(())
    }

    /// A dict copy of this evaluation's named constraints so far. Changing the
    /// copy does not change the trial; use `set_constraint` to declare a value.
    #[getter]
    fn constraints(&self) -> PyResult<BTreeMap<String, f64>> {
        self.with_ctx(|_| Ok(lock_constraints(&self.constraints)?.clone()))
    }

    /// Suggests a float in `[low, high]`.
    ///
    /// `log=True` samples uniformly in the logarithm; `step` discretizes onto a
    /// grid anchored at `low`. A log-and-step combination is rejected by the
    /// core, faithfully surfaced as `AtuneError`.
    #[pyo3(signature = (name, low, high, *, log=false, step=None))]
    fn suggest_float(
        &self,
        py: Python<'_>,
        name: &str,
        low: f64,
        high: f64,
        log: bool,
        step: Option<f64>,
    ) -> PyResult<f64> {
        let scale = if log { Scale::Log } else { Scale::Linear };
        let dist = Distribution::try_new_with_float_options(low, high, scale, step)
            .map_err(errors::err_to_py)?;
        self.with_ctx_detached(py, |ctx| {
            let value = ctx.suggest(name, &dist).map_err(errors::err_to_py)?;
            value
                .as_f64()
                .ok_or_else(|| AtuneError::new_err(format!("parameter `{name}` is not a float")))
        })
    }

    /// Suggests an integer in `[low, high]`.
    ///
    /// `log=True` samples uniformly in the logarithm (and forces `step=1`);
    /// `step` discretizes onto a grid anchored at `low`.
    #[pyo3(signature = (name, low, high, *, log=false, step=1))]
    fn suggest_int(
        &self,
        py: Python<'_>,
        name: &str,
        low: i64,
        high: i64,
        log: bool,
        step: i64,
    ) -> PyResult<i64> {
        let scale = if log { Scale::Log } else { Scale::Linear };
        let dist = Distribution::try_new_with_int_options(low, high, scale, step)
            .map_err(errors::err_to_py)?;
        self.with_ctx_detached(py, |ctx| {
            let value = ctx.suggest(name, &dist).map_err(errors::err_to_py)?;
            value
                .as_i64()
                .ok_or_else(|| AtuneError::new_err(format!("parameter `{name}` is not an integer")))
        })
    }

    /// Suggests a float whose range **may exceed the seed you pass** — the
    /// define-by-run declaration of an open parameter. Exactly one seed form
    /// must be given:
    ///
    /// - `(low, high)`, with `log=True` for a logarithmic seed; or
    /// - `around=` with exactly one of `times=` (multiplicative, log-scaled)
    ///   or `plus=` (additive, linear).
    ///
    /// `sides` restricts growth to `"up"` or `"down"` (both by default), and
    /// `limit=(low, high)` caps growth per side — pass `None` for an
    /// unbounded side, e.g. `limit=(None, 1.0)`.
    ///
    /// The first call for `name` registers the policy write-once; a later
    /// call must pass an equal one. On a replay the recorded value is
    /// returned unchanged. The value is drawn from the live range: the seed
    /// on first use, then the widened range once growth has moved it.
    #[pyo3(signature = (name, low=None, high=None, *, log=false, around=None, times=None, plus=None, sides=None, limit=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "one keyword-argument union mirroring the Python signature"
    )]
    fn suggest_open_float(
        &self,
        py: Python<'_>,
        name: &str,
        low: Option<f64>,
        high: Option<f64>,
        log: bool,
        around: Option<f64>,
        times: Option<f64>,
        plus: Option<f64>,
        sides: Option<&str>,
        limit: Option<(Option<f64>, Option<f64>)>,
    ) -> PyResult<f64> {
        let open = float_open_seed(name, low, high, around, log, times, plus)?;
        let open = shape_open(name, open, sides, limit)?;
        self.with_ctx_detached(py, |ctx| {
            ctx.suggest_open_f64(name, open).map_err(errors::err_to_py)
        })
    }

    /// Suggests an integer whose range **may exceed the seed you pass** —
    /// [`suggest_open_float`](Trial::suggest_open_float)'s integer twin,
    /// with the same seed union, write-once registration and replay rules.
    #[pyo3(signature = (name, low=None, high=None, *, log=false, around=None, times=None, plus=None, sides=None, limit=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "one keyword-argument union mirroring the Python signature"
    )]
    fn suggest_open_int(
        &self,
        py: Python<'_>,
        name: &str,
        low: Option<i64>,
        high: Option<i64>,
        log: bool,
        around: Option<i64>,
        times: Option<f64>,
        plus: Option<f64>,
        sides: Option<&str>,
        limit: Option<(Option<f64>, Option<f64>)>,
    ) -> PyResult<i64> {
        let open = int_open_seed(name, low, high, around, log, times, plus)?;
        let open = shape_open(name, open, sides, limit)?;
        self.with_ctx_detached(py, |ctx| {
            ctx.suggest_open_int(name, open).map_err(errors::err_to_py)
        })
    }

    /// Suggests one of `choices`, returning the **original** chosen object.
    ///
    /// Choices store a stable `str(x)` label plus an exact bool/int/finite-float/
    /// string payload; the returned value remains `choices[index]`, so a caller
    /// gets back exactly the Python object it passed in. Empty, unsupported,
    /// non-finite, and duplicate-label choice lists are rejected before write.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "pyo3 extracts the choice list into an owned Vec"
    )]
    fn suggest_categorical(
        &self,
        py: Python<'_>,
        name: &str,
        choices: Vec<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if choices.is_empty() {
            return Err(AtuneError::new_err(format!(
                "parameter `{name}` has no choices to suggest from"
            )));
        }
        let typed: Vec<_> = choices
            .iter()
            .map(|choice| convert::categorical_choice(choice.bind(py)))
            .collect::<PyResult<_>>()?;
        let distribution = Distribution::new_with_categorical_choices(
            CatChoices::try_new_with_typed_choices(typed).map_err(errors::err_to_py)?,
        );
        let index = self.with_ctx_detached(py, |ctx| {
            let index = ctx
                .suggest(name, &distribution)
                .map_err(errors::err_to_py)?
                .as_cat()
                .ok_or_else(|| {
                    AtuneError::new_err(format!("parameter `{name}` is not categorical"))
                })?;
            let index = usize::try_from(index).map_err(|_| {
                AtuneError::new_err(format!(
                    "parameter `{name}`: chosen index {index} does not fit this platform"
                ))
            })?;
            Ok(index)
        })?;
        choices
            .get(index)
            .map(|choice| choice.clone_ref(py))
            .ok_or_else(|| {
                AtuneError::new_err(format!(
                    "parameter `{name}`: chosen index {index} is out of range"
                ))
            })
    }

    /// Suggests a boolean.
    fn suggest_bool(&self, py: Python<'_>, name: &str) -> PyResult<bool> {
        self.with_ctx_detached(py, |ctx| {
            let value = ctx
                .suggest(name, &Distribution::new_with_boolean())
                .map_err(errors::err_to_py)?;
            value
                .as_bool()
                .ok_or_else(|| AtuneError::new_err(format!("parameter `{name}` is not a boolean")))
        })
    }

    /// Reports an intermediate `value` at resource `step`.
    ///
    /// **`(value, step)`, exactly as Optuna spells it** — so a migrated
    /// objective needs no edit, which is the whole point. Rust's
    /// `TrialCtx::report` keeps `(step, value)`: the two languages differ on
    /// purpose, each matching what its own callers already write, and the paired
    /// examples show both forms side by side.
    ///
    /// `step` is keyword-or-positional but **must be given**. That is the one
    /// mitigation available for the direction this flip cannot make safe: code
    /// written against atune's older `report(step, value)` still type-checks
    /// when *both* arguments are integral — a reward total, a token count, a
    /// count of correct predictions — and would silently record the pair
    /// swapped. Nothing in the call can distinguish the two, so the honest
    /// statement is that it is undetectable and every pre-flip `report` call
    /// must be read once by a human (see [Migrate from
    /// Optuna](https://andrejorsula.github.io/atune/latest/howto/migrate-from-optuna/)).
    ///
    /// Raises `atune.Pruned` (or `atune.Paused`) when the scheduler decides to
    /// stop the trial — the sentinel is meant to propagate out of the objective
    /// (see [Prune and
    /// schedule](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)).
    fn report(&self, py: Python<'_>, value: f64, step: u64) -> PyResult<()> {
        self.with_ctx_detached(py, |ctx| {
            ctx.report(step, &[value]).map_err(errors::err_to_py)
        })
    }

    /// Whether the trial should stop now (pruned or paused).
    ///
    /// Returns a bool rather than raising, so it reads naturally in an `if`.
    ///
    /// `should_prune()` is the same method under Optuna's name, so
    /// `if trial.should_prune(): raise atune.TrialPruned()` — Optuna's idiom,
    /// verbatim — works here. The canonical name is atune's `should_stop`,
    /// because a scheduler may also *pause* a trial (resumable, checkpoint kept)
    /// and this answers `True` for that too.
    fn should_stop(&self) -> PyResult<bool> {
        self.with_ctx(|ctx| match ctx.should_stop() {
            Ok(()) => Ok(false),
            Err(error) if error.is_pruned() || error.is_paused() => Ok(true),
            Err(error) => Err(errors::err_to_py(error)),
        })
    }

    /// Optuna's name for [`should_stop`](Trial::should_stop), accepted so a
    /// migrated objective needs no edit.
    ///
    /// Identical in every respect, including answering `True` for a *paused*
    /// trial — atune's schedulers can pause as well as prune, which is why
    /// `should_stop` is the canonical spelling.
    #[pyo3(name = "should_prune")]
    fn should_prune(&self) -> PyResult<bool> {
        self.should_stop()
    }

    /// Records a checkpoint **reference** (an opaque string atune never reads)
    /// at resource `step`, for a later fork or resume to start from.
    fn record_checkpoint(&self, step: u64, reference: String) -> PyResult<()> {
        self.with_ctx(|ctx| {
            ctx.record_checkpoint(step, reference)
                .map_err(errors::err_to_py)
        })
    }

    /// The checkpoint reference this trial should start from, if any (a forked
    /// child inherits its parent's; a resumed trial inherits its own).
    #[getter]
    fn parent_checkpoint(&self) -> PyResult<Option<String>> {
        self.with_ctx(|ctx| Ok(ctx.parent_checkpoint().map(ToOwned::to_owned)))
    }

    /// The resource step [`parent_checkpoint`](Trial::parent_checkpoint) was
    /// recorded at, if this trial starts from one.
    #[getter]
    fn parent_step(&self) -> PyResult<Option<u64>> {
        self.with_ctx(|ctx| Ok(ctx.parent_step()))
    }

    /// The restart this trial was started as, or `None`.
    ///
    /// A dict for the first run of a restart child: `mode` (`"fresh"`, which
    /// has no `parent_checkpoint` and re-initializes, or `"shrink_perturb"`,
    /// which loads `parent_checkpoint` and then shrinks and perturbs it), the
    /// reproducible `seed` for that re-initialization or noise, and for
    /// `"shrink_perturb"` the `shrink` factor and `noise` scale. `None` for an
    /// ordinary trial, a plain fork, a resumed trial, and a re-evaluation.
    #[getter]
    fn restart<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(restart) = self.with_ctx(|ctx| Ok(ctx.restart()))? else {
            return Ok(None);
        };
        let dict = PyDict::new(py);
        dict.set_item("mode", restart.mode.name())?;
        dict.set_item("seed", restart.seed)?;
        if let RestartMode::ShrinkPerturb { shrink, noise } = restart.mode {
            dict.set_item("shrink", shrink)?;
            dict.set_item("noise", noise)?;
        }
        Ok(Some(dict))
    }

    /// The final-stage estimand this evaluation computes, or `None`.
    ///
    /// `"checkpoint"` during `Study.evaluate_checkpoints`: load
    /// `parent_checkpoint` (the trial's latest checkpoint) and evaluate it
    /// under `replicate_seed` without training. `"recipe"` during
    /// `Study.replay_recipes`: train afresh following `recipe`. `None` for a
    /// live trial and during `Study.reevaluate`.
    #[getter]
    fn evaluation(&self) -> PyResult<Option<&'static str>> {
        self.with_ctx(|ctx| Ok(ctx.evaluation().map(Evaluation::name)))
    }

    /// The schedule a recipe replay follows, as the parsed `atune.recipe`
    /// version-1 dict (`Study.recipe`'s shape), or `None` unless `evaluation`
    /// is `"recipe"`. `suggest_*` returns its first segment's configuration;
    /// switch to each later segment's `params` at its `start_step`.
    #[getter]
    fn recipe<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let json = self.with_ctx(|ctx| {
            ctx.recipe()
                .map(|recipe| recipe.to_json().map_err(errors::err_to_py))
                .transpose()
        })?;
        json.map(|json| py.import("json")?.call_method1("loads", (json,)))
            .transpose()
    }

    /// The CRN-aware seed the current replicate must run its environment under.
    ///
    /// This is the payload of the multi-seed RL protocol: inside a fan
    /// (`create_study(n_seeds=k)`) it is replicate *j*'s seed — **common across
    /// trials** under the default `pairing="paired"`, so trial *i* and trial
    /// *i + 1* evaluate their replicate *j* under identical randomness
    /// (common-random-numbers variance reduction). Outside a fan it is exactly
    /// [`seed("objective")`](Trial::seed). A reproducible objective seeds its RNG
    /// (environment, network init, …) from **this**, never ambient entropy.
    #[getter]
    fn replicate_seed(&self) -> PyResult<u64> {
        self.with_ctx(|ctx| Ok(ctx.replicate_seed()))
    }

    /// The 0-based index of the replicate under evaluation, or `None` outside a
    /// multi-seed fan (an ordinary single-seed evaluation).
    #[getter]
    fn replicate_index(&self) -> PyResult<Option<u32>> {
        self.with_ctx(|ctx| Ok(ctx.replicate_index()))
    }

    /// A reproducible seed for one of this trial's random streams.
    ///
    /// `stream` selects the stream: `"objective"` (the default — the objective's
    /// own randomness), `"sampler"`, or `"scheduler"`. The seed is a pure
    /// function of `(study seed, trial number, stream)`, so it does not depend on
    /// which worker ran the trial — an objective that seeds its RNG from it is
    /// reproducible, and must never fall back to ambient entropy. Prefer
    /// [`replicate_seed`](Trial::replicate_seed) for the environment seed of a
    /// multi-seed study.
    #[pyo3(signature = (stream="objective"))]
    fn seed(&self, stream: &str) -> PyResult<u64> {
        let stream = match stream {
            "objective" => Stream::Objective,
            "sampler" => Stream::Sampler,
            "scheduler" => Stream::Scheduler,
            other => {
                return Err(AtuneError::new_err(format!(
                    "unknown seed stream {other:?}: expected \"objective\", \"sampler\" or \
                     \"scheduler\""
                )));
            }
        };
        self.with_ctx(|ctx| Ok(ctx.seed(stream)))
    }
}

fn float_open_seed(
    name: &str,
    low: Option<f64>,
    high: Option<f64>,
    around: Option<f64>,
    log: bool,
    times: Option<f64>,
    plus: Option<f64>,
) -> PyResult<Open> {
    match (low, high, around) {
        (Some(low), Some(high), None) => {
            let scale = if log { Scale::Log } else { Scale::Linear };
            let dist = Distribution::try_new_with_float_options(low, high, scale, None)
                .map_err(errors::err_to_py)?;
            reject_spread(name, times, plus)?;
            Ok(Open::new(dist))
        }
        (None, None, Some(center)) => {
            if log {
                return Err(around_log_error(name));
            }
            Ok(Open::new_with_around(center, spread_of(name, times, plus)?))
        }
        _ => Err(seed_union_error(name)),
    }
}

fn int_open_seed(
    name: &str,
    low: Option<i64>,
    high: Option<i64>,
    around: Option<i64>,
    log: bool,
    times: Option<f64>,
    plus: Option<f64>,
) -> PyResult<Open> {
    match (low, high, around) {
        (Some(low), Some(high), None) => {
            let scale = if log { Scale::Log } else { Scale::Linear };
            let dist = Distribution::try_new_with_int_options(low, high, scale, 1)
                .map_err(errors::err_to_py)?;
            reject_spread(name, times, plus)?;
            Ok(Open::new(dist))
        }
        (None, None, Some(center)) => {
            if log {
                return Err(around_log_error(name));
            }
            Ok(Open::new_with_around_int(
                center,
                spread_of(name, times, plus)?,
            ))
        }
        _ => Err(seed_union_error(name)),
    }
}

fn around_log_error(name: &str) -> PyErr {
    AtuneError::new_err(format!(
        "parameter `{name}`: `around` picks its own scale (`times` is \
         logarithmic, `plus` linear); drop `log=True`"
    ))
}

/// Exactly one of `times` / `plus`, as a [`Spread`].
fn spread_of(name: &str, times: Option<f64>, plus: Option<f64>) -> PyResult<Spread> {
    match (times, plus) {
        (Some(times), None) => Ok(Spread::Times(times)),
        (None, Some(plus)) => Ok(Spread::Plus(plus)),
        (Some(_), Some(_)) => Err(AtuneError::new_err(format!(
            "parameter `{name}`: pass exactly one of `times=` or `plus=`, not both"
        ))),
        (None, None) => Err(AtuneError::new_err(format!(
            "parameter `{name}`: `around=` needs its spread — add `times=` (multiplicative) \
             or `plus=` (additive)"
        ))),
    }
}

/// `times`/`plus` are `around`'s spread and mean nothing beside a range seed.
fn reject_spread(name: &str, times: Option<f64>, plus: Option<f64>) -> PyResult<()> {
    if times.is_some() || plus.is_some() {
        return Err(AtuneError::new_err(format!(
            "parameter `{name}`: `times`/`plus` belong to `around=`; a `(low, high)` seed \
             already states its own spread"
        )));
    }
    Ok(())
}

/// The one error for a malformed seed union.
fn seed_union_error(name: &str) -> PyErr {
    AtuneError::new_err(format!(
        "parameter `{name}`: pass exactly one seed — `(low, high)`, or `around=` with \
         `times=`/`plus=`"
    ))
}

/// Applies `sides` and `limit` onto a built [`Open`].
fn shape_open(
    name: &str,
    mut open: Open,
    sides: Option<&str>,
    limit: Option<(Option<f64>, Option<f64>)>,
) -> PyResult<Open> {
    open = match sides {
        None => open,
        Some("up") => open.up(),
        Some("down") => open.down(),
        Some(other) => {
            return Err(AtuneError::new_err(format!(
                "parameter `{name}`: `sides` is \"up\" or \"down\" (omit it for both), got \"{other}\""
            )));
        }
    };
    if let Some((low, high)) = limit {
        if let Some(low) = low {
            open = open.limit(low..);
        }
        if let Some(high) = high {
            open = open.limit(..=high);
        }
    }
    Ok(open)
}
