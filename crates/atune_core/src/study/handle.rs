//! The study handle: ask/tell, budgets, retries and `optimize`.
//!
//! [`Study`] binds the four seams together and is the only place in the crate
//! that drives them. Everything it offers is ask/tell underneath
//! [`optimize`](Study::optimize) is a
//! convenience loop over [`ask`](Study::ask) and [`tell`](Study::tell), which
//! is what keeps in-process threads, CLI workers and (later) remote workers on
//! one code path.
use crate::checkpoint::{CHECKPOINT_STATE, TrialCheckpoints};
use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::pareto::constraint::{CONSTRAINT_STATE, TrialConstraints, worst_constraints};
use crate::sampler::{Random, Sampler};
use crate::scheduler::{
    Command, FanReportMode, NopScheduler, Scheduler, ScriptedSchedulerCapability,
};
use crate::seed_protocol::{
    FAN_STATE, ReplicateFan, ReplicateResult, SeedProtocol, aggregate_columns, overfit_gap,
};
use crate::space::{Assignment, ParamValue, SpaceSchema};
use crate::storage::outbox::REPLACEMENT_STATE;
use crate::storage::trial_state::TrialStateSpec;
use crate::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FinalizationIntent,
    FinalizedStateRequest, OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion,
    OutboxEffectIntent, OutboxKey, OutboxPhase, ReplacementOutcome, ReplacementSpec,
    ReservationOutcome, ReserveAndCreateRequest, Scope, Storage, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
};
use crate::study::observer::{StudyEvent, StudyObserver, emit as emit_event};
use crate::study::runtime::{LeaseGuard, TrialRuntime, WriteScope, sole_value};
use crate::study::{Budget, StudyConfig, StudyView};
use crate::telemetry::OperationId;
use crate::trial::{FrozenTrial, TrialMeta, TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

mod fan;
mod lease;
mod reevaluation;
mod retry;
mod terminal;

/// How many consecutive lost races a worker tolerates before giving up.
///
/// A lost race is normal and is retried; an *endless* stream of them is a
/// broken backend, and looping forever would hide it.
const MAX_CONSECUTIVE_LOST_RACES: u32 = 64;

/// The largest test-seed replicate count to **preallocate** for in one call.
///
/// `test_seeds` is an unbounded user `u32` (`--test-seeds`, `with_test_seeds`),
/// and sizing a [`Vec::with_capacity`] by it directly lets an absurd value abort
/// the process on the speculative reservation *before a single evaluation runs*
/// — the [`Vec::with_capacity`] allocation limit names by hand. The
/// vector still grows past this cap to hold every replicate as the loop fills it
/// (each element is one real, expensive evaluation); the cap only bounds the
/// up-front hint, so realistic counts (a handful of seeds) are unaffected.
const TEST_SEED_PREALLOC_CAP: usize = 1024;

/// Keeps both the operation's cause and its recovery failure visible.
///
/// `Error` predates multi-stage lifecycle recovery and has no generic compound
/// variant. A storage error is the least misleading carrier here: the returned
/// message names the primary operation and the cleanup that also failed, while
/// preserving both complete `Display` forms for callers and logs.
fn combine_errors(context: &str, primary: &Error, cleanup: &Error) -> Error {
    Error::Storage(format!(
        "{context}: primary error: {primary}; cleanup error: {cleanup}"
    ))
}

/// One entry of the template queue.
///
/// What to fix, which attempt it is, and — for a retry — which trial's failure
/// produced it.
type Queued = (TrialTemplate, u32, Option<TrialId>);

/// One durable replacement reservation reconstructed from an outbox effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingReplacement {
    reservation: TrialReservation,
    attempt: u32,
    retry_of: Option<TrialId>,
}

/// Internal result of storage-authoritative trial reservation.
#[allow(
    clippy::large_enum_variant,
    reason = "the context is returned immediately; boxing would add allocation to every ask"
)]
enum StartTrial<'a> {
    /// The durable budget allowed and the atomic claim completed.
    Started(TrialCtx<'a>),
    /// Another process consumed the last durable trial slot.
    BudgetExhausted,
    /// A durable replacement reservation was already claimed or retired.
    ReplacementUnavailable,
}

/// The `kind` of the state blob a retried trial carries.
const RETRY_BLOB_KIND: &str = "atune.retry";

/// The schema version of [`RETRY_BLOB_KIND`].
const RETRY_BLOB_VERSION: u32 = 1;

const RETRY_STATE: TrialStateSpec = TrialStateSpec::new(RETRY_BLOB_KIND, RETRY_BLOB_VERSION, true);

/// What a failed trial is allowed to cost before the study gives up on it.
///
/// RL objectives crash: a CUDA OOM, a NaN, a flaky simulator. Re-running the
/// *same parameters* is usually the right answer and is a policy, not a
/// sampler concern.
///
/// A retry is a **new trial**: it gets its own number, its own record and its
/// own slot against [`Budget::max_trials`], and its parameters are pinned by a
/// [`TrialTemplate`] taken from the failed trial's record. Anything the
/// objective suggests that the failed run never reached is therefore sampled
/// afresh, under the new trial's seed.
///
/// # Determinism: a retrying study is replayable, not pre-determined
///
/// [Trial-number-indexed
/// determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
/// holds for a stateless sampler **with an empty template queue**. A non-zero
/// retry policy empties that precondition: the failed configuration is pushed
/// onto the queue at the moment the failure is *observed*, and under
/// [`parallelism(n)`](StudyBuilder::parallelism) with `n > 1` that moment is
/// thread-scheduling dependent — so the retry template lands on whichever trial
/// number the next [`ask`](Study::ask) happens to claim. Two runs of the same
/// seed then agree on the *multiset* of configurations they retry, but not
/// necessarily on which trial number carries which. Sequentially the mapping is
/// fixed and reproducible.
///
/// This is not fixable by locking: the enqueue *time* is itself order-dependent,
/// so a study with retries is **replayable** (its recorded history explains
/// itself completely) rather than **pre-determined** (computable from the seed
/// before it runs). Use `parallelism(1)` when the number-to-configuration map
/// itself has to be reproducible.
///
/// ```
/// use atune_core::study::RetryPolicy;
///
/// assert_eq!(RetryPolicy::default(), RetryPolicy::none());
/// assert_eq!(RetryPolicy::times(2).max_retries, 2);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// How many *additional* attempts a failed configuration gets. `0`
    /// disables retrying.
    pub max_retries: u32,
}

impl RetryPolicy {
    /// No retries: a failed trial stays failed.
    #[must_use]
    pub const fn none() -> Self {
        Self { max_retries: 0 }
    }

    /// Re-enqueue a failed configuration up to `max_retries` times.
    #[must_use]
    pub const fn times(max_retries: u32) -> Self {
        Self { max_retries }
    }
}

/// What a retried trial records about its origin.
///
/// [`FrozenTrial::retries`](crate::trial::FrozenTrial::retries) is the natural
/// home for this, but the frozen [`Storage`] seam has no method that writes
/// it, so the loop records the lineage as typed state on
/// an independently keyed named trial-state scope instead. Legacy
/// [`Scope::Trial`](crate::storage::Scope::Trial) v1 data remains readable.
/// Read it back with
/// [`Study::retry_record`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryRecord {
    /// Which attempt this trial is; `1` for the first retry.
    pub attempt: u32,
    /// The trial whose failure caused this one to be enqueued.
    pub retry_of: TrialId,
}

/// Decode shape shared with lifecycle backends' replacement metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct ReplacementRecord {
    attempt: u32,
    retry_of: Option<TrialId>,
}

/// The outcome of the final test-seed re-evaluation stage
/// ([`Study::reevaluate`]).
///
/// It carries the study's honest, held-out-seed answer — [`best`](FinalReport::best),
/// the test-seed-ranked best trial — alongside the per-configuration tune-vs-test
/// comparison that exposes overfitting.
#[derive(Debug, Clone, PartialEq)]
pub struct FinalReport {
    /// The study's single objective direction (the stage is single-objective).
    pub direction: crate::study::Direction,
    /// The **test-seed-ranked** best trial, by its per-study number; `None` if
    /// nothing was re-evaluated or every candidate was ineligible.
    pub best: Option<TrialNumber>,
    /// One entry per re-evaluated configuration, in tune-ranked order.
    pub entries: Vec<ReevalEntry>,
}

impl FinalReport {
    /// The re-evaluation entry for the test-ranked [`best`](FinalReport::best)
    /// trial, if there is one.
    #[must_use]
    pub fn best_entry(&self) -> Option<&ReevalEntry> {
        let best = self.best?;
        self.entries.iter().find(|entry| entry.number == best)
    }

    /// Whether the test-ranked best differs from the tune-ranked best — the
    /// signal that tuning overfit its seeds.
    ///
    /// `true` when re-ranking on held-out seeds moved a *different*
    /// configuration to the top than the one the tune aggregate preferred.
    #[must_use]
    pub fn best_changed_under_test(&self) -> bool {
        // Entries are in tune-ranked order, so `entries[0]` is the tune best.
        match (self.best, self.entries.first()) {
            (Some(best), Some(tune_best)) => best != tune_best.number,
            _ => false,
        }
    }
}

/// One configuration's tune-vs-test comparison in a [`FinalReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReevalEntry {
    /// The re-evaluated trial.
    pub trial: TrialId,
    /// Its per-study number.
    pub number: TrialNumber,
    /// Its objective aggregated over the **tune** seeds — what the sampler saw.
    pub tune_value: f64,
    /// Its objective aggregated over the disjoint **test** seeds.
    pub test_value: f64,
    /// The signed [`overfit_gap`](crate::seed_protocol::overfit_gap): positive
    /// when the configuration looked better on tune seeds than it held up on
    /// test seeds.
    pub overfit_gap: f64,
}

/// A study: storage, sampler, scheduler, clock and configuration, bound.
///
/// A handle is **one worker**. Several handles — threads, processes, machines —
/// may drive the same study through the same storage at the same time; they
/// coordinate through storage alone and never through each other ([several
/// workers, one study](https://andrejorsula.github.io/atune/latest/concepts/storage/)).
///
/// ```
/// use atune_core::clock::ManualClock;
/// use atune_core::space::Scale;
/// use atune_core::study::{Budget, Study, StudyConfig};
/// use std::sync::Arc;
///
/// let study = Study::builder()
///     .clock(Arc::new(ManualClock::new(0)))
///     .budget(Budget::trials(16))
///     .create(StudyConfig::new("quadratic").with_seed(7))?;
///
/// study.optimize(|ctx| {
///     let x = ctx.suggest_f64("x", -5.0..=5.0, Scale::Linear)?;
///     Ok((x * x).into())
/// })?;
///
/// assert_eq!(study.trial_count()?, 16);
/// assert!(study.best_trial()?.is_some());
/// # Ok::<(), atune_core::Error>(())
/// ```
pub struct Study {
    /// Which study in the backend.
    id: StudyId,
    /// The configuration the study was created with (or resumed from).
    config: StudyConfig,
    /// The backend every worker coordinates through.
    storage: Arc<dyn Storage>,
    /// Chooses parameters.
    sampler: Arc<dyn Sampler>,
    /// Decides the fate of running trials.
    scheduler: Arc<dyn Scheduler>,
    /// The only source of time.
    clock: Arc<dyn Clock>,
    /// Optional embedding hook for typed lifecycle events.
    observer: Option<Arc<dyn StudyObserver>>,
    /// This handle's identity among the study's workers.
    worker: WorkerId,
    /// What the study may spend.
    budget: Budget,
    /// How many trials this handle evaluates at once.
    parallelism: usize,
    /// What a failed trial costs before it is abandoned.
    retry: RetryPolicy,
    /// The multi-seed protocol, single-seed (no fan) by default.
    ///
    /// Derived from [`config`](Self::config) at assembly and never set from any
    /// other source: the [`StudyConfig`] is the one persisted home of the
    /// protocol, so a resumed study evaluates its trials under the *stored*
    /// protocol, not one the resuming caller happened to pass.
    protocol: SeedProtocol,
    /// The incrementally maintained snapshot; one sync per decision point.
    view: Mutex<StudyView>,
    /// Trials waiting to be created, with the attempt number each carries.
    queue: Mutex<VecDeque<Queued>>,
    /// Retry/fork records already durably created by an outbox effect and
    /// waiting for this handle to claim them.
    replacements: Mutex<VecDeque<PendingReplacement>>,
    /// Paused trials a scheduler has asked to wake, via
    /// [`Command::ResumeTrial`](crate::scheduler::Command::ResumeTrial).
    ///
    /// [`ask`](Study::ask) drains this **before** creating a fresh trial, so a
    /// resumed trial is re-driven from its checkpoint rather than starting
    /// anew, and it never claims a fresh `max_trials`
    /// slot (the trial already exists and was counted).
    resume_queue: Mutex<VecDeque<TrialId>>,
    /// This handle's local budget gate; durable storage is authoritative.
    reserved: AtomicU64,
    /// The operation each trial this handle currently drives was started under.
    ///
    /// A trial's lifecycle spans two emit sites in two different modules — the
    /// start in `lease.rs`, the terminal transition in `terminal.rs` — and the
    /// in-flight context that connects them
    /// ([`TrialCtx`](crate::objective::TrialCtx)) is public API owned
    /// elsewhere, so the correlation id is parked on the handle instead. An
    /// entry is written when a trial enters `Running` and taken when it leaves;
    /// a context dropped without a `tell` therefore leaves one behind until the
    /// handle itself is dropped, which is the same leak the abandoned lease
    /// already represents.
    operations: Mutex<BTreeMap<TrialId, OperationId>>,
}

impl core::fmt::Debug for Study {
    /// The identity and the knobs; the seam handles are opaque by design.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Study")
            .field("id", &self.id)
            .field("name", &self.config.name())
            .field("worker", &self.worker)
            .field("budget", &self.budget)
            .field("parallelism", &self.parallelism)
            .field("retry", &self.retry)
            .field("protocol", &self.protocol)
            .finish_non_exhaustive()
    }
}

impl Study {
    /// Starts building a study.
    ///
    /// Storage is [in-memory by default](StudyBuilder::storage); call
    /// [`storage`](StudyBuilder::storage) for anything durable.
    #[must_use]
    pub fn builder() -> StudyBuilder {
        StudyBuilder::new()
    }

    /// The study's identity in its backend.
    #[must_use]
    pub const fn id(&self) -> StudyId {
        self.id
    }

    /// The configuration the study was created with.
    ///
    /// Read from storage when the study was [loaded](StudyBuilder::load), so a
    /// resumed study reproduces the original seed rather than a new one.
    #[must_use]
    pub const fn config(&self) -> &StudyConfig {
        &self.config
    }

    /// Returns the user-owned JSON metadata attached to this study.
    ///
    /// The backing storage is authoritative, so the result is shared across
    /// handles and survives a reload.
    ///
    /// # Errors
    ///
    /// Returns the backing storage's error if the study does not exist or its
    /// metadata cannot be read.
    pub fn user_attrs(&self) -> Result<crate::attrs::UserAttrs> {
        self.storage.study_user_attrs(self.id)
    }

    /// Inserts or replaces one user-owned JSON attribute on this study.
    ///
    /// Reserved-key validation and persistence are delegated to the backing
    /// storage, which keeps this handle a coordination facade.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Conflict`] for a reserved key, or the backing
    /// storage's error if the study does not exist or the value cannot be
    /// stored.
    pub fn set_user_attr(&self, key: impl Into<String>, value: serde_json::Value) -> Result<()> {
        let key = key.into();
        self.storage.set_study_user_attr(self.id, &key, value)
    }

    /// What the study is allowed to spend.
    #[must_use]
    pub const fn budget(&self) -> &Budget {
        &self.budget
    }

    /// This handle's worker identity.
    ///
    /// **Reserved and unwritten in **: see
    /// [`StudyBuilder::worker`] — nothing stamps it onto a trial record yet.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// Emits one committed lifecycle event to tracing and the injected
    /// observer, if any.
    fn emit(&self, event: StudyEvent) {
        emit_event(self.observer.as_deref(), event);
    }

    /// Remembers the operation a trial entered `Running` under, so that the
    /// transition out of `Running` can be correlated with the one into it.
    pub(super) fn begin_trial_operation(&self, trial: TrialId, operation: OperationId) {
        self.lock_operations().insert(trial, operation);
    }

    /// Reads the operation a trial entered `Running` under without ending it.
    ///
    /// The terminal path needs the id *before* the event that consumes it: the
    /// request that commits the terminal state has to carry the same id the
    /// event will, or the two halves of the finalization would correlate to
    /// different things — the storage side to nothing, the observer side to the
    /// trial. Same `NONE` contract as [`end_trial_operation`](Self::end_trial_operation).
    pub(super) fn trial_operation(&self, trial: TrialId) -> OperationId {
        self.lock_operations()
            .get(&trial)
            .copied()
            .unwrap_or(OperationId::NONE)
    }

    /// Takes the operation a trial entered `Running` under.
    ///
    /// [`OperationId::NONE`] when this handle did not start it: a trial
    /// finalized on behalf of an external scripted worker, or one adopted after
    /// a restart, has no operation here to belong to. An honest gap beats a
    /// fabricated correlation.
    pub(super) fn end_trial_operation(&self, trial: TrialId) -> OperationId {
        self.lock_operations()
            .remove(&trial)
            .unwrap_or(OperationId::NONE)
    }

    /// Telemetry must never fail a study operation, so a poisoned correlation
    /// map is used as it stands: the worst case is a lost correlation, not a
    /// lost trial.
    fn lock_operations(&self) -> std::sync::MutexGuard<'_, BTreeMap<TrialId, OperationId>> {
        self.operations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The atomic lifecycle capability required by every Study-driven trial.
    fn lifecycle(&self) -> Result<&dyn TrialLifecycleStorage> {
        self.storage.trial_lifecycle().ok_or_else(|| {
            Error::Unsupported(
                "Study ask/tell requires a storage TrialLifecycleStorage capability".into(),
            )
        })
    }

    /// Recovers a claim whose commit may have succeeded before its response
    /// failed (notably a dropped remote response).
    ///
    /// A `Running` observation owned by this worker is proof that the atomic
    /// claim—including params, side state and initial heartbeat—committed. Any
    /// other state is not reconstructed from partial CRUD writes.
    fn recover_ambiguous_claim(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        trial: TrialId,
        original: &Error,
    ) -> Result<Option<TrialOwnerToken>> {
        if matches!(original, Error::LeaseLost) {
            return Ok(None);
        }
        let observation = lifecycle.observe(trial)?;
        if observation.state() == TrialState::Running
            && observation.owner() == Some(self.worker)
            && observation.epoch() > 0
        {
            return Ok(Some(TrialOwnerToken::from_parts(
                trial,
                self.worker,
                observation.epoch(),
            )));
        }
        Ok(None)
    }

    /// Conditionally fails an unclaimed reservation and emits only committed
    /// observer state. The original cause remains the caller-facing error.
    fn abandon_reservation(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        reservation: TrialReservation,
        number: Option<TrialNumber>,
        cause: Error,
        operation: OperationId,
    ) -> Error {
        match lifecycle
            .abandon(AbandonRequest::new(reservation, cause.to_string()).with_operation(operation))
        {
            Ok(true) => {
                if let Some(number) = number {
                    self.emit(StudyEvent::TrialAbandoned {
                        study: self.id,
                        trial: reservation.trial_id(),
                        number,
                        worker: self.worker,
                        operation,
                    });
                }
                cause
            }
            Ok(false) => cause,
            Err(cleanup) => combine_errors(
                "failed ask cleanup while abandoning trial reservation",
                &cause,
                &cleanup,
            ),
        }
    }

    /// Keeps a durable outbox replacement retryable; ordinary ask-time
    /// reservations are abandoned because no durable effect can rediscover
    /// them.
    fn reservation_failure(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        reservation: TrialReservation,
        number: Option<TrialNumber>,
        cause: Error,
        durable_replacement: bool,
        operation: OperationId,
    ) -> Error {
        if durable_replacement {
            cause
        } else {
            self.abandon_reservation(lifecycle, reservation, number, cause, operation)
        }
    }

    /// The retry policy failed trials are subject to.
    #[must_use]
    pub const fn retry_policy(&self) -> RetryPolicy {
        self.retry
    }

    /// The multi-seed protocol this study evaluates trials under.
    ///
    /// The default is single-seed ([`SeedProtocol::new`]): no fan, and every
    /// trial is one evaluation.
    #[must_use]
    pub const fn seed_protocol(&self) -> SeedProtocol {
        self.protocol
    }

    // ------------------------------------------------------------ convenience

    /// A fresh snapshot of the study.
    ///
    /// Syncs once — incrementally, from the handle's cursor — and returns the
    /// folded view. This is the read path every convenience method below goes
    /// through, and the one a caller should use too: re-reading the whole
    /// study per question is exactly the chattiness the cursor exists to
    /// kill.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study vanished from storage;
    /// [`Error::Storage`] on a backend fault or a poisoned internal lock.
    pub fn view(&self) -> Result<StudyView> {
        let mut guard = self.lock_view()?;
        let (deltas, cursor) = self.storage.sync(self.id, guard.cursor())?;
        guard.apply(deltas, cursor)?;
        Ok(guard.clone())
    }

    /// The best trial of a single-objective study, if there is one —
    /// **feasibility first**.
    ///
    /// `None` for a multi-objective study, whose honest answer is
    /// [`pareto_front`](Study::pareto_front) — see [`StudyView::best`].
    ///
    /// Like [`pareto_front`](Study::pareto_front) this attaches each visible
    /// trial's recorded constraint values before ranking (storage cannot carry
    /// them on the record), so a trial that violated its constraints never wins
    /// while a feasible one exists, whatever the objectives say. That is the same
    /// relation the Pareto front uses, so the two answers cannot disagree about
    /// feasibility. An unconstrained study is unaffected: with nothing recorded
    /// the ranking is the plain objective comparison it always was.
    ///
    /// # Cost
    ///
    /// A **reporting** call: one sync plus one
    /// [`get_state`](Storage::get_state) per visible trial, exactly as
    /// [`pareto_front`](Study::pareto_front) costs. It is not a per-suggest path.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus [`Error::Storage`] if a constraint blob
    /// cannot be decoded.
    pub fn best_trial(&self) -> Result<Option<FrozenTrial>> {
        Ok(self.pareto_view()?.best().cloned())
    }

    /// How many trials the study has, in any state.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn trial_count(&self) -> Result<usize> {
        Ok(self.view()?.len())
    }

    /// The checkpoint references a trial recorded, if any.
    ///
    /// atune stores checkpoint **references**, never bytes
    /// ([population-based
    /// training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)): each entry maps a resource
    /// [`step`](crate::study::ResourceUnit) to an opaque reference string that an
    /// objective wrote through
    /// [`TrialCtx::record_checkpoint`](crate::objective::TrialCtx::record_checkpoint).
    /// `Ok(None)` when the trial recorded none.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn trial_checkpoints(&self, trial: TrialId) -> Result<Option<TrialCheckpoints>> {
        CHECKPOINT_STATE.read(self.storage.as_ref(), self.id, trial)
    }

    /// A trial's most advanced checkpoint reference, if it recorded one.
    ///
    /// This is the reference a [`Fork`](crate::scheduler::Decision::Fork) child
    /// or a resumed trial starts from.
    ///
    /// # Errors
    ///
    /// As [`trial_checkpoints`](Study::trial_checkpoints).
    pub fn latest_checkpoint(&self, trial: TrialId) -> Result<Option<String>> {
        Ok(self
            .latest_checkpoint_at(trial)?
            .map(|(_, reference)| reference))
    }

    /// A trial's most advanced checkpoint as `(step, reference)`, if it recorded
    /// one.
    ///
    /// The step-preserving sibling of [`latest_checkpoint`](Study::latest_checkpoint):
    /// the study loop needs the *step* as well as the reference so a fork child or
    /// a resumed trial can continue the resource axis from where its predecessor
    /// left off ([`TrialCtx::parent_step`](crate::objective::TrialCtx::parent_step)),
    /// rather than restart it at zero. Kept crate-internal — the public accessor
    /// stays reference-only.
    ///
    /// # Errors
    ///
    /// As [`trial_checkpoints`](Study::trial_checkpoints).
    pub(crate) fn latest_checkpoint_at(&self, trial: TrialId) -> Result<Option<(u64, String)>> {
        Ok(self.trial_checkpoints(trial)?.and_then(|checkpoints| {
            checkpoints
                .latest()
                .map(|(step, reference)| (step, reference.to_owned()))
        }))
    }

    /// The constraint values a trial recorded, if it recorded any.
    ///
    /// **`≤ 0` is satisfied, `> 0` is violated**
    /// ([`pareto::constraint`](crate::pareto::constraint)). `Ok(None)` when the
    /// trial declared none — which is *not* the same as declaring an empty list,
    /// and is *not* the same as being feasible.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn trial_constraints(&self, trial: TrialId) -> Result<Option<Vec<f64>>> {
        Ok(CONSTRAINT_STATE
            .read::<TrialConstraints>(self.storage.as_ref(), self.id, trial)?
            .map(|constraints| constraints.values))
    }

    /// The study's **Pareto front**: the non-dominated set of completed trials.
    ///
    /// The multi-objective analogue of [`best_trial`](Study::best_trial), which
    /// correctly answers `None` for a multi-objective study because a front has
    /// no total order ([read the front, not the
    /// best](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)). Trials are returned in
    /// **trial-number order**, so the answer does not depend on completion
    /// order, and a single-objective study gets the (possibly tied) best trials
    /// — the degenerate case, not a special case.
    ///
    /// Ranking is [`constrained_dominates`](crate::pareto::constrained_dominates):
    /// if trials recorded constraint values, a feasible trial outranks an
    /// infeasible one whatever their objectives say, and the front is the
    /// feasible one whenever any trial is feasible.
    ///
    /// # Cost
    ///
    /// This is a **reporting** call, not a hot path. It syncs the view once and
    /// then, if any trial of this handle has recorded constraints, reads one
    /// state blob per candidate trial to attach them (storage cannot carry them
    /// on the record — see
    /// [`FrozenTrial::constraints`](crate::trial::FrozenTrial::constraints)),
    /// exactly as [`trial_with_fan`](Study::trial_with_fan) does for the
    /// replicate fan. Ranking itself is `O(M·N²)`.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus [`Error::Storage`] if a constraint blob
    /// cannot be decoded.
    pub fn pareto_front(&self) -> Result<Vec<FrozenTrial>> {
        let view = self.pareto_view()?;
        Ok(view.pareto_front().into_iter().cloned().collect())
    }

    /// The **nadir point** of the study's comparable trials: the componentwise
    /// worst objective value observed.
    ///
    /// The conventional default reference for [`hypervolume`](Study::hypervolume)
    /// — see [`nadir_point`](crate::pareto::nadir_point) for why a hypervolume
    /// *history* must nonetheless be measured against one **fixed** reference
    /// rather than a moving nadir. `Ok(None)` when no trial has a comparable
    /// objective vector yet.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn nadir_point(&self) -> Result<Option<Vec<f64>>> {
        Ok(self.view()?.nadir_point())
    }

    /// The **hypervolume** the study's Pareto front covers, bounded by
    /// `reference`.
    ///
    /// The standard scalar quality measure of a multi-objective run: it rewards
    /// a front for converging *and* for spreading out, which no single number
    /// derived from one objective can. Larger is better whatever the directions
    /// are. Only **feasible** front members count.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus everything
    /// [`hypervolume`](crate::pareto::hypervolume) reports — notably
    /// [`Error::InvalidSpace`] above
    /// [`MAX_EXACT_HYPERVOLUME_DIM`](crate::pareto::MAX_EXACT_HYPERVOLUME_DIM)
    /// objectives, where an exact computation would take exponential time and is
    /// refused rather than silently attempted.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        self.pareto_view()?.hypervolume(reference)
    }

    /// A view whose trials carry their recorded constraint values.
    ///
    /// Storage cannot write constraints onto a trial record (the seam is
    /// frozen), so the read-side Pareto answers attach them here — one
    /// [`get_state`](Storage::get_state) per visible trial, the same shape as
    /// [`trial_with_fan`](Study::trial_with_fan).
    ///
    /// This is deliberately storage-authoritative: a study resumed in a fresh
    /// process must still see constraint blobs written by an earlier handle.
    fn pareto_view(&self) -> Result<StudyView> {
        let mut view = self.view()?;
        let candidates: Vec<FrozenTrial> = view.visible().cloned().collect();
        for mut trial in candidates {
            if let Some(values) = self.trial_constraints(trial.id)? {
                trial.constraints = values;
                view.upsert(trial);
            }
        }
        Ok(view)
    }

    /// The study's fork genealogy — the population tree a forking scheduler
    /// (such as [`Pbt`](crate::scheduler::Pbt)) builds.
    ///
    /// Syncs the view once and reconstructs, per trial, its parent and the
    /// recovered explore perturbation (the parameter difference from its parent).
    /// This is the inspectable lineage the design calls the headline PBT
    /// artifact and the tree the GUI renders ([read the
    /// genealogy](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)); the pure
    /// reconstruction is [`fork_lineage`](crate::study::fork_lineage). Entries are
    /// in trial-number order, so the answer does not depend on completion order.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn lineage(&self) -> Result<Vec<crate::study::LineageEntry>> {
        Ok(crate::study::fork_lineage(&self.view()?))
    }

    /// Locks the view, reporting poisoning as a storage fault.
    fn lock_view(&self) -> Result<std::sync::MutexGuard<'_, StudyView>> {
        self.view
            .lock()
            .map_err(|_| Error::Storage("the study view lock is poisoned".into()))
    }

    /// Locks the template queue, reporting poisoning as a storage fault.
    fn lock_queue(&self) -> Result<std::sync::MutexGuard<'_, VecDeque<Queued>>> {
        self.queue
            .lock()
            .map_err(|_| Error::Storage("the study queue lock is poisoned".into()))
    }

    /// Locks the durable replacement queue, reporting poisoning as storage.
    fn lock_replacements(&self) -> Result<std::sync::MutexGuard<'_, VecDeque<PendingReplacement>>> {
        self.replacements
            .lock()
            .map_err(|_| Error::Storage("the replacement queue lock is poisoned".into()))
    }

    /// Locks the resume queue, reporting poisoning as a storage fault.
    fn lock_resume_queue(&self) -> Result<std::sync::MutexGuard<'_, VecDeque<TrialId>>> {
        self.resume_queue
            .lock()
            .map_err(|_| Error::Storage("the study resume queue lock is poisoned".into()))
    }
}

/// The trial state committed by a terminal lifecycle outcome.
const fn terminal_state(outcome: &TerminalOutcome) -> TrialState {
    match outcome {
        TerminalOutcome::Complete(_) => TrialState::Complete,
        TerminalOutcome::Pruned => TrialState::Pruned,
        TerminalOutcome::Failed(_) => TrialState::Failed,
    }
}

/// `true` if `value` is a scalar (numeric) parameter a fork may perturb.
///
/// Continuous hyperparameters ([`F64`](ParamValue::F64), [`I64`](ParamValue::I64))
/// are scalar. A categorical or boolean value selects a *shape* — an
/// architecture, whether a component exists — which a fork must not change,
/// because the parent checkpoint the child resumes from would not load
/// into it.
const fn is_scalar_mutation(value: &ParamValue) -> bool {
    matches!(value, ParamValue::F64(_) | ParamValue::I64(_))
}

/// Runs the objective, catching a panic where the platform allows it.
#[cfg(feature = "system")]
fn evaluate(objective: &dyn Objective, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    // `AssertUnwindSafe` is the honest annotation here: the context *is*
    // mutated before the panic, and that is fine — the only thing done with it
    // afterwards is recording the trial as failed.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| objective.evaluate(ctx)))
        .unwrap_or_else(|payload| Err(Error::objective(ObjectivePanic(describe_panic(&payload)))))
}

/// Runs the objective. A panic cannot be caught in this configuration.
#[cfg(not(feature = "system"))]
fn evaluate(objective: &dyn Objective, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    objective.evaluate(ctx)
}

/// The message of a caught panic, when it has one.
#[cfg(feature = "system")]
fn describe_panic(payload: &Box<dyn core::any::Any + Send>) -> String {
    payload.downcast_ref::<&str>().map_or_else(
        || {
            payload
                .downcast_ref::<String>()
                .map_or_else(|| "panicked".to_owned(), Clone::clone)
        },
        |message| (*message).to_owned(),
    )
}

/// The error recorded for a trial whose objective panicked.
#[cfg(feature = "system")]
#[derive(Debug)]
struct ObjectivePanic(String);

#[cfg(feature = "system")]
impl core::fmt::Display for ObjectivePanic {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "objective panicked: {}", self.0)
    }
}

#[cfg(feature = "system")]
impl core::error::Error for ObjectivePanic {}

/// The fidelity a study has consumed, in its declared
/// [`ResourceUnit`](crate::study::ResourceUnit).
///
/// Each trial is charged its highest reported step, which is what "fidelity
/// units spent on this configuration" means for a run that reports
/// monotonically. Saturating, because a budget must never wrap.
fn fidelity_used(view: &StudyView) -> u64 {
    view.all()
        .map(|trial| {
            trial
                .intermediates
                .iter()
                .map(|(step, _)| *step)
                .max()
                .unwrap_or(0)
        })
        .fold(0_u64, u64::saturating_add)
}

/// Builds a [`Study`], injecting the handles it drives.
///
/// Every seam is injected and every default is stated: a study never
/// constructs a clock, reaches for the system time, or picks a storage backend
/// on the caller's behalf.
///
/// | Knob | Default |
/// |---|---|
/// | storage | [`MemStorage`](crate::storage::MemStorage) — in memory, nothing survives the process |
/// | sampler | [`Random`] |
/// | scheduler | [`NopScheduler`] — nothing is ever pruned |
/// | clock | [`SystemClock`](crate::clock::SystemClock) with the `system` feature, otherwise a [`ManualClock`](crate::clock::ManualClock) frozen at `0` |
/// | observer | none (structured tracing events are still emitted) |
/// | worker | `WorkerId(0)` |
/// | budget | [`Budget::unbounded`] |
/// | parallelism | `1` |
/// | retry policy | [`RetryPolicy::none`] |
///
/// ```
/// use atune_core::clock::ManualClock;
/// use atune_core::sampler::Grid;
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
/// use atune_core::study::{Study, StudyConfig};
/// use std::sync::Arc;
///
/// let space = SpaceSchema::new([
///     ParamSpec::new("opt", Distribution::cat_labels(["adam", "sgd"])?)?,
/// ])?;
/// let study = Study::builder()
///     .sampler(Arc::new(Grid::new(space.clone())?))
///     .clock(Arc::new(ManualClock::new(0)))
///     .create(StudyConfig::new("grid").with_space(space))?;
///
/// assert_eq!(study.trial_count()?, 0);
/// # Ok::<(), atune_core::Error>(())
/// ```
pub struct StudyBuilder {
    /// The backend the study is created in or loaded from; in-memory if unset.
    storage: Option<Arc<dyn Storage>>,
    /// Overrides the default [`Random`] sampler.
    sampler: Option<Arc<dyn Sampler>>,
    /// Overrides the default [`NopScheduler`].
    scheduler: Option<Arc<dyn Scheduler>>,
    /// Overrides the default clock.
    clock: Option<Arc<dyn Clock>>,
    /// Receives typed lifecycle events from the assembled handle.
    observer: Option<Arc<dyn StudyObserver>>,
    /// This handle's worker identity.
    worker: WorkerId,
    /// What the study may spend.
    budget: Budget,
    /// How many trials to evaluate at once.
    parallelism: usize,
    /// What a failed trial costs before it is abandoned.
    retry: RetryPolicy,
    /// A multi-seed protocol to write into a **newly created** study's config.
    ///
    /// `None` means "leave the config's protocol as it is". It is consulted only
    /// by [`create`](StudyBuilder::create) — [`load`](StudyBuilder::load) takes
    /// the stored config's protocol, so the config is the single source of truth.
    protocol: Option<SeedProtocol>,
}

impl core::fmt::Debug for StudyBuilder {
    /// The knobs; the seam handles are opaque by design.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudyBuilder")
            .field("worker", &self.worker)
            .field("budget", &self.budget)
            .field("parallelism", &self.parallelism)
            .field("retry", &self.retry)
            .field("protocol", &self.protocol)
            .finish_non_exhaustive()
    }
}

impl Default for StudyBuilder {
    /// As [`new`](StudyBuilder::new).
    fn default() -> Self {
        Self::new()
    }
}

impl StudyBuilder {
    /// Starts a builder with every seam at its default.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            storage: None,
            sampler: None,
            scheduler: None,
            clock: None,
            observer: None,
            worker: WorkerId::new(0),
            budget: Budget::unbounded(),
            parallelism: 1,
            retry: RetryPolicy::none(),
            protocol: None,
        }
    }

    /// Uses `storage` as the study's backend.
    ///
    /// **In-memory by default**: a study built without this call runs against a
    /// fresh [`MemStorage`](crate::storage::MemStorage), which is right for a
    /// first program, a test and a study whose results are read before the
    /// process exits — and wrong for anything durable, resumable or shared
    /// between processes. Call this for those.
    #[must_use]
    pub fn storage(mut self, storage: Arc<dyn Storage>) -> Self {
        self.storage = Some(storage);
        self
    }

    /// Uses `sampler` instead of [`Random`].
    #[must_use]
    pub fn sampler(mut self, sampler: Arc<dyn Sampler>) -> Self {
        self.sampler = Some(sampler);
        self
    }

    /// Uses `scheduler` instead of [`NopScheduler`].
    #[must_use]
    pub fn scheduler(mut self, scheduler: Arc<dyn Scheduler>) -> Self {
        self.scheduler = Some(scheduler);
        self
    }

    /// Uses `clock` as the study's only source of time.
    #[must_use]
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Sends typed lifecycle events to `observer`.
    ///
    /// Delivery is synchronous with each emitting operation; parallel trials
    /// may invoke the observer concurrently. Observer failures never become
    /// study errors. Implementations should enqueue lightweight notifications
    /// and perform blocking work elsewhere.
    #[must_use]
    pub fn observer(mut self, observer: Arc<dyn StudyObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Names this handle among the study's workers.
    ///
    /// **Reserved, and unwritten.** The identity is carried by the handle
    /// and readable through [`Study::worker`], but nothing stamps it onto a
    /// trial record: the frozen [`Storage`] seam has no method that could, and
    /// that extension is deferred. Until then
    /// [`FrozenTrial::worker`](crate::trial::FrozenTrial::worker) is `None` on
    /// every trial this crate produces — the same situation as
    /// [`FrozenTrial::retries`](crate::trial::FrozenTrial::retries), whose
    /// lineage the loop records as typed state instead (see [`RetryRecord`]).
    /// Journal storage brings heartbeat-driven fail-over, which is the feature that
    /// needs "who owns this trial" to be durable — and is therefore the
    /// release that gives this field a writer.
    #[must_use]
    pub const fn worker(mut self, worker: WorkerId) -> Self {
        self.worker = worker;
        self
    }

    /// Limits what the study may spend.
    #[must_use]
    pub const fn budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Evaluates `n` trials at once.
    ///
    /// `n <= 1` is sequential and spawns nothing, which is the only form
    /// available on `wasm32-unknown-unknown`; `n > 1` needs the `system`
    /// feature and is rejected by [`Study::optimize`] without it.
    #[must_use]
    pub const fn parallelism(mut self, n: usize) -> Self {
        self.parallelism = n;
        self
    }

    /// Re-enqueues failed configurations according to `policy`.
    #[must_use]
    pub const fn retry_policy(mut self, policy: RetryPolicy) -> Self {
        self.retry = policy;
        self
    }

    /// Evaluates each trial as a multi-seed fan under `protocol`.
    ///
    /// The default is [`SeedProtocol::new`] (single-seed, no fan), which takes
    /// the ordinary one-evaluation-per-trial path. A protocol with a fan width
    /// above one turns a trial into `k` replicates of the same configuration
    /// under `k` seeds, aggregated into the sampler-visible objective
    /// ([multi-seed
    /// protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)). See
    /// [`Study::reevaluate`] for the final held-out-seed stage.
    ///
    /// # This applies only when [`create`](StudyBuilder::create)-ing
    ///
    /// The protocol is a persisted property of the study
    /// ([`StudyConfig::seed_protocol`]): `create` writes what you set here into
    /// the config it stores, and the study evaluates trials under it. On
    /// [`load`](StudyBuilder::load) this setting is **ignored** — a resumed study
    /// takes the protocol from its stored config, so it can never silently mix a
    /// fanned study's aggregate objective with fan-free raw draws. Passing a
    /// protocol here and then `load`-ing is therefore a no-op, not an override.
    #[must_use]
    pub const fn seed_protocol(mut self, protocol: SeedProtocol) -> Self {
        self.protocol = Some(protocol);
        self
    }

    /// Creates a new study in storage.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the configuration does not validate;
    /// [`Error::Conflict`] if the backend enforces unique names and the name
    /// is taken; [`Error::Storage`] on a backend fault.
    pub fn create(mut self, cfg: StudyConfig) -> Result<Study> {
        // The protocol is a persisted property of the study: fold a builder-set
        // protocol into the config *before* it is stored, so it is written to
        // the backend and restored on every later resume. If none was set here,
        // the config keeps whatever protocol it already carries.
        let cfg = match self.protocol.take() {
            Some(protocol) => cfg.with_seed_protocol(protocol),
            None => cfg,
        };
        let capability = self.scheduler.as_deref().map_or(
            ScriptedSchedulerCapability::Nop,
            Scheduler::scripted_capability,
        );
        let cfg = cfg.with_scheduler_capability(capability);
        self.validate_fan_scheduler(&cfg)?;
        let storage = self.backend();
        let id = storage.create_study(cfg.clone())?;
        let view = StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        let study = self.assemble(id, cfg, view, 0);
        // A fresh study has no persisted seam state, so this is a no-op — but it
        // is the same call the resume path makes, so the two are symmetric and a
        // stateful sampler/scheduler is restored the moment it exists.
        study.restore_seam_state()?;
        study.emit(StudyEvent::StudyCreated {
            study: study.id,
            worker: study.worker,
            operation: OperationId::next(),
        });
        Ok(study)
    }

    /// Loads an existing study — the resume path.
    ///
    /// The configuration (and therefore the seed **and the
    /// [`SeedProtocol`](crate::seed_protocol::SeedProtocol)**) comes from
    /// storage, so a second handle reproduces the first one's sampling *and* its
    /// per-trial fan: a study created with a `k`-seed fan resumes as a `k`-seed
    /// fan even from a plain builder that set no protocol. Any protocol passed to
    /// this builder via [`seed_protocol`](StudyBuilder::seed_protocol) is
    /// ignored. Trial numbering continues where storage left it, and the trial
    /// budget counts the trials already in the study.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does not exist; [`Error::Storage`] on
    /// a backend fault.
    pub fn load(mut self, id: StudyId) -> Result<Study> {
        let storage = self.backend();
        let cfg = storage.study_config(id)?;
        self.validate_fan_scheduler(&cfg)?;
        let mut view = StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        let (deltas, cursor) = storage.sync(id, crate::storage::Cursor::BEGIN)?;
        // Fold complete snapshots into the warm view. From BEGIN the resolved
        // sync contract yields one latest snapshot per trial, while later
        // cursors may return only the changed subset.
        view.apply(deltas, cursor)?;
        let existing = u64::try_from(view.len()).unwrap_or(u64::MAX);
        let study = self.assemble(id, cfg, view, existing);
        // The resume path: read the persisted sampler and scheduler state back
        // and hand it to the seams, so a stateful sampler (CMA-ES) or scheduler
        // (PBT) continues from exactly where the previous handle left off.
        study.restore_seam_state()?;
        study.recover_finalizations()?;
        study.emit(StudyEvent::StudyLoaded {
            study: study.id,
            worker: study.worker,
            existing_trials: existing,
            operation: OperationId::next(),
        });
        Ok(study)
    }

    /// The chosen backend, defaulting to a fresh in-memory one.
    ///
    /// Resolved once and memoized, so that `create`/`load` and `assemble` can
    /// never end up talking to two different default backends.
    fn backend(&mut self) -> Arc<dyn Storage> {
        Arc::clone(
            self.storage
                .get_or_insert_with(|| Arc::new(crate::storage::MemStorage::new())),
        )
    }

    /// Rejects a fan before any trial exists unless the chosen scheduler
    /// explicitly accepts aligned aggregate reports.
    fn validate_fan_scheduler(&self, cfg: &StudyConfig) -> Result<()> {
        if cfg.seed_protocol().effective_tune_seeds() <= 1 {
            return Ok(());
        }
        let mode = self
            .scheduler
            .as_deref()
            .map_or(FanReportMode::AlignedAggregate, Scheduler::fan_report_mode);
        if mode == FanReportMode::Unsupported {
            return Err(Error::Unsupported(
                "multi-seed fan width greater than one requires a scheduler that declares \
                 FanReportMode::AlignedAggregate"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Builds the handle once the study's identity and configuration are known.
    fn assemble(
        mut self,
        id: StudyId,
        cfg: StudyConfig,
        view: StudyView,
        existing_trials: u64,
    ) -> Study {
        let storage = self.backend();
        Study {
            id,
            storage,
            sampler: self.sampler.unwrap_or_else(|| Arc::new(Random::new())),
            scheduler: self
                .scheduler
                .unwrap_or_else(|| Arc::new(NopScheduler::new())),
            clock: self.clock.unwrap_or_else(default_clock),
            observer: self.observer,
            worker: self.worker,
            budget: self.budget,
            parallelism: self.parallelism,
            retry: self.retry,
            // The config is the source of truth for the protocol; a builder-set
            // protocol was already folded into `cfg` by `create`, and `load`
            // took `cfg` from storage. Either way it rides the config from here.
            protocol: cfg.seed_protocol(),
            config: cfg,
            view: Mutex::new(view),
            queue: Mutex::new(VecDeque::new()),
            replacements: Mutex::new(VecDeque::new()),
            resume_queue: Mutex::new(VecDeque::new()),
            reserved: AtomicU64::new(existing_trials),
            operations: Mutex::new(BTreeMap::new()),
        }
    }
}

/// The clock a study uses when the caller injects none.
///
/// The wall clock where there is one; a clock frozen at `0` where there is
/// not, because `wasm32-unknown-unknown` has no time and a study must still
/// build there.
fn default_clock() -> Arc<dyn Clock> {
    #[cfg(feature = "system")]
    {
        Arc::new(crate::clock::SystemClock::new())
    }
    #[cfg(not(feature = "system"))]
    {
        Arc::new(crate::clock::ManualClock::new(0))
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod carryover_tests {
    //! A fault before lifecycle reservation creates no durable record and must
    //! not burn a `max_trials` slot. Once reservation creates a record, the
    //! global budget counts it even if later startup fails.

    use super::Study;
    use crate::clock::ManualClock;
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId};
    use crate::space::{Distribution, ParamValue};
    use crate::storage::{
        AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
        LeaseObservation, MemStorage, RenewRequest, ReservationOutcome, ReserveAndCreateRequest,
        Scope, StateBlob, Storage, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
    };
    use crate::study::{Budget, StudyConfig};
    use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// [`MemStorage`] whose first `n` `create_trial` calls fault, once each.
    #[derive(Debug)]
    struct FaultCreate {
        /// The real backend everything else delegates to.
        inner: MemStorage,
        /// How many `create_trial` calls have arrived.
        seen: AtomicUsize,
        /// How many of the first calls fault before one is allowed through.
        faults: usize,
    }

    impl FaultCreate {
        fn new(faults: usize) -> Self {
            Self {
                inner: MemStorage::new(),
                seen: AtomicUsize::new(0),
                faults,
            }
        }
    }

    impl Storage for FaultCreate {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }
        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }
        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            if self.seen.fetch_add(1, Ordering::SeqCst) < self.faults {
                return Err(Error::Storage("injected: create_trial faulted".into()));
            }
            self.inner.create_trial(study, template)
        }
        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }
        fn write_params(
            &self,
            trial: TrialId,
            batch: &[(String, Distribution, ParamValue)],
        ) -> Result<()> {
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
        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }
        fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }
        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            Some(self)
        }
        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
            self.inner.sync(study, cursor)
        }
        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    impl TrialLifecycleStorage for FaultCreate {
        fn reserve_and_create_if_budget(
            &self,
            request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            if self.seen.fetch_add(1, Ordering::SeqCst) < self.faults {
                return Err(Error::Storage(
                    "injected: reserve_and_create_if_budget faulted".into(),
                ));
            }
            TrialLifecycleStorage::reserve_and_create_if_budget(&self.inner, request)
        }

        fn abandon(&self, request: AbandonRequest) -> Result<bool> {
            TrialLifecycleStorage::abandon(&self.inner, request)
        }

        fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
            TrialLifecycleStorage::observe(&self.inner, trial)
        }

        fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
            TrialLifecycleStorage::claim(&self.inner, request)
        }

        fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
            TrialLifecycleStorage::renew(&self.inner, request)
        }

        fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
            TrialLifecycleStorage::fail_stale(&self.inner, request)
        }

        fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
            TrialLifecycleStorage::fenced_mutate(&self.inner, request)
        }

        fn terminal(&self, request: TerminalRequest) -> Result<()> {
            TrialLifecycleStorage::terminal(&self.inner, request)
        }

        fn terminal_with_intent(
            &self,
            request: TerminalRequest,
            intent: crate::storage::FinalizationIntent,
        ) -> Result<crate::storage::OutboxKey> {
            TrialLifecycleStorage::terminal_with_intent(&self.inner, request, intent)
        }

        fn advance_outbox(
            &self,
            request: crate::storage::OutboxAdvanceRequest,
        ) -> Result<crate::storage::OutboxPhase> {
            TrialLifecycleStorage::advance_outbox(&self.inner, request)
        }

        fn get_outbox(
            &self,
            key: crate::storage::OutboxKey,
        ) -> Result<Option<crate::storage::OutboxRecord>> {
            TrialLifecycleStorage::get_outbox(&self.inner, key)
        }

        fn list_outbox(&self) -> Result<Vec<crate::storage::OutboxRecord>> {
            TrialLifecycleStorage::list_outbox(&self.inner)
        }

        fn complete_outbox_effect(
            &self,
            request: crate::storage::OutboxEffectCompletion,
        ) -> Result<()> {
            TrialLifecycleStorage::complete_outbox_effect(&self.inner, request)
        }

        fn create_replacement(
            &self,
            effect: crate::storage::OutboxEffectKey,
        ) -> Result<crate::storage::ReplacementOutcome> {
            TrialLifecycleStorage::create_replacement(&self.inner, effect)
        }

        fn put_finalized_state(
            &self,
            request: crate::storage::FinalizedStateRequest,
        ) -> Result<()> {
            TrialLifecycleStorage::put_finalized_state(&self.inner, request)
        }
    }

    /// A study whose backend faults `faults` asks, with a budget of `budget`.
    fn study(faults: usize, budget: u64) -> Study {
        Study::builder()
            .storage(Arc::new(FaultCreate::new(faults)))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(budget))
            .create(StudyConfig::new("carryover").with_seed(1))
            .unwrap()
    }

    #[test]
    fn a_failed_ask_does_not_consume_a_trial_slot() {
        let study = study(1, 2);

        // The first ask hits the injected fault.
        assert!(study.ask().is_err(), "the injected fault must surface");

        // Reservation faulted before creating a record, so the full durable
        // budget remains available.
        let mut completed = 0;
        while let Some(ctx) = study.ask().unwrap() {
            study.tell(ctx, 0.5.into()).unwrap();
            completed += 1;
        }
        assert_eq!(
            completed, 2,
            "a flaky backend must not shrink the study below its max_trials"
        );
    }

    #[test]
    fn repeated_ask_faults_still_leave_the_whole_budget() {
        // Five pre-create faults, budget of three: all three durable records
        // can still be created and run.
        let study = study(5, 3);
        let mut errors = 0;
        let mut completed = 0;
        // Drive it until the budget is spent, tolerating the injected faults.
        loop {
            match study.ask() {
                Ok(Some(ctx)) => {
                    study.tell(ctx, 1.0.into()).unwrap();
                    completed += 1;
                }
                Ok(None) => break,
                Err(_) => errors += 1,
            }
        }
        assert_eq!(errors, 5, "each injected fault surfaced once");
        assert_eq!(completed, 3, "the budget survived every fault");
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod resume_dispatch_tests {
    //! FIX D — the resume dispatch is idempotent and de-duplicated, so two
    //! workers finishing near-simultaneously (whose pure `decide_resume` both
    //! name the same best paused trial) resume it **exactly once**, never as a
    //! double run and never as a spurious error.

    use super::Study;
    use crate::clock::ManualClock;
    use crate::error::Error;
    use crate::study::{Budget, Direction, StudyConfig, StudyEvent};
    use crate::trial::TrialState;
    use std::sync::{Arc, Mutex};

    fn study() -> Study {
        Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(4))
            .create(
                StudyConfig::new("resume-idem")
                    .with_seed(1)
                    .with_directions([Direction::Maximize])
                    .unwrap(),
            )
            .unwrap()
    }

    #[test]
    fn a_double_resume_wakes_a_paused_trial_exactly_once() {
        let study = study();

        // Create a trial and pause it (as a scheduler's Decision::Pause would).
        let ctx = study.ask().unwrap().expect("a fresh trial");
        let paused = ctx.meta().id;
        study.tell_paused(ctx).unwrap();

        // Two ResumeTrial commands for the same paused trial — the doubled command
        // a TOCTOU race produces — enqueue it once, not twice (the FIX D dedup).
        study.resume_command(paused).unwrap();
        study.resume_command(paused).unwrap();
        assert_eq!(
            study.lock_resume_queue().unwrap().len(),
            1,
            "the doubled resume command is de-duplicated to a single queue entry"
        );

        // The wake is a single atomic Paused -> Running transition.
        let resumed = study
            .try_resume(0)
            .unwrap()
            .expect("the paused trial is resumed");
        assert_eq!(
            resumed.meta().id,
            paused,
            "the queued trial is the one woken"
        );

        // A further resume command for the now-Running trial is the benign
        // double-resume race: a clean no-op, not an error, and it does not
        // re-enqueue (so no double run).
        study.resume_command(paused).unwrap();
        assert!(
            study.lock_resume_queue().unwrap().is_empty(),
            "a resume for an already-running target is skipped, not re-enqueued"
        );

        study.tell(resumed, 0.5.into()).unwrap();

        // A resume naming the now-Complete trial — a scheduler *bug*, not a race —
        // is still refused loudly (the contract the loop tests pin).
        let err = study.resume_command(paused).unwrap_err();
        assert!(
            matches!(err, Error::Scheduler(ref m) if m.contains("ResumeTrial") && m.contains("not Paused")),
            "a terminal resume target is refused: {err:?}"
        );
    }

    #[test]
    fn a_successful_resume_emits_its_committed_transition_immediately() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let collected = Arc::clone(&events);
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .observer(Arc::new(move |event: &StudyEvent| {
                collected.lock().unwrap().push(*event);
            }))
            .budget(Budget::trials(2))
            .create(StudyConfig::new("observed-resume"))
            .unwrap();

        let ctx = study.ask().unwrap().expect("a fresh trial");
        let paused = ctx.meta().id;
        study.tell_paused(ctx).unwrap();
        events.lock().unwrap().clear();

        study.resume_command(paused).unwrap();
        let _resumed = study.try_resume(0).unwrap().expect("a resumed trial");

        assert!(events.lock().unwrap().iter().any(|event| matches!(
            event,
            StudyEvent::TrialStateChanged {
                trial,
                from: TrialState::Paused,
                to: TrialState::Running,
                ..
            } if *trial == paused
        )));
    }

    #[test]
    fn the_lenient_slot_driven_enqueue_never_errors_on_a_non_paused_target() {
        let study = study();

        // A completed trial is not a valid resume target, but the slot-driven path
        // reads its candidates from a live view of the paused set, so a target that
        // has since finished is a benign race — skipped silently, never an error
        // (unlike the strict on_trial_end resume_command).
        let ctx = study.ask().unwrap().expect("a fresh trial");
        let done = ctx.meta().id;
        study.tell(ctx, 0.5.into()).unwrap();

        study.enqueue_resume_if_paused(done).unwrap();
        assert!(
            study.lock_resume_queue().unwrap().is_empty(),
            "a non-paused slot-driven candidate is skipped, not queued"
        );
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "the test uses infallible setup and assertions to exercise reload behavior"
)]
mod user_attr_tests {
    use super::Study;
    use crate::clock::ManualClock;
    use crate::error::Error;
    use crate::storage::MemStorage;
    use crate::study::StudyConfig;
    use std::sync::Arc;

    #[test]
    fn study_user_attrs_use_the_handle_and_survive_reload() {
        let storage = Arc::new(MemStorage::new());
        let first = Study::builder()
            .storage(storage.clone())
            .clock(Arc::new(ManualClock::new(0)))
            .create(StudyConfig::new("study-user-attrs"))
            .unwrap();

        assert!(first.user_attrs().unwrap().is_empty());
        first
            .set_user_attr(
                "dataset",
                serde_json::json!({"sha": "abc", "folds": [1, 2]}),
            )
            .unwrap();
        assert_eq!(
            first.user_attrs().unwrap()["dataset"],
            serde_json::json!({"sha": "abc", "folds": [1, 2]})
        );
        assert!(matches!(
            first.set_user_attr("atune:generated", serde_json::json!(true)),
            Err(Error::Conflict(_))
        ));

        let id = first.id();
        drop(first);
        let second = Study::builder()
            .storage(storage)
            .clock(Arc::new(ManualClock::new(0)))
            .load(id)
            .unwrap();
        assert_eq!(
            second.user_attrs().unwrap()["dataset"],
            serde_json::json!({"sha": "abc", "folds": [1, 2]})
        );
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod telemetry_tests {
    //! The correlation contract: one unit of lifecycle work emits one operation
    //! id, and installing (or not installing) a `tracing` subscriber changes
    //! nothing a caller can observe.

    use super::Study;
    use crate::clock::ManualClock;
    use crate::objective::TrialCtx;
    use crate::study::{Budget, StudyConfig, StudyEvent};
    use crate::telemetry::OperationId;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// A study whose events are collected in emission order.
    fn observed(name: &str, trials: u64) -> (Study, Arc<Mutex<Vec<StudyEvent>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let collected = Arc::clone(&events);
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .observer(Arc::new(move |event: &StudyEvent| {
                collected.lock().unwrap().push(*event);
            }))
            .budget(Budget::trials(trials))
            .create(StudyConfig::new(name))
            .unwrap();
        (study, events)
    }

    /// The operation id of every event, in emission order.
    fn operations(events: &[StudyEvent]) -> Vec<OperationId> {
        events
            .iter()
            .map(|event| match *event {
                StudyEvent::StudyCreated { operation, .. }
                | StudyEvent::StudyLoaded { operation, .. }
                | StudyEvent::OptimizationStarted { operation, .. }
                | StudyEvent::OptimizationFinished { operation, .. }
                | StudyEvent::TrialStateChanged { operation, .. }
                | StudyEvent::TrialAbandoned { operation, .. } => operation,
            })
            .collect()
    }

    #[test]
    fn every_event_of_one_trial_lifecycle_carries_the_same_operation_id() {
        let (study, events) = observed("one-trial-one-operation", 2);
        events.lock().unwrap().clear();

        let ctx = study.ask().unwrap().expect("a fresh trial");
        let first_trial = ctx.meta().id;
        study.tell(ctx, 0.5.into()).unwrap();
        let ctx = study.ask().unwrap().expect("a second fresh trial");
        let second_trial = ctx.meta().id;
        study.tell(ctx, 0.25.into()).unwrap();

        let events = events.lock().unwrap();
        let ids = |target| {
            events
                .iter()
                .filter_map(|event| match *event {
                    StudyEvent::TrialStateChanged {
                        trial, operation, ..
                    } if trial == target => Some(operation),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };

        let first = ids(first_trial);
        assert_eq!(first.len(), 2, "a trial reports its start and its terminal");
        assert!(!first[0].is_none(), "an owned lifecycle is correlated");
        assert_eq!(
            first[0], first[1],
            "the ask that starts a trial and the tell that ends it are one operation"
        );

        let second = ids(second_trial);
        assert_eq!(second.len(), 2);
        assert_eq!(second[0], second[1]);
        assert_ne!(
            first[0], second[0],
            "two lifecycles are two operations, or the correlation means nothing"
        );
    }

    #[test]
    fn a_resumed_trial_starts_a_new_operation_and_keeps_it_to_its_terminal_event() {
        let (study, events) = observed("resume-operation", 2);
        events.lock().unwrap().clear();

        let ctx = study.ask().unwrap().expect("a fresh trial");
        let paused = ctx.meta().id;
        study.tell_paused(ctx).unwrap();
        study.resume_command(paused).unwrap();
        let ctx = study.try_resume(0).unwrap().expect("a resumed trial");
        study.tell(ctx, 0.5.into()).unwrap();

        let events = events.lock().unwrap();
        let ids: Vec<OperationId> = events
            .iter()
            .filter_map(|event| match *event {
                StudyEvent::TrialStateChanged {
                    trial, operation, ..
                } if trial == paused => Some(operation),
                _ => None,
            })
            .collect();
        assert_eq!(ids.len(), 4, "start, pause, wake, terminal");
        assert_eq!(ids[0], ids[1], "the run up to the pause is one operation");
        assert_eq!(ids[2], ids[3], "the woken run is one operation");
        assert_ne!(
            ids[0], ids[2],
            "a pause closes the span; the resume opens a new one"
        );
    }

    #[test]
    fn the_start_and_finish_of_one_optimize_run_share_an_operation_id() {
        let (study, events) = observed("run-operation", 2);
        study
            .optimize(|_: &mut TrialCtx<'_>| Ok(1.0.into()))
            .unwrap();
        let first_run = {
            let events = events.lock().unwrap();
            let started = events
                .iter()
                .find_map(|event| match *event {
                    StudyEvent::OptimizationStarted { operation, .. } => Some(operation),
                    _ => None,
                })
                .expect("the run started");
            let finished = events
                .iter()
                .find_map(|event| match *event {
                    StudyEvent::OptimizationFinished { operation, .. } => Some(operation),
                    _ => None,
                })
                .expect("the run finished");
            assert_eq!(started, finished, "one run is one operation");
            assert!(!started.is_none());
            started
        };

        events.lock().unwrap().clear();
        study
            .optimize(|_: &mut TrialCtx<'_>| Ok(1.0.into()))
            .unwrap();
        let events = events.lock().unwrap();
        let second_run = operations(&events)[0];
        assert_ne!(first_run, second_run, "a second run is a second operation");
    }

    #[test]
    fn the_study_open_events_carry_their_own_operation_ids() {
        let (study, events) = observed("open-operation", 1);
        let created = operations(&events.lock().unwrap())[0];
        assert!(!created.is_none(), "creating a study is an operation");

        let storage = Arc::clone(&study.storage);
        let reloaded_events = Arc::new(Mutex::new(Vec::new()));
        let collected = Arc::clone(&reloaded_events);
        let _reloaded = Study::builder()
            .storage(storage)
            .clock(Arc::new(ManualClock::new(0)))
            .observer(Arc::new(move |event: &StudyEvent| {
                collected.lock().unwrap().push(*event);
            }))
            .load(study.id())
            .unwrap();

        let loaded = operations(&reloaded_events.lock().unwrap())[0];
        assert_ne!(created, loaded, "create and load are separate operations");
    }

    /// Counts the study lifecycle events a subscriber actually receives.
    #[derive(Debug, Default)]
    struct CountingSubscriber {
        /// Events seen on the study target.
        seen: Arc<AtomicUsize>,
    }

    impl tracing::Subscriber for CountingSubscriber {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == "atune_core::study"
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, _event: &tracing::Event<'_>) {
            self.seen.fetch_add(1, Ordering::Relaxed);
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// Runs a fixed study and returns everything a caller can see of it.
    fn run(name: &str) -> (usize, Vec<f64>) {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(4))
            .create(StudyConfig::new(name).with_seed(7))
            .unwrap();
        study
            .optimize(|ctx: &mut TrialCtx<'_>| {
                let dist = crate::space::Distribution::float(0.0, 1.0)?;
                let x = ctx.suggest("x", &dist)?.as_f64().unwrap();
                Ok(x.into())
            })
            .unwrap();
        let drawn = study
            .view()
            .unwrap()
            .all()
            .map(|trial| trial.params.get("x").unwrap().as_f64().unwrap())
            .collect();
        (study.trial_count().unwrap(), drawn)
    }

    #[test]
    fn installing_a_subscriber_changes_nothing_a_caller_can_observe() {
        let dark = run("telemetry-off");

        let seen = Arc::new(AtomicUsize::new(0));
        let subscriber = CountingSubscriber {
            seen: Arc::clone(&seen),
        };
        let lit = tracing::subscriber::with_default(subscriber, || run("telemetry-on"));

        assert!(
            seen.load(Ordering::Relaxed) > 0,
            "the subscriber really was installed, so the comparison means something"
        );
        assert_eq!(
            dark, lit,
            "telemetry is observation only: the same seed produces the same study either way"
        );
    }
}
