//! The study handle: ask/tell, budgets, retries and `optimize`.
//!
//! [`Study`] binds the four seams together and is the only place in the crate
//! that drives them. Everything it offers is ask/tell underneath
//! [`optimize`](Study::optimize) is a
//! convenience loop over [`ask`](Study::ask) and [`tell`](Study::tell), which
//! is what keeps in-process threads, CLI workers and (later) remote workers on
//! one code path.
// Design provenance:
// the execution model, the storage seam and the trial lifecycle —
// `docs/extending/objective-and-executor.md`, `docs/concepts/storage.md`, `docs/concepts/study-and-trial.md`;
// the determinism contract — `docs/concepts/determinism.md`.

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
use crate::space::{Assignment, Distribution, ParamValue, SpacePolicy, SpaceSchema};
use crate::storage::outbox::REPLACEMENT_STATE;
use crate::storage::trial_state::TrialStateSpec;
use crate::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, FencedMutation, FinalizationAcquireRequest,
    FinalizationIntent, FinalizedStateRequest, OutboxAdvanceRequest, OutboxEffect,
    OutboxEffectCompletion, OutboxEffectIntent, OutboxKey, OutboxPhase, ReplacementOutcome,
    ReplacementSpec, ReservationOutcome, ReserveAndCreateRequest, Scope, Storage, TerminalOutcome,
    TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
};
use crate::study::finalization::{Finalization, FinalizationLease, FinalizationRuntime};
use crate::study::ledger::{charge_base, trained};
use crate::study::lineage::LINEAGE_STATE;
use crate::study::observer::{StudyEvent, StudyObserver, emit as emit_event};
use crate::study::runtime::{LeaseGuard, TrialRuntime, WriteScope, sole_value};
use crate::study::{Budget, StudyConfig, StudySnapshot, StudyView};
use crate::telemetry::OperationId;
use crate::trial::{FrozenTrial, TrialDelta, TrialMeta, TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

mod builder;
mod fan;
mod fidelity;
mod fork;
mod growth;
mod lease;
mod optimize;
mod reevaluation;
mod retry;
mod terminal;

pub use builder::StudyBuilder;
use fidelity::CachedView;
use growth::GrowthCache;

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
/// — exactly the allocation sized by an unbounded input that library paths must
/// not make. The vector still grows past this cap to hold every replicate as
/// the loop fills it (each element is one real, expensive evaluation); the cap
/// only bounds the up-front hint, so realistic counts (a handful of seeds) are
/// unaffected.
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
#[derive(Debug, Clone, Copy, PartialEq)]
struct PendingReplacement {
    reservation: TrialReservation,
    attempt: u32,
    retry_of: Option<TrialId>,
    /// The donor and mode of a restart replacement.
    restart: Option<crate::storage::ReplacementRestart>,
}

/// Internal result of storage-authoritative trial reservation.
#[expect(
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
    /// nothing was re-evaluated or every candidate was ineligible. Ranking is
    /// feasibility-first on the componentwise worst of each candidate's
    /// test-replicate constraints (stored on the fan's `test` rows), then by
    /// test value; an exact tie keeps the earlier tune-ranked entry.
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
    view: Mutex<CachedView>,
    /// The growth state: the on-demand per-parameter policy reads, memoised,
    /// and the replayed growth cache — a sibling of [`view`](Study::view)
    /// under the same one-lock-per-decision-point discipline.
    growth: Mutex<GrowthCache>,
    /// Trials waiting to be created, with the attempt number each carries.
    queue: Arc<Mutex<VecDeque<Queued>>>,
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
    /// Local admission for shared sampler/scheduler seams and finalization.
    finalization: Arc<FinalizationRuntime>,
    /// This handle's cooperative stop flag, checked first by every `ask`.
    stop: super::StopHandle,
    /// The objective value that ends this handle's search once a feasible
    /// best trial reaches it.
    target: Option<f64>,
    /// The resource steps at which a multi-seed fan synchronizes its
    /// replicates, ascending and distinct; empty for a sequential fan.
    fan_sync: Vec<u64>,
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
            .field("target", &self.target)
            .field("fan_sync", &self.fan_sync)
            .finish_non_exhaustive()
    }
}

impl Study {
    /// Local source files protected from export replacement.
    ///
    /// See [`Storage::backing_paths`] for the unknown-provenance contract.
    #[must_use]
    pub fn backing_paths(&self) -> Option<Vec<std::path::PathBuf>> {
        self.storage.backing_paths()
    }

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
    /// Set by [`StudyBuilder::worker`], and stamped onto
    /// [`FrozenTrial::worker`](crate::trial::FrozenTrial::worker) by every lease
    /// this handle claims.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// Emits one committed lifecycle event to tracing and the injected
    /// observer, if any.
    fn emit(&self, event: StudyEvent) {
        self.finalization
            .with_user_callback(|| emit_event(self.observer.as_deref(), event));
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

    /// Runs one sampler/scheduler seam call under local finalization admission.
    ///
    /// Admission waits through non-callback finalization bookkeeping and
    /// returns typed backpressure while a finalization callback is running.
    /// The coordinator mutex is released before the seam callback starts, so
    /// callback-triggered reentry and callback-joined workers cannot deadlock.
    pub(super) fn seam_call<T>(&self, callback: impl FnOnce() -> Result<T>) -> Result<T> {
        let _guard = self.finalization.enter_seam_wait()?;
        callback()
    }

    /// Holds seam admission across the storage and sampler portions of
    /// [`ask`](Self::ask). This prevents a finalizer from starting between an
    /// ask's reservation and its sampler callback; callback-spawned workers
    /// still receive immediate typed backpressure before reserving work.
    pub(super) fn enter_seam_scope(&self) -> Result<crate::study::finalization::SeamCall<'_>> {
        self.finalization.enter_seam_wait()
    }

    /// Starts exclusive local finalization admission.
    pub(super) fn enter_finalization(&self) -> Result<FinalizationLease<'_>> {
        let local = self.finalization.enter_finalization()?;
        let lifecycle = self.lifecycle()?;
        let token = lifecycle.acquire_finalization(FinalizationAcquireRequest::new(self.id))?;
        FinalizationLease::start(local, Arc::clone(&self.storage), token)
    }

    /// The one admission decision every terminal entry point makes.
    ///
    /// `Some` owns local and durable finalization for the full callback and
    /// outbox pipeline. `None` means admission met backpressure — another
    /// worker of this handle is inside a sampler/scheduler call or drains
    /// finalization, or another handle holds the study's durable claim — and
    /// waiting could deadlock a callback that re-enters this handle. The
    /// caller then commits its terminal state without seam effects, fenced by
    /// the trial owner token, and leaves callbacks and outbox effects to the
    /// active drainer or a later recovery.
    pub(super) fn admit_or_state_free(&self) -> Result<Option<FinalizationLease<'_>>> {
        match self.enter_finalization() {
            Ok(admission) => Ok(Some(admission)),
            Err(Error::Backpressure(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Starts recovery admission after proving any held durable claim stayed
    /// unchanged for the local recovery grace period.
    pub(super) fn enter_finalization_for_recovery(&self) -> Result<FinalizationLease<'_>> {
        let local = self.finalization.enter_finalization()?;
        self.start_finalization_recovery(local)
    }

    fn start_finalization_recovery<'a>(
        &'a self,
        local: Finalization<'a>,
    ) -> Result<FinalizationLease<'a>> {
        let lifecycle = self.lifecycle()?;
        let token =
            crate::study::finalization::acquire_finalization_for_recovery(lifecycle, self.id)?;
        FinalizationLease::start(local, Arc::clone(&self.storage), token)
    }

    /// Tries to start recovery after a state-free terminal commit. Local
    /// contention is a normal handoff to another same-handle drainer and is
    /// reported as `None`; durable ownership contention remains a typed error
    /// so another handle or process cannot be mistaken for a successful drain.
    pub(super) fn try_enter_finalization_for_recovery(
        &self,
    ) -> Result<Option<FinalizationLease<'_>>> {
        let local = match self.finalization.enter_finalization() {
            Ok(local) => local,
            Err(Error::Backpressure(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok(Some(self.start_finalization_recovery(local)?))
    }

    /// Requests that the currently active finalization drainer rescan durable
    /// outboxes before it releases local admission. Returns `true` when the
    /// request was accepted by an active drainer; callers must recover
    /// independently when it already released local admission.
    pub(super) fn request_finalization_rescan(&self) -> Result<bool> {
        self.finalization.request_rescan_if_active()
    }

    /// Whether an ordinary sampler or scheduler callback is in flight.
    pub(super) fn seam_calls_in_flight(&self) -> Result<bool> {
        self.finalization.has_seam_calls()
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
    /// kill. When the sampler
    /// [`reads_constraints`](crate::sampler::Sampler::reads_constraints), each
    /// newly synced completed or pruned trial also carries its recorded
    /// constraint values.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study vanished from storage;
    /// [`Error::Storage`] on a backend fault or a poisoned internal lock.
    pub fn view(&self) -> Result<StudyView> {
        let mut guard = self.lock_view()?;
        let (mut deltas, cursor) = self.storage.sync(self.id, guard.view.cursor())?;
        if self.sampler.reads_constraints() {
            attach_finished_constraints(self.storage.as_ref(), self.id, &mut deltas)?;
        }
        guard.apply(deltas, cursor)?;
        Ok(guard.view.clone())
    }

    /// A canonical hydrated observation of the study.
    ///
    /// Constraints, replicate fans, space policies, and pending terminal
    /// finalizations are read with the trials through one storage snapshot
    /// request. Built-in backends provide one read epoch; compatible custom
    /// backends expose [`crate::storage::SnapshotConsistency::BestEffort`]
    /// through the returned snapshot instead of making an atomicity claim.
    /// Samplers and schedulers continue to use the lighter raw [`view`](Self::view).
    ///
    /// # Errors
    ///
    /// A storage read or side-state decoding error.
    pub fn snapshot(&self) -> Result<StudySnapshot> {
        StudySnapshot::read(self.storage.as_ref(), self.id, &self.config)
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
    /// A **reporting** call through one storage snapshot request. It is not a
    /// per-suggest path.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus [`Error::Storage`] if a constraint blob
    /// cannot be decoded.
    pub fn best_trial(&self) -> Result<Option<FrozenTrial>> {
        Ok(self.snapshot()?.best_trial().cloned())
    }

    /// This handle's cooperative stop flag; see [`StopHandle`](super::StopHandle).
    ///
    /// Every clone shares the flag, so an objective, a signal handler or a
    /// monitoring thread can stop the search while
    /// [`optimize`](Study::optimize) runs.
    #[must_use]
    pub fn stop_handle(&self) -> super::StopHandle {
        self.stop.clone()
    }

    /// Whether this handle's [`target_value`](StudyBuilder::target_value) is
    /// met by a feasible best trial.
    fn target_reached(&self) -> Result<bool> {
        let Some(target) = self.target else {
            return Ok(false);
        };
        let [direction] = *self.config.directions() else {
            return Ok(false);
        };
        let snapshot = self.snapshot()?;
        Ok(snapshot.best_trial().is_some_and(|best| {
            best.declared_constraints()
                .is_none_or(crate::pareto::is_feasible)
                && best
                    .single_objective_value()
                    .is_some_and(|value| !value.is_nan() && !direction.is_better(target, value))
        }))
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

    /// Where a trial starting from `trial`'s checkpoints starts: the
    /// trial-level latest `(step, reference)`, and each fan replicate's own
    /// latest, from one read.
    ///
    /// The replicate map is empty unless `trial` recorded references inside a
    /// multi-seed fan; a replicate without an entry starts from the trial-level
    /// pair.
    ///
    /// # Errors
    ///
    /// As [`trial_checkpoints`](Study::trial_checkpoints).
    pub(crate) fn checkpoint_origin(&self, trial: TrialId) -> Result<CheckpointOrigin> {
        let Some(checkpoints) = self.trial_checkpoints(trial)? else {
            return Ok((None, BTreeMap::new()));
        };
        let latest = checkpoints
            .latest()
            .map(|(step, reference)| (step, reference.to_owned()));
        let replicates = checkpoints
            .replicates
            .keys()
            .filter_map(|&replicate| {
                checkpoints
                    .latest_for(replicate)
                    .map(|(step, reference)| (replicate, (step, reference.to_owned())))
            })
            .collect();
        Ok((latest, replicates))
    }

    /// The constraint values a trial recorded, if it recorded any.
    ///
    /// **`≤ 0` is satisfied, `> 0` is violated**
    /// ([`pareto::constraint`](crate::pareto::constraint)). `Ok(None)` when the
    /// trial declared none. Calling
    /// [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)
    /// with an empty list is also undeclared: it is a no-op and creates no
    /// canonical state. An undeclared trial is distinct from a declared trial
    /// whose values are all satisfied.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn trial_constraints(&self, trial: TrialId) -> Result<Option<Vec<f64>>> {
        Ok(CONSTRAINT_STATE
            .read::<TrialConstraints>(self.storage.as_ref(), self.id, trial)?
            .and_then(|constraints| (!constraints.values.is_empty()).then_some(constraints.values)))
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
    /// This is a **reporting** call through one storage snapshot request, not a
    /// hot path. Ranking itself is `O(M·N²)`.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus [`Error::Storage`] if a constraint blob
    /// cannot be decoded.
    pub fn pareto_front(&self) -> Result<Vec<FrozenTrial>> {
        Ok(self
            .snapshot()?
            .pareto_front()
            .into_iter()
            .cloned()
            .collect())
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
        Ok(self.snapshot()?.nadir_point())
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
        self.snapshot()?.hypervolume(reference)
    }

    /// The study's fork genealogy — the population tree a forking scheduler
    /// (such as [`Pbt`](crate::scheduler::Pbt)) builds.
    ///
    /// Reads one hydrated snapshot and reconstructs, per trial, its parent and
    /// the recovered explore perturbation (the parameter difference from its
    /// parent).
    /// This is the inspectable lineage the design calls the headline PBT
    /// artifact and the tree the GUI renders ([read the
    /// genealogy](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)); the pure
    /// reconstruction is [`fork_lineage`](crate::study::fork_lineage). Entries are
    /// in trial-number order, so the answer does not depend on completion order.
    ///
    /// # Errors
    ///
    /// As [`snapshot`](Study::snapshot).
    pub fn lineage(&self) -> Result<Vec<crate::study::LineageEntry>> {
        Ok(self.snapshot()?.lineage())
    }

    /// The schedule that produced `leaf`, as a versioned [`Recipe`](crate::study::Recipe).
    ///
    /// Reads one hydrated snapshot and walks from `leaf` back through each
    /// trial's `atune.lineage` record while it inherited a checkpoint: the
    /// segments run from the start of the leaf's training (a root, a fresh
    /// restart, or a child that started without a checkpoint) to the leaf,
    /// each with its full typed configuration, the step range it trained, and
    /// the fork or restart event that began it.
    /// [`Recipe::to_json`](crate::study::Recipe::to_json) is the
    /// deterministic `atune.recipe` version-1 export.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if `leaf` is not in the study; [`Error::Lineage`]
    /// naming the trial when a trial on the path is a fork without an
    /// `atune.lineage` record (written before the record existed) or names a
    /// donor the study does not contain — nothing is inferred from reports;
    /// otherwise as [`snapshot`](Study::snapshot).
    pub fn recipe(&self, leaf: TrialId) -> Result<crate::study::Recipe> {
        self.snapshot()?.recipe(leaf)
    }

    /// The study's [`ResourceLedger`](crate::study::ResourceLedger): per
    /// trial, the resource it was charged for, the resource its lineage
    /// represents, its training age since initialization or the last restart,
    /// and each stored evaluation stage's replicate count, plus the study
    /// total — the fidelity the budget gate has charged.
    ///
    /// # Errors
    ///
    /// As [`snapshot`](Study::snapshot).
    pub fn resource_ledger(&self) -> Result<crate::study::ResourceLedger> {
        Ok(self.snapshot()?.resource_ledger())
    }

    /// Locks the view, reporting poisoning as a storage fault.
    fn lock_view(&self) -> Result<std::sync::MutexGuard<'_, CachedView>> {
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
        .unwrap_or_else(|payload| Err(Error::objective(ObjectivePanic(describe_panic(&*payload)))))
}

/// Runs the objective. A panic cannot be caught in this configuration.
#[cfg(not(feature = "system"))]
fn evaluate(objective: &dyn Objective, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    objective.evaluate(ctx)
}

/// The message of a caught panic, when it has one.
#[cfg(feature = "system")]
fn describe_panic(payload: &(dyn core::any::Any + Send)) -> String {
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

impl Study {
    /// The fidelity this study has consumed, in its declared
    /// [`ResourceUnit`](crate::study::ResourceUnit): the view's tally, which
    /// charges the trials synced since the last call and reads each reporting
    /// trial's `atune.lineage` record once.
    ///
    /// The tally is exact for the locked view. Another sync since ask's
    /// clone can only increase it: bases are fixed, highest steps only grow,
    /// and trials are never removed. A newer tally can stop asking earlier
    /// but can never undercharge the snapshot used by the budget check.
    fn fidelity_used(&self) -> Result<u64> {
        self.lock_view()?
            .fidelity_used(|trial| read_fork_base(self.storage.as_ref(), self.id, trial))
    }

    /// `trial`'s fidelity charge base ([`charge_base`]), read from its
    /// `atune.lineage` record. The record is written once, at the claim, so
    /// the base is cached.
    fn fork_base(&self, trial: TrialId) -> Result<u64> {
        self.lock_view()?.fork_base(trial, |trial| {
            read_fork_base(self.storage.as_ref(), self.id, trial)
        })
    }
}

fn read_fork_base(storage: &dyn Storage, study: StudyId, trial: TrialId) -> Result<u64> {
    let origin = LINEAGE_STATE.read::<crate::study::ForkOrigin>(storage, study, trial)?;
    Ok(charge_base(origin.as_ref()))
}

/// The fidelity a study has consumed, in its declared
/// [`ResourceUnit`](crate::study::ResourceUnit).
///
/// Each trial is charged its highest reported step less its charge base,
/// which is what "fidelity units spent on this configuration" means for a run
/// that reports monotonically. The base is the step of the checkpoint a fork
/// or shrink-and-perturb child started from, so a fork's inherited prefix is
/// charged once, to the trial that trained it; it is `0` for a fresh restart,
/// a child that started without a checkpoint, and a trial without an
/// `atune.lineage` record, which are charged as before. Saturating, because a
/// budget must never wrap. The [resource ledger](crate::study::ResourceLedger)
/// charges each trial through the same [`trained`] rule, so its total is this
/// sum.
#[cfg(test)]
pub(in crate::study) fn fidelity_used(view: &StudyView, base_of: impl Fn(TrialId) -> u64) -> u64 {
    view.all()
        .map(|trial| trained(trial, base_of(trial.id)))
        .fold(0_u64, u64::saturating_add)
}

/// A checkpoint source's trial-level latest `(step, reference)` and each fan
/// replicate's own latest ([`Study::checkpoint_origin`]).
pub(crate) type CheckpointOrigin = (Option<(u64, String)>, BTreeMap<u32, (u64, String)>);

/// Copies each completed or pruned delta's recorded constraint values onto it.
///
/// The ask-time hydration a [`Sampler::reads_constraints`] sampler opts into.
/// A finished trial's constraints are immutable, so hydrating each delta once,
/// as it is synced, keeps the handle's cached view hydrated without re-reading
/// trials it already holds. Running trials have no settled values yet and
/// failed ones carry no objective, so neither is read.
fn attach_finished_constraints(
    storage: &dyn Storage,
    study: StudyId,
    deltas: &mut [TrialDelta],
) -> Result<()> {
    for delta in deltas {
        let trial = &mut delta.trial;
        if !matches!(trial.state, TrialState::Complete | TrialState::Pruned) {
            continue;
        }
        if let Some(recorded) =
            CONSTRAINT_STATE.read::<TrialConstraints>(storage, study, trial.id)?
        {
            trial.constraints = recorded.values;
        }
    }
    Ok(())
}

#[cfg(test)]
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

        fn observe_finalization(
            &self,
            study: StudyId,
        ) -> Result<crate::storage::FinalizationObservation> {
            TrialLifecycleStorage::observe_finalization(&self.inner, study)
        }

        fn acquire_finalization(
            &self,
            request: crate::storage::FinalizationAcquireRequest,
        ) -> Result<crate::storage::FinalizationToken> {
            TrialLifecycleStorage::acquire_finalization(&self.inner, request)
        }

        fn renew_finalization(
            &self,
            token: crate::storage::FinalizationToken,
        ) -> Result<crate::storage::FinalizationObservation> {
            TrialLifecycleStorage::renew_finalization(&self.inner, token)
        }

        fn release_finalization(&self, token: crate::storage::FinalizationToken) -> Result<()> {
            TrialLifecycleStorage::release_finalization(&self.inner, token)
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

        fn terminal_with_intent_owned(
            &self,
            owner: crate::storage::FinalizationToken,
            request: TerminalRequest,
            intent: crate::storage::FinalizationIntent,
        ) -> Result<crate::storage::OutboxKey> {
            TrialLifecycleStorage::terminal_with_intent_owned(&self.inner, owner, request, intent)
        }

        fn advance_outbox(
            &self,
            request: crate::storage::OutboxAdvanceRequest,
        ) -> Result<crate::storage::OutboxPhase> {
            TrialLifecycleStorage::advance_outbox(&self.inner, request)
        }

        fn mutate_owned(
            &self,
            owner: crate::storage::FinalizationToken,
            request: FencedMutationRequest,
        ) -> Result<()> {
            TrialLifecycleStorage::mutate_owned(&self.inner, owner, request)
        }

        fn advance_outbox_owned(
            &self,
            owner: crate::storage::FinalizationToken,
            request: crate::storage::OutboxAdvanceRequest,
            operation: crate::OperationId,
        ) -> Result<crate::storage::OutboxPhase> {
            TrialLifecycleStorage::advance_outbox_owned(&self.inner, owner, request, operation)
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
        study.ask().expect_err("the injected fault must surface");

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
            .storage(Arc::<MemStorage>::clone(&storage))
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
                | StudyEvent::TrialAbandoned { operation, .. }
                | StudyEvent::SpaceGrowthDecided { operation, .. } => operation,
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
        /// How many times `enabled` was consulted at all, on any target.
        ///
        /// Not part of any claim — it exists so that a failure of the
        /// `seen > 0` guard below carries the one fact that separates its two
        /// possible causes. `asked == 0` means this subscriber was never
        /// consulted, so the events went somewhere else (another thread, or a
        /// dispatcher that got there first); `asked > 0` means it was consulted
        /// and answered, and the study emitted nothing on its target. The two
        /// need entirely different investigations, and the first time this
        /// assertion fired in the wild it said neither.
        asked: Arc<AtomicUsize>,
    }

    impl tracing::Subscriber for CountingSubscriber {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            self.asked.fetch_add(1, Ordering::Relaxed);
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

    /// Raises the process-global `tracing` state once, so a *scoped* subscriber
    /// can be heard at all.
    ///
    /// `tracing`'s macros consult the global max-level filter and the cached
    /// per-callsite `Interest` before they consult any subscriber, and both are
    /// derived from the **global** default — which, with only
    /// `with_default` in play, is `NoSubscriber`. A permissive global default
    /// installed once puts those two gates in a state where the scoped
    /// subscribers this module relies on are actually asked.
    fn open_the_global_gates() {
        struct Permissive;
        impl tracing::Subscriber for Permissive {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, _event: &tracing::Event<'_>) {}
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            // Err means another test won the race and set one first, which is
            // just as good: what matters is that *a* global default exists.
            let _ = tracing::subscriber::set_global_default(Permissive);
        });
    }

    /// # Why this test opens the global gates first
    ///
    /// The `seen > 0` guard below used to fail intermittently, and the hunt for
    /// why is worth keeping, because the two obvious answers were both wrong.
    ///
    /// It is a meta-check: the real claim is the `assert_eq!` under it, and that
    /// never failed. Nothing about the study was ever wrong when it fired —
    /// `dark_trials` and `lit_trials` were both 4 on every occurrence.
    ///
    /// **Reproduction.** Rare under default features: 1 failure in 11 full
    /// `--workspace` runs, and 0 in 75 targeted runs of this binary — idle,
    /// under saturating CPU load, and under `--all-features`. Reliable under
    /// `--no-default-features`, at roughly 3 in 20: that build has a different
    /// test set, so a different test wins the race to touch these callsites
    /// first, which is itself evidence about the mechanism.
    ///
    /// **What [`CountingSubscriber::asked`] established.** It counts every
    /// consultation of `enabled`, on any target. On every observed failure it
    /// was `0` — the events were not being filtered out by target, they were
    /// not reaching a dispatcher at all. `tracing`'s macros consult the global
    /// max-level filter and the cached per-callsite `Interest` *before* any
    /// subscriber, and both are process-wide state derived from the **global**
    /// default, which `with_default` — a scoped dispatcher — does not set.
    ///
    /// **Two hypotheses, measured and rejected.**
    ///
    /// 1. A sibling test's target-filtered subscriber
    ///    (`telemetry::tests::Capture` or `study::loop_tests::telemetry::Seen`, which both
    ///    answer `false` for `atune_core::study`) poisoning the interest cache
    ///    with `Interest::never()`. Installing exactly such a subscriber over a
    ///    full `run()` first, then this one, still saw events.
    /// 2. `tracing::callsite::rebuild_interest_cache()` inside the closure — the
    ///    API that exists for this. It made things *worse*: 8 failures in 40
    ///    against a 3-in-20 baseline, with `asked` then reading 1 or 2. The
    ///    rebuild consults this subscriber for a callsite or two and the study's
    ///    own events still do not, which is what recomputing the global max
    ///    level from `NoSubscriber` would look like.
    ///
    /// [`open_the_global_gates`] is what the evidence pointed at instead, and it
    /// holds: **0 failures in 80** consecutive `--no-default-features` runs
    /// where about twelve were expected, plus 15 clean default-feature runs.
    /// `asked` stays, because it is the field that turned "sometimes red" into a
    /// diagnosis.
    ///
    /// The same mechanism, and the same fix, reached `crates/atune/tests/
    /// remote_telemetry.rs` afterwards: a *scoped* capture in a fresh process
    /// is inaudible until something raises those gates, which there made the
    /// first test of that binary fail 10 runs out of 10 under
    /// `--test-threads=1`. The helper cannot be shared — they are different
    /// binaries — so it is written out twice, deliberately.
    #[test]
    fn installing_a_subscriber_changes_nothing_a_caller_can_observe() {
        open_the_global_gates();
        let dark = run("telemetry-off");

        let seen = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let subscriber = CountingSubscriber {
            seen: Arc::clone(&seen),
            asked: Arc::clone(&asked),
        };
        let lit = tracing::subscriber::with_default(subscriber, || run("telemetry-on"));

        assert!(
            seen.load(Ordering::Relaxed) > 0,
            "the subscriber really was installed, so the comparison means something \
             [DIAG asked={} thread={:?} dark_trials={} lit_trials={}]",
            asked.load(Ordering::Relaxed),
            std::thread::current().id(),
            dark.0,
            lit.0
        );
        assert_eq!(
            dark, lit,
            "telemetry is observation only: the same seed produces the same study either way"
        );
    }
}

#[cfg(test)]
mod shared_queue_tests {
    use super::Study;
    use crate::clock::ManualClock;
    use crate::error::Error;
    use crate::space::{Assignment, Distribution, ParamValue};
    use crate::storage::MemStorage;
    use crate::study::StudyConfig;
    use crate::trial::TrialTemplate;
    use std::sync::Arc;

    #[test]
    fn a_loaded_handle_shares_the_source_queue_in_fifo_order() {
        let storage: Arc<dyn crate::storage::Storage> = Arc::new(MemStorage::new());
        let source = Study::builder()
            .storage(Arc::clone(&storage))
            .clock(Arc::new(ManualClock::new(0)))
            .create(StudyConfig::new("shared-queue"))
            .unwrap();

        for value in [0.125, 0.875] {
            let mut fixed = Assignment::new();
            fixed.insert("x".to_owned(), ParamValue::F64(value));
            source.enqueue(TrialTemplate::fixed(fixed)).unwrap();
        }

        let loaded = Study::builder()
            .storage(Arc::clone(&storage))
            .share_queue_from(&source)
            .load(source.id())
            .unwrap();
        assert!(
            Arc::ptr_eq(&source.queue, &loaded.queue),
            "compatible loaded handles must share one queue"
        );

        let mut values = Vec::new();
        while let Some(mut ctx) = loaded.ask().unwrap() {
            let value = ctx
                .suggest("x", &Distribution::float(0.0, 1.0).unwrap())
                .unwrap()
                .as_f64()
                .unwrap();
            loaded.tell(ctx, 0.0.into()).unwrap();
            values.push(value);
            if values.len() == 2 {
                break;
            }
        }
        assert_eq!(values, [0.125, 0.875]);
    }

    #[test]
    fn sharing_rejects_create_and_incompatible_load_before_use() {
        let source_storage: Arc<dyn crate::storage::Storage> = Arc::new(MemStorage::new());
        let source = Study::builder()
            .storage(Arc::clone(&source_storage))
            .clock(Arc::new(ManualClock::new(0)))
            .create(StudyConfig::new("shared-queue-reject"))
            .unwrap();

        assert!(matches!(
            Study::builder()
                .share_queue_from(&source)
                .create(StudyConfig::new("must-not-create")),
            Err(Error::Conflict(_))
        ));
        assert!(matches!(
            Study::builder()
                .share_finalization_runtime_from(&source)
                .create(StudyConfig::new("must-not-create-runtime")),
            Err(Error::Conflict(_))
        ));

        let other = Study::builder()
            .storage(Arc::clone(&source_storage))
            .clock(Arc::new(ManualClock::new(0)))
            .create(StudyConfig::new("other"))
            .unwrap();
        assert!(matches!(
            Study::builder().share_queue_from(&source).load(other.id()),
            Err(Error::Conflict(_))
        ));
        assert!(matches!(
            Study::builder()
                .share_finalization_runtime_from(&source)
                .load(other.id()),
            Err(Error::Conflict(_))
        ));
        assert!(matches!(
            Study::builder()
                .share_queue_from(&source)
                .storage(Arc::new(MemStorage::new()))
                .load(source.id()),
            Err(Error::Conflict(_))
        ));
        assert!(matches!(
            Study::builder()
                .share_finalization_runtime_from(&source)
                .storage(Arc::new(MemStorage::new()))
                .load(source.id()),
            Err(Error::Conflict(_))
        ));
    }
}
