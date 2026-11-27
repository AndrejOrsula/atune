//! The primary study handle type and its stored coordination state.

use super::{
    Arc, AtomicU64, BTreeMap, Budget, CachedView, Clock, FinalizationRuntime, GrowthCache, Mutex,
    OperationId, PendingReplacement, Queued, RetryPolicy, Sampler, Scheduler, SeedProtocol,
    StudyConfig, StudyId, StudyObserver, TrialId, VecDeque, WorkerId,
};
use crate::storage::Storage;
use crate::study::StopHandle;
use crate::study::runtime::Renewals;
use std::sync::atomic::AtomicBool;

/// A handle for running and inspecting a study.
///
/// Each handle represents one worker. Multiple handles can run the same study
/// through shared storage, across threads, processes, or machines. They
/// coordinate through storage ([several workers, one
/// study](https://andrejorsula.github.io/atune/latest/concepts/storage/)).
///
/// ```
/// use atune_core::clock::ManualClock;
/// use atune_core::space::Scale;
/// use atune_core::study::{Budget, Study, StudyConfig};
/// use std::sync::Arc;
///
/// let study = Study::builder()
///     .clock(Arc::new(ManualClock::new(0)))
///     .budget(Budget::new_with_trials(16))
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
    pub(super) id: StudyId,
    pub(super) config: StudyConfig,
    pub(super) storage: Arc<dyn Storage>,
    pub(super) sampler: Arc<dyn Sampler>,
    pub(super) scheduler: Arc<dyn Scheduler>,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) observer: Option<Arc<dyn StudyObserver>>,
    pub(super) worker: WorkerId,
    pub(super) budget: Budget,
    pub(super) parallelism: usize,
    pub(super) retry: RetryPolicy,
    /// The multi-seed protocol, single-seed (no fan) by default.
    ///
    /// Derived from [`config`](Self::config) at assembly and never set from any
    /// other source: the [`StudyConfig`] is the one persisted home of the
    /// protocol, so a resumed study evaluates its trials under the *stored*
    /// protocol, not one the resuming caller happened to pass.
    pub(super) protocol: SeedProtocol,
    /// The incrementally maintained snapshot; one sync per decision point.
    pub(super) view: Mutex<CachedView>,
    /// The growth state: the on-demand per-parameter policy reads, memoised,
    /// and the replayed growth cache — a sibling of [`view`](Study::view)
    /// under the same one-lock-per-decision-point discipline.
    pub(super) growth: Mutex<GrowthCache>,
    /// Trials waiting to be created, with the attempt number each carries.
    pub(super) queue: Arc<Mutex<VecDeque<Queued>>>,
    /// Retry/fork records already durably created by an outbox effect and
    /// waiting for this handle to claim them.
    pub(super) replacements: Mutex<VecDeque<PendingReplacement>>,
    /// Paused trials a scheduler has asked to wake, via
    /// [`Command::ResumeTrial`](crate::scheduler::Command::ResumeTrial).
    ///
    /// [`ask`](Study::ask) drains this **before** creating a fresh trial, so a
    /// resumed trial is re-driven from its checkpoint rather than starting
    /// anew, and it never claims a fresh `max_trials`
    /// slot (the trial already exists and was counted).
    pub(super) resume_queue: Mutex<VecDeque<TrialId>>,
    /// This handle's local reservation count; durable storage is authoritative.
    pub(super) reserved: AtomicU64,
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
    pub(super) operations: Mutex<BTreeMap<TrialId, OperationId>>,
    /// Local admission for shared sampler/scheduler seams and finalization.
    pub(super) finalization: Arc<FinalizationRuntime>,
    /// Set when a writable load left recovery to a live claim owner, so the
    /// sampler and scheduler still hold their constructed state; the next
    /// `ask` restores the stored state first. Cleared by every restore.
    pub(super) seams_unrestored: AtomicBool,
    /// The worker renewing this handle's live trial leases.
    pub(super) renewals: Renewals,
    /// This handle's cooperative stop flag, checked first by every `ask`.
    pub(super) stop: StopHandle,
    /// The objective value that ends this handle's search once a feasible
    /// best trial reaches it.
    pub(super) target: Option<f64>,
    /// The resource steps at which a multi-seed fan synchronizes its
    /// replicates, ascending and distinct; empty for a sequential fan.
    pub(super) fan_sync: Vec<u64>,
}

/// A checkpoint's resource step and stored reference.
pub(crate) struct CheckpointReference {
    pub(crate) step: u64,
    pub(crate) reference: String,
}

/// A checkpoint source's trial-level latest checkpoint and each fan
/// replicate's own latest ([`Study::checkpoint_origin`]).
pub(crate) struct CheckpointOrigin {
    pub(crate) latest: Option<CheckpointReference>,
    pub(crate) replicates: BTreeMap<u32, (u64, String)>,
}
