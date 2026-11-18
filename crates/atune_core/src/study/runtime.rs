//! The live wiring behind one running trial.
//!
//! [`TrialCtx`](crate::objective::TrialCtx) is the *public* half of a running
//! trial; this module is the private half it is built on. Keeping the handles
//! here — rather than in [`objective`](crate::objective) — is what lets the
//! study loop grow its plumbing without touching the frozen public method
//! signatures an objective calls.
// Design provenance:
// immutable finished trials and the sampling priority chain —
// `docs/concepts/study-and-trial.md`, `docs/concepts/search-spaces.md`.

use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::sampler::Sampler;
use crate::scheduler::Scheduler;
use crate::space::{Assignment, Distribution, Open, ParamValue, SpaceSchema};
use crate::storage::{
    FencedMutation, FencedMutationRequest, FinalizationToken, Storage, TrialOwnerToken,
};
use crate::study::StudyView;
use crate::study::finalization::FinalizationRuntime;
#[cfg(feature = "system")]
use crate::study::lease_renewals::{LeaseRenewal, LeaseRenewals};
#[cfg(feature = "system")]
use crate::study::renewer::{GraceWindow, Renewal};
use crate::telemetry::{self, ActiveTrialLeaseGauge, OperationId};
#[cfg(feature = "system")]
use crate::telemetry::{Metric, Outcome};
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::scheduler::RestartMode;
use crate::study::{Evaluation, Recipe, Restart};
use core::fmt;
use core::fmt::{Debug, Formatter};
#[cfg(feature = "system")]
use core::result;
use core::sync::atomic::AtomicBool;
#[cfg(not(feature = "system"))]
use core::sync::atomic::Ordering;
#[cfg(feature = "system")]
use std::io;
#[cfg(feature = "system")]
use std::time::Duration;

/// Independent cadence for renewing an active trial lease.
///
/// This is deliberately execution-level rather than report-driven: an
/// objective that emits no intermediate metrics is still live work. Every
/// system build attempts renewal every second (10 ms in tests). Scheduling
/// delays and backend I/O can stretch that interval, so this is not a timing
/// guarantee. A fail-over grace should exceed the renewal interval with margin
/// for both; a shorter grace can expire a live trial.
#[cfg(feature = "system")]
#[cfg(not(test))]
const LEASE_RENEW_INTERVAL: Duration = Duration::from_secs(1);
#[cfg(all(feature = "system", test))]
const LEASE_RENEW_INTERVAL: Duration = Duration::from_millis(10);

/// How long renewals may keep failing, since the last successful renewal (or
/// the lease start), before the local guard treats the lease as lost.
///
/// Only an explicit [`Error::LeaseLost`] stops renewal sooner. A transient
/// backend error is retried on the normal cadence: the fenced terminal commit
/// is what decides ownership, so a finished objective is never discarded just
/// because one heartbeat write failed. The window only bounds how long a
/// worker that cannot reach its backend keeps running user code: once it
/// expires, intermediate writes fail with [`Error::LeaseLost`], while a pause
/// or terminal commit is still attempted under the unchanged token
/// ([`LeaseGuard::enter_commit`]).
#[cfg(feature = "system")]
const LEASE_LOSS_GRACE: Duration = Duration::from_secs(30);

/// What a handle's trial leases renew through: under `system`, the handle's
/// one renewal worker, which renews every live lease of the handle with one
/// batched backend call per tick; nothing without `system`, which has
/// no worker threads.
#[cfg(feature = "system")]
pub(crate) type Renewals = Arc<LeaseRenewals>;
/// What a handle's trial leases renew through: nothing without `system`.
#[cfg(not(feature = "system"))]
#[derive(Debug)]
pub(crate) struct Renewals;

/// The renewal worker for a handle over `storage`, timed by `clock`.
pub(crate) fn lease_renewals(storage: &Arc<dyn Storage>, clock: &Arc<dyn Clock>) -> Renewals {
    #[cfg(feature = "system")]
    {
        let storage = Arc::clone(storage);
        Arc::new(LeaseRenewals::new(
            Arc::clone(clock),
            LEASE_RENEW_INTERVAL,
            LEASE_LOSS_GRACE,
            Arc::new(move |requests| {
                storage
                    .trial_lifecycle()
                    .ok_or_else(|| {
                        Error::Unsupported("trial lifecycle capability disappeared".into())
                    })?
                    .renew_batch(requests)
            }),
            classify_renewal,
        ))
    }
    #[cfg(not(feature = "system"))]
    {
        let _ = (storage, clock);
        Renewals
    }
}

/// Keeps one owner token fresh for the lifetime of a live [`TrialCtx`].
///
/// The guard owns no domain state. It only renews the exact owner/epoch token;
/// every actual mutation still crosses [`TrialLifecycleStorage`](crate::storage::TrialLifecycleStorage)
/// and is fenced by the backend. The handle's renewal worker renews it with
/// every other live lease of the handle. With healthy bookkeeping,
/// dropping or explicitly stopping the guard waits for settlement and prevents
/// subsequent renewal of the lease. Poison makes bookkeeping terminal and
/// stopping best-effort: the lease is treated as lost, but an already-started
/// renewal or settlement can outlive the call. Backend token fencing remains
/// necessary. Healthy renewal stopped for a fenced commit that then fails can
/// [restart](Self::restart).
pub(crate) struct LeaseGuard {
    token: TrialOwnerToken,
    active: Arc<ActiveTrialLeaseOwner>,
    #[cfg(feature = "system")]
    renewer: LeaseRenewal,
    #[cfg(feature = "system")]
    renewals: Renewals,
    #[cfg(feature = "system")]
    operation: OperationId,
    /// Set by [`enter_commit`](Self::enter_commit): a fenced pause or
    /// terminal commit is in progress, so a loss the backend did not prove
    /// no longer blocks the token (the commit's fence decides).
    #[cfg(feature = "system")]
    committing: bool,
}

/// RAII registration for one live renewal owner.
///
/// The owner is created before startup telemetry is emitted. That ordering is
/// what makes a subscriber panic harmless: unwinding drops the partially built
/// guard, and this owner releases the gauge exactly once.
#[derive(Debug)]
struct ActiveTrialLeaseOwner {
    gauge: &'static ActiveTrialLeaseGauge,
    registered: AtomicBool,
}

impl ActiveTrialLeaseOwner {
    fn new(gauge: &'static ActiveTrialLeaseGauge) -> Arc<Self> {
        let owner = Arc::new(Self {
            gauge,
            registered: AtomicBool::new(false),
        });
        let _ = gauge.register(&owner.registered);
        owner
    }

    fn release(&self) {
        let _ = self.gauge.finish(&self.registered);
    }
}

impl Drop for ActiveTrialLeaseOwner {
    fn drop(&mut self) {
        self.release();
    }
}

/// Classifies and records one lease's answer from a batched renewal attempt
/// that took `latency`.
///
/// Only [`Error::LeaseLost`] is [`Renewal::Lost`]; any other error is
/// [`Renewal::Failed`] and retried under the
/// [loss rule](crate::study::renewer#the-loss-rule).
#[cfg(feature = "system")]
fn classify_renewal(
    token: TrialOwnerToken,
    operation: OperationId,
    latency: Duration,
    answer: result::Result<(), &Error>,
) -> Renewal {
    // Keep the epoch and latency measurements at one event each per renewal
    // attempt, including failures: a lease that stops renewing and a lease
    // that was never renewing look identical in a series that only records the
    // bad case.
    let outcome = match answer {
        Ok(()) => Outcome::Ok,
        Err(Error::LeaseLost) => Outcome::Lost,
        Err(_) => Outcome::Failed,
    };
    telemetry::record(Metric::LeaseRenewal, outcome, token.epoch(), operation);
    telemetry::record(
        Metric::LeaseRenewalLatency,
        outcome,
        telemetry::duration_micros(latency),
        operation,
    );
    match answer {
        Ok(()) => Renewal::Renewed,
        Err(error @ Error::LeaseLost) => {
            tracing::warn!(
                target: "atune_core::study",
                trial_id = token.trial_id().get(),
                worker_id = token.worker().get(),
                lease_epoch = token.epoch(),
                error = %error,
                event = "trial_lease_renewal_failed",
                "trial lease renewal stopped: the lease is no longer owned"
            );
            Renewal::Lost
        }
        Err(error) => {
            tracing::warn!(
                target: "atune_core::study",
                trial_id = token.trial_id().get(),
                worker_id = token.worker().get(),
                lease_epoch = token.epoch(),
                error = %error,
                event = "trial_lease_renewal_failed",
                "trial lease renewal failed; retrying"
            );
            Renewal::Failed
        }
    }
}

impl Debug for LeaseGuard {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("LeaseGuard")
            .field("token", &self.token)
            .finish_non_exhaustive()
    }
}

impl LeaseGuard {
    /// Starts renewal for `token` with the handle's other live leases.
    pub(crate) fn start(
        storage: &Arc<dyn Storage>,
        renewals: &Renewals,
        token: TrialOwnerToken,
        operation: OperationId,
    ) -> Result<Self> {
        Self::start_with_gauge(
            storage,
            renewals,
            token,
            operation,
            telemetry::active_trial_lease_gauge(),
        )
    }

    /// Starts renewal with an explicit gauge.
    ///
    /// The production path supplies the process-global gauge. Tests can pass
    /// an isolated gauge so their zero-after-drop assertion is independent of
    /// unrelated trials running in sibling test threads.
    pub(crate) fn start_with_gauge(
        storage: &Arc<dyn Storage>,
        renewals: &Renewals,
        token: TrialOwnerToken,
        operation: OperationId,
        gauge: &'static ActiveTrialLeaseGauge,
    ) -> Result<Self> {
        if storage.trial_lifecycle().is_none() {
            return Err(Error::Unsupported(
                "trial lease renewal requires TrialLifecycleStorage".into(),
            ));
        }
        let active = ActiveTrialLeaseOwner::new(gauge);

        #[cfg(feature = "system")]
        {
            let renewer = register(renewals, token, operation, &active, None).map_err(|error| {
                Error::Storage(format!("could not start trial lease renewal: {error}"))
            })?;
            // The owner was registered before the lease. The returned guard
            // and the worker share that RAII owner, so stop/loss/drop releases
            // the gauge exactly once.
            Ok(Self {
                token,
                active,
                renewer,
                renewals: Arc::clone(renewals),
                operation,
                committing: false,
            })
        }

        #[cfg(not(feature = "system"))]
        {
            // wasm/no-system builds have no worker threads and therefore no
            // concurrent process that can fail a lease over. Mutations remain
            // backend-fenced by the token itself.
            let _ = (renewals, operation);
            Ok(Self { token, active })
        }
    }

    /// The owner/epoch capability guarded by this renewal worker.
    pub(crate) const fn token(&self) -> TrialOwnerToken {
        self.token
    }

    /// Fails promptly once background renewal has lost ownership.
    #[cfg_attr(
        not(feature = "system"),
        allow(
            clippy::unnecessary_wraps,
            reason = "infallible without `system`, whose renewal is what can fail"
        )
    )]
    ///
    /// Once a commit has [entered](Self::enter_commit), only a backend-proven
    /// loss fails: the fenced write itself decides an inferred one.
    pub(crate) fn check(&self) -> Result<()> {
        #[cfg(feature = "system")]
        if self.renewer.is_fenced() || (self.renewer.is_lost() && !self.committing) {
            return Err(Error::LeaseLost);
        }
        #[cfg(not(feature = "system"))]
        let _ = self.token;
        Ok(())
    }

    /// Enters a fenced pause or terminal commit and returns its token.
    ///
    /// Fails with [`Error::LeaseLost`] only when the backend proved another
    /// owner fenced this one. A lease marked lost because renewals kept
    /// failing for the whole grace window still returns its token: no other
    /// owner is known, and the backend's exact owner/epoch comparison on the
    /// commit refuses a stale token anyway, so finished work is committed
    /// whenever the trial is still this worker's.
    #[cfg_attr(
        not(feature = "system"),
        allow(
            clippy::unnecessary_wraps,
            reason = "infallible without `system`, whose renewal is what can fail"
        )
    )]
    pub(crate) fn enter_commit(&mut self) -> Result<TrialOwnerToken> {
        #[cfg(feature = "system")]
        {
            if self.renewer.is_fenced() {
                return Err(Error::LeaseLost);
            }
            self.committing = true;
        }
        Ok(self.token)
    }

    /// Stops renewal, waiting for settlement with healthy bookkeeping.
    ///
    /// With healthy bookkeeping, no renewal runs after this returns, so a
    /// caller stops the guard before its fenced terminal commit: a heartbeat
    /// racing the commit would only fail against the no-longer-`Running` trial.
    /// [`check`](Self::check) keeps answering from the last renewal outcome,
    /// and [`restart`](Self::restart) resumes renewal when that commit fails.
    ///
    /// Poison makes bookkeeping terminal and stopping best-effort: the lease
    /// is treated as lost, but an already-started renewal or settlement can
    /// outlive this call. The backend's token fence still decides ownership.
    pub(crate) fn stop(&mut self) {
        #[cfg(feature = "system")]
        self.renewer.stop();
        #[cfg(not(feature = "system"))]
        let _ = &mut self.token;
        self.active.release();
    }

    /// Whether renewal was [stopped](Self::stop) without the lease being lost,
    /// so [`restart`](Self::restart) would resume it.
    pub(crate) fn is_stopped(&self) -> bool {
        #[cfg(feature = "system")]
        {
            !self.renewer.is_running() && !self.renewer.is_lost()
        }
        #[cfg(not(feature = "system"))]
        {
            !self.active.registered.load(Ordering::SeqCst)
        }
    }

    /// Resumes renewal after [`stop`](Self::stop), for a fenced commit that
    /// failed and left the trial `Running` under this token.
    ///
    /// A no-op unless [stopped](Self::is_stopped): a running lease keeps its
    /// worker and a lost lease stays lost. The fresh worker's loss grace
    /// continues from the last successful renewal, so a restart cannot
    /// extend it; the fenced commit a retry makes still decides ownership. A worker
    /// that cannot be spawned marks the lease lost, so the next
    /// [`check`](Self::check) fails promptly instead of the unrenewed trial
    /// being failed over later.
    pub(crate) fn restart(&mut self) {
        if !self.is_stopped() {
            return;
        }
        #[cfg(feature = "system")]
        {
            let active = ActiveTrialLeaseOwner::new(self.active.gauge);
            match register(
                &self.renewals,
                self.token,
                self.operation,
                &active,
                Some(self.renewer.grace_window()),
            ) {
                Ok(renewer) => {
                    self.renewer = renewer;
                    self.active = active;
                    self.committing = false;
                }
                Err(error) => {
                    active.release();
                    self.renewer.mark_lost();
                    tracing::warn!(
                        target: "atune_core::study",
                        trial_id = self.token.trial_id().get(),
                        worker_id = self.token.worker().get(),
                        lease_epoch = self.token.epoch(),
                        error = %error,
                        event = "trial_lease_restart_failed",
                        "trial lease renewal could not restart; the lease is treated as lost"
                    );
                }
            }
        }
        // No worker to restart; only re-register the live owner `stop`
        // released, so the gauge counts this context again.
        #[cfg(not(feature = "system"))]
        {
            self.active = ActiveTrialLeaseOwner::new(self.active.gauge);
        }
    }
}

/// Registers `token` with the handle's renewal worker under `active`.
///
/// The lease shares `active` with its guard, so stop, loss or drop releases
/// the gauge exactly once. A restart passes its stopped predecessor's
/// `window`, so the grace window continues instead of restarting.
#[cfg(feature = "system")]
fn register(
    renewals: &LeaseRenewals,
    token: TrialOwnerToken,
    operation: OperationId,
    active: &Arc<ActiveTrialLeaseOwner>,
    window: Option<GraceWindow>,
) -> io::Result<LeaseRenewal> {
    let thread_active = Arc::clone(active);
    renewals.register(token, operation, window, move || thread_active.release())
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Everything a running trial needs beyond its own identity.
///
/// Borrowed from the [`Study`](crate::study::Study) that produced it, so a
/// context can never outlive the handles it talks to. The owned pieces are the
/// study snapshot and the trial's own bookkeeping.
pub(crate) struct TrialRuntime<'runtime> {
    /// The study this trial belongs to.
    ///
    /// Needed so checkpoint references can be keyed by
    /// [`checkpoint_scope`](crate::checkpoint::checkpoint_scope), which is a
    /// [`Scope::Named`](crate::storage::Scope::Named) slot per `(study, trial)`.
    pub(crate) study: StudyId,
    /// The backend every write goes to.
    pub(crate) storage: &'runtime dyn Storage,
    /// Local admission for sampler and scheduler seam calls.
    pub(crate) finalization: &'runtime FinalizationRuntime,
    /// The caller operation that owns this live trial. Every objective-side
    /// fenced mutation carries this context across the storage boundary;
    /// finished/recovery contexts use [`OperationId::NONE`].
    pub(crate) operation: OperationId,
    /// Owner/epoch renewal for a live trial. Finished held-out replay has none.
    pub(crate) lease: Option<LeaseGuard>,
    /// The sampler consulted for parameters the relative sample did not cover.
    pub(crate) sampler: &'runtime dyn Sampler,
    /// The scheduler consulted on every report.
    pub(crate) scheduler: &'runtime dyn Scheduler,
    /// The study snapshot taken at ask time, one sync per decision point.
    pub(crate) view: StudyView,
    /// The relative (joint) space the sample below was drawn from.
    pub(crate) space: SpaceSchema,
    /// The joint sample precomputed at ask time and already persisted.
    pub(crate) relative: Assignment,
    /// Parameters fixed by the trial's [`TrialTemplate`](crate::trial::TrialTemplate).
    ///
    /// They outrank everything else and are persisted (with their
    /// distribution) on the first suggest that names them.
    pub(crate) fixed: Assignment,
    /// What a suggest has resolved so far, for replay.
    pub(crate) resolved: Assignment,
    /// The distribution each resolved parameter was suggested with, for the
    /// repeat-suggest compatibility check.
    pub(crate) recorded: BTreeMap<String, Distribution>,
    /// Per-trial memo of the on-demand policy reads: `None` caches
    /// "no slot", so one storage read per name per trial is the ceiling.
    /// Never pre-filled — a policy written by another worker mid-trial is
    /// picked up by the next trial's reads, which is the replayable standing
    /// remote workers already live under.
    pub(crate) policy_memo: BTreeMap<String, Option<Open>>,
    /// Which retry attempt this trial is; `0` for a first attempt.
    pub(crate) attempt: u32,
    /// Set once a scheduler has answered [`Decision::Prune`](crate::scheduler::Decision::Prune).
    pub(crate) pruned: bool,
    /// Set once a scheduler has answered [`Decision::Pause`](crate::scheduler::Decision::Pause).
    ///
    /// Like [`pruned`](Self::pruned) this is authoritative regardless of whether
    /// the objective propagated the [`Error::TrialPaused`](crate::error::Error::TrialPaused)
    /// sentinel: the study loop records the trial [`Paused`](crate::trial::TrialState::Paused)
    /// on the strength of this flag.
    pub(crate) paused: bool,
    /// [`Fork`](crate::scheduler::Decision::Fork) requests a scheduler emitted
    /// from [`on_report`](crate::scheduler::Scheduler::on_report) during this
    /// trial.
    ///
    /// A fork does not stop the reporting trial, so these are buffered here and
    /// materialized into child trials by the study loop once the trial ends.
    pub(crate) forks: Vec<ForkRequest>,
    /// The checkpoint reference a forked child (its parent's) or a resumed trial
    /// (its own) starts from, resolved at ask time.
    ///
    /// `None` for an ordinary trial. Exposed to the objective through
    /// [`TrialCtx::parent_checkpoint`](crate::objective::TrialCtx::parent_checkpoint)
    /// and, for a subprocess trial, handed down as the
    /// [`ENV_CHECKPOINT`](crate::exec::ENV_CHECKPOINT) environment variable.
    pub(crate) parent_checkpoint: Option<String>,
    /// The resource **step** the [`parent_checkpoint`](Self::parent_checkpoint)
    /// was recorded at, resolved from the same `(step, reference)` pair at ask
    /// time.
    ///
    /// `Some(step)` alongside every `Some(parent_checkpoint)` (a fork child reads
    /// its parent's latest step; a resumed trial reads its own), and `None`
    /// whenever `parent_checkpoint` is `None`. It is what lets a resuming
    /// objective **continue** the resource axis — reporting at
    /// `step + progress` rather than restarting at zero and colliding with a rung
    /// cohort it has already outgrown — through
    /// [`TrialCtx::parent_step`](crate::objective::TrialCtx::parent_step).
    pub(crate) parent_step: Option<u64>,
    /// The restart this trial was started as, or `None` for an ordinary trial,
    /// a plain fork, a resumed trial, or a re-evaluation replay. Exposed through
    /// [`TrialCtx::restart`](crate::objective::TrialCtx::restart).
    pub(crate) restart: Option<Restart>,
    /// The final-stage estimand a finished-trial replay computes, or `None`
    /// for a live trial and a configuration re-evaluation. Exposed through
    /// [`TrialCtx::evaluation`](crate::objective::TrialCtx::evaluation).
    pub(crate) evaluation: Option<Evaluation>,
    /// The recipe a recipe-replay estimand follows, or `None` otherwise.
    /// Exposed through [`TrialCtx::recipe`](crate::objective::TrialCtx::recipe).
    pub(crate) recipe: Option<Recipe>,
    /// Each fan replicate's own latest `(step, reference)` in the trial the
    /// [`parent_checkpoint`](Self::parent_checkpoint) came from, resolved at
    /// the same time.
    ///
    /// Empty unless that trial recorded references inside a fan. A replicate
    /// with an entry starts from it; one without falls back to the trial-level
    /// pair above.
    pub(crate) replicate_parents: BTreeMap<u32, (u64, String)>,
    /// The current replicate of a multi-seed fan, if the study loop is driving
    /// one.
    ///
    /// When `Some`, the trial is being evaluated as one replicate of a
    /// [`SeedProtocol`](crate::seed_protocol::SeedProtocol) fan: the objective's
    /// seed comes from this replicate rather than from the trial, and reports
    /// are captured per replicate instead of being written onto the shared
    /// trial (whose intermediate stream is a fan of `k` runs, not one). `None`
    /// is the ordinary single-evaluation path, byte-for-byte unchanged.
    pub(crate) fan: Option<FanContext>,
    /// What this context is allowed to record about its trial.
    pub(crate) writes: WriteScope,
}

/// How much of a trial a running context may write.
///
/// Three states rather than two independent flags, because two of the three
/// combinations are meaningful and the fourth is not: a context either owns its
/// trial completely, owns everything *except* the already-settled parameters, or
/// owns nothing at all. Conflating the last two — the shape a first attempt at
/// this took — silently stops a **resumed** trial from recording its constraints
/// and its checkpoint, which it must be able to do: it is a live trial that has
/// not recorded them yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WriteScope {
    /// An ordinary trial: everything it records is persisted.
    Full,
    /// A **resumed** trial: its parameters were written when it was first asked,
    /// so `suggest` replays them from `fixed` without a redundant
    /// `write_params`. Everything else — intermediate reports, constraints,
    /// checkpoints — is recorded normally.
    ParamsSettled,
    /// A replay of a **finished** trial: nothing may be written onto it.
    ///
    /// Set only by the held-out re-evaluation stage
    /// ([`Study::reevaluate`](crate::study::Study::reevaluate)), which re-runs
    /// the objective over an already-finished trial's fixed configuration under
    /// the test seeds. Finished trials are immutable, so
    /// [`record_constraints`](crate::objective::TrialCtx::record_constraints) and
    /// [`record_checkpoint`](crate::objective::TrialCtx::record_checkpoint) are
    /// no-ops there: a test replicate that overwrote the trial's tune-stage
    /// constraints would change which trials
    /// [`Study::pareto_front`](crate::study::Study::pareto_front) reports, and one
    /// that overwrote its checkpoint reference would point a later fork at a
    /// **test-seed** run directory.
    FinishedReplay,
}

impl TrialRuntime<'_> {
    /// Runs one sampler/scheduler call under local finalization admission.
    ///
    /// A live objective may overlap another worker's finalization, including
    /// the user callback code it runs. Wait for the coordinator to release
    /// instead of turning that overlap into an objective failure, however long
    /// the callback takes: a slow callback delays the objective, it does
    /// not fail it. Callback code must therefore not wait on the study's
    /// workers, because the worker it waits on waits here for it. Only a call
    /// from the finalizing thread or from inside a callback gets backpressure,
    /// since waiting there would wait on itself; callback-spawned workers are
    /// rejected earlier by [`Study::ask`](crate::study::Study::ask) for the
    /// same reason. The wait blocks on the coordinator's condition variable
    /// rather than spinning.
    pub(crate) fn seam_call<T>(&self, callback: impl FnOnce() -> Result<T>) -> Result<T> {
        loop {
            match self.finalization.enter_seam_wait() {
                Ok(_guard) => return callback(),
                Err(error @ Error::Backpressure(_)) => {
                    if self.finalization.seam_call_must_not_wait()? {
                        return Err(error);
                    }
                    self.finalization.wait_while_finalizer_in_callback()?;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// The exact live owner token, or a typed error for a read-only replay.
    pub(crate) fn owner_token(&self) -> Result<TrialOwnerToken> {
        let lease = self.lease.as_ref().ok_or_else(|| {
            Error::Conflict("a finished replay has no live trial owner token".into())
        })?;
        lease.check()?;
        Ok(lease.token())
    }

    /// The owner token for a fenced pause or terminal commit
    /// ([`LeaseGuard::enter_commit`]).
    pub(crate) fn commit_owner_token(&mut self) -> Result<TrialOwnerToken> {
        let lease = self.lease.as_mut().ok_or_else(|| {
            Error::Conflict("a finished replay has no live trial owner token".into())
        })?;
        lease.enter_commit()
    }

    /// The live owner token, or `None` for an intentionally read-only replay.
    #[cfg(feature = "system")]
    pub(crate) fn owner_token_if_live(&self) -> Result<Option<TrialOwnerToken>> {
        if self.writes == WriteScope::FinishedReplay {
            return Ok(None);
        }
        self.owner_token().map(Some)
    }

    /// Applies one ownership-scoped mutation through the atomic capability.
    pub(crate) fn fenced_mutate(&self, mutation: FencedMutation) -> Result<()> {
        let token = self.owner_token()?;
        let lifecycle = self.storage.trial_lifecycle().ok_or_else(|| {
            Error::Unsupported("trial mutation requires TrialLifecycleStorage".into())
        })?;
        lifecycle.fenced_mutate(
            FencedMutationRequest::new(token, mutation).with_operation(self.operation),
        )
    }

    /// Applies a mutation while a study-wide finalization claim is held.
    pub(crate) fn fenced_mutate_owned(
        &self,
        finalization: FinalizationToken,
        mutation: FencedMutation,
    ) -> Result<()> {
        let token = self.owner_token()?;
        let lifecycle = self.storage.trial_lifecycle().ok_or_else(|| {
            Error::Unsupported("trial mutation requires TrialLifecycleStorage".into())
        })?;
        lifecycle.mutate_owned(
            finalization,
            FencedMutationRequest::new(token, mutation).with_operation(self.operation),
        )
    }

    /// Stops independent renewal just before a fenced pause or terminal
    /// commit, so no heartbeat runs after the trial leaves `Running`.
    pub(crate) fn stop_lease(&mut self) {
        if let Some(lease) = self.lease.as_mut() {
            lease.stop();
        }
    }

    /// The owner token of a lease [stopped](Self::stop_lease) and not lost,
    /// which [`restart_lease`](Self::restart_lease) would resume.
    pub(crate) fn stopped_lease(&self) -> Option<TrialOwnerToken> {
        self.lease
            .as_ref()
            .filter(|lease| lease.is_stopped())
            .map(LeaseGuard::token)
    }

    /// Restarts renewal [stopped](Self::stop_lease) for a fenced commit that
    /// then failed without leaving `Running`, so the still-live trial keeps
    /// its heartbeat while the caller retries.
    pub(crate) fn restart_lease(&mut self) {
        if let Some(lease) = self.lease.as_mut() {
            lease.restart();
        }
    }

    /// Whether `suggest` must resolve a parameter without persisting it.
    pub(crate) const fn params_are_settled(&self) -> bool {
        !matches!(self.writes, WriteScope::Full)
    }

    /// Whether nothing at all may be recorded onto this trial.
    pub(crate) const fn trial_is_immutable(&self) -> bool {
        matches!(self.writes, WriteScope::FinishedReplay)
    }
}

/// The live state of one replicate while a multi-seed fan is being evaluated.
///
/// The study loop sets this before each replicate run and drains its captured
/// reports afterwards; the objective reads its seed through
/// [`TrialCtx::replicate_seed`](crate::objective::TrialCtx::replicate_seed).
pub(crate) struct FanContext {
    /// Which replicate is currently being evaluated, `0`-based.
    pub(crate) replicate: u32,
    /// The seed this replicate runs under (common-random-numbers or independent,
    /// per the protocol's pairing).
    pub(crate) seed: u64,
    /// Intermediate reports captured during this replicate, keyed by step.
    pub(crate) captured: Vec<(u64, Vec<f64>)>,
    /// The constraint values *this replicate* recorded, if it recorded any.
    ///
    /// Captured per replicate for the same reason `captured` is: the trial's one
    /// constraint slot is shared by all `k` runs, so writing each replicate's
    /// values straight to it would leave the trial carrying whichever replicate
    /// happened to run last — and a configuration that violated on two seeds out
    /// of three would be ranked feasible. The study loop drains this after each
    /// replicate and stores the componentwise worst
    /// ([`worst_constraints`](crate::pareto::worst_constraints)) as the trial's
    /// values, keeping the per-replicate vectors on the fan.
    pub(crate) constraints: Option<Vec<f64>>,
    /// The `(step, reference)` this replicate starts from, exposed through
    /// [`TrialCtx::parent_checkpoint`](crate::objective::TrialCtx::parent_checkpoint)
    /// and [`TrialCtx::parent_step`](crate::objective::TrialCtx::parent_step).
    pub(crate) parent: Option<(u64, String)>,
    /// The most advanced reference this replicate recorded during this run.
    pub(crate) checkpoint: Option<(u64, String)>,
    /// The resource step at which a rung-synchronous fan yields this replicate
    /// back to the study loop, or `None` to run it to completion.
    pub(crate) sync_at: Option<u64>,
    /// Whether this replicate reached [`sync_at`](Self::sync_at) and yielded.
    pub(crate) yielded: bool,
}

/// A [`Fork`](crate::scheduler::Decision::Fork) a scheduler requested while a
/// trial was reporting.
///
/// Buffered on the [`TrialRuntime`] and drained by the study loop when the trial
/// ends: a fork does not stop the trial that reported it, so it is materialized
/// into a child trial afterwards rather than mid-evaluation.
#[derive(Debug, Clone)]
pub(crate) struct ForkRequest {
    /// The trial to copy the checkpoint and base parameters from.
    pub(crate) parent: TrialId,
    /// The parameters that differ from the parent's (an exploit-and-explore
    /// perturbation).
    pub(crate) mutation: Assignment,
    /// The restart mode of a [`Restart`](crate::scheduler::Decision::Restart),
    /// or `None` for a plain fork.
    pub(crate) restart: Option<RestartMode>,
}

/// The only value of a single-valued distribution.
///
/// Single-valued parameters skip sampling entirely, so the loop needs the
/// value without asking a sampler for it. Finite
/// supports answer from their grid; anything else falls back to the centre
/// coordinate, which [`Distribution::from_unit`] maps to the same point.
///
/// # Errors
///
/// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `dist` is
/// malformed, propagated from [`Distribution::from_unit`].
pub(crate) fn sole_value(dist: &Distribution) -> Result<ParamValue> {
    match dist.grid_values().as_deref() {
        Some([only]) => Ok(*only),
        _ => dist.from_unit(0.5),
    }
}

#[cfg(test)]
mod tests {
    use crate::space::{Distribution, ParamValue};

    #[cfg(feature = "system")]
    use super::LeaseGuard;
    #[cfg(feature = "system")]
    use crate::clock::{Clock, ManualClock};
    #[cfg(feature = "system")]
    use crate::error;
    #[cfg(feature = "system")]
    use crate::error::Error;
    #[cfg(feature = "system")]
    use crate::id::{TrialId, WorkerId};
    #[cfg(feature = "system")]
    use crate::storage::{LeaseObservation, MemStorage, RenewRequest, Storage, TrialOwnerToken};
    #[cfg(feature = "system")]
    use crate::study::lease_renewals;
    #[cfg(feature = "system")]
    use crate::study::lease_renewals::LeaseRenewals;
    #[cfg(feature = "system")]
    use crate::study::renewer::Renewal;
    #[cfg(feature = "system")]
    use crate::telemetry::tests;
    #[cfg(feature = "system")]
    use crate::telemetry::{ActiveTrialLeaseGauge, METRICS_TARGET, OperationId};
    #[cfg(feature = "system")]
    use std::fmt;
    #[cfg(feature = "system")]
    use std::sync::mpsc;
    #[cfg(feature = "system")]
    use std::sync::{Arc, Mutex};
    #[cfg(feature = "system")]
    use std::thread;
    #[cfg(feature = "system")]
    use std::time::{Duration, Instant};
    #[cfg(feature = "system")]
    use tracing::field::Field;
    #[cfg(feature = "system")]
    use tracing::field::Visit;
    #[cfg(feature = "system")]
    use tracing::span;
    #[cfg(feature = "system")]
    use tracing::span::Attributes;
    #[cfg(feature = "system")]
    use tracing::span::Record;
    #[cfg(feature = "system")]
    use tracing::subscriber;

    #[cfg(feature = "system")]
    #[derive(Debug, Default)]
    struct CapturedMetric {
        metric: String,
        outcome: String,
        value: Option<u64>,
        operation: Option<u64>,
    }

    #[cfg(feature = "system")]
    impl Visit for CapturedMetric {
        fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
            if field.name() == "value" {
                self.value = format!("{value:?}").parse().ok();
            }
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            match field.name() {
                "metric" => self.metric = value.to_owned(),
                "outcome" => self.outcome = value.to_owned(),
                _ => {}
            }
        }

        fn record_u64(&mut self, field: &Field, value: u64) {
            match field.name() {
                "value" => self.value = Some(value),
                "operation" => self.operation = Some(value),
                _ => {}
            }
        }
    }

    #[cfg(feature = "system")]
    #[derive(Debug)]
    struct MetricCapture {
        events: Arc<Mutex<Vec<CapturedMetric>>>,
    }

    #[cfg(feature = "system")]
    impl tracing::Subscriber for MetricCapture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == METRICS_TARGET
        }

        fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut captured = CapturedMetric::default();
            event.record(&mut captured);
            self.events
                .lock()
                .expect("metric capture mutex poisoned")
                .push(captured);
        }

        fn enter(&self, _span: &span::Id) {}

        fn exit(&self, _span: &span::Id) {}
    }

    #[cfg(feature = "system")]
    fn capture_metrics(f: impl FnOnce()) -> Vec<CapturedMetric> {
        tests::open_global_gates();
        let events = Arc::new(Mutex::new(Vec::new()));
        subscriber::with_default(
            MetricCapture {
                events: Arc::clone(&events),
            },
            f,
        );
        Arc::try_unwrap(events)
            .expect("metric capture has no outstanding subscribers")
            .into_inner()
            .expect("metric capture mutex poisoned")
    }

    #[cfg(feature = "system")]
    #[derive(Debug)]
    struct PanicSubscriber;

    #[cfg(feature = "system")]
    impl tracing::Subscriber for PanicSubscriber {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

        fn event(&self, _event: &tracing::Event<'_>) {
            panic!("injected telemetry subscriber panic");
        }

        fn enter(&self, _span: &span::Id) {}

        fn exit(&self, _span: &span::Id) {}
    }

    #[test]
    fn single_valued_supports_answer_without_a_sampler() {
        assert_eq!(
            super::sole_value(&Distribution::try_new_with_int(3, 3).unwrap()).unwrap(),
            ParamValue::I64(3)
        );
        assert_eq!(
            super::sole_value(&Distribution::try_new_with_categorical_labels(["only"]).unwrap())
                .unwrap(),
            ParamValue::Cat(0)
        );
        // A degenerate continuous range has no grid, but still one value.
        assert_eq!(
            super::sole_value(&Distribution::try_new_with_float(2.5, 2.5).unwrap()).unwrap(),
            ParamValue::F64(2.5)
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn renewal_attempts_record_success_lost_and_failure() {
        enum RenewalCase {
            Success,
            Lost,
            Failure,
        }

        let token = TrialOwnerToken::new(TrialId::new(11), WorkerId::new(7), 3);

        for case in [
            RenewalCase::Success,
            RenewalCase::Lost,
            RenewalCase::Failure,
        ] {
            // Only an explicit LeaseLost stops renewal; a transient error is retried.
            let (label, expected, decision) = match case {
                RenewalCase::Success => ("success", "ok", Renewal::Renewed),
                RenewalCase::Lost => ("lost", "lost", Renewal::Lost),
                RenewalCase::Failure => ("failure", "failed", Renewal::Failed),
            };
            let events = capture_metrics(|| {
                let operation = OperationId::new(101);
                let lost = Error::LeaseLost;
                let failed = Error::Storage("injected renewal failure".into());
                let answer = match case {
                    RenewalCase::Success => Ok(()),
                    RenewalCase::Lost => Err(&lost),
                    RenewalCase::Failure => Err(&failed),
                };
                let renewed =
                    super::classify_renewal(token, operation, Duration::from_micros(7), answer);
                assert_eq!(renewed, decision, "{label}: renewal decision");
            });

            let renewal: Vec<&CapturedMetric> = events
                .iter()
                .filter(|event| event.metric == "lease_renewal")
                .collect();
            let latency: Vec<&CapturedMetric> = events
                .iter()
                .filter(|event| event.metric == "lease_renewal_latency")
                .collect();
            let [renewal_event] = renewal.as_slice() else {
                panic!("{label}: one renewal event");
            };
            let [latency_event] = latency.as_slice() else {
                panic!("{label}: one latency event");
            };
            assert_eq!(renewal_event.outcome, expected, "{label}: renewal outcome");
            assert_eq!(latency_event.outcome, expected, "{label}: latency outcome");
            assert_eq!(
                renewal_event.value,
                Some(token.epoch()),
                "{label}: epoch value"
            );
            assert_eq!(renewal_event.operation, Some(101), "{label}: operation id");
            assert_eq!(
                latency_event.operation,
                Some(101),
                "{label}: latency operation id"
            );
            assert_eq!(latency_event.value, Some(7), "{label}: latency in micros");
        }
    }

    /// A renewal worker whose batches renew request by request through `renew`.
    #[cfg(feature = "system")]
    fn renewals_with(
        renew: impl Fn(RenewRequest) -> error::Result<LeaseObservation> + Send + Sync + 'static,
    ) -> super::Renewals {
        Arc::new(LeaseRenewals::new(
            Arc::new(ManualClock::new(0)),
            super::LEASE_RENEW_INTERVAL,
            super::LEASE_LOSS_GRACE,
            Arc::new(move |requests: &[RenewRequest]| {
                Ok(requests.iter().map(|request| renew(*request)).collect())
            }),
            super::classify_renewal,
        ))
    }

    #[cfg(feature = "system")]
    #[test]
    fn active_trial_lease_gauge_returns_to_zero_after_guard_drop() {
        let gauge = Box::leak(Box::new(ActiveTrialLeaseGauge::new()));
        let events = capture_metrics(|| {
            let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
            let clock: Arc<dyn Clock> = Arc::new(ManualClock::new(0));
            let renewals = super::lease_renewals(&storage, &clock);
            let token = TrialOwnerToken::new(TrialId::new(12), WorkerId::new(8), 1);
            let guard =
                LeaseGuard::start_with_gauge(&storage, &renewals, token, OperationId::NONE, gauge)
                    .unwrap();
            drop(guard);
        });

        let gauges: Vec<&CapturedMetric> = events
            .iter()
            .filter(|event| event.metric == "active_trial_leases")
            .collect();
        let [gauge_event] = gauges.as_slice() else {
            panic!("startup emits the active gauge");
        };
        assert_eq!(gauge_event.value, Some(1), "starting one lease sets gauge");
        assert!(gauges.iter().all(|event| event.outcome == "ok"));
        assert_eq!(
            gauge.current(),
            0,
            "dropping the lease clears internal count"
        );
    }

    #[cfg(feature = "system")]
    #[test]
    fn startup_subscriber_panic_releases_lease_owner() {
        tests::open_global_gates();
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let clock: Arc<dyn Clock> = Arc::new(ManualClock::new(0));
        let renewals = super::lease_renewals(&storage, &clock);
        let token = TrialOwnerToken::new(TrialId::new(13), WorkerId::new(9), 1);
        let gauge: &'static ActiveTrialLeaseGauge =
            Box::leak(Box::new(ActiveTrialLeaseGauge::new()));
        let worker = thread::spawn(move || {
            subscriber::with_default(PanicSubscriber, || {
                let _ = LeaseGuard::start_with_gauge(
                    &storage,
                    &renewals,
                    token,
                    OperationId::NONE,
                    gauge,
                );
            });
        });
        assert!(
            worker.join().is_err(),
            "startup subscriber panic propagates"
        );
        assert_eq!(gauge.current(), 0, "startup panic must not leak the gauge");
    }

    #[cfg(feature = "system")]
    #[test]
    fn renewal_worker_panic_marks_lost_and_releases_lease_owner() {
        tests::open_global_gates();
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let token = TrialOwnerToken::new(TrialId::new(14), WorkerId::new(10), 1);
        let gauge = Box::leak(Box::new(ActiveTrialLeaseGauge::new()));
        let renewals = renewals_with(|_| -> error::Result<LeaseObservation> {
            panic!("injected renewal worker panic");
        });
        let mut guard =
            LeaseGuard::start_with_gauge(&storage, &renewals, token, OperationId::NONE, gauge)
                .unwrap();

        let deadline = Instant::now() + Duration::from_secs(30);
        while guard.check().is_ok() {
            assert!(
                Instant::now() < deadline,
                "diagnostic timeout: renewal worker did not report loss"
            );
            thread::yield_now();
        }
        assert!(matches!(guard.check(), Err(Error::LeaseLost)));
        guard.stop();
        assert_eq!(
            gauge.current(),
            0,
            "joining the unwound worker releases the gauge once"
        );
    }

    /// A stopped guard restarts renewal and re-registers its gauge owner; a
    /// running one ignores a restart, and a lost lease stays lost.
    #[cfg(feature = "system")]
    #[test]
    fn restart_resumes_a_stopped_lease_and_keeps_a_lost_one_lost() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let token = TrialOwnerToken::new(TrialId::new(16), WorkerId::new(12), 1);
        let gauge = Box::leak(Box::new(ActiveTrialLeaseGauge::new()));
        let fenced = Arc::new(AtomicBool::new(false));
        let fence = Arc::clone(&fenced);
        let (calls, seen) = mpsc::channel();
        let renewals = renewals_with(move |_| -> error::Result<LeaseObservation> {
            let _ = calls.send(());
            if fence.load(Ordering::SeqCst) {
                return Err(Error::LeaseLost);
            }
            Err(Error::Storage("injected transient renewal failure".into()))
        });
        let mut guard =
            LeaseGuard::start_with_gauge(&storage, &renewals, token, OperationId::NONE, gauge)
                .unwrap();
        let diagnostic = Duration::from_secs(30);
        seen.recv_timeout(diagnostic)
            .expect("diagnostic timeout: the first renewal never ran");

        guard.restart();
        assert_eq!(gauge.current(), 1, "a running guard ignores a restart");
        guard.stop();
        assert_eq!(gauge.current(), 0, "stop releases the gauge");
        let _ = seen.try_iter().count();
        guard.restart();
        assert_eq!(gauge.current(), 1, "restart re-registers the live owner");
        seen.recv_timeout(diagnostic)
            .expect("diagnostic timeout: the restarted guard never renewed");
        assert!(guard.check().is_ok(), "transient failures are retried");

        fenced.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + diagnostic;
        while guard.check().is_ok() {
            assert!(
                Instant::now() < deadline,
                "diagnostic timeout: the fenced renewal did not report loss"
            );
            thread::yield_now();
        }
        guard.stop();
        guard.restart();
        assert!(
            matches!(guard.check(), Err(Error::LeaseLost)),
            "a lost lease stays lost across a restart"
        );
        assert_eq!(gauge.current(), 0, "a lost lease does not re-register");
    }

    /// A renewal worker that cannot start fails the guard's start and marks a
    /// restarting guard's lease lost, releasing the gauge either way.
    #[cfg(feature = "system")]
    #[test]
    fn a_worker_that_cannot_start_fails_start_and_loses_a_restart() {
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let token = TrialOwnerToken::new(TrialId::new(18), WorkerId::new(14), 1);
        let gauge = Box::leak(Box::new(ActiveTrialLeaseGauge::new()));
        let (calls, seen) = mpsc::channel();
        let renewals = renewals_with(move |_| -> error::Result<LeaseObservation> {
            let _ = calls.send(());
            Err(Error::Storage("injected transient renewal failure".into()))
        });

        lease_renewals::fail_next_spawn();
        let refused =
            LeaseGuard::start_with_gauge(&storage, &renewals, token, OperationId::NONE, gauge);
        assert!(
            matches!(&refused, Err(Error::Storage(message)) if message.contains("could not start")),
            "{refused:?}"
        );
        assert_eq!(gauge.current(), 0, "a refused start leaks no gauge owner");

        let mut guard =
            LeaseGuard::start_with_gauge(&storage, &renewals, token, OperationId::NONE, gauge)
                .unwrap();
        seen.recv_timeout(Duration::from_secs(30))
            .expect("diagnostic timeout: the first renewal never ran");
        guard.stop();
        let deadline = Instant::now() + Duration::from_secs(30);
        while format!("{renewals:?}").contains("worker_running: true") {
            assert!(
                Instant::now() < deadline,
                "diagnostic timeout: the idle worker did not exit"
            );
            thread::yield_now();
        }
        lease_renewals::fail_next_spawn();
        guard.restart();
        assert!(matches!(guard.check(), Err(Error::LeaseLost)));
        assert!(!guard.is_stopped(), "a lost lease does not restart");
        assert_eq!(gauge.current(), 0, "a failed restart releases its owner");
    }

    /// A restarted guard's renewer continues the stopped renewer's grace
    /// window instead of starting a fresh one, so a restart cannot extend
    /// the loss grace.
    #[cfg(feature = "system")]
    #[test]
    fn restart_continues_the_stopped_renewers_grace_window() {
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let token = TrialOwnerToken::new(TrialId::new(17), WorkerId::new(13), 1);
        let gauge = Box::leak(Box::new(ActiveTrialLeaseGauge::new()));
        let (calls, seen) = mpsc::channel();
        let renewals = renewals_with(move |_| -> error::Result<LeaseObservation> {
            let _ = calls.send(());
            Err(Error::Storage("injected transient renewal failure".into()))
        });
        let mut guard =
            LeaseGuard::start_with_gauge(&storage, &renewals, token, OperationId::NONE, gauge)
                .unwrap();
        seen.recv_timeout(Duration::from_secs(30))
            .expect("diagnostic timeout: the first renewal never ran");
        let started = guard.renewer.grace_window().started();
        guard.stop();
        // A fresh window would start strictly later than this.
        thread::sleep(Duration::from_millis(5));

        guard.restart();
        assert_eq!(gauge.current(), 1, "restart re-registers the live owner");
        assert_eq!(
            guard.renewer.grace_window().started(),
            started,
            "the restarted renewer keeps its predecessor's grace window"
        );
        guard.stop();
    }
}
