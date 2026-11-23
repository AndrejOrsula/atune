use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::objective::{Outcome, TrialCtx};
use crate::sampler::{Random, Sampler};
use crate::scheduler::{Command, Decision, Scheduler};
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
#[cfg(feature = "system")]
use crate::storage::FinalizationToken;
#[cfg(feature = "system")]
use crate::storage::SnapshotRequest;
#[cfg(feature = "system")]
use crate::storage::StorageSnapshot;
use crate::storage::{
    AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
    LeaseObservation, MemStorage, ParamWrite, RenewRequest, ReservationOutcome,
    ReserveAndCreateRequest, Scope, StateBlob, Storage, SyncPage, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken,
};
#[cfg(feature = "system")]
use crate::study::lineage;
use crate::study::{Study, StudyConfig, StudyView};
use crate::trial::{FrozenTrial, TrialMeta, TrialRecord, TrialState, TrialTemplate};
#[cfg(feature = "system")]
use core::cell::Cell;
use core::f64::consts;
#[cfg(feature = "system")]
use std::cell::RefCell;
use std::collections::BTreeMap;
#[cfg(feature = "system")]
use std::collections::VecDeque;
#[cfg(feature = "system")]
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(feature = "system")]
use std::time;

// ---------------------------------------------------------------- fixtures

/// Two Rastrigin dimensions — the quickstart example.
pub(super) fn rastrigin_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x0", Distribution::try_new_with_float(-5.12, 5.12).unwrap()).unwrap(),
        ParamSpec::try_new("x1", Distribution::try_new_with_float(-5.12, 5.12).unwrap()).unwrap(),
    ])
    .unwrap()
}

/// The Rastrigin function, define-by-run against the declared space.
pub(super) fn rastrigin(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let mut total = 0.0;
    for name in ["x0", "x1"] {
        let x = ctx.suggest_f64(name, -5.12..=5.12, Scale::Linear)?;
        total += 10.0f64.mul_add(1.0, x.mul_add(x, -(10.0 * (2.0 * consts::PI * x).cos())));
    }
    Ok(total.into())
}

/// A single continuous parameter, for the priority-chain tests.
pub(super) fn one_param_space() -> SpaceSchema {
    SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap()
}

/// A study on a fresh in-memory backend and a frozen clock.
pub(super) fn study(cfg: StudyConfig) -> Study {
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .create(cfg)
        .unwrap()
}

/// The trial-number-to-assignment map, which is what the determinism guarantee is
/// actually about.
pub(super) fn assignments(study: &Study) -> BTreeMap<u64, Assignment> {
    study
        .view()
        .unwrap()
        .all()
        .map(|trial| (trial.number.get(), trial.params.clone()))
        .collect()
}

/// The single tuned parameter, identical in the space and in the objective's
/// `suggest`, so step 4 of the priority chain replays the ask-time draw exactly.
pub(super) fn dist_x() -> Distribution {
    Distribution::try_new_with_float(0.0, 1.0).unwrap()
}

/// A one-parameter space over [`dist_x`].
pub(super) fn counter_space() -> SpaceSchema {
    SpaceSchema::try_new([ParamSpec::try_new("x", dist_x()).unwrap()]).unwrap()
}

// ------------------------------------------------------------------- doubles

/// A sampler that records how often the independent fallback is taken.
#[derive(Debug, Default)]
pub(super) struct CountingSampler {
    /// The uniform draw everything is delegated to.
    inner: Random,
    /// How many independent samples were requested.
    pub(super) independent: AtomicUsize,
}

impl Sampler for CountingSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(SpaceSchema::new())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.independent.fetch_add(1, Ordering::SeqCst);
        self.inner.draw(trial.sampler_seed, name, dist)
    }

    fn reseed(&self, _seed: u64) {}
}

/// A normal sampler whose first terminal state snapshot fails. The next state
/// call succeeds so the fallback's durable outbox can finish and expose the
/// retained retry effect deterministically.
#[derive(Debug)]
pub(super) struct StateFailsOnceSampler {
    inner: Random,
    fail_state: AtomicBool,
}

impl StateFailsOnceSampler {
    pub(super) fn new() -> Self {
        Self {
            inner: Random::new(),
            fail_state: AtomicBool::new(true),
        }
    }
}

impl Sampler for StateFailsOnceSampler {
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        self.inner.infer_relative_space(study)
    }

    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        self.inner.sample_relative(study, trial, space)
    }

    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.inner.sample_independent(study, trial, name, dist)
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        if self.fail_state.swap(false, Ordering::SeqCst) {
            Err(Error::Sampler("injected sampler state failure".into()))
        } else {
            Ok(None)
        }
    }

    fn reseed(&self, seed: u64) {
        self.inner.reseed(seed);
    }
}

/// A sampler that answers differently on every call, so that a replayed value
/// is distinguishable from a resampled one.
#[derive(Debug, Default)]
pub(super) struct WalkingSampler {
    /// How many draws have been served.
    calls: AtomicU64,
}

impl Sampler for WalkingSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(SpaceSchema::new())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        let step = self.calls.fetch_add(1, Ordering::SeqCst);
        #[expect(clippy::cast_precision_loss, reason = "a handful of test draws")]
        let unit = (step as f64) / 10.0;
        dist.from_unit(unit)
    }

    fn reseed(&self, _seed: u64) {}
}

/// Prunes every trial at (or after) a fixed step.
#[derive(Debug)]
pub(super) struct PruneAtStep {
    /// The step at which the trial is stopped.
    pub(super) step: u64,
}

impl Scheduler for PruneAtStep {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(if step >= self.step {
            Decision::Prune
        } else {
            Decision::Continue
        })
    }
}

/// Answers one decision, whatever happened.
#[derive(Debug)]
pub(super) struct FixedDecision(pub(super) Decision);

impl Scheduler for FixedDecision {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(self.0.clone())
    }
}

/// Pauses once and fails exactly its first durable scheduler-state capture.
#[derive(Debug)]
pub(super) struct StateFailsOncePauseScheduler {
    fail_state: AtomicBool,
}

impl StateFailsOncePauseScheduler {
    pub(super) fn new() -> Self {
        Self {
            fail_state: AtomicBool::new(true),
        }
    }
}

impl Scheduler for StateFailsOncePauseScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Pause)
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        if self.fail_state.swap(false, Ordering::SeqCst) {
            Err(Error::Scheduler("injected scheduler state failure".into()))
        } else {
            Ok(None)
        }
    }
}

/// Emits a command the loop cannot execute.
#[derive(Debug)]
pub(super) struct CommandingScheduler;

impl Scheduler for CommandingScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        Ok(vec![Command::ResumeTrial(trial.id)])
    }
}

/// Fails to reach a decision, every time.
#[derive(Debug)]
pub(super) struct BrokenScheduler;

impl Scheduler for BrokenScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Err(Error::Scheduler("no idea".into()))
    }
}

/// Forks a child of the first reporting trial exactly once, with a fixed
/// mutation.
#[derive(Debug)]
pub(super) struct ForkOnce {
    pub(super) forked: AtomicBool,
    pub(super) mutation: Assignment,
}

impl Scheduler for ForkOnce {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if self.forked.swap(true, Ordering::SeqCst) {
            return Ok(Decision::Continue);
        }
        Ok(Decision::Fork {
            parent: trial.id,
            mutation: self.mutation.clone(),
        })
    }
}

// ---------------------------------------------------------- fault injection

/// No fault: both doubles below behave exactly like the real thing.
pub(super) const FAULT_NONE: u8 = 0;
/// [`Storage::create_trial`] reports a backend fault.
pub(super) const FAULT_CREATE_TRIAL: u8 = 1;
/// [`Storage::write_params`] reports a backend fault.
pub(super) const FAULT_WRITE_PARAMS: u8 = 2;
/// [`Storage::try_transition`] loses the `Waiting -> Running` race.
pub(super) const FAULT_LOST_RACE: u8 = 3;
/// [`Sampler::infer_relative_space`] fails.
pub(super) const FAULT_INFER_SPACE: u8 = 4;
/// [`Sampler::sample_relative`] reports the space exhausted.
pub(super) const FAULT_SAMPLE_RELATIVE: u8 = 5;

/// Implements the unchanged lifecycle operations for test storage proxies,
/// while allowing reservation and claim fault hooks to stay explicit.
///
/// The long form also takes observation, renewal, finalization-acquire,
/// fenced-mutation and both terminal-commit hooks.
macro_rules! lifecycle_proxy {
    (
        $ty:ty,reserve |
        $reserve_self:ident,
        $reserve_request:ident |
        $reserve_body:block,claim |
        $claim_self:ident,
        $claim_request:ident |
        $claim_body:block $(,)?
    ) => {
        lifecycle_proxy!(
            $ty,
            reserve | $reserve_self,
            $reserve_request | $reserve_body,
            claim | $claim_self,
            $claim_request | $claim_body,
            observe | this,
            trial | { TrialLifecycleStorage::observe(&this.inner, trial) },
            renew | this,
            request | { TrialLifecycleStorage::renew(&this.inner, request) },
            renew_batch | this,
            requests | { TrialLifecycleStorage::renew_batch(&this.inner, requests) },
            terminal_owned | this,
            owner,
            request,
            intent | {
                TrialLifecycleStorage::terminal_with_intent_owned(
                    &this.inner,
                    owner,
                    request,
                    intent,
                )
            },
            acquire | this,
            request | { TrialLifecycleStorage::acquire_finalization(&this.inner, request) },
            release | this,
            token | { TrialLifecycleStorage::release_finalization(&this.inner, token) },
            fenced | this,
            request | { TrialLifecycleStorage::fenced_mutate(&this.inner, request) },
            fenced_owned | this,
            owner,
            request | { TrialLifecycleStorage::mutate_owned(&this.inner, owner, request) },
            terminal | this,
            request,
            intent | { TrialLifecycleStorage::terminal_with_intent(&this.inner, request, intent) },
        );
    };
    (
        $ty:ty,reserve |
        $reserve_self:ident,
        $reserve_request:ident |
        $reserve_body:block,claim |
        $claim_self:ident,
        $claim_request:ident |
        $claim_body:block,observe |
        $observe_self:ident,
        $observe_trial:ident |
        $observe_body:block,renew |
        $renew_self:ident,
        $renew_request:ident |
        $renew_body:block,renew_batch |
        $batch_self:ident,
        $batch_requests:ident |
        $batch_body:block,terminal_owned |
        $terminal_self:ident,
        $terminal_owner:ident,
        $terminal_request:ident,
        $terminal_intent:ident |
        $terminal_body:block,acquire |
        $acquire_self:ident,
        $acquire_request:ident |
        $acquire_body:block,release |
        $release_self:ident,
        $release_token:ident |
        $release_body:block,fenced |
        $fenced_self:ident,
        $fenced_request:ident |
        $fenced_body:block,fenced_owned |
        $owned_self:ident,
        $owned_owner:ident,
        $owned_request:ident |
        $owned_body:block,terminal |
        $free_self:ident,
        $free_request:ident,
        $free_intent:ident |
        $free_body:block $(,)?
    ) => {
        impl TrialLifecycleStorage for $ty {
            fn reserve_and_create_if_budget(
                &self,
                $reserve_request: ReserveAndCreateRequest,
            ) -> Result<ReservationOutcome> {
                let $reserve_self = self;
                $reserve_body
            }

            fn abandon(&self, request: AbandonRequest) -> Result<bool> {
                TrialLifecycleStorage::abandon(&self.inner, request)
            }

            fn observe(&self, $observe_trial: TrialId) -> Result<LeaseObservation> {
                let $observe_self = self;
                $observe_body
            }

            fn observe_finalization(
                &self,
                study: StudyId,
            ) -> Result<crate::storage::FinalizationObservation> {
                TrialLifecycleStorage::observe_finalization(&self.inner, study)
            }

            fn acquire_finalization(
                &self,
                $acquire_request: crate::storage::FinalizationAcquireRequest,
            ) -> Result<crate::storage::FinalizationToken> {
                let $acquire_self = self;
                $acquire_body
            }

            fn renew_finalization(
                &self,
                token: crate::storage::FinalizationToken,
            ) -> Result<crate::storage::FinalizationObservation> {
                TrialLifecycleStorage::renew_finalization(&self.inner, token)
            }

            fn release_finalization(
                &self,
                $release_token: crate::storage::FinalizationToken,
            ) -> Result<()> {
                let $release_self = self;
                $release_body
            }

            fn claim(&self, $claim_request: ClaimRequest) -> Result<TrialOwnerToken> {
                let $claim_self = self;
                $claim_body
            }

            fn renew(&self, $renew_request: RenewRequest) -> Result<LeaseObservation> {
                let $renew_self = self;
                $renew_body
            }

            fn renew_batch(
                &self,
                $batch_requests: &[RenewRequest],
            ) -> Result<Vec<Result<LeaseObservation>>> {
                let $batch_self = self;
                $batch_body
            }

            fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
                TrialLifecycleStorage::fail_stale(&self.inner, request)
            }

            fn fenced_mutate(&self, $fenced_request: FencedMutationRequest) -> Result<()> {
                let $fenced_self = self;
                $fenced_body
            }

            fn terminal(&self, request: TerminalRequest) -> Result<()> {
                TrialLifecycleStorage::terminal(&self.inner, request)
            }

            fn terminal_with_intent(
                &self,
                $free_request: TerminalRequest,
                $free_intent: crate::storage::FinalizationIntent,
            ) -> Result<crate::storage::OutboxKey> {
                let $free_self = self;
                $free_body
            }

            fn terminal_with_intent_owned(
                &self,
                $terminal_owner: crate::storage::FinalizationToken,
                $terminal_request: TerminalRequest,
                $terminal_intent: crate::storage::FinalizationIntent,
            ) -> Result<crate::storage::OutboxKey> {
                let $terminal_self = self;
                $terminal_body
            }

            fn advance_outbox(
                &self,
                request: crate::storage::OutboxAdvanceRequest,
            ) -> Result<crate::storage::OutboxPhase> {
                TrialLifecycleStorage::advance_outbox(&self.inner, request)
            }

            fn mutate_owned(
                &self,
                $owned_owner: crate::storage::FinalizationToken,
                $owned_request: FencedMutationRequest,
            ) -> Result<()> {
                let $owned_self = self;
                $owned_body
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

            fn list_outbox_page(
                &self,
                request: crate::storage::OutboxPageRequest,
            ) -> Result<crate::storage::OutboxPage> {
                TrialLifecycleStorage::list_outbox_page(&self.inner, request)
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
    };
}

/// [`MemStorage`], breakable at one stage at a time.
///
/// It shares its switch with [`FaultySampler`], so one setting selects the
/// failure stage across both seams and a test can walk every reachable failure
/// path of [`Study::ask`] in one loop.
#[derive(Debug)]
pub(super) struct FaultyStorage {
    /// The real backend.
    inner: MemStorage,
    /// Which stage to break, if any.
    fault: Arc<AtomicU8>,
}

impl FaultyStorage {
    /// A backend that breaks whatever `fault` currently selects.
    pub(super) fn new(fault: &Arc<AtomicU8>) -> Self {
        Self {
            inner: MemStorage::new(),
            fault: Arc::clone(fault),
        }
    }

    /// `true` if `fault` is the stage currently selected.
    pub(super) fn breaks(&self, fault: u8) -> bool {
        self.fault.load(Ordering::SeqCst) == fault
    }
}

impl Storage for FaultyStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        if self.breaks(FAULT_CREATE_TRIAL) {
            return Err(Error::Storage("injected: create_trial".into()));
        }
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        if self.breaks(FAULT_LOST_RACE) && to == TrialState::Running {
            // A lost race, which is `Ok(false)` by contract, never an error.
            return Ok(false);
        }
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        if self.breaks(FAULT_WRITE_PARAMS) {
            return Err(Error::Storage("injected: write_params".into()));
        }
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

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

lifecycle_proxy!(
    FaultyStorage,
    reserve | this,
    request | {
        if this.breaks(FAULT_CREATE_TRIAL) {
            Err(Error::Storage("injected: reserve_and_create".into()))
        } else {
            TrialLifecycleStorage::reserve_and_create_if_budget(&this.inner, request)
        }
    },
    claim | this,
    request | {
        if this.breaks(FAULT_WRITE_PARAMS) {
            Err(Error::Storage("injected: atomic parameter claim".into()))
        } else if this.breaks(FAULT_LOST_RACE) {
            Err(Error::LeaseLost)
        } else {
            TrialLifecycleStorage::claim(&this.inner, request)
        }
    },
);

/// [`Random`], breakable at one stage at a time; see [`FaultyStorage`].
#[derive(Debug)]
pub(super) struct FaultySampler {
    /// The real sampler.
    inner: Random,
    /// Which stage to break, if any.
    fault: Arc<AtomicU8>,
}

impl FaultySampler {
    /// A sampler that breaks whatever `fault` currently selects.
    pub(super) fn new(fault: &Arc<AtomicU8>) -> Self {
        Self {
            inner: Random::new(),
            fault: Arc::clone(fault),
        }
    }

    /// `true` if `fault` is the stage currently selected.
    pub(super) fn breaks(&self, fault: u8) -> bool {
        self.fault.load(Ordering::SeqCst) == fault
    }
}

impl Sampler for FaultySampler {
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        if self.breaks(FAULT_INFER_SPACE) {
            return Err(Error::Sampler("injected: infer_relative_space".into()));
        }
        self.inner.infer_relative_space(study)
    }

    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        if self.breaks(FAULT_SAMPLE_RELATIVE) {
            return Err(Error::SpaceExhausted);
        }
        self.inner.sample_relative(study, trial, space)
    }

    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.inner.sample_independent(study, trial, name, dist)
    }

    fn reseed(&self, seed: u64) {
        self.inner.reseed(seed);
    }
}

/// [`MemStorage`] whose `n`-th `create_trial` faults, exactly once.
///
/// Only the worker-cancellation test needs it, and that test needs threads.
#[cfg(feature = "system")]
#[derive(Debug)]
pub(super) struct FaultOnce {
    /// The real backend.
    inner: MemStorage,
    /// How many `create_trial` calls have been served.
    calls: AtomicUsize,
    /// Which call number faults.
    fault_at: usize,
}

#[cfg(feature = "system")]
impl FaultOnce {
    /// A backend whose `fault_at`-th `create_trial` fails.
    pub(super) fn new(fault_at: usize) -> Self {
        Self {
            inner: MemStorage::new(),
            calls: AtomicUsize::new(0),
            fault_at,
        }
    }
}

#[cfg(feature = "system")]
impl Storage for FaultOnce {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        if self.calls.fetch_add(1, Ordering::SeqCst) + 1 == self.fault_at {
            return Err(Error::Storage("injected: the backend went away".into()));
        }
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

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

#[cfg(feature = "system")]
lifecycle_proxy!(
    FaultOnce,
    reserve | this,
    request | {
        if this.calls.fetch_add(1, Ordering::SeqCst) + 1 == this.fault_at {
            Err(Error::Storage("injected: the backend went away".into()))
        } else {
            TrialLifecycleStorage::reserve_and_create_if_budget(&this.inner, request)
        }
    },
    claim | this,
    request | { TrialLifecycleStorage::claim(&this.inner, request) },
);

/// [`MemStorage`] plus counters, to observe how chatty the loop is.
#[derive(Debug)]
pub(super) struct CountingStorage {
    /// The real backend.
    inner: MemStorage,
    /// How many parameter batches were written.
    pub(super) write_params: AtomicUsize,
    /// How many incremental reads were made.
    pub(super) syncs: AtomicUsize,
}

impl CountingStorage {
    /// An empty counting backend.
    pub(super) fn new() -> Self {
        Self {
            inner: MemStorage::new(),
            write_params: AtomicUsize::new(0),
            syncs: AtomicUsize::new(0),
        }
    }
}

impl Storage for CountingStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        self.write_params.fetch_add(1, Ordering::SeqCst);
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

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        self.syncs.fetch_add(1, Ordering::SeqCst);
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

lifecycle_proxy!(
    CountingStorage,
    reserve | this,
    request | { TrialLifecycleStorage::reserve_and_create_if_budget(&this.inner, request) },
    claim | this,
    request | {
        if !request.params.is_empty() {
            this.write_params.fetch_add(1, Ordering::SeqCst);
        }
        TrialLifecycleStorage::claim(&this.inner, request)
    },
);

/// [`MemStorage`] whose lease renewal, claim and terminal commit are steered by
/// a shared [`LeaseHooks`].
#[cfg(feature = "system")]
#[derive(Debug)]
pub(super) struct HookedStorage {
    /// The real backend.
    inner: MemStorage,
    /// What to inject and what was observed.
    hooks: Arc<LeaseHooks>,
}

#[cfg(feature = "system")]
impl HookedStorage {
    /// A backend driven by `hooks`.
    pub(super) fn new(hooks: &Arc<LeaseHooks>) -> Self {
        Self {
            inner: MemStorage::new(),
            hooks: Arc::clone(hooks),
        }
    }
}

/// Injections and observations shared by a [`HookedStorage`] and its test.
#[cfg(feature = "system")]
#[derive(Debug, Default)]
pub(super) struct LeaseHooks {
    /// Transient (not `LeaseLost`) renewal errors still to inject.
    pub(super) renew_failures: AtomicUsize,
    /// Renewals still to panic on the renewer thread, which marks the lease
    /// lost without the backend proving another owner.
    pub(super) renew_panics: AtomicUsize,
    /// Renewals still to answer `LeaseLost` while storage keeps the trial
    /// under this owner, so only the local guard believes it lost.
    pub(super) renew_fenced: AtomicUsize,
    /// Claims still to refuse with a backend fault, before reaching storage.
    pub(super) claim_failures: AtomicUsize,
    /// Lease observations still to refuse with a backend fault.
    pub(super) observe_failures: AtomicUsize,
    /// Every study snapshot read.
    pub(super) snapshots: AtomicUsize,
    /// Study snapshot reads still to refuse with a backend fault.
    pub(super) snapshot_failures: AtomicUsize,
    /// `atune.lineage` record reads still to refuse with a backend fault.
    pub(super) lineage_read_failures: AtomicUsize,
    /// After the next successful claim, the claiming thread's next
    /// `trial_lifecycle()` answers `None` exactly once, so its lease startup
    /// fails after a durable claim.
    pub(super) hide_lifecycle_after_claim: AtomicBool,
    /// Whether an owned terminal commit waits for the trial renewer to settle.
    pub(super) probe_terminal: AtomicBool,
    /// Terminal commits (owned or state-free) still to refuse with a backend
    /// fault, before reaching storage.
    pub(super) terminal_failures: AtomicUsize,
    /// Owned terminal commits still to send under a stale study finalization
    /// owner (the next fence), which storage refuses with `LeaseLost` while
    /// the trial stays `Running` under its own token.
    pub(super) stale_finalization_owners: AtomicUsize,
    /// Owned terminal commits still to commit and then report as failed, as
    /// a lost response would.
    pub(super) terminal_lost_responses: AtomicUsize,
    /// Fenced mutations (a pause among them) still to refuse with a backend
    /// fault, before reaching storage.
    pub(super) fenced_failures: AtomicUsize,
    /// Study finalization releases still to hold until the trial renewer has
    /// renewed twice more, as a slow cleanup rescan would.
    pub(super) renewals_during_release: AtomicUsize,
    /// Errors the next study finalization acquisitions return, in order,
    /// before reaching storage; an empty script passes every call through.
    pub(super) acquire_script: Mutex<VecDeque<Error>>,
    /// Answers for the next trial reservations, in order: `Some` refuses the
    /// call with that error before reaching storage, `None` passes it
    /// through; an empty script passes every call through.
    pub(super) reserve_script: Mutex<VecDeque<Option<Error>>>,
    /// Fenced mutations still to commit and then report as failed, as a
    /// lost response would.
    pub(super) fenced_lost_responses: AtomicUsize,
    /// Every state-free (`terminal_with_intent`) terminal commit attempt.
    pub(super) state_free_terminals: AtomicUsize,
    /// Renewal progress, guarded for [`LeaseHooks::wait_until`].
    pub(super) progress: Mutex<LeaseProgress>,
    /// Signalled on every change of `progress`.
    changed: Condvar,
}

/// What the renewer did, as seen by [`HookedStorage`].
#[cfg(feature = "system")]
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct LeaseProgress {
    /// Every `renew` call.
    pub(super) renewals: usize,
    /// `renew` calls that began after an owned terminal commit began.
    pub(super) renewals_after_terminal: usize,
    /// Whether an owned terminal commit began.
    pub(super) terminal_started: bool,
    /// Whether a thread that called `renew` has exited.
    pub(super) renewer_exited: bool,
    /// Every `renew_batch` call.
    pub(super) batches: usize,
    /// Requests across every `renew_batch` call.
    pub(super) batched: usize,
    /// `renew` calls made outside any `renew_batch`.
    pub(super) unbatched: usize,
}

#[cfg(feature = "system")]
thread_local! {
    /// Installed on a renewer thread by its first `renew`; dropped (and so
    /// reporting the exit) when that thread ends, before its join returns.
    static RENEWER_EXIT: RefCell<Option<RenewerExit>> =
        const { RefCell::new(None) };
    /// Set on a thread while its `renew_batch` renews request by request.
    static IN_RENEW_BATCH: Cell<bool> = const { Cell::new(false) };
    /// Armed on the claiming thread by `hide_lifecycle_after_claim`.
    static HIDE_LIFECYCLE_ONCE: Cell<bool> = const { Cell::new(false) };
}

/// Consumes one pending injection from `counter`; `true` when one was left.
#[cfg(feature = "system")]
pub(super) fn take_one(counter: &AtomicUsize) -> bool {
    // A checked decrement, spelled as a compare-exchange loop because
    // `fetch_update` is deprecated and its replacement, `try_update`, is
    // newer than the 1.92 MSRV.
    let mut left = counter.load(Ordering::SeqCst);
    loop {
        let Some(next) = left.checked_sub(1) else {
            return false;
        };
        match counter.compare_exchange_weak(left, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(actual) => left = actual,
        }
    }
}

/// Makes this thread's next `trial_lifecycle()` on a [`HookedStorage`] answer
/// `None`, exactly once.
#[cfg(feature = "system")]
pub(super) fn hide_lifecycle_once_on_this_thread() {
    HIDE_LIFECYCLE_ONCE.with(|hide| hide.set(true));
}

/// Reports a renewer thread's exit to its [`LeaseHooks`].
#[cfg(feature = "system")]
#[derive(Debug)]
pub(super) struct RenewerExit(Arc<LeaseHooks>);

#[cfg(feature = "system")]
impl Drop for RenewerExit {
    fn drop(&mut self) {
        self.0.update(|progress| progress.renewer_exited = true);
    }
}

#[cfg(feature = "system")]
impl LeaseHooks {
    /// Diagnostic bound for a hung test, never a pass condition.
    const DIAGNOSTIC: time::Duration = time::Duration::from_mins(2);

    pub(super) fn update(&self, change: impl FnOnce(&mut LeaseProgress)) {
        let mut progress = self.progress.lock().expect("lease progress mutex poisoned");
        change(&mut progress);
        self.changed.notify_all();
    }

    /// The current progress.
    pub(super) fn progress(&self) -> LeaseProgress {
        *self.progress.lock().expect("lease progress mutex poisoned")
    }

    /// Blocks until `done` holds, panicking only after a diagnostic timeout.
    pub(super) fn wait_until(
        &self,
        what: &str,
        done: impl Fn(&LeaseProgress) -> bool,
    ) -> LeaseProgress {
        let progress = self.progress.lock().expect("lease progress mutex poisoned");
        let (progress, timeout) = self
            .changed
            .wait_timeout_while(progress, Self::DIAGNOSTIC, |progress| !done(progress))
            .expect("lease progress mutex poisoned");
        assert!(
            !timeout.timed_out(),
            "diagnostic timeout waiting for {what}"
        );
        *progress
    }

    /// Records one renewal; `true` when it must fail transiently.
    pub(super) fn on_renew(self: &Arc<Self>) -> bool {
        RENEWER_EXIT.with(|exit| {
            exit.borrow_mut()
                .get_or_insert_with(|| RenewerExit(Arc::clone(self)));
        });
        let batched = IN_RENEW_BATCH.get();
        self.update(|progress| {
            progress.renewals += 1;
            progress.unbatched += usize::from(!batched);
            if progress.terminal_started {
                progress.renewals_after_terminal += 1;
            }
        });
        take_one(&self.renew_failures)
    }

    /// Records one batch of `size` requests, renewed one by one by `renew`.
    pub(super) fn renew_batch(
        &self,
        requests: &[RenewRequest],
        renew: impl Fn(RenewRequest) -> Result<LeaseObservation>,
    ) -> Vec<Result<LeaseObservation>> {
        self.update(|progress| {
            progress.batches += 1;
            progress.batched += requests.len();
        });
        IN_RENEW_BATCH.set(true);
        let results: Vec<Result<LeaseObservation>> =
            requests.iter().map(|request| renew(*request)).collect();
        IN_RENEW_BATCH.set(false);
        results
    }
}

#[cfg(feature = "system")]
impl Storage for HookedStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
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

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        if let Scope::Named(_, name) = scope
            && name
                .strip_prefix(lineage::LINEAGE_BLOB_KIND)
                .is_some_and(|rest| rest.starts_with('.'))
            && take_one(&self.hooks.lineage_read_failures)
        {
            return Err(Error::Storage("injected: lineage read".into()));
        }
        self.inner.get_state(scope)
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        self.hooks.snapshots.fetch_add(1, Ordering::SeqCst);
        if take_one(&self.hooks.snapshot_failures) {
            return Err(Error::Storage("injected snapshot failure".into()));
        }
        self.inner.read_snapshot(request)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        if HIDE_LIFECYCLE_ONCE.with(|hide| hide.replace(false)) {
            return None;
        }
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

#[cfg(feature = "system")]
lifecycle_proxy!(
    HookedStorage,
    reserve | this,
    request | {
        let scripted = this
            .hooks
            .reserve_script
            .lock()
            .expect("reservation script mutex poisoned")
            .pop_front();
        match scripted {
            Some(Some(error)) => Err(error),
            Some(None) | None => {
                TrialLifecycleStorage::reserve_and_create_if_budget(&this.inner, request)
            }
        }
    },
    claim | this,
    request | {
        if take_one(&this.hooks.claim_failures) {
            return Err(Error::Storage("injected claim failure".into()));
        }
        let token = TrialLifecycleStorage::claim(&this.inner, request)?;
        if this
            .hooks
            .hide_lifecycle_after_claim
            .swap(false, Ordering::SeqCst)
        {
            hide_lifecycle_once_on_this_thread();
        }
        Ok(token)
    },
    observe | this,
    trial | {
        if take_one(&this.hooks.observe_failures) {
            return Err(Error::Storage("injected observe failure".into()));
        }
        TrialLifecycleStorage::observe(&this.inner, trial)
    },
    renew | this,
    request | {
        if this.hooks.on_renew() {
            return Err(Error::Storage("injected transient renewal failure".into()));
        }
        assert!(
            !take_one(&this.hooks.renew_panics),
            "injected renewal worker panic"
        );
        if take_one(&this.hooks.renew_fenced) {
            return Err(Error::LeaseLost);
        }
        TrialLifecycleStorage::renew(&this.inner, request)
    },
    renew_batch | this,
    requests | {
        Ok(this.hooks.renew_batch(requests, |request| {
            TrialLifecycleStorage::renew(this, request)
        }))
    },
    terminal_owned | this,
    owner,
    request,
    intent | {
        if take_one(&this.hooks.terminal_failures) {
            return Err(Error::Storage(
                "injected owned terminal commit failure".into(),
            ));
        }
        let owner = if take_one(&this.hooks.stale_finalization_owners) {
            FinalizationToken::new(owner.study(), owner.fence().wrapping_add(1))
        } else {
            owner
        };
        let probe = this.hooks.probe_terminal.load(Ordering::SeqCst);
        if probe {
            this.hooks
                .update(|progress| progress.terminal_started = true);
        }
        let committed =
            TrialLifecycleStorage::terminal_with_intent_owned(&this.inner, owner, request, intent);
        if probe {
            // A live renewer ticks again within its interval; a joined one
            // has already reported its exit. Either way this returns.
            this.hooks
                .wait_until("the trial renewer to tick or exit", |progress| {
                    progress.renewer_exited || progress.renewals_after_terminal > 0
                });
        }
        if committed.is_ok() && take_one(&this.hooks.terminal_lost_responses) {
            return Err(Error::Storage(
                "injected: owned terminal response lost".into(),
            ));
        }
        committed
    },
    acquire | this,
    request | {
        let scripted = this
            .hooks
            .acquire_script
            .lock()
            .expect("finalization script mutex poisoned")
            .pop_front();
        match scripted {
            Some(error) => Err(error),
            None => TrialLifecycleStorage::acquire_finalization(&this.inner, request),
        }
    },
    release | this,
    token | {
        if take_one(&this.hooks.renewals_during_release) {
            // A live renewer ticks within its interval; a stopped one never
            // does, and this times out.
            let seen = this.hooks.progress().renewals;
            this.hooks.wait_until(
                "two trial renewals during the finalization cleanup",
                |progress| progress.renewals >= seen + 2,
            );
        }
        TrialLifecycleStorage::release_finalization(&this.inner, token)
    },
    fenced | this,
    request | {
        if take_one(&this.hooks.fenced_failures) {
            return Err(Error::Storage("injected fenced mutation failure".into()));
        }
        let committed = TrialLifecycleStorage::fenced_mutate(&this.inner, request);
        if committed.is_ok() && take_one(&this.hooks.fenced_lost_responses) {
            return Err(Error::Storage(
                "injected: fenced mutation response lost".into(),
            ));
        }
        committed
    },
    fenced_owned | this,
    owner,
    request | {
        if take_one(&this.hooks.fenced_failures) {
            return Err(Error::Storage(
                "injected owned fenced mutation failure".into(),
            ));
        }
        TrialLifecycleStorage::mutate_owned(&this.inner, owner, request)
    },
    terminal | this,
    request,
    intent | {
        this.hooks
            .state_free_terminals
            .fetch_add(1, Ordering::SeqCst);
        if take_one(&this.hooks.terminal_failures) {
            return Err(Error::Storage(
                "injected state-free terminal commit failure".into(),
            ));
        }
        TrialLifecycleStorage::terminal_with_intent(&this.inner, request, intent)
    },
);

/// Pauses the trial numbered `number` on its report and records its id in
/// `paused`; every other trial continues.
pub(super) fn pause_trial_number(
    trial: &TrialMeta,
    number: u64,
    paused: &Mutex<Option<TrialId>>,
) -> Decision {
    if trial.number.get() != number {
        return Decision::Continue;
    }
    *paused.lock().unwrap() = Some(trial.id);
    Decision::Pause
}
