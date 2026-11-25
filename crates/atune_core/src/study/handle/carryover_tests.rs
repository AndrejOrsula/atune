//! A fault before lifecycle reservation creates no durable record and must
//! not burn a `max_trials` slot. Once reservation creates a record, the
//! global budget counts it even if later startup fails.

use super::Study;
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::space::{Assignment, ParamValue, Scale};
use crate::storage::{
    AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationIntent, FinalizationObservation, FinalizationToken,
    FinalizedStateRequest, LeaseObservation, MemStorage, OutboxAdvanceRequest,
    OutboxEffectCompletion, OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord, ParamWrite,
    RenewRequest, ReplacementOutcome, ReservationOutcome, ReserveAndCreateRequest, Scope,
    StateBlob, Storage, SyncPage, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use crate::study::{Budget, StudyConfig};
use crate::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};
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
    /// How many lifecycle budget checks report exhaustion before delegating.
    exhausted: AtomicUsize,
}

impl FaultCreate {
    fn new(faults: usize) -> Self {
        Self {
            inner: MemStorage::new(),
            seen: AtomicUsize::new(0),
            faults,
            exhausted: AtomicUsize::new(0),
        }
    }

    fn with_exhaustions(faults: usize, exhausted: usize) -> Self {
        Self {
            inner: MemStorage::new(),
            seen: AtomicUsize::new(0),
            faults,
            exhausted: AtomicUsize::new(exhausted),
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
    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        if self.seen.fetch_add(1, Ordering::SeqCst) < self.faults {
            return Err(Error::Storage("injected: create_trial faulted".into()));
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

impl TrialLifecycleStorage for FaultCreate {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let mut remaining = self.exhausted.load(Ordering::SeqCst);
        while remaining != 0 {
            match self.exhausted.compare_exchange_weak(
                remaining,
                remaining - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return Ok(ReservationOutcome::Exhausted),
                Err(actual) => remaining = actual,
            }
        }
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

    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        TrialLifecycleStorage::observe_finalization(&self.inner, study)
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        TrialLifecycleStorage::acquire_finalization(&self.inner, request)
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        TrialLifecycleStorage::renew_finalization(&self.inner, token)
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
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
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        TrialLifecycleStorage::terminal_with_intent(&self.inner, request, intent)
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        TrialLifecycleStorage::terminal_with_intent_owned(&self.inner, owner, request, intent)
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        TrialLifecycleStorage::advance_outbox(&self.inner, request)
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        TrialLifecycleStorage::mutate_owned(&self.inner, owner, request)
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        operation: crate::OperationId,
    ) -> Result<OutboxPhase> {
        TrialLifecycleStorage::advance_outbox_owned(&self.inner, owner, request, operation)
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        TrialLifecycleStorage::get_outbox(&self.inner, key)
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        TrialLifecycleStorage::list_outbox(&self.inner)
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        TrialLifecycleStorage::complete_outbox_effect(&self.inner, request)
    }

    fn create_replacement(&self, effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        TrialLifecycleStorage::create_replacement(&self.inner, effect)
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        TrialLifecycleStorage::put_finalized_state(&self.inner, request)
    }
}

/// A study whose backend faults `faults` asks, with a budget of `budget`.
fn study(faults: usize, budget: u64) -> Study {
    Study::builder()
        .storage(Arc::new(FaultCreate::new(faults)))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(budget))
        .create(StudyConfig::new("carryover").with_seed(1))
        .unwrap()
}

#[test]
fn backend_budget_exhaustion_keeps_queued_template_for_next_ask() {
    let backend = Arc::new(FaultCreate::with_exhaustions(0, 1));
    let study = Study::builder()
        .storage(backend)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .create(StudyConfig::new("backend-budget-carryover").with_seed(1))
        .unwrap();
    let mut fixed = Assignment::new();
    fixed.insert("x", ParamValue::F64(0.125));
    study
        .enqueue(TrialTemplate::new_with_fixed_params(fixed))
        .unwrap();

    assert!(study.ask().unwrap().is_none());

    let mut ctx = study
        .ask()
        .unwrap()
        .expect("the later ask should claim the released local slot");
    assert!(
        (ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap() - 0.125).abs() < 1e-12,
        "the queued template must be the next trial handed out"
    );
    study.tell(ctx, 0.125.into()).unwrap();
}

#[test]
fn a_failed_ask_does_not_consume_a_trial_slot() {
    let study = study(1, 2);

    // The first ask hits the injected fault.
    let _ = study.ask().expect_err("the injected fault must surface");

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
