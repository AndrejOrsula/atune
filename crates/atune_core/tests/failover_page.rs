//! Failover's bounded outbox traversal and all-or-nothing replay probes.

#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "the test uses small deterministic fixtures"
)]

use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
    FinalizationIntent, FinalizedStateRequest, LeaseObservation, MemStorage, OutboxAdvanceRequest,
    OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage, OutboxPageItem, OutboxPageRequest,
    OutboxPhase, RenewRequest, ReplacementOutcome, ReplacementSpec, ReservationOutcome,
    ReserveAndCreateRequest, Scope, StateBlob, Storage, TerminalRequest, TrialLifecycleStorage,
    TrialOwnerToken,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// A lifecycle adapter that deliberately exposes only the page capability for
/// outbox reads. Other operations delegate to the reference backend.
struct ScriptedLifecycle {
    inner: Arc<MemStorage>,
    pages: Mutex<VecDeque<Result<OutboxPage>>>,
    replacement_calls: Arc<AtomicUsize>,
}

impl ScriptedLifecycle {
    fn delegate(&self) -> &dyn TrialLifecycleStorage {
        self.inner
            .trial_lifecycle()
            .expect("memory lifecycle capability")
    }
}

impl TrialLifecycleStorage for ScriptedLifecycle {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        self.delegate().reserve_and_create_if_budget(request)
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        self.delegate().abandon(request)
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.delegate().observe(trial)
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        self.delegate().claim(request)
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        self.delegate().renew(request)
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        self.delegate().fail_stale(request)
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        self.delegate().fenced_mutate(request)
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        self.delegate().terminal(request)
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<atune_core::storage::OutboxRecord>> {
        self.delegate().get_outbox(key)
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        let scripted = self.pages.lock().expect("page script lock").pop_front();
        if let Some(page) = scripted {
            return page;
        }
        self.delegate().list_outbox_page(request)
    }

    fn create_replacement(&self, effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        self.replacement_calls.fetch_add(1, Ordering::SeqCst);
        self.delegate().create_replacement(effect)
    }
}

struct ScriptedStorage {
    inner: Arc<MemStorage>,
    lifecycle: ScriptedLifecycle,
}

impl ScriptedStorage {
    fn new(inner: Arc<MemStorage>, pages: Vec<Result<OutboxPage>>) -> (Self, Arc<AtomicUsize>) {
        let replacement_calls = Arc::new(AtomicUsize::new(0));
        let lifecycle = ScriptedLifecycle {
            inner: Arc::clone(&inner),
            pages: Mutex::new(pages.into_iter().collect()),
            replacement_calls: Arc::clone(&replacement_calls),
        };
        (Self { inner, lifecycle }, replacement_calls)
    }
}

impl Storage for ScriptedStorage {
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
        Some(&self.lifecycle)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

fn study(storage: &MemStorage, name: &str) -> StudyId {
    storage
        .create_study(StudyConfig::new(name))
        .expect("study creation")
}

fn failed_replacement(storage: &MemStorage, study: StudyId, worker: u64) -> (TrialId, OutboxKey) {
    let lifecycle = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .expect("reserve source trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            atune_core::storage::ClaimTarget::Reservation(reservation),
            WorkerId::new(worker),
            0,
        ))
        .expect("claim source trial");
    let source = token.trial_id();
    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
        7,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(source)),
    ));
    let observation = lifecycle.observe(source).expect("source observation");
    assert!(
        lifecycle
            .fail_stale(
                FailStaleRequest::new(observation, 0, 0, "test stale source").with_intent(intent),
            )
            .expect("fail source")
    );
    (
        source,
        OutboxKey::new(source, WorkerId::new(worker), observation.epoch()),
    )
}

fn first_page(storage: &MemStorage, study: StudyId) -> OutboxPage {
    storage
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .list_outbox_page(OutboxPageRequest::new_with_defaults(study))
        .expect("first page")
}

fn assert_no_replay(
    storage: &MemStorage,
    source: TrialId,
    calls: &AtomicUsize,
    expected_trials: usize,
) {
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "no effect replay after rejection"
    );
    assert_eq!(storage.trial_count().expect("trial count"), expected_trials);
    let outbox = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .list_outbox()
        .expect("outbox")
        .into_iter()
        .find(|record| record.key.trial_id() == source)
        .expect("source outbox");
    assert_eq!(outbox.completed_effects, [] as [OutboxEffectKey; 0]);
}

#[test]
fn page_only_backend_does_not_require_legacy_outbox_listing() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-only");
    let (_source, key) = failed_replacement(&inner, study, 1);
    let (storage, calls) = ScriptedStorage::new(Arc::clone(&inner), Vec::new());

    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("scripted lifecycle")
            .list_outbox(),
        Err(Error::Unsupported(_))
    ));
    atune_core::storage::fail_over_stale(
        &storage,
        study,
        0,
        &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
    )
    .expect("page traversal and replay");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let outbox = inner
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .get_outbox(key)
        .expect("outbox read")
        .expect("source outbox");
    assert_eq!(outbox.completed_effects.len(), 1);
}

#[test]
fn late_page_error_leaves_all_destination_effects_unmodified() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-error");
    let (source, _) = failed_replacement(&inner, study, 1);
    let valid = first_page(&inner, study);
    let item = valid.items[0].clone();
    let first = OutboxPage::new(vec![item.clone()], Some(item.cursor), valid.horizon, true);
    let (storage, calls) = ScriptedStorage::new(
        Arc::clone(&inner),
        vec![
            Ok(first),
            Err(Error::Storage("late page read failed".into())),
        ],
    );

    assert!(matches!(
        atune_core::storage::fail_over_stale(
            &storage,
            study,
            0,
            &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
        ),
        Err(Error::Storage(message)) if message == "late page read failed"
    ));
    assert_no_replay(&inner, source, &calls, 1);
}

#[test]
fn done_completed_replacement_is_retained_and_replayed_idempotently() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-done");
    let (source, key) = failed_replacement(&inner, study, 1);
    let lifecycle = inner
        .trial_lifecycle()
        .expect("memory lifecycle capability");
    let effect = OutboxEffectKey::new(key, 7);
    let created = match lifecycle
        .create_replacement(effect)
        .expect("create replacement")
    {
        ReplacementOutcome::Created(reservation)
        | ReplacementOutcome::AlreadyCreated(reservation) => reservation.trial_id(),
        ReplacementOutcome::Exhausted => panic!("replacement budget unexpectedly exhausted"),
    };
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, phase))
            .expect("advance done outbox");
    }
    assert_eq!(
        lifecycle
            .get_outbox(key)
            .expect("done outbox")
            .unwrap()
            .phase,
        OutboxPhase::Done
    );
    let before = inner.trial_count().expect("trial count");

    let (storage, calls) = ScriptedStorage::new(Arc::clone(&inner), Vec::new());
    atune_core::storage::fail_over_stale(
        &storage,
        study,
        0,
        &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
    )
    .expect("done effect replay");
    atune_core::storage::fail_over_stale(
        &storage,
        study,
        1,
        &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
    )
    .expect("idempotent done effect replay");

    assert_eq!(inner.trial_count().expect("trial count"), before);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        lifecycle
            .get_outbox(key)
            .expect("done outbox")
            .unwrap()
            .completed_effects,
        vec![effect]
    );
    assert_eq!(
        inner.get_trial(created).expect("replacement").state,
        TrialState::Waiting
    );
    assert_eq!(source, key.trial_id());
}

#[test]
fn post_terminal_state_update_keeps_failover_cursor_valid() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-finalized-state");
    let (source, key) = failed_replacement(&inner, study, 1);
    let terminal_seq = inner
        .sync(study, Cursor::BEGIN)
        .expect("terminal sync")
        .0
        .into_iter()
        .find(|delta| delta.trial.id == source)
        .expect("terminal delta")
        .seq;
    inner
        .set_study_user_attr(study, "post_terminal_attr", serde_json::json!(true))
        .expect("post-terminal study attribute");
    let trial_scope = Scope::Trial(source);
    let before_state = inner
        .get_state(trial_scope.clone())
        .expect("initial trial state");
    assert!(matches!(
        inner.put_state(
            trial_scope.clone(),
            StateBlob::new("fan", 1, serde_json::json!({"post_terminal_raw": true})),
        ),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(
        inner.get_state(trial_scope).expect("unchanged trial state"),
        before_state
    );
    inner
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .put_finalized_state(FinalizedStateRequest::new(
            source,
            Scope::Trial(source),
            StateBlob::new("fan", 1, serde_json::json!({"post_terminal": true})),
        ))
        .expect("post-terminal state update");
    let after_seq = inner
        .sync(study, Cursor::BEGIN)
        .expect("post-terminal sync")
        .0
        .into_iter()
        .find(|delta| delta.trial.id == source)
        .expect("post-terminal delta")
        .seq;
    assert_eq!(
        after_seq, terminal_seq,
        "post-terminal writes move no trial seq"
    );
    let (storage, calls) = ScriptedStorage::new(Arc::clone(&inner), Vec::new());

    atune_core::storage::fail_over_stale(
        &storage,
        study,
        0,
        &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
    )
    .expect("post-terminal state does not invalidate outbox cursor");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        inner
            .trial_lifecycle()
            .expect("memory lifecycle capability")
            .get_outbox(key)
            .expect("outbox read")
            .expect("source outbox")
            .completed_effects,
        vec![OutboxEffectKey::new(key, 7)]
    );
    assert_eq!(
        inner
            .get_state(Scope::Trial(source))
            .expect("finalized state read"),
        Some(StateBlob::new(
            "fan",
            1,
            serde_json::json!({"post_terminal": true})
        ))
    );
}

#[test]
fn terminal_trial_attribute_mutation_is_rejected_without_sequence_change() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-terminal-attr");
    let (source, _) = failed_replacement(&inner, study, 1);
    let before_trial = inner.get_trial(source).expect("terminal trial");
    let before_deltas = inner.sync(study, Cursor::BEGIN).expect("terminal sync").0;

    assert!(matches!(
        inner.set_trial_user_attr(source, "post_terminal", serde_json::json!(true)),
        Err(Error::Conflict(_) | Error::Unsupported(_))
    ));
    assert_eq!(
        inner.get_trial(source).expect("unchanged terminal trial"),
        before_trial
    );
    assert_eq!(
        inner.sync(study, Cursor::BEGIN).expect("unchanged sync").0,
        before_deltas
    );
}

#[test]
fn horizon_change_between_pages_is_rejected_before_replay() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-horizon-tamper");
    let (source_a, _) = failed_replacement(&inner, study, 1);
    let (source_b, _) = failed_replacement(&inner, study, 2);
    let valid = first_page(&inner, study);
    assert_eq!(valid.items.len(), 2);
    let first = valid.items[0].clone();
    let mut second = valid.items[1].clone();
    second.cursor = atune_core::storage::OutboxCursor::new(
        study,
        valid.horizon + 1,
        second.cursor.position(),
        second.cursor.key(),
    );
    let first_page = OutboxPage::new(vec![first.clone()], Some(first.cursor), valid.horizon, true);
    let second_page = OutboxPage::new(vec![second], None, valid.horizon + 1, false);
    let (storage, calls) =
        ScriptedStorage::new(Arc::clone(&inner), vec![Ok(first_page), Ok(second_page)]);

    assert!(matches!(
        atune_core::storage::fail_over_stale(
            &storage,
            study,
            0,
            &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
        ),
        Err(Error::Conflict(_))
    ));
    assert_no_replay(&inner, source_a, &calls, 2);
    assert!(
        inner
            .trial_lifecycle()
            .expect("memory lifecycle capability")
            .get_outbox(OutboxKey::new(source_b, WorkerId::new(2), 1))
            .expect("second outbox")
            .is_some()
    );
}

#[test]
fn reverse_page_order_is_rejected_before_replay() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-order-tamper");
    let (source, _) = failed_replacement(&inner, study, 1);
    let (_, _) = failed_replacement(&inner, study, 2);
    let mut valid = first_page(&inner, study);
    valid.items.reverse();
    let (storage, calls) = ScriptedStorage::new(
        Arc::clone(&inner),
        vec![Ok(OutboxPage::new(valid.items, None, valid.horizon, false))],
    );

    assert!(matches!(
        atune_core::storage::fail_over_stale(
            &storage,
            study,
            0,
            &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
        ),
        Err(Error::Conflict(_))
    ));
    assert_no_replay(&inner, source, &calls, 2);
}

#[test]
fn cursor_tampering_is_rejected_before_replay() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-cursor-tamper");
    let (source, _) = failed_replacement(&inner, study, 1);
    let valid = first_page(&inner, study);
    let item = valid.items[0].clone();
    let tampered = OutboxPageItem::new(
        atune_core::storage::OutboxCursor::new(
            study,
            valid.horizon,
            item.cursor.position(),
            OutboxKey::new(
                item.record.key.trial_id(),
                WorkerId::new(999),
                item.record.key.epoch(),
            ),
        ),
        item.record,
    );
    let (storage, calls) = ScriptedStorage::new(
        Arc::clone(&inner),
        vec![Ok(OutboxPage::new(
            vec![tampered],
            None,
            valid.horizon,
            false,
        ))],
    );

    assert!(matches!(
        atune_core::storage::fail_over_stale(
            &storage,
            study,
            0,
            &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
        ),
        Err(Error::Conflict(_))
    ));
    assert_no_replay(&inner, source, &calls, 1);
}

#[test]
fn cursor_terminal_sequence_tampering_is_rejected_before_replay() {
    let inner = Arc::new(MemStorage::new());
    let study = study(&inner, "failover-page-sequence-tamper");
    let (source, _) = failed_replacement(&inner, study, 1);
    let valid = first_page(&inner, study);
    let item = valid.items[0].clone();
    let tampered = OutboxPageItem::new(
        atune_core::storage::OutboxCursor::new(
            study,
            valid.horizon,
            item.cursor.position().saturating_sub(1),
            item.cursor.key(),
        ),
        item.record,
    );
    let (storage, calls) = ScriptedStorage::new(
        Arc::clone(&inner),
        vec![Ok(OutboxPage::new(
            vec![tampered],
            None,
            valid.horizon,
            false,
        ))],
    );

    assert!(matches!(
        atune_core::storage::fail_over_stale(
            &storage,
            study,
            0,
            &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
        ),
        Err(Error::Conflict(_))
    ));
    assert_no_replay(&inner, source, &calls, 1);
}

#[test]
fn foreign_record_in_a_page_is_excluded_from_replay() {
    let inner = Arc::new(MemStorage::new());
    let target_study = study(&inner, "failover-page-target");
    let foreign_study = study(&inner, "failover-page-foreign");
    let (foreign_source, foreign_key) = failed_replacement(&inner, foreign_study, 1);
    let foreign_page = first_page(&inner, foreign_study);
    let foreign_item = foreign_page.items[0].clone();
    // Keep the record's globally unique key, but bind the transport cursor to
    // the requested study. Failover must still scope by the trial's owner.
    let leaked_item = OutboxPageItem::new(
        atune_core::storage::OutboxCursor::new(
            target_study,
            foreign_page.horizon,
            foreign_item.cursor.position(),
            foreign_item.record.key,
        ),
        foreign_item.record,
    );
    let (storage, calls) = ScriptedStorage::new(
        Arc::clone(&inner),
        vec![Ok(OutboxPage::new(
            vec![leaked_item],
            None,
            foreign_page.horizon,
            false,
        ))],
    );

    atune_core::storage::fail_over_stale(
        &storage,
        target_study,
        0,
        &atune_core::storage::FailoverPolicy::new(1, WorkerId::new(99)),
    )
    .expect("foreign records are ignored");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        inner
            .trial_lifecycle()
            .expect("memory lifecycle capability")
            .get_outbox(foreign_key)
            .expect("foreign outbox")
            .unwrap()
            .completed_effects,
        [] as [OutboxEffectKey; 0]
    );
    assert_eq!(inner.trial_count().expect("trial count"), 1);
    assert_eq!(foreign_source, foreign_key.trial_id());
}
