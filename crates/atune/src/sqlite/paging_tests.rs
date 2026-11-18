//! Focused regressions for bounded `SQLite` outbox history reads.

#![expect(
    clippy::cast_precision_loss,
    reason = "paging regressions use small deterministic fixtures"
)]

use super::{SqliteStorage, encode};
use crate::test_support::TempDir;
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    ClaimRequest, ClaimTarget, DEFAULT_OUTBOX_PAGE_MAX_BYTES, FinalizationIntent,
    OutboxAdvanceRequest, OutboxCursor, OutboxEffectIntent, OutboxKey, OutboxPage,
    OutboxPageRequest, OutboxPhase, ReplacementSpec, ReservationOutcome, ReserveAndCreateRequest,
    Storage, TerminalOutcome, TerminalRequest, TrialOwnerToken, TrialReservation,
};
use atune_core::study::StudyConfig;
use atune_core::trial::TrialTemplate;

fn study(storage: &SqliteStorage, name: &str) -> StudyId {
    storage
        .create_study(StudyConfig::new(name))
        .expect("study creation")
}

fn reservation(storage: &SqliteStorage, study: StudyId) -> TrialReservation {
    match storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .expect("reservation")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded reservation exhausted"),
    }
}

fn claim(storage: &SqliteStorage, reservation: TrialReservation, worker: u64) -> TrialOwnerToken {
    storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(worker),
            worker,
        ))
        .expect("claim")
}

fn terminal(storage: &SqliteStorage, token: TrialOwnerToken, value: f64) -> OutboxKey {
    storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![value])),
            FinalizationIntent::default(),
        )
        .expect("terminal")
}

fn page(storage: &SqliteStorage, request: OutboxPageRequest) -> OutboxPage {
    storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .list_outbox_page(request)
        .expect("outbox page")
}

#[test]
fn pages_follow_terminal_sequence_and_hold_a_horizon() {
    let storage = SqliteStorage::try_new_in_memory().expect("in-memory storage");
    let study = study(&storage, "sqlite-outbox-page-order");
    let reservations: Vec<_> = (0..3).map(|_| reservation(&storage, study)).collect();

    // Trial ids are allocated in creation order, but terminal order is not.
    let keys: Vec<_> = reservations
        .into_iter()
        .rev()
        .enumerate()
        .map(|(worker, reservation)| {
            terminal(
                &storage,
                claim(&storage, reservation, worker as u64),
                worker as f64,
            )
        })
        .collect();

    let first = page(
        &storage,
        OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
    );
    let [first_item] = first.items.as_slice() else {
        panic!("expected exactly one page item");
    };
    assert!(first.more);
    assert_eq!(first_item.record.key, keys[0]);
    let cursor = first.next.expect("continuation after first record");

    // The payload is read at page time, so a phase update between pages is
    // visible without changing the immutable terminal position.
    storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .advance_outbox(OutboxAdvanceRequest::new(keys[1], OutboxPhase::Initial))
        .expect("advance current phase");

    // This record is beyond the captured horizon and must wait for a fresh
    // traversal, even though it is committed before the continuation read.
    let later = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 99),
        99.0,
    );
    let second = page(
        &storage,
        OutboxPageRequest::new(study, 8, DEFAULT_OUTBOX_PAGE_MAX_BYTES).with_after(cursor),
    );
    assert_eq!(
        second
            .items
            .iter()
            .map(|item| item.record.key)
            .collect::<Vec<_>>(),
        vec![keys[1], keys[2]]
    );
    assert_eq!(second.items[0].record.phase, OutboxPhase::Sampler);
    assert!(!second.more);
    assert_ne!(
        second.items.iter().map(|item| item.record.key).next_back(),
        Some(later)
    );

    let fresh = page(
        &storage,
        OutboxPageRequest::new(study, 8, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
    );
    assert_eq!(
        fresh
            .items
            .iter()
            .map(|item| item.record.key)
            .collect::<Vec<_>>(),
        [keys[0], keys[1], keys[2], later]
    );
}

#[test]
fn pages_are_study_scoped_and_cursor_errors_fail_closed() {
    let storage = SqliteStorage::try_new_in_memory().expect("in-memory storage");
    let primary_study = study(&storage, "sqlite-outbox-page-primary");
    let foreign_study = study(&storage, "sqlite-outbox-page-foreign");
    let primary_key = terminal(
        &storage,
        claim(&storage, reservation(&storage, primary_study), 1),
        1.0,
    );
    let foreign_key = terminal(
        &storage,
        claim(&storage, reservation(&storage, foreign_study), 2),
        2.0,
    );
    let first = page(
        &storage,
        OutboxPageRequest::new(primary_study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
    );
    assert_eq!(first.items[0].record.key, primary_key);
    assert!(
        !first
            .items
            .iter()
            .any(|item| item.record.key == foreign_key)
    );

    let cursor = first.items[0].cursor;
    let foreign_cursor = OutboxCursor::new(
        foreign_study,
        cursor.horizon(),
        cursor.position(),
        cursor.key(),
    );
    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(
                OutboxPageRequest::new(primary_study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES)
                    .with_after(foreign_cursor)
            ),
        Err(Error::Conflict(_))
    ));

    let missing = OutboxCursor::new(
        primary_study,
        cursor.horizon(),
        cursor.position(),
        OutboxKey::new(TrialId::new(u64::MAX), WorkerId::new(9), 1),
    );
    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(
                OutboxPageRequest::new(primary_study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES)
                    .with_after(missing)
            ),
        Err(Error::Conflict(_))
    ));

    let mismatched_position = OutboxCursor::new(
        primary_study,
        cursor.horizon(),
        cursor.position().saturating_add(1),
        cursor.key(),
    );
    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(
                OutboxPageRequest::new(primary_study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES)
                    .with_after(mismatched_position)
            ),
        Err(Error::Conflict(_))
    ));
}

#[test]
fn exact_and_oversized_byte_limits_are_typed_and_progressing() {
    let storage = SqliteStorage::try_new_in_memory().expect("in-memory storage");
    let study = study(&storage, "sqlite-outbox-page-bytes");
    let first_key = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 1),
        1.0,
    );
    let first_record = storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .get_outbox(first_key)
        .expect("outbox read")
        .expect("record");
    let first_bytes = serde_json::to_vec(&first_record)
        .expect("record encoding")
        .len();

    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(OutboxPageRequest::new(study, 1, first_bytes - 1)),
        Err(Error::ResourceLimit { resource, limit })
            if resource == "outbox record bytes" && limit == first_bytes - 1
    ));
    let exact = page(&storage, OutboxPageRequest::new(study, 1, first_bytes));
    assert_eq!(exact.items.len(), 1);
    assert!(!exact.more);

    let second_key = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 2),
        2.0,
    );
    let huge_intent = format!("\"{}\"", "x".repeat(first_bytes * 2));
    storage
        .lock()
        .expect("connection lock")
        .execute(
            "UPDATE outbox SET intent = ?1
             WHERE trial = ?2 AND worker = ?3 AND epoch = ?4",
            rusqlite::params![
                huge_intent,
                encode::to_i64(second_key.trial_id().get()),
                encode::to_i64(second_key.worker().get()),
                encode::to_i64(second_key.epoch()),
            ],
        )
        .expect("enlarge second intent");
    let partial = page(&storage, OutboxPageRequest::new(study, 8, first_bytes));
    assert_eq!(
        partial
            .items
            .iter()
            .map(|item| item.record.key)
            .collect::<Vec<_>>(),
        vec![first_key]
    );
    assert!(partial.more);
    let next = partial.next.expect("cursor after admitted record");
    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(OutboxPageRequest::new(study, 8, first_bytes).with_after(next)),
        Err(Error::ResourceLimit { resource, limit })
            if resource == "outbox record bytes" && limit == first_bytes
    ));
}

#[test]
fn done_phase_and_completed_effects_survive_page_reads() {
    let storage = SqliteStorage::try_new_in_memory().expect("in-memory storage");
    let study = study(&storage, "sqlite-outbox-page-done");
    let source = reservation(&storage, study);
    let source_trial = source.trial_id();
    let effect = OutboxEffectIntent::new_with_replacement(
        7,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(source_trial)),
    );
    let key = storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .terminal_with_intent(
            TerminalRequest::new(
                claim(&storage, source, 7),
                TerminalOutcome::Complete(vec![1.0]),
            ),
            FinalizationIntent::new().with_effect(effect.clone()),
        )
        .expect("terminal with effect");
    let lifecycle = storage.trial_lifecycle().expect("lifecycle capability");
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
    ] {
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, phase))
            .expect("advance phase");
    }
    let effect_key = effect.key(key);
    lifecycle
        .create_replacement(effect_key)
        .expect("replacement creation");
    lifecycle
        .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Effects))
        .expect("complete effects phase");

    let result = page(
        &storage,
        OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
    );
    let [item] = result.items.as_slice() else {
        panic!("expected exactly one page item");
    };
    assert_eq!(item.record.phase, OutboxPhase::Done);
    assert_eq!(item.record.completed_effects, vec![effect_key]);
}

#[test]
fn page_does_not_decode_rows_after_a_bounded_selection() {
    let storage = SqliteStorage::try_new_in_memory().expect("in-memory storage");
    let study = study(&storage, "sqlite-outbox-page-selection");
    let first_key = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 1),
        1.0,
    );
    let second_key = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 2),
        2.0,
    );
    let first = storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .get_outbox(first_key)
        .expect("first outbox")
        .expect("first record");
    let first_bytes = serde_json::to_vec(&first).expect("first encoding").len();

    // A full-list implementation would decode this row and fail the first
    // page. The bounded key/length query only observes its existence.
    storage
        .lock()
        .expect("connection lock")
        .execute(
            "UPDATE outbox SET intent = 'not-json'
             WHERE trial = ?1 AND worker = ?2 AND epoch = ?3",
            rusqlite::params![
                encode::to_i64(second_key.trial_id().get()),
                encode::to_i64(second_key.worker().get()),
                encode::to_i64(second_key.epoch()),
            ],
        )
        .expect("corrupt second intent");
    let result = page(&storage, OutboxPageRequest::new(study, 1, first_bytes));
    assert_eq!(result.items[0].record.key, first_key);
    assert!(result.more);
}

#[test]
fn pages_reopen_with_the_same_horizon_and_payload() {
    let dir = TempDir::new("sqlite-outbox-page-reopen");
    let path = dir.join("study.db");
    let (study_id, first_key, second_key, horizon, cursor) = {
        let storage = SqliteStorage::try_new(&path).expect("open writer");
        let study_id = study(&storage, "sqlite-outbox-page-reopen");
        let first_key = terminal(
            &storage,
            claim(&storage, reservation(&storage, study_id), 1),
            1.0,
        );
        let second_key = terminal(
            &storage,
            claim(&storage, reservation(&storage, study_id), 2),
            2.0,
        );
        let result = page(
            &storage,
            OutboxPageRequest::new(study_id, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
        );
        assert!(result.more);
        (
            study_id,
            first_key,
            second_key,
            result.horizon,
            result.next.expect("continuation after first record"),
        )
    };
    let reopened = SqliteStorage::try_new(&path).expect("reopen writer");
    let result = page(
        &reopened,
        OutboxPageRequest::new(study_id, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES).with_after(cursor),
    );
    assert_eq!(result.horizon, horizon);
    assert_eq!(result.items[0].record.key, second_key);
    assert_eq!(
        result.items[0].record.terminal,
        TerminalOutcome::Complete(vec![2.0])
    );
    assert!(!result.more);
    assert_eq!(cursor.key(), first_key);
    drop(reopened);
}

#[test]
fn advancing_a_missing_outbox_names_the_outbox_or_the_trial() {
    let storage = SqliteStorage::try_new_in_memory().expect("in-memory storage");
    let study = study(&storage, "missing-outbox");
    let token = claim(&storage, reservation(&storage, study), 1);
    let lifecycle = storage.trial_lifecycle().expect("lifecycle capability");

    // A live claim has no outbox until its terminal write; at the current
    // epoch that is a missing outbox, not a lost lease.
    let key = OutboxKey::from_token(token);
    let missing = lifecycle.advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial));
    let expected = format!("outbox {}:{}:{}", key.trial_id(), key.worker(), key.epoch());
    assert!(
        matches!(&missing, Err(Error::NotFound(message)) if *message == expected),
        "a current-epoch key without an outbox reports the outbox: {missing:?}"
    );

    let unknown = OutboxKey::new(TrialId::new(9_999), WorkerId::new(1), 0);
    let no_trial =
        lifecycle.advance_outbox(OutboxAdvanceRequest::new(unknown, OutboxPhase::Initial));
    assert!(
        matches!(&no_trial, Err(Error::NotFound(message)) if *message == TrialId::new(9_999).to_string()),
        "an unknown trial reports the trial: {no_trial:?}"
    );
}
