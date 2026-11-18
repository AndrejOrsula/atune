#![expect(
    missing_docs,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::panic,
    reason = "an undocumented test crate whose helpers assert directly on small counts"
)]

use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::space::{Assignment, ParamValue};
use atune_core::storage::{
    ClaimRequest, ClaimTarget, DEFAULT_OUTBOX_PAGE_MAX_BYTES, DEFAULT_OUTBOX_PAGE_MAX_RECORDS,
    FinalizationIntent, MemStorage, OutboxAdvanceRequest, OutboxCursor, OutboxEffectIntent,
    OutboxKey, OutboxPage, OutboxPageRequest, OutboxPhase, ReplacementSpec, ReservationOutcome,
    ReserveAndCreateRequest, Storage, TerminalOutcome, TerminalRequest, TrialOwnerToken,
    TrialReservation,
};
use atune_core::study::StudyConfig;
use atune_core::trial::TrialTemplate;

fn study(storage: &MemStorage, name: &str) -> StudyId {
    storage
        .create_study(StudyConfig::new(name))
        .expect("study creation")
}

fn reservation(storage: &MemStorage, study: StudyId) -> TrialReservation {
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

fn claim(storage: &MemStorage, reservation: TrialReservation, worker: u64) -> TrialOwnerToken {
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

fn terminal(storage: &MemStorage, token: TrialOwnerToken, value: f64) -> OutboxKey {
    storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![value])),
            FinalizationIntent::default(),
        )
        .expect("terminal")
}

fn page(storage: &MemStorage, request: OutboxPageRequest) -> OutboxPage {
    storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .list_outbox_page(request)
        .expect("outbox page")
}

#[test]
fn pages_use_terminal_sequence_order_and_fold_with_a_stateless_cursor() {
    let storage = MemStorage::new();
    let study = study(&storage, "outbox-page-order");
    let reservations: Vec<_> = (0..3).map(|_| reservation(&storage, study)).collect();
    let tokens: Vec<_> = reservations
        .into_iter()
        .enumerate()
        .map(|(worker, reservation)| claim(&storage, reservation, worker as u64))
        .collect();

    // Terminal sequence order intentionally differs from storage-global trial
    // id order: the last trial finishes first.
    let mut expected: Vec<_> = tokens
        .into_iter()
        .rev()
        .map(|token| terminal(&storage, token, token.trial_id().get() as f64))
        .collect();
    let first = page(
        &storage,
        OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
    );
    let [first_item] = first.items.as_slice() else {
        panic!(
            "expected `first.items` to have length 1, got {}",
            first.items.len()
        );
    };
    assert!(first.more);
    assert_eq!(first_item.record.key, expected[0]);

    let mut seen: Vec<_> = first.items.iter().map(|item| item.record.clone()).collect();
    let mut cursor = first.next;
    while let Some(next) = cursor {
        let next_page = page(
            &storage,
            OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES).with_after(next),
        );
        seen.extend(next_page.items.iter().map(|item| item.record.clone()));
        cursor = next_page.next;
    }
    assert_eq!(seen.len(), expected.len());
    assert_eq!(
        seen.iter().map(|record| record.key).collect::<Vec<_>>(),
        expected
    );

    expected.reverse();
    assert_ne!(
        expected,
        seen.iter().map(|record| record.key).collect::<Vec<_>>()
    );
}

#[test]
fn horizon_excludes_later_terminal_records_until_a_fresh_traversal() {
    let storage = MemStorage::new();
    let study = study(&storage, "outbox-page-horizon");
    let first = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 1),
        1.0,
    );
    let second = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 2),
        2.0,
    );

    let first_page = page(
        &storage,
        OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
    );
    assert_eq!(first_page.items[0].record.key, first);
    let cursor = first_page.next.expect("second record continuation");

    let third = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 3),
        3.0,
    );
    let second_page = page(
        &storage,
        OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES).with_after(cursor),
    );
    assert_eq!(
        second_page
            .items
            .iter()
            .map(|item| item.record.key)
            .collect::<Vec<_>>(),
        vec![second]
    );
    assert!(!second_page.more);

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
        vec![first, second, third]
    );
}

#[test]
fn done_records_and_completed_effects_are_returned() {
    let storage = MemStorage::new();
    let study = study(&storage, "outbox-page-done");
    let source = reservation(&storage, study);
    let source_trial = source.trial_id();
    let token = claim(&storage, source, 1);
    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
        7,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(source_trial)),
    ));
    let lifecycle = storage.trial_lifecycle().expect("lifecycle capability");
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![1.0])),
            intent,
        )
        .expect("terminal with effect");
    let effect = OutboxEffectIntent::new_with_replacement(
        7,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(source_trial)),
    )
    .key(key);
    lifecycle
        .create_replacement(effect)
        .expect("replacement effect");
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
        OutboxPhase::Effects,
    ] {
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, phase))
            .expect("advance phase");
    }

    let done_page = page(
        &storage,
        OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
    );
    let record = &done_page.items[0].record;
    assert_eq!(record.key, key);
    assert_eq!(record.phase, OutboxPhase::Done);
    assert_eq!(record.completed_effects, vec![effect]);
}

#[test]
fn byte_and_count_bounds_are_admitted_before_record_clone() {
    let storage = MemStorage::new();
    let study = study(&storage, "outbox-page-bounds");
    let key = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 1),
        1.0,
    );
    let record = storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .get_outbox(key)
        .expect("outbox read")
        .expect("record");
    let encoded = serde_json::to_vec(&record).expect("record encoding").len();

    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(OutboxPageRequest::new(study, 1, encoded - 1)),
        Err(Error::ResourceLimit { resource, limit })
            if resource == "outbox record bytes" && limit == encoded - 1
    ));
    let exact = page(
        &storage,
        OutboxPageRequest::new(study, DEFAULT_OUTBOX_PAGE_MAX_RECORDS, encoded),
    );
    assert_eq!(exact.items.len(), 1);
    assert!(!exact.more);
    assert_eq!(
        page(&storage, OutboxPageRequest::new(study, 1, encoded))
            .items
            .len(),
        1
    );
    assert_eq!(DEFAULT_OUTBOX_PAGE_MAX_BYTES, 4 * 1024 * 1024);
}

#[test]
fn oversized_candidate_after_admitted_items_returns_progress_cursor() {
    let storage = MemStorage::new();
    let study = study(&storage, "outbox-page-oversize-after-item");
    let first_key = terminal(
        &storage,
        claim(&storage, reservation(&storage, study), 1),
        1.0,
    );

    let fixed: Assignment = (0..2_000_u32)
        .map(|index| {
            (
                format!("parameter-{index}"),
                ParamValue::I64(i64::from(index)),
            )
        })
        .collect();
    let large_intent =
        FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
            1,
            ReplacementSpec::new(TrialTemplate::new_with_fixed_params(fixed), 0, None),
        ));
    let large_key = storage
        .trial_lifecycle()
        .expect("lifecycle capability")
        .terminal_with_intent(
            TerminalRequest::new(
                claim(&storage, reservation(&storage, study), 2),
                TerminalOutcome::Complete(vec![2.0]),
            ),
            large_intent,
        )
        .expect("large terminal");
    let lifecycle = storage.trial_lifecycle().expect("lifecycle capability");
    let first_record = lifecycle
        .get_outbox(first_key)
        .expect("first outbox read")
        .expect("first record");
    let first_bytes = serde_json::to_vec(&first_record)
        .expect("first encoding")
        .len();
    let large_record = lifecycle
        .get_outbox(large_key)
        .expect("large outbox read")
        .expect("large record");
    assert!(
        serde_json::to_vec(&large_record)
            .expect("large encoding")
            .len()
            > first_bytes
    );

    let partial = lifecycle
        .list_outbox_page(OutboxPageRequest::new(study, 8, first_bytes))
        .expect("partial page before oversized candidate");
    assert_eq!(
        partial
            .items
            .iter()
            .map(|item| item.record.key)
            .collect::<Vec<_>>(),
        vec![first_key]
    );
    assert!(partial.more);
    let next = partial.next.expect("cursor after admitted item");
    assert_eq!(next.position(), partial.items[0].cursor.position());
    assert!(matches!(
        lifecycle.list_outbox_page(OutboxPageRequest::new(study, 8, first_bytes).with_after(next)),
        Err(Error::ResourceLimit { resource, limit })
            if resource == "outbox record bytes" && limit == first_bytes
    ));
}

#[test]
fn cursor_scope_anchor_and_limits_fail_closed() {
    let storage = MemStorage::new();
    let first_study = study(&storage, "outbox-page-cursor-one");
    let second_study = study(&storage, "outbox-page-cursor-two");
    let key = terminal(
        &storage,
        claim(&storage, reservation(&storage, first_study), 1),
        1.0,
    );
    let first = page(
        &storage,
        OutboxPageRequest::new(first_study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
    );
    let valid = first
        .next
        .unwrap_or_else(|| OutboxCursor::new(first_study, 100, 1, key));
    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(
                OutboxPageRequest::new(second_study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES)
                    .with_after(valid)
            ),
        Err(Error::Conflict(_))
    ));
    let missing = OutboxCursor::new(
        first_study,
        valid.horizon(),
        valid.position(),
        OutboxKey::new(TrialId::new(u64::MAX), WorkerId::new(99), 1),
    );
    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(
                OutboxPageRequest::new(first_study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES)
                    .with_after(missing)
            ),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(OutboxPageRequest::new(first_study, 0, 1)),
        Err(Error::ResourceLimit { .. })
    ));
    assert!(matches!(
        storage
            .trial_lifecycle()
            .expect("lifecycle capability")
            .list_outbox_page(OutboxPageRequest::new(first_study, 1, 0)),
        Err(Error::ResourceLimit { .. })
    ));
}
