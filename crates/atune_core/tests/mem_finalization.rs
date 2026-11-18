//! Focused ownership and legacy-fence checks for `MemStorage`.

#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "these tests use small deterministic fixtures"
)]

use atune_core::error::Error;
use atune_core::id::{StudyId, WorkerId};
use atune_core::storage::finalization::{
    FinalizationAcquireRequest, FinalizationHold, FinalizationObservation, FinalizationToken,
};
use atune_core::storage::{
    ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation, FencedMutationRequest,
    FinalizationIntent, MemStorage, OutboxAdvanceRequest, OutboxPhase, RenewRequest,
    ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage, TerminalOutcome,
    TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, finalization,
};
use atune_core::study::StudyConfig;
use atune_core::trial::TrialState;
use atune_core::{OperationId, OutboxRecord};

fn study(storage: &MemStorage) -> StudyId {
    storage
        .create_study(StudyConfig::new("mem-finalization"))
        .expect("study")
}

fn running(storage: &MemStorage, study: StudyId, worker: u64) -> TrialOwnerToken {
    let reservation = match storage
        .trial_lifecycle()
        .expect("lifecycle")
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .expect("reservation")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded fixture exhausted"),
    };
    storage
        .trial_lifecycle()
        .expect("lifecycle")
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(worker),
            worker,
        ))
        .expect("claim")
}

fn seam_state(kind: &str, count: u64) -> StateBlob {
    StateBlob::new(kind, 1, serde_json::json!({ "count": count }))
}

#[test]
fn observation_is_read_only_and_claim_lifecycle_is_fenced() {
    let storage = MemStorage::new();
    let study = study(&storage);
    let lifecycle = storage.trial_lifecycle().expect("lifecycle");

    assert_eq!(
        lifecycle.observe_finalization(study).expect("observation"),
        FinalizationObservation::new(study, 0, 0, FinalizationHold::Vacant)
    );
    assert!(
        storage
            .get_state(&finalization::finalization_scope(study))
            .expect("claim read")
            .is_none(),
        "observation must not activate the claim"
    );

    let first = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .expect("first owner");
    assert_eq!(first, FinalizationToken::new(study, 1));
    assert!(matches!(
        lifecycle.acquire_finalization(FinalizationAcquireRequest::new(study)),
        Err(Error::Backpressure(_))
    ));

    let renewed = lifecycle.renew_finalization(first).expect("renewal");
    assert_eq!(
        renewed,
        FinalizationObservation::new(study, first.fence(), 1, FinalizationHold::Held)
    );
    assert!(matches!(
        lifecycle.renew_finalization(FinalizationToken::new(study, first.fence() - 1)),
        Err(Error::LeaseLost)
    ));

    lifecycle.release_finalization(first).expect("release");
    assert_eq!(
        lifecycle.observe_finalization(study).expect("released"),
        FinalizationObservation::new(study, 1, 1, FinalizationHold::Vacant)
    );
    let second = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .expect("reacquire");
    assert_eq!(second.fence(), first.fence() + 1);
    assert!(matches!(
        lifecycle.release_finalization(first),
        Err(Error::LeaseLost)
    ));
    lifecycle
        .release_finalization(second)
        .expect("final release");
}

#[test]
fn reserved_claim_and_legacy_canonical_writes_fail_after_activation() {
    let storage = MemStorage::new();
    let study = study(&storage);
    let lifecycle = storage.trial_lifecycle().expect("lifecycle");
    let owner = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .expect("owner");

    assert!(matches!(
        storage.put_state(
            finalization::finalization_scope(study),
            StateBlob::new("forged", 1, serde_json::json!({}))
        ),
        Err(Error::Unsupported(_))
    ));
    for scope in [Scope::Sampler(study), Scope::Scheduler(study)] {
        assert!(matches!(
            storage.put_state(scope, seam_state("legacy", 1)),
            Err(Error::LeaseLost)
        ));
    }

    lifecycle.release_finalization(owner).expect("release");
    for scope in [Scope::Sampler(study), Scope::Scheduler(study)] {
        assert!(matches!(
            storage.put_state(scope, seam_state("still-legacy", 2)),
            Err(Error::LeaseLost)
        ));
    }
}

#[test]
fn owned_terminal_mutation_and_outbox_advance_reject_stale_and_legacy_paths() {
    let storage = MemStorage::new();
    let study = study(&storage);
    let lifecycle = storage.trial_lifecycle().expect("lifecycle");
    let trial_token = running(&storage, study, 7);
    let first = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .expect("first owner");
    let observed = lifecycle
        .observe_finalization(study)
        .expect("held observation");
    let second = lifecycle
        .acquire_finalization(
            FinalizationAcquireRequest::new(study).with_stale_observation(observed),
        )
        .expect("reclaimed owner");

    let intent = FinalizationIntent::new()
        .with_sampler_state(seam_state("sampler", 1))
        .with_scheduler_state(seam_state("scheduler", 1));
    assert!(matches!(
        lifecycle.terminal_with_intent(
            TerminalRequest::new(trial_token, TerminalOutcome::Complete(vec![1.0])),
            intent.clone()
        ),
        Err(Error::LeaseLost)
    ));
    assert!(matches!(
        lifecycle.mutate_owned(
            first,
            FencedMutationRequest::new(
                trial_token,
                FencedMutation::PauseWithState {
                    sampler_state: Some(seam_state("sampler", 2)),
                    scheduler_state: Some(seam_state("scheduler", 2)),
                },
            )
        ),
        Err(Error::LeaseLost)
    ));

    let key = lifecycle
        .terminal_with_intent_owned(
            second,
            TerminalRequest::new(trial_token, TerminalOutcome::Complete(vec![1.0])),
            intent,
        )
        .expect("owned terminal");
    assert_eq!(
        storage.get_trial(key.trial_id()).expect("trial").state,
        TrialState::Complete
    );

    let advance = OutboxAdvanceRequest::new(key, OutboxPhase::Initial);
    assert!(matches!(
        lifecycle.advance_outbox(advance.clone()),
        Err(Error::LeaseLost)
    ));
    assert_eq!(
        lifecycle
            .advance_outbox_owned(second, advance, OperationId::NONE)
            .expect("owned advance"),
        OutboxPhase::Sampler
    );
    assert!(matches!(
        lifecycle.advance_outbox_owned(
            first,
            OutboxAdvanceRequest::new(key, OutboxPhase::Sampler),
            OperationId::NONE
        ),
        Err(Error::LeaseLost)
    ));
    lifecycle.release_finalization(second).expect("release");
}

#[test]
fn activated_claim_keeps_passed_outbox_replay_a_noop_before_legacy_guard() {
    let storage = MemStorage::new();
    let study = study(&storage);
    let lifecycle = storage.trial_lifecycle().expect("lifecycle");
    let trial_token = running(&storage, study, 11);
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(trial_token, TerminalOutcome::Complete(vec![1.0])),
            FinalizationIntent::default(),
        )
        .expect("terminal");

    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Initial))
            .expect("initial advance"),
        OutboxPhase::Sampler
    );
    let owner = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .expect("activate claim");
    lifecycle
        .release_finalization(owner)
        .expect("release claim");

    let before_claim = lifecycle.observe_finalization(study).expect("claim");
    let before_record = storage.get_outbox(key).expect("outbox").expect("record");
    let hostile = StateBlob::new("hostile", 99, serde_json::json!({ "not": "compatible" }));
    let replay = OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
        .with_sampler_state(hostile)
        .with_scheduler_state(seam_state("scheduler", 99));
    assert_eq!(
        lifecycle.advance_outbox(replay).expect("passed replay"),
        OutboxPhase::Sampler
    );
    assert_eq!(
        storage.get_outbox(key).expect("outbox").expect("record"),
        before_record
    );
    assert!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("sampler")
            .is_none()
    );
    assert!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("scheduler")
            .is_none()
    );
    assert_eq!(
        lifecycle.observe_finalization(study).expect("claim"),
        before_claim
    );
}

#[test]
fn activated_claim_keeps_lost_stale_failure_before_state_guard() {
    let storage = MemStorage::new();
    let study = study(&storage);
    let lifecycle = storage.trial_lifecycle().expect("lifecycle");
    let trial_token = running(&storage, study, 13);
    let observation = lifecycle
        .observe(trial_token.trial_id())
        .expect("observation");
    lifecycle
        .renew(RenewRequest::new(trial_token, 2))
        .expect("race winner");

    let owner = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .expect("activate claim");
    lifecycle
        .release_finalization(owner)
        .expect("release claim");
    let before_claim = lifecycle.observe_finalization(study).expect("claim");
    let before_trial = storage.get_trial(trial_token.trial_id()).expect("trial");
    let hostile_intent = FinalizationIntent::new()
        .with_sampler_state(StateBlob::new(
            "hostile",
            99,
            serde_json::json!({ "not": "compatible" }),
        ))
        .with_scheduler_state(seam_state("scheduler", 99));

    assert!(
        !lifecycle
            .fail_stale(
                FailStaleRequest::new(observation, 10, 1, "stale").with_intent(hostile_intent),
            )
            .expect("race loss")
    );
    assert_eq!(
        storage.get_trial(trial_token.trial_id()).expect("trial"),
        before_trial
    );
    assert_eq!(
        storage.list_outbox().expect("outbox"),
        [] as [OutboxRecord; 0]
    );
    assert!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("sampler")
            .is_none()
    );
    assert!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("scheduler")
            .is_none()
    );
    assert_eq!(
        lifecycle.observe_finalization(study).expect("claim"),
        before_claim
    );
}
