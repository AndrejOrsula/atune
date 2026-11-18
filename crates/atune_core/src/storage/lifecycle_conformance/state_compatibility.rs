//! The state-compatibility matrix: state-bearing lifecycle writes reject
//! incompatible or malformed seam-state headers without partial effects.

use super::support;
use crate::checkpoint::TrialCheckpoints;
use crate::direction::Direction;
use crate::error::Error;
use crate::id::{StudyId, TrialId, WorkerId};
use crate::storage::lifecycle::{
    ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation, FencedMutationRequest,
    FinalizedStateRequest, TerminalOutcome, TerminalRequest,
};
use crate::storage::outbox::OutboxRecord;
use crate::storage::{
    Cursor, FinalizationIntent, OutboxAdvanceRequest, OutboxEffectIntent, OutboxKey, OutboxPhase,
    ReplacementSpec, Scope, StateBlob, Storage,
};
use crate::trial::{TrialState, TrialTemplate};
use crate::{checkpoint, scheduler, seed_protocol, storage};

#[derive(Clone, Copy, Debug)]
pub(super) enum StateSlot {
    Sampler,
    Scheduler,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum StateMismatch {
    WrongKind,
    Older,
    Newer,
}

pub(super) const STATE_MISMATCHES: [StateMismatch; 3] = [
    StateMismatch::WrongKind,
    StateMismatch::Older,
    StateMismatch::Newer,
];

pub(super) fn hostile_state(slot: StateSlot, mismatch: StateMismatch) -> StateBlob {
    let (kind, data) = match slot {
        StateSlot::Sampler => ("sampler", serde_json::json!({"generation": 2})),
        StateSlot::Scheduler => ("scheduler", serde_json::json!({"rung": 2})),
    };
    match mismatch {
        StateMismatch::WrongKind => StateBlob::new(format!("foreign-{kind}"), 1, data),
        StateMismatch::Older => StateBlob::new(kind, 0, data),
        StateMismatch::Newer => StateBlob::new(kind, 2, data),
    }
}

fn pause_with_hostile_state(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
    slot: StateSlot,
    mismatch: StateMismatch,
) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        "lifecycle-pause-compatibility",
        &[Direction::Minimize],
    );
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 1}));
    let scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1}));
    storage
        .put_state(Scope::Sampler(study), sampler.clone())
        .expect("pause sampler baseline");
    storage
        .put_state(Scope::Scheduler(study), scheduler.clone())
        .expect("pause scheduler baseline");
    let token = support::claim(&*storage, reservation, 1, 1);
    let before_trial = storage.get_trial(trial).expect("pause baseline trial");
    let before_cursor = storage
        .sync(study, Cursor::BEGIN)
        .expect("pause baseline cursor")
        .cursor;
    let hostile = hostile_state(slot, mismatch);
    let request = match slot {
        StateSlot::Sampler => FencedMutationRequest::new(
            token,
            FencedMutation::PauseWithState {
                sampler_state: Some(hostile),
                scheduler_state: None,
            },
        ),
        StateSlot::Scheduler => FencedMutationRequest::new(
            token,
            FencedMutation::PauseWithState {
                sampler_state: None,
                scheduler_state: Some(hostile),
            },
        ),
    };
    assert!(
        matches!(
            support::lifecycle(&*storage).fenced_mutate(request),
            Err(Error::Incompatible { .. })
        ),
        "pause rejects a mismatched state header"
    );
    assert_eq!(
        storage.get_trial(trial).expect("pause rejected trial"),
        before_trial,
        "a rejected pause preserves the trial"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("pause sampler"),
        Some(sampler),
        "rejected pause preserves sampler state"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("pause scheduler"),
        Some(scheduler),
        "rejected pause preserves scheduler state"
    );
    assert_eq!(
        storage
            .sync(study, before_cursor)
            .expect("pause rejected cursor")
            .cursor,
        before_cursor,
        "rejected pause emits no cursor delta"
    );
}

fn malformed_pause_baseline(slot: StateSlot) -> (StateBlob, StateBlob, StateBlob) {
    use crate::sampler::{Nsga2, Sampler};

    match slot {
        StateSlot::Sampler => {
            let baseline = Nsga2::new()
                .state()
                .expect("encode sampler baseline")
                .expect("stateful sampler baseline");
            let malformed = StateBlob::new(
                baseline.kind.clone(),
                baseline.version,
                serde_json::json!("not-an-nsga2-state"),
            );
            (
                baseline,
                StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1})),
                malformed,
            )
        }
        StateSlot::Scheduler => (
            StateBlob::new("sampler", 1, serde_json::json!({"generation": 1})),
            StateBlob::new(
                scheduler::FREEZE_THAW_BLOB_KIND,
                scheduler::FREEZE_THAW_BLOB_VERSION,
                serde_json::json!({"curves": {}}),
            ),
            StateBlob::new(
                scheduler::FREEZE_THAW_BLOB_KIND,
                scheduler::FREEZE_THAW_BLOB_VERSION,
                serde_json::json!("not-a-freeze-thaw-state"),
            ),
        ),
    }
}

fn assert_concrete_restore_rejects(slot: StateSlot, malformed: &StateBlob) {
    use crate::sampler::{Nsga2, Sampler};
    use crate::scheduler::{FreezeThaw, Scheduler};

    match slot {
        StateSlot::Sampler => {
            let _ = Nsga2::new()
                .restore_state(malformed)
                .expect_err("concrete sampler restore must reject malformed same-header data");
        }
        StateSlot::Scheduler => {
            let _ = FreezeThaw::try_new(1)
                .expect("concrete scheduler")
                .restore_state(malformed)
                .expect_err("concrete scheduler restore must reject malformed same-header data");
        }
    }
}

fn pause_with_malformed_state(new_storage: &dyn Fn() -> Box<dyn Storage>, slot: StateSlot) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        "lifecycle-pause-malformed",
        &[Direction::Minimize],
    );
    let (sampler, scheduler, malformed) = malformed_pause_baseline(slot);
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    storage
        .put_state(Scope::Sampler(study), sampler.clone())
        .expect("malformed pause sampler baseline");
    storage
        .put_state(Scope::Scheduler(study), scheduler.clone())
        .expect("malformed pause scheduler baseline");
    let token = support::claim(&*storage, reservation, 1, 1);
    let request = match slot {
        StateSlot::Sampler => FencedMutationRequest::new(
            token,
            FencedMutation::PauseWithState {
                sampler_state: Some(malformed.clone()),
                scheduler_state: None,
            },
        ),
        StateSlot::Scheduler => FencedMutationRequest::new(
            token,
            FencedMutation::PauseWithState {
                sampler_state: None,
                scheduler_state: Some(malformed.clone()),
            },
        ),
    };
    support::lifecycle(&*storage)
        .fenced_mutate(request)
        .expect("same-header malformed pause state is opaque");
    assert_eq!(
        storage
            .get_trial(trial)
            .expect("malformed pause trial")
            .state,
        TrialState::Paused,
        "accepted pause moves the trial to paused"
    );
    match slot {
        StateSlot::Sampler => {
            assert_eq!(
                storage
                    .get_state(&Scope::Sampler(study))
                    .expect("malformed pause sampler"),
                Some(malformed.clone()),
                "pause stores opaque sampler state"
            );
            assert_eq!(
                storage
                    .get_state(&Scope::Scheduler(study))
                    .expect("malformed pause scheduler"),
                Some(scheduler),
                "sampler pause preserves scheduler state"
            );
        }
        StateSlot::Scheduler => {
            assert_eq!(
                storage
                    .get_state(&Scope::Sampler(study))
                    .expect("malformed pause sampler"),
                Some(sampler),
                "scheduler pause preserves sampler state"
            );
            assert_eq!(
                storage
                    .get_state(&Scope::Scheduler(study))
                    .expect("malformed pause scheduler"),
                Some(malformed.clone()),
                "pause stores opaque scheduler state"
            );
        }
    }
    assert_concrete_restore_rejects(slot, &malformed);
}

fn advance_outbox_to_hostile_phase(
    storage: &dyn Storage,
    key: OutboxKey,
    phase: OutboxPhase,
    sampler: &StateBlob,
    scheduler: &StateBlob,
) {
    if phase >= OutboxPhase::Sampler {
        assert_eq!(
            support::lifecycle(storage)
                .advance_outbox(
                    OutboxAdvanceRequest::new(key, OutboxPhase::Initial)
                        .with_sampler_state(sampler.clone())
                        .with_scheduler_state(scheduler.clone()),
                )
                .expect("outbox initial phase"),
            OutboxPhase::Sampler,
            "initial outbox write advances to sampler phase"
        );
    }
    if phase >= OutboxPhase::Scheduler {
        assert_eq!(
            support::lifecycle(storage)
                .advance_outbox(
                    OutboxAdvanceRequest::new(key, OutboxPhase::Sampler)
                        .with_sampler_state(sampler.clone()),
                )
                .expect("outbox sampler phase"),
            OutboxPhase::Scheduler,
            "sampler callback advances to scheduler phase"
        );
    }
}

struct HostileOutboxBaseline {
    study: StudyId,
    trial: TrialId,
    key: OutboxKey,
    phase: OutboxPhase,
    sampler: StateBlob,
    scheduler: StateBlob,
}

fn assert_hostile_outbox_preserved(
    storage: &dyn Storage,
    baseline: HostileOutboxBaseline,
    slot: StateSlot,
    hostile: StateBlob,
) {
    let HostileOutboxBaseline {
        study,
        trial,
        key,
        phase,
        sampler,
        scheduler,
    } = baseline;
    let before_trial = storage.get_trial(trial).expect("outbox baseline trial");
    let before_outbox = support::lifecycle(storage)
        .get_outbox(key)
        .expect("outbox baseline read")
        .expect("outbox baseline");
    let before_cursor = storage
        .sync(study, Cursor::BEGIN)
        .expect("outbox baseline cursor")
        .cursor;
    let request = match slot {
        StateSlot::Sampler => OutboxAdvanceRequest::new(key, phase).with_sampler_state(hostile),
        StateSlot::Scheduler => OutboxAdvanceRequest::new(key, phase).with_scheduler_state(hostile),
    };
    assert!(
        matches!(
            support::lifecycle(storage).advance_outbox(request),
            Err(Error::Incompatible { .. })
        ),
        "outbox rejects a mismatched state header"
    );
    assert_eq!(
        storage.get_trial(trial).expect("outbox rejected trial"),
        before_trial,
        "rejected outbox advance preserves the trial"
    );
    assert_eq!(
        support::lifecycle(storage)
            .get_outbox(key)
            .expect("outbox rejected read")
            .expect("outbox rejected record"),
        before_outbox,
        "rejected advance preserves the outbox record"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("outbox sampler"),
        Some(sampler),
        "rejected outbox advance preserves sampler state"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("outbox scheduler"),
        Some(scheduler),
        "rejected outbox advance preserves scheduler state"
    );
    assert_eq!(
        storage
            .sync(study, before_cursor)
            .expect("outbox rejected cursor")
            .cursor,
        before_cursor,
        "rejected outbox advance emits no cursor delta"
    );
}

fn outbox_with_hostile_state(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
    phase: OutboxPhase,
    slot: StateSlot,
    mismatch: StateMismatch,
) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        "lifecycle-outbox-compatibility",
        &[Direction::Minimize],
    );
    let reservation = support::make_reservation(&*storage, study, Some(2));
    let trial = reservation.trial_id();
    let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 1}));
    let scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1}));
    storage
        .put_state(Scope::Sampler(study), sampler.clone())
        .expect("outbox sampler baseline");
    storage
        .put_state(Scope::Scheduler(study), scheduler.clone())
        .expect("outbox scheduler baseline");
    let token = support::claim(&*storage, reservation, 1, 1);
    let effect = OutboxEffectIntent::new_with_replacement(
        7,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
    );
    let key = support::lifecycle(&*storage)
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
            FinalizationIntent::new()
                .with_sampler_state(sampler.clone())
                .with_scheduler_state(scheduler.clone())
                .with_effect(effect),
        )
        .expect("outbox intent");
    advance_outbox_to_hostile_phase(&*storage, key, phase, &sampler, &scheduler);
    assert_hostile_outbox_preserved(
        &*storage,
        HostileOutboxBaseline {
            study,
            trial,
            key,
            phase,
            sampler,
            scheduler,
        },
        slot,
        hostile_state(slot, mismatch),
    );
}

fn outbox_with_malformed_state(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
    phase: OutboxPhase,
    slot: StateSlot,
) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        "lifecycle-outbox-malformed",
        &[Direction::Minimize],
    );
    let (sampler, scheduler, malformed) = malformed_pause_baseline(slot);
    let reservation = support::make_reservation(&*storage, study, Some(2));
    let trial = reservation.trial_id();
    storage
        .put_state(Scope::Sampler(study), sampler.clone())
        .expect("malformed outbox sampler baseline");
    storage
        .put_state(Scope::Scheduler(study), scheduler.clone())
        .expect("malformed outbox scheduler baseline");
    let token = support::claim(&*storage, reservation, 1, 1);
    let key = support::lifecycle(&*storage)
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
            FinalizationIntent::new()
                .with_sampler_state(sampler.clone())
                .with_scheduler_state(scheduler.clone()),
        )
        .expect("malformed outbox intent");
    advance_outbox_to_hostile_phase(&*storage, key, phase, &sampler, &scheduler);
    let request = match (phase, slot) {
        (OutboxPhase::Initial, StateSlot::Sampler) => OutboxAdvanceRequest::new(key, phase)
            .with_sampler_state(malformed.clone())
            .with_scheduler_state(scheduler.clone()),
        (OutboxPhase::Initial, StateSlot::Scheduler) => OutboxAdvanceRequest::new(key, phase)
            .with_sampler_state(sampler.clone())
            .with_scheduler_state(malformed.clone()),
        (OutboxPhase::Sampler, StateSlot::Sampler) => {
            OutboxAdvanceRequest::new(key, phase).with_sampler_state(malformed.clone())
        }
        (OutboxPhase::Scheduler, StateSlot::Scheduler) => {
            OutboxAdvanceRequest::new(key, phase).with_scheduler_state(malformed.clone())
        }
        _ => panic!("invalid malformed outbox matrix case"),
    };
    let next = support::lifecycle(&*storage)
        .advance_outbox(request)
        .expect("same-header malformed outbox state is opaque");
    assert_eq!(
        next,
        phase.next().expect("malformed outbox next phase"),
        "opaque state does not block outbox progress"
    );
    let record = support::lifecycle(&*storage)
        .get_outbox(key)
        .expect("malformed outbox read")
        .expect("malformed outbox record");
    assert_eq!(
        record.phase, next,
        "outbox record tracks the advanced phase"
    );
    let intent_state = match slot {
        StateSlot::Sampler => record.intent.sampler_state.as_ref(),
        StateSlot::Scheduler => record.intent.scheduler_state.as_ref(),
    };
    assert_eq!(
        intent_state,
        Some(&malformed),
        "outbox intent retains opaque state"
    );
    assert_outbox_wrote_slot(&*storage, study, slot, (&sampler, &scheduler), &malformed);
    assert_eq!(
        storage
            .get_trial(trial)
            .expect("malformed outbox trial")
            .state,
        TrialState::Complete,
        "outbox replay preserves the completed trial"
    );
    assert_concrete_restore_rejects(slot, &malformed);
}

/// Checks that the outbox wrote the opaque state into its own slot and left
/// the other slot at its baseline.
fn assert_outbox_wrote_slot(
    storage: &dyn Storage,
    study: StudyId,
    slot: StateSlot,
    (sampler, scheduler): (&StateBlob, &StateBlob),
    malformed: &StateBlob,
) {
    match slot {
        StateSlot::Sampler => {
            assert_eq!(
                storage
                    .get_state(&Scope::Sampler(study))
                    .expect("malformed outbox sampler"),
                Some(malformed.clone()),
                "outbox writes opaque sampler state"
            );
            assert_eq!(
                storage
                    .get_state(&Scope::Scheduler(study))
                    .expect("malformed outbox scheduler"),
                Some(scheduler.clone()),
                "sampler state write preserves scheduler state"
            );
        }
        StateSlot::Scheduler => {
            assert_eq!(
                storage
                    .get_state(&Scope::Sampler(study))
                    .expect("malformed outbox sampler"),
                Some(sampler.clone()),
                "scheduler state write preserves sampler state"
            );
            assert_eq!(
                storage
                    .get_state(&Scope::Scheduler(study))
                    .expect("malformed outbox scheduler"),
                Some(malformed.clone()),
                "outbox writes opaque scheduler state"
            );
        }
    }
}

fn check_claim_state_contract(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        "claim-state-compatibility",
        &[Direction::Minimize],
    );
    // Seed the predicted checkpoint slot before lifecycle management claims
    // the trial. Raw trial-scoped state is intentionally blocked once the
    // reservation exists, and ids differ between backends.
    let seed = storage
        .create_trial(study, None)
        .expect("seed id for checkpoint scope");
    let predicted = TrialId::new(seed.id.get() + 1);
    let scope = checkpoint::checkpoint_scope(study, predicted);
    let baseline = StateBlob::new(
        checkpoint::CHECKPOINT_BLOB_KIND,
        checkpoint::CHECKPOINT_BLOB_VERSION,
        serde_json::json!({"refs": {}}),
    );
    storage
        .put_state(scope.clone(), baseline.clone())
        .expect("pre-reservation checkpoint state");
    let reservation = support::make_reservation(&*storage, study, Some(2));
    assert_eq!(
        reservation.trial_id(),
        predicted,
        "reservation allocates the next trial id"
    );
    let before_trial = storage
        .get_trial(reservation.trial_id())
        .expect("claim baseline trial");
    let before_cursor = storage
        .sync(study, Cursor::BEGIN)
        .expect("claim baseline cursor")
        .cursor;
    let incompatible_claim = support::lifecycle(&*storage).claim(
        ClaimRequest::new(ClaimTarget::Reservation(reservation), WorkerId::new(1), 1).with_state(
            scope.clone(),
            StateBlob::new("different-checkpoint", 1, serde_json::json!({"refs": {}})),
        ),
    );
    assert!(
        matches!(&incompatible_claim, Err(Error::Incompatible { .. })),
        "claim result: {incompatible_claim:?}"
    );
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("claim rejected trial"),
        before_trial,
        "incompatible claim preserves the trial"
    );
    assert_eq!(
        storage.get_state(&scope).expect("claim state"),
        Some(baseline),
        "incompatible claim preserves checkpoint state"
    );
    assert_eq!(
        storage
            .sync(study, before_cursor)
            .expect("claim rejected cursor")
            .cursor,
        before_cursor,
        "incompatible claim emits no cursor delta"
    );
    let malformed = StateBlob::new(
        checkpoint::CHECKPOINT_BLOB_KIND,
        checkpoint::CHECKPOINT_BLOB_VERSION,
        serde_json::json!("not-a-checkpoint-map"),
    );
    let token = support::lifecycle(&*storage)
        .claim(
            ClaimRequest::new(ClaimTarget::Reservation(reservation), WorkerId::new(1), 1)
                .with_state(scope.clone(), malformed.clone()),
        )
        .expect("same-header opaque claim");
    assert_eq!(
        token.trial_id(),
        reservation.trial_id(),
        "claim token identifies the reserved trial"
    );
    assert_eq!(
        storage.get_state(&scope).expect("malformed claim state"),
        Some(malformed),
        "claim stores opaque checkpoint state"
    );
    let _ = checkpoint::CHECKPOINT_STATE
        .read::<TrialCheckpoints>(&*storage, study, reservation.trial_id())
        .expect_err("concrete checkpoint restore must reject malformed same-header data");
}

fn intent_with_hostile_state(new_storage: &dyn Fn() -> Box<dyn Storage>, stale: bool) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        if stale {
            "stale-intent-compatibility"
        } else {
            "terminal-intent-compatibility"
        },
        &[Direction::Minimize],
    );
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    let sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 1}));
    let scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 1}));
    storage
        .put_state(Scope::Sampler(study), sampler.clone())
        .expect("intent sampler baseline");
    storage
        .put_state(Scope::Scheduler(study), scheduler.clone())
        .expect("intent scheduler baseline");
    let token = support::claim(&*storage, reservation, 1, 1);
    let intent = FinalizationIntent::new()
        .with_sampler_state(hostile_state(StateSlot::Sampler, StateMismatch::WrongKind))
        .with_scheduler_state(hostile_state(StateSlot::Scheduler, StateMismatch::Newer));
    let before = storage.get_trial(trial).expect("intent baseline trial");
    let cursor = storage
        .sync(study, Cursor::BEGIN)
        .expect("intent baseline cursor")
        .cursor;
    let result = if stale {
        let observation = support::lifecycle(&*storage)
            .observe(trial)
            .expect("intent observation");
        support::lifecycle(&*storage)
            .fail_stale(FailStaleRequest::new(observation, 100, 1, "stale").with_intent(intent))
            .map(|_| ())
    } else {
        support::lifecycle(&*storage)
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
                intent,
            )
            .map(|_| ())
    };
    assert!(
        matches!(result, Err(Error::Incompatible { .. })),
        "finalization rejects incompatible state headers"
    );
    assert_eq!(
        storage.get_trial(trial).expect("intent rejected trial"),
        before,
        "rejected finalization preserves the trial"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("intent sampler"),
        Some(sampler),
        "rejected finalization preserves sampler state"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("intent scheduler"),
        Some(scheduler),
        "rejected finalization preserves scheduler state"
    );
    assert_eq!(
        storage
            .sync(study, cursor)
            .expect("intent rejected cursor")
            .cursor,
        cursor,
        "rejected finalization emits no cursor delta"
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .list_outbox()
            .expect("intent outboxes"),
        [] as [OutboxRecord; 0],
        "rejected finalization creates no outbox record"
    );
}

fn check_finalized_state_compatibility(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        "finalized-state-compatibility",
        &[Direction::Minimize],
    );
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    let token = support::claim(&*storage, reservation, 1, 1);
    support::lifecycle(&*storage)
        .terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![0.5]),
        ))
        .expect("finalized terminal");
    let scope = seed_protocol::fan_scope(study, trial);
    let baseline = StateBlob::new(
        seed_protocol::FAN_BLOB_KIND,
        1,
        serde_json::json!({"tune": [], "test": []}),
    );
    support::lifecycle(&*storage)
        .put_finalized_state(FinalizedStateRequest::new(
            trial,
            scope.clone(),
            baseline.clone(),
        ))
        .expect("finalized baseline");
    assert!(
        matches!(
            support::lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
                trial,
                scope.clone(),
                StateBlob::new("different-fan", 1, serde_json::json!({})),
            )),
            Err(Error::Incompatible { .. })
        ),
        "finalized state rejects a mismatched header"
    );
    assert_eq!(
        storage.get_state(&scope).expect("finalized state"),
        Some(baseline),
        "rejected finalized-state write preserves baseline"
    );
}

fn check_replacement_compatibility(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        "replacement-state-compatibility",
        &[Direction::Minimize],
    );
    let reservation = support::make_reservation(&*storage, study, Some(2));
    let trial = reservation.trial_id();
    let token = support::claim(&*storage, reservation, 1, 1);
    let effect = OutboxEffectIntent::new_with_replacement(
        1,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)),
    );
    let key = support::lifecycle(&*storage)
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("retry".into())),
            FinalizationIntent::new().with_effect(effect.clone()),
        )
        .expect("replacement terminal");
    let replacement_scope = storage::replacement_scope(study, TrialId::new(trial.get() + 1));
    let replacement_baseline = StateBlob::new("different-replacement", 1, serde_json::json!({}));
    storage
        .put_state(replacement_scope.clone(), replacement_baseline.clone())
        .expect("pre-replacement opaque state");
    let before_cursor = storage
        .sync(study, Cursor::BEGIN)
        .expect("replacement cursor")
        .cursor;
    assert!(
        matches!(
            support::lifecycle(&*storage).create_replacement(effect.key(key)),
            Err(Error::Incompatible { .. })
        ),
        "replacement rejects incompatible existing state"
    );
    assert_eq!(
        storage
            .get_state(&replacement_scope)
            .expect("replacement state"),
        Some(replacement_baseline),
        "rejected replacement preserves existing state"
    );
    assert_eq!(
        storage
            .sync(study, before_cursor)
            .expect("replacement rejected cursor")
            .cursor,
        before_cursor,
        "rejected replacement emits no cursor delta"
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .get_outbox(key)
            .expect("replacement outbox")
            .unwrap()
            .completed_effects,
        Vec::new(),
        "rejected replacement records no completed effect"
    );
}

/// Checks that state-bearing lifecycle writes reject incompatible canonical
/// headers before changing any trial, cursor, or outbox state.
pub fn check_state_compatibility_matrix(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    for slot in [StateSlot::Sampler, StateSlot::Scheduler] {
        for mismatch in STATE_MISMATCHES {
            pause_with_hostile_state(new_storage, slot, mismatch);
        }
        pause_with_malformed_state(new_storage, slot);
    }
    // Initial writes carry both seam states; the later callback phases carry
    // only their own state. Resume and Effects intentionally have no state
    // header payload; their no-state progression is covered by the replay
    // checks below.
    for mismatch in STATE_MISMATCHES {
        outbox_with_hostile_state(
            new_storage,
            OutboxPhase::Initial,
            StateSlot::Sampler,
            mismatch,
        );
        outbox_with_hostile_state(
            new_storage,
            OutboxPhase::Initial,
            StateSlot::Scheduler,
            mismatch,
        );
        outbox_with_hostile_state(
            new_storage,
            OutboxPhase::Sampler,
            StateSlot::Sampler,
            mismatch,
        );
        outbox_with_hostile_state(
            new_storage,
            OutboxPhase::Scheduler,
            StateSlot::Scheduler,
            mismatch,
        );
    }
    for (phase, slot) in [
        (OutboxPhase::Initial, StateSlot::Sampler),
        (OutboxPhase::Initial, StateSlot::Scheduler),
        (OutboxPhase::Sampler, StateSlot::Sampler),
        (OutboxPhase::Scheduler, StateSlot::Scheduler),
    ] {
        outbox_with_malformed_state(new_storage, phase, slot);
    }

    check_claim_state_contract(new_storage);
    for stale in [false, true] {
        intent_with_hostile_state(new_storage, stale);
    }
    check_finalized_state_compatibility(new_storage);
    check_replacement_compatibility(new_storage);
}
