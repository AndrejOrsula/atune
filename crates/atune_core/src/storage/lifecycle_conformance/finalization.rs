//! Finalization conformance checks: terminal atomicity, the durable outbox,
//! finalized state, and stale-owner failure atomicity.

use super::support;
use crate::direction::Direction;
use crate::error::Error;
use crate::id::TrialId;
use crate::storage::lifecycle::{
    FailStaleRequest, FinalizedStateRequest, RenewRequest, TerminalOutcome, TerminalRequest,
};
use crate::storage::{
    Cursor, FinalizationIntent, OutboxAdvanceRequest, OutboxEffectIntent, OutboxKey, OutboxPhase,
    ReplacementOutcome, ReplacementSpec, Scope, StateBlob, Storage,
};
use crate::trial::TrialState;

/// Checks terminal arity validation, atomicity, and all supported outcomes.
pub fn check_terminal_atomicity(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(
        &*storage,
        "lifecycle-terminal",
        &[Direction::Minimize, Direction::Maximize],
    );
    let reservation = support::make_reservation(&*storage, study, Some(3));
    let token = support::claim(&*storage, reservation, 1, 1);
    let before = storage
        .get_trial(reservation.trial_id())
        .expect("before bad terminal");
    assert!(matches!(
        support::lifecycle(&*storage).terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![1.0]),
        )),
        Err(Error::Conflict(_))
    ));
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("after bad terminal"),
        before
    );
    support::lifecycle(&*storage)
        .terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![1.0, 2.0]),
        ))
        .expect("complete");
    let complete = storage
        .get_trial(reservation.trial_id())
        .expect("complete read");
    assert_eq!(complete.state, TrialState::Complete);
    assert_eq!(complete.values, Some(vec![1.0, 2.0]));

    for (index, outcome) in [
        TerminalOutcome::Pruned(None),
        TerminalOutcome::Failed("boom".into()),
    ]
    .into_iter()
    .enumerate()
    {
        let reservation = support::make_reservation(&*storage, study, Some(3));
        let token = support::claim(&*storage, reservation, u64::try_from(index + 2).unwrap(), 1);
        support::lifecycle(&*storage)
            .terminal(TerminalRequest::new(token, outcome))
            .expect("terminal outcome");
        let trial = storage
            .get_trial(reservation.trial_id())
            .expect("terminal read");
        if index == 0 {
            assert_eq!(trial.state, TrialState::Pruned);
        } else {
            assert_eq!(trial.state, TrialState::Failed);
            assert_eq!(trial.error.as_deref(), Some("boom"));
        }
    }
}

/// Checks that terminal state and the initial durable intent are one commit,
/// including callback state and replacement metadata.
pub fn check_outbox_atomic_intent(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "outbox-atomic", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(2));
    let token = support::claim(&*storage, reservation, 1, 1);
    let replacement = ReplacementSpec::new(
        crate::trial::TrialTemplate::default(),
        1,
        Some(reservation.trial_id()),
    );
    let effect = OutboxEffectIntent::new_with_replacement(7, replacement);
    let intent = FinalizationIntent::new()
        .with_sampler_state(StateBlob::new(
            "sampler",
            1,
            serde_json::json!({"generation": 4}),
        ))
        .with_scheduler_state(StateBlob::new(
            "scheduler",
            1,
            serde_json::json!({"rung": 2}),
        ))
        .with_effect(effect);

    let key = support::lifecycle(&*storage)
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
            intent.clone(),
        )
        .expect("terminal and initial outbox intent");
    assert_eq!(key.trial_id(), reservation.trial_id());
    assert_eq!(key.epoch(), token.epoch());
    let record = support::lifecycle(&*storage)
        .get_outbox(key)
        .expect("outbox read")
        .expect("initial outbox");
    assert_eq!(record.phase, OutboxPhase::Initial);
    assert_eq!(record.terminal, TerminalOutcome::Complete(vec![0.5]));
    assert_eq!(record.intent, intent);
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("terminal trial")
            .state,
        TrialState::Complete
    );
    assert_eq!(
        storage
            .get_state(Scope::Sampler(study))
            .expect("sampler state")
            .expect("sampler blob")
            .data,
        serde_json::json!({"generation": 4})
    );

    // The terminal token is no longer live, and a second terminal call cannot
    // create a second initial intent.
    assert!(matches!(
        support::lifecycle(&*storage).terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![0.5]),
        )),
        Err(Error::LeaseLost)
    ));
    assert!(matches!(
        storage.put_state(
            Scope::Trial(reservation.trial_id()),
            StateBlob::new("raw", 1, serde_json::json!(true)),
        ),
        Err(Error::Unsupported(_))
    ));
}

/// Checks every outbox fault boundary by replaying the exact phase request,
/// including replacement of the terminal seam state by callback state.
///
/// It then verifies idempotent replacement creation and fully-done no-op
/// replay.
#[expect(
    clippy::too_many_lines,
    reason = "one conformance check walks every durable callback fault boundary"
)]
pub fn check_outbox_fault_order_and_replay(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "outbox-replay", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(2));
    let token = support::claim(&*storage, reservation, 1, 1);
    let baseline_sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 5}));
    let baseline_scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 3}));
    let key = support::lifecycle(&*storage)
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
            FinalizationIntent::new()
                .with_sampler_state(baseline_sampler.clone())
                .with_scheduler_state(baseline_scheduler.clone()),
        )
        .expect("terminal intent");
    assert_eq!(
        storage
            .get_state(Scope::Sampler(study))
            .expect("baseline sampler read"),
        Some(baseline_sampler)
    );
    assert_eq!(
        storage
            .get_state(Scope::Scheduler(study))
            .expect("baseline scheduler read"),
        Some(baseline_scheduler)
    );
    let replacement = ReplacementSpec::new(
        crate::trial::TrialTemplate::default(),
        1,
        Some(reservation.trial_id()),
    )
    .with_max_trials(Some(2));
    let effect = OutboxEffectIntent::new_with_replacement(11, replacement);
    let initial = OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_effect(effect.clone());
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(initial.clone())
            .expect("initial phase"),
        OutboxPhase::Sampler
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(initial)
            .expect("replay initial phase"),
        OutboxPhase::Sampler
    );

    for phase in [
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
    ] {
        let request = match phase {
            OutboxPhase::Sampler => OutboxAdvanceRequest::new(key, phase).with_sampler_state(
                StateBlob::new("sampler", 1, serde_json::json!({"generation": 6})),
            ),
            OutboxPhase::Scheduler => OutboxAdvanceRequest::new(key, phase).with_scheduler_state(
                StateBlob::new("scheduler", 1, serde_json::json!({"rung": 4})),
            ),
            _ => OutboxAdvanceRequest::new(key, phase),
        };
        let next = support::lifecycle(&*storage)
            .advance_outbox(request.clone())
            .expect("callback phase");
        assert_eq!(next, phase.next().expect("nonterminal phase"));
        assert_eq!(
            support::lifecycle(&*storage)
                .advance_outbox(request)
                .expect("replay callback phase"),
            next
        );
    }
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(
                OutboxAdvanceRequest::new(key, OutboxPhase::Sampler).with_sampler_state(
                    StateBlob::new("sampler", 99, serde_json::json!({"generation": 999})),
                ),
            )
            .expect("already-passed phase replay"),
        OutboxPhase::Effects
    );
    assert_eq!(
        storage
            .get_state(Scope::Sampler(study))
            .expect("post-callback sampler read")
            .expect("post-callback sampler")
            .data,
        serde_json::json!({"generation": 6})
    );
    assert_eq!(
        storage
            .get_state(Scope::Scheduler(study))
            .expect("post-callback scheduler read")
            .expect("post-callback scheduler")
            .data,
        serde_json::json!({"rung": 4})
    );
    let callback_record = support::lifecycle(&*storage)
        .get_outbox(key)
        .expect("post-callback outbox read")
        .expect("post-callback outbox");
    assert_eq!(
        callback_record
            .intent
            .sampler_state
            .as_ref()
            .map(|state| state.data.clone()),
        Some(serde_json::json!({"generation": 6}))
    );
    assert_eq!(
        callback_record
            .intent
            .scheduler_state
            .as_ref()
            .map(|state| state.data.clone()),
        Some(serde_json::json!({"rung": 4}))
    );

    let effects = OutboxAdvanceRequest::new(key, OutboxPhase::Effects).with_effect(effect.clone());
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(effects.clone())
            .expect("effects before execution"),
        OutboxPhase::Effects,
        "pending effects keep the cursor recoverable"
    );
    let effect_key = effect.key(key);
    let created = match support::lifecycle(&*storage)
        .create_replacement(effect_key)
        .expect("replacement creation")
    {
        ReplacementOutcome::Created(reservation) => reservation,
        other => panic!("first replacement call returned {other:?}"),
    };
    let replayed = support::lifecycle(&*storage)
        .create_replacement(effect_key)
        .expect("replacement replay");
    assert_eq!(
        replayed,
        ReplacementOutcome::AlreadyCreated(created),
        "effect replay must not create a duplicate trial"
    );
    assert_eq!(
        storage
            .sync(study, Cursor::BEGIN)
            .expect("trial count sync")
            .0
            .len(),
        2
    );
    let lineage = storage
        .get_state(crate::storage::replacement_scope(study, created.trial_id()))
        .expect("replacement metadata")
        .expect("replacement metadata blob");
    assert_eq!(lineage.kind, crate::storage::REPLACEMENT_BLOB_KIND);
    assert_eq!(lineage.data["attempt"], serde_json::json!(1));

    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(effects.clone())
            .expect("effects after execution"),
        OutboxPhase::Done
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(effects)
            .expect("replay effects after done"),
        OutboxPhase::Done
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Done))
            .expect("fully done no-op"),
        OutboxPhase::Done
    );
    let record = support::lifecycle(&*storage)
        .get_outbox(key)
        .expect("final outbox read")
        .expect("final outbox");
    assert_eq!(record.phase, OutboxPhase::Done);
    assert_eq!(record.intent.effects, vec![effect]);
    assert_eq!(record.completed_effects, vec![effect_key]);
    assert_eq!(
        support::lifecycle(&*storage)
            .list_outbox()
            .expect("outbox list")
            .len(),
        1
    );
}

/// Checks the post-terminal finalized-state operation and its raw-state fence.
pub fn check_finalized_state(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "finalized-state", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    let blob = StateBlob::new("fan", 1, serde_json::json!({"held_out": [0.25]}));

    assert!(matches!(
        support::lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
            trial,
            Scope::Trial(trial),
            blob.clone(),
        )),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        support::lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
            TrialId::new(u64::MAX),
            Scope::Trial(trial),
            blob.clone(),
        )),
        Err(Error::NotFound(_))
    ));

    let token = support::claim(&*storage, reservation, 1, 1);
    support::lifecycle(&*storage)
        .terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![0.25]),
        ))
        .expect("terminal");
    let finalized = FinalizedStateRequest::new(trial, Scope::Trial(trial), blob.clone());
    support::lifecycle(&*storage)
        .put_finalized_state(finalized.clone())
        .expect("finalized state");
    support::lifecycle(&*storage)
        .put_finalized_state(finalized)
        .expect("idempotent finalized state");
    let replacement = StateBlob::new("fan", 1, serde_json::json!({"held_out": [0.5]}));
    support::lifecycle(&*storage)
        .put_finalized_state(FinalizedStateRequest::new(
            trial,
            Scope::Trial(trial),
            replacement.clone(),
        ))
        .expect("replace finalized state");
    assert_eq!(
        storage
            .get_state(Scope::Trial(trial))
            .expect("finalized read"),
        Some(replacement)
    );
    for (outcome, marker) in [
        (TerminalOutcome::Pruned(None), "pruned"),
        (TerminalOutcome::Failed("failed".into()), "failed"),
    ] {
        let terminal_reservation = support::make_reservation(&*storage, study, Some(3));
        let terminal_trial = terminal_reservation.trial_id();
        let terminal_token = support::claim(&*storage, terminal_reservation, 2, 1);
        support::lifecycle(&*storage)
            .terminal(TerminalRequest::new(terminal_token, outcome))
            .expect("other terminal state");
        support::lifecycle(&*storage)
            .put_finalized_state(FinalizedStateRequest::new(
                terminal_trial,
                Scope::Trial(terminal_trial),
                StateBlob::new("fan", 1, serde_json::json!({"state": marker})),
            ))
            .expect("finalized state on every terminal variant");
    }

    assert!(matches!(
        support::lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
            trial,
            crate::pareto::constraint_scope(study, trial),
            StateBlob::new("constraints", 1, serde_json::json!([0.0])),
        )),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        support::lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
            trial,
            Scope::Study(study),
            StateBlob::new("bad", 1, serde_json::json!(true)),
        )),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        storage.put_state(
            Scope::Trial(trial),
            StateBlob::new("raw", 1, serde_json::json!(true)),
        ),
        Err(Error::Unsupported(_))
    ));

    let other = support::make_study(&*storage, "finalized-state-other", &[Direction::Minimize]);
    let other_reservation = support::make_reservation(&*storage, other, Some(1));
    assert!(matches!(
        support::lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
            trial,
            Scope::Trial(other_reservation.trial_id()),
            blob,
        )),
        Err(Error::Conflict(_))
    ));
}

/// Checks stale-failure winner atomicity and loser no-op behavior.
pub fn check_fail_stale_outbox_atomicity(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "fail-stale-outbox", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(3));
    let trial = reservation.trial_id();
    let token = support::claim(&*storage, reservation, 1, 10);
    let observation = support::lifecycle(&*storage)
        .observe(trial)
        .expect("stale observation");
    let intent = FinalizationIntent::new()
        .with_sampler_state(StateBlob::new(
            "sampler",
            1,
            serde_json::json!({"generation": 2}),
        ))
        .with_scheduler_state(StateBlob::new(
            "scheduler",
            1,
            serde_json::json!({"rung": 1}),
        ))
        .with_effect(OutboxEffectIntent::new_with_replacement(
            4,
            ReplacementSpec::new(crate::trial::TrialTemplate::default(), 1, Some(trial))
                .with_max_trials(Some(3)),
        ));
    assert!(
        support::lifecycle(&*storage)
            .fail_stale(
                FailStaleRequest::new(observation, 100, 1, "stale owner")
                    .with_intent(intent.clone()),
            )
            .expect("stale winner")
    );
    let key = OutboxKey::new(trial, token.worker(), token.epoch());
    let record = support::lifecycle(&*storage)
        .get_outbox(key)
        .expect("stale outbox read")
        .expect("stale outbox");
    assert_eq!(record.phase, OutboxPhase::Initial);
    assert_eq!(
        record.terminal,
        TerminalOutcome::Failed("stale owner".into())
    );
    assert_eq!(record.intent, intent);
    assert_eq!(
        storage.get_trial(trial).expect("failed trial").state,
        TrialState::Failed
    );
    assert!(matches!(
        support::lifecycle(&*storage).fail_stale(
            FailStaleRequest::new(observation, 100, 1, "duplicate").with_intent(
                FinalizationIntent::new().with_sampler_state(StateBlob::new(
                    "sampler",
                    9,
                    serde_json::json!({"generation": 99}),
                ))
            ),
        ),
        Ok(false)
    ));
    assert_eq!(
        support::lifecycle(&*storage)
            .get_outbox(key)
            .expect("replayed stale outbox read")
            .expect("replayed stale outbox"),
        record
    );

    let losing_reservation = support::make_reservation(&*storage, study, Some(3));
    let losing_trial = losing_reservation.trial_id();
    let losing_token = support::claim(&*storage, losing_reservation, 2, 10);
    let losing_observation = support::lifecycle(&*storage)
        .observe(losing_trial)
        .expect("losing observation");
    support::lifecycle(&*storage)
        .renew(RenewRequest::new(losing_token, 20))
        .expect("renew before stale loss");
    assert!(matches!(
        support::lifecycle(&*storage).fail_stale(
            FailStaleRequest::new(losing_observation, 100, 1, "lost race")
                .with_intent(FinalizationIntent::default()),
        ),
        Ok(false)
    ));
    assert_eq!(
        storage.get_trial(losing_trial).expect("losing trial").state,
        TrialState::Running
    );
    assert!(
        support::lifecycle(&*storage)
            .get_outbox(OutboxKey::new(
                losing_trial,
                losing_observation.owner().expect("losing owner"),
                losing_observation.epoch(),
            ))
            .expect("losing outbox read")
            .is_none()
    );
}
