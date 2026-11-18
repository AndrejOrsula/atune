//! Finalization conformance checks: terminal atomicity, the durable outbox,
//! finalized state, and stale-owner failure atomicity.

use super::support;
use crate::direction::Direction;
use crate::error::Error;
use crate::id::{StudyId, TrialId};
use crate::storage::lifecycle::{
    FailStaleRequest, FinalizedStateRequest, RenewRequest, TerminalOutcome, TerminalRequest,
};
use crate::storage::{
    Cursor, FinalizationIntent, OutboxAdvanceRequest, OutboxEffectIntent, OutboxKey, OutboxPhase,
    ReplacementOutcome, ReplacementSpec, Scope, StateBlob, Storage,
};
use crate::trial::{TrialState, TrialTemplate};
use crate::{pareto, storage};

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
    assert!(
        matches!(
            support::lifecycle(&*storage).terminal(TerminalRequest::new(
                token,
                TerminalOutcome::Complete(vec![1.0]),
            )),
            Err(Error::Conflict(_))
        ),
        "terminal outcomes must match study arity"
    );
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("after bad terminal"),
        before,
        "a rejected terminal request leaves the trial unchanged"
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
    assert_eq!(
        complete.state,
        TrialState::Complete,
        "completion records a terminal trial state"
    );
    assert_eq!(
        complete.values,
        Some(vec![1.0, 2.0]),
        "completed objective values are persisted"
    );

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
            assert_eq!(
                trial.state,
                TrialState::Pruned,
                "a prune outcome records pruned state"
            );
        } else {
            assert_eq!(
                trial.state,
                TrialState::Failed,
                "a failure outcome records failed state"
            );
            assert_eq!(
                trial.error.as_deref(),
                Some("boom"),
                "the failure reason is persisted"
            );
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
    let replacement =
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(reservation.trial_id()));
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
    assert_eq!(
        key.trial_id(),
        reservation.trial_id(),
        "outbox key identifies the finalized trial"
    );
    assert_eq!(
        key.epoch(),
        token.epoch(),
        "outbox key preserves the terminal epoch"
    );
    let record = support::lifecycle(&*storage)
        .get_outbox(key)
        .expect("outbox read")
        .expect("initial outbox");
    assert_eq!(
        record.phase,
        OutboxPhase::Initial,
        "new terminal intents begin in the initial phase"
    );
    assert_eq!(
        record.terminal,
        TerminalOutcome::Complete(vec![0.5]),
        "outbox records the terminal outcome"
    );
    assert_eq!(
        record.intent, intent,
        "outbox retains the requested callback intent"
    );
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("terminal trial")
            .state,
        TrialState::Complete,
        "terminal state commits with its outbox intent"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("sampler state")
            .expect("sampler blob")
            .data,
        serde_json::json!({"generation": 4}),
        "initial sampler state commits with the terminal intent"
    );

    // The terminal token is no longer live, and a second terminal call cannot
    // create a second initial intent.
    assert!(
        matches!(
            support::lifecycle(&*storage).terminal(TerminalRequest::new(
                token,
                TerminalOutcome::Complete(vec![0.5]),
            )),
            Err(Error::LeaseLost)
        ),
        "a terminal token cannot create a second intent"
    );
    assert!(
        matches!(
            storage.put_state(
                Scope::Trial(reservation.trial_id()),
                StateBlob::new("raw", 1, serde_json::json!(true)),
            ),
            Err(Error::Unsupported(_))
        ),
        "raw state writes cannot bypass finalization"
    );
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
            .get_state(&Scope::Sampler(study))
            .expect("baseline sampler read"),
        Some(baseline_sampler),
        "terminal intent commits baseline sampler state"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("baseline scheduler read"),
        Some(baseline_scheduler),
        "terminal intent commits baseline scheduler state"
    );
    let replacement =
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(reservation.trial_id()))
            .with_max_trials(Some(2));
    let effect = OutboxEffectIntent::new_with_replacement(11, replacement);
    let initial = OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_effect(effect.clone());
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(initial.clone())
            .expect("initial phase"),
        OutboxPhase::Sampler,
        "initial phase advances to the sampler callback"
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(initial)
            .expect("replay initial phase"),
        OutboxPhase::Sampler,
        "replaying the initial phase is idempotent"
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
        assert_eq!(
            next,
            phase.next().expect("nonterminal phase"),
            "each callback advances one outbox phase"
        );
        assert_eq!(
            support::lifecycle(&*storage)
                .advance_outbox(request)
                .expect("replay callback phase"),
            next,
            "replaying a callback keeps its phase advance"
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
        OutboxPhase::Effects,
        "replaying a passed callback preserves the cursor"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("post-callback sampler read")
            .expect("post-callback sampler")
            .data,
        serde_json::json!({"generation": 6}),
        "sampler callback state replaces the terminal baseline"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("post-callback scheduler read")
            .expect("post-callback scheduler")
            .data,
        serde_json::json!({"rung": 4}),
        "scheduler callback state replaces the terminal baseline"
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
        Some(serde_json::json!({"generation": 6})),
        "outbox retains the sampler callback state"
    );
    assert_eq!(
        callback_record
            .intent
            .scheduler_state
            .as_ref()
            .map(|state| state.data.clone()),
        Some(serde_json::json!({"rung": 4})),
        "outbox retains the scheduler callback state"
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
            .deltas
            .len(),
        2,
        "replacement creation adds exactly one trial"
    );
    let lineage = storage
        .get_state(&storage::replacement_scope(study, created.trial_id()))
        .expect("replacement metadata")
        .expect("replacement metadata blob");
    assert_eq!(
        lineage.kind,
        storage::REPLACEMENT_BLOB_KIND,
        "replacement metadata uses the conformance kind"
    );
    assert_eq!(
        lineage.data["attempt"],
        serde_json::json!(1),
        "replacement metadata records its attempt"
    );

    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(effects.clone())
            .expect("effects after execution"),
        OutboxPhase::Done,
        "completed effects advance the outbox to done"
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(effects)
            .expect("replay effects after done"),
        OutboxPhase::Done,
        "replaying completed effects remains done"
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Done))
            .expect("fully done no-op"),
        OutboxPhase::Done,
        "a done cursor accepts no-op replay"
    );
    let record = support::lifecycle(&*storage)
        .get_outbox(key)
        .expect("final outbox read")
        .expect("final outbox");
    assert_eq!(
        record.phase,
        OutboxPhase::Done,
        "outbox completion is durable"
    );
    assert_eq!(
        record.intent.effects,
        vec![effect],
        "outbox retains the requested effects"
    );
    assert_eq!(
        record.completed_effects,
        vec![effect_key],
        "outbox records the completed effect key"
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .list_outbox()
            .expect("outbox list")
            .len(),
        1,
        "completed outbox records remain discoverable"
    );
}

/// Checks the post-terminal finalized-state operation and its raw-state fence.
pub fn check_finalized_state(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "finalized-state", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    let blob = StateBlob::new("fan", 1, serde_json::json!({"held_out": [0.25]}));

    assert!(
        matches!(
            support::lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
                trial,
                Scope::Trial(trial),
                blob.clone(),
            )),
            Err(Error::Conflict(_))
        ),
        "finalized state requires a terminal trial"
    );
    assert!(
        matches!(
            support::lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
                TrialId::new(u64::MAX),
                Scope::Trial(trial),
                blob.clone(),
            )),
            Err(Error::NotFound(_))
        ),
        "finalized state must reference an existing trial"
    );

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
            .get_state(&Scope::Trial(trial))
            .expect("finalized read"),
        Some(replacement),
        "a finalized-state update replaces the prior blob"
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

    assert_finalized_state_fences(&*storage, study, trial, blob);
}

/// Checks that finalized state reaches only its own trial's scope and that
/// raw state writes cannot bypass that fence.
fn assert_finalized_state_fences(
    storage: &dyn Storage,
    study: StudyId,
    trial: TrialId,
    blob: StateBlob,
) {
    assert!(
        matches!(
            support::lifecycle(storage).put_finalized_state(FinalizedStateRequest::new(
                trial,
                pareto::constraint_scope(study, trial),
                StateBlob::new("constraints", 1, serde_json::json!([0.0])),
            )),
            Err(Error::Conflict(_))
        ),
        "finalized state cannot target the constraints scope"
    );
    assert!(
        matches!(
            support::lifecycle(storage).put_finalized_state(FinalizedStateRequest::new(
                trial,
                Scope::Study(study),
                StateBlob::new("bad", 1, serde_json::json!(true)),
            )),
            Err(Error::Conflict(_))
        ),
        "finalized state must target a trial scope"
    );
    assert!(
        matches!(
            storage.put_state(
                Scope::Trial(trial),
                StateBlob::new("raw", 1, serde_json::json!(true)),
            ),
            Err(Error::Unsupported(_))
        ),
        "raw state writes cannot bypass finalized-state fencing"
    );

    let other = support::make_study(storage, "finalized-state-other", &[Direction::Minimize]);
    let other_reservation = support::make_reservation(storage, other, Some(1));
    assert!(
        matches!(
            support::lifecycle(storage).put_finalized_state(FinalizedStateRequest::new(
                trial,
                Scope::Trial(other_reservation.trial_id()),
                blob,
            )),
            Err(Error::Conflict(_))
        ),
        "finalized state scope must belong to its trial"
    );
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
            ReplacementSpec::new(TrialTemplate::default(), 1, Some(trial)).with_max_trials(Some(3)),
        ));
    assert!(
        support::lifecycle(&*storage)
            .fail_stale(
                FailStaleRequest::new(observation, 100, 1, "stale owner")
                    .with_intent(intent.clone()),
            )
            .expect("stale winner"),
        "the stale observation wins finalization"
    );
    let key = OutboxKey::new(trial, token.worker(), token.epoch());
    let record = support::lifecycle(&*storage)
        .get_outbox(key)
        .expect("stale outbox read")
        .expect("stale outbox");
    assert_eq!(
        record.phase,
        OutboxPhase::Initial,
        "stale failure creates an initial outbox record"
    );
    assert_eq!(
        record.terminal,
        TerminalOutcome::Failed("stale owner".into()),
        "outbox records the stale failure outcome"
    );
    assert_eq!(
        record.intent, intent,
        "stale finalization preserves its callback intent"
    );
    assert_eq!(
        storage.get_trial(trial).expect("failed trial").state,
        TrialState::Failed,
        "the stale winner marks its trial failed"
    );
    assert!(
        matches!(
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
        ),
        "a duplicate stale observation cannot replace the winner's intent"
    );
    assert_eq!(
        support::lifecycle(&*storage)
            .get_outbox(key)
            .expect("replayed stale outbox read")
            .expect("replayed stale outbox"),
        record,
        "duplicate stale failure leaves the outbox unchanged"
    );
    check_renewed_lease_defeats_stale(&*storage, study);
}

/// Checks that a lease renewed after observation defeats the stale failure
/// and leaves no outbox behind.
fn check_renewed_lease_defeats_stale(storage: &dyn Storage, study: StudyId) {
    let losing_reservation = support::make_reservation(storage, study, Some(3));
    let losing_trial = losing_reservation.trial_id();
    let losing_token = support::claim(storage, losing_reservation, 2, 10);
    let losing_observation = support::lifecycle(storage)
        .observe(losing_trial)
        .expect("losing observation");
    support::lifecycle(storage)
        .renew(RenewRequest::new(losing_token, 20))
        .expect("renew before stale loss");
    assert!(
        matches!(
            support::lifecycle(storage).fail_stale(
                FailStaleRequest::new(losing_observation, 100, 1, "lost race")
                    .with_intent(FinalizationIntent::default()),
            ),
            Ok(false)
        ),
        "a renewed lease defeats the stale observation"
    );
    assert_eq!(
        storage.get_trial(losing_trial).expect("losing trial").state,
        TrialState::Running,
        "the renewed owner's trial remains running"
    );
    assert!(
        support::lifecycle(storage)
            .get_outbox(OutboxKey::new(
                losing_trial,
                losing_observation.owner().expect("losing owner"),
                losing_observation.epoch(),
            ))
            .expect("losing outbox read")
            .is_none(),
        "a losing stale observation creates no outbox"
    );
}
