//! Backend-independent conformance checks for [`super::TrialLifecycleStorage`].
//!
//! The checks use only the public `Storage` and lifecycle capability seams, so
//! journal, `SQLite`, and remote adapters can reuse them without sharing the
//! memory backend's private maps.  A factory must return a fresh backend whose
//! `Storage::trial_lifecycle` is present.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    clippy::missing_panics_doc,
    reason = "conformance checks report violations by panicking"
)]

use crate::error::Error;
use crate::id::{StudyId, WorkerId};
use crate::pareto::constraint::{CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints};
use crate::space::{Distribution, ParamValue};
use crate::storage::lifecycle::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizedStateRequest, RenewRequest, ReservationOutcome,
    ReserveAndCreateRequest, TerminalOutcome, TerminalRequest, TrialLifecycleStorage,
};
use crate::storage::{
    Cursor, FinalizationIntent, OutboxAdvanceRequest, OutboxEffectIntent, OutboxKey, OutboxPhase,
    ReplacementOutcome, ReplacementSpec, Scope, StateBlob, Storage,
};
use crate::study::{Direction, StudyConfig};
use crate::trial::TrialState;
use std::sync::Arc;

fn lifecycle(storage: &dyn Storage) -> &dyn TrialLifecycleStorage {
    storage
        .trial_lifecycle()
        .unwrap_or_else(|| panic!("storage has no trial lifecycle capability"))
}

fn make_study(storage: &dyn Storage, name: &str, directions: &[Direction]) -> StudyId {
    let cfg = StudyConfig::new(name)
        .with_directions(directions.iter().copied())
        .expect("directions are valid");
    storage.create_study(cfg).expect("create study")
}

fn make_reservation(
    storage: &dyn Storage,
    study: StudyId,
    max_trials: Option<u64>,
) -> crate::storage::TrialReservation {
    match lifecycle(storage)
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, max_trials))
        .expect("reserve trial")
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unexpected exhausted budget"),
    }
}

fn claim(
    storage: &dyn Storage,
    trial: crate::storage::TrialReservation,
    worker: u64,
    heartbeat_millis: u64,
) -> crate::storage::TrialOwnerToken {
    lifecycle(storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(trial),
            WorkerId::new(worker),
            heartbeat_millis,
        ))
        .expect("claim trial")
}

/// Checks global budget accounting and contiguous numbers under reservation
/// contention.
pub fn check_budget_concurrency(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study = make_study(&*storage, "lifecycle-budget", &[Direction::Minimize]);

    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    let outcomes = {
        use std::sync::{Arc, Barrier};
        use std::thread;

        const WORKERS: usize = 16;
        const MAX_TRIALS: u64 = 7;
        let barrier = Arc::new(Barrier::new(WORKERS));
        let handles = (0..WORKERS)
            .map(|_| {
                let storage = Arc::clone(&storage);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    lifecycle(&*storage)
                        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(
                            study,
                            Some(MAX_TRIALS),
                        ))
                        .expect("contended reservation")
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("reservation worker"))
            .collect::<Vec<_>>()
    };

    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    let outcomes = (0..7)
        .map(|_| {
            lifecycle(&*storage)
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(7)))
                .expect("reservation")
        })
        .collect::<Vec<_>>();

    let mut numbers = outcomes
        .iter()
        .filter_map(|outcome| match outcome {
            ReservationOutcome::Created(reservation) => Some(
                storage
                    .get_trial(reservation.trial_id())
                    .expect("created trial read")
                    .number
                    .get(),
            ),
            ReservationOutcome::Exhausted => None,
        })
        .collect::<Vec<_>>();
    numbers.sort_unstable();
    assert_eq!(
        numbers,
        (0..u64::try_from(numbers.len()).unwrap()).collect::<Vec<_>>()
    );
    assert_eq!(numbers.len(), 7, "exactly the budget may be created");
    assert!(matches!(
        lifecycle(&*storage)
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(7)))
            .expect("exhausted reservation"),
        ReservationOutcome::Exhausted
    ));

    // A raw record is also durable budget consumption. It remains a valid raw
    // CRUD operation, but future lifecycle reservations see it globally.
    let other = make_study(&*storage, "lifecycle-budget-raw", &[Direction::Minimize]);
    storage.create_trial(other, None).expect("raw trial");
    assert!(matches!(
        lifecycle(&*storage)
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(other, Some(1)))
            .expect("raw budget reservation"),
        ReservationOutcome::Exhausted
    ));
}

/// Checks that claim atomically writes initial parameters/state and the first
/// owner heartbeat.
pub fn check_claim_and_heartbeat(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "lifecycle-claim", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(1));
    let before = storage
        .sync(study, Cursor::BEGIN)
        .expect("sync before claim")
        .1;
    let scope = crate::checkpoint::checkpoint_scope(study, reservation.trial_id());
    let params = vec![(
        "lr".into(),
        Distribution::float(0.0, 1.0).expect("distribution"),
        ParamValue::F64(0.25),
    )];
    let token = lifecycle(&*storage)
        .claim(
            ClaimRequest::new(ClaimTarget::Reservation(reservation), WorkerId::new(3), 41)
                .with_params(params)
                .with_state(
                    scope.clone(),
                    StateBlob::new("checkpoint", 1, serde_json::json!("p")),
                ),
        )
        .expect("claim");

    let frozen = storage
        .get_trial(reservation.trial_id())
        .expect("trial after claim");
    assert_eq!(frozen.state, TrialState::Running);
    assert_eq!(frozen.worker, Some(WorkerId::new(3)));
    assert_eq!(frozen.heartbeat_millis, Some(41));
    assert_eq!(frozen.params.get("lr"), Some(&ParamValue::F64(0.25)));
    assert_eq!(
        storage.get_state(scope).expect("state read").unwrap().data,
        serde_json::json!("p")
    );
    let observation = lifecycle(&*storage)
        .observe(reservation.trial_id())
        .expect("observe claim");
    assert_eq!(observation.owner(), Some(WorkerId::new(3)));
    assert_eq!(observation.epoch(), token.epoch());
    assert_eq!(observation.heartbeat_millis(), Some(41));
    assert_eq!(observation.heartbeat_seq(), 1);
    let (_, after) = storage.sync(study, before).expect("sync after claim");
    assert_eq!(after.get(), before.get() + 1, "claim emits one delta");
}

/// Checks conditional reservation abandonment and durable failure reason.
pub fn check_abandon(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "lifecycle-abandon", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(1));
    assert!(
        lifecycle(&*storage)
            .abandon(AbandonRequest::new(
                reservation,
                "context construction failed"
            ))
            .expect("abandon")
    );
    let failed = storage
        .get_trial(reservation.trial_id())
        .expect("failed trial");
    assert_eq!(failed.state, TrialState::Failed);
    assert_eq!(failed.error.as_deref(), Some("context construction failed"));
    assert!(
        !lifecycle(&*storage)
            .abandon(AbandonRequest::new(reservation, "second attempt"))
            .expect("conditional second abandon")
    );
}

/// Checks that raw ownership-scoped mutators cannot bypass a lifecycle lease.
pub fn check_raw_mutators_reject_lifecycle_records(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "lifecycle-raw", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    let distribution = Distribution::float(0.0, 1.0).expect("distribution");
    let (_, cursor) = storage
        .sync(study, Cursor::BEGIN)
        .expect("raw bypass cursor");
    let before = storage.get_trial(trial).expect("raw bypass baseline");

    assert!(matches!(
        storage.try_transition(trial, TrialState::Waiting, TrialState::Running),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        storage.write_params(
            trial,
            &[("x".into(), distribution.clone(), ParamValue::F64(0.5))],
        ),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        storage.report(trial, 1, &[0.5]),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        storage.set_values(trial, &[0.5]),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        storage.set_error(trial, "bypass"),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        storage.heartbeat(trial, 5),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        storage.set_trial_user_attr(trial, "bypass", serde_json::json!(true)),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        storage.put_state(
            Scope::Trial(trial),
            StateBlob::new("bypass", 1, serde_json::json!(true)),
        ),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        storage.put_state(
            crate::checkpoint::checkpoint_scope(study, trial),
            StateBlob::new("bypass", 1, serde_json::json!(true)),
        ),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(storage.get_trial(trial).expect("raw bypass read"), before);
    assert!(
        storage
            .get_state(Scope::Trial(trial))
            .expect("raw state read")
            .is_none()
    );
    let (deltas, after) = storage.sync(study, cursor).expect("raw sync");
    assert!(deltas.is_empty());
    assert_eq!(after, cursor);
}

/// Checks that a renewal and stale failover race has exactly one committed
/// winner.
pub fn check_renew_vs_stale_fail_race(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study = make_study(&*storage, "lifecycle-race", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(1));
    let token = claim(&*storage, reservation, 1, 10);
    let observation = lifecycle(&*storage)
        .observe(reservation.trial_id())
        .expect("race observation");

    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    let (renewed, stale_failed) = {
        use std::sync::{Arc, Barrier};
        use std::thread;
        let barrier = Arc::new(Barrier::new(2));
        let renew_storage = Arc::clone(&storage);
        let fail_storage = Arc::clone(&storage);
        let renew_barrier = Arc::clone(&barrier);
        let fail_barrier = Arc::clone(&barrier);
        let renew = thread::spawn(move || {
            renew_barrier.wait();
            lifecycle(&*renew_storage).renew(RenewRequest::new(token, 11))
        });
        let fail = thread::spawn(move || {
            fail_barrier.wait();
            lifecycle(&*fail_storage).fail_stale(FailStaleRequest::new(
                observation,
                100,
                1,
                "heartbeat expired",
            ))
        });
        (
            renew.join().expect("renew worker"),
            fail.join().expect("failover worker"),
        )
    };

    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    let (renewed, stale_failed) = (
        lifecycle(&*storage).renew(RenewRequest::new(token, 11)),
        lifecycle(&*storage).fail_stale(FailStaleRequest::new(
            observation,
            100,
            1,
            "heartbeat expired",
        )),
    );

    let renewed_ok = renewed.is_ok();
    let stale_ok = matches!(stale_failed, Ok(true));
    assert_ne!(renewed_ok, stale_ok, "exactly one race winner must commit");
    let frozen = storage
        .get_trial(reservation.trial_id())
        .expect("race result");
    if renewed_ok {
        assert_eq!(frozen.state, TrialState::Running);
        assert_eq!(frozen.heartbeat_millis, Some(11));
    } else {
        assert_eq!(frozen.state, TrialState::Failed);
        assert_eq!(frozen.error.as_deref(), Some("heartbeat expired"));
    }
}

/// Checks that stale owner tokens cannot mutate any fenced operation, and
/// that state scopes are restricted to the token's trial.
#[allow(
    clippy::too_many_lines,
    reason = "one conformance check enumerates every stale-token mutation surface"
)]
pub fn check_stale_token_rejection(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "lifecycle-fence", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(2));
    let first = claim(&*storage, reservation, 1, 10);
    let old_observation = lifecycle(&*storage)
        .observe(reservation.trial_id())
        .expect("old observation");
    lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(first, FencedMutation::Pause))
        .expect("pause");
    let second = lifecycle(&*storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reservation.trial_id()),
            WorkerId::new(2),
            20,
        ))
        .expect("reclaim");
    assert!(second.epoch() > first.epoch());
    let (_, before_state_cursor) = storage
        .sync(study, Cursor::BEGIN)
        .expect("before state cursor");
    let trial_scope = Scope::Trial(reservation.trial_id());
    let live_fan = StateBlob::new(
        crate::seed_protocol::FAN_BLOB_KIND,
        crate::seed_protocol::FAN_BLOB_VERSION,
        serde_json::json!({"owner": "current"}),
    );
    lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(
            second,
            FencedMutation::PutState {
                scope: trial_scope.clone(),
                blob: live_fan.clone(),
            },
        ))
        .expect("current scoped state");
    lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(
            second,
            FencedMutation::SetUserAttr {
                key: "fold".into(),
                value: serde_json::json!({"index": 2}),
            },
        ))
        .expect("current user attr");
    assert!(matches!(
        lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
            second,
            FencedMutation::SetUserAttr {
                key: "atune:trial_id".into(),
                value: serde_json::json!(99),
            },
        )),
        Err(Error::Conflict(_))
    ));
    let (state_deltas, _) = storage
        .sync(study, before_state_cursor)
        .expect("state mutation delta");
    assert_eq!(
        state_deltas.len(),
        1,
        "several unseen mutations of one trial coalesce to its latest complete snapshot"
    );
    let before = storage
        .get_trial(reservation.trial_id())
        .expect("before stale");
    assert_eq!(
        before.user_attrs.get("fold"),
        Some(&serde_json::json!({"index": 2}))
    );

    let valid_params = vec![(
        "x".into(),
        Distribution::float(0.0, 1.0).expect("distribution"),
        ParamValue::F64(0.5),
    )];
    let stale_mutations = [
        FencedMutation::WriteParams(valid_params),
        FencedMutation::Report {
            step: 1,
            values: vec![0.5],
        },
        FencedMutation::SetUserAttr {
            key: "stale".into(),
            value: serde_json::json!(true),
        },
        FencedMutation::PutState {
            scope: trial_scope.clone(),
            blob: StateBlob::new(
                crate::seed_protocol::FAN_BLOB_KIND,
                crate::seed_protocol::FAN_BLOB_VERSION,
                serde_json::json!({"owner": "stale"}),
            ),
        },
        FencedMutation::PutState {
            scope: crate::checkpoint::checkpoint_scope(study, reservation.trial_id()),
            blob: StateBlob::new("checkpoint", 1, serde_json::json!("stale")),
        },
        FencedMutation::PutState {
            scope: crate::storage::replacement_scope(study, reservation.trial_id()),
            blob: StateBlob::new("replacement", 1, serde_json::json!("stale")),
        },
        FencedMutation::PutConstraints {
            scope: crate::pareto::constraint_scope(study, reservation.trial_id()),
            blob: StateBlob::encode(
                CONSTRAINT_BLOB_KIND,
                CONSTRAINT_BLOB_VERSION,
                &TrialConstraints::new(vec![0.0]),
            )
            .expect("constraint blob"),
            arity: 1,
        },
        FencedMutation::Pause,
        FencedMutation::PauseWithState {
            sampler_state: Some(StateBlob::new("sampler", 1, serde_json::json!("stale"))),
            scheduler_state: Some(StateBlob::new("scheduler", 1, serde_json::json!("stale"))),
        },
    ];
    for mutation in stale_mutations {
        assert!(matches!(
            lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(first, mutation)),
            Err(Error::LeaseLost)
        ));
        assert_eq!(
            storage
                .get_trial(reservation.trial_id())
                .expect("stale read"),
            before
        );
    }
    assert_eq!(
        storage
            .get_state(trial_scope)
            .expect("fan state after stale writes"),
        Some(live_fan),
        "a stale epoch cannot replace the durable fan"
    );
    assert!(
        storage
            .get_state(crate::checkpoint::checkpoint_scope(
                study,
                reservation.trial_id(),
            ))
            .expect("checkpoint after stale write")
            .is_none()
    );
    assert!(
        storage
            .get_state(crate::storage::replacement_scope(
                study,
                reservation.trial_id(),
            ))
            .expect("replacement after stale write")
            .is_none()
    );
    assert!(
        storage
            .get_state(Scope::Sampler(study))
            .expect("sampler state")
            .is_none()
    );
    assert!(
        storage
            .get_state(Scope::Scheduler(study))
            .expect("scheduler state")
            .is_none()
    );
    assert!(matches!(
        lifecycle(&*storage).renew(RenewRequest::new(first, 30)),
        Err(Error::LeaseLost)
    ));
    assert!(matches!(
        lifecycle(&*storage).terminal(TerminalRequest::new(
            first,
            TerminalOutcome::Complete(vec![1.0]),
        )),
        Err(Error::LeaseLost)
    ));
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("stale terminal read"),
        before
    );
    assert!(matches!(
        lifecycle(&*storage).fail_stale(FailStaleRequest::new(
            old_observation,
            100,
            1,
            "old observation",
        )),
        Ok(false)
    ));

    let other = make_reservation(&*storage, study, Some(2));
    // A current token still cannot write a study or another trial's scope.
    for scope in [
        Scope::Study(study),
        Scope::Sampler(study),
        Scope::Scheduler(study),
        Scope::Trial(other.trial_id()),
        crate::checkpoint::checkpoint_scope(study, other.trial_id()),
    ] {
        assert!(matches!(
            lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
                second,
                FencedMutation::PutState {
                    scope,
                    blob: StateBlob::new("bad", 1, serde_json::json!(0)),
                },
            )),
            Err(Error::Conflict(_))
        ));
    }
}

/// Checks that one exact constraint width is persisted and enforced across
/// every trial in a study, without a generic-state bypass.
pub fn check_constraint_arity(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "lifecycle-constraints", &[Direction::Minimize]);
    let first = make_reservation(&*storage, study, Some(2));
    let first_token = claim(&*storage, first, 1, 1);
    let first_scope = crate::pareto::constraint_scope(study, first.trial_id());
    let first_blob = StateBlob::encode(
        CONSTRAINT_BLOB_KIND,
        CONSTRAINT_BLOB_VERSION,
        &TrialConstraints::new(vec![0.0, 1.0]),
    )
    .expect("first constraint blob");
    lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(
            first_token,
            FencedMutation::PutConstraints {
                scope: first_scope.clone(),
                blob: first_blob.clone(),
                arity: 2,
            },
        ))
        .expect("first exact-arity constraint write");
    assert_eq!(
        storage.get_state(first_scope.clone()).expect("first state"),
        Some(first_blob)
    );
    assert!(matches!(
        lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
            first_token,
            FencedMutation::PutState {
                scope: first_scope,
                blob: StateBlob::new("bypass", 1, serde_json::json!([0.0])),
            },
        )),
        Err(Error::Conflict(_))
    ));

    let second = make_reservation(&*storage, study, Some(2));
    let second_token = claim(&*storage, second, 2, 1);
    let second_scope = crate::pareto::constraint_scope(study, second.trial_id());
    assert!(matches!(
        lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
            second_token,
            FencedMutation::PutConstraints {
                scope: second_scope.clone(),
                blob: StateBlob::encode(
                    CONSTRAINT_BLOB_KIND,
                    CONSTRAINT_BLOB_VERSION,
                    &TrialConstraints::new(vec![0.0]),
                )
                .expect("second constraint blob"),
                arity: 1,
            },
        )),
        Err(Error::Conflict(_))
    ));
    assert!(
        storage
            .get_state(second_scope)
            .expect("rejected state read")
            .is_none(),
        "arity rejection must not partially write trial state"
    );
}

/// Checks pause/reclaim epoch fencing and the new initial heartbeat.
pub fn check_pause_and_reclaim_epoch(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "lifecycle-reclaim", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(1));
    let first = claim(&*storage, reservation, 1, 10);
    lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(first, FencedMutation::Pause))
        .expect("pause");
    let paused = storage.get_trial(reservation.trial_id()).expect("paused");
    assert_eq!(paused.state, TrialState::Paused);
    let second = lifecycle(&*storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reservation.trial_id()),
            WorkerId::new(9),
            99,
        ))
        .expect("reclaim");
    assert_eq!(second.epoch(), first.epoch() + 1);
    let running = storage.get_trial(reservation.trial_id()).expect("running");
    assert_eq!(running.state, TrialState::Running);
    assert_eq!(running.worker, Some(WorkerId::new(9)));
    assert_eq!(running.heartbeat_millis, Some(99));
    assert!(matches!(
        lifecycle(&*storage).renew(RenewRequest::new(first, 100)),
        Err(Error::LeaseLost)
    ));
}

/// Checks that pausing and replacing both study seam states share one fence.
pub fn check_pause_with_state_atomicity(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "lifecycle-pause-state", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(2));
    let first = claim(&*storage, reservation, 1, 10);
    let sampler = StateBlob::new("sampler", 2, serde_json::json!({"generation": 8}));
    let scheduler = StateBlob::new("scheduler", 2, serde_json::json!({"rung": 5}));

    lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(
            first,
            FencedMutation::PauseWithState {
                sampler_state: Some(sampler.clone()),
                scheduler_state: Some(scheduler.clone()),
            },
        ))
        .expect("pause with seam state");
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("paused trial")
            .state,
        TrialState::Paused
    );
    assert_eq!(
        storage
            .get_state(Scope::Sampler(study))
            .expect("sampler state")
            .expect("sampler blob"),
        sampler
    );
    assert_eq!(
        storage
            .get_state(Scope::Scheduler(study))
            .expect("scheduler state")
            .expect("scheduler blob"),
        scheduler
    );

    let second = lifecycle(&*storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reservation.trial_id()),
            WorkerId::new(2),
            20,
        ))
        .expect("reclaim");
    let stale_sampler = StateBlob::new("sampler", 3, serde_json::json!({"generation": 9}));
    let stale_scheduler = StateBlob::new("scheduler", 3, serde_json::json!({"rung": 6}));
    assert!(matches!(
        lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
            first,
            FencedMutation::PauseWithState {
                sampler_state: Some(stale_sampler.clone()),
                scheduler_state: Some(stale_scheduler.clone()),
            },
        )),
        Err(Error::LeaseLost)
    ));
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("live trial")
            .state,
        TrialState::Running
    );
    assert_eq!(
        storage
            .get_state(Scope::Sampler(study))
            .expect("stale sampler read"),
        Some(sampler)
    );
    assert_eq!(
        storage
            .get_state(Scope::Scheduler(study))
            .expect("stale scheduler read"),
        Some(scheduler)
    );
    assert!(second.epoch() > first.epoch());
}

/// Checks terminal arity validation, atomicity, and all supported outcomes.
pub fn check_terminal_atomicity(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(
        &*storage,
        "lifecycle-terminal",
        &[Direction::Minimize, Direction::Maximize],
    );
    let reservation = make_reservation(&*storage, study, Some(3));
    let token = claim(&*storage, reservation, 1, 1);
    let before = storage
        .get_trial(reservation.trial_id())
        .expect("before bad terminal");
    assert!(matches!(
        lifecycle(&*storage).terminal(TerminalRequest::new(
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
    lifecycle(&*storage)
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
        TerminalOutcome::Pruned,
        TerminalOutcome::Failed("boom".into()),
    ]
    .into_iter()
    .enumerate()
    {
        let reservation = make_reservation(&*storage, study, Some(3));
        let token = claim(&*storage, reservation, u64::try_from(index + 2).unwrap(), 1);
        lifecycle(&*storage)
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
    let study = make_study(&*storage, "outbox-atomic", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(2));
    let token = claim(&*storage, reservation, 1, 1);
    let replacement = ReplacementSpec::new(
        crate::trial::TrialTemplate::default(),
        1,
        Some(reservation.trial_id()),
    );
    let effect = OutboxEffectIntent::replacement(7, replacement);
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
        .with_effect(effect.clone());

    let key = lifecycle(&*storage)
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![0.5])),
            intent.clone(),
        )
        .expect("terminal and initial outbox intent");
    assert_eq!(key.trial_id(), reservation.trial_id());
    assert_eq!(key.epoch(), token.epoch());
    let record = lifecycle(&*storage)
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
        lifecycle(&*storage).terminal(TerminalRequest::new(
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
/// including replacement of the terminal seam state by callback state, then
/// verifies idempotent replacement creation and fully-done no-op replay.
#[allow(
    clippy::too_many_lines,
    reason = "one conformance check walks every durable callback fault boundary"
)]
pub fn check_outbox_fault_order_and_replay(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "outbox-replay", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(2));
    let token = claim(&*storage, reservation, 1, 1);
    let baseline_sampler = StateBlob::new("sampler", 1, serde_json::json!({"generation": 5}));
    let baseline_scheduler = StateBlob::new("scheduler", 1, serde_json::json!({"rung": 3}));
    let key = lifecycle(&*storage)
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
    let effect = OutboxEffectIntent::replacement(11, replacement);
    let initial = OutboxAdvanceRequest::new(key, OutboxPhase::Initial).with_effect(effect.clone());
    assert_eq!(
        lifecycle(&*storage)
            .advance_outbox(initial.clone())
            .expect("initial phase"),
        OutboxPhase::Sampler
    );
    assert_eq!(
        lifecycle(&*storage)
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
                StateBlob::new("sampler", 2, serde_json::json!({"generation": 6})),
            ),
            OutboxPhase::Scheduler => OutboxAdvanceRequest::new(key, phase).with_scheduler_state(
                StateBlob::new("scheduler", 2, serde_json::json!({"rung": 4})),
            ),
            _ => OutboxAdvanceRequest::new(key, phase),
        };
        let next = lifecycle(&*storage)
            .advance_outbox(request.clone())
            .expect("callback phase");
        assert_eq!(next, phase.next().expect("nonterminal phase"));
        assert_eq!(
            lifecycle(&*storage)
                .advance_outbox(request)
                .expect("replay callback phase"),
            next
        );
    }
    assert_eq!(
        lifecycle(&*storage)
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
    let callback_record = lifecycle(&*storage)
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
        lifecycle(&*storage)
            .advance_outbox(effects.clone())
            .expect("effects before execution"),
        OutboxPhase::Effects,
        "pending effects keep the cursor recoverable"
    );
    let effect_key = effect.key(key);
    let created = match lifecycle(&*storage)
        .create_replacement(effect_key)
        .expect("replacement creation")
    {
        ReplacementOutcome::Created(reservation) => reservation,
        other => panic!("first replacement call returned {other:?}"),
    };
    let replayed = lifecycle(&*storage)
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
        lifecycle(&*storage)
            .advance_outbox(effects.clone())
            .expect("effects after execution"),
        OutboxPhase::Done
    );
    assert_eq!(
        lifecycle(&*storage)
            .advance_outbox(effects)
            .expect("replay effects after done"),
        OutboxPhase::Done
    );
    assert_eq!(
        lifecycle(&*storage)
            .advance_outbox(OutboxAdvanceRequest::new(key, OutboxPhase::Done))
            .expect("fully done no-op"),
        OutboxPhase::Done
    );
    let record = lifecycle(&*storage)
        .get_outbox(key)
        .expect("final outbox read")
        .expect("final outbox");
    assert_eq!(record.phase, OutboxPhase::Done);
    assert_eq!(record.completed_effects, vec![effect_key]);
    assert_eq!(
        lifecycle(&*storage)
            .list_outbox()
            .expect("outbox list")
            .len(),
        1
    );
}

/// Checks the post-terminal finalized-state operation and its raw-state fence.
pub fn check_finalized_state(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = make_study(&*storage, "finalized-state", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    let blob = StateBlob::new("fan", 1, serde_json::json!({"held_out": [0.25]}));

    assert!(matches!(
        lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
            trial,
            Scope::Trial(trial),
            blob.clone(),
        )),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
            crate::id::TrialId::new(u64::MAX),
            Scope::Trial(trial),
            blob.clone(),
        )),
        Err(Error::NotFound(_))
    ));

    let token = claim(&*storage, reservation, 1, 1);
    lifecycle(&*storage)
        .terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Complete(vec![0.25]),
        ))
        .expect("terminal");
    let finalized = FinalizedStateRequest::new(trial, Scope::Trial(trial), blob.clone());
    lifecycle(&*storage)
        .put_finalized_state(finalized.clone())
        .expect("finalized state");
    lifecycle(&*storage)
        .put_finalized_state(finalized)
        .expect("idempotent finalized state");
    let replacement = StateBlob::new("fan", 1, serde_json::json!({"held_out": [0.5]}));
    lifecycle(&*storage)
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
        (TerminalOutcome::Pruned, "pruned"),
        (TerminalOutcome::Failed("failed".into()), "failed"),
    ] {
        let terminal_reservation = make_reservation(&*storage, study, Some(3));
        let terminal_trial = terminal_reservation.trial_id();
        let terminal_token = claim(&*storage, terminal_reservation, 2, 1);
        lifecycle(&*storage)
            .terminal(TerminalRequest::new(terminal_token, outcome))
            .expect("other terminal state");
        lifecycle(&*storage)
            .put_finalized_state(FinalizedStateRequest::new(
                terminal_trial,
                Scope::Trial(terminal_trial),
                StateBlob::new("fan", 1, serde_json::json!({"state": marker})),
            ))
            .expect("finalized state on every terminal variant");
    }

    assert!(matches!(
        lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
            trial,
            crate::pareto::constraint_scope(study, trial),
            StateBlob::new("constraints", 1, serde_json::json!([0.0])),
        )),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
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

    let other = make_study(&*storage, "finalized-state-other", &[Direction::Minimize]);
    let other_reservation = make_reservation(&*storage, other, Some(1));
    assert!(matches!(
        lifecycle(&*storage).put_finalized_state(FinalizedStateRequest::new(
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
    let study = make_study(&*storage, "fail-stale-outbox", &[Direction::Minimize]);
    let reservation = make_reservation(&*storage, study, Some(3));
    let trial = reservation.trial_id();
    let token = claim(&*storage, reservation, 1, 10);
    let observation = lifecycle(&*storage)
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
        .with_effect(OutboxEffectIntent::replacement(
            4,
            ReplacementSpec::new(crate::trial::TrialTemplate::default(), 1, Some(trial))
                .with_max_trials(Some(3)),
        ));
    assert!(
        lifecycle(&*storage)
            .fail_stale(
                FailStaleRequest::new(observation, 100, 1, "stale owner")
                    .with_intent(intent.clone()),
            )
            .expect("stale winner")
    );
    let key = OutboxKey::new(trial, token.worker(), token.epoch());
    let record = lifecycle(&*storage)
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
        lifecycle(&*storage).fail_stale(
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
        lifecycle(&*storage)
            .get_outbox(key)
            .expect("replayed stale outbox read")
            .expect("replayed stale outbox"),
        record
    );

    let losing_reservation = make_reservation(&*storage, study, Some(3));
    let losing_trial = losing_reservation.trial_id();
    let losing_token = claim(&*storage, losing_reservation, 2, 10);
    let losing_observation = lifecycle(&*storage)
        .observe(losing_trial)
        .expect("losing observation");
    lifecycle(&*storage)
        .renew(RenewRequest::new(losing_token, 20))
        .expect("renew before stale loss");
    assert!(matches!(
        lifecycle(&*storage).fail_stale(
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
        lifecycle(&*storage)
            .get_outbox(OutboxKey::new(
                losing_trial,
                losing_observation.owner().expect("losing owner"),
                losing_observation.epoch(),
            ))
            .expect("losing outbox read")
            .is_none()
    );
}

/// Runs the -OUTBOX and finalized-state checks against a fresh backend.
pub fn run_outbox_all(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    check_outbox_atomic_intent(new_storage);
    check_outbox_fault_order_and_replay(new_storage);
    check_finalized_state(new_storage);
    check_fail_stale_outbox_atomicity(new_storage);
}

/// Runs every lifecycle invariant against a fresh backend for each check.
pub fn run_all(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    check_budget_concurrency(new_storage);
    check_claim_and_heartbeat(new_storage);
    check_abandon(new_storage);
    check_raw_mutators_reject_lifecycle_records(new_storage);
    check_renew_vs_stale_fail_race(new_storage);
    check_stale_token_rejection(new_storage);
    check_constraint_arity(new_storage);
    check_pause_and_reclaim_epoch(new_storage);
    check_pause_with_state_atomicity(new_storage);
    check_terminal_atomicity(new_storage);
    run_outbox_all(new_storage);
}

/// Generates one test per lifecycle invariant for a backend factory.
#[macro_export]
macro_rules! lifecycle_conformance_tests {
    ($factory:expr $(,)?) => {
        $crate::lifecycle_conformance_tests!(
            @emit $factory,
            check_budget_concurrency,
            check_claim_and_heartbeat,
            check_abandon,
            check_raw_mutators_reject_lifecycle_records,
            check_renew_vs_stale_fail_race,
            check_stale_token_rejection,
            check_constraint_arity,
            check_pause_and_reclaim_epoch,
            check_terminal_atomicity,
        );
    };
    (@emit $factory:expr, $($check:ident),+ $(,)?) => {
        $(
            #[test]
            fn $check() {
                let factory = $factory;
                $crate::storage::lifecycle_conformance::$check(&factory);
            }
        )+
    };
}

/// Generates the -OUTBOX checks for an adapter that implements the outbox
/// extension of the lifecycle capability.
///
/// The extension is separate from the older lifecycle macro so an adapter can
/// land ownership first and opt into terminal finalization only once its
/// durable outbox is implemented.
#[macro_export]
macro_rules! outbox_conformance_tests {
    ($factory:expr $(,)?) => {
        $crate::outbox_conformance_tests!(
            @emit $factory,
            check_outbox_atomic_intent,
            check_outbox_fault_order_and_replay,
            check_finalized_state,
            check_fail_stale_outbox_atomicity,
        );
    };
    (@emit $factory:expr, $($check:ident),+ $(,)?) => {
        $(
            #[test]
            fn $check() {
                let factory = $factory;
                $crate::storage::lifecycle_conformance::$check(&factory);
            }
        )+
    };
}

/// Generates the additive pause-with-state checks for an adapter that supports
/// atomic seam-state persistence on the fenced pause operation.
#[macro_export]
macro_rules! lifecycle_state_conformance_tests {
    ($factory:expr $(,)?) => {
        #[test]
        fn check_pause_with_state_atomicity() {
            let factory = $factory;
            $crate::storage::lifecycle_conformance::check_pause_with_state_atomicity(&factory);
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Result;
    use crate::id::TrialId;
    use crate::storage::{MemStorage, ParamWrite};

    #[test]
    fn the_memory_oracle_passes_the_lifecycle_suite() {
        run_all(&(|| Box::new(MemStorage::new()) as Box<dyn Storage>));
    }

    #[derive(Debug, Default)]
    struct DefaultOnlyStorage;

    impl Storage for DefaultOnlyStorage {
        fn create_study(&self, _cfg: StudyConfig) -> Result<StudyId> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn study_config(&self, _study: StudyId) -> Result<StudyConfig> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn create_trial(
            &self,
            _study: StudyId,
            _template: Option<crate::trial::TrialTemplate>,
        ) -> Result<crate::trial::TrialRecord> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn try_transition(
            &self,
            _trial: TrialId,
            _from: TrialState,
            _to: TrialState,
        ) -> Result<bool> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn write_params(&self, _trial: TrialId, _batch: &[ParamWrite]) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn report(&self, _trial: TrialId, _step: u64, _values: &[f64]) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn set_values(&self, _trial: TrialId, _values: &[f64]) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn set_error(&self, _trial: TrialId, _message: &str) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn heartbeat(&self, _trial: TrialId, _now_millis: u64) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn put_state(&self, _scope: Scope, _blob: StateBlob) -> Result<()> {
            Err(Error::Unsupported("test storage".into()))
        }

        fn get_state(&self, _scope: Scope) -> Result<Option<StateBlob>> {
            Ok(None)
        }

        fn sync(
            &self,
            _study: StudyId,
            _cursor: Cursor,
        ) -> Result<(Vec<crate::trial::TrialDelta>, Cursor)> {
            Ok((Vec::new(), Cursor::BEGIN))
        }

        fn get_trial(&self, _trial: TrialId) -> Result<crate::trial::FrozenTrial> {
            Err(Error::Unsupported("test storage".into()))
        }
    }

    #[test]
    fn an_adapter_without_the_capability_is_explicitly_unsupported() {
        let storage = DefaultOnlyStorage;
        let object: &dyn Storage = &storage;
        assert!(object.trial_lifecycle().is_none());
    }
}
