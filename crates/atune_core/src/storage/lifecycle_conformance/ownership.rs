//! Ownership conformance checks: budgeted reservation, claim and heartbeat,
//! abandon, stale-owner fencing, constraint arity, and pause and reclaim.

use super::support;
use crate::direction::Direction;
use crate::error::Error;
use crate::id::WorkerId;
use crate::pareto::constraint;
use crate::pareto::constraint::{CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints};
use crate::space::{Distribution, ParamValue};
use crate::storage::lifecycle::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, ParamWrite, RenewRequest, ReservationOutcome, ReserveAndCreateRequest,
    TerminalOutcome, TerminalRequest,
};
use crate::storage::{Cursor, Scope, StateBlob, Storage};
use crate::trial::{TrialDelta, TrialState};
use crate::{checkpoint, seed_protocol, storage};
use std::sync::Arc;

/// Checks global budget accounting and contiguous numbers under reservation
/// contention.
pub fn check_budget_concurrency(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study = support::make_study(&*storage, "lifecycle-budget", &[Direction::Minimize]);

    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    let outcomes = {
        use std::sync::{Arc, Barrier};
        use std::thread;

        const WORKERS: usize = 16;
        const MAX_TRIALS: u64 = 7;
        let barrier = Arc::new(Barrier::new(WORKERS));
        #[expect(
            clippy::needless_collect,
            reason = "the collect starts every worker thread before the first join; iterating lazily would run them one at a time"
        )]
        let handles: Vec<_> = (0..WORKERS)
            .map(|_| {
                let storage = Arc::clone(&storage);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    support::lifecycle(&*storage)
                        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(
                            study,
                            Some(MAX_TRIALS),
                        ))
                        .expect("contended reservation")
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("reservation worker"))
            .collect::<Vec<_>>()
    };

    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    let outcomes: Vec<_> = (0..7)
        .map(|_| {
            support::lifecycle(&*storage)
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(7)))
                .expect("reservation")
        })
        .collect();

    let mut numbers: Vec<_> = outcomes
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
        .collect();
    numbers.sort_unstable();
    assert_eq!(
        numbers,
        (0..u64::try_from(numbers.len()).unwrap()).collect::<Vec<_>>(),
        "reservation numbers are contiguous from zero"
    );
    assert_eq!(numbers.len(), 7, "exactly the budget may be created");
    assert!(
        matches!(
            support::lifecycle(&*storage)
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(7)))
                .expect("exhausted reservation"),
            ReservationOutcome::Exhausted
        ),
        "the global reservation budget is exhausted"
    );

    // A raw record is also durable budget consumption. It remains a valid raw
    // CRUD operation, but future lifecycle reservations see it globally.
    let other = support::make_study(&*storage, "lifecycle-budget-raw", &[Direction::Minimize]);
    storage.create_trial(other, None).expect("raw trial");
    assert!(
        matches!(
            support::lifecycle(&*storage)
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(other, Some(1)))
                .expect("raw budget reservation"),
            ReservationOutcome::Exhausted
        ),
        "raw trials consume the global budget"
    );
}

/// Checks that claim atomically writes initial parameters/state and the first
/// owner heartbeat.
pub fn check_claim_and_heartbeat(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "lifecycle-claim", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let before = storage
        .sync(study, Cursor::BEGIN)
        .expect("sync before claim")
        .cursor;
    let scope = checkpoint::checkpoint_scope(study, reservation.trial_id());
    let params = vec![ParamWrite {
        name: "lr".into(),
        distribution: Distribution::try_new_with_float(0.0, 1.0).expect("distribution"),
        value: ParamValue::F64(0.25),
    }];
    let token = support::lifecycle(&*storage)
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
    assert_eq!(
        frozen.state,
        TrialState::Running,
        "a claim starts the trial running"
    );
    assert_eq!(
        frozen.worker,
        Some(WorkerId::new(3)),
        "the claimant becomes the lease owner"
    );
    assert_eq!(
        frozen.heartbeat_millis,
        Some(41),
        "claim records its initial heartbeat"
    );
    assert_eq!(
        frozen.params.get("lr"),
        Some(&ParamValue::F64(0.25)),
        "claim persists the supplied parameters"
    );
    assert_eq!(
        storage.get_state(&scope).expect("state read").unwrap().data,
        serde_json::json!("p"),
        "claim persists the supplied checkpoint state"
    );
    let observation = support::lifecycle(&*storage)
        .observe(reservation.trial_id())
        .expect("observe claim");
    assert_eq!(
        observation.owner(),
        Some(WorkerId::new(3)),
        "observation reports the lease owner"
    );
    assert_eq!(
        observation.epoch(),
        token.epoch(),
        "observation reports the claim epoch"
    );
    assert_eq!(
        observation.heartbeat_millis(),
        Some(41),
        "observation reports the initial heartbeat"
    );
    assert_eq!(
        observation.heartbeat_seq(),
        1,
        "claim starts the heartbeat sequence at one"
    );
    let after = storage
        .sync(study, before)
        .expect("sync after claim")
        .cursor;
    assert_eq!(after.get(), before.get() + 1, "claim emits one delta");
}

/// Checks that a batched renewal answers each request as a lone
/// [`renew`](crate::storage::TrialLifecycleStorage::renew) would: live
/// owners renew, a stale or paused owner is refused for its own request only,
/// and a repeated trial renews once per request, in order.
pub fn check_batched_renewal(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let lifecycle = support::lifecycle(&*storage);
    let study = support::make_study(&*storage, "lifecycle-batch", &[Direction::Minimize]);
    let [live, other, reclaimed, paused] = [1, 2, 3, 4].map(|worker| {
        let reservation = support::make_reservation(&*storage, study, Some(4));
        support::claim(&*storage, reservation, worker, 10)
    });
    for token in [reclaimed, paused] {
        lifecycle
            .fenced_mutate(FencedMutationRequest::new(token, FencedMutation::Pause))
            .expect("pause");
    }
    let successor = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reclaimed.trial_id()),
            WorkerId::new(5),
            20,
        ))
        .expect("reclaim");
    let untouched = [reclaimed, paused].map(|token| {
        lifecycle
            .observe(token.trial_id())
            .expect("observe a refused owner")
    });
    assert!(
        lifecycle.renew_batch(&[]).expect("empty batch").is_empty(),
        "an empty batch answers nothing"
    );

    let results = lifecycle
        .renew_batch(&[
            RenewRequest::new(live, 30),
            RenewRequest::new(reclaimed, 30),
            RenewRequest::new(other, 31),
            RenewRequest::new(live, 32),
            RenewRequest::new(paused, 33),
        ])
        .expect("the batch as a whole succeeds");

    let [_, stale, _, _, paused_result] = results.as_slice() else {
        panic!(
            "one answer per request (expected length 5, got {})",
            results.len()
        );
    };
    let renewed = |index: usize| {
        results[index]
            .as_ref()
            .unwrap_or_else(|error| panic!("request {index} was refused: {error}"))
    };
    assert_eq!(
        (renewed(0).heartbeat_millis(), renewed(0).heartbeat_seq()),
        (Some(30), 2),
        "a live renewal advances its heartbeat"
    );
    assert_eq!(
        (renewed(2).heartbeat_millis(), renewed(2).heartbeat_seq()),
        (Some(31), 2),
        "each batch request renews its own trial"
    );
    assert_eq!(
        [renewed(0).owner(), renewed(2).owner()],
        [Some(WorkerId::new(1)), Some(WorkerId::new(2))],
        "each answer names the owner that claimed its trial"
    );
    assert_eq!(
        (renewed(3).heartbeat_millis(), renewed(3).heartbeat_seq()),
        (Some(32), 3),
        "a repeated trial renews again after its first request"
    );
    assert!(matches!(stale, Err(Error::LeaseLost)), "a stale epoch");
    assert!(
        matches!(paused_result, Err(Error::LeaseLost)),
        "a paused owner"
    );
    for (index, token) in [(3, live), (2, other)] {
        assert_eq!(
            lifecycle.observe(token.trial_id()).expect("observe"),
            *renewed(index),
            "each answer is the durable observation"
        );
    }
    for (before, token) in untouched.iter().zip([reclaimed, paused]) {
        assert_eq!(
            lifecycle.observe(token.trial_id()).expect("observe"),
            *before,
            "a refused request leaves its trial untouched"
        );
    }
    assert_eq!(
        lifecycle
            .observe(reclaimed.trial_id())
            .expect("observe the successor")
            .epoch(),
        successor.epoch(),
        "reclaim transfers the trial to a newer epoch"
    );
}

/// Checks conditional reservation abandonment and durable failure reason.
pub fn check_abandon(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "lifecycle-abandon", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(2));
    assert!(
        support::lifecycle(&*storage)
            .abandon(AbandonRequest::new(
                reservation,
                "context construction failed"
            ))
            .expect("abandon"),
        "the reservation can be abandoned once"
    );
    let failed = storage
        .get_trial(reservation.trial_id())
        .expect("failed trial");
    assert_eq!(
        failed.state,
        TrialState::Failed,
        "abandonment fails the unclaimed trial"
    );
    assert_eq!(
        failed.error.as_deref(),
        Some("context construction failed"),
        "abandonment preserves its failure reason"
    );
    assert!(
        !support::lifecycle(&*storage)
            .abandon(AbandonRequest::new(reservation, "second attempt"))
            .expect("conditional second abandon"),
        "a reservation cannot be abandoned twice"
    );
}

/// Checks that raw ownership-scoped mutators cannot bypass a lifecycle lease.
pub fn check_raw_mutators_reject_lifecycle_records(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "lifecycle-raw", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let trial = reservation.trial_id();
    let param = ParamWrite {
        name: "x".into(),
        distribution: Distribution::try_new_with_float(0.0, 1.0).expect("distribution"),
        value: ParamValue::F64(0.5),
    };
    let cursor = storage
        .sync(study, Cursor::BEGIN)
        .expect("raw bypass cursor")
        .cursor;
    let before = storage.get_trial(trial).expect("raw bypass baseline");

    assert!(
        matches!(
            storage.try_transition(trial, TrialState::Waiting, TrialState::Running),
            Err(Error::Unsupported(_))
        ),
        "raw transitions cannot start a reserved trial"
    );
    assert!(
        matches!(
            storage.write_params(trial, &[param]),
            Err(Error::Unsupported(_))
        ),
        "raw parameter writes cannot bypass lease ownership"
    );
    assert!(
        matches!(storage.report(trial, 1, &[0.5]), Err(Error::Unsupported(_))),
        "raw reports cannot bypass lease ownership"
    );
    assert!(
        matches!(
            storage.set_values(trial, &[0.5]),
            Err(Error::Unsupported(_))
        ),
        "raw values cannot bypass lease ownership"
    );
    assert!(
        matches!(
            storage.set_error(trial, "bypass"),
            Err(Error::Unsupported(_))
        ),
        "raw errors cannot bypass lease ownership"
    );
    assert!(
        matches!(storage.heartbeat(trial, 5), Err(Error::Unsupported(_))),
        "raw heartbeats cannot bypass lease ownership"
    );
    assert!(
        matches!(
            storage.set_trial_user_attr(trial, "bypass", serde_json::json!(true)),
            Err(Error::Unsupported(_))
        ),
        "raw attributes cannot bypass lease ownership"
    );
    assert!(
        matches!(
            storage.put_state(
                Scope::Trial(trial),
                StateBlob::new("bypass", 1, serde_json::json!(true)),
            ),
            Err(Error::Unsupported(_))
        ),
        "trial state requires the lifecycle fence"
    );
    assert!(
        matches!(
            storage.put_state(
                checkpoint::checkpoint_scope(study, trial),
                StateBlob::new("bypass", 1, serde_json::json!(true)),
            ),
            Err(Error::Unsupported(_))
        ),
        "checkpoint state requires the lifecycle fence"
    );
    assert_eq!(
        storage.get_trial(trial).expect("raw bypass read"),
        before,
        "rejected raw writes leave trial data unchanged"
    );
    assert!(
        storage
            .get_state(&Scope::Trial(trial))
            .expect("raw state read")
            .is_none(),
        "raw mutation cannot create trial state"
    );
    let page = storage.sync(study, cursor).expect("raw sync");
    assert_eq!(
        page.deltas,
        [] as [TrialDelta; 0],
        "rejected raw mutations emit no deltas"
    );
    assert_eq!(
        page.cursor, cursor,
        "rejected raw mutations do not advance the cursor"
    );
}

/// Checks that a renewal and stale failover race has exactly one committed
/// winner.
pub fn check_renew_vs_stale_fail_race(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::from(new_storage());
    let study = support::make_study(&*storage, "lifecycle-race", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let token = support::claim(&*storage, reservation, 1, 10);
    let observation = support::lifecycle(&*storage)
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
            support::lifecycle(&*renew_storage).renew(RenewRequest::new(token, 11))
        });
        let fail = thread::spawn(move || {
            fail_barrier.wait();
            support::lifecycle(&*fail_storage).fail_stale(FailStaleRequest::new(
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
        support::lifecycle(&*storage).renew(RenewRequest::new(token, 11)),
        support::lifecycle(&*storage).fail_stale(FailStaleRequest::new(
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
        assert_eq!(
            frozen.state,
            TrialState::Running,
            "a winning renewal keeps the trial running"
        );
        assert_eq!(
            frozen.heartbeat_millis,
            Some(11),
            "the winning renewal records its heartbeat"
        );
    } else {
        assert_eq!(
            frozen.state,
            TrialState::Failed,
            "a winning stale failover fails the trial"
        );
        assert_eq!(
            frozen.error.as_deref(),
            Some("heartbeat expired"),
            "stale failover preserves its failure reason"
        );
    }
}

/// Checks that stale owner tokens cannot mutate any fenced operation, and
/// that state scopes are restricted to the token's trial.
#[expect(
    clippy::too_many_lines,
    reason = "one conformance check enumerates every stale-token mutation surface"
)]
pub fn check_stale_token_rejection(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "lifecycle-fence", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(2));
    let first = support::claim(&*storage, reservation, 1, 10);
    let old_observation = support::lifecycle(&*storage)
        .observe(reservation.trial_id())
        .expect("old observation");
    support::lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(first, FencedMutation::Pause))
        .expect("pause");
    let second = support::lifecycle(&*storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reservation.trial_id()),
            WorkerId::new(2),
            20,
        ))
        .expect("reclaim");
    assert!(
        second.epoch() > first.epoch(),
        "reclaim fences the previous ownership epoch"
    );
    let before_state_cursor = storage
        .sync(study, Cursor::BEGIN)
        .expect("before state cursor")
        .cursor;
    let trial_scope = Scope::Trial(reservation.trial_id());
    let live_fan = StateBlob::new(
        seed_protocol::FAN_BLOB_KIND,
        seed_protocol::FAN_BLOB_VERSION,
        serde_json::json!({"owner": "current"}),
    );
    support::lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(
            second,
            FencedMutation::PutState {
                scope: trial_scope.clone(),
                blob: live_fan.clone(),
            },
        ))
        .expect("current scoped state");
    support::lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(
            second,
            FencedMutation::SetUserAttr {
                key: "fold".into(),
                value: serde_json::json!({"index": 2}),
            },
        ))
        .expect("current user attr");
    assert!(
        matches!(
            support::lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
                second,
                FencedMutation::SetUserAttr {
                    key: "atune:trial_id".into(),
                    value: serde_json::json!(99),
                },
            )),
            Err(Error::Conflict(_))
        ),
        "lifecycle identity attributes are immutable"
    );
    let state_deltas = storage
        .sync(study, before_state_cursor)
        .expect("state mutation delta")
        .deltas;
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
        Some(&serde_json::json!({"index": 2})),
        "current owner mutations persist user attributes"
    );

    let valid_params = vec![ParamWrite {
        name: "x".into(),
        distribution: Distribution::try_new_with_float(0.0, 1.0).expect("distribution"),
        value: ParamValue::F64(0.5),
    }];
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
                seed_protocol::FAN_BLOB_KIND,
                seed_protocol::FAN_BLOB_VERSION,
                serde_json::json!({"owner": "stale"}),
            ),
        },
        FencedMutation::PutState {
            scope: checkpoint::checkpoint_scope(study, reservation.trial_id()),
            blob: StateBlob::new("checkpoint", 1, serde_json::json!("stale")),
        },
        FencedMutation::PutState {
            scope: storage::replacement_scope(study, reservation.trial_id()),
            blob: StateBlob::new("replacement", 1, serde_json::json!("stale")),
        },
        FencedMutation::PutConstraints {
            scope: constraint::constraint_scope(study, reservation.trial_id()),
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
        assert!(
            matches!(
                support::lifecycle(&*storage)
                    .fenced_mutate(FencedMutationRequest::new(first, mutation)),
                Err(Error::LeaseLost)
            ),
            "stale mutations lose the ownership fence"
        );
        assert_eq!(
            storage
                .get_trial(reservation.trial_id())
                .expect("stale read"),
            before,
            "rejected stale writes leave the trial unchanged"
        );
    }
    assert_eq!(
        storage
            .get_state(&trial_scope)
            .expect("fan state after stale writes"),
        Some(live_fan),
        "a stale epoch cannot replace the durable fan"
    );
    assert!(
        storage
            .get_state(&checkpoint::checkpoint_scope(study, reservation.trial_id()))
            .expect("checkpoint after stale write")
            .is_none(),
        "stale writes cannot create checkpoint state"
    );
    assert!(
        storage
            .get_state(&storage::replacement_scope(study, reservation.trial_id()))
            .expect("replacement after stale write")
            .is_none(),
        "stale writes cannot create replacement state"
    );
    assert!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("sampler state")
            .is_none(),
        "stale writes cannot create sampler state"
    );
    assert!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("scheduler state")
            .is_none(),
        "stale writes cannot create scheduler state"
    );
    assert!(
        matches!(
            support::lifecycle(&*storage).renew(RenewRequest::new(first, 30)),
            Err(Error::LeaseLost)
        ),
        "a stale owner cannot renew its lease"
    );
    assert!(
        matches!(
            support::lifecycle(&*storage).terminal(TerminalRequest::new(
                first,
                TerminalOutcome::Complete(vec![1.0]),
            )),
            Err(Error::LeaseLost)
        ),
        "a stale owner cannot complete its trial"
    );
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("stale terminal read"),
        before,
        "a rejected stale terminal leaves the trial unchanged"
    );
    assert!(
        matches!(
            support::lifecycle(&*storage).fail_stale(FailStaleRequest::new(
                old_observation,
                100,
                1,
                "old observation",
            )),
            Ok(false)
        ),
        "an old observation cannot fail the reclaimed trial"
    );

    let other = support::make_reservation(&*storage, study, Some(2));
    // A current token still cannot write a study or another trial's scope.
    for scope in [
        Scope::Study(study),
        Scope::Sampler(study),
        Scope::Scheduler(study),
        Scope::Trial(other.trial_id()),
        checkpoint::checkpoint_scope(study, other.trial_id()),
    ] {
        assert!(
            matches!(
                support::lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
                    second,
                    FencedMutation::PutState {
                        scope,
                        blob: StateBlob::new("bad", 1, serde_json::json!(0)),
                    },
                )),
                Err(Error::Conflict(_))
            ),
            "a lease cannot write state outside its trial"
        );
    }
}

/// Checks that one exact constraint width is persisted and enforced across
/// every trial in a study, without a generic-state bypass.
pub fn check_constraint_arity(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "lifecycle-constraints", &[Direction::Minimize]);
    let first = support::make_reservation(&*storage, study, Some(2));
    let first_token = support::claim(&*storage, first, 1, 1);
    let first_scope = constraint::constraint_scope(study, first.trial_id());
    let first_blob = StateBlob::encode(
        CONSTRAINT_BLOB_KIND,
        CONSTRAINT_BLOB_VERSION,
        &TrialConstraints::new(vec![0.0, 1.0]),
    )
    .expect("first constraint blob");
    support::lifecycle(&*storage)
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
        storage.get_state(&first_scope).expect("first state"),
        Some(first_blob),
        "constraint writes persist their canonical blob"
    );
    assert!(
        matches!(
            support::lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
                first_token,
                FencedMutation::PutState {
                    scope: first_scope,
                    blob: StateBlob::new("bypass", 1, serde_json::json!([0.0])),
                },
            )),
            Err(Error::Conflict(_))
        ),
        "generic state cannot bypass constraint arity enforcement"
    );

    let second = support::make_reservation(&*storage, study, Some(2));
    let second_token = support::claim(&*storage, second, 2, 1);
    let second_scope = constraint::constraint_scope(study, second.trial_id());
    assert!(
        matches!(
            support::lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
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
        ),
        "constraint arity is consistent across the study"
    );
    assert!(
        storage
            .get_state(&second_scope)
            .expect("rejected state read")
            .is_none(),
        "arity rejection must not partially write trial state"
    );
}

/// Checks pause/reclaim epoch fencing and the new initial heartbeat.
pub fn check_pause_and_reclaim_epoch(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "lifecycle-reclaim", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(1));
    let first = support::claim(&*storage, reservation, 1, 10);
    support::lifecycle(&*storage)
        .fenced_mutate(FencedMutationRequest::new(first, FencedMutation::Pause))
        .expect("pause");
    let paused = storage.get_trial(reservation.trial_id()).expect("paused");
    assert_eq!(
        paused.state,
        TrialState::Paused,
        "pause leaves the trial reclaimable"
    );
    let second = support::lifecycle(&*storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reservation.trial_id()),
            WorkerId::new(9),
            99,
        ))
        .expect("reclaim");
    assert_eq!(
        second.epoch(),
        first.epoch() + 1,
        "reclaim increments the ownership epoch"
    );
    let running = storage.get_trial(reservation.trial_id()).expect("running");
    assert_eq!(
        running.state,
        TrialState::Running,
        "reclaim resumes the trial"
    );
    assert_eq!(
        running.worker,
        Some(WorkerId::new(9)),
        "the reclaimer becomes the lease owner"
    );
    assert_eq!(
        running.heartbeat_millis,
        Some(99),
        "reclaim records its initial heartbeat"
    );
    assert!(
        matches!(
            support::lifecycle(&*storage).renew(RenewRequest::new(first, 100)),
            Err(Error::LeaseLost)
        ),
        "the previous owner loses its lease after reclaim"
    );
}

/// Checks that pausing and replacing both study seam states share one fence.
pub fn check_pause_with_state_atomicity(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    let storage = new_storage();
    let study = support::make_study(&*storage, "lifecycle-pause-state", &[Direction::Minimize]);
    let reservation = support::make_reservation(&*storage, study, Some(2));
    let first = support::claim(&*storage, reservation, 1, 10);
    let sampler = StateBlob::new("sampler", 2, serde_json::json!({"generation": 8}));
    let scheduler = StateBlob::new("scheduler", 2, serde_json::json!({"rung": 5}));

    support::lifecycle(&*storage)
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
        TrialState::Paused,
        "pause commits the trial state"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("sampler state")
            .expect("sampler blob"),
        sampler,
        "pause atomically persists sampler state"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("scheduler state")
            .expect("scheduler blob"),
        scheduler,
        "pause atomically persists scheduler state"
    );

    let second = support::lifecycle(&*storage)
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reservation.trial_id()),
            WorkerId::new(2),
            20,
        ))
        .expect("reclaim");
    let stale_sampler = StateBlob::new("sampler", 3, serde_json::json!({"generation": 9}));
    let stale_scheduler = StateBlob::new("scheduler", 3, serde_json::json!({"rung": 6}));
    assert!(
        matches!(
            support::lifecycle(&*storage).fenced_mutate(FencedMutationRequest::new(
                first,
                FencedMutation::PauseWithState {
                    sampler_state: Some(stale_sampler),
                    scheduler_state: Some(stale_scheduler),
                },
            )),
            Err(Error::LeaseLost)
        ),
        "stale pause state cannot overwrite the reclaimed lease"
    );
    assert_eq!(
        storage
            .get_trial(reservation.trial_id())
            .expect("live trial")
            .state,
        TrialState::Running,
        "rejected stale pause leaves the reclaimed trial running"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Sampler(study))
            .expect("stale sampler read"),
        Some(sampler),
        "rejected stale pause preserves sampler state"
    );
    assert_eq!(
        storage
            .get_state(&Scope::Scheduler(study))
            .expect("stale scheduler read"),
        Some(scheduler),
        "rejected stale pause preserves scheduler state"
    );
    assert!(
        second.epoch() > first.epoch(),
        "the reclaimed lease has a newer epoch"
    );
}
