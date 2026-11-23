//! `RemoteStorage` against the shared [`Storage`] conformance suite, over a real
//! loopback TCP connection — the backend's acceptance criterion.
//!
//! This is the same battery `MemStorage` (the oracle), `JournalStorage` and
//! `SqliteStorage` pass, run **unchanged** through the exported
//! `storage_conformance_tests!` macro, over the wire. Passing it proves the
//! protocol preserves every invariant — including the typed-error cases
//! (`Incompatible { param }`, lost-race `Ok(false)`) and the non-finite float
//! round-trips (checks 26 and 19), which are exactly what a "subtly lossy
//! translation" would break.
//!
//! The conformance factory returns a `Box<dyn Storage>` with nowhere to park a
//! guard, so each `fresh()` is a [`RemoteStorage::try_new_embedded`] that owns its
//! server and shuts it down on drop — the suite file stays untouched.

#![cfg(feature = "remote")]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "integration test helpers may unwrap and panic"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact values"
)]

use atune::remote;
use atune::storage::RemoteStorage;
use atune_core::id::StudyId;
use atune_core::pareto::constraint;
use atune_core::storage::{
    Cursor, FinalizationIntent, MemStorage, OutboxKey, ReplacementOutcome, ReplacementSpec,
    Storage, TerminalOutcome, TerminalRequest, TrialLifecycleStorage,
};
use atune_core::{error, storage};
use std::io;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

mod conformance {
    //! The storage conformance suite, unchanged, against a fresh embedded
    //! server per check — each wrapping its own `MemStorage`, reached over a
    //! loopback socket, so the wire path is exercised end to end.

    use super::{Arc, MemStorage, RemoteStorage};
    use atune_core::storage::Storage;

    fn fresh() -> Box<dyn Storage> {
        Box::new(
            RemoteStorage::try_new_embedded(Arc::new(MemStorage::new()))
                .expect("bind an embedded loopback server"),
        ) as Box<dyn Storage>
    }

    atune_core::storage_conformance_tests!(fresh);
}

mod lifecycle_conformance {
    //! The ownership capability suite over the same fresh remote/Mem pair.

    use super::{Arc, MemStorage, RemoteStorage};
    use atune_core::storage::Storage;

    fn fresh() -> Box<dyn Storage> {
        Box::new(
            RemoteStorage::try_new_embedded(Arc::new(MemStorage::new()))
                .expect("bind an embedded lifecycle server"),
        ) as Box<dyn Storage>
    }

    atune_core::lifecycle_conformance_tests!(fresh);
    atune_core::lifecycle_state_conformance_tests!(fresh);
}

mod outbox_conformance {
    //! The terminal-finalization and finalized-state suite over the wire.

    use super::{Arc, MemStorage, RemoteStorage};
    use atune_core::storage::Storage;

    fn fresh() -> Box<dyn Storage> {
        Box::new(
            RemoteStorage::try_new_embedded(Arc::new(MemStorage::new()))
                .expect("bind an embedded outbox server"),
        ) as Box<dyn Storage>
    }

    atune_core::outbox_conformance_tests!(fresh);
}

mod location_conformance {
    //! The opt-in location suite over the wire: each check gets one `serve`
    //! loop over its own `MemStorage`, and every call of its opener dials one
    //! more client connection to that server — the server is the location.
    //!
    //! The accept loop has no shutdown hook, so each location's server thread
    //! outlives its check, as the other `serve` tests in this file do.

    use super::{Arc, MemStorage, RemoteStorage, TcpListener, thread};
    use atune::remote;
    use atune_core::storage::Storage;

    fn fresh_location() -> Box<dyn Fn() -> Box<dyn Storage>> {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind a loopback listener");
        let addr = listener.local_addr().expect("listener address");
        thread::spawn(move || remote::serve(Arc::new(MemStorage::new()), listener));
        Box::new(move || {
            Box::new(RemoteStorage::try_new(addr).expect("connect to the location's server"))
                as Box<dyn Storage>
        })
    }

    atune_core::storage_location_conformance_tests!(fresh_location);
    atune_core::lifecycle_location_conformance_tests!(fresh_location);
}

/// Guards against the concurrent conformance checks silently degrading to no-ops
/// in the build that is actually gated (mirrors the sqlite suite's guard).
#[test]
fn the_gated_build_really_runs_the_concurrent_checks() {
    assert!(
        storage::conformance::runs_concurrent_checks(),
        "this build must exercise the racy invariants over the wire, not skip them"
    );
}

/// Belt-and-braces beyond conformance check 26: the non-finite trio survives
/// `report`/`set_values` → `get_trial` verbatim across the socket.
#[test]
fn non_finite_values_round_trip_over_the_wire() {
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    let storage = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
    let study = storage
        .create_study(StudyConfig::new("wire-floats"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();

    storage
        .report(trial.id, 0, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY])
        .unwrap();
    storage.set_values(trial.id, &[f64::NAN]).unwrap();

    let frozen = storage.get_trial(trial.id).unwrap();
    let reported = &frozen.intermediates[0].values;
    assert!(reported[0].is_nan(), "NaN must survive: {reported:?}");
    assert_eq!(reported[1], f64::INFINITY);
    assert_eq!(reported[2], f64::NEG_INFINITY);
    assert!(
        frozen.values.as_ref().unwrap()[0].is_nan(),
        "a NaN objective value must survive verbatim"
    );

    // …and through `sync`, which assembles the snapshot by a different payload.
    let page = storage.sync(study, Cursor::BEGIN).unwrap();
    assert!(page.deltas[0].trial.values.as_ref().unwrap()[0].is_nan());
}

/// The v5 snapshot request carries every selector and returns the backend's
/// consistency marker and side state without falling back to separate CRUD
/// reads. This also exercises the paged snapshot session by crossing the
/// default 512-trial page boundary.
#[test]
fn canonical_snapshot_round_trips_deltas_state_and_consistency() {
    use atune_core::storage::{Scope, SnapshotConsistency, SnapshotRequest, StateBlob};
    use atune_core::study::StudyConfig;

    let remote = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
    let study = remote
        .create_study(StudyConfig::new("remote-snapshot"))
        .unwrap();
    for _ in 0..520 {
        remote.create_trial(study, None).unwrap();
    }
    let scope = Scope::Named(study, "snapshot.extra".to_owned());
    let blob = StateBlob::new("snapshot", 1, serde_json::json!({"ok": true}));
    remote.put_state(scope.clone(), blob.clone()).unwrap();

    let request = SnapshotRequest::new(study)
        .with_scope(scope.clone())
        .with_named_prefix("snapshot.");
    let snapshot = remote.read_snapshot(&request).unwrap();

    assert_eq!(snapshot.consistency(), SnapshotConsistency::Atomic);
    assert_eq!(snapshot.deltas().len(), 520);
    assert_eq!(snapshot.state(&scope), Some(&blob));
    assert_eq!(snapshot.outboxes(), []);
}

/// Explicit state selectors are a raw storage contract: a caller may ask for
/// a foreign scope, and the typed one-study reader filters it later. The
/// observer's remote representation must preserve every scope family and blob
/// verbatim rather than silently applying the observer's study boundary on the
/// server.
#[test]
fn canonical_snapshot_observer_preserves_explicit_foreign_scopes_verbatim() {
    use atune_core::storage::{Scope, SnapshotRequest, StateBlob};
    use atune_core::study::StudyConfig;

    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("snapshot-owner"))
        .unwrap();
    let foreign = backend
        .create_study(StudyConfig::new("snapshot-foreign"))
        .unwrap();
    let foreign_trial = backend.create_trial(foreign, None).unwrap().id;
    let foreign_study = Scope::Study(foreign);
    let foreign_sampler = Scope::Sampler(foreign);
    let foreign_scheduler = Scope::Scheduler(foreign);
    let foreign_trial_scope = Scope::Trial(foreign_trial);
    let foreign_named = Scope::Named(foreign, "foreign.slot".to_owned());
    let study_blob = StateBlob::new("study", 1, serde_json::json!({"owner": false}));
    let sampler_blob = StateBlob::new("sampler", 1, serde_json::json!({"owner": false}));
    let scheduler_blob = StateBlob::new("scheduler", 1, serde_json::json!({"owner": false}));
    let trial_blob = StateBlob::new("trial", 1, serde_json::json!({"owner": false}));
    let named_blob = StateBlob::new("named", 2, serde_json::json!({"owner": false}));
    backend
        .put_state(foreign_study.clone(), study_blob)
        .unwrap();
    backend
        .put_state(foreign_sampler.clone(), sampler_blob)
        .unwrap();
    backend
        .put_state(foreign_scheduler.clone(), scheduler_blob)
        .unwrap();
    backend
        .put_state(foreign_trial_scope.clone(), trial_blob)
        .unwrap();
    backend
        .put_state(foreign_named.clone(), named_blob)
        .unwrap();

    let request = SnapshotRequest::new(study)
        .with_scope(foreign_study)
        .with_scope(foreign_sampler)
        .with_scope(foreign_scheduler)
        .with_scope(foreign_trial_scope)
        .with_scope(foreign_named);
    let expected = backend.read_snapshot(&request).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server_backend = backend;
    thread::spawn(move || remote::serve(server_backend, listener));
    let observer = RemoteStorage::try_new_with_observer(addr).unwrap();
    let actual = observer.read_snapshot(&request).unwrap();

    assert_eq!(actual.deltas(), expected.deltas());
    assert_eq!(actual.cursor(), expected.cursor());
    assert_eq!(actual.states(), expected.states());
    assert_eq!(actual.outboxes(), expected.outboxes());
    assert_eq!(actual.consistency(), expected.consistency());
}

/// Observer is a negotiated server role, not a client-side promise. Reads
/// work, while both raw CRUD and the lifecycle mutation envelope are rejected
/// by the server even when the caller reaches the trait objects directly.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one observer scenario covers every raw and lifecycle mutation family"
)]
fn observer_role_reads_but_rejects_every_write() {
    use atune_core::error::Error;
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
        FencedMutationRequest, FinalizationIntent, FinalizedStateRequest, OutboxAdvanceRequest,
        OutboxEffectCompletion, OutboxEffectKey, OutboxKey, OutboxPhase, RenewRequest,
        ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, TerminalOutcome,
        TerminalRequest,
    };
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    fn assert_observer_reject<T>(result: error::Result<T>) {
        assert!(matches!(
            result,
            Err(Error::Unsupported(message)) if message.contains("observer")
        ));
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || remote::serve(Arc::new(MemStorage::new()), listener));

    let writer = RemoteStorage::try_new(addr).unwrap();
    let study = writer.create_study(StudyConfig::new("observer")).unwrap();
    let observer = RemoteStorage::try_new_with_observer(addr).unwrap();
    let observer_two = RemoteStorage::try_new_with_observer(addr).unwrap();
    assert_eq!(observer.study_config(study).unwrap().name(), "observer");
    assert_eq!(observer_two.study_config(study).unwrap().name(), "observer");

    // Both observers read the revision written after their handshakes. This
    // proves the role is compatible with independent refreshers, not a frozen
    // one-time view.
    let trial = writer.create_trial(study, None).unwrap();
    writer
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    writer.report(trial.id, 4, &[1.0]).unwrap();
    for read_only in [&observer, &observer_two] {
        assert_eq!(
            read_only.get_trial(trial.id).unwrap().intermediates.len(),
            1
        );
    }

    // Raw CRUD mutation families all fail at the server role gate.
    assert_observer_reject(observer.create_study(StudyConfig::new("blocked")));
    assert_observer_reject(observer.create_trial(study, None));
    assert_observer_reject(observer.try_transition(
        trial.id,
        TrialState::Waiting,
        TrialState::Running,
    ));
    assert_observer_reject(observer.write_params(trial.id, &[]));
    assert_observer_reject(observer.report(trial.id, 5, &[]));
    assert_observer_reject(observer.set_values(trial.id, &[]));
    assert_observer_reject(observer.set_error(trial.id, "blocked"));
    assert_observer_reject(observer.heartbeat(trial.id, 8));
    assert_observer_reject(observer.set_trial_user_attr(
        trial.id,
        "blocked",
        serde_json::json!(true),
    ));
    assert_observer_reject(observer.set_study_user_attr(study, "blocked", serde_json::json!(true)));
    assert_observer_reject(observer.put_state(
        Scope::Study(study),
        StateBlob::new("observer", 1, serde_json::json!({})),
    ));
    assert_observer_reject(
        observer
            .study_catalog()
            .unwrap()
            .create_if_empty(StudyConfig::new("blocked")),
    );

    // Exercise representative lifecycle mutations with real request shapes;
    // none may reach the backend when the negotiated role is Observer.
    let writer_lifecycle = writer.trial_lifecycle().unwrap();
    let reservation = match writer_lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(8)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("writer reservation must fit"),
    };
    let owner = writer_lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(7),
            10,
        ))
        .unwrap();
    let observation = writer_lifecycle.observe(reservation.trial_id()).unwrap();
    let lifecycle = observer.trial_lifecycle().unwrap();
    assert_observer_reject(
        lifecycle.reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1))),
    );
    assert_observer_reject(lifecycle.abandon(AbandonRequest::new(reservation, "blocked")));
    assert_observer_reject(lifecycle.claim(ClaimRequest::new(
        ClaimTarget::Reservation(reservation),
        WorkerId::new(8),
        11,
    )));
    assert_observer_reject(lifecycle.renew(RenewRequest::new(owner, 12)));
    assert_observer_reject(lifecycle.fail_stale(FailStaleRequest::new(
        observation,
        20,
        1,
        "blocked",
    )));
    assert_observer_reject(
        lifecycle.fenced_mutate(FencedMutationRequest::new(owner, FencedMutation::Pause)),
    );
    assert_observer_reject(
        lifecycle.terminal(TerminalRequest::new(owner, TerminalOutcome::Pruned(None))),
    );
    assert_observer_reject(lifecycle.terminal_with_intent(
        TerminalRequest::new(owner, TerminalOutcome::Pruned(None)),
        FinalizationIntent::new(),
    ));
    let outbox = OutboxKey::from_token(owner);
    let effect = OutboxEffectKey::new(outbox, 1);
    assert_observer_reject(
        lifecycle.advance_outbox(OutboxAdvanceRequest::new(outbox, OutboxPhase::Initial)),
    );
    assert_observer_reject(lifecycle.complete_outbox_effect(OutboxEffectCompletion::new(effect)));
    assert_observer_reject(lifecycle.create_replacement(effect));
    assert_observer_reject(lifecycle.put_finalized_state(FinalizedStateRequest::new(
        owner.trial_id(),
        Scope::Trial(owner.trial_id()),
        StateBlob::new("observer", 1, serde_json::json!({})),
    )));
}

/// FIX B: a non-finite `MeanMinusStd` risk-aversion λ is rejected *identically*
/// by the in-process `MemStorage` and the `RemoteStorage` proxy — an
/// `InvalidSpace` error, not a wire-level "malformed request" — so the proxy
/// stays faithful and the undeserializable `null` λ never reaches the socket.
#[test]
fn a_non_finite_lambda_is_rejected_on_both_backends() {
    use atune_core::error::Error;
    use atune_core::seed_protocol::{Aggregate, SeedProtocol};
    use atune_core::study::StudyConfig;

    let cfg = StudyConfig::new("risk")
        .with_seed_protocol(SeedProtocol::new().with_aggregate(Aggregate::MeanMinusStd(f64::NAN)));

    let mem = MemStorage::new();
    assert!(
        matches!(mem.create_study(cfg.clone()), Err(Error::InvalidSpace(_))),
        "the in-process backend must reject a non-finite λ"
    );

    let remote = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
    assert!(
        matches!(remote.create_study(cfg), Err(Error::InvalidSpace(_))),
        "the remote proxy must reject a non-finite λ with the same typed error"
    );
}

/// The private lifecycle DTO carries report and terminal non-finite values
/// through the same capped JSON framing as CRUD snapshots.
#[test]
fn lifecycle_non_finite_report_and_terminal_values_round_trip() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest, FinalizationIntent,
        ReservationOutcome, ReserveAndCreateRequest, SnapshotRequest, TerminalOutcome,
        TerminalRequest,
    };
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    let storage = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
    let study = storage
        .create_study(StudyConfig::new("lifecycle-floats"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().expect("lifecycle v1");
    let reservation = lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap();
    let reservation = match reservation {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(5),
            10,
        ))
        .unwrap();
    lifecycle
        .fenced_mutate(FencedMutationRequest::new(
            token,
            FencedMutation::Report {
                step: 3,
                values: vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
            },
        ))
        .unwrap();
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Complete(vec![f64::NAN])),
            FinalizationIntent::default(),
        )
        .unwrap();

    let trial = storage.get_trial(reservation.trial_id()).unwrap();
    assert_eq!(trial.state, TrialState::Complete);
    assert!(trial.values.unwrap()[0].is_nan());
    let values = &trial.intermediates[0].values;
    assert!(values[0].is_nan());
    assert_eq!(values[1], f64::INFINITY);
    assert_eq!(values[2], f64::NEG_INFINITY);

    let snapshot = storage
        .read_snapshot(&SnapshotRequest::new(study).with_outbox())
        .unwrap();
    let outboxes = snapshot.outboxes();
    let [outbox] = outboxes else {
        panic!("expected exactly one outbox");
    };
    assert_eq!(outbox.key, key);
    let TerminalOutcome::Complete(values) = &outbox.terminal else {
        panic!("the snapshot must retain the terminal outcome");
    };
    assert!(
        values[0].is_nan(),
        "outbox NaN must survive snapshot paging"
    );
}

/// Constraint writes retain the dedicated mutation on the wire: the server
/// delegates the token, canonical-scope, first-arity, and later-arity checks to
/// the backend atomically, while generic state writes cannot bypass them.
#[test]
fn lifecycle_constraints_preserve_atomic_scope_and_arity_rules() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest, ReservationOutcome,
        ReserveAndCreateRequest, Scope, StateBlob,
    };
    use atune_core::study::StudyConfig;

    let storage = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
    let study = storage
        .create_study(StudyConfig::new("lifecycle-constraints"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().expect("lifecycle v1");
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(7),
            10,
        ))
        .unwrap();
    let canonical = constraint::constraint_scope(study, reservation.trial_id());
    let blob = StateBlob::new("atune.constraints", 1, serde_json::json!({"values": [0.5]}));

    assert!(matches!(
        storage.put_state(canonical.clone(), blob.clone()),
        Err(atune_core::Error::Unsupported(_))
    ));
    assert!(storage.get_state(&canonical).unwrap().is_none());

    assert!(matches!(
        lifecycle.fenced_mutate(FencedMutationRequest::new(
            token,
            FencedMutation::PutState {
                scope: canonical.clone(),
                blob: blob.clone(),
            },
        )),
        Err(atune_core::Error::Conflict(_))
    ));
    assert!(storage.get_state(&canonical).unwrap().is_none());

    lifecycle
        .fenced_mutate(FencedMutationRequest::new(
            token,
            FencedMutation::PutConstraints {
                scope: canonical.clone(),
                blob: blob.clone(),
                arity: 1,
            },
        ))
        .unwrap();
    assert_eq!(storage.get_state(&canonical).unwrap(), Some(blob.clone()));

    let replacement = StateBlob::new("atune.constraints", 1, serde_json::json!({"values": [1.0]}));
    assert!(matches!(
        lifecycle.fenced_mutate(FencedMutationRequest::new(
            token,
            FencedMutation::PutConstraints {
                scope: canonical.clone(),
                blob: replacement,
                arity: 2,
            },
        )),
        Err(atune_core::Error::Conflict(_))
    ));
    assert_eq!(storage.get_state(&canonical).unwrap(), Some(blob));

    assert!(matches!(
        lifecycle.fenced_mutate(FencedMutationRequest::new(
            token,
            FencedMutation::PutConstraints {
                scope: Scope::Trial(reservation.trial_id()),
                blob: StateBlob::new("atune.constraints", 1, serde_json::json!({})),
                arity: 1,
            },
        )),
        Err(atune_core::Error::Conflict(_))
    ));
}

/// `PauseWithState` must carry both study seam replacements through the same
/// owner-fenced operation as `Running -> Paused`.
#[test]
fn pause_with_state_is_atomic_and_stale_tokens_write_nothing() {
    use atune_core::error::Error;
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest, ReservationOutcome,
        ReserveAndCreateRequest, Scope, StateBlob,
    };
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    let storage = RemoteStorage::try_new_embedded(Arc::new(MemStorage::new())).unwrap();
    let study = storage
        .create_study(StudyConfig::new("pause-with-state"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let first = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            10,
        ))
        .unwrap();
    let sampler = StateBlob::new("sampler", 2, serde_json::json!({"generation": 4}));
    let scheduler = StateBlob::new("scheduler", 3, serde_json::json!({"rung": 7}));
    lifecycle
        .fenced_mutate(FencedMutationRequest::new(
            first,
            FencedMutation::PauseWithState {
                sampler_state: Some(sampler.clone()),
                scheduler_state: Some(scheduler.clone()),
            },
        ))
        .unwrap();
    assert_eq!(
        storage.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Paused
    );
    assert_eq!(
        storage.get_state(&Scope::Sampler(study)).unwrap(),
        Some(sampler.clone())
    );
    assert_eq!(
        storage.get_state(&Scope::Scheduler(study)).unwrap(),
        Some(scheduler.clone())
    );

    let second = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reservation.trial_id()),
            WorkerId::new(2),
            20,
        ))
        .unwrap();
    let stale_sampler = StateBlob::new("sampler", 99, serde_json::json!({"generation": 99}));
    let stale_scheduler = StateBlob::new("scheduler", 99, serde_json::json!({"rung": 99}));
    assert!(matches!(
        lifecycle.fenced_mutate(FencedMutationRequest::new(
            first,
            FencedMutation::PauseWithState {
                sampler_state: Some(stale_sampler),
                scheduler_state: Some(stale_scheduler),
            },
        )),
        Err(Error::LeaseLost)
    ));
    assert_eq!(
        storage.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Running
    );
    assert_eq!(
        storage.get_state(&Scope::Sampler(study)).unwrap(),
        Some(sampler)
    );
    assert_eq!(
        storage.get_state(&Scope::Scheduler(study)).unwrap(),
        Some(scheduler)
    );
    assert_eq!(
        lifecycle.observe(reservation.trial_id()).unwrap().owner(),
        Some(second.worker())
    );
}

/// Conditional stale failure must atomically leave a durable initial outbox
/// record with the exact observed trial/epoch key; a losing observation cannot
/// create a second record or replace the winner's intent.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one deterministic race scenario pins the complete stale-failure transaction"
)]
fn stale_failure_intent_is_atomic_and_race_loss_is_empty() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FailStaleRequest, FinalizationIntent, OutboxKey, OutboxPhase,
        ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob,
    };
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    let backend = Arc::new(MemStorage::new());
    let winner = RemoteStorage::try_new_embedded(Arc::<MemStorage>::clone(&backend)).unwrap();
    let loser = RemoteStorage::try_new_embedded(backend).unwrap();
    let study = winner
        .create_study(StudyConfig::new("stale-intent"))
        .unwrap();
    let lifecycle = winner.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(3),
            10,
        ))
        .unwrap();
    let observation = lifecycle.observe(reservation.trial_id()).unwrap();
    let intent = FinalizationIntent::new()
        .with_sampler_state(StateBlob::new(
            "sampler",
            1,
            serde_json::json!({"generation": 8}),
        ))
        .with_scheduler_state(StateBlob::new(
            "scheduler",
            1,
            serde_json::json!({"rung": 5}),
        ));
    assert!(
        winner
            .trial_lifecycle()
            .unwrap()
            .fail_stale(
                FailStaleRequest::new(observation, 100, 1, "worker expired",)
                    .with_intent(intent.clone())
            )
            .unwrap()
    );

    let key = OutboxKey::new(reservation.trial_id(), token.worker(), token.epoch());
    let record = winner
        .trial_lifecycle()
        .unwrap()
        .get_outbox(key)
        .unwrap()
        .unwrap();
    assert_eq!(record.phase, OutboxPhase::Initial);
    assert_eq!(record.intent, intent);
    assert_eq!(
        record.terminal,
        TerminalOutcome::Failed("worker expired".into())
    );
    assert_eq!(
        winner.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Failed
    );
    assert_eq!(
        winner
            .get_state(&Scope::Sampler(study))
            .unwrap()
            .unwrap()
            .data["generation"],
        8
    );

    let losing_intent = FinalizationIntent::new().with_scheduler_state(StateBlob::new(
        "scheduler",
        99,
        serde_json::json!({"rung": 99}),
    ));
    assert!(
        !loser
            .trial_lifecycle()
            .unwrap()
            .fail_stale(
                FailStaleRequest::new(observation, 100, 1, "losing worker",)
                    .with_intent(losing_intent)
            )
            .unwrap()
    );
    assert_eq!(
        loser
            .trial_lifecycle()
            .unwrap()
            .list_outbox()
            .unwrap()
            .iter()
            .filter(|record| record.key == key)
            .count(),
        1
    );
    assert!(matches!(
        loser
            .trial_lifecycle()
            .unwrap()
            .fail_stale(FailStaleRequest::new(observation, 100, 1, "again")),
        Ok(false)
    ));
    assert_eq!(
        winner
            .get_trial(reservation.trial_id())
            .unwrap()
            .error
            .as_deref(),
        Some("worker expired")
    );
}

#[derive(Clone, Copy)]
enum DropTarget {
    Reserve,
    FirstClaim,
    PausedClaim,
    AdvanceOutbox,
    CompleteOutboxEffect,
    CreateReplacement,
    PutFinalizedState,
    RawCreateTrial,
}

/// A loopback-only proxy that forwards complete protocol frames, reads the
/// selected committed response from the real server, and then closes both
/// sockets without forwarding that response. The client's reconnect is thus
/// tested against the production server replay cache, not a mocked result.
struct DropProxy {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    correlations: Arc<Mutex<Vec<u64>>>,
    handle: Option<JoinHandle<()>>,
}

impl DropProxy {
    fn spawn(backend_addr: SocketAddr, target: DropTarget) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let drop_state = Arc::new(Mutex::new((false, 0usize)));
        let correlations = Arc::new(Mutex::new(Vec::new()));
        let correlations_for_accept = Arc::clone(&correlations);
        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::SeqCst) {
                let Ok((client, _)) = listener.accept() else {
                    continue;
                };
                if stop_flag.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(backend) = TcpStream::connect(backend_addr) else {
                    continue;
                };
                let state = Arc::clone(&drop_state);
                let correlations = Arc::clone(&correlations_for_accept);
                thread::spawn(move || {
                    let _ = proxy_connection(client, backend, target, &state, &correlations);
                });
            }
        });
        Self {
            addr,
            stop,
            correlations,
            handle: Some(handle),
        }
    }

    fn addr(&self) -> SocketAddr {
        self.addr
    }

    fn correlations(&self) -> Vec<u64> {
        self.correlations
            .lock()
            .expect("the proxy correlation capture mutex is not poisoned")
            .clone()
    }
}

impl Drop for DropProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn proxy_connection(
    client: TcpStream,
    backend: TcpStream,
    target: DropTarget,
    state: &Arc<Mutex<(bool, usize)>>,
    correlations: &Arc<Mutex<Vec<u64>>>,
) -> io::Result<()> {
    let mut client_reader = BufReader::new(client.try_clone()?);
    let mut client_writer = client;
    let mut backend_reader = BufReader::new(backend.try_clone()?);
    let mut backend_writer = backend;
    loop {
        if !proxy_exchange(
            &mut client_reader,
            &mut client_writer,
            &mut backend_reader,
            &mut backend_writer,
            target,
            state,
            correlations,
        )? {
            return Ok(());
        }
    }
}

fn proxy_exchange(
    client_reader: &mut impl BufRead,
    client_writer: &mut impl Write,
    backend_reader: &mut impl BufRead,
    backend_writer: &mut impl Write,
    target: DropTarget,
    state: &Arc<Mutex<(bool, usize)>>,
    correlations: &Arc<Mutex<Vec<u64>>>,
) -> io::Result<bool> {
    let Some(request) = forward_proxy_request(client_reader, backend_writer, target, correlations)?
    else {
        return Ok(false);
    };
    forward_proxy_response(backend_reader, client_writer, state, &request, target)
}

fn forward_proxy_request(
    client_reader: &mut impl BufRead,
    backend_writer: &mut impl Write,
    target: DropTarget,
    correlations: &Arc<Mutex<Vec<u64>>>,
) -> io::Result<Option<Vec<u8>>> {
    let Some(request) = read_proxy_frame(client_reader)? else {
        return Ok(None);
    };
    record_lifecycle_correlation(correlations, &request, target)?;
    backend_writer.write_all(&request)?;
    backend_writer.flush()?;
    Ok(Some(request))
}

fn forward_proxy_response(
    backend_reader: &mut impl BufRead,
    client_writer: &mut impl Write,
    state: &Arc<Mutex<(bool, usize)>>,
    request: &[u8],
    target: DropTarget,
) -> io::Result<bool> {
    let Some(response) = read_proxy_frame(backend_reader)? else {
        return Ok(false);
    };
    if should_drop_response(state, request, target)? {
        return Ok(false);
    }
    client_writer.write_all(&response)?;
    client_writer.flush()?;
    Ok(true)
}

fn read_proxy_frame(reader: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut frame = Vec::new();
    if reader.read_until(b'\n', &mut frame)? == 0 {
        return Ok(None);
    }
    Ok(Some(frame))
}

fn record_lifecycle_correlation(
    correlations: &Arc<Mutex<Vec<u64>>>,
    request: &[u8],
    target: DropTarget,
) -> io::Result<()> {
    if let Some(correlation) = target_lifecycle_correlation(request, target) {
        correlations
            .lock()
            .map_err(|_| io::Error::other("proxy correlation capture mutex poisoned"))?
            .push(correlation);
    }
    Ok(())
}

fn should_drop_response(
    state: &Arc<Mutex<(bool, usize)>>,
    request: &[u8],
    target: DropTarget,
) -> io::Result<bool> {
    let mut state = state
        .lock()
        .map_err(|_| io::Error::other("proxy state mutex poisoned"))?;
    if !state.0 && should_drop(request, target, &mut state.1) {
        state.0 = true;
        return Ok(true);
    }
    Ok(false)
}

/// Extracts the caller operation from the selected lifecycle request. The
/// proxy records both the initial frame and reconnect replay, proving that the
/// caller correlation survives transport loss without relying on a server log
/// subscriber in this test binary.
fn target_lifecycle_correlation(frame: &[u8], target: DropTarget) -> Option<u64> {
    let value = serde_json::from_slice::<serde_json::Value>(frame).ok()?;
    let lifecycle = value
        .get("request")?
        .get("Lifecycle")
        .and_then(|value| value.get("envelope"))
        .and_then(|value| value.get("LifecycleV1"))?;
    let request = lifecycle.get("request")?;
    is_correlated_request(request, target).then(|| {
        lifecycle
            .get("correlation")
            .and_then(serde_json::Value::as_u64)
    })?
}

fn is_correlated_request(request: &serde_json::Value, target: DropTarget) -> bool {
    match target {
        DropTarget::AdvanceOutbox => request.get("AdvanceOutbox").is_some(),
        DropTarget::CompleteOutboxEffect => request.get("CompleteOutboxEffect").is_some(),
        DropTarget::CreateReplacement => request.get("CreateReplacement").is_some(),
        DropTarget::PutFinalizedState => request.get("PutFinalizedState").is_some(),
        DropTarget::Reserve
        | DropTarget::FirstClaim
        | DropTarget::PausedClaim
        | DropTarget::RawCreateTrial => false,
    }
}

fn should_drop(frame: &[u8], target: DropTarget, claim_count: &mut usize) -> bool {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(frame) else {
        return false;
    };
    if matches!(target, DropTarget::RawCreateTrial) {
        return is_raw_create_trial(&value);
    }
    let Some(request) = value
        .get("request")
        .and_then(|value| value.get("Lifecycle"))
        .and_then(|value| value.get("envelope"))
        .and_then(|value| value.get("LifecycleV1"))
        .and_then(|value| value.get("request"))
    else {
        return false;
    };
    should_drop_lifecycle_request(request, target, claim_count)
}

fn is_raw_create_trial(value: &serde_json::Value) -> bool {
    value
        .get("request")
        .and_then(|request| request.get("CreateTrial"))
        .is_some()
}

fn should_drop_lifecycle_request(
    request: &serde_json::Value,
    target: DropTarget,
    claim_count: &mut usize,
) -> bool {
    match target {
        DropTarget::Reserve => request.get("ReserveAndCreate").is_some(),
        DropTarget::FirstClaim => claim_occurrence(request, claim_count, 1),
        DropTarget::PausedClaim => claim_occurrence(request, claim_count, 2),
        DropTarget::AdvanceOutbox => request.get("AdvanceOutbox").is_some(),
        DropTarget::CompleteOutboxEffect => request.get("CompleteOutboxEffect").is_some(),
        DropTarget::CreateReplacement => request.get("CreateReplacement").is_some(),
        DropTarget::PutFinalizedState => request.get("PutFinalizedState").is_some(),
        DropTarget::RawCreateTrial => false,
    }
}

fn claim_occurrence(
    request: &serde_json::Value,
    claim_count: &mut usize,
    occurrence: usize,
) -> bool {
    if request.get("Claim").is_some() {
        *claim_count += 1;
        *claim_count == occurrence
    } else {
        false
    }
}

/// Raw CRUD deliberately has no replay key. If its response is lost after the
/// backend commits, the client reports the ambiguity and never retries the
/// mutation behind the caller's back.
#[test]
fn raw_crud_response_loss_is_ambiguous_without_a_duplicate() {
    use atune_core::error::Error;
    use atune_core::study::StudyConfig;

    let (backend, proxy) = response_drop_fixture(DropTarget::RawCreateTrial);
    let remote = RemoteStorage::try_new(proxy.addr()).unwrap();
    let study = remote
        .create_study(StudyConfig::new("raw-ambiguity"))
        .unwrap();
    let first = remote.create_trial(study, None);
    assert!(matches!(first, Err(Error::Storage(message)) if message.contains("remote")));

    // The first request committed, but the poisoned data connection cannot be
    // used to guess whether a second request is needed. The backend has one
    // trial, never two.
    let page = backend.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(page.deltas.len(), 1);
    let second = remote.create_trial(study, None);
    assert!(matches!(second, Err(Error::Storage(message)) if message.contains("broken")));
    let page = backend.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(
        page.deltas.len(),
        1,
        "raw CRUD ambiguity must not auto-reexecute"
    );
    drop(remote);
    drop(proxy);
}

fn response_drop_fixture(target: DropTarget) -> (Arc<MemStorage>, DropProxy) {
    let backend = Arc::new(MemStorage::new());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let backend_addr = listener.local_addr().unwrap();
    let server_backend: Arc<dyn Storage> = Arc::<MemStorage>::clone(&backend);
    thread::spawn(move || remote::serve(server_backend, listener));
    (backend, DropProxy::spawn(backend_addr, target))
}

fn terminal_source(
    remote: &RemoteStorage,
    name: &str,
    worker: u64,
    intent: FinalizationIntent,
) -> (StudyId, OutboxKey) {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, ReservationOutcome, ReserveAndCreateRequest, TerminalOutcome,
        TerminalRequest,
    };
    use atune_core::study::StudyConfig;

    let study = remote.create_study(StudyConfig::new(name)).unwrap();
    let lifecycle = remote.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(8)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(worker),
            10,
        ))
        .unwrap();
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("context replay".to_owned())),
            intent,
        )
        .unwrap();
    (study, key)
}

/// The response-loss proxy exercises the production reconnect path. Each
/// additive context operation retains its caller correlation while the replay
/// ledger returns the first committed answer, so the wrapped backend sees no
/// duplicate mutation.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one deterministic response-loss scenario covers all four outbox paths"
)]
fn outbox_context_response_loss_replays_without_duplicate_mutation() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest, FinalizationIntent,
        FinalizedStateRequest, OutboxAdvanceRequest, OutboxEffectCompletion, OutboxEffectIntent,
        OutboxEffectKey, OutboxPhase, ReservationOutcome, ReserveAndCreateRequest, Scope,
        StateBlob,
    };
    use atune_core::study::StudyConfig;
    use atune_core::telemetry::OperationId;
    use atune_core::trial::TrialTemplate;

    // AdvanceOutbox: the replayed answer is the already-committed Sampler
    // phase, and only one outbox record exists.
    let (backend, proxy) = response_drop_fixture(DropTarget::AdvanceOutbox);
    let remote = RemoteStorage::try_new(proxy.addr()).unwrap();
    let (_study, key) =
        terminal_source(&remote, "drop-after-advance", 31, FinalizationIntent::new());
    let lifecycle = remote.trial_lifecycle().unwrap();
    assert_eq!(
        lifecycle
            .advance_outbox_with_operation(
                OutboxAdvanceRequest::new(key, OutboxPhase::Initial),
                OperationId::new(81_001),
            )
            .unwrap(),
        OutboxPhase::Sampler
    );
    assert_eq!(
        backend
            .trial_lifecycle()
            .unwrap()
            .get_outbox(key)
            .unwrap()
            .unwrap()
            .phase,
        OutboxPhase::Sampler
    );
    assert_eq!(
        proxy.correlations(),
        vec![81_001, 81_001],
        "advance correlation must survive the reconnect replay"
    );
    drop(remote);
    drop(proxy);

    // CompleteOutboxEffect: first make a paused target for the durable resume
    // intent, then lose the completion response after the backend commits it.
    let (backend, proxy) = response_drop_fixture(DropTarget::CompleteOutboxEffect);
    let remote = RemoteStorage::try_new(proxy.addr()).unwrap();
    let study = remote
        .create_study(StudyConfig::new("drop-after-complete"))
        .unwrap();
    let lifecycle = remote.trial_lifecycle().unwrap();
    let target = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(8)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let target_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(target),
            WorkerId::new(32),
            10,
        ))
        .unwrap();
    lifecycle
        .fenced_mutate(FencedMutationRequest::new(
            target_token,
            FencedMutation::Pause,
        ))
        .unwrap();
    let source = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(8)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("the source trial fits the budget"),
    };
    let source_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(source),
            WorkerId::new(33),
            10,
        ))
        .unwrap();
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(source_token, TerminalOutcome::Failed("complete".to_owned())),
            FinalizationIntent::new()
                .with_effect(OutboxEffectIntent::new_with_resume(0, target.trial_id())),
        )
        .unwrap();
    let effect = OutboxEffectKey::new(key, 0);
    lifecycle
        .complete_outbox_effect_with_operation(
            OutboxEffectCompletion::new(effect),
            OperationId::new(81_002),
        )
        .unwrap();
    assert!(
        backend
            .trial_lifecycle()
            .unwrap()
            .get_outbox(key)
            .unwrap()
            .unwrap()
            .completed_effects
            .contains(&effect)
    );
    assert_eq!(
        proxy.correlations(),
        vec![81_002, 81_002],
        "completion correlation must survive the reconnect replay"
    );
    drop(remote);
    drop(proxy);

    // CreateReplacement: an idempotent Created answer is cached before the
    // response is dropped; replay must not consume another trial number.
    let (backend, proxy) = response_drop_fixture(DropTarget::CreateReplacement);
    let remote = RemoteStorage::try_new(proxy.addr()).unwrap();
    let (study, key) = terminal_source(
        &remote,
        "drop-after-replacement",
        34,
        FinalizationIntent::new().with_effect(OutboxEffectIntent::new_with_replacement(
            0,
            ReplacementSpec::new(TrialTemplate::default(), 0, None).with_max_trials(Some(8)),
        )),
    );
    let lifecycle = remote.trial_lifecycle().unwrap();
    assert!(matches!(
        lifecycle
            .create_replacement_with_operation(
                OutboxEffectKey::new(key, 0),
                OperationId::new(81_003),
            )
            .unwrap(),
        ReplacementOutcome::Created(_)
    ));
    let page = backend.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(
        page.deltas.len(),
        2,
        "the replay must not create a second replacement"
    );
    assert_eq!(
        proxy.correlations(),
        vec![81_003, 81_003],
        "replacement correlation must survive the reconnect replay"
    );
    drop(remote);
    drop(proxy);

    // PutFinalizedState: the state write is committed once and its response is
    // recovered on a fresh lifecycle connection.
    let (backend, proxy) = response_drop_fixture(DropTarget::PutFinalizedState);
    let remote = RemoteStorage::try_new(proxy.addr()).unwrap();
    let (_, key) = terminal_source(
        &remote,
        "drop-after-finalized-state",
        35,
        FinalizationIntent::new(),
    );
    let lifecycle = remote.trial_lifecycle().unwrap();
    let scope = Scope::Trial(key.trial_id());
    let blob = StateBlob::new("test.finalized", 1, serde_json::json!({"answer": 7}));
    lifecycle
        .put_finalized_state_with_operation(
            FinalizedStateRequest::new(key.trial_id(), scope.clone(), blob.clone()),
            OperationId::new(81_004),
        )
        .unwrap();
    assert_eq!(backend.get_state(&scope).unwrap(), Some(blob));
    assert_eq!(
        proxy.correlations(),
        vec![81_004, 81_004],
        "finalized-state correlation must survive the reconnect replay"
    );
    drop(remote);
    drop(proxy);
}

#[test]
fn reserve_response_drop_after_commit_replays_one_reservation() {
    use atune_core::storage::{ReservationOutcome, ReserveAndCreateRequest};
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    let (backend, proxy) = response_drop_fixture(DropTarget::Reserve);
    let remote = RemoteStorage::try_new(proxy.addr()).unwrap();
    let study = remote
        .create_study(StudyConfig::new("drop-after-reserve"))
        .unwrap();
    let reservation = match remote
        .trial_lifecycle()
        .unwrap()
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let page = backend.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(
        page.deltas.len(),
        1,
        "a replay must not create a second trial"
    );
    assert_eq!(
        backend.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Waiting
    );
    drop(remote);
    drop(proxy);
}

#[test]
fn claim_response_drop_after_commit_replays_one_owner_epoch() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, ReservationOutcome, ReserveAndCreateRequest,
    };
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    let (backend, proxy) = response_drop_fixture(DropTarget::FirstClaim);
    let remote = RemoteStorage::try_new(proxy.addr()).unwrap();
    let study = remote
        .create_study(StudyConfig::new("drop-after-claim"))
        .unwrap();
    let lifecycle = remote.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(11),
            10,
        ))
        .unwrap();
    let observation = backend
        .trial_lifecycle()
        .unwrap()
        .observe(reservation.trial_id())
        .unwrap();
    assert_eq!(observation.state(), TrialState::Running);
    assert_eq!(observation.epoch(), 1);
    assert_eq!(observation.owner(), Some(token.worker()));
    drop(remote);
    drop(proxy);
}

#[test]
fn paused_resume_claim_response_drop_after_commit_replays_one_new_epoch() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FencedMutation, FencedMutationRequest, ReservationOutcome,
        ReserveAndCreateRequest,
    };
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    let (backend, proxy) = response_drop_fixture(DropTarget::PausedClaim);
    let remote = RemoteStorage::try_new(proxy.addr()).unwrap();
    let study = remote
        .create_study(StudyConfig::new("drop-after-paused-claim"))
        .unwrap();
    let lifecycle = remote.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("fresh budget must have capacity"),
    };
    let first = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(21),
            10,
        ))
        .unwrap();
    lifecycle
        .fenced_mutate(FencedMutationRequest::new(first, FencedMutation::Pause))
        .unwrap();
    assert_eq!(
        backend.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Paused
    );

    let resumed = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(reservation.trial_id()),
            WorkerId::new(22),
            20,
        ))
        .unwrap();
    let observation = backend
        .trial_lifecycle()
        .unwrap()
        .observe(reservation.trial_id())
        .unwrap();
    assert_eq!(observation.state(), TrialState::Running);
    assert_eq!(observation.epoch(), 2);
    assert_eq!(observation.owner(), Some(resumed.worker()));
    drop(remote);
    drop(proxy);
}

fn handshake_only_server(response: &'static [u8]) -> (SocketAddr, JoinHandle<()>) {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let mut writer = stream;
        writer.write_all(response).unwrap();
        writer.flush().unwrap();
    });
    (addr, handle)
}

/// A hostile observer peer whose snapshot contains an outbox completion under
/// the wrong parent key. The client must reject the corrupt record before
/// exposing a `StorageSnapshot`; it must not treat observer reads as trusted
/// merely because the handshake negotiated the read-only role.
fn corrupt_outbox_server() -> (SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut hello = String::new();
        reader.read_line(&mut hello).unwrap();
        let mut writer = stream;
        writer
            .write_all(
                br#"{"atune_wire":5,"accepted":true,"server_incarnation":1,"role":"Observer","page_tokens":true}
"#,
            )
            .unwrap();
        writer.flush().unwrap();

        let mut request = String::new();
        reader.read_line(&mut request).unwrap();
        let seq = serde_json::from_str::<serde_json::Value>(&request)
            .unwrap()
            .get("seq")
            .and_then(serde_json::Value::as_u64)
            .unwrap();
        let request_id = serde_json::from_str::<serde_json::Value>(&request)
            .unwrap()
            .get("request_id")
            .and_then(serde_json::Value::as_u64)
            .unwrap();
        let response = serde_json::json!({
            "seq": seq,
            "request_id": request_id,
            "result": {
                "Ok": {
                    "Snapshot": {
                        "deltas": [],
                        "cursor": 0,
                        "states": [],
                        "outboxes": [{
                            "key": {"trial": 1, "worker": 2, "epoch": 1},
                            "terminal": {"Failed": {"reason": "corrupt"}},
                            "phase": "initial",
                            "intent": {
                                "sampler_state": null,
                                "scheduler_state": null,
                                "effects": []
                            },
                            "completed_effects": [{
                                "outbox": {"trial": 99, "worker": 2, "epoch": 1},
                                "effect": 7
                            }]
                        }],
                        "consistency": "Atomic",
                        "more": false
                    }
                }
            }
        });
        let bytes = serde_json::to_vec(&response).unwrap();
        writer.write_all(&bytes).unwrap();
        writer.write_all(b"\n").unwrap();
        writer.flush().unwrap();
    });
    (addr, handle)
}

#[test]
fn observer_rejects_a_corrupt_outbox_record_before_exposing_snapshot() {
    use atune_core::error::Error;
    use atune_core::id::StudyId;
    use atune_core::storage::SnapshotRequest;

    let (addr, handle) = corrupt_outbox_server();
    let observer = RemoteStorage::try_new_with_observer(addr).unwrap();
    let error = observer
        .read_snapshot(&SnapshotRequest::new(StudyId::new(1)).with_outbox())
        .expect_err("a corrupt outbox completion must fail closed");
    assert!(matches!(
        error,
        Error::Conflict(message) if message.contains("wrong parent")
    ));
    handle.join().unwrap();
}

/// A pre-lifecycle peer omits the optional field; CRUD remains connectable but
/// the ownership capability is absent.
#[test]
fn old_peer_without_lifecycle_capability_fails_safe() {
    let (addr, handle) = handshake_only_server(
        b"{\"atune_wire\":5,\"accepted\":true,\"server_incarnation\":1,\"page_tokens\":true}\n",
    );
    let client = RemoteStorage::try_new(addr).unwrap();
    assert!(client.trial_lifecycle().is_none());
    handle.join().unwrap();
}

/// A current server wrapping a raw CRUD-only backend must not advertise or
/// emulate lifecycle operations.
#[test]
fn backend_without_lifecycle_capability_stays_none() {
    use atune_core::error::Result;
    use atune_core::id::{StudyId, TrialId};
    use atune_core::storage::{Cursor, ParamWrite, Scope, StateBlob, Storage, SyncPage};
    use atune_core::study::StudyConfig;
    use atune_core::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};

    struct CrudOnly(MemStorage);

    impl Storage for CrudOnly {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.0.create_study(cfg)
        }
        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.0.study_config(study)
        }
        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.0.create_trial(study, template)
        }
        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.0.try_transition(trial, from, to)
        }
        fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
            self.0.write_params(trial, batch)
        }
        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.0.report(trial, step, values)
        }
        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.0.set_values(trial, values)
        }
        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.0.set_error(trial, message)
        }
        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.0.heartbeat(trial, now_millis)
        }
        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.0.put_state(scope, blob)
        }
        fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
            self.0.get_state(scope)
        }
        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
            self.0.sync(study, cursor)
        }
        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.0.get_trial(trial)
        }
    }

    let client = RemoteStorage::try_new_embedded(Arc::new(CrudOnly(MemStorage::new()))).unwrap();
    assert!(client.trial_lifecycle().is_none());
    assert!(matches!(
        TrialLifecycleStorage::observe(&client, TrialId::new(1)),
        Err(atune_core::Error::Unsupported(_))
    ));
    assert!(matches!(
        atune_core::study::StudyLocator::new(&client).find_only(),
        Err(atune_core::Error::Unsupported(_))
    ));
}

/// A peer advertising a lifecycle grammar newer than this client is rejected
/// as typed incompatibility, rather than degrading to CRUD-only behavior.
#[test]
fn newer_lifecycle_version_is_typed_incompatible() {
    use atune_core::error::Error;

    let (addr, handle) = handshake_only_server(
        b"{\"atune_wire\":5,\"accepted\":true,\"server_incarnation\":1,\"page_tokens\":true,\"lifecycle\":{\"version\":99}}\n",
    );
    let error = RemoteStorage::try_new(addr).expect_err("newer lifecycle must fail closed");
    assert!(matches!(
        error,
        Error::Incompatible { param, .. } if param == "remote.lifecycle"
    ));
    handle.join().unwrap();
}

/// A fresh connection repeats capability negotiation after the first client
/// disconnects; lifecycle support is not a process-global one-shot state.
#[test]
fn reconnect_negotiates_lifecycle_again() {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        for _ in 0..2 {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let mut writer = stream;
            writer
                .write_all(b"{\"atune_wire\":5,\"accepted\":true,\"server_incarnation\":1,\"page_tokens\":true,\"lifecycle\":{\"version\":4}}\n")
                .unwrap();
            writer.flush().unwrap();
        }
    });

    let first = RemoteStorage::try_new(addr).unwrap();
    assert!(first.trial_lifecycle().is_some());
    drop(first);
    let second = RemoteStorage::try_new(addr).unwrap();
    assert!(second.trial_lifecycle().is_some());
    drop(second);
    handle.join().unwrap();
}

/// v5 validates the independent request identity as well as the transport
/// sequence. A response with a plausible sequence but a different request id
/// poisons the connection before its payload can be returned.
#[test]
fn a_wrong_v5_request_id_poisons_the_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let mut writer = stream;
        writer
            .write_all(
                b"{\"atune_wire\":5,\"accepted\":true,\"server_incarnation\":1,\"page_tokens\":true}\n",
            )
            .unwrap();
        writer.flush().unwrap();

        line.clear();
        reader.read_line(&mut line).unwrap();
        let frame = serde_json::from_str::<serde_json::Value>(&line).unwrap();
        let seq = frame["seq"].as_u64().unwrap();
        let request_id = frame["request_id"].as_u64().unwrap();
        let response = serde_json::json!({
            "seq": seq,
            "request_id": request_id + 1,
            "result": {"Err": {"Storage": "wrong request identity"}}
        });
        writer
            .write_all(serde_json::to_string(&response).unwrap().as_bytes())
            .unwrap();
        writer.write_all(b"\n").unwrap();
        writer.flush().unwrap();
    });

    let client = RemoteStorage::try_new(addr).expect("the handshake is valid");
    let first = client.study_config(StudyId::new(1));
    assert!(
        matches!(&first, Err(atune_core::Error::Storage(message)) if message.contains("identity mismatch")),
        "a wrong request id must be named before the payload is trusted: {first:?}"
    );
    let second = client.study_config(StudyId::new(1));
    assert!(
        matches!(&second, Err(atune_core::Error::Storage(message)) if message.contains("broken")),
        "the identity mismatch must poison the stream: {second:?}"
    );
    handle.join().unwrap();
}

/// FIX A: a framing error on a response poisons the connection, so a follow-up
/// call fails fast with a broken-connection error rather than ever returning a
/// *misaligned* read — some other response's body as this call's `Ok`.
///
/// A deliberately broken raw server completes the handshake, then answers the
/// first request with a **torn** frame (bytes, no terminating newline) and
/// closes. The client must (1) surface a clean error for that call and (2) never
/// touch the socket again, returning the same trial's data or a broken-connection
/// error — never a different call's data.
#[test]
fn a_framing_error_poisons_the_connection_and_never_returns_misaligned_data() {
    use atune::id::StudyId;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut writer = stream.try_clone().unwrap();
        let mut reader = BufReader::new(stream);

        // Handshake: read the ClientHello line, accept it.
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        writer
            .write_all(
                b"{\"atune_wire\":5,\"accepted\":true,\"server_incarnation\":1,\"page_tokens\":true}\n",
            )
            .unwrap();
        writer.flush().unwrap();

        // First request: read it, then answer with an *unterminated* frame and
        // drop the socket so the client hits EOF mid-frame — a framing error.
        line.clear();
        reader.read_line(&mut line).unwrap();
        writer
            .write_all(b"{\"seq\":1,\"request_id\":4294967296,\"result\":{\"Ok\":{\"StudyConfig\":")
            .unwrap();
        writer.flush().unwrap();
    });

    let client = RemoteStorage::try_new(addr).expect("handshake with the broken server");

    // The first call meets the torn frame: a clean error, not a hang or panic.
    let first = client.study_config(StudyId::new(1));
    first
        .as_ref()
        .expect_err("a torn response must be a clean error");

    // The second call must fail fast as broken — never a misaligned read.
    let err = client
        .study_config(StudyId::new(2))
        .expect_err("a poisoned connection must fail fast, not read a stale frame");
    assert!(
        err.to_string().contains("broken"),
        "the poisoned connection must report itself broken, got: {err}"
    );

    handle.join().unwrap();
}
