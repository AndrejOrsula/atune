use super::MemStorage;
use crate::clock::ManualClock;
use crate::error::Error;
use crate::id::{StudyId, TrialId};
use crate::space::{Assignment, Distribution, ParamValue};
use crate::storage::{
    AtomicImportStorage, Cursor, ImportBatch, ImportStudy, ParamWrite, Scope, StateBlob, Storage,
    SyncPage, conformance,
};
use crate::study::{Direction, StudyConfig};
use crate::trial::{TrialDelta, TrialState, TrialTemplate};
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn indexed_sync_matches_trial_scan_after_every_mutation() {
    let storage = MemStorage::new();
    let study = storage
        .create_study(StudyConfig::new("sequence-index"))
        .unwrap();
    let other = storage
        .create_study(StudyConfig::new("other-index"))
        .unwrap();
    storage.create_trial(other, None).unwrap();
    let mut ids = Vec::new();
    for _ in 0..17 {
        ids.push(storage.create_trial(study, None).unwrap().id);
    }
    for round in 0..3_u64 {
        for index in 0..17_usize {
            let id = ids[(index * 7) % 17];
            storage.heartbeat(id, round).unwrap();
            storage.report(id, round, &[0.5]).unwrap();
            if round == 2 {
                storage
                    .try_transition(id, TrialState::Waiting, TrialState::Running)
                    .unwrap();
                storage.set_values(id, &[0.25]).unwrap();
                storage
                    .try_transition(id, TrialState::Running, TrialState::Complete)
                    .unwrap();
            }
            let (expected, head) = {
                let guard = storage.read().unwrap();
                let entry = &guard.studies[&study];
                assert_eq!(entry.updates.len(), entry.trials.len());
                let mut scan: Vec<_> = guard
                    .trials
                    .values()
                    .filter(|trial| trial.study == study)
                    .map(|trial| TrialDelta::new(trial.seq, trial.trial.clone()))
                    .collect();
                scan.sort_unstable_by_key(|delta| delta.seq);
                (scan, entry.seq)
            };
            for raw_cursor in [0, head / 2, head, u64::MAX] {
                let cursor = Cursor::new(raw_cursor);
                let scan: Vec<_> = expected
                    .iter()
                    .filter(|delta| delta.seq > raw_cursor)
                    .collect();
                let SyncPage {
                    deltas: actual,
                    cursor: next,
                    ..
                } = storage.sync(study, cursor).unwrap();
                assert_eq!(next.get(), head.max(raw_cursor));
                assert_eq!(actual.len(), scan.len());
                assert!(
                    actual
                        .iter()
                        .zip(&scan)
                        .all(|(a, b)| a.seq == b.seq && a.trial == b.trial)
                );
                let page = storage.sync_limited(study, cursor, 2).unwrap();
                assert_eq!(page.more, scan.len() > 2);
                assert_eq!(page.deltas.len(), scan.len().min(2));
                assert!(
                    page.deltas
                        .iter()
                        .zip(&scan)
                        .all(|(a, b)| a.seq == b.seq && a.trial == b.trial)
                );
            }
        }
    }
}

// ---- the shared conformance battery ------------------------------------
//
// `MemStorage` is the oracle, so it runs every named check as its own
// `#[test]` through the very macro that out-of-tree backends use.
crate::storage_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);
crate::lifecycle_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);
crate::lifecycle_state_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);
crate::outbox_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);

/// Guards against the concurrency checks silently degrading to no-ops in
/// the build that is actually gated.
#[cfg(feature = "system")]
#[test]
fn the_gated_build_really_runs_the_concurrent_checks() {
    assert!(
        conformance::runs_concurrent_checks(),
        "the `system` build must exercise the racy invariants, not skip them"
    );
}

#[test]
fn the_aggregate_runner_is_green_too() {
    let factory = || Box::new(MemStorage::new()) as Box<dyn Storage>;
    conformance::run_all(&factory);
}

// ---- behaviour beyond the shared contract -------------------------------

fn storage_with_study() -> (MemStorage, StudyId) {
    let storage = MemStorage::new();
    let study = storage.create_study(StudyConfig::new("s")).unwrap();
    (storage, study)
}

#[test]
fn the_default_clock_is_frozen_at_zero() {
    let (storage, study) = storage_with_study();
    let trial = storage.create_trial(study, None).unwrap();
    assert_eq!(trial.created_at_millis, 0);
    assert!(
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Failed)
            .unwrap()
    );
    assert_eq!(
        storage.get_trial(trial.id).unwrap().finished_at_millis,
        Some(0)
    );
    assert_eq!(MemStorage::default().study_count().unwrap(), 0);
}

#[test]
fn an_injected_clock_stamps_creation_and_completion() {
    let clock = Arc::new(ManualClock::new(1_000));
    let storage = MemStorage::new_with_clock(Arc::<ManualClock>::clone(&clock));
    let study = storage.create_study(StudyConfig::new("s")).unwrap();

    let trial = storage.create_trial(study, None).unwrap();
    assert_eq!(trial.created_at_millis, 1_000);

    clock.advance(500);
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    storage.set_values(trial.id, &[1.0]).unwrap();
    // The heartbeat timestamp is the caller's, never the clock's.
    storage.heartbeat(trial.id, 7).unwrap();
    storage
        .try_transition(trial.id, TrialState::Running, TrialState::Complete)
        .unwrap();

    let frozen = storage.get_trial(trial.id).unwrap();
    assert_eq!(frozen.created_at_millis, 1_000);
    assert_eq!(frozen.finished_at_millis, Some(1_500));
    assert_eq!(frozen.heartbeat_millis, Some(7));
}

#[test]
fn counts_track_what_was_created() {
    let (storage, study) = storage_with_study();
    assert_eq!(storage.study_count().unwrap(), 1);
    assert_eq!(storage.trial_count().unwrap(), 0);
    storage.create_trial(study, None).unwrap();
    storage.create_trial(study, None).unwrap();
    assert_eq!(storage.trial_count().unwrap(), 2);
}

#[test]
fn a_template_preloads_fixed_parameters() {
    let (storage, study) = storage_with_study();
    let mut fixed = Assignment::new();
    fixed.insert("lr", ParamValue::F64(0.5));
    let record = storage
        .create_trial(study, Some(TrialTemplate::new_with_fixed_params(fixed)))
        .unwrap();

    let frozen = storage.get_trial(record.id).unwrap();
    assert_eq!(frozen.params.get("lr"), Some(&ParamValue::F64(0.5)));
    assert!(
        frozen.distributions.is_empty(),
        "a template carries no distributions"
    );

    assert_eq!(
        frozen.parent, None,
        "an enqueued trial is not a fork of anything"
    );

    // A fork's parent is persisted verbatim onto the snapshot.
    let mut mutation = Assignment::new();
    mutation.insert("lr", ParamValue::F64(0.25));
    let forked = storage
        .create_trial(
            study,
            Some(TrialTemplate::new_with_parent_and_mutation(
                record.id, mutation,
            )),
        )
        .unwrap();
    assert_eq!(forked.number.get(), 1);
    let child = storage.get_trial(forked.id).unwrap();
    assert_eq!(child.parent, Some(record.id));
    assert_eq!(child.params.get("lr"), Some(&ParamValue::F64(0.25)));

    // An unresolvable parent is recorded rather than validated: storage
    // never follows the link.
    let orphan = storage
        .create_trial(
            study,
            Some(TrialTemplate::new_with_parent_and_mutation(
                TrialId::new(u64::MAX),
                Assignment::new(),
            )),
        )
        .unwrap();
    assert_eq!(
        storage.get_trial(orphan.id).unwrap().parent,
        Some(TrialId::new(u64::MAX))
    );
}

/// The failure path the study loop walks: record the message, *then*
/// transition — a finished trial is immutable, so the other order would
/// lose the text.
#[test]
fn set_error_records_the_message_before_the_trial_is_failed() {
    let (storage, study) = storage_with_study();
    let trial = storage.create_trial(study, None).unwrap();
    assert_eq!(storage.get_trial(trial.id).unwrap().error, None);

    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    storage
        .set_error(trial.id, "objective panicked: /0")
        .unwrap();
    assert_eq!(
        storage.get_trial(trial.id).unwrap().error.as_deref(),
        Some("objective panicked: /0")
    );

    // A second call replaces rather than appends.
    storage.set_error(trial.id, "retry 2: OOM").unwrap();
    assert_eq!(
        storage.get_trial(trial.id).unwrap().error.as_deref(),
        Some("retry 2: OOM")
    );

    storage
        .try_transition(trial.id, TrialState::Running, TrialState::Failed)
        .unwrap();
    let failed = storage.get_trial(trial.id).unwrap();
    assert_eq!(failed.state, TrialState::Failed);
    assert_eq!(
        failed.error.as_deref(),
        Some("retry 2: OOM"),
        "a failed trial keeps its error text"
    );

    // …and is immutable afterwards, this method included.
    assert!(matches!(
        storage.set_error(trial.id, "too late").unwrap_err(),
        Error::Conflict(_)
    ));
    assert!(matches!(
        storage
            .set_error(TrialId::new(u64::MAX), "ghost")
            .unwrap_err(),
        Error::NotFound(_)
    ));
}

/// `create_study`'s `cfg.validate()?` is deliberate defence in depth, and
/// today it is unreachable: an invalid [`StudyConfig`] can be neither
/// built nor deserialized, so no caller can present one. This test asserts
/// exactly that — both routes are closed — rather than pretending to
/// exercise the gate.
#[test]
fn an_invalid_study_config_can_be_neither_built_nor_deserialized() {
    // Route 1: the builder. A directionless study cannot rank anything.
    assert!(matches!(
        StudyConfig::new("s").with_directions([]),
        Err(Error::InvalidSpace(_))
    ));
    assert!(matches!(
        StudyConfig::new("s")
            .with_metric_names(["only-one"])
            .and_then(|cfg| cfg.with_directions([Direction::Minimize, Direction::Maximize])),
        Err(Error::InvalidSpace(_))
    ));

    // Route 2: deserialization, which runs the same validation through a
    // `TryFrom` mirror rather than filling the fields directly.
    for raw in [
        r#"{"name":"s","directions":[],"seed":0,"space":null,"resource_unit":"Steps","metric_names":null}"#,
        r#"{"name":"s","directions":["Minimize"],"seed":0,"space":null,"resource_unit":"Steps","metric_names":["a","b"]}"#,
    ] {
        match serde_json::from_str::<StudyConfig>(raw) {
            Err(_) => {}
            Ok(_) => panic!("deserialization must validate: {raw}"),
        }
    }

    // And a *valid* deserialized configuration is accepted, so the gate is
    // not rejecting everything either.
    let good: StudyConfig = serde_json::from_str(
            r#"{"name":"s","directions":["Minimize"],"seed":0,"space":null,"resource_unit":"Steps","metric_names":null}"#,
        )
        .unwrap();
    MemStorage::new()
        .create_study(good)
        .expect("valid study is created");
    assert_eq!(storage_with_study().0.study_count().unwrap(), 1);
}

#[test]
fn two_studies_do_not_share_names_ids_or_numbering() {
    let storage = MemStorage::new();
    let a = storage.create_study(StudyConfig::new("same")).unwrap();
    let b = storage.create_study(StudyConfig::new("same")).unwrap();
    assert_ne!(a, b, "duplicate names are allowed, duplicate ids are not");
    assert_eq!(storage.create_trial(a, None).unwrap().number.get(), 0);
    assert_eq!(storage.create_trial(b, None).unwrap().number.get(), 0);
    assert_eq!(storage.create_trial(a, None).unwrap().number.get(), 1);
}

fn import_studies(names: &[&str]) -> ImportBatch {
    ImportBatch {
        studies: names
            .iter()
            .map(|name| ImportStudy {
                config: StudyConfig::new(*name),
                user_attrs: BTreeMap::default(),
            })
            .collect(),
        trials: Vec::new(),
    }
}

#[test]
fn atomic_import_keeps_empty_destination_allocator_on_first_study_overflow() {
    let storage = MemStorage::new();
    {
        let mut inner = storage.inner.write().unwrap();
        inner.next_study = u64::MAX;
    }

    let error = storage
        .import_batch(&import_studies(&["first"]))
        .unwrap_err();
    assert!(
        matches!(error, Error::Storage(reason) if reason.contains("study id counter overflowed"))
    );
    let inner = storage.inner.read().unwrap();
    assert_eq!(inner.next_study, u64::MAX);
    assert!(inner.studies.is_empty());
    assert!(inner.trials.is_empty());
}

#[test]
fn atomic_import_keeps_existing_data_and_allocator_on_later_study_overflow() {
    let storage = MemStorage::new();
    let existing = storage.create_study(StudyConfig::new("existing")).unwrap();
    storage
        .set_study_user_attr(existing, "retained", serde_json::json!("yes"))
        .unwrap();
    let trial = storage.create_trial(existing, None).unwrap();
    let before_trial = storage.get_trial(trial.id).unwrap();

    {
        let mut inner = storage.inner.write().unwrap();
        inner.next_study = u64::MAX - 1;
    }
    let error = storage
        .import_batch(&import_studies(&["first", "second"]))
        .unwrap_err();
    assert!(
        matches!(error, Error::Storage(reason) if reason.contains("study id counter overflowed"))
    );

    let inner = storage.inner.read().unwrap();
    assert_eq!(inner.next_study, u64::MAX - 1);
    assert_eq!(inner.studies.len(), 1);
    assert_eq!(inner.trials.len(), 1);
    drop(inner);
    assert_eq!(storage.study_config(existing).unwrap().name(), "existing");
    assert_eq!(
        storage.study_user_attrs(existing).unwrap()["retained"],
        serde_json::json!("yes")
    );
    assert_eq!(storage.get_trial(trial.id).unwrap(), before_trial);
}

/// Beyond the shared contract: a value that its own distribution does not
/// contain is rejected, and nothing is written.
#[test]
fn write_params_rejects_values_outside_their_distribution() {
    let (storage, study) = storage_with_study();
    let trial = storage.create_trial(study, None).unwrap();
    let err = storage
        .write_params(
            trial.id,
            &[ParamWrite {
                name: "lr".into(),
                distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                value: ParamValue::F64(9.0),
            }],
        )
        .unwrap_err();
    assert!(matches!(err, Error::OutOfRange { .. }), "got {err:?}");
    assert!(storage.get_trial(trial.id).unwrap().params.is_empty());

    // …as is a value of the wrong kind.
    let err = storage
        .write_params(
            trial.id,
            &[ParamWrite {
                name: "lr".into(),
                distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                value: ParamValue::I64(0),
            }],
        )
        .unwrap_err();
    assert!(matches!(err, Error::OutOfRange { .. }), "got {err:?}");
}

#[test]
fn write_params_rejects_a_malformed_distribution() {
    let (storage, study) = storage_with_study();
    let trial = storage.create_trial(study, None).unwrap();
    let malformed = Distribution::Float {
        low: 1.0,
        high: 0.0,
        log: false,
        step: None,
    };
    let err = storage
        .write_params(
            trial.id,
            &[ParamWrite {
                name: "x".into(),
                distribution: malformed,
                value: ParamValue::F64(0.5),
            }],
        )
        .unwrap_err();
    assert!(matches!(err, Error::InvalidSpace(_)), "got {err:?}");
}

#[test]
fn a_repeated_name_inside_one_batch_uses_the_last_value() {
    let (storage, study) = storage_with_study();
    let trial = storage.create_trial(study, None).unwrap();
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    storage
        .write_params(
            trial.id,
            &[
                ParamWrite {
                    name: "lr".into(),
                    distribution: dist.clone(),
                    value: ParamValue::F64(0.1),
                },
                ParamWrite {
                    name: "lr".into(),
                    distribution: dist,
                    value: ParamValue::F64(0.9),
                },
            ],
        )
        .unwrap();
    assert_eq!(
        storage.get_trial(trial.id).unwrap().params.get("lr"),
        Some(&ParamValue::F64(0.9))
    );
}

#[test]
fn the_compatibility_gate_also_fires_inside_one_batch() {
    let (storage, study) = storage_with_study();
    let trial = storage.create_trial(study, None).unwrap();
    let err = storage
        .write_params(
            trial.id,
            &[
                ParamWrite {
                    name: "opt".into(),
                    distribution: Distribution::try_new_with_categorical_labels(["a", "b"])
                        .unwrap(),
                    value: ParamValue::Cat(0),
                },
                ParamWrite {
                    name: "opt".into(),
                    distribution: Distribution::try_new_with_categorical_labels(["a", "b", "c"])
                        .unwrap(),
                    value: ParamValue::Cat(0),
                },
            ],
        )
        .unwrap_err();
    assert!(matches!(err, Error::Incompatible { .. }), "got {err:?}");
    assert!(storage.get_trial(trial.id).unwrap().params.is_empty());
}

#[test]
fn set_values_rejects_the_wrong_number_of_objectives() {
    let storage = MemStorage::new();
    let study = storage
        .create_study(
            StudyConfig::new("multi")
                .with_directions([Direction::Minimize, Direction::Maximize])
                .unwrap(),
        )
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    assert!(matches!(
        storage.set_values(trial.id, &[1.0]).unwrap_err(),
        Error::Conflict(_)
    ));
    storage.set_values(trial.id, &[1.0, 2.0]).unwrap();
    assert_eq!(
        storage.get_trial(trial.id).unwrap().values,
        Some(vec![1.0, 2.0])
    );
}

#[test]
fn a_self_transition_is_rejected_as_illegal() {
    let (storage, study) = storage_with_study();
    let trial = storage.create_trial(study, None).unwrap();
    let err = storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Waiting)
        .unwrap_err();
    assert!(matches!(err, Error::Conflict(_)), "got {err:?}");
}

#[test]
fn state_is_scoped_to_its_owner_and_survives_unrelated_writes() {
    let (storage, study) = storage_with_study();
    let trial = storage.create_trial(study, None).unwrap();

    storage
        .put_state(
            Scope::Sampler(study),
            StateBlob::new("tpe", 1, serde_json::json!(1)),
        )
        .unwrap();
    storage
        .put_state(
            Scope::Trial(trial.id),
            StateBlob::new("ckpt", 1, serde_json::json!("p")),
        )
        .unwrap();

    assert!(
        storage
            .get_state(&Scope::Sampler(study))
            .unwrap()
            .unwrap()
            .is("tpe", 1)
    );
    assert!(
        storage
            .get_state(&Scope::Scheduler(study))
            .unwrap()
            .is_none(),
        "a sibling scope must not observe it"
    );

    // State writes are not trial changes, so they produce no delta.
    let SyncPage { cursor, .. } = storage.sync(study, Cursor::BEGIN).unwrap();
    storage
        .put_state(
            Scope::Study(study),
            StateBlob::new("u", 1, serde_json::json!(0)),
        )
        .unwrap();
    let SyncPage {
        deltas,
        cursor: after,
        ..
    } = storage.sync(study, cursor).unwrap();
    assert_eq!(deltas, [] as [TrialDelta; 0]);
    assert_eq!(after, cursor);
}

#[test]
fn state_for_an_unknown_owner_is_not_found_on_write_and_none_on_read() {
    let storage = MemStorage::new();
    let ghost = StudyId::new(u64::MAX);
    assert!(matches!(
        storage
            .put_state(
                Scope::Study(ghost),
                StateBlob::new("k", 1, serde_json::json!(0))
            )
            .unwrap_err(),
        Error::NotFound(_)
    ));
    assert!(matches!(
        storage
            .put_state(
                Scope::Trial(TrialId::new(u64::MAX)),
                StateBlob::new("k", 1, serde_json::json!(0))
            )
            .unwrap_err(),
        Error::NotFound(_)
    ));
    assert!(storage.get_state(&Scope::Study(ghost)).unwrap().is_none());
}

#[test]
fn the_trait_object_is_usable_and_shareable() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let study = storage.create_study(StudyConfig::new("s")).unwrap();
    let clone = Arc::clone(&storage);
    assert_eq!(clone.study_config(study).unwrap().name(), "s");
}

/// The lifecycle write paths: clock stamps, the per-study `seen` gate, and
/// the study-keyed outbox index.
mod lifecycle_paths {
    use super::super::MemStorage;
    use crate::attrs::UserAttrs;
    use crate::clock::ManualClock;
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::space::{Distribution, ParamValue};
    use crate::storage::lifecycle::ParamWrite;
    use crate::storage::{
        AbandonRequest, AtomicImportStorage, ClaimRequest, ClaimTarget, Cursor,
        DEFAULT_OUTBOX_PAGE_MAX_BYTES, FailStaleRequest, FencedMutation, FencedMutationRequest,
        ImportBatch, ImportOutcome, ImportStudy, ImportTrial, OutboxKey, OutboxPageRequest,
        ReservationOutcome, ReserveAndCreateRequest, SnapshotRequest, Storage, TerminalOutcome,
        TerminalRequest, TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
    };
    use crate::study::StudyConfig;
    use crate::trial::TrialState;
    use std::sync::Arc;

    fn reserve(storage: &MemStorage, study: StudyId) -> TrialReservation {
        match storage
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
            .unwrap()
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("an unbounded study is never exhausted"),
        }
    }

    fn claim(
        storage: &MemStorage,
        reservation: TrialReservation,
        worker: u64,
        params: Vec<ParamWrite>,
    ) -> TrialOwnerToken {
        storage
            .claim(
                ClaimRequest::new(
                    ClaimTarget::Reservation(reservation),
                    WorkerId::new(worker),
                    1,
                )
                .with_params(params),
            )
            .unwrap()
    }

    /// Reserves, claims and completes one trial, leaving one outbox.
    fn finish(storage: &MemStorage, study: StudyId) -> TrialId {
        let reservation = reserve(storage, study);
        let token = claim(storage, reservation, 1, Vec::new());
        storage
            .terminal(TerminalRequest::new(
                token,
                TerminalOutcome::Complete(vec![0.5]),
            ))
            .unwrap();
        reservation.trial_id()
    }

    fn float_x() -> ParamWrite {
        ParamWrite {
            name: "x".to_owned(),
            distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            value: ParamValue::F64(0.5),
        }
    }

    fn int_x() -> ParamWrite {
        ParamWrite {
            name: "x".to_owned(),
            distribution: Distribution::try_new_with_int(0, 9).unwrap(),
            value: ParamValue::I64(3),
        }
    }

    /// The keys a full scan attributes to `study`, in key order.
    fn scanned_keys(storage: &MemStorage, study: StudyId) -> Vec<OutboxKey> {
        let guard = storage.read().unwrap();
        guard
            .outboxes
            .values()
            .filter(|record| guard.trials[&record.key.trial_id()].study == study)
            .map(|record| record.key)
            .collect()
    }

    /// Asserts the study index lists exactly what a full scan finds.
    fn assert_index_matches_a_scan(storage: &MemStorage) {
        let studies: Vec<StudyId> = storage.read().unwrap().studies.keys().copied().collect();
        for study in studies {
            let indexed: Vec<OutboxKey> = storage
                .read()
                .unwrap()
                .outboxes
                .of_study(study)
                .map(|(key, _)| *key)
                .collect();
            assert_eq!(indexed, scanned_keys(storage, study), "{study}");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one scripted multi-study lifecycle, asserted end to end"
    )]
    fn lifecycle_stamps_and_the_param_gate_are_unchanged_across_studies() {
        let clock = Arc::new(ManualClock::new(1_000));
        let storage = MemStorage::new_with_clock(Arc::<ManualClock>::clone(&clock));
        let a = storage.create_study(StudyConfig::new("a")).unwrap();
        let b = storage.create_study(StudyConfig::new("b")).unwrap();

        // The claim fixes `x` as a float in `a`; `b` keeps its own record
        // of first distributions and may make `x` an integer.
        let in_a = reserve(&storage, a);
        let token_a = claim(&storage, in_a, 1, vec![float_x()]);
        let in_b = reserve(&storage, b);
        let token_b = claim(&storage, in_b, 2, Vec::new());
        storage
            .fenced_mutate(FencedMutationRequest::new(
                token_b,
                FencedMutation::WriteParams(vec![int_x()]),
            ))
            .unwrap();

        // Inside one study the gate still refuses, and the refusal writes
        // nothing: not the trial, not the study's feed.
        let before = storage.sync(a, Cursor::BEGIN).unwrap();
        assert!(matches!(
            storage.fenced_mutate(FencedMutationRequest::new(
                token_a,
                FencedMutation::WriteParams(vec![int_x()]),
            )),
            Err(Error::Incompatible { .. })
        ));
        assert_eq!(storage.sync(a, Cursor::BEGIN).unwrap(), before);
        let y = ParamWrite {
            name: "y".to_owned(),
            distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            value: ParamValue::F64(0.25),
        };
        storage
            .fenced_mutate(FencedMutationRequest::new(
                token_a,
                FencedMutation::WriteParams(vec![y]),
            ))
            .unwrap();
        {
            let guard = storage.read().unwrap();
            let seen_a: Vec<&str> = guard.studies[&a].seen.keys().map(String::as_str).collect();
            assert_eq!(seen_a, ["x", "y"]);
            assert!(matches!(
                guard.studies[&a].seen["x"],
                Distribution::Float { .. }
            ));
            assert!(matches!(
                guard.studies[&b].seen["x"],
                Distribution::Int { .. }
            ));
        }

        // Every finishing write stamps the clock as of its call.
        clock.advance(10);
        storage
            .terminal(TerminalRequest::new(
                token_a,
                TerminalOutcome::Complete(vec![0.5]),
            ))
            .unwrap();
        clock.advance(10);
        let spare = reserve(&storage, b);
        assert!(
            storage
                .abandon(AbandonRequest::new(spare, "unused"))
                .unwrap()
        );
        clock.advance(10);
        let observation = storage.observe(in_b.trial_id()).unwrap();
        assert!(
            storage
                .fail_stale(FailStaleRequest::new(observation, 100, 1, "stale"))
                .unwrap()
        );

        let done = storage.get_trial(in_a.trial_id()).unwrap();
        assert_eq!(
            (done.state, done.values.as_deref(), done.finished_at_millis),
            (TrialState::Complete, Some(&[0.5][..]), Some(1_010))
        );
        assert_eq!(done.params.len(), 2);
        let abandoned = storage.get_trial(spare.trial_id()).unwrap();
        assert_eq!(
            (
                abandoned.state,
                abandoned.error.as_deref(),
                abandoned.created_at_millis,
                abandoned.finished_at_millis
            ),
            (TrialState::Failed, Some("unused"), 1_020, Some(1_020))
        );
        let stale = storage.get_trial(in_b.trial_id()).unwrap();
        assert_eq!(
            (
                stale.state,
                stale.error.as_deref(),
                stale.finished_at_millis
            ),
            (TrialState::Failed, Some("stale"), Some(1_030))
        );

        // Both outbox-writing finishes landed under their own study.
        let outbox_of = |study| {
            storage
                .read_snapshot(&SnapshotRequest::new(study).with_outbox())
                .unwrap()
                .outboxes()
                .iter()
                .map(|record| record.key.trial_id())
                .collect::<Vec<_>>()
        };
        assert_eq!(outbox_of(a), [in_a.trial_id()]);
        assert_eq!(outbox_of(b), [in_b.trial_id()]);
        assert_index_matches_a_scan(&storage);
    }

    #[test]
    fn a_study_outbox_lookup_visits_only_that_study() {
        let storage = MemStorage::new();
        let busy = storage.create_study(StudyConfig::new("busy")).unwrap();
        let quiet = storage.create_study(StudyConfig::new("quiet")).unwrap();
        // Interleave the studies so their keys alternate in backend order.
        let mut expected = Vec::new();
        for round in 0..40 {
            finish(&storage, busy);
            if round % 20 == 0 {
                expected.push(finish(&storage, quiet));
            }
        }
        assert_eq!(storage.list_outbox().unwrap().len(), 42);
        assert_index_matches_a_scan(&storage);

        super::super::take_outbox_visits();
        let snapshot = storage
            .read_snapshot(&SnapshotRequest::new(quiet).with_outbox())
            .unwrap();
        let listed: Vec<TrialId> = snapshot
            .outboxes()
            .iter()
            .map(|record| record.key.trial_id())
            .collect();
        assert_eq!(listed, expected);
        assert_eq!(
            super::super::take_outbox_visits(),
            2,
            "a snapshot of one study must not walk another study's outbox"
        );

        let page = storage
            .list_outbox_page(OutboxPageRequest::new_with_defaults(quiet))
            .unwrap();
        let paged: Vec<TrialId> = page
            .items
            .iter()
            .map(|item| item.record.key.trial_id())
            .collect();
        assert_eq!(paged, expected);
        assert!(!page.more);
        assert_eq!(
            super::super::take_outbox_visits(),
            2,
            "an outbox page of one study must not walk another study's outbox"
        );
    }

    /// Paging through a study's outboxes one record at a time visits a
    /// bounded number of records per page, not every outbox of the study, so
    /// a full traversal is linear rather than quadratic.
    #[test]
    fn a_full_outbox_traversal_visits_each_record_a_bounded_number_of_times() {
        const RECORDS: usize = 32;
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("paged")).unwrap();
        let other = storage.create_study(StudyConfig::new("other")).unwrap();
        let running = reserve(&storage, study);
        let mut expected = Vec::new();
        for round in 0..RECORDS {
            expected.push(finish(&storage, study));
            finish(&storage, other);
            if round == 3 {
                claim(&storage, running, 2, Vec::new());
            }
        }

        super::super::take_outbox_visits();
        let mut seen = Vec::new();
        let mut after = None;
        loop {
            let mut request = OutboxPageRequest::new(study, 1, DEFAULT_OUTBOX_PAGE_MAX_BYTES);
            if let Some(cursor) = after {
                request = request.with_after(cursor);
            }
            let page = storage.list_outbox_page(request).unwrap();
            seen.extend(page.items.iter().map(|item| item.record.key.trial_id()));
            if !page.more {
                break;
            }
            after = page.next;
        }
        let visits = super::super::take_outbox_visits();

        assert_eq!(seen, expected);
        assert!(
            visits <= 4 * RECORDS,
            "{visits} outbox visits to page {RECORDS} records"
        );
    }

    #[test]
    fn the_outbox_index_survives_an_atomic_import() {
        let storage = MemStorage::new();
        let local = storage.create_study(StudyConfig::new("local")).unwrap();
        finish(&storage, local);
        let trial = |outcome| ImportTrial {
            study: 0,
            params: Vec::new(),
            intermediates: Vec::new(),
            user_attrs: UserAttrs::default(),
            constraints: None,
            outcome,
        };
        let batch = ImportBatch {
            studies: vec![ImportStudy {
                config: StudyConfig::new("imported"),
                user_attrs: UserAttrs::default(),
            }],
            trials: vec![
                trial(ImportOutcome::Complete(vec![0.5])),
                trial(ImportOutcome::Failed("boom".into())),
                trial(ImportOutcome::Pruned(None)),
            ],
        };
        let result = storage.import_batch(&batch).unwrap();
        let imported = result.study_ids[0];
        assert_index_matches_a_scan(&storage);
        super::super::take_outbox_visits();
        let snapshot = storage
            .read_snapshot(&SnapshotRequest::new(imported).with_outbox())
            .unwrap();
        assert_eq!(snapshot.outboxes().len(), 3);
        assert_eq!(super::super::take_outbox_visits(), 3);
        assert_eq!(scanned_keys(&storage, local).len(), 1);
    }
}
