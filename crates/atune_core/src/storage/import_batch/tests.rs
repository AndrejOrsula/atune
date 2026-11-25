use crate::attrs::UserAttrs;
use crate::error::Error;
use crate::id::{StudyId, TrialId};
use crate::pareto;
use crate::space::{Distribution, ParamValue};
use crate::storage::{
    AtomicImportStorage, ImportBatch, ImportOutcome, ImportStudy, ImportTrial, ImportTrialOutcome,
    MemStorage, ParamWrite, Storage,
};
use crate::study::StudyConfig;
use crate::trial::{Intermediate, TrialState};

fn batch() -> ImportBatch {
    ImportBatch {
        studies: vec![ImportStudy {
            config: StudyConfig::new("import"),
            user_attrs: UserAttrs::from([(String::from("source"), serde_json::json!(true))]),
        }],
        trials: vec![ImportTrial {
            study: 0,
            params: vec![ParamWrite {
                name: String::from("x"),
                distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                value: ParamValue::F64(0.5),
            }],
            intermediates: vec![Intermediate {
                step: 2,
                values: vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
            }],
            user_attrs: UserAttrs::from([(String::from("note"), serde_json::json!("ok"))]),
            constraints: Some(vec![-1.0]),
            outcome: ImportOutcome::Complete(vec![f64::NEG_INFINITY]),
        }],
    }
}

#[test]
fn dto_json_preserves_nonfinite_values() {
    let encoded = serde_json::to_string(&batch()).unwrap();
    assert!(encoded.contains("NaN"));
    assert!(encoded.contains("Infinity"));
    let decoded: ImportBatch = serde_json::from_str(&encoded).unwrap();
    let ImportOutcome::Complete(values) = &decoded.trials[0].outcome else {
        panic!("wrong outcome")
    };
    assert!(values[0].is_infinite() && values[0].is_sign_negative());
    assert!(decoded.trials[0].intermediates[0].values[0].is_nan());
}

#[test]
fn import_trial_intermediates_keep_the_step_values_tuple_shape() {
    let mut finite = batch();
    finite.trials[0].intermediates = vec![
        Intermediate {
            step: 2,
            values: vec![0.5, 1.0],
        },
        Intermediate {
            step: 3,
            values: Vec::new(),
        },
    ];

    let encoded = serde_json::to_value(&finite).unwrap();

    assert_eq!(
        encoded["trials"][0]["intermediates"],
        serde_json::json!([[2, [0.5, 1.0]], [3, []]])
    );
    let decoded: ImportBatch = serde_json::from_value(encoded).unwrap();
    assert_eq!(
        decoded.trials[0].intermediates,
        finite.trials[0].intermediates
    );
}

#[test]
fn param_write_keeps_the_legacy_three_element_tuple_shape() {
    let write = ParamWrite {
        name: String::from("x"),
        distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        value: ParamValue::F64(0.5),
    };
    let legacy = serde_json::json!([
        "x",
        {"Float": {"low": 0.0, "high": 1.0, "log": false, "step": null}},
        {"F64": 0.5}
    ]);

    assert_eq!(serde_json::to_value(&write).unwrap(), legacy);
    assert_eq!(serde_json::from_value::<ParamWrite>(legacy).unwrap(), write);
}

#[test]
fn mem_publication_returns_ordered_ids_and_trials() {
    let storage = MemStorage::new();
    let result = storage.import_batch(&batch()).unwrap();
    assert_eq!(result.study_ids, vec![StudyId::new(0)]);
    assert_eq!(result.outcomes, vec![ImportTrialOutcome::Committed]);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.number.get(), 0);
    assert_eq!(trial.state, TrialState::Complete);
    assert!(trial.values.unwrap()[0].is_infinite());
    assert_eq!(
        storage.study_user_attrs(StudyId::new(0)).unwrap()["source"],
        serde_json::json!(true)
    );
    assert!(
        storage
            .get_state(&pareto::constraint_scope(StudyId::new(0), TrialId::new(0)))
            .unwrap()
            .is_some()
    );
    assert_eq!(storage.trial_count().unwrap(), 1);
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().id,
        TrialId::new(0)
    );
}

#[test]
fn late_batch_conflict_leaves_existing_destination_unchanged() {
    let storage = MemStorage::new();
    let mut existing = batch();
    existing.studies[0].config = StudyConfig::new("existing");
    existing.trials[0].intermediates = vec![Intermediate {
        step: 1,
        values: vec![0.25],
    }];
    existing.trials[0].outcome = ImportOutcome::Complete(vec![0.25]);
    storage.import_batch(&existing).unwrap();
    let before = serde_json::to_string(&storage.get_trial(TrialId::new(0)).unwrap()).unwrap();
    let before_constraints = storage
        .get_state(&pareto::constraint_scope(StudyId::new(0), TrialId::new(0)))
        .unwrap();
    let before_attrs = storage.study_user_attrs(StudyId::new(0)).unwrap();

    let mut incoming = batch();
    incoming.trials.push(ImportTrial {
        study: 0,
        params: Vec::new(),
        intermediates: Vec::new(),
        user_attrs: UserAttrs::new(),
        constraints: Some(vec![-1.0, 0.0]),
        outcome: ImportOutcome::Complete(vec![2.0]),
    });
    let error = storage.import_batch(&incoming).unwrap_err();
    assert!(matches!(error, Error::Conflict(_)));
    assert_eq!(storage.study_count().unwrap(), 1);
    assert_eq!(storage.trial_count().unwrap(), 1);
    assert_eq!(
        serde_json::to_string(&storage.get_trial(TrialId::new(0)).unwrap()).unwrap(),
        before
    );
    assert_eq!(
        storage.study_config(StudyId::new(0)).unwrap().name(),
        "existing"
    );
    assert_eq!(
        storage
            .get_state(&pareto::constraint_scope(StudyId::new(0), TrialId::new(0)))
            .unwrap(),
        before_constraints
    );
    assert_eq!(
        storage.study_user_attrs(StudyId::new(0)).unwrap(),
        before_attrs
    );
    let _ = storage
        .study_config(StudyId::new(1))
        .expect_err("failed import leaves no destination study");

    // Failed shadow work must not consume destination ids or numbering.
    let result = storage.import_batch(&batch()).unwrap();
    assert_eq!(result.study_ids, vec![StudyId::new(1)]);
    let trial = storage.get_trial(TrialId::new(1)).unwrap();
    assert_eq!(trial.study, StudyId::new(1));
    assert_eq!(trial.number.get(), 0);
}

#[test]
fn mem_import_preserves_raw_duplicate_name_semantics() {
    // Raw MemStorage creation allows duplicate names; uniqueness belongs
    // to the catalog API. Atomic import must not silently tighten that
    // existing backend contract.
    for duplicate_index in [0, 1] {
        let storage = MemStorage::new();
        let existing = storage.create_study(StudyConfig::new("existing")).unwrap();
        storage
            .set_study_user_attr(existing, "retained", serde_json::json!("original"))
            .unwrap();
        let mut incoming = ImportBatch {
            studies: vec![
                ImportStudy {
                    config: StudyConfig::new("first"),
                    user_attrs: UserAttrs::new(),
                },
                ImportStudy {
                    config: StudyConfig::new("second"),
                    user_attrs: UserAttrs::new(),
                },
            ],
            trials: Vec::new(),
        };
        incoming.studies[duplicate_index].config = StudyConfig::new("existing");
        let result = storage.import_batch(&incoming).unwrap();
        assert_eq!(result.study_ids, vec![StudyId::new(1), StudyId::new(2)]);
        assert_eq!(storage.study_count().unwrap(), 3);
        assert_eq!(storage.trial_count().unwrap(), 0);
        assert_eq!(
            storage.study_user_attrs(existing).unwrap()["retained"],
            serde_json::json!("original")
        );
        assert_eq!(
            storage.create_study(StudyConfig::new("after")).unwrap(),
            StudyId::new(3)
        );
    }
}

#[test]
fn incompatible_trial_is_reported_as_a_safe_skip() {
    let mut batch = batch();
    batch.trials.push(ImportTrial {
        study: 0,
        params: vec![ParamWrite {
            name: String::from("x"),
            distribution: Distribution::try_new_with_int(0, 1).unwrap(),
            value: ParamValue::I64(1),
        }],
        intermediates: Vec::new(),
        user_attrs: UserAttrs::new(),
        constraints: None,
        outcome: ImportOutcome::Complete(vec![2.0]),
    });
    let storage = MemStorage::new();
    let result = storage.import_batch(&batch).unwrap();
    let [_, incompatible] = result.outcomes.as_slice() else {
        panic!(
            "expected `result.outcomes` to have length 2, got {}",
            result.outcomes.len()
        );
    };
    assert!(matches!(
        incompatible,
        ImportTrialOutcome::Incompatible { .. }
    ));
    assert_eq!(storage.trial_count().unwrap(), 2);
    assert_eq!(
        storage.get_trial(TrialId::new(1)).unwrap().state,
        TrialState::Failed
    );
}

#[test]
fn pruned_outcomes_keep_legacy_json_bytes() {
    use crate::storage::TerminalOutcome;
    for values in [None, Some(vec![0.7]), Some(vec![f64::NAN, f64::INFINITY])] {
        assert_eq!(
            serde_json::to_vec(&ImportOutcome::Pruned(values.clone())).unwrap(),
            br#""Pruned""#
        );
        assert_eq!(
            serde_json::to_vec(&TerminalOutcome::Pruned(values)).unwrap(),
            br#""Pruned""#
        );
    }
    assert_eq!(
        serde_json::from_slice::<ImportOutcome>(br#""Pruned""#).unwrap(),
        ImportOutcome::Pruned(None)
    );
    assert_eq!(
        serde_json::from_slice::<TerminalOutcome>(br#""Pruned""#).unwrap(),
        TerminalOutcome::Pruned(None)
    );
    assert_eq!(
        serde_json::to_vec(&ImportOutcome::Complete(vec![0.7])).unwrap(),
        br#"{"Complete":[0.7]}"#
    );
    assert_eq!(
        serde_json::to_vec(&TerminalOutcome::Complete(vec![0.7])).unwrap(),
        br#"{"Complete":[0.7]}"#
    );
    assert_eq!(
        serde_json::to_vec(&ImportOutcome::Complete(vec![
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY
        ]))
        .unwrap(),
        br#"{"Complete":["NaN","Infinity","-Infinity"]}"#
    );
    assert_eq!(
        serde_json::to_vec(&ImportOutcome::Failed("reason".into())).unwrap(),
        br#"{"Failed":"reason"}"#
    );
    assert_eq!(
        serde_json::to_vec(&ImportOutcome::Unfinished).unwrap(),
        br#""Unfinished""#
    );
    assert_eq!(
        serde_json::to_vec(&TerminalOutcome::Failed("reason".into())).unwrap(),
        br#"{"Failed":"reason"}"#
    );
}

#[test]
fn pruned_batch_values_are_arity_checked_before_publication() {
    for values in [vec![], vec![0.1, 0.2]] {
        let storage = MemStorage::new();
        let mut batch = batch();
        batch.trials[0].outcome = ImportOutcome::Pruned(Some(values));
        assert!(matches!(
            storage.import_batch(&batch),
            Err(Error::Conflict(_))
        ));
        assert_eq!(storage.study_count().unwrap(), 0);
        assert_eq!(storage.trial_count().unwrap(), 0);
    }
}

#[test]
fn pruned_terminal_values_are_arity_checked_before_mutation() {
    use crate::id::WorkerId;
    use crate::storage::{
        ClaimRequest, ClaimTarget, MemStorage, ReservationOutcome, ReserveAndCreateRequest,
        TerminalOutcome, TerminalRequest, TrialLifecycleStorage,
    };
    let storage = MemStorage::new();
    let study = storage
        .create_study(StudyConfig::new("pruned-terminal"))
        .unwrap();
    let ReservationOutcome::Created(reservation) = storage
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    else {
        panic!("unbounded reservation")
    };
    let token = storage
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(0),
            0,
        ))
        .unwrap();
    for values in [vec![], vec![0.1, 0.2]] {
        let before = storage.get_trial(token.trial_id()).unwrap();
        assert!(matches!(
            storage.terminal(TerminalRequest::new(
                token,
                TerminalOutcome::Pruned(Some(values))
            )),
            Err(Error::Conflict(_))
        ));
        assert_eq!(storage.get_trial(token.trial_id()).unwrap(), before);
        assert_eq!(storage.list_outbox().unwrap().len(), 0);
    }
    storage
        .terminal(TerminalRequest::new(
            token,
            TerminalOutcome::Pruned(Some(vec![0.7])),
        ))
        .unwrap();
    let trial = storage.get_trial(token.trial_id()).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.values, Some(vec![0.7]));
    assert_eq!(
        storage.list_outbox().unwrap()[0].terminal,
        TerminalOutcome::Pruned(Some(vec![0.7]))
    );
}

/// A trial naming a study the batch does not stage is refused, with its
/// index, before any study is created.
#[test]
fn unknown_study_index_aborts_before_any_destination_creation() {
    let storage = MemStorage::new();
    let mut batch = batch();
    batch.trials[0].study = 1;
    let error = storage.import_batch(&batch).unwrap_err();
    assert!(
        matches!(&error, Error::Conflict(reason)
            if reason == "import trial 0 references unknown study index 1"),
        "{error}"
    );
    assert_eq!(storage.study_count().unwrap(), 0);
    assert_eq!(storage.trial_count().unwrap(), 0);
}

/// A reserved attribute key is refused before mutation, and the refusal
/// names the study or trial that carried it.
#[test]
fn reserved_attr_keys_name_their_owner_and_abort_before_mutation() {
    let reserved = || UserAttrs::from([(String::from("atune:x"), serde_json::json!(1))]);
    let mut on_study = batch();
    on_study.studies[0].user_attrs = reserved();
    let mut on_trial = batch();
    on_trial.trials[0].user_attrs = reserved();
    for (batch, owner) in [(on_study, "study 0: "), (on_trial, "trial 0: ")] {
        let storage = MemStorage::new();
        let error = storage.import_batch(&batch).unwrap_err();
        assert!(
            matches!(&error, Error::Conflict(reason)
                if reason.starts_with(owner) && reason.contains("`atune:x`")),
            "{error}"
        );
        assert_eq!(storage.study_count().unwrap(), 0);
    }
}

/// Import has no callbacks or effects, so each imported terminal trial's
/// outbox is already `Done`: no recovery work is left behind.
#[test]
fn imported_terminal_trials_leave_only_done_outboxes() {
    use crate::storage::{OutboxPhase, TrialLifecycleStorage};

    let storage = MemStorage::new();
    let result = storage.import_batch(&batch()).unwrap();
    assert_eq!(result.outcomes, vec![ImportTrialOutcome::Committed]);
    let outboxes = storage.list_outbox().unwrap();
    let [only_outbox] = outboxes.as_slice() else {
        panic!(
            "expected `outboxes` to have length 1, got {}",
            outboxes.len()
        );
    };
    assert_eq!(only_outbox.phase, OutboxPhase::Done);
}
