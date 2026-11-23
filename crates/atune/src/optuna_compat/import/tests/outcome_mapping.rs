#[test]
fn system_constraint_list_and_named_keys_merge_in_numeric_then_lexical_order() {
    let first = system_template(serde_json::json!({
        "constraints": [-1.0, -2.0], "constraints:1": -3.0,
        "constraints:10": -10.0, "constraints:2": -4.0,
        "constraints:a": -5.0, "constraints:z": -6.0,
        "sampler": {"foreign": true}
    }));
    // The trial runs while the op-9 update lands: Optuna's replay ignores an
    // update of a finished trial, so it completes afterwards.
    let mut first: JsonValue = serde_json::from_str(&first).unwrap();
    first["state"] = serde_json::json!(0);
    first["value"] = JsonValue::Null;
    let text = format!(
        "{{\"op_code\":0,\"study_name\":\"keys\",\"directions\":[1]}}\n{first}\n{{\"op_code\":9,\"trial_id\":0,\"system_attr\":{{\"constraints:2\":-7.0}}}}\n{{\"op_code\":6,\"trial_id\":0,\"state\":1,\"values\":[1.0]}}\n"
    );
    let storage = Arc::new(MemStorage::new());
    let report = super::import_journal(Cursor::new(text), storage.as_ref()).unwrap();
    assert_eq!(report.committed, 1);
    assert_eq!(report.skipped_total(), 1);
    let reader = StudyReader::try_new(storage, StudyId::new(0)).unwrap();
    assert_eq!(
        reader.snapshot().view().all().next().unwrap().constraints,
        vec![-1.0, -3.0, -7.0, -10.0, -5.0, -6.0]
    );
}

#[test]
fn inconsistent_constraint_keys_abort_even_with_equal_width_and_skipped_trial() {
    for incompatible_trial in [false, true] {
        let first = system_template(serde_json::json!({"constraints:a": -1.0}));
        let mut second: JsonValue =
            serde_json::from_str(&system_template(serde_json::json!({"constraints:b": -2.0})))
                .unwrap();
        if incompatible_trial {
            second["params"] = serde_json::json!({"x": 0});
            second["distributions"] =
                serde_json::json!({"x": "{\"name\":\"FutureDistribution\",\"attributes\":{}}"});
        }
        let text = format!(
            "{{\"op_code\":0,\"study_name\":\"keys\",\"directions\":[1]}}\n{first}{second}\n"
        );
        let storage = MemStorage::new();
        let error = super::import_journal(Cursor::new(text), &storage).unwrap_err();
        assert!(
            matches!(error, Error::Incompatible { reason, .. } if reason.contains("constraint key set"))
        );
        assert_eq!(storage.study_count().unwrap(), 0);
        assert_eq!(storage.trial_count().unwrap(), 0);
    }
}

#[test]
fn canonical_constraints_win_over_legacy_alias_and_user_keys_stay_metadata() {
    let mut op: JsonValue =
        serde_json::from_str(&system_template(serde_json::json!({"constraints": [-1.0]}))).unwrap();
    op["user_attrs"] = serde_json::json!({"atune:constraints": [99.0, 100.0], "constraints": [5.0], "constraints:metadata": 6.0});
    let text = format!("{{\"op_code\":0,\"study_name\":\"alias\",\"directions\":[1]}}\n{op}\n");
    let storage = Arc::new(MemStorage::new());
    super::import_journal(Cursor::new(text), storage.as_ref()).unwrap();
    let reader = StudyReader::try_new(storage, StudyId::new(0)).unwrap();
    let snapshot = reader.snapshot();
    let trial = snapshot.view().all().next().unwrap();
    assert_eq!(trial.constraints, vec![-1.0]);
    assert_eq!(trial.user_attrs["constraints"], serde_json::json!([5.0]));
    assert_eq!(
        trial.user_attrs["constraints:metadata"],
        serde_json::json!(6.0)
    );
    assert!(!trial.user_attrs.contains_key("atune:constraints"));
}

#[test]
fn empty_parameter_names_are_explicit_incompatibilities_in_both_forms() {
    let distribution = "{\"name\":\"FloatDistribution\",\"attributes\":{\"low\":0,\"high\":1,\"step\":null,\"log\":false}}";
    let granular = format!(
        "{{\"op_code\":4,\"study_id\":0}}\n{{\"op_code\":5,\"trial_id\":0,\"param_name\":\"\",\"param_value_internal\":0.5,\"distribution\":{}}}\n",
        serde_json::to_string(distribution).unwrap()
    );
    let template = template_trial_line(
        "1.0",
        &serde_json::json!({"": distribution}).to_string(),
        "{\"\":0.5}",
        "{}",
    );
    let orphan_distribution = template_trial_line(
        "1.0",
        &serde_json::json!({"": distribution}).to_string(),
        "{}",
        "{}",
    );
    for trial in [granular, template, orphan_distribution] {
        let text =
            format!("{{\"op_code\":0,\"study_name\":\"empty\",\"directions\":[1]}}\n{trial}");
        let storage = MemStorage::new();
        let error = super::import_journal(Cursor::new(text), &storage).unwrap_err();
        assert!(
            matches!(error, Error::Incompatible { reason, .. } if reason.contains("empty parameter names"))
        );
        assert_eq!(storage.study_count().unwrap(), 0);
    }
}

#[test]
fn discard_trials_is_validated_and_counted_without_removing_trials() {
    let start = format!(
        "{{\"op_code\":0,\"study_name\":\"discard\",\"directions\":[1]}}\n{}",
        system_template(serde_json::json!({}))
    );
    let storage = MemStorage::new();
    let report = super::import_journal(
        Cursor::new(format!("{start}{{\"op_code\":10,\"trial_ids\":[0]}}\n")),
        &storage,
    )
    .unwrap();
    assert_eq!(report.committed, 1);
    assert_eq!(report.skipped_total(), 1);
    assert!(report.skipped_notes()[0].contains("trials kept"));
    for fields in [
        serde_json::json!({}),
        serde_json::json!({"trial_ids": null}),
        serde_json::json!({"trial_ids": ["0"]}),
        serde_json::json!({"trial_ids": [-1]}),
        serde_json::json!({"trial_ids": [1]}),
    ] {
        let mut op = fields;
        op["op_code"] = serde_json::json!(10);
        let storage = MemStorage::new();
        let error = super::import_journal(Cursor::new(format!("{start}{op}\n")), &storage).unwrap_err();
        assert!(matches!(error, Error::Storage(reason) if reason.contains("DISCARD_TRIALS")));
        assert_eq!(storage.study_count().unwrap(), 0);
    }
}

#[test]
fn naive_offset_and_z_datetimes_are_accepted_and_remain_import_time() {
    for timestamp in [
        "2026-10-10T13:09:04.577408+00:00",
        "2026-10-10T15:09:04.577408+02:00",
        "2026-10-10T13:09:04.577408Z",
        "2026-10-10T13:09:04.577408",
    ] {
        let mut op: JsonValue =
            serde_json::from_str(&system_template(serde_json::json!({}))).unwrap();
        op["datetime_start"] = serde_json::json!(timestamp);
        op["datetime_complete"] = serde_json::json!(timestamp);
        let text =
            format!("{{\"op_code\":0,\"study_name\":\"datetime\",\"directions\":[1]}}\n{op}\n");
        let storage = MemStorage::new();
        assert_eq!(
            super::import_journal(Cursor::new(text), &storage)
                .unwrap()
                .committed,
            1
        );
        assert_eq!(
            storage
                .get_trial(TrialId::new(0))
                .unwrap()
                .created_at_millis,
            0
        );
    }
}

#[test]
fn malformed_rustuna_string_attrs_and_constraints_abort_before_mutation() {
    let start = "{\"op_code\":0,\"study_name\":\"strings\",\"directions\":[1]}\n{\"op_code\":4,\"study_id\":0}\n";
    for op in [
        serde_json::json!({"op_code":8,"trial_id":0,"user_attr_str":{"x":null},"user_attr":{"rustuna":null}}),
        serde_json::json!({"op_code":9,"trial_id":0,"system_attr_str":{"constraints:c":"garbage"}}),
        serde_json::json!({"op_code":9,"trial_id":0,"system_attr_str":{"constraints:c":"NaN"}}),
        serde_json::json!({"op_code":9,"trial_id":0,"system_attr":{"constraints:c":"1.0"}}),
        serde_json::json!({"op_code":9,"trial_id":0,"system_attr":{"constraints":[null]}}),
    ] {
        let storage = MemStorage::new();
        assert!(matches!(
            super::import_journal(Cursor::new(format!("{start}{op}\n")), &storage),
            Err(Error::Storage(_))
        ));
        assert_eq!(storage.study_count().unwrap(), 0);
    }
}

fn template_trial_line(value: &str, distributions: &str, params: &str, user_attrs: &str) -> String {
    template_trial_line_for_study(0, value, distributions, params, user_attrs)
}

fn template_trial_line_for_study(
    study_id: usize,
    value: &str,
    distributions: &str,
    params: &str,
    user_attrs: &str,
) -> String {
    let line = serde_json::json!({
        "op_code": 4,
        "study_id": study_id,
        "state": 1,
        "value": serde_json::from_str::<serde_json::Value>(value).unwrap(),
        "values": serde_json::Value::Null,
        "distributions":
            serde_json::from_str::<serde_json::Value>(distributions).unwrap(),
        "params": serde_json::from_str::<serde_json::Value>(params).unwrap(),
        "user_attrs": serde_json::from_str::<serde_json::Value>(user_attrs).unwrap(),
        "system_attrs": {},
        "intermediate_values": {},
    });
    format!("{}\n", serde_json::to_string(&line).unwrap())
}

#[test]
fn malformed_trial_aborts_before_any_destination_creation() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"malformed","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0}"#,
        "\n",
        r#"{"op_code":5,"trial_id":0,"param_name":"x","param_value_internal":1}"#,
        "\n",
    );
    let storage = MemStorage::new();
    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();
    assert!(matches!(error, Error::Storage(_)));
    assert!(!matches!(error, Error::Incompatible { .. }));
    let _ = storage
        .study_config(StudyId::new(0))
        .expect_err("failed import must not publish a study");
    let _ = storage
        .get_trial(TrialId::new(0))
        .expect_err("failed import must not publish a trial");
}

#[test]
fn semantic_incompatibility_is_counted_without_a_ghost_trial() {
    let text = complete_template_journal(r#"{"name":"FutureDistribution","attributes":{}}"#, "0");
    let storage = MemStorage::new();
    let report = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();
    assert_eq!(report.parsed, 1);
    assert_eq!(report.attempted, 0);
    assert_eq!(report.committed, 0);
    assert_eq!(report.incompatible, 1);
    assert_eq!(report.failed, 0);
    assert_eq!(report.skipped_total(), 1);
    let _ = storage
        .get_trial(TrialId::new(0))
        .expect_err("incompatible import must not publish a trial");
}

#[test]
fn importer_calls_atomic_capability_once_without_raw_trial_writes() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"atomic-probe","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0}"#,
        "\n",
        r#"{"op_code":7,"trial_id":0,"step":0,"intermediate_value":0.5}"#,
        "\n",
        r#"{"op_code":6,"trial_id":0,"state":1,"values":[1.0]}"#,
        "\n",
    );
    let storage = FaultStorage::new_with_atomic(FaultPoint::Report, true);
    let report = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap();
    assert_eq!(report.committed, 1);
    assert_eq!(storage.atomic_calls(), 1);
    assert_eq!(storage.raw_trial_calls(), 0);
}

#[test]
fn unsupported_storage_is_rejected_before_any_writes() {
    let text = complete_template_journal(
        r#"{"name":"FloatDistribution","attributes":{"low":0.0,"high":2.0,"log":false,"step":null}}"#,
        "1.0",
    );
    let storage = FaultStorage::new(FaultPoint::Terminal);
    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();
    assert!(matches!(error, Error::Unsupported(reason) if reason.contains("AtomicImportStorage")));
    assert_eq!(storage.inner.study_count().unwrap(), 0);
    assert_eq!(storage.inner.trial_count().unwrap(), 0);
    assert_eq!(storage.raw_trial_calls(), 0);
}

#[test]
fn atomic_publication_failure_rolls_back_the_complete_import() {
    let first = complete_template_journal(
        r#"{"name":"FloatDistribution","attributes":{"low":0.0,"high":2.0,"log":false,"step":null}}"#,
        "1.0",
    );
    let second = complete_template_journal(
        r#"{"name":"FloatDistribution","attributes":{"low":0.0,"high":2.0,"log":false,"step":null}}"#,
        "1.5",
    );
    let second_trial = second.split_once('\n').unwrap().1;
    let text = format!("{first}{second_trial}");
    let storage = FaultStorage::new_with_late_failure(FaultPoint::Constraints);

    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

    assert!(matches!(error, Error::Conflict(_)));
    assert_eq!(storage.atomic_calls(), 1);
    assert_eq!(storage.inner.study_count().unwrap(), 0);
    assert_eq!(storage.inner.trial_count().unwrap(), 0);
    assert_eq!(storage.raw_trial_calls(), 0);
}

#[test]
fn atomic_first_study_failure_forwards_isolated_shadow_error() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"first-failure","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let storage = FaultStorage::new_with_study_failure(0);

    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

    assert!(matches!(error, Error::Storage(reason) if reason.contains("index 0")));
    assert_eq!(storage.atomic_calls(), 1);
    assert_eq!(storage.inner.study_count().unwrap(), 0);
    assert_eq!(storage.inner.trial_count().unwrap(), 0);
}

#[test]
fn atomic_later_study_failure_forwards_isolated_shadow_error() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"first","directions":[1]}"#,
        "\n",
        r#"{"op_code":0,"study_name":"later-failure","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":1.0,"values":null,"distributions":{},"params":{},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let storage = FaultStorage::new_with_study_failure(1);

    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();

    assert!(matches!(error, Error::Storage(reason) if reason.contains("index 1")));
    assert_eq!(storage.atomic_calls(), 1);
    assert_eq!(storage.inner.study_count().unwrap(), 0);
    assert_eq!(storage.inner.trial_count().unwrap(), 0);
}

// These tests exercise the doc-hidden core interpreter directly against an
// isolated fault backend. They prove per-trial lifecycle cleanup, not the
// all-or-none publication boundary proved by the atomic importer tests.
#[test]
fn interpreter_fenced_report_fault_aborts_and_cleans_up_claim() {
    let batch = interpreter_batch(vec![interpreter_trial(
        Vec::new(),
        vec![Intermediate { step: 0, values: vec![0.5] }],
        None,
        BatchOutcome::Complete(vec![1.0]),
    )]);
    let storage = FaultStorage::new(FaultPoint::Report);

    let error = import_batch::apply_import_batch(&storage, &batch).unwrap_err();

    assert!(matches!(error, Error::Storage(_)));
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().state,
        TrialState::Failed
    );
    assert_eq!(storage.raw_trial_calls(), 0);
}

#[test]
fn interpreter_terminal_fault_aborts_and_cleans_up_claim() {
    let batch = interpreter_batch(vec![interpreter_trial(
        vec![ParamWrite {
            name: "x".to_owned(),
            distribution: Distribution::try_new_with_float(0.0, 2.0).unwrap(),
            value: ParamValue::F64(1.0),
        }],
        Vec::new(),
        None,
        BatchOutcome::Complete(vec![1.0]),
    )]);
    let storage = FaultStorage::new(FaultPoint::Terminal);

    let error = import_batch::apply_import_batch(&storage, &batch).unwrap_err();

    assert!(matches!(error, Error::Storage(_)));
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().state,
        TrialState::Failed
    );
    assert_eq!(storage.raw_trial_calls(), 0);
}

#[test]
fn interpreter_post_claim_incompatibility_leaves_failed_tombstone() {
    let batch = interpreter_batch(vec![interpreter_trial(
        Vec::new(),
        Vec::new(),
        Some(vec![0.5]),
        BatchOutcome::Complete(vec![1.0]),
    )]);
    let storage = FaultStorage::new(FaultPoint::Constraints);

    let result = import_batch::apply_import_batch(&storage, &batch).unwrap();

    assert!(matches!(
        result.outcomes.as_slice(),
        [ImportTrialOutcome::Incompatible { param, reason }]
            if param == "constraints" && reason.contains("injected post-claim incompatibility")
    ));
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Failed);
    assert!(
        trial
            .error
            .as_deref()
            .is_some_and(|error| error.contains("injected post-claim incompatibility"))
    );
    assert_eq!(storage.raw_trial_calls(), 0);
}

#[test]
fn interpreter_lost_abandon_race_is_a_failure_not_an_incompatible_skip() {
    let batch = interpreter_batch(vec![
        interpreter_trial(
            vec![ParamWrite {
                name: "x".to_owned(),
                distribution: Distribution::try_new_with_float(0.0, 2.0).unwrap(),
                value: ParamValue::F64(1.0),
            }],
            Vec::new(),
            None,
            BatchOutcome::Complete(vec![1.0]),
        ),
        interpreter_trial(
            vec![ParamWrite {
                name: "x".to_owned(),
                distribution: Distribution::try_new_with_int(0, 2).unwrap(),
                value: ParamValue::I64(1),
            }],
            Vec::new(),
            None,
            BatchOutcome::Complete(vec![1.0]),
        ),
    ]);
    let storage = FaultStorage::new(FaultPoint::AbandonRace);

    let error = import_batch::apply_import_batch(&storage, &batch).unwrap_err();

    assert!(matches!(error, Error::LostRace));
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().state,
        TrialState::Complete
    );
    assert_eq!(
        storage.get_trial(TrialId::new(1)).unwrap().state,
        TrialState::Waiting
    );
    assert_eq!(storage.raw_trial_calls(), 0);
}

#[test]
fn sanitizer_only_touches_tokens_outside_strings() {
    // Bare tokens as values are rewritten; the same words inside a string
    // are left alone.
    let line = r#"{"v":Infinity,"w":-Infinity,"x":NaN,"note":"Infinity NaN"}"#;
    let out = input::sanitize_non_finite(line);
    assert!(
        out.contains(r#""note":"Infinity NaN""#),
        "string untouched: {out}"
    );
    let value: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(value["v"], "@@atune_nonfinite:+inf@@");
    assert_eq!(value["w"], "@@atune_nonfinite:-inf@@");
    assert_eq!(value["x"], "@@atune_nonfinite:nan@@");
    // A line with no token is borrowed unchanged.
    assert!(matches!(
        input::sanitize_non_finite(r#"{"a":1.0}"#),
        Cow::Borrowed(_)
    ));
    // A negative number is not mistaken for `-Infinity`.
    let neg = input::sanitize_non_finite(r#"{"a":-3.5,"b":Infinity}"#);
    let value: serde_json::Value = serde_json::from_str(&neg).unwrap();
    assert_eq!(value["a"], -3.5);
    assert_eq!(value["b"], "@@atune_nonfinite:+inf@@");
}

#[test]
fn imports_a_granular_optimize_trial() {
    // One study, one empty CREATE_TRIAL then the trial_id-keyed stream.
    let text = concat!(
        r#"{"op_code":0,"study_name":"g","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"datetime_start":"2026-01-01T00:00:00.000000"}"#,
        "\n",
        r#"{"op_code":5,"trial_id":0,"param_name":"opt","param_value_internal":2,"distribution":"{\"name\": \"CategoricalDistribution\", \"attributes\": {\"choices\": [\"adam\", \"sgd\", \"rmsprop\"]}}"}"#,
        "\n",
        r#"{"op_code":7,"trial_id":0,"step":0,"intermediate_value":0.5}"#,
        "\n",
        r#"{"op_code":6,"trial_id":0,"state":1,"values":[0.25]}"#,
        "\n",
    );
    let (storage, report) = import(text);
    assert_eq!(report.studies, 1);
    assert_eq!(report.trials, 1);
    assert_eq!(report.parsed, 1);
    assert_eq!(report.attempted, 1);
    assert_eq!(report.committed, 1);
    assert_eq!(report.incompatible, 0);
    assert_eq!(report.failed, 0);
    assert_eq!(report.count(), report.trials);

    let config = storage.study_config(StudyId::new(0)).unwrap();
    assert_eq!(config.name(), "g");
    assert_eq!(config.directions(), [Direction::Minimize]);

    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Complete);
    assert_eq!(trial.single_objective_value(), Some(0.25));
    // Categorical resolved to the right index (2 = "rmsprop").
    assert_eq!(trial.params.get("opt"), Some(&ParamValue::Cat(2)));
    assert!(matches!(
        trial.distributions.get("opt"),
        Some(Distribution::Cat { .. })
    ));
    assert_eq!(trial.intermediates, vec![Intermediate { step: 0, values: vec![0.5] }]);
}

#[test]
fn maps_int_bool_and_float_distributions() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"m","directions":[2]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":0.9,"values":null,"distributions":{"units":"{\"name\": \"IntDistribution\", \"attributes\": {\"log\": true, \"step\": 1, \"low\": 1, \"high\": 512}}","norm":"{\"name\": \"CategoricalDistribution\", \"attributes\": {\"choices\": [false, true]}}"},"params":{"units":8,"norm":1},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let (storage, _report) = import(text);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.params.get("units"), Some(&ParamValue::I64(8)));
    assert!(matches!(
        trial.distributions.get("units"),
        Some(Distribution::Int { log: true, .. })
    ));
    assert_eq!(trial.params.get("norm"), Some(&ParamValue::Bool(true)));
    assert!(matches!(
        trial.distributions.get("norm"),
        Some(Distribution::Bool)
    ));
}

/// An imported categorical keeps each choice's scalar type, under
/// the label Python's `str()` gives it, which is what `suggest_categorical`
/// records for the same choices.
#[test]
fn imports_categorical_choices_with_their_types() {
    use atune_core::space::{CatChoiceValue, CatChoices};
    let text = concat!(
        r#"{"op_code":0,"study_name":"typed","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":0.5,"values":null,"distributions":{"units":"{\"name\": \"CategoricalDistribution\", \"attributes\": {\"choices\": [16, 32, true, 0.5, 1e-05, 100.0, \"64\", null]}}"},"params":{"units":1},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let (storage, report) = import(text);
    assert_eq!(report.committed, 1);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.params.get("units"), Some(&ParamValue::Cat(1)));
    let expected = CatChoices::try_new_with_typed_choices([
        ("16", CatChoiceValue::I64(16)),
        ("32", CatChoiceValue::I64(32)),
        ("True", CatChoiceValue::Bool(true)),
        ("0.5", CatChoiceValue::F64(0.5)),
        ("1e-05", CatChoiceValue::F64(1e-5)),
        ("100.0", CatChoiceValue::F64(100.0)),
        ("64", CatChoiceValue::String("64".to_owned())),
        ("None", CatChoiceValue::String("None".to_owned())),
    ])
    .unwrap();
    match trial.distributions.get("units") {
        Some(Distribution::Cat { choices }) => assert_eq!(*choices, expected),
        other => panic!("expected a categorical, got {other:?}"),
    }
}

/// imported float choices are labelled as Python's `str()` writes them
/// (`CPython` 3.10 output), ties to even included.
#[test]
fn float_choice_labels_match_python_str() {
    for (value, python) in [
        (0.1, "0.1"),
        (0.5, "0.5"),
        (1e-5, "1e-05"),
        (1e-4, "0.0001"),
        (2.5e-7, "2.5e-07"),
        (100.0, "100.0"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (1.5e16, "1.5e+16"),
        (123_456_789_012_345.6, "123456789012345.6"),
        (1_059_438_285_926_254.2, "1059438285926254.2"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
        (-3.25, "-3.25"),
        (0.0, "0.0"),
        (-0.0, "-0.0"),
    ] {
        assert_eq!(
            super::importer::python_float_str(value),
            python,
            "{value:e}"
        );
    }
}

/// an integer choice outside `i64` has no atune payload, so its trial is
/// refused rather than imported under a float or a string.
#[test]
fn an_integer_choice_outside_i64_is_incompatible() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"wide","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":0.5,"values":null,"distributions":{"n":"{\"name\": \"CategoricalDistribution\", \"attributes\": {\"choices\": [1, 18446744073709551615]}}"},"params":{"n":0},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let (_storage, report) = import(text);
    assert_eq!(report.committed, 0);
    assert_eq!(report.incompatible, 1);
}

#[test]
fn non_finite_value_survives() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"nf","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"state":1,"value":Infinity,"values":null,"distributions":{},"params":{},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
        "\n",
    );
    let (storage, _report) = import(text);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Complete);
    assert_eq!(trial.single_objective_value(), Some(f64::INFINITY));
}

#[test]
fn failed_trial_keeps_its_error_and_system_attrs_are_counted() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"f","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"datetime_start":"x"}"#,
        "\n",
        r#"{"op_code":9,"trial_id":0,"system_attr":{"sampler:x":1}}"#,
        "\n",
        r#"{"op_code":8,"trial_id":0,"user_attr":{"atune:error":"boom"}}"#,
        "\n",
        r#"{"op_code":6,"trial_id":0,"state":3,"values":null}"#,
        "\n",
    );
    let (storage, report) = import(text);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Failed);
    assert_eq!(trial.error.as_deref(), Some("boom"));
    assert!(
        report.skipped_total() >= 1,
        "the op-9 system attr is counted"
    );
}

#[test]
fn pruned_trial_takes_the_recorded_value() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"p","directions":[1]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"datetime_start":"x"}"#,
        "\n",
        r#"{"op_code":7,"trial_id":0,"step":0,"intermediate_value":0.9}"#,
        "\n",
        r#"{"op_code":7,"trial_id":0,"step":1,"intermediate_value":0.55}"#,
        "\n",
        r#"{"op_code":6,"trial_id":0,"state":2,"values":[0.7]}"#,
        "\n",
    );
    let (storage, _report) = import(text);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.values, Some(vec![0.7]));
    assert_eq!(trial.single_objective_value(), Some(0.7));
    assert_eq!(trial.intermediates, vec![Intermediate { step: 0, values: vec![0.9] }, Intermediate { step: 1, values: vec![0.55] }]);
    let reader = StudyReader::try_new(Arc::new(storage), StudyId::new(0)).unwrap();
    let mut journal = Vec::new();
    optuna_compat::export_reader(&reader, &mut journal).unwrap();
    let (round_trip, report) = import(str::from_utf8(&journal).unwrap());
    assert_eq!(report.committed, 1);
    assert_eq!(
        round_trip.get_trial(TrialId::new(0)).unwrap().values,
        Some(vec![0.7])
    );
}

/// Imports one study whose only study attr is `atune:seed_protocol`.
fn import_seed_protocol(protocol: &str) -> (MemStorage, ImportReport) {
    let study = r#"{"op_code":0,"study_name":"seeds","directions":[1]}"#;
    import(&format!(
        "{study}\n{{\"op_code\":2,\"study_id\":0,\"user_attr\":{{\"atune:seed_protocol\":{protocol}}}}}\n"
    ))
}

fn imported_seed_protocol(storage: &MemStorage) -> SeedProtocol {
    storage
        .study_config(StudyId::new(0))
        .unwrap()
        .seed_protocol()
}

#[test]
fn an_unsupported_seed_protocol_aggregate_is_rejected_not_defaulted() {
    for aggregate in [r#""mode""#, "null", "3", r#"["mean"]"#] {
        let (storage, report) = import_seed_protocol(&format!(
            r#"{{"tune_seeds":3,"test_seeds":2,"pairing":"paired","aggregate":{aggregate}}}"#
        ));
        assert_eq!(report.incompatible, 1, "aggregate {aggregate}");
        assert_eq!(
            report.skipped_notes(),
            ["1× study attr `atune:seed_protocol`: `aggregate` is not a supported aggregate label"],
            "aggregate {aggregate}"
        );
        assert_eq!(
            imported_seed_protocol(&storage),
            SeedProtocol::new(),
            "a rejected protocol keeps the default, aggregate {aggregate}"
        );
    }
}

#[test]
fn an_unknown_seed_protocol_pairing_is_rejected_not_mapped_to_paired() {
    for pairing in [r#""crossed""#, r#""Paired""#, "1", "null"] {
        let (storage, report) = import_seed_protocol(&format!(
            r#"{{"tune_seeds":3,"test_seeds":2,"pairing":{pairing},"aggregate":"median"}}"#
        ));
        assert_eq!(report.incompatible, 1, "pairing {pairing}");
        assert_eq!(
            report.skipped_notes(),
            [
                "1× study attr `atune:seed_protocol`: `pairing` is neither `paired` nor `independent`"
            ],
            "pairing {pairing}"
        );
        assert_eq!(
            imported_seed_protocol(&storage),
            SeedProtocol::new(),
            "a rejected protocol keeps the default, pairing {pairing}"
        );
    }

    for (label, pairing) in [
        ("paired", Pairing::Paired),
        ("independent", Pairing::Independent),
    ] {
        let (storage, report) = import_seed_protocol(&format!(
            r#"{{"tune_seeds":3,"test_seeds":2,"pairing":"{label}","aggregate":"median"}}"#
        ));
        assert_eq!(report.incompatible, 0, "pairing {label}");
        assert_eq!(
            imported_seed_protocol(&storage),
            SeedProtocol::new()
                .with_tune_seeds(3)
                .with_test_seeds(2)
                .with_pairing(pairing)
                .with_aggregate(Aggregate::Median),
            "pairing {label}"
        );
    }
}

#[test]
fn seed_counts_outside_u32_are_rejected_not_clamped() {
    for field in ["tune_seeds", "test_seeds"] {
        for count in ["4294967296", "18446744073709551615", "-1", "2.5", r#""3""#] {
            let (storage, report) =
                import_seed_protocol(&format!(r#"{{"{field}":{count},"pairing":"paired"}}"#));
            assert_eq!(report.incompatible, 1, "{field}={count}");
            assert_eq!(
                report.skipped_notes(),
                [format!(
                    "1× study attr `atune:seed_protocol`: `{field}` is not an integer in the u32 range"
                )],
                "{field}={count}"
            );
            assert_eq!(
                imported_seed_protocol(&storage),
                SeedProtocol::new(),
                "{field}={count} is rejected, not clamped to u32::MAX"
            );
        }
    }

    // An in-range count is kept exactly (here the study's fan-width cap,
    // the largest count a study accepts).
    let (storage, report) = import_seed_protocol(r#"{"tune_seeds":4096,"test_seeds":4096}"#);
    assert_eq!(report.incompatible, 0);
    assert_eq!(
        imported_seed_protocol(&storage),
        SeedProtocol::new()
            .with_tune_seeds(seed_protocol::MAX_FAN_WIDTH)
            .with_test_seeds(seed_protocol::MAX_FAN_WIDTH),
    );
}

#[test]
fn multi_objective_directions_and_values() {
    let text = concat!(
        r#"{"op_code":0,"study_name":"mo","directions":[1,2]}"#,
        "\n",
        r#"{"op_code":4,"study_id":0,"datetime_start":"x"}"#,
        "\n",
        r#"{"op_code":6,"trial_id":0,"state":1,"values":[1.5,2.5]}"#,
        "\n",
    );
    let (storage, report) = import(text);
    assert_eq!(report.trials, 1);
    let config = storage.study_config(StudyId::new(0)).unwrap();
    assert_eq!(
        config.directions(),
        [Direction::Minimize, Direction::Maximize]
    );
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.objective_value(), Some(&[1.5, 2.5][..]));
}

/// Both Optuna `CREATE_TRIAL` templates and incremental state updates carry
/// pruned objectives. Their final vector wins over any intermediate report.
#[test]
fn pruned_import_keeps_values_through_views_and_journal_export() {
    for objectives in [ObjectiveCount::Single, ObjectiveCount::Multiple] {
        for values in [PrunedValues::Missing, PrunedValues::Present] {
            for reports in [IntermediateReports::Missing, IntermediateReports::Present] {
                for record in [TrialEncoding::Update, TrialEncoding::Template] {
                    assert_pruned_import_case(&PrunedImportCase {
                        objectives,
                        values,
                        reports,
                        record,
                    });
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjectiveCount {
    Single,
    Multiple,
}

#[derive(Clone, Copy)]
enum PrunedValues {
    Missing,
    Present,
}

#[derive(Clone, Copy)]
enum IntermediateReports {
    Missing,
    Present,
}

#[derive(Clone, Copy)]
enum TrialEncoding {
    Template,
    Update,
}

struct PrunedImportCase {
    objectives: ObjectiveCount,
    values: PrunedValues,
    reports: IntermediateReports,
    record: TrialEncoding,
}

fn assert_pruned_import_case(case: &PrunedImportCase) {
    let multi = case.objectives == ObjectiveCount::Multiple;
    let has_values = matches!(case.values, PrunedValues::Present);
    let has_intermediates = matches!(case.reports, IntermediateReports::Present);
    let template = matches!(case.record, TrialEncoding::Template);
    let directions = if multi { "[1,2]" } else { "[1]" };
    let values = trial_values(multi, has_values);
    let (report, intermediate_json) = intermediate_source(has_intermediates);
    let trial = pruned_trial(template, values, report, intermediate_json);
    let text = format!(
        "{{\"op_code\":0,\"study_name\":\"pruned-values\",\"directions\":{directions}}}\n{trial}\n"
    );
    let expected = has_values.then(|| if multi { vec![0.7, 3.0] } else { vec![0.7] });
    let intermediates = expected_intermediates(has_intermediates);
    assert_pruned_import_round_trip(&text, multi, expected.as_deref(), &intermediates);
}

fn trial_values(multi: bool, has_values: bool) -> &'static str {
    match (has_values, multi) {
        (false, _) => "null",
        (true, true) => "[0.7,3.0]",
        (true, false) => "[0.7]",
    }
}

fn intermediate_source(has_intermediates: bool) -> (&'static str, &'static str) {
    if has_intermediates {
        (
            r#"{"op_code":7,"trial_id":0,"step":2,"intermediate_value":0.55}"#,
            r#"{"2":0.55}"#,
        )
    } else {
        ("", "{}")
    }
}

fn pruned_trial(template: bool, values: &str, report: &str, intermediates: &str) -> String {
    if template {
        format!(
            r#"{{"op_code":4,"study_id":0,"state":2,"value":null,"values":{values},"distributions":{{}},"params":{{}},"user_attrs":{{}},"system_attrs":{{}},"intermediate_values":{intermediates}}}"#
        )
    } else {
        format!(
            "{{\"op_code\":4,\"study_id\":0}}\n{report}\n{{\"op_code\":6,\"trial_id\":0,\"state\":2,\"values\":{values}}}"
        )
    }
}

fn expected_intermediates(has_intermediates: bool) -> Vec<Intermediate> {
    if has_intermediates {
        vec![Intermediate { step: 2, values: vec![0.55] }]
    } else {
        vec![]
    }
}

fn assert_pruned_import_round_trip(
    text: &str,
    multi: bool,
    expected: Option<&[f64]>,
    expected_intermediates: &[Intermediate],
) {
    let (storage, report) = import(text);
    assert_eq!(report.committed, 1);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.values.as_deref(), expected, "source: {text}");
    assert_eq!(trial.intermediates, expected_intermediates);
    let reader = StudyReader::try_new(Arc::new(storage), StudyId::new(0)).unwrap();
    let snapshot = reader.snapshot();
    let visible = snapshot.view().visible().next().unwrap();
    assert_eq!(visible.values.as_deref(), expected);
    let objective = expected.or_else(|| {
        expected_intermediates
            .last()
            .map(|Intermediate { values, .. }| values.as_slice())
    });
    assert_eq!(visible.objective_value(), objective);
    // Keep atune's existing semantics: visible pruned trials
    // participate when their objective has the study's arity.
    let comparable = objective.is_some_and(|v| v.len() == if multi { 2 } else { 1 });
    assert_eq!(snapshot.pareto_front().len(), usize::from(comparable));
    assert_eq!(snapshot.best_trial().is_some(), !multi && comparable);
    let mut journal = Vec::new();
    optuna_compat::export_reader(&reader, &mut journal).unwrap();
    let encoded: Vec<JsonValue> = str::from_utf8(&journal)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let exported = encoded.iter().find(|op| op["op_code"] == 4).unwrap();
    assert_eq!(exported["state"], 2);
    if let Some(values) = expected {
        if multi {
            assert_eq!(exported["values"], serde_json::json!(values));
        } else {
            assert_eq!(exported["value"], values[0]);
        }
        let (round_trip, report) = import(str::from_utf8(&journal).unwrap());
        assert_eq!(report.committed, 1);
        let round_trip = round_trip.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(round_trip.state, TrialState::Pruned);
        assert_eq!(round_trip.values.as_deref(), expected);
        assert_eq!(round_trip.intermediates, expected_intermediates);
    }
}

#[cfg(feature = "optuna-rdb")]
#[test]
fn pruned_import_keeps_values_in_optuna_rdb_export() {
    for multi in [false, true] {
        let directions = if multi { "[1,2]" } else { "[1]" };
        let values = if multi { "[0.7,3.0]" } else { "[0.7]" };
        let text = format!(
            "{{\"op_code\":0,\"study_name\":\"pruned-rdb\",\"directions\":{directions}}}\n{{\"op_code\":4,\"study_id\":0}}\n{{\"op_code\":7,\"trial_id\":0,\"step\":2,\"intermediate_value\":0.55}}\n{{\"op_code\":6,\"trial_id\":0,\"state\":2,\"values\":{values}}}\n"
        );
        let (storage, _) = import(&text);
        let reader = StudyReader::try_new(Arc::new(storage), StudyId::new(0)).unwrap();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("pruned.db");
        optuna_compat::export_reader_rdb(&reader, &path).unwrap();
        let conn = rusqlite::Connection::open(&path).unwrap();
        let state: String = conn
            .query_row("SELECT state FROM trials", [], |row| row.get(0))
            .unwrap();
        assert_eq!(state, "PRUNED");
        let values: Vec<(i64, f64, String)> = conn
            .prepare("SELECT objective, value, value_type FROM trial_values ORDER BY objective")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<result::Result<_, _>>()
            .unwrap();
        let mut expected = vec![(0, 0.7, String::from("FINITE"))];
        if multi {
            expected.push((1, 3.0, String::from("FINITE")));
        }
        assert_eq!(values, expected);
        let intermediate: f64 = conn
            .query_row(
                "SELECT intermediate_value FROM trial_intermediate_values WHERE step = 2",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(intermediate.to_bits(), 0.55_f64.to_bits());
    }
}

#[cfg(feature = "system")]
#[test]
fn pruned_optuna_import_keeps_values_in_native_journal() {
    use atune_core::storage::{JournalOptions, JournalStorage};
    for has_intermediates in [false, true] {
        for template in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("study.atj");
            let storage = JournalStorage::try_new_with_options(
                &path,
                JournalOptions::new().snapshot_every(None),
            )
            .unwrap();
            // Exercise a nonempty prefix and an observer already caught up before import.
            storage.create_study(StudyConfig::new("existing")).unwrap();
            let observer = JournalStorage::try_new_read_only(&path).unwrap();
            assert_eq!(
                observer.study_config(StudyId::new(0)).unwrap().name(),
                "existing"
            );
            let intermediate = if has_intermediates {
                r#"{"2":0.55}"#
            } else {
                "{}"
            };
            let trial = if template {
                format!(
                    r#"{{"op_code":4,"study_id":0,"state":2,"values":[0.7,3.0],"params":{{}},"distributions":{{}},"user_attrs":{{}},"system_attrs":{{}},"intermediate_values":{intermediate}}}"#
                )
            } else {
                let report = if has_intermediates {
                    "{\"op_code\":7,\"trial_id\":0,\"step\":2,\"intermediate_value\":0.55}\n"
                } else {
                    ""
                };
                format!(
                    "{{\"op_code\":4,\"study_id\":0}}\n{report}{{\"op_code\":6,\"trial_id\":0,\"state\":2,\"values\":[0.7,3.0]}}"
                )
            };
            let source = format!(
                "{{\"op_code\":0,\"study_name\":\"pruned-import\",\"directions\":[1,2]}}\n{trial}\n"
            );
            assert_eq!(
                super::import_journal(Cursor::new(source), &storage)
                    .unwrap()
                    .committed,
                1
            );
            let header: JsonValue = serde_json::from_str(
                fs::read_to_string(&path)
                    .unwrap()
                    .lines()
                    .next()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(header["format"], 8);
            assert_native_journal_pruned(&observer, has_intermediates);
            storage.snapshot().unwrap();
            assert_native_journal_pruned(
                &JournalStorage::try_new_read_only(&path).unwrap(),
                has_intermediates,
            );
            storage.compact().unwrap();
            assert_native_journal_pruned(&observer, has_intermediates);
            assert_native_journal_pruned(
                &JournalStorage::try_new(&path).unwrap(),
                has_intermediates,
            );
            let header: JsonValue = serde_json::from_str(
                fs::read_to_string(&path)
                    .unwrap()
                    .lines()
                    .next()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(header["format"], 8);
        }
    }
}

#[cfg(feature = "system")]
fn assert_native_journal_pruned(
    backend: &JournalStorage,
    has_intermediates: bool,
) {
    let trial = backend.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.values, Some(vec![0.7, 3.0]));
    assert_eq!(
        trial.intermediates,
        if has_intermediates {
            vec![Intermediate { step: 2, values: vec![0.55] }]
        } else {
            vec![]
        }
    );
    let records = backend.trial_lifecycle().unwrap().list_outbox().unwrap();
    let [record] = records.as_slice() else {
        panic!("expected exactly one outbox record");
    };
    assert_eq!(record.key.trial_id(), trial.id);
    assert_eq!(
        record.terminal,
        TerminalOutcome::Pruned(Some(vec![0.7, 3.0]))
    );
}
