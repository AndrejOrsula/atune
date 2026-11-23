// The journal replays as Optuna 5.0.0's `JournalStorageReplayResult`
// (`optuna/storages/journal/_storage.py`) replays it. Optuna appends every
// operation before it replays it, so a journal it wrote holds operations its own
// replay rejects; each test below is one such rejection rule.

/// A float `SET_TRIAL_PARAM` line for `trial_id`.
fn float_param_line(trial_id: usize, name: &str, distribution: &str, internal: f64) -> String {
    let line = serde_json::json!({
        "op_code": 5,
        "trial_id": trial_id,
        "param_name": name,
        "param_value_internal": internal,
        "distribution": distribution,
    });
    format!("{line}\n")
}

/// A `SET_TRIAL_STATE_VALUES` line.
fn state_line(trial_id: usize, state: i64, values: &str) -> String {
    format!("{{\"op_code\":6,\"trial_id\":{trial_id},\"state\":{state},\"values\":{values}}}\n")
}

const UNIT_FLOAT: &str = r#"{"name": "FloatDistribution", "attributes": {"low": 0.0, "high": 1.0, "log": false, "step": null}}"#;

#[test]
fn n102_a_repeated_create_study_resumes_the_existing_study() {
    // `a` with two trials, a `create_study(load_if_exists=True)` resume of `a`,
    // then `b` (maximize) with three: Optuna's `_apply_create_study` skips the
    // second `a`, so `b` is study 1 and owns the last three trials.
    let mut text = String::from(r#"{"op_code":0,"study_name":"a","directions":[1]}"#);
    text.push('\n');
    text.push_str(&template_trial_line_for_study(0, "1.0", "{}", "{}", "{}"));
    text.push_str(&template_trial_line_for_study(0, "2.0", "{}", "{}", "{}"));
    text.push_str(r#"{"op_code":0,"study_name":"a","directions":[1]}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":0,"study_name":"b","directions":[2]}"#);
    text.push('\n');
    for value in ["3.0", "4.0", "5.0"] {
        text.push_str(&template_trial_line_for_study(1, value, "{}", "{}", "{}"));
    }
    let (storage, report) = import(&text);

    assert_eq!(report.studies, 2);
    assert_eq!(report.trials, 5);
    assert_eq!(storage.study_count().unwrap(), 2);
    let a = storage.study_config(StudyId::new(0)).unwrap();
    assert_eq!(
        (a.name(), a.directions()),
        ("a", &[Direction::Minimize][..])
    );
    let b = storage.study_config(StudyId::new(1)).unwrap();
    assert_eq!(
        (b.name(), b.directions()),
        ("b", &[Direction::Maximize][..])
    );
    let studies: Vec<_> = (0..5)
        .map(|id| storage.get_trial(TrialId::new(id)).unwrap().study.get())
        .collect();
    assert_eq!(studies, [0, 0, 1, 1, 1]);
}

#[test]
fn n102_a_name_freed_by_delete_study_names_a_new_study() {
    // Deletion removes the name from Optuna's live studies, so the next
    // `CREATE_STUDY` of that name is a new study with the next id.
    let mut text = String::new();
    text.push_str(r#"{"op_code":0,"study_name":"a","directions":[1]}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":1,"study_id":0}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":0,"study_name":"a","directions":[2]}"#);
    text.push('\n');
    text.push_str(&template_trial_line_for_study(1, "7.0", "{}", "{}", "{}"));
    let (storage, report) = import(&text);

    assert_eq!(report.studies, 1);
    assert_eq!(report.trials, 1);
    let a = storage.study_config(StudyId::new(0)).unwrap();
    assert_eq!(
        (a.name(), a.directions()),
        ("a", &[Direction::Maximize][..])
    );
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.single_objective_value(), Some(7.0));
}

#[test]
fn n103_a_trial_created_for_a_deleted_study_takes_no_trial_id() {
    // Optuna's `_apply_create_trial` skips the trial of deleted `a`, so `b`'s
    // trial is Optuna trial 1 and the trial_id-keyed ops that follow are its.
    let mut text = String::new();
    text.push_str(r#"{"op_code":0,"study_name":"a","directions":[1]}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":0,"study_name":"b","directions":[1]}"#);
    text.push('\n');
    text.push_str(&template_trial_line_for_study(0, "1.0", "{}", "{}", "{}"));
    text.push_str(r#"{"op_code":1,"study_id":0}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":4,"study_id":1,"datetime_start":null}"#);
    text.push('\n');
    text.push_str(&float_param_line(1, "x", UNIT_FLOAT, 0.25));
    text.push_str(&state_line(1, 1, "[2.0]"));
    let (storage, report) = import(&text);

    assert_eq!(report.studies, 1);
    assert_eq!(report.parsed, 2);
    assert_eq!(report.trials, 1);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Complete);
    assert_eq!(trial.single_objective_value(), Some(2.0));
    assert_eq!(trial.params.get("x"), Some(&ParamValue::F64(0.25)));
}

#[test]
fn n103_a_state_change_after_a_finish_is_ignored() {
    // `_trial_exists_and_updatable`: a finished trial takes no state update,
    // so FAIL then COMPLETE stays failed.
    let mut text = String::from(r#"{"op_code":0,"study_name":"s","directions":[1]}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#);
    text.push('\n');
    text.push_str(&state_line(0, 3, "null"));
    text.push_str(&state_line(0, 1, "[1.0]"));
    let (storage, report) = import(&text);

    assert_eq!(report.trials, 1);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Failed);
    assert_eq!(trial.values, None);
}

#[test]
fn n103_a_running_update_of_a_running_trial_is_rejected() {
    // `_apply_set_trial_state_values` rejects RUNNING on a running trial (the
    // trial another worker already popped) with everything the op carries.
    let mut text = String::from(r#"{"op_code":0,"study_name":"s","directions":[1]}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#);
    text.push('\n');
    text.push_str(&state_line(0, 0, "[5.0]"));
    let (storage, report) = import(&text);

    assert_eq!(report.trials, 1);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert!(!trial.state.is_finished(), "{:?}", trial.state);
    assert_eq!(trial.values, None);
}

#[test]
fn n103_a_state_update_without_values_keeps_the_recorded_values() {
    // `_apply_set_trial_state_values` assigns `values` only when the op
    // carries some: an enqueued (WAITING) trial popped with values, then
    // finished without, completes with the popped values.
    let mut text = String::from(r#"{"op_code":0,"study_name":"s","directions":[1]}"#);
    text.push('\n');
    text.push_str(
        r#"{"op_code":4,"study_id":0,"state":4,"value":null,"values":null,"datetime_start":null,"distributions":{},"params":{},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#,
    );
    text.push('\n');
    text.push_str(&state_line(0, 0, "[5.0]"));
    text.push_str(&state_line(0, 1, "null"));
    let (storage, report) = import(&text);

    assert_eq!(report.trials, 1);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Complete);
    assert_eq!(trial.single_objective_value(), Some(5.0));
}

#[test]
fn n103_an_intermediate_value_after_a_finish_is_ignored() {
    let mut text = String::from(r#"{"op_code":0,"study_name":"s","directions":[1]}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":7,"trial_id":0,"step":0,"intermediate_value":0.5}"#);
    text.push('\n');
    text.push_str(&state_line(0, 2, "null"));
    text.push_str(r#"{"op_code":7,"trial_id":0,"step":1,"intermediate_value":0.25}"#);
    text.push('\n');
    let (storage, report) = import(&text);

    assert_eq!(report.trials, 1);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.intermediates, vec![Intermediate { step: 0, values: vec![0.5] }]);
}

#[test]
fn n103_params_and_attrs_after_a_finish_are_ignored() {
    // The same `_trial_exists_and_updatable` gate guards SET_TRIAL_PARAM,
    // SET_TRIAL_USER_ATTR and SET_TRIAL_SYSTEM_ATTR.
    let mut text = String::from(r#"{"op_code":0,"study_name":"s","directions":[1]}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#);
    text.push('\n');
    text.push_str(&float_param_line(0, "x", UNIT_FLOAT, 0.5));
    text.push_str(&state_line(0, 1, "[1.0]"));
    text.push_str(&float_param_line(0, "y", UNIT_FLOAT, 0.5));
    text.push_str(r#"{"op_code":8,"trial_id":0,"user_attr":{"late":1}}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":9,"trial_id":0,"system_attr":{"constraints":[0.5]}}"#);
    text.push('\n');
    let (storage, report) = import(&text);

    assert_eq!(report.trials, 1);
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Complete);
    assert_eq!(trial.params.len(), 1);
    assert_eq!(trial.params.get("x"), Some(&ParamValue::F64(0.5)));
    assert!(trial.user_attrs.is_empty(), "{:?}", trial.user_attrs);
    assert!(
        storage
            .get_state(&pareto::constraint_scope(
                StudyId::new(0),
                TrialId::new(0),
            ))
            .unwrap()
            .is_none()
    );
}

#[test]
fn n103_a_param_incompatible_with_the_studys_first_holder_is_ignored() {
    // `_apply_set_trial_param` compares a new distribution with the one held by
    // the study's earliest trial that has the parameter
    // (`check_distribution_compatibility`): another class, another `log`, or
    // other categorical choices are dropped; another range of the same kind is
    // kept.
    let float_log = r#"{"name": "FloatDistribution", "attributes": {"low": 0.5, "high": 1.0, "log": true, "step": null}}"#;
    let float_wide = r#"{"name": "FloatDistribution", "attributes": {"low": 0.0, "high": 2.0, "log": false, "step": null}}"#;
    let int = r#"{"name": "IntDistribution", "attributes": {"low": 0, "high": 10, "log": false, "step": 1}}"#;
    let ab = r#"{"name": "CategoricalDistribution", "attributes": {"choices": ["a", "b"]}}"#;
    let abc = r#"{"name": "CategoricalDistribution", "attributes": {"choices": ["a", "b", "c"]}}"#;
    let mut text = String::from(r#"{"op_code":0,"study_name":"s","directions":[1]}"#);
    text.push('\n');
    for _ in 0..3 {
        text.push_str(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#);
        text.push('\n');
    }
    // Trial 1 records `x` and `c` first; trial 0, created earlier, still
    // compares with trial 1's distributions.
    text.push_str(&float_param_line(1, "x", UNIT_FLOAT, 0.5));
    text.push_str(&float_param_line(1, "c", ab, 0.0));
    text.push_str(&float_param_line(0, "x", int, 3.0));
    text.push_str(&float_param_line(0, "c", abc, 2.0));
    text.push_str(&float_param_line(2, "x", float_log, 0.75));
    text.push_str(&float_param_line(2, "c", ab, 1.0));
    text.push_str(&float_param_line(2, "y", float_wide, 1.5));
    // Trial 0 records `y` after trial 2 did: a range of the same kind is
    // compatible.
    text.push_str(&float_param_line(0, "y", UNIT_FLOAT, 0.5));
    for trial in 0..3 {
        text.push_str(&state_line(trial, 1, "[1.0]"));
    }
    let (storage, report) = import(&text);

    assert_eq!(report.trials, 3);
    let names = |id: u64| -> Vec<String> {
        storage
            .get_trial(TrialId::new(id))
            .unwrap()
            .params
            .iter()
            .map(|(name, _)| name.clone())
            .collect()
    };
    assert_eq!(names(0), ["y"]);
    assert_eq!(names(1), ["c", "x"]);
    assert_eq!(names(2), ["c", "y"]);
    let trial = storage.get_trial(TrialId::new(2)).unwrap();
    assert_eq!(trial.params.get("c"), Some(&ParamValue::Cat(1)));
    assert_eq!(trial.params.get("y"), Some(&ParamValue::F64(1.5)));
}

/// Two trials of one study set `x` to `holder` then `new` (each with internal
/// value `internal`) and complete.
fn import_two_settings(
    holder: &str,
    new: &str,
    internal: f64,
) -> Result<(MemStorage, ImportReport)> {
    let mut text = String::from(r#"{"op_code":0,"study_name":"s","directions":[1]}"#);
    text.push('\n');
    for (trial, distribution) in [holder, new].into_iter().enumerate() {
        text.push_str(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#);
        text.push('\n');
        text.push_str(&float_param_line(trial, "x", distribution, internal));
        text.push_str(&state_line(trial, 1, "[1.0]"));
    }
    let storage = MemStorage::new();
    let report = super::import_journal(Cursor::new(text.as_bytes()), &storage)?;
    Ok((storage, report))
}

#[test]
fn n103_an_update_naming_the_next_trial_id_is_malformed() {
    let mut text = String::from(r#"{"op_code":0,"study_name":"s","directions":[1]}"#);
    text.push('\n');
    text.push_str(r#"{"op_code":4,"study_id":0,"datetime_start":null}"#);
    text.push('\n');
    text.push_str(&state_line(1, 1, "[1.0]"));
    let error = super::import_journal(Cursor::new(text.as_bytes()), &MemStorage::new()).unwrap_err();
    assert!(
        matches!(&error, Error::Storage(message) if message.contains("references an unknown trial_id")),
        "{error}"
    );
}

#[test]
fn n103_an_unreadable_later_distribution_stays_malformed() {
    // The compatibility check must not skip a document it cannot read: the
    // param's own validation reports it.
    let float = r#"{"name": "FloatDistribution", "attributes": {"low": 0.5, "high": 1.0}}"#;
    let ab = r#"{"name": "CategoricalDistribution", "attributes": {"choices": ["a", "b"]}}"#;
    for (holder, new, internal, expected) in [
        (
            float,
            r#"{"attributes": {"low": 0.5, "high": 1.0}}"#,
            0.75,
            "distribution has no name",
        ),
        (
            float,
            r#"{"name": "FloatDistribution", "attributes": {"low": 0.5, "high": 1.0, "log": 1}}"#,
            0.75,
            "log is not a boolean",
        ),
        (
            ab,
            r#"{"name": "CategoricalDistribution", "attributes": {}}"#,
            0.0,
            "categorical has no choices",
        ),
    ] {
        let error = import_two_settings(holder, new, internal).unwrap_err();
        assert!(
            matches!(&error, Error::Storage(message) if message.contains(expected)),
            "{new}: {error}"
        );
    }
}

#[test]
fn n103_a_repeated_unsupported_distribution_is_compatible_and_incompatible_for_atune() {
    // Optuna keeps both `UniformDistribution` params (one class); atune then
    // skips both trials as unrepresentable rather than keeping the second bare.
    let uniform = r#"{"name": "UniformDistribution", "attributes": {"low": 0.0, "high": 1.0}}"#;
    let (_, report) = import_two_settings(uniform, uniform, 0.5).unwrap();
    assert_eq!((report.incompatible, report.committed), (2, 0));
}

#[test]
fn n103_param_compatibility_follows_python_equality() {
    // (holder, new, internal, Optuna drops the second trial's `x`).
    let float = |log: &str| {
        format!(
            r#"{{"name": "FloatDistribution", "attributes": {{"low": 0.5, "high": 1.0{log}}}}}"#
        )
    };
    let categorical = |choices: &str| {
        format!(r#"{{"name": "CategoricalDistribution", "attributes": {{"choices": {choices}}}}}"#)
    };
    for (holder, new, internal, dropped) in [
        (float(""), float(r#", "log": true"#), 0.75, true),
        (float(""), float(r#", "log": false"#), 0.75, false),
        (categorical("[1, 2]"), categorical("[1, 2]"), 0.0, false),
        (categorical("[1, 2]"), categorical("[1, 3]"), 0.0, true),
        (
            categorical("[0.5, 1.5]"),
            categorical("[0.5, 1.5]"),
            0.0,
            false,
        ),
        (
            categorical("[0.5, 1.5]"),
            categorical("[0.5, 2.5]"),
            0.0,
            true,
        ),
        (
            categorical(r#"["1", "2"]"#),
            categorical("[1, 2]"),
            0.0,
            true,
        ),
        (categorical("[1, 2]"), categorical("[1.0, 2.0]"), 0.0, false),
        (categorical("[1, 2]"), categorical("[1.0, 2.5]"), 0.0, true),
        (categorical("[1, 2]"), categorical("[1, 1e300]"), 0.0, true),
    ] {
        let (storage, report) = import_two_settings(&holder, &new, internal).unwrap();
        // A kept `x` either survives on the second trial or, where atune's
        // types for the two documents differ, makes that trial incompatible.
        let second_lacks_x = storage
            .get_trial(TrialId::new(1))
            .is_ok_and(|trial| trial.params.get("x").is_none());
        assert_eq!(
            report.committed == 2 && second_lacks_x,
            dropped,
            "{holder} then {new}: {report:?}"
        );
    }
}
