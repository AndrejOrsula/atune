// Pins for the Optuna -> atune state, direction and choice conversions: each
// branch through the public import API, so the conversions can move without
// changing what an import accepts, skips or refuses.

/// A one-study journal (`directions`) with one template trial whose `state`,
/// `value` and `values` are the given JSON (`None` leaves the key out).
fn state_journal(directions: &str, state: Option<&str>, value: &str, values: &str) -> String {
    let mut trial = serde_json::json!({
        "op_code": 4,
        "study_id": 0,
        "value": serde_json::from_str::<JsonValue>(value).unwrap(),
        "values": serde_json::from_str::<JsonValue>(values).unwrap(),
        "distributions": {},
        "params": {},
        "user_attrs": {},
        "system_attrs": {},
        "intermediate_values": {},
    });
    if let Some(state) = state {
        trial["state"] = serde_json::from_str(state).unwrap();
    }
    format!(
        "{{\"op_code\":0,\"study_name\":\"pin\",\"directions\":{directions}}}\n{}\n",
        serde_json::to_string(&trial).unwrap()
    )
}

/// The import's error text, which must be a refusal.
fn refusal(text: &str) -> String {
    let storage = MemStorage::new();
    let error = super::import_journal(Cursor::new(text.as_bytes()), &storage).unwrap_err();
    assert_eq!(storage.study_count().unwrap(), 0, "{error}");
    error.to_string()
}

#[test]
fn each_optuna_state_code_stages_its_outcome() {
    for (state, value, expected) in [
        ("1", "0.5", TrialState::Complete),
        ("2", "0.5", TrialState::Pruned),
        ("2", "null", TrialState::Pruned),
        ("3", "null", TrialState::Failed),
        ("0", "null", TrialState::Paused),
        ("4", "null", TrialState::Paused),
    ] {
        let (storage, report) = import(&state_journal("[1]", Some(state), value, "null"));
        assert_eq!(report.committed, 1, "state {state}");
        let trial = storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(trial.state, expected, "state {state}");
    }
    let (storage, report) = import(&state_journal("[1]", None, "null", "null"));
    assert_eq!(report.committed, 1);
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().state,
        TrialState::Paused
    );
    let (storage, _) = import(&state_journal("[1]", Some("3"), "null", "null"));
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().error.as_deref(),
        Some("Optuna trial failed")
    );
    let (storage, _) = import(&state_journal("[1, 2]", Some("1"), "null", "[0.25, 0.75]"));
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().values,
        Some(vec![0.25, 0.75])
    );
}

#[test]
fn optuna_state_codes_skip_or_refuse_values_they_cannot_carry() {
    for (directions, state, values, note) in [
        (
            "[1]",
            "1",
            "[1.0, 2.0]",
            "trial 0: objective arity 2 does not match study arity 1",
        ),
        (
            "[1, 2]",
            "1",
            "[1.0]",
            "trial 0: objective arity 1 does not match study arity 2",
        ),
        (
            "[1]",
            "2",
            "[1.0, 2.0]",
            "trial 0: pruned objective arity 2 does not match study arity 1",
        ),
        (
            "[1]",
            "7",
            "null",
            "trial 0: Optuna state code 7 is not supported",
        ),
        (
            "[1]",
            "-1",
            "null",
            "trial 0: Optuna state code -1 is not supported",
        ),
    ] {
        let (storage, report) = import(&state_journal(directions, Some(state), "null", values));
        assert_eq!(report.committed, 0, "{note}");
        assert_eq!(report.incompatible, 1, "{note}");
        assert_eq!(report.skipped_notes(), vec![format!("1× {note}")]);
        assert_eq!(storage.trial_count().unwrap(), 0, "{note}");
    }
    for (state, expected) in [
        (Some("3"), "failed trial 0 carries objective values"),
        (Some("0"), "unfinished trial 0 carries objective values"),
        (Some("4"), "unfinished trial 0 carries objective values"),
        (None, "unfinished trial 0 carries objective values"),
    ] {
        let message = refusal(&state_journal("[1]", state, "0.5", "null"));
        assert!(message.ends_with(expected), "{state:?}: {message}");
    }
    let message = refusal(&state_journal("[1]", Some("1"), "null", "null"));
    assert!(
        message.ends_with("complete trial 0 has no objective"),
        "{message}"
    );
}

/// A template trial with one param `x` under `distribution` and the given
/// state and value.
fn param_state_journal(distribution: &str, state: &str, value: &str) -> String {
    let mut text = state_journal("[1]", Some(state), value, "null");
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let mut trial: JsonValue = serde_json::from_str(&lines[1]).unwrap();
    trial["distributions"] = serde_json::json!({ "x": distribution });
    trial["params"] = serde_json::json!({ "x": 0.0 });
    lines[1] = serde_json::to_string(&trial).unwrap();
    text = lines.join("\n");
    text.push('\n');
    text
}

#[test]
fn a_malformed_field_wins_over_an_incompatible_one_and_a_missing_objective_over_both() {
    let future = r#"{"name":"FutureDistribution","attributes":{}}"#;
    let no_low = r#"{"name":"FloatDistribution","attributes":{"high":1.0}}"#;
    // An incompatible param, then misplaced values: the malformed values win.
    let message = refusal(&param_state_journal(future, "3", "0.5"));
    assert!(
        message.ends_with("failed trial 0 carries objective values"),
        "{message}"
    );
    // A malformed param, then an unknown state: the malformed param wins.
    let message = refusal(&param_state_journal(no_low, "7", "null"));
    assert!(message.ends_with("param `x` float low missing"), "{message}");
    // A malformed param, then a complete trial without values: the missing
    // objective is refused at once.
    let message = refusal(&param_state_journal(no_low, "1", "null"));
    assert!(
        message.ends_with("complete trial 0 has no objective"),
        "{message}"
    );
    // Two incompatibilities: the param's is reported, not the state's.
    let (_storage, report) = import(&param_state_journal(future, "7", "null"));
    assert_eq!(
        report.skipped_notes(),
        vec!["1× x: unsupported distribution `FutureDistribution".to_owned()]
    );
    // Two malformed fields: the first recorded wins.
    let message = refusal(&param_state_journal(no_low, "3", "0.5"));
    assert!(message.ends_with("param `x` float low missing"), "{message}");
}

#[test]
fn a_parameter_set_twice_on_one_trial_is_malformed() {
    let dist = r#"{\"name\":\"FloatDistribution\",\"attributes\":{\"low\":0.0,\"high\":1.0}}"#;
    let text = format!(
        "{{\"op_code\":0,\"study_name\":\"twice\",\"directions\":[1]}}\n\
         {{\"op_code\":4,\"study_id\":0}}\n\
         {{\"op_code\":5,\"trial_id\":0,\"param_name\":\"x\",\"param_value_internal\":0.25,\"distribution\":\"{dist}\"}}\n\
         {{\"op_code\":5,\"trial_id\":0,\"param_name\":\"x\",\"param_value_internal\":0.5,\"distribution\":\"{dist}\"}}\n\
         {{\"op_code\":6,\"trial_id\":0,\"state\":1,\"values\":[1.0]}}\n"
    );
    let message = refusal(&text);
    assert!(
        message.ends_with("trial 0 records parameter `x` more than once"),
        "{message}"
    );
}

#[test]
fn optuna_direction_codes_map_and_anything_else_is_refused() {
    let (storage, _report) = import(&state_journal("[2, 1]", Some("1"), "null", "[1.0, 2.0]"));
    assert_eq!(
        storage.study_config(StudyId::new(0)).unwrap().directions(),
        [Direction::Maximize, Direction::Minimize]
    );
    for (directions, expected) in [
        ("[]", "study has an empty directions array"),
        ("{}", "study has no directions array"),
        ("[1, \"2\"]", "study direction is not an integer"),
        ("[1.0]", "study direction is not an integer"),
    ] {
        let message = refusal(&state_journal(directions, Some("1"), "0.5", "null"));
        assert!(message.ends_with(expected), "{directions}: {message}");
    }
    for code in ["0", "3", "-1"] {
        let storage = MemStorage::new();
        let error = super::import_journal(
            Cursor::new(state_journal(&format!("[{code}]"), Some("1"), "0.5", "null")),
            &storage,
        )
        .unwrap_err();
        assert!(
            matches!(&error, Error::Incompatible { param, reason }
                if param == "study direction"
                    && reason == &format!("unknown Optuna direction code {code}")),
            "{code}: {error}"
        );
        assert_eq!(storage.study_count().unwrap(), 0);
    }
}

#[test]
fn categorical_choices_decode_by_their_json_type() {
    let categorical = |choices: &str| {
        format!(r#"{{"name":"CategoricalDistribution","attributes":{{"choices":{choices}}}}}"#)
    };
    let imported = |choices: &str| {
        let (storage, report) = import(&param_state_journal(&categorical(choices), "1", "0.5"));
        (storage, report)
    };
    // Exactly `[false, true]` is atune's Bool; any other boolean set is a
    // categorical labelled as Python's `str()` labels it.
    let (storage, _) = imported("[false, true]");
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(trial.distributions["x"], Distribution::Bool);
    assert_eq!(trial.params.get("x"), Some(&ParamValue::Bool(false)));
    let (storage, _) = imported("[true, false]");
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    let Distribution::Cat { choices } = &trial.distributions["x"] else {
        panic!("not categorical: {:?}", trial.distributions["x"]);
    };
    assert_eq!(choices.as_slice(), ["True", "False"]);
    let (storage, _) = imported("[null, \"a\", 3, 2.5, false]");
    let trial = storage.get_trial(TrialId::new(0)).unwrap();
    let Distribution::Cat { choices } = &trial.distributions["x"] else {
        panic!("not categorical: {:?}", trial.distributions["x"]);
    };
    assert_eq!(choices.as_slice(), ["None", "a", "3", "2.5", "False"]);
    for choices in ["[[1], 2]", "[{\"a\": 1}]"] {
        let (_storage, report) = imported(choices);
        assert_eq!(report.committed, 0, "{choices}");
        assert_eq!(
            report.skipped_notes(),
            vec!["1× x: categorical choice is not a scalar".to_owned()],
            "{choices}"
        );
    }
}
