//! Fidelity tests for `atune export --optuna` and `atune::optuna_compat`.
//!
//! Two layers, mirroring the slice's honesty requirement:
//!
//! - **Always-run, pure-Rust structural checks**: build a nontrivial atune
//!   study, export it, and re-parse the op log with `serde_json` — so the format
//!   is guarded on every `cargo test` without needing Python.
//! - **A gated real round-trip**: export the same study to a file and shell out
//!   to `python3 -c "import optuna; ..."` (Optuna 4.9), load it with
//!   `optuna.load_study(JournalStorage(JournalFileBackend(path)))`, dump the
//!   trials as JSON, and assert they match what atune exported. Skipped cleanly
//!   when Optuna is not importable, so the normal gate does not need Python.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::panic
)]

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use atune::optuna_compat;
use atune::space::{Distribution, ParamValue, Scale};
use atune::storage::JournalStorage;
use atune::study::{Direction, Study, StudyConfig, StudyReader};
use atune::trial::{FrozenTrial, TrialState};
use serde_json::Value;

const STUDY_ID: atune::id::StudyId = atune::id::StudyId::new(0);
const SINGLE_NAME: &str = "rich-single";
const MULTI_NAME: &str = "rich-multi";

/// Suggests the four distribution kinds on a fresh context.
fn suggest_all(ctx: &mut atune::TrialCtx<'_>) {
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
    let _ = ctx.suggest_cat("opt", &["adam", "sgd"]).unwrap();
    let _ = ctx.suggest_bool("norm").unwrap();
}

/// Builds a nontrivial single-objective study in `path`: four trials covering
/// every distribution kind, a complete trial with an intermediate curve, a
/// pruned trial (value = last intermediate), and a failed trial (with an error).
/// Drops the write handle on return so a reader can open the journal.
fn populate_single_objective(path: &Path) {
    let storage = Arc::new(JournalStorage::open(path).unwrap());
    let cfg = StudyConfig::new(SINGLE_NAME)
        .with_seed(7)
        .with_directions([Direction::Minimize])
        .unwrap();
    let study = Study::builder().storage(storage).create(cfg).unwrap();

    // #0 complete, with an intermediate curve.
    let mut ctx = study.ask().unwrap().unwrap();
    suggest_all(&mut ctx);
    ctx.report(10, &[0.8]).unwrap();
    ctx.report(20, &[0.5]).unwrap();
    study.tell(ctx, 0.42.into()).unwrap();

    // #1 complete, no intermediates.
    let mut ctx = study.ask().unwrap().unwrap();
    suggest_all(&mut ctx);
    study.tell(ctx, 0.30.into()).unwrap();

    // #2 pruned: its objective value is its last intermediate (0.55).
    let mut ctx = study.ask().unwrap().unwrap();
    suggest_all(&mut ctx);
    ctx.report(10, &[0.9]).unwrap();
    ctx.report(20, &[0.55]).unwrap();
    study.tell_pruned(ctx).unwrap();

    // #3 failed, with an error message.
    let mut ctx = study.ask().unwrap().unwrap();
    suggest_all(&mut ctx);
    study.tell_failed(ctx, "diverged: nan loss").unwrap();
}

/// Builds a two-objective study: two complete trials with `[loss, reward]`.
fn populate_multi_objective(path: &Path) {
    let storage = Arc::new(JournalStorage::open(path).unwrap());
    let cfg = StudyConfig::new(MULTI_NAME)
        .with_seed(1)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap()
        .with_metric_names(["loss", "reward"])
        .unwrap();
    let study = Study::builder().storage(storage).create(cfg).unwrap();

    for values in [[0.1, 9.0], [0.2, 8.0]] {
        let mut ctx = study.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-4..=1e-1, Scale::Log).unwrap();
        study.tell(ctx, values.to_vec().into()).unwrap();
    }
}

/// Loads the study in `path` read-only, as the CLI does.
fn load(path: &Path) -> StudyReader {
    let storage = Arc::new(JournalStorage::open_read_only(path).unwrap());
    StudyReader::load(storage, STUDY_ID).unwrap()
}

/// Exports a study to an in-memory op log, parsed one op per line.
fn export_ops(study: &StudyReader) -> Vec<Value> {
    let mut buf = Vec::new();
    optuna_compat::export_reader(study, &mut buf).unwrap();
    let text = String::from_utf8(buf).unwrap();
    text.lines()
        .map(|line| serde_json::from_str(line).expect("each op is one JSON object"))
        .collect()
}

// ---------------------------------------------------------------- structural

#[test]
fn structural_fidelity_reparses_without_python() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s.atj");
    populate_single_objective(&path);
    let ops = export_ops(&load(&path));

    // The op log opens with exactly one CREATE_STUDY (op 0), some study
    // user-attr ops (op 2), then one CREATE_TRIAL (op 4) per trial.
    assert_eq!(ops[0]["op_code"], 0, "first op is CREATE_STUDY");
    assert_eq!(ops[0]["study_name"], SINGLE_NAME);
    assert_eq!(ops[0]["directions"], serde_json::json!([1]));

    let creates: Vec<&Value> = ops.iter().filter(|op| op["op_code"] == 4).collect();
    assert_eq!(creates.len(), 4, "four trials");
    assert!(
        ops.iter()
            .filter(|op| op["op_code"] == 2)
            .all(|op| op["user_attr"].as_object().unwrap().len() == 1),
        "each SET_STUDY_USER_ATTR carries exactly one key (Optuna asserts it)"
    );

    // #0 complete, all four distribution kinds, an intermediate curve.
    let t0 = creates[0];
    assert_eq!(t0["state"], 1); // COMPLETE
    assert_eq!(t0["value"], 0.42);
    assert_eq!(t0["intermediate_values"]["10"], 0.8);
    assert_eq!(t0["intermediate_values"]["20"], 0.5);
    let dist_names: BTreeMap<String, String> = t0["distributions"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            let inner: Value = serde_json::from_str(v.as_str().unwrap()).unwrap();
            (k.clone(), inner["name"].as_str().unwrap().to_owned())
        })
        .collect();
    assert_eq!(dist_names["lr"], "FloatDistribution");
    assert_eq!(dist_names["units"], "IntDistribution");
    assert_eq!(dist_names["opt"], "CategoricalDistribution");
    assert_eq!(dist_names["norm"], "CategoricalDistribution");

    // #2 pruned: value is the last intermediate.
    let t2 = creates[2];
    assert_eq!(t2["state"], 2); // PRUNED
    assert_eq!(t2["value"], 0.55);

    // #3 failed: FAIL state, error flattened into user_attrs, no value.
    let t3 = creates[3];
    assert_eq!(t3["state"], 3); // FAIL
    assert!(t3["value"].is_null());
    assert_eq!(t3["user_attrs"]["atune:error"], "diverged: nan loss");
}

#[test]
fn cli_binary_exports_valid_optuna_ops() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s.atj");
    populate_single_objective(&path);

    // Default (no --optuna): the op log goes to stdout.
    let output = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["export", "--study"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let ops: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("valid op line"))
        .collect();
    assert_eq!(ops[0]["op_code"], 0);
    assert_eq!(ops.iter().filter(|op| op["op_code"] == 4).count(), 4);

    // --optuna <path> writes the same thing to a file.
    let out = dir.path().join("out.optuna.log");
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["export", "--study"])
        .arg(&path)
        .arg("--optuna")
        .arg(&out)
        .assert()
        .success();
    let file_text = std::fs::read_to_string(&out).unwrap();
    assert_eq!(file_text.trim(), text.trim());
}

#[test]
fn cli_export_of_missing_study_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nope.atj");
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["export", "--study"])
        .arg(&path)
        .assert()
        .failure()
        .code(2);
    // A pure query must not create the file.
    assert!(!path.exists(), "export must not create a missing journal");
}

// -------------------------------------------------------- real optuna 4.9

/// `true` if `python3 -c "import optuna"` succeeds — the gate for the round-trip.
fn optuna_importable() -> bool {
    Command::new("python3")
        .args(["-c", "import optuna"])
        .status()
        .is_ok_and(|status| status.success())
}

/// Loads `path` with Optuna and dumps its trials as JSON (via `python3`).
fn optuna_dump(path: &Path, study_name: &str) -> Value {
    let script = r#"
import optuna, json, sys
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
path, name = sys.argv[1], sys.argv[2]
storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(path))
study = optuna.load_study(study_name=name, storage=storage)
def single(t):
    try:
        return t.value
    except Exception:
        return None
trials = []
for t in study.get_trials(deepcopy=False):
    trials.append({
        "number": t.number,
        "state": t.state.name,
        "value": single(t),
        "values": t.values,
        "params": t.params,
        "intermediate_values": {str(k): v for k, v in t.intermediate_values.items()},
        "user_attrs": t.user_attrs,
    })
print(json.dumps({
    "version": optuna.__version__,
    "directions": [d.name for d in study.directions],
    "trials": trials,
}))
"#;
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(path)
        .arg(study_name)
        .output()
        .expect("run python3");
    assert!(
        output.status.success(),
        "python failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("python emitted JSON")
}

/// atune's own view of a trial's params, rendered the way the export does:
/// categorical by label, bool as a JSON boolean, numerics as numbers.
fn atune_params(trial: &FrozenTrial) -> BTreeMap<String, Value> {
    trial
        .params
        .iter()
        .map(|(name, value)| {
            let json = match value {
                ParamValue::F64(v) => serde_json::json!(v),
                ParamValue::I64(v) => serde_json::json!(v),
                ParamValue::Bool(b) => serde_json::json!(b),
                ParamValue::Cat(index) => match trial.distributions.get(name) {
                    Some(Distribution::Cat { choices }) => {
                        serde_json::json!(choices.label(*index).unwrap())
                    }
                    _ => panic!("categorical param without a Cat distribution"),
                },
            };
            (name.clone(), json)
        })
        .collect()
}

fn state_name(state: TrialState) -> &'static str {
    match state {
        TrialState::Complete => "COMPLETE",
        TrialState::Pruned => "PRUNED",
        TrialState::Failed => "FAIL",
        TrialState::Running | TrialState::Paused => "RUNNING",
        TrialState::Waiting => "WAITING",
    }
}

#[test]
fn optuna_4_9_loads_and_matches_single_objective() {
    if !optuna_importable() {
        eprintln!("skipping optuna round-trip: `python3 -c import optuna` failed");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    let optuna_log = dir.path().join("s.optuna.log");
    populate_single_objective(&atj);

    let study = load(&atj);
    let mut file = std::fs::File::create(&optuna_log).unwrap();
    optuna_compat::export_reader(&study, &mut file).unwrap();
    drop(file);

    let dump = optuna_dump(&optuna_log, SINGLE_NAME);
    eprintln!(
        "optuna {} loaded {} trials, directions {}",
        dump["version"],
        dump["trials"].as_array().unwrap().len(),
        dump["directions"]
    );
    assert_eq!(dump["directions"], serde_json::json!(["MINIMIZE"]));

    let view = study.snapshot().view();
    let mut atune_trials: Vec<FrozenTrial> = view.all().cloned().collect();
    atune_trials.sort_by_key(|trial| trial.number.get());
    let optuna_trials = dump["trials"].as_array().unwrap();
    assert_eq!(atune_trials.len(), optuna_trials.len(), "same trial count");

    for (mine, theirs) in atune_trials.iter().zip(optuna_trials) {
        assert_eq!(theirs["number"], mine.number.get());
        assert_eq!(
            theirs["state"],
            state_name(mine.state),
            "state of #{}",
            mine.number.get()
        );

        // Objective value: atune's `objective_value` (pruned = last intermediate).
        match mine.single_objective_value() {
            Some(v) => assert_eq!(theirs["value"], v, "value of #{}", mine.number.get()),
            None => assert!(theirs["value"].is_null(), "value of #{}", mine.number.get()),
        }

        // Params match by external representation (categorical by label).
        let mine_params = atune_params(mine);
        let theirs_params = theirs["params"].as_object().unwrap();
        assert_eq!(
            theirs_params.len(),
            mine_params.len(),
            "param count of #{}",
            mine.number.get()
        );
        for (name, expected) in &mine_params {
            assert_eq!(
                &theirs_params[name],
                expected,
                "param {name} of #{}",
                mine.number.get()
            );
        }

        // Intermediate values match (objective 0's curve, keyed by step string).
        let mut mine_inter = serde_json::Map::new();
        for (step, values) in &mine.intermediates {
            mine_inter.insert(step.to_string(), serde_json::json!(values[0]));
        }
        assert_eq!(
            theirs["intermediate_values"],
            Value::Object(mine_inter),
            "intermediates of #{}",
            mine.number.get()
        );

        // The failed trial keeps its error in Optuna user_attrs.
        if mine.state == TrialState::Failed {
            assert_eq!(
                theirs["user_attrs"]["atune:error"],
                mine.error.clone().unwrap()
            );
        }
    }
}

#[test]
fn optuna_4_9_loads_and_matches_multi_objective() {
    if !optuna_importable() {
        eprintln!("skipping optuna round-trip: `python3 -c import optuna` failed");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("m.atj");
    let optuna_log = dir.path().join("m.optuna.log");
    populate_multi_objective(&atj);

    let study = load(&atj);
    let mut file = std::fs::File::create(&optuna_log).unwrap();
    optuna_compat::export_reader(&study, &mut file).unwrap();
    drop(file);

    let dump = optuna_dump(&optuna_log, MULTI_NAME);
    assert_eq!(
        dump["directions"],
        serde_json::json!(["MINIMIZE", "MAXIMIZE"])
    );

    let view = study.snapshot().view();
    let mut atune_trials: Vec<FrozenTrial> = view.all().cloned().collect();
    atune_trials.sort_by_key(|trial| trial.number.get());
    let optuna_trials = dump["trials"].as_array().unwrap();
    assert_eq!(atune_trials.len(), optuna_trials.len());

    for (mine, theirs) in atune_trials.iter().zip(optuna_trials) {
        assert_eq!(theirs["state"], "COMPLETE");
        let expected: Vec<f64> = mine.values.clone().unwrap();
        let got: Vec<f64> = theirs["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(got, expected, "values of #{}", mine.number.get());
    }
}
