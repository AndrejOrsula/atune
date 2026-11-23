//! Fidelity tests for `atune export --optuna` and `atune::optuna_compat`.
//!
//! Two layers:
//!
//! - **Always-run, pure-Rust structural checks**: build a nontrivial atune
//!   study, export it, and re-parse the op log with `serde_json` — so the format
//!   is guarded on every `cargo test` without needing Python.
//! - **A gated real round-trip**: export the same study to a file and shell out
//!   to `python3 -c "import optuna; ..."` (pinned Optuna 5.0.0), load it with
//!   `optuna.load_study(JournalStorage(JournalFileBackend(path)))`, dump the
//!   trials as JSON, and assert they match what atune exported. Explicitly ignored
//!   outside the pinned environment; missing/wrong Optuna fails when invoked.

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "fixture builders and the shared interop helper outside `#[test]` unwrap and assert directly"
)]

mod interop_support;

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use atune::id::StudyId;
use atune::space::{CatChoiceValue, CatChoices, Distribution, ParamValue, Scale};
use atune::storage::JournalStorage;
use atune::study::{Direction, Study, StudyConfig, StudyReader};
use atune::trial::{FrozenTrial, TrialState};
use atune::{TrialCtx, optuna_compat};
use serde_json::Value;
use std::fs;
use std::fs::File;
use std::io::Cursor;

const STUDY_ID: StudyId = StudyId::new(0);
const SINGLE_NAME: &str = "rich-single";
const MULTI_NAME: &str = "rich-multi";

/// Suggests the four distribution kinds on a fresh context, the categorical
/// both as labels and as typed scalars.
fn suggest_all(ctx: &mut TrialCtx<'_>) {
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
    let _ = ctx.suggest_cat("opt", &["adam", "sgd"]).unwrap();
    let width = Distribution::new_with_categorical_choices(
        CatChoices::try_new_with_typed_choices([
            ("32", CatChoiceValue::I64(32)),
            ("0.5", CatChoiceValue::F64(0.5)),
            ("True", CatChoiceValue::Bool(true)),
        ])
        .unwrap(),
    );
    let _ = ctx.suggest("width", &width).unwrap();
    let _ = ctx.suggest_bool("norm").unwrap();
}

/// Builds a nontrivial single-objective study in `path`: four trials covering
/// every distribution kind, a complete trial with an intermediate curve, a
/// pruned trial (value = last intermediate), and a failed trial (with an error).
/// Drops the write handle on return so a reader can open the journal.
fn populate_single_objective(path: &Path) {
    let storage = Arc::new(JournalStorage::try_new(path).unwrap());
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
    let storage = Arc::new(JournalStorage::try_new(path).unwrap());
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
    let storage = Arc::new(JournalStorage::try_new_read_only(path).unwrap());
    StudyReader::try_new(storage, STUDY_ID).unwrap()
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
    let [t0, _, t2, t3] = creates.as_slice() else {
        panic!("four trials (expected length 4, got {})", creates.len());
    };
    assert!(
        ops.iter()
            .filter(|op| op["op_code"] == 2)
            .all(|op| op["user_attr"].as_object().unwrap().len() == 1),
        "each SET_STUDY_USER_ATTR carries exactly one key (Optuna asserts it)"
    );

    // #0 complete, all four distribution kinds, an intermediate curve.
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
    assert_eq!(t2["state"], 2); // PRUNED
    assert_eq!(t2["value"], 0.55);

    // #3 failed: FAIL state, error flattened into user_attrs, no value.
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
    let file_text = fs::read_to_string(&out).unwrap();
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

// -------------------------------------------------------- real optuna 5.0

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
    let output = Command::new(interop_support::pinned_python())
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
/// categorical by its typed payload, bool as a JSON boolean, numerics as
/// numbers.
fn atune_params(trial: &FrozenTrial) -> BTreeMap<String, Value> {
    trial
        .params
        .iter()
        .map(|(name, value)| {
            let json = param_value_json(trial, name, value);
            (name.clone(), json)
        })
        .collect()
}

fn param_value_json(trial: &FrozenTrial, name: &str, value: &ParamValue) -> Value {
    match value {
        ParamValue::F64(v) => serde_json::json!(v),
        ParamValue::I64(v) => serde_json::json!(v),
        ParamValue::Bool(b) => serde_json::json!(b),
        ParamValue::Cat(index) => categorical_value_json(trial, name, *index),
    }
}

fn categorical_value_json(trial: &FrozenTrial, name: &str, index: u32) -> Value {
    match trial.distributions.get(name) {
        Some(Distribution::Cat { choices }) => match choices.value(index).unwrap() {
            CatChoiceValue::Bool(value) => serde_json::json!(value),
            CatChoiceValue::I64(value) => serde_json::json!(value),
            CatChoiceValue::F64(value) => serde_json::json!(value),
            CatChoiceValue::String(value) => serde_json::json!(value),
        },
        _ => panic!("categorical param without a Cat distribution"),
    }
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
#[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
fn optuna_5_0_loads_and_matches_single_objective() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    let optuna_log = dir.path().join("s.optuna.log");
    populate_single_objective(&atj);

    let study = load(&atj);
    let mut file = File::create(&optuna_log).unwrap();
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

    let trial_pairs = atune_trials.iter().zip(optuna_trials);
    for (mine, theirs) in trial_pairs {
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
        for intermediate in &mine.intermediates {
            mine_inter.insert(
                intermediate.step.to_string(),
                serde_json::json!(intermediate.values[0]),
            );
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
#[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
fn optuna_5_0_loads_and_matches_multi_objective() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("m.atj");
    let optuna_log = dir.path().join("m.optuna.log");
    populate_multi_objective(&atj);

    let study = load(&atj);
    let mut file = File::create(&optuna_log).unwrap();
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

    let trial_pairs = atune_trials.iter().zip(optuna_trials);
    for (mine, theirs) in trial_pairs {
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

/// Load both formats under a non-UTC local zone and resume each with both samplers.
#[test]
#[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
fn optuna_5_0_constrained_journal_and_rdb_resume_without_warnings() {
    use atune::clock::ManualClock;
    use atune::storage::MemStorage;

    let clock = Arc::new(ManualClock::new(1_609_459_200_123));
    let storage = Arc::new(MemStorage::new_with_clock(Arc::<ManualClock>::clone(
        &clock,
    )));
    let study = Study::builder()
        .storage(storage)
        .clock(Arc::<ManualClock>::clone(&clock))
        .create(
            StudyConfig::new("constrained")
                .with_directions([Direction::Minimize, Direction::Maximize])
                .unwrap(),
        )
        .unwrap();
    for x in [0.2, 0.4, 0.6, 0.8] {
        let mut ctx = study.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
        ctx.record_constraints(&[x - 0.5, 0.25 - x]).unwrap();
        clock.advance(1234);
        study.tell(ctx, vec![x * x, x].into()).unwrap();
    }
    let expected: Vec<Value> = study.snapshot().unwrap().view().all().map(|trial| {
        serde_json::json!({"constraints": trial.constraints, "start": trial.created_at_millis, "complete": trial.finished_at_millis})
    }).collect();
    let dir = tempfile::tempdir().unwrap();
    let journal = dir.path().join("constrained.journal");
    let rdb = dir.path().join("constrained.db");
    optuna_compat::export_study(&study, File::create(&journal).unwrap()).unwrap();
    optuna_compat::export_study_rdb(&study, &rdb).unwrap();
    let script = CONSTRAINED_ROUNDTRIP_SCRIPT;
    let output = Command::new(interop_support::pinned_python())
        .args(["-c", script])
        .arg(&journal)
        .arg(&rdb)
        .arg(serde_json::to_string(&expected).unwrap())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "Python interop oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        result["checks"],
        serde_json::json!([
            "journal:NSGAIISampler",
            "journal:TPESampler",
            "rdb:NSGAIISampler",
            "rdb:TPESampler"
        ])
    );
    assert_eq!(result["forced_timezone"], cfg!(unix));
    if cfg!(unix) {
        assert_eq!(result["timezone"], "EST");
    }
}

// Python oracle kept separate so the Rust setup and assertions remain readable.
const CONSTRAINED_ROUNDTRIP_SCRIPT: &str = r#"
import json, os, shutil, sqlite3, sys, time, warnings
from datetime import datetime, timezone
import optuna
assert optuna.__version__ == "5.0.0", optuna.__version__
warnings.simplefilter("error")
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
forced_timezone = hasattr(time, "tzset")
if forced_timezone:
    os.environ["TZ"] = "EST5"
    time.tzset()
    assert time.timezone == 5 * 3600
expected = json.loads(sys.argv[3])
def storage(path, kind):
    if kind == "journal":
        return optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(path))
    return "sqlite:///" + os.path.abspath(path)
def utc(millis):
    return datetime.fromtimestamp(millis / 1000, tz=timezone.utc)
def objective(trial):
    x = trial.suggest_float("x", 0.0, 1.0)
    trial.set_constraint("0", x - 0.5)
    trial.set_constraint("1", 0.25 - x)
    return x * x, x
checks = []
for kind, path in zip(("journal", "rdb"), sys.argv[1:3]):
    loaded = optuna.load_study(study_name="constrained", storage=storage(path, kind))
    assert [d.name for d in loaded.directions] == ["MINIMIZE", "MAXIMIZE"]
    assert len(loaded.trials) == len(expected)
    if kind == "journal":
        with open(path, encoding="utf-8") as source:
            records = [json.loads(line) for line in source]
        records = [r for r in records if r["op_code"] == 4]
        for record, truth in zip(records, expected):
            for field, key in (("datetime_start", "start"), ("datetime_complete", "complete")):
                assert record[field].endswith("+00:00"), record[field]
                assert datetime.fromisoformat(record[field]) == utc(truth[key])
            assert record["system_attrs"]["constraints"] == truth["constraints"]
            assert "atune:constraints" not in record["user_attrs"]
    else:
        with sqlite3.connect(path) as connection:
            assert connection.execute("SELECT schema_version, library_version FROM version_info").fetchone() == (12, "5.0.0")
            assert connection.execute("SELECT version_num FROM alembic_version").fetchone() == ("v3.2.0.a",)
            assert connection.execute("SELECT COUNT(*) FROM trial_system_attributes WHERE key='constraints'").fetchone()[0] == len(expected)
            assert connection.execute("SELECT COUNT(*) FROM trial_user_attributes WHERE key='atune:constraints'").fetchone()[0] == 0
            rows = connection.execute("SELECT datetime_start, datetime_complete FROM trials ORDER BY number").fetchall()
            for row, truth in zip(rows, expected):
                for text, key in zip(row, ("start", "complete")):
                    assert datetime.fromisoformat(text) == utc(truth[key]).replace(tzinfo=None)
                    assert "+" not in text and "T" not in text, text
    for trial, truth in zip(loaded.trials, expected):
        assert trial.constraints == {str(i): c for i, c in enumerate(truth["constraints"])}
        for actual, key in ((trial.datetime_start, "start"), (trial.datetime_complete, "complete")):
            instant = utc(truth[key])
            wanted = instant.astimezone().replace(tzinfo=None)
            assert actual == wanted, (kind, actual, wanted)
    for name in ("NSGAIISampler", "TPESampler"):
        copied = path + "." + name
        shutil.copyfile(path, copied)
        sampler = (optuna.samplers.NSGAIISampler(seed=7, population_size=2) if name == "NSGAIISampler"
                   else optuna.samplers.TPESampler(seed=7, n_startup_trials=0))
        resumed = optuna.load_study(study_name="constrained", storage=storage(copied, kind), sampler=sampler)
        resumed.optimize(objective, n_trials=4)
        assert len(resumed.trials) == len(expected) + 4
        for trial in resumed.trials[len(expected):]:
            x = trial.params["x"]
            assert trial.constraints == {"0": x - 0.5, "1": 0.25 - x}
        checks.append(kind + ":" + name)
print(json.dumps({"version": optuna.__version__, "checks": checks, "timezone": time.tzname[0], "forced_timezone": forced_timezone}))
"#;

/// Writes an Optuna 5.0.0 journal (path `argv[1]`) whose multi-objective study
/// holds pruned trials with and without objective vectors.
const PRUNED_VECTORS_SCRIPT: &str = r#"
import sys
import optuna
from optuna.distributions import FloatDistribution
from optuna.trial import TrialState, create_trial
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
storage = optuna.storages.JournalStorage(
    optuna.storages.journal.JournalFileBackend(sys.argv[1]))
study = optuna.create_study(
    study_name="pruned-vectors", directions=["minimize", "maximize"], storage=storage)
x = FloatDistribution(0.0, 1.0)
study.add_trial(create_trial(state=TrialState.PRUNED, values=[0.7, 3.0],
    params={"x": 0.25}, distributions={"x": x}, intermediate_values={2: 0.55}))
study.add_trial(create_trial(state=TrialState.PRUNED,
    params={"x": 0.5}, distributions={"x": x}, intermediate_values={1: 0.4}))
study.add_trial(create_trial(state=TrialState.COMPLETE, values=[1.0, 2.0],
    params={"x": 0.75}, distributions={"x": x}))
"#;

/// Reads an Optuna RDB file (`argv[1]`, study `argv[2]`) and prints each
/// trial's state, values and intermediate steps as JSON.
const RDB_DUMP_SCRIPT: &str = r#"
import json, os, sys
import optuna
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
study = optuna.load_study(study_name=sys.argv[2],
    storage="sqlite:///" + os.path.abspath(sys.argv[1]))
print(json.dumps({"trials": [
    {"state": t.state.name, "values": t.values,
     "intermediate_values": {str(k): v for k, v in t.intermediate_values.items()}}
    for t in study.get_trials(deepcopy=False)]}))
"#;

/// /: a multi-objective pruned trial's objective vector survives a
/// real Optuna 5.0.0 journal, atune's import into a durable journal, and
/// atune's journal and RDB exports read back by Optuna 5.0.0. A pruned trial
/// without values keeps none in atune and exports as Optuna's own `tell` would.
#[test]
#[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
fn optuna_5_0_pruned_objective_vectors_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.optuna.log");
    let status = Command::new(interop_support::pinned_python())
        .arg("-c")
        .arg(PRUNED_VECTORS_SCRIPT)
        .arg(&source)
        .status()
        .expect("run python3");
    assert!(status.success(), "python failed to write the journal");

    let atj = dir.path().join("imported.atj");
    {
        let storage = JournalStorage::try_new(&atj).unwrap();
        let text = fs::read(&source).unwrap();
        let report = optuna_compat::import_journal(Cursor::new(text), &storage).unwrap();
        assert_eq!((report.studies, report.trials), (1, 3));
    }
    let study = load(&atj);
    let view = study.snapshot().view();
    let mut trials: Vec<FrozenTrial> = view.all().cloned().collect();
    trials.sort_by_key(|trial| trial.number.get());
    let atune: Vec<_> = trials
        .iter()
        .map(|trial| (trial.state, trial.values.clone()))
        .collect();
    assert_eq!(
        atune,
        vec![
            (TrialState::Pruned, Some(vec![0.7, 3.0])),
            (TrialState::Pruned, None),
            (TrialState::Complete, Some(vec![1.0, 2.0])),
        ]
    );

    // A pruned trial without values exports its last intermediate as its
    // value, exactly as Optuna 5.0.0's own `tell` registers one
    // (`optuna/study/_tell.py`), whatever the objective count.
    let expected = serde_json::json!([
        {"state": "PRUNED", "values": [0.7, 3.0], "intermediate_values": {"2": 0.55}},
        {"state": "PRUNED", "values": [0.4], "intermediate_values": {"1": 0.4}},
        {"state": "COMPLETE", "values": [1.0, 2.0], "intermediate_values": {}},
    ]);
    let pick = |dump: &Value| -> Value {
        dump["trials"]
            .as_array()
            .unwrap()
            .iter()
            .map(|trial| {
                serde_json::json!({
                    "state": trial["state"],
                    "values": trial["values"],
                    "intermediate_values": trial["intermediate_values"],
                })
            })
            .collect()
    };

    let journal = dir.path().join("export.optuna.log");
    let mut file = File::create(&journal).unwrap();
    optuna_compat::export_reader(&study, &mut file).unwrap();
    drop(file);
    assert_eq!(pick(&optuna_dump(&journal, "pruned-vectors")), expected);

    let rdb = dir.path().join("export.db");
    optuna_compat::export_reader_rdb(&study, &rdb).unwrap();
    let output = Command::new(interop_support::pinned_python())
        .arg("-c")
        .arg(RDB_DUMP_SCRIPT)
        .arg(&rdb)
        .arg("pruned-vectors")
        .output()
        .expect("run python3");
    assert!(
        output.status.success(),
        "python failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let dump: Value = serde_json::from_slice(&output.stdout).expect("python emitted JSON");
    assert_eq!(pick(&dump), expected);
}
