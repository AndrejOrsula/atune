#![allow(
    clippy::expect_used,
    clippy::float_cmp,
    clippy::panic,
    clippy::unwrap_used,
    missing_docs,
    reason = "cross-surface fixture checks use direct exact assertions"
)]
//! End-to-end checks over the immutable canonical journals.
//!
//! Every command gets a private copy of a manifest- and byte-verified
//! fixture. The copy matters because the Optuna writer is intentionally a
//! writable consumer even though the source-facing CLI path is read-only.

use assert_cmd::Command;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Output;
use tempfile::TempDir;

const FIXTURE_DIR: &str = "../atune_core/tests/fixtures/canonical";
const MANIFEST_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../atune_core/tests/fixtures/canonical/manifest.json"
));
const SINGLE_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../atune_core/tests/fixtures/canonical/single.atj"
));
const MULTI_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../atune_core/tests/fixtures/canonical/multi.atj"
));

fn fixture_bytes(name: &str) -> &'static [u8] {
    match name {
        "single.atj" => SINGLE_BYTES,
        "multi.atj" => MULTI_BYTES,
        _ => panic!("fixture is not embedded in the canonical manifest: {name}"),
    }
}
fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURE_DIR)
        .join(name)
}

fn manifest() -> Value {
    let path = fixture_path("manifest.json");
    let source = std::fs::read(&path).expect("read canonical fixture manifest");
    assert_eq!(
        source, MANIFEST_BYTES,
        "checked-in canonical manifest differs from embedded bytes"
    );
    serde_json::from_slice(MANIFEST_BYTES).expect("decode canonical fixture manifest")
}

fn verified_fixture_path(manifest: &Value, key: &str) -> PathBuf {
    let expected_name = format!("{key}.atj");
    let manifest_name = manifest
        .get(key)
        .and_then(|entry| entry.get("file"))
        .and_then(Value::as_str)
        .expect("canonical manifest fixture path");
    assert_eq!(
        manifest_name, expected_name,
        "canonical manifest path changed"
    );

    let path = fixture_path(manifest_name);
    let source = std::fs::read(&path).expect("read canonical fixture");
    assert_eq!(
        source,
        fixture_bytes(manifest_name),
        "checked-in canonical fixture differs from embedded bytes"
    );
    path
}

fn verified_fixture(name: &str) -> PathBuf {
    let manifest = manifest();
    match name {
        "single.atj" => verified_fixture_path(&manifest, "single"),
        "multi.atj" => verified_fixture_path(&manifest, "multi"),
        _ => panic!("fixture is not listed in the canonical manifest: {name}"),
    }
}
/// Copies an immutable source before handing it to any CLI consumer.
fn copied_fixture(name: &str) -> (TempDir, PathBuf, Vec<u8>) {
    let _source = verified_fixture(name);
    let temp = tempfile::tempdir().expect("create CLI fixture temp directory");
    let copy = temp.path().join(name);
    std::fs::write(&copy, fixture_bytes(name)).expect("copy embedded CLI fixture");
    let before = std::fs::read(&copy).expect("read copied canonical CLI fixture");
    assert_eq!(
        before,
        fixture_bytes(name),
        "copied canonical fixture must retain identical bytes"
    );
    (temp, copy, before)
}

fn run(command: &str, study: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::cargo_bin("atune").expect("locate atune binary");
    cmd.arg(command).arg("--study").arg(study).args(args);
    cmd.output().expect("run atune command")
}

fn successful_stdout(output: Output, command: &str) -> String {
    assert!(
        output.status.success(),
        "{command} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("CLI output is UTF-8")
}

fn trial(trials: &[Value], number: u64) -> &Value {
    trials
        .iter()
        .find(|trial| trial.get("number").and_then(Value::as_u64) == Some(number))
        .unwrap_or_else(|| panic!("missing trial #{number}"))
}

fn optuna_trial_ops(path: &Path) -> Vec<Value> {
    let ops: Vec<Value> = std::fs::read_to_string(path)
        .expect("read Optuna export")
        .lines()
        .map(|line| serde_json::from_str(line).expect("decode Optuna operation"))
        .filter(|op: &Value| op.get("op_code").and_then(Value::as_i64) == Some(4))
        .collect();
    assert!(
        ops.iter()
            .all(|op| op["user_attrs"].get("atune:constraints").is_none())
    );
    ops
}

#[test]
fn canonical_manifest_anchors_cli_fixture_paths_and_bytes() {
    let manifest = manifest();
    assert_eq!(manifest.get("format").and_then(Value::as_u64), Some(1));
    let _single = verified_fixture_path(&manifest, "single");
    let _multi = verified_fixture_path(&manifest, "multi");
}

#[test]
fn cli_single_fixture_keeps_the_constrained_identity_across_read_surfaces() {
    let (temp, study, before) = copied_fixture("single.atj");

    let best_text = successful_stdout(run("best", &study, &[]), "best");
    assert!(best_text.contains("best trial #1: f = 0.5"), "{best_text}");
    assert!(best_text.contains("x = 0") && best_text.contains("y = 1"));

    let best_json: Value = serde_json::from_str(&successful_stdout(
        run("best", &study, &["--format", "json"]),
        "best --format json",
    ))
    .expect("decode best JSON");
    assert_eq!(best_json["number"], serde_json::json!(1));
    assert_eq!(best_json["state"], serde_json::json!("complete"));
    assert_eq!(best_json["value"], serde_json::json!(0.5));
    assert_eq!(best_json["values"], serde_json::json!([0.5]));

    let trials: Vec<Value> = serde_json::from_str(&successful_stdout(
        run("trials", &study, &["--format", "json"]),
        "trials --format json",
    ))
    .expect("decode trials JSON");
    assert_eq!(trials.len(), 45);
    assert_eq!(trial(&trials, 0)["value"], serde_json::json!(-99.5));
    assert_eq!(trial(&trials, 0)["state"], serde_json::json!("complete"));
    assert_eq!(trial(&trials, 1)["values"], serde_json::json!([0.5]));
    assert_eq!(trial(&trials, 42)["state"], serde_json::json!("complete"));
    assert_eq!(trial(&trials, 43)["state"], serde_json::json!("complete"));
    assert_eq!(trial(&trials, 44)["state"], serde_json::json!("pruned"));
    assert_eq!(trial(&trials, 44)["value"], Value::Null);
    assert_eq!(
        trial(&trials, 44)["values"],
        serde_json::json!([52.0, -52.0])
    );

    let report_path = temp.path().join("single-report.html");
    let report_arg = report_path.to_str().expect("report path is UTF-8");
    successful_stdout(run("report", &study, &["--out", report_arg]), "report");
    let html = std::fs::read_to_string(&report_path).expect("read HTML report");
    assert!(html.contains("<strong>Trial #1</strong>"), "{html}");
    assert!(html.contains("objective = <code>0.5</code>"), "{html}");
    assert!(html.contains("<h2>Trials (45)</h2>"), "{html}");

    let importance = successful_stdout(run("importance", &study, &[]), "importance");
    let importance_again = successful_stdout(run("importance", &study, &[]), "importance again");
    assert_eq!(importance, importance_again);
    assert!(importance.contains("parameter") && importance.contains("importance"));
    assert!(importance.lines().any(|line| line.starts_with("x ")));
    assert!(importance.lines().any(|line| line.starts_with("y ")));

    let doctor = run("doctor", &study, &["--format", "json"]);
    assert!(
        doctor.status.success() || doctor.status.code() == Some(3),
        "doctor failed: {}",
        String::from_utf8_lossy(&doctor.stderr)
    );
    let doctor_json: Value = serde_json::from_slice(&doctor.stdout).expect("decode doctor JSON");
    assert_eq!(doctor_json["completed"], serde_json::json!(44));
    assert_eq!(doctor_json["insufficient_data"], serde_json::json!(false));
    let doctor_again = run("doctor", &study, &["--format", "json"]);
    assert!(
        doctor_again.status.success() || doctor_again.status.code() == Some(3),
        "doctor repeat failed: {}",
        String::from_utf8_lossy(&doctor_again.stderr)
    );
    let doctor_again_json: Value =
        serde_json::from_slice(&doctor_again.stdout).expect("decode repeated doctor JSON");
    assert_eq!(doctor_json, doctor_again_json);

    let export_path = temp.path().join("single-optuna.jsonl");
    let export_arg = export_path.to_str().expect("export path is UTF-8");
    successful_stdout(
        run("export", &study, &["--optuna", export_arg]),
        "export --optuna",
    );
    let exports = optuna_trial_ops(&export_path);
    assert_eq!(exports.len(), 45);
    assert_eq!(exports[0]["value"], serde_json::json!(-99.5));
    assert_eq!(
        exports[0]["system_attrs"]["constraints"],
        serde_json::json!([1.0])
    );
    assert!(exports[0]["user_attrs"]["atune:tune_replicates"].is_array());
    assert_eq!(exports[1]["value"], serde_json::json!(0.5));
    assert_eq!(
        exports[1]["system_attrs"]["constraints"],
        serde_json::json!([-1.0])
    );
    assert!(exports[42]["system_attrs"].get("constraints").is_none());
    assert!(exports[43]["system_attrs"].get("constraints").is_none());
    assert_eq!(exports[44]["state"], serde_json::json!(2));
    assert_eq!(exports[44]["value"], Value::Null);
    assert_eq!(exports[44]["values"], serde_json::json!([52.0, -52.0]));

    assert_eq!(
        std::fs::read(&study).expect("read copied fixture after CLI reads"),
        before
    );
}

#[test]
fn cli_multi_fixture_keeps_the_feasible_front_across_read_surfaces() {
    let (temp, study, before) = copied_fixture("multi.atj");

    let best_text = successful_stdout(run("best", &study, &[]), "multi best");
    assert!(best_text.contains("no single best trial: this study has 2 objectives"));
    assert!(best_text.contains("pareto front — 2 trial(s):"));
    assert!(!best_text.contains("least-violating"));
    assert!(!best_text.contains("no feasible trial"));
    // The malformed-width trial remains visible in `trials`, but is excluded
    // from the ranked Pareto front.
    assert!(!best_text.contains("#7:"));
    let one = best_text.find("#1: [1, 10]").expect("front trial #1");
    let two = best_text.find("#2: [2, 20]").expect("front trial #2");
    assert!(one < two);

    let best_json = successful_stdout(
        run("best", &study, &["--format", "json"]),
        "multi best --format json",
    );
    assert_eq!(best_json.trim(), "null");

    let trials_text = successful_stdout(run("trials", &study, &[]), "multi trials");
    assert!(trials_text.contains("front"));
    let one_row = trials_text
        .lines()
        .find(|line| line.contains("    1") && line.contains("front"))
        .expect("trials row for front trial #1");
    let two_row = trials_text
        .lines()
        .find(|line| line.contains("    2") && line.contains("front"))
        .expect("trials row for front trial #2");
    assert!(one_row.contains("[1, 10]") && two_row.contains("[2, 20]"));

    let trials: Vec<Value> = serde_json::from_str(&successful_stdout(
        run("trials", &study, &["--format", "json"]),
        "multi trials --format json",
    ))
    .expect("decode multi trials JSON");
    assert_eq!(trials.len(), 8);
    assert_eq!(trial(&trials, 0)["values"], serde_json::json!([0.0, 100.0]));
    assert_eq!(trial(&trials, 5)["state"], serde_json::json!("complete"));
    assert_eq!(trial(&trials, 6)["state"], serde_json::json!("complete"));
    assert_eq!(trial(&trials, 7)["state"], serde_json::json!("pruned"));
    assert_eq!(trial(&trials, 7)["value"], serde_json::json!(52.0));
    assert_eq!(trial(&trials, 7)["values"], serde_json::json!([52.0]));

    let report_path = temp.path().join("multi-report.html");
    let report_arg = report_path.to_str().expect("report path is UTF-8");
    successful_stdout(
        run("report", &study, &["--out", report_arg]),
        "multi report",
    );
    let html = std::fs::read_to_string(&report_path).expect("read multi HTML report");
    assert!(html.contains("<h2>Pareto front (2)</h2>"), "{html}");
    assert!(!html.contains("No feasible trial; showing the least-violating front."));
    let one = html
        .find("<tr><td><code>1</code></td><td><code>[1, 10]</code>")
        .expect("HTML front trial #1");
    let two = html
        .find("<tr><td><code>2</code></td><td><code>[2, 20]</code>")
        .expect("HTML front trial #2");
    assert!(one < two);

    let export_path = temp.path().join("multi-optuna.jsonl");
    let export_arg = export_path.to_str().expect("export path is UTF-8");
    successful_stdout(
        run("export", &study, &["--optuna", export_arg]),
        "multi export --optuna",
    );
    let exports = optuna_trial_ops(&export_path);
    assert_eq!(exports.len(), 8);
    assert_eq!(exports[0]["values"], serde_json::json!([0.0, 100.0]));
    assert_eq!(
        exports[0]["system_attrs"]["constraints"],
        serde_json::json!([1.0])
    );
    assert_eq!(exports[1]["values"], serde_json::json!([1.0, 10.0]));
    assert_eq!(exports[2]["values"], serde_json::json!([2.0, 20.0]));
    assert_eq!(
        exports[1]["system_attrs"]["constraints"],
        serde_json::json!([-1.0])
    );
    assert_eq!(
        exports[2]["system_attrs"]["constraints"],
        serde_json::json!([-1.0])
    );
    assert!(exports[5]["system_attrs"].get("constraints").is_none());
    assert!(exports[6]["system_attrs"].get("constraints").is_none());
    assert_eq!(exports[7]["value"], Value::Null);
    assert_eq!(exports[7]["values"], serde_json::json!([52.0]));

    assert_eq!(
        std::fs::read(&study).expect("read copied multi fixture after CLI reads"),
        before
    );
}
