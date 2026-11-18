#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test helpers may unwrap"
)]
//! End-to-end tests for `atune doctor` — its two CLI-level requirements
//! made executable:
//!
//! - **exit status**: `0` when nothing is found, `3` when a finding is
//!   reported, in both output formats — the contract that lets a nightly
//!   sweep fail on a pressed bound without parsing anything;
//! - **an imported Optuna journal is a first-class patient** (the adoption
//!   hook): the pressed study below round-trips through `atune export
//!   --optuna` and `atune import`, and `atune doctor` reports the *same*
//!   finding on the imported copy.
//!
//! The study is written through the storage seam directly rather than
//! sampled, because the finding under test is a property of *recorded
//! values* (four best trials pressed into the outer band), and a sampler
//! cannot be told where to put them.

use assert_cmd::Command;
use atune::atune_core::id::StudyId;
use atune::atune_core::space::{Distribution, ParamValue};
use atune::atune_core::storage::{JournalStorage, ParamWrite, Storage};
use atune::atune_core::study::StudyConfig;
use atune::atune_core::trial::TrialState;
use serde_json::Value;
use std::path::Path;
use tempfile::TempDir;

fn atune() -> Command {
    Command::cargo_bin("atune").expect("the `atune` binary is built by the test harness")
}

/// Writes one complete trial recording `(x = value, objective)`.
fn write_trial(storage: &JournalStorage, study: StudyId, value: f64, objective: f64) {
    write_point(storage, study, &[("x", value)], objective);
}

/// Writes one complete trial recording each `(name, value)` of `point`, every
/// one in `uniform(0, 100)`, and `objective`.
fn write_point(storage: &JournalStorage, study: StudyId, point: &[(&str, f64)], objective: f64) {
    let record = storage.create_trial(study, None).unwrap();
    assert!(
        storage
            .try_transition(record.id, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    let params: Vec<_> = point
        .iter()
        .map(|&(name, value)| ParamWrite {
            name: name.to_owned(),
            distribution: Distribution::try_new_with_float(0.0, 100.0).unwrap(),
            value: ParamValue::F64(value),
        })
        .collect();
    storage.write_params(record.id, &params).unwrap();
    storage.set_values(record.id, &[objective]).unwrap();
    assert!(
        storage
            .try_transition(record.id, TrialState::Running, TrialState::Complete)
            .unwrap()
    );
}

/// A 16-trial study whose four best (lowest-objective) trials all sit at
/// `x = 99`, deep in `uniform(0, 100)`'s outer band — the same shape
/// `diagnose`'s own unit test uses, persisted to a real journal.
fn write_pressed_study(path: &Path) {
    let storage = JournalStorage::try_new(path).unwrap();
    let study = storage.create_study(StudyConfig::new("pressed")).unwrap();
    for i in 0..16_u32 {
        let value = if i < 4 { 99.0 } else { 50.0 };
        write_trial(&storage, study, value, f64::from(i));
    }
}

/// A 16-trial study with nothing to report: the best trials are interior
/// *and* spread across the range (a tight top set would legitimately earn an
/// `Interior` could-be-narrowed finding — this study must dodge every rule,
/// not only the boundary one).
fn write_clean_study(path: &Path) {
    let storage = JournalStorage::try_new(path).unwrap();
    let study = storage.create_study(StudyConfig::new("clean")).unwrap();
    let top = [10.0, 25.0, 45.0, 80.0];
    for (i, value) in top.into_iter().enumerate() {
        let objective = f64::from(u32::try_from(i).unwrap());
        write_trial(&storage, study, value, objective);
    }
    for i in 4..16_u32 {
        write_trial(&storage, study, 50.0, f64::from(10 + i));
    }
}

#[test]
fn doctor_exits_three_on_a_finding_and_zero_on_a_clean_study() {
    let dir = TempDir::new().unwrap();
    let pressed = dir.path().join("pressed.atj");
    let clean = dir.path().join("clean.atj");
    write_pressed_study(&pressed);
    write_clean_study(&clean);

    let assert = atune()
        .args(["doctor", "--study"])
        .arg(&pressed)
        .assert()
        .code(3);
    let stdout = String::from_utf8(assert.get_output().stdout.clone()).unwrap();
    assert!(stdout.contains("! x"), "no boundary headline in:\n{stdout}");
    assert!(
        stdout.contains("Try:  x=uniform(0, 200)"),
        "no paste-ready doubled range in:\n{stdout}"
    );

    atune()
        .args(["doctor", "--study"])
        .arg(&clean)
        .assert()
        .success()
        .stdout(
            "16 completed trial(s) checked: nothing the checks that ran found is costing you \
             budget\n\
             Not checked:\n  \
             - Inert: needs at least 32 completed trials (16 so far)\n  \
             - SamplerMismatch: needs the study's configured sampler, which was not given\n  \
             - BudgetStarved: needs the study's configured sampler, which was not given\n",
        );
}

#[test]
fn doctor_reports_the_same_finding_on_an_imported_optuna_journal() {
    let dir = TempDir::new().unwrap();
    let pressed = dir.path().join("pressed.atj");
    let optuna = dir.path().join("optuna.log");
    let imported = dir.path().join("imported.atj");
    write_pressed_study(&pressed);

    // The whole loop is the shipped CLI: export to an Optuna journal, import
    // it into a fresh atune journal, diagnose the copy.
    atune()
        .args(["export", "--study"])
        .arg(&pressed)
        .arg("--optuna")
        .arg(&optuna)
        .assert()
        .success();
    atune()
        .arg("import")
        .arg(&optuna)
        .arg("--storage")
        .arg(&imported)
        .assert()
        .success();

    let assert = atune()
        .args(["doctor", "--format", "json", "--study"])
        .arg(&imported)
        .assert()
        .code(3);
    let json: Value =
        serde_json::from_slice(&assert.get_output().stdout).expect("doctor emits valid JSON");
    assert_eq!(json["completed"], 16);
    assert_eq!(json["insufficient_data"], false);
    let findings = json["findings"].as_array().unwrap();
    assert!(
        !findings.is_empty(),
        "the pressed bound must survive the round trip"
    );
    assert_eq!(findings[0]["parameter"], "x");
    assert_eq!(findings[0]["rule"]["kind"], "BoundaryPressure");
    assert_eq!(findings[0]["rule"]["side"], "High");
}

/// `--sampler gp` and `--sampler cmaes` name the samplers `atune run` now
/// builds, and the budget floor follows each: on ten completed trials over
/// three parameters GP-EI wants 4 per parameter and CMA-ES 50, while TPE's
/// floor of 8 is already met.
#[test]
fn doctor_budget_floor_follows_gp_and_cmaes() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("three.atj");
    let storage = JournalStorage::try_new(&path).unwrap();
    let study = storage.create_study(StudyConfig::new("three")).unwrap();
    for i in 0..10_u32 {
        let spread = f64::from(i) * 9.0 + 5.0;
        let point = [
            ("a", spread),
            ("b", 95.0 - spread),
            ("c", f64::from(i * 37 % 90) + 5.0),
        ];
        write_point(&storage, study, &point, f64::from(i));
    }
    drop(storage);

    let budget_floor = |sampler: &str| -> Option<Value> {
        let output = atune()
            .args([
                "doctor",
                "--format",
                "json",
                "--sampler",
                sampler,
                "--study",
            ])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            matches!(output.status.code(), Some(0 | 3)),
            "{sampler}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let json: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(json["completed"], 10, "{sampler}");
        json["findings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|finding| finding["rule"]["kind"] == "BudgetStarved")
            .map(|finding| finding["rule"]["needed"].clone())
    };
    assert_eq!(budget_floor("tpe"), None);
    assert_eq!(budget_floor("gp"), Some(Value::from(12)));
    assert_eq!(budget_floor("cmaes"), Some(Value::from(50)));
}
