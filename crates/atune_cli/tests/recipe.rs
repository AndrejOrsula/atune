#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test helpers may unwrap"
)]
//! End-to-end tests for `atune recipe`: a forked trial's recipe is read from a
//! real journal, written to stdout or `--out` with identical bytes, and an
//! unknown trial number is a usage error.

use assert_cmd::Command;
use atune::atune_core::clock::ManualClock;
use atune::atune_core::error::Result;
use atune::atune_core::id::TrialNumber;
use atune::atune_core::objective::{Outcome, TrialCtx};
use atune::atune_core::scheduler::{Decision, Scheduler};
use atune::atune_core::space::{Assignment, ParamValue, Scale};
use atune::atune_core::storage::{JournalStorage, Storage};
use atune::atune_core::study::{Budget, Study, StudyConfig, StudyView};
use atune::atune_core::trial::TrialMeta;
use predicates::str;
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tempfile::TempDir;

fn atune() -> Command {
    Command::cargo_bin("atune").expect("the `atune` binary is built by the test harness")
}

/// Forks the first reporting trial once.
#[derive(Debug, Default)]
struct ForkOnce(AtomicBool);

impl Scheduler for ForkOnce {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if self.0.swap(true, Ordering::SeqCst) {
            return Ok(Decision::Continue);
        }
        let mut mutation = Assignment::new();
        mutation.insert("x", ParamValue::F64(0.25));
        Ok(Decision::Fork {
            parent: trial.id,
            mutation,
        })
    }
}

/// A root that trains to step 8 and its fork, which continues to step 16.
fn write_forked_study(path: &Path) {
    let study = Study::builder()
        .storage(Arc::new(JournalStorage::try_new(path).unwrap()) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce::default()))
        .budget(Budget::new_with_trials(2))
        .create(StudyConfig::new("pbt").with_seed(3))
        .unwrap();
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            let start = ctx.parent_step().unwrap_or(0);
            for step in [start + 4, start + 8] {
                ctx.record_checkpoint(step, format!("ckpt/{step}"))?;
                ctx.report(step, &[x])?;
            }
            Ok(x.into())
        })
        .unwrap();
    assert_eq!(
        study
            .view()
            .unwrap()
            .get(TrialNumber::new(1))
            .unwrap()
            .params
            .get("x"),
        Some(&ParamValue::F64(0.25))
    );
}

#[test]
fn recipe_prints_the_forked_schedule_and_writes_the_same_bytes_to_a_file() {
    let dir = TempDir::new().unwrap();
    let study = dir.path().join("pbt.atj");
    write_forked_study(&study);

    let stdout = atune()
        .args(["recipe", "--study"])
        .arg(&study)
        .args(["--trial", "1"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let recipe: Value = serde_json::from_slice(&stdout).unwrap();
    assert_eq!(recipe["schema"], "atune.recipe");
    assert_eq!(recipe["version"], 1);
    assert_eq!(recipe["leaf"], 1);
    let segments = recipe["segments"].as_array().unwrap();
    let [segment_zero, segment_one] = segments.as_slice() else {
        panic!(
            "expected `segments` to have length 2, got {}",
            segments.len()
        );
    };
    assert_eq!(
        (
            &segment_zero["trial"],
            &segment_zero["start_step"],
            &segment_zero["end_step"]
        ),
        (&Value::from(0), &Value::from(0), &Value::from(8))
    );
    assert!(segment_zero["event"].is_null());
    assert_eq!(segment_one["start_step"], 8);
    assert_eq!(segment_one["end_step"], 16);
    assert_eq!(segment_one["event"]["kind"], "fork");
    assert_eq!(segment_one["event"]["fork_step"], 8);
    assert!(stdout.ends_with(b"}\n"));

    let out = dir.path().join("recipe.json");
    atune()
        .args(["recipe", "--study"])
        .arg(&study)
        .args(["--trial", "1", "--out"])
        .arg(&out)
        .assert()
        .success()
        .stdout("");
    assert_eq!(fs::read(&out).unwrap(), stdout);
}

#[test]
fn recipe_refuses_an_unknown_trial_and_an_absent_study() {
    let dir = TempDir::new().unwrap();
    let study = dir.path().join("pbt.atj");
    write_forked_study(&study);
    atune()
        .args(["recipe", "--study"])
        .arg(&study)
        .args(["--trial", "9"])
        .assert()
        .code(2)
        .stderr(str::contains("trial 9 is not in"));
    atune()
        .args(["recipe", "--study"])
        .arg(dir.path().join("missing.atj"))
        .args(["--trial", "0"])
        .assert()
        .code(2);
}
