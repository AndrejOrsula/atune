#![expect(
    clippy::unwrap_used,
    reason = "an integration test may panic and unwrap"
)]
//! End-to-end tests for `atune report` and `atune top` against the real binary.
//!
//! `report` is fully headless (it writes an HTML file or streams to stdout), so
//! it is exercised end to end: build a real study in a journal, run the binary,
//! and assert on the emitted file — its contents and that it is self-contained.
//! `top` drives an interactive terminal, so its rendering is unit-tested with
//! ratatui's `TestBackend` (see `src/top.rs`); here we only check the headless
//! path — a missing study is a clean usage error, and it never creates or locks
//! the journal.

use std::path::Path;
use std::sync::Arc;

#[cfg(unix)]
use std::fs::File;
#[cfg(unix)]
use std::os::fd::OwnedFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::process::{Command, Output, Stdio};

#[cfg(unix)]
use assert_cmd::cargo;
use atune::space::{
    Assignment, Distribution, Open, ParamSpec, ParamValue, Scale, SpacePolicy, SpaceSchema,
};
use atune::storage::JournalStorage;
use atune::study::{Direction, Study, StudyConfig};
use atune::trial::TrialTemplate;
use std::path::PathBuf;
use std::{fs, iter};

/// Builds a small maximizing study in `path`: three complete trials (with an
/// intermediate curve on the first), one pruned, one failed. Drops the write
/// handle before returning so a reader can open the journal.
fn populate(path: &Path) {
    let storage = Arc::new(JournalStorage::try_new(path).unwrap());
    let cfg = StudyConfig::new("cli-report-study")
        .with_seed(7)
        .with_directions([Direction::Maximize])
        .unwrap();
    let study = Study::builder().storage(storage).create(cfg).unwrap();

    for value in [100.0, 250.0, 324.5] {
        let mut ctx = study.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
        let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
        study.tell(ctx, value.into()).unwrap();
    }

    // A pruned trial (its objective is its last intermediate).
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
    ctx.report(10, &[40.0]).unwrap();
    study.tell_pruned(ctx).unwrap();

    // A failed trial (kept, invisible to the sampler).
    let mut ctx = study.ask().unwrap().unwrap();
    let _ = ctx.suggest_f64("lr", 1e-5..=1e-1, Scale::Log).unwrap();
    let _ = ctx.suggest_int("units", 1..=512, Scale::Linear).unwrap();
    study.tell_failed(ctx, "diverged").unwrap();
}

#[cfg(unix)]
fn output_with_closed_stdout(args: &[&str], study: &Path) -> Output {
    let (reader, writer) = UnixStream::pair().unwrap();
    drop(reader);
    let stdout = Stdio::from(File::from(OwnedFd::from(writer)));

    Command::new(cargo::cargo_bin("atune"))
        .args(args)
        .arg(study)
        .stdout(stdout)
        .output()
        .unwrap()
}

/// Builds a constrained minimizing study where the objective-best trial is
/// infeasible and a later trial never declared constraints. Read-only viewers
/// must use the hydrated snapshot's feasibility-first winner (#1).
fn populate_constrained(path: &Path) {
    let storage = Arc::new(JournalStorage::try_new(path).unwrap());
    let cfg = StudyConfig::new("cli-constrained-study")
        .with_directions([Direction::Minimize])
        .unwrap();
    let study = Study::builder().storage(storage).create(cfg).unwrap();

    for (objective, constraint) in [(-100.0, Some(5.0)), (10.0, Some(-1.0)), (-1_000.0, None)] {
        let mut ctx = study.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("x", 0.0..=100.0, Scale::Linear).unwrap();
        if let Some(value) = constraint {
            ctx.record_constraints(&[value]).unwrap();
        }
        study.tell(ctx, objective.into()).unwrap();
    }
}

/// Builds a constrained multi-objective study with no feasible trial. The
/// least-violating trials #1 and #2 trade objectives and must be the only
/// canonical front members, in trial-number order.
fn populate_constrained_multi(path: &Path) {
    let storage = Arc::new(JournalStorage::try_new(path).unwrap());
    let cfg = StudyConfig::new("cli-multi-constrained")
        .with_directions([Direction::Minimize, Direction::Minimize])
        .unwrap();
    let study = Study::builder().storage(storage).create(cfg).unwrap();

    let cases = [
        (vec![0.0, 0.0], vec![5.0]),
        (vec![9.0, 1.0], vec![1.0]),
        (vec![1.0, 9.0], vec![1.0]),
        (vec![2.0, 2.0], vec![2.0]),
        (vec![0.0, 0.0], Vec::new()),
    ];
    for (values, constraints) in cases {
        let mut ctx = study.ask().unwrap().unwrap();
        let _ = ctx.suggest_f64("x", 0.0..=100.0, Scale::Linear).unwrap();
        if !constraints.is_empty() {
            ctx.record_constraints(&constraints).unwrap();
        }
        study.tell(ctx, values.into()).unwrap();
    }
}

/// Builds an open-search study whose upper side reaches its persisted limit.
/// The report must replay that policy just as `doctor` does, suppressing the
/// policy-free boundary advice on the already-braked side.
fn populate_policy(path: &Path) {
    let storage = Arc::new(JournalStorage::try_new(path).unwrap());
    let schema = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 100.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up().limit(..=150.0))
        .unwrap();
    let cfg = StudyConfig::new("cli-policy-study")
        .with_directions([Direction::Minimize])
        .unwrap()
        .with_space(schema);
    let study = Study::builder()
        .policy(policy)
        .storage(storage)
        .create(cfg)
        .unwrap();

    // The first four trials are the best and press the upper band. Enqueueing
    // makes the fixture deterministic instead of depending on sampler draws.
    for x in [99.5, 99.6, 99.7, 99.8]
        .into_iter()
        .chain(iter::repeat_n(50.0, 12))
    {
        let mut assignment = Assignment::new();
        assignment.insert("x", ParamValue::F64(x));
        study
            .enqueue(TrialTemplate::new_with_fixed_params(assignment))
            .unwrap();
    }
    for objective in 0..16_u64 {
        let mut ctx = study.ask().unwrap().unwrap();
        let _ = ctx.suggest_declared("x").unwrap();
        let objective = f64::from(u32::try_from(objective).unwrap());
        study.tell(ctx, objective.into()).unwrap();
    }
}

#[test]
fn report_to_file_is_self_contained_and_correct() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    let out = dir.path().join("report.html");
    populate(&atj);

    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["report", "--study"])
        .arg(&atj)
        .arg("--out")
        .arg(&out)
        .assert()
        .success();

    let html = fs::read_to_string(&out).unwrap();

    // The right facts: study name, best value, trial count, an inline chart.
    assert!(html.contains("cli-report-study"), "study name missing");
    assert!(html.contains("324.5"), "best value missing:\n{html}");
    assert!(html.contains("Trials (5)"), "trial count missing");
    assert!(html.contains("<svg"), "no inline SVG chart");

    // Valid, self-contained HTML: a real document with no external assets.
    assert!(html.starts_with("<!DOCTYPE html>"), "not an HTML document");
    assert!(
        html.trim_end().ends_with("</html>"),
        "unterminated document"
    );
    for needle in ["http://", "https://", "<script", " src=", "<link", "cdn"] {
        assert!(
            !html.contains(needle),
            "report is not self-contained: found `{needle}`"
        );
    }

    // The read-only, no-lock guarantee: no `.lock` sibling was ever created.
    assert!(
        !sibling(&atj, ".lock").exists(),
        "report must not lock the journal"
    );
}

#[test]
fn report_to_stdout_streams_the_html() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    populate(&atj);

    let output = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["report", "--study"])
        .arg(&atj)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let html = String::from_utf8(output.stdout).unwrap();
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("cli-report-study"));
    assert!(html.contains("<svg"));
}

#[cfg(unix)]
#[test]
fn closed_stdout_is_normal_termination_for_report_and_importance() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    populate(&atj);

    let outputs = ["report", "importance"].map(|command| {
        (
            command,
            output_with_closed_stdout(&[command, "--study"], &atj),
        )
    });
    for (command, output) in outputs {
        assert!(
            output.status.success(),
            "{command} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stderr.is_empty(), "{command} wrote stderr on EPIPE");
    }
}

#[test]
fn report_output_is_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("s.atj");
    populate(&atj);

    let run = || {
        String::from_utf8(
            assert_cmd::Command::cargo_bin("atune")
                .unwrap()
                .args(["report", "--study"])
                .arg(&atj)
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
    };
    assert_eq!(run(), run(), "the same study must render identical HTML");
}

#[test]
fn best_and_report_use_the_hydrated_constrained_winner() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("constrained.atj");
    populate_constrained(&atj);

    let best = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["best", "--study"])
        .arg(&atj)
        .output()
        .unwrap();
    assert!(best.status.success(), "best stderr: {:?}", best.stderr);
    let best_text = String::from_utf8(best.stdout).unwrap();
    assert!(
        best_text.contains("best trial #1"),
        "the feasible trial wins best:\n{best_text}"
    );

    let html = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["report", "--study"])
        .arg(&atj)
        .output()
        .unwrap();
    assert!(html.status.success(), "report stderr: {:?}", html.stderr);
    let html = String::from_utf8(html.stdout).unwrap();
    assert!(
        html.contains("<strong>Trial #1</strong>"),
        "the HTML report uses the feasible trial:\n{html}"
    );
}

#[test]
fn best_and_report_list_the_hydrated_constrained_pareto_front() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("constrained-multi.atj");
    populate_constrained_multi(&atj);

    let best = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["best", "--study"])
        .arg(&atj)
        .output()
        .unwrap();
    assert!(best.status.success(), "best stderr: {:?}", best.stderr);
    let best_text = String::from_utf8(best.stdout).unwrap();
    assert!(
        best_text.contains("pareto front — 2 trial(s)"),
        "best must list the front:\n{best_text}"
    );
    assert!(
        best_text.contains("least-violating; no feasible trial"),
        "best must explain an infeasible front:\n{best_text}"
    );
    let one = best_text.find("#1:").expect("front trial #1");
    let two = best_text.find("#2:").expect("front trial #2");
    assert!(one < two, "front order must be deterministic:\n{best_text}");

    let trials = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["trials", "--study"])
        .arg(&atj)
        .output()
        .unwrap();
    assert!(
        trials.status.success(),
        "trials stderr: {:?}",
        trials.stderr
    );
    let trials_text = String::from_utf8(trials.stdout).unwrap();
    assert!(trials_text.contains("front"));
    assert!(
        trials_text
            .lines()
            .any(|line| line.contains('#') && line.contains("front")),
        "trials table marks front membership:\n{trials_text}"
    );

    let html = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["report", "--study"])
        .arg(&atj)
        .output()
        .unwrap();
    assert!(html.status.success(), "report stderr: {:?}", html.stderr);
    let html = String::from_utf8(html.stdout).unwrap();
    assert!(html.contains("<h2>Pareto front (2)</h2>"));
    assert!(html.contains("least-violating"));
    let one = html.find(">1</code>").expect("HTML front trial #1");
    let two = html.find(">2</code>").expect("HTML front trial #2");
    assert!(one < two, "HTML front order must be deterministic");
}

#[test]
fn report_replays_the_persisted_policy_like_doctor() {
    let dir = tempfile::tempdir().unwrap();
    let atj = dir.path().join("policy.atj");
    populate_policy(&atj);

    let report = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["report", "--study"])
        .arg(&atj)
        .output()
        .unwrap();
    assert!(
        report.status.success(),
        "report stderr: {:?}",
        report.stderr
    );
    let html = String::from_utf8(report.stdout).unwrap();
    assert!(
        html.contains("x&#39;s upper bound stopped growing: LimitReached"),
        "HTML must use the persisted policy's brake, not raw-view advice:\n{html}"
    );
    assert!(
        !html.contains("widen x&#39;s upper bound"),
        "a policy-braked side must not emit BoundaryPressure advice:\n{html}"
    );

    let doctor = assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["doctor", "--study"])
        .arg(&atj)
        .output()
        .unwrap();
    assert_eq!(
        doctor.status.code(),
        Some(3),
        "doctor stderr: {:?}",
        doctor.stderr
    );
    let doctor_text = String::from_utf8(doctor.stdout).unwrap();
    assert!(
        doctor_text.contains("x's upper bound stopped growing: LimitReached"),
        "doctor must report the same persisted-policy brake:\n{doctor_text}"
    );
}

#[test]
fn report_of_missing_study_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nope.atj");
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["report", "--study"])
        .arg(&path)
        .assert()
        .failure()
        .code(2);
    assert!(!path.exists(), "a viewer must not create the journal");
}

#[test]
fn top_of_missing_study_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nope.atj");
    // The missing-study path returns before any terminal setup, so it is a clean
    // headless usage error even without a TTY — and it must not create the file.
    assert_cmd::Command::cargo_bin("atune")
        .unwrap()
        .args(["top", "--study"])
        .arg(&path)
        .assert()
        .failure()
        .code(2);
    assert!(!path.exists(), "a viewer must not create the journal");
    assert!(!sibling(&path, ".lock").exists(), "a viewer must not lock");
}

/// The journal's sibling file with `suffix` appended (e.g. `s.atj` + `.lock`).
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}
