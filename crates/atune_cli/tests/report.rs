#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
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

use atune::space::Scale;
use atune::storage::JournalStorage;
use atune::study::{Direction, Study, StudyConfig};

/// Builds a small maximizing study in `path`: three complete trials (with an
/// intermediate curve on the first), one pruned, one failed. Drops the write
/// handle before returning so a reader can open the journal.
fn populate(path: &Path) {
    let storage = Arc::new(JournalStorage::open(path).unwrap());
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

    let html = std::fs::read_to_string(&out).unwrap();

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
fn sibling(path: &Path, suffix: &str) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    std::path::PathBuf::from(name)
}
