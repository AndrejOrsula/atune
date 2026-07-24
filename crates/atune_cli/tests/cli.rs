#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "an integration test may panic and compare exact values"
)]
//! End-to-end tests for the `atune` binary.
//!
//! These are the public behavior criterion made executable: shell-tune a toy script end
//! to end with TPE + journal, kill/fail a worker, and resume cleanly. Every test
//! drives the *real* `atune` binary (via [`assert_cmd`]) against a *real* child
//! process — a ~15-line Rust program compiled once with `rustc` into the crate's
//! target temp dir, so there is no shell, no `bash`, and no external command.
//!
//! The toy objective is `(x - 0.3)^2` over `x` in `[0, 1]`: a one-dimensional
//! bowl whose minimum is at `x = 0.3`. A tuner that works drives the best trial
//! toward it.

use assert_cmd::Command;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tempfile::TempDir;

/// The source of the toy child, compiled at test time.
///
/// It reads `--x=<v>` from its argv and prints `(x - 0.3)^2`. Two environment
/// knobs steer the failure paths without a second program: `CHILD_EXIT=<code>`
/// exits with that code (0 → success, 42 → the prune sentinel, else failure),
/// and `CHILD_SLEEP_MS=<n>` sleeps first (so a timeout can kill it).
const CHILD_SRC: &str = r#"
use std::env;
use std::time::Duration;

fn main() {
    let mut x = 0.0_f64;
    for arg in env::args().skip(1) {
        if let Some(value) = arg.strip_prefix("--x=") {
            x = value.parse().unwrap_or(0.0);
        }
    }
    if let Ok(ms) = env::var("CHILD_SLEEP_MS") {
        if let Ok(ms) = ms.parse::<u64>() {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }
    if let Ok(code) = env::var("CHILD_EXIT") {
        eprintln!("child exiting with {code}");
        std::process::exit(code.parse().unwrap_or(0));
    }
    println!("{}", (x - 0.3).powi(2));
}
"#;

/// Compiles the toy child once and returns its path.
fn child_bin() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let src = tmp.join("cli_child.rs");
        std::fs::write(&src, CHILD_SRC).expect("write the child source");
        let bin = tmp.join(format!("cli_child{}", std::env::consts::EXE_SUFFIX));
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let status = std::process::Command::new(rustc)
            .arg("--edition=2021")
            .arg("-O")
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .status()
            .expect("run rustc (it must be on PATH)");
        assert!(status.success(), "compiling the test child failed");
        bin
    })
    .clone()
}

/// A fresh `atune` command.
fn atune() -> Command {
    Command::cargo_bin("atune").expect("the `atune` binary is built by the test harness")
}

/// The child program path as a UTF-8 string.
fn child() -> String {
    child_bin()
        .to_str()
        .expect("the target temp path is UTF-8")
        .to_owned()
}

/// The journal path inside `dir`.
fn journal(dir: &TempDir, name: &str) -> String {
    dir.path()
        .join(name)
        .to_str()
        .expect("the temp path is UTF-8")
        .to_owned()
}

/// Runs `atune trials --format json` and returns the parsed array.
fn trials_json(study: &str) -> Vec<Value> {
    let output = atune()
        .args(["trials", "--study", study, "--format", "json"])
        .output()
        .expect("run atune trials");
    assert!(output.status.success(), "atune trials failed");
    serde_json::from_slice(&output.stdout).expect("trials json parses")
}

/// The headline: `run` tunes a toy objective over K parallel trials, writes a
/// journal, and drives the best trial toward the minimum.
#[test]
fn run_tunes_a_toy_objective_over_parallel_trials_and_writes_a_journal() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "study.atj");

    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "48",
            "--parallel",
            "4",
            "--seed",
            "1",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("48 trial(s): 48 complete"));

    // The journal is a real file with one JSON record per line.
    let bytes = std::fs::read(&study).expect("the journal exists");
    assert!(!bytes.is_empty(), "the journal is non-empty");
    assert!(bytes.starts_with(b"{"), "the journal is JSON Lines");

    // Every trial ran, and TPE found a point close to the x = 0.3 minimum.
    let trials = trials_json(&study);
    assert_eq!(trials.len(), 48);
    let best = trials
        .iter()
        .filter_map(|t| t["value"].as_f64())
        .fold(f64::INFINITY, f64::min);
    assert!(best < 0.02, "best objective {best} is not near the minimum");
}

/// `best` reads the journal back and reports the best trial.
#[test]
fn best_reads_the_best_trial_back_from_the_journal() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "study.atj");

    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "24",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .assert()
        .success();

    // Text form names a best trial.
    atune()
        .args(["best", "--study", &study])
        .assert()
        .success()
        .stdout(predicates::str::contains("best trial #"));

    // JSON form is a completed trial with a small objective and the x param.
    let output = atune()
        .args(["best", "--study", &study, "--format", "json"])
        .output()
        .unwrap();
    let best: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(best["state"], "complete");
    assert!(best["params"]["x"].is_number());
    assert!(best["value"].as_f64().unwrap() < 0.05);
}

/// `ask` then `tell` complete one scripted round, and `best` reads it back.
#[test]
fn ask_then_tell_do_one_scripted_round() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "scripted.atj");

    // `ask` prints exactly the sampled value on stdout (a shell captures it).
    let output = atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let printed = String::from_utf8(output.stdout).unwrap();
    let value: f64 = printed.trim().parse().expect("ask prints a bare number");
    assert!(
        (0.0..=1.0).contains(&value),
        "sampled value {value} in range"
    );

    // `tell` records the objective for that trial (found via the session pointer).
    atune()
        .args(["tell", "--study", &study, "0.123"])
        .assert()
        .success();

    // The trial is complete with exactly the value we told.
    let trials = trials_json(&study);
    assert_eq!(trials.len(), 1);
    assert_eq!(trials[0]["state"], "complete");
    assert_eq!(trials[0]["value"].as_f64().unwrap(), 0.123);
    assert_eq!(trials[0]["params"]["x"].as_f64().unwrap(), value);
}

/// A child that exits non-zero is recorded `failed`, and the run keeps going.
#[test]
fn a_failed_child_is_recorded_and_the_run_continues() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "fail.atj");

    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "3",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .env("CHILD_EXIT", "3")
        .assert()
        .success()
        .stdout(predicates::str::contains("3 failed"));

    let trials = trials_json(&study);
    assert_eq!(trials.len(), 3, "the run created all three trials");
    assert!(
        trials.iter().all(|t| t["state"] == "failed"),
        "every trial failed"
    );
    // The failing configuration's parameter survives on the record.
    assert!(trials[0]["params"]["x"].is_number());
}

/// The prune sentinel exit code records a `pruned` trial, not a failure.
#[test]
fn the_prune_exit_code_records_a_pruned_trial() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "prune.atj");

    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "2",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .env("CHILD_EXIT", "42") // the default prune sentinel
        .assert()
        .success()
        .stdout(predicates::str::contains("2 pruned"));
}

/// A timeout kills a slow child and fails its trial, promptly.
#[test]
fn a_timeout_kills_a_slow_child_and_fails_the_trial() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "timeout.atj");

    let started = std::time::Instant::now();
    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "1",
            "--timeout",
            "0.3",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .env("CHILD_SLEEP_MS", "10000")
        .assert()
        .success();
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "the timeout did not kill the child promptly"
    );

    let trials = trials_json(&study);
    assert_eq!(trials[0]["state"], "failed");
    assert!(trials[0]["error"].as_str().unwrap().contains("timeout"));
}

/// The same study resumes across two `run` invocations: the first two trials are
/// replayed (identical params and values), and numbering continues.
#[test]
fn a_study_resumes_across_two_run_invocations() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "resume.atj");
    let program = child();

    let run = |trials: &str| {
        atune()
            .args([
                "run",
                "--study",
                &study,
                "--trials",
                trials,
                "--seed",
                "9",
                "--param",
                "x=uniform(0,1)",
                "--",
                &program,
                "--x={x}",
            ])
            .assert()
            .success();
    };

    run("2");
    let before = trials_json(&study);
    assert_eq!(before.len(), 2);

    run("5");
    let after = trials_json(&study);
    assert_eq!(after.len(), 5, "numbering continued to five trials");

    // The first two trials were replayed from the journal, not re-run.
    for i in 0..2 {
        assert_eq!(
            after[i]["params"]["x"], before[i]["params"]["x"],
            "trial {i} params changed across resume"
        );
        assert_eq!(
            after[i]["value"], before[i]["value"],
            "trial {i} value changed across resume"
        );
    }
}

/// The seed protocol is fixed at creation and persisted with the study, so a
/// resume whose `--seeds` disagrees with the stored protocol is a usage error
/// (exit 2), not a silent switch of objective semantics mid-study.
#[test]
fn resuming_with_a_conflicting_seed_flag_is_a_usage_error() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "proto-conflict.atj");
    let program = child();

    // Create a k=3 fanned study and run two trials (the banner reports the fan).
    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "2",
            "--seeds",
            "3",
            "--param",
            "x=uniform(0,1)",
            "--",
            &program,
            "--x={x}",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("3 seeds"));

    // Resume with a different fan width: rejected up front, before any trial runs.
    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "4",
            "--seeds",
            "5",
            "--param",
            "x=uniform(0,1)",
            "--",
            &program,
            "--x={x}",
        ])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("stored seed protocol"));

    // The study still has exactly its two original trials — the rejected resume
    // created nothing.
    assert_eq!(trials_json(&study).len(), 2);
}

/// A plain resume — passing no seed-protocol flags — reuses the study's stored
/// protocol, so a fanned study keeps fanning across resumes. This is the
/// persisted-protocol property: without it, the resume would silently revert to
/// single-seed raw draws.
#[test]
fn a_plain_resume_reuses_the_stored_seed_protocol() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "proto-resume.atj");
    let program = child();

    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "2",
            "--seeds",
            "3",
            "--param",
            "x=uniform(0,1)",
            "--",
            &program,
            "--x={x}",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("3 seeds"));

    // Resume WITHOUT --seeds: the stored k=3 protocol is reused, proven by the
    // run banner still reporting "3 seeds" though no seed flag was passed.
    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "4",
            "--param",
            "x=uniform(0,1)",
            "--",
            &program,
            "--x={x}",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("3 seeds"));

    // Numbering continued to four trials — the resume ran rather than erroring.
    assert_eq!(trials_json(&study).len(), 4);
}

/// A malformed `--param` DSL spec surfaces the parser's message and exits
/// non-zero, without a panic.
#[test]
fn a_bad_param_spec_is_a_clean_nonzero_exit() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "bad.atj");

    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "1",
            "--param",
            "x=loguniform(-1,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .assert()
        .failure()
        .stderr(predicates::str::contains("strictly positive"));

    // The study was never created — a bad spec fails before any trial runs.
    assert!(!Path::new(&study).exists() || trials_json(&study).is_empty());
}

/// A template naming a parameter the space does not declare is rejected up front.
#[test]
fn a_template_naming_an_undeclared_parameter_is_rejected() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "undeclared.atj");

    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "1",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--y={y}",
        ])
        .assert()
        .failure()
        .stderr(predicates::str::contains("y"));
}

/// `best` on a missing study path reports emptiness and creates NO file — a
/// pure query must not turn a typo into a header-only journal on disk.
#[test]
fn best_on_a_missing_study_reports_emptiness_without_creating_a_file() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "typo.atj");

    atune()
        .args(["best", "--study", &study])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("no study"));

    assert!(
        !Path::new(&study).exists(),
        "a read-only query on a missing path must not create the journal"
    );
}

/// `trials` on a missing study path likewise reports emptiness and creates no
/// file.
#[test]
fn trials_on_a_missing_study_reports_emptiness_without_creating_a_file() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "typo.atj");

    atune()
        .args(["trials", "--study", &study])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("no study"));

    assert!(
        !Path::new(&study).exists(),
        "a read-only query on a missing path must not create the journal"
    );
}

/// A read command against an existing study succeeds in a directory the process
/// cannot write: `best` neither creates a file nor takes the append lock.
#[cfg(unix)]
#[test]
fn a_read_command_works_in_a_read_only_directory() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "ro.atj");

    // Create a real study with one completed trial (this needs write access).
    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "1",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .assert()
        .success();

    // Drop the directory to read-and-execute only: nothing can be created in it,
    // so any attempt to write a `.lock` (or recreate the journal) would fail.
    let rw = std::fs::metadata(dir.path()).unwrap().permissions();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o555)).unwrap();

    // Capture, then restore write access *before* asserting, so a failure does
    // not leave an undeletable temp dir behind.
    let output = atune()
        .args(["best", "--study", &study])
        .output()
        .expect("run atune best");
    std::fs::set_permissions(dir.path(), rw).unwrap();

    assert!(
        output.status.success(),
        "best failed in a read-only directory: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("best trial #"),
        "best did not report the study read back from a read-only directory"
    );
    // The read left no lock file behind (a reader never takes the append lock).
    assert!(
        !Path::new(&format!("{study}.lock")).exists(),
        "a read-only query must not create a lock file"
    );
}

/// `atune importance` ranks a study's parameters most-important-first, and a
/// bad `--objective` is a clean non-zero exit — the two ends of the handler.
#[test]
fn importance_ranks_the_dominant_parameter_first() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "importance.atj");

    // Two declared parameters, but the child's objective `(x - 0.3)^2` depends
    // only on `x`; `noise` is recorded on every trial yet never reaches the
    // child, so it is pure noise. Random sampling keeps `x` spread across the
    // region, so PED-ANOVA sees `x` as decisive and `noise` as irrelevant. A
    // fixed seed, a single worker, and a history-free sampler make it
    // deterministic.
    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "24",
            "--parallel",
            "1",
            "--seed",
            "1",
            "--sampler",
            "random",
            "--param",
            "x=uniform(0,1)",
            "--param",
            "noise=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .assert()
        .success();

    // The table is two columns, headed, ranking the dominant `x` above `noise`.
    let output = atune()
        .args(["importance", "--study", &study])
        .output()
        .expect("run atune importance");
    assert!(
        output.status.success(),
        "importance failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let table = String::from_utf8(output.stdout).unwrap();
    assert!(
        table.contains("parameter") && table.contains("importance"),
        "a header naming the two columns:\n{table}"
    );
    let lines: Vec<&str> = table.lines().collect();
    let x_row = lines
        .iter()
        .position(|line| line.starts_with('x'))
        .expect("a row for x");
    let noise_row = lines
        .iter()
        .position(|line| line.starts_with("noise"))
        .expect("a row for noise");
    assert!(
        x_row < noise_row,
        "the dominant `x` must rank above `noise`:\n{table}"
    );

    // An out-of-range `--objective` is a clean non-zero exit carrying the
    // backend's message, not a panic: this study has only objective 0.
    atune()
        .args(["importance", "--study", &study, "--objective", "5"])
        .assert()
        .failure()
        .stderr(predicates::str::contains("out of range"))
        .stderr(predicates::str::contains("objective"));
}

/// `tell` with no resolvable trial is a usage error (exit 2), not a panic.
#[test]
fn tell_without_a_current_trial_is_a_usage_error() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "none.atj");

    // Create the study but no pending trial, then tell with nothing to tell.
    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    atune()
        .args(["tell", "--study", &study, "0.5"])
        .assert()
        .success(); // completes the pending trial

    atune()
        .args(["tell", "--study", &study, "0.5"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("no current trial"));
}
