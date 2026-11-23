#![expect(
    clippy::expect_used,
    reason = "integration test helpers call `expect` on fixture setup"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact values"
)]
//! End-to-end tests for the `atune` binary.
//!
//! These are the CLI's acceptance criterion made executable: shell-tune a toy script end
//! to end with TPE + journal, kill/fail a worker, and resume cleanly. Every test
//! drives the *real* `atune` binary (via [`assert_cmd`]) against a *real* child
//! process — a ~15-line Rust program compiled once with `rustc` into the crate's
//! target temp dir, so there is no shell, no `bash`, and no external command.
//!
//! The toy objective is `(x - 0.3)^2` over `x` in `[0, 1]`: a one-dimensional
//! bowl whose minimum is at `x = 0.3`. A tuner that works drives the best trial
//! toward it.

use assert_cmd::{Command, cargo};
use atune::atune_core::id::StudyId;
use atune::atune_core::scheduler::{Decision, Scheduler, ScriptedSchedulerCapability};
use atune::atune_core::seed_protocol::SeedProtocol;
use atune::atune_core::storage::{JournalStorage, Storage};
use atune::atune_core::study::{Study, StudyConfig, StudyView};
use atune::atune_core::trial::TrialMeta;
use predicates::str;
use serde_json::Value;
use std::env::consts;
#[cfg(unix)]
use std::fs::Permissions;
use std::io::PipeWriter;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use std::{env, fs, io, process};
use tempfile::TempDir;

/// The source of the toy child, compiled at test time.
///
/// It reads `--x=<v>` from its argv and prints `(x - 0.3)^2`. Two environment
/// knobs steer the failure paths without a second program: `CHILD_EXIT=<code>`
/// exits with that code (0 → success, 42 → the prune sentinel, else failure),
/// `CHILD_SLEEP_MS=<n>` sleeps first (so a timeout can kill it), and
/// `CHILD_SURVIVED=<path>` creates that file once the sleep ends (so a test can
/// prove the child never outlived its kill), and `CHILD_ASK=<atune>` runs
/// `<atune> ask z 'uniform(0,1)'` under the inherited handoff first, failing the
/// trial when that nested ask fails (so a test can prove a child can ask).
const CHILD_SRC: &str = r#"
use std::env;
use std::time::Duration;

fn main() {
    let mut x = 0.0_f64;
    let command_line_args = env::args().skip(1);
    for arg in command_line_args {
        if let Some(value) = arg.strip_prefix("--x=") {
            x = value.parse().unwrap_or(0.0);
        }
    }
    if let Ok(ms) = env::var("CHILD_SLEEP_MS") {
        if let Ok(ms) = ms.parse::<u64>() {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }
    if let Ok(path) = env::var("CHILD_SURVIVED") {
        std::fs::write(path, "survived").unwrap();
    }
    if let Ok(atune) = env::var("CHILD_ASK") {
        let asked = std::process::Command::new(atune)
            .args(["ask", "z", "uniform(0,1)"])
            .output()
            .unwrap();
        if !asked.status.success() {
            eprintln!("nested ask failed: {}", String::from_utf8_lossy(&asked.stderr));
            std::process::exit(1);
        }
    }
    if let Ok(code) = env::var("CHILD_EXIT") {
        eprintln!("child exiting with {code}");
        std::process::exit(code.parse().unwrap_or(0));
    }
    println!("{}", (x - 0.3).powi(2));
}
"#;

/// Compiles the toy child once and returns its invocation-unique path.
///
/// `CARGO_TARGET_TMPDIR` is shared by concurrent invocations of this test
/// binary. Process-qualified names prevent two `rustc` processes from writing
/// the same source or output file. Dead predecessors are swept best-effort so
/// the isolation does not accumulate helper binaries indefinitely.
fn child_bin() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let pid = process::id();
        sweep_dead_children(&tmp, pid);
        let src = tmp.join(format!("cli_child-{pid}.rs"));
        fs::write(&src, CHILD_SRC).expect("write the child source");
        let bin = tmp.join(format!("cli_child-{pid}{}", consts::EXE_SUFFIX));
        let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let status = process::Command::new(rustc)
            .arg("--edition=2021")
            .arg("-O")
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .status()
            .expect("run rustc (it must be on PATH)");
        assert!(status.success(), "compiling the test child failed");
        let _ = fs::remove_file(&src);
        bin
    })
    .clone()
}

/// Removes helper files owned by test processes that no longer exist.
///
/// On hosts without `/proc`, do nothing instead of guessing whether a sibling
/// process still owns a file.
fn sweep_dead_children(tmp: &Path, self_pid: u32) {
    if !Path::new("/proc").is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(tmp) else {
        return;
    };
    let readable_entries = entries.flatten();
    for entry in readable_entries {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix("cli_child-") else {
            continue;
        };
        let stem = rest
            .strip_suffix(consts::EXE_SUFFIX)
            .unwrap_or(rest)
            .trim_end_matches(".rs");
        let Ok(pid) = stem.parse::<u32>() else {
            continue;
        };
        if pid != self_pid && !PathBuf::from(format!("/proc/{pid}")).exists() {
            let _ = fs::remove_file(entry.path());
        }
    }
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

/// The durable scripted-operation pointer beside `study`.
fn session(study: &str) -> PathBuf {
    PathBuf::from(format!("{study}.session"))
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
        .stdout(str::contains("48 trial(s): 48 complete"));

    // The journal is a real file with one JSON record per line.
    let bytes = fs::read(&study).expect("the journal exists");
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

/// `--target-value` stops starting trials once the best value meets it, and a
/// resume whose study already meets it starts none.
#[test]
fn run_stops_at_the_target_value() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "study.atj");
    // Every x in [0, 1] scores (x - 0.3)^2 <= 0.49, so the first trial meets
    // a 0.5 target.
    let run = || {
        atune()
            .args([
                "run",
                "--study",
                &study,
                "--trials",
                "48",
                "--target-value",
                "0.5",
                "--param",
                "x=uniform(0,1)",
                "--",
                &child(),
                "--x={x}",
            ])
            .assert()
            .success();
    };
    run();
    assert_eq!(trials_json(&study).len(), 1);
    run();
    assert_eq!(trials_json(&study).len(), 1, "a met target starts no trial");

    // A non-finite target is refused before any study file is written.
    let refused = journal(&dir, "refused.atj");
    atune()
        .args([
            "run",
            "--study",
            &refused,
            "--trials",
            "1",
            "--target-value",
            "nan",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .assert()
        .failure()
        .stderr(str::contains("--target-value must be finite"));
    assert!(!Path::new(&refused).exists());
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
        .stdout(str::contains("best trial #"));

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

/// A study whose only complete trial scored NaN has no best trial, and the
/// summary says why instead of contradicting its own "1 complete".
#[cfg(unix)]
#[test]
fn a_nan_only_study_reports_no_best_without_denying_its_completed_trial() {
    let dir = TempDir::new().unwrap();
    for (name, program, counts, no_best) in [
        (
            "nan.atj",
            ["/usr/bin/printf", "nan"],
            "1 complete, 0 pruned, 0 failed",
            "no best trial: no completed trial has a non-NaN objective value\n",
        ),
        (
            "failed.atj",
            ["/usr/bin/false", "--x={x}"],
            "0 complete, 0 pruned, 1 failed",
            "no completed trials yet\n",
        ),
    ] {
        let study = journal(&dir, name);
        let run = atune()
            .args([
                "run",
                "--study",
                &study,
                "--trials",
                "1",
                "--sampler",
                "random",
                "--param",
                "x=uniform(0,1)",
                "--",
            ])
            .args(program)
            .output()
            .expect("run atune run");
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(run.status.success(), "{stdout}");
        assert!(stdout.contains(counts), "{stdout}");
        assert!(stdout.ends_with(no_best), "{stdout}");

        atune()
            .args(["best", "--study", &study])
            .assert()
            .success()
            .stdout(no_best);
    }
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

    let storage = JournalStorage::try_new(&study).unwrap();
    assert_eq!(
        storage
            .study_config(StudyId::new(0))
            .unwrap()
            .scheduler_capability(),
        Some(ScriptedSchedulerCapability::Nop)
    );

    // `tell` records the objective for that trial (found via the session pointer).
    atune()
        .args(["tell", "--study", &study, "0.123"])
        .assert()
        .success();

    // The trial is complete with exactly the value we told.
    let trials = trials_json(&study);
    let [trial] = trials.as_slice() else {
        panic!("expected `trials` to have length 1, got {}", trials.len());
    };
    assert_eq!(trial["state"], "complete");
    assert_eq!(trial["value"].as_f64().unwrap(), 0.123);
    assert_eq!(trial["params"]["x"].as_f64().unwrap(), value);
}

/// A pointer publish failure retires the live owner instead of stranding it.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "the fault hook exists only in debug builds"
)]
fn failed_session_publish_leaves_no_running_trial() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "pointer-fault.atj");

    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .env("ATUNE_SESSION_WRITE_FAIL", "1")
        .assert()
        .failure()
        .stderr(str::contains("injected scripted-session publish failure"));

    let trials = trials_json(&study);
    let [trial] = trials.as_slice() else {
        panic!("expected `trials` to have length 1, got {}", trials.len());
    };
    assert_eq!(trial["state"], "failed");
    assert!(
        trial["error"]
            .as_str()
            .is_some_and(|error| error.contains("scripted handoff failed"))
    );
}

/// A suggestion failure after the trial is claimed leaves the complete
/// handoff available so the operation can be retried or told.
#[test]
fn failed_suggest_preserves_a_recoverable_session() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "suggest-fault.atj");

    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    atune()
        .args(["tell", "--study", &study, "0.1"])
        .assert()
        .success();

    // The study-wide distribution gate fails only after the second trial has
    // been claimed; this is the real post-claim suggestion fault seam.
    atune()
        .args(["ask", "--study", &study, "x", "int(0,1)"])
        .assert()
        .failure()
        .stderr(str::contains("incompatible"));

    assert!(
        session(&study).exists(),
        "the failed ask remains addressable"
    );
    let trials = trials_json(&study);
    let [_, running_trial] = trials.as_slice() else {
        panic!("expected `trials` to have length 2, got {}", trials.len());
    };
    assert_eq!(running_trial["state"], "running");

    atune()
        .args(["tell", "--study", &study, "0.2"])
        .assert()
        .success();
    assert_eq!(trials_json(&study)[1]["state"], "complete");
}

/// A token fault before the pointer can be published terminalizes the claim.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "the fault hook exists only in debug builds"
)]
fn failed_handoff_token_leaves_no_running_trial() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "token-fault.atj");

    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .env("ATUNE_HANDOFF_TOKEN_FAIL", "1")
        .assert()
        .failure()
        .stderr(str::contains("injected scripted-handoff token failure"));

    let trials = trials_json(&study);
    let [trial] = trials.as_slice() else {
        panic!("expected `trials` to have length 1, got {}", trials.len());
    };
    assert_eq!(trial["state"], "failed");
}

/// A custom/pruning scheduler is marked unsupported and rejected before CLI
/// load can substitute its default `NopScheduler`.
#[test]
fn scripted_cli_rejects_an_external_scheduler_before_trial_creation() {
    struct ExternalPruner;

    impl Scheduler for ExternalPruner {
        fn on_report(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _step: u64,
            _values: &[f64],
        ) -> atune::Result<Decision> {
            Ok(Decision::Prune)
        }
    }

    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "external-pruner.atj");
    let storage = Arc::new(JournalStorage::try_new(&study).unwrap());
    Study::builder()
        .storage(storage)
        .scheduler(Arc::new(ExternalPruner))
        .create(StudyConfig::new("external-pruner"))
        .unwrap();

    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .code(2)
        .stderr(str::contains("cannot reconstruct"));
    assert_eq!(trials_json(&study), [] as [Value; 0]);
}

/// A study written directly to storage has no exact scheduler marker and is
/// rejected rather than being interpreted as a no-op scheduler.
#[test]
fn scripted_cli_rejects_a_legacy_ambiguous_scheduler() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "legacy-scheduler.atj");
    let storage = JournalStorage::try_new(&study).unwrap();
    storage
        .create_study(StudyConfig::new("legacy-scheduler"))
        .unwrap();

    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .code(2)
        .stderr(str::contains("legacy or ambiguous"));
    assert_eq!(trials_json(&study), [] as [Value; 0]);
}

/// A torn/malformed pointer fails before a study or trial can be created.
#[test]
fn malformed_session_fails_loudly_before_creation() {
    pointer_fails_before_creation(b"{\"version\":1", "json");
}

/// An empty pointer, another `ask`'s claim not yet filled where hard links are
/// unavailable, refuses `ask` before it can claim a trial.
#[test]
fn empty_session_fails_loudly_before_creation() {
    pointer_fails_before_creation(b"", "is publishing a current trial");
}

/// Runs `ask` beside a `pointer` file and checks that it fails with `expected`
/// on stderr before touching the journal.
fn pointer_fails_before_creation(pointer: &[u8], expected: &str) {
    let dir = TempDir::new().expect("create a temp dir");
    let study = journal(&dir, "torn.atj");
    fs::write(session(&study), pointer).expect("write the pointer");

    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .failure()
        .stderr(str::contains(expected));
    assert_eq!(
        JournalStorage::try_new_read_only(&study)
            .expect("open the journal read-only")
            .ops()
            .expect("count journal operations"),
        0,
        "no journal operation may precede session validation"
    );
}

/// A numeric trial id is not a mutation capability; partial inherited identity
/// fails before creating work.
#[test]
fn bare_trial_environment_is_refused() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "bare-env.atj");
    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .env("ATUNE_TRIAL", "0")
        .assert()
        .code(2)
        .stderr(str::contains("incomplete scripted handoff"))
        .stderr(str::contains("ATUNE_STUDY"));
    assert_eq!(
        JournalStorage::try_new_read_only(&study)
            .unwrap()
            .ops()
            .unwrap(),
        0
    );
}

/// A forged owner cannot consume the true operation; restoring the pointer
/// makes the original handoff usable again.
#[test]
fn session_owner_mismatch_preserves_recovery() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "owner-mismatch.atj");
    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    let pointer = session(&study);
    let original = fs::read(&pointer).unwrap();
    let mut value: Value = serde_json::from_slice(&original).unwrap();
    value["worker"] = Value::from(value["worker"].as_u64().unwrap() + 1);
    fs::write(&pointer, serde_json::to_vec(&value).unwrap()).unwrap();

    atune()
        .args(["tell", "--study", &study, "0.25"])
        .assert()
        .code(2)
        .stderr(str::contains("no longer owns"));
    assert_eq!(trials_json(&study)[0]["state"], "running");

    fs::write(&pointer, original).unwrap();
    atune()
        .args(["tell", "--study", &study, "0.25"])
        .assert()
        .success();
    assert_eq!(trials_json(&study)[0]["state"], "complete");
}

/// The complete environment identity used by `atune run` children can join
/// and finish the exact operation without relying on the single pointer file.
#[test]
fn complete_environment_handoff_uses_the_owner_epoch() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "environment-handoff.atj");
    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    let pointer = session(&study);
    let identity: Value = serde_json::from_slice(&fs::read(&pointer).unwrap()).unwrap();
    fs::remove_file(&pointer).unwrap();
    let study_id = identity["study"].as_u64().unwrap().to_string();
    let trial = identity["trial"].as_u64().unwrap().to_string();
    let worker = identity["worker"].as_u64().unwrap().to_string();
    let epoch = identity["epoch"].as_u64().unwrap().to_string();
    let sampler = identity["sampler"].as_str().unwrap();

    atune()
        .args(["ask", "--study", &study, "y", "uniform(0,1)"])
        .env("ATUNE_STUDY", &study_id)
        .env("ATUNE_TRIAL", &trial)
        .env("ATUNE_TRIAL_WORKER", &worker)
        .env("ATUNE_TRIAL_EPOCH", &epoch)
        .env("ATUNE_SAMPLER", sampler)
        .assert()
        .success();
    atune()
        .args(["tell", "--study", &study, "0.5"])
        .env("ATUNE_STUDY", study_id)
        .env("ATUNE_TRIAL", trial)
        .env("ATUNE_TRIAL_WORKER", worker)
        .env("ATUNE_TRIAL_EPOCH", epoch)
        .env("ATUNE_SAMPLER", sampler)
        .assert()
        .success();

    let trials = trials_json(&study);
    let [trial] = trials.as_slice() else {
        panic!("expected `trials` to have length 1, got {}", trials.len());
    };
    assert_eq!(trial["state"], "complete");
    assert!(trial["params"]["x"].is_number());
    assert!(trial["params"]["y"].is_number());
}

/// A crash after terminal commit but before pointer removal is an idempotent
/// outbox replay, not a second terminal mutation.
#[test]
fn tell_replays_terminal_before_pointer_cleanup() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "tell-replay.atj");
    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    let pointer = session(&study);
    let saved = fs::read(&pointer).unwrap();

    atune()
        .args(["tell", "--study", &study, "0.75"])
        .assert()
        .success();
    fs::write(&pointer, saved).unwrap();
    atune()
        .args(["tell", "--study", &study, "0.75"])
        .assert()
        .success();

    assert!(!pointer.exists());
    let trials = trials_json(&study);
    let [trial] = trials.as_slice() else {
        panic!("expected `trials` to have length 1, got {}", trials.len());
    };
    assert_eq!(trial["state"], "complete");
    assert_eq!(trial["value"], 0.75);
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
        .stdout(str::contains("3 failed"));

    let trials = trials_json(&study);
    let [trial, _, _] = trials.as_slice() else {
        panic!(
            "the run created all three trials (expected length 3, got {})",
            trials.len()
        );
    };
    assert!(
        trials.iter().all(|t| t["state"] == "failed"),
        "every trial failed"
    );
    // The failing configuration's parameter survives on the record.
    assert!(trial["params"]["x"].is_number());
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
        .stdout(str::contains("2 pruned"));
}

/// A timeout kills a slow child and fails its trial.
///
/// The proof is the child's marker file, not wall time: journal fsyncs on a
/// saturated disk can stretch the run phase past any sleep, but a killed child
/// never creates its marker, while a child the timeout missed holds the run
/// open until it wakes and creates it.
#[test]
fn a_timeout_kills_a_slow_child_and_fails_the_trial() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "timeout.atj");
    let survived = dir.path().join("survived");
    let program = child();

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
            &program,
            "--x={x}",
        ])
        .env("CHILD_SLEEP_MS", "10000")
        .env("CHILD_SURVIVED", &survived)
        .assert()
        .success();
    assert!(
        !survived.exists(),
        "the timeout did not kill the child: it woke and created its marker"
    );

    let trials = trials_json(&study);
    assert_eq!(trials[0]["state"], "failed");
    assert!(trials[0]["error"].as_str().unwrap().contains("timeout"));
}

/// A `--timeout` that is not positive, or so small that it rounds to a zero
/// duration, is a usage error: the executor reads a zero timeout as no bound
/// so accepting one would run the child unbounded.
#[test]
fn a_timeout_that_rounds_to_zero_is_a_usage_error() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "zero-timeout.atj");
    let program = child();
    for (timeout, message) in [
        ("0", "must be a positive number"),
        ("1e-12", "rounds to a zero duration"),
    ] {
        atune()
            .args([
                "run",
                "--study",
                &study,
                "--trials",
                "1",
                "--timeout",
                timeout,
                "--param",
                "x=uniform(0,1)",
                "--",
                &program,
                "--x={x}",
            ])
            .assert()
            .code(2)
            .stderr(str::contains(message));
    }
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

#[test]
fn run_resume_uses_the_stored_space_without_requiring_param_flags() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "resume-stored-space.atj");
    let program = child();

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
            &program,
            "--x={x}",
        ])
        .assert()
        .success();

    atune()
        .args([
            "run", "--study", &study, "--trials", "2", "--", &program, "--x={x}",
        ])
        .assert()
        .success()
        .stdout(str::contains("(resumed)"));

    assert_eq!(trials_json(&study).len(), 2);
}

#[test]
fn run_resume_rejects_param_declarations_that_conflict_with_stored_space() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "resume-conflicting-space.atj");
    let program = child();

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
            &program,
            "--x={x}",
        ])
        .assert()
        .success();

    atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "2",
            "--param",
            "x=uniform(0,2)",
            "--",
            &program,
            "--x={x}",
        ])
        .assert()
        .failure()
        .code(2)
        .stderr(str::contains(
            "conflict with the study's stored search space",
        ));

    assert_eq!(trials_json(&study).len(), 1, "the conflict starts no trial");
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
        .stdout(str::contains("3 seeds"));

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
        .stderr(str::contains("stored seed protocol"));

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
        .stdout(str::contains("3 seeds"));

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
        .stdout(str::contains("3 seeds"));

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
        .stderr(str::contains("strictly positive"));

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
        .stderr(str::contains("y"));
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
        .stderr(str::contains("no study"));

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
        .stderr(str::contains("no study"));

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
    let rw = fs::metadata(dir.path()).unwrap().permissions();
    fs::set_permissions(dir.path(), Permissions::from_mode(0o555)).unwrap();

    // Capture, then restore write access *before* asserting, so a failure does
    // not leave an undeletable temp dir behind.
    let output = atune()
        .args(["best", "--study", &study])
        .output()
        .expect("run atune best");
    fs::set_permissions(dir.path(), rw).unwrap();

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
        .stderr(str::contains("out of range"))
        .stderr(str::contains("objective"));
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
        .stderr(str::contains("no current trial"));
}

/// The open-search-space declaration surface on the flagship path:
/// `--param 'x=…, open'` parses, registers the per-parameter policy slot,
/// prints the open-parameters notice, and a resume passing a
/// **contradicting** policy is refused while an equal one — or
/// no `--param` at all — resumes cleanly.
#[test]
fn an_open_param_records_its_policy_and_a_disagreeing_resume_is_refused() {
    let dir = TempDir::new().expect("temp dir");
    let study = dir.path().join("open.atj");
    let open_spec = "x=uniform(0, 1, open=up, limit=..=8.0)";

    let assert = atune()
        .args(["run", "--study"])
        .arg(&study)
        .args(["--trials", "3", "--seed", "7", "--param", open_spec, "--"])
        .arg(child())
        .arg("--x={x}")
        .assert()
        .success();
    let stdout = String::from_utf8(assert.get_output().stdout.clone()).expect("utf8");
    assert!(
        stdout.contains("1 open parameter(s) recorded"),
        "the open-parameters notice must print:\n{stdout}"
    );

    // Equal policy on resume: accepted.
    atune()
        .args(["run", "--study"])
        .arg(&study)
        .args(["--trials", "4", "--seed", "7", "--param", open_spec, "--"])
        .arg(child())
        .arg("--x={x}")
        .assert()
        .success();

    // Disagreeing policy (a different limit): the refusal, naming it.
    let assert = atune()
        .args(["run", "--study"])
        .arg(&study)
        .args([
            "--trials",
            "5",
            "--seed",
            "7",
            "--param",
            "x=uniform(0, 1, open=up, limit=..=9.0)",
            "--",
        ])
        .arg(child())
        .arg("--x={x}")
        .assert()
        .failure();
    let stderr = String::from_utf8(assert.get_output().stderr.clone()).expect("utf8");
    assert!(
        stderr.contains("fixed when it is first declared"),
        "the refusal names the write-once rule:\n{stderr}"
    );

    // No --param at all: the stored space and policy are reused.
    atune()
        .args(["run", "--study"])
        .arg(&study)
        .args(["--trials", "5", "--seed", "7", "--"])
        .arg(child())
        .arg("--x={x}")
        .assert()
        .success();
}

/// The open-space sampler refusal through the flagship binary: a bound-coupled
/// sampler and an open declaration refuse together at create, before a single trial spawns —
/// `Grid` is the CLI-reachable one (clause 1: it enumerates a construction
/// snapshot, so its `state()` is `None` and only the sampler's own
/// declaration can catch it).
#[test]
fn an_open_param_with_the_grid_sampler_is_refused_at_create() {
    let dir = TempDir::new().expect("temp dir");
    let study = dir.path().join("open-grid.atj");
    let assert = atune()
        .args(["run", "--study"])
        .arg(&study)
        .args([
            "--trials",
            "3",
            "--seed",
            "7",
            "--sampler",
            "grid",
            "--param",
            "x=int(0, 4, open=up, limit=..=32)",
            "--",
        ])
        .arg(child())
        .arg("--x={x}")
        .assert()
        .failure();
    let stderr = String::from_utf8(assert.get_output().stderr.clone()).expect("utf8");
    assert!(
        stderr.contains("open search space") && stderr.contains("snapshot"),
        "the refusal names the sampler conflict:\n{stderr}"
    );
}

/// The scripted handshake's open surface: an `open` spec on a fresh `ask`
/// declares a one-parameter space plus its policy and resolves through the
/// study-owned spelling; a later closed spelling for the same name is
/// refused, surfaced through the CLI.
#[test]
fn an_open_ask_declares_and_a_closed_respelling_is_refused() {
    let dir = TempDir::new().expect("temp dir");
    let study = dir.path().join("ask-open.atj");

    // Fresh ask with an open spec: declared, registered, sampled from seed.
    let assert = atune()
        .args(["ask", "--study"])
        .arg(&study)
        .args(["lr", "loguniform(1e-5, 1e-2, open=up)"])
        .assert()
        .success();
    let value: f64 = String::from_utf8(assert.get_output().stdout.clone())
        .expect("utf8")
        .trim()
        .parse()
        .expect("ask prints a float");
    assert!((1e-5..=1e-2).contains(&value), "seed-range draw: {value}");
    atune()
        .args(["tell", "--study"])
        .arg(&study)
        .arg("0.5")
        .assert()
        .success();

    // A later ask spelling the same parameter *closed* contradicts the
    // stored policy: the refusal names the fix rather than silently
    // reinterpreting.
    let assert = atune()
        .args(["ask", "--study"])
        .arg(&study)
        .args(["lr", "loguniform(1e-5, 1e-2)"])
        .assert()
        .failure();
    let stderr = String::from_utf8(assert.get_output().stderr.clone()).expect("utf8");
    assert!(
        stderr.contains("declared open"),
        "the refusal explains the policy: {stderr}"
    );

    // The open spelling keeps working, trial after trial.
    atune()
        .args(["ask", "--study"])
        .arg(&study)
        .args(["lr", "loguniform(1e-5, 1e-2, open=up)"])
        .assert()
        .success();
}

/// Concurrent standalone asks leave one running trial, named by the pointer:
/// a loser of the pointer race retires the trial it claimed.
#[test]
fn concurrent_standalone_asks_leave_one_running_trial() {
    race_standalone_asks(&[]);
}

/// Without hard links the pointer race still has one winner.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "the fault hook exists only in debug builds"
)]
fn concurrent_standalone_asks_without_hard_links_leave_one_running_trial() {
    race_standalone_asks(&[("ATUNE_SESSION_NO_HARD_LINK", "1")]);
}

/// Races eight standalone asks after one told trial, each child with `envs`,
/// and checks that exactly one trial runs and the pointer names it.
fn race_standalone_asks(envs: &[(&str, &str)]) {
    let dir = TempDir::new().expect("create a temp dir");
    let study = journal(&dir, "concurrent-ask.atj");
    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    atune()
        .args(["tell", "--study", &study, "0.5"])
        .assert()
        .success();

    let children: Vec<_> = (0..8)
        .map(|_| {
            process::Command::new(env!("CARGO_BIN_EXE_atune"))
                .args(["ask", "--study", &study, "x", "uniform(0,1)"])
                .envs(envs.iter().copied())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn atune ask")
        })
        .collect();
    for mut child in children {
        child.wait().expect("wait for atune ask");
    }

    let trials = trials_json(&study);
    let running: Vec<_> = trials
        .iter()
        .filter(|trial| trial["state"] == "running")
        .collect();
    let [running_trial]: [&Value; 1] = running
        .try_into()
        .expect("exactly one trial must be running; the error lists every running trial");
    let pointer: Value =
        serde_json::from_str(&fs::read_to_string(session(&study)).expect("read the pointer"))
            .expect("parse the pointer");
    assert_eq!(pointer["trial"], running_trial["id"], "{trials:#?}");
}

/// A pipe whose read end is already closed: every write to it fails with
/// `EPIPE`, deterministically.
fn closed_pipe() -> PipeWriter {
    let (reader, writer) = io::pipe().expect("create a pipe");
    drop(reader);
    writer
}

/// A closed stdout leaves every printing command's exit code what it is with
/// stdout discarded, with no broken-pipe error, and a closed stderr leaves
/// `tell` at exit 0 once its trial is recorded.
#[test]
fn a_closed_pipe_ends_each_printing_command_quietly() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "closed-pipe.atj");
    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    atune()
        .args(["tell", "--study", &study, "0.25"])
        .assert()
        .success();

    for args in [
        vec!["recipe", "--study", &study, "--trial", "0"],
        vec!["export", "--study", &study],
        vec!["trials", "--study", &study],
        vec!["best", "--study", &study],
        vec!["doctor", "--study", &study],
    ] {
        let run = |stdout: Stdio| {
            process::Command::new(env!("CARGO_BIN_EXE_atune"))
                .args(&args)
                .stdout(stdout)
                .output()
                .expect("run atune")
        };
        let discarded = run(Stdio::null());
        let closed = run(closed_pipe().into());
        let stderr = String::from_utf8_lossy(&closed.stderr);
        assert_eq!(
            closed.status.code(),
            discarded.status.code(),
            "{args:?}: {stderr}"
        );
        assert!(!stderr.contains("Broken pipe"), "{args:?}: {stderr}");
    }

    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    let told = process::Command::new(env!("CARGO_BIN_EXE_atune"))
        .args(["tell", "--study", &study, "0.5"])
        .stderr(closed_pipe())
        .output()
        .expect("run atune tell");
    assert!(told.status.success(), "{:?}", told.status);
    assert_eq!(trials_json(&study)[1]["state"], "complete");
}

/// The journal caps reach a `*.atj` study's writer and its readers:
/// `run` stops at its record cap, a reader refuses a journal past its own
/// caps, and the defaults still open what a capped run wrote.
#[test]
fn journal_caps_reach_the_writer_and_every_reader() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "capped.atj");

    let capped = atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "12",
            "--seed",
            "1",
            "--param",
            "x=uniform(0,1)",
            // A records cap now compacts; a byte cap whose half
            // cannot hold the compacted state still stops the writer.
            "--journal-max-bytes",
            "4096",
            "--",
            &child(),
            "--x={x}",
        ])
        .output()
        .expect("run atune run");
    let stderr = String::from_utf8_lossy(&capped.stderr);
    assert!(!capped.status.success(), "the capped run stops: {stderr}");
    assert!(stderr.contains("journal bytes"), "{stderr}");
    let written = trials_json(&study).len();
    assert!(
        (1..12).contains(&written),
        "the cap stopped the run after {written} trial(s)"
    );

    for (flag, cap, resource) in [
        ("--journal-max-records", "2", "journal records"),
        ("--journal-max-bytes", "64", "journal bytes"),
    ] {
        let refused = atune()
            .args(["trials", "--study", &study, flag, cap])
            .output()
            .expect("run atune trials");
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert_eq!(refused.status.code(), Some(1), "{flag} {cap}: {stderr}");
        assert!(stderr.contains(resource), "{flag} {cap}: {stderr}");
    }

    let raised = atune()
        .args([
            "trials",
            "--study",
            &study,
            "--format",
            "json",
            "--journal-max-bytes",
            "8192",
        ])
        .output()
        .expect("run atune trials");
    assert!(raised.status.success(), "{raised:?}");
    let trials: Vec<Value> = serde_json::from_slice(&raised.stdout).expect("trials json parses");
    assert_eq!(trials.len(), written);
}

/// A journal cap on a spec that is not a `*.atj` journal is a usage mistake
/// (exit 2) that names the spec, reported before anything is opened.
#[test]
fn journal_caps_refuse_every_other_spec() {
    let dir = TempDir::new().unwrap();
    let sqlite = journal(&dir, "study.db");
    fs::write(&sqlite, b"").expect("create the file");
    let optuna = journal(&dir, "optuna.log");
    fs::write(&optuna, b"").expect("create the Optuna journal");
    let remote = "atune://127.0.0.1:9";

    for args in [
        vec!["trials", "--study", &sqlite, "--journal-max-records", "4"],
        vec!["best", "--study", remote, "--journal-max-bytes", "4096"],
        vec![
            "import",
            &optuna,
            "--storage",
            &sqlite,
            "--journal-max-records",
            "4",
        ],
        vec![
            "serve",
            "--storage",
            ":memory:",
            "--journal-max-records",
            "4",
        ],
    ] {
        let refused = atune().args(&args).output().expect("run atune");
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert_eq!(refused.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains("is not one"), "{args:?}: {stderr}");
    }
    assert_eq!(
        fs::read(&sqlite).expect("the file stays").len(),
        0,
        "nothing opened the SQLite file"
    );
}

/// A zero worker count, seed fan, or connection limit is a usage mistake
/// (exit 2) that names the flag, refused by the parser before a study file is
/// written or a socket is bound.
#[test]
fn zero_counts_are_refused_at_parse_time() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "study.atj");
    let child = child();
    let run = |flag: &'static str| {
        vec![
            "run",
            "--study",
            &study,
            "--trials",
            "1",
            flag,
            "0",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child,
            "--x={x}",
        ]
    };
    for (args, flag) in [
        (run("--parallel"), "--parallel"),
        (run("--seeds"), "--seeds"),
        (
            vec![
                "serve",
                "--storage",
                ":memory:",
                "--bind",
                "127.0.0.1:0",
                "--max-connections",
                "0",
            ],
            "--max-connections",
        ),
    ] {
        let refused = atune()
            .args(&args)
            .timeout(Duration::from_secs(20))
            .output()
            .expect("run atune");
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert_eq!(refused.status.code(), Some(2), "{flag} 0: {stderr}");
        assert!(
            stderr.contains(&format!("invalid value '0' for '{flag}")),
            "{flag} 0: {stderr}"
        );
        assert!(refused.stdout.is_empty(), "{flag} 0 printed to stdout");
    }
    assert!(!Path::new(&study).exists(), "no study file was written");
}

/// Runs `atune run --sampler <sampler>` for `trials` single-worker trials of
/// the toy objective at seed 1, with `envs` set on the run (children inherit
/// them), and returns the run's stdout and its trials.
fn run_with_sampler(
    dir: &TempDir,
    sampler: &str,
    trials: &str,
    envs: &[(&str, &str)],
) -> (String, Vec<Value>) {
    let study = journal(dir, &format!("{sampler}.atj"));
    let mut command = atune();
    command.args([
        "run",
        "--study",
        &study,
        "--trials",
        trials,
        "--seed",
        "1",
        "--sampler",
        sampler,
        "--param",
        // The grid enumerates only stepped spaces: five points on [0, 1].
        if sampler == "grid" {
            "x=uniform(0,1,0.25)"
        } else {
            "x=uniform(0,1)"
        },
        "--",
        &child(),
        "--x={x}",
    ]);
    for (key, value) in envs {
        command.env(key, value);
    }
    let output = command.output().expect("run atune run");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{sampler}: {stdout}{stderr}");
    (stdout, trials_json(&study))
}

/// `--sampler gp` and `--sampler cmaes` drive `atune run` to completion, and
/// each sampler choice, at one seed, proposes its own sequence: none of the
/// five is another one under a different name.
#[test]
fn run_drives_each_sampler_choice_to_its_own_search() {
    let dir = TempDir::new().unwrap();
    let mut searches: Vec<(&str, Vec<f64>)> = Vec::new();
    for sampler in ["random", "tpe", "qmc", "gp", "cmaes"] {
        let (stdout, trials) = run_with_sampler(&dir, sampler, "14", &[]);
        assert!(
            stdout.contains(&format!("14 trials on 1 worker(s), sampler {sampler}\n")),
            "{stdout}"
        );
        assert!(
            stdout.contains("14 trial(s): 14 complete, 0 pruned, 0 failed"),
            "{stdout}"
        );
        let xs: Vec<f64> = trials
            .iter()
            .map(|trial| trial["params"]["x"].as_f64().expect("x is recorded"))
            .collect();
        assert_eq!(xs.len(), 14, "{sampler}");
        assert!(
            xs.iter().all(|x| (0.0..=1.0).contains(x)),
            "{sampler}: {xs:?}"
        );
        for (other, seen) in &searches {
            assert_ne!(&xs, seen, "{sampler} repeats {other}'s search");
        }
        searches.push((sampler, xs));
    }
}

/// A child of `atune run --sampler gp|cmaes` can `atune ask` for a parameter
/// the run did not declare, on every trial — including the ones that start
/// after CMA-ES has persisted its state.
#[test]
fn children_of_a_gp_or_cmaes_run_can_ask() {
    let dir = TempDir::new().unwrap();
    let atune_bin = cargo::cargo_bin("atune");
    let atune_bin = atune_bin.to_str().expect("the binary path is UTF-8");
    for sampler in ["gp", "cmaes"] {
        let (stdout, trials) = run_with_sampler(&dir, sampler, "4", &[("CHILD_ASK", atune_bin)]);
        assert!(
            stdout.contains("4 trial(s): 4 complete, 0 pruned, 0 failed"),
            "{sampler}: {stdout}"
        );
        assert_eq!(trials.len(), 4, "{sampler}");
        for trial in &trials {
            let z = trial["params"]["z"].as_f64();
            assert!(
                z.is_some_and(|z| (0.0..=1.0).contains(&z)),
                "{sampler}: the child's ask recorded no z in {trial}"
            );
        }
    }
}

/// A child of `atune run --sampler grid` can `atune ask` for a parameter
/// the grid does not cover: its ask rebuilds the grid from the study's stored
/// space instead of refusing for want of one, and the uncovered parameter
/// takes the grid's uniform fallback.
#[test]
fn children_of_a_grid_run_can_ask() {
    let dir = TempDir::new().unwrap();
    let atune_bin = cargo::cargo_bin("atune");
    let atune_bin = atune_bin.to_str().expect("the binary path is UTF-8");
    let (stdout, trials) = run_with_sampler(&dir, "grid", "5", &[("CHILD_ASK", atune_bin)]);
    assert!(
        stdout.contains("5 trial(s): 5 complete, 0 pruned, 0 failed"),
        "{stdout}"
    );
    let mut xs: Vec<f64> = trials
        .iter()
        .map(|trial| trial["params"]["x"].as_f64().expect("x is recorded"))
        .collect();
    xs.sort_by(f64::total_cmp);
    assert_eq!(
        xs,
        [0.0, 0.25, 0.5, 0.75, 1.0],
        "the grid visits every point once"
    );
    for trial in &trials {
        let z = trial["params"]["z"].as_f64();
        assert!(
            z.is_some_and(|z| (0.0..=1.0).contains(&z)),
            "the child's ask recorded no z in {trial}"
        );
    }
}

/// A standalone `atune ask` works under `--sampler gp`, whose state is
/// recomputed from the study, and its `tell` reads the sampler back from the
/// session pointer; it refuses `--sampler cmaes`, whose state would be lost
/// between invocations, before creating a study.
#[test]
fn standalone_ask_takes_gp_and_refuses_cmaes() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "gp.atj");
    atune()
        .args([
            "ask",
            "--study",
            &study,
            "--sampler",
            "gp",
            "x",
            "uniform(0,1)",
        ])
        .assert()
        .success();
    atune()
        .args(["tell", "--study", &study, "0.25"])
        .assert()
        .success();
    let trials = trials_json(&study);
    let [trial] = trials.as_slice() else {
        panic!("expected `trials` to have length 1, got {}", trials.len());
    };
    assert_eq!(trial["state"], "complete");

    let refused = journal(&dir, "cmaes.atj");
    atune()
        .args([
            "ask",
            "--study",
            &refused,
            "--sampler",
            "cmaes",
            "x",
            "uniform(0,1)",
        ])
        .assert()
        .code(2)
        .stderr(str::contains(
            "scripted ask/tell does not support stateful samplers",
        ));
    assert!(
        !session(&refused).exists(),
        "no session pointer was written"
    );
    atune()
        .args(["trials", "--study", &refused])
        .assert()
        .code(2)
        .stderr(str::contains("no study in"));
}

/// Only a child's environment handoff may join under a stateful sampler: a
/// session pointer edited to name `cmaes` is refused by `ask` and `tell`
/// alike, and the trial stays running for the restored pointer to finish.
#[test]
fn a_pointer_naming_cmaes_is_refused_by_ask_and_tell() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "pointer-cmaes.atj");
    atune()
        .args(["ask", "--study", &study, "x", "uniform(0,1)"])
        .assert()
        .success();
    let pointer = session(&study);
    let original = fs::read(&pointer).unwrap();
    let mut value: Value = serde_json::from_slice(&original).unwrap();
    value["sampler"] = Value::from("cmaes");
    fs::write(&pointer, serde_json::to_vec(&value).unwrap()).unwrap();

    for command in [vec!["ask", "y", "uniform(0,1)"], vec!["tell", "0.5"]] {
        atune()
            .args(&command[..1])
            .args(["--study", &study])
            .args(&command[1..])
            .assert()
            .code(2)
            .stderr(str::contains(
                "scripted ask/tell does not support stateful samplers",
            ));
    }
    let trials = trials_json(&study);
    assert_eq!(trials[0]["state"], "running");
    assert!(trials[0]["params"].get("y").is_none(), "no y was written");

    fs::write(&pointer, original).unwrap();
    atune()
        .args(["tell", "--study", &study, "0.5"])
        .assert()
        .success();
    assert_eq!(trials_json(&study)[0]["state"], "complete");
}

#[test]
fn run_reports_held_out_values_and_test_ranked_best() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "held-out.atj");
    let output = atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "1",
            "--seeds",
            "2",
            "--test-seeds",
            "2",
            "--test-top-k",
            "1",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .output()
        .expect("run the held-out stage");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("CLI output is UTF-8");
    assert!(
        stdout.contains("atune run: test-seed re-evaluation of 1 config(s):\n"),
        "{stdout}"
    );
    assert!(stdout.contains("overfit gap "), "{stdout}");
    assert!(
        stdout.contains("atune run: test-seed best is trial #0\n"),
        "{stdout}"
    );
    assert!(!stdout.contains("tuning overfit its seeds"), "{stdout}");
}

#[test]
fn run_reports_when_no_configuration_survives_test_seeds() {
    let dir = TempDir::new().unwrap();
    let study = journal(&dir, "no-held-out.atj");
    let output = atune()
        .env("CHILD_EXIT", "1")
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "1",
            "--seeds",
            "2",
            "--test-seeds",
            "2",
            "--param",
            "x=uniform(0,1)",
            "--",
            &child(),
            "--x={x}",
        ])
        .output()
        .expect("run with failed test candidates");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("CLI output is UTF-8");
    assert!(
        stdout.contains("atune run: test-seed re-evaluation of 0 config(s):\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("atune run: no configuration survived its test seeds\n"),
        "{stdout}"
    );
}

#[test]
fn run_marks_a_test_ranked_winner_that_differs_from_tune_rank() {
    let dir = TempDir::new().unwrap();
    let source = dir.path().join("seed-sensitive-child.rs");
    let child = dir
        .path()
        .join(format!("seed-sensitive-child{}", consts::EXE_SUFFIX));
    fs::write(
        &source,
        r#"
use std::env;

fn main() {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let x = arguments
        .iter()
        .find_map(|arg| arg.strip_prefix("--x=").map(str::to_owned))
        .expect("x argument")
        .parse::<u32>()
        .expect("integer x");
    let seed = env::var("ATUNE_SEED").expect("objective seed");
    let test_seeds = arguments
        .iter()
        .find_map(|arg| arg.strip_prefix("--held-out-seeds="))
        .expect("test seed set");
    let is_test = test_seeds.split(',').any(|candidate| candidate == seed);
    let value = match (is_test, x) {
        (false, 0) | (true, 1) => 0,
        (false, 1) | (true, 0) => 100,
        _ => panic!("unexpected x value"),
    };
    println!("{value}");
}
"#,
    )
    .expect("write seed-sensitive child source");
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let status = process::Command::new(rustc)
        .arg("--edition=2021")
        .arg(&source)
        .arg("-o")
        .arg(&child)
        .status()
        .expect("compile seed-sensitive child");
    assert!(status.success(), "seed-sensitive child compilation failed");

    let protocol = SeedProtocol::new().with_tune_seeds(2).with_test_seeds(2);
    let test_seeds = (0..2)
        .map(|replicate| protocol.test_seed(0, 0, replicate).to_string())
        .collect::<Vec<_>>()
        .join(",");
    let held_out_seeds = format!("--held-out-seeds={test_seeds}");
    let study = journal(&dir, "reordered-best.atj");
    let output = atune()
        .args([
            "run",
            "--study",
            &study,
            "--trials",
            "2",
            "--seeds",
            "2",
            "--test-seeds",
            "2",
            "--test-top-k",
            "2",
            "--sampler",
            "grid",
            "--param",
            "x=int(0,1)",
            "--",
            child.to_str().expect("child path is UTF-8"),
            &held_out_seeds,
            "--x={x}",
        ])
        .output()
        .expect("run tune and test ranking");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("CLI output is UTF-8");
    assert!(
        stdout.contains(
            "atune run: test-seed best is trial #1 (differs from the tune-ranked best — tuning overfit its seeds)\n"
        ),
        "{stdout}"
    );
}
