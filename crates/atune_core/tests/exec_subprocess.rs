// Without the `system` feature the subprocess executor does not exist and this
// whole file compiles away; keep the empty crate documentation-clean.
#![allow(missing_docs)]
#![cfg(feature = "system")]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "an integration test may panic and compare exact values"
)]
//! End-to-end tests for the subprocess executor.
//!
//! Every test drives a **real child process** — a tiny helper compiled once
//! with `rustc` into `CARGO_TARGET_TMPDIR` (no shell, no `bash`, no external
//! command). The helper's behaviour is steered entirely through the environment
//! and argument vector the executor hands it, so the same 40-line program
//! exercises substitution, the env handshake, every exit-status branch, the
//! timeout, parallelism, and journal resume.

use atune_core::clock::ManualClock;
use atune_core::exec::{
    CommandTemplate, DEFAULT_PARAM_PREFIX, ENV_SEED, ENV_STUDY, ENV_TRIAL, ENV_TRIAL_EPOCH,
    ENV_TRIAL_NUMBER, ENV_TRIAL_WORKER, Subprocess,
};
use atune_core::id::TrialId;
use atune_core::seed::{Stream, seed_for};
use atune_core::seed_protocol::SeedProtocol;
use atune_core::space::{ParamValue, dsl};
use atune_core::storage::JournalStorage;
use atune_core::study::{Budget, Study, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialState};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The source of the helper child, compiled at test time.
///
/// It is driven by environment variables the test sets through the executor's
/// [`Subprocess::env`]:
///
/// - `CHILD_RECORD_DIR`  — write `rec-<ATUNE_TRIAL>.txt` recording argv + env;
/// - `CHILD_CONC_DIR`    — mark self alive, sleep, count live peers (concurrency);
/// - `CHILD_SLEEP_MS`    — sleep this long (to be killed by a timeout);
/// - `CHILD_STDERR`      — print this to stderr;
/// - `CHILD_ECHO_ENV`    — print the value of the named env var (the objective);
/// - `CHILD_STDOUT`      — otherwise, print this literal as the objective;
/// - `CHILD_EXIT`        — exit with this code (default 0).
const CHILD_SRC: &str = r#"
use std::env;
use std::fs;
use std::time::Duration;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();

    // Concurrency probe: mark alive, sleep to create an overlap window, count.
    let mut concurrency = 0usize;
    if let Ok(cdir) = env::var("CHILD_CONC_DIR") {
        let trial = env::var("ATUNE_TRIAL").unwrap_or_else(|_| "x".to_string());
        let me = format!("{cdir}/alive-{trial}");
        let _ = fs::write(&me, b"");
        std::thread::sleep(Duration::from_millis(100));
        concurrency = fs::read_dir(&cdir).map(|d| d.count()).unwrap_or(0);
        let _ = fs::remove_file(&me);
    }

    if let Ok(dir) = env::var("CHILD_RECORD_DIR") {
        let trial = env::var("ATUNE_TRIAL").unwrap_or_else(|_| "none".to_string());
        let path = format!("{dir}/rec-{trial}.txt");
        let mut out = String::new();
        for a in &args {
            out.push_str("arg\t");
            out.push_str(a);
            out.push('\n');
        }
        let mut vars: Vec<(String, String)> =
            env::vars().filter(|(k, _)| k.starts_with("ATUNE_")).collect();
        vars.sort();
        for (k, v) in vars {
            out.push_str("env\t");
            out.push_str(&k);
            out.push('\t');
            out.push_str(&v);
            out.push('\n');
        }
        out.push_str("conc\t");
        out.push_str(&concurrency.to_string());
        out.push('\n');
        let _ = fs::write(&path, out);
    }

    if let Ok(ms) = env::var("CHILD_SLEEP_MS") {
        if let Ok(ms) = ms.parse::<u64>() {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }

    if let Ok(s) = env::var("CHILD_STDERR") {
        eprintln!("{s}");
    }

    if let Ok(key) = env::var("CHILD_ECHO_ENV") {
        if let Ok(v) = env::var(&key) {
            println!("{v}");
        }
    } else if let Ok(s) = env::var("CHILD_STDOUT") {
        println!("{s}");
    }

    let code: i32 = env::var("CHILD_EXIT").ok().and_then(|c| c.parse().ok()).unwrap_or(0);
    std::process::exit(code);
}
"#;

/// A typed empty argument list (the child then reads everything from its env).
const NO_ARGS: [&str; 0] = [];

/// Compiles the helper child once and returns its path.
///
/// # Why the file names carry a process id
///
/// `CARGO_TARGET_TMPDIR` is a fixed path for this test target, so every run of
/// this binary — including two started by *different* `cargo test` invocations
/// against the same `target/` — resolves it identically. Without the pid, two
/// such runs write one source file and point two `rustc` processes at one `-o`,
/// and the loser dies with `compiling the test child failed` in whichever test
/// happened to touch [`child_bin`] first. Nothing is wrong with the code under
/// test when that happens, which is exactly what makes it expensive: the
/// failing test name is arbitrary, and it reproduces only while another sweep
/// is running.
///
/// This is not hypothetical, and it is not rare on a shared `target/`: four
/// simultaneous runs of this binary failed 4 for 4, naming three different
/// tests. Cargo serializes the test binaries *within* one invocation and
/// promises nothing across invocations, so the isolation has to come from here.
fn child_bin() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let pid = std::process::id();
        sweep_dead_children(&tmp, pid);
        let src = tmp.join(format!("exec_child-{pid}.rs"));
        std::fs::write(&src, CHILD_SRC).expect("write the child source");
        let bin = tmp.join(format!("exec_child-{pid}{}", std::env::consts::EXE_SUFFIX));
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let status = Command::new(rustc)
            .arg("--edition=2021")
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .status()
            .expect("run rustc to build the test child (rustc must be on PATH)");
        assert!(status.success(), "compiling the test child failed");
        // The source has done its job; only the binary is needed from here.
        let _ = std::fs::remove_file(&src);
        bin
    })
    .clone()
}

/// Removes `exec_child-*` files left by runs that have since exited.
///
/// Naming the helper after the process is what stops two runs colliding, and
/// its cost is that every run leaves a four-megabyte binary behind — unbounded
/// growth in a directory nobody thinks to look in, which is a poor trade for
/// fixing a race. Each run therefore tidies up after its dead predecessors: a
/// pid with no live process cannot still be using its copy.
///
/// Best-effort throughout. A file that cannot be read or removed is skipped
/// rather than failing a test run over housekeeping, and a live sibling's files
/// are left strictly alone. On a system without `/proc` nothing is claimed dead,
/// so the sweep does nothing rather than guess.
fn sweep_dead_children(tmp: &Path, self_pid: u32) {
    if !PathBuf::from("/proc").is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(tmp) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix("exec_child-") else {
            continue;
        };
        // `exec_child-1234` and `exec_child-1234.rs` both belong to pid 1234.
        let Ok(pid) = rest.trim_end_matches(".rs").parse::<u32>() else {
            continue;
        };
        if pid != self_pid && !PathBuf::from(format!("/proc/{pid}")).exists() {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// A unique, freshly created directory under the test's temp dir.
fn fresh_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("exec-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create the test directory");
    dir
}

/// A path as a UTF-8 string, for passing as an environment value.
fn as_str(path: &Path) -> String {
    path.to_str().expect("test paths are UTF-8").to_owned()
}

#[cfg(target_os = "linux")]
fn proc_entries(path: &str) -> usize {
    std::fs::read_dir(path)
        .unwrap_or_else(|err| panic!("read {path}: {err}"))
        .count()
}

#[cfg(target_os = "linux")]
fn run_isolated_resource_probe(test_name: &str) {
    if std::env::var_os("ATUNE_EXEC_RESOURCE_PROBE").is_some() {
        return;
    }
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_name, "--nocapture"])
        .env("ATUNE_EXEC_RESOURCE_PROBE", "1")
        .status()
        .unwrap();
    assert!(status.success(), "isolated resource probe failed: {status}");
}

/// Every trial of `study`, sorted by trial number.
fn sorted_trials(study: &Study) -> Vec<FrozenTrial> {
    let view = study.view().expect("sync the study view");
    let mut trials: Vec<FrozenTrial> = view.all().cloned().collect();
    trials.sort_by_key(|trial| trial.number.get());
    trials
}

/// One child's recorded argv, `ATUNE_*` environment, and observed concurrency.
struct Record {
    args: Vec<String>,
    env: BTreeMap<String, String>,
    concurrency: usize,
}

/// Reads the record a child wrote for `trial` into `dir`.
fn read_record(dir: &Path, trial: TrialId) -> Record {
    let path = dir.join(format!("rec-{}.txt", trial.get()));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let mut args = Vec::new();
    let mut env = BTreeMap::new();
    let mut concurrency = 0;
    for line in text.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        match fields.as_slice() {
            ["arg", value] => args.push((*value).to_owned()),
            ["env", key, value] => {
                env.insert((*key).to_owned(), (*value).to_owned());
            }
            ["conc", value] => concurrency = value.parse().unwrap_or(0),
            _ => {}
        }
    }
    Record {
        args,
        env,
        concurrency,
    }
}

/// The shortest-round-trip text a float renders to, matching the executor.
fn render_f64(value: &ParamValue) -> String {
    match value {
        ParamValue::F64(v) => format!("{v}"),
        other => panic!("expected a float, got {other:?}"),
    }
}

#[test]
fn template_substitution_places_the_sampled_value_in_argv() {
    let dir = fresh_dir("subst");
    let schema = dsl::parse_schema([("lr", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), ["--lr={lr}"]).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .env("CHILD_RECORD_DIR", as_str(&dir))
        .env("CHILD_STDOUT", "0.5");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("subst").with_seed(7).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    let trials = sorted_trials(&study);
    assert_eq!(trials.len(), 1);
    assert_eq!(trials[0].state, TrialState::Complete);

    let sampled = render_f64(trials[0].params.get("lr").expect("lr was sampled"));
    let record = read_record(&dir, trials[0].id);
    assert!(
        record.args.contains(&format!("--lr={sampled}")),
        "argv {:?} does not carry the substituted --lr={sampled}",
        record.args
    );
}

#[test]
fn the_environment_handshake_sets_the_identity_and_seed_vars() {
    let dir = fresh_dir("env");
    let seed = 123;
    let schema = dsl::parse_schema([("lr", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX)
        .env("CHILD_RECORD_DIR", as_str(&dir))
        .env("CHILD_STDOUT", "1.0");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("env").with_seed(seed).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    let trials = sorted_trials(&study);
    let trial = &trials[0];
    let record = read_record(&dir, trial.id);

    assert_eq!(
        record.env.get(ENV_STUDY),
        Some(&study.id().get().to_string())
    );
    assert_eq!(record.env.get(ENV_TRIAL), Some(&trial.id.get().to_string()));
    assert_eq!(
        record.env.get(ENV_TRIAL_WORKER),
        Some(&study.worker().get().to_string())
    );
    assert_eq!(
        record.env.get(ENV_TRIAL_EPOCH).map(String::as_str),
        Some("1")
    );
    assert_eq!(
        record.env.get(ENV_TRIAL_NUMBER),
        Some(&trial.number.get().to_string())
    );
    // The child seed is a pure function of the trial number — determinism.
    let expected_seed = seed_for(seed, trial.number.get(), Stream::Objective).to_string();
    assert_eq!(record.env.get(ENV_SEED), Some(&expected_seed));
    // The parameter was exported under the default prefix.
    let sampled = render_f64(trial.params.get("lr").unwrap());
    assert_eq!(
        record.env.get(&format!("{DEFAULT_PARAM_PREFIX}lr")),
        Some(&sampled)
    );
}

/// Held-out reevaluation is a read-only objective replay, not a live owner
/// handoff. A subprocess must still run while omitting mutation authority.
#[test]
fn held_out_subprocess_replay_does_not_require_a_live_owner_token() {
    let dir = fresh_dir("held-out-no-owner");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::new(
        schema.clone(),
        CommandTemplate::new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "1.0");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(1).with_test_seeds(1))
        .create(
            StudyConfig::new("held-out-subprocess")
                .with_seed(7)
                .with_space(schema),
        )
        .unwrap();
    exec.run(&study).unwrap();

    let report = study.reevaluate_with(&exec, 1).unwrap();
    assert!(
        report.best_entry().is_some(),
        "held-out subprocess survived"
    );
    let trial = study.view().unwrap().all().next().unwrap().clone();
    assert_eq!(study.trial_fan(trial.id).unwrap().unwrap().test.len(), 1);
    let replay = std::fs::read_to_string(dir.join("rec-none.txt")).unwrap();
    assert!(
        replay
            .lines()
            .any(|line| line.starts_with("env\tATUNE_STUDY\t"))
    );
    assert!(
        !replay
            .lines()
            .any(|line| line.starts_with("env\tATUNE_TRIAL\t"))
    );
    assert!(
        !replay
            .lines()
            .any(|line| line.starts_with("env\tATUNE_TRIAL_WORKER\t"))
    );
    assert!(
        !replay
            .lines()
            .any(|line| line.starts_with("env\tATUNE_TRIAL_EPOCH\t"))
    );
}

#[test]
fn a_zero_exit_records_the_value_the_child_computed_from_its_parameter() {
    // The child echoes its own sampled parameter as the objective, so a correct
    // value proves the whole loop: sample -> env -> child -> stdout -> tell.
    let schema = dsl::parse_schema([("x", "uniform(-3.0, 3.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX)
        .env("CHILD_ECHO_ENV", format!("{DEFAULT_PARAM_PREFIX}x"));

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("value").with_seed(5).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Complete);
    let sampled = trial.params.get("x").unwrap().as_f64().unwrap();
    assert_eq!(
        trial.single_objective_value(),
        Some(sampled),
        "the objective must be exactly the value the child was handed"
    );
}

#[test]
fn the_prune_sentinel_exit_records_a_pruned_trial() {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    // Exit with the default prune sentinel (42).
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .env("CHILD_EXIT", "42");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("prune").with_seed(1).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Pruned);
    // Pruned before any report, so it has no objective value — the honest answer.
    assert_eq!(trial.objective_value(), None);
}

#[test]
fn a_nonzero_exit_records_a_failed_trial_and_keeps_stderr() {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .env("CHILD_EXIT", "3")
        .env("CHILD_STDERR", "cuda-out-of-memory");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("fail").with_seed(1).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Failed);
    let error = trial
        .error
        .as_deref()
        .expect("a failed trial keeps its error");
    assert!(
        error.contains("code 3"),
        "error {error:?} omits the exit code"
    );
    assert!(
        error.contains("cuda-out-of-memory"),
        "error {error:?} lost the child's stderr"
    );
}

#[test]
fn a_garbage_objective_on_a_zero_exit_is_a_clean_failure() {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    // Exit 0 but print something that is not a number — a bug in the program.
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .env("CHILD_STDOUT", "training complete!");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("garbage").with_seed(1).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Failed);
    assert!(
        trial
            .error
            .as_deref()
            .unwrap()
            .contains("objective could not be read")
    );
}

#[test]
fn bounded_capture_keeps_the_objective_tail() {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .capture_limit(32)
        .env(
            "CHILD_STDOUT",
            format!("{}\n0.5", "discarded-output".repeat(32)),
        );
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(
            StudyConfig::new("bounded-capture")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    exec.run(&study).unwrap();

    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Complete);
    assert_eq!(trial.single_objective_value(), Some(0.5));
}

#[test]
fn a_timeout_kills_the_child_and_fails_the_trial() {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    // The child would sleep ten seconds; the timeout is 200 ms.
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .timeout(Duration::from_millis(200))
        .env("CHILD_SLEEP_MS", "10000")
        .env("CHILD_STDOUT", "0.0");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("timeout").with_seed(1).with_space(schema))
        .unwrap();
    let started = std::time::Instant::now();
    exec.run(&study).unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the timeout did not kill the child promptly"
    );

    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Failed);
    assert!(trial.error.as_deref().unwrap().contains("timeout"));
}

/// A child that prints its objective, exits cleanly, but leaves a backgrounded
/// process holding the stdout pipe open must NOT stall the run: the bounded
/// drain cancels and joins the reader once the child itself has exited, and the
/// trial still completes on the value the child printed.
///
/// Without the bound, the reader thread would block on the inherited pipe for
/// the full lifetime of the backgrounded `sleep` (30 s here).
#[cfg(unix)]
#[test]
fn a_backgrounded_pipe_holder_does_not_stall_the_run() {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    // `sh` prints the objective and exits 0 at once, but backgrounds a 30 s
    // `sleep` that inherits the stdout pipe. No timeout is set — this is the
    // pure inherited-pipe hang, independent of `--timeout`.
    let template = CommandTemplate::new("/bin/sh", ["-c", "sleep 30 & echo 0.5; exit 0"]).unwrap();
    let exec = Subprocess::new(schema.clone(), template).unwrap();

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("bg").with_seed(1).with_space(schema))
        .unwrap();

    let started = std::time::Instant::now();
    exec.run(&study).unwrap();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(20),
        "the run stalled on an inherited pipe for {elapsed:?} (background sleep is 30 s)"
    );

    let trial = &sorted_trials(&study)[0];
    assert_eq!(
        trial.state,
        TrialState::Complete,
        "the child exited 0 and printed a value; it should complete"
    );
    assert_eq!(trial.single_objective_value(), Some(0.5));
}

/// A `--timeout` against a child that spawns a surviving descendant kills within
/// a bounded margin of the deadline (part b: the run never hangs), and the
/// descendant is actually gone afterward (part a: the whole process group is
/// killed, not just the direct child).
#[cfg(unix)]
#[test]
fn a_timeout_kills_a_surviving_descendant_within_a_bounded_margin() {
    let dir = fresh_dir("descendant");
    let marker = dir.join("survived.marker");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();

    // A grandchild that writes the marker ONLY if it outlives the timeout by
    // reaching 5 s, plus a parent that itself sleeps 30 s. The grandchild
    // inherits the stdout pipe, so a pid-only kill would both leak it and stall
    // the reader-thread join past the deadline.
    let script = format!("(sleep 5; : > '{}') & sleep 30", marker.display());
    let template = CommandTemplate::new("/bin/sh", ["-c", script.as_str()]).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .timeout(Duration::from_secs(1));

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(
            StudyConfig::new("descendant")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    let started = std::time::Instant::now();
    exec.run(&study).unwrap();
    let elapsed = started.elapsed();
    // 1 s deadline + a generous drain margin, and nowhere near the 5 s marker
    // delay or the 30 s parent sleep. This holds even if the group kill missed,
    // because the bounded drain still cancels and joins the reader (part b).
    assert!(
        elapsed < Duration::from_secs(4),
        "the timeout was not enforced within a bounded margin: {elapsed:?}"
    );

    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Failed);
    assert!(trial.error.as_deref().unwrap().contains("timeout"));

    // Wait past the descendant's 5 s marker delay, then confirm the group kill
    // reached it: a working kill prevents the marker from ever appearing.
    std::thread::sleep(Duration::from_secs(6).saturating_sub(started.elapsed()));
    assert!(
        !marker.exists(),
        "the descendant survived the group kill — marker {marker:?} was written"
    );
}

#[cfg(all(unix, target_os = "linux"))]
#[test]
fn repeated_normal_exit_background_children_do_not_accumulate_resources() {
    run_isolated_resource_probe(
        "repeated_normal_exit_background_children_do_not_accumulate_resources",
    );
    if std::env::var_os("ATUNE_EXEC_RESOURCE_PROBE").is_none() {
        return;
    }
    let dir = fresh_dir("repeated-normal");
    let marker = dir.join("survived.marker");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let script = format!("(sleep 1; : > '{}') & echo 0.5; exit 0", marker.display());
    let template = CommandTemplate::new("/bin/sh", ["-c", script.as_str()]).unwrap();
    let exec = Subprocess::new(schema.clone(), template).unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .parallelism(1)
        .budget(Budget::trials(24))
        .create(
            StudyConfig::new("repeated-normal-exit")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    let tasks_before = proc_entries("/proc/self/task");
    let fds_before = proc_entries("/proc/self/fd");
    exec.run(&study).unwrap();
    let tasks_after = proc_entries("/proc/self/task");
    let fds_after = proc_entries("/proc/self/fd");

    assert!(
        sorted_trials(&study)
            .iter()
            .all(|trial| trial.state == TrialState::Complete)
    );
    std::thread::sleep(Duration::from_secs(2));
    assert!(
        !marker.exists(),
        "a normal-exit descendant survived ownership cleanup"
    );
    assert!(
        tasks_after <= tasks_before + 2,
        "reader threads accumulated: {tasks_before} -> {tasks_after}"
    );
    assert!(
        fds_after <= fds_before + 2,
        "reader/cancellation fds accumulated: {fds_before} -> {fds_after}"
    );
}

#[cfg(all(unix, target_os = "linux"))]
#[test]
fn repeated_timeouts_do_not_accumulate_reader_resources() {
    run_isolated_resource_probe("repeated_timeouts_do_not_accumulate_reader_resources");
    if std::env::var_os("ATUNE_EXEC_RESOURCE_PROBE").is_none() {
        return;
    }
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new("/bin/sh", ["-c", "sleep 60 & sleep 60"]).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .timeout(Duration::from_millis(20));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .parallelism(1)
        .budget(Budget::trials(24))
        .create(
            StudyConfig::new("repeated-timeouts")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    let tasks_before = proc_entries("/proc/self/task");
    let fds_before = proc_entries("/proc/self/fd");
    exec.run(&study).unwrap();
    let tasks_after = proc_entries("/proc/self/task");
    let fds_after = proc_entries("/proc/self/fd");

    assert!(
        sorted_trials(&study)
            .iter()
            .all(|trial| trial.state == TrialState::Failed)
    );
    assert!(
        tasks_after <= tasks_before + 2,
        "reader threads accumulated after timeouts: {tasks_before} -> {tasks_after}"
    );
    assert!(
        fds_after <= fds_before + 2,
        "reader/cancellation fds accumulated after timeouts: {fds_before} -> {fds_after}"
    );
}

#[test]
fn parallelism_runs_several_children_at_once() {
    let record_dir = fresh_dir("par-rec");
    let conc_dir = fresh_dir("par-conc");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .env("CHILD_RECORD_DIR", as_str(&record_dir))
        .env("CHILD_CONC_DIR", as_str(&conc_dir))
        .env("CHILD_STDOUT", "1.0");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .parallelism(4)
        .budget(Budget::trials(8))
        .create(StudyConfig::new("parallel").with_seed(1).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    let trials = sorted_trials(&study);
    assert_eq!(trials.len(), 8);
    assert!(trials.iter().all(|t| t.state == TrialState::Complete));

    // At least one child observed a peer alive at the same time: real overlap.
    let peak = trials
        .iter()
        .map(|t| read_record(&record_dir, t.id).concurrency)
        .max()
        .unwrap_or(0);
    assert!(
        peak >= 2,
        "no two children were ever alive together (peak concurrency {peak})"
    );
}

#[test]
fn a_subprocess_study_resumes_from_its_journal() {
    let dir = fresh_dir("resume");
    let path = dir.join("study.jsonl");
    let schema = dsl::parse_schema([("x", "uniform(-1.0, 1.0)")]).unwrap();
    let config = StudyConfig::new("resume")
        .with_seed(11)
        .with_space(schema.clone());

    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::new(schema, template)
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX)
        .env("CHILD_ECHO_ENV", format!("{DEFAULT_PARAM_PREFIX}x"));

    // First worker: two trials, then the process "ends".
    let study_id;
    let before;
    {
        let journal = JournalStorage::open(&path).unwrap();
        let study = Study::builder()
            .storage(Arc::new(journal))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(2))
            .create(config)
            .unwrap();
        study_id = study.id();
        exec.run(&study).unwrap();
        assert_eq!(study.trial_count().unwrap(), 2);
        before = sorted_trials(&study);
    }

    // A fresh worker resumes the same journal and runs the study out to four.
    let after;
    {
        let journal = JournalStorage::open(&path).unwrap();
        let study = Study::builder()
            .storage(Arc::new(journal))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(4))
            .load(study_id)
            .unwrap();
        exec.run(&study).unwrap();
        assert_eq!(study.trial_count().unwrap(), 4, "numbering continued");
        after = sorted_trials(&study);
    }

    // The first two trials were replayed, not re-run: same params, same values.
    assert_eq!(after[0].params, before[0].params);
    assert_eq!(after[0].objective_value(), before[0].objective_value());
    assert_eq!(after[1].params, before[1].params);
    assert_eq!(after[1].objective_value(), before[1].objective_value());
    // The two resumed trials completed on the child value they were handed.
    for trial in &after[2..] {
        assert_eq!(trial.state, TrialState::Complete);
        let sampled = trial.params.get("x").unwrap().as_f64().unwrap();
        assert_eq!(trial.single_objective_value(), Some(sampled));
    }
}

// ---------------------------------------------------------------------------
// Explicit subprocess resource caps and the subprocess-outcome metric.
// ---------------------------------------------------------------------------

/// One captured metric event: the two label dimensions and the measured value.
#[derive(Debug, Clone)]
struct MetricEvent {
    metric: String,
    outcome: String,
    value: String,
}

// The metric events emitted on this thread, newest last. Per-thread rather
// than global on purpose: the metric callsite is process-wide and sibling tests
// run their own children in parallel, so a shared buffer would make "exactly
// one measurement" a statement about the whole test binary rather than about
// one child.
thread_local! {
    static THREAD_METRICS: std::cell::RefCell<Vec<MetricEvent>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[derive(Debug, Default)]
struct MetricFields {
    fields: BTreeMap<String, String>,
}

impl tracing::field::Visit for MetricFields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    // An exporter reads a label as the bare string, not its `Debug` rendering.
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }
}

/// A subscriber that files every metric event under the thread that emitted it.
#[derive(Debug)]
struct ThreadLocalMetrics;

impl tracing::Subscriber for ThreadLocalMetrics {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == atune_core::telemetry::METRICS_TARGET
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut visitor = MetricFields::default();
        event.record(&mut visitor);
        let field = |name: &str| visitor.fields.get(name).cloned().unwrap_or_default();
        let captured = MetricEvent {
            metric: field("metric"),
            outcome: field("outcome"),
            value: field("value"),
        };
        THREAD_METRICS.with(|events| events.borrow_mut().push(captured));
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

/// Installs the capture once, process-wide.
///
/// A *global* default rather than a scoped one: a scoped subscriber is visible
/// only while its guard is alive, and `tracing` caches a callsite's interest
/// process-wide, so sibling tests entering and leaving their own scopes can
/// leave the metric callsite cached as disabled. One global registration makes
/// the callsite permanently interesting and the thread-local buffers do the
/// separating.
fn install_metric_capture() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        let _ = tracing::subscriber::set_global_default(ThreadLocalMetrics);
    });
}

/// Runs a one-trial study over `exec` and returns its `subprocess_outcome`
/// measurements.
///
/// The study loop emits its own lifecycle metrics on the same target; only the
/// executor's are kept, so the counts below stay a statement about the
/// subprocess rather than about the rest of the loop.
fn metrics_of(name: &str, exec: &Subprocess) -> Vec<MetricEvent> {
    install_metric_capture();
    THREAD_METRICS.with(|events| events.borrow_mut().clear());

    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        // Sequential: the objective then runs on this thread, which is the one
        // whose buffer is read back.
        .parallelism(1)
        .budget(Budget::trials(1))
        .create(StudyConfig::new(name).with_seed(1).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    THREAD_METRICS.with(|events| {
        events
            .borrow()
            .iter()
            .filter(|event| event.metric == "subprocess_outcome")
            .cloned()
            .collect()
    })
}

/// An executor over the helper child, with `x` declared so `run` can sample it.
fn probe_exec() -> Subprocess {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    Subprocess::new(schema, template).unwrap()
}

#[test]
fn a_capture_limit_of_zero_is_refused_rather_than_capturing_without_a_limit() {
    // `0` is the reader's "retain everything" sentinel, so accepting it would
    // silently remove the one memory bound a runaway child faces while
    // `capture_limit` still claimed to impose one.
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .capture_limit(0)
        .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(
            StudyConfig::new("zero-capture-limit")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    let error = exec.run(&study).unwrap_err();
    assert!(
        matches!(error, atune_core::Error::InvalidSpace(_)),
        "an out-of-range capture limit is a typed configuration error, got {error:?}"
    );
    assert!(error.to_string().contains("capture limit"), "{error}");
    assert_eq!(study.trial_count().unwrap(), 0, "nothing was spawned");
}

#[test]
fn a_capture_limit_above_the_ceiling_is_refused() {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::new(schema.clone(), template)
        .unwrap()
        .capture_limit(atune_core::exec::MAX_OUTPUT_CAPTURE_LIMIT + 1);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(
            StudyConfig::new("huge-capture-limit")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    assert!(matches!(
        exec.run(&study).unwrap_err(),
        atune_core::Error::InvalidSpace(_)
    ));
}

#[test]
fn every_way_a_child_can_end_is_one_honest_subprocess_measurement() {
    let clean = metrics_of("metric-clean", &probe_exec().env("CHILD_STDOUT", "0.5"));
    let failed = metrics_of(
        "metric-failed",
        &probe_exec()
            .env("CHILD_STDOUT", "0.5")
            .env("CHILD_EXIT", "3"),
    );
    let timed_out = metrics_of(
        "metric-timeout",
        &probe_exec()
            .env("CHILD_SLEEP_MS", "10000")
            .timeout(Duration::from_millis(50)),
    );
    // A clean exit that printed nothing the result protocol can read is a
    // program which does not implement the contract, not a crash.
    let garbage = metrics_of("metric-garbage", &probe_exec().env("CHILD_STDOUT", "hello"));
    // A prune is the protocol working: which trials pruned is a `StudyEvent`
    // question, and this metric answers "did the subprocess run cleanly".
    let pruned = metrics_of(
        "metric-pruned",
        &probe_exec()
            .env("CHILD_STDOUT", "0.5")
            .env("CHILD_EXIT", "42"),
    );

    for (label, events) in [
        ("clean", &clean),
        ("failed", &failed),
        ("timed out", &timed_out),
        ("unreadable objective", &garbage),
        ("pruned", &pruned),
    ] {
        assert_eq!(
            events.len(),
            1,
            "{label}: exactly one measurement per child, got {events:?}"
        );
        // The measurement is a duration and nothing else: no argument, no
        // environment value and no path may reach the metric stream.
        assert!(
            events[0].value.parse::<u64>().is_ok(),
            "{label}: the value is a millisecond count, got {:?}",
            events[0].value
        );
    }

    assert_eq!(clean[0].outcome, "ok");
    assert_eq!(failed[0].outcome, "failed");
    assert_eq!(timed_out[0].outcome, "lost");
    assert_eq!(garbage[0].outcome, "unsupported");
    assert_eq!(pruned[0].outcome, "ok");
}

#[test]
fn a_program_that_cannot_be_spawned_still_produces_one_failed_measurement() {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let missing = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("no-such-executable-at-all");
    let template = CommandTemplate::new(missing, NO_ARGS).unwrap();
    let events = metrics_of(
        "metric-spawn-failure",
        &Subprocess::new(schema, template).unwrap(),
    );
    assert_eq!(events.len(), 1, "a failed attempt is still measured once");
    assert_eq!(events[0].outcome, "failed");
}
