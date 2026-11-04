#![allow(
    missing_docs,
    reason = "without the `system` feature this whole file compiles away, and the empty crate has \
              nothing to document"
)]
#![cfg(feature = "system")]
#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test helpers may unwrap and panic"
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
    CommandTemplate, DEFAULT_PARAM_PREFIX, ENV_CHECKPOINT, ENV_EVALUATE, ENV_RECIPE,
    ENV_RESTART_MODE, ENV_RESTART_NOISE, ENV_RESTART_SEED, ENV_RESTART_SHRINK, ENV_SEED, ENV_STUDY,
    ENV_TRIAL, ENV_TRIAL_EPOCH, ENV_TRIAL_NUMBER, ENV_TRIAL_WORKER, Subprocess,
};
use atune_core::id::TrialId;
use atune_core::seed::Stream;
use atune_core::seed_protocol::SeedProtocol;
use atune_core::space::{Distribution, ParamSpec, ParamValue, SpaceSchema, dsl};
use atune_core::storage::JournalStorage;
use atune_core::study::{Budget, Study, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialState};
use std::collections::{BTreeMap, BTreeSet};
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
/// - `CHILD_STDERR_BYTES` — write this many filler bytes to stderr;
/// - `CHILD_STDOUT_BYTES` — write this many filler bytes and a newline to
///   stdout before the objective;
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
            env::vars()
                .filter(|(k, _)| {
                    k.starts_with("ATUNE_")
                        || k.starts_with("CUSTOM_PARAM_")
                        || matches!(k.as_str(), "CUSTOM_CONTROL" | "CUSTOM_DEADLINE")
                })
                .collect();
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

    let filler = |key: &str| env::var(key).ok().and_then(|n| n.parse::<usize>().ok());
    if let Some(n) = filler("CHILD_STDERR_BYTES") {
        use std::io::Write;
        let _ = std::io::stderr().write_all(&vec![b'e'; n]);
    }
    if let Some(n) = filler("CHILD_STDOUT_BYTES") {
        use std::io::Write;
        let mut bytes = vec![b'o'; n];
        bytes.push(b'\n');
        let _ = std::io::stdout().write_all(&bytes);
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
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    for _ in 0..1024 {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = root.join(format!("exec-{tag}-{}-{n}", std::process::id()));
        match std::fs::create_dir(&dir) {
            Ok(()) => return dir,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => panic!("create test directory {}: {error}", dir.display()),
        }
    }
    panic!("could not create an exclusive test directory for {tag}");
}

#[cfg(unix)]
struct TestProcessGroup {
    child: Option<std::process::Child>,
}

#[cfg(unix)]
impl TestProcessGroup {
    fn new(child: std::process::Child) -> Self {
        Self { child: Some(child) }
    }

    fn kill_group_id(group_id: u32) {
        if let Ok(raw) = i32::try_from(group_id)
            && let Some(pid) = rustix::process::Pid::from_raw(raw)
        {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
    }

    fn kill_group(&mut self) {
        let Some(child) = self.child.as_mut() else {
            return;
        };
        Self::kill_group_id(child.id());
        let _ = child.kill();
    }

    fn wait_without_reaping(child: &mut std::process::Child) -> std::io::Result<()> {
        use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};

        let Ok(raw) = i32::try_from(child.id()) else {
            child.wait()?;
            return Ok(());
        };
        let Some(pid) = Pid::from_raw(raw) else {
            child.wait()?;
            return Ok(());
        };
        let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
        loop {
            if waitid(WaitId::Pid(pid), options)?.is_some() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn wait_and_cleanup(&mut self) -> std::io::Result<std::process::ExitStatus> {
        let child = self
            .child
            .as_mut()
            .expect("test process group was already reaped");
        let group_id = child.id();
        Self::wait_without_reaping(child)?;
        Self::kill_group_id(group_id);
        self.child
            .take()
            .expect("test process group was already reaped")
            .wait()
    }
}

#[cfg(unix)]
impl Drop for TestProcessGroup {
    fn drop(&mut self) {
        self.kill_group();
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
    }
}

fn is_reserved_param_env_key(key: &str) -> bool {
    #[cfg(windows)]
    {
        key.get(..DEFAULT_PARAM_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(DEFAULT_PARAM_PREFIX))
    }
    #[cfg(not(windows))]
    {
        key.starts_with(DEFAULT_PARAM_PREFIX)
    }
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
    let template = CommandTemplate::try_new(child_bin(), ["--lr={lr}"]).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .env("CHILD_RECORD_DIR", as_str(&dir))
        .env("CHILD_STDOUT", "0.5");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX)
        .env("CHILD_RECORD_DIR", as_str(&dir))
        .env("CHILD_STDOUT", "1.0");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let expected_seed =
        atune_core::seed::seed_for(seed, trial.number.get(), Stream::Objective).to_string();
    assert_eq!(record.env.get(ENV_SEED), Some(&expected_seed));
    // The parameter was exported under the default prefix.
    let sampled = render_f64(trial.params.get("lr").unwrap());
    assert_eq!(
        record.env.get(&format!("{DEFAULT_PARAM_PREFIX}lr")),
        Some(&sampled)
    );
}

#[test]
fn a_framework_key_cannot_be_used_for_an_exported_parameter() {
    let dir = fresh_dir("reserved-export");
    let schema = dsl::parse_schema([("TRIAL", "uniform(-2.0, -1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .export_params("ATUNE_")
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("reserved-export")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    let error = exec
        .run(&study)
        .expect_err("reserved export key must be refused");
    assert!(
        matches!(&error, atune_core::Error::InvalidSpace(message) if message.contains(ENV_TRIAL) && message.contains("reserved")),
        "expected a typed reserved-key configuration error, got {error:?}"
    );
    assert_eq!(
        study.trial_count().unwrap(),
        0,
        "preflight creates no trial"
    );
    assert!(
        std::fs::read_dir(&dir).unwrap().next().is_none(),
        "preflight must not launch the child"
    );
}

#[test]
fn a_framework_key_cannot_be_used_for_the_deadline_environment() {
    let dir = fresh_dir("reserved-deadline");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .deadline_env(ENV_TRIAL)
    .timeout(Duration::from_secs(30))
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("reserved-deadline")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    let error = exec
        .run(&study)
        .expect_err("reserved deadline key must be refused");
    assert!(
        matches!(&error, atune_core::Error::InvalidSpace(message) if message.contains(ENV_TRIAL) && message.contains("reserved")),
        "expected a typed reserved-key configuration error, got {error:?}"
    );
    assert_eq!(
        study.trial_count().unwrap(),
        0,
        "preflight creates no trial"
    );
    assert!(
        std::fs::read_dir(&dir).unwrap().next().is_none(),
        "preflight must not launch the child"
    );
}

#[test]
fn malformed_deadline_environment_keys_are_rejected_before_trial_allocation() {
    for (index, key) in ["", "BAD=KEY", "BAD\0KEY"].into_iter().enumerate() {
        let dir = fresh_dir(&format!("malformed-deadline-{index}"));
        let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
        let exec = Subprocess::try_new(
            schema.clone(),
            CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
        )
        .unwrap()
        .deadline_env(key)
        .timeout(Duration::from_secs(30))
        .env("CHILD_RECORD_DIR", as_str(&dir))
        .env("CHILD_STDOUT", "0.5");
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(1))
            .create(
                StudyConfig::new(format!("malformed-deadline-{index}"))
                    .with_seed(1)
                    .with_space(schema),
            )
            .unwrap();

        let error = exec
            .run(&study)
            .expect_err("malformed deadline environment key must be refused");
        assert!(matches!(error, atune_core::Error::InvalidSpace(_)));
        assert_eq!(study.trial_count().unwrap(), 0);
        assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
    }
}

#[test]
fn direct_objective_rejects_malformed_deadline_keys_before_child_launch() {
    let dir = fresh_dir("malformed-deadline-objective");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .deadline_env("BAD=KEY")
    .timeout(Duration::from_secs(30))
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("malformed-deadline-objective")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    study.optimize_with(&exec).unwrap();
    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Failed);
    assert!(trial.error.as_deref().is_some_and(|message| {
        message.contains("BAD=KEY") && message.contains("empty or contains")
    }));
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
}

#[test]
fn deadline_environment_cannot_replace_an_exported_parameter() {
    let dir = fresh_dir("deadline-export-collision");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .export_params("CUSTOM_PARAM_")
    .deadline_env("CUSTOM_PARAM_x")
    .timeout(Duration::from_secs(30))
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("deadline-export-collision")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    let error = exec
        .run(&study)
        .expect_err("deadline environment must not replace an exported parameter");
    assert!(
        matches!(error, atune_core::Error::InvalidSpace(message) if message.contains("CUSTOM_PARAM_x"))
    );
    assert_eq!(study.trial_count().unwrap(), 0);
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
}

#[test]
fn deadline_environment_cannot_replace_a_default_namespace_export() {
    let dir = fresh_dir("deadline-default-export-collision");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .export_params(DEFAULT_PARAM_PREFIX)
    .deadline_env("ATUNE_PARAM_x")
    .timeout(Duration::from_secs(30))
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("deadline-default-export-collision")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    let error = exec
        .run(&study)
        .expect_err("deadline environment must not replace a default export");
    assert!(matches!(error, atune_core::Error::InvalidSpace(_)));
    assert_eq!(study.trial_count().unwrap(), 0);
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
}

#[test]
fn direct_objective_rejects_deadline_export_collisions_before_child_launch() {
    let dir = fresh_dir("deadline-export-objective-collision");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .export_params("CUSTOM_PARAM_")
    .deadline_env("CUSTOM_PARAM_x")
    .timeout(Duration::from_secs(30))
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("deadline-export-objective-collision")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    study.optimize_with(&exec).unwrap();
    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Failed);
    assert!(trial.error.as_deref().is_some_and(|message| {
        message.contains("CUSTOM_PARAM_x") && message.contains("exported parameter")
    }));
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
}

#[test]
fn unused_deadline_environment_is_not_validated_without_a_timeout() {
    let dir = fresh_dir("unused-malformed-deadline");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .deadline_env("BAD=KEY")
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("unused-malformed-deadline")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    exec.run(&study).unwrap();
    assert_eq!(study.trial_count().unwrap(), 1);
}

#[test]
fn direct_objective_rejects_reserved_exports_before_child_launch() {
    let dir = fresh_dir("reserved-export-objective");
    let schema = dsl::parse_schema([("TRIAL", "uniform(-2.0, -1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .export_params("ATUNE_")
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("reserved-export-objective")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    study.optimize_with(&exec).unwrap();
    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Failed);
    assert!(
        trial
            .error
            .as_deref()
            .is_some_and(|message| message.contains(ENV_TRIAL) && message.contains("reserved")),
        "the direct Objective path should retain the typed validation error: {:?}",
        trial.error
    );
    assert!(
        std::fs::read_dir(&dir).unwrap().next().is_none(),
        "direct Objective validation must precede child launch"
    );
}

#[test]
fn direct_objective_rejects_reserved_deadline_keys_before_child_launch() {
    let dir = fresh_dir("reserved-deadline-objective");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .deadline_env(ENV_TRIAL)
    .timeout(Duration::from_secs(30))
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("reserved-deadline-objective")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    study.optimize_with(&exec).unwrap();
    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Failed);
    assert!(
        trial
            .error
            .as_deref()
            .is_some_and(|message| message.contains(ENV_TRIAL) && message.contains("deadline")),
        "the direct Objective path should retain the deadline validation error: {:?}",
        trial.error
    );
    assert!(
        std::fs::read_dir(&dir).unwrap().next().is_none(),
        "direct Objective validation must precede child launch"
    );
}

#[test]
fn valid_custom_export_and_deadline_keys_preserve_the_framework_handshake() {
    let dir = fresh_dir("custom-keys");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .export_params("CUSTOM_PARAM_")
    .deadline_env("CUSTOM_DEADLINE")
    .timeout(Duration::from_secs(30))
    .env("CUSTOM_CONTROL", "preserved")
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("custom-keys")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    exec.run(&study).unwrap();
    let trial = &sorted_trials(&study)[0];
    let record = read_record(&dir, trial.id);
    assert_eq!(record.env.get(ENV_TRIAL), Some(&trial.id.get().to_string()));
    assert_eq!(
        record.env.get("CUSTOM_CONTROL").map(String::as_str),
        Some("preserved")
    );
    assert_eq!(
        record.env.get("CUSTOM_PARAM_x"),
        Some(&render_f64(trial.params.get("x").unwrap()))
    );
    assert!(
        record
            .env
            .get("CUSTOM_DEADLINE")
            .is_some_and(|value| value.parse::<u64>().is_ok_and(|millis| millis > 0))
    );
}

/// A zero timeout is no bound, as it is for the spacedeck executor:
/// the child runs to completion, and no deadline reaches it.
#[test]
fn a_zero_timeout_runs_the_child_unbounded() {
    let dir = fresh_dir("zero-timeout");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .deadline_env("CUSTOM_DEADLINE")
    .timeout(Duration::ZERO)
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_SLEEP_MS", "200")
    .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(
            StudyConfig::new("zero-timeout")
                .with_seed(1)
                .with_space(schema),
        )
        .unwrap();

    exec.run(&study).unwrap();
    let trial = &sorted_trials(&study)[0];
    assert_eq!(trial.state, TrialState::Complete, "{:?}", trial.error);
    assert_eq!(trial.values.as_deref(), Some(&[0.5][..]));
    let record = read_record(&dir, trial.id);
    assert_eq!(record.env.get("CUSTOM_DEADLINE"), None);
}

#[cfg(windows)]
#[test]
fn framework_key_collision_is_case_insensitive_on_windows() {
    let dir = fresh_dir("reserved-export-case");
    let schema = dsl::parse_schema([("trial", "uniform(-2.0, -1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .export_params("atune_")
    .env("CHILD_RECORD_DIR", as_str(&dir));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("reserved-export-case").with_space(schema))
        .unwrap();

    assert!(matches!(
        exec.run(&study),
        Err(atune_core::Error::InvalidSpace(message))
            if message.contains("ATUNE_TRIAL") && message.contains("reserved")
    ));
    assert_eq!(study.trial_count().unwrap(), 0);
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
}

#[cfg(windows)]
#[test]
fn deadline_export_key_collision_is_case_insensitive_on_windows() {
    let dir = fresh_dir("deadline-export-case-collision");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .export_params("CUSTOM_PARAM_")
    .deadline_env("custom_param_X")
    .timeout(Duration::from_secs(30))
    .env("CHILD_RECORD_DIR", as_str(&dir));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("deadline-export-case-collision").with_space(schema))
        .unwrap();

    assert!(matches!(
        exec.run(&study),
        Err(atune_core::Error::InvalidSpace(_))
    ));
    assert_eq!(study.trial_count().unwrap(), 0);
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
}

/// Restarts the first reporting trial once, in a fixed mode.
#[derive(Debug)]
struct RestartFirst {
    fired: std::sync::atomic::AtomicBool,
    mode: atune_core::scheduler::RestartMode,
}

impl atune_core::scheduler::Scheduler for RestartFirst {
    fn on_report(
        &self,
        _study: &atune_core::study::StudyView,
        trial: &atune_core::trial::TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> atune_core::error::Result<atune_core::scheduler::Decision> {
        if self.fired.swap(true, Ordering::SeqCst) {
            return Ok(atune_core::scheduler::Decision::Continue);
        }
        Ok(atune_core::scheduler::Decision::Restart {
            parent: trial.id,
            mutation: atune_core::space::Assignment::new(),
            mode: self.mode,
        })
    }
}

/// A restart child's subprocess learns its mode, seed and, for
/// shrink-and-perturb, its parameters; a fresh one gets no checkpoint, and an
/// ordinary trial sees no restart variable at all.
#[test]
fn a_restart_child_receives_the_restart_environment() {
    use atune_core::objective::{Objective, Outcome, TrialCtx};
    use atune_core::scheduler::RestartMode;

    let seed = 31;
    let shrink = RestartMode::try_new_with_shrink_perturb(0.5, 0.25).unwrap();
    for (tag, mode) in [("fresh", RestartMode::Fresh), ("shrink", shrink)] {
        let dir = fresh_dir(&format!("restart-{tag}"));
        let schema = dsl::parse_schema([("lr", "uniform(0.0, 1.0)")]).unwrap();
        let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
        let exec = Subprocess::try_new(schema.clone(), template)
            .unwrap()
            .env("CHILD_RECORD_DIR", as_str(&dir))
            .env("CHILD_STDOUT", "1.0");
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(Arc::new(RestartFirst {
                fired: std::sync::atomic::AtomicBool::new(false),
                mode,
            }))
            .budget(Budget::new_with_trials(3))
            .create(StudyConfig::new(tag).with_seed(seed).with_space(schema))
            .unwrap();
        // Trial 0 trains in process, checkpoints, and is restarted; trial 1 (the
        // restart child) and trial 2 (an ordinary trial) run the child program.
        study
            .optimize(
                |ctx: &mut TrialCtx<'_>| -> atune_core::error::Result<Outcome> {
                    if ctx.meta().number.get() == 0 {
                        let _ =
                            ctx.suggest_f64("lr", 0.0..=1.0, atune_core::space::Scale::Linear)?;
                        ctx.record_checkpoint(4, "ckpt/0")?;
                        ctx.report(4, &[1.0])?;
                        return Ok(1.0.into());
                    }
                    exec.evaluate(ctx)
                },
            )
            .unwrap();

        let trials = sorted_trials(&study);
        let child = read_record(&dir, trials[1].id);
        assert_eq!(
            child.env.get(ENV_RESTART_MODE).map(String::as_str),
            Some(mode.name())
        );
        let expected_seed = atune_core::seed::seed_for(seed, 1, Stream::Restart).to_string();
        assert_eq!(child.env.get(ENV_RESTART_SEED), Some(&expected_seed));
        if matches!(mode, RestartMode::ShrinkPerturb { .. }) {
            assert_eq!(
                child.env.get(ENV_CHECKPOINT).map(String::as_str),
                Some("ckpt/0")
            );
            assert_eq!(
                child.env.get(ENV_RESTART_SHRINK).map(String::as_str),
                Some("0.5")
            );
            assert_eq!(
                child.env.get(ENV_RESTART_NOISE).map(String::as_str),
                Some("0.25")
            );
        } else {
            assert_eq!(
                child.env.get(ENV_CHECKPOINT),
                None,
                "a fresh restart starts cold"
            );
            assert_eq!(child.env.get(ENV_RESTART_SHRINK), None);
            assert_eq!(child.env.get(ENV_RESTART_NOISE), None);
        }
        let ordinary = read_record(&dir, trials[2].id);
        assert!(
            ordinary
                .env
                .keys()
                .all(|key| !key.starts_with("ATUNE_RESTART_")),
            "an ordinary trial sees no restart variable: {:?}",
            ordinary.env
        );
    }
}

/// A held-out estimand child learns which estimand it computes: the
/// checkpoint estimand hands it the trial's latest checkpoint, the recipe
/// estimand the recipe as single-line JSON and no checkpoint, and a stale
/// estimand variable never reaches a live trial or the wrong estimand.
#[test]
fn an_estimand_child_receives_the_estimand_environment() {
    use atune_core::objective::{Objective, Outcome, TrialCtx};
    use atune_core::scheduler::RestartMode;

    let dir = fresh_dir("estimand");
    let schema = dsl::parse_schema([("lr", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .env("CHILD_RECORD_DIR", as_str(&dir))
        .env("CHILD_STDOUT", "1.0")
        .env(ENV_EVALUATE, "stale")
        .env(ENV_RECIPE, "stale");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(RestartFirst {
            fired: std::sync::atomic::AtomicBool::new(false),
            mode: RestartMode::try_new_with_shrink_perturb(0.5, 0.25).unwrap(),
        }))
        .budget(Budget::new_with_trials(2))
        .seed_protocol(SeedProtocol::new().with_test_seeds(1))
        .create(StudyConfig::new("estimand").with_seed(3).with_space(schema))
        .unwrap();
    // Trial 0 trains in process, checkpoints, scores 2.0 and is restarted;
    // trial 1 (the restart child, scoring 1.0) runs the child program and
    // records no checkpoint of its own.
    study
        .optimize(
            |ctx: &mut TrialCtx<'_>| -> atune_core::error::Result<Outcome> {
                if ctx.meta().number.get() == 0 {
                    let _ = ctx.suggest_f64("lr", 0.0..=1.0, atune_core::space::Scale::Linear)?;
                    ctx.record_checkpoint(4, "ckpt/0")?;
                    ctx.report(4, &[2.0])?;
                    return Ok(2.0.into());
                }
                exec.evaluate(ctx)
            },
        )
        .unwrap();
    let trials = sorted_trials(&study);
    let live = read_record(&dir, trials[1].id);
    assert!(
        live.env
            .keys()
            .all(|key| key != ENV_EVALUATE && key != ENV_RECIPE),
        "a live trial sees no estimand variable: {:?}",
        live.env
    );

    // A replay has no owner token, so the child records it under `none`.
    let replay = || -> BTreeMap<String, String> {
        std::fs::read_to_string(dir.join("rec-none.txt"))
            .unwrap()
            .lines()
            .filter_map(
                |line| match line.split('\t').collect::<Vec<_>>().as_slice() {
                    ["env", key, value] => Some(((*key).to_owned(), (*value).to_owned())),
                    _ => None,
                },
            )
            .collect()
    };
    // The checkpoint estimand runs only trial 0: the child has no checkpoint.
    let report = study.evaluate_checkpoints_with(&exec, 2).unwrap();
    assert_eq!(report.entries.len(), 2);
    let env = replay();
    assert_eq!(
        env.get(ENV_EVALUATE).map(String::as_str),
        Some("checkpoint")
    );
    assert_eq!(env.get(ENV_CHECKPOINT).map(String::as_str), Some("ckpt/0"));
    assert_eq!(env.get(ENV_RECIPE), None);
    assert!(
        env.keys().all(|key| !key.starts_with("ATUNE_RESTART_")),
        "a replay is not a restart: {env:?}"
    );

    // The recipe estimand's top candidate is the restart child.
    study.replay_recipes_with(&exec, 1).unwrap();
    let env = replay();
    assert_eq!(env.get(ENV_EVALUATE).map(String::as_str), Some("recipe"));
    assert_eq!(
        env.get(ENV_CHECKPOINT),
        None,
        "a recipe replay trains afresh"
    );
    let recipe = study.recipe(trials[1].id).unwrap();
    let sent: serde_json::Value =
        serde_json::from_str(env.get(ENV_RECIPE).expect("the recipe is set")).unwrap();
    let exported: serde_json::Value = serde_json::from_str(&recipe.to_json().unwrap()).unwrap();
    assert_eq!(sent, exported);
    assert_eq!(recipe.segments.len(), 2);
}

/// The environment probe runs in a fresh process so it can supply inherited
/// reserved names without mutating this test process's global environment.
/// That matters because integration tests run in parallel.
#[test]
fn parameter_environment_is_rebuilt_and_process_marker_is_not_injected() {
    const TEST_NAME: &str = "parameter_environment_is_rebuilt_and_process_marker_is_not_injected";
    const PROCESS_GROUP_MARKER: &str = "ATUNE_EXEC_PARENT_GROUP";
    if std::env::var_os("ATUNE_EXEC_ENV_PROBE").is_none() {
        let mut probe = Command::new(std::env::current_exe().unwrap());
        probe.args(["--exact", TEST_NAME, "--nocapture"]);
        probe
            .env("ATUNE_EXEC_ENV_PROBE", "1")
            .env("ATUNE_PARAM_inherited", "stale")
            .env("ATUNE_PARAM_", "empty-name")
            .env("ATUNE_PARAM_unplanned", "777")
            .env("ATUNE_PARAM_empty", "");
        #[cfg(windows)]
        probe.env("atune_param_case", "stale-case");
        let status = probe.status().unwrap();
        assert!(
            status.success(),
            "isolated environment probe failed: {status}"
        );
        return;
    }

    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let run = |tag: &str, export: bool| {
        let dir = fresh_dir(tag);
        let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
        let mut exec = Subprocess::try_new(schema.clone(), template)
            .unwrap()
            .env("ATUNE_PARAM_extra", "extra-from-executor")
            .env("ATUNE_PARAM_unplanned", "executor-stale")
            .env("ATUNE_PARAM_x", "executor-stale-declared")
            .env("KEEP_ME", "0.75")
            .env("CHILD_ECHO_ENV", "KEEP_ME")
            .env("CHILD_RECORD_DIR", as_str(&dir));
        #[cfg(windows)]
        {
            exec = exec.env("AtUnE_pArAm_x", "executor-stale-case");
        }
        if export {
            exec = exec.export_params(DEFAULT_PARAM_PREFIX);
        }

        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(1))
            .create(
                StudyConfig::new(format!("env-rebuild-{tag}"))
                    .with_seed(7)
                    .with_space(schema.clone()),
            )
            .unwrap();
        exec.run(&study).unwrap();
        let trial = &sorted_trials(&study)[0];
        assert_eq!(trial.state, TrialState::Complete);
        let record = read_record(&dir, trial.id);
        assert_eq!(trial.single_objective_value(), Some(0.75));
        record
    };

    let exported = run("env-rebuild-on", true);
    let exported_param_keys: BTreeSet<_> = exported
        .env
        .keys()
        .filter(|key| is_reserved_param_env_key(key))
        .cloned()
        .collect();
    assert_eq!(
        exported_param_keys,
        BTreeSet::from(["ATUNE_PARAM_x".to_owned()]),
        "only the declared parameter export may remain: {:?}",
        exported.env
    );
    assert_eq!(exported.env.get("ATUNE_PARAM_inherited"), None);
    assert_eq!(exported.env.get("ATUNE_PARAM_"), None);
    assert_eq!(exported.env.get("ATUNE_PARAM_unplanned"), None);
    assert_eq!(exported.env.get("ATUNE_PARAM_empty"), None);
    assert_eq!(exported.env.get(PROCESS_GROUP_MARKER), None);
    assert_ne!(
        exported.env.get("ATUNE_PARAM_x").map(String::as_str),
        Some("executor-stale-declared")
    );

    let disabled = run("env-rebuild-off", false);
    assert!(
        disabled
            .env
            .keys()
            .all(|key| !is_reserved_param_env_key(key)),
        "reserved parameter names leaked with export disabled: {:?}",
        disabled.env
    );
    assert_eq!(disabled.env.get(PROCESS_GROUP_MARKER), None);
}

#[test]
fn invalid_export_key_is_rejected_before_the_study_claims_a_trial() {
    for name in ["bad=key", "bad\0key"] {
        let schema = SpaceSchema::try_new([ParamSpec::try_new(
            name,
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let exec = Subprocess::try_new(
            schema.clone(),
            CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
        )
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX);
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new(format!("invalid-export-{name:?}")).with_space(schema))
            .unwrap();

        assert!(
            matches!(exec.run(&study), Err(atune_core::Error::InvalidSpace(message)) if message.contains("exported parameter")),
            "invalid key {name:?} was admitted"
        );
        assert_eq!(study.trial_count().unwrap(), 0, "nothing was claimed");
    }
}

#[cfg(unix)]
#[test]
fn explicit_parent_group_timeout_leaves_descendants_to_the_trusted_owner() {
    use std::os::unix::process::CommandExt as _;

    let mut args = std::env::args();
    while let Some(arg) = args.next() {
        if arg == "atune-parent-group-owner" {
            let dir = PathBuf::from(args.next().unwrap());
            parent_group_owner_child(&dir);
            return;
        }
    }

    let dir = fresh_dir("parent-group-mode");
    let marker = dir.join("descendant-finished");
    let late_marker = dir.join("descendant-survived-owner-cleanup");
    let ready = dir.join("owner-ready");
    let release = dir.join("owner-release");

    let mut owner = Command::new(std::env::current_exe().unwrap());
    owner
        .args([
            "explicit_parent_group_timeout_leaves_descendants_to_the_trusted_owner",
            "--nocapture",
            "--",
            "atune-parent-group-owner",
        ])
        .arg(&dir);
    owner.process_group(0);
    let mut owner = TestProcessGroup::new(owner.spawn().unwrap());

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !ready.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    let owner_observed_descendant = marker.exists();

    owner.kill_group();
    let _ = std::fs::write(&release, b"");
    let _ = owner.wait_and_cleanup();
    std::thread::sleep(Duration::from_secs(5));
    let descendant_was_cleaned = !late_marker.exists();
    let owner_ready = ready.exists();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(owner_ready, "the nested timeout owner never became ready");
    assert!(
        owner_observed_descendant,
        "the parent-group path must retain its descendant until the owner cleans up"
    );
    assert!(
        descendant_was_cleaned,
        "the trusted owner must clean up the surviving descendant group"
    );
}

#[cfg(unix)]
fn parent_group_owner_child(dir: &Path) {
    let marker = dir.join("descendant-finished");
    let late_marker = dir.join("descendant-survived-owner-cleanup");
    let mut command = Command::new("/bin/sh");
    command
        .args([
            "-c",
            r#"(sleep 1; : > "$1") & (sleep 5; : > "$2") & sleep 30"#,
            "atune-parent-group-descendants",
        ])
        .arg(&marker)
        .arg(&late_marker);

    let result =
        atune_core::exec::run_capped_in_parent_group(command, Some(Duration::from_millis(100)), 16)
            .unwrap();
    assert!(matches!(
        result,
        atune_core::exec::CappedRun::TimedOut { .. }
    ));

    let deadline = std::time::Instant::now() + Duration::from_secs(4);
    while !marker.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        marker.exists(),
        "the nested descendant did not outlive its shell"
    );
    std::fs::write(dir.join("owner-ready"), b"").unwrap();
    while !dir.join("owner-release").exists() {
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Held-out reevaluation is a read-only objective replay, not a live owner
/// handoff. A subprocess must still run while omitting mutation authority.
#[test]
fn held_out_subprocess_replay_does_not_require_a_live_owner_token() {
    let dir = fresh_dir("held-out-no-owner");
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let exec = Subprocess::try_new(
        schema.clone(),
        CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap(),
    )
    .unwrap()
    .env("CHILD_RECORD_DIR", as_str(&dir))
    .env("CHILD_STDOUT", "1.0");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX)
        .env("CHILD_ECHO_ENV", format!("{DEFAULT_PARAM_PREFIX}x"));

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    // Exit with the default prune sentinel (42).
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .env("CHILD_EXIT", "42");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .env("CHILD_EXIT", "3")
        .env("CHILD_STDERR", "cuda-out-of-memory");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    // Exit 0 but print something that is not a number — a bug in the program.
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .env("CHILD_STDOUT", "training complete!");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .capture_limit(32)
        .env(
            "CHILD_STDOUT",
            format!("{}\n0.5", "discarded-output".repeat(32)),
        );
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    // The child would sleep thirty seconds; the timeout is 200 ms.
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .timeout(Duration::from_millis(200))
        .env("CHILD_SLEEP_MS", "30000")
        .env("CHILD_STDOUT", "0.0");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("timeout").with_seed(1).with_space(schema))
        .unwrap();
    let started = std::time::Instant::now();
    exec.run(&study).unwrap();
    // Half the child's own 30 s: a missed kill cannot pass, and a loaded
    // runner has seconds of headroom over the 200 ms timeout.
    assert!(
        started.elapsed() < Duration::from_secs(15),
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
    let template =
        CommandTemplate::try_new("/bin/sh", ["-c", "sleep 30 & echo 0.5; exit 0"]).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template).unwrap();

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new("/bin/sh", ["-c", script.as_str()]).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .timeout(Duration::from_secs(1));

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new("/bin/sh", ["-c", script.as_str()]).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template).unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .parallelism(1)
        .budget(Budget::new_with_trials(24))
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
    let template = CommandTemplate::try_new("/bin/sh", ["-c", "sleep 60 & sleep 60"]).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .timeout(Duration::from_millis(20));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .parallelism(1)
        .budget(Budget::new_with_trials(24))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .env("CHILD_RECORD_DIR", as_str(&record_dir))
        .env("CHILD_CONC_DIR", as_str(&conc_dir))
        .env("CHILD_STDOUT", "1.0");

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .parallelism(4)
        .budget(Budget::new_with_trials(8))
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

    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema, template)
        .unwrap()
        .export_params(DEFAULT_PARAM_PREFIX)
        .env("CHILD_ECHO_ENV", format!("{DEFAULT_PARAM_PREFIX}x"));

    // First worker: two trials, then the process "ends".
    let study_id;
    let before;
    {
        let journal = JournalStorage::try_new(&path).unwrap();
        let study = Study::builder()
            .storage(Arc::new(journal))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(2))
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
        let journal = JournalStorage::try_new(&path).unwrap();
        let study = Study::builder()
            .storage(Arc::new(journal))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(4))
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

/// One captured event: a metric's two label dimensions and measured value,
/// plus every field by name (for the executor's own `atune_core::exec` events).
#[derive(Debug, Clone)]
struct MetricEvent {
    metric: String,
    outcome: String,
    value: String,
    fields: BTreeMap<String, String>,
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
            || metadata.target() == "atune_core::exec"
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
            fields: visitor.fields,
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
    events_of(name, exec)
        .into_iter()
        .filter(|event| event.metric == "subprocess_outcome")
        .collect()
}

/// Runs a one-trial study over `exec` and returns every event this thread
/// captured, metrics and executor events alike.
fn events_of(name: &str, exec: &Subprocess) -> Vec<MetricEvent> {
    install_metric_capture();
    THREAD_METRICS.with(|events| events.borrow_mut().clear());

    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        // Sequential: the objective then runs on this thread, which is the one
        // whose buffer is read back.
        .parallelism(1)
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new(name).with_seed(1).with_space(schema))
        .unwrap();
    exec.run(&study).unwrap();

    THREAD_METRICS.with(|events| events.borrow().clone())
}

/// The retained stdout and stderr byte counts of the one child `exec` runs,
/// read from the executor's `child_exited` event, with its result category.
fn retained_bytes(name: &str, exec: &Subprocess) -> (usize, usize, String) {
    let exited: Vec<_> = events_of(name, exec)
        .into_iter()
        .filter(|event| event.fields.get("event").map(String::as_str) == Some("child_exited"))
        .collect();
    assert_eq!(exited.len(), 1, "one child, one exit event: {exited:?}");
    let count = |key: &str| -> usize {
        exited[0].fields[key]
            .parse()
            .unwrap_or_else(|err| panic!("{key} is not a count: {err}"))
    };
    (
        count("stdout_bytes"),
        count("stderr_bytes"),
        exited[0].fields["result_category"].clone(),
    )
}

const KIB: usize = 1024;

/// A child writing `stdout` filler bytes, a newline and the objective `0.5`
/// to stdout, and `stderr` filler bytes to stderr.
fn chatty_exec(stdout: usize, stderr: usize) -> Subprocess {
    probe_exec()
        .env("CHILD_STDOUT_BYTES", stdout.to_string())
        .env("CHILD_STDERR_BYTES", stderr.to_string())
        .env("CHILD_STDOUT", "0.5")
}

#[test]
fn the_default_limits_retain_64_kib_of_each_stream() {
    let (stdout, stderr, result) =
        retained_bytes("default-limits", &chatty_exec(200 * KIB, 200 * KIB));
    assert_eq!(result, "complete", "the objective line survives the cap");
    assert_eq!(stdout, 64 * KIB);
    assert_eq!(stderr, 64 * KIB);
}

#[test]
fn a_raised_capture_limit_bounds_stdout_only() {
    // 200 KiB of filler, its newline, and "0.5\n": all under the 1 MiB stdout
    // bound, while stderr keeps its own 64 KiB default.
    let exec = chatty_exec(200 * KIB, 200 * KIB).capture_limit(1024 * KIB);
    let (stdout, stderr, result) = retained_bytes("raised-capture-limit", &exec);
    assert_eq!(result, "complete");
    assert_eq!(stdout, 200 * KIB + 1 + 4);
    assert_eq!(
        stderr,
        64 * KIB,
        "capture_limit must not raise the stderr retention"
    );
}

#[test]
fn stderr_limit_bounds_stderr_and_leaves_stdout_to_capture_limit() {
    let exec = chatty_exec(200 * KIB, 200 * KIB).stderr_limit(128 * KIB);
    let (stdout, stderr, result) = retained_bytes("stderr-limit", &exec);
    assert_eq!(result, "complete");
    assert_eq!(stdout, 64 * KIB, "stdout keeps the default capture limit");
    assert_eq!(stderr, 128 * KIB);

    let exec = chatty_exec(200 * KIB, 200 * KIB)
        .capture_limit(16 * KIB)
        .stderr_limit(8 * KIB);
    let (stdout, stderr, result) = retained_bytes("both-limits", &exec);
    assert_eq!(result, "complete");
    assert_eq!(stdout, 16 * KIB);
    assert_eq!(stderr, 8 * KIB);
}

#[test]
fn an_out_of_range_stderr_limit_is_refused_by_run_and_by_evaluate() {
    for bytes in [0, atune_core::exec::MAX_OUTPUT_CAPTURE_LIMIT + 1] {
        let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
        let exec = probe_exec().stderr_limit(bytes).env("CHILD_STDOUT", "0.5");
        let study = || {
            Study::builder()
                .clock(Arc::new(ManualClock::new(0)))
                .budget(Budget::new_with_trials(1))
                .create(
                    StudyConfig::new("bad-stderr-limit")
                        .with_seed(1)
                        .with_space(schema.clone()),
                )
                .unwrap()
        };

        let run = study();
        let error = exec.run(&run).unwrap_err();
        assert!(
            matches!(error, atune_core::Error::InvalidSpace(_)),
            "{bytes}: {error:?}"
        );
        assert!(error.to_string().contains("stderr limit"), "{error}");
        assert_eq!(run.trial_count().unwrap(), 0, "nothing was spawned");

        // Through the `Objective` impl the refusal fails the trial before any
        // child is spawned, naming the bound.
        let evaluated = study();
        evaluated.optimize_with(&exec).unwrap();
        let trials = sorted_trials(&evaluated);
        assert_eq!(trials.len(), 1);
        assert_eq!(trials[0].state, TrialState::Failed);
        let refused = trials[0].error.as_deref().unwrap_or_default();
        assert!(
            refused.contains("invalid search space: the stderr limit must be in"),
            "{bytes}: {refused}"
        );
    }
}

/// An executor over the helper child, with `x` declared so `run` can sample it.
fn probe_exec() -> Subprocess {
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    Subprocess::try_new(schema, template).unwrap()
}

#[test]
fn a_capture_limit_of_zero_is_refused_rather_than_capturing_without_a_limit() {
    // `0` is the reader's "retain everything" sentinel, so accepting it would
    // silently remove the one memory bound a runaway child faces while
    // `capture_limit` still claimed to impose one.
    let schema = dsl::parse_schema([("x", "uniform(0.0, 1.0)")]).unwrap();
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .capture_limit(0)
        .env("CHILD_STDOUT", "0.5");
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
    let template = CommandTemplate::try_new(child_bin(), NO_ARGS).unwrap();
    let exec = Subprocess::try_new(schema.clone(), template)
        .unwrap()
        .capture_limit(atune_core::exec::MAX_OUTPUT_CAPTURE_LIMIT + 1);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(1))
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
        events[0].value.parse::<u64>().unwrap_or_else(|err| {
            panic!(
                "{label}: the value is a millisecond count, got {:?}: {err}",
                events[0].value
            )
        });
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
    let template = CommandTemplate::try_new(missing, NO_ARGS).unwrap();
    let events = metrics_of(
        "metric-spawn-failure",
        &Subprocess::try_new(schema, template).unwrap(),
    );
    assert_eq!(events.len(), 1, "a failed attempt is still measured once");
    assert_eq!(events[0].outcome, "failed");
}
