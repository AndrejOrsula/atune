#![allow(
    missing_docs,
    reason = "without the `system` feature this whole file compiles away, and the empty crate has \
              nothing to document"
)]
#![cfg(feature = "system")]
//! Concurrency and locking, across **real processes**.
//!
//! The journal's headline use is a SLURM array of workers against one file on a
//! shared filesystem, with no coordinator (`docs/concepts/storage.md`).
//! Separate processes coordinate through nothing but the file and its advisory
//! lock, so the honest test is separate processes — not threads, which also
//! share the in-process mutex (`JournalStorage::inner`) and therefore never
//! exercise the cross-process lock at all. Each test here re-executes this test
//! binary as a set of child worker processes (see [`concurrency_worker_child`])
//! and checks the invariants the trait promises:
//!
//! - **contiguous, non-duplicated trial numbers** under concurrent
//!   `create_trial` from many processes ([`processes_never_gap_or_repeat_a_number`]);
//! - **exactly one winner** for a contended state transition
//!   ([`exactly_one_process_wins_a_transition`]);
//! - **no lost writes, no torn records**, and every worker eventually observing
//!   every other worker's writes through `sync`
//!   ([`interleaved_process_writers_lose_nothing_and_become_visible`]);
//! - exactly one process creates a study through the atomic optional catalog
//!   ([`processes_race_to_create_the_catalog`]);
//! - a **legacy lock** is never auto-broken by a skewed wall clock and remains
//!   an explicit/manual-cleanup condition
//!   ([`a_legacy_lock_times_out_until_manually_removed`]).
//!
//! Threads are not used for the contention here on purpose; the in-tree unit
//! tests (`storage::journal::tests`) already cover the thread-sharing-one-handle
//! path, and the storage conformance suite covers the trait-level race
//! invariants against every backend. What only processes can prove — that the
//! exclusive-create/atomic-rename lease serialises genuinely separate address
//! spaces — is what this file adds.

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a failing assertion is the point of a test"
)]

mod support;

use atune_core::clock::{Clock, ManualClock};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    Cursor, Durability, JournalOptions, JournalStorage, ParamWrite, ReservationOutcome,
    ReserveAndCreateRequest, Storage, StudyCreateOutcome, StudySummary, SyncPage,
};
use atune_core::study::{StudyConfig, StudyLocator};
use atune_core::trial::TrialState;
#[cfg(unix)]
use std::os::unix;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::{env, fs, process, thread};
use support::TempDir;

/// How many worker processes each contention test spawns.
const WORKERS: usize = 4;
/// How many trials each worker creates in the numbering/lifecycle tests.
const PER_WORKER: usize = 12;
/// Deliberately not divisible by [`WORKERS`], so every process crosses the edge.
const GLOBAL_BUDGET: u64 = 17;

/// A worker that opens the shared journal for a long-running contention test.
fn worker_options(worker: u64) -> JournalOptions {
    JournalOptions::new()
        .worker(WorkerId::new(worker))
        .durability(Durability::Record)
        // A generous lock wait so a slow CI host under heavy fsync contention
        // does not spuriously time out; correctness does not depend on it.
        .lock_timeout_millis(30_000)
        .snapshot_every(None)
}

/// Re-executes this binary as one worker child in the given `role`.
fn spawn_worker(role: &str, path: &Path, worker: usize) -> Child {
    let exe = env::current_exe().expect("current exe");
    Command::new(&exe)
        .args(["--exact", "concurrency_worker_child", "--quiet"])
        .env("ATUNE_CONC_ROLE", role)
        .env("ATUNE_CONC_PATH", path)
        .env("ATUNE_CONC_WORKER", worker.to_string())
        // Silence the child's libtest chatter; it speaks through exit codes and
        // the journal file, and keeps stderr for diagnostics.
        .stdout(Stdio::null())
        .spawn()
        .expect("spawn a worker child")
}

fn catalog_ready_path(path: &Path, worker: usize) -> PathBuf {
    let mut marker = path.as_os_str().to_os_string();
    marker.push(format!(".catalog-ready-{worker}"));
    PathBuf::from(marker)
}

fn catalog_go_path(path: &Path) -> PathBuf {
    let mut marker = path.as_os_str().to_os_string();
    marker.push(".catalog-go");
    PathBuf::from(marker)
}

fn wait_for_catalog_ready(path: &Path) {
    // Bounded from the latest worker to become ready, not from spawn.
    let mut progressed_at = Instant::now();
    let mut ready = 0;
    loop {
        let now_ready = (1..=WORKERS)
            .filter(|&worker| catalog_ready_path(path, worker).exists())
            .count();
        if now_ready == WORKERS {
            return;
        }
        if now_ready > ready {
            ready = now_ready;
            progressed_at = Instant::now();
        }
        assert!(
            progressed_at.elapsed() < STALL,
            "catalog workers did not all become ready: {ready} of {WORKERS}"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

// =========================================================================
// the worker child
// =========================================================================

fn run_budget_worker(storage: &JournalStorage, study: StudyId, worker: u64) -> ! {
    let lifecycle = storage.trial_lifecycle().expect("journal lifecycle");
    for _ in 0..PER_WORKER {
        match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(GLOBAL_BUDGET)))
        {
            Ok(ReservationOutcome::Created(_) | ReservationOutcome::Exhausted) => {}
            Err(err) => {
                eprintln!("worker {worker} budget reservation failed: {err}");
                process::exit(2);
            }
        }
    }
    process::exit(0);
}

fn run_catalog_worker(storage: &JournalStorage, path: &Path, worker: u64) -> ! {
    let worker_index = usize::try_from(worker).expect("test worker index fits usize");
    fs::write(catalog_ready_path(path, worker_index), b"ready").expect("publish catalog readiness");
    let started = Instant::now();
    while !catalog_go_path(path).exists() {
        if started.elapsed() >= Duration::from_secs(30) {
            eprintln!("worker {worker} timed out waiting for catalog start");
            process::exit(2);
        }
        thread::sleep(Duration::from_millis(5));
    }
    match StudyLocator::new(storage).create_if_empty(StudyConfig::new("catalog-race").with_seed(7))
    {
        Ok(StudyCreateOutcome::Created(_)) => process::exit(0),
        Ok(StudyCreateOutcome::Occupied) => process::exit(1),
        Err(err) => {
            eprintln!("worker {worker} catalog create failed: {err}");
            process::exit(2);
        }
    }
}

/// Child entrypoint for the multi-process tests, dispatched on `ATUNE_CONC_ROLE`.
///
/// Run as an ordinary test in the suite (no environment set) it returns at
/// once. Run as a child by one of the tests below it does that role's work and
/// exits with a role-specific status code, bypassing the libtest reporter so
/// the parent reads a clean exit code.
#[test]
fn concurrency_worker_child() {
    let Ok(role) = env::var("ATUNE_CONC_ROLE") else {
        return;
    };
    let path = PathBuf::from(env::var("ATUNE_CONC_PATH").unwrap());
    let worker: u64 = env::var("ATUNE_CONC_WORKER").unwrap().parse().unwrap();
    let study = StudyId::new(0); // every test's parent creates this first.

    let storage = match JournalStorage::try_new_with_options(&path, worker_options(worker)) {
        Ok(storage) => storage,
        Err(err) => {
            eprintln!("worker {worker} could not open the journal: {err}");
            process::exit(3);
        }
    };

    match role.as_str() {
        "number" => run_number_worker(&storage, study),
        "transition" => run_transition_worker(&storage),
        "lifecycle" => run_lifecycle_workers(&storage, study),
        "budget" => run_budget_worker(&storage, study, worker),
        "catalog" => run_catalog_worker(&storage, &path, worker),
        other => {
            eprintln!("unknown role {other}");
            process::exit(4);
        }
    }
}

fn run_number_worker(storage: &JournalStorage, study: StudyId) -> ! {
    for _ in 0..PER_WORKER {
        if storage.create_trial(study, None).is_err() {
            process::exit(2);
        }
    }
    process::exit(0);
}

fn run_transition_worker(storage: &JournalStorage) -> ! {
    let trial = TrialId::new(0); // the single contended trial.
    match storage.try_transition(trial, TrialState::Waiting, TrialState::Running) {
        Ok(true) => process::exit(0),  // won
        Ok(false) => process::exit(1), // lost — normal
        Err(_) => process::exit(2),    // a lost race must never error
    }
}

fn run_lifecycle_workers(storage: &JournalStorage, study: StudyId) -> ! {
    for _ in 0..PER_WORKER {
        if !run_lifecycle_worker(storage, study) {
            process::exit(2);
        }
    }
    process::exit(0);
}

fn run_lifecycle_worker(storage: &JournalStorage, study: StudyId) -> bool {
    storage
        .create_trial(study, None)
        .ok()
        .and_then(|record| complete_lifecycle_trial(storage, record.id))
        .is_some()
}

fn complete_lifecycle_trial(storage: &JournalStorage, trial: TrialId) -> Option<()> {
    (|| -> Option<()> {
        storage
            .try_transition(trial, TrialState::Waiting, TrialState::Running)
            .ok()?
            .then_some(())?;
        storage
            .write_params(
                trial,
                &[ParamWrite {
                    name: "lr".to_owned(),
                    distribution: Distribution::try_new_with_float(0.0, 1.0).ok()?,
                    value: ParamValue::F64(0.5),
                }],
            )
            .ok()?;
        storage.report(trial, 1, &[0.5]).ok()?;
        storage.set_values(trial, &[0.5]).ok()?;
        storage
            .try_transition(trial, TrialState::Running, TrialState::Complete)
            .ok()?
            .then_some(())?;
        Some(())
    })()
}

/// Creates study 0 in a fresh journal and drops the handle, leaving the file
/// durable for the worker children to share.
fn seed_study(path: &Path, name: &str) {
    let storage = JournalStorage::try_new_with_options(path, worker_options(0)).unwrap();
    let study = storage
        .create_study(StudyConfig::new(name).with_seed(1))
        .unwrap();
    assert_eq!(study, StudyId::new(0));
    drop(storage);
}

/// How long the parent tolerates no observable progress before it declares a
/// hang. Every bound below runs from the latest progress, never from
/// spawn, so a loaded host that merely slows the workers cannot trip it, while
/// a deadlocked worker or a reader that never converges still fails in bounded
/// time.
const STALL: Duration = Duration::from_secs(30);

/// Worker children sharing one journal, watched for progress: a child exiting
/// or the journal changing length restarts the [`STALL`] clock.
struct Workers {
    children: Vec<Child>,
    codes: Vec<Option<i32>>,
    journal: PathBuf,
    journal_len: Option<u64>,
    progressed_at: Instant,
}

impl Workers {
    fn new(children: Vec<Child>, journal: &Path) -> Self {
        let codes = vec![None; children.len()];
        Self {
            children,
            codes,
            journal: journal.to_path_buf(),
            journal_len: None,
            progressed_at: Instant::now(),
        }
    }

    /// Reaps exited children and returns `true` once all have exited; kills the
    /// rest and panics after [`STALL`] without progress.
    fn poll(&mut self) -> bool {
        let now = Instant::now();
        for (child, code) in self.children.iter_mut().zip(&mut self.codes) {
            if code.is_none()
                && let Some(status) = child.try_wait().expect("poll child")
            {
                *code = Some(status.code().expect("child exited via a code"));
                self.progressed_at = now;
            }
        }
        let len = fs::metadata(&self.journal).ok().map(|m| m.len());
        if len != self.journal_len {
            self.journal_len = len;
            self.progressed_at = now;
        }
        if self.codes.iter().all(Option::is_some) {
            return true;
        }
        if now.duration_since(self.progressed_at) >= STALL {
            for (child, code) in self.children.iter_mut().zip(&self.codes) {
                if code.is_none() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
            panic!(
                "diagnostic timeout: no worker exited and the journal did not grow for {STALL:?}; \
                 codes {:?}",
                self.codes
            );
        }
        false
    }

    fn wait(mut self) -> Vec<i32> {
        while !self.poll() {
            thread::sleep(Duration::from_millis(5));
        }
        self.codes.into_iter().flatten().collect()
    }
}

fn wait_all(children: Vec<Child>, journal: &Path) -> Vec<i32> {
    Workers::new(children, journal).wait()
}

#[test]
fn processes_race_to_create_the_catalog() {
    let dir = TempDir::new("catalog");
    let path = dir.join("study.jsonl");

    let children: Vec<Child> = (1..=WORKERS)
        .map(|worker| spawn_worker("catalog", &path, worker))
        .collect();
    wait_for_catalog_ready(&path);
    fs::write(catalog_go_path(&path), b"go").unwrap();

    let codes = wait_all(children, &path);
    assert_eq!(
        codes.iter().filter(|&&code| code == 0).count(),
        1,
        "exactly one process must report Created; codes {codes:?}"
    );
    assert_eq!(
        codes.iter().filter(|&&code| code == 1).count(),
        WORKERS - 1,
        "all other processes must report Occupied; codes {codes:?}"
    );
    assert!(
        codes.iter().all(|&code| code == 0 || code == 1),
        "catalog contenders must not fail; codes {codes:?}"
    );

    let storage = JournalStorage::try_new_with_options(&path, worker_options(0)).unwrap();
    let listed = StudyLocator::new(&storage).list_studies().unwrap();
    assert_eq!(
        listed,
        vec![StudySummary::new(StudyId::new(0), "catalog-race")]
    );
    drop(storage);

    let reopened = JournalStorage::try_new_with_options(&path, worker_options(0)).unwrap();
    assert_eq!(
        StudyLocator::new(&reopened).list_studies().unwrap(),
        vec![StudySummary::new(StudyId::new(0), "catalog-race")]
    );
}

// =========================================================================
// Contiguous, non-duplicated numbering across processes
// =========================================================================

#[test]
fn processes_never_gap_or_repeat_a_number() {
    let dir = TempDir::new("number");
    let path = dir.join("study.jsonl");
    seed_study(&path, "number");

    let children: Vec<Child> = (1..=WORKERS)
        .map(|w| spawn_worker("number", &path, w))
        .collect();
    let codes = wait_all(children, &path);
    assert!(
        codes.iter().all(|&c| c == 0),
        "every worker must succeed; got {codes:?}"
    );

    // Reopen and read the whole study: exactly WORKERS * PER_WORKER trials,
    // numbered 0..N with no gap and no repeat. Any lost or torn append would
    // show up as a missing number here.
    let storage = JournalStorage::try_new_with_options(&path, worker_options(0)).unwrap();
    let SyncPage { deltas, .. } = storage.sync(StudyId::new(0), Cursor::BEGIN).unwrap();
    let mut numbers: Vec<u64> = deltas.iter().map(|d| d.trial.number.get()).collect();
    numbers.sort_unstable();
    let expected: Vec<u64> = (0..(WORKERS * PER_WORKER) as u64).collect();
    assert_eq!(
        numbers, expected,
        "trial numbers must be contiguous, unique and complete"
    );

    // The next number continues the sequence — the file, not a per-process
    // counter, is the source of truth.
    assert_eq!(
        storage
            .create_trial(StudyId::new(0), None)
            .unwrap()
            .number
            .get(),
        (WORKERS * PER_WORKER) as u64
    );
}

#[test]
fn process_global_trial_budget_never_overshoots() {
    let dir = TempDir::new("budget");
    let path = dir.join("study.jsonl");
    seed_study(&path, "budget");

    let children: Vec<Child> = (1..=WORKERS)
        .map(|worker| spawn_worker("budget", &path, worker))
        .collect();
    let codes = wait_all(children, &path);
    assert!(
        codes.iter().all(|&code| code == 0),
        "every budget contender must finish cleanly; got {codes:?}"
    );

    let storage = JournalStorage::try_new_with_options(&path, worker_options(0)).unwrap();
    let SyncPage { deltas, .. } = storage.sync(StudyId::new(0), Cursor::BEGIN).unwrap();
    assert_eq!(deltas.len() as u64, GLOBAL_BUDGET);
    assert_eq!(
        deltas
            .iter()
            .map(|delta| delta.trial.number.get())
            .collect::<Vec<_>>(),
        (0..GLOBAL_BUDGET).collect::<Vec<_>>()
    );
}

// =========================================================================
// Exactly one winner for a contended transition
// =========================================================================

#[test]
fn exactly_one_process_wins_a_transition() {
    let dir = TempDir::new("transition");
    let path = dir.join("study.jsonl");
    seed_study(&path, "transition");
    {
        // One trial, left Waiting, for all workers to fight over.
        let storage = JournalStorage::try_new_with_options(&path, worker_options(0)).unwrap();
        let trial = storage.create_trial(StudyId::new(0), None).unwrap();
        assert_eq!(trial.id, TrialId::new(0));
    }

    let children: Vec<Child> = (1..=WORKERS)
        .map(|w| spawn_worker("transition", &path, w))
        .collect();
    let codes = wait_all(children, &path);

    let winners = codes.iter().filter(|&&c| c == 0).count();
    let losers = codes.iter().filter(|&&c| c == 1).count();
    let errors = codes.iter().filter(|&&c| c >= 2).count();
    assert_eq!(
        errors, 0,
        "losing a transition race must never be an error; codes {codes:?}"
    );
    assert_eq!(
        winners, 1,
        "exactly one process may win Waiting -> Running; codes {codes:?}"
    );
    assert_eq!(
        losers,
        WORKERS - 1,
        "every other process must observe a clean loss"
    );

    // The winner's transition is the one the file records.
    let storage = JournalStorage::try_new_with_options(&path, worker_options(0)).unwrap();
    assert_eq!(
        storage.get_trial(TrialId::new(0)).unwrap().state,
        TrialState::Running
    );
}

// =========================================================================
// No lost writes; every worker's writes become visible through sync
// =========================================================================

#[test]
fn interleaved_process_writers_lose_nothing_and_become_visible() {
    let dir = TempDir::new("lifecycle");
    let path = dir.join("study.jsonl");
    seed_study(&path, "lifecycle");
    let total = WORKERS * PER_WORKER;

    let mut workers = Workers::new(
        (1..=WORKERS)
            .map(|w| spawn_worker("lifecycle", &path, w))
            .collect(),
        &path,
    );

    // A reader handle opened *before* the writers finish — standing in for
    // "worker N observing workers 1..N". It catches up on the tail repeatedly
    // and must eventually see every trial every other process wrote. Its
    // convergence bound runs from the writers' exit: while they still
    // write, only the workers' own stall bound applies.
    let reader = JournalStorage::try_new_with_options(&path, worker_options(99)).unwrap();
    let mut writers_exited_at = None;
    let observed = loop {
        let exited = workers.poll();
        let SyncPage { deltas, .. } = reader.sync(StudyId::new(0), Cursor::BEGIN).unwrap();
        if deltas.len() >= total {
            break deltas.len();
        }
        if exited {
            let since = writers_exited_at.get_or_insert_with(Instant::now);
            assert!(
                since.elapsed() < STALL,
                "the reader never converged after the writers exited: saw {} of {total}",
                deltas.len()
            );
        }
        thread::sleep(Duration::from_millis(5));
    };
    assert!(
        observed >= total,
        "a live reader must observe every worker's writes"
    );

    let codes = workers.wait();
    assert!(
        codes.iter().all(|&c| c == 0),
        "every worker must succeed; got {codes:?}"
    );

    // Final reopen: every trial is present exactly once, complete, with its
    // parameters and objective intact. No torn record could pass this: a
    // half-written record is discarded, which would drop a trial and fail the
    // count.
    let storage = JournalStorage::try_new_with_options(&path, worker_options(0)).unwrap();
    let SyncPage { deltas, .. } = storage.sync(StudyId::new(0), Cursor::BEGIN).unwrap();
    assert_eq!(deltas.len(), total, "no writes may be lost");
    let mut numbers: Vec<u64> = deltas.iter().map(|d| d.trial.number.get()).collect();
    numbers.sort_unstable();
    assert_eq!(numbers, (0..total as u64).collect::<Vec<_>>());
    for delta in &deltas {
        let t = &delta.trial;
        assert_eq!(
            t.state,
            TrialState::Complete,
            "trial {} not complete",
            t.number.get()
        );
        assert_eq!(
            t.values,
            Some(vec![0.5]),
            "trial {} lost its value",
            t.number.get()
        );
        assert!(
            t.params.contains("lr"),
            "trial {} lost its params",
            t.number.get()
        );
        assert_eq!(
            t.intermediates.len(),
            1,
            "trial {} lost its report",
            t.number.get()
        );
    }
}

// =========================================================================
// Legacy lock: fail closed, regardless of wall-clock age
// =========================================================================

/// Plants a lock the way [`FileLock`] encodes one, owned by `worker` and
/// stamped at `at_millis`, without going through the storage layer. This is a
/// pre-lease compatibility fixture; it has no renewable epoch and must not be
/// auto-reclaimed.
#[cfg(unix)]
fn plant_lock(path: &Path, worker: u64, at_millis: u64) {
    unix::fs::symlink(
        format!("atune-journal-lock worker={worker} at={at_millis}"),
        path,
    )
    .unwrap();
}

/// Plants a legacy lock owned by `worker`, stamped at `at_millis`.
#[cfg(not(unix))]
fn plant_lock(path: &Path, worker: u64, at_millis: u64) {
    fs::write(
        path,
        format!("atune-journal-lock worker={worker} at={at_millis}"),
    )
    .unwrap();
}

#[test]
fn a_legacy_lock_times_out_until_manually_removed() {
    const GRACE: u64 = 1_000;
    const ACQUIRED_AT: u64 = 10_000;

    let dir = TempDir::new("stale");
    let path = dir.join("study.jsonl");
    let lock_path = dir.join("study.jsonl.lock");
    let clock = Arc::new(ManualClock::new(ACQUIRED_AT));

    let storage = JournalStorage::try_new_with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(1))
            .clock(Arc::clone(&clock) as Arc<dyn Clock>)
            .lock_grace_millis(GRACE)
            // A short *real-time* wait so the "not yet stale" case fails fast.
            .lock_timeout_millis(40)
            .snapshot_every(None),
    )
    .unwrap();
    let study = storage.create_study(StudyConfig::new("stale")).unwrap();

    // A pre-lease lock, freshly stamped on the injected clock.
    plant_lock(&lock_path, 999, ACQUIRED_AT);

    // Legacy locks have no renewable epoch, so a writer must time out cleanly
    // rather than infer abandonment from the timestamp.
    let err = storage.create_trial(study, None).unwrap_err();
    assert!(
        err.to_string().contains("timed out"),
        "expected a clean timeout, got: {err}"
    );
    lock_path
        .symlink_metadata()
        .expect("a within-grace lock must be left in place, not broken");

    // Even an extreme clock jump does not change that fail-closed decision.
    clock.set(ACQUIRED_AT + GRACE + 1);
    let err = storage.create_trial(study, None).unwrap_err();
    assert!(
        err.to_string().contains("timed out"),
        "a legacy lock must not be stolen after a clock jump, got: {err}"
    );
    lock_path
        .symlink_metadata()
        .expect("a legacy lock must remain until manual cleanup");

    // Coordinated cleanup is explicit for the pre-lease representation.
    fs::remove_file(&lock_path).unwrap();
    let record = storage
        .create_trial(study, None)
        .expect("manual legacy-lock cleanup permits progress");
    assert_eq!(record.number.get(), 0);

    // New owner/nonce/epoch lease directories are covered by the lock unit
    // tests and the SIGKILL recovery test; this fixture intentionally covers
    // only the legacy fail-closed boundary.
}
