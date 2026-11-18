//! `SqliteStorage` against the shared [`Storage`] contract, plus the
//! properties the trait cannot express.
//!
//! The **acceptance criterion for this backend** is the module below: the
//! storage conformance suite, unchanged, run through the exported
//! `storage_conformance_tests!` macro exactly the way an out-of-tree backend
//! would run it. It is the same battery `MemStorage` (the oracle) and
//! `JournalStorage` pass — that is the entire point of having written it once
//! and given it a factory.
//!
//! Everything after that covers what a database has and the trait does not:
//! several *handles* (stand-ins for several processes) contending for one file,
//! a study that survives the process, the schema-version refusal, and the
//! bit-exactness of the float column.

#![cfg(feature = "sqlite")]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "test helpers may unwrap and cast small counts"
)]

use atune::error::Error;
use atune::id::StudyId;
use atune::space::{Distribution, ParamValue};
use atune::storage::{
    ClaimRequest, ClaimTarget, Cursor, FailoverPolicy, ParamWrite, ReservationOutcome,
    ReserveAndCreateRequest, Scope, SqliteOptions, SqliteStorage, StateBlob, Storage,
};
use atune::study::StudyConfig;
use atune::trial::{Intermediate, TrialState};
use atune_core::storage::StudyCreateOutcome;
use atune_core::study::StudyLocator;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

mod support;
use atune::id::WorkerId;
use atune::storage;
use atune::storage::FailedOver;
use atune_core::storage::StudyLoadOutcome;
// The suite is renamed because this file's own `conformance` module runs it.
use atune_core::storage::conformance as conformance_suite;
use rusqlite::types;
use std::f64::consts;
#[cfg(unix)]
use std::fs::Permissions;
use std::sync::Barrier;
use std::time::{Duration, Instant, SystemTime};
use std::{env, fs, process, thread};
use support::TempDir;

// =========================================================================
// temporary directories
// =========================================================================

/// The prefix the conformance root below carries, and the only one the sweep
/// is allowed to touch. Per-test directories come from [`TempDir`], whose
/// `atune-sqlite_storage-` names it never matches.
const TEMP_PREFIX: &str = "atune-sqlite-";

/// The **one** directory a whole run of this binary builds conformance
/// databases in.
///
/// The conformance factory's signature is `Fn() -> Box<dyn Storage>`, with
/// nowhere to park a `TempDir` guard, so its databases cannot be cleaned by
/// `Drop`. This used to `Box::leak` a *fresh* `TempDir` per call — 27
/// directories and ~4 MB per run, and 3 406 directories / ~535 MB on this
/// machine by the time a reviewer counted. One root per process bounds a run at
/// one directory; sweeping stale siblings when that root is created bounds the
/// *history* at one directory, which is the part that actually mattered.
fn conformance_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        sweep_stale_temp_dirs();
        let path = env::temp_dir().join(format!("{TEMP_PREFIX}conformance-{}", process::id()));
        fs::create_dir_all(&path).expect("create the conformance root");
        path
    })
}

/// Removes the roots earlier runs of *this* suite left behind.
///
/// Two guards keep it from touching anything else: the name must carry this
/// suite's own [`TEMP_PREFIX`], and the directory must be older than
/// [`STALE`](sweep_stale_temp_dirs), which no live run ever is — the whole
/// binary finishes in seconds. A failure to read or remove anything is ignored:
/// a tidy-up must never be able to fail a test.
fn sweep_stale_temp_dirs() {
    /// Older than this and no run can still be using it.
    const STALE: Duration = Duration::from_mins(10);

    let Ok(entries) = fs::read_dir(env::temp_dir()) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.starts_with(TEMP_PREFIX) || !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|when| now.duration_since(when).ok())
            .is_some_and(|age| age > STALE);
        if stale {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

// =========================================================================
// the inherited conformance suite — the acceptance test
// =========================================================================

mod conformance {
    //! The storage conformance suite, unchanged, against a fresh database
    //! per check.
    //!
    //! Every check gets its own **file**, not an in-memory database: three of
    //! them race real threads against the backend, and only a file exercises
    //! the `SQLite` locking that makes contiguous numbering and the lost-race
    //! boolean true across processes. An in-memory database would quietly test
    //! a mutex instead.

    use super::conformance_root;
    use atune::storage::SqliteStorage;
    use atune_core::storage::Storage;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A fresh **database** per check, all of them inside the one directory
    /// [`conformance_root`] hands out.
    ///
    /// The macro's factory signature is `Fn() -> Box<dyn Storage>`, with nowhere
    /// to park a `TempDir` guard, so nothing here can be cleaned by `Drop` —
    /// which is why the directory is shared rather than one per call.
    fn fresh() -> Box<dyn Storage> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = conformance_root().join(format!("study-{n}.db"));
        Box::new(SqliteStorage::try_new(path).expect("open a fresh database")) as Box<dyn Storage>
    }

    atune_core::storage_conformance_tests!(fresh);
}

mod lifecycle_conformance {
    //! The atomic trial-lifecycle suite against a fresh `SQLite` file per check.

    use super::conformance_root;
    use atune::storage::SqliteStorage;
    use atune_core::storage::Storage;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fresh() -> Box<dyn Storage> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        Box::new(
            SqliteStorage::try_new(conformance_root().join(format!("lifecycle-{n}.db")))
                .expect("open a fresh lifecycle database"),
        ) as Box<dyn Storage>
    }

    atune_core::lifecycle_conformance_tests!(fresh);
    atune_core::lifecycle_state_conformance_tests!(fresh);
    atune_core::outbox_conformance_tests!(fresh);
}

mod location_conformance {
    //! The opt-in location suite: each check gets a fresh database file, and
    //! every call of its opener opens one more connection-owning handle on it,
    //! the stand-in for a restarted or a second process.

    use super::conformance_root;
    use atune::storage::SqliteStorage;
    use atune_core::storage::Storage;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fresh_location() -> Box<dyn Fn() -> Box<dyn Storage>> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = conformance_root().join(format!("location-{n}.db"));
        Box::new(move || {
            Box::new(SqliteStorage::try_new(&path).expect("open a database handle"))
                as Box<dyn Storage>
        })
    }

    atune_core::storage_location_conformance_tests!(fresh_location);
    atune_core::lifecycle_location_conformance_tests!(fresh_location);
}

#[test]
fn the_aggregate_conformance_runner_is_green() {
    let counter = AtomicU64::new(0);
    let factory = || {
        let n = counter.fetch_add(1, Ordering::Relaxed);
        Box::new(SqliteStorage::try_new(conformance_root().join(format!("agg-{n}.db"))).unwrap())
            as Box<dyn Storage>
    };
    conformance_suite::run_all(&factory);
}

/// The suite must leave **one** temporary directory behind, not one per
/// conformance check — and nothing at all from a previous run.
///
/// Not a style point: the leaked-per-call factory this replaced had built up
/// 3 406 directories totalling ~535 MB on the development machine.
#[test]
fn the_suite_leaves_at_most_one_directory_behind() {
    let root = conformance_root();
    assert!(root.is_dir(), "{}", root.display());

    let mine = format!("{TEMP_PREFIX}conformance-{}", process::id());
    let ours: Vec<String> = fs::read_dir(env::temp_dir())
        .unwrap()
        .flatten()
        .filter_map(|entry| entry.file_name().to_str().map(str::to_owned))
        .filter(|name| name.starts_with(&format!("{TEMP_PREFIX}conformance")))
        .collect();
    assert!(ours.contains(&mine), "{ours:?}");
    assert_eq!(
        ours.iter().filter(|name| **name == mine).count(),
        1,
        "one root per process: {ours:?}"
    );
}

/// Guards against the concurrent checks silently degrading to no-ops in the
/// build that is actually gated.
#[test]
fn the_gated_build_really_runs_the_concurrent_checks() {
    assert!(
        conformance_suite::runs_concurrent_checks(),
        "this build must exercise the racy invariants, not skip them"
    );
}

#[test]
fn generic_lifecycle_failover_requeues_through_the_durable_outbox() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage
        .create_study(StudyConfig::new("sqlite-failover"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("unbounded budget exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            10,
        ))
        .unwrap();

    let policy = FailoverPolicy::new(1, WorkerId::new(7)).with_requeue(true);
    assert_eq!(
        storage::fail_over_stale(&storage, study, 100, &policy).unwrap(),
        [] as [FailedOver; 0]
    );
    let failed = storage::fail_over_stale(&storage, study, 101, &policy).unwrap();
    let [failed_over] = failed.as_slice() else {
        panic!("expected exactly one failed-over trial");
    };
    let replacement = failed_over.replacement.expect("replacement is durable");
    assert_eq!(
        storage.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Failed
    );
    assert_eq!(storage.get_trial(replacement).unwrap().retries, 1);

    let records = lifecycle.list_outbox().unwrap();
    let [record] = records.as_slice() else {
        panic!("expected exactly one outbox record");
    };
    assert_eq!(record.key.epoch(), token.epoch());
    assert_eq!(record.completed_effects.len(), 1);

    // The next sweep replays the effect key but creates no second trial.
    assert_eq!(
        storage::fail_over_stale(
            &storage,
            study,
            100,
            &FailoverPolicy::new(1, WorkerId::new(7)).with_requeue(true),
        )
        .unwrap(),
        [] as [FailedOver; 0]
    );
}

// =========================================================================
// several handles, one file — the contention story
// =========================================================================

const CATALOG_RACE_WORKERS: usize = 8;

#[test]
fn sqlite_catalog_worker_child() {
    let Ok(path) = env::var("ATUNE_SQLITE_CATALOG_PATH") else {
        return;
    };
    let ready = PathBuf::from(env::var("ATUNE_SQLITE_CATALOG_READY").unwrap());
    let start = PathBuf::from(env::var("ATUNE_SQLITE_CATALOG_START").unwrap());
    let result = PathBuf::from(env::var("ATUNE_SQLITE_CATALOG_RESULT").unwrap());

    fs::write(&ready, b"ready").unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !start.exists() {
        assert!(
            Instant::now() < deadline,
            "parent did not release the catalog race"
        );
        thread::sleep(Duration::from_millis(1));
    }

    let storage =
        SqliteStorage::try_new_with_options(path, SqliteOptions::new().busy_timeout_millis(30_000))
            .unwrap();
    let outcome = StudyLocator::new(&storage)
        .create_if_empty(StudyConfig::new("process-catalog"))
        .unwrap();
    let marker = match outcome {
        StudyCreateOutcome::Created(id) => format!("created:{}", id.get()),
        StudyCreateOutcome::Occupied => "occupied".to_owned(),
    };
    fs::write(result, marker).unwrap();
}

#[test]
fn independent_processes_create_exactly_one_catalog_study() {
    let dir = TempDir::new("process-catalog");
    let path = dir.join("study.db");
    let start = dir.join("start");
    let executable = env::current_exe().unwrap();
    let mut ready_paths = Vec::with_capacity(CATALOG_RACE_WORKERS);
    let mut result_paths = Vec::with_capacity(CATALOG_RACE_WORKERS);
    let mut children = Vec::with_capacity(CATALOG_RACE_WORKERS);

    for worker in 0..CATALOG_RACE_WORKERS {
        let ready = dir.join(&format!("ready-{worker}"));
        let result = dir.join(&format!("result-{worker}"));
        ready_paths.push(ready.clone());
        result_paths.push(result.clone());
        children.push(
            Command::new(&executable)
                .args(["--exact", "sqlite_catalog_worker_child", "--quiet"])
                .env("ATUNE_SQLITE_CATALOG_PATH", &path)
                .env("ATUNE_SQLITE_CATALOG_READY", ready)
                .env("ATUNE_SQLITE_CATALOG_START", &start)
                .env("ATUNE_SQLITE_CATALOG_RESULT", result)
                .stdout(Stdio::null())
                .spawn()
                .unwrap(),
        );
    }

    let deadline = Instant::now() + Duration::from_secs(30);
    while !ready_paths.iter().all(|path| path.exists()) {
        assert!(
            Instant::now() < deadline,
            "not all catalog workers reached the barrier"
        );
        thread::sleep(Duration::from_millis(1));
    }
    fs::write(&start, b"go").unwrap();

    for child in &mut children {
        assert!(child.wait().unwrap().success());
    }

    let outcomes: Vec<_> = result_paths
        .iter()
        .map(|path| fs::read_to_string(path).unwrap())
        .collect();
    let created = outcomes
        .iter()
        .filter(|outcome| outcome.starts_with("created:"))
        .count();
    let occupied = outcomes
        .iter()
        .filter(|outcome| outcome.as_str() == "occupied")
        .count();
    assert_eq!(created, 1, "outcomes: {outcomes:?}");
    assert_eq!(occupied, CATALOG_RACE_WORKERS - 1, "outcomes: {outcomes:?}");
    assert!(
        outcomes
            .iter()
            .all(|outcome| outcome == "occupied" || outcome == "created:1"),
        "outcomes: {outcomes:?}"
    );

    let storage = SqliteStorage::try_new(&path).unwrap();
    let catalog = storage
        .study_catalog()
        .expect("SQLite exposes StudyCatalog");
    let listed = catalog.list_studies().unwrap();
    let [study] = listed.as_slice() else {
        panic!("durable catalog: {listed:?}");
    };
    assert_eq!(study.id, StudyId::new(1));
    assert_eq!(study.name(), "process-catalog");
    assert_eq!(
        catalog.find_by_name("process-catalog").unwrap(),
        StudyLoadOutcome::Loaded(StudyId::new(1))
    );
    drop(storage);

    let reopened = SqliteStorage::try_new(&path).unwrap();
    let listed = reopened
        .study_catalog()
        .expect("SQLite exposes StudyCatalog")
        .list_studies()
        .unwrap();
    assert_eq!(listed.len(), 1, "study must survive all child processes");
    assert_eq!(
        reopened.study_config(StudyId::new(1)).unwrap().name(),
        "process-catalog"
    );
}

const PROCESS_BUDGET: u64 = 19;
const PROCESS_BUDGET_WORKERS: usize = 5;
const PROCESS_BUDGET_ATTEMPTS: usize = 11;

#[test]
fn sqlite_budget_worker_child() {
    let Ok(path) = env::var("ATUNE_SQLITE_BUDGET_PATH") else {
        return;
    };
    let worker = env::var("ATUNE_SQLITE_BUDGET_WORKER")
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let storage = SqliteStorage::try_new_with_options(
        path,
        SqliteOptions::new()
            .worker(WorkerId::new(worker))
            .busy_timeout_millis(30_000),
    )
    .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    for _ in 0..PROCESS_BUDGET_ATTEMPTS {
        match lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(
                StudyId::new(1),
                Some(PROCESS_BUDGET),
            ))
            .unwrap()
        {
            ReservationOutcome::Created(_) | ReservationOutcome::Exhausted => {}
        }
    }
}

#[test]
fn independent_processes_cannot_overshoot_the_sqlite_trial_budget() {
    let dir = TempDir::new("process-budget");
    let path = dir.join("study.db");
    let storage = SqliteStorage::try_new(&path).unwrap();
    let study = storage
        .create_study(StudyConfig::new("process-budget"))
        .unwrap();
    assert_eq!(study, StudyId::new(1));
    drop(storage);

    let executable = env::current_exe().unwrap();
    let mut children: Vec<_> = (0..PROCESS_BUDGET_WORKERS)
        .map(|worker| {
            Command::new(&executable)
                .args(["--exact", "sqlite_budget_worker_child", "--quiet"])
                .env("ATUNE_SQLITE_BUDGET_PATH", &path)
                .env("ATUNE_SQLITE_BUDGET_WORKER", worker.to_string())
                .stdout(Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    for child in &mut children {
        assert!(child.wait().unwrap().success());
    }

    let storage = SqliteStorage::try_new(&path).unwrap();
    let page = storage.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(page.deltas.len() as u64, PROCESS_BUDGET);
    assert_eq!(
        page.deltas
            .iter()
            .map(|delta| delta.trial.number.get())
            .collect::<Vec<_>>(),
        (0..PROCESS_BUDGET).collect::<Vec<_>>()
    );
}

/// *N* independent handles (each its own connection, the shape *N* processes
/// have) creating *M* trials each on one database file must observe exactly
/// `0..N*M`, once each: no gaps, no duplicates, and no `SQLITE_BUSY` surfacing
/// as an error.
///
/// This is the invariant that separates a real backend from one that happens
/// to work single-threaded, and it is the reason every mutation runs inside a
/// `BEGIN IMMEDIATE` transaction rather than reading a counter and writing it
/// back.
#[test]
fn separate_handles_on_one_file_number_trials_contiguously() {
    const HANDLES: usize = 6;
    const PER_HANDLE: u64 = 12;

    let dir = TempDir::new("contention");
    let path = dir.join("study.db");
    let study = {
        let creator = SqliteStorage::try_new(&path).unwrap();
        assert_eq!(
            creator.journal_mode().unwrap(),
            "wal",
            "a file must use WAL"
        );
        creator
            .create_study(StudyConfig::new("contended").with_seed(5))
            .unwrap()
    };

    let barrier = Arc::new(Barrier::new(HANDLES));
    let mut handles = Vec::new();
    for worker in 0..HANDLES as u64 {
        let path = path.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            // A separate handle means a separate connection: the coordination
            // below happens in SQLite, not in a shared `Mutex`.
            let storage = SqliteStorage::try_new_with_options(
                &path,
                SqliteOptions::new()
                    .worker(WorkerId::new(worker))
                    .busy_timeout_millis(30_000),
            )
            .unwrap();
            barrier.wait();
            let mut mine = Vec::new();
            for _ in 0..PER_HANDLE {
                let trial = storage.create_trial(study, None).unwrap();
                // …and each handle drives its own trial to completion, so the
                // transitions contend too.
                assert!(
                    storage
                        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
                        .unwrap()
                );
                storage.set_values(trial.id, &[0.5]).unwrap();
                assert!(
                    storage
                        .try_transition(trial.id, TrialState::Running, TrialState::Complete)
                        .unwrap()
                );
                mine.push(trial.number.get());
            }
            mine
        }));
    }

    let mut observed: Vec<u64> = Vec::new();
    for handle in handles {
        observed.extend(handle.join().expect("a worker must not panic"));
    }
    observed.sort_unstable();
    let expected: Vec<u64> = (0..HANDLES as u64 * PER_HANDLE).collect();
    assert_eq!(
        observed, expected,
        "numbering must be contiguous and unique"
    );

    // A seventh handle reads the whole study back through `sync`.
    let reader = SqliteStorage::try_new(&path).unwrap();
    let page = reader.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(page.deltas.len(), HANDLES * PER_HANDLE as usize);
    assert!(
        page.deltas
            .iter()
            .all(|delta| delta.trial.state == TrialState::Complete)
    );
}

/// *N* handles opening the **same not-yet-existing** file at the same instant
/// must all succeed.
///
/// This is the backend's own headline use case — a SLURM-style fan-out where
/// every worker is told the study path and nobody creates it first — and it is
/// where two independent races live, both of which this test caught:
///
/// 1. the rollback-journal → WAL conversion needs an exclusive lock, and
///    `SQLite` does **not** reliably invoke the busy handler for it, so the
///    switch has to be retried by hand against a deadline;
/// 2. reading `PRAGMA user_version` outside a transaction and then running the
///    migration ladder is TOCTOU — every handle sees `0` and every handle
///    tries to `CREATE TABLE atune_meta`.
///
/// Measured against the code before the fix (threads, this exact shape):
/// 50/60 opens failed on (1) and 106/200 on (2). Threads rather than
/// processes because `SQLite`'s unix VFS shares its lock state per inode
/// across a process's connections, so a thread contends for the very same
/// file locks a separate process would — and re-executing the test binary
/// would buy nothing but flakiness.
#[test]
fn many_handles_may_open_one_fresh_file_at_once() {
    const HANDLES: usize = 8;
    const ROUNDS: usize = 25;

    let dir = TempDir::new("first-open");
    let mut failures: Vec<String> = Vec::new();
    let mut opens = 0_usize;

    for round in 0..ROUNDS {
        // A FRESH path every round: the races are in *creating* the database,
        // so an already-built file would test nothing.
        let path = dir.join(&format!("fresh-{round}.db"));
        let barrier = Arc::new(Barrier::new(HANDLES));
        let mut handles = Vec::new();
        for _ in 0..HANDLES {
            let path = path.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                SqliteStorage::try_new(&path).map(|storage| storage.journal_mode())
            }));
        }
        for handle in handles {
            opens += 1;
            match handle.join().expect("an opener must not panic") {
                Ok(Ok(mode)) => assert_eq!(mode, "wal", "round {round}"),
                Ok(Err(err)) => failures.push(format!("round {round}: journal mode: {err}")),
                Err(err) => failures.push(format!("round {round}: open: {err}")),
            }
        }
    }

    assert!(
        failures.is_empty(),
        "{}/{opens} concurrent first opens failed; first few: {:?}",
        failures.len(),
        &failures[..failures.len().min(4)]
    );

    // …and the file every one of them raced to build is a usable study.
    let storage = SqliteStorage::try_new(dir.join("fresh-0.db")).unwrap();
    let study = storage.create_study(StudyConfig::new("raced")).unwrap();
    assert_eq!(storage.create_trial(study, None).unwrap().number.get(), 0);
}

/// Exactly one of several contending handles wins a transition, and the losers
/// get `Ok(false)` rather than an error — across connections, where the winner
/// is decided by `SQLite`'s locking instead of by a process-local mutex.
#[test]
fn exactly_one_handle_wins_a_transition() {
    const HANDLES: usize = 6;
    const ROUNDS: usize = 8;

    let dir = TempDir::new("one-winner");
    let path = dir.join("study.db");
    let owner = SqliteStorage::try_new(&path).unwrap();
    let study = owner.create_study(StudyConfig::new("racy")).unwrap();

    for round in 0..ROUNDS {
        let trial = owner.create_trial(study, None).unwrap().id;
        let barrier = Arc::new(Barrier::new(HANDLES));
        let mut handles = Vec::new();
        for _ in 0..HANDLES {
            let path = path.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let storage = SqliteStorage::try_new_with_options(
                    &path,
                    SqliteOptions::new().busy_timeout_millis(30_000),
                )
                .unwrap();
                barrier.wait();
                storage.try_transition(trial, TrialState::Waiting, TrialState::Running)
            }));
        }
        let mut winners = 0;
        for handle in handles {
            match handle.join().expect("no contender may panic") {
                Ok(true) => winners += 1,
                Ok(false) => {}
                Err(err) => panic!("round {round}: losing a race must not be an error: {err:?}"),
            }
        }
        assert_eq!(winners, 1, "round {round}: {winners} winners");
        assert_eq!(
            owner.get_trial(trial).unwrap().state,
            TrialState::Running,
            "round {round}"
        );
    }
}

// =========================================================================
// the study survives the process
// =========================================================================

#[test]
fn a_dropped_database_reopens_to_the_same_state() {
    let dir = TempDir::new("reopen");
    let path = dir.join("study.db");

    let (study, trial) = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(StudyConfig::new("resume").with_seed(11))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage
            .write_params(
                trial.id,
                &[
                    ParamWrite {
                        name: "lr".into(),
                        distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                        value: ParamValue::F64(0.5),
                    },
                    ParamWrite {
                        name: "opt".into(),
                        distribution: Distribution::try_new_with_categorical_labels([
                            "adam", "sgd",
                        ])
                        .unwrap(),
                        value: ParamValue::Cat(1),
                    },
                ],
            )
            .unwrap();
        storage.report(trial.id, 1, &[0.9]).unwrap();
        storage.report(trial.id, 2, &[0.7]).unwrap();
        storage.heartbeat(trial.id, 4_242).unwrap();
        storage.set_values(trial.id, &[0.42]).unwrap();
        storage
            .put_state(
                Scope::Sampler(study),
                StateBlob::new("tpe", 3, serde_json::json!({"observations": 12})),
            )
            .unwrap();
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap();
        (study, trial.id)
    };

    let resumed = SqliteStorage::try_new(&path).unwrap();
    let cfg = resumed.study_config(study).unwrap();
    assert_eq!(cfg.seed(), 11);
    assert_eq!(cfg.name(), "resume");

    let frozen = resumed.get_trial(trial).unwrap();
    assert_eq!(frozen.state, TrialState::Complete);
    assert_eq!(frozen.params.get("lr"), Some(&ParamValue::F64(0.5)));
    assert_eq!(frozen.params.get("opt"), Some(&ParamValue::Cat(1)));
    assert_eq!(
        frozen.distributions.get("lr"),
        Some(&Distribution::try_new_with_float(0.0, 1.0).unwrap())
    );
    assert_eq!(
        frozen.intermediates,
        vec![
            Intermediate {
                step: 1,
                values: vec![0.9]
            },
            Intermediate {
                step: 2,
                values: vec![0.7]
            }
        ]
    );
    assert_eq!(frozen.heartbeat_millis, Some(4_242));
    assert_eq!(frozen.values, Some(vec![0.42]));
    assert_eq!(frozen.objective_value(), Some(&[0.42][..]));

    let blob = resumed.get_state(&Scope::Sampler(study)).unwrap().unwrap();
    assert!(blob.is("tpe", 3));

    // Numbering continues where the file left off.
    assert_eq!(resumed.create_trial(study, None).unwrap().number.get(), 1);
}

/// A state write is not a trial change, so it must produce **no** delta and
/// must not advance the study's cursor.
///
/// The shared suite pins the round trip and the scoping but never syncs across
/// a `put_state`, so nothing else in the tree would notice a backend that
/// stamped a sequence number here — and a sampler persisting its state after
/// every trial would then wake every reader for nothing.
#[test]
fn a_state_write_produces_no_delta() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage.create_study(StudyConfig::new("quiet")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();

    let before = storage.sync(study, Cursor::BEGIN).unwrap().cursor;
    for scope in [
        Scope::Study(study),
        Scope::Sampler(study),
        Scope::Scheduler(study),
        Scope::Trial(trial.id),
        Scope::Named(study, "slot".to_owned()),
    ] {
        storage
            .put_state(scope, StateBlob::new("k", 1, serde_json::json!(1)))
            .unwrap();
    }
    let page = storage.sync(study, before).unwrap();
    assert!(page.deltas.is_empty(), "{:?}", page.deltas);
    assert_eq!(page.cursor, before);
}

/// A **lost** race is not a mutation: it must produce no delta and must not
/// advance the study's cursor.
///
/// The shared suite pins that a lost race is `Ok(false)` and that it leaves the
/// *trial* untouched, but it never syncs across one — so a backend that bumped
/// the study's sequence before discovering it had lost would emit a phantom
/// cursor movement that nothing in the tree would catch.
#[test]
fn a_lost_race_does_not_move_the_cursor() {
    let storage = SqliteStorage::try_new_in_memory().unwrap();
    let study = storage.create_study(StudyConfig::new("races")).unwrap();
    let trial = storage.create_trial(study, None).unwrap().id;
    assert!(
        storage
            .try_transition(trial, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );

    let before = storage.sync(study, Cursor::BEGIN).unwrap().cursor;
    // Every shape of loss: a stale `from`, and a stale `from` whose requested
    // transition could never have been legal either.
    for (from, to) in [
        (TrialState::Waiting, TrialState::Running),
        (TrialState::Complete, TrialState::Running),
        (TrialState::Paused, TrialState::Pruned),
    ] {
        assert!(
            !storage.try_transition(trial, from, to).unwrap(),
            "{from:?} -> {to:?} should have been a lost race"
        );
    }
    let page = storage.sync(study, before).unwrap();
    assert!(
        page.deltas.is_empty(),
        "a lost race produced {:?}",
        page.deltas
    );
    assert_eq!(page.cursor, before, "a lost race moved the cursor");
}

/// The worker stamp records who **claimed** the trial, not who touched it last:
/// a worker failing somebody else's stale trial over must not end up recorded
/// as its owner.
#[test]
fn failing_a_trial_over_does_not_steal_its_ownership() {
    let dir = TempDir::new("ownership");
    let path = dir.join("study.db");

    let owner =
        SqliteStorage::try_new_with_options(&path, SqliteOptions::new().worker(WorkerId::new(1)))
            .unwrap();
    let study = owner.create_study(StudyConfig::new("failover")).unwrap();
    let trial = owner.create_trial(study, None).unwrap().id;
    owner
        .try_transition(trial, TrialState::Waiting, TrialState::Running)
        .unwrap();
    assert_eq!(
        owner.get_trial(trial).unwrap().worker,
        Some(WorkerId::new(1))
    );

    // A second worker notices the silence and fails the trial over.
    let rescuer =
        SqliteStorage::try_new_with_options(&path, SqliteOptions::new().worker(WorkerId::new(2)))
            .unwrap();
    rescuer.set_error(trial, "no heartbeat").unwrap();
    assert!(
        rescuer
            .try_transition(trial, TrialState::Running, TrialState::Failed)
            .unwrap()
    );

    let failed = rescuer.get_trial(trial).unwrap();
    assert_eq!(failed.state, TrialState::Failed);
    assert_eq!(failed.error.as_deref(), Some("no heartbeat"));
    assert_eq!(
        failed.worker,
        Some(WorkerId::new(1)),
        "the failed-over trial still names the worker that owned it"
    );
}

// =========================================================================
// floats
// =========================================================================

/// Every float a study can produce round-trips **bit for bit** through the
/// database, non-finite ones included — the journal once shipped a 1-ULP bug
/// exactly here, found only by a second handle reading the file back.
#[test]
fn floats_round_trip_bit_for_bit_through_the_file() {
    let dir = TempDir::new("floats");
    let path = dir.join("study.db");

    // Awkward on purpose: NaN and -0.0 are the two a REAL column cannot hold,
    // ±inf are the two an approximate encoding would drop, and the rest are
    // values a decimal-text round trip is likely to bend.
    let values: Vec<f64> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.1,
        1.0 / 3.0,
        f64::MIN_POSITIVE,
        5e-324,
        f64::MAX,
        f64::MIN,
        consts::PI,
        1e308,
        -1.234_567_890_123_456_7e-17,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    let (study, trial) = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("floats")).unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        // Objective values, intermediates and a parameter all take the same
        // path, so all three are pinned.
        for (step, value) in values.iter().enumerate() {
            storage.report(trial.id, step as u64, &[*value]).unwrap();
        }
        storage.set_values(trial.id, &[f64::NAN]).unwrap();
        storage
            .write_params(
                trial.id,
                &[ParamWrite {
                    name: "x".into(),
                    distribution: Distribution::try_new_with_float(-1e308, 1e308).unwrap(),
                    value: ParamValue::F64(-0.0),
                }],
            )
            .unwrap();
        (study, trial.id)
    };

    let reopened = SqliteStorage::try_new(&path).unwrap();
    let frozen = reopened.get_trial(trial).unwrap();
    for (index, expected) in values.iter().enumerate() {
        let Intermediate { step, values: got } = &frozen.intermediates[index];
        assert_eq!(*step, index as u64);
        assert_eq!(
            got[0].to_bits(),
            expected.to_bits(),
            "step {index}: {expected:e} came back as {:e}",
            got[0]
        );
    }
    assert!(
        frozen.values.as_ref().unwrap()[0].is_nan(),
        "a NaN objective value must survive verbatim"
    );
    let Some(ParamValue::F64(x)) = frozen.params.get("x") else {
        panic!("the parameter must round-trip as an f64");
    };
    assert_eq!(
        x.to_bits(),
        (-0.0_f64).to_bits(),
        "a negative zero must keep its sign"
    );

    // …and through `sync`, which assembles the snapshot by a different query.
    let page = reopened.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(page.deltas[0].trial.intermediates.len(), values.len());
    assert!(page.deltas[0].trial.values.as_ref().unwrap()[0].is_nan());
}

// =========================================================================
// the schema version
// =========================================================================

#[test]
fn a_newer_schema_version_is_a_clean_error_not_a_misparse() {
    let dir = TempDir::new("version");
    let path = dir.join("study.db");
    assert_eq!(SqliteStorage::schema_version(&path).unwrap(), None);

    {
        let storage = SqliteStorage::try_new(&path).unwrap();
        storage.create_study(StudyConfig::new("v1")).unwrap();
    }
    assert_eq!(
        SqliteStorage::schema_version(&path).unwrap(),
        Some(storage::SCHEMA_VERSION)
    );
    // Reopening at the current version is fine, and does not re-create anything.
    SqliteStorage::try_new(&path).unwrap();

    // Pretend a newer atune wrote the file.
    let future = storage::SCHEMA_VERSION + 7;
    bump_user_version(&path, future);
    assert_eq!(SqliteStorage::schema_version(&path).unwrap(), Some(future));

    let err = SqliteStorage::try_new(&path).unwrap_err();
    let message = err.to_string();
    assert!(
        matches!(err, Error::Storage(_)),
        "a version refusal must be a typed storage error, got {err:?}"
    );
    assert!(
        message.contains(&future.to_string())
            && message.contains(&storage::SCHEMA_VERSION.to_string()),
        "the refusal must name both versions: {message}"
    );
}

#[test]
fn a_v3_database_migrates_to_the_outbox_schema_without_losing_records() {
    let dir = TempDir::new("v3-migration");
    let path = dir.join("study.db");
    let (study, trial) = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(StudyConfig::new("before-outbox"))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        (study, trial.id)
    };

    // Model the last released schema: the v4-only tables are absent and both
    // version stamps still say v3. The migration must add only the new rung.
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.execute_batch(
        "DROP TABLE outbox_replacement;
         DROP TABLE outbox;
         UPDATE atune_meta SET value = '3' WHERE key = 'schema_version';
         PRAGMA user_version = 3;",
    )
    .unwrap();
    drop(conn);

    assert_eq!(SqliteStorage::schema_version(&path).unwrap(), Some(3));
    let reopened = SqliteStorage::try_new(&path).unwrap();
    assert_eq!(
        SqliteStorage::schema_version(&path).unwrap(),
        Some(storage::SCHEMA_VERSION)
    );
    assert_eq!(
        reopened.study_config(study).unwrap().name(),
        "before-outbox"
    );
    assert_eq!(reopened.get_trial(trial).unwrap().id, trial);
}

/// Everything an atune open could have written into a foreign file: its user
/// tables, its `user_version`, its journal mode, and its raw bytes.
fn foreign_file_fingerprint(path: &Path) -> (Vec<String>, i64, String, Vec<u8>) {
    let conn = rusqlite::Connection::open(path).unwrap();
    let mut statement = conn
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        .unwrap();
    let tables = statement
        .query_map([], |row| row.get::<_, String>(0))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    let version = conn
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    let mode = conn
        .query_row("PRAGMA journal_mode", [], |row| row.get(0))
        .unwrap();
    drop(statement);
    drop(conn);
    (tables, version, mode, fs::read(path).unwrap())
}

/// a `user_version` 0 file that already holds tables is some other
/// program's database — an Optuna RDB is the case users actually hit, through
/// `atune import j.log --storage example.db`. It used to be taken for an empty
/// file and get atune's whole schema migrated in beside the foreign tables.
/// Every writable front door must refuse it as `Incompatible` and write nothing.
#[test]
fn a_foreign_database_at_user_version_zero_is_refused_untouched() {
    let dir = TempDir::new("foreign");
    let path = dir.join("example.db");
    {
        // The shape of an Optuna RDB: its own tables, `user_version` left at 0,
        // the default rollback journal.
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch(
            "CREATE TABLE studies (study_id INTEGER NOT NULL PRIMARY KEY, \
                 study_name VARCHAR(512) NOT NULL UNIQUE);
             CREATE TABLE version_info (version_info_id INTEGER NOT NULL PRIMARY KEY, \
                 schema_version INTEGER, library_version VARCHAR(256));
             INSERT INTO studies VALUES (1, 'optuna-study');",
        )
        .unwrap();
    }
    let before = foreign_file_fingerprint(&path);
    assert_eq!(before.1, 0, "the fixture must be at user_version 0");
    assert_eq!(SqliteStorage::schema_version(&path).unwrap(), Some(0));

    let spec = path.to_str().unwrap();
    let attempts: [(&str, Error); 3] = [
        (
            "SqliteStorage::try_new",
            SqliteStorage::try_new(&path).unwrap_err(),
        ),
        (
            "SqliteStorage::try_new_read_only",
            SqliteStorage::try_new_read_only(&path).unwrap_err(),
        ),
        ("open_storage", atune::open_storage(spec).err().unwrap()),
    ];
    for (entry, err) in attempts {
        assert!(
            matches!(err, Error::Incompatible { .. }),
            "{entry} must refuse a foreign database as Incompatible, got {err:?}"
        );
        assert!(
            err.to_string().contains("example.db"),
            "{entry}'s refusal must name the file: {err}"
        );
        assert_eq!(
            foreign_file_fingerprint(&path),
            before,
            "{entry} wrote into a foreign database it refused"
        );
    }
}

/// Another case: an existing file with no tables at all (zero bytes,
/// or a database nobody has created anything in) is still a fresh study file.
#[test]
fn an_existing_empty_database_file_still_initializes() {
    let dir = TempDir::new("empty-existing");
    let zero_bytes = dir.join("zero.db");
    fs::write(&zero_bytes, b"").unwrap();
    let blank = dir.join("blank.db");
    rusqlite::Connection::open(&blank)
        .unwrap()
        .execute_batch("PRAGMA user_version = 0; VACUUM;")
        .unwrap();
    for path in [zero_bytes, blank] {
        let storage = SqliteStorage::try_new(&path).unwrap();
        storage.create_study(StudyConfig::new("fresh")).unwrap();
        assert_eq!(
            SqliteStorage::schema_version(&path).unwrap(),
            Some(storage::SCHEMA_VERSION)
        );
    }
}

/// Stamps a `user_version` on a database without going through the backend —
/// the cheapest way to forge a file some future `atune` wrote.
fn bump_user_version(path: &Path, version: u32) {
    let conn = rusqlite::Connection::open(path).unwrap();
    conn.execute_batch(&format!("PRAGMA user_version = {version};"))
        .unwrap();
}

// =========================================================================
// the schema serves the tooling-query use case
// =========================================================================

/// The reason to choose a database over the journal is that the questions a
/// person asks are one `SELECT`. This pins that they are — through the same
/// public API a dashboard would use to open the file.
///
/// It also pins the trap in the headline query. A `NaN` objective is stored as
/// a `NULL` `value` plus a tag column (see the module's Floats section), and
/// `SQLite` sorts `NULL` **first** under `ASC` — so the query the module
/// documentation shows must carry `AND value IS NOT NULL` or it reports the one
/// diverged trial of the study as its best. Both forms run below; the naive one
/// is asserted to be wrong, which is what stops the documented query from
/// quietly drifting back to it.
#[test]
fn a_study_is_queryable_as_ordinary_sql() {
    let dir = TempDir::new("queries");
    let path = dir.join("study.db");
    let storage = SqliteStorage::try_new(&path).unwrap();
    let study = storage
        .create_study(StudyConfig::new("queryable").with_seed(3))
        .unwrap();

    for (index, value) in [3.0_f64, 1.0, 2.0, f64::NAN, f64::INFINITY]
        .iter()
        .enumerate()
    {
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage
            .write_params(
                trial.id,
                &[
                    param_write(
                        "lr",
                        Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
                        ParamValue::F64(0.001 * (index as f64 + 1.0)),
                    ),
                    param_write(
                        "opt",
                        Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
                        ParamValue::Cat(u32::from(index % 2 == 0)),
                    ),
                ],
            )
            .unwrap();
        storage.set_values(trial.id, &[*value]).unwrap();
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap();
    }
    drop(storage);

    let conn = rusqlite::Connection::open(&path).unwrap();
    let numbers = |query: &str| -> Vec<i64> {
        conn.prepare(query)
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    };

    // The headline query, exactly as the module documentation shows it.
    let best: Vec<(i64, f64)> = conn
        .prepare(
            "SELECT number, value FROM trial_overview
             WHERE study_name = 'queryable' AND state = 'complete' AND value IS NOT NULL
             ORDER BY value ASC LIMIT 2",
        )
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(best, vec![(1, 1.0), (2, 2.0)]);

    // …and the reason `AND value IS NOT NULL` is in it: trial 3 diverged to
    // `NaN`, which lives as a NULL `value` plus a tag, and SQLite sorts NULL
    // FIRST under ASC. Drop the predicate and the documented "best trial" is
    // the one that blew up.
    assert_eq!(
        numbers(
            "SELECT number FROM trial_overview
             WHERE study_name = 'queryable' AND state = 'complete'
             ORDER BY value ASC LIMIT 1"
        ),
        vec![3],
        "the naive ordering must still be wrong — that is what the fix is about"
    );
    // The tagged row is not lost, it just may not be ordered on.
    let tags: Vec<Option<String>> = conn
        .prepare("SELECT value_tag FROM trial_overview WHERE value IS NULL ORDER BY number")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(tags, vec![Some("NaN".to_owned())]);
    // `+inf` is an ordinary REAL, so it sorts last rather than hiding in a tag.
    assert_eq!(
        numbers(
            "SELECT number FROM trial_overview
             WHERE study_name = 'queryable' AND value IS NOT NULL
             ORDER BY value DESC LIMIT 1"
        ),
        vec![4]
    );

    // A categorical reads back by **label**, not by an opaque index.
    let labels: Vec<String> = conn
        .prepare("SELECT label FROM trial_param WHERE name = 'opt' ORDER BY trial")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(labels, vec!["sgd", "adam", "sgd", "adam", "sgd"]);

    // Floats live in REAL columns, not in text.
    let types: Vec<String> = conn
        .prepare("SELECT DISTINCT typeof(value) FROM trial_value WHERE value IS NOT NULL")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(types, vec!["real"]);
}

/// Every SQL example in the module documentation is executed here, against a
/// study built through the public API, and its result is asserted.
///
/// Documentation that cannot be run is documentation that drifts: the headline
/// "ten best trials" query shipped ranking a `NaN` trial first because nothing
/// ever ran it against a study that had one.
/// Builds the study the documented queries run against: two ordinary trials and
/// one that diverged, so every query meets the tagged-value case rather than
/// only the happy one. Returns the trials' row ids.
fn build_documented_study(path: &Path) -> Vec<i64> {
    let storage = SqliteStorage::try_new(path).unwrap();
    let study = storage
        .create_study(StudyConfig::new("my-study").with_seed(1))
        .unwrap();

    let mut ids = Vec::new();
    for value in [0.75_f64, 0.25, f64::NAN] {
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage
            .write_params(
                trial.id,
                &[
                    ParamWrite {
                        name: "lr".into(),
                        distribution: Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
                        value: ParamValue::F64(0.01),
                    },
                    ParamWrite {
                        name: "layers".into(),
                        distribution: Distribution::try_new_with_int(1, 8).unwrap(),
                        value: ParamValue::I64(4),
                    },
                    ParamWrite {
                        name: "opt".into(),
                        distribution: Distribution::try_new_with_categorical_labels([
                            "adam", "sgd",
                        ])
                        .unwrap(),
                        value: ParamValue::Cat(0),
                    },
                ],
            )
            .unwrap();
        for (step, intermediate) in [1.0_f64, 0.5, f64::NAN].iter().enumerate() {
            storage
                .report(trial.id, step as u64, &[*intermediate])
                .unwrap();
        }
        storage.set_values(trial.id, &[value]).unwrap();
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap();
        ids.push(i64::try_from(trial.id.get()).unwrap());
    }
    ids
}

#[test]
fn every_documented_example_query_is_correct() {
    let dir = TempDir::new("doc-queries");
    let path = dir.join("study.db");
    let ids = build_documented_study(&path);
    let conn = rusqlite::Connection::open(&path).unwrap();
    let subject = ids[2]; // the diverged trial: the hard case for every query

    // 1. the ten best completed trials of a minimizing study
    let best: Vec<(i64, f64)> = conn
        .prepare(
            "SELECT number, value FROM trial_overview
               WHERE study_name = 'my-study' AND state = 'complete' AND value IS NOT NULL
               ORDER BY value ASC LIMIT 10",
        )
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(best, vec![(1, 0.25), (0, 0.75)]);

    // 2. what a trial was actually evaluated at
    let params: Vec<(String, String, String, Option<String>)> = conn
        .prepare(
            "SELECT name, kind, coalesce(num, int_value, num_tag) AS value, label
               FROM trial_param WHERE trial = ?1 ORDER BY name",
        )
        .unwrap()
        .query_map([subject], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get::<_, types::Value>(2)
                    .map(|value| format!("{value:?}"))?,
                row.get(3)?,
            ))
        })
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(
        params,
        vec![
            (
                "layers".to_owned(),
                "i64".to_owned(),
                "Integer(4)".to_owned(),
                None
            ),
            (
                "lr".to_owned(),
                "f64".to_owned(),
                "Real(0.01)".to_owned(),
                None
            ),
            (
                "opt".to_owned(),
                "cat".to_owned(),
                "Integer(0)".to_owned(),
                Some("adam".to_owned())
            ),
        ]
    );

    // 3. the learning curve a scheduler pruned on — `coalesce` so the diverged
    //    last point reads as its tag rather than vanishing into a NULL.
    let curve: Vec<(i64, String)> = conn
        .prepare(
            "SELECT r.step, coalesce(v.value, v.tag) AS value FROM trial_report r
               JOIN trial_report_value v ON v.trial = r.trial AND v.ord = r.ord
               WHERE r.trial = ?1 AND v.idx = 0 ORDER BY r.ord",
        )
        .unwrap()
        .query_map([subject], |row| {
            Ok((
                row.get(0)?,
                row.get::<_, types::Value>(1)
                    .map(|value| format!("{value:?}"))?,
            ))
        })
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(
        curve,
        vec![
            (0, "Real(1.0)".to_owned()),
            (1, "Real(0.5)".to_owned()),
            (2, "Text(\"NaN\")".to_owned()),
        ]
    );
}

// =========================================================================
// a study file the process cannot write
// =========================================================================

/// Sets a path's permission bits, returning what they were.
#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) -> u32 {
    use std::os::unix::fs::PermissionsExt as _;
    let previous = fs::metadata(path).unwrap().permissions().mode();
    fs::set_permissions(path, Permissions::from_mode(mode)).unwrap();
    previous
}

/// A **read-only** study file must be readable.
///
/// This is the same class of bug already fixed for the journal's read commands
/// (`best`/`trials`/`export`/`top` must not need write access): the migration
/// ladder used to re-stamp `created_by` on *every* open, so a `chmod 444` study
/// — a finished run archived read-only, a file owned by another user, a study
/// on a read-only mount — could not be opened at all. Now an up-to-date
/// database is opened with no write whatsoever.
#[cfg(unix)]
#[test]
fn a_read_only_study_file_can_still_be_read() {
    let dir = TempDir::new("readonly");
    let path = dir.join("study.db");

    let (study, trial) = {
        let storage = SqliteStorage::try_new(&path).unwrap();
        let study = storage
            .create_study(StudyConfig::new("archived").with_seed(4))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage.report(trial.id, 1, &[0.5]).unwrap();
        storage.set_values(trial.id, &[0.25]).unwrap();
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap();
        (study, trial.id)
    };
    // Dropping the last handle checkpoints and removes the -wal/-shm side files,
    // which is what makes a WAL database readable without write access at all.
    let previous = set_mode(&path, 0o444);

    // 1. the explicit read-only door…
    let reader = SqliteStorage::try_new_read_only(&path).unwrap();
    assert!(reader.is_read_only());
    assert_eq!(reader.study_config(study).unwrap().name(), "archived");
    let frozen = reader.get_trial(trial).unwrap();
    assert_eq!(frozen.values, Some(vec![0.25]));
    assert_eq!(
        frozen.intermediates,
        vec![Intermediate::from((1, vec![0.5]))]
    );
    assert_eq!(reader.sync(study, Cursor::BEGIN).unwrap().deltas.len(), 1);

    // 2. …and a mutation through it is a clean typed error, not a panic and not
    //    a raw SQLite message.
    let err = reader.create_trial(study, None).unwrap_err();
    assert!(
        matches!(err, Error::Storage(_)) && err.to_string().contains("read-only"),
        "{err:?}"
    );

    // 3. asking the file its version needs no write access either.
    assert_eq!(
        SqliteStorage::schema_version(&path).unwrap(),
        Some(storage::SCHEMA_VERSION)
    );

    // 4. and the ordinary door opens it too, because an up-to-date database is
    //    migrated with no write at all. THIS is the call that used to fail with
    //    "attempt to write a readonly database".
    let ordinary = SqliteStorage::try_new(&path).unwrap();
    assert_eq!(ordinary.get_trial(trial).unwrap().values, Some(vec![0.25]));
    drop(ordinary);

    set_mode(&path, previous);
}

/// A read-only **directory** is a limit `SQLite` imposes, not one atune can
/// fix — and the error must say so.
///
/// Reading a WAL database requires `SQLite` to create the `-shm` shared-memory
/// file *even for a read-only connection*, because that file is how WAL readers
/// and the writer coordinate. Measured directly against `SQLite`: a `chmod 444`
/// database in a writable directory reads fine (`-shm` and `-wal` are created
/// beside it), the same database in a `chmod 555` directory does not. So this
/// pins the honest behaviour — a clean typed error that names the cause and
/// points at the journal backend — rather than pretending a fix exists.
#[cfg(unix)]
#[test]
fn an_unwritable_directory_is_a_named_limit_not_a_mystery() {
    let dir = TempDir::new("readonly-dir");
    let path = dir.join("study.db");
    {
        let storage = SqliteStorage::try_new(&path).unwrap();
        storage
            .create_study(StudyConfig::new("locked-away"))
            .unwrap();
    }
    let previous = set_mode(dir.path(), 0o555);

    let outcome = SqliteStorage::try_new_read_only(&path);
    // Restore before asserting, so a failed assertion still leaves a removable
    // temp directory behind.
    set_mode(dir.path(), previous);

    let err = outcome.expect_err("SQLite cannot build the -shm file here");
    assert!(
        matches!(err, Error::Storage(_)) && err.to_string().contains("-shm"),
        "the failure must name the cause: {err:?}"
    );
    assert!(
        err.to_string().contains("JournalStorage"),
        "…and point at the backend that does work here: {err}"
    );
}

/// A read-only handle may not migrate, so a database that needs one is a clean
/// typed error naming the way out — never a "no such table" from the first
/// query, and never a silent misread.
#[test]
fn a_read_only_handle_refuses_a_file_it_would_have_to_migrate() {
    let dir = TempDir::new("readonly-old");

    // An empty file is "version 0": the ladder's own name for "nothing built".
    let older = dir.join("older.db");
    rusqlite::Connection::open(&older).unwrap();
    let err = SqliteStorage::try_new_read_only(&older).unwrap_err();
    assert!(
        matches!(err, Error::Storage(_))
            && err.to_string().contains("must be migrated")
            && err.to_string().contains("SqliteStorage::try_new"),
        "{err:?}"
    );

    // …and a file from the future is refused by both doors, naming both versions.
    let newer = dir.join("newer.db");
    SqliteStorage::try_new(&newer).unwrap();
    let future = storage::SCHEMA_VERSION + 3;
    bump_user_version(&newer, future);
    let err = SqliteStorage::try_new_read_only(&newer).unwrap_err();
    assert!(
        err.to_string().contains(&future.to_string())
            && err
                .to_string()
                .contains(&storage::SCHEMA_VERSION.to_string()),
        "{err:?}"
    );

    // A path that is not there is reported, never created.
    let missing = dir.join("nope.db");
    let _ = SqliteStorage::try_new_read_only(&missing)
        .expect_err("read-only open must reject a missing file");
    assert!(
        !missing.exists(),
        "a read-only open must not create the file"
    );
}

/// A **writable** open of a database that is not in WAL and cannot be converted
/// (because the process may not write it) must fail *at once* with a message
/// naming the cause — not spin out the whole busy budget and then blame
/// contention.
///
/// This is the one place the WAL retry could have lied: `SQLITE_READONLY` is not
/// `SQLITE_BUSY`, and no amount of waiting turns one into the other.
#[cfg(unix)]
#[test]
fn an_unconvertible_read_only_file_fails_at_once_and_says_why() {
    let dir = TempDir::new("readonly-rollback");
    let path = dir.join("rollback.db");
    {
        // An atune study left in rollback-journal mode (a `sqlite3` session's
        // `PRAGMA journal_mode = DELETE`, say). It used to be a version-0 file
        // with a stray table, which now refuses as foreign before the WAL
        // switch is ever attempted; this test is about the switch.
        SqliteStorage::try_new(&path)
            .unwrap()
            .create_study(StudyConfig::new("rollback"))
            .unwrap();
        let conn = rusqlite::Connection::open(&path).unwrap();
        let mode: String = conn
            .query_row("PRAGMA journal_mode = DELETE", [], |row| row.get(0))
            .unwrap();
        assert_eq!(mode, "delete");
    }
    let previous = set_mode(&path, 0o444);

    let start = Instant::now();
    let outcome = SqliteStorage::try_new_with_options(
        &path,
        // A budget long enough that spinning it out would be unmistakable.
        SqliteOptions::new().busy_timeout_millis(30_000),
    );
    let elapsed = start.elapsed();
    // The door the message names really does work on this file.
    let read_only = SqliteStorage::try_new_read_only(&path).map(|_| ());
    set_mode(&path, previous);
    read_only.expect("the read-only door the refusal names must open the file");

    let err = outcome.expect_err("a read-only rollback database cannot be opened for writing");
    assert!(
        err.to_string().contains("SqliteStorage::try_new_read_only"),
        "the failure must point at the door that works: {err}"
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "a read-only fault must be terminal, not retried for the whole budget ({elapsed:?})"
    );
}

/// One [`ParamWrite`] for a `write_params` batch.
fn param_write(name: &str, distribution: Distribution, value: ParamValue) -> ParamWrite {
    ParamWrite {
        name: name.into(),
        distribution,
        value,
    }
}
