//! Behavioural tests for the journal backend.
//!
//! The conformance suite proves the backend upholds the shared [`Storage`]
//! contract; it runs as `#[test]`s below via the exported macro, exactly the
//! way an out-of-tree backend would run it. These tests cover the properties
//! the trait cannot express — durability, resume-by-replay, `kill -9`
//! recovery, snapshots, cross-handle visibility and fail-over — which the
//! module docs put on the journal itself.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]

use super::{Durability, FailedOver, JournalOptions, JournalStorage};
use crate::clock::{Clock, ManualClock};
use crate::id::WorkerId;
use crate::space::{Assignment, Distribution, ParamValue};
use crate::storage::{Cursor, Scope, StateBlob, Storage};
use crate::study::{Direction, StudyConfig};
use crate::trial::{TrialState, TrialTemplate};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// =========================================================================
// a self-cleaning temp directory
// =========================================================================

/// A unique temporary directory that removes itself on drop.
///
/// The crate is not allowed a `tempfile` dependency (the core floor is
/// deliberately tiny), and it does not need one: a directory named after the
/// process id and an atomic counter is unique enough for a test binary, and
/// `Drop` cleans it up.
#[derive(Debug)]
pub(super) struct TempDir {
    /// The directory itself.
    path: PathBuf,
}

impl TempDir {
    /// The directory's path.
    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// A path inside the directory.
    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Creates a fresh temp directory whose name starts with `tag`.
pub(super) fn temp_dir(tag: &str) -> TempDir {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let path = std::env::temp_dir().join(format!("atune-journal-{tag}-{pid}-{unique}"));
    std::fs::create_dir_all(&path).expect("create temp dir");
    TempDir { path }
}

/// A journal in a fresh temp directory, plus the directory that owns its life.
fn journal(tag: &str) -> (JournalStorage, TempDir) {
    let dir = temp_dir(tag);
    let storage = JournalStorage::open(dir.join("study.jsonl")).expect("open a fresh journal");
    (storage, dir)
}

/// A journal whose clock and worker the test controls.
fn journal_with(
    tag: &str,
    options: impl FnOnce(JournalOptions) -> JournalOptions,
) -> (JournalStorage, TempDir) {
    let dir = temp_dir(tag);
    let storage =
        JournalStorage::with_options(dir.join("study.jsonl"), options(JournalOptions::new()))
            .expect("open a fresh journal");
    (storage, dir)
}

// =========================================================================
// the inherited conformance suite — the acceptance test
// =========================================================================

mod conformance {
    //! The storage conformance suite, unchanged, against a fresh journal in
    //! a temp directory. This is the acceptance test for the whole slice: the
    //! journal is a [`Storage`], so it must pass every check
    //! [`MemStorage`](crate::storage::MemStorage) passes.

    #![allow(clippy::unwrap_used, reason = "the factory may panic in a test")]

    use super::temp_dir;
    use crate::storage::{JournalStorage, Storage};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A fresh journal per check, in its own temp directory.
    ///
    /// The directory is intentionally leaked: the conformance macro's factory
    /// signature is `Fn() -> Box<dyn Storage>`, with nowhere to park a guard,
    /// and the concurrent checks build several backends per run. Leaking a
    /// handful of temp directories per test binary is the right trade against
    /// changing the shared suite (which this slice must not touch).
    fn fresh() -> Box<dyn Storage> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = Box::leak(Box::new(temp_dir("conformance")));
        let path = dir.path().join(format!("study-{n}.jsonl"));
        Box::new(JournalStorage::open(path).expect("open a fresh journal")) as Box<dyn Storage>
    }

    crate::storage_conformance_tests!(fresh);
}

#[test]
fn the_aggregate_conformance_runner_is_green() {
    let dir = temp_dir("conformance-agg");
    let dir = Box::leak(Box::new(dir));
    let counter = std::sync::atomic::AtomicU64::new(0);
    let factory = || {
        let n = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(JournalStorage::open(dir.path().join(format!("agg-{n}.jsonl"))).unwrap())
            as Box<dyn Storage>
    };
    crate::storage::conformance::run_all(&factory);
}

// =========================================================================
// resume is replay
// =========================================================================

#[test]
fn a_dropped_journal_reopens_to_the_same_state() {
    let dir = temp_dir("resume");
    let path = dir.join("study.jsonl");

    let (study, trial) = {
        let storage = JournalStorage::open(&path).unwrap();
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
                &[(
                    "lr".into(),
                    Distribution::float(0.0, 1.0).unwrap(),
                    ParamValue::F64(0.5),
                )],
            )
            .unwrap();
        storage.report(trial.id, 1, &[0.9]).unwrap();
        storage.set_values(trial.id, &[0.42]).unwrap();
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap();
        (study, trial.id)
    };

    // A second handle — stand-in for a second process — replays the file.
    let resumed = JournalStorage::open(&path).unwrap();
    assert_eq!(resumed.study_config(study).unwrap().seed(), 11);
    let frozen = resumed.get_trial(trial).unwrap();
    assert_eq!(frozen.state, TrialState::Complete);
    assert_eq!(frozen.params.get("lr"), Some(&ParamValue::F64(0.5)));
    assert_eq!(frozen.values, Some(vec![0.42]));
    assert_eq!(frozen.objective_value(), Some(&[0.42][..]));

    // Numbering continues where the file left off.
    let next = resumed.create_trial(study, None).unwrap();
    assert_eq!(next.number.get(), 1);
}

#[test]
fn non_finite_values_survive_the_file() {
    let dir = temp_dir("nonfinite");
    let path = dir.join("study.jsonl");
    let trial = {
        let storage = JournalStorage::open(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("nan")).unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage
            .report(trial.id, 0, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY])
            .unwrap();
        storage.set_values(trial.id, &[f64::NAN]).unwrap();
        trial.id
    };
    let resumed = JournalStorage::open(&path).unwrap();
    let frozen = resumed.get_trial(trial).unwrap();
    let (_, reported) = &frozen.intermediates[0];
    assert!(reported[0].is_nan());
    assert_eq!(reported[1], f64::INFINITY);
    assert_eq!(reported[2], f64::NEG_INFINITY);
    assert!(frozen.values.as_ref().unwrap()[0].is_nan());
}

// =========================================================================
// crash recovery
// =========================================================================

/// Appends `garbage` bytes to a file, simulating a worker `kill -9`ed
/// mid-write (an incomplete final line with no trailing newline).
fn corrupt_tail(path: &Path, garbage: &[u8]) {
    use std::io::Write as _;
    let mut file = std::fs::OpenOptions::new().append(true).open(path).unwrap();
    file.write_all(garbage).unwrap();
    file.flush().unwrap();
}

#[test]
fn a_torn_final_record_is_discarded_and_repaired() {
    let dir = temp_dir("torn");
    let path = dir.join("study.jsonl");
    let (study, first) = {
        let storage = JournalStorage::open(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("torn")).unwrap();
        let first = storage.create_trial(study, None).unwrap().id;
        (study, first)
    };

    let before = std::fs::metadata(&path).unwrap().len();
    // A worker died halfway through serializing the next record.
    corrupt_tail(&path, br#"{"record":"op","seq":9,"worker":0,"at_mil"#);
    assert!(std::fs::metadata(&path).unwrap().len() > before);

    // Opening does not choke on the stump; it replays the good prefix.
    let resumed = JournalStorage::open(&path).unwrap();
    assert_eq!(resumed.get_trial(first).unwrap().state, TrialState::Waiting);

    // The next append repairs the file: it truncates the stump, so the good
    // records plus the new one are all that remains.
    let second = resumed.create_trial(study, None).unwrap();
    assert_eq!(second.number.get(), 1);
    drop(resumed);
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        before + last_line_len(&path)
    );

    // And it all replays cleanly one more time.
    let again = JournalStorage::open(&path).unwrap();
    assert_eq!(again.get_trial(second.id).unwrap().number.get(), 1);
}

/// The byte length of the file's final line, newline included.
fn last_line_len(path: &Path) -> u64 {
    let bytes = std::fs::read(path).unwrap();
    let without_final = &bytes[..bytes.len() - 1];
    let start = without_final
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |i| i + 1);
    (bytes.len() - start) as u64
}

#[test]
fn a_torn_record_before_a_snapshot_boundary_still_recovers() {
    // A partial write can land after the header but before any snapshot; the
    // recovery path must not depend on a snapshot existing.
    let dir = temp_dir("torn-nosnap");
    let path = dir.join("study.jsonl");
    let study = {
        let storage = JournalStorage::open(&path).unwrap();
        storage.create_study(StudyConfig::new("x")).unwrap()
    };
    corrupt_tail(&path, b"{not even json");
    let resumed = JournalStorage::open(&path).unwrap();
    // The study is intact and writable.
    assert_eq!(resumed.study_config(study).unwrap().name(), "x");
    assert_eq!(resumed.create_trial(study, None).unwrap().number.get(), 0);
}

// =========================================================================
// snapshots
// =========================================================================

#[test]
fn a_snapshot_is_written_and_used_to_resume() {
    let dir = temp_dir("snap");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    let (study, trials) = {
        // Snapshot every few ops so the side-file appears well before the end.
        let storage =
            JournalStorage::with_options(&path, JournalOptions::new().snapshot_every(Some(4)))
                .unwrap();
        let study = storage.create_study(StudyConfig::new("snap")).unwrap();
        let mut ids = Vec::new();
        for _ in 0..10 {
            let trial = storage.create_trial(study, None).unwrap();
            storage
                .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
                .unwrap();
            storage.set_values(trial.id, &[1.0]).unwrap();
            storage
                .try_transition(trial.id, TrialState::Running, TrialState::Complete)
                .unwrap();
            ids.push(trial.id);
        }
        (study, ids)
    };
    assert!(
        snapshot_path.exists(),
        "a snapshot should have been written"
    );

    // Resume: the snapshot seeds the state and only the tail is replayed. The
    // result is identical to a full replay.
    let resumed = JournalStorage::open(&path).unwrap();
    for id in &trials {
        assert_eq!(resumed.get_trial(*id).unwrap().state, TrialState::Complete);
    }
    assert_eq!(
        resumed.create_trial(study, None).unwrap().number.get(),
        trials.len() as u64
    );
}

#[test]
fn a_corrupt_snapshot_falls_back_to_a_full_replay() {
    let dir = temp_dir("snap-corrupt");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    let (study, trial) = {
        let storage =
            JournalStorage::with_options(&path, JournalOptions::new().snapshot_every(Some(1)))
                .unwrap();
        let study = storage.create_study(StudyConfig::new("s")).unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        (study, trial)
    };
    assert!(snapshot_path.exists());
    // Clobber the optimization; the log is untouched.
    std::fs::write(&snapshot_path, b"this is not a snapshot").unwrap();

    let resumed = JournalStorage::open(&path).unwrap();
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Waiting);
    assert_eq!(resumed.study_config(study).unwrap().name(), "s");
}

#[test]
fn a_snapshot_from_a_different_journal_is_ignored() {
    let dir = temp_dir("snap-alien");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    // Build a snapshot for one journal…
    let alien = temp_dir("snap-alien-other");
    let other_path = alien.join("study.jsonl");
    {
        let storage = JournalStorage::with_options(
            &other_path,
            JournalOptions::new().snapshot_every(Some(1)),
        )
        .unwrap();
        storage.create_study(StudyConfig::new("other")).unwrap();
    }
    // …and drop it next to a different one.
    std::fs::copy(alien.join("study.jsonl.snapshot"), &snapshot_path).unwrap();

    let storage = JournalStorage::open(&path).unwrap();
    // The alien snapshot's study must not leak in.
    assert!(
        storage.study_config(crate::id::StudyId::new(0)).is_err(),
        "the alien snapshot's study must not appear"
    );
}

// =========================================================================
// durability
// =========================================================================

#[test]
fn os_durability_still_replays_after_a_clean_drop() {
    // `Durability::Os` skips the per-record fsync; a clean drop (no machine
    // crash) still leaves every record readable.
    let dir = temp_dir("os-durability");
    let path = dir.join("study.jsonl");
    let trial = {
        let storage =
            JournalStorage::with_options(&path, JournalOptions::new().durability(Durability::Os))
                .unwrap();
        let study = storage.create_study(StudyConfig::new("os")).unwrap();
        storage.create_trial(study, None).unwrap().id
    };
    let resumed = JournalStorage::open(&path).unwrap();
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Waiting);
}

// =========================================================================
// cross-handle visibility and durable cursors
// =========================================================================

#[test]
fn a_reader_learns_what_another_handle_wrote() {
    // Two handles on the same file stand in for two processes. The reader
    // sees the writer's trials by catching up on the tail, and its cursor is a
    // durable sequence number, not a per-handle memory offset.
    let dir = temp_dir("visibility");
    let path = dir.join("study.jsonl");

    let writer = JournalStorage::open(&path).unwrap();
    let reader = JournalStorage::open(&path).unwrap();

    let study = writer.create_study(StudyConfig::new("shared")).unwrap();

    // The reader was opened before the study existed; it still finds it.
    let (deltas, cursor) = reader.sync(study, Cursor::BEGIN).unwrap();
    assert!(deltas.is_empty(), "no trials yet");

    let trial = writer.create_trial(study, None).unwrap();
    writer
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();

    let (deltas, cursor2) = reader.sync(study, cursor).unwrap();
    assert_eq!(deltas.len(), 1);
    assert_eq!(deltas[0].trial.id, trial.id);
    assert_eq!(deltas[0].trial.state, TrialState::Running);
    assert!(cursor2 > cursor);

    // A fresh handle opened now derives the very same cursor from the file:
    // the cursor means a position in the log, identical across processes.
    let latecomer = JournalStorage::open(&path).unwrap();
    let (all, cursor3) = latecomer.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(cursor3, cursor2);
}

#[test]
fn the_worker_id_is_stamped_onto_created_trials() {
    let (storage, _dir) = journal_with("worker-stamp", |o| o.worker(WorkerId::new(5)));
    let study = storage.create_study(StudyConfig::new("w")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    assert_eq!(
        storage.get_trial(trial.id).unwrap().worker,
        Some(WorkerId::new(5)),
        "the journal finally gives FrozenTrial::worker a writer"
    );
}

// =========================================================================
// heartbeat + stale fail-over
// =========================================================================

#[test]
fn a_stale_trial_is_failed_over() {
    let clock = Arc::new(ManualClock::new(1_000));
    let (storage, _dir) = journal_with("failover", |o| {
        o.clock(clock.clone() as Arc<dyn Clock>)
            .heartbeat_interval_millis(1_000)
    });
    let study = storage.create_study(StudyConfig::new("f")).unwrap();

    // A worker starts a trial and beats once, then goes quiet.
    let trial = storage.create_trial(study, None).unwrap();
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    storage.heartbeat(trial.id, 1_000).unwrap();

    // Well within grace (2× interval = 2 s): nothing to do.
    assert!(storage.fail_over_stale(study, 2_000).unwrap().is_empty());

    // Past grace: any worker may fail it over.
    let failed = storage.fail_over_stale(study, 5_000).unwrap();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].trial, trial.id);
    assert_eq!(failed[0].previous_owner, Some(WorkerId::new(0)));
    assert_eq!(failed[0].replacement, None);
    let frozen = storage.get_trial(trial.id).unwrap();
    assert_eq!(frozen.state, TrialState::Failed);
    assert!(frozen.error.as_deref().unwrap().contains("failed over"));

    // Idempotent: a failed trial is finished, so a second sweep finds nothing.
    assert!(storage.fail_over_stale(study, 9_000).unwrap().is_empty());
}

#[test]
fn fail_over_can_re_enqueue_the_configuration() {
    let (storage, _dir) = journal_with("failover-requeue", |o| {
        o.heartbeat_interval_millis(1_000).requeue_on_failover(true)
    });
    let study = storage.create_study(StudyConfig::new("f")).unwrap();

    let mut fixed = Assignment::new();
    fixed.insert("lr", ParamValue::F64(0.25));
    let trial = storage
        .create_trial(study, Some(TrialTemplate::fixed(fixed)))
        .unwrap();
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    storage.heartbeat(trial.id, 0).unwrap();

    let failed = storage.fail_over_stale(study, 10_000).unwrap();
    assert_eq!(failed.len(), 1);
    let FailedOver { replacement, .. } = failed[0];
    let replacement = replacement.expect("a re-enqueued trial");
    // The replacement carries the failed configuration forward.
    assert_eq!(
        storage.get_trial(replacement).unwrap().params.get("lr"),
        Some(&ParamValue::F64(0.25))
    );
}

#[test]
fn a_trial_that_never_heartbeat_is_judged_on_creation_time() {
    let clock = Arc::new(ManualClock::new(0));
    let (storage, _dir) = journal_with("failover-nobeat", |o| {
        o.clock(clock.clone() as Arc<dyn Clock>)
            .heartbeat_interval_millis(1_000)
    });
    let study = storage.create_study(StudyConfig::new("f")).unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    // Never beat, created at 0, now far past grace.
    let failed = storage.fail_over_stale(study, 10_000).unwrap();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].trial, trial.id);
}

// =========================================================================
// robustness
// =========================================================================

#[test]
fn a_newer_format_version_is_refused() {
    let dir = temp_dir("newer-format");
    let path = dir.join("study.jsonl");
    std::fs::write(
        &path,
        b"{\"record\":\"header\",\"format\":999,\"atune\":\"99.0.0\",\"created_at_millis\":0,\"created_by\":0}\n",
    )
    .unwrap();
    let err = JournalStorage::open(&path).unwrap_err();
    assert!(err.to_string().contains("newer atune"), "{err}");
}

#[test]
fn a_first_line_that_is_not_a_header_is_refused() {
    let dir = temp_dir("no-header");
    let path = dir.join("study.jsonl");
    std::fs::write(
        &path,
        b"{\"record\":\"op\",\"seq\":1,\"worker\":0,\"at_millis\":0,\"op\":{\"kind\":\"heartbeat\",\"trial\":0,\"at_millis\":0}}\n",
    )
    .unwrap();
    let err = JournalStorage::open(&path).unwrap_err();
    assert!(err.to_string().contains("not a header"), "{err}");
}

#[test]
fn a_sequence_gap_is_refused() {
    let dir = temp_dir("gap");
    let path = dir.join("study.jsonl");
    {
        let storage = JournalStorage::open(&path).unwrap();
        storage.create_study(StudyConfig::new("g")).unwrap();
    }
    // Append a record whose sequence number skips ahead.
    corrupt_tail(
        &path,
        b"{\"record\":\"op\",\"seq\":99,\"worker\":0,\"at_millis\":0,\"op\":{\"kind\":\"heartbeat\",\"trial\":0,\"at_millis\":0}}\n",
    );
    let err = JournalStorage::open(&path).unwrap_err();
    assert!(err.to_string().contains("gap or a repeat"), "{err}");
}

#[test]
fn state_blobs_survive_the_file() {
    let dir = temp_dir("state");
    let path = dir.join("study.jsonl");
    let study = {
        let storage = JournalStorage::open(&path).unwrap();
        let study = storage.create_study(StudyConfig::new("s")).unwrap();
        storage
            .put_state(
                Scope::Sampler(study),
                StateBlob::new("tpe", 2, serde_json::json!({"gamma": 0.25})),
            )
            .unwrap();
        study
    };
    let resumed = JournalStorage::open(&path).unwrap();
    let blob = resumed.get_state(Scope::Sampler(study)).unwrap().unwrap();
    assert!(blob.is("tpe", 2));
    assert_eq!(blob.data, serde_json::json!({"gamma": 0.25}));
}

#[test]
fn multi_objective_values_round_trip() {
    let dir = temp_dir("multi");
    let path = dir.join("study.jsonl");
    let trial = {
        let storage = JournalStorage::open(&path).unwrap();
        let study = storage
            .create_study(
                StudyConfig::new("m")
                    .with_directions([Direction::Minimize, Direction::Maximize])
                    .unwrap(),
            )
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage.set_values(trial.id, &[1.5, 2.5]).unwrap();
        trial.id
    };
    let resumed = JournalStorage::open(&path).unwrap();
    assert_eq!(
        resumed.get_trial(trial).unwrap().values,
        Some(vec![1.5, 2.5])
    );
}

#[test]
fn the_paths_are_siblings_of_the_log() {
    let (storage, dir) = journal("paths");
    assert_eq!(storage.path(), dir.join("study.jsonl"));
    assert_eq!(storage.lock_path(), dir.join("study.jsonl.lock"));
    assert_eq!(storage.snapshot_path(), dir.join("study.jsonl.snapshot"));
}

// =========================================================================
// concurrent writers (two threads, one file)
// =========================================================================

#[test]
fn two_threads_sharing_a_handle_never_gap_or_repeat_a_number() {
    use std::sync::Barrier;
    use std::thread;

    const THREADS: usize = 4;
    const PER: usize = 25;

    let dir = temp_dir("threads");
    let storage = Arc::new(JournalStorage::open(dir.join("study.jsonl")).unwrap());
    let study = storage.create_study(StudyConfig::new("t")).unwrap();

    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::new();
    for _ in 0..THREADS {
        let storage = Arc::clone(&storage);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            let mut mine = Vec::new();
            for _ in 0..PER {
                mine.push(storage.create_trial(study, None).unwrap().number.get());
            }
            mine
        }));
    }
    let mut seen: Vec<u64> = handles
        .into_iter()
        .flat_map(|h| h.join().unwrap())
        .collect();
    seen.sort_unstable();
    assert_eq!(seen, (0..(THREADS * PER) as u64).collect::<Vec<_>>());

    // The file itself replays to exactly that many trials.
    drop(storage);
    let resumed = JournalStorage::open(dir.join("study.jsonl")).unwrap();
    assert_eq!(
        resumed.create_trial(study, None).unwrap().number.get(),
        (THREADS * PER) as u64
    );
}

/// Two separate handles racing to fail one trial over: exactly one wins.
#[test]
fn two_handles_race_a_fail_over_and_one_wins() {
    use std::sync::Barrier;
    use std::thread;

    let dir = temp_dir("failover-race");
    let path = dir.join("study.jsonl");
    let a = Arc::new(
        JournalStorage::with_options(
            &path,
            JournalOptions::new()
                .worker(WorkerId::new(1))
                .heartbeat_interval_millis(1),
        )
        .unwrap(),
    );
    let b = Arc::new(
        JournalStorage::with_options(
            &path,
            JournalOptions::new()
                .worker(WorkerId::new(2))
                .heartbeat_interval_millis(1),
        )
        .unwrap(),
    );

    let study = a.create_study(StudyConfig::new("r")).unwrap();
    let trial = a.create_trial(study, None).unwrap();
    a.try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    a.heartbeat(trial.id, 0).unwrap();

    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for storage in [Arc::clone(&a), Arc::clone(&b)] {
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            storage.fail_over_stale(study, 1_000_000).unwrap().len()
        }));
    }
    let total: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert_eq!(total, 1, "exactly one handle may claim the fail-over");
    assert_eq!(a.get_trial(trial.id).unwrap().state, TrialState::Failed);
}

#[test]
fn a_lock_that_cannot_be_taken_times_out_cleanly() {
    // Hold the lock by hand, then a mutation that cannot get it must fail with
    // a clear message rather than hang or panic.
    let dir = temp_dir("lock-timeout");
    let path = dir.join("study.jsonl");
    let storage = JournalStorage::with_options(
        &path,
        JournalOptions::new()
            .lock_timeout_millis(20)
            .lock_grace_millis(60_000),
    )
    .unwrap();
    let study = storage.create_study(StudyConfig::new("l")).unwrap();

    // Plant a fresh, foreign lock (worker 999, far in the future so it is not
    // judged stale).
    let lock_path = dir.join("study.jsonl.lock");
    plant_lock(&lock_path, 999, u64::MAX / 2);

    let err = storage.create_trial(study, None).unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
    // Remove it and the backend recovers.
    std::fs::remove_file(&lock_path).unwrap();
    assert_eq!(storage.create_trial(study, None).unwrap().number.get(), 0);
}

/// Plants a lock owned by `worker` acquired at `at_millis`, however this
/// platform represents a lock.
#[cfg(unix)]
fn plant_lock(path: &Path, worker: u64, at_millis: u64) {
    std::os::unix::fs::symlink(
        format!("atune-journal-lock worker={worker} at={at_millis}"),
        path,
    )
    .unwrap();
}

/// Plants a lock owned by `worker` acquired at `at_millis`.
#[cfg(not(unix))]
fn plant_lock(path: &Path, worker: u64, at_millis: u64) {
    std::fs::write(
        path,
        format!("atune-journal-lock worker={worker} at={at_millis}"),
    )
    .unwrap();
}
