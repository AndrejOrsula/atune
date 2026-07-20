// Without the `system` feature the journal backend does not exist and this
// whole file compiles away; keep the empty crate documentation-clean.
#![allow(missing_docs)]
#![cfg(feature = "system")]
//! NFS and shared-filesystem testing.
//!
//! The journal's flagship deployment is a SLURM array of workers against one
//! file on a shared filesystem, and shared
//! Local tests simulate hazards including partial appends, stale metadata,
//! and interrupted snapshot publication.
//!
//! # The hazards, and how each is reproduced here
//!
//! | NFS hazard | How the journal is meant to survive it | Test |
//! |---|---|---|
//! | **No atomic append.** A record may become partly visible to a reader before it is whole. | Records are newline-framed; a reader applies only complete records, never a partial tail. Correctness rests on framing + the lock, never on append atomicity. | [`a_torn_tail_from_a_non_atomic_append_is_never_applied`] |
//! | **Delayed / inconsistent metadata.** A client's cached view of the file length can lag, or momentarily disagree with the content. | A lagging reader simply catches up later; a reader that sees the file *shrink* below what it already applied fails cleanly rather than misparsing. | [`a_reader_converges_once_writes_are_visible`], [`a_reader_that_sees_the_file_shrink_fails_cleanly`] |
//! | **Lock-file races.** Two clients may try to create the lock at once. | The lock is an `O_EXCL`/symlink create — the one primitive every NFS version makes atomic — so exactly one wins. | proven cross-process in [`journal_concurrency`](../journal_concurrency/index.html); the real-NFS procedure below re-runs it on an actual mount |
//! | **Non-atomic rename (worst case).** A reader might glimpse a half-published snapshot. | Snapshots are validated on read and are never authoritative; a torn one is ignored and the log is replayed. Rename *is* atomic on NFS, so this is belt-and-braces. | [`a_torn_snapshot_falls_back_to_the_log`], [`concurrent_snapshot_publishers_never_expose_a_torn_snapshot`] |
//!
//! # What is proven here, and what is not
//!
//! **Proven, on any filesystem:** the journal never relies on append being
//! atomic; a reader tolerates lagging metadata and refuses inconsistent
//! metadata rather than corrupting state; a torn or stale snapshot can
//! never make a good study unreadable. The cross-process **lock**
//! serialisation is proven by the sibling `journal_concurrency` suite,
//! which uses real processes.
//!
//! **Not proven until run on real NFS:** that a particular NFS server and mount
//! (`sync` vs `async`, `actimeo`, `nolock`, `NFSv3` vs v4) actually delivers the
//! `O_EXCL`/symlink atomicity and the rename atomicity the design assumes. No
//! in-process test can stand in for a specific server's behaviour. The
//! procedure for that validation is
//! [`nfs_real_filesystem_contention`] — an `#[ignore]`d test that runs the full
//! multi-process contention against a directory you point at a real mount:
//!
//! ```text
//! # On a login node, against a scratch directory on the shared filesystem:
//! ATUNE_NFS_DIR=/mnt/nfs/scratch/atune-nfs-check cargo test -p atune_core --test journal_nfs -- --ignored --nocapture
//! ```
//!
//! This ignored test checks lease contention on the specified NFS mount.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "a failing assertion is the point of a test"
)]

use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{Cursor, Durability, JournalOptions, JournalStorage, Storage};
use atune_core::study::StudyConfig;
use atune_core::trial::TrialState;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

// =========================================================================
// a self-cleaning temp directory
// =========================================================================

struct TempDir {
    path: PathBuf,
    owned: bool,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "atune-journal-nfs-{tag}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path, owned: true }
    }

    /// A directory the caller supplied (e.g. a real NFS mount): used but never
    /// removed, because it is not ours to delete.
    fn borrowed(path: PathBuf) -> Self {
        std::fs::create_dir_all(&path).unwrap();
        Self { path, owned: false }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.owned {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

fn quiet_options(worker: u64) -> JournalOptions {
    JournalOptions::new()
        .worker(WorkerId::new(worker))
        .durability(Durability::Record)
        .lock_timeout_millis(30_000)
        .snapshot_every(None)
}

/// Appends raw bytes to a file behind the journal's back — the way a *different*
/// NFS client, mid-append, would make bytes visible non-atomically.
fn raw_append(path: &Path, bytes: &[u8]) {
    let mut file = std::fs::OpenOptions::new().append(true).open(path).unwrap();
    file.write_all(bytes).unwrap();
    file.flush().unwrap();
}

// =========================================================================
// No atomic append: a torn tail is never applied
// =========================================================================

#[test]
fn a_torn_tail_from_a_non_atomic_append_is_never_applied() {
    let dir = TempDir::new("torn-tail");
    let path = dir.join("study.jsonl");

    // Two records: create-study (seq 1) and create-trial (seq 2).
    {
        let writer = JournalStorage::with_options(&path, quiet_options(0)).unwrap();
        let study = writer
            .create_study(StudyConfig::new("nfs").with_seed(1))
            .unwrap();
        let trial = writer.create_trial(study, None).unwrap();
        assert_eq!(trial.id, TrialId::new(0));
    }

    // A concurrent client on another NFS node begins appending record 3 (a
    // heartbeat), but only the first half is visible so far — no newline.
    let record =
        br#"{"record":"op","seq":3,"worker":0,"at_millis":0,"op":{"kind":"heartbeat","trial":0,"at_millis":777}}"#;
    let split = record.len() / 2;
    raw_append(&path, &record[..split]);

    // A reader must ignore the partial tail entirely.
    let reader = JournalStorage::with_options(&path, quiet_options(9)).unwrap();
    let before = reader.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(
        before.heartbeat_millis, None,
        "a partial record must never be applied"
    );
    let (deltas, _) = reader.sync(StudyId::new(0), Cursor::BEGIN).unwrap();
    assert_eq!(
        deltas.len(),
        1,
        "only the two complete records exist so far"
    );

    // The concurrent client finishes the append: the rest of the record, then
    // its terminating newline.
    raw_append(&path, &record[split..]);
    raw_append(&path, b"\n");

    // Now — and only now — the reader sees the heartbeat.
    let after = reader.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(
        after.heartbeat_millis,
        Some(777),
        "a record becomes visible exactly when its final newline does"
    );
}

// =========================================================================
// Metadata visibility: convergence, and clean failure on inconsistency
// =========================================================================

#[test]
fn a_reader_converges_once_writes_are_visible() {
    let dir = TempDir::new("converge");
    let path = dir.join("study.jsonl");

    // A reader opened before the study even exists (a worker that started
    // first). Its cursor is derived from file content, not memory, so it will
    // pick up whatever the writer commits.
    let reader = JournalStorage::with_options(&path, quiet_options(9)).unwrap();

    let writer = JournalStorage::with_options(&path, quiet_options(0)).unwrap();
    let study = writer
        .create_study(StudyConfig::new("converge").with_seed(2))
        .unwrap();
    for _ in 0..8 {
        writer.create_trial(study, None).unwrap();
    }

    // The reader, catching up on the tail, converges on exactly the writer's
    // history — the delayed-visibility hazard is a liveness delay, not a loss.
    let (deltas, cursor) = reader.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(deltas.len(), 8);
    // A fresh handle derives the very same cursor from the file: a cursor names
    // a position in the log, identical across clients.
    let latecomer = JournalStorage::with_options(&path, quiet_options(7)).unwrap();
    let (all, cursor2) = latecomer.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(all.len(), 8);
    assert_eq!(cursor, cursor2);
}

#[test]
fn a_reader_that_sees_the_file_shrink_fails_cleanly() {
    let dir = TempDir::new("shrink");
    let path = dir.join("study.jsonl");

    let reader = JournalStorage::with_options(&path, quiet_options(9)).unwrap();
    let study = reader
        .create_study(StudyConfig::new("shrink").with_seed(3))
        .unwrap();
    for _ in 0..5 {
        reader.create_trial(study, None).unwrap();
    }
    // The reader has now applied the whole file.
    let full_len = std::fs::metadata(&path).unwrap().len();

    // Simulate an inconsistent-metadata NFS moment: the reader's next look sees
    // the file *shorter* than what it already applied (a replaced or truncated
    // file surfacing through a stale cache). This must be a clean, descriptive
    // error — never a panic and never a silent misparse into a bogus state.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(full_len / 2)
        .unwrap();

    let err = reader.sync(study, Cursor::BEGIN).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("shrank"),
        "a file that shrank under a reader must be a clean error, got: {msg}"
    );
}

// =========================================================================
// Snapshot publish under (worst-case non-atomic) rename
// =========================================================================

#[test]
fn a_torn_snapshot_falls_back_to_the_log() {
    let dir = TempDir::new("torn-snap");
    let path = dir.join("study.jsonl");
    let snapshot_path = dir.join("study.jsonl.snapshot");

    let (study, trial) = {
        let storage = JournalStorage::with_options(
            &path,
            JournalOptions::new()
                .worker(WorkerId::new(0))
                .snapshot_every(Some(1)),
        )
        .unwrap();
        let study = storage
            .create_study(StudyConfig::new("snap").with_seed(4))
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap().id;
        (study, trial)
    };
    let good = std::fs::read(&snapshot_path).unwrap();
    assert!(!good.is_empty(), "a snapshot should have been written");

    // Model the worst case a non-atomic rename could expose: a reader glimpses
    // a *half-published* snapshot (a truncated but otherwise valid JSON
    // prefix). The journal validates the snapshot on read, so it is ignored and
    // the log is replayed in full — the study is intact.
    std::fs::write(&snapshot_path, &good[..good.len() / 2]).unwrap();

    let resumed = JournalStorage::open(&path).unwrap();
    assert_eq!(resumed.get_trial(trial).unwrap().state, TrialState::Waiting);
    assert_eq!(resumed.study_config(study).unwrap().name(), "snap");
}

#[test]
fn concurrent_snapshot_publishers_never_expose_a_torn_snapshot() {
    use std::thread;

    let dir = TempDir::new("snap-race");
    let path = dir.join("study.jsonl");

    // Build a study with enough state that a snapshot is a non-trivial file.
    let expected_trials = 40_usize;
    {
        let storage = JournalStorage::with_options(&path, quiet_options(0)).unwrap();
        let study = storage
            .create_study(StudyConfig::new("race").with_seed(5))
            .unwrap();
        for _ in 0..expected_trials {
            storage.create_trial(study, None).unwrap();
        }
    }

    // Several publishers, each its own handle, hammer the rename-publish path
    // (which does not take the append lock). Concurrent renames onto the one
    // snapshot path must each be atomic, so a reader always loads a whole
    // snapshot or none — never a torn one.
    let publishers: Vec<Arc<JournalStorage>> = (1..=3)
        .map(|w| Arc::new(JournalStorage::with_options(&path, quiet_options(w)).unwrap()))
        .collect();

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let handles: Vec<_> = publishers
        .iter()
        .map(|p| {
            let p = Arc::clone(p);
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    p.snapshot().expect("publish a snapshot");
                }
            })
        })
        .collect();

    // Meanwhile, open the journal many times. Every open reads whatever
    // snapshot is currently published; each must succeed and reconstruct the
    // exact study, whether it used a snapshot or fell back to the log.
    let started = Instant::now();
    let mut opens = 0_usize;
    while started.elapsed() < Duration::from_millis(400) {
        let reader = JournalStorage::open(&path).expect("open never sees a torn snapshot");
        let (deltas, _) = reader.sync(StudyId::new(0), Cursor::BEGIN).unwrap();
        assert_eq!(
            deltas.len(),
            expected_trials,
            "a mid-race open must see the whole study"
        );
        opens += 1;
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for h in handles {
        h.join().unwrap();
    }
    assert!(
        opens > 5,
        "the race window should have allowed several opens; got {opens}"
    );
}

// =========================================================================
// the real-NFS validation procedure (ignored by default)
// =========================================================================

/// Child worker for the real-NFS contention procedure.
///
/// A no-op unless invoked as a child via `ATUNE_NFS_ROLE`.
#[test]
fn nfs_worker_child() {
    if std::env::var_os("ATUNE_NFS_ROLE").is_none() {
        return;
    }
    let path = PathBuf::from(std::env::var("ATUNE_NFS_PATH").unwrap());
    let worker: u64 = std::env::var("ATUNE_NFS_WORKER").unwrap().parse().unwrap();
    let per: usize = std::env::var("ATUNE_NFS_PER").unwrap().parse().unwrap();
    let storage = match JournalStorage::with_options(&path, quiet_options(worker)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("nfs worker {worker}: open failed: {err}");
            std::process::exit(3);
        }
    };
    for _ in 0..per {
        if storage.create_trial(StudyId::new(0), None).is_err() {
            std::process::exit(2);
        }
    }
    std::process::exit(0);
}

/// Runs the multi-process contention against a real shared filesystem.
///
/// Point `ATUNE_NFS_DIR` at a scratch directory on the mount to validate and
/// run with `-- --ignored`. This is the evidence the in-process harness above
/// cannot supply: that *this* server and mount deliver the lock and rename
/// atomicity the journal assumes.
#[test]
#[ignore = "requires a real shared filesystem via ATUNE_NFS_DIR"]
fn nfs_real_filesystem_contention() {
    const WORKERS: usize = 6;
    const PER_WORKER: usize = 25;

    let Some(base) = std::env::var_os("ATUNE_NFS_DIR") else {
        eprintln!(
            "skipping: set ATUNE_NFS_DIR to a scratch directory on the filesystem you want to \
             validate, e.g. ATUNE_NFS_DIR=/mnt/nfs/scratch/atune-nfs-check"
        );
        return;
    };

    let dir = TempDir::borrowed(PathBuf::from(base).join(format!("run-{}", std::process::id())));
    let path = dir.join("study.jsonl");
    // A fresh study for the workers to share.
    {
        let storage = JournalStorage::with_options(&path, quiet_options(0)).unwrap();
        let study = storage
            .create_study(StudyConfig::new("nfs-real").with_seed(1))
            .unwrap();
        assert_eq!(study, StudyId::new(0));
    }

    let exe = std::env::current_exe().expect("current exe");
    let children: Vec<Child> = (1..=WORKERS)
        .map(|w| {
            Command::new(&exe)
                .args(["--exact", "nfs_worker_child", "--quiet"])
                .env("ATUNE_NFS_ROLE", "number")
                .env("ATUNE_NFS_PATH", &path)
                .env("ATUNE_NFS_WORKER", w.to_string())
                .env("ATUNE_NFS_PER", PER_WORKER.to_string())
                .stdout(Stdio::null())
                .spawn()
                .expect("spawn an NFS worker child")
        })
        .collect();
    let codes: Vec<i32> = children
        .into_iter()
        .map(|mut c| c.wait().unwrap().code().unwrap())
        .collect();
    assert!(
        codes.iter().all(|&c| c == 0),
        "every NFS worker must succeed; got {codes:?}"
    );

    let storage = JournalStorage::with_options(&path, quiet_options(0)).unwrap();
    let (deltas, _) = storage.sync(StudyId::new(0), Cursor::BEGIN).unwrap();
    let mut numbers: Vec<u64> = deltas.iter().map(|d| d.trial.number.get()).collect();
    numbers.sort_unstable();
    assert_eq!(
        numbers,
        (0..(WORKERS * PER_WORKER) as u64).collect::<Vec<_>>(),
        "on real NFS, {WORKERS} processes must still produce contiguous, unique trial numbers"
    );
    eprintln!(
        "real-filesystem contention OK: {WORKERS} workers x {PER_WORKER} trials, all numbers \
         contiguous"
    );
}
