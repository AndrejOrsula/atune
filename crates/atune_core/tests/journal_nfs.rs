// Without the `system` feature the journal backend does not exist and this
// whole file compiles away; keep the empty crate documentation-clean.
#![allow(missing_docs)]
#![cfg(feature = "system")]
//! The NFS / shared-filesystem profile.
//!
//! Workers can share a journal on NFS (see `docs/concepts/storage.md`).
//! Local tests simulate hazards including partial appends, stale metadata,
//! and interrupted snapshot publication.
//!
//! # The hazards, and how each is reproduced here
//!
//! | NFS hazard | How the journal is meant to survive it | Test |
//! |---|---|---|
//! | **No atomic append.** A record may become partly visible to a reader before it is whole. | Records are newline-framed; a reader applies only complete records, never a partial tail. Correctness rests on framing + the lock, never on append atomicity. | [`a_torn_tail_from_a_non_atomic_append_is_never_applied`] |
//! | **Delayed / inconsistent metadata.** A client's cached view of the file length can lag, or momentarily disagree with the content. | A lagging reader simply catches up later; a reader that sees the file *shrink* below what it already applied fails cleanly rather than misparsing. | [`a_reader_converges_once_writes_are_visible`], [`a_reader_that_sees_the_file_shrink_fails_cleanly`] |
//! | **Lease-generation races.** A delayed owner or two stale breakers may run after a successor is published. | A fully initialized lease directory is published by atomic `rename`; the owner claim is nonce-specific and release/break uses non-recursive `remove_dir`, so an old generation cannot unlink a non-empty successor. | proven cross-process in [`journal_concurrency`](../journal_concurrency/index.html); the real-NFS procedure below re-runs contention on an actual mount |
//! | **Non-atomic rename (worst case).** A reader might glimpse a half-published snapshot. | Snapshots are validated on read and are never authoritative; a torn one is ignored and the log is replayed. Rename *is* atomic on NFS, so this is belt-and-braces. | [`a_torn_snapshot_falls_back_to_the_log`], [`concurrent_snapshot_publishers_never_expose_a_torn_snapshot`] |
//!
//! # What is proven here, and what is not
//!
//! **Proven, on any filesystem:** the journal never relies on append being
//! atomic; a reader tolerates lagging metadata and refuses inconsistent
//! metadata rather than corrupting state; a torn or stale snapshot can
//! never make a good study unreadable. The cross-process **lease**
//! serialisation is proven by the sibling `journal_concurrency` suite,
//! which uses real processes. Its legacy worker/at fixture remains supported
//! only for fail-closed diagnostics/manual cleanup; new locks exercise the
//! owner/nonce/epoch lease directory.
//!
//! **Not proven until run on real NFS:** that a particular NFS server and mount
//! (`sync` vs `async`, `actimeo`, `nolock`, `NFSv3` vs v4) actually delivers the
//! exclusive-create and atomic-rename behavior the lease protocol assumes. No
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

#[path = "support/journal.rs"]
mod journal_support;

use atune_core::clock::{Clock, ManualClock};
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

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

fn append_ticket_path(lock_path: &Path, nonce: u64) -> PathBuf {
    sibling(lock_path, &format!(".append-{nonce}"))
}

#[cfg(target_os = "linux")]
fn mount_type_from_mountinfo(mountinfo: &str, path: &Path) -> Option<String> {
    let mut best: Option<(usize, String)> = None;
    for line in mountinfo.lines() {
        let (mount, filesystem) = line.split_once(" - ")?;
        let encoded = mount.split_whitespace().nth(4)?;
        let mount_point = PathBuf::from(
            encoded
                .replace("\\040", " ")
                .replace("\\011", "\t")
                .replace("\\012", "\n")
                .replace("\\134", "\\"),
        );
        if !path.starts_with(&mount_point) {
            continue;
        }
        let depth = mount_point.components().count();
        if best.as_ref().is_none_or(|(known, _)| depth > *known) {
            best = Some((depth, filesystem.split_whitespace().next()?.to_owned()));
        }
    }
    best.map(|(_, filesystem)| filesystem)
}

#[cfg(target_os = "linux")]
fn require_real_nfs_mount(path: &Path) -> String {
    let canonical = path
        .canonicalize()
        .expect("ATUNE_NFS_DIR scratch path must be canonicalizable");
    let mountinfo = std::fs::read_to_string("/proc/self/mountinfo")
        .expect("live-NFS evidence requires readable /proc/self/mountinfo");
    let filesystem = mount_type_from_mountinfo(&mountinfo, &canonical).unwrap_or_else(|| {
        panic!(
            "ATUNE_NFS_DIR {} is not covered by a visible mount",
            canonical.display()
        )
    });
    assert!(
        matches!(filesystem.as_str(), "nfs" | "nfs4"),
        "ATUNE_NFS_DIR {} is on filesystem type {filesystem:?}, not NFS; refusing false live-NFS evidence",
        canonical.display()
    );
    filesystem
}

#[cfg(not(target_os = "linux"))]
fn require_real_nfs_mount(path: &Path) -> String {
    panic!(
        "cannot verify that ATUNE_NFS_DIR {} is an NFS mount on this platform; refusing false live-NFS evidence",
        path.display()
    )
}

/// The on-disk shape of a new lease, used only to plant a deterministic
/// abandoned generation on the filesystem under test. The actual
/// acquisition/reclaim is still performed by `JournalStorage`; this helper
/// lets the ignored case exercise a dead-owner hand-off without reaching into
/// the private lock module. `at_millis` is diagnostic only.
fn plant_lease(lock_path: &Path, nonce: u64, worker: u64, epoch: u64, at_millis: u64) {
    let owner =
        format!("atune-journal-lock worker={worker} nonce={nonce} epoch={epoch} at={at_millis}");
    let mut heartbeat = lock_path.as_os_str().to_os_string();
    heartbeat.push(format!(".lease-{nonce}"));
    std::fs::write(PathBuf::from(heartbeat), &owner).unwrap();
    std::fs::create_dir(lock_path).unwrap();
    std::fs::write(lock_path.join(format!("lease-{nonce}")), owner).unwrap();
    std::fs::write(
        append_ticket_path(lock_path, nonce),
        b"stale generation must never publish this ticket\n",
    )
    .unwrap();
}

fn remove_planted_lease(lock_path: &Path, nonce: u64) {
    let _ = std::fs::remove_file(lock_path.join(format!("lease-{nonce}")));
    let _ = std::fs::remove_dir(lock_path);
    let mut heartbeat = lock_path.as_os_str().to_os_string();
    heartbeat.push(format!(".lease-{nonce}"));
    let _ = std::fs::remove_file(PathBuf::from(heartbeat));
    let _ = std::fs::remove_file(append_ticket_path(lock_path, nonce));
}

#[cfg(target_os = "linux")]
#[test]
fn mountinfo_parser_uses_the_longest_component_mount_and_decodes_spaces() {
    let mountinfo = "1 0 0:1 / / rw - ext4 /dev/root rw\n\
                     2 1 0:2 / /mnt/shared rw - tmpfs tmpfs rw\n\
                     3 2 0:3 / /mnt/shared/nfs\\040space rw - nfs4 server:/ rw\n";
    assert_eq!(
        mount_type_from_mountinfo(mountinfo, Path::new("/mnt/shared/nfs space/run")),
        Some("nfs4".to_owned())
    );
    assert_eq!(
        mount_type_from_mountinfo(mountinfo, Path::new("/mnt/shared/not-nfs")),
        Some("tmpfs".to_owned())
    );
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
    let data_path = journal_support::tip_path(&path);
    raw_append(&data_path, &record[..split]);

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
    raw_append(&data_path, &record[split..]);
    raw_append(&data_path, b"\n");

    // A completed newline still cannot publish an orphan extent in v6.
    assert_eq!(
        reader.get_trial(TrialId::new(0)).unwrap().heartbeat_millis,
        None
    );
    let sealed = std::fs::read(&data_path).unwrap();
    let writer = JournalStorage::with_options(&path, quiet_options(0)).unwrap();
    writer.heartbeat(TrialId::new(0), 777).unwrap();
    assert_ne!(journal_support::tip_path(&path), data_path);
    assert_eq!(std::fs::read(&data_path).unwrap(), sealed);
    // Only a generation-fenced head publication makes the record visible.
    let after = reader.get_trial(TrialId::new(0)).unwrap();
    assert_eq!(
        after.heartbeat_millis,
        Some(777),
        "a record becomes visible only when its head is published"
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
        matches!(err, atune_core::error::Error::Storage(_))
            && msg.contains("short committed metadata"),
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
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end live-NFS proof keeps the lease/fence/contention ordering visible"
)]
fn nfs_real_filesystem_contention() {
    const WORKERS: usize = 6;
    const PER_WORKER: usize = 25;

    let base = PathBuf::from(std::env::var_os("ATUNE_NFS_DIR").expect(
        "ATUNE_NFS_DIR is unset; refusing to report a passing live-NFS test without an NFS scratch path",
    ));
    assert!(
        base.is_absolute(),
        "ATUNE_NFS_DIR must be an absolute scratch path; refusing to call a relative path live-NFS evidence"
    );
    let dir = TempDir::borrowed(base.join(format!("run-{}", std::process::id())));
    let filesystem = require_real_nfs_mount(&dir.path);
    let path = dir.join("study.jsonl");
    // A fresh study for the workers to share.
    {
        let storage = JournalStorage::with_options(&path, quiet_options(0)).unwrap();
        let study = storage
            .create_study(StudyConfig::new("nfs-real").with_seed(1))
            .unwrap();
        assert_eq!(study, StudyId::new(0));
    }

    // Exercise the generation hand-off on the filesystem under test before
    // the broad worker fan-out: plant a fully shaped stale lease, let the
    // public journal opener fence/reclaim it, then model a delayed old Drop
    // against a live successor. The old nonce-specific claim must not remove
    // the successor's non-empty lease directory.
    let lock_path = sibling(&path, ".lock");
    let old_nonce = 9_000_000_000_u64 + u64::from(std::process::id());
    let journal_before_reclaim = std::fs::read(&path).unwrap();
    plant_lease(&lock_path, old_nonce, 700, 1, 0);
    let old_ticket = append_ticket_path(&lock_path, old_nonce);
    // The observer clock is intentionally maximally skewed; reclaim is based
    // on local unchanged-epoch observation, not this shared-clock value.
    let stale_clock = Arc::new(ManualClock::new(u64::MAX));
    let reclaimer = JournalStorage::with_options(
        &path,
        JournalOptions::new()
            .worker(WorkerId::new(701))
            .clock(Arc::clone(&stale_clock) as Arc<dyn Clock>)
            .lock_grace_millis(1_000)
            .lock_timeout_millis(30_000)
            .snapshot_every(None),
    )
    .unwrap();
    assert_eq!(
        reclaimer.study_config(StudyId::new(0)).unwrap().name(),
        "nfs-real"
    );
    drop(reclaimer);
    assert!(
        old_ticket.symlink_metadata().is_err(),
        "stale reclaim must remove the observed generation's append ticket before takeover"
    );
    assert!(
        std::fs::rename(&old_ticket, &path).is_err(),
        "a delayed stale writer must have no ticket pathname left to publish"
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        journal_before_reclaim,
        "stale append-ticket fencing must leave the canonical journal unchanged"
    );

    let successor_nonce = old_nonce + 1;
    plant_lease(&lock_path, successor_nonce, 702, 1, 2_001);
    // The stale predecessor's cleanup is intentionally delayed until after
    // the successor is present. It may remove only its own claim and the
    // non-recursive directory; the successor must remain visible.
    let _ = std::fs::remove_file(lock_path.join(format!("lease-{old_nonce}")));
    let _ = std::fs::remove_dir(&lock_path);
    assert!(
        lock_path.symlink_metadata().is_ok(),
        "a delayed old generation must not unlink a successor lease"
    );
    assert!(
        append_ticket_path(&lock_path, successor_nonce)
            .symlink_metadata()
            .is_ok(),
        "delayed old cleanup must not remove the successor's append ticket"
    );
    remove_planted_lease(&lock_path, successor_nonce);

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
    let mut lock_path = path.as_os_str().to_os_string();
    lock_path.push(".lock");
    let lock_path = PathBuf::from(lock_path);
    drop(storage);
    assert!(
        lock_path.symlink_metadata().is_err(),
        "a normally released lease directory must not remain after the real-filesystem run"
    );
    eprintln!(
        "real-{filesystem} lease contention OK: {WORKERS} workers x {PER_WORKER} trials, all \
         numbers contiguous; stale append publication fenced"
    );
}
