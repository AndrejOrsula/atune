//! The advisory append lock — the only thing that serialises writers.
//!
//! # Why not `flock`/`fcntl`
//!
//! The journal's headline use is a SLURM array of workers against one file on
//! a shared filesystem. POSIX record locks
//! are exactly what one should not rely on there: `fcntl` locks over NFS need
//! a working `rpc.lockd`/NLM (or `NFSv4` state) on both ends, silently degrade
//! to no-ops on some exports, are lost across a server reboot, and `flock` is
//! emulated locally — that is, *not shared* — on several implementations.
//! Depending on them would make correctness a property of the site's mount
//! options.
//!
//! # What is used instead
//!
//! An **exclusive-create lock file** next to the journal, which is the one
//! primitive every NFS version guarantees:
//!
//! - on Unix the lock is a **symlink** whose *target string* carries the
//!   owner. `symlink(2)` is atomic and does not depend on `O_EXCL`
//!   emulation — the classic NFS-safe mutual exclusion — and creating it
//!   costs one round trip with no separate write to make durable.
//! - elsewhere it is a file created with `O_CREAT|O_EXCL` whose contents
//!   carry the same owner string.
//!
//! Either way the lock is *advisory*: it only excludes other `atune` writers.
//! Nothing stops `echo >> study.jsonl`, and nothing is meant to.
//!
//! # Stale locks
//!
//! A worker that is `kill -9`ed while holding the lock leaves it behind. The
//! owner string carries the acquisition timestamp — taken from the injected
//! [`Clock`](crate::clock::Clock), so every worker on the shared filesystem
//! compares against the same wall clock — and any worker may break a lock that
//! is older than the configured grace period. Breaking is
//! **check-then-remove**: the breaker re-reads the owner string and removes
//! the lock only if it is still the one it judged stale, so it cannot delete a
//! fresh lock that appeared in between. That leaves one honest residual race —
//! two workers judging the same lock stale in the same instant — which the
//! exclusive create then resolves: only one of them wins the re-acquisition.
//!
//! The wait *timeout*, unlike the staleness grace period, is measured with
//! [`Instant`](std::time::Instant): it is a local duration, not a value shared
//! between processes, and measuring it with a caller-supplied clock would let
//! a frozen test clock hang a worker forever.

use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::id::WorkerId;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How long to sleep between attempts, at most.
const MAX_BACKOFF: Duration = Duration::from_millis(25);

/// The first sleep between attempts.
const MIN_BACKOFF: Duration = Duration::from_micros(200);

/// An acquired lock. Dropping it releases the lock.
///
/// Best-effort on drop: if the removal fails (the filesystem went away, or
/// somebody already broke the lock as stale) there is nothing useful left to
/// do, and panicking in a destructor is not an option.
#[derive(Debug)]
pub(super) struct FileLock {
    /// The lock path, held so `Drop` can remove it.
    path: PathBuf,
}

impl Drop for FileLock {
    fn drop(&mut self) {
        // `remove_file` removes the symlink itself, not its (never created)
        // target, which is exactly what is wanted.
        let _ = std::fs::remove_file(&self.path);
    }
}

impl FileLock {
    /// Acquires the lock, waiting for at most `timeout_millis`.
    ///
    /// `clock` is read on every attempt: the stamp written into the lock is
    /// the moment it was *acquired*, not the moment the wait began, so a
    /// worker that waited a long time does not start out looking stale.
    /// `grace_millis` is how old a lock has to be before it may be broken.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the lock cannot be created for any reason other
    /// than "somebody else holds it", or if the timeout expires — the second
    /// case names the current owner, because "who is holding the journal" is
    /// the first thing an operator asks.
    pub(super) fn acquire(
        path: &Path,
        worker: WorkerId,
        clock: &dyn Clock,
        grace_millis: u64,
        timeout_millis: u64,
    ) -> Result<Self> {
        let started = Instant::now();
        let timeout = Duration::from_millis(timeout_millis);
        let mut backoff = MIN_BACKOFF;

        loop {
            let now_millis = clock.now_millis();
            let owner = Owner {
                worker,
                at_millis: now_millis,
            };
            match create(path, &owner.encode()) {
                Ok(()) => {
                    return Ok(Self {
                        path: path.to_path_buf(),
                    });
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
                Err(err) => {
                    return Err(Error::Storage(format!(
                        "journal lock {}: {err}",
                        path.display()
                    )));
                }
            }

            // Somebody holds it. Is it a corpse?
            if let Some(held) = read_owner(path)
                && now_millis.saturating_sub(held.at_millis) > grace_millis
            {
                break_stale(path, &held);
                continue;
            }

            if started.elapsed() >= timeout {
                let held = read_owner(path)
                    .map_or_else(|| "an unreadable owner".to_owned(), Owner::describe);
                return Err(Error::Storage(format!(
                    "journal lock {} is held by {held}: timed out after {timeout_millis} ms",
                    path.display()
                )));
            }

            std::thread::sleep(backoff);
            backoff = (backoff * 2).min(MAX_BACKOFF);
        }
    }
}

/// Who holds a lock, and since when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Owner {
    /// The holding worker.
    worker: WorkerId,
    /// When it acquired the lock, on the shared clock.
    at_millis: u64,
}

impl Owner {
    /// The owner string stored in (or as) the lock.
    fn encode(self) -> String {
        format!(
            "atune-journal-lock worker={} at={}",
            self.worker.get(),
            self.at_millis
        )
    }

    /// Parses an owner string, tolerating anything unexpected.
    fn decode(text: &str) -> Option<Self> {
        let mut worker = None;
        let mut at_millis = None;
        for field in text.split_whitespace() {
            if let Some(value) = field.strip_prefix("worker=") {
                worker = value.parse().ok();
            } else if let Some(value) = field.strip_prefix("at=") {
                at_millis = value.parse().ok();
            }
        }
        Some(Self {
            worker: WorkerId::new(worker?),
            at_millis: at_millis?,
        })
    }

    /// A human-readable form for error messages.
    fn describe(self) -> String {
        format!("{} since {} ms", self.worker, self.at_millis)
    }
}

/// Creates the lock exclusively, or reports [`ErrorKind::AlreadyExists`].
#[cfg(unix)]
fn create(path: &Path, owner: &str) -> std::io::Result<()> {
    // One atomic call, and the payload rides in the target string: no second
    // write to order, nothing half-written to observe.
    std::os::unix::fs::symlink(owner, path)
}

/// Creates the lock exclusively, or reports [`ErrorKind::AlreadyExists`].
#[cfg(not(unix))]
fn create(path: &Path, owner: &str) -> std::io::Result<()> {
    use std::io::Write as _;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(owner.as_bytes())?;
    file.sync_data()
}

/// Reads the owner of a held lock, if it can be read at all.
#[cfg(unix)]
fn read_owner(path: &Path) -> Option<Owner> {
    let target = std::fs::read_link(path).ok()?;
    Owner::decode(&target.to_string_lossy())
}

/// Reads the owner of a held lock, if it can be read at all.
#[cfg(not(unix))]
fn read_owner(path: &Path) -> Option<Owner> {
    let contents = std::fs::read_to_string(path).ok()?;
    Owner::decode(&contents)
}

/// Removes `path` if it still belongs to `held`.
///
/// Best effort in both directions: a lock that changed hands in the meantime
/// is left alone, and a removal that fails simply means the next attempt tries
/// again.
fn break_stale(path: &Path, held: &Owner) {
    if read_owner(path).as_ref() == Some(held) {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests may panic")]
mod tests {
    use super::{FileLock, Owner};
    use crate::id::WorkerId;

    #[test]
    fn owner_strings_round_trip() {
        let owner = Owner {
            worker: WorkerId::new(7),
            at_millis: 1_234,
        };
        assert_eq!(Owner::decode(&owner.encode()), Some(owner));
        assert_eq!(Owner::decode("garbage"), None);
        assert_eq!(
            Owner::decode("worker=1"),
            None,
            "a partial owner is not one"
        );
        assert!(owner.describe().contains("worker#7"));
    }

    #[test]
    fn a_held_lock_blocks_and_a_stale_one_is_broken() {
        use crate::clock::ManualClock;

        let dir = super::super::tests::temp_dir("lock");
        let path = dir.path().join("study.jsonl.lock");
        let clock = ManualClock::new(1_000);

        let held = FileLock::acquire(&path, WorkerId::new(1), &clock, 60_000, 5).unwrap();
        // Same clock reading, so the lock is nowhere near stale: the second
        // acquisition must time out rather than steal it.
        let err = FileLock::acquire(&path, WorkerId::new(2), &clock, 60_000, 5).unwrap_err();
        assert!(err.to_string().contains("worker#1"), "{err}");

        // Far enough in the future, the same lock is a corpse and is broken.
        clock.set(1_000_000);
        let stolen = FileLock::acquire(&path, WorkerId::new(2), &clock, 60_000, 5).unwrap();
        // `held` is now a lock the holder no longer owns; dropping it is the
        // documented residual of breaking, and it must not panic.
        drop(held);
        drop(stolen);
        assert!(
            path.symlink_metadata().is_err(),
            "releasing the lock must remove it"
        );
    }
}
