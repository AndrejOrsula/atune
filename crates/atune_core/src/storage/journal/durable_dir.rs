//! Requesting durable same-directory `rename` metadata.
//!
//! Every atomic publication in this module — the snapshot side-file, the lease
//! directory, the heartbeat and owner sidecars — is the same two steps: write a
//! staged file, `fsync` it, then `rename` it into place. The `fsync` asks the
//! filesystem to persist the staged bytes before publication, and that half
//! was always here.
//!
//! The other half is that the *directory entry* the rename creates is metadata
//! belonging to the containing directory, not to the file, and POSIX does not
//! promise it reaches the disk with the file's contents. `fsync` on the
//! containing directory is the local POSIX request for that metadata. Without
//! that call, a machine that loses power just after a rename can come back up
//! with the file's bytes durable and the name that reaches them gone; the
//! actual guarantee remains filesystem-specific.
//!
//! # Why this is a small correction and not an emergency
//!
//! Both of the things this module protects fail in the safe direction:
//!
//! - A snapshot is a **cache**. Losing it costs a full replay of a journal whose
//!   records were each `fsync`ed on their own, so the study is unchanged and
//!   only the open is slower.
//! - A lease that loses its publication reads as **absent**, which is "free to
//!   claim" — and the worker that had published it is, by construction, the one
//!   the crash just killed.
//!
//! What needed correction was the contract wording rather than the atomic
//! publication protocol: [`Durability::Record`](super::Durability) makes the
//! strongest local directory-sync request, but no arbitrary filesystem or NFS
//! mount turns that request into portable power-loss evidence. The staged image
//! was already synced before publication; this helper covers the directory
//! entry created by the later `rename`.
//!
//! That is also why no caller *fails* on a sync that comes after its rename. The
//! two losses above are the ones this module declines to prevent when it cannot;
//! undoing a completed publication to report them would be strictly worse than
//! either, because a stranded lease or a dropped lock is a real outage now
//! rather than a hypothetical one after a power cut. The positional rule —
//! propagate before a publication, ignore after — is stated on
//! [`sync_containing_dir`].
//!
//! # Portability
//!
//! Opening a directory as a file and syncing it is the Unix idiom and has no
//! Windows equivalent: `CreateFile` on a directory needs a backup-semantics flag
//! that `std` does not expose, and NTFS's own metadata journaling covers the
//! case anyway. The non-Unix build is therefore a documented no-op rather than a
//! best-effort guess that would report a durability it did not obtain.

#[cfg(test)]
use std::cell::Cell;
#[cfg(unix)]
use std::fs::File;
#[cfg(unix)]
use std::io;
use std::path::Path;

#[cfg(test)]
thread_local! {
    static TEST_SYNC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
fn note_test_sync() {
    TEST_SYNC_COUNT.with(|count| count.set(count.get().saturating_add(1)));
}

#[cfg(test)]
pub(super) fn take_test_sync_count() -> usize {
    TEST_SYNC_COUNT.with(Cell::take)
}

/// Requests persistence of the directory entry created by a `rename` into the
/// directory containing `path`, using the local platform's directory-sync
/// semantics.
///
/// A path with no parent (a bare file name, resolved against the process's
/// working directory) syncs `.`, which is that same directory.
///
/// # Errors
///
/// Whatever opening or syncing the directory failed with.
///
/// The rule for handling it is positional, not per-caller: **propagate before a
/// publication, ignore after one.** A sync that precedes the rename is part of
/// preparing something not yet visible, so failing it is a clean abort. A sync
/// that follows the rename cannot un-publish what the rename already did —
/// undoing it would trade a durability this call merely failed to *improve* for
/// a real, immediate loss (a stranded lease, a dropped lock, a mutation refused
/// over its cache). Both losses it declines to prevent fail in the safe
/// direction; the undo would not.
#[cfg(unix)]
pub(super) fn sync_containing_dir(path: &Path) -> io::Result<()> {
    #[cfg(test)]
    note_test_sync();
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    // Read-only is the right mode: a directory cannot be opened for writing, and
    // `fsync` on a read-only descriptor is what flushes its metadata.
    File::open(parent.unwrap_or_else(|| Path::new(".")))?.sync_all()
}

/// The non-Unix no-op. See the module documentation for why it is one.
#[cfg(not(unix))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the signature is the Unix one, which can fail"
)]
pub(super) fn sync_containing_dir(_path: &Path) -> std::io::Result<()> {
    #[cfg(test)]
    note_test_sync();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::sync_containing_dir;
    use std::fs;
    use std::path::Path;

    #[test]
    fn syncing_the_directory_of_a_published_file_succeeds() {
        let dir = super::super::tests::temp_dir("durable-dir-publish");
        let staged = dir.path().join("staged");
        let published = dir.path().join("published");
        fs::write(&staged, b"bytes").unwrap();
        fs::rename(&staged, &published).unwrap();
        sync_containing_dir(&published).expect("a real directory syncs");
    }

    #[test]
    fn a_bare_file_name_syncs_the_working_directory_rather_than_failing() {
        // The `parent()` of a bare name is `Some("")`, which is not openable.
        // Falling through to `.` is what keeps that a success rather than an
        // `ENOENT` on a path the caller never named.
        sync_containing_dir(Path::new("bare-name")).expect("`.` syncs");
    }

    // `sync_containing_dir` is a documented no-op on non-Unix platforms.
    #[cfg(unix)]
    #[test]
    fn syncing_a_directory_that_does_not_exist_reports_it() {
        let dir = super::super::tests::temp_dir("durable-dir-absent");
        let absent = dir.path().join("absent").join("file");
        // Fail-closed: a caller that propagates this learns its publication is
        // not durable, rather than being told it is.
        sync_containing_dir(&absent)
            .expect_err("a missing directory cannot be synced, and says so");
    }
}
