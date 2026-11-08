//! The periodic snapshot side-file: opening a long study without rebuilding
//! all prior domain state.
//!
//! Replay is the read path, and replaying a hundred thousand records to answer
//! "what is the best trial" is a poor trade. A snapshot is the whole replayed
//! state as of op *n*, written next to the journal as `<journal>.snapshot`, so
//! state reconstruction costs *snapshot + the records after it* instead of
//! applying the whole history. The authoritative journal prefix is still
//! scanned for framing and sequence validation before snapshot metadata is
//! trusted.
//!
//! Three properties make it safe to have around:
//!
//! - **It is never authoritative.** The log is. A snapshot that cannot be
//!   read, cannot be parsed, or does not describe *this* journal is ignored
//!   and the journal replays from the start. A parsed snapshot whose state is
//!   semantically inconsistent is rejected as corruption, so it cannot bypass
//!   the same checks used for log replay. Nothing about a study is stored only
//!   here.
//! - **It is written atomically**: to a temporary file in the same directory,
//!   `fsync`ed, then `rename`d over the old one — the rename is atomic on
//!   POSIX filesystems and on NFS. A reader sees the old snapshot or the new
//!   one, never a half-written one. The containing directory is `fsync`ed after
//!   the rename too ([`durable_dir`](super::durable_dir)), which is what makes
//!   the *name* durable and not only the bytes; that call is best-effort here,
//!   because losing a cache to a machine crash costs a replay and nothing more.
//! - **It cannot corrupt the log**, which is a separate file that snapshot
//!   writing only ever reads.
//!
//! Identity is the journal's header line, verbatim, plus the byte offset and
//! op count the snapshot covers and a hash of the journal's stream up to that
//! offset. A snapshot left behind next to a journal that was deleted
//! and recreated is therefore recognised as unrelated. So is one taken from a
//! copy of the journal that went on to diverge, which keeps the header: its
//! records up to the offset hash differently. The hash is FNV-1a, which
//! catches accidents, not forgery. Deleting a journal means deleting its
//! snapshot too; that is documented on [`JournalStorage`](super::JournalStorage).

use super::admission::{self, JournalLimits};
use super::state::StateRepr;
use crate::error::{Error, Result};
use crate::id::WorkerId;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The snapshot format version this build writes.
pub(super) const SNAPSHOT_VERSION: u32 = 8;

/// State documents without value-bearing pruning retain the v7-era format.
pub(super) const DEFAULT_SNAPSHOT_VERSION: u32 = 5;

/// The oldest snapshot format still used. Formats 1-4 carry no
/// [`chain_hash`](Snapshot::chain_hash), so nothing ties their state to this
/// stream; they are ignored, which costs one full replay, and the next
/// snapshot is written at format 5, or 8 for pruned values.
const MIN_SNAPSHOT_VERSION: u32 = 5;

/// A whole replayed state, as of a known position in the log.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Snapshot {
    /// The snapshot format version.
    pub format: u32,
    /// The journal's first line, verbatim: the journal's identity.
    pub journal_header: String,
    /// How many op records are folded into `state`.
    pub ops: u64,
    /// The byte offset just past the last folded record.
    pub byte_offset: u64,
    /// FNV-1a 64 over the journal's virtual stream up to `byte_offset`: its
    /// header line, then every committed record byte before the offset.
    /// Replay resumes from the snapshot only when the journal hashes
    /// the same.
    pub chain_hash: u64,
    /// When the snapshot was written, on the writer's clock.
    pub written_at_millis: u64,
    /// Which worker wrote it.
    pub written_by: WorkerId,
    /// The state itself.
    pub state: StateRepr,
}

/// Version and identity, decoded before interpreting a state document.
#[derive(Deserialize)]
struct SnapshotEnvelope {
    format: u32,
    journal_header: String,
}

/// Refuses this journal's snapshot when its format is newer than this build reads.
///
/// The envelope is inspected before the state grammar is decoded, because a
/// newer grammar may not parse at all and would otherwise be ignored silently.
fn check_envelope_format(bytes: &[u8], journal_header: &str, path: &Path) -> Result<()> {
    match serde_json::from_slice::<SnapshotEnvelope>(bytes) {
        Ok(envelope) if envelope.journal_header == journal_header => {
            super::record::check_format_version(
                envelope.format,
                SNAPSHOT_VERSION,
                "<journal snapshot>",
                &format!("journal snapshot {}", path.display()),
            )
        }
        _ => Ok(()),
    }
}

/// Reads the snapshot at `path`, if there is a usable one.
///
/// A missing, unreadable or unparsable snapshot is `None`, not an error: the
/// log is the truth, and refusing to open a study because an *optimization*
/// went bad would be the wrong trade.
/// Reads the snapshot with finite byte and decoded-collection admission.
///
/// A matching cache with a newer format is a typed incompatibility.
/// Small corrupt or unreadable cache files retain the historical fallback to
/// full journal replay.  A file that exceeds the configured snapshot budget is
/// different: it is a typed refusal, so a forged or unexpectedly large cache
/// cannot be silently hidden by replay.
pub(super) fn load_with_limits(
    path: &Path,
    journal_header: &str,
    limits: JournalLimits,
) -> Result<Option<Snapshot>> {
    limits.validate()?;
    let Ok(mut file) = std::fs::File::open(path) else {
        return Ok(None);
    };
    let Some(bytes) = admitted(admission::read_bytes_limited(
        &mut file,
        limits.snapshot_bytes,
        admission::SNAPSHOT_BYTES_RESOURCE,
    ))?
    else {
        return Ok(None);
    };
    if admitted(admission::check_json_collection_budget(
        &bytes,
        limits.record_entries,
        admission::RECORD_ENTRIES_RESOURCE,
    ))?
    .is_none()
    {
        return Ok(None);
    }
    check_envelope_format(&bytes, journal_header, path)?;
    let Ok(snapshot) = serde_json::from_slice::<Snapshot>(&bytes) else {
        return Ok(None);
    };
    if snapshot.ops > u64::try_from(limits.records).unwrap_or(u64::MAX) {
        return Err(admission::limit_error(
            admission::RECORDS_RESOURCE,
            limits.records,
        ));
    }
    Ok((snapshot.format >= MIN_SNAPSHOT_VERSION
        && snapshot.format <= SNAPSHOT_VERSION
        && snapshot.journal_header == journal_header)
        .then_some(snapshot))
}

/// Writes `snapshot` atomically to `path`.
///
/// # Errors
///
/// [`Error::Storage`] if the temporary file cannot be written, synced or
/// renamed. The caller decides how loud that is; the log is unaffected either
/// way.
/// Writes a snapshot after bounded serialization admission.
pub(super) fn store_with_limits(
    path: &Path,
    snapshot: &Snapshot,
    limits: JournalLimits,
) -> Result<()> {
    limits.validate()?;
    let temp = temp_path(path, snapshot);
    let encoded_len = admission::encoded_json_len(
        snapshot,
        limits.snapshot_bytes,
        admission::SNAPSHOT_BYTES_RESOURCE,
    )?;
    limits.check_snapshot_bytes(encoded_len)?;
    let bytes = admission::encode_json(
        snapshot,
        encoded_len,
        admission::SNAPSHOT_BYTES_RESOURCE,
        limits.snapshot_bytes,
    )?;
    admission::check_json_collection_budget(
        &bytes,
        limits.record_entries,
        admission::RECORD_ENTRIES_RESOURCE,
    )?;

    publish(path, &temp, &bytes)
}

/// Stages `bytes` at `temp`, syncs them, and renames them onto `path`.
fn publish(path: &Path, temp: &Path, bytes: &[u8]) -> Result<()> {
    // `create_new` never opens through an existing name, so a symlink planted
    // at the staging path cannot redirect the write onto its target.
    // An existing entry, a leftover of an interrupted write at this position
    // or a planted link, is unlinked once and the exclusive create retried;
    // unlinking a symlink never touches what it points at, and a directory
    // whose sticky bit protects the entry fails the snapshot instead.
    let create = || {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(temp)
    };
    let mut file = match create() {
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            std::fs::remove_file(temp).and_then(|()| create())
        }
        created => created,
    }
    .map_err(|err| Error::Storage(format!("journal snapshot {}: {err}", temp.display())))?;
    let write = |file: &mut std::fs::File| -> std::io::Result<()> {
        file.write_all(bytes)?;
        // Durable *before* the rename, so the rename can never publish a file
        // whose contents are still in flight.
        file.sync_all()
    };
    let written = write(&mut file);
    drop(file);
    if let Err(err) = written {
        let _ = std::fs::remove_file(temp);
        return Err(Error::Storage(format!(
            "journal snapshot {}: {err}",
            temp.display()
        )));
    }
    std::fs::rename(temp, path).map_err(|err| {
        let _ = std::fs::remove_file(temp);
        Error::Storage(format!(
            "journal snapshot {}: publishing: {err}",
            path.display()
        ))
    })?;
    // Makes the *name* durable, not only the bytes behind it. Ignored rather
    // than propagated: a snapshot is a cache over a journal whose records were
    // each synced on their own, so a publication lost to a machine crash costs
    // one full replay and nothing else. Failing the caller's mutation over a
    // slow cache would be the worse trade. See `super::durable_dir`.
    let _ = super::durable_dir::sync_containing_dir(path);
    Ok(())
}

/// A cache read's outcome: a resource limit stays a typed refusal, any other
/// failure is a cache miss that falls back to full replay.
fn admitted<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if is_resource_limit(&error) => Err(error),
        Err(_) => Ok(None),
    }
}

fn is_resource_limit(error: &Error) -> bool {
    matches!(error, Error::ResourceLimit { .. })
}

/// The temporary file a snapshot is staged in.
///
/// Same directory (so the rename stays within one filesystem) and named after
/// the writer, the position and a nonce drawn for this write. Snapshots run
/// without the append lock and handles share the default worker, so the
/// nonce is what keeps two handles snapshotting one position at once, in one
/// process or several, from unlinking each other's staging file. A
/// name can still be planted, so [`store_with_limits`] creates it
/// exclusively.
fn temp_path(path: &Path, snapshot: &Snapshot) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(
        ".tmp.{}.{}.{}",
        snapshot.written_by.get(),
        snapshot.ops,
        staging_nonce()
    ));
    PathBuf::from(name)
}

#[cfg(all(test, unix))]
std::thread_local! {
    /// The nonce this thread's next snapshot write stages under, so a test
    /// can plant an entry at that name (the Unix symlink test).
    static NEXT_STAGING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Makes this thread's next snapshot write stage under `nonce`.
#[cfg(all(test, unix))]
pub(super) fn stage_next_snapshot_under(nonce: u64) {
    NEXT_STAGING.set(Some(nonce));
}

/// The nonce one snapshot write stages under: the lease's random-seeded
/// source, unique across handles and processes.
fn staging_nonce() -> u64 {
    #[cfg(all(test, unix))]
    if let Some(nonce) = NEXT_STAGING.take() {
        return nonce;
    }
    super::lock::next_nonce()
}
