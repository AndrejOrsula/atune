//! The [`crate::storage::Storage`] backend backed by immutable journal extents. See [`JournalStorage`].
//!
//! # Operating a shared-filesystem journal (the HPC path)
//!
//! *N* workers can tune one study by opening the same file on a shared
//! filesystem. The journal needs no database, server, or coordinator. This
//! section explains how to run it on a cluster and recover when a node dies.
//! Settings are on [`JournalOptions`]. Integration tests live in
//! `crates/atune_core/tests/journal_*.rs`.
//!
//! ## A SLURM array of workers
//!
//! Give every array task the *same* journal path and a *distinct*
//! [`worker`](JournalOptions::worker) id — `SLURM_ARRAY_TASK_ID` is exactly the
//! right value, since two workers that share a journal must not share an id (it
//! is what a stale-lock report, a fail-over decision and
//! [`FrozenTrial::worker`](crate::trial::FrozenTrial::worker) all name):
//!
//! ```text
//! #!/bin/bash
//! #SBATCH --job-name=atune-study
//! #SBATCH --array=0-31            # 32 workers, all on one shared-fs journal
//! #SBATCH --output=/scratch/%x-%a.log
//!
//! # One shared journal on the parallel/NFS filesystem every node mounts.
//! export ATUNE_JOURNAL=/scratch/shared/study.jsonl
//! export ATUNE_WORKER_ID="${SLURM_ARRAY_TASK_ID}"
//!
//! # Each task opens the same file, derives its own worker id, and appends.
//! # Whichever task first finds the file missing creates the study; the rest
//! # replay it and join in. No task is special, and none is a server.
//! # `tune-worker` is your program: it opens ${ATUNE_JOURNAL} with
//! # ${ATUNE_WORKER_ID} as its `JournalOptions::worker` id, and runs the study.
//! srun ./tune-worker
//! ```
//!
//! ## Format compatibility
//!
//! New journals and ordinary compaction use v7. When a terminal retains pruned
//! objective values, one fenced rename upgrades the header and records to v8,
//! leaving the operation prefix unchanged. Existing v8 handles follow
//! the upgrade. V8 readers open and append v7 histories; v7 readers reject v8
//! with [`crate::error::Error::Incompatible`]. Compaction bases retain v8 after
//! the upgrade. Snapshots with pruned values use format 8 rather than format 5.
//! Histories without value-bearing pruning keep their v7 bytes, including
//! snapshots and compaction bases. Journal outbox records retain the trial's
//! objective vector, including non-finite values.
//!
//! ## The durability knob
//!
//! [`Durability`] chooses whether publication also requests a containing-
//! directory sync. Both modes sync the new extent and bounded head before rename;
//! no mode can turn an arbitrary filesystem or NFS mount into power-loss
//! evidence.
//!
//! - [`Durability::Record`] (the default) syncs every extent and head and requests
//!   a sync of the journal's containing directory after the atomic rename.
//!   This is the strongest local request, but the call does not prove that a
//!   particular filesystem or NFS export preserves the name across power loss.
//! - [`Durability::Os`] also syncs every extent and head. A new data file's
//!   directory entries are synced before its first head. It leaves the containing
//!   directory's post-rename durability to filesystem policy. Snapshots have
//!   their own synced, best-effort cache publication in either mode.
//!
//! ## Heartbeats, grace periods and a dead node
//!
//! Workers record [`heartbeat`](crate::storage::Storage::heartbeat)
//! timestamps. In system builds, Journal also renews each live lifecycle lease
//! every second. This renewal interval is independent of the fail-over grace:
//! [`heartbeat_interval_millis`](JournalOptions::heartbeat_interval_millis)
//! defaults to 30 seconds and sets a 60-second grace unless
//! [`stale_after_millis`](JournalOptions::stale_after_millis) overrides it.
//! Journal persists every lease renewal; compaction keeps renewals within its
//! record and byte caps. Scheduling and I/O can delay renewal, so a shorter
//! grace can fail over live work. The one-second cadence is not guaranteed.
//!
//! Fail-over is explicit. [`JournalStorage::fail_over_stale`] keeps its
//! unchanged-lease observations across calls on the same handle. The first
//! call records an observation; a later call fails the lifecycle-managed trial
//! only if the complete observation is unchanged and the grace has elapsed on
//! the caller's monotonic clock. The observation includes the heartbeat
//! timestamp, but it is not compared with the sweeper's clock. Zero grace still
//! requires a second call, but permits it to fail immediately if the lease is
//! unchanged. Only the shared
//! [`fail_over_stale`](crate::storage::fail_over_stale) helper with
//! [`FailoverPolicy::with_exclusive_owner`] can skip that second observation.
//! Exactly one concurrent worker wins. Re-enqueueing the configuration as a
//! fresh trial is controlled by [`requeue_on_failover`](JournalOptions::requeue_on_failover).
//!
//! Two grace periods are deliberately distinct:
//!
//! - the **fail-over** grace above is the minimum interval between unchanged
//!   lease observations before another worker may fail the trial;
//! - the **lock** grace, [`lock_grace_millis`](JournalOptions::lock_grace_millis),
//!   governs a renewable lease — a worker `kill -9`ed while holding the append
//!   lock leaves its owner/epoch behind, and it may be broken only after that
//!   identity/epoch remains unchanged for this local monotonic interval. The
//!   lock wait must be longer than this interval if automatic reclaim is
//!   desired. A successful reclaim is recorded as `Contended`; a terminal
//!   timeout remains `Failed` even though its wait was contended.
//!
//! A pre-lease symlink/file is recognized for diagnostics but is never
//! automatically reclaimed, because it has no renewable epoch that can prove
//! abandonment without trusting a cross-process wall clock. Remove such a
//! legacy lock only through coordinated manual cleanup or a version-consistent
//! migration. For a new lease, a killed worker may leave an unpublished torn
//! extent (ignored because no published head reaches it) and a reclaimable
//! lease directory. A torn committed extent is corruption. The remaining workers keep
//! going once the local observation grace and lock wait permit reclaim; a fresh
//! worker resumes by replay. A worker killed while breaking a stale lease can
//! leave an incomplete `<lock>.revoke-<nonce>-<epoch>` marker, which stops
//! reclaim of that lease: a lock timeout reached after the lease went stale
//! names the marker, and removing it once no worker is still breaking the lock
//! lets reclaim resume.
//! The only other operator action, if the study is otherwise idle, is to let
//! one worker run [`fail_over_stale`](JournalStorage::fail_over_stale) so the
//! dead node's in-flight trials are re-queued rather than left `Running`
//! forever.
//!
//! <a id="the-honest-limits-of-the-nfs-story"></a>
//!
//! ## Check an NFS mount
//!
//! The journal uses a renewable lease directory to coordinate writers. It
//! relies on exclusive creation, atomic same-directory renames, lease fencing
//! and newline framing. Each lease owns its claim, so an old holder cannot
//! release its successor.
//!
//! On each client, point `ATUNE_NFS_DIR` at a scratch directory on the export
//! and run `nfs_real_filesystem_contention` in
//! `crates/atune_core/tests/journal_nfs.rs`. It checks stale-writer fencing
//! and unique, contiguous trial numbers under six local writers. To check
//! contention between clients, overlap their writes to the same journal.
//! Repeat for the NFS versions and export or mount options you use (`sync`,
//! `async`, `actimeo`, `nolock`). If the check fails, use the remote backend or
//! keep the study on one host with `SQLite`.
//!
//! The lease fence is generation-bound: every lease pre-creates a nonce-specific
//! append ticket, and a mutation publishes a bounded head by atomically
//! renaming that ticket over the journal. A stale writer paused after its final
//! identity/epoch check cannot recreate its removed ticket, so its attempted
//! publication fails after takeover instead of poisoning replay.
// Design provenance:
// the storage seam and the trial lifecycle —
// `docs/concepts/storage.md`, `docs/concepts/study-and-trial.md`.

mod admission;
mod durable_dir;
mod extent;
mod group_commit;
mod journal_storage;
mod lock;
mod log;
mod options;
mod record;
mod snapshot;
mod state;

#[cfg(test)]
mod group_tests;
#[cfg(test)]
mod leader_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod value_tests;

pub use crate::storage::FailedOver;
pub use log::Durability;
pub use options::JournalOptions;

pub use journal_storage::JournalStorage;
#[cfg(all(test, unix))]
use journal_storage::{cleanup_import_shadow, create_import_shadow};
use journal_storage::{scan_beside, sibling};
#[cfg(test)]
use options::{DEFAULT_LOCK_GRACE_MILLIS, DEFAULT_LOCK_TIMEOUT_MILLIS};

#[cfg(test)]
#[path = "../../../tests/support/journal.rs"]
pub(crate) mod test_support;
