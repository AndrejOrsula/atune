//! The journal [`crate::storage::Storage`] backend — immutable extents, no server. See [`JournalStorage`].
//!
//! # Operating a shared-filesystem journal (the HPC path)
//!
//! The journal exists so that *N* workers can tune one study by pointing at one
//! file on a shared filesystem, with no database, no server and no coordinator
//! This section is the operator's guide to
//! running that on a cluster and recovering it when a node dies. The knobs it
//! refers to are all on [`JournalOptions`]; the failure behaviour it describes
//! is proven by the integration tests in `crates/atune_core/tests/journal_*.rs`.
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
//! There is no ordering requirement between tasks and no separate "create the
//! study" step to run first: study and trial creation are ordinary appends
//! serialised by the lock, so the first worker to reach an empty path writes the
//! header and the `create-study` record, and every other worker replays it.
//!
//! ## Format compatibility
//!
//! New journals and ordinary compaction use v7. The first terminal that
//! retains pruned objective values publishes a v8 header and its records in
//! one fenced rename. That one-time upgrade reframes the unchanged
//! operation prefix; existing v8-capable handles follow the version change.
//! v8 readers still open and append v7 histories; v7 readers reject a v8
//! header with [`crate::error::Error::Incompatible`]. Compaction bases keep
//! v8, and snapshots containing pruned values use snapshot format 8 instead
//! of the legacy format 5. Journal-only outbox encoding retains the same
//! objective vector as the trial, including non-finite values. Histories
//! without value-bearing pruning retain their v7 bytes, including snapshots
//! and compaction bases.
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
//! A running worker records a [`heartbeat`](crate::storage::Storage::heartbeat) periodically.
//! A live lifecycle trial using Journal has its owner lease renewed
//! independently every one second by the system build. This is not the Journal
//! policy cadence: the default
//! [`heartbeat_interval_millis`](JournalOptions::heartbeat_interval_millis)
//! is 30 seconds and supplies a 60-second stale-trial grace (twice the
//! interval), unless [`stale_after_millis`](JournalOptions::stale_after_millis)
//! overrides it. Journal persists each lifecycle renewal; it does not coalesce
//! them, and compaction (see [`JournalStorage`]) keeps the persisted renewals
//! within the record and byte caps. An explicit grace shorter than the one-second renewal cadence, or
//! without margin for scheduling and storage I/O, can fail over a live trial.
//! The cadence is not a timing guarantee, and other lifecycle backends need
//! not share Journal's behavior or timing.
//! When a node is preempted, hits its wall-clock limit or is `kill -9`ed, its
//! trials stop beating. Any surviving worker calls
//! [`fail_over_stale`](JournalStorage::fail_over_stale), which fails over every
//! `Running` trial whose last heartbeat is older than the grace period — by
//! default twice [`heartbeat_interval_millis`](JournalOptions::heartbeat_interval_millis),
//! or the explicit [`stale_after_millis`](JournalOptions::stale_after_millis) —
//! and, if [`requeue_on_failover`](JournalOptions::requeue_on_failover) is on,
//! re-enqueues the failed configuration as a fresh trial so it is still
//! evaluated. Exactly one worker wins each fail-over; the rest see the trial as
//! already finished and move on.
//!
//! Two grace periods are deliberately distinct:
//!
//! - the **fail-over** grace above governs a stale *trial* — how long a silent
//!   heartbeat is tolerated before another worker takes the trial over;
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
//! ## The honest limits of the NFS story
//!
//! The lock is a renewable owner/nonce/epoch lease directory rather than
//! `flock`/`fcntl`, precisely because POSIX record locks are unreliable over
//! NFS (they need a working `rpc.lockd`/NLM, silently degrade to no-ops on some
//! exports, and are lost across a server reboot). A fully initialized lease
//! candidate is published by atomic `rename`; its nonce-specific claim and the
//! non-recursive release protocol prevent a delayed predecessor from unlinking
//! a successor. The correctness of a multi-worker journal therefore rests on
//! exclusive creation, atomic rename within one directory, lease fencing and
//! newline-framing, and on atomic same-directory replacement rather than
//! reliance on append being atomic.
//!
//! What this crate's tests cannot establish is that a *particular* server and
//! mount actually deliver those guarantees: `sync` vs `async` exports, the
//! `actimeo` attribute-cache window, `nolock`, and `NFSv3` vs `NFSv4` all change the
//! picture, and no in-process test stands in for them. Before trusting a new
//! shared filesystem, run the multi-process contention check against a scratch
//! directory on it — see `nfs_real_filesystem_contention` in
//! `crates/atune_core/tests/journal_nfs.rs`, driven by the `ATUNE_NFS_DIR`
//! environment variable. If that passes, the journal's assumptions hold on your
//! mount; if it does not, prefer a single-host backend (sqlite) or the
//! remote backend over a shared-fs journal there.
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
