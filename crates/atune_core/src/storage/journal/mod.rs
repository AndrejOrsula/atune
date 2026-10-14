//! The journal [`Storage`] backend — immutable extents, no server. See [`JournalStorage`].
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
//! A running worker records a [`heartbeat`](Storage::heartbeat) periodically.
//! A live lifecycle trial using Journal has its owner lease renewed
//! independently every one second by the system build. This is not the Journal
//! policy cadence: the default
//! [`heartbeat_interval_millis`](JournalOptions::heartbeat_interval_millis)
//! is 30 seconds and supplies a 60-second stale-trial grace (twice the
//! interval), unless [`stale_after_millis`](JournalOptions::stale_after_millis)
//! overrides it. Journal persists each lifecycle renewal; it does not coalesce
//! them.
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
//! worker resumes by replay. The only other operator action, if the study is
//! otherwise idle, is to let one worker run
//! [`fail_over_stale`](JournalStorage::fail_over_stale) so the dead node's
//! in-flight trials are re-queued rather than left `Running` forever.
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
mod lock;
mod log;
mod record;
mod snapshot;
mod state;

#[cfg(test)]
mod tests;

pub use log::Durability;

use self::admission::{
    DEFAULT_MAX_JOURNAL_BYTES, DEFAULT_MAX_RECORD_BYTES, DEFAULT_MAX_RECORD_ENTRIES,
    DEFAULT_MAX_RECORDS, DEFAULT_MAX_SNAPSHOT_BYTES, JournalLimits,
};

use self::lock::FileLock;
use self::log::Log;
use self::record::{Op, OpRecord};
use self::state::JournalState;
use crate::attrs::UserAttrs;
use crate::clock::{Clock, SystemClock};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::space::{Distribution, ParamValue};
use crate::storage::lifecycle::{
    AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, LeaseObservation,
    RenewRequest, ReservationOutcome, TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use crate::storage::{
    AtomicImportStorage, Cursor, FailoverPolicy, FinalizationAcquireRequest, FinalizationIntent,
    FinalizationObservation, FinalizationToken, FinalizedStateRequest, ImportBatch,
    ImportBatchResult, OutboxAdvanceRequest, OutboxEffectCompletion, OutboxEffectKey, OutboxKey,
    OutboxPhase, ReplacementOutcome, Scope, StateBlob, Storage, StudyCatalog, StudyCreateOutcome,
    StudyLoadOutcome, StudySummary, apply_import_batch,
};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, MutexGuard};

pub use crate::storage::FailedOver;

/// How many ops between automatic snapshots, unless configured otherwise.
const DEFAULT_SNAPSHOT_EVERY: u64 = 1_024;

/// How long a worker waits for the append lock before giving up. This exceeds
/// the default lease grace so one acquire call can reach reclaim proof.
const DEFAULT_LOCK_TIMEOUT_MILLIS: u64 = 120_000;

/// How long an unchanged owner identity/epoch must be observed before a new
/// lease may be broken.
const DEFAULT_LOCK_GRACE_MILLIS: u64 = 60_000;

/// The interval a worker is assumed to heartbeat at.
const DEFAULT_HEARTBEAT_INTERVAL_MILLIS: u64 = 30_000;

/// Process-local suffix source for private whole-import shadow journals.
static NEXT_IMPORT_SHADOW: AtomicU64 = AtomicU64::new(1);

/// Everything a [`JournalStorage`] can be tuned with.
///
/// Every knob has a default that is right for the headline case — a handful of
/// workers on a shared filesystem — and every one of them is stated here
/// rather than hidden in the implementation.
///
/// ```
/// use atune_core::storage::{Durability, JournalOptions};
/// use atune_core::id::WorkerId;
///
/// // A SLURM array task: identify yourself and choose the durability policy
/// // explicitly for the workload's crash-recovery requirements.
/// let options = JournalOptions::new()
///     .worker(WorkerId::new(7))
///     .durability(Durability::Os)
///     .snapshot_every(Some(4_096));
/// ```
#[derive(Debug, Clone)]
pub struct JournalOptions {
    /// This handle's worker identity, stamped onto every record it writes.
    worker: WorkerId,
    /// The clock every timestamp and every lock stamp comes from.
    clock: Arc<dyn Clock>,
    /// Whether publication requests a containing-directory sync in addition
    /// to the complete staged-image sync used by both modes.
    durability: Durability,
    /// Ops between automatic snapshots; `None` disables them.
    snapshot_every: Option<u64>,
    /// How long to wait for the append lock.
    lock_timeout_millis: u64,
    /// How long an unchanged new-lease owner identity/epoch must be observed
    /// before it may be broken.
    lock_grace_millis: u64,
    /// The heartbeat interval fail-over's default grace period is derived from.
    heartbeat_interval_millis: u64,
    /// Overrides the derived fail-over grace period.
    stale_after_millis: Option<u64>,
    /// Whether fail-over re-enqueues the trial it failed.
    requeue_on_failover: bool,
    /// Maximum encoded bytes in one JSONL header or operation line.
    max_record_bytes: usize,
    /// Maximum encoded bytes in the virtual header-and-operation stream.
    max_journal_bytes: usize,
    /// Maximum encoded bytes in the snapshot side file.
    max_snapshot_bytes: usize,
    /// Maximum decoded operation records and snapshot collection entries.
    max_records: usize,
    /// Maximum decoded JSON array/map entries in one header or operation line.
    max_record_entries: usize,
}

impl Default for JournalOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl JournalOptions {
    /// The defaults: worker `0`, the system clock, a synced staged image per
    /// record,
    /// a snapshot every 1024 ops, a 120 s lock wait, a 60 s local lease
    /// observation grace, a 30 s heartbeat interval and no re-enqueue on
    /// fail-over.
    #[must_use]
    pub fn new() -> Self {
        Self {
            worker: WorkerId::new(0),
            clock: Arc::new(SystemClock::new()),
            durability: Durability::default(),
            snapshot_every: Some(DEFAULT_SNAPSHOT_EVERY),
            lock_timeout_millis: DEFAULT_LOCK_TIMEOUT_MILLIS,
            lock_grace_millis: DEFAULT_LOCK_GRACE_MILLIS,
            heartbeat_interval_millis: DEFAULT_HEARTBEAT_INTERVAL_MILLIS,
            stale_after_millis: None,
            requeue_on_failover: false,
            max_record_bytes: DEFAULT_MAX_RECORD_BYTES,
            max_journal_bytes: DEFAULT_MAX_JOURNAL_BYTES,
            max_snapshot_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
            max_records: DEFAULT_MAX_RECORDS,
            max_record_entries: DEFAULT_MAX_RECORD_ENTRIES,
        }
    }

    /// Names this handle among the study's workers.
    ///
    /// Two workers sharing a journal **must not** share an id: the id is what
    /// a stale-lock report, a fail-over decision and
    /// [`FrozenTrial::worker`](crate::trial::FrozenTrial::worker) all name. In
    /// a SLURM array, `SLURM_ARRAY_TASK_ID` is exactly the right value.
    #[must_use]
    pub const fn worker(mut self, worker: WorkerId) -> Self {
        self.worker = worker;
        self
    }

    /// Uses `clock` for record timestamps and diagnostic lock stamps. Lease
    /// reclaim and trial failover do not compare this clock across processes.
    ///
    /// Clocks need not agree for fencing correctness. Skew still appears in
    /// human-facing record chronology, so the system clock remains the
    /// operational default while tests may inject a deterministic clock.
    #[must_use]
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Chooses whether publication also requests a containing-directory sync.
    #[must_use]
    pub const fn durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }

    /// Snapshots every `n` ops; `None` never snapshots automatically.
    #[must_use]
    pub const fn snapshot_every(mut self, n: Option<u64>) -> Self {
        self.snapshot_every = n;
        self
    }

    /// How long a worker waits for the append lock before reporting failure.
    /// If this is shorter than [`lock_grace_millis`](Self::lock_grace_millis),
    /// an abandoned new lease may time out rather than reach reclaim proof.
    #[must_use]
    pub const fn lock_timeout_millis(mut self, millis: u64) -> Self {
        self.lock_timeout_millis = millis;
        self
    }

    /// How long an unchanged new-lease owner identity/epoch must be observed
    /// locally before another worker may break it. Legacy symlink/file locks
    /// are never auto-reclaimed. A value of zero deliberately permits reclaim
    /// after one complete owner observation; use it only for an explicit
    /// immediate-reclaim policy.
    ///
    /// It bounds how long a `kill -9`ed worker can block the study. Choose it
    /// from the deployment's reclaim policy; this API makes no universal
    /// filesystem-latency or throughput claim.
    #[must_use]
    pub const fn lock_grace_millis(mut self, millis: u64) -> Self {
        self.lock_grace_millis = millis;
        self
    }

    /// The interval workers heartbeat at.
    ///
    /// Fail-over's grace period is twice this unless
    /// [`stale_after_millis`](Self::stale_after_millis) overrides it.
    #[must_use]
    pub const fn heartbeat_interval_millis(mut self, millis: u64) -> Self {
        self.heartbeat_interval_millis = millis;
        self
    }

    /// Overrides the fail-over grace period derived from the heartbeat interval.
    #[must_use]
    pub const fn stale_after_millis(mut self, millis: Option<u64>) -> Self {
        self.stale_after_millis = millis;
        self
    }

    /// Whether [`JournalStorage::fail_over_stale`] re-enqueues what it fails.
    #[must_use]
    pub const fn requeue_on_failover(mut self, requeue: bool) -> Self {
        self.requeue_on_failover = requeue;
        self
    }

    /// Caps one encoded JSONL header or operation line, including its newline.
    ///
    /// The value must be positive and finite when the options are used to open
    /// a journal; `usize::MAX` is not an unlimited sentinel.
    #[must_use]
    pub const fn max_record_bytes(mut self, bytes: usize) -> Self {
        self.max_record_bytes = bytes;
        self
    }

    /// Alias for [`Self::max_record_bytes`].
    #[must_use]
    pub const fn with_max_record_bytes(self, bytes: usize) -> Self {
        self.max_record_bytes(bytes)
    }

    /// Caps decoded JSON array/map entries in one JSONL header or operation
    /// line, including fixed envelope fields.
    #[must_use]
    pub const fn max_record_entries(mut self, entries: usize) -> Self {
        self.max_record_entries = entries;
        self
    }

    /// Alias for [`Self::max_record_entries`].
    #[must_use]
    pub const fn with_max_record_entries(self, entries: usize) -> Self {
        self.max_record_entries(entries)
    }

    /// Caps the virtual header-and-operation stream after one publication.
    #[must_use]
    pub const fn max_journal_bytes(mut self, bytes: usize) -> Self {
        self.max_journal_bytes = bytes;
        self
    }

    /// Alias for [`Self::max_journal_bytes`].
    #[must_use]
    pub const fn with_max_journal_bytes(self, bytes: usize) -> Self {
        self.max_journal_bytes(bytes)
    }

    /// Caps the encoded snapshot side file.
    #[must_use]
    pub const fn max_snapshot_bytes(mut self, bytes: usize) -> Self {
        self.max_snapshot_bytes = bytes;
        self
    }

    /// Alias for [`Self::max_snapshot_bytes`].
    #[must_use]
    pub const fn with_max_snapshot_bytes(self, bytes: usize) -> Self {
        self.max_snapshot_bytes(bytes)
    }

    /// Caps decoded Journal operation records and snapshot collection entries.
    #[must_use]
    pub const fn max_records(mut self, records: usize) -> Self {
        self.max_records = records;
        self
    }

    /// Alias for [`Self::max_records`].
    #[must_use]
    pub const fn with_max_records(self, records: usize) -> Self {
        self.max_records(records)
    }

    /// Returns this handle's finite admission limits.
    fn limits(&self) -> JournalLimits {
        JournalLimits {
            record_bytes: self.max_record_bytes,
            journal_bytes: self.max_journal_bytes,
            snapshot_bytes: self.max_snapshot_bytes,
            records: self.max_records,
            record_entries: self.max_record_entries,
        }
    }

    /// Validates all finite input and image limits before touching the path.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`](crate::error::Error::ResourceLimit)
    /// when a limit is zero or cannot be incremented for bounded admission.
    pub fn validate(&self) -> Result<()> {
        self.limits().validate()
    }

    /// How long a trial's heartbeat may be silent before it is stale.
    #[must_use]
    fn grace_millis(&self) -> u64 {
        self.stale_after_millis
            .unwrap_or_else(|| self.heartbeat_interval_millis.saturating_mul(2))
    }
}

/// The state one journal keeps in memory.
#[derive(Debug)]
struct Inner {
    /// The file and the replay position.
    log: Log,
    /// The replayed state.
    state: JournalState,
    /// The op count the last successful snapshot covered.
    snapshot_ops: u64,
}

/// A resumable study shared between processes without a server.
///
/// Journal v6 stores a versioned header and bounded head at `<path>`. Operations
/// retain their JSON Lines encoding in immutable, checksummed extents under
/// `<path>.d/`. Each extent names its predecessor; the head names the committed
/// tip and records total operation count and logical bytes. Readers apply only
/// extents reachable from that head, walking backward to their previously
/// applied tip and then replaying forward.
///
/// Each writer instance owns one exclusively created append-only data file,
/// protected by the handle's in-process mutex. A mutation writes one extent
/// plus a bounded head, independent of history length. Failed or uncertain
/// appends seal that file; later writes use a new file and never repair bytes.
/// The renewable lease serializes writers, and its generation-bound ticket
/// rename fences publication after takeover.
///
/// Writable v1-v5 journals migrate once under the lease. Stop all older
/// handles before upgrading writers. Read-only legacy opens keep the original
/// format. Snapshots and cursors retain virtual record-stream offsets and
/// sequence semantics. Compaction and garbage collection are not implemented.
///
/// # Files
///
/// | Path | What |
/// |---|---|
/// | `<path>` | authoritative header and bounded head |
/// | `<path>.d/` | immutable extents in per-writer append-only files |
/// | `<path>.lock` | renewable append-lease directory |
/// | `<path>.lock.append-<generation>` | ephemeral generation-bound head ticket |
/// | `<path>.snapshot` | optional replayed-state cache |
///
/// Deleting a study requires deleting its head, data directory, and sidecars
/// after all handles have stopped. Unreferenced extents are ignored, including
/// torn tails beyond the published tip. Missing, short, or corrupt committed
/// extents are hard errors.
///
/// # Durability
///
/// Both settings sync extent data and the staged head before publication. A
/// new file's first referencing head also waits for data-directory and parent-
/// directory syncs. [`Durability::Record`] requests another parent-directory
/// sync after the rename; [`Durability::Os`] leaves that publication metadata
/// durability to the operating system. Readers see either complete head.
/// Snapshots retain atomic synced publication. These requests do not establish
/// a power-loss guarantee on an arbitrary filesystem or NFS mount.
/// `journal_bytes_staged` counts extent plus head bytes, while
/// `journal_canonical_size` measures the bounded canonical file.
///
/// # Concurrency
///
/// Threads of one process share one journal handle and are serialised by an
/// in-process mutex; separate processes are serialised by the lock file. Reads
/// take the in-process mutex but never the file lock: they catch up on the
/// tail they have not read yet, which is how a worker learns what the other
/// workers did. (Because a write holds the mutex across acquiring the file
/// lock, an in-process read can wait behind a concurrent writer — up to that
/// writer's lock-acquisition time — but it never contends for the file lock
/// itself.) A [`Cursor`] is therefore
/// durable and portable — it is a study-local sequence number derived from the
/// log, identical in every process that replays the same file, not a memory
/// offset that resets when a worker restarts.
///
/// ```
/// use atune_core::prelude::*;
/// use atune_core::storage::JournalStorage;
///
/// let dir = std::env::temp_dir().join("atune-journal-doc-basic");
/// std::fs::create_dir_all(&dir).expect("create the study directory");
/// let path = dir.join("study.jsonl");
/// # let _ = std::fs::remove_file(&path);
/// # let _ = std::fs::remove_file(dir.join("study.jsonl.snapshot"));
///
/// let storage = JournalStorage::open(&path)?;
/// let study = storage.create_study(StudyConfig::new("demo").with_seed(7))?;
/// let trial = storage.create_trial(study, None)?;
/// storage.try_transition(trial.id, TrialState::Waiting, TrialState::Running)?;
/// storage.set_values(trial.id, &[0.25])?;
/// storage.try_transition(trial.id, TrialState::Running, TrialState::Complete)?;
/// drop(storage);
///
/// // A second process — here, a second handle — resumes by replaying.
/// let resumed = JournalStorage::open(&path)?;
/// assert_eq!(resumed.get_trial(trial.id)?.objective_value(), Some(&[0.25][..]));
/// assert_eq!(resumed.study_config(study)?.seed(), 7);
/// # let _ = std::fs::remove_dir_all(&dir);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug)]
pub struct JournalStorage {
    /// Absolute source and sidecar provenance captured before opening.
    backing_paths: Vec<PathBuf>,
    /// The log path.
    path: PathBuf,
    /// `<path>.lock`.
    lock_path: PathBuf,
    /// `<path>.snapshot`.
    snapshot_path: PathBuf,
    /// Whether this handle may persist mutations.
    writable: bool,
    /// The tuning knobs, including the clock and this handle's worker id.
    options: JournalOptions,
    /// Cross-sweep unchanged-observation proof state for trial failover.
    failover_policy: FailoverPolicy,
    /// Everything mutable.
    inner: Mutex<Inner>,
}

impl JournalStorage {
    /// Opens (creating if necessary) the journal at `path`, with the defaults.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file cannot be created or read, if it is not
    /// a journal, or if it is corrupt in a way replay cannot explain (a gap in the record
    /// sequence, an identity that does not match the one replay derives). A
    /// torn legacy final record or unpublished v6 extent is ignored. A torn
    /// committed extent is corruption. [`Error::Incompatible`] is returned for
    /// a newer journal format. [`Error::ResourceLimit`]
    /// is returned when the finite byte, operation, snapshot, or record-entry
    /// limits are exceeded.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::with_options(path, JournalOptions::new())
    }

    /// Opens the journal at `path` with `options`.
    ///
    /// # Errors
    ///
    /// As [`open`](Self::open).
    pub fn with_options(path: impl AsRef<Path>, options: JournalOptions) -> Result<Self> {
        options.validate()?;
        let path = path.as_ref().to_path_buf();
        let backing_paths = journal_backing_paths(&path)?;
        let resolved = resolve_journal_symlink(&path)?;
        let lock_path = sibling(&resolved, ".lock");
        let snapshot_path = sibling(&resolved, ".snapshot");
        let now = options.clock.now_millis();

        // Creating the file and writing its header is two steps, so it happens
        // under the lock: two workers starting at once must not produce two
        // headers.
        let lock = FileLock::acquire(
            &lock_path,
            options.worker,
            &options.clock,
            options.lock_grace_millis,
            options.lock_timeout_millis,
        )?;
        let inner = Self::replay(&resolved, &snapshot_path, &options, now, &lock)?;
        drop(lock);

        let failover_policy = FailoverPolicy::new(options.grace_millis(), options.worker)
            .with_requeue(options.requeue_on_failover);
        Ok(Self {
            backing_paths,
            path,
            lock_path,
            snapshot_path,
            writable: true,
            options,
            failover_policy,
            inner: Mutex::new(inner),
        })
    }

    /// Opens the journal at `path` for **read-only** queries.
    ///
    /// This is the path a pure reader — `atune best`, `atune trials`, any
    /// command that only inspects a study — should take. Unlike
    /// [`open`](Self::open) it **neither creates the file nor takes the append
    /// lock**, so it will not leave an empty journal behind on a mistyped path
    /// and it succeeds in a directory the process cannot write (where taking the
    /// `.lock` would fail with a permission error).
    ///
    /// The returned handle serves every *read* of the [`Storage`] trait —
    /// [`study_config`](Storage::study_config), [`sync`](Storage::sync),
    /// [`get_trial`](Storage::get_trial), [`get_state`](Storage::get_state). A
    /// *mutating* call will fail because this handle is read-only; use
    /// [`open`](Self::open) for anything that writes.
    /// This is an inherent method, not part of the frozen [`Storage`] trait.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the file does not exist or cannot be read, if it is
    /// not a journal. [`Error::Incompatible`] is returned for a newer journal
    /// format. [`Error::ResourceLimit`] is returned when the finite byte,
    /// operation, snapshot, or record-entry limits are exceeded. A missing file
    /// is reported rather than created — the caller distinguishes "no study
    /// yet" by checking existence first if it wants a friendlier message.
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_read_only_with(path, JournalOptions::new())
    }

    /// Opens the journal read-only with explicit finite admission options.
    ///
    /// Unlike [`with_options`](Self::with_options), this never creates the
    /// journal or takes its append lock. The options still govern every
    /// bounded read and snapshot admission.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] when the path or its journal image cannot be
    /// opened, read, or validated under the supplied options,
    /// [`Error::Incompatible`] for a newer journal format, or
    /// [`Error::ResourceLimit`] when a finite option cap is exceeded.
    pub fn open_read_only_with(path: impl AsRef<Path>, options: JournalOptions) -> Result<Self> {
        options.validate()?;
        let path = path.as_ref().to_path_buf();
        let backing_paths = journal_backing_paths(&path)?;
        let resolved = resolve_journal_symlink(&path)?;
        let lock_path = sibling(&resolved, ".lock");
        let snapshot_path = sibling(&resolved, ".snapshot");
        // No lock is acquired: reads never take it (see the `Concurrency`
        // section), and the whole point of this constructor is to work without
        // write access to the directory.
        let inner = Self::replay_read_only(&resolved, &snapshot_path, &options)?;

        let failover_policy = FailoverPolicy::new(options.grace_millis(), options.worker)
            .with_requeue(options.requeue_on_failover);
        Ok(Self {
            backing_paths,
            path,
            lock_path,
            snapshot_path,
            writable: false,
            options,
            failover_policy,
            inner: Mutex::new(inner),
        })
    }

    /// Alias for [`open_read_only_with`](Self::open_read_only_with).
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`open_read_only_with`](Self::open_read_only_with).
    pub fn open_read_only_with_options(
        path: impl AsRef<Path>,
        options: JournalOptions,
    ) -> Result<Self> {
        Self::open_read_only_with(path, options)
    }

    /// Replays the journal read-only, from a snapshot if there is a usable one.
    ///
    /// The read-only twin of [`replay`](Self::replay): it opens the log with
    /// [`Log::open_read_only_with_limits`] (no create, no `O_APPEND`) and otherwise folds the
    /// records identically. An unreadable or metadata-invalid snapshot still
    /// falls back to a full replay, because the log is the truth. A parsed
    /// snapshot whose state violates replay invariants is reported as journal
    /// corruption instead of being allowed to seed an invalid state.
    fn replay_read_only(
        path: &Path,
        snapshot_path: &Path,
        options: &JournalOptions,
    ) -> Result<Inner> {
        let limits = options.limits();
        let mut log = Log::open_read_only_with_limits(path, limits)?;
        let mut state = JournalState::default();
        let mut snapshot_ops = 0;

        if let Some(snapshot) =
            snapshot::load_with_limits(snapshot_path, log.header_line(), limits)?
            && log.resume_at(snapshot.ops, snapshot.byte_offset)?
        {
            snapshot_ops = snapshot.ops;
            state = JournalState::from_repr_with_limits(snapshot.state, limits)?;
        }

        if snapshot_ops > 0
            && let Err(error) = log.catch_up(&mut state)
        {
            if matches!(error, Error::ResourceLimit { .. }) {
                return Err(error);
            }
            log = Log::open_read_only_with_limits(path, limits)?;
            state = JournalState::default();
            snapshot_ops = 0;
        }
        if snapshot_ops == 0 {
            log.catch_up(&mut state)?;
        }

        Ok(Inner {
            log,
            state,
            snapshot_ops,
        })
    }

    /// Replays the journal, from a snapshot if there is a usable one.
    ///
    /// A snapshot is only ever an optimization, so an unreadable or
    /// metadata-invalid snapshot falls back to the first record before the
    /// failure is reported: the log is the truth. A parsed snapshot whose
    /// state is semantically corrupt is refused directly, so a forged
    /// side-file cannot bypass replay validation.
    fn replay(
        path: &Path,
        snapshot_path: &Path,
        options: &JournalOptions,
        now: u64,
        lock: &FileLock,
    ) -> Result<Inner> {
        let limits = options.limits();
        let mut log =
            Log::open_with_limits(path, options.worker, now, lock, options.durability, limits)?;
        let mut state = JournalState::default();
        let mut snapshot_ops = 0;

        if let Some(snapshot) =
            snapshot::load_with_limits(snapshot_path, log.header_line(), limits)?
            && log.resume_at(snapshot.ops, snapshot.byte_offset)?
        {
            snapshot_ops = snapshot.ops;
            state = JournalState::from_repr_with_limits(snapshot.state, limits)?;
        }

        if snapshot_ops > 0
            && let Err(error) = log.catch_up(&mut state)
        {
            if matches!(error, Error::ResourceLimit { .. }) {
                return Err(error);
            }
            log =
                Log::open_with_limits(path, options.worker, now, lock, options.durability, limits)?;
            state = JournalState::default();
            snapshot_ops = 0;
        }
        if snapshot_ops == 0 {
            log.catch_up(&mut state)?;
        }

        Ok(Inner {
            log,
            state,
            snapshot_ops,
        })
    }

    /// The journal's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The append lock's path, beside the resolved target for a journal symlink.
    #[must_use]
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// The snapshot side-file's path, beside the resolved target for a journal symlink.
    #[must_use]
    pub fn snapshot_path(&self) -> &Path {
        &self.snapshot_path
    }

    /// This handle's worker identity.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.options.worker
    }

    /// How many op records this handle has replayed.
    ///
    /// Catches up first, so it counts what is in the *file*, including what
    /// other processes have written.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the tail cannot be read.
    pub fn ops(&self) -> Result<u64> {
        let mut guard = self.lock_inner()?;
        Self::catch_up(&mut guard)?;
        Ok(guard.log.ops())
    }

    /// Writes a snapshot now, whatever the configured cadence.
    ///
    /// Useful before a long pause, and the way to find out *why* automatic
    /// snapshots are failing: the periodic ones are best-effort and silent (a
    /// mutation that succeeded must not be reported as failed because an
    /// optimization could not be written), this one reports.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the tail cannot be read or the snapshot cannot be
    /// written, synced or published. [`Error::ResourceLimit`] is returned when
    /// the finite snapshot byte or collection-entry cap is exceeded.
    pub fn snapshot(&self) -> Result<()> {
        self.ensure_writable()?;
        let mut guard = self.lock_inner()?;
        Self::catch_up(&mut guard)?;
        let now = self.options.clock.now_millis();
        self.write_snapshot(&mut guard, now)
    }

    /// Fails over every trial of `study` whose heartbeat has gone quiet.
    ///
    /// A `Running` trial whose last heartbeat is older than the grace period
    /// ([`JournalOptions::stale_after_millis`], by default twice the heartbeat
    /// interval) belongs to a worker that is not coming back: the node was
    /// preempted, the job hit its wall clock, somebody `kill -9`ed it. Any
    /// worker may take it over — that is what "workers coordinate only through
    /// storage" means when a worker dies.
    ///
    /// The trial is failed with an explanatory message, and — if
    /// [`JournalOptions::requeue_on_failover`] is on — its parameters are
    /// re-enqueued as a fresh trial, so the configuration is still evaluated.
    /// A trial that never heartbeat at all is judged on its creation time,
    /// because "started long ago and never said anything" is the same evidence
    /// as "said something long ago".
    ///
    /// The shared core-side mechanism is kept out of any one backend: its
    /// implementation uses the public [`TrialLifecycleStorage`] capability to
    /// observe and conditionally fail the exact owner epoch. This handle keeps
    /// the unchanged-observation proof across calls; `now_millis` therefore
    /// must come from one monotonic sweeper clock. Owner heartbeat wall-clock
    /// values are not compared with it.
    ///
    /// # Races
    ///
    /// Two workers may decide to fail the same trial over at the same moment.
    /// Exactly one wins the `Running -> Failed` transition; the loser reports
    /// nothing for that trial, so a caller can treat the returned list as
    /// "trials **I** failed over".
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does not exist; [`Error::Storage`] on
    /// a backend fault.
    pub fn fail_over_stale(&self, study: StudyId, now_millis: u64) -> Result<Vec<FailedOver>> {
        self.ensure_writable()?;
        crate::storage::fail_over_stale(self, study, now_millis, &self.failover_policy)
    }

    // ------------------------------------------------------------ internals

    /// Refuses every durable mutation made through a read-only handle.
    fn ensure_writable(&self) -> Result<()> {
        if self.writable {
            return Ok(());
        }
        Err(Error::Storage(format!(
            "journal {}: this handle was opened read-only and cannot write; reopen it with `JournalStorage::open`",
            self.path.display()
        )))
    }

    /// Locks the in-process state, reporting poisoning as a storage fault.
    fn lock_inner(&self) -> Result<MutexGuard<'_, Inner>> {
        self.inner
            .lock()
            .map_err(|_| Error::Storage(format!("journal {}: lock poisoned", self.path.display())))
    }

    /// Folds in every record that has appeared since the last look.
    fn catch_up(inner: &mut Inner) -> Result<u64> {
        let Inner { log, state, .. } = inner;
        log.catch_up(state)
    }

    /// Runs a read against an up-to-date state.
    ///
    /// Takes the in-process mutex but **not** the append lock: reading the
    /// tail concurrently with another process's append is safe because only
    /// complete records are ever applied.
    fn read<T>(&self, read: impl FnOnce(&JournalState) -> Result<T>) -> Result<T> {
        let mut guard = self.lock_inner()?;
        Self::catch_up(&mut guard)?;
        read(&guard.state)
    }

    /// Runs a mutation: catch up, plan, append, apply.
    ///
    /// The order is the contract. Planning happens against a state that
    /// already includes every other worker's writes; it validates without
    /// mutating, so a rejected call leaves both the file and memory untouched;
    /// and the op is applied to memory only once the bytes are written. A
    /// failure before publication therefore leaves file and memory agreeing;
    /// a post-rename refresh/reconciliation failure is different: the
    /// publication committed, but this handle's view is unknown, and the
    /// returned error requires reopening before retrying the mutation.
    fn mutate<T>(
        &self,
        plan: impl FnOnce(&JournalState, u64) -> Result<(Option<Op>, T)>,
    ) -> Result<T> {
        self.ensure_writable()?;
        let mut guard = self.lock_inner()?;
        let lock = FileLock::acquire(
            &self.lock_path,
            self.options.worker,
            &self.options.clock,
            self.options.lock_grace_millis,
            self.options.lock_timeout_millis,
        )?;
        // Read the clock *after* the lock is held, so the record's timestamp is
        // when the mutation actually happened rather than when the wait began.
        let now = self.options.clock.now_millis();
        let outcome = self.mutate_locked(&mut guard, &lock, plan, now);
        if matches!(outcome, Err(Error::LeaseLost)) {
            guard.log.seal_data();
        }
        drop(lock);
        outcome
    }

    /// The body of [`mutate`](Self::mutate), with the append lock held.
    fn mutate_locked<T>(
        &self,
        inner: &mut Inner,
        lock: &FileLock,
        plan: impl FnOnce(&JournalState, u64) -> Result<(Option<Op>, T)>,
        now: u64,
    ) -> Result<T> {
        lock.assert_current()?;
        Self::catch_up(inner)?;
        let (op, value) = plan(&inner.state, now)?;
        // Planning may include a slow filesystem replay or a caller-controlled
        // test hook. A stale generation must fail before it can append under a
        // successor epoch.
        lock.assert_current()?;
        let Some(op) = op else {
            // A lost race writes nothing at all.
            return Ok(value);
        };
        let seq = inner
            .log
            .ops()
            .checked_add(1)
            .ok_or_else(|| Error::Storage("journal: record sequence overflowed".to_owned()))?;
        let record = OpRecord {
            seq,
            worker: self.options.worker,
            at_millis: now,
            op,
        };
        // The append syncs one immutable extent and a bounded head, then
        // checks the lease and atomically renames the generation-bound ticket.
        // A successor that takes over in the remaining instruction-sized gap
        // has already removed the ticket, so the stale publish cannot happen.
        lock.assert_current()?;
        inner.log.append(&record, self.options.durability, lock)?;
        inner
            .state
            .apply(&record.op, record.at_millis, record.worker)?;
        self.maybe_snapshot(inner, now);
        Ok(value)
    }

    /// Snapshots if enough ops have accumulated. Best effort, on purpose.
    ///
    /// A mutation that reached the disk succeeded; a snapshot that did not is
    /// an optimization that did not happen. `snapshot_ops` is left alone on
    /// failure, so the next mutation tries again.
    fn maybe_snapshot(&self, inner: &mut Inner, now: u64) {
        let Some(every) = self.options.snapshot_every else {
            return;
        };
        if every == 0 || inner.log.ops().saturating_sub(inner.snapshot_ops) < every {
            return;
        }
        let _ = self.write_snapshot(inner, now);
    }

    /// Writes the snapshot side-file and records that it covers `ops`.
    fn write_snapshot(&self, inner: &mut Inner, now: u64) -> Result<()> {
        if self.options.durability == Durability::Os {
            // The snapshot claims the log up to this offset exists; make sure
            // it does before publishing that claim.
            inner.log.sync()?;
        }
        let snapshot = snapshot::Snapshot {
            format: snapshot::SNAPSHOT_VERSION,
            journal_header: inner.log.header_line().to_owned(),
            ops: inner.log.ops(),
            byte_offset: inner.log.applied(),
            written_at_millis: now,
            written_by: self.options.worker,
            state: inner.state.to_repr(),
        };
        snapshot::store_with_limits(&self.snapshot_path, &snapshot, self.options.limits())?;
        inner.snapshot_ops = snapshot.ops;
        Ok(())
    }
}

/// `<path><suffix>`, as a sibling file rather than an extension change.
///
/// `study.jsonl` + `.lock` is `study.jsonl.lock`, never `study.lock`: two
/// studies called `a.jsonl` and `a.json` in one directory must not share a
/// lock.
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// A symlink names the complete journal at its target, including its data and
/// lease. Publishing over the alias would sever the link and split that state.
fn resolve_journal_symlink(path: &Path) -> Result<PathBuf> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_symlink() => path.canonicalize().map_err(|error| {
            Error::Storage(format!("resolving journal {}: {error}", path.display()))
        }),
        Ok(_) => Ok(path.to_path_buf()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(path.to_path_buf()),
        Err(error) => Err(Error::Storage(format!(
            "reading journal path {}: {error}",
            path.display()
        ))),
    }
}

/// Protect both the opening spelling and the resolved source's fixed sidecars.
fn journal_backing_paths(path: &Path) -> Result<Vec<PathBuf>> {
    let absolute = std::path::absolute(path)
        .map_err(|error| Error::Storage(format!("journal source path: {error}")))?;
    let mut roots = vec![absolute];
    if let Ok(canonical) = path.canonicalize()
        && !roots.contains(&canonical)
    {
        roots.push(canonical);
    }
    let mut paths = Vec::new();
    for root in roots {
        paths.push(sibling(&root, ".d"));
        paths.push(sibling(&root, ".lock"));
        paths.push(sibling(&root, ".snapshot"));
        paths.push(root);
    }
    Ok(paths)
}

/// Creates one private directory and journal file for a whole-import image.
fn create_import_shadow(path: &Path) -> Result<(PathBuf, PathBuf, std::fs::File)> {
    loop {
        let nonce = NEXT_IMPORT_SHADOW.fetch_add(1, AtomicOrdering::Relaxed);
        let directory = sibling(path, &format!(".import-{nonce}"));
        match create_private_import_directory(&directory) {
            Ok(()) => {
                let shadow = directory.join("journal.jsonl");
                match OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&shadow)
                {
                    Ok(file) => return Ok((directory, shadow, file)),
                    Err(error) => {
                        let _ = std::fs::remove_dir(&directory);
                        return Err(Error::Storage(format!(
                            "journal {}: creating import shadow: {error}",
                            path.display()
                        )));
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(Error::Storage(format!(
                    "journal {}: creating import shadow: {error}",
                    path.display()
                )));
            }
        }
    }
}

/// Creates an exclusive import directory with no group/other mode bits.
#[cfg(unix)]
fn create_private_import_directory(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;

    let mut builder = std::fs::DirBuilder::new();
    builder.mode(0o700).create(path)
}

/// Creates an exclusive import directory on platforms without Unix mode APIs.
/// Platform ACL privacy is not established by this helper.
#[cfg(not(unix))]
fn create_private_import_directory(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir(path)
}

/// Removes only known files from a private import directory, then removes that
/// directory only when no unfamiliar sidecars remain.
fn cleanup_import_shadow(directory: &Path, path: &Path) {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_dir_all(sibling(path, ".d"));
    let _ = std::fs::remove_file(sibling(path, ".snapshot"));
    let _ = std::fs::remove_dir(sibling(path, ".lock"));
    let _ = std::fs::remove_dir(directory);
}

/// Applies one import in a shadow journal while the source generation lease is
/// held, then copies its suffix into one extent and publishes the new head once.
impl AtomicImportStorage for JournalStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        self.ensure_writable()?;
        let mut guard = self.lock_inner()?;
        let outcome = (|| {
            let lock = FileLock::acquire(
                &self.lock_path,
                self.options.worker,
                &self.options.clock,
                self.options.lock_grace_millis,
                self.options.lock_timeout_millis,
            )?;
            lock.assert_current()?;
            Self::catch_up(&mut guard)?;
            lock.assert_current()?;

            let (shadow_dir, shadow_path, mut shadow_file) = create_import_shadow(&self.path)?;
            let staged = guard
                .log
                .copy_committed_prefix_to(&mut shadow_file)
                .map(|_| ());
            drop(shadow_file);
            if let Err(error) = staged {
                cleanup_import_shadow(&shadow_dir, &shadow_path);
                return Err(error);
            }

            let shadow_options = self.options.clone().snapshot_every(None);
            let shadow = match JournalStorage::with_options(&shadow_path, shadow_options) {
                Ok(shadow) => shadow,
                Err(error) => {
                    cleanup_import_shadow(&shadow_dir, &shadow_path);
                    return Err(error);
                }
            };
            let result = match apply_import_batch(&shadow, batch) {
                Ok(result) => result,
                Err(error) => {
                    drop(shadow);
                    cleanup_import_shadow(&shadow_dir, &shadow_path);
                    return Err(error);
                }
            };
            let Ok(shadow_inner) = shadow.inner.into_inner() else {
                cleanup_import_shadow(&shadow_dir, &shadow_path);
                return Err(Error::Storage(
                    "journal import shadow mutex is poisoned".into(),
                ));
            };
            let Inner {
                log: shadow_log,
                state: shadow_state,
                snapshot_ops: _,
            } = shadow_inner;

            let publication = lock.assert_current().and_then(|()| {
                guard
                    .log
                    .publish_image_from(&shadow_log, &lock, self.options.durability)
            });
            drop(shadow_log);
            cleanup_import_shadow(&shadow_dir, &shadow_path);
            publication?;

            guard.state = shadow_state;
            Ok(result)
        })();
        if matches!(outcome, Err(Error::LeaseLost)) {
            guard.log.seal_data();
        }
        outcome
    }
}

impl Storage for JournalStorage {
    fn backing_paths(&self) -> Option<Vec<PathBuf>> {
        Some(self.backing_paths.clone())
    }

    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.mutate(|state, _now| {
            let (op, study) = state.plan_create_study(cfg)?;
            Ok((Some(op), study))
        })
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.read(|state| state.study_config(study))
    }

    fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        self.read(|state| state.study_user_attrs(study))
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        self.mutate(|state, _now| {
            Ok((Some(state.plan_set_study_user_attr(study, key, value)?), ()))
        })
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        self.mutate(|state, now| {
            let (op, record) = state.plan_create_trial(study, template.as_ref(), now)?;
            Ok((Some(op), record))
        })
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.mutate(|state, _now| {
            let op = state.plan_transition(trial, from, to)?;
            let won = op.is_some();
            Ok((op, won))
        })
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        self.mutate(|state, _now| Ok((Some(state.plan_params(trial, batch)?), ())))
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.mutate(|state, _now| Ok((Some(state.plan_report(trial, step, values)?), ())))
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.mutate(|state, _now| Ok((Some(state.plan_set_values(trial, values)?), ())))
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.mutate(|state, _now| Ok((Some(state.plan_set_error(trial, message)?), ())))
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.mutate(|state, _now| Ok((Some(state.plan_heartbeat(trial, now_millis)?), ())))
    }

    fn set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        self.mutate(|state, _now| {
            Ok((Some(state.plan_set_trial_user_attr(trial, key, value)?), ()))
        })
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.mutate(|state, _now| Ok((Some(state.plan_put_state(scope, blob)?), ())))
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
        Some(self)
    }

    fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
        Some(self)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.read(|state| Ok(state.get_state(&scope)))
    }

    fn read_snapshot(
        &self,
        request: &crate::storage::SnapshotRequest,
    ) -> Result<crate::storage::StorageSnapshot> {
        self.read(|state| state.read_snapshot(request))
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.read(|state| state.sync(study, cursor))
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.read(|state| state.get_trial(trial))
    }
}

impl StudyCatalog for JournalStorage {
    fn create_if_empty(&self, cfg: StudyConfig) -> Result<StudyCreateOutcome> {
        self.mutate(|state, _now| state.plan_create_if_empty(cfg))
    }

    fn list_studies(&self) -> Result<Vec<StudySummary>> {
        self.read(|state| Ok(state.list_studies()))
    }

    fn find_by_name(&self, name: &str) -> Result<StudyLoadOutcome> {
        self.read(|state| Ok(state.find_by_name(name)))
    }
}

impl TrialLifecycleStorage for JournalStorage {
    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        self.read(|state| state.finalization_observation(study))
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        self.mutate(|state, _now| {
            let (op, token) = state.plan_finalization_acquire(request)?;
            Ok((Some(op), token))
        })
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        self.mutate(|state, _now| {
            let (op, observation) = state.plan_finalization_renew(token)?;
            Ok((Some(op), observation))
        })
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        self.mutate(|state, _now| {
            let (op, result) = state.plan_finalization_release(token)?;
            Ok((Some(op), result))
        })
    }

    fn reserve_and_create_if_budget(
        &self,
        request: crate::storage::lifecycle::ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        self.mutate(|state, _now| state.plan_lifecycle_reserve(&request))
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        self.mutate(|state, _now| state.plan_lifecycle_abandon(&request))
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.read(|state| state.observe_lifecycle(trial))
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        self.mutate(|state, _now| {
            let (op, token) = state.plan_lifecycle_claim(request)?;
            Ok((Some(op), token))
        })
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        self.mutate(|state, _now| {
            let (op, observation) = state.plan_lifecycle_renew(request)?;
            Ok((Some(op), observation))
        })
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        self.mutate(|state, _now| state.plan_lifecycle_fail_stale(&request))
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        self.mutate(|state, _now| Ok((Some(state.plan_lifecycle_fenced(request)?), ())))
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        self.mutate(|state, _now| {
            Ok((Some(state.plan_lifecycle_fenced_owned(owner, request)?), ()))
        })
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        self.terminal_with_intent(request, FinalizationIntent::default())
            .map(|_| ())
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        self.mutate(|state, _now| {
            let (op, key) = state.plan_lifecycle_terminal_with_intent(request, intent)?;
            Ok((Some(op), key))
        })
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        self.mutate(|state, _now| {
            let (op, key) =
                state.plan_lifecycle_terminal_with_intent_owned(owner, request, intent)?;
            Ok((Some(op), key))
        })
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.mutate(|state, _now| state.plan_outbox_advance(request))
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        _operation: crate::telemetry::OperationId,
    ) -> Result<OutboxPhase> {
        self.mutate(|state, _now| state.plan_outbox_advance_owned(owner, request))
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<crate::storage::OutboxRecord>> {
        self.read(|state| Ok(state.get_outbox(key)))
    }

    fn list_outbox(&self) -> Result<Vec<crate::storage::OutboxRecord>> {
        self.read(|state| Ok(state.list_outboxes()))
    }

    fn list_outbox_page(
        &self,
        request: crate::storage::OutboxPageRequest,
    ) -> Result<crate::storage::OutboxPage> {
        self.read(|state| {
            let horizon = state.outbox_page_horizon(&request)?;
            let candidates = state.outbox_page_candidates(
                request.study(),
                request
                    .after()
                    .map(|cursor| (cursor.position(), cursor.key())),
                horizon,
            );
            crate::storage::outbox_page::collect_bounded(&request, horizon, candidates)
        })
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        self.mutate(|state, _now| {
            let op = state.plan_outbox_effect_complete(request)?;
            Ok((op, ()))
        })
    }

    fn create_replacement(&self, effect: OutboxEffectKey) -> Result<ReplacementOutcome> {
        self.mutate(|state, _now| state.plan_outbox_replacement(effect))
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        self.mutate(|state, _now| Ok((Some(state.plan_lifecycle_finalized_state(request)?), ())))
    }
}

#[cfg(test)]
#[path = "../../../tests/support/journal.rs"]
pub(crate) mod test_support;
