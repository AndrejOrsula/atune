//! Journal storage constructors, operations, and storage trait implementations.

use super::lock::FileLock;
use super::log::Log;
use super::record::{Op, OpRecord};
use super::snapshot;
use super::state::JournalState;
use super::{Durability, FailedOver, JournalOptions};
use crate::attrs::UserAttrs;
use crate::clock::Clock;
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
    StudyLoadOutcome, StudySummary, SyncPage,
};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

#[cfg(test)]
std::thread_local! {
    /// Fails this thread's next apply of a published record, as a state
    /// invariant its planning missed would.
    static FAIL_NEXT_APPLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes this thread's next apply of a published record fail.
#[cfg(test)]
pub(super) fn fail_next_apply() {
    FAIL_NEXT_APPLY.set(true);
}

/// The state one journal keeps in memory.
#[derive(Debug)]
pub(super) struct Inner {
    /// The file and the replay position.
    pub(super) log: Log,
    /// The replayed state.
    pub(super) state: JournalState,
    /// The op count the last successful snapshot covered.
    snapshot_ops: u64,
    /// Whether `state` is behind a record this handle published but could not
    /// apply, so the next call must re-read the journal first.
    stale: bool,
}

/// A resumable study shared between processes without a server.
///
/// Since v6 the journal stores a versioned header and bounded head at `<path>`.
/// Operations retain their JSON Lines encoding in immutable, checksummed
/// extents under `<path>.d/`. Each extent names its predecessor; the head names
/// the committed tip and records total operation count and logical bytes.
/// Readers apply only extents reachable from that head, walking backward to
/// their previously applied tip and then replaying forward.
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
/// sequence semantics.
///
/// # Compaction
///
/// The record and byte caps ([`JournalOptions::max_records`],
/// [`JournalOptions::max_journal_bytes`]) count the journal since its last
/// compaction. A mutation whose record would exceed one first compacts, under
/// the lease, when the compacted journal fits in half the byte cap
/// ([`JournalOptions::compaction`]); [`compact`](Self::compact) does it on
/// demand. Compaction writes the whole replayed state as one base record in a
/// new data file, publishes a header whose compaction generation is one
/// higher with a head naming only that record, and deletes the data files the
/// old stream used. Every handle follows it on its next catch-up; a
/// [`Cursor`] stays valid across it, and [`ops`](Self::ops) restarts at the
/// base. A compaction writes format v7, which builds older than v7 refuse.
///
/// # Files
///
/// | Path | What |
/// |---|---|
/// | `<path>` | authoritative header and bounded head |
/// | `<path>.d/` | immutable extents in per-writer append-only files; compaction deletes the ones it supersedes |
/// | `<path>.lock` | renewable append-lease directory |
/// | `<path>.lock.append-<generation>` | ephemeral generation-bound head ticket |
/// | `<path>.snapshot` | optional replayed-state cache |
///
/// Deleting a study requires deleting its head, data directory, and sidecars
/// after all handles have stopped. Unreferenced extents are ignored, including
/// torn tails beyond the published tip. Missing, short, or corrupt committed
/// extents are hard errors.
///
/// # Replay trusts committed records
///
/// Opening a journal, and catching up on records other handles appended, folds
/// each committed record into the study state through the same step a live
/// write takes once its own checks have passed, without running those checks
/// again. Replay refuses what it cannot fold consistently, such as a gap or
/// repeat in the record sequence, an extent whose checksum disagrees, an
/// unknown study or trial, an identity that does not match the one replay
/// derives, or a state transition from a state the trial is not in or that the
/// state machine forbids. A well-formed record that a live write would have
/// rejected is otherwise applied as written, so a hand-edited or corrupt
/// journal can carry operations no handle accepts: a parameter recorded under a
/// distribution incompatible with the one already recorded for it, or with a
/// value outside its own distribution, and a parameter batch, report, error
/// message or heartbeat recorded against a finished or lifecycle-managed trial.
/// Nothing re-validates such records on open, because that would cost every
/// open.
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
/// use atune_core::study::StudyConfig;
/// use atune_core::storage::{JournalStorage, Storage};
/// use atune_core::trial::TrialState;
///
/// // One directory per process, so concurrent doctest runs never share it.
/// let dir = std::env::temp_dir().join(format!("atune-journal-doc-basic-{}", std::process::id()));
/// # let _ = std::fs::remove_dir_all(&dir);
/// std::fs::create_dir_all(&dir).expect("create the study directory");
/// let path = dir.join("study.jsonl");
///
/// let storage = JournalStorage::try_new(&path)?;
/// let study = storage.create_study(StudyConfig::new("demo").with_seed(7))?;
/// let trial = storage.create_trial(study, None)?;
/// storage.try_transition(trial.id, TrialState::Waiting, TrialState::Running)?;
/// storage.set_values(trial.id, &[0.25])?;
/// storage.try_transition(trial.id, TrialState::Running, TrialState::Complete)?;
/// drop(storage);
///
/// // A second process — here, a second handle — resumes by replaying.
/// let resumed = JournalStorage::try_new(&path)?;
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
    /// `path`, or the journal a symlink there names: the lease guards the
    /// lock, snapshot and import shadows beside it.
    resolved: PathBuf,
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
    pub(super) inner: Mutex<Inner>,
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
    pub fn try_new(path: impl AsRef<Path>) -> Result<Self> {
        Self::try_new_with_options(path, JournalOptions::new())
    }

    /// Opens the journal at `path` with `options`.
    ///
    /// # Errors
    ///
    /// As [`try_new`](Self::try_new).
    pub fn try_new_with_options(path: impl AsRef<Path>, options: JournalOptions) -> Result<Self> {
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
        lock.sweep_orphan_sidecars();
        sweep_orphan_import_shadows(&resolved);
        let inner = Self::replay(&resolved, &snapshot_path, &options, now, &lock)?;
        drop(lock);

        let failover_policy = FailoverPolicy::new(options.grace_millis(), options.worker)
            .with_requeue(options.requeue_on_failover);
        Ok(Self {
            backing_paths,
            path,
            resolved,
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
    /// [`try_new`](Self::try_new) it **neither creates the file nor takes the append
    /// lock**, so it will not leave an empty journal behind on a mistyped path
    /// and it succeeds in a directory the process cannot write (where taking the
    /// `.lock` would fail with a permission error).
    ///
    /// The returned handle serves every *read* of the [`Storage`] trait —
    /// [`study_config`](Storage::study_config), [`sync`](Storage::sync),
    /// [`get_trial`](Storage::get_trial), [`get_state`](Storage::get_state). A
    /// *mutating* call will fail because this handle is read-only; use
    /// [`try_new`](Self::try_new) for anything that writes.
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
    pub fn try_new_read_only(path: impl AsRef<Path>) -> Result<Self> {
        Self::try_new_read_only_with_options(path, JournalOptions::new())
    }

    /// Opens the journal read-only with explicit finite admission options.
    ///
    /// Unlike [`try_new_with_options`](Self::try_new_with_options), this never creates the
    /// journal or takes its append lock. The options still govern every
    /// bounded read and snapshot admission.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] when the path or its journal image cannot be
    /// opened, read, or validated under the supplied options,
    /// [`Error::Incompatible`] for a newer journal format, or
    /// [`Error::ResourceLimit`] when a finite option cap is exceeded.
    pub fn try_new_read_only_with_options(
        path: impl AsRef<Path>,
        options: JournalOptions,
    ) -> Result<Self> {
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
            resolved,
            lock_path,
            snapshot_path,
            writable: false,
            options,
            failover_policy,
            inner: Mutex::new(inner),
        })
    }

    /// Replays the journal read-only, from a snapshot if there is a usable one.
    ///
    /// The read-only twin of [`replay`](Self::replay): it opens the log with
    /// [`Log::try_new_read_only_with_limits`] (no create, no `O_APPEND`) and otherwise folds the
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
        let mut log = Log::try_new_read_only_with_limits(path, limits)?;
        let mut state = JournalState::default();
        let mut snapshot_ops = 0;

        if let Some(snapshot) =
            snapshot::load_with_limits(snapshot_path, log.header_line(), limits)?
            && log.resume_at(snapshot.ops, snapshot.byte_offset, snapshot.chain_hash)?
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
            log = Log::try_new_read_only_with_limits(path, limits)?;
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
            stale: false,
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
            Log::try_new_with_limits(path, options.worker, now, lock, options.durability, limits)?;
        let mut state = JournalState::default();
        let mut snapshot_ops = 0;

        if let Some(snapshot) =
            snapshot::load_with_limits(snapshot_path, log.header_line(), limits)?
            && log.resume_at(snapshot.ops, snapshot.byte_offset, snapshot.chain_hash)?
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
            log = Log::try_new_with_limits(
                path,
                options.worker,
                now,
                lock,
                options.durability,
                limits,
            )?;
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
            stale: false,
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

    /// How many op records this handle has replayed since the journal's last
    /// compaction, the base record included.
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

    /// Compacts the journal now, whatever its size.
    ///
    /// The whole replayed state becomes one base record; every later record
    /// follows it, and the record and byte caps count from it. The data files
    /// that held the compacted records are deleted. Other handles, in this
    /// process or another, follow on their next catch-up. Automatic
    /// compaction ([`JournalOptions::compaction`]) runs only when a record
    /// would exceed a cap and is silent when it cannot run; this one reports.
    ///
    /// # Errors
    ///
    /// [`Error::ResourceLimit`] when the base record exceeds
    /// [`JournalOptions::max_record_bytes`] or
    /// [`JournalOptions::max_record_entries`]; [`Error::LeaseLost`] when
    /// another worker took the append lease over; [`Error::Storage`] if the
    /// tail cannot be read or the base cannot be written or published.
    pub fn compact(&self) -> Result<()> {
        self.ensure_writable()?;
        let mut guard = self.lock_inner()?;
        let lock = FileLock::acquire(
            &self.lock_path,
            self.options.worker,
            &self.options.clock,
            self.options.lock_grace_millis,
            self.options.lock_timeout_millis,
        )?;
        let now = self.options.clock.now_millis();
        let outcome = (|| {
            lock.assert_current()?;
            Self::catch_up(&mut guard)?;
            self.compact_locked(&mut guard, &lock, now, None, None)
                .map(|_| ())
        })();
        drop(lock);
        outcome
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
            "journal {}: this handle was opened read-only and cannot write; reopen it with `JournalStorage::try_new`",
            self.path.display()
        )))
    }

    /// Locks the in-process state, reporting poisoning as a storage fault.
    ///
    /// A stale handle, whose memory is behind a record it published, first
    /// re-reads the journal. While that re-read fails, every call
    /// returns its error and the handle stays stale.
    fn lock_inner(&self) -> Result<MutexGuard<'_, Inner>> {
        let mut guard = self.inner.lock().map_err(|_| {
            Error::Storage(format!("journal {}: lock poisoned", self.path.display()))
        })?;
        if guard.stale {
            *guard = self.reread()?;
        }
        Ok(guard)
    }

    /// Replays the journal into fresh memory as opening it does: under the
    /// append lock for a writable handle, without it for a read-only one.
    fn reread(&self) -> Result<Inner> {
        let resolved = resolve_journal_symlink(&self.path)?;
        if !self.writable {
            return Self::replay_read_only(&resolved, &self.snapshot_path, &self.options);
        }
        let lock = FileLock::acquire(
            &self.lock_path,
            self.options.worker,
            &self.options.clock,
            self.options.lock_grace_millis,
            self.options.lock_timeout_millis,
        )?;
        let now = self.options.clock.now_millis();
        Self::replay(&resolved, &self.snapshot_path, &self.options, now, &lock)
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
    /// returned error requires reopening before retrying the mutation. A
    /// published record that memory cannot apply returns
    /// [`Error::OutcomeUncertain`] and marks the handle stale, so its next
    /// call re-reads the journal.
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
        let line = inner.log.encode(&record)?;
        // The append syncs one immutable extent and a bounded head, then
        // checks the lease and atomically renames the generation-bound ticket.
        // A successor that takes over in the remaining instruction-sized gap
        // has already removed the ticket, so the stale publish cannot happen.
        lock.assert_current()?;
        // A record the caps would refuse first compacts the journal, when the
        // compacted journal leaves at least half the byte cap free, and is
        // published behind the base. Otherwise the append refuses it.
        let compacted = self.options.compaction
            && !inner.log.fits(seq, line.len())
            && self.compact_locked(
                inner,
                lock,
                now,
                Some(self.options.limits().journal_bytes),
                Some(&record),
            )?;
        if !compacted {
            inner
                .log
                .append_encoded(&line, seq, self.options.durability, lock)?;
        }
        if let Err(error) = Self::apply_published(inner, &record) {
            // The record is published, so memory is now behind the file and
            // the caller cannot tell what its call did.
            inner.stale = true;
            return Err(Error::OutcomeUncertain(format!(
                "journal {}: record {seq} was written but this handle could not apply it ({error}); its next call re-reads the journal",
                self.path.display()
            )));
        }
        self.maybe_snapshot(inner, now);
        Ok(value)
    }

    /// Applies a record this handle has just published to its memory.
    fn apply_published(inner: &mut Inner, record: &OpRecord) -> Result<()> {
        #[cfg(test)]
        if FAIL_NEXT_APPLY.replace(false) {
            return Err(Error::Storage("injected apply failure".into()));
        }
        inner
            .state
            .apply(&record.op, record.at_millis, record.worker)
    }

    /// Compacts a caught-up journal with the append lock held, publishing
    /// `then` behind the base. `byte_cap`, when given, is the byte cap whose
    /// half the compacted journal must fit in, and makes a base that cannot be
    /// written a `false` rather than an error. Returns whether it compacted.
    fn compact_locked(
        &self,
        inner: &mut Inner,
        lock: &FileLock,
        now: u64,
        byte_cap: Option<usize>,
        then: Option<&OpRecord>,
    ) -> Result<bool> {
        let cap = byte_cap.map(|bytes| u64::try_from(bytes / 2).unwrap_or(u64::MAX));
        lock.assert_current()?;
        let image = match inner
            .log
            .compaction_image(&inner.state, self.options.worker, now)
        {
            Ok(image) => image,
            // An automatic compaction whose base cannot be one record stands
            // aside, so the append reports the cap that refused its record.
            Err(Error::ResourceLimit { .. }) if cap.is_some() => return Ok(false),
            Err(error) => return Err(error),
        };
        if cap.is_some_and(|cap| image.len() > cap) {
            return Ok(false);
        }
        inner
            .log
            .compact(image, then, lock, self.options.durability)?;
        inner.snapshot_ops = 0;
        Ok(true)
    }

    /// Snapshots if enough ops have accumulated. Best effort, on purpose.
    ///
    /// A mutation that reached the disk succeeded; a snapshot that did not is
    /// an optimization that did not happen. `snapshot_ops` is left alone on
    /// failure, so the next mutation tries again.
    fn maybe_snapshot(&self, inner: &mut Inner, now: u64) {
        // Another handle's compaction restarted the count under this one.
        if inner.snapshot_ops > inner.log.ops() {
            inner.snapshot_ops = 0;
        }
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
            chain_hash: inner.log.stream_hash()?,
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
pub(super) fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// The file name of `path`, lossily, and a scan of the directory holding it,
/// for the open-time sweeps of its sidecars.
///
/// Absolute first, so a bare relative name (`study.jsonl`) scans the working
/// directory rather than the empty path `Path::parent` gives it.
/// `None` when the path has no name or its directory cannot be read.
pub(super) fn scan_beside(path: &Path) -> Option<(String, std::fs::ReadDir)> {
    let path = std::path::absolute(path).ok()?;
    let entries = std::fs::read_dir(path.parent()?).ok()?;
    Some((path.file_name()?.to_string_lossy().into_owned(), entries))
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
///
/// The name takes a lease-style nonce, never a per-process counter: a
/// lease-broken import still running elsewhere must not find its swept
/// directory recreated by a successor.
pub(super) fn create_import_shadow(path: &Path) -> Result<(PathBuf, PathBuf, std::fs::File)> {
    loop {
        let nonce = super::lock::next_nonce();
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
pub(super) fn cleanup_import_shadow(directory: &Path, path: &Path) {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_dir_all(sibling(path, ".d"));
    let _ = std::fs::remove_file(sibling(path, ".snapshot"));
    let _ = std::fs::remove_dir(sibling(path, ".lock"));
    let _ = std::fs::remove_dir(directory);
}

/// Cleans the `<path>.import-<nonce>/` shadows that killed imports left.
///
/// Call it only while holding `path`'s lease, once per open. An import
/// creates and removes its shadow under that lease, so a shadow present now
/// belongs to a generation that died or lost the lease, and the lease fence
/// already refuses that generation's publication. Only real directories with
/// a decimal nonce are cleaned, through [`cleanup_import_shadow`], which keeps
/// any unfamiliar entry and then the directory.
fn sweep_orphan_import_shadows(path: &Path) {
    let Some((name, entries)) = scan_beside(path) else {
        return;
    };
    let prefix = format!("{name}.import-");
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let is_shadow_name = file_name
            .to_str()
            .and_then(|file_name| file_name.strip_prefix(&prefix))
            .is_some_and(|nonce| !nonce.is_empty() && nonce.bytes().all(|b| b.is_ascii_digit()));
        if is_shadow_name && entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            let directory = entry.path();
            cleanup_import_shadow(&directory, &directory.join("journal.jsonl"));
        }
    }
}

impl JournalStorage {
    /// Takes the source lease, stages `batch` in a private shadow and
    /// publishes the shadow's image once. The shadow is removed on every
    /// outcome once its files are closed.
    fn import_locked(&self, inner: &mut Inner, batch: &ImportBatch) -> Result<ImportBatchResult> {
        let lock = FileLock::acquire(
            &self.lock_path,
            self.options.worker,
            &self.options.clock,
            self.options.lock_grace_millis,
            self.options.lock_timeout_millis,
        )?;
        lock.assert_current()?;
        Self::catch_up(inner)?;
        lock.assert_current()?;

        let (shadow_dir, shadow_path, shadow_file) = create_import_shadow(&self.resolved)?;
        let published = self
            .apply_in_shadow(&inner.log, &shadow_path, shadow_file, batch)
            .and_then(|(shadow_log, shadow_state, result)| {
                let publication = lock.assert_current().and_then(|()| {
                    inner
                        .log
                        .publish_image_from(&shadow_log, &lock, self.options.durability)
                });
                drop(shadow_log);
                publication.map(|()| (shadow_state, result))
            });
        cleanup_import_shadow(&shadow_dir, &shadow_path);
        let (shadow_state, result) = published?;

        inner.state = shadow_state;
        Ok(result)
    }

    /// Copies `source`'s committed prefix into the shadow at `shadow_path`,
    /// applies `batch` there, and returns the shadow's log and state. Every
    /// shadow handle is closed on return; removing the files is the caller's.
    fn apply_in_shadow(
        &self,
        source: &Log,
        shadow_path: &Path,
        mut shadow_file: std::fs::File,
        batch: &ImportBatch,
    ) -> Result<(Log, JournalState, ImportBatchResult)> {
        source.copy_committed_prefix_to(&mut shadow_file)?;
        drop(shadow_file);

        // The shadow must extend the source's stream to be published as
        // its suffix, so it never compacts.
        let shadow_options = self.options.clone().snapshot_every(None).compaction(false);
        let shadow = Self::try_new_with_options(shadow_path, shadow_options)?;
        let result = crate::storage::apply_import_batch(&shadow, batch)?;
        let Ok(shadow_inner) = shadow.inner.into_inner() else {
            return Err(Error::Storage(
                "journal import shadow mutex is poisoned".into(),
            ));
        };
        let Inner {
            log: shadow_log,
            state: shadow_state,
            snapshot_ops: _,
            stale: _,
        } = shadow_inner;
        Ok((shadow_log, shadow_state, result))
    }
}

/// Applies one import in a shadow journal while the source generation lease is
/// held, then copies its suffix into one extent and publishes the new head once.
impl AtomicImportStorage for JournalStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        self.ensure_writable()?;
        let mut guard = self.lock_inner()?;
        let outcome = self.import_locked(&mut guard, batch);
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

    /// Stops reading after the page and one look-ahead entry instead of
    /// materializing the whole post-cursor feed and truncating it, so paging a
    /// dense study costs each page, not the remainder.
    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        self.read(|state| state.sync_limited(study, cursor, max_trials))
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
            // Candidates arrive in ascending position, so the assembler's
            // retained limit, one record past the page, is all it can keep
            let candidates = state
                .outbox_page_candidates(
                    request.study(),
                    request
                        .after()
                        .map(|cursor| (cursor.position(), cursor.key())),
                    horizon,
                )
                .take(request.max_records().saturating_add(1));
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
