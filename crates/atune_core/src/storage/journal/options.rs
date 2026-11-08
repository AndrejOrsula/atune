//! The tuning knobs a [`JournalStorage`] is opened with: [`JournalOptions`],
//! its builder methods, and the validation of its finite admission limits.

use super::Durability;
#[cfg(doc)]
use super::JournalStorage;
use super::admission::{
    DEFAULT_MAX_JOURNAL_BYTES, DEFAULT_MAX_RECORD_BYTES, DEFAULT_MAX_RECORD_ENTRIES,
    DEFAULT_MAX_RECORDS, DEFAULT_MAX_SNAPSHOT_BYTES, JournalLimits,
};
use crate::clock::{Clock, SystemClock};
use crate::error::Result;
use crate::id::WorkerId;
use std::sync::Arc;

/// How many ops between automatic snapshots, unless configured otherwise.
pub(super) const DEFAULT_SNAPSHOT_EVERY: u64 = 1_024;

/// How long a worker waits for the append lock before giving up. This exceeds
/// the default lease grace so one acquire call can reach reclaim proof.
pub(super) const DEFAULT_LOCK_TIMEOUT_MILLIS: u64 = 120_000;

/// How long an unchanged owner identity/epoch must be observed before a new
/// lease may be broken.
pub(super) const DEFAULT_LOCK_GRACE_MILLIS: u64 = 60_000;

/// The interval a worker is assumed to heartbeat at.
pub(super) const DEFAULT_HEARTBEAT_INTERVAL_MILLIS: u64 = 30_000;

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
    pub(super) worker: WorkerId,
    /// The clock every timestamp and every lock stamp comes from.
    pub(super) clock: Arc<dyn Clock>,
    /// Whether publication requests a containing-directory sync in addition
    /// to the complete staged-image sync used by both modes.
    pub(super) durability: Durability,
    /// Ops between automatic snapshots; `None` disables them.
    pub(super) snapshot_every: Option<u64>,
    /// Whether a record that would exceed a count or byte cap compacts first.
    pub(super) compaction: bool,
    /// How long to wait for the append lock.
    pub(super) lock_timeout_millis: u64,
    /// How long an unchanged new-lease owner identity/epoch must be observed
    /// before it may be broken.
    pub(super) lock_grace_millis: u64,
    /// The heartbeat interval fail-over's default grace period is derived from.
    heartbeat_interval_millis: u64,
    /// Overrides the derived fail-over grace period.
    stale_after_millis: Option<u64>,
    /// Whether fail-over re-enqueues the trial it failed.
    pub(super) requeue_on_failover: bool,
    /// Maximum encoded bytes in one JSONL header or operation line.
    max_record_bytes: usize,
    /// Maximum encoded bytes in the virtual header-and-operation stream.
    max_journal_bytes: usize,
    /// Maximum encoded bytes in the snapshot side file.
    max_snapshot_bytes: usize,
    /// Maximum decoded operation records.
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
    /// a snapshot every 1024 ops, compaction at the record and byte caps, a
    /// 120 s lock wait, a 60 s local lease observation grace, a 30 s heartbeat
    /// interval and no re-enqueue on fail-over.
    #[must_use]
    pub fn new() -> Self {
        Self {
            worker: WorkerId::new(0),
            clock: Arc::new(SystemClock::new()),
            durability: Durability::default(),
            snapshot_every: Some(DEFAULT_SNAPSHOT_EVERY),
            compaction: true,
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

    /// Whether a mutation whose record would exceed
    /// [`max_records`](Self::max_records) or
    /// [`max_journal_bytes`](Self::max_journal_bytes) first compacts the
    /// journal (on by default).
    ///
    /// Compaction replaces the journal's records with one record holding the
    /// state they built, so both caps bound the live journal rather than its
    /// lifetime. It runs only when the compacted journal fits in half the byte
    /// cap; otherwise, and with this off, the mutation fails with
    /// [`ResourceLimit`](crate::error::Error::ResourceLimit).
    /// [`JournalStorage::compact`] compacts on demand either way.
    #[must_use]
    pub const fn compaction(mut self, compact: bool) -> Self {
        self.compaction = compact;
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
    ///
    /// The system runtime attempts active-lease renewal every second, but
    /// scheduling and storage I/O can stretch that interval. Choose a positive
    /// grace longer than the renewal cadence with margin for both; a shorter
    /// grace can fail over live work. Zero deliberately permits fail-over on
    /// the next sweep after its initial observation, accepting that race.
    /// These are operating cautions, not timing guarantees.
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
    /// line, including fixed envelope fields, and in one state document: the
    /// snapshot side file and a compaction base. Default 8,388,608.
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

    /// Caps decoded Journal operation records. A state document's entries and
    /// identifier counters are capped by
    /// [`max_record_entries`](Self::max_record_entries) instead.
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
    pub(super) fn limits(&self) -> JournalLimits {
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
    pub(super) fn grace_millis(&self) -> u64 {
        self.stale_after_millis
            .unwrap_or_else(|| self.heartbeat_interval_millis.saturating_mul(2))
    }
}
