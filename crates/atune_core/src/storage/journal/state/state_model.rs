//! In-memory structures for replayed journal state.

use crate::attrs::UserAttrs;
use crate::id::{StudyId, TrialId, WorkerId};
use crate::space::Distribution;
use crate::storage::lifecycle::TrialReservation;
use crate::storage::{OutboxEffectKey, OutboxKey, OutboxRecord, Scope, StateBlob};
use crate::study_data::StudyConfig;
use crate::trial::FrozenTrial;
use std::collections::{BTreeMap, BTreeSet};

/// Everything one study owns.
#[derive(Debug)]
pub(super) struct StudyEntry {
    /// The stored configuration, verbatim.
    pub(super) cfg: StudyConfig,
    /// User-owned JSON metadata attached to the study.
    pub(super) user_attrs: UserAttrs,
    /// The next [`TrialNumber`](crate::id::TrialNumber) to hand out — contiguous, starting at 0.
    pub(super) next_number: u64,
    /// The study's change-log head. Every trial mutation bumps it by one.
    pub(super) seq: u64,
    /// The study's trials, in creation (= number) order.
    pub(super) trials: Vec<TrialId>,
    /// Derived latest-change positions; rebuilt from trial entries on snapshot
    /// load and never serialized. The id preserves ties in older snapshots.
    pub(super) updates: BTreeSet<(u64, TrialId)>,
    /// The first distribution the study ever saw for each parameter name.
    pub(super) seen: BTreeMap<String, Distribution>,
    /// Exact constraint vector width, fixed by the first accepted write.
    pub(super) constraint_arity: Option<u32>,
}

/// One trial plus the sequence number of its last change.
#[derive(Debug)]
pub(super) struct TrialEntry {
    /// The owning study.
    pub(super) study: StudyId,
    /// The study-local sequence number of this trial's last change.
    pub(super) seq: u64,
    /// The snapshot itself.
    pub(super) trial: FrozenTrial,
}

/// Durable ownership metadata for a lifecycle-managed trial.
#[derive(Debug, Clone, Copy)]
pub(super) struct LifecycleEntry {
    /// Explicit marker separating capability-managed records from raw CRUD
    /// records. The map contains only `true` entries, but the marker is also
    /// persisted in snapshots so the schema is self-describing.
    pub(super) managed: bool,
    /// The current owner, if the trial is running.
    pub(super) owner: Option<WorkerId>,
    /// The monotonically increasing ownership epoch.
    pub(super) epoch: u64,
    /// The monotonically increasing heartbeat sequence.
    pub(super) heartbeat_seq: u64,
}

/// The whole replayed state of one journal.
#[derive(Debug, Default)]
pub(in crate::storage::journal) struct JournalState {
    /// Studies by identity.
    pub(super) studies: BTreeMap<StudyId, StudyEntry>,
    /// Trials by identity.
    pub(super) trials: BTreeMap<TrialId, TrialEntry>,
    /// Durable ownership metadata for lifecycle-managed trials.
    pub(super) lifecycle: BTreeMap<TrialId, LifecycleEntry>,
    /// State blobs by scope.
    pub(super) states: BTreeMap<Scope, StateBlob>,
    /// Durable terminal-finalization records by trial/owner epoch.
    pub(super) outboxes: BTreeMap<OutboxKey, OutboxRecord>,
    /// Idempotent replacement results keyed by their effect.
    pub(super) replacement_effects: BTreeMap<OutboxEffectKey, TrialReservation>,
    /// The next study identity to hand out.
    pub(super) next_study: u64,
    /// The next trial identity to hand out.
    pub(super) next_trial: u64,
}
