use crate::attrs::UserAttrs;
use crate::id::{StudyId, TrialId, WorkerId};
use crate::space::Distribution;
use crate::storage::{
    OutboxEffectKey, OutboxKey, OutboxRecord, Scope, StateBlob, TrialReservation,
};
use crate::study_data::StudyConfig;
use crate::trial::FrozenTrial;
#[cfg(test)]
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

/// Everything one study owns.
#[derive(Debug, Clone)]
pub(super) struct StudyEntry {
    pub(super) cfg: StudyConfig,
    /// User-owned JSON metadata, independent of immutable configuration.
    pub(super) user_attrs: UserAttrs,
    /// The next [`crate::id::TrialNumber`] to hand out — contiguous, starting at 0.
    pub(super) next_number: u64,
    /// The study's change-log head. Every trial mutation bumps it by one.
    pub(super) seq: u64,
    /// The study's trials, in creation (= number) order.
    pub(super) trials: Vec<TrialId>,
    /// One entry per trial, keyed by its latest committed sequence.
    pub(super) updates: BTreeMap<u64, TrialId>,
    /// The first distribution the study ever saw for each parameter name.
    ///
    /// The compatibility check compares against this rather than against the
    /// previous trial's, so a name's identity is fixed by its first use.
    /// [`Distribution::is_compatible_with`] only inspects attributes that may
    /// never drift (variant, `log`, categorical choices), so "first" and
    /// "latest" would reach the same verdict; "first" is simply the cheaper
    /// and more stable of the two.
    pub(super) seen: BTreeMap<String, Distribution>,
    /// Exact constraint vector width, fixed by the first accepted write.
    pub(super) constraint_arity: Option<u32>,
}

/// One trial plus the sequence number of its last change.
#[derive(Debug, Clone)]
pub(super) struct TrialEntry {
    pub(super) study: StudyId,
    pub(super) seq: u64,
    pub(super) trial: FrozenTrial,
}

/// Private ownership state for a lifecycle-managed trial.
///
/// The epoch and heartbeat sequence are capability metadata, not part of the
/// existing serialized `FrozenTrial` shape.
#[derive(Debug, Clone, Copy)]
pub(super) struct LifecycleEntry {
    pub(super) owner: Option<WorkerId>,
    pub(super) epoch: u64,
    pub(super) heartbeat_seq: u64,
}

#[cfg(test)]
std::thread_local! { static OUTBOX_VISITS: Cell<usize> = const { Cell::new(0) }; }

/// Returns and resets how many outbox records this thread's study-scoped
/// lookups have visited.
#[cfg(test)]
pub(super) fn take_outbox_visits() -> usize {
    OUTBOX_VISITS.replace(0)
}

/// The finalization outbox, with each study's keys indexed beside it.
///
/// Records are keyed backend-wide by [`OutboxKey`], which names a trial but
/// not its study, so "this study's outbox" would otherwise scan every study's
/// records. [`insert`](Self::insert) is the only way in and nothing is ever
/// removed, so the index cannot drift from the records; it is cloned with
/// them, which keeps an atomic import's shadow copy consistent too. Callers
/// of [`get_mut`](Self::get_mut) must not change a record's `key`.
#[derive(Debug, Default, Clone)]
pub(super) struct Outboxes {
    pub(super) records: BTreeMap<OutboxKey, OutboxRecord>,
    pub(super) by_study: BTreeMap<StudyId, BTreeSet<OutboxKey>>,
}

impl Outboxes {
    pub(super) fn get(&self, key: &OutboxKey) -> Option<&OutboxRecord> {
        self.records.get(key)
    }

    pub(super) fn get_mut(&mut self, key: &OutboxKey) -> Option<&mut OutboxRecord> {
        self.records.get_mut(key)
    }

    /// Stores `record` under its own key, replacing any earlier revision, and
    /// indexes it under `study`, the owning trial's study.
    pub(super) fn insert(&mut self, study: StudyId, record: OutboxRecord) {
        self.by_study.entry(study).or_default().insert(record.key);
        self.records.insert(record.key, record);
    }

    /// Every record, in key order.
    pub(super) fn values(&self) -> impl Iterator<Item = &OutboxRecord> {
        self.records.values()
    }

    /// `trial`'s records, in key order, without visiting another trial's.
    pub(super) fn of_trial(
        &self,
        trial: TrialId,
    ) -> impl Iterator<Item = (&OutboxKey, &OutboxRecord)> {
        let first = OutboxKey::new(trial, WorkerId::new(0), 0);
        let last = OutboxKey::new(trial, WorkerId::new(u64::MAX), u64::MAX);
        self.records.range(first..=last).inspect(|_| {
            #[cfg(test)]
            OUTBOX_VISITS.set(OUTBOX_VISITS.get() + 1);
        })
    }

    /// `study`'s records, in key order, without visiting another study's.
    pub(super) fn of_study(
        &self,
        study: StudyId,
    ) -> impl Iterator<Item = (&OutboxKey, &OutboxRecord)> {
        self.by_study
            .get(&study)
            .into_iter()
            .flatten()
            .filter_map(|key| self.records.get_key_value(key))
            .inspect(|_| {
                #[cfg(test)]
                OUTBOX_VISITS.set(OUTBOX_VISITS.get() + 1);
            })
    }
}

/// The whole backend's state, guarded by one lock.
#[derive(Debug, Default, Clone)]
pub(super) struct Inner {
    pub(super) studies: BTreeMap<StudyId, StudyEntry>,
    pub(super) trials: BTreeMap<TrialId, TrialEntry>,
    pub(super) lifecycle: BTreeMap<TrialId, LifecycleEntry>,
    pub(super) states: BTreeMap<Scope, StateBlob>,
    pub(super) outboxes: Outboxes,
    pub(super) replacement_effects: BTreeMap<OutboxEffectKey, TrialReservation>,
    pub(super) next_study: u64,
    pub(super) next_trial: u64,
}
