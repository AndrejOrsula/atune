//! The reference in-memory [`Storage`] backend — see [`MemStorage`].
use crate::attrs::{UserAttrs, validate_user_attr_key};
use crate::clock::{Clock, ManualClock};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::space::{Distribution, ParamValue};
use crate::storage::Cursor;
use crate::storage::finalization::{
    FinalizationToken, FinalizationWriteKind, finalization_scope, is_reserved_finalization_scope,
    validate_guarded_access,
};
use crate::storage::lifecycle::named_trial_scope_id;
use crate::storage::{
    AtomicImportStorage, ImportBatch, ImportBatchResult, OutboxEffectKey, OutboxKey, OutboxRecord,
    Scope, SnapshotConsistency, SnapshotRequest, StateBlob, Storage, StorageSnapshot, StudyCatalog,
    StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage, TrialLifecycleStorage,
    TrialReservation, apply_import_batch,
};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

mod lifecycle;

/// Everything one study owns.
#[derive(Debug, Clone)]
struct StudyEntry {
    cfg: StudyConfig,
    /// User-owned JSON metadata, independent of immutable configuration.
    user_attrs: UserAttrs,
    /// The next [`TrialNumber`] to hand out — contiguous, starting at 0.
    next_number: u64,
    /// The study's change-log head. Every trial mutation bumps it by one.
    seq: u64,
    /// The study's trials, in creation (= number) order.
    trials: Vec<TrialId>,
    /// One entry per trial, keyed by its latest committed sequence.
    updates: BTreeMap<u64, TrialId>,
    /// The first distribution the study ever saw for each parameter name.
    ///
    /// The compatibility gate compares against this rather than against the
    /// previous trial's, so a name's identity is fixed by its first use.
    /// [`Distribution::is_compatible_with`] only inspects attributes that may
    /// never drift (variant, `log`, categorical choices), so "first" and
    /// "latest" would reach the same verdict; "first" is simply the cheaper
    /// and more stable of the two.
    seen: BTreeMap<String, Distribution>,
    /// Exact constraint vector width, fixed by the first accepted write.
    constraint_arity: Option<u32>,
}

/// One trial plus the sequence number of its last change.
#[derive(Debug, Clone)]
struct TrialEntry {
    study: StudyId,
    seq: u64,
    trial: FrozenTrial,
}

/// Private ownership state for a lifecycle-managed trial.
///
/// The epoch and heartbeat sequence are capability metadata, not part of the
/// existing serialized `FrozenTrial` shape.
#[derive(Debug, Clone, Copy)]
struct LifecycleEntry {
    owner: Option<WorkerId>,
    epoch: u64,
    heartbeat_seq: u64,
}

#[cfg(test)]
std::thread_local! { static OUTBOX_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// Returns and resets how many outbox records this thread's study-scoped
/// lookups have visited.
#[cfg(test)]
fn take_outbox_visits() -> usize {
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
struct Outboxes {
    records: BTreeMap<OutboxKey, OutboxRecord>,
    by_study: BTreeMap<StudyId, BTreeSet<OutboxKey>>,
}

impl Outboxes {
    fn get(&self, key: &OutboxKey) -> Option<&OutboxRecord> {
        self.records.get(key)
    }

    fn get_mut(&mut self, key: &OutboxKey) -> Option<&mut OutboxRecord> {
        self.records.get_mut(key)
    }

    /// Stores `record` under its own key, replacing any earlier revision, and
    /// indexes it under `study`, the owning trial's study.
    fn insert(&mut self, study: StudyId, record: OutboxRecord) {
        self.by_study.entry(study).or_default().insert(record.key);
        self.records.insert(record.key, record);
    }

    /// Every record, in key order.
    fn values(&self) -> impl Iterator<Item = &OutboxRecord> {
        self.records.values()
    }

    /// `study`'s records, in key order, without visiting another study's.
    fn of_study(&self, study: StudyId) -> impl Iterator<Item = (&OutboxKey, &OutboxRecord)> {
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
struct Inner {
    studies: BTreeMap<StudyId, StudyEntry>,
    trials: BTreeMap<TrialId, TrialEntry>,
    lifecycle: BTreeMap<TrialId, LifecycleEntry>,
    states: BTreeMap<Scope, StateBlob>,
    outboxes: Outboxes,
    replacement_effects: BTreeMap<OutboxEffectKey, TrialReservation>,
    next_study: u64,
    next_trial: u64,
}

/// The reference in-memory [`Storage`] backend: `RwLock`-guarded,
/// copy-on-write reads.
///
/// This is the default backend, the one tests use, the one a `wasm32` build
/// uses, and — because it is the simplest thing that can uphold every
/// invariant the seam states — the **oracle** the journal, sqlite and remote
/// backends are compared against through the shared conformance suite
/// (`atune_core`'s `conformance` feature).
///
/// `Send + Sync` and usable from any number of threads (and from `wasm32`,
/// where there is only one). Nothing is persisted: dropping the value drops
/// the studies.
///
/// # Model
///
/// One `RwLock` around one struct, copy-on-write reads: every read clones the
/// snapshot it returns, so a caller may hold a [`FrozenTrial`] for as long as
/// it likes while other workers advance the study. Writes take the write lock,
/// *validate the whole operation before mutating anything*, and then bump the
/// study's sequence number exactly once. That ordering is what makes
/// [`write_params`](Storage::write_params) atomic and what makes
/// [`sync`](Storage::sync) observe either all of a write or none of it.
///
/// # Time
///
/// Storage never reads a clock of its own. The timestamp the trait passes in
/// ([`heartbeat`](Storage::heartbeat)) is stored verbatim; the two the trait
/// has no parameter for (`created_at_millis`, `finished_at_millis`) come from
/// a [`Clock`] injected at construction. [`MemStorage::new`] injects a
/// [`ManualClock`] frozen at `0`, so the default backend is fully
/// deterministic and `wasm32`-clean; [`MemStorage::with_clock`] takes a real
/// one.
///
/// ```
/// use atune_core::prelude::*;
/// use atune_core::storage::MemStorage;
///
/// let storage = MemStorage::new();
/// let study = storage.create_study(StudyConfig::new("demo").with_seed(7))?;
/// let trial = storage.create_trial(study, None)?;
///
/// assert_eq!(trial.number, TrialNumber::new(0));
/// assert!(storage.try_transition(trial.id, TrialState::Waiting, TrialState::Running)?);
/// storage.set_values(trial.id, &[0.25])?;
/// assert!(storage.try_transition(trial.id, TrialState::Running, TrialState::Complete)?);
///
/// let frozen = storage.get_trial(trial.id)?;
/// assert_eq!(frozen.objective_value(), Some(&[0.25][..]));
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug)]
pub struct MemStorage {
    inner: RwLock<Inner>,
    clock: Arc<dyn Clock>,
}

impl MemStorage {
    /// An empty backend whose clock is frozen at `0`.
    ///
    /// Deterministic on purpose: `created_at_millis` and `finished_at_millis`
    /// are `0` for every trial unless a real clock is injected with
    /// [`with_clock`](MemStorage::with_clock).
    #[must_use]
    pub fn new() -> Self {
        Self::with_clock(Arc::new(ManualClock::new(0)))
    }

    /// An empty backend that stamps trials from `clock`.
    ///
    /// The clock is only ever consulted for the two timestamps the [`Storage`]
    /// trait has no parameter for: a trial's creation time and its completion
    /// time. [`Storage::heartbeat`]'s timestamp always comes from the caller.
    #[must_use]
    pub fn with_clock(clock: Arc<dyn Clock>) -> Self {
        Self {
            inner: RwLock::new(Inner::default()),
            clock,
        }
    }

    /// The number of studies currently stored.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the internal lock is poisoned.
    pub fn study_count(&self) -> Result<usize> {
        Ok(self.read()?.studies.len())
    }

    /// The number of trials currently stored, across all studies.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the internal lock is poisoned.
    pub fn trial_count(&self) -> Result<usize> {
        Ok(self.read()?.trials.len())
    }

    fn read(&self) -> Result<RwLockReadGuard<'_, Inner>> {
        self.inner.read().map_err(|_| poisoned())
    }

    fn write(&self) -> Result<RwLockWriteGuard<'_, Inner>> {
        self.inner.write().map_err(|_| poisoned())
    }
}

impl Default for MemStorage {
    fn default() -> Self {
        Self::new()
    }
}

fn poisoned() -> Error {
    Error::Storage("in-memory storage lock is poisoned".into())
}

fn no_study(study: StudyId) -> Error {
    Error::NotFound(format!("{study}"))
}

fn no_trial(trial: TrialId) -> Error {
    Error::NotFound(format!("{trial}"))
}

fn overflow(what: &str) -> Error {
    Error::Storage(format!("{what} counter overflowed"))
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} requires the trial lifecycle capability"))
}

fn finalization_blob(inner: &Inner, study: StudyId) -> Option<&StateBlob> {
    inner.states.get(&finalization_scope(study))
}

fn validate_finalization_access(
    inner: &Inner,
    study: StudyId,
    owner: Option<FinalizationToken>,
    kind: FinalizationWriteKind,
) -> Result<()> {
    validate_guarded_access(finalization_blob(inner, study), study, owner, kind)
}

fn managed_trial_for_scope(inner: &Inner, scope: &Scope) -> Option<TrialId> {
    match scope {
        Scope::Trial(trial) if inner.lifecycle.contains_key(trial) => Some(*trial),
        Scope::Named(study, name) => {
            let trial = named_trial_scope_id(name)?;
            let entry = inner.trials.get(&trial)?;
            (entry.study == *study && inner.lifecycle.contains_key(&trial)).then_some(trial)
        }
        Scope::Study(_) | Scope::Sampler(_) | Scope::Scheduler(_) | Scope::Trial(_) => None,
    }
}

impl Inner {
    /// Applies one write to one trial, atomically.
    ///
    /// The order is load → reject finished → reserve the next sequence number
    /// → run `edit` → commit. `edit` is the only thing that may mutate, and if
    /// it returns an error nothing has been committed: the sequence number is
    /// not advanced and the trial keeps whatever `edit` left it with, which by
    /// construction is its previous content (every `edit` below validates
    /// before it writes).
    fn write_trial<F>(&mut self, id: TrialId, what: &str, edit: F) -> Result<()>
    where
        F: FnOnce(&mut FrozenTrial, &mut StudyEntry) -> Result<()>,
    {
        if self.lifecycle.contains_key(&id) {
            return Err(unsupported(what));
        }
        let entry = self.trials.get_mut(&id).ok_or_else(|| no_trial(id))?;
        if entry.trial.state.is_finished() {
            return Err(Error::Conflict(format!(
                "{what}: {id} is {:?} and finished trials are immutable",
                entry.trial.state
            )));
        }
        let study = self
            .studies
            .get_mut(&entry.study)
            .ok_or_else(|| no_study(entry.study))?;
        let next_seq = study
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;

        edit(&mut entry.trial, study)?;

        study.updates.remove(&entry.seq);
        study.updates.insert(next_seq, id);
        study.seq = next_seq;
        entry.seq = next_seq;
        Ok(())
    }
}

/// Inserts one validated study while the caller holds the backend's write
/// lock. Keeping allocation here lets the base Storage operation and the
/// catalog's create-if-empty operation share the same identity path.
fn insert_study(inner: &mut Inner, cfg: StudyConfig) -> Result<StudyId> {
    let raw = inner.next_study;
    let next_study = raw.checked_add(1).ok_or_else(|| overflow("study id"))?;
    let id = StudyId::new(raw);
    inner.next_study = next_study;
    inner.studies.insert(
        id,
        StudyEntry {
            cfg,
            user_attrs: UserAttrs::new(),
            next_number: 0,
            seq: 0,
            trials: Vec::new(),
            updates: BTreeMap::new(),
            seen: BTreeMap::new(),
            constraint_arity: None,
        },
    );
    Ok(id)
}

impl Storage for MemStorage {
    fn backing_paths(&self) -> Option<Vec<std::path::PathBuf>> {
        Some(Vec::new())
    }

    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        // Defence in depth, and unreachable through any public API today:
        // `StudyConfig`'s fields are private, its builders validate, and its
        // deserializer goes through a validating `TryFrom`, so an invalid one
        // cannot be constructed. The check stays because the `Storage` contract
        // promises `Error::InvalidSpace` here and a future constructor (or a
        // hand-rolled `Deserialize`) must not be able to slip past it.
        cfg.validate()?;
        let mut guard = self.write()?;
        insert_study(&mut guard, cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        let guard = self.read()?;
        guard
            .studies
            .get(&study)
            .map(|entry| entry.cfg.clone())
            .ok_or_else(|| no_study(study))
    }

    fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        let guard = self.read()?;
        guard
            .studies
            .get(&study)
            .map(|entry| entry.user_attrs.clone())
            .ok_or_else(|| no_study(study))
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        validate_user_attr_key(key)?;
        let mut guard = self.write()?;
        guard
            .studies
            .get_mut(&study)
            .ok_or_else(|| no_study(study))?
            .user_attrs
            .insert(key.to_owned(), value);
        Ok(())
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        let now = self.clock.now_millis();
        let mut guard = self.write()?;
        let inner = &mut *guard;

        let entry = inner
            .studies
            .get_mut(&study)
            .ok_or_else(|| no_study(study))?;
        // Reserve everything before mutating: an overflow must leave the study
        // exactly as it was rather than half-advanced.
        let number = entry.next_number;
        let next_number = number
            .checked_add(1)
            .ok_or_else(|| overflow("trial number"))?;
        let next_seq = entry
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        let raw_id = inner.next_trial;
        let next_trial = raw_id.checked_add(1).ok_or_else(|| overflow("trial id"))?;

        let id = TrialId::new(raw_id);
        let mut trial = FrozenTrial::new(id, TrialNumber::new(number), study, now);
        if let Some(template) = template {
            // The fixed parameters of an enqueued (or forked) trial are known
            // before sampling. Their distributions are not, so they are not
            // recorded here and do not participate in the compatibility gate
            // until a `write_params` supplies them.
            trial.params = template.fixed;
            // The fork reference is recorded verbatim and not resolved: storage
            // never follows the link, and validating it would only invent a
            // failure mode.
            trial.parent = template.parent;
        }

        let entry = inner
            .studies
            .get_mut(&study)
            .ok_or_else(|| no_study(study))?;
        entry.next_number = next_number;
        entry.seq = next_seq;
        entry.trials.push(id);
        entry.updates.insert(next_seq, id);
        inner.next_trial = next_trial;
        inner.trials.insert(
            id,
            TrialEntry {
                study,
                seq: next_seq,
                trial,
            },
        );

        Ok(TrialRecord {
            id,
            number: TrialNumber::new(number),
            study,
            state: TrialState::Waiting,
            created_at_millis: now,
        })
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        let now = self.clock.now_millis();
        let mut guard = self.write()?;
        let inner = &mut *guard;

        if inner.lifecycle.contains_key(&trial) {
            return Err(unsupported("try_transition"));
        }

        let entry = inner
            .trials
            .get_mut(&trial)
            .ok_or_else(|| no_trial(trial))?;
        // Losing a race is normal and is *not* an error — including when the
        // trial has meanwhile finished. This check comes first so that a stale
        // `from` can never be reported as an illegal transition.
        if entry.trial.state != from {
            return Ok(false);
        }
        if !from.can_transition_to(to) {
            return Err(Error::Conflict(format!(
                "{trial}: {from:?} -> {to:?} is not a legal transition"
            )));
        }

        let study = inner
            .studies
            .get_mut(&entry.study)
            .ok_or_else(|| no_study(entry.study))?;
        let next_seq = study
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;

        entry.trial.state = to;
        if to.is_finished() {
            entry.trial.finished_at_millis = Some(now);
        }
        study.updates.remove(&entry.seq);
        study.updates.insert(next_seq, trial);
        study.seq = next_seq;
        entry.seq = next_seq;
        Ok(true)
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        let mut guard = self.write()?;
        guard.write_trial(trial, "write_params", |record, study| {
            // ---- validate the whole batch, mutating nothing ----------------
            let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
            for (name, dist, value) in batch {
                dist.validate()?;
                let recorded = study
                    .seen
                    .get(name.as_str())
                    .or_else(|| in_batch.get(name.as_str()).copied());
                if let Some(previous) = recorded
                    && !previous.is_compatible_with(dist)
                {
                    return Err(Error::Incompatible {
                        param: name.clone(),
                        reason: format!("recorded as {previous:?}, written as {dist:?}"),
                    });
                }
                if !dist.contains(value) {
                    return Err(Error::OutOfRange {
                        param: name.clone(),
                        detail: format!("{value:?} is not in the support of {dist:?}"),
                    });
                }
                in_batch.entry(name.as_str()).or_insert(dist);
            }

            // ---- commit ----------------------------------------------------
            for (name, dist, value) in batch {
                record.params.insert(name.clone(), *value);
                record.distributions.insert(name.clone(), dist.clone());
                study
                    .seen
                    .entry(name.clone())
                    .or_insert_with(|| dist.clone());
            }
            Ok(())
        })
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        let mut guard = self.write()?;
        guard.write_trial(trial, "report", |record, _study| {
            // A repeated step **overwrites in place**: reports are a map from
            // step to values, presented in acceptance order. Re-reporting a
            // step therefore never grows the vector and never moves an earlier
            // step behind a later one, so `last_intermediate()` keeps meaning
            // "the most advanced report accepted so far" — which is what the
            // pruned-trial objective rule rests on.
            if let Some(slot) = record
                .intermediates
                .iter_mut()
                .find(|(existing, _)| *existing == step)
            {
                slot.1 = values.to_vec();
            } else {
                record.intermediates.push((step, values.to_vec()));
            }
            Ok(())
        })
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        let mut guard = self.write()?;
        guard.write_trial(trial, "set_values", |record, study| {
            let expected = study.cfg.directions().len();
            if values.len() != expected {
                return Err(Error::Conflict(format!(
                    "set_values: study declares {expected} objective(s), got {}",
                    values.len()
                )));
            }
            record.values = Some(values.to_vec());
            Ok(())
        })
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        let mut guard = self.write()?;
        guard.write_trial(trial, "set_error", |record, _study| {
            // Verbatim, and replacing rather than appending: the last thing
            // that went wrong is what the record should say.
            record.error = Some(message.to_owned());
            Ok(())
        })
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        let mut guard = self.write()?;
        guard.write_trial(trial, "heartbeat", |record, _study| {
            // Verbatim: storage never substitutes a clock reading of its own.
            record.heartbeat_millis = Some(now_millis);
            Ok(())
        })
    }

    fn set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        validate_user_attr_key(key)?;
        self.write()?
            .write_trial(trial, "set_trial_user_attr", |frozen, _| {
                frozen.user_attrs.insert(key.to_owned(), value);
                Ok(())
            })
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        let mut guard = self.write()?;
        if let Some(trial) = managed_trial_for_scope(&guard, &scope) {
            return Err(unsupported(&format!("put_state for {trial}")));
        }
        match &scope {
            Scope::Study(study)
            | Scope::Sampler(study)
            | Scope::Scheduler(study)
            | Scope::Named(study, _) => {
                if !guard.studies.contains_key(study) {
                    return Err(no_study(*study));
                }
                if is_reserved_finalization_scope(&scope, *study) {
                    return Err(Error::Unsupported(
                        "finalization ownership state is reserved".into(),
                    ));
                }
                if matches!(&scope, Scope::Sampler(_) | Scope::Scheduler(_)) {
                    validate_finalization_access(
                        &guard,
                        *study,
                        None,
                        FinalizationWriteKind::CanonicalStateReplacement,
                    )?;
                }
            }
            Scope::Trial(trial) => {
                if !guard.trials.contains_key(trial) {
                    return Err(no_trial(*trial));
                }
            }
        }
        guard.states.insert(scope, blob);
        Ok(())
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        Ok(self.read()?.states.get(&scope).cloned())
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let guard = self.read()?;
        let entry = guard
            .studies
            .get(&request.study())
            .ok_or_else(|| no_study(request.study()))?;
        let deltas: Vec<TrialDelta> = entry
            .updates
            .range((Excluded(request.cursor().get()), Unbounded))
            .filter_map(|(seq, id)| {
                guard
                    .trials
                    .get(id)
                    .map(|trial| TrialDelta::new(*seq, trial.trial.clone()))
            })
            .collect();
        let cursor = Cursor::new(entry.seq.max(request.cursor().get()));

        let mut scopes = request.concrete_scopes(&deltas);
        for scope in guard.states.keys() {
            let Scope::Named(study, name) = scope else {
                continue;
            };
            if *study == request.study()
                && request
                    .named_prefixes()
                    .any(|prefix| name.starts_with(prefix))
            {
                scopes.insert(scope.clone());
            }
        }
        let states = scopes
            .into_iter()
            .filter_map(|scope| guard.states.get(&scope).cloned().map(|blob| (scope, blob)))
            .collect();

        let mut outboxes = Vec::new();
        if request.includes_outbox() {
            for (key, record) in guard.outboxes.of_study(request.study()) {
                let trial = guard
                    .trials
                    .get(&key.trial_id())
                    .ok_or_else(|| no_trial(key.trial_id()))?;
                if trial.study == request.study() {
                    outboxes.push(record.clone());
                }
            }
        }

        Ok(StorageSnapshot::new(
            deltas,
            cursor,
            states,
            outboxes,
            SnapshotConsistency::Atomic,
        ))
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

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        let guard = self.read()?;
        let entry = guard.studies.get(&study).ok_or_else(|| no_study(study))?;

        let deltas = entry
            .updates
            .range((Excluded(cursor.get()), Unbounded))
            .filter_map(|(seq, id)| {
                guard
                    .trials
                    .get(id)
                    .map(|trial| TrialDelta::new(*seq, trial.trial.clone()))
            })
            .collect();

        // Monotone by contract, and equal to the input exactly when nothing is
        // new — including when the caller hands in a cursor from the future.
        Ok((deltas, Cursor::new(entry.seq.max(cursor.get()))))
    }

    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        let guard = self.read()?;
        let entry = guard.studies.get(&study).ok_or_else(|| no_study(study))?;

        let mut changed = entry.updates.range((Excluded(cursor.get()), Unbounded));
        let limit = if max_trials == 0 {
            usize::MAX
        } else {
            max_trials
        };
        let deltas: Vec<TrialDelta> = changed
            .by_ref()
            .take(limit)
            .filter_map(|(seq, id)| {
                guard
                    .trials
                    .get(id)
                    .map(|trial| TrialDelta::new(*seq, trial.trial.clone()))
            })
            .collect();
        let more = changed.next().is_some();

        let page = if more {
            deltas.last().map_or(cursor, |delta| Cursor::new(delta.seq))
        } else {
            Cursor::new(entry.seq.max(cursor.get()))
        };
        Ok(SyncPage {
            deltas,
            cursor: page,
            more,
        })
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        let guard = self.read()?;
        guard
            .trials
            .get(&trial)
            .map(|entry| entry.trial.clone())
            .ok_or_else(|| no_trial(trial))
    }
}

impl AtomicImportStorage for MemStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        let mut guard = self.write()?;
        let shadow = Self {
            inner: RwLock::new(guard.clone()),
            clock: Arc::clone(&self.clock),
        };
        let result = apply_import_batch(&shadow, batch)?;
        let committed = shadow.inner.into_inner().map_err(|_| poisoned())?;
        *guard = committed;
        Ok(result)
    }
}

impl StudyCatalog for MemStorage {
    fn create_if_empty(&self, cfg: StudyConfig) -> Result<StudyCreateOutcome> {
        cfg.validate()?;
        let mut guard = self.write()?;
        if !guard.studies.is_empty() {
            return Ok(StudyCreateOutcome::Occupied);
        }
        Ok(StudyCreateOutcome::Created(insert_study(&mut guard, cfg)?))
    }

    fn list_studies(&self) -> Result<Vec<StudySummary>> {
        let guard = self.read()?;
        Ok(guard
            .studies
            .iter()
            .map(|(id, entry)| StudySummary::new(*id, entry.cfg.name()))
            .collect())
    }

    fn find_by_name(&self, name: &str) -> Result<StudyLoadOutcome> {
        let guard = self.read()?;
        let mut found = None;
        for (id, entry) in &guard.studies {
            if entry.cfg.name() != name {
                continue;
            }
            if found.is_some() {
                return Ok(StudyLoadOutcome::Conflict);
            }
            found = Some(*id);
        }
        Ok(found.map_or(StudyLoadOutcome::NotFound, StudyLoadOutcome::Loaded))
    }
}

#[cfg(test)]
mod tests {
    use super::MemStorage;
    use crate::clock::ManualClock;
    use crate::error::Error;
    use crate::id::TrialId;
    use crate::space::{Distribution, ParamValue};
    use crate::storage::{
        AtomicImportStorage, Cursor, ImportBatch, ImportStudy, Scope, StateBlob, Storage,
    };
    use crate::study::{Direction, StudyConfig};
    use crate::trial::{TrialState, TrialTemplate};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    #[test]
    fn indexed_sync_matches_trial_scan_after_every_mutation() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(StudyConfig::new("sequence-index"))
            .unwrap();
        let other = storage
            .create_study(StudyConfig::new("other-index"))
            .unwrap();
        storage.create_trial(other, None).unwrap();
        let mut ids = Vec::new();
        for _ in 0..17 {
            ids.push(storage.create_trial(study, None).unwrap().id);
        }
        for round in 0..3_u64 {
            for index in 0..17_usize {
                let id = ids[(index * 7) % 17];
                storage.heartbeat(id, round).unwrap();
                storage.report(id, round, &[0.5]).unwrap();
                if round == 2 {
                    storage
                        .try_transition(id, TrialState::Waiting, TrialState::Running)
                        .unwrap();
                    storage.set_values(id, &[0.25]).unwrap();
                    storage
                        .try_transition(id, TrialState::Running, TrialState::Complete)
                        .unwrap();
                }
                let (expected, head) = {
                    let guard = storage.read().unwrap();
                    let entry = &guard.studies[&study];
                    assert_eq!(entry.updates.len(), entry.trials.len());
                    let mut scan: Vec<_> = guard
                        .trials
                        .values()
                        .filter(|trial| trial.study == study)
                        .map(|trial| crate::trial::TrialDelta::new(trial.seq, trial.trial.clone()))
                        .collect();
                    scan.sort_unstable_by_key(|delta| delta.seq);
                    (scan, entry.seq)
                };
                for raw_cursor in [0, head / 2, head, u64::MAX] {
                    let cursor = Cursor::new(raw_cursor);
                    let scan: Vec<_> = expected
                        .iter()
                        .filter(|delta| delta.seq > raw_cursor)
                        .collect();
                    let (actual, next) = storage.sync(study, cursor).unwrap();
                    assert_eq!(next.get(), head.max(raw_cursor));
                    assert_eq!(actual.len(), scan.len());
                    assert!(
                        actual
                            .iter()
                            .zip(&scan)
                            .all(|(a, b)| a.seq == b.seq && a.trial == b.trial)
                    );
                    let page = storage.sync_limited(study, cursor, 2).unwrap();
                    assert_eq!(page.more, scan.len() > 2);
                    assert_eq!(page.deltas.len(), scan.len().min(2));
                    assert!(
                        page.deltas
                            .iter()
                            .zip(&scan)
                            .all(|(a, b)| a.seq == b.seq && a.trial == b.trial)
                    );
                }
            }
        }
    }

    // ---- the shared conformance battery ------------------------------------
    //
    // `MemStorage` is the oracle, so it runs every named check as its own
    // `#[test]` through the very macro that out-of-tree backends use.
    crate::storage_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);
    crate::lifecycle_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);
    crate::lifecycle_state_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);
    crate::outbox_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);

    /// Guards against the concurrency checks silently degrading to no-ops in
    /// the build that is actually gated.
    #[cfg(feature = "system")]
    #[test]
    fn the_gated_build_really_runs_the_concurrent_checks() {
        assert!(
            crate::storage::conformance::runs_concurrent_checks(),
            "the `system` build must exercise the racy invariants, not skip them"
        );
    }

    #[test]
    fn the_aggregate_runner_is_green_too() {
        let factory = || Box::new(MemStorage::new()) as Box<dyn Storage>;
        crate::storage::conformance::run_all(&factory);
    }

    // ---- behaviour beyond the shared contract -------------------------------

    fn storage_with_study() -> (MemStorage, crate::id::StudyId) {
        let storage = MemStorage::new();
        let study = storage.create_study(StudyConfig::new("s")).unwrap();
        (storage, study)
    }

    #[test]
    fn the_default_clock_is_frozen_at_zero() {
        let (storage, study) = storage_with_study();
        let trial = storage.create_trial(study, None).unwrap();
        assert_eq!(trial.created_at_millis, 0);
        assert!(
            storage
                .try_transition(trial.id, TrialState::Waiting, TrialState::Failed)
                .unwrap()
        );
        assert_eq!(
            storage.get_trial(trial.id).unwrap().finished_at_millis,
            Some(0)
        );
        assert_eq!(MemStorage::default().study_count().unwrap(), 0);
    }

    #[test]
    fn an_injected_clock_stamps_creation_and_completion() {
        let clock = Arc::new(ManualClock::new(1_000));
        let storage = MemStorage::with_clock(Arc::<ManualClock>::clone(&clock));
        let study = storage.create_study(StudyConfig::new("s")).unwrap();

        let trial = storage.create_trial(study, None).unwrap();
        assert_eq!(trial.created_at_millis, 1_000);

        clock.advance(500);
        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage.set_values(trial.id, &[1.0]).unwrap();
        // The heartbeat timestamp is the caller's, never the clock's.
        storage.heartbeat(trial.id, 7).unwrap();
        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Complete)
            .unwrap();

        let frozen = storage.get_trial(trial.id).unwrap();
        assert_eq!(frozen.created_at_millis, 1_000);
        assert_eq!(frozen.finished_at_millis, Some(1_500));
        assert_eq!(frozen.heartbeat_millis, Some(7));
    }

    #[test]
    fn counts_track_what_was_created() {
        let (storage, study) = storage_with_study();
        assert_eq!(storage.study_count().unwrap(), 1);
        assert_eq!(storage.trial_count().unwrap(), 0);
        storage.create_trial(study, None).unwrap();
        storage.create_trial(study, None).unwrap();
        assert_eq!(storage.trial_count().unwrap(), 2);
    }

    #[test]
    fn a_template_preloads_fixed_parameters() {
        let (storage, study) = storage_with_study();
        let mut fixed = crate::space::Assignment::new();
        fixed.insert("lr", ParamValue::F64(0.5));
        let record = storage
            .create_trial(study, Some(TrialTemplate::fixed(fixed)))
            .unwrap();

        let frozen = storage.get_trial(record.id).unwrap();
        assert_eq!(frozen.params.get("lr"), Some(&ParamValue::F64(0.5)));
        assert!(
            frozen.distributions.is_empty(),
            "a template carries no distributions"
        );

        assert_eq!(
            frozen.parent, None,
            "an enqueued trial is not a fork of anything"
        );

        // A fork's parent is persisted verbatim onto the snapshot.
        let mut mutation = crate::space::Assignment::new();
        mutation.insert("lr", ParamValue::F64(0.25));
        let forked = storage
            .create_trial(study, Some(TrialTemplate::fork(record.id, mutation)))
            .unwrap();
        assert_eq!(forked.number.get(), 1);
        let child = storage.get_trial(forked.id).unwrap();
        assert_eq!(child.parent, Some(record.id));
        assert_eq!(child.params.get("lr"), Some(&ParamValue::F64(0.25)));

        // An unresolvable parent is recorded rather than validated: storage
        // never follows the link.
        let orphan = storage
            .create_trial(
                study,
                Some(TrialTemplate::fork(
                    TrialId::new(u64::MAX),
                    crate::space::Assignment::new(),
                )),
            )
            .unwrap();
        assert_eq!(
            storage.get_trial(orphan.id).unwrap().parent,
            Some(TrialId::new(u64::MAX))
        );
    }

    /// The failure path the study loop walks: record the message, *then*
    /// transition — a finished trial is immutable, so the other order would
    /// lose the text.
    #[test]
    fn set_error_records_the_message_before_the_trial_is_failed() {
        let (storage, study) = storage_with_study();
        let trial = storage.create_trial(study, None).unwrap();
        assert_eq!(storage.get_trial(trial.id).unwrap().error, None);

        storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
            .unwrap();
        storage
            .set_error(trial.id, "objective panicked: /0")
            .unwrap();
        assert_eq!(
            storage.get_trial(trial.id).unwrap().error.as_deref(),
            Some("objective panicked: /0")
        );

        // A second call replaces rather than appends.
        storage.set_error(trial.id, "retry 2: OOM").unwrap();
        assert_eq!(
            storage.get_trial(trial.id).unwrap().error.as_deref(),
            Some("retry 2: OOM")
        );

        storage
            .try_transition(trial.id, TrialState::Running, TrialState::Failed)
            .unwrap();
        let failed = storage.get_trial(trial.id).unwrap();
        assert_eq!(failed.state, TrialState::Failed);
        assert_eq!(
            failed.error.as_deref(),
            Some("retry 2: OOM"),
            "a failed trial keeps its error text"
        );

        // …and is immutable afterwards, this method included.
        assert!(matches!(
            storage.set_error(trial.id, "too late").unwrap_err(),
            Error::Conflict(_)
        ));
        assert!(matches!(
            storage
                .set_error(TrialId::new(u64::MAX), "ghost")
                .unwrap_err(),
            Error::NotFound(_)
        ));
    }

    /// `create_study`'s `cfg.validate()?` is deliberate defence in depth, and
    /// today it is unreachable: an invalid [`StudyConfig`] can be neither
    /// built nor deserialized, so no caller can present one. This test asserts
    /// exactly that — both routes are closed — rather than pretending to
    /// exercise the gate.
    #[test]
    fn an_invalid_study_config_can_be_neither_built_nor_deserialized() {
        // Route 1: the builder. A directionless study cannot rank anything.
        assert!(matches!(
            StudyConfig::new("s").with_directions([]),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            StudyConfig::new("s")
                .with_metric_names(["only-one"])
                .and_then(|cfg| cfg.with_directions([Direction::Minimize, Direction::Maximize])),
            Err(Error::InvalidSpace(_))
        ));

        // Route 2: deserialization, which runs the same validation through a
        // `TryFrom` mirror rather than filling the fields directly.
        for raw in [
            r#"{"name":"s","directions":[],"seed":0,"space":null,"resource_unit":"Steps","metric_names":null}"#,
            r#"{"name":"s","directions":["Minimize"],"seed":0,"space":null,"resource_unit":"Steps","metric_names":["a","b"]}"#,
        ] {
            match serde_json::from_str::<StudyConfig>(raw) {
                Err(_) => {}
                Ok(_) => panic!("deserialization must validate: {raw}"),
            }
        }

        // And a *valid* deserialized configuration is accepted, so the gate is
        // not rejecting everything either.
        let good: StudyConfig = serde_json::from_str(
            r#"{"name":"s","directions":["Minimize"],"seed":0,"space":null,"resource_unit":"Steps","metric_names":null}"#,
        )
        .unwrap();
        MemStorage::new()
            .create_study(good)
            .expect("valid study is created");
        assert_eq!(storage_with_study().0.study_count().unwrap(), 1);
    }

    #[test]
    fn two_studies_do_not_share_names_ids_or_numbering() {
        let storage = MemStorage::new();
        let a = storage.create_study(StudyConfig::new("same")).unwrap();
        let b = storage.create_study(StudyConfig::new("same")).unwrap();
        assert_ne!(a, b, "duplicate names are allowed, duplicate ids are not");
        assert_eq!(storage.create_trial(a, None).unwrap().number.get(), 0);
        assert_eq!(storage.create_trial(b, None).unwrap().number.get(), 0);
        assert_eq!(storage.create_trial(a, None).unwrap().number.get(), 1);
    }

    fn import_studies(names: &[&str]) -> ImportBatch {
        ImportBatch {
            studies: names
                .iter()
                .map(|name| ImportStudy {
                    config: StudyConfig::new(*name),
                    user_attrs: BTreeMap::default(),
                })
                .collect(),
            trials: Vec::new(),
        }
    }

    #[test]
    fn atomic_import_keeps_empty_destination_allocator_on_first_study_overflow() {
        let storage = MemStorage::new();
        {
            let mut inner = storage.inner.write().unwrap();
            inner.next_study = u64::MAX;
        }

        let error = storage
            .import_batch(&import_studies(&["first"]))
            .unwrap_err();
        assert!(
            matches!(error, Error::Storage(reason) if reason.contains("study id counter overflowed"))
        );
        let inner = storage.inner.read().unwrap();
        assert_eq!(inner.next_study, u64::MAX);
        assert!(inner.studies.is_empty());
        assert!(inner.trials.is_empty());
    }

    #[test]
    fn atomic_import_keeps_existing_data_and_allocator_on_later_study_overflow() {
        let storage = MemStorage::new();
        let existing = storage.create_study(StudyConfig::new("existing")).unwrap();
        storage
            .set_study_user_attr(existing, "retained", serde_json::json!("yes"))
            .unwrap();
        let trial = storage.create_trial(existing, None).unwrap();
        let before_trial = storage.get_trial(trial.id).unwrap();

        {
            let mut inner = storage.inner.write().unwrap();
            inner.next_study = u64::MAX - 1;
        }
        let error = storage
            .import_batch(&import_studies(&["first", "second"]))
            .unwrap_err();
        assert!(
            matches!(error, Error::Storage(reason) if reason.contains("study id counter overflowed"))
        );

        let inner = storage.inner.read().unwrap();
        assert_eq!(inner.next_study, u64::MAX - 1);
        assert_eq!(inner.studies.len(), 1);
        assert_eq!(inner.trials.len(), 1);
        drop(inner);
        assert_eq!(storage.study_config(existing).unwrap().name(), "existing");
        assert_eq!(
            storage.study_user_attrs(existing).unwrap()["retained"],
            serde_json::json!("yes")
        );
        assert_eq!(storage.get_trial(trial.id).unwrap(), before_trial);
    }

    /// Beyond the shared contract: a value that its own distribution does not
    /// contain is rejected, and nothing is written.
    #[test]
    fn write_params_rejects_values_outside_their_distribution() {
        let (storage, study) = storage_with_study();
        let trial = storage.create_trial(study, None).unwrap();
        let err = storage
            .write_params(
                trial.id,
                &[(
                    "lr".into(),
                    Distribution::float(0.0, 1.0).unwrap(),
                    ParamValue::F64(9.0),
                )],
            )
            .unwrap_err();
        assert!(matches!(err, Error::OutOfRange { .. }), "got {err:?}");
        assert!(storage.get_trial(trial.id).unwrap().params.is_empty());

        // …as is a value of the wrong kind.
        let err = storage
            .write_params(
                trial.id,
                &[(
                    "lr".into(),
                    Distribution::float(0.0, 1.0).unwrap(),
                    ParamValue::I64(0),
                )],
            )
            .unwrap_err();
        assert!(matches!(err, Error::OutOfRange { .. }), "got {err:?}");
    }

    #[test]
    fn write_params_rejects_a_malformed_distribution() {
        let (storage, study) = storage_with_study();
        let trial = storage.create_trial(study, None).unwrap();
        let malformed = Distribution::Float {
            low: 1.0,
            high: 0.0,
            log: false,
            step: None,
        };
        let err = storage
            .write_params(trial.id, &[("x".into(), malformed, ParamValue::F64(0.5))])
            .unwrap_err();
        assert!(matches!(err, Error::InvalidSpace(_)), "got {err:?}");
    }

    #[test]
    fn a_repeated_name_inside_one_batch_uses_the_last_value() {
        let (storage, study) = storage_with_study();
        let trial = storage.create_trial(study, None).unwrap();
        let dist = Distribution::float(0.0, 1.0).unwrap();
        storage
            .write_params(
                trial.id,
                &[
                    ("lr".into(), dist.clone(), ParamValue::F64(0.1)),
                    ("lr".into(), dist, ParamValue::F64(0.9)),
                ],
            )
            .unwrap();
        assert_eq!(
            storage.get_trial(trial.id).unwrap().params.get("lr"),
            Some(&ParamValue::F64(0.9))
        );
    }

    #[test]
    fn the_compatibility_gate_also_fires_inside_one_batch() {
        let (storage, study) = storage_with_study();
        let trial = storage.create_trial(study, None).unwrap();
        let err = storage
            .write_params(
                trial.id,
                &[
                    (
                        "opt".into(),
                        Distribution::cat_labels(["a", "b"]).unwrap(),
                        ParamValue::Cat(0),
                    ),
                    (
                        "opt".into(),
                        Distribution::cat_labels(["a", "b", "c"]).unwrap(),
                        ParamValue::Cat(0),
                    ),
                ],
            )
            .unwrap_err();
        assert!(matches!(err, Error::Incompatible { .. }), "got {err:?}");
        assert!(storage.get_trial(trial.id).unwrap().params.is_empty());
    }

    #[test]
    fn set_values_rejects_the_wrong_number_of_objectives() {
        let storage = MemStorage::new();
        let study = storage
            .create_study(
                StudyConfig::new("multi")
                    .with_directions([Direction::Minimize, Direction::Maximize])
                    .unwrap(),
            )
            .unwrap();
        let trial = storage.create_trial(study, None).unwrap();
        assert!(matches!(
            storage.set_values(trial.id, &[1.0]).unwrap_err(),
            Error::Conflict(_)
        ));
        storage.set_values(trial.id, &[1.0, 2.0]).unwrap();
        assert_eq!(
            storage.get_trial(trial.id).unwrap().values,
            Some(vec![1.0, 2.0])
        );
    }

    #[test]
    fn a_self_transition_is_rejected_as_illegal() {
        let (storage, study) = storage_with_study();
        let trial = storage.create_trial(study, None).unwrap();
        let err = storage
            .try_transition(trial.id, TrialState::Waiting, TrialState::Waiting)
            .unwrap_err();
        assert!(matches!(err, Error::Conflict(_)), "got {err:?}");
    }

    #[test]
    fn state_is_scoped_to_its_owner_and_survives_unrelated_writes() {
        let (storage, study) = storage_with_study();
        let trial = storage.create_trial(study, None).unwrap();

        storage
            .put_state(
                Scope::Sampler(study),
                StateBlob::new("tpe", 1, serde_json::json!(1)),
            )
            .unwrap();
        storage
            .put_state(
                Scope::Trial(trial.id),
                StateBlob::new("ckpt", 1, serde_json::json!("p")),
            )
            .unwrap();

        assert!(
            storage
                .get_state(Scope::Sampler(study))
                .unwrap()
                .unwrap()
                .is("tpe", 1)
        );
        assert!(
            storage
                .get_state(Scope::Scheduler(study))
                .unwrap()
                .is_none(),
            "a sibling scope must not observe it"
        );

        // State writes are not trial changes, so they produce no delta.
        let (_, cursor) = storage.sync(study, Cursor::BEGIN).unwrap();
        storage
            .put_state(
                Scope::Study(study),
                StateBlob::new("u", 1, serde_json::json!(0)),
            )
            .unwrap();
        let (deltas, after) = storage.sync(study, cursor).unwrap();
        assert_eq!(deltas, [] as [crate::trial::TrialDelta; 0]);
        assert_eq!(after, cursor);
    }

    #[test]
    fn state_for_an_unknown_owner_is_not_found_on_write_and_none_on_read() {
        let storage = MemStorage::new();
        let ghost = crate::id::StudyId::new(u64::MAX);
        assert!(matches!(
            storage
                .put_state(
                    Scope::Study(ghost),
                    StateBlob::new("k", 1, serde_json::json!(0))
                )
                .unwrap_err(),
            Error::NotFound(_)
        ));
        assert!(matches!(
            storage
                .put_state(
                    Scope::Trial(TrialId::new(u64::MAX)),
                    StateBlob::new("k", 1, serde_json::json!(0))
                )
                .unwrap_err(),
            Error::NotFound(_)
        ));
        assert!(storage.get_state(Scope::Study(ghost)).unwrap().is_none());
    }

    #[test]
    fn the_trait_object_is_usable_and_shareable() {
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let study = storage.create_study(StudyConfig::new("s")).unwrap();
        let clone = Arc::clone(&storage);
        assert_eq!(clone.study_config(study).unwrap().name(), "s");
    }

    /// The lifecycle write paths: clock stamps, the per-study `seen` gate, and
    /// the study-keyed outbox index.
    mod lifecycle_paths {
        use super::super::{MemStorage, take_outbox_visits};
        use crate::clock::ManualClock;
        use crate::error::Error;
        use crate::id::{StudyId, TrialId, WorkerId};
        use crate::space::{Distribution, ParamValue};
        use crate::storage::lifecycle::ParamWrite;
        use crate::storage::{
            AbandonRequest, AtomicImportStorage, ClaimRequest, ClaimTarget, Cursor,
            FailStaleRequest, FencedMutation, FencedMutationRequest, ImportBatch, ImportOutcome,
            ImportStudy, ImportTrial, OutboxKey, OutboxPageRequest, ReservationOutcome,
            ReserveAndCreateRequest, SnapshotRequest, Storage, TerminalOutcome, TerminalRequest,
            TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
        };
        use crate::study::StudyConfig;
        use crate::trial::TrialState;
        use std::sync::Arc;

        fn reserve(storage: &MemStorage, study: StudyId) -> TrialReservation {
            match storage
                .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
                .unwrap()
            {
                ReservationOutcome::Created(reservation) => reservation,
                ReservationOutcome::Exhausted => panic!("an unbounded study is never exhausted"),
            }
        }

        fn claim(
            storage: &MemStorage,
            reservation: TrialReservation,
            worker: u64,
            params: Vec<ParamWrite>,
        ) -> TrialOwnerToken {
            storage
                .claim(
                    ClaimRequest::new(
                        ClaimTarget::Reservation(reservation),
                        WorkerId::new(worker),
                        1,
                    )
                    .with_params(params),
                )
                .unwrap()
        }

        /// Reserves, claims and completes one trial, leaving one outbox.
        fn finish(storage: &MemStorage, study: StudyId) -> TrialId {
            let reservation = reserve(storage, study);
            let token = claim(storage, reservation, 1, Vec::new());
            storage
                .terminal(TerminalRequest::new(
                    token,
                    TerminalOutcome::Complete(vec![0.5]),
                ))
                .unwrap();
            reservation.trial_id()
        }

        fn float_x() -> ParamWrite {
            (
                "x".to_owned(),
                Distribution::float(0.0, 1.0).unwrap(),
                ParamValue::F64(0.5),
            )
        }

        fn int_x() -> ParamWrite {
            (
                "x".to_owned(),
                Distribution::int(0, 9).unwrap(),
                ParamValue::I64(3),
            )
        }

        /// The keys a full scan attributes to `study`, in key order.
        fn scanned_keys(storage: &MemStorage, study: StudyId) -> Vec<OutboxKey> {
            let guard = storage.read().unwrap();
            guard
                .outboxes
                .values()
                .filter(|record| guard.trials[&record.key.trial_id()].study == study)
                .map(|record| record.key)
                .collect()
        }

        /// Asserts the study index lists exactly what a full scan finds.
        fn assert_index_matches_a_scan(storage: &MemStorage) {
            let studies: Vec<StudyId> = storage.read().unwrap().studies.keys().copied().collect();
            for study in studies {
                let indexed: Vec<OutboxKey> = storage
                    .read()
                    .unwrap()
                    .outboxes
                    .of_study(study)
                    .map(|(key, _)| *key)
                    .collect();
                assert_eq!(indexed, scanned_keys(storage, study), "{study}");
            }
        }

        #[test]
        #[expect(
            clippy::too_many_lines,
            reason = "one scripted multi-study lifecycle, asserted end to end"
        )]
        fn lifecycle_stamps_and_the_param_gate_are_unchanged_across_studies() {
            let clock = Arc::new(ManualClock::new(1_000));
            let storage = MemStorage::with_clock(Arc::<ManualClock>::clone(&clock));
            let a = storage.create_study(StudyConfig::new("a")).unwrap();
            let b = storage.create_study(StudyConfig::new("b")).unwrap();

            // The claim fixes `x` as a float in `a`; `b` keeps its own record
            // of first distributions and may make `x` an integer.
            let in_a = reserve(&storage, a);
            let token_a = claim(&storage, in_a, 1, vec![float_x()]);
            let in_b = reserve(&storage, b);
            let token_b = claim(&storage, in_b, 2, Vec::new());
            storage
                .fenced_mutate(FencedMutationRequest::new(
                    token_b,
                    FencedMutation::WriteParams(vec![int_x()]),
                ))
                .unwrap();

            // Inside one study the gate still refuses, and the refusal writes
            // nothing: not the trial, not the study's feed.
            let before = storage.sync(a, Cursor::BEGIN).unwrap();
            assert!(matches!(
                storage.fenced_mutate(FencedMutationRequest::new(
                    token_a,
                    FencedMutation::WriteParams(vec![int_x()]),
                )),
                Err(Error::Incompatible { .. })
            ));
            assert_eq!(storage.sync(a, Cursor::BEGIN).unwrap(), before);
            let y = (
                "y".to_owned(),
                Distribution::float(0.0, 1.0).unwrap(),
                ParamValue::F64(0.25),
            );
            storage
                .fenced_mutate(FencedMutationRequest::new(
                    token_a,
                    FencedMutation::WriteParams(vec![y]),
                ))
                .unwrap();
            {
                let guard = storage.read().unwrap();
                let seen_a: Vec<&str> = guard.studies[&a].seen.keys().map(String::as_str).collect();
                assert_eq!(seen_a, ["x", "y"]);
                assert!(matches!(
                    guard.studies[&a].seen["x"],
                    Distribution::Float { .. }
                ));
                assert!(matches!(
                    guard.studies[&b].seen["x"],
                    Distribution::Int { .. }
                ));
            }

            // Every finishing write stamps the clock as of its call.
            clock.advance(10);
            storage
                .terminal(TerminalRequest::new(
                    token_a,
                    TerminalOutcome::Complete(vec![0.5]),
                ))
                .unwrap();
            clock.advance(10);
            let spare = reserve(&storage, b);
            assert!(
                storage
                    .abandon(AbandonRequest::new(spare, "unused"))
                    .unwrap()
            );
            clock.advance(10);
            let observation = storage.observe(in_b.trial_id()).unwrap();
            assert!(
                storage
                    .fail_stale(FailStaleRequest::new(observation, 100, 1, "stale"))
                    .unwrap()
            );

            let done = storage.get_trial(in_a.trial_id()).unwrap();
            assert_eq!(
                (done.state, done.values.as_deref(), done.finished_at_millis),
                (TrialState::Complete, Some(&[0.5][..]), Some(1_010))
            );
            assert_eq!(done.params.len(), 2);
            let abandoned = storage.get_trial(spare.trial_id()).unwrap();
            assert_eq!(
                (
                    abandoned.state,
                    abandoned.error.as_deref(),
                    abandoned.created_at_millis,
                    abandoned.finished_at_millis
                ),
                (TrialState::Failed, Some("unused"), 1_020, Some(1_020))
            );
            let stale = storage.get_trial(in_b.trial_id()).unwrap();
            assert_eq!(
                (
                    stale.state,
                    stale.error.as_deref(),
                    stale.finished_at_millis
                ),
                (TrialState::Failed, Some("stale"), Some(1_030))
            );

            // Both outbox-writing finishes landed under their own study.
            let outbox_of = |study| {
                storage
                    .read_snapshot(&SnapshotRequest::new(study).with_outbox())
                    .unwrap()
                    .outboxes()
                    .iter()
                    .map(|record| record.key.trial_id())
                    .collect::<Vec<_>>()
            };
            assert_eq!(outbox_of(a), [in_a.trial_id()]);
            assert_eq!(outbox_of(b), [in_b.trial_id()]);
            assert_index_matches_a_scan(&storage);
        }

        #[test]
        fn a_study_outbox_lookup_visits_only_that_study() {
            let storage = MemStorage::new();
            let busy = storage.create_study(StudyConfig::new("busy")).unwrap();
            let quiet = storage.create_study(StudyConfig::new("quiet")).unwrap();
            // Interleave the studies so their keys alternate in backend order.
            let mut expected = Vec::new();
            for round in 0..40 {
                finish(&storage, busy);
                if round % 20 == 0 {
                    expected.push(finish(&storage, quiet));
                }
            }
            assert_eq!(storage.list_outbox().unwrap().len(), 42);
            assert_index_matches_a_scan(&storage);

            take_outbox_visits();
            let snapshot = storage
                .read_snapshot(&SnapshotRequest::new(quiet).with_outbox())
                .unwrap();
            let listed: Vec<TrialId> = snapshot
                .outboxes()
                .iter()
                .map(|record| record.key.trial_id())
                .collect();
            assert_eq!(listed, expected);
            assert_eq!(
                take_outbox_visits(),
                2,
                "a snapshot of one study must not walk another study's outbox"
            );

            let page = storage
                .list_outbox_page(OutboxPageRequest::defaults(quiet))
                .unwrap();
            let paged: Vec<TrialId> = page
                .items
                .iter()
                .map(|item| item.record.key.trial_id())
                .collect();
            assert_eq!(paged, expected);
            assert!(!page.more);
            assert_eq!(
                take_outbox_visits(),
                2,
                "an outbox page of one study must not walk another study's outbox"
            );
        }

        #[test]
        fn the_outbox_index_survives_an_atomic_import() {
            let storage = MemStorage::new();
            let local = storage.create_study(StudyConfig::new("local")).unwrap();
            finish(&storage, local);
            let trial = |outcome| ImportTrial {
                study: 0,
                params: Vec::new(),
                intermediates: Vec::new(),
                user_attrs: crate::attrs::UserAttrs::default(),
                constraints: None,
                outcome,
            };
            let batch = ImportBatch {
                studies: vec![ImportStudy {
                    config: StudyConfig::new("imported"),
                    user_attrs: crate::attrs::UserAttrs::default(),
                }],
                trials: vec![
                    trial(ImportOutcome::Complete(vec![0.5])),
                    trial(ImportOutcome::Failed("boom".into())),
                    trial(ImportOutcome::Pruned),
                ],
            };
            let result = storage.import_batch(&batch).unwrap();
            let imported = result.study_ids[0];
            assert_index_matches_a_scan(&storage);
            take_outbox_visits();
            let snapshot = storage
                .read_snapshot(&SnapshotRequest::new(imported).with_outbox())
                .unwrap();
            assert_eq!(snapshot.outboxes().len(), 3);
            assert_eq!(take_outbox_visits(), 3);
            assert_eq!(scanned_keys(&storage, local).len(), 1);
        }
    }
}
