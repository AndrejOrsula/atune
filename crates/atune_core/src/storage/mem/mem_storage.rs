//! The reference in-memory [`crate::storage::Storage`] backend — see [`MemStorage`].
use super::model::{Inner, StudyEntry, TrialEntry};
use crate::attrs::{self, UserAttrs};
use crate::clock::{Clock, ManualClock};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::space::Distribution;
use crate::storage::finalization::{self, FinalizationToken, FinalizationWriteKind};
use crate::storage::{
    AtomicImportStorage, Cursor, ImportBatch, ImportBatchResult, OutboxRecord, ParamWrite, Scope,
    SnapshotConsistency, SnapshotRequest, StateBlob, Storage, StorageSnapshot, StudyCatalog,
    StudyCreateOutcome, StudyLoadOutcome, StudySummary, SyncPage, TrialLifecycleStorage,
    import_batch, lifecycle,
};
use crate::study_data::StudyConfig;
use crate::trial::{FrozenTrial, Intermediate, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};
use std::path::PathBuf;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// The reference in-memory [`crate::storage::Storage`] backend:
/// `RwLock`-guarded, copy-on-write reads.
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
/// snapshot it returns, so a caller may hold a [`crate::trial::FrozenTrial`]
/// for as long as it likes while other workers advance the study. Writes take the write lock,
/// *validate the whole operation before mutating anything*, and then bump the
/// study's sequence number exactly once. That ordering is what makes
/// [`write_params`](crate::storage::Storage::write_params) atomic and what
/// makes [`sync`](crate::storage::Storage::sync) observe either all of a write
/// or none of it.
///
/// # Time
///
/// Storage never reads a clock of its own. The timestamp the trait passes in
/// ([`heartbeat`](crate::storage::Storage::heartbeat)) is stored verbatim; the
/// two the trait has no parameter for (`created_at_millis`,
/// `finished_at_millis`) come from
/// a [`Clock`] injected at construction. [`MemStorage::new`] injects a
/// [`crate::clock::ManualClock`] frozen at `0`, so the default backend is fully
/// deterministic and `wasm32`-clean; [`MemStorage::new_with_clock`] takes a real
/// one.
///
/// ```
/// use atune_core::study::StudyConfig;
/// use atune_core::storage::{MemStorage, Storage};
/// use atune_core::trial::TrialState;
/// use atune_core::id::TrialNumber;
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
    pub(super) inner: RwLock<Inner>,
    pub(super) clock: Arc<dyn Clock>,
}

impl MemStorage {
    /// An empty backend whose clock is frozen at `0`.
    ///
    /// Deterministic on purpose: `created_at_millis` and `finished_at_millis`
    /// are `0` for every trial unless a real clock is injected with
    /// [`new_with_clock`](MemStorage::new_with_clock).
    #[must_use]
    pub fn new() -> Self {
        Self::new_with_clock(Arc::new(ManualClock::new(0)))
    }

    /// An empty backend that stamps trials from `clock`.
    ///
    /// The clock is only ever consulted for the two timestamps the [`Storage`]
    /// trait has no parameter for: a trial's creation time and its completion
    /// time. [`Storage::heartbeat`]'s timestamp always comes from the caller.
    #[must_use]
    pub fn new_with_clock(clock: Arc<dyn Clock>) -> Self {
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

    pub(super) fn read(&self) -> Result<RwLockReadGuard<'_, Inner>> {
        self.inner.read().map_err(|_| poisoned())
    }

    pub(super) fn write(&self) -> Result<RwLockWriteGuard<'_, Inner>> {
        self.inner.write().map_err(|_| poisoned())
    }
}

impl Default for MemStorage {
    fn default() -> Self {
        Self::new()
    }
}

pub(super) fn poisoned() -> Error {
    Error::Storage("in-memory storage lock is poisoned".into())
}

pub(super) fn no_study(study: StudyId) -> Error {
    Error::NotFound(format!("{study}"))
}

pub(super) fn no_trial(trial: TrialId) -> Error {
    Error::NotFound(format!("{trial}"))
}

pub(super) fn overflow(what: &str) -> Error {
    Error::Storage(format!("{what} counter overflowed"))
}

pub(super) fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} requires the trial lifecycle capability"))
}

pub(super) fn finalization_blob(inner: &Inner, study: StudyId) -> Option<&StateBlob> {
    inner.states.get(&finalization::finalization_scope(study))
}

pub(super) fn validate_finalization_access(
    inner: &Inner,
    study: StudyId,
    owner: Option<FinalizationToken>,
    kind: FinalizationWriteKind,
) -> Result<()> {
    finalization::validate_guarded_access(finalization_blob(inner, study), study, owner, kind)
}

pub(super) fn managed_trial_for_scope(inner: &Inner, scope: &Scope) -> Option<TrialId> {
    match scope {
        Scope::Trial(trial) if inner.lifecycle.contains_key(trial) => Some(*trial),
        Scope::Named(study, name) => {
            let trial = lifecycle::named_trial_scope_id(name)?;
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

    /// The current content of each of `entry`'s trials written after
    /// sequence number `after`, in sequence order.
    fn deltas_after(&self, entry: &StudyEntry, after: u64) -> Vec<TrialDelta> {
        entry
            .updates
            .range((Excluded(after), Unbounded))
            .filter_map(|(seq, id)| {
                self.trials
                    .get(id)
                    .map(|trial| TrialDelta::new(*seq, trial.trial.clone()))
            })
            .collect()
    }

    /// The state blobs `request` reads alongside `deltas`: its concrete
    /// scopes, plus each named scope of its study under one of its prefixes.
    fn snapshot_states(
        &self,
        request: &SnapshotRequest,
        deltas: &[TrialDelta],
    ) -> BTreeMap<Scope, StateBlob> {
        let mut scopes = request.concrete_scopes(deltas);
        scopes.extend(
            self.states
                .keys()
                .filter(|scope| {
                    matches!(scope, Scope::Named(study, name)
                        if *study == request.study()
                            && request.named_prefixes().any(|prefix| name.starts_with(prefix)))
                })
                .cloned(),
        );
        scopes
            .into_iter()
            .filter_map(|scope| self.states.get(&scope).cloned().map(|blob| (scope, blob)))
            .collect()
    }

    /// The outbox records of `study`'s trials, in key order.
    fn study_outboxes(&self, study: StudyId) -> Result<Vec<OutboxRecord>> {
        let mut outboxes = Vec::new();
        for (key, record) in self.outboxes.of_study(study) {
            let trial = self
                .trials
                .get(&key.trial_id())
                .ok_or_else(|| no_trial(key.trial_id()))?;
            if trial.study == study {
                outboxes.push(record.clone());
            }
        }
        Ok(outboxes)
    }
}

/// Inserts one validated study while the caller holds the backend's write
/// lock. Keeping allocation here lets the base Storage operation and the
/// catalog's create-if-empty operation share the same identity path.
pub(super) fn insert_study(inner: &mut Inner, cfg: StudyConfig) -> Result<StudyId> {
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
    fn backing_paths(&self) -> Option<Vec<PathBuf>> {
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
        attrs::validate_user_attr_key(key)?;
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

    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        let mut guard = self.write()?;
        guard.write_trial(trial, "write_params", |record, study| {
            // ---- validate the whole batch, mutating nothing ----------------
            let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
            for entry in batch {
                let (name, dist, value) = (&entry.name, &entry.distribution, &entry.value);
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
            for entry in batch {
                record.params.insert(entry.name.clone(), entry.value);
                record
                    .distributions
                    .insert(entry.name.clone(), entry.distribution.clone());
                study
                    .seen
                    .entry(entry.name.clone())
                    .or_insert_with(|| entry.distribution.clone());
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
                .find(|existing| existing.step == step)
            {
                slot.values = values.to_vec();
            } else {
                record.intermediates.push(Intermediate {
                    step,
                    values: values.to_vec(),
                });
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
        attrs::validate_user_attr_key(key)?;
        self.write()?
            .write_trial(trial, "set_trial_user_attr", |frozen, _| {
                frozen.user_attrs.insert(key.to_owned(), value);
                Ok(())
            })
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        let mut guard = self.write()?;
        validate_put_state_scope(&guard, &scope)?;
        guard.states.insert(scope, blob);
        Ok(())
    }

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        Ok(self.read()?.states.get(scope).cloned())
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let guard = self.read()?;
        let entry = guard
            .studies
            .get(&request.study())
            .ok_or_else(|| no_study(request.study()))?;
        let deltas = guard.deltas_after(entry, request.cursor().get());
        let cursor = Cursor::new(entry.seq.max(request.cursor().get()));
        let states = guard.snapshot_states(request, &deltas);
        let outboxes = if request.includes_outbox() {
            guard.study_outboxes(request.study())?
        } else {
            Vec::new()
        };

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

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        let guard = self.read()?;
        let entry = guard.studies.get(&study).ok_or_else(|| no_study(study))?;

        let deltas = guard.deltas_after(entry, cursor.get());

        // Monotone by contract, and equal to the input exactly when nothing is
        // new — including when the caller hands in a cursor from the future.
        Ok(SyncPage {
            deltas,
            cursor: Cursor::new(entry.seq.max(cursor.get())),
            more: false,
        })
    }

    fn sync_head(&self, study: StudyId) -> Result<Cursor> {
        let guard = self.read()?;
        let entry = guard.studies.get(&study).ok_or_else(|| no_study(study))?;
        Ok(Cursor::new(entry.seq))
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

fn validate_put_state_scope(guard: &Inner, scope: &Scope) -> Result<()> {
    if let Some(trial) = managed_trial_for_scope(guard, scope) {
        return Err(unsupported(&format!("put_state for {trial}")));
    }
    match scope {
        Scope::Study(study)
        | Scope::Sampler(study)
        | Scope::Scheduler(study)
        | Scope::Named(study, _) => {
            if !guard.studies.contains_key(study) {
                return Err(no_study(*study));
            }
            if finalization::is_reserved_finalization_scope(scope, *study) {
                return Err(Error::Unsupported(
                    "finalization ownership state is reserved".into(),
                ));
            }
            if matches!(scope, Scope::Sampler(_) | Scope::Scheduler(_)) {
                validate_finalization_access(
                    guard,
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
    Ok(())
}

impl AtomicImportStorage for MemStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        let mut guard = self.write()?;
        let shadow = Self {
            inner: RwLock::new(guard.clone()),
            clock: Arc::clone(&self.clock),
        };
        let result = import_batch::apply_import_batch(&shadow, batch)?;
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
