//! The reference in-memory [`Storage`] backend — see [`MemStorage`].
use crate::attrs::{UserAttrs, validate_user_attr_key};
use crate::clock::{Clock, ManualClock};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::space::{Distribution, ParamValue};
use crate::storage::Cursor;
use crate::storage::finalization::{
    FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, FinalizationWriteKind,
    finalization_scope, is_reserved_finalization_scope, plan_finalization_acquire,
    plan_finalization_release, plan_finalization_renew, read_finalization_observation,
    validate_guarded_access,
};
use crate::storage::lifecycle::{
    LifecycleEffectTarget, LifecycleFacts, LifecyclePlan, LifecycleRequest, LifecycleTrialFacts,
    plan_lifecycle,
};
use crate::storage::outbox::replacement_scope;
use crate::storage::{
    AbandonRequest, AtomicImportStorage, ClaimRequest, ClaimTarget, FailStaleRequest,
    FencedMutation, FencedMutationRequest, FinalizationIntent, FinalizedStateRequest, ImportBatch,
    ImportBatchResult, LeaseObservation, OutboxAdvanceRequest, OutboxEffect,
    OutboxEffectCompletion, OutboxEffectIntent, OutboxEffectKey, OutboxKey, OutboxPage,
    OutboxPageRequest, OutboxPhase, OutboxRecord, ParamWrite, RenewRequest, ReplacementOutcome,
    ReservationOutcome, ReserveAndCreateRequest, Scope, SnapshotConsistency, SnapshotRequest,
    StateBlob, Storage, StorageSnapshot, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome,
    StudySummary, SyncPage, TerminalOutcome, TerminalRequest, TrialLifecycleStorage,
    TrialOwnerToken, TrialReservation, apply_import_batch,
};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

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

/// The whole backend's state, guarded by one lock.
#[derive(Debug, Default, Clone)]
struct Inner {
    studies: BTreeMap<StudyId, StudyEntry>,
    trials: BTreeMap<TrialId, TrialEntry>,
    lifecycle: BTreeMap<TrialId, LifecycleEntry>,
    states: BTreeMap<Scope, StateBlob>,
    outboxes: BTreeMap<OutboxKey, OutboxRecord>,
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

fn canonical_state_scope(scope: &Scope) -> Option<StudyId> {
    match scope {
        Scope::Sampler(study) | Scope::Scheduler(study) => Some(*study),
        Scope::Study(_) | Scope::Trial(_) | Scope::Named(_, _) => None,
    }
}

fn mutation_replaces_canonical_state(mutation: &FencedMutation) -> bool {
    match mutation {
        FencedMutation::PutState { scope, .. } => canonical_state_scope(scope).is_some(),
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => sampler_state.is_some() || scheduler_state.is_some(),
        FencedMutation::WriteParams(_)
        | FencedMutation::Report { .. }
        | FencedMutation::SetUserAttr { .. }
        | FencedMutation::PutConstraints { .. }
        | FencedMutation::Pause => false,
    }
}

fn validate_outbox_terminal(
    expected_key: OutboxKey,
    record: &OutboxRecord,
    state: TrialState,
) -> Result<()> {
    if record.key != expected_key {
        return Err(Error::Conflict(format!(
            "outbox map key does not match record key for {}:{}",
            expected_key.trial_id(),
            expected_key.epoch()
        )));
    }
    let outcome_state = match record.terminal {
        TerminalOutcome::Complete(_) => TrialState::Complete,
        TerminalOutcome::Pruned => TrialState::Pruned,
        TerminalOutcome::Failed(_) => TrialState::Failed,
    };
    if outcome_state != state {
        return Err(Error::Conflict(format!(
            "outbox {}:{} terminal outcome disagrees with trial state",
            record.key.trial_id(),
            record.key.epoch()
        )));
    }
    Ok(())
}

const CHECKPOINT_SCOPE_PREFIX: &str = "atune.checkpoint.";
const CONSTRAINT_SCOPE_PREFIX: &str = "atune.constraints.";
const ESTIMATE_SCOPE_PREFIX: &str = "atune.estimate.";
const FAN_SCOPE_PREFIX: &str = "atune.fan.";
const LINEAGE_SCOPE_PREFIX: &str = "atune.lineage.";
const REPLACEMENT_SCOPE_PREFIX: &str = "atune.replacement.";
const RETRY_SCOPE_PREFIX: &str = "atune.retry.";

/// Returns the trial id for one of the existing trial-keyed named scopes.
fn named_trial_scope_id(name: &str) -> Option<TrialId> {
    [
        CHECKPOINT_SCOPE_PREFIX,
        CONSTRAINT_SCOPE_PREFIX,
        ESTIMATE_SCOPE_PREFIX,
        FAN_SCOPE_PREFIX,
        LINEAGE_SCOPE_PREFIX,
        REPLACEMENT_SCOPE_PREFIX,
        RETRY_SCOPE_PREFIX,
    ]
    .into_iter()
    .find_map(|prefix| {
        let raw = name.strip_prefix(prefix)?.parse::<u64>().ok()?;
        let trial = TrialId::new(raw);
        // Keep the accepted convention canonical: leading zeroes and
        // suffixes are not silently treated as a trial scope.
        (name == format!("{prefix}{}", trial.get())).then_some(trial)
    })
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

fn apply_param_batch(
    trial: &mut FrozenTrial,
    seen: &mut BTreeMap<String, Distribution>,
    batch: &[ParamWrite],
) {
    for (name, dist, value) in batch {
        trial.params.insert(name.clone(), *value);
        trial.distributions.insert(name.clone(), dist.clone());
        seen.entry(name.clone()).or_insert_with(|| dist.clone());
    }
}

fn apply_fenced_mutation(
    inner: &mut Inner,
    study_id: StudyId,
    updated: &mut FrozenTrial,
    seen: &mut BTreeMap<String, Distribution>,
    constraint_arity: &mut Option<u32>,
    mutation: FencedMutation,
) -> bool {
    match mutation {
        FencedMutation::WriteParams(batch) => {
            apply_param_batch(updated, seen, &batch);
            false
        }
        FencedMutation::Report { step, values } => {
            if let Some(slot) = updated
                .intermediates
                .iter_mut()
                .find(|(existing, _)| *existing == step)
            {
                slot.1 = values;
            } else {
                updated.intermediates.push((step, values));
            }
            false
        }
        FencedMutation::SetUserAttr { key, value } => {
            updated.user_attrs.insert(key, value);
            false
        }
        FencedMutation::PutState { scope, blob } => {
            inner.states.insert(scope, blob);
            false
        }
        FencedMutation::PutConstraints { scope, blob, arity } => {
            *constraint_arity = Some(arity);
            inner.states.insert(scope, blob);
            false
        }
        FencedMutation::Pause => {
            updated.state = TrialState::Paused;
            true
        }
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => {
            if let Some(state) = sampler_state {
                inner.states.insert(Scope::Sampler(study_id), state);
            }
            if let Some(state) = scheduler_state {
                inner.states.insert(Scope::Scheduler(study_id), state);
            }
            updated.state = TrialState::Paused;
            true
        }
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

    fn next_seq_for(&self, id: TrialId) -> Result<u64> {
        let trial = self.trials.get(&id).ok_or_else(|| no_trial(id))?;
        self.studies
            .get(&trial.study)
            .ok_or_else(|| no_study(trial.study))?
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))
    }

    fn commit_trial_at(&mut self, id: TrialId, trial: FrozenTrial, seq: u64) -> Result<()> {
        let study_id = self
            .trials
            .get(&id)
            .map(|entry| entry.study)
            .ok_or_else(|| no_trial(id))?;
        let entry = self.trials.get_mut(&id).ok_or_else(|| no_trial(id))?;
        let study = self
            .studies
            .get_mut(&study_id)
            .ok_or_else(|| no_study(study_id))?;
        study.updates.remove(&entry.seq);
        study.updates.insert(seq, id);
        entry.trial = trial;
        entry.seq = seq;
        study.seq = seq;
        Ok(())
    }

    fn lifecycle_entry(&self, trial: TrialId) -> Result<LifecycleEntry> {
        if !self.trials.contains_key(&trial) {
            return Err(no_trial(trial));
        }
        self.lifecycle
            .get(&trial)
            .copied()
            .ok_or_else(|| unsupported("trial lifecycle operation"))
    }

    fn token_matches(&self, token: TrialOwnerToken) -> Result<bool> {
        let life = self.lifecycle_entry(token.trial_id())?;
        let trial = self
            .trials
            .get(&token.trial_id())
            .ok_or_else(|| no_trial(token.trial_id()))?;
        Ok(trial.trial.state == TrialState::Running
            && life.owner == Some(token.worker())
            && life.epoch == token.epoch())
    }

    fn observation(&self, trial: TrialId) -> Result<LeaseObservation> {
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let life = self.lifecycle.get(&trial);
        Ok(LeaseObservation::new(
            trial,
            entry.trial.state,
            life.and_then(|entry| entry.owner),
            life.map_or(0, |entry| entry.epoch),
            entry.trial.heartbeat_millis,
            life.map_or(0, |entry| entry.heartbeat_seq),
        ))
    }

    fn lifecycle_facts<'a>(
        &'a self,
        trial: TrialId,
        states: &'a BTreeMap<Scope, StateBlob>,
        outbox: Option<&'a OutboxRecord>,
        effect_targets: &'a [LifecycleEffectTarget],
    ) -> Result<LifecycleFacts<'a>> {
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        let study = self
            .studies
            .get(&entry.study)
            .ok_or_else(|| no_study(entry.study))?;
        let life = self.lifecycle.get(&trial);
        Ok(LifecycleFacts::new(
            LifecycleTrialFacts::new(
                trial,
                entry.study,
                entry.trial.state,
                life.and_then(|life| life.owner),
                life.map_or(0, |life| life.epoch),
                entry.trial.heartbeat_millis,
                life.map_or(0, |life| life.heartbeat_seq),
                life.is_some(),
            ),
            study.cfg.directions().len(),
            study.constraint_arity,
            u64::try_from(study.trials.len())
                .map_err(|_| Error::Storage("trial count does not fit in u64".into()))?,
            study.next_number,
            study.seq,
            TrialId::new(self.next_trial),
            &study.seen,
            states,
            outbox,
            effect_targets,
        ))
    }

    fn lifecycle_states<I>(&self, scopes: I) -> BTreeMap<Scope, StateBlob>
    where
        I: IntoIterator<Item = Scope>,
    {
        scopes
            .into_iter()
            .filter_map(|scope| self.states.get(&scope).cloned().map(|blob| (scope, blob)))
            .collect()
    }

    fn lifecycle_effect_targets(
        &self,
        effects: &[OutboxEffectIntent],
    ) -> Vec<LifecycleEffectTarget> {
        effects
            .iter()
            .filter_map(|effect| {
                let OutboxEffect::Resume { trial } = &effect.effect else {
                    return None;
                };
                let entry = self.trials.get(trial)?;
                Some(LifecycleEffectTarget::new(
                    *trial,
                    entry.study,
                    entry.trial.state,
                ))
            })
            .collect()
    }

    fn reserve_lifecycle_trial(
        &mut self,
        study_id: StudyId,
        max_trials: Option<u64>,
        template: Option<TrialTemplate>,
        attempt: u32,
        now: u64,
    ) -> Result<ReservationOutcome> {
        let (number, next_number, next_seq) = {
            let study = self
                .studies
                .get(&study_id)
                .ok_or_else(|| no_study(study_id))?;
            let created = u64::try_from(study.trials.len())
                .map_err(|_| Error::Storage("trial count does not fit in u64".into()))?;
            if max_trials.is_some_and(|limit| created >= limit) {
                return Ok(ReservationOutcome::Exhausted);
            }
            let number = study.next_number;
            let next_number = number
                .checked_add(1)
                .ok_or_else(|| overflow("trial number"))?;
            let next_seq = study
                .seq
                .checked_add(1)
                .ok_or_else(|| overflow("sequence"))?;
            (number, next_number, next_seq)
        };
        let raw_id = self.next_trial;
        let next_trial = raw_id.checked_add(1).ok_or_else(|| overflow("trial id"))?;
        let id = TrialId::new(raw_id);
        let mut trial = FrozenTrial::new(id, TrialNumber::new(number), study_id, now);
        if let Some(template) = template {
            trial.params = template.fixed;
            trial.parent = template.parent;
        }
        trial.retries = attempt;

        let study = self
            .studies
            .get_mut(&study_id)
            .ok_or_else(|| no_study(study_id))?;
        study.next_number = next_number;
        study.seq = next_seq;
        study.trials.push(id);
        study.updates.insert(next_seq, id);
        self.next_trial = next_trial;
        self.trials.insert(
            id,
            TrialEntry {
                study: study_id,
                seq: next_seq,
                trial,
            },
        );
        self.lifecycle.insert(
            id,
            LifecycleEntry {
                owner: None,
                epoch: 0,
                heartbeat_seq: 0,
            },
        );

        Ok(ReservationOutcome::Created(TrialReservation::new(id)))
    }

    fn missing_outbox(&self, key: OutboxKey) -> Error {
        if let Some(life) = self.lifecycle.get(&key.trial_id())
            && life.epoch > key.epoch()
        {
            Error::LeaseLost
        } else if self.trials.contains_key(&key.trial_id()) {
            Error::NotFound(format!("outbox {}:{}", key.trial_id(), key.epoch()))
        } else {
            no_trial(key.trial_id())
        }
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
            for record in guard.outboxes.values() {
                let trial = guard
                    .trials
                    .get(&record.key.trial_id())
                    .ok_or_else(|| no_trial(record.key.trial_id()))?;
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
        let shadow = MemStorage {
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

fn apply_fenced_mutation_with_owner(
    storage: &MemStorage,
    request: FencedMutationRequest,
    finalization_owner: Option<FinalizationToken>,
) -> Result<()> {
    let mut guard = storage.write()?;
    let inner = &mut *guard;
    let trial_id = request.token.trial_id();
    let study_id = inner
        .trials
        .get(&trial_id)
        .ok_or_else(|| no_trial(trial_id))?
        .study;
    if finalization_owner.is_some() {
        validate_finalization_access(
            inner,
            study_id,
            finalization_owner,
            FinalizationWriteKind::Owned,
        )?;
    } else if mutation_replaces_canonical_state(&request.mutation) {
        validate_finalization_access(
            inner,
            study_id,
            None,
            FinalizationWriteKind::CanonicalStateReplacement,
        )?;
    }
    let scopes = match &request.mutation {
        FencedMutation::PutState { scope, .. } | FencedMutation::PutConstraints { scope, .. } => {
            vec![scope.clone()]
        }
        FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        } => {
            let mut scopes = Vec::new();
            if sampler_state.is_some() {
                scopes.push(Scope::Sampler(study_id));
            }
            if scheduler_state.is_some() {
                scopes.push(Scope::Scheduler(study_id));
            }
            scopes
        }
        FencedMutation::WriteParams(_)
        | FencedMutation::Report { .. }
        | FencedMutation::SetUserAttr { .. }
        | FencedMutation::Pause => Vec::new(),
    };
    let states = inner.lifecycle_states(scopes);
    let plan = {
        let facts = inner.lifecycle_facts(trial_id, &states, None, &[])?;
        plan_lifecycle(&facts, LifecycleRequest::Fenced(&request))?
    };
    let LifecyclePlan::Fenced {
        pause,
        constraint_arity: planned_constraint_arity,
    } = plan
    else {
        return Err(Error::Storage("fenced planner returned wrong plan".into()));
    };
    let current = inner
        .trials
        .get(&trial_id)
        .ok_or_else(|| no_trial(trial_id))?;
    let study = inner
        .studies
        .get(&study_id)
        .ok_or_else(|| no_study(study_id))?;
    let next_seq = inner.next_seq_for(trial_id)?;
    let mut updated = current.trial.clone();
    let mut seen = study.seen.clone();
    let mut constraint_arity = planned_constraint_arity;
    let applied_pause = apply_fenced_mutation(
        inner,
        study_id,
        &mut updated,
        &mut seen,
        &mut constraint_arity,
        request.mutation,
    );
    debug_assert_eq!(pause, applied_pause);
    if applied_pause {
        inner
            .lifecycle
            .get_mut(&trial_id)
            .ok_or_else(|| unsupported("pause"))?
            .owner = None;
    }
    let study = inner
        .studies
        .get_mut(&study_id)
        .ok_or_else(|| no_study(study_id))?;
    study.seen = seen;
    study.constraint_arity = constraint_arity;
    inner.commit_trial_at(trial_id, updated, next_seq)
}

fn terminal_with_intent_and_owner(
    storage: &MemStorage,
    request: TerminalRequest,
    intent: FinalizationIntent,
    finalization_owner: Option<FinalizationToken>,
) -> Result<OutboxKey> {
    let mut guard = storage.write()?;
    let inner = &mut *guard;
    let trial_id = request.token.trial_id();
    let expected_key = OutboxKey::from_token(request.token);
    let study_id = inner
        .trials
        .get(&trial_id)
        .ok_or_else(|| no_trial(trial_id))?
        .study;
    if finalization_owner.is_some() {
        validate_finalization_access(
            inner,
            study_id,
            finalization_owner,
            FinalizationWriteKind::Owned,
        )?;
    } else if intent.sampler_state.is_some() || intent.scheduler_state.is_some() {
        validate_finalization_access(
            inner,
            study_id,
            None,
            FinalizationWriteKind::CanonicalStateReplacement,
        )?;
    }
    let existing_outbox = inner.outboxes.get(&expected_key);
    let targets = inner.lifecycle_effect_targets(&intent.effects);
    let mut scopes = Vec::new();
    if intent.sampler_state.is_some() {
        scopes.push(Scope::Sampler(study_id));
    }
    if intent.scheduler_state.is_some() {
        scopes.push(Scope::Scheduler(study_id));
    }
    let states = inner.lifecycle_states(scopes);
    let plan = {
        let facts = inner.lifecycle_facts(trial_id, &states, existing_outbox, &targets)?;
        plan_lifecycle(
            &facts,
            LifecycleRequest::Terminal {
                request: &request,
                intent: &intent,
            },
        )?
    };
    let LifecyclePlan::Terminal { key } = plan else {
        return Err(Error::Storage(
            "terminal planner returned wrong plan".into(),
        ));
    };
    let current_trial = inner
        .trials
        .get(&trial_id)
        .ok_or_else(|| no_trial(trial_id))?
        .trial
        .clone();
    let next_seq = inner.next_seq_for(trial_id)?;
    let mut updated = current_trial;
    match &request.outcome {
        TerminalOutcome::Complete(values) => {
            updated.values = Some(values.clone());
            updated.state = TrialState::Complete;
        }
        TerminalOutcome::Pruned => {
            updated.state = TrialState::Pruned;
        }
        TerminalOutcome::Failed(reason) => {
            updated.error = Some(reason.clone());
            updated.state = TrialState::Failed;
        }
    }
    updated.finished_at_millis = Some(storage.clock.now_millis());
    if let Some(state) = &intent.sampler_state {
        inner.states.insert(Scope::Sampler(study_id), state.clone());
    }
    if let Some(state) = &intent.scheduler_state {
        inner
            .states
            .insert(Scope::Scheduler(study_id), state.clone());
    }
    inner
        .lifecycle
        .get_mut(&trial_id)
        .ok_or_else(|| unsupported("terminal"))?
        .owner = None;
    inner.commit_trial_at(trial_id, updated, next_seq)?;
    inner.outboxes.insert(
        key,
        OutboxRecord {
            key,
            terminal: request.outcome,
            phase: OutboxPhase::Initial,
            intent,
            completed_effects: Vec::new(),
        },
    );
    Ok(key)
}

fn advance_outbox_with_owner(
    storage: &MemStorage,
    request: OutboxAdvanceRequest,
    finalization_owner: Option<FinalizationToken>,
) -> Result<OutboxPhase> {
    let mut guard = storage.write()?;
    let inner = &mut *guard;
    let trial_study = inner
        .trials
        .get(&request.key.trial_id())
        .ok_or_else(|| no_trial(request.key.trial_id()))?
        .study;
    if finalization_owner.is_some() {
        validate_finalization_access(
            inner,
            trial_study,
            finalization_owner,
            FinalizationWriteKind::Owned,
        )?;
    }
    let targets = inner.lifecycle_effect_targets(&request.effects);
    let mut scopes = Vec::new();
    if request.sampler_state.is_some() {
        scopes.push(Scope::Sampler(trial_study));
    }
    if request.scheduler_state.is_some() {
        scopes.push(Scope::Scheduler(trial_study));
    }
    let states = inner.lifecycle_states(scopes);
    let plan = {
        let facts = inner.lifecycle_facts(
            request.key.trial_id(),
            &states,
            inner.outboxes.get(&request.key),
            &targets,
        )?;
        plan_lifecycle(&facts, LifecycleRequest::AdvanceOutbox(&request))?
    };
    let LifecyclePlan::AdvanceOutbox { phase, changed } = plan else {
        return Err(Error::Storage("outbox planner returned wrong plan".into()));
    };
    if !changed {
        return Ok(phase);
    }
    if finalization_owner.is_none() {
        if request.sampler_state.is_some() || request.scheduler_state.is_some() {
            validate_finalization_access(
                inner,
                trial_study,
                None,
                FinalizationWriteKind::OutboxAdvance,
            )?;
        } else if matches!(request.phase, OutboxPhase::Initial | OutboxPhase::Sampler) {
            validate_finalization_access(
                inner,
                trial_study,
                None,
                FinalizationWriteKind::InitialSamplerAdvance,
            )?;
        }
    }
    let mut record = inner
        .outboxes
        .get(&request.key)
        .cloned()
        .ok_or_else(|| inner.missing_outbox(request.key))?;
    if let Some(state) = request.sampler_state {
        inner
            .states
            .insert(Scope::Sampler(trial_study), state.clone());
        record.intent.sampler_state = Some(state);
    }
    if let Some(state) = request.scheduler_state {
        inner
            .states
            .insert(Scope::Scheduler(trial_study), state.clone());
        record.intent.scheduler_state = Some(state);
    }
    for effect in request.effects {
        if !record
            .intent
            .effects
            .iter()
            .any(|existing| existing.id == effect.id)
        {
            record.intent.effects.push(effect);
        }
    }
    record.phase = phase;
    inner.outboxes.insert(record.key, record);
    Ok(phase)
}

impl TrialLifecycleStorage for MemStorage {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let now = self.clock.now_millis();
        let mut guard = self.write()?;
        let inner = &mut *guard;
        inner.reserve_lifecycle_trial(request.study, request.max_trials, request.template, 0, now)
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let trial_id = request.reservation.trial_id();
        let life = inner.lifecycle_entry(trial_id)?;
        let current = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| no_trial(trial_id))?;
        if current.trial.state != TrialState::Waiting || life.owner.is_some() {
            return Ok(false);
        }

        let next_seq = inner.next_seq_for(trial_id)?;
        let mut updated = current.trial.clone();
        updated.error = Some(request.reason);
        updated.state = TrialState::Failed;
        updated.finished_at_millis = Some(self.clock.now_millis());
        inner.commit_trial_at(trial_id, updated, next_seq)?;
        Ok(true)
    }

    fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
        self.read()?.observation(trial)
    }

    fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
        let guard = self.read()?;
        if !guard.studies.contains_key(&study) {
            return Err(no_study(study));
        }
        read_finalization_observation(study, finalization_blob(&guard, study))
    }

    fn acquire_finalization(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<FinalizationToken> {
        let mut guard = self.write()?;
        if !guard.studies.contains_key(&request.study) {
            return Err(no_study(request.study));
        }
        let scope = finalization_scope(request.study);
        let (blob, token) = {
            let current = guard.states.get(&scope);
            plan_finalization_acquire(current, request)?
        };
        guard.states.insert(scope, blob);
        Ok(token)
    }

    fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
        let mut guard = self.write()?;
        if !guard.studies.contains_key(&token.study()) {
            return Err(no_study(token.study()));
        }
        let scope = finalization_scope(token.study());
        let (blob, observation) = {
            let current = guard.states.get(&scope);
            plan_finalization_renew(current, token)?
        };
        guard.states.insert(scope, blob);
        Ok(observation)
    }

    fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
        let mut guard = self.write()?;
        if !guard.studies.contains_key(&token.study()) {
            return Err(no_study(token.study()));
        }
        let scope = finalization_scope(token.study());
        let (blob, result) = {
            let current = guard.states.get(&scope);
            plan_finalization_release(current, token)?
        };
        guard.states.insert(scope, blob);
        Ok(result)
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        let trial_id = match request.target {
            ClaimTarget::Reservation(reservation) => reservation.trial_id(),
            ClaimTarget::Paused(trial) => trial,
        };
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let states = request
            .state
            .as_ref()
            .map_or_else(BTreeMap::new, |(scope, _)| {
                inner.lifecycle_states([scope.clone()])
            });
        let plan = {
            let facts = inner.lifecycle_facts(trial_id, &states, None, &[])?;
            plan_lifecycle(&facts, LifecycleRequest::Claim(&request))?
        };
        let LifecyclePlan::Claim {
            epoch,
            heartbeat_seq,
            ..
        } = plan
        else {
            return Err(Error::Storage("claim planner returned wrong plan".into()));
        };
        let current = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| no_trial(trial_id))?;
        let study_id = current.study;
        let study = inner
            .studies
            .get(&study_id)
            .ok_or_else(|| no_study(study_id))?;
        let next_seq = inner.next_seq_for(trial_id)?;

        let mut updated = current.trial.clone();
        let mut seen = study.seen.clone();
        apply_param_batch(&mut updated, &mut seen, &request.params);
        updated.state = TrialState::Running;
        updated.worker = Some(request.worker);
        updated.heartbeat_millis = Some(request.heartbeat_millis);
        if let Some((scope, blob)) = request.state {
            inner.states.insert(scope, blob);
        }
        inner
            .studies
            .get_mut(&study_id)
            .ok_or_else(|| no_study(study_id))?
            .seen = seen;
        let lifecycle = inner
            .lifecycle
            .get_mut(&trial_id)
            .ok_or_else(|| unsupported("claim"))?;
        lifecycle.owner = Some(request.worker);
        lifecycle.epoch = epoch;
        lifecycle.heartbeat_seq = heartbeat_seq;
        inner.commit_trial_at(trial_id, updated, next_seq)?;

        Ok(TrialOwnerToken::new(trial_id, request.worker, epoch))
    }

    fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
        let mut guard = self.write()?;
        let inner = &mut *guard;
        if !inner.token_matches(request.token)? {
            return Err(Error::LeaseLost);
        }
        let trial_id = request.token.trial_id();
        let current = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| no_trial(trial_id))?;
        let life = inner
            .lifecycle
            .get(&trial_id)
            .copied()
            .ok_or_else(|| unsupported("renew"))?;
        let next_heartbeat_seq = life
            .heartbeat_seq
            .checked_add(1)
            .ok_or_else(|| overflow("heartbeat sequence"))?;
        let next_seq = inner.next_seq_for(trial_id)?;
        let mut updated = current.trial.clone();
        updated.heartbeat_millis = Some(request.heartbeat_millis);
        inner
            .lifecycle
            .get_mut(&trial_id)
            .ok_or_else(|| unsupported("renew"))?
            .heartbeat_seq = next_heartbeat_seq;
        inner.commit_trial_at(trial_id, updated, next_seq)?;

        Ok(LeaseObservation::new(
            trial_id,
            TrialState::Running,
            Some(request.token.worker()),
            request.token.epoch(),
            Some(request.heartbeat_millis),
            next_heartbeat_seq,
        ))
    }

    fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let trial_id = request.observation.trial_id();
        let study_id = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| no_trial(trial_id))?
            .study;
        let observed_key = request
            .observation
            .owner()
            .map(|owner| OutboxKey::new(trial_id, owner, request.observation.epoch()));
        let existing_outbox = observed_key.and_then(|key| inner.outboxes.get(&key));
        let targets = inner.lifecycle_effect_targets(&request.intent.effects);
        let mut scopes = Vec::new();
        if request.intent.sampler_state.is_some() {
            scopes.push(Scope::Sampler(study_id));
        }
        if request.intent.scheduler_state.is_some() {
            scopes.push(Scope::Scheduler(study_id));
        }
        let states = inner.lifecycle_states(scopes);
        let plan = {
            let facts = inner.lifecycle_facts(trial_id, &states, existing_outbox, &targets)?;
            plan_lifecycle(&facts, LifecycleRequest::FailStale(&request))?
        };
        let key = match plan {
            LifecyclePlan::StaleRaceLost => return Ok(false),
            LifecyclePlan::StaleWon { key } => key,
            _ => return Err(Error::Storage("stale planner returned wrong plan".into())),
        };
        if request.intent.sampler_state.is_some() || request.intent.scheduler_state.is_some() {
            validate_finalization_access(
                inner,
                study_id,
                None,
                FinalizationWriteKind::CanonicalStateReplacement,
            )?;
        }
        let current = inner
            .trials
            .get(&trial_id)
            .ok_or_else(|| no_trial(trial_id))?;
        let next_seq = inner.next_seq_for(trial_id)?;
        let terminal = TerminalOutcome::Failed(request.reason);
        let mut updated = current.trial.clone();
        if let TerminalOutcome::Failed(reason) = &terminal {
            updated.error = Some(reason.clone());
            updated.state = TrialState::Failed;
        }
        updated.finished_at_millis = Some(self.clock.now_millis());
        if let Some(state) = &request.intent.sampler_state {
            inner.states.insert(Scope::Sampler(study_id), state.clone());
        }
        if let Some(state) = &request.intent.scheduler_state {
            inner
                .states
                .insert(Scope::Scheduler(study_id), state.clone());
        }
        inner
            .lifecycle
            .get_mut(&trial_id)
            .ok_or_else(|| unsupported("fail_stale"))?
            .owner = None;
        inner.commit_trial_at(trial_id, updated, next_seq)?;
        inner.outboxes.insert(
            key,
            OutboxRecord {
                key,
                terminal,
                phase: OutboxPhase::Initial,
                intent: request.intent,
                completed_effects: Vec::new(),
            },
        );
        Ok(true)
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        apply_fenced_mutation_with_owner(self, request, None)
    }

    fn mutate_owned(&self, owner: FinalizationToken, request: FencedMutationRequest) -> Result<()> {
        apply_fenced_mutation_with_owner(self, request, Some(owner))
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
        terminal_with_intent_and_owner(self, request, intent, None)
    }

    fn terminal_with_intent_owned(
        &self,
        owner: FinalizationToken,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        terminal_with_intent_and_owner(self, request, intent, Some(owner))
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        advance_outbox_with_owner(self, request, None)
    }

    fn advance_outbox_owned(
        &self,
        owner: FinalizationToken,
        request: OutboxAdvanceRequest,
        _operation: crate::telemetry::OperationId,
    ) -> Result<OutboxPhase> {
        advance_outbox_with_owner(self, request, Some(owner))
    }

    fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
        Ok(self.read()?.outboxes.get(&key).cloned())
    }

    fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
        Ok(self.read()?.outboxes.values().cloned().collect())
    }

    fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
        use crate::storage::outbox_page::{BorrowedOutboxRecord, collect_bounded};

        let guard = self.read()?;
        let inner = &*guard;
        request.validate()?;
        let study_id = request.study();
        let study = inner
            .studies
            .get(&study_id)
            .ok_or_else(|| no_study(study_id))?;
        let horizon = if let Some(cursor) = request.after() {
            if cursor.study() != study_id {
                return Err(Error::Conflict(
                    "outbox page cursor belongs to another study".into(),
                ));
            }
            if cursor.horizon() > study.seq {
                return Err(Error::Conflict(
                    "outbox page cursor is beyond the current study history".into(),
                ));
            }
            let record = inner.outboxes.get(&cursor.key()).ok_or_else(|| {
                Error::Conflict("outbox page cursor anchor is no longer present".into())
            })?;
            let trial = inner.trials.get(&cursor.key().trial_id()).ok_or_else(|| {
                Error::Conflict("outbox page cursor anchor trial is no longer present".into())
            })?;
            if trial.study != study_id {
                return Err(Error::Conflict(
                    "outbox page cursor anchor belongs to another study".into(),
                ));
            }
            if trial.seq != cursor.position() || trial.seq > cursor.horizon() {
                return Err(Error::Conflict(
                    "outbox page cursor anchor has an incompatible terminal sequence".into(),
                ));
            }
            if !trial.trial.state.is_finished() {
                return Err(Error::Conflict(
                    "outbox page cursor anchor trial is not terminal".into(),
                ));
            }
            validate_outbox_terminal(cursor.key(), record, trial.trial.state)?;
            cursor.horizon()
        } else {
            study.seq
        };

        let candidates = inner.outboxes.iter().filter_map(|(key, record)| {
            let trial = inner.trials.get(&key.trial_id())?;
            if trial.study != study_id || trial.seq > horizon {
                // An unrelated corrupt record cannot make another study's
                // traversal fail. A cursor pointing at it is rejected above,
                // where the requested study is known. Records created after
                // the first page's horizon belong to a later traversal.
                return None;
            }
            if !trial.trial.state.is_finished() {
                return Some(Err(Error::Conflict(format!(
                    "outbox {}:{} belongs to nonterminal trial {}",
                    key.trial_id(),
                    key.epoch(),
                    key.trial_id()
                ))));
            }
            Some(
                validate_outbox_terminal(*key, record, trial.trial.state).map(|()| {
                    BorrowedOutboxRecord {
                        terminal_seq: trial.seq,
                        key: *key,
                        record,
                    }
                }),
            )
        });

        collect_bounded(&request, horizon, candidates)
    }

    fn complete_outbox_effect(&self, request: OutboxEffectCompletion) -> Result<()> {
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let record = inner
            .outboxes
            .get(&request.key.outbox())
            .ok_or_else(|| inner.missing_outbox(request.key.outbox()))?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == request.key.effect_id())
            .cloned()
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox effect {}:{}",
                    request.key.outbox().trial_id(),
                    request.key.effect_id()
                ))
            })?;
        if record.completed_effects.contains(&request.key) {
            return Ok(());
        }
        if matches!(effect.effect, OutboxEffect::CreateReplacement(_))
            && !inner.replacement_effects.contains_key(&request.key)
        {
            return Err(Error::Conflict(
                "replacement effect must be completed by create_replacement".into(),
            ));
        }
        let record = inner
            .outboxes
            .get_mut(&request.key.outbox())
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox {}:{}",
                    request.key.outbox().trial_id(),
                    request.key.outbox().epoch()
                ))
            })?;
        record.completed_effects.push(request.key);
        Ok(())
    }

    fn create_replacement(&self, effect_key: OutboxEffectKey) -> Result<ReplacementOutcome> {
        let now = self.clock.now_millis();
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let record = inner
            .outboxes
            .get(&effect_key.outbox())
            .ok_or_else(|| inner.missing_outbox(effect_key.outbox()))?;
        let effect = record
            .intent
            .effects
            .iter()
            .find(|effect| effect.id == effect_key.effect_id())
            .cloned()
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox effect {}:{}",
                    effect_key.outbox().trial_id(),
                    effect_key.effect_id()
                ))
            })?;
        if let Some(reservation) = inner.replacement_effects.get(&effect_key) {
            return Ok(ReplacementOutcome::AlreadyCreated(*reservation));
        }
        let OutboxEffect::CreateReplacement(replacement) = effect.effect else {
            return Err(Error::Conflict(
                "outbox effect is not replacement creation".into(),
            ));
        };
        let source_study = inner
            .trials
            .get(&effect_key.outbox().trial_id())
            .ok_or_else(|| no_trial(effect_key.outbox().trial_id()))?
            .study;
        let targets = inner.lifecycle_effect_targets(&record.intent.effects);
        let next_scope = replacement_scope(source_study, TrialId::new(inner.next_trial));
        let states = inner.lifecycle_states([next_scope]);
        let plan = {
            let facts = inner.lifecycle_facts(
                effect_key.outbox().trial_id(),
                &states,
                Some(record),
                &targets,
            )?;
            plan_lifecycle(&facts, LifecycleRequest::CreateReplacement(effect_key))?
        };
        let (next_trial, metadata) = match plan {
            LifecyclePlan::ReplacementExhausted => return Ok(ReplacementOutcome::Exhausted),
            LifecyclePlan::CreateReplacement {
                trial: next_trial,
                metadata,
                ..
            } => (next_trial, metadata),
            _ => {
                return Err(Error::Storage(
                    "replacement planner returned wrong plan".into(),
                ));
            }
        };
        let next_scope = replacement_scope(source_study, next_trial);
        let outcome = inner.reserve_lifecycle_trial(
            source_study,
            replacement.max_trials,
            Some(replacement.template),
            replacement.attempt,
            now,
        )?;
        let ReservationOutcome::Created(reservation) = outcome else {
            return Ok(ReplacementOutcome::Exhausted);
        };
        debug_assert_eq!(reservation.trial_id(), next_trial);
        inner.states.insert(next_scope, metadata);
        inner.replacement_effects.insert(effect_key, reservation);
        let record = inner
            .outboxes
            .get_mut(&effect_key.outbox())
            .ok_or_else(|| {
                Error::NotFound(format!(
                    "outbox {}:{}",
                    effect_key.outbox().trial_id(),
                    effect_key.outbox().epoch()
                ))
            })?;
        record.completed_effects.push(effect_key);
        Ok(ReplacementOutcome::Created(reservation))
    }

    fn put_finalized_state(&self, request: FinalizedStateRequest) -> Result<()> {
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let states = inner.lifecycle_states([request.scope.clone()]);
        let plan = {
            let facts = inner.lifecycle_facts(request.trial, &states, None, &[])?;
            plan_lifecycle(&facts, LifecycleRequest::FinalizedState(&request))?
        };
        debug_assert!(matches!(plan, LifecyclePlan::FinalizedState));
        inner.states.insert(request.scope, request.blob);
        Ok(())
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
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
        let storage = MemStorage::with_clock(clock.clone());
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
            assert!(
                serde_json::from_str::<StudyConfig>(raw).is_err(),
                "deserialization must validate: {raw}"
            );
        }

        // And a *valid* deserialized configuration is accepted, so the gate is
        // not rejecting everything either.
        let good: StudyConfig = serde_json::from_str(
            r#"{"name":"s","directions":["Minimize"],"seed":0,"space":null,"resource_unit":"Steps","metric_names":null}"#,
        )
        .unwrap();
        assert!(MemStorage::new().create_study(good).is_ok());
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
}
