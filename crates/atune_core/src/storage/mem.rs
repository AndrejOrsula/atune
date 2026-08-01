//! The reference in-memory [`Storage`] backend — see [`MemStorage`].
use crate::clock::{Clock, ManualClock};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::space::{Distribution, ParamValue};
use crate::storage::{Cursor, Scope, StateBlob, Storage};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Everything one study owns.
#[derive(Debug)]
struct StudyEntry {
    cfg: StudyConfig,
    /// The next [`TrialNumber`] to hand out — contiguous, starting at 0.
    next_number: u64,
    /// The study's change-log head. Every trial mutation bumps it by one.
    seq: u64,
    /// The study's trials, in creation (= number) order.
    trials: Vec<TrialId>,
    /// The first distribution the study ever saw for each parameter name.
    ///
    /// The compatibility gate compares against this rather than against the
    /// previous trial's, so a name's identity is fixed by its first use.
    /// [`Distribution::is_compatible_with`] only inspects attributes that may
    /// never drift (variant, `log`, categorical choices), so "first" and
    /// "latest" would reach the same verdict; "first" is simply the cheaper
    /// and more stable of the two.
    seen: BTreeMap<String, Distribution>,
}

/// One trial plus the sequence number of its last change.
#[derive(Debug)]
struct TrialEntry {
    study: StudyId,
    seq: u64,
    trial: FrozenTrial,
}

/// The whole backend's state, guarded by one lock.
#[derive(Debug, Default)]
struct Inner {
    studies: BTreeMap<StudyId, StudyEntry>,
    trials: BTreeMap<TrialId, TrialEntry>,
    states: BTreeMap<Scope, StateBlob>,
    next_study: u64,
    next_trial: u64,
}

/// The reference in-memory [`Storage`] backend: `RwLock`-guarded,
/// copy-on-write reads.
///
/// This is the default backend, the one tests use, the one a `wasm32` build
/// uses, and — because it is the simplest thing that can uphold every
/// invariant the seam states — the **oracle** the journal
/// sqlite and remote backends are compared against through the
/// shared conformance suite (`atune_core`'s `conformance` feature).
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

        study.seq = next_seq;
        entry.seq = next_seq;
        Ok(())
    }
}

impl Storage for MemStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        // Defence in depth, and unreachable through any public API today:
        // `StudyConfig`'s fields are private, its builders validate, and its
        // deserializer goes through a validating `TryFrom`, so an invalid one
        // cannot be constructed. The check stays because the `Storage` contract
        // promises `Error::InvalidSpace` here and a future constructor (or a
        // hand-rolled `Deserialize`) must not be able to slip past it.
        cfg.validate()?;
        let mut guard = self.write()?;
        let inner = &mut *guard;
        let raw = inner.next_study;
        inner.next_study = raw.checked_add(1).ok_or_else(|| overflow("study id"))?;
        let id = StudyId::new(raw);
        inner.studies.insert(
            id,
            StudyEntry {
                cfg,
                next_number: 0,
                seq: 0,
                trials: Vec::new(),
                seen: BTreeMap::new(),
            },
        );
        Ok(id)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        let guard = self.read()?;
        guard
            .studies
            .get(&study)
            .map(|entry| entry.cfg.clone())
            .ok_or_else(|| no_study(study))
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
            // The fork reference is recorded verbatim and not resolved:
            // produces no forks, and validating a link nothing follows would
            // only invent a failure mode.
            trial.parent = template.parent;
        }

        let entry = inner
            .studies
            .get_mut(&study)
            .ok_or_else(|| no_study(study))?;
        entry.next_number = next_number;
        entry.seq = next_seq;
        entry.trials.push(id);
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

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        let mut guard = self.write()?;
        match &scope {
            Scope::Study(study)
            | Scope::Sampler(study)
            | Scope::Scheduler(study)
            | Scope::Named(study, _) => {
                if !guard.studies.contains_key(study) {
                    return Err(no_study(*study));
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

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        let guard = self.read()?;
        let entry = guard.studies.get(&study).ok_or_else(|| no_study(study))?;

        let mut deltas: Vec<TrialDelta> = entry
            .trials
            .iter()
            .filter_map(|id| guard.trials.get(id))
            .filter(|trial| trial.seq > cursor.get())
            .map(|trial| TrialDelta::new(trial.seq, trial.trial.clone()))
            .collect();
        // A delta is a whole-trial snapshot, so at most one per trial can be
        // outstanding; ordering them by sequence is enough to make the fold
        // order-independent.
        deltas.sort_unstable_by_key(|delta| delta.seq);

        // Monotone by contract, and equal to the input exactly when nothing is
        // new — including when the caller hands in a cursor from the future.
        Ok((deltas, Cursor::new(entry.seq.max(cursor.get()))))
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
    use crate::storage::{Cursor, Scope, StateBlob, Storage};
    use crate::study::{Direction, StudyConfig};
    use crate::trial::{TrialState, TrialTemplate};
    use std::sync::Arc;

    // ---- the shared conformance battery ------------------------------------
    //
    // `MemStorage` is the oracle, so it runs every named check as its own
    // `#[test]` through the very macro that out-of-tree backends use.
    crate::storage_conformance_tests!(|| Box::new(MemStorage::new()) as Box<dyn Storage>);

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

        // An unresolvable parent is recorded rather than validated: nothing
        // follows the link.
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
        assert!(deltas.is_empty());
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
