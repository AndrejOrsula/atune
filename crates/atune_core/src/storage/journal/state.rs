//! The replayed in-memory model: what a journal *means*.
//!
//! Replaying a journal produces exactly the shape
//! [`MemStorage`](crate::storage::MemStorage) keeps — the same study entries,
//! the same trial snapshots, the same per-study sequence numbers — because the
//! two backends have to be indistinguishable through the [`Storage`] trait
//! (they share one conformance suite, and that suite is the spec).
//!
//! Every write therefore happens in two halves:
//!
//! 1. **plan** ([`JournalState::plan_create_trial`] and friends) — validate the
//!    call against the current state and, if it is legal, return the [`Op`]
//!    that expresses it. Planning mutates nothing, so a rejected call leaves
//!    both the state *and* the file exactly as they were.
//! 2. **apply** ([`JournalState::apply`]) — fold an op into the state. This is
//!    the only mutation path, and it is the same code on the write path and on
//!    the replay path, which is what makes "resume by replay" mean the same
//!    thing as "the state the writer had".
//!
//! Identities (`StudyId`, `TrialId`, `TrialNumber`) and per-study sequence
//! numbers are **derived from the log position**, not from a counter that
//! lives only in the writer: the *n*-th `create-trial` op in a journal always
//! yields the same trial. The writer records the identity it derived anyway,
//! and replay checks it — a mismatch means the file was edited or interleaved
//! by something that was not holding the lock, and is reported rather than
//! papered over.

use super::record::{
    AssignmentRepr, JsonF64, Op, ParamEntry, ParamValueRepr, TrialTemplateRepr,
    assignment_from_repr, assignment_to_repr,
};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::seed_protocol::ReplicateResult;
use crate::space::{Distribution, ParamValue};
use crate::storage::{Cursor, Scope, StateBlob};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Everything one study owns.
#[derive(Debug)]
struct StudyEntry {
    /// The stored configuration, verbatim.
    cfg: StudyConfig,
    /// The next [`TrialNumber`] to hand out — contiguous, starting at 0.
    next_number: u64,
    /// The study's change-log head. Every trial mutation bumps it by one.
    seq: u64,
    /// The study's trials, in creation (= number) order.
    trials: Vec<TrialId>,
    /// The first distribution the study ever saw for each parameter name.
    seen: BTreeMap<String, Distribution>,
}

/// One trial plus the sequence number of its last change.
#[derive(Debug)]
struct TrialEntry {
    /// The owning study.
    study: StudyId,
    /// The study-local sequence number of this trial's last change.
    seq: u64,
    /// The snapshot itself.
    trial: FrozenTrial,
}

/// The whole replayed state of one journal.
#[derive(Debug, Default)]
pub(super) struct JournalState {
    /// Studies by identity.
    studies: BTreeMap<StudyId, StudyEntry>,
    /// Trials by identity.
    trials: BTreeMap<TrialId, TrialEntry>,
    /// State blobs by scope.
    states: BTreeMap<Scope, StateBlob>,
    /// The next study identity to hand out.
    next_study: u64,
    /// The next trial identity to hand out.
    next_trial: u64,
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

fn corrupt(detail: &str) -> Error {
    Error::Storage(format!("journal replay: {detail}"))
}

impl JournalState {
    // ---------------------------------------------------------------- reads

    /// A study's configuration.
    pub(super) fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.studies
            .get(&study)
            .map(|entry| entry.cfg.clone())
            .ok_or_else(|| no_study(study))
    }

    /// One trial's snapshot.
    pub(super) fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.trials
            .get(&trial)
            .map(|entry| entry.trial.clone())
            .ok_or_else(|| no_trial(trial))
    }

    /// A state blob, if one was ever written.
    pub(super) fn get_state(&self, scope: &Scope) -> Option<StateBlob> {
        self.states.get(scope).cloned()
    }

    /// Everything that happened in `study` after `cursor`.
    pub(super) fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        let entry = self.studies.get(&study).ok_or_else(|| no_study(study))?;
        let mut deltas: Vec<TrialDelta> = entry
            .trials
            .iter()
            .filter_map(|id| self.trials.get(id))
            .filter(|trial| trial.seq > cursor.get())
            .map(|trial| TrialDelta::new(trial.seq, trial.trial.clone()))
            .collect();
        deltas.sort_unstable_by_key(|delta| delta.seq);
        Ok((deltas, Cursor::new(entry.seq.max(cursor.get()))))
    }

    // ---------------------------------------------------------------- plans

    /// Validates a study creation and returns the op that expresses it.
    pub(super) fn plan_create_study(&self, cfg: StudyConfig) -> Result<(Op, StudyId)> {
        // Defence in depth, exactly as in `MemStorage`: no public API can
        // present an invalid configuration today, and the trait promises
        // `Error::InvalidSpace` here if one ever could.
        cfg.validate()?;
        if self.next_study == u64::MAX {
            return Err(overflow("study id"));
        }
        let study = StudyId::new(self.next_study);
        Ok((Op::CreateStudy { study, config: cfg }, study))
    }

    /// Validates a trial creation and returns the op plus what the caller sees.
    pub(super) fn plan_create_trial(
        &self,
        study: StudyId,
        template: Option<&TrialTemplate>,
        now: u64,
    ) -> Result<(Op, TrialRecord)> {
        let entry = self.studies.get(&study).ok_or_else(|| no_study(study))?;
        let number = entry.next_number;
        // Reserve everything before anything is written: an overflow must
        // leave the study exactly as it was rather than half-advanced.
        number
            .checked_add(1)
            .ok_or_else(|| overflow("trial number"))?;
        entry
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        let raw_id = self.next_trial;
        raw_id.checked_add(1).ok_or_else(|| overflow("trial id"))?;

        let id = TrialId::new(raw_id);
        let number = TrialNumber::new(number);
        Ok((
            Op::CreateTrial {
                study,
                trial: id,
                number,
                template: template.map(TrialTemplateRepr::from),
            },
            TrialRecord {
                id,
                number,
                study,
                state: TrialState::Waiting,
                created_at_millis: now,
            },
        ))
    }

    /// Validates a transition.
    ///
    /// `Ok(None)` is a **lost race**: the trial is in some other state, which
    /// is normal and writes nothing at all — a lost race must not grow the
    /// journal.
    pub(super) fn plan_transition(
        &self,
        trial: TrialId,
        from: TrialState,
        to: TrialState,
    ) -> Result<Option<Op>> {
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        // The current-state check comes first, so a stale `from` can never be
        // reported as an illegal transition.
        if entry.trial.state != from {
            return Ok(None);
        }
        if !from.can_transition_to(to) {
            return Err(Error::Conflict(format!(
                "{trial}: {from:?} -> {to:?} is not a legal transition"
            )));
        }
        self.reserve_seq(entry.study)?;
        Ok(Some(Op::Transition { trial, from, to }))
    }

    /// Validates a parameter batch — all of it, before any of it is written.
    pub(super) fn plan_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<Op> {
        let study = self.writable(trial, "write_params")?;
        let seen = &self
            .studies
            .get(&study)
            .ok_or_else(|| no_study(study))?
            .seen;

        let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
        for (name, dist, value) in batch {
            dist.validate()?;
            let recorded = seen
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

        Ok(Op::ParamsBatch {
            trial,
            params: batch
                .iter()
                .map(|(name, dist, value)| ParamEntry {
                    name: name.clone(),
                    dist: dist.clone(),
                    value: ParamValueRepr::from(*value),
                })
                .collect(),
        })
    }

    /// Validates an intermediate report.
    pub(super) fn plan_report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<Op> {
        self.writable(trial, "report")?;
        Ok(Op::Report {
            trial,
            step,
            values: JsonF64::wrap_all(values),
        })
    }

    /// Validates final objective values against the study's direction count.
    pub(super) fn plan_set_values(&self, trial: TrialId, values: &[f64]) -> Result<Op> {
        let study = self.writable(trial, "set_values")?;
        let expected = self
            .studies
            .get(&study)
            .ok_or_else(|| no_study(study))?
            .cfg
            .directions()
            .len();
        if values.len() != expected {
            return Err(Error::Conflict(format!(
                "set_values: study declares {expected} objective(s), got {}",
                values.len()
            )));
        }
        Ok(Op::SetValues {
            trial,
            values: JsonF64::wrap_all(values),
        })
    }

    /// Validates an error message.
    pub(super) fn plan_set_error(&self, trial: TrialId, message: &str) -> Result<Op> {
        self.writable(trial, "set_error")?;
        Ok(Op::SetError {
            trial,
            message: message.to_owned(),
        })
    }

    /// Validates a heartbeat.
    pub(super) fn plan_heartbeat(&self, trial: TrialId, at_millis: u64) -> Result<Op> {
        self.writable(trial, "heartbeat")?;
        Ok(Op::Heartbeat { trial, at_millis })
    }

    /// Validates a state write: the scope's owner has to exist.
    pub(super) fn plan_put_state(&self, scope: Scope, blob: StateBlob) -> Result<Op> {
        match &scope {
            Scope::Study(study)
            | Scope::Sampler(study)
            | Scope::Scheduler(study)
            | Scope::Named(study, _) => {
                if !self.studies.contains_key(study) {
                    return Err(no_study(*study));
                }
            }
            Scope::Trial(trial) => {
                if !self.trials.contains_key(trial) {
                    return Err(no_trial(*trial));
                }
            }
        }
        Ok(Op::PutState { scope, blob })
    }

    /// The study of a trial that may still be written to.
    ///
    /// Mirrors `MemStorage`'s `write_trial` preamble: unknown trials are
    /// `NotFound`, finished trials are immutable, and the study's sequence
    /// number must have room to advance.
    fn writable(&self, trial: TrialId, what: &str) -> Result<StudyId> {
        let entry = self.trials.get(&trial).ok_or_else(|| no_trial(trial))?;
        if entry.trial.state.is_finished() {
            return Err(Error::Conflict(format!(
                "{what}: {trial} is {:?} and finished trials are immutable",
                entry.trial.state
            )));
        }
        self.reserve_seq(entry.study)?;
        Ok(entry.study)
    }

    /// Checks that `study`'s sequence number can still advance.
    fn reserve_seq(&self, study: StudyId) -> Result<()> {
        let entry = self.studies.get(&study).ok_or_else(|| no_study(study))?;
        entry
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        Ok(())
    }

    // --------------------------------------------------------------- apply

    /// Folds one op into the state.
    ///
    /// `at` is the writer's clock reading (the record's `at_millis`), used
    /// wherever `MemStorage` would consult its injected clock, and `worker` is
    /// the writer — which is how [`FrozenTrial::worker`] finally gets a writer
    /// (fail-over has to know whose trial a
    /// stale heartbeat belongs to).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the op cannot be applied — an unknown trial, an
    /// identity that does not match the one replay derives, an overflowing
    /// counter. All of those mean the file is corrupt or was written by
    /// something that ignored the lock, so the honest answer is to refuse the
    /// journal rather than to invent a state.
    pub(super) fn apply(&mut self, op: &Op, at: u64, worker: WorkerId) -> Result<()> {
        match op {
            Op::CreateStudy { study, config } => self.apply_create_study(*study, config),
            Op::CreateTrial {
                study,
                trial,
                number,
                template,
            } => self.apply_create_trial(*study, *trial, *number, template.as_ref(), at, worker),
            Op::Transition { trial, to, .. } => {
                let finished_at = to.is_finished().then_some(at);
                self.edit(*trial, |record| {
                    record.state = *to;
                    if let Some(at) = finished_at {
                        record.finished_at_millis = Some(at);
                    }
                    if *to == TrialState::Running {
                        // Ownership moves with the transition into `Running`:
                        // whoever started (or restarted, after a fail-over)
                        // the trial owns it.
                        record.worker = Some(worker);
                    }
                })
            }
            Op::ParamsBatch { trial, params } => self.apply_params(*trial, params),
            Op::Report {
                trial,
                step,
                values,
            } => {
                let values = JsonF64::unwrap_all(values);
                self.edit(*trial, |record| {
                    // A repeated step overwrites in place, so the vector never
                    // grows twice for one step and an earlier step never moves
                    // behind a later one.
                    if let Some(slot) = record
                        .intermediates
                        .iter_mut()
                        .find(|(existing, _)| existing == step)
                    {
                        slot.1 = values;
                    } else {
                        record.intermediates.push((*step, values));
                    }
                })
            }
            Op::SetValues { trial, values } => {
                let values = JsonF64::unwrap_all(values);
                self.edit(*trial, |record| record.values = Some(values))
            }
            Op::SetError { trial, message } => {
                self.edit(*trial, |record| record.error = Some(message.clone()))
            }
            Op::Heartbeat { trial, at_millis } => {
                self.edit(*trial, |record| record.heartbeat_millis = Some(*at_millis))
            }
            Op::PutState { scope, blob } => {
                self.states.insert(scope.clone(), blob.clone());
                Ok(())
            }
        }
    }

    /// Applies a `create-study` op, checking the identity replay derives.
    fn apply_create_study(&mut self, study: StudyId, cfg: &StudyConfig) -> Result<()> {
        if study.get() != self.next_study {
            return Err(corrupt(&format!(
                "{study} was recorded where replay derives study#{}",
                self.next_study
            )));
        }
        self.next_study = study
            .get()
            .checked_add(1)
            .ok_or_else(|| overflow("study id"))?;
        self.studies.insert(
            study,
            StudyEntry {
                cfg: cfg.clone(),
                next_number: 0,
                seq: 0,
                trials: Vec::new(),
                seen: BTreeMap::new(),
            },
        );
        Ok(())
    }

    /// Applies a `create-trial` op, checking both identities replay derives.
    fn apply_create_trial(
        &mut self,
        study: StudyId,
        id: TrialId,
        number: TrialNumber,
        template: Option<&TrialTemplateRepr>,
        at: u64,
        worker: WorkerId,
    ) -> Result<()> {
        if id.get() != self.next_trial {
            return Err(corrupt(&format!(
                "{id} was recorded where replay derives trial#{}",
                self.next_trial
            )));
        }
        let entry = self
            .studies
            .get_mut(&study)
            .ok_or_else(|| corrupt(&format!("{id} belongs to unknown {study}")))?;
        if number.get() != entry.next_number {
            return Err(corrupt(&format!(
                "{id} was recorded as {number} where replay derives trial-number#{}",
                entry.next_number
            )));
        }
        let next_number = number
            .get()
            .checked_add(1)
            .ok_or_else(|| overflow("trial number"))?;
        let seq = entry
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        let next_trial = id
            .get()
            .checked_add(1)
            .ok_or_else(|| overflow("trial id"))?;

        let mut trial = FrozenTrial::new(id, number, study, at);
        if let Some(template) = template {
            // The fixed parameters of an enqueued (or forked) trial are known
            // before sampling; their distributions are not, so they are not
            // recorded here and do not enter the compatibility gate until a
            // `write_params` supplies them.
            trial.params = assignment_from_repr(&template.fixed);
            trial.parent = template.parent;
        }
        trial.worker = Some(worker);

        entry.next_number = next_number;
        entry.seq = seq;
        entry.trials.push(id);
        self.next_trial = next_trial;
        self.trials.insert(id, TrialEntry { study, seq, trial });
        Ok(())
    }

    /// Applies a validated parameter batch.
    fn apply_params(&mut self, trial: TrialId, params: &[ParamEntry]) -> Result<()> {
        let entry = self
            .trials
            .get_mut(&trial)
            .ok_or_else(|| corrupt(&format!("params for unknown {trial}")))?;
        let study = self
            .studies
            .get_mut(&entry.study)
            .ok_or_else(|| corrupt(&format!("{trial} belongs to unknown {}", entry.study)))?;
        let seq = study
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;

        for param in params {
            entry
                .trial
                .params
                .insert(param.name.clone(), ParamValue::from(param.value));
            entry
                .trial
                .distributions
                .insert(param.name.clone(), param.dist.clone());
            study
                .seen
                .entry(param.name.clone())
                .or_insert_with(|| param.dist.clone());
        }

        study.seq = seq;
        entry.seq = seq;
        Ok(())
    }

    /// Applies a single-trial edit and bumps the study's sequence number once.
    fn edit<F>(&mut self, trial: TrialId, edit: F) -> Result<()>
    where
        F: FnOnce(&mut FrozenTrial),
    {
        let entry = self
            .trials
            .get_mut(&trial)
            .ok_or_else(|| corrupt(&format!("a write against unknown {trial}")))?;
        let study = self
            .studies
            .get_mut(&entry.study)
            .ok_or_else(|| corrupt(&format!("{trial} belongs to unknown {}", entry.study)))?;
        let seq = study
            .seq
            .checked_add(1)
            .ok_or_else(|| overflow("sequence"))?;
        edit(&mut entry.trial);
        study.seq = seq;
        entry.seq = seq;
        Ok(())
    }

    // ------------------------------------------------------------ snapshot

    /// The whole state, in its serializable form.
    pub(super) fn to_repr(&self) -> StateRepr {
        StateRepr {
            studies: self
                .studies
                .iter()
                .map(|(id, entry)| StudyRepr {
                    id: *id,
                    cfg: entry.cfg.clone(),
                    next_number: entry.next_number,
                    seq: entry.seq,
                    trials: entry.trials.clone(),
                    seen: entry.seen.clone(),
                })
                .collect(),
            trials: self
                .trials
                .iter()
                .map(|(id, entry)| TrialEntryRepr {
                    id: *id,
                    study: entry.study,
                    seq: entry.seq,
                    trial: TrialRepr::from(&entry.trial),
                })
                .collect(),
            states: self
                .states
                .iter()
                .map(|(scope, blob)| (scope.clone(), blob.clone()))
                .collect(),
            next_study: self.next_study,
            next_trial: self.next_trial,
        }
    }

    /// Rebuilds a state from a snapshot.
    pub(super) fn from_repr(repr: StateRepr) -> Self {
        Self {
            studies: repr
                .studies
                .into_iter()
                .map(|study| {
                    (
                        study.id,
                        StudyEntry {
                            cfg: study.cfg,
                            next_number: study.next_number,
                            seq: study.seq,
                            trials: study.trials,
                            seen: study.seen,
                        },
                    )
                })
                .collect(),
            trials: repr
                .trials
                .into_iter()
                .map(|entry| {
                    (
                        entry.id,
                        TrialEntry {
                            study: entry.study,
                            seq: entry.seq,
                            trial: FrozenTrial::from(&entry.trial),
                        },
                    )
                })
                .collect(),
            states: repr.states.into_iter().collect(),
            next_study: repr.next_study,
            next_trial: repr.next_trial,
        }
    }
}

// =========================================================================
// the serializable mirror
// =========================================================================

/// A whole [`JournalState`], serializably.
///
/// A mirror rather than `#[derive(Serialize)]` on the state itself, for two
/// reasons: the maps are keyed by types JSON cannot use as object keys, and
/// every `f64` has to go through [`JsonF64`] so that a `NaN` objective value
/// survives a snapshot the same way it survives the log.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct StateRepr {
    /// Studies, in identity order.
    studies: Vec<StudyRepr>,
    /// Trials, in identity order.
    trials: Vec<TrialEntryRepr>,
    /// State blobs, in scope order.
    states: Vec<(Scope, StateBlob)>,
    /// The next study identity to hand out.
    next_study: u64,
    /// The next trial identity to hand out.
    next_trial: u64,
}

/// One study, serializably.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StudyRepr {
    /// The identity.
    id: StudyId,
    /// The stored configuration.
    cfg: StudyConfig,
    /// The next trial number.
    next_number: u64,
    /// The change-log head.
    seq: u64,
    /// The study's trials, in creation order.
    trials: Vec<TrialId>,
    /// The first distribution seen for each parameter name.
    seen: BTreeMap<String, Distribution>,
}

/// One trial entry, serializably.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrialEntryRepr {
    /// The identity.
    id: TrialId,
    /// The owning study.
    study: StudyId,
    /// The sequence number of the trial's last change.
    seq: u64,
    /// The snapshot.
    trial: TrialRepr,
}

/// A [`FrozenTrial`], serializably.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrialRepr {
    /// Storage-global identity.
    id: TrialId,
    /// Per-study ordinal.
    number: TrialNumber,
    /// The owning study.
    study: StudyId,
    /// Life-cycle state.
    state: TrialState,
    /// Sampled parameters.
    params: AssignmentRepr,
    /// The distribution each parameter came from.
    distributions: BTreeMap<String, Distribution>,
    /// Final objective values, once known.
    values: Option<Vec<JsonF64>>,
    /// Intermediate reports, in report order.
    intermediates: Vec<(u64, Vec<JsonF64>)>,
    /// Creation time.
    created_at_millis: u64,
    /// Completion time, once finished.
    finished_at_millis: Option<u64>,
    /// Last heartbeat.
    heartbeat_millis: Option<u64>,
    /// Retry count (unwritten.
    retries: u32,
    /// Why the trial failed, if it did.
    error: Option<String>,
    /// The worker that owns (or last owned) the trial.
    worker: Option<WorkerId>,
    /// The trial this one forked from.
    parent: Option<TrialId>,
    /// The per-seed sub-results of a multi-seed fan (format v2).
    ///
    /// Empty for a fan-free trial and absent from a v1 journal, which is why it
    /// carries `#[serde(default)]` — a v1 snapshot reads back with no
    /// replicates, exactly as a single implicit replicate should. The
    /// authoritative fan lives in the trial's own state blob (the sampler never
    /// needs it), so this stays empty for every trial the loop actually writes;
    /// the field exists so that the on-disk format can carry a fan without a
    /// third format change.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    replicates: Vec<ReplicateResult>,
}

impl From<&FrozenTrial> for TrialRepr {
    fn from(trial: &FrozenTrial) -> Self {
        Self {
            id: trial.id,
            number: trial.number,
            study: trial.study,
            state: trial.state,
            params: assignment_to_repr(&trial.params),
            distributions: trial.distributions.clone(),
            values: trial
                .values
                .as_ref()
                .map(|values| JsonF64::wrap_all(values)),
            intermediates: trial
                .intermediates
                .iter()
                .map(|(step, values)| (*step, JsonF64::wrap_all(values)))
                .collect(),
            created_at_millis: trial.created_at_millis,
            finished_at_millis: trial.finished_at_millis,
            heartbeat_millis: trial.heartbeat_millis,
            retries: trial.retries,
            error: trial.error.clone(),
            worker: trial.worker,
            parent: trial.parent,
            replicates: trial.replicates.clone(),
        }
    }
}

impl From<&TrialRepr> for FrozenTrial {
    fn from(repr: &TrialRepr) -> Self {
        Self {
            id: repr.id,
            number: repr.number,
            study: repr.study,
            state: repr.state,
            params: assignment_from_repr(&repr.params),
            distributions: repr.distributions.clone(),
            values: repr
                .values
                .as_ref()
                .map(|values| JsonF64::unwrap_all(values)),
            intermediates: repr
                .intermediates
                .iter()
                .map(|(step, values)| (*step, JsonF64::unwrap_all(values)))
                .collect(),
            created_at_millis: repr.created_at_millis,
            finished_at_millis: repr.finished_at_millis,
            heartbeat_millis: repr.heartbeat_millis,
            retries: repr.retries,
            error: repr.error.clone(),
            worker: repr.worker,
            parent: repr.parent,
            replicates: repr.replicates.clone(),
            // Constraint values are typed state on their own scope, not part of
            // the trial record — no `Storage` method writes them, so a replayed
            // trial has none and the on-disk format is unchanged. A reader that
            // wants them calls
            // `Study::trial_constraints`/`Study::pareto_front`.
            constraints: Vec::new(),
        }
    }
}
