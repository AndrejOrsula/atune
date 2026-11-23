//! state planning and mutation construction.

#[cfg(test)]
use super::OUTBOX_VISITS;
#[cfg(test)]
use super::SYNC_VISITS;
use super::{
    BTreeMap, BorrowedOutboxRecord, Cursor, Distribution, Error, Excluded,
    FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, FinalizationWriteKind,
    FrozenTrial, JournalState, LeaseObservation, Op, OutboxKey, OutboxPageRequest, OutboxRecord,
    ParamEntry, ParamValueRepr, ParamWrite, Result, SafeF64, Scope, SnapshotConsistency,
    SnapshotRequest, StateBlob, StorageSnapshot, StudyConfig, StudyCreateOutcome, StudyId,
    StudyLoadOutcome, StudySummary, SyncPage, TrialDelta, TrialId, TrialNumber, TrialRecord,
    TrialState, TrialTemplate, TrialTemplateRepr, Unbounded, UserAttrs,
};
use crate::attrs;
use crate::id::WorkerId;
use crate::storage::{OutboxCursor, finalization, lifecycle};

impl JournalState {
    // ---------------------------------------------------------------- reads

    /// A study's configuration.
    pub(crate) fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.studies
            .get(&study)
            .map(|entry| entry.cfg.clone())
            .ok_or_else(|| super::no_study(study))
    }

    /// Lists study identities in the journal's stable id order.
    pub(crate) fn list_studies(&self) -> Vec<StudySummary> {
        self.studies
            .iter()
            .map(|(id, entry)| StudySummary::new(*id, entry.cfg.name()))
            .collect()
    }

    /// Resolves an exact study name without selecting an ambiguous identity.
    pub(crate) fn find_by_name(&self, name: &str) -> StudyLoadOutcome {
        let mut found = None;
        for (id, entry) in &self.studies {
            if entry.cfg.name() != name {
                continue;
            }
            if found.is_some() {
                return StudyLoadOutcome::Conflict;
            }
            found = Some(*id);
        }
        found.map_or(StudyLoadOutcome::NotFound, StudyLoadOutcome::Loaded)
    }

    /// All user-owned JSON metadata attached to a study.
    pub(crate) fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        self.studies
            .get(&study)
            .map(|entry| entry.user_attrs.clone())
            .ok_or_else(|| super::no_study(study))
    }

    /// One trial's snapshot.
    pub(crate) fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.trials
            .get(&trial)
            .map(|entry| entry.trial.clone())
            .ok_or_else(|| super::no_trial(trial))
    }

    /// Returns the complete current lease observation for raw or managed
    /// records. Raw records have the zero metadata values used by the memory
    /// oracle; managed records read their durable owner/epoch/sequence.
    pub(crate) fn observe_lifecycle(&self, trial: TrialId) -> Result<LeaseObservation> {
        let entry = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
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

    /// A state blob, if one was ever written.
    pub(crate) fn get_state(&self, scope: &Scope) -> Option<StateBlob> {
        self.states.get(scope).cloned()
    }

    /// Reads the study-wide finalization ownership observation without
    /// activating the reserved claim scope.
    pub(crate) fn finalization_observation(
        &self,
        study: StudyId,
    ) -> Result<FinalizationObservation> {
        if !self.studies.contains_key(&study) {
            return Err(super::no_study(study));
        }
        finalization::read_finalization_observation(study, super::finalization_blob(self, study))
    }

    /// Plans a durable finalization claim acquisition as an ordinary state
    /// record. The public raw state planner rejects this reserved scope; only
    /// this backend-owned path may emit it.
    pub(crate) fn plan_finalization_acquire(
        &self,
        request: FinalizationAcquireRequest,
    ) -> Result<(Op, FinalizationToken)> {
        if !self.studies.contains_key(&request.study) {
            return Err(super::no_study(request.study));
        }
        let scope = finalization::finalization_scope(request.study);
        let (blob, token) = {
            let current = self.states.get(&scope);
            finalization::plan_finalization_acquire(current, request)?
        };
        Ok((Op::PutState { scope, blob }, token))
    }

    /// Plans a durable finalization claim renewal as an ordinary state
    /// record.
    pub(crate) fn plan_finalization_renew(
        &self,
        token: FinalizationToken,
    ) -> Result<(Op, FinalizationObservation)> {
        if !self.studies.contains_key(&token.study()) {
            return Err(super::no_study(token.study()));
        }
        let scope = finalization::finalization_scope(token.study());
        let (blob, observation) = {
            let current = self.states.get(&scope);
            finalization::plan_finalization_renew(current, token)?
        };
        Ok((Op::PutState { scope, blob }, observation))
    }

    /// Plans a durable finalization claim release as an ordinary state
    /// record. The activation fence remains in the replacement blob.
    pub(crate) fn plan_finalization_release(&self, token: FinalizationToken) -> Result<(Op, ())> {
        if !self.studies.contains_key(&token.study()) {
            return Err(super::no_study(token.study()));
        }
        let scope = finalization::finalization_scope(token.study());
        let (blob, result) = {
            let current = self.states.get(&scope);
            finalization::plan_finalization_release(current, token)?
        };
        Ok((Op::PutState { scope, blob }, result))
    }

    /// Reads one durable outbox record.
    pub(crate) fn get_outbox(&self, key: OutboxKey) -> Option<OutboxRecord> {
        self.outboxes.get(&key).cloned()
    }

    /// Lists durable outboxes in their stable key order.
    pub(crate) fn list_outboxes(&self) -> Vec<OutboxRecord> {
        self.outboxes.values().cloned().collect()
    }

    /// Validates a page request and fixes the history horizon it may read.
    ///
    /// A first page captures the current study sequence. A continuation keeps
    /// the horizon carried by its cursor, while its anchor is checked against
    /// the current replayed image so forged, foreign, or stale cursors fail
    /// explicitly.
    pub(crate) fn outbox_page_horizon(&self, request: &OutboxPageRequest) -> Result<u64> {
        request.validate()?;
        let study_id = request.study();
        let study = self
            .studies
            .get(&study_id)
            .ok_or_else(|| super::no_study(study_id))?;
        let study_seq = study.seq;
        let Some(cursor) = request.after() else {
            return Ok(study_seq);
        };
        self.validate_outbox_page_cursor(cursor, study_id, study_seq)
    }

    /// Checks that a continuation cursor anchors a terminal outbox in its study.
    fn validate_outbox_page_cursor(
        &self,
        cursor: OutboxCursor,
        study_id: StudyId,
        study_seq: u64,
    ) -> Result<u64> {
        validate_cursor_history(cursor, study_id, study_seq)?;
        let record = self.outboxes.get(&cursor.key()).ok_or_else(|| {
            Error::Conflict("outbox page cursor anchor is no longer present".into())
        })?;
        let trial = self.trials.get(&cursor.key().trial_id()).ok_or_else(|| {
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
        // Outboxes are derived from terminal operations, but keeping this check
        // at the page boundary makes forged or otherwise inconsistent in-memory
        // state fail closed instead of producing a cursor that cannot be resumed.
        lifecycle::validate_outbox_terminal("outbox", cursor.key(), record, trial.trial.state)?;
        Ok(cursor.horizon())
    }

    /// Selects one page's borrowed outbox candidates in ascending position.
    ///
    /// The study's trials are read in sequence order from the cursor's
    /// position, through the `updates` index [`sync`](Self::sync) reads, and
    /// each contributes its own outboxes; so a page visits the records at and
    /// after its cursor instead of every outbox the journal holds, and
    /// the caller may stop once the page's retained limit is reached. The core
    /// page assembler still retains only the smallest bounded subset and
    /// measures each selected payload before cloning it, so this iterator
    /// never materializes the journal's complete outbox history.
    pub(crate) fn outbox_page_candidates(
        &self,
        study_id: StudyId,
        after: Option<(u64, OutboxKey)>,
        horizon: u64,
    ) -> impl Iterator<Item = Result<BorrowedOutboxRecord<'_>>> + '_ {
        let start = after.map_or((0, TrialId::new(0)), |(seq, key)| (seq, key.trial_id()));
        self.studies
            .get(&study_id)
            .into_iter()
            .flat_map(move |study| study.updates.range(start..))
            .take_while(move |(seq, _)| *seq <= horizon)
            .flat_map(move |&(seq, trial_id)| {
                let first = OutboxKey::new(trial_id, WorkerId::new(0), 0);
                let last = OutboxKey::new(trial_id, WorkerId::new(u64::MAX), u64::MAX);
                self.outboxes
                    .range(first..=last)
                    .map(move |(key, record)| (seq, trial_id, *key, record))
            })
            .inspect(|_| {
                #[cfg(test)]
                OUTBOX_VISITS.set(OUTBOX_VISITS.get() + 1);
            })
            .filter(move |(seq, _, key, _)| after.is_none_or(|after| (*seq, *key) > after))
            .map(move |(seq, trial_id, key, record)| {
                let trial = self
                    .trials
                    .get(&trial_id)
                    .ok_or_else(|| super::no_trial(trial_id))?;
                lifecycle::validate_outbox_terminal("outbox", key, record, trial.trial.state)?;
                Ok(BorrowedOutboxRecord {
                    terminal_seq: seq,
                    key,
                    record,
                })
            })
    }

    /// Everything that happened in `study` after `cursor`.
    pub(crate) fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        let entry = self
            .studies
            .get(&study)
            .ok_or_else(|| super::no_study(study))?;
        let deltas: Vec<TrialDelta> = entry
            .updates
            .range((Excluded((cursor.get(), TrialId::new(u64::MAX))), Unbounded))
            .inspect(|_| {
                #[cfg(test)]
                SYNC_VISITS.set(SYNC_VISITS.get() + 1);
            })
            .filter_map(|(seq, id)| {
                self.trials
                    .get(id)
                    .map(|trial| TrialDelta::new(*seq, trial.trial.clone()))
            })
            .collect();
        Ok(SyncPage {
            deltas,
            cursor: Cursor::new(entry.seq.max(cursor.get())),
            more: false,
        })
    }

    /// The cursor a full [`sync`](Self::sync) returns, read from the study head.
    pub(crate) fn sync_head(&self, study: StudyId) -> Result<Cursor> {
        let entry = self
            .studies
            .get(&study)
            .ok_or_else(|| super::no_study(study))?;
        Ok(Cursor::new(entry.seq))
    }

    /// [`sync`](Self::sync), bounded to at most `max_trials` deltas.
    ///
    /// Walks the post-cursor change positions in sequence order and stops
    /// after the page plus one look-ahead entry, which decides `more`; trials
    /// past the page are never cloned. `max_trials == 0` is exactly
    /// [`sync`](Self::sync). A truncated page's cursor covers its last delta
    /// and no more; an untruncated one lands on the study head like a full
    /// sync.
    ///
    /// Older snapshots can tie two trials at one sequence. A cursor cannot
    /// point *inside* such a tie, so a page never splits one: it stops before
    /// the tied group, or, when the group alone fills the page, carries the
    /// whole group past the bound rather than lose or stall on it.
    pub(crate) fn sync_limited(
        &self,
        study: StudyId,
        cursor: Cursor,
        max_trials: usize,
    ) -> Result<SyncPage> {
        if max_trials == 0 {
            return self.sync(study, cursor);
        }
        let entry = self
            .studies
            .get(&study)
            .ok_or_else(|| super::no_study(study))?;
        let delta = |(seq, id): &(u64, TrialId)| {
            self.trials
                .get(id)
                .map(|trial| TrialDelta::new(*seq, trial.trial.clone()))
        };
        let mut changed = entry
            .updates
            .range((Excluded((cursor.get(), TrialId::new(u64::MAX))), Unbounded))
            .inspect(|_| {
                #[cfg(test)]
                SYNC_VISITS.set(SYNC_VISITS.get() + 1);
            })
            .peekable();
        let mut deltas = Vec::new();
        while deltas.len() < max_trials {
            let Some(position) = changed.next() else {
                break;
            };
            deltas.extend(delta(position));
        }
        // The look-ahead: the first change this page leaves out, if any.
        let mut more = false;
        if let Some(&&(next, _)) = changed.peek() {
            more = true;
            if deltas.last().is_some_and(|last| last.seq == next) {
                if let Some(boundary) = deltas.iter().rposition(|kept| kept.seq != next) {
                    deltas.truncate(boundary + 1);
                } else {
                    while let Some(position) = changed.next_if(|(seq, _)| *seq == next) {
                        deltas.extend(delta(position));
                    }
                    more = changed.peek().is_some();
                }
            }
        }
        let page = if more {
            deltas.last().map_or(cursor, |last| Cursor::new(last.seq))
        } else {
            Cursor::new(entry.seq.max(cursor.get()))
        };
        Ok(SyncPage {
            deltas,
            cursor: page,
            more,
        })
    }

    /// Reads trials, selected side state, and finalization records from this
    /// already caught-up journal image.
    pub(crate) fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let SyncPage { deltas, cursor, .. } = self.sync(request.study(), request.cursor())?;
        let mut scopes = request.concrete_scopes(&deltas);
        for scope in self.states.keys() {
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
        let states: BTreeMap<Scope, StateBlob> = scopes
            .into_iter()
            .filter_map(|scope| self.states.get(&scope).cloned().map(|blob| (scope, blob)))
            .collect();

        let mut outboxes = Vec::new();
        if request.includes_outbox() {
            for record in self.outboxes.values() {
                let trial = self
                    .trials
                    .get(&record.key.trial_id())
                    .ok_or_else(|| super::no_trial(record.key.trial_id()))?;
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

    // ---------------------------------------------------------------- plans

    /// Validates a study creation and returns the op that expresses it.
    pub(crate) fn plan_create_study(&self, cfg: StudyConfig) -> Result<(Op, StudyId)> {
        // Defence in depth, exactly as in `MemStorage`: no public API can
        // present an invalid configuration today, and the trait promises
        // `Error::InvalidSpace` here if one ever could.
        cfg.validate()?;
        if self.next_study == u64::MAX {
            return Err(super::overflow("study id"));
        }
        let study = StudyId::new(self.next_study);
        Ok((Op::CreateStudy { study, config: cfg }, study))
    }

    /// Plans the atomic catalog create-if-empty operation.
    ///
    /// The caller invokes this only after the journal append lease has been
    /// acquired and the state has caught up with the current file tail. A
    /// losing caller therefore returns `Occupied` without emitting an op.
    pub(crate) fn plan_create_if_empty(
        &self,
        cfg: StudyConfig,
    ) -> Result<(Option<Op>, StudyCreateOutcome)> {
        cfg.validate()?;
        if !self.studies.is_empty() {
            return Ok((None, StudyCreateOutcome::Occupied));
        }
        let (op, study) = self.plan_create_study(cfg)?;
        Ok((Some(op), StudyCreateOutcome::Created(study)))
    }

    /// Validates a trial creation and returns the op plus what the caller sees.
    pub(crate) fn plan_create_trial(
        &self,
        study: StudyId,
        template: Option<&TrialTemplate>,
        now: u64,
    ) -> Result<(Op, TrialRecord)> {
        let entry = self
            .studies
            .get(&study)
            .ok_or_else(|| super::no_study(study))?;
        let number = entry.next_number;
        // Reserve everything before anything is written: an overflow must
        // leave the study exactly as it was rather than half-advanced.
        number
            .checked_add(1)
            .ok_or_else(|| super::overflow("trial number"))?;
        entry
            .seq
            .checked_add(1)
            .ok_or_else(|| super::overflow("sequence"))?;
        let raw_id = self.next_trial;
        raw_id
            .checked_add(1)
            .ok_or_else(|| super::overflow("trial id"))?;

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
    pub(crate) fn plan_transition(
        &self,
        trial: TrialId,
        from: TrialState,
        to: TrialState,
    ) -> Result<Option<Op>> {
        if self.lifecycle.contains_key(&trial) {
            return Err(super::unsupported("try_transition"));
        }
        let entry = self
            .trials
            .get(&trial)
            .ok_or_else(|| super::no_trial(trial))?;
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
    pub(crate) fn plan_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<Op> {
        let study = self.writable(trial, "write_params")?;
        let seen = &self
            .studies
            .get(&study)
            .ok_or_else(|| super::no_study(study))?
            .seen;

        let mut in_batch: BTreeMap<&str, &Distribution> = BTreeMap::new();
        for entry in batch {
            let (name, dist, value) = (&entry.name, &entry.distribution, &entry.value);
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
                .map(|entry| ParamEntry {
                    name: entry.name.clone(),
                    dist: entry.distribution.clone(),
                    value: ParamValueRepr::from(entry.value),
                })
                .collect(),
        })
    }

    /// Validates an intermediate report.
    pub(crate) fn plan_report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<Op> {
        self.writable(trial, "report")?;
        Ok(Op::Report {
            trial,
            step,
            values: SafeF64::wrap_all(values),
        })
    }

    /// Validates final objective values against the study's direction count.
    pub(crate) fn plan_set_values(&self, trial: TrialId, values: &[f64]) -> Result<Op> {
        let study = self.writable(trial, "set_values")?;
        let expected = self
            .studies
            .get(&study)
            .ok_or_else(|| super::no_study(study))?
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
            values: SafeF64::wrap_all(values),
        })
    }

    /// Validates one raw study user-attribute write.
    pub(crate) fn plan_set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<Op> {
        attrs::validate_user_attr_key(key)?;
        self.studies
            .get(&study)
            .ok_or_else(|| super::no_study(study))?;
        Ok(Op::SetStudyUserAttr {
            study,
            key: key.to_owned(),
            value,
        })
    }

    /// Validates one raw unfinished-trial user-attribute write.
    pub(crate) fn plan_set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<Op> {
        attrs::validate_user_attr_key(key)?;
        self.writable(trial, "set_trial_user_attr")?;
        Ok(Op::SetTrialUserAttr {
            trial,
            key: key.to_owned(),
            value,
        })
    }

    /// Validates an error message.
    pub(crate) fn plan_set_error(&self, trial: TrialId, message: &str) -> Result<Op> {
        self.writable(trial, "set_error")?;
        Ok(Op::SetError {
            trial,
            message: message.to_owned(),
        })
    }

    /// Validates a heartbeat.
    pub(crate) fn plan_heartbeat(&self, trial: TrialId, at_millis: u64) -> Result<Op> {
        self.writable(trial, "heartbeat")?;
        Ok(Op::Heartbeat { trial, at_millis })
    }

    /// Validates a state write: the scope's owner has to exist.
    pub(crate) fn plan_put_state(&self, scope: Scope, blob: StateBlob) -> Result<Op> {
        if let Some(trial) = self.managed_trial_for_scope(&scope) {
            return Err(super::unsupported(&format!("put_state for {trial}")));
        }
        match &scope {
            Scope::Study(study)
            | Scope::Sampler(study)
            | Scope::Scheduler(study)
            | Scope::Named(study, _) => {
                if !self.studies.contains_key(study) {
                    return Err(super::no_study(*study));
                }
                if finalization::is_reserved_finalization_scope(&scope, *study) {
                    return Err(Error::Unsupported(
                        "finalization ownership state is reserved".into(),
                    ));
                }
                if lifecycle::canonical_state_scope(&scope).is_some() {
                    super::validate_finalization_access(
                        self,
                        *study,
                        None,
                        FinalizationWriteKind::CanonicalStateReplacement,
                    )?;
                }
            }
            Scope::Trial(trial) => {
                if !self.trials.contains_key(trial) {
                    return Err(super::no_trial(*trial));
                }
            }
        }
        Ok(Op::PutState { scope, blob })
    }
}

fn validate_cursor_history(cursor: OutboxCursor, study_id: StudyId, study_seq: u64) -> Result<()> {
    if cursor.study() != study_id {
        return Err(Error::Conflict(
            "outbox page cursor belongs to another study".into(),
        ));
    }
    if cursor.horizon() > study_seq {
        return Err(Error::Conflict(
            "outbox page cursor is beyond the current study history".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{FinalizationIntent, OutboxPhase, TerminalOutcome};

    fn study_state(name: &str) -> (JournalState, StudyId) {
        let mut state = JournalState::default();
        let (op, study) = state
            .plan_create_study(StudyConfig::new(name))
            .expect("study plan");
        state.apply(&op, 0, WorkerId::new(1)).expect("create study");
        (state, study)
    }

    fn trial(state: &mut JournalState, study: StudyId) -> TrialId {
        let (op, record) = state.plan_create_trial(study, None, 0).expect("trial plan");
        let id = record.id;
        state.apply(&op, 0, WorkerId::new(1)).expect("create trial");
        id
    }

    fn terminal_trial(state: &mut JournalState, study: StudyId) -> (TrialId, OutboxKey) {
        let trial = trial(state, study);
        let running = state
            .plan_transition(trial, TrialState::Waiting, TrialState::Running)
            .expect("running plan")
            .expect("waiting trial transitions");
        state
            .apply(&running, 0, WorkerId::new(1))
            .expect("start trial");
        let complete = state
            .plan_transition(trial, TrialState::Running, TrialState::Complete)
            .expect("complete plan")
            .expect("running trial transitions");
        state
            .apply(&complete, 0, WorkerId::new(1))
            .expect("complete trial");
        let key = OutboxKey::new(trial, WorkerId::new(1), 1);
        state.outboxes.insert(
            key,
            OutboxRecord {
                key,
                terminal: TerminalOutcome::Complete(vec![]),
                phase: OutboxPhase::Initial,
                intent: FinalizationIntent::default(),
                completed_effects: vec![],
            },
        );
        (trial, key)
    }

    fn request(study: StudyId, horizon: u64, position: u64, key: OutboxKey) -> OutboxPageRequest {
        OutboxPageRequest::new(study, 1, 1024)
            .with_after(OutboxCursor::new(study, horizon, position, key))
    }

    #[test]
    fn outbox_page_cursor_rejects_missing_record_and_trial() {
        let (mut state, study) = study_state("missing-outbox-cursor");
        let key = OutboxKey::new(TrialId::new(99), WorkerId::new(1), 1);
        let missing_record = state.outbox_page_horizon(&request(study, 0, 0, key));
        assert!(
            matches!(missing_record, Err(Error::Conflict(message)) if message == "outbox page cursor anchor is no longer present")
        );

        let (_, key) = terminal_trial(&mut state, study);
        state.trials.remove(&key.trial_id());
        let missing_trial = state.outbox_page_horizon(&request(study, 0, 0, key));
        assert!(
            matches!(missing_trial, Err(Error::Conflict(message)) if message == "outbox page cursor anchor trial is no longer present")
        );
    }

    #[test]
    fn outbox_page_cursor_rejects_foreign_trial() {
        let (mut state, study) = study_state("foreign-outbox-cursor");
        let (other_op, other_study) = state
            .plan_create_study(StudyConfig::new("other-outbox-cursor"))
            .expect("other study plan");
        state
            .apply(&other_op, 0, WorkerId::new(1))
            .expect("create other study");
        let (_, key) = terminal_trial(&mut state, other_study);
        let error = state
            .outbox_page_horizon(&request(study, 0, 0, key))
            .expect_err("foreign anchor must fail");
        assert!(
            matches!(error, Error::Conflict(message) if message == "outbox page cursor anchor belongs to another study")
        );
    }

    #[test]
    fn outbox_page_cursor_rejects_incompatible_terminal_sequence() {
        let (mut state, study) = study_state("sequence-outbox-cursor");
        let (_, key) = terminal_trial(&mut state, study);
        state.studies.get_mut(&study).expect("study").seq = 1;
        let error = state
            .outbox_page_horizon(&request(study, 1, 1, key))
            .expect_err("position differing from terminal sequence must fail");
        assert!(
            matches!(error, Error::Conflict(message) if message == "outbox page cursor anchor has an incompatible terminal sequence")
        );
    }

    #[test]
    fn outbox_page_cursor_rejects_nonterminal_trial() {
        let (mut state, study) = study_state("nonterminal-outbox-cursor");
        let trial = trial(&mut state, study);
        let key = OutboxKey::new(trial, WorkerId::new(1), 1);
        state.outboxes.insert(
            key,
            OutboxRecord {
                key,
                terminal: TerminalOutcome::Complete(vec![]),
                phase: OutboxPhase::Initial,
                intent: FinalizationIntent::default(),
                completed_effects: vec![],
            },
        );
        let error = state
            .outbox_page_horizon(&request(study, 1, 1, key))
            .expect_err("nonterminal anchor must fail");
        assert!(
            matches!(&error, Error::Conflict(message) if message == "outbox page cursor anchor trial is not terminal"),
            "unexpected error: {error:?}"
        );
    }
}
