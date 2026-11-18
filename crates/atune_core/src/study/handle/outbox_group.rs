//! Group commit of finalization outbox phases.
//!
//! A record's callback phases (`Initial` runs `after_trial`, `Sampler` runs
//! `on_trial_end`) and the bookkeeping phases after them (`Scheduler`,
//! `Resume`, and `Effects` when there is no effect to replay) are queued and
//! committed through one
//! [`advance_outboxes_owned`](crate::storage::TrialLifecycleStorage::advance_outboxes_owned)
//! call instead of one durable write per phase. A recovery drain also groups
//! consecutive records: their callbacks run in terminal-sequence order
//! against one study view, and one call commits all their phases. Each
//! record still passes every phase in order with the same requests, and the
//! seams are restored from the state the queued phases carry before every
//! callback, exactly as a drain that committed each phase first would see
//! them, so replay after a crash anywhere reaches the same end state.

use super::{
    Command, Error, FrozenTrial, OutboxAdvanceRequest, OutboxEffectIntent, OutboxKey, OutboxPhase,
    Result, Scope, Study, StudyView,
};
use crate::storage::{OutboxRecord, StateBlob};
use crate::study::finalization::FinalizationLease;
use crate::telemetry::OperationId;
use std::mem;
use std::sync::atomic;

/// Most records one recovery group commits together. It bounds the
/// callbacks a crash before the group's commit makes replay run again, and
/// how long a group runs on one view.
const GROUP_RECORDS: usize = 64;

/// The canonical seam state a drain restores before each callback: the
/// durable state when the drain read it, then the state its queued phase
/// advances carry, which is the durable state once they commit.
#[derive(Debug)]
pub(super) struct SeamBaseline {
    sampler: Option<StateBlob>,
    scheduler: Option<StateBlob>,
}

/// Records a recovery drain has run callbacks for but not yet committed.
#[derive(Debug, Default)]
pub(super) struct DrainGroup {
    /// The view and baseline the group's callbacks share, read when its
    /// first record joins.
    open: Option<(StudyView, SeamBaseline)>,
    /// Every member's phase advances, in member order.
    requests: Vec<OutboxAdvanceRequest>,
    /// Each member and how many phase advances it queued.
    members: Vec<(OutboxKey, u64)>,
}

impl Study {
    /// Reads the durable seam state.
    pub(super) fn read_seam_baseline(&self) -> Result<SeamBaseline> {
        Ok(SeamBaseline {
            sampler: self.storage.get_state(&Scope::Sampler(self.id))?,
            scheduler: self.storage.get_state(&Scope::Scheduler(self.id))?,
        })
    }

    /// Restores both seams from `baseline` while finalization admission is
    /// held.
    pub(super) fn restore_seam_baseline(
        &self,
        baseline: &SeamBaseline,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        if let Some(blob) = &baseline.sampler {
            admission.call_with_baseline(true, || self.sampler.restore_state(blob))?;
        }
        if let Some(blob) = &baseline.scheduler {
            admission.call_with_baseline(true, || self.scheduler.restore_state(blob))?;
        }
        self.seams_unrestored.store(false, atomic::Ordering::SeqCst);
        Ok(())
    }

    /// Runs the callbacks of an outbox at `Initial` or `Sampler` and queues
    /// the phase advances they produce onto `requests`, through `Effects`
    /// when the record has no effect to replay.
    ///
    /// The seams are restored from `baseline` before each callback, which
    /// then carries the state the queued advances commit. Returns whether
    /// the queued advances finish the record. On an error, `requests` keeps
    /// the advances of the callbacks that returned, which the caller commits.
    pub(super) fn queue_callback_phases(
        &self,
        record: &OutboxRecord,
        trial: (&StudyView, &FrozenTrial),
        baseline: &mut SeamBaseline,
        admission: &FinalizationLease<'_>,
        requests: &mut Vec<OutboxAdvanceRequest>,
    ) -> Result<bool> {
        if record.phase == OutboxPhase::Initial {
            requests.push(self.queue_after_trial(record.key, trial, baseline, admission)?);
        }
        let request = self.queue_trial_end(record, trial, baseline, admission)?;
        let finishes = record.intent.effects.is_empty() && request.effects.is_empty();
        requests.push(request);
        requests.push(OutboxAdvanceRequest::new(
            record.key,
            OutboxPhase::Scheduler,
        ));
        requests.push(OutboxAdvanceRequest::new(record.key, OutboxPhase::Resume));
        if finishes {
            requests.push(OutboxAdvanceRequest::new(record.key, OutboxPhase::Effects));
        }
        Ok(finishes)
    }

    /// Runs `after_trial` on the restored sampler; returns the `Initial`
    /// advance carrying the sampler state it leaves, which becomes the
    /// baseline's.
    fn queue_after_trial(
        &self,
        key: OutboxKey,
        (view, frozen): (&StudyView, &FrozenTrial),
        baseline: &mut SeamBaseline,
        admission: &FinalizationLease<'_>,
    ) -> Result<OutboxAdvanceRequest> {
        self.restore_seam_baseline(baseline, admission)?;
        let present = baseline.sampler.is_some();
        admission.call_with_baseline(present, || self.sampler.after_trial(view, frozen))?;
        let request = OutboxAdvanceRequest::new(key, OutboxPhase::Initial);
        let Some(state) = admission.call_with_baseline(present, || self.sampler.state())? else {
            return Ok(request);
        };
        baseline.sampler = Some(state.clone());
        Ok(request.with_sampler_state(state))
    }

    /// Runs `on_trial_end` on the restored scheduler; returns the `Sampler`
    /// advance carrying its new effects and the scheduler state it leaves,
    /// which becomes the baseline's.
    fn queue_trial_end(
        &self,
        record: &OutboxRecord,
        (view, frozen): (&StudyView, &FrozenTrial),
        baseline: &mut SeamBaseline,
        admission: &FinalizationLease<'_>,
    ) -> Result<OutboxAdvanceRequest> {
        self.restore_seam_baseline(baseline, admission)?;
        let present = baseline.scheduler.is_some();
        let commands =
            admission.call_with_baseline(present, || self.scheduler.on_trial_end(view, frozen))?;
        let effects = self.scheduler_effects(record, commands)?;
        let request =
            OutboxAdvanceRequest::new(record.key, OutboxPhase::Sampler).with_effects(effects);
        let Some(state) = admission.call_with_baseline(present, || self.scheduler.state())? else {
            return Ok(request);
        };
        baseline.scheduler = Some(state.clone());
        Ok(request.with_scheduler_state(state))
    }

    /// Validates the scheduler's trial-end commands and numbers them as new
    /// effects after the record's own.
    fn scheduler_effects(
        &self,
        record: &OutboxRecord,
        commands: Vec<Command>,
    ) -> Result<Vec<OutboxEffectIntent>> {
        let mut next_id = record
            .intent
            .effects
            .iter()
            .map(OutboxEffectIntent::id)
            .max()
            .map_or(0, |id| id.saturating_add(1));
        let mut effects = Vec::with_capacity(commands.len());
        for command in commands {
            match command {
                Command::ResumeTrial(target) => {
                    self.validate_resume_command(target)?;
                    effects.push(OutboxEffectIntent::new_with_resume(next_id, target));
                    next_id = next_id.checked_add(1).ok_or_else(|| Error::OutOfRange {
                        param: "scheduler commands".into(),
                        detail: "more than u32::MAX finalization effects".into(),
                    })?;
                }
            }
        }
        Ok(effects)
    }

    /// Commits `requests` in one call, then returns `queued`, the outcome of
    /// the callbacks that queued them. A callback error keeps first place; a
    /// commit error is appended to it.
    pub(super) fn commit_queued<T>(
        &self,
        requests: Vec<OutboxAdvanceRequest>,
        queued: Result<T>,
        operation: OperationId,
        admission: &FinalizationLease<'_>,
    ) -> Result<T> {
        let committed = if requests.is_empty() {
            Ok(())
        } else {
            self.lifecycle().and_then(|lifecycle| {
                lifecycle
                    .advance_outboxes_owned(admission.token(), requests, operation)
                    .map(drop)
            })
        };
        keep_first_error(queued, committed, "finalization group commit")
    }

    /// Adds one recovered outbox to `group`, in terminal-sequence order.
    ///
    /// A record at `Initial` or `Sampler` runs its callbacks now and joins
    /// the group; a record that needs effect replay, or fills the group,
    /// commits it. Any other record commits the group and is then driven on
    /// its own.
    pub(super) fn drain_in_group(
        &self,
        group: &mut DrainGroup,
        record: &OutboxRecord,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        if !matches!(record.phase, OutboxPhase::Initial | OutboxPhase::Sampler) {
            self.finish_group(group, admission)?;
            return self.process_outbox_owned(record.key, OperationId::NONE, admission);
        }
        match self.join_group(group, record, admission) {
            Ok(false) => Ok(()),
            Ok(true) => self.finish_group(group, admission),
            // The failed record's returned callbacks commit with the group,
            // so its next recovery resumes after them; the failed record is
            // not driven further.
            Err(primary) => keep_first_error(
                Err(primary),
                self.finish_group(group, admission),
                "finalization group commit",
            ),
        }
    }

    /// Runs the callbacks of an outbox at `Initial` or `Sampler` on the
    /// group's view and queues its advances behind the group's. Returns
    /// whether the group is to commit now: the record has effects to
    /// replay, or the group is full.
    fn join_group(
        &self,
        group: &mut DrainGroup,
        record: &OutboxRecord,
        admission: &FinalizationLease<'_>,
    ) -> Result<bool> {
        let open = match group.open.take() {
            Some(open) => open,
            None => (self.view()?, self.read_seam_baseline()?),
        };
        let (view, baseline) = group.open.insert(open);
        let frozen = self.finalization_trial(record.key.trial_id())?;
        let before = group.requests.len();
        let finishes = self.queue_callback_phases(
            record,
            (view, &frozen),
            baseline,
            admission,
            &mut group.requests,
        )?;
        let advanced = u64::try_from(group.requests.len() - before).unwrap_or(u64::MAX);
        group.members.push((record.key, advanced));
        Ok(!finishes || group.members.len() >= GROUP_RECORDS)
    }

    /// Commits the group's queued advances, then drives each member from
    /// the phase they reached, which replays any effects and records its
    /// outbox lag. The next member starts a new group with a fresh view.
    pub(super) fn finish_group(
        &self,
        group: &mut DrainGroup,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        group.open = None;
        let requests = mem::take(&mut group.requests);
        // Taken first: after a failed commit no member may be driven, which
        // would run its committed-looking callbacks again.
        let members = mem::take(&mut group.members);
        self.commit_queued(requests, Ok(()), OperationId::NONE, admission)?;
        for (key, advanced) in members {
            self.drive_outbox(key, OperationId::NONE, admission, advanced)?;
        }
        Ok(())
    }
}

/// `primary`'s outcome, unless only `cleanup` failed; when both failed, one
/// error naming both, `primary` first.
pub(super) fn keep_first_error<T>(
    primary: Result<T>,
    cleanup: Result<()>,
    context: &str,
) -> Result<T> {
    match (primary, cleanup) {
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(error)) | (Err(error), Ok(())) => Err(error),
        (Err(primary), Err(cleanup)) => Err(super::coordination::combine_errors(
            context, &primary, &cleanup,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{Command, OutboxEffectIntent, OutboxKey, OutboxPhase, Study};
    use crate::id::{TrialId, WorkerId};
    use crate::storage::{FinalizationIntent, OutboxRecord, TerminalOutcome};
    use crate::study::StudyConfig;

    /// An outbox of `trial` at `Sampler` whose intent holds `effects`.
    fn record(trial: TrialId, effects: Vec<OutboxEffectIntent>) -> OutboxRecord {
        OutboxRecord {
            key: OutboxKey::new(trial, WorkerId::new(1), 1),
            terminal: TerminalOutcome::Complete(vec![0.0]),
            phase: OutboxPhase::Sampler,
            intent: effects
                .into_iter()
                .fold(FinalizationIntent::new(), FinalizationIntent::with_effect),
            completed_effects: Vec::new(),
        }
    }

    /// Trial-end commands become effects numbered from one past the record's
    /// highest effect id, or from zero, one id each.
    #[test]
    fn trial_end_commands_take_the_ids_after_the_records_effects() {
        let study = Study::builder()
            .create(StudyConfig::new("effect-ids"))
            .expect("create the study");
        let first = study.ask().expect("ask").expect("a trial");
        let second = study.ask().expect("ask").expect("a trial");
        let targets = [first.meta().id, second.meta().id];
        let ids = |effects| -> Vec<u32> {
            let commands = targets.map(Command::ResumeTrial).to_vec();
            study
                .scheduler_effects(&record(targets[0], effects), commands)
                .expect("valid resume commands")
                .iter()
                .map(OutboxEffectIntent::id)
                .collect()
        };
        assert_eq!(ids(Vec::new()), [0, 1]);
        let own = vec![
            OutboxEffectIntent::new_with_resume(3, targets[1]),
            OutboxEffectIntent::new_with_resume(1, targets[1]),
        ];
        assert_eq!(ids(own), [4, 5]);
    }
}
