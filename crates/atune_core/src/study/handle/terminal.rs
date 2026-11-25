use super::outbox_group::DrainGroup;
use super::{
    Error, FencedMutation, FinalizationIntent, FrozenTrial, Ordering, OutboxAdvanceRequest,
    OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent, OutboxKey, OutboxPhase, Outcome,
    ReplacementOutcome, ReplacementSpec, Result, Scope, Study, StudyEvent, TerminalOutcome,
    TerminalRequest, TrialCtx, TrialId, TrialLifecycleStorage, TrialNumber, TrialOwnerToken,
    TrialState, TrialStateSpec, TrialTemplate, outbox_group,
};
use crate::storage::{FinalizedStateRequest, OutboxEffectKey, OutboxRecord, StateBlob};
use crate::study::finalization::FinalizationLease;
use crate::telemetry::{self, Metric, OperationId};
use core::result::Result as StdResult;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// The trial state committed by a terminal lifecycle outcome.
const fn terminal_state(outcome: &TerminalOutcome) -> TrialState {
    match outcome {
        TerminalOutcome::Complete(_) => TrialState::Complete,
        TerminalOutcome::Pruned(_) => TrialState::Pruned,
        TerminalOutcome::Failed(_) => TrialState::Failed,
    }
}

impl Study {
    /// Completes a trial with its objective values.
    ///
    /// Values and the terminal state are committed atomically under the
    /// context's owner/epoch fence. A stale worker therefore cannot complete a
    /// trial after another worker has reclaimed it.
    ///
    /// This and the other terminal `tell_*` methods consume the context, so
    /// the handle of a finished or suspended trial cannot stay usable.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if the value count does not match the study's
    /// directions or the trial has already finished; [`Error::Scheduler`] if the
    /// scheduler asks to resume a trial that is not paused; plus anything storage
    /// or a stateful seam reports.
    pub fn tell(&self, mut ctx: TrialCtx<'_>, outcome: Outcome) -> Result<()> {
        self.tell_recoverable(&mut ctx, outcome)
    }

    /// Non-consuming terminal boundary for adapters that must preserve a live
    /// operation when the atomic terminal commit fails.
    ///
    /// While the failed call left the trial `Running` under this context, the
    /// context keeps renewing its lease, so a retry is not raced by stale
    /// fail-over.
    ///
    /// Once terminal state and initial outbox intent commit, later callback
    /// failures are recoverable through [`recover_finalizations`](Self::recover_finalizations).
    #[doc(hidden)]
    pub fn tell_recoverable(&self, ctx: &mut TrialCtx<'_>, outcome: Outcome) -> Result<()> {
        self.terminal_ctx(ctx, TerminalOutcome::Complete(outcome.into_values()), None)
    }

    /// Records a trial as pruned.
    ///
    /// **No values are written.** A pruned trial's objective value *is* its
    /// last intermediate report
    /// ([`FrozenTrial::objective_value`](crate::trial::FrozenTrial::objective_value)),
    /// and writing a copy of it would only create a second source of truth
    /// that could disagree. A trial pruned before its first report therefore
    /// has no objective value at all, which is the honest answer.
    ///
    /// # Errors
    ///
    /// As [`tell`](Study::tell), minus the value-count conflict.
    pub fn tell_pruned(&self, mut ctx: TrialCtx<'_>) -> Result<()> {
        self.tell_pruned_recoverable(&mut ctx)
    }

    /// Recoverable non-consuming form of [`tell_pruned`](Self::tell_pruned).
    #[doc(hidden)]
    pub fn tell_pruned_recoverable(&self, ctx: &mut TrialCtx<'_>) -> Result<()> {
        self.terminal_ctx(ctx, TerminalOutcome::Pruned(None), None)
    }

    /// Records a trial as failed, keeping `message`.
    ///
    /// The error text and terminal state are committed atomically under the
    /// context's owner/epoch fence. The record, its parameters and the message
    /// all survive; only the sampler's view of the trial does not
    /// ([`StudyView::visible`](crate::study::StudyView::visible) filters failures out).
    ///
    /// # Errors
    ///
    /// As [`tell`](Study::tell).
    pub fn tell_failed(&self, mut ctx: TrialCtx<'_>, message: &str) -> Result<()> {
        self.tell_failed_recoverable(&mut ctx, message)
    }

    /// Recoverable non-consuming form of [`tell_failed`](Self::tell_failed).
    #[doc(hidden)]
    pub fn tell_failed_recoverable(&self, ctx: &mut TrialCtx<'_>, message: &str) -> Result<()> {
        self.terminal_ctx(ctx, TerminalOutcome::Failed(message.to_owned()), None)
    }

    /// Finalizes a trial whose owner token was durably handed to an external
    /// scripted worker. This is the cross-process companion to ask/tell; it
    /// runs the same atomic outbox and callback pipeline as [`tell`](Self::tell).
    ///
    /// When another operation holds this handle's seams (or another handle
    /// holds the study's finalization claim), the terminal state commits
    /// without seam effects and its callbacks are left to the active drainer
    /// or a later [`recover_finalizations`](Self::recover_finalizations).
    #[doc(hidden)]
    pub fn finalize_owned(&self, token: TrialOwnerToken, outcome: TerminalOutcome) -> Result<()> {
        let Some(admission) = self.admit_or_state_free()? else {
            return self.finalize_owned_state_free(token, outcome);
        };
        let result = self.finalize_owned_inner(token, outcome, &admission);
        self.complete_finalization_owned(admission, result)
    }

    /// Reads the trial an external owner token names, refusing a foreign one.
    fn external_trial(&self, token: TrialOwnerToken) -> Result<FrozenTrial> {
        let trial = self.storage.get_trial(token.trial_id())?;
        if trial.study != self.id {
            return Err(Error::Conflict(format!(
                "trial {} belongs to study {}, not {}",
                trial.id, trial.study, self.id
            )));
        }
        Ok(trial)
    }

    /// Whether `key` already has a terminal record, which makes this call an
    /// idempotent retry; a record that disagrees with the retry is refused.
    fn terminal_already_recorded(
        lifecycle: &dyn TrialLifecycleStorage,
        key: OutboxKey,
        trial: TrialId,
        outcome: &TerminalOutcome,
    ) -> Result<bool> {
        let Some(record) = lifecycle.get_outbox(key)? else {
            return Ok(false);
        };
        if record.key != key {
            return Err(Error::Conflict(format!(
                "terminal retry for {trial} disagrees with its owner token"
            )));
        }
        if record.terminal != *outcome {
            return Err(Error::Conflict(format!(
                "terminal retry for {trial} disagrees with its durable outcome"
            )));
        }
        Ok(true)
    }

    /// [`finalize_owned`](Self::finalize_owned) without finalization
    /// admission: the terminal state commits fenced by the owner token alone,
    /// with no sampler/scheduler state, and the outbox is handed to the
    /// active drainer. An existing record makes this an idempotent retry.
    fn finalize_owned_state_free(
        &self,
        token: TrialOwnerToken,
        outcome: TerminalOutcome,
    ) -> Result<()> {
        let trial = self.external_trial(token)?;
        let operation = self.trial_operation(trial.id)?;
        let lifecycle = self.lifecycle()?;
        let key = OutboxKey::from_token(token);
        if !Self::terminal_already_recorded(lifecycle, key, trial.id, &outcome)? {
            let state = terminal_state(&outcome);
            if let Err(error) = lifecycle.terminal_with_intent(
                TerminalRequest::new(token, outcome).with_operation(operation),
                FinalizationIntent::new(),
            ) {
                if matches!(error, Error::LeaseLost) {
                    return Err(error);
                }
                return self.terminalize_failed_state_free_after_error(
                    token,
                    trial.id,
                    trial.number,
                    error,
                    FinalizationIntent::new(),
                    "external terminalization failed",
                    operation,
                    lifecycle,
                );
            }
            return self.finish_state_free_terminal(token, trial.id, trial.number, state);
        }
        self.hand_off_state_free_outbox()
    }

    fn finalize_owned_inner(
        &self,
        token: TrialOwnerToken,
        outcome: TerminalOutcome,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        let trial = self.external_trial(token)?;
        // Capture the worker operation before any terminal path consumes the
        // per-trial map. External finalization commonly has NONE, because the
        // operation may belong to another process; a live map entry is carried
        // through the complete outbox drain when one exists.
        let operation = self.trial_operation(token.trial_id())?;
        let key = OutboxKey::from_token(token);
        let terminal_state = terminal_state(&outcome);
        let lifecycle = self.lifecycle()?;
        let Some(committed_now) = self.commit_terminal_outcome_owned(
            lifecycle, token, &trial, outcome, operation, admission,
        )?
        else {
            return Ok(());
        };
        if committed_now {
            self.emit(StudyEvent::TrialStateChanged {
                study: self.id,
                trial: trial.id,
                number: trial.number,
                worker: token.worker(),
                from: TrialState::Running,
                to: terminal_state,
                // Usually `NONE`: this path finalizes work an external scripted
                // worker was handed, so the operation that started the trial
                // belongs to that worker's process, not this handle.
                operation: self.end_trial_operation(trial.id)?,
            });
        }
        self.process_outbox_owned(key, operation, admission)
    }

    fn commit_terminal_outcome_owned(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        token: TrialOwnerToken,
        trial: &FrozenTrial,
        outcome: TerminalOutcome,
        operation: OperationId,
        admission: &FinalizationLease<'_>,
    ) -> Result<Option<bool>> {
        let key = OutboxKey::from_token(token);
        if Self::terminal_already_recorded(lifecycle, key, trial.id, &outcome)? {
            return Ok(Some(false));
        }
        let intent = match self.capture_terminal_intent(admission) {
            Ok(intent) => intent,
            Err(error) => {
                self.terminalize_failed_after_error_owned(
                    lifecycle,
                    token,
                    trial.id,
                    trial.number,
                    error,
                    FinalizationIntent::new(),
                    "external terminal preparation failed",
                    admission,
                )?;
                return Ok(None);
            }
        };
        if let Err(error) = lifecycle.terminal_with_intent_owned(
            admission.token(),
            TerminalRequest::new(token, outcome).with_operation(operation),
            intent,
        ) {
            if matches!(error, Error::LeaseLost) {
                return Err(error);
            }
            self.terminalize_failed_after_error_owned(
                lifecycle,
                token,
                trial.id,
                trial.number,
                error,
                FinalizationIntent::new(),
                "external terminalization failed",
                admission,
            )?;
            return Ok(None);
        }
        Ok(Some(true))
    }

    fn capture_terminal_intent(
        &self,
        admission: &FinalizationLease<'_>,
    ) -> Result<FinalizationIntent> {
        let mut intent = FinalizationIntent::new();
        if let Some(state) = self.capture_sampler_state(admission)? {
            intent = intent.with_sampler_state(state);
        }
        if let Some(state) = self.capture_scheduler_state(admission)? {
            intent = intent.with_scheduler_state(state);
        }
        Ok(intent)
    }

    /// Suspends a trial, keeping its checkpoint — the execution of
    /// [`Decision::Pause`](crate::scheduler::Decision::Pause).
    ///
    /// The trial moves `Running -> Paused`, a **non-terminal** state: no values
    /// are written, its recorded checkpoint reference is left in place, and it
    /// can be woken later with
    /// [`Command::ResumeTrial`](crate::scheduler::Command::ResumeTrial). Because
    /// a paused trial is not finished, the sampler's
    /// [`after_trial`](crate::sampler::Sampler::after_trial) and the scheduler's
    /// [`on_trial_end`](crate::scheduler::Scheduler::on_trial_end) — both defined
    /// as terminal-state callbacks — do **not** run here; the seam state that a
    /// pause decision may have mutated (in
    /// [`on_report`](crate::scheduler::Scheduler::on_report)) is persisted so a
    /// resume across a reopen is exact.
    ///
    /// # Errors
    ///
    /// When another worker of this handle is inside a sampler or scheduler
    /// call, the pause commits without that snapshot: the seams are not
    /// touched, and the next owned finalization persists their current state.
    ///
    /// [`Error::Storage`] on a backend fault; anything a stateful sampler's or
    /// scheduler's [`state`](crate::sampler::Sampler::state) reports while its
    /// blob is persisted.
    pub fn tell_paused(&self, mut ctx: TrialCtx<'_>) -> Result<()> {
        self.tell_paused_recoverable(&mut ctx)
    }

    /// Recoverable non-consuming form of [`tell_paused`](Self::tell_paused).
    #[doc(hidden)]
    pub fn tell_paused_recoverable(&self, ctx: &mut TrialCtx<'_>) -> Result<()> {
        if let Some(admission) = self.admit_or_state_free()? {
            let result = self.tell_paused_recoverable_owned(ctx, &admission);
            let result = self.keep_live_lease(ctx, result);
            self.complete_finalization_owned(admission, result)
        } else {
            let result = self.tell_paused_state_free(ctx);
            self.keep_live_lease(ctx, result)
        }
    }

    /// Pauses without finalization admission: the `Running -> Paused`
    /// transition commits fenced by the owner token alone and no seam state
    /// is captured, so no sampler or scheduler call runs here.
    fn tell_paused_state_free(&self, ctx: &mut TrialCtx<'_>) -> Result<()> {
        let meta = *ctx.meta();
        let trial = meta.id;
        let lifecycle = self.lifecycle()?;
        let token = ctx.commit_owner_token()?;
        let retry = self.retry_for_attempt(ctx);
        let operation = self.trial_operation(trial)?;
        // Join the renewer before the fenced pause commit (see the owned path).
        ctx.stop_lease();
        if let Err(error) = ctx.fenced_mutate(FencedMutation::Pause) {
            if matches!(error, Error::LeaseLost) {
                return Err(error);
            }
            let intent = self.fallback_finalization_intent(ctx, retry);
            return self.terminalize_failed_state_free_after_error(
                token,
                trial,
                meta.number,
                error,
                intent,
                "pause commit failed",
                operation,
                lifecycle,
            );
        }
        self.emit(StudyEvent::TrialStateChanged {
            study: self.id,
            trial,
            number: meta.number,
            worker: token.worker(),
            from: TrialState::Running,
            to: TrialState::Paused,
            operation: self.end_trial_operation(trial)?,
        });
        Ok(())
    }

    fn tell_paused_recoverable_owned(
        &self,
        ctx: &mut TrialCtx<'_>,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        let meta = *ctx.meta();
        let trial = meta.id;
        let lifecycle = self.lifecycle()?;
        let token = ctx.commit_owner_token()?;
        let retry = self.retry_for_attempt(ctx);
        let (sampler_state, scheduler_state) = match self.capture_pause_seam_states(admission) {
            Ok(states) => states,
            Err((error, sampler_state)) => {
                let mut intent = self.fallback_finalization_intent(ctx, retry);
                intent.sampler_state = sampler_state;
                ctx.stop_lease();
                return self.terminalize_failed_after_error_owned(
                    lifecycle,
                    token,
                    trial,
                    meta.number,
                    error,
                    intent,
                    "pause state preparation failed",
                    admission,
                );
            }
        };
        // Join the renewer before the fenced pause commit: once the trial is
        // `Paused` a racing heartbeat could only fail.
        ctx.stop_lease();
        if let Err(error) = ctx.fenced_mutate_owned(
            admission.token(),
            FencedMutation::PauseWithState {
                sampler_state,
                scheduler_state,
            },
        ) {
            if matches!(error, Error::LeaseLost) {
                return Err(error);
            }
            let intent = self.fallback_finalization_intent(ctx, retry);
            ctx.stop_lease();
            return self.terminalize_failed_after_error_owned(
                lifecycle,
                token,
                trial,
                meta.number,
                error,
                intent,
                "pause commit failed",
                admission,
            );
        }
        ctx.stop_lease();
        self.emit(StudyEvent::TrialStateChanged {
            study: self.id,
            trial,
            number: meta.number,
            worker: self.worker,
            from: TrialState::Running,
            to: TrialState::Paused,
            // A pause ends the in-flight span; the resume that wakes the trial
            // opens a new one.
            operation: self.end_trial_operation(trial)?,
        });
        Ok(())
    }

    fn capture_pause_seam_states(
        &self,
        admission: &FinalizationLease<'_>,
    ) -> PauseSeamCaptureResult {
        let sampler_state = self
            .capture_sampler_state(admission)
            .map_err(|error| (error, None))?;
        let scheduler_state = match self.capture_scheduler_state(admission) {
            Ok(state) => state,
            Err(error) => return Err((error, sampler_state)),
        };
        Ok((sampler_state, scheduler_state))
    }

    /// Returns the next retry intent for a context that is being failed by
    /// lifecycle recovery rather than by the objective itself.
    fn retry_for_attempt(&self, ctx: &TrialCtx<'_>) -> Option<(TrialId, u32)> {
        (ctx.attempt() < self.retry.max_retries)
            .then_some((ctx.meta().id, ctx.attempt().saturating_add(1)))
    }

    /// Builds the minimal durable intent that is safe after preparation failed.
    ///
    /// Fork preparation is deliberately not retried here: an invalid fork must
    /// not prevent the source trial from reaching a terminal state. A retry,
    /// when one was already requested, uses the context snapshot rather than a
    /// second storage read so a partial/failed read cannot lose the full
    /// configuration.
    fn fallback_finalization_intent(
        &self,
        ctx: &TrialCtx<'_>,
        retry: Option<(TrialId, u32)>,
    ) -> FinalizationIntent {
        let Some((source, attempt)) = retry else {
            return FinalizationIntent::new();
        };
        let replacement = ReplacementSpec::new(
            TrialTemplate::new_with_fixed_params(ctx.configuration_snapshot()),
            attempt,
            Some(source),
        )
        .with_max_trials(self.budget.max_trials);
        FinalizationIntent::new()
            .with_effect(OutboxEffectIntent::new_with_replacement(0, replacement))
    }

    /// Terminalizes a failure while the caller already owns local finalization
    /// admission.
    #[expect(
        clippy::too_many_arguments,
        reason = "the recovery boundary records the exact lifecycle token, trial identity, cause, intent, and diagnostic context"
    )]
    fn terminalize_failed_after_error_owned(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        token: TrialOwnerToken,
        trial: TrialId,
        number: TrialNumber,
        primary: Error,
        intent: FinalizationIntent,
        context: &str,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        let failure = TerminalOutcome::Failed(format!("{context}: {primary}"));
        let operation = self.trial_operation(trial)?;
        match lifecycle.terminal_with_intent_owned(
            admission.token(),
            TerminalRequest::new(token, failure).with_operation(operation),
            intent,
        ) {
            Ok(key) => {
                self.emit(StudyEvent::TrialStateChanged {
                    study: self.id,
                    trial,
                    number,
                    worker: token.worker(),
                    from: TrialState::Running,
                    to: TrialState::Failed,
                    operation: self.end_trial_operation(trial)?,
                });
                match self.process_outbox_owned(key, operation, admission) {
                    Ok(()) => Err(primary),
                    Err(cleanup) => Err(super::coordination::combine_errors(
                        "failed lifecycle recovery cleanup",
                        &primary,
                        &cleanup,
                    )),
                }
            }
            Err(cleanup) => Err(super::coordination::combine_errors(
                "failed lifecycle recovery terminal fallback",
                &primary,
                &cleanup,
            )),
        }
    }

    // ----------------------------------------------------------------- private

    /// Restarts the renewer a failed terminal or pause call joined while the
    /// trial is still `Running` under `ctx`'s owner token.
    ///
    /// The decision reads the trial's ownership, not the error: an owned
    /// commit also reports `LeaseLost` for a stale study finalization owner,
    /// which leaves the trial `Running` under this context, and an ordinary
    /// error can hide a commit that landed. A still-owned trial keeps its
    /// heartbeat, so a stale sweep cannot fail it over before a retry. A trial
    /// that left `Running` or changed owner keeps its renewer stopped, so a
    /// retry still replays a landed commit idempotently.
    ///
    /// An owned call checks before it completes its finalization admission:
    /// that cleanup can rescan and drive other trials' outboxes for longer
    /// than the fail-over grace.
    ///
    /// When the observation itself fails the renewer restarts. Its fenced
    /// renewals re-check ownership, so a wrong restart only marks the context
    /// lost (a retry of a landed commit then reports `LeaseLost`, and the
    /// durable outbox stays recoverable), whereas a wrong stop would let a
    /// sweep fail a still-owned trial over.
    fn keep_live_lease(&self, ctx: &mut TrialCtx<'_>, result: Result<()>) -> Result<()> {
        if result.is_err()
            && let Some(token) = ctx.stopped_lease()
        {
            let owned = match self
                .lifecycle()
                .and_then(|lifecycle| lifecycle.observe(token.trial_id()))
            {
                Ok(lease) => {
                    lease.state() == TrialState::Running
                        && lease.owner() == Some(token.worker())
                        && lease.epoch() == token.epoch()
                }
                Err(_) => true,
            };
            if owned {
                ctx.restart_lease();
            }
        }
        result
    }

    /// Commits terminal outcome plus initial callback/effect state, then drives
    /// its durable outbox. A failed call leaves `ctx` live and usable while
    /// the trial stays `Running` under it ([`keep_live_lease`](Self::keep_live_lease)).
    pub(super) fn terminal_ctx(
        &self,
        ctx: &mut TrialCtx<'_>,
        outcome: TerminalOutcome,
        retry: Option<(TrialId, u32)>,
    ) -> Result<()> {
        let meta = *ctx.meta();
        let token = ctx.commit_owner_token()?;
        // The operation is owned by the running trial. Read it before the
        // terminal event below removes it, then use the same value for every
        // outbox request in this live drain.
        let operation = self.trial_operation(meta.id)?;
        let lifecycle = self.lifecycle()?;
        if let Some(admission) = self.admit_or_state_free()? {
            let result = self
                .terminal_ctx_owned(ctx, outcome, retry, token, operation, lifecycle, &admission);
            let result = self.keep_live_lease(ctx, result);
            self.complete_finalization_owned(admission, result)
        } else {
            // A same-handle finalizer cannot be joined from a callback:
            // doing so would wait on the very callback that is trying to
            // re-enter the handle. Commit only the state-free terminal
            // intent and let the active drainer rescan it. A durable
            // owner on another handle follows the same path, but the
            // recovery attempt below reports typed backpressure.
            let result = self.terminal_ctx_state_free(ctx, &outcome, retry, operation, lifecycle);
            self.keep_live_lease(ctx, result)
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate piece of terminal-transition state the outbox phase \
                  machine records; bundling them would only rename the list"
    )]
    fn terminal_ctx_owned(
        &self,
        ctx: &mut TrialCtx<'_>,
        outcome: TerminalOutcome,
        retry: Option<(TrialId, u32)>,
        token: TrialOwnerToken,
        operation: OperationId,
        lifecycle: &dyn TrialLifecycleStorage,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        let meta = *ctx.meta();
        let key = OutboxKey::from_token(token);
        let terminal_state = terminal_state(&outcome);
        let committed_now = if Self::terminal_already_recorded(lifecycle, key, meta.id, &outcome)? {
            false
        } else {
            let intent = match self.prepare_finalization_intent(ctx, retry, admission) {
                Ok(intent) => intent,
                Err(error) => {
                    let fallback_retry = retry.or_else(|| self.retry_for_attempt(ctx));
                    let fallback = self.fallback_finalization_intent(ctx, fallback_retry);
                    ctx.stop_lease();
                    return self.terminalize_failed_after_error_owned(
                        lifecycle,
                        token,
                        meta.id,
                        meta.number,
                        error,
                        fallback,
                        "terminal preparation failed",
                        admission,
                    );
                }
            };
            // Join the renewer before the fenced commit: a heartbeat racing
            // it would only fail against the no-longer-`Running` trial.
            ctx.stop_lease();
            if let Err(error) = lifecycle.terminal_with_intent_owned(
                admission.token(),
                TerminalRequest::new(token, outcome).with_operation(operation),
                intent,
            ) {
                if matches!(error, Error::LeaseLost) {
                    return Err(error);
                }
                let fallback_retry = retry.or_else(|| self.retry_for_attempt(ctx));
                let fallback = self.fallback_finalization_intent(ctx, fallback_retry);
                ctx.stop_lease();
                return self.terminalize_failed_after_error_owned(
                    lifecycle,
                    token,
                    meta.id,
                    meta.number,
                    error,
                    fallback,
                    "terminalization failed",
                    admission,
                );
            }
            true
        };
        ctx.stop_lease();
        if committed_now {
            self.emit(StudyEvent::TrialStateChanged {
                study: self.id,
                trial: meta.id,
                number: meta.number,
                worker: self.worker,
                from: TrialState::Running,
                to: terminal_state,
                operation: self.end_trial_operation(meta.id)?,
            });
        }
        self.process_outbox_owned(key, operation, admission)
    }

    /// Commits a terminal outcome without invoking or replacing either shared
    /// sampler/scheduler seam while another finalizer owns the study.
    ///
    /// The active drainer is notified after the atomic terminal/outbox commit.
    /// If contention came from another handle or process, this method attempts
    /// a normal recovery so the caller gets a typed backpressure error instead
    /// of silently claiming that the outbox was drained.
    ///
    /// Like the owned path it is idempotent: a retry whose terminal record
    /// already exists (an earlier attempt committed, then its handoff failed)
    /// skips the commit and its event and only repeats the handoff; a record
    /// that disagrees with the retry is refused.
    fn terminal_ctx_state_free(
        &self,
        ctx: &mut TrialCtx<'_>,
        outcome: &TerminalOutcome,
        retry: Option<(TrialId, u32)>,
        operation: OperationId,
        lifecycle: &dyn TrialLifecycleStorage,
    ) -> Result<()> {
        let meta = *ctx.meta();
        let token = ctx.commit_owner_token()?;
        let key = OutboxKey::from_token(token);
        if Self::terminal_already_recorded(lifecycle, key, meta.id, outcome)? {
            ctx.stop_lease();
            return self.hand_off_state_free_outbox();
        }
        let intent = match self.prepare_state_free_intent(ctx, retry) {
            Ok(intent) => intent,
            Err(error) => {
                let fallback_retry = retry.or_else(|| self.retry_for_attempt(ctx));
                let fallback = self.fallback_finalization_intent(ctx, fallback_retry);
                ctx.stop_lease();
                return self.terminalize_failed_state_free_after_error(
                    token,
                    meta.id,
                    meta.number,
                    error,
                    fallback,
                    "terminal preparation failed",
                    operation,
                    lifecycle,
                );
            }
        };
        // Join the renewer before the fenced commit (see `terminal_ctx_owned`).
        ctx.stop_lease();
        if let Err(error) = lifecycle.terminal_with_intent(
            TerminalRequest::new(token, outcome.clone()).with_operation(operation),
            intent,
        ) {
            if matches!(error, Error::LeaseLost) {
                return Err(error);
            }
            let fallback_retry = retry.or_else(|| self.retry_for_attempt(ctx));
            let fallback = self.fallback_finalization_intent(ctx, fallback_retry);
            return self.terminalize_failed_state_free_after_error(
                token,
                meta.id,
                meta.number,
                error,
                fallback,
                "terminalization failed",
                operation,
                lifecycle,
            );
        }
        self.finish_state_free_terminal(token, meta.id, meta.number, terminal_state(outcome))
    }

    /// Commits a failed terminal outcome after state-free preparation or commit
    /// failed. The fallback intent contains only the already-decided retry;
    /// fork preparation is intentionally not attempted again.
    #[expect(
        clippy::too_many_arguments,
        reason = "the state-free recovery boundary records the exact lifecycle token, trial identity, cause, intent, and diagnostic context"
    )]
    fn terminalize_failed_state_free_after_error(
        &self,
        token: TrialOwnerToken,
        trial: TrialId,
        number: TrialNumber,
        primary: Error,
        intent: FinalizationIntent,
        context: &str,
        operation: OperationId,
        lifecycle: &dyn TrialLifecycleStorage,
    ) -> Result<()> {
        let failure = TerminalOutcome::Failed(format!("{context}: {primary}"));
        match lifecycle.terminal_with_intent(
            TerminalRequest::new(token, failure).with_operation(operation),
            intent,
        ) {
            Ok(_) => {
                match self.finish_state_free_terminal(token, trial, number, TrialState::Failed) {
                    Ok(()) => Err(primary),
                    Err(cleanup) => Err(super::coordination::combine_errors(
                        "failed lifecycle recovery cleanup",
                        &primary,
                        &cleanup,
                    )),
                }
            }
            Err(cleanup) => Err(super::coordination::combine_errors(
                "failed lifecycle recovery terminal fallback",
                &primary,
                &cleanup,
            )),
        }
    }

    /// Publishes a state-free terminal event and either hands its outbox to an
    /// active drainer or acquires admission for a local recovery pass.
    ///
    /// A live context's lease is stopped by the caller before its commit.
    fn finish_state_free_terminal(
        &self,
        token: TrialOwnerToken,
        trial: TrialId,
        number: TrialNumber,
        state: TrialState,
    ) -> Result<()> {
        self.emit(StudyEvent::TrialStateChanged {
            study: self.id,
            trial,
            number,
            worker: token.worker(),
            from: TrialState::Running,
            to: state,
            operation: self.end_trial_operation(trial)?,
        });
        self.hand_off_state_free_outbox()
    }

    /// Commits `Failed` for a trial whose startup failed after its durable
    /// claim, from inside the claiming `ask`.
    ///
    /// That `ask` still holds its own seam scope, so finalization admission
    /// can never succeed here: the failure commits state-free, fenced by the
    /// owner token, and its callbacks wait for the active drainer or a later
    /// recovery. No `Waiting -> Running` event was published for the trial,
    /// so the event carries the ask's operation directly.
    pub(super) fn fail_unstarted_state_free(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        token: TrialOwnerToken,
        number: TrialNumber,
        cause: &Error,
        operation: OperationId,
    ) -> Result<()> {
        let trial = token.trial_id();
        lifecycle.terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed(cause.to_string()))
                .with_operation(operation),
            FinalizationIntent::new(),
        )?;
        self.emit(StudyEvent::TrialStateChanged {
            study: self.id,
            trial,
            number,
            worker: token.worker(),
            from: TrialState::Running,
            to: TrialState::Failed,
            operation,
        });
        self.hand_off_state_free_outbox()
    }

    /// Hands a state-free commit's outbox to the active drainer, or drains it
    /// here when local and durable admission are free.
    fn hand_off_state_free_outbox(&self) -> Result<()> {
        if self.request_finalization_rescan()? {
            return Ok(());
        }
        // Another worker may still be inside an ordinary sampler/scheduler
        // callback. The state-free terminal commit is safe, but finalization
        // admission must wait for that callback to leave. This handle's next
        // finalization rescans for the outbox before it releases; the
        // enclosing optimization loop still recovers after all workers join
        // and runs them again for any child that recovery creates, and a
        // manual caller can invoke `recover_finalizations` explicitly.
        if self.defer_while_seam_calls()? {
            return Ok(());
        }
        let Some(admission) = self.try_enter_finalization_for_recovery()? else {
            // A same-handle drainer or an ordinary seam call won the race
            // after the state-free commit. Its eventual optimization recovery
            // owns the durable outbox; this caller must not report a transient
            // local admission collision as an objective failure.
            return Ok(());
        };
        self.recover_finalizations_owned(admission)
    }

    /// Builds fork/retry effects without touching stateful seams.
    fn prepare_state_free_intent(
        &self,
        ctx: &TrialCtx<'_>,
        retry: Option<(TrialId, u32)>,
    ) -> Result<FinalizationIntent> {
        self.append_fork_retry_effects(FinalizationIntent::new(), ctx, retry)
    }

    /// Builds state and effects that must commit with the terminal outcome.
    fn prepare_finalization_intent(
        &self,
        ctx: &TrialCtx<'_>,
        retry: Option<(TrialId, u32)>,
        admission: &FinalizationLease<'_>,
    ) -> Result<FinalizationIntent> {
        let mut intent = FinalizationIntent::new();
        if let Some(state) = self.capture_sampler_state(admission)? {
            intent = intent.with_sampler_state(state);
        }
        if let Some(state) = self.capture_scheduler_state(admission)? {
            intent = intent.with_scheduler_state(state);
        }
        self.append_fork_retry_effects(intent, ctx, retry)
    }

    /// Appends fork and retry replacement effects to `intent`.
    fn append_fork_retry_effects(
        &self,
        mut intent: FinalizationIntent,
        ctx: &TrialCtx<'_>,
        retry: Option<(TrialId, u32)>,
    ) -> Result<FinalizationIntent> {
        let mut next_id = 0_u32;
        for fork in ctx.forks() {
            let replacement = self.build_fork_replacement(fork)?;
            intent = intent.with_effect(OutboxEffectIntent::new_with_replacement(
                next_id,
                replacement,
            ));
            next_id = next_id.checked_add(1).ok_or_else(|| Error::OutOfRange {
                param: "forks".into(),
                detail: "more than u32::MAX finalization effects".into(),
            })?;
        }
        if let Some((source, attempt)) = retry {
            let replacement = ReplacementSpec::new(
                TrialTemplate::new_with_fixed_params(ctx.configuration_snapshot()),
                attempt,
                Some(source),
            )
            .with_max_trials(self.budget.max_trials);
            intent = intent.with_effect(OutboxEffectIntent::new_with_replacement(
                next_id,
                replacement,
            ));
        }
        Ok(intent)
    }

    /// Captures the sampler state while the finalization coordinator owns the
    /// local seam runtime.
    fn capture_sampler_state(
        &self,
        admission: &FinalizationLease<'_>,
    ) -> Result<Option<StateBlob>> {
        self.restore_unrestored_seams_owned(admission)?;
        let baseline_present = self.storage.get_state(&Scope::Sampler(self.id))?.is_some();
        admission.call_with_baseline(baseline_present, || self.sampler.state())
    }

    /// Captures the scheduler state while the finalization coordinator owns the
    /// local seam runtime.
    fn capture_scheduler_state(
        &self,
        admission: &FinalizationLease<'_>,
    ) -> Result<Option<StateBlob>> {
        self.restore_unrestored_seams_owned(admission)?;
        let baseline_present = self
            .storage
            .get_state(&Scope::Scheduler(self.id))?
            .is_some();
        admission.call_with_baseline(baseline_present, || self.scheduler.state())
    }

    /// Completes every exit from a locally admitted finalization.
    ///
    /// A concurrent state-free terminal may have committed an outbox while
    /// this admission was active. The lease must observe that handoff before
    /// it releases local and durable ownership. On an error, retain the
    /// original failure and append only cleanup or rescan failures.
    fn complete_finalization_owned(
        &self,
        mut admission: FinalizationLease<'_>,
        mut result: Result<()>,
    ) -> Result<()> {
        loop {
            match result {
                Ok(()) => {
                    if admission.finish_or_rescan()? {
                        result = self.recover_finalizations_inner(&admission);
                    } else {
                        return Ok(());
                    }
                }
                Err(primary) => {
                    let (rescan, error) =
                        self.finish_failed_finalization_owned(&mut admission, primary);
                    if rescan {
                        result = Err(error);
                    } else {
                        return Err(error);
                    }
                }
            }
        }
    }

    fn finish_failed_finalization_owned(
        &self,
        admission: &mut FinalizationLease<'_>,
        primary: Error,
    ) -> (bool, Error) {
        match admission.finish_or_rescan() {
            Ok(true) => {
                // The caller loops once more so the lease observes any work
                // the recovery itself handed off before it releases ownership.
                let error = match self.recover_finalizations_inner(admission) {
                    Ok(()) => primary,
                    Err(cleanup) => super::coordination::combine_errors(
                        "finalization rescan cleanup",
                        &primary,
                        &cleanup,
                    ),
                };
                (true, error)
            }
            Ok(false) => (false, primary),
            Err(cleanup) => (
                false,
                super::coordination::combine_errors(
                    "finalization completion cleanup",
                    &primary,
                    &cleanup,
                ),
            ),
        }
    }

    /// Replays incomplete finalizations and reconstructs actionable effects
    /// from completed records. This is safe to call repeatedly.
    ///
    /// With `system`, an unchanged held claim can be reclaimed after three
    /// seconds of local monotonic observation. An observed renewal or local
    /// callback reentry returns [`Error::Backpressure`]. Without `system`,
    /// held claims are never automatically reclaimed. Acquisition errors are
    /// not retried; callback effects remain at-least-once across crashes.
    /// Bounded paging errors propagate without an unbounded listing fallback.
    #[doc(hidden)]
    pub fn recover_finalizations(&self) -> Result<()> {
        let admission = self.enter_finalization_for_recovery()?;
        self.recover_finalizations_owned(admission)
    }

    /// A writable load's recovery: as [`recover_finalizations`], except that
    /// a live owner of the durable claim is left to drain instead of failing
    /// the load. The seams then keep their constructed state until
    /// [`restore_seams_after_hand_off`](Self::restore_seams_after_hand_off).
    ///
    /// [`recover_finalizations`]: Self::recover_finalizations
    pub(super) fn recover_finalizations_for_load(&self) -> Result<()> {
        if let Some(admission) = self.enter_finalization_for_load()? {
            return self.recover_finalizations_owned(admission);
        }
        self.seams_unrestored.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Restores the stored seam state a hand-off load skipped, under the
    /// durable claim taken through recovery's acquisition. A live owner that
    /// still holds the claim is [`Error::Backpressure`]; the seams stay
    /// unrestored for the next call.
    pub(super) fn restore_seams_after_hand_off(&self) -> Result<()> {
        if !self.seams_unrestored.load(Ordering::SeqCst) {
            return Ok(());
        }
        let admission = self.enter_finalization_for_recovery()?;
        let result = self.restore_seam_state_owned(&admission);
        self.complete_finalization_owned(admission, result)
    }

    /// Restores seams a hand-off load skipped before a finalization reads
    /// their state.
    fn restore_unrestored_seams_owned(&self, admission: &FinalizationLease<'_>) -> Result<()> {
        if self.seams_unrestored.load(Ordering::SeqCst) {
            self.restore_seam_state_owned(admission)?;
        }
        Ok(())
    }

    /// Replays outboxes while the caller owns both local and durable
    /// finalization admission.
    fn recover_finalizations_owned(&self, admission: FinalizationLease<'_>) -> Result<()> {
        let result = self.recover_finalizations_inner(&admission);
        self.complete_finalization_owned(admission, result)
    }

    fn recover_finalizations_inner(&self, admission: &FinalizationLease<'_>) -> Result<()> {
        // Writable recovery owns the same claim before restoring canonical
        // sampler/scheduler state. This closes the restart window in which an
        // older handle could restore a stale seam while another drainer runs.
        self.restore_seam_state_owned(admission)?;
        // Callbacks a traversal error interrupts still commit.
        let mut group = DrainGroup::default();
        let walked = self.walk_outbox_pages(&mut group, admission);
        let finished = self.finish_group(&mut group, admission);
        outbox_group::keep_first_error(walked, finished, "finalization group commit")
    }

    /// Drives one outbox while the caller owns local finalization admission.
    pub(super) fn process_outbox_owned(
        &self,
        key: OutboxKey,
        operation: OperationId,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        self.drive_outbox(key, operation, admission, 0)
    }

    /// Drives one outbox from its durable phase to `Done`.
    ///
    /// `advanced` counts the phases this drain already advanced for the
    /// record before the call. Zero phases advanced is the healthy steady
    /// state — the record was already `Done` — and anything above it is work
    /// a previous process left behind, which is what "outbox lag" names.
    pub(super) fn drive_outbox(
        &self,
        key: OutboxKey,
        operation: OperationId,
        admission: &FinalizationLease<'_>,
        mut advanced: u64,
    ) -> Result<()> {
        loop {
            let record = self
                .lifecycle()?
                .get_outbox(key)?
                .ok_or_else(|| Error::NotFound(format!("finalization outbox {key:?}")))?;
            let Some(phases) = self.drive_phase(&record, operation, admission, advanced)? else {
                return Ok(());
            };
            advanced = advanced.saturating_add(phases);
        }
    }

    /// Advances `record` past its durable phase, `advanced` phases into this
    /// drain. Returns how many phases that advanced, or `None` when this
    /// drain is done with the record: it is `Done`, or another drainer still
    /// owes an effect acknowledgement.
    fn drive_phase(
        &self,
        record: &OutboxRecord,
        operation: OperationId,
        admission: &FinalizationLease<'_>,
        advanced: u64,
    ) -> Result<Option<u64>> {
        match record.phase {
            OutboxPhase::Initial | OutboxPhase::Sampler => self
                .drive_callback_phases(record, operation, admission)
                .map(Some),
            OutboxPhase::Scheduler | OutboxPhase::Resume => {
                self.lifecycle()?.advance_outbox_owned(
                    admission.token(),
                    OutboxAdvanceRequest::new(record.key, record.phase),
                    operation,
                )?;
                Ok(Some(1))
            }
            OutboxPhase::Effects => {
                self.drive_effects_phase(record, operation, admission, advanced)
            }
            OutboxPhase::Done => {
                self.rehydrate_outbox_effects(record, operation)?;
                record_outbox_lag(advanced, operation);
                Ok(None)
            }
        }
    }

    /// Runs the callbacks of an outbox at `Initial` or `Sampler` and commits
    /// them with the bookkeeping phases after them in one call.
    /// Returns how many phases the call advanced.
    fn drive_callback_phases(
        &self,
        record: &OutboxRecord,
        operation: OperationId,
        admission: &FinalizationLease<'_>,
    ) -> Result<u64> {
        let view = self.view()?;
        let frozen = self.finalization_trial(record.key.trial_id())?;
        let mut baseline = self.read_seam_baseline()?;
        let mut requests = Vec::new();
        let queued = self.queue_callback_phases(
            record,
            (&view, &frozen),
            &mut baseline,
            admission,
            &mut requests,
        );
        let advanced = u64::try_from(requests.len()).unwrap_or(u64::MAX);
        self.commit_queued(requests, queued, operation, admission)?;
        Ok(advanced)
    }

    /// Replays an outbox's effects and advances it past `Effects`, `advanced`
    /// phases into this drain. Returns the one phase that advanced; when
    /// another drainer's acknowledgement is still pending, records the
    /// contended lag and returns `None`.
    fn drive_effects_phase(
        &self,
        record: &OutboxRecord,
        operation: OperationId,
        admission: &FinalizationLease<'_>,
        advanced: u64,
    ) -> Result<Option<u64>> {
        self.replay_outbox_effects(record, operation)?;
        let phase = self.lifecycle()?.advance_outbox_owned(
            admission.token(),
            OutboxAdvanceRequest::new(record.key, OutboxPhase::Effects),
            operation,
        )?;
        if phase == OutboxPhase::Effects {
            // The contended lag counts this visit too, as it always has.
            telemetry::record(
                Metric::OutboxLag,
                telemetry::Outcome::Contended,
                advanced.saturating_add(1),
                operation,
            );
            return Ok(None);
        }
        Ok(Some(1))
    }

    /// Executes pending durable effects and acknowledges only completed work.
    fn replay_outbox_effects(&self, record: &OutboxRecord, operation: OperationId) -> Result<()> {
        for intent in &record.intent.effects {
            let effect_key = intent.key(record.key);
            if record.completed_effects.contains(&effect_key) {
                continue;
            }
            self.replay_outbox_effect(&intent.effect, effect_key, operation)?;
        }
        Ok(())
    }

    fn replay_outbox_effect(
        &self,
        effect: &OutboxEffect,
        effect_key: OutboxEffectKey,
        operation: OperationId,
    ) -> Result<()> {
        match effect {
            OutboxEffect::Resume { trial } => {
                self.replay_resume_effect(*trial)?;
                self.lifecycle()?.complete_outbox_effect_with_operation(
                    OutboxEffectCompletion::new(effect_key),
                    operation,
                )?;
            }
            OutboxEffect::CreateReplacement(spec) => {
                self.replay_replacement_effect(effect_key, operation, spec)?;
            }
        }
        Ok(())
    }

    fn replay_resume_effect(&self, trial: TrialId) -> Result<()> {
        if let Err(primary) = self.resume_command(trial) {
            // The effect was validated while the target was
            // Paused. A concurrent worker may have completed it
            // (or otherwise terminalized it) before this replay
            // reached the application boundary. That is an
            // idempotent success for durable replay; a direct
            // scheduler command still goes through
            // `resume_command` and remains invalid for terminals.
            match self.storage.get_trial(trial) {
                Ok(target) if target.state.is_finished() => {}
                Ok(_) => return Err(primary),
                Err(check) => {
                    return Err(super::coordination::combine_errors(
                        "resume replay race check failed",
                        &primary,
                        &check,
                    ));
                }
            }
        }
        Ok(())
    }

    fn replay_replacement_effect(
        &self,
        effect_key: OutboxEffectKey,
        operation: OperationId,
        spec: &ReplacementSpec,
    ) -> Result<()> {
        match self
            .lifecycle()?
            .create_replacement_with_operation(effect_key, operation)?
        {
            ReplacementOutcome::Created(reservation) => {
                self.reserved.fetch_add(1, Ordering::SeqCst);
                self.queue_replacement(reservation, spec)?;
            }
            ReplacementOutcome::AlreadyCreated(reservation) => {
                self.queue_replacement(reservation, spec)?;
            }
            ReplacementOutcome::Exhausted => {}
        }
        Ok(())
    }

    /// Reconstructs volatile dispatch queues from durable completed effects.
    /// This closes the crash window between effect acknowledgement and queueing.
    fn rehydrate_outbox_effects(
        &self,
        record: &OutboxRecord,
        operation: OperationId,
    ) -> Result<()> {
        for intent in &record.intent.effects {
            self.rehydrate_outbox_effect(record.key, intent, operation)?;
        }
        Ok(())
    }

    fn rehydrate_outbox_effect(
        &self,
        outbox: OutboxKey,
        intent: &OutboxEffectIntent,
        operation: OperationId,
    ) -> Result<()> {
        match &intent.effect {
            OutboxEffect::Resume { trial } => self.enqueue_resume_if_paused(*trial),
            OutboxEffect::CreateReplacement(spec) => {
                self.rehydrate_replacement_effect(outbox, intent, operation, spec)
            }
        }
    }

    fn rehydrate_replacement_effect(
        &self,
        outbox: OutboxKey,
        intent: &OutboxEffectIntent,
        operation: OperationId,
        spec: &ReplacementSpec,
    ) -> Result<()> {
        let outcome = self
            .lifecycle()?
            .create_replacement_with_operation(intent.key(outbox), operation)?;
        match outcome {
            ReplacementOutcome::Created(reservation) => {
                self.reserved.fetch_add(1, Ordering::SeqCst);
                self.queue_replacement(reservation, spec)?;
            }
            ReplacementOutcome::AlreadyCreated(reservation) => {
                self.queue_replacement(reservation, spec)?;
            }
            ReplacementOutcome::Exhausted => {}
        }
        Ok(())
    }

    /// Validates a scheduler resume effect before making it durable.
    pub(super) fn validate_resume_command(&self, target: TrialId) -> Result<()> {
        match self.storage.get_trial(target)?.state {
            TrialState::Paused | TrialState::Running => Ok(()),
            other => Err(Error::Scheduler(format!(
                "Command::ResumeTrial({target}) names a trial in {other:?}, not Paused"
            ))),
        }
    }

    /// Builds the exact sampler/scheduler callback snapshot of a terminal
    /// trial. A trial ending is a decision point, so its callbacks see a view
    /// synced after the transition, which already contains the finished
    /// trial; a recovery group shares one such view.
    pub(super) fn finalization_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        let mut frozen = self.storage.get_trial(trial)?;
        // Fan visibility: for a fanned study, hand the scheduler (and the
        // sampler) the finishing trial's per-seed replicates through the
        // otherwise-empty `FrozenTrial::replicates`, so a fan-aware decision can
        // read the per-seed samples at trial end. Gated on `fans()`, so a
        // single-seed study pays nothing and sees the identical empty-replicates
        // snapshot it always did.
        if self.protocol.fans()
            && let Some(fan) = self.trial_fan(trial)?
        {
            frozen.replicates = fan.tune;
        }
        // Constraint visibility, the same channel and the same shape: a
        // trial's constraint values live in a typed blob because the frozen
        // `Storage` seam cannot write them onto the record, so the loop copies
        // them onto the finishing trial for `after_trial` — which is how
        // `Nsga2` ranks feasibility-first. Gated on the flag, so a study that
        // never records a constraint pays nothing and sees the identical
        // empty-constraints snapshot it always did.
        if let Some(values) = self.trial_constraints(trial)? {
            frozen.constraints = values;
        }
        Ok(frozen)
    }

    /// Restores canonical seam state while finalization admission is held.
    fn restore_seam_state_owned(&self, admission: &FinalizationLease<'_>) -> Result<()> {
        self.restore_seam_baseline(&self.read_seam_baseline()?, admission)
    }
}

type PauseSeamCaptureResult =
    StdResult<(Option<StateBlob>, Option<StateBlob>), (Error, Option<StateBlob>)>;

/// Records the outbox lag of a record a drain found `Done` after advancing
/// `lag` of its phases: zero, the healthy steady state, is not recorded.
fn record_outbox_lag(lag: u64, operation: OperationId) {
    if lag != 0 {
        telemetry::record(Metric::OutboxLag, telemetry::Outcome::Ok, lag, operation);
    }
}

impl Study {
    /// Encodes `value` under `spec` and persists it on a terminal trial via
    /// [`TrialLifecycleStorage::put_finalized_state_with_operation`].
    pub(super) fn store_finalized_state<T>(
        &self,
        trial: TrialId,
        spec: TrialStateSpec,
        value: &T,
        operation: OperationId,
    ) -> Result<()>
    where
        T: Serialize + DeserializeOwned,
    {
        let (scope, blob) = spec.prepare_write(self.storage.as_ref(), self.id, trial, value)?;
        self.lifecycle()?.put_finalized_state_with_operation(
            FinalizedStateRequest::new(trial, scope, blob),
            operation,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::id::StudyId;
    use crate::sampler::{Random, Sampler, SamplerState};
    use crate::scheduler::{Command, Decision, RestartMode, Scheduler};
    use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
    use crate::storage::{
        AbandonRequest, ClaimRequest, Cursor, FailStaleRequest, FencedMutationRequest,
        FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, LeaseObservation,
        MemStorage, ParamWrite, RenewRequest, ReservationOutcome, ReserveAndCreateRequest, Storage,
        SyncPage,
    };
    use crate::study::{Budget, StudyConfig, StudyEvent, StudyView};
    use crate::trial::{FrozenTrial, TrialMeta, TrialRecord};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::{Arc, Mutex};

    #[derive(Debug, Default)]
    struct RestartingScheduler {
        restarted: AtomicBool,
        fail_resume_candidates: AtomicBool,
    }

    impl Scheduler for RestartingScheduler {
        fn on_report(
            &self,
            _study: &StudyView,
            trial: &TrialMeta,
            _step: u64,
            _values: &[f64],
        ) -> Result<Decision> {
            if self.restarted.swap(true, AtomicOrdering::SeqCst) {
                return Ok(Decision::Continue);
            }
            Ok(Decision::Restart {
                parent: trial.id,
                mutation: Assignment::new(),
                mode: RestartMode::Fresh,
            })
        }

        fn resume_candidates(&self, _study: &StudyView) -> Result<Vec<Command>> {
            if self.fail_resume_candidates.load(AtomicOrdering::SeqCst) {
                return Err(Error::Scheduler("injected resume candidate failure".into()));
            }
            Ok(Vec::new())
        }
    }

    /// [`MemStorage`] that rejects the first owned terminal commit, then
    /// delegates so the caller's failed-trial fallback can complete.
    #[derive(Debug)]
    struct FailFirstOwnedTerminal {
        inner: MemStorage,
        terminal_calls: AtomicUsize,
    }

    impl FailFirstOwnedTerminal {
        fn new() -> Self {
            Self {
                inner: MemStorage::new(),
                terminal_calls: AtomicUsize::new(0),
            }
        }
    }

    impl Storage for FailFirstOwnedTerminal {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }

        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }

        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            self.inner.create_trial(study, template)
        }

        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }

        fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
            self.inner.write_params(trial, batch)
        }

        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.inner.report(trial, step, values)
        }

        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.inner.set_values(trial, values)
        }

        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.inner.set_error(trial, message)
        }

        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }

        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }

        fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            Some(self)
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    impl TrialLifecycleStorage for FailFirstOwnedTerminal {
        fn reserve_and_create_if_budget(
            &self,
            request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            TrialLifecycleStorage::reserve_and_create_if_budget(&self.inner, request)
        }

        fn abandon(&self, request: AbandonRequest) -> Result<bool> {
            TrialLifecycleStorage::abandon(&self.inner, request)
        }

        fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
            TrialLifecycleStorage::observe(&self.inner, trial)
        }

        fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
            TrialLifecycleStorage::observe_finalization(&self.inner, study)
        }

        fn acquire_finalization(
            &self,
            request: FinalizationAcquireRequest,
        ) -> Result<FinalizationToken> {
            TrialLifecycleStorage::acquire_finalization(&self.inner, request)
        }

        fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
            TrialLifecycleStorage::renew_finalization(&self.inner, token)
        }

        fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
            TrialLifecycleStorage::release_finalization(&self.inner, token)
        }

        fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
            TrialLifecycleStorage::claim(&self.inner, request)
        }

        fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
            TrialLifecycleStorage::renew(&self.inner, request)
        }

        fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
            TrialLifecycleStorage::fail_stale(&self.inner, request)
        }

        fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
            TrialLifecycleStorage::fenced_mutate(&self.inner, request)
        }

        fn terminal(&self, request: TerminalRequest) -> Result<()> {
            TrialLifecycleStorage::terminal(&self.inner, request)
        }

        fn terminal_with_intent_owned(
            &self,
            owner: FinalizationToken,
            request: TerminalRequest,
            intent: FinalizationIntent,
        ) -> Result<OutboxKey> {
            if self.terminal_calls.fetch_add(1, AtomicOrdering::SeqCst) == 0 {
                return Err(Error::Storage(
                    "injected owned terminal commit failure".into(),
                ));
            }
            TrialLifecycleStorage::terminal_with_intent_owned(&self.inner, owner, request, intent)
        }

        fn get_outbox(&self, key: OutboxKey) -> Result<Option<OutboxRecord>> {
            TrialLifecycleStorage::get_outbox(&self.inner, key)
        }

        fn advance_outbox_owned(
            &self,
            owner: FinalizationToken,
            request: OutboxAdvanceRequest,
            operation: OperationId,
        ) -> Result<OutboxPhase> {
            TrialLifecycleStorage::advance_outbox_owned(&self.inner, owner, request, operation)
        }
    }

    #[derive(Debug)]
    struct StateFailingSampler;

    impl Sampler for StateFailingSampler {
        fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
            Random.infer_relative_space(study)
        }

        fn sample_relative(
            &self,
            study: &StudyView,
            trial: &TrialMeta,
            space: &SpaceSchema,
        ) -> Result<Assignment> {
            Random.sample_relative(study, trial, space)
        }

        fn sample_independent(
            &self,
            study: &StudyView,
            trial: &TrialMeta,
            name: &str,
            dist: &Distribution,
        ) -> Result<ParamValue> {
            Random.sample_independent(study, trial, name, dist)
        }

        fn state(&self) -> Result<Option<SamplerState>> {
            Err(Error::Sampler("injected state capture failure".into()))
        }

        fn reseed(&self, seed: u64) {
            Random.reseed(seed);
        }

        fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn owned_terminal_preparation_failure_records_failed_trial() {
        let storage = Arc::new(MemStorage::new());
        let study = Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .sampler(Arc::new(StateFailingSampler))
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("owned-terminal-preparation-failure"))
            .expect("study creation succeeds");
        let context = study.ask().expect("ask succeeds").expect("trial exists");
        let token = context.handoff_token().expect("handoff token exists");
        drop(context);

        let result = study.finalize_owned(token, TerminalOutcome::Complete(vec![0.25]));
        assert!(matches!(result, Err(Error::Storage(ref message))
            if message.contains("injected state capture failure")));

        let view = study.view().expect("view loads");
        let failed_trials = view.failed().collect::<Vec<_>>();
        let [failed] = failed_trials.as_slice() else {
            panic!("owned trial is durably failed after terminal preparation fails");
        };
        assert_eq!(failed.state, TrialState::Failed);
        assert_eq!(
            failed.error.as_deref(),
            Some("external terminal preparation failed: sampler: injected state capture failure")
        );
        assert_eq!(failed.values, None);
        assert_eq!(
            storage
                .get_trial(failed.id)
                .expect("trial is readable")
                .state,
            TrialState::Failed
        );
    }

    #[test]
    fn owned_terminal_commit_failure_records_failed_trial_and_returns_error() {
        let storage = Arc::new(FailFirstOwnedTerminal::new());
        let study = Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("owned-terminal-commit-failure"))
            .expect("study creation succeeds");
        let context = study.ask().expect("ask succeeds").expect("trial exists");
        let trial_id = context.meta().id;
        let token = context.handoff_token().expect("handoff token exists");
        drop(context);

        let result = study.finalize_owned(token, TerminalOutcome::Complete(vec![0.25]));
        assert!(
            matches!(result, Err(Error::Storage(ref message))
            if message == "injected owned terminal commit failure"),
            "{result:?}"
        );

        let trial = storage.get_trial(trial_id).expect("trial is readable");
        assert_eq!(trial.state, TrialState::Failed);
        assert_eq!(
            trial.error.as_deref(),
            Some(
                "external terminalization failed: storage: injected owned terminal commit failure"
            )
        );
        assert_eq!(trial.values, None);
        assert_eq!(storage.terminal_calls.load(AtomicOrdering::SeqCst), 2);
    }

    #[test]
    fn an_owned_terminal_retry_emits_only_its_committed_transition() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let observed_events = Arc::clone(&events);
        let storage = Arc::new(MemStorage::new());
        let study = Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .observer(Arc::new(move |event: &StudyEvent| {
                observed_events
                    .lock()
                    .expect("observer event lock is healthy")
                    .push(*event);
            }))
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("owned-terminal-idempotent-retry"))
            .expect("study creation succeeds");
        let context = study.ask().expect("ask succeeds").expect("trial exists");
        let trial = context.meta().id;
        let token = context.handoff_token().expect("handoff token exists");
        drop(context);

        study
            .finalize_owned(token, TerminalOutcome::Complete(vec![0.25]))
            .expect("first finalization succeeds");
        study
            .finalize_owned(token, TerminalOutcome::Complete(vec![0.25]))
            .expect("same-outcome retry succeeds");

        let transitions = events
            .lock()
            .expect("observer event lock is healthy")
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    StudyEvent::TrialStateChanged {
                        trial: changed,
                        from: TrialState::Running,
                        to: TrialState::Complete,
                        ..
                    } if *changed == trial
                )
            })
            .count();
        assert_eq!(
            transitions, 1,
            "one durable completion emits one running-to-complete transition"
        );
        assert_eq!(
            storage.get_trial(trial).expect("trial is readable").state,
            TrialState::Complete
        );
    }

    #[test]
    fn a_failed_finalization_hands_an_accepted_rescan_back_to_its_caller() {
        let study = Study::builder()
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("failed-finalization-with-rescan"))
            .expect("study creation succeeds");
        let mut admission = study
            .enter_finalization_for_recovery()
            .expect("recovery admission succeeds");
        assert!(
            study
                .request_finalization_rescan()
                .expect("rescan request succeeds"),
            "the active drainer accepts a rescan"
        );

        let (rescan, error) = study.finish_failed_finalization_owned(
            &mut admission,
            Error::Storage("primary finalization failure".into()),
        );

        assert!(rescan, "the caller must run the requested recovery rescan");
        assert!(
            matches!(error, Error::Storage(message) if message == "primary finalization failure")
        );
    }

    #[test]
    fn a_failed_finalization_does_not_request_an_unneeded_rescan() {
        let study = Study::builder()
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("failed-finalization-without-rescan"))
            .expect("study creation succeeds");
        let mut admission = study
            .enter_finalization_for_recovery()
            .expect("recovery admission succeeds");

        let (rescan, error) = study.finish_failed_finalization_owned(
            &mut admission,
            Error::Storage("primary finalization failure".into()),
        );

        assert!(
            !rescan,
            "the caller returns without a spurious recovery pass"
        );
        assert!(
            matches!(error, Error::Storage(message) if message == "primary finalization failure")
        );
    }

    #[test]
    fn a_failed_finalization_reports_release_errors_without_rescanning() {
        let study = Study::builder()
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("failed-finalization-release-error"))
            .expect("study creation succeeds");
        let mut admission = study
            .enter_finalization_for_recovery()
            .expect("recovery admission succeeds");
        study
            .lifecycle()
            .expect("lifecycle storage exists")
            .release_finalization(admission.token())
            .expect("the test releases the claim before cleanup");

        let (rescan, error) = study.finish_failed_finalization_owned(
            &mut admission,
            Error::Storage("primary finalization failure".into()),
        );

        assert!(!rescan, "failed release cleanup cannot request a rescan");
        assert!(matches!(error, Error::Storage(message)
            if message.contains("primary finalization failure")
                && message.contains("cleanup error")));
    }

    #[test]
    fn a_live_fresh_restart_reservation_keeps_the_next_ask_inside_its_budget() {
        let scheduler = Arc::new(RestartingScheduler::default());
        let study = Study::builder()
            .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
            .budget(Budget::new_with_trials(2))
            .create(StudyConfig::new("live-fresh-restart-budget"))
            .expect("study creation succeeds");

        let mut donor = study
            .ask()
            .expect("donor ask succeeds")
            .expect("donor exists");
        donor
            .report(1, &[0.25])
            .expect("the scheduler requests a fresh restart");
        study
            .tell(donor, 0.25.into())
            .expect("the donor finalizes and creates its replacement");

        let replacement = study
            .ask()
            .expect("replacement ask succeeds")
            .expect("the durable restart replacement is dispatched");
        study
            .tell(replacement, 0.5.into())
            .expect("the replacement finalizes");
        scheduler
            .fail_resume_candidates
            .store(true, AtomicOrdering::SeqCst);

        assert!(
            study
                .ask()
                .expect("a spent budget returns before consulting the scheduler")
                .is_none(),
            "both the donor and its replacement consume the two durable slots"
        );
    }

    #[test]
    fn a_rehydrated_done_restart_reservation_keeps_the_next_ask_inside_its_budget() {
        let storage = Arc::new(MemStorage::new());
        let scheduler = Arc::new(RestartingScheduler::default());
        let study = Study::builder()
            .storage(Arc::clone(&storage) as Arc<dyn Storage>)
            .scheduler(Arc::clone(&scheduler) as Arc<dyn Scheduler>)
            .budget(Budget::new_with_trials(2))
            .create(StudyConfig::new("rehydrated-done-restart-budget"))
            .expect("study creation succeeds");

        let donor = study
            .ask()
            .expect("donor ask succeeds")
            .expect("donor exists");
        let donor_id = donor.meta().id;
        let owner = donor.handoff_token().expect("donor owner token exists");
        drop(donor);

        let spec = ReplacementSpec::new(TrialTemplate::default(), 1, Some(donor_id))
            .with_max_trials(Some(2));
        let effect = OutboxEffectIntent::new_with_replacement(0, spec);
        let lifecycle = storage
            .trial_lifecycle()
            .expect("memory storage supports trial lifecycle");
        let outbox = lifecycle
            .terminal_with_intent(
                TerminalRequest::new(owner, TerminalOutcome::Complete(vec![0.25])),
                FinalizationIntent::new().with_effect(effect),
            )
            .expect("the persisted fixture has a pending replacement effect");
        for phase in [
            OutboxPhase::Initial,
            OutboxPhase::Sampler,
            OutboxPhase::Scheduler,
            OutboxPhase::Resume,
        ] {
            lifecycle
                .advance_outbox(OutboxAdvanceRequest::new(outbox, phase))
                .expect("the fixture advances through callback phases");
        }
        let persisted = lifecycle
            .get_outbox(outbox)
            .expect("the outbox is readable")
            .expect("the outbox exists");
        let done = OutboxRecord {
            phase: OutboxPhase::Done,
            ..persisted
        };
        study
            .rehydrate_outbox_effects(&done, OperationId::NONE)
            .expect("a done outbox reconstructs its volatile replacement queue");

        let replacement = study
            .ask()
            .expect("replacement ask succeeds")
            .expect("the rehydrated replacement is dispatched");
        study
            .tell(replacement, 0.5.into())
            .expect("the replacement finalizes");
        scheduler
            .fail_resume_candidates
            .store(true, AtomicOrdering::SeqCst);

        assert!(
            study
                .ask()
                .expect("a spent budget returns before consulting the scheduler")
                .is_none(),
            "the donor and rehydrated replacement consume the two durable slots"
        );
    }
}
