use super::{
    Command, Error, FencedMutation, FinalizationIntent, FrozenTrial, Ordering,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent, OutboxKey,
    OutboxPhase, Outcome, ReplacementOutcome, ReplacementSpec, Result, Scope, Study, StudyEvent,
    StudyView, TerminalOutcome, TerminalRequest, TrialCtx, TrialId, TrialLifecycleStorage,
    TrialNumber, TrialOwnerToken, TrialState, TrialTemplate,
};
use crate::storage::OutboxPageRequest;
use crate::study::finalization::FinalizationLease;
use crate::telemetry::OperationId;

/// The trial state committed by a terminal lifecycle outcome.
const fn terminal_state(outcome: &TerminalOutcome) -> TrialState {
    match outcome {
        TerminalOutcome::Complete(_) => TrialState::Complete,
        TerminalOutcome::Pruned => TrialState::Pruned,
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
        self.terminal_ctx(ctx, TerminalOutcome::Pruned, None)
    }

    /// Records a trial as failed, keeping `message`.
    ///
    /// The error text and terminal state are committed atomically under the
    /// context's owner/epoch fence. The record, its parameters and the message
    /// all survive; only the sampler's view of the trial does not
    /// ([`StudyView::visible`] filters failures out).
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
        let committed_now = if Self::terminal_already_recorded(lifecycle, key, trial.id, &outcome)?
        {
            false
        } else {
            let mut intent = FinalizationIntent::new();
            let intent = match (|| -> Result<FinalizationIntent> {
                if let Some(state) = self.capture_sampler_state(admission)? {
                    intent = intent.with_sampler_state(state);
                }
                if let Some(state) = self.capture_scheduler_state(admission)? {
                    intent = intent.with_scheduler_state(state);
                }
                Ok(intent)
            })() {
                Ok(intent) => intent,
                Err(error) => {
                    return self.terminalize_failed_after_error_owned(
                        lifecycle,
                        token,
                        trial.id,
                        trial.number,
                        error,
                        FinalizationIntent::new(),
                        "external terminal preparation failed",
                        admission,
                    );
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
                return self.terminalize_failed_after_error_owned(
                    lifecycle,
                    token,
                    trial.id,
                    trial.number,
                    error,
                    FinalizationIntent::new(),
                    "external terminalization failed",
                    admission,
                );
            }
            true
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
        let sampler_state = match self.capture_sampler_state(admission) {
            Ok(state) => state,
            Err(error) => {
                let intent = self.fallback_finalization_intent(ctx, retry);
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
        let scheduler_state = match self.capture_scheduler_state(admission) {
            Ok(state) => state,
            Err(error) => {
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
        let mut intent = FinalizationIntent::new();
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
    ) -> Result<Option<crate::storage::StateBlob>> {
        let baseline_present = self.storage.get_state(Scope::Sampler(self.id))?.is_some();
        admission.call_with_baseline(baseline_present, || self.sampler.state())
    }

    /// Captures the scheduler state while the finalization coordinator owns the
    /// local seam runtime.
    fn capture_scheduler_state(
        &self,
        admission: &FinalizationLease<'_>,
    ) -> Result<Option<crate::storage::StateBlob>> {
        let baseline_present = self.storage.get_state(Scope::Scheduler(self.id))?.is_some();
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
                Err(primary) => match admission.finish_or_rescan() {
                    Ok(true) => {
                        result = match self.recover_finalizations_inner(&admission) {
                            Ok(()) => Err(primary),
                            Err(cleanup) => Err(super::coordination::combine_errors(
                                "finalization rescan cleanup",
                                &primary,
                                &cleanup,
                            )),
                        };
                    }
                    Ok(false) => return Err(primary),
                    Err(cleanup) => {
                        return Err(super::coordination::combine_errors(
                            "finalization completion cleanup",
                            &primary,
                            &cleanup,
                        ));
                    }
                },
            }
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
        let lifecycle = self.lifecycle()?;
        let mut request = OutboxPageRequest::new_with_defaults(self.id);
        let mut horizon = None;
        loop {
            let page = lifecycle.list_outbox_page(request.clone())?;
            if let Some(expected) = horizon {
                if page.horizon != expected {
                    return Err(Error::Conflict(
                        "outbox page horizon changed during recovery traversal".into(),
                    ));
                }
            } else {
                horizon = Some(page.horizon);
            }

            let mut previous = request
                .after()
                .map(|cursor| (cursor.position(), cursor.key()));
            let page_last = page.items.last().map(|item| item.cursor);
            for item in page.items {
                let cursor = item.cursor;
                if cursor.study() != self.id || cursor.horizon() != page.horizon {
                    return Err(Error::Conflict(
                        "outbox page cursor is not scoped to this recovery".into(),
                    ));
                }
                if item.record.key != cursor.key() {
                    return Err(Error::Conflict(
                        "outbox page record key disagrees with its cursor".into(),
                    ));
                }
                let position = (cursor.position(), cursor.key());
                if previous.is_some_and(|previous| position <= previous) {
                    return Err(Error::Conflict(
                        "outbox page records did not advance during recovery".into(),
                    ));
                }
                previous = Some(position);
                if self.storage.get_trial(item.record.key.trial_id())?.study == self.id {
                    // Recovery has no live caller operation. NONE is
                    // intentional: replay identity and telemetry identity
                    // must not masquerade as worker identity.
                    self.process_outbox_owned(item.record.key, OperationId::NONE, admission)?;
                }
            }

            match (page.more, page.next, page_last) {
                (false, None, _) => break,
                (false, Some(_), _) => {
                    return Err(Error::Conflict(
                        "outbox page supplied a continuation after recovery ended".into(),
                    ));
                }
                (true, None, _) => {
                    return Err(Error::Conflict(
                        "outbox page omitted its recovery continuation".into(),
                    ));
                }
                (true, Some(next), Some(last)) => {
                    if next != last || next.horizon() != page.horizon {
                        return Err(Error::Conflict(
                            "outbox page continuation does not follow recovery order".into(),
                        ));
                    }
                    request = OutboxPageRequest::new_with_defaults(self.id).with_after(next);
                }
                (true, Some(_), None) => {
                    return Err(Error::Conflict(
                        "outbox page continued recovery without records".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Drives one outbox while the caller owns local finalization admission.
    #[expect(
        clippy::too_many_lines,
        reason = "the durable outbox phase machine keeps its ordered recovery steps together"
    )]
    fn process_outbox_owned(
        &self,
        key: OutboxKey,
        operation: OperationId,
        admission: &FinalizationLease<'_>,
    ) -> Result<()> {
        let mut context: Option<(StudyView, FrozenTrial)> = None;
        // How many phases this drain had to replay. Zero is the healthy steady
        // state — the record was already `Done` — and anything above it is work
        // a previous process left behind, which is what "outbox lag" names.
        let mut replayed = 0_u64;
        loop {
            let record = self
                .lifecycle()?
                .get_outbox(key)?
                .ok_or_else(|| Error::NotFound(format!("finalization outbox {key:?}")))?;
            replayed = replayed.saturating_add(1);
            match record.phase {
                OutboxPhase::Initial => {
                    self.restore_seam_state_owned(admission)?;
                    if context.is_none() {
                        context = Some(self.finalization_context(key.trial_id())?);
                    }
                    let (view, frozen) = context
                        .as_ref()
                        .ok_or_else(|| Error::Storage("missing finalization context".into()))?;
                    let baseline_present =
                        self.storage.get_state(Scope::Sampler(self.id))?.is_some();
                    admission.call_with_baseline(baseline_present, || {
                        self.sampler.after_trial(view, frozen)
                    })?;
                    let mut request = OutboxAdvanceRequest::new(key, OutboxPhase::Initial);
                    if let Some(state) =
                        admission.call_with_baseline(baseline_present, || self.sampler.state())?
                    {
                        request = request.with_sampler_state(state);
                    }
                    self.lifecycle()?.advance_outbox_owned(
                        admission.token(),
                        request,
                        operation,
                    )?;
                }
                OutboxPhase::Sampler => {
                    self.restore_seam_state_owned(admission)?;
                    if context.is_none() {
                        context = Some(self.finalization_context(key.trial_id())?);
                    }
                    let (view, frozen) = context
                        .as_ref()
                        .ok_or_else(|| Error::Storage("missing finalization context".into()))?;
                    let baseline_present =
                        self.storage.get_state(Scope::Scheduler(self.id))?.is_some();
                    let commands = admission.call_with_baseline(baseline_present, || {
                        self.scheduler.on_trial_end(view, frozen)
                    })?;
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
                                next_id =
                                    next_id.checked_add(1).ok_or_else(|| Error::OutOfRange {
                                        param: "scheduler commands".into(),
                                        detail: "more than u32::MAX finalization effects".into(),
                                    })?;
                            }
                        }
                    }
                    let mut request =
                        OutboxAdvanceRequest::new(key, OutboxPhase::Sampler).with_effects(effects);
                    if let Some(state) =
                        admission.call_with_baseline(baseline_present, || self.scheduler.state())?
                    {
                        request = request.with_scheduler_state(state);
                    }
                    self.lifecycle()?.advance_outbox_owned(
                        admission.token(),
                        request,
                        operation,
                    )?;
                }
                OutboxPhase::Scheduler => {
                    self.lifecycle()?.advance_outbox_owned(
                        admission.token(),
                        OutboxAdvanceRequest::new(key, OutboxPhase::Scheduler),
                        operation,
                    )?;
                }
                OutboxPhase::Resume => {
                    self.lifecycle()?.advance_outbox_owned(
                        admission.token(),
                        OutboxAdvanceRequest::new(key, OutboxPhase::Resume),
                        operation,
                    )?;
                }
                OutboxPhase::Effects => {
                    self.replay_outbox_effects(&record, operation)?;
                    if self.lifecycle()?.advance_outbox_owned(
                        admission.token(),
                        OutboxAdvanceRequest::new(key, OutboxPhase::Effects),
                        operation,
                    )? == OutboxPhase::Effects
                    {
                        crate::telemetry::record(
                            crate::telemetry::Metric::OutboxLag,
                            crate::telemetry::Outcome::Contended,
                            replayed,
                            operation,
                        );
                        return Ok(());
                    }
                }
                OutboxPhase::Done => {
                    self.rehydrate_outbox_effects(&record, operation)?;
                    let lag = replayed.saturating_sub(1);
                    if lag != 0 {
                        crate::telemetry::record(
                            crate::telemetry::Metric::OutboxLag,
                            crate::telemetry::Outcome::Ok,
                            lag,
                            operation,
                        );
                    }
                    return Ok(());
                }
            }
        }
    }

    /// Executes pending durable effects and acknowledges only completed work.
    fn replay_outbox_effects(
        &self,
        record: &crate::storage::OutboxRecord,
        operation: OperationId,
    ) -> Result<()> {
        for intent in &record.intent.effects {
            let effect_key = intent.key(record.key);
            if record.completed_effects.contains(&effect_key) {
                continue;
            }
            match &intent.effect {
                OutboxEffect::Resume { trial } => {
                    if let Err(primary) = self.resume_command(*trial) {
                        // The effect was validated while the target was
                        // Paused. A concurrent worker may have completed it
                        // (or otherwise terminalized it) before this replay
                        // reached the application boundary. That is an
                        // idempotent success for durable replay; a direct
                        // scheduler command still goes through
                        // `resume_command` and remains invalid for terminals.
                        match self.storage.get_trial(*trial) {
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
                    self.lifecycle()?.complete_outbox_effect_with_operation(
                        OutboxEffectCompletion::new(effect_key),
                        operation,
                    )?;
                }
                OutboxEffect::CreateReplacement(spec) => {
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
                }
            }
        }
        Ok(())
    }

    /// Reconstructs volatile dispatch queues from durable completed effects.
    /// This closes the crash window between effect acknowledgement and queueing.
    fn rehydrate_outbox_effects(
        &self,
        record: &crate::storage::OutboxRecord,
        operation: OperationId,
    ) -> Result<()> {
        for intent in &record.intent.effects {
            match &intent.effect {
                OutboxEffect::Resume { trial } => self.enqueue_resume_if_paused(*trial)?,
                OutboxEffect::CreateReplacement(spec) => {
                    let outcome = self
                        .lifecycle()?
                        .create_replacement_with_operation(intent.key(record.key), operation)?;
                    if let ReplacementOutcome::Created(reservation) = outcome {
                        self.reserved.fetch_add(1, Ordering::SeqCst);
                        self.queue_replacement(reservation, spec)?;
                    } else if let ReplacementOutcome::AlreadyCreated(reservation) = outcome {
                        self.queue_replacement(reservation, spec)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Validates a scheduler resume effect before making it durable.
    fn validate_resume_command(&self, target: TrialId) -> Result<()> {
        match self.storage.get_trial(target)?.state {
            TrialState::Paused | TrialState::Running => Ok(()),
            other => Err(Error::Scheduler(format!(
                "Command::ResumeTrial({target}) names a trial in {other:?}, not Paused"
            ))),
        }
    }

    /// Builds the exact sampler/scheduler callback view of a terminal trial.
    fn finalization_context(&self, trial: TrialId) -> Result<(StudyView, FrozenTrial)> {
        // A trial ending is a decision point, so it gets its own single sync —
        // and it happens after the transition, so the snapshot the sampler and
        // the scheduler see already contains the finished trial.
        let view = self.view()?;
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
        Ok((view, frozen))
    }

    /// Restores canonical seam state while finalization admission is held.
    fn restore_seam_state_owned(&self, admission: &FinalizationLease<'_>) -> Result<()> {
        if let Some(blob) = self.storage.get_state(Scope::Sampler(self.id))? {
            admission.call_with_baseline(true, || self.sampler.restore_state(&blob))?;
        }
        if let Some(blob) = self.storage.get_state(Scope::Scheduler(self.id))? {
            admission.call_with_baseline(true, || self.scheduler.restore_state(&blob))?;
        }
        Ok(())
    }
}
