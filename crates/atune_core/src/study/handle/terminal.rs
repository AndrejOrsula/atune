use super::{
    Command, Error, FencedMutation, FinalizationIntent, FrozenTrial, Ordering,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent, OutboxKey,
    OutboxPhase, Outcome, ReplacementOutcome, ReplacementSpec, Result, Scope, Study, StudyEvent,
    StudyView, TerminalOutcome, TerminalRequest, TrialCtx, TrialId, TrialLifecycleStorage,
    TrialNumber, TrialOwnerToken, TrialState, TrialTemplate, combine_errors, terminal_state,
};
use crate::telemetry::OperationId;

impl Study {
    /// Completes a trial with its objective values.
    ///
    /// Values and the terminal state are committed atomically under the
    /// context's owner/epoch fence. A stale worker therefore cannot complete a
    /// trial after another worker has reclaimed it.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if the value count does not match the study's
    /// directions or the trial has already finished; [`Error::Scheduler`] if the
    /// scheduler asks to resume a trial that is not paused; plus anything storage
    /// or a stateful seam reports.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consuming the context is the point: the handle of a finished trial must not stay usable"
    )]
    pub fn tell(&self, mut ctx: TrialCtx<'_>, outcome: Outcome) -> Result<()> {
        self.tell_recoverable(&mut ctx, outcome)
    }

    /// Non-consuming terminal boundary for adapters that must preserve a live
    /// operation when the atomic terminal commit fails.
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
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consuming the context is the point: the handle of a finished trial must not stay usable"
    )]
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
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consuming the context is the point: the handle of a finished trial must not stay usable"
    )]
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
    #[doc(hidden)]
    pub fn finalize_owned(&self, token: TrialOwnerToken, outcome: TerminalOutcome) -> Result<()> {
        let trial = self.storage.get_trial(token.trial_id())?;
        if trial.study != self.id {
            return Err(Error::Conflict(format!(
                "trial {} belongs to study {}, not {}",
                trial.id, trial.study, self.id
            )));
        }
        // Capture the worker operation before any terminal path consumes the
        // per-trial map. External finalization commonly has NONE, because the
        // operation may belong to another process; a live map entry is carried
        // through the complete outbox drain when one exists.
        let operation = self.trial_operation(token.trial_id());
        let key = OutboxKey::from_token(token);
        let terminal_state = terminal_state(&outcome);
        let lifecycle = self.lifecycle()?;
        let committed_now = if let Some(record) = lifecycle.get_outbox(key)? {
            if record.key != key {
                return Err(Error::Conflict(format!(
                    "terminal retry for {} disagrees with its owner token",
                    trial.id
                )));
            }
            if record.terminal != outcome {
                return Err(Error::Conflict(format!(
                    "terminal retry for {} disagrees with its durable outcome",
                    trial.id
                )));
            }
            false
        } else {
            let mut intent = FinalizationIntent::new();
            let intent = match (|| -> Result<FinalizationIntent> {
                if let Some(state) = self.sampler.state()? {
                    intent = intent.with_sampler_state(state);
                }
                if let Some(state) = self.scheduler.state()? {
                    intent = intent.with_scheduler_state(state);
                }
                Ok(intent)
            })() {
                Ok(intent) => intent,
                Err(error) => {
                    return self.terminalize_failed_after_error(
                        lifecycle,
                        token,
                        trial.id,
                        trial.number,
                        error,
                        FinalizationIntent::new(),
                        "external terminal preparation failed",
                    );
                }
            };
            if let Err(error) = lifecycle.terminal_with_intent(
                TerminalRequest::new(token, outcome).with_operation(operation),
                intent,
            ) {
                if matches!(error, Error::LeaseLost) {
                    return Err(error);
                }
                return self.terminalize_failed_after_error(
                    lifecycle,
                    token,
                    trial.id,
                    trial.number,
                    error,
                    FinalizationIntent::new(),
                    "external terminalization failed",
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
                operation: self.end_trial_operation(trial.id),
            });
        }
        self.process_outbox(key, operation)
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
    /// [`Error::Storage`] on a backend fault; anything a stateful sampler's or
    /// scheduler's [`state`](crate::sampler::Sampler::state) reports while its
    /// blob is persisted.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consuming the context is the point: the handle of a suspended trial must not stay usable"
    )]
    pub fn tell_paused(&self, mut ctx: TrialCtx<'_>) -> Result<()> {
        self.tell_paused_recoverable(&mut ctx)
    }

    /// Recoverable non-consuming form of [`tell_paused`](Self::tell_paused).
    #[doc(hidden)]
    pub fn tell_paused_recoverable(&self, ctx: &mut TrialCtx<'_>) -> Result<()> {
        let meta = *ctx.meta();
        let trial = meta.id;
        let lifecycle = self.lifecycle()?;
        let token = ctx.owner_token()?;
        let retry = self.retry_for_attempt(ctx);
        let sampler_state = match self.sampler.state() {
            Ok(state) => state,
            Err(error) => {
                let intent = self.fallback_finalization_intent(ctx, retry);
                ctx.stop_lease();
                return self.terminalize_failed_after_error(
                    lifecycle,
                    token,
                    trial,
                    meta.number,
                    error,
                    intent,
                    "pause state preparation failed",
                );
            }
        };
        let scheduler_state = match self.scheduler.state() {
            Ok(state) => state,
            Err(error) => {
                let mut intent = self.fallback_finalization_intent(ctx, retry);
                intent.sampler_state = sampler_state;
                ctx.stop_lease();
                return self.terminalize_failed_after_error(
                    lifecycle,
                    token,
                    trial,
                    meta.number,
                    error,
                    intent,
                    "pause state preparation failed",
                );
            }
        };
        if let Err(error) = ctx.fenced_mutate(FencedMutation::PauseWithState {
            sampler_state,
            scheduler_state,
        }) {
            if matches!(error, Error::LeaseLost) {
                ctx.stop_lease();
                return Err(error);
            }
            let intent = self.fallback_finalization_intent(ctx, retry);
            ctx.stop_lease();
            return self.terminalize_failed_after_error(
                lifecycle,
                token,
                trial,
                meta.number,
                error,
                intent,
                "pause commit failed",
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
            operation: self.end_trial_operation(trial),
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
            TrialTemplate::fixed(ctx.configuration_snapshot()),
            attempt,
            Some(source),
        )
        .with_max_trials(self.budget.max_trials);
        FinalizationIntent::new().with_effect(OutboxEffectIntent::replacement(0, replacement))
    }

    /// Terminalizes a still-running owner as `Failed` after a prior lifecycle
    /// step failed.
    ///
    /// This is the last safety boundary before a consumed context is dropped.
    /// The fallback always asks storage for the atomic terminal-plus-initial-
    /// outbox commit. If that fallback or its durable cleanup fails, both
    /// failures are returned alongside the original error.
    #[allow(
        clippy::too_many_arguments,
        reason = "the recovery boundary records the exact lifecycle token, trial identity, cause, intent, and diagnostic context"
    )]
    fn terminalize_failed_after_error(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        token: TrialOwnerToken,
        trial: TrialId,
        number: TrialNumber,
        primary: Error,
        intent: FinalizationIntent,
        context: &str,
    ) -> Result<()> {
        let failure = TerminalOutcome::Failed(format!("{context}: {primary}"));
        let operation = self.trial_operation(trial);
        match lifecycle.terminal_with_intent(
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
                    operation: self.end_trial_operation(trial),
                });
                match self.process_outbox(key, operation) {
                    Ok(()) => Err(primary),
                    Err(cleanup) => Err(combine_errors(
                        "failed lifecycle recovery cleanup",
                        &primary,
                        &cleanup,
                    )),
                }
            }
            Err(cleanup) => Err(combine_errors(
                "failed lifecycle recovery terminal fallback",
                &primary,
                &cleanup,
            )),
        }
    }

    // ----------------------------------------------------------------- private

    /// Commits terminal outcome plus initial callback/effect state, then drives
    /// its durable outbox. A failed atomic commit leaves `ctx` live and usable.
    #[allow(
        clippy::too_many_lines,
        reason = "the durable outbox phase machine keeps its ordered recovery steps together"
    )]
    pub(super) fn terminal_ctx(
        &self,
        ctx: &mut TrialCtx<'_>,
        outcome: TerminalOutcome,
        retry: Option<(TrialId, u32)>,
    ) -> Result<()> {
        let meta = *ctx.meta();
        let token = ctx.owner_token()?;
        let key = OutboxKey::from_token(token);
        let terminal_state = terminal_state(&outcome);
        // The operation is owned by the running trial. Read it before the
        // terminal event below removes it, then use the same value for every
        // outbox request in this live drain.
        let operation = self.trial_operation(meta.id);
        let lifecycle = self.lifecycle()?;
        let committed_now = if let Some(record) = lifecycle.get_outbox(key)? {
            if record.key != key {
                return Err(Error::Conflict(format!(
                    "terminal retry for {} disagrees with its owner token",
                    meta.id
                )));
            }
            if record.terminal != outcome {
                return Err(Error::Conflict(format!(
                    "terminal retry for {} disagrees with its durable outcome",
                    meta.id
                )));
            }
            false
        } else {
            let intent = match self.prepare_finalization_intent(ctx, retry) {
                Ok(intent) => intent,
                Err(error) => {
                    let fallback_retry = retry.or_else(|| self.retry_for_attempt(ctx));
                    let fallback = self.fallback_finalization_intent(ctx, fallback_retry);
                    ctx.stop_lease();
                    return self.terminalize_failed_after_error(
                        lifecycle,
                        token,
                        meta.id,
                        meta.number,
                        error,
                        fallback,
                        "terminal preparation failed",
                    );
                }
            };
            if let Err(error) = lifecycle.terminal_with_intent(
                TerminalRequest::new(token, outcome).with_operation(operation),
                intent,
            ) {
                if matches!(error, Error::LeaseLost) {
                    ctx.stop_lease();
                    return Err(error);
                }
                let fallback_retry = retry.or_else(|| self.retry_for_attempt(ctx));
                let fallback = self.fallback_finalization_intent(ctx, fallback_retry);
                ctx.stop_lease();
                return self.terminalize_failed_after_error(
                    lifecycle,
                    token,
                    meta.id,
                    meta.number,
                    error,
                    fallback,
                    "terminalization failed",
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
                operation: self.end_trial_operation(meta.id),
            });
        }
        self.process_outbox(key, operation)
    }

    /// Builds state and effects that must commit with the terminal outcome.
    fn prepare_finalization_intent(
        &self,
        ctx: &TrialCtx<'_>,
        retry: Option<(TrialId, u32)>,
    ) -> Result<FinalizationIntent> {
        let mut intent = FinalizationIntent::new();
        if let Some(state) = self.sampler.state()? {
            intent = intent.with_sampler_state(state);
        }
        if let Some(state) = self.scheduler.state()? {
            intent = intent.with_scheduler_state(state);
        }
        let mut next_id = 0_u32;
        for fork in ctx.forks() {
            let template = self.build_fork_template(fork.parent, &fork.mutation)?;
            let replacement =
                ReplacementSpec::new(template, 0, None).with_max_trials(self.budget.max_trials);
            intent = intent.with_effect(OutboxEffectIntent::replacement(next_id, replacement));
            next_id = next_id.checked_add(1).ok_or_else(|| Error::OutOfRange {
                param: "forks".into(),
                detail: "more than u32::MAX finalization effects".into(),
            })?;
        }
        if let Some((source, attempt)) = retry {
            let replacement = ReplacementSpec::new(
                TrialTemplate::fixed(ctx.configuration_snapshot()),
                attempt,
                Some(source),
            )
            .with_max_trials(self.budget.max_trials);
            intent = intent.with_effect(OutboxEffectIntent::replacement(next_id, replacement));
        }
        Ok(intent)
    }

    /// Replays incomplete finalizations and reconstructs actionable effects
    /// from completed records. This is safe to call repeatedly.
    #[doc(hidden)]
    pub fn recover_finalizations(&self) -> Result<()> {
        for record in self.lifecycle()?.list_outbox()? {
            if self.storage.get_trial(record.key.trial_id())?.study == self.id {
                // Recovery has no live caller operation. NONE is intentional:
                // replay identity and telemetry identity must not masquerade
                // as a worker lifecycle correlation.
                self.process_outbox(record.key, OperationId::NONE)?;
            }
        }
        Ok(())
    }

    /// Drives one outbox from its durable phase cursor.
    #[allow(
        clippy::too_many_lines,
        reason = "the durable outbox phase machine keeps its ordered recovery steps together"
    )]
    fn process_outbox(&self, key: OutboxKey, operation: OperationId) -> Result<()> {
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
                    self.restore_seam_state()?;
                    if context.is_none() {
                        context = Some(self.finalization_context(key.trial_id())?);
                    }
                    let (view, frozen) = context
                        .as_ref()
                        .ok_or_else(|| Error::Storage("missing finalization context".into()))?;
                    self.sampler.after_trial(view, frozen)?;
                    let mut request = OutboxAdvanceRequest::new(key, OutboxPhase::Initial);
                    if let Some(state) = self.sampler.state()? {
                        request = request.with_sampler_state(state);
                    }
                    self.lifecycle()?
                        .advance_outbox_with_operation(request, operation)?;
                }
                OutboxPhase::Sampler => {
                    self.restore_seam_state()?;
                    if context.is_none() {
                        context = Some(self.finalization_context(key.trial_id())?);
                    }
                    let (view, frozen) = context
                        .as_ref()
                        .ok_or_else(|| Error::Storage("missing finalization context".into()))?;
                    let commands = self.scheduler.on_trial_end(view, frozen)?;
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
                                effects.push(OutboxEffectIntent::resume(next_id, target));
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
                    if let Some(state) = self.scheduler.state()? {
                        request = request.with_scheduler_state(state);
                    }
                    self.lifecycle()?
                        .advance_outbox_with_operation(request, operation)?;
                }
                OutboxPhase::Scheduler => {
                    self.lifecycle()?.advance_outbox_with_operation(
                        OutboxAdvanceRequest::new(key, OutboxPhase::Scheduler),
                        operation,
                    )?;
                }
                OutboxPhase::Resume => {
                    self.lifecycle()?.advance_outbox_with_operation(
                        OutboxAdvanceRequest::new(key, OutboxPhase::Resume),
                        operation,
                    )?;
                }
                OutboxPhase::Effects => {
                    self.replay_outbox_effects(&record, operation)?;
                    if self.lifecycle()?.advance_outbox_with_operation(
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
                    crate::telemetry::record(
                        crate::telemetry::Metric::OutboxLag,
                        crate::telemetry::Outcome::Ok,
                        replayed.saturating_sub(1),
                        operation,
                    );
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
                                return Err(combine_errors(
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

    /// Reads the persisted sampler and scheduler state and restores it into the
    /// seams — once, on study construction or resume.
    ///
    /// Reads [`Scope::Sampler`] and [`Scope::Scheduler`] and, when a blob is
    /// present, hands it to
    /// [`Sampler::restore_state`](crate::sampler::Sampler::restore_state) /
    /// [`Scheduler::restore_state`](crate::scheduler::Scheduler::restore_state).
    /// For a freshly created study both scopes are empty and this is a no-op;
    /// for a resumed one it is what lets a stateful sampler (CMA-ES) or scheduler
    /// (PBT) continue with the exact state the previous handle left behind. A
    /// stateless seam ignores the call (its `restore_state` default is a no-op).
    pub(super) fn restore_seam_state(&self) -> Result<()> {
        if let Some(blob) = self.storage.get_state(Scope::Sampler(self.id))? {
            self.sampler.restore_state(&blob)?;
        }
        if let Some(blob) = self.storage.get_state(Scope::Scheduler(self.id))? {
            self.scheduler.restore_state(&blob)?;
        }
        Ok(())
    }
}
