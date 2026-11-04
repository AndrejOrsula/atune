use super::{
    Assignment, BTreeMap, ClaimRequest, ClaimTarget, Clock, Command, Error, FencedMutation,
    FrozenTrial, LeaseGuard, Ordering, PendingReplacement, Queued, RETRY_STATE, ReservationOutcome,
    ReserveAndCreateRequest, Result, RetryRecord, SpaceSchema, StartTrial, Study, StudyEvent,
    StudyView, TerminalOutcome, TrialCtx, TrialId, TrialLifecycleStorage, TrialMeta,
    TrialOwnerToken, TrialRuntime, TrialState, TrialTemplate, WriteScope,
};
use crate::seed::Stream;
use crate::storage::ParamWrite;
use crate::study::{ForkOrigin, Restart};
use crate::telemetry::{Metric, OperationId, Outcome};

impl Study {
    // ---------------------------------------------------------------- ask/tell

    /// Creates the next trial and samples it.
    ///
    /// The sequence is fixed:
    ///
    /// 1. check the budget — deadline against the injected clock, fidelity
    ///    against the synced view, trial count against a local reservation;
    /// 2. one storage sync folded into the handle's view through its cursor,
    ///    with reads beside it only for the features in use: a full snapshot
    ///    when the study has a target, each newly reporting trial's
    ///    `atune.lineage` record once under a fidelity budget, and constraint
    ///    state for newly synced completed and pruned trials when the sampler
    ///    reads constraints;
    /// 3. create the trial (storage assigns the contiguous, race-safe number);
    /// 4. derive `sampler_seed = seed_for(study_seed, number, Stream::Sampler)`;
    /// 5. infer the relative space and sample it jointly;
    /// 6. persist the whole sample as **one** batch write;
    /// 7. transition `Waiting -> Running` and hand back the context.
    ///
    /// `Ok(None)` means the budget is spent, the handle's
    /// [`StopHandle`](crate::study::StopHandle) was stopped, or its
    /// [`target_value`](crate::study::StudyBuilder::target_value) is met — a
    /// normal stop, not a failure.
    ///
    /// # Budgets under parallelism
    ///
    /// The handle first claims a local slot with an atomic compare-and-swap,
    /// preventing its own threads from needlessly racing for the last slot.
    /// The authoritative check and creation are one
    /// [`TrialLifecycleStorage::reserve_and_create_if_budget`] operation, so
    /// independently opened handles and processes cannot overshoot either.
    /// `max_trials` counts durable trial records already in the study,
    /// including records whose post-create start later fails.
    ///
    /// # What the batch write costs a define-by-run study
    ///
    /// Persisting the joint sample up front is what makes a declared-space
    /// trial cost **one** parameter write instead of one per suggest. It has
    /// one consequence worth stating: a parameter that the *inferred* relative
    /// space contains but the objective does not go on to suggest — a
    /// conditional branch not taken — is still recorded on the trial. For a
    /// study with a declared [`SpaceSchema`](crate::space::SpaceSchema) that is
    /// exactly right (the space is the space). For a define-by-run study the
    /// inferred space depends on what had completed when the trial was asked,
    /// so under parallelism two runs may record *different unsuggested extras*
    /// on the same trial number. The values actually suggested are unaffected:
    /// a relative draw is used only when it was made under **exactly** the
    /// distribution the objective asks for (step 4 of the chain on
    /// [`TrialCtx`]), and otherwise the independent path — keyed on
    /// `(sampler seed, name, distribution)` — answers. The determinism contract
    /// therefore holds for everything the objective read.
    ///
    /// # Errors
    ///
    /// [`Error::SpaceExhausted`] when an exhaustive sampler has handed out
    /// every configuration — a normal stop condition that
    /// [`optimize`](Study::optimize) treats as the end of the study. The trial
    /// it was discovered on keeps its number, becomes durably `Failed` with the
    /// reason recorded, and is invisible to samplers;
    /// [`Error::LostRace`] if another worker claimed the freshly created trial
    /// before this handle could start it; [`Error::Backpressure`], with
    /// nothing sampled, while a live owner still holds the finalization claim
    /// a [`load`](crate::study::StudyBuilder::load) left recovery to (retry
    /// later); plus anything storage or the sampler reports.
    ///
    /// **A failed `ask` does not consume a queued template.** Every error path
    /// below returns the template to the front of the queue, so an
    /// [`enqueue`](Study::enqueue)d configuration or a pending retry survives a
    /// lost race, a backend fault or an exhausted sampler and is used by the
    /// next successful `ask`.
    pub fn ask(&self) -> Result<Option<TrialCtx<'_>>> {
        // ---- 0. a cooperative stop outranks every kind of new work ----------
        if self.stop.is_stopped() {
            return Ok(None);
        }
        // ---- 1a. deadline: the cheapest check, and it needs no storage -----
        let now = self.clock.now_millis();
        if self.budget.deadline_millis.is_some_and(|at| now >= at) {
            return Ok(None);
        }
        // Keep finalization from starting between a durable reservation and
        // the sampler seam. Callback-spawned workers are rejected here while
        // ordinary optimize workers wait through non-callback bookkeeping;
        // this retry is therefore still before any objective has run. A load
        // that left recovery to a live claim owner restores the stored seam
        // state first; a still-live owner is backpressure before reservation.
        let _seam_scope = self.enter_seam_scope()?;
        // ---- 1a‴. an opt-in target value, met by a feasible best -----------
        // After admission, so an ask refused with backpressure (and retried by
        // the loop) costs no snapshot read.
        if self.target_reached()? {
            return Ok(None);
        }
        // ---- 1a′. a paused trial already queued to resume outranks new work -
        // A resume wakes an *existing* trial from its checkpoint, so it neither
        // claims a fresh `max_trials` slot nor is blocked by a spent one: the
        // trial was counted when it was first created. It does respect the
        // deadline, which is why it sits just below that check. This drains the
        // queue `on_trial_end` populated on a terminal completion.
        if let Some(ctx) = self.try_resume(now)? {
            return Ok(Some(ctx));
        }
        // Outbox-created replacements already consumed their durable record
        // budget, so they must be claimable even when the fresh-trial budget
        // is exactly spent.
        if let Some(ctx) = self.try_replacement(now)? {
            return Ok(Some(ctx));
        }
        // A spent trial budget is visible without touching storage, and saying
        // so here is what keeps the *last* ask of a study from costing a sync.
        // It is only a fast path: the authoritative claim is the
        // compare-and-swap below, so being optimistic here is harmless.
        if self
            .budget
            .max_trials
            .is_some_and(|limit| self.reserved.load(Ordering::SeqCst) >= limit)
        {
            return Ok(None);
        }

        // ---- 2. the single sync of this decision point ---------------------
        let view = self.view()?;

        // ---- 1a″. a slot-driven resume precedes creating a brand-new trial ---
        // The budget allows new work, but the scheduler may hold a paused trial
        // worth this freed slot that no terminal completion will ever thaw —
        // freeze-thaw's regime, where a slot is freed by a *pause* rather than a
        // finish, so `on_trial_end` never fires for it (FIX B). Waking it reuses
        // the sync just taken and claims no fresh `max_trials` slot (the trial was
        // counted when first created), so it is consulted here, before the slot
        // claim below, and resumed in preference to starting fresh work that may
        // only freeze again. The default `resume_candidates` is empty, so a
        // scheduler that never pauses reaches this with no extra cost.
        if let Some(ctx) = self.try_scheduler_resume(&view, now)? {
            return Ok(Some(ctx));
        }

        // ---- 1b. fidelity, from the maintained tally -----------------------
        if let Some(limit) = self.budget.max_fidelity_units
            && self.fidelity_used()? >= limit
        {
            return Ok(None);
        }

        // ---- 1c. claim a trial slot ---------------------------------------
        if !self.claim_trial_slot() {
            return Ok(None);
        }

        // ---- 3. take the queued template, under a restore guard ------------
        // The queue is only truly consumed once the trial is *owned* (step 7).
        // Until then any failure hands the template straight back, in order.
        //
        // The local claim is released on every path that does not return a
        // started trial. This only reopens the cheap per-handle gate: the
        // lifecycle backend remains authoritative and still counts any trial
        // record it durably created, including a record made terminal after a
        // post-create start failure.
        let queued = match self.next_template() {
            Ok(queued) => queued,
            Err(error) => {
                self.release_trial_slot();
                return Err(error);
            }
        };
        match self.start_trial(view, queued.clone(), None, now) {
            Ok(StartTrial::Started(ctx)) => Ok(Some(ctx)),
            Ok(StartTrial::BudgetExhausted) => {
                if let Some(queued) = queued {
                    self.restore_template(queued);
                }
                self.release_trial_slot();
                Ok(None)
            }
            // `start_trial` returns this only on the two paths guarded by
            // `durable_replacement`, which is set only when it was handed a
            // `pending` reservation — and this call site passes `None`. So the
            // branch is not reachable through this function, and the panic
            // records that rather than inventing a recovery for a state that
            // would mean the guard had been removed underneath it.
            #[expect(
                clippy::unreachable,
                reason = "no pending reservation is passed, so no replacement can be unavailable"
            )]
            Ok(StartTrial::ReplacementUnavailable) => {
                unreachable!("ordinary trial creation has no replacement reservation")
            }
            Err(err) => {
                if let Some(queued) = queued {
                    self.restore_template(queued);
                }
                self.release_trial_slot();
                Err(err)
            }
        }
    }

    /// Steps 3–7 of [`ask`](Study::ask): create, sample, persist, own.
    ///
    /// Split out so that [`ask`](Study::ask) can hold the queued template
    /// across *every* failure path in one place rather than remembering to
    /// restore it at seven separate `return`s.
    #[expect(
        clippy::too_many_lines,
        reason = "the ask sequence is one contract; splitting it further would hide the order"
    )]
    pub(super) fn start_trial(
        &self,
        view: StudyView,
        queued: Option<Queued>,
        pending: Option<PendingReplacement>,
        now: u64,
    ) -> Result<StartTrial<'_>> {
        let lifecycle = self.lifecycle()?;
        // The whole ask is one operation, including the abandonment of a
        // reservation it fails to claim: minting the id here rather than at the
        // emit sites is what makes the trial's start and its terminal
        // transition correlate.
        let operation = OperationId::next();

        // ---- 3. reserve and create the trial atomically -------------------
        let (reservation, template, attempt, retry_of, durable_replacement, restart) =
            if let Some(pending) = pending {
                let record = self.storage.get_trial(pending.reservation.trial_id())?;
                if record.state != TrialState::Waiting {
                    return Ok(StartTrial::ReplacementUnavailable);
                }
                (
                    pending.reservation,
                    Some(TrialTemplate {
                        fixed: record.params,
                        parent: record.parent,
                    }),
                    pending.attempt,
                    pending.retry_of,
                    true,
                    pending.restart,
                )
            } else {
                let (template, attempt, retry_of) = queued.map_or((None, 0, None), |queued| {
                    (Some(queued.template), queued.attempt, queued.retry_of)
                });
                let mut reservation_request =
                    ReserveAndCreateRequest::new(self.id, self.budget.max_trials)
                        .with_operation(operation);
                if let Some(template) = template.clone() {
                    reservation_request = reservation_request.with_template(template);
                }
                let reservation =
                    match lifecycle.reserve_and_create_if_budget(reservation_request)? {
                        ReservationOutcome::Created(reservation) => reservation,
                        ReservationOutcome::Exhausted => return Ok(StartTrial::BudgetExhausted),
                    };
                (reservation, template, attempt, retry_of, false, None)
            };
        let trial = reservation.trial_id();
        let record = match self.storage.get_trial(trial) {
            Ok(record) => record,
            Err(error) => {
                return Err(self.reservation_failure(
                    lifecycle,
                    reservation,
                    None,
                    error,
                    durable_replacement,
                    operation,
                ));
            }
        };

        let retry_state = if let Some(retry_of) = retry_of.filter(|_| !durable_replacement) {
            let prepared = match RETRY_STATE.prepare_write(
                self.storage.as_ref(),
                self.id,
                trial,
                &RetryRecord { attempt, retry_of },
            ) {
                Ok(prepared) => prepared,
                Err(error) => {
                    return Err(self.reservation_failure(
                        lifecycle,
                        reservation,
                        Some(record.number),
                        error,
                        durable_replacement,
                        operation,
                    ));
                }
            };
            Some(prepared)
        } else {
            None
        };

        // ---- 4. the trial's seeds, derived from the *number* ---------------
        let meta = TrialMeta::new_with_study_seed(trial, record.number, self.config.seed());

        // A forked child starts from its parent's latest checkpoint reference
        // (`docs/extending/objective-and-executor.md`): resolve it now so the objective (and the subprocess it
        // launches) can restore from it, and keep the *step* it was recorded at
        // so a resuming objective can continue the resource axis rather than
        // restart it at zero (`TrialCtx::parent_step`). Both `None` for an
        // ordinary trial.
        // A fanned parent also hands each replicate its own latest reference.
        let (parent_checkpoint, parent_step, replicate_parents) =
            match template.as_ref().and_then(|t| t.parent) {
                Some(parent) => match self.checkpoint_origin(parent) {
                    Ok(origin) => match origin.latest {
                        Some(checkpoint) => (
                            Some(checkpoint.reference),
                            Some(checkpoint.step),
                            origin.replicates,
                        ),
                        None => (None, None, origin.replicates),
                    },
                    Err(error) => {
                        return Err(self.reservation_failure(
                            lifecycle,
                            reservation,
                            Some(record.number),
                            error,
                            durable_replacement,
                            operation,
                        ));
                    }
                },
                None => (None, None, BTreeMap::new()),
            };

        // A fork or restart child records its provenance — the donor, the step
        // of the checkpoint it starts from, and any restart mode and seed — in
        // its `atune.lineage` record, written atomically with the claim below.
        // A retry carries its own claim state and is never a fork.
        let origin = if retry_state.is_some() {
            None
        } else {
            match (restart, template.as_ref().and_then(|t| t.parent)) {
                (Some(restart), _) => Some(ForkOrigin::new(
                    restart.donor,
                    parent_step,
                    Some(Restart::new(
                        restart.mode,
                        crate::seed::seed_for(
                            self.config.seed(),
                            record.number.get(),
                            Stream::Restart,
                        ),
                    )),
                )),
                (None, Some(parent)) => Some(ForkOrigin::new(parent, parent_step, None)),
                (None, None) => None,
            }
        };
        let lineage_state = match origin
            .as_ref()
            .map(|origin| {
                crate::study::lineage::LINEAGE_STATE.prepare_write(
                    self.storage.as_ref(),
                    self.id,
                    trial,
                    origin,
                )
            })
            .transpose()
        {
            Ok(prepared) => prepared,
            Err(error) => {
                return Err(self.reservation_failure(
                    lifecycle,
                    reservation,
                    Some(record.number),
                    error,
                    durable_replacement,
                    operation,
                ));
            }
        };

        // ---- 5. infer and sample the relative space ------------------------
        let fixed = template.map(|t| t.fixed).unwrap_or_default();
        let space = match self.seam_call(|| self.sampler.infer_relative_space(&view)) {
            Ok(space) => space,
            Err(error) => {
                return Err(self.reservation_failure(
                    lifecycle,
                    reservation,
                    Some(record.number),
                    error,
                    durable_replacement,
                    operation,
                ));
            }
        };
        // The ask-time space with growth applied — a
        // no-op returning `space` untouched for every study without an open
        // parameter.
        let space = match self.widened_space(&view, space, operation) {
            Ok(space) => space,
            Err(error) => {
                return Err(self.reservation_failure(
                    lifecycle,
                    reservation,
                    Some(record.number),
                    error,
                    durable_replacement,
                    operation,
                ));
            }
        };
        let drawn = match self.seam_call(|| self.sampler.sample_relative(&view, &meta, &space)) {
            Ok(assignment) => assignment,
            Err(error) => {
                return Err(self.reservation_failure(
                    lifecycle,
                    reservation,
                    Some(record.number),
                    error,
                    durable_replacement,
                    operation,
                ));
            }
        };

        // A fixed parameter is not sampled, and a single-valued one is
        // assigned rather than sampled — priority steps 2 and 3, applied here
        // so that they hold whatever a sampler chose to return.
        let mut relative = Assignment::new();
        let mut batch = Vec::with_capacity(space.len());
        for spec in &space {
            let (name, dist) = (spec.name(), spec.distribution());
            if fixed.contains(name) {
                continue;
            }
            let value = if dist.is_single_valued() {
                match crate::study::runtime::sole_value(dist) {
                    Ok(value) => value,
                    Err(error) => {
                        return Err(self.reservation_failure(
                            lifecycle,
                            reservation,
                            Some(record.number),
                            error,
                            durable_replacement,
                            operation,
                        ));
                    }
                }
            } else if let Some(value) = drawn.get(name) {
                *value
            } else {
                // A sampler that bound fewer names than the space declares
                // leaves those to the independent path at suggest time.
                continue;
            };
            if !dist.contains(&value) {
                let err = Error::Sampler(format!(
                    "sampled {value:?} for `{name}`, which is outside {dist:?}"
                ));
                return Err(self.reservation_failure(
                    lifecycle,
                    reservation,
                    Some(record.number),
                    err,
                    durable_replacement,
                    operation,
                ));
            }
            relative.insert(name, value);
            batch.push(ParamWrite {
                name: name.to_owned(),
                distribution: dist.clone(),
                value,
            });
        }

        // ---- 6/7. parameters, side state, owner and heartbeat are one claim -
        let mut claim = ClaimRequest::new(ClaimTarget::Reservation(reservation), self.worker, now)
            .with_operation(operation)
            .with_params(batch);
        if let Some((scope, blob)) = retry_state.or(lineage_state) {
            claim = claim.with_state(scope, blob);
        }
        let claimed = lifecycle.claim(claim);
        // Study-clock milliseconds, not wall clock: the lease this measures is
        // itself denominated in the study's clock, so a metric on a different
        // time base could not be compared with the grace period it competes
        // against. Under a manual clock it reads zero, which is the honest
        // answer for a clock that did not move.
        crate::telemetry::record(
            Metric::ClaimLatency,
            match &claimed {
                Ok(_) => Outcome::Ok,
                Err(Error::LeaseLost) => Outcome::Lost,
                Err(_) => Outcome::Failed,
            },
            self.clock.now_millis().saturating_sub(now),
            operation,
        );
        let token = match claimed {
            Ok(token) => token,
            Err(error) => {
                if let Some(token) = self.recover_ambiguous_claim(lifecycle, trial, &error)? {
                    token
                } else if durable_replacement && matches!(error, Error::LeaseLost) {
                    return Ok(StartTrial::ReplacementUnavailable);
                } else {
                    return Err(self.reservation_failure(
                        lifecycle,
                        reservation,
                        Some(record.number),
                        error,
                        durable_replacement,
                        operation,
                    ));
                }
            }
        };
        let mut lease = match LeaseGuard::start(&self.storage, &self.renewals, token, operation) {
            Ok(lease) => lease,
            Err(error) => {
                // This thread still holds the ask's seam scope, so a
                // finalization admission could never be granted here.
                let cleanup = self.fail_unstarted_state_free(
                    lifecycle,
                    token,
                    meta.number,
                    &error,
                    operation,
                );
                return Err(match cleanup {
                    Ok(()) => error,
                    Err(cleanup) => super::coordination::combine_errors(
                        "trial startup failed and durable terminal cleanup failed",
                        &error,
                        &cleanup,
                    ),
                });
            }
        };
        if let Err(error) = self.begin_trial_operation(trial, operation) {
            lease.stop();
            let cleanup =
                self.fail_unstarted_state_free(lifecycle, token, meta.number, &error, operation);
            return Err(match cleanup {
                Ok(()) => error,
                Err(cleanup) => super::coordination::combine_errors(
                    "operation registration failed and durable terminal cleanup failed",
                    &error,
                    &cleanup,
                ),
            });
        }
        self.emit(StudyEvent::TrialStateChanged {
            study: self.id,
            trial,
            number: meta.number,
            worker: self.worker,
            from: TrialState::Waiting,
            to: TrialState::Running,
            operation,
        });
        Ok(StartTrial::Started(TrialCtx::new(
            meta,
            self.config.seed(),
            &self.budget,
            TrialRuntime {
                study: self.id,
                storage: &*self.storage,
                finalization: &self.finalization,
                operation,
                lease: Some(lease),
                sampler: &*self.sampler,
                scheduler: &*self.scheduler,
                view,
                space,
                relative,
                fixed,
                resolved: Assignment::new(),
                policy_memo: BTreeMap::new(),
                recorded: BTreeMap::new(),
                attempt,
                pruned: false,
                paused: false,
                forks: Vec::new(),
                parent_checkpoint,
                parent_step,
                restart: origin.and_then(|origin| origin.restart),
                evaluation: None,
                recipe: None,
                replicate_parents,
                fan: None,
                writes: WriteScope::Full,
            },
        )))
    }

    /// Queues a paused trial to be resumed — the execution of a terminal-path
    /// [`Command::ResumeTrial`](crate::scheduler::Command::ResumeTrial).
    ///
    /// The wake itself (the `Paused -> Running` transition) happens in
    /// [`try_resume`](Study::try_resume) when a worker claims the work, so it is
    /// atomic with picking the trial up; this only records the intent.
    ///
    /// # Idempotent under parallelism (FIX D)
    ///
    /// [`decide_resume`](crate::scheduler::FreezeThaw) is a pure function of the
    /// [`StudyView`], so two workers finishing near-simultaneously can both name
    /// the same best paused trial. The dispatch is therefore idempotent:
    ///
    /// - **[`Paused`](TrialState::Paused)** — the trial is queued, but only if it
    ///   is not queued already, so a doubled command cannot enqueue it twice.
    /// - **[`Running`](TrialState::Running)** — another worker has already woken it
    ///   (`Paused -> Running`) between the pure decision and here. This is a
    ///   benign race, skipped cleanly — not an error — exactly as a lost
    ///   `try_transition` yields `Ok(false)` rather than failing
    ///   [`try_resume`](Study::try_resume)'s
    ///   atomic CAS already guarantees the wake happens exactly once.
    /// - **any other state** (terminal, or still `Waiting`) — the trial was never
    ///   resumable, which is a scheduler *bug* rather than a race, so it is
    ///   refused loudly.
    pub(super) fn resume_command(&self, target: TrialId) -> Result<()> {
        match self.storage.get_trial(target)?.state {
            TrialState::Paused => self.push_resume_deduped(target),
            TrialState::Running => Ok(()),
            other => Err(Error::Scheduler(format!(
                "Command::ResumeTrial({target}) names a trial in {other:?}, not Paused; only a \
                 paused trial can be resumed"
            ))),
        }
    }

    /// Consults the scheduler for a paused trial to wake on a **freed work slot**
    /// and resumes it if one is offered (FIX B) — the slot-driven companion to the
    /// `on_trial_end` resume [`ask`](Study::ask) runs before it would start fresh
    /// work.
    ///
    /// Each offered target came from the scheduler's read of the *paused* trials
    /// in this very view, so a target that is no longer paused by the time it is
    /// enqueued is only a concurrent wake by another worker — skipped silently
    /// (via [`enqueue_resume_if_paused`](Study::enqueue_resume_if_paused)) rather
    /// than refused, since the scheduler did nothing wrong. Whatever is genuinely
    /// still paused is then drained by [`try_resume`](Study::try_resume). Returns
    /// the resumed trial's context, or `Ok(None)` when the scheduler offers
    /// nothing (the default and the common case) or every offer lost its wake.
    fn try_scheduler_resume(&self, view: &StudyView, now: u64) -> Result<Option<TrialCtx<'_>>> {
        for command in self.seam_call(|| self.scheduler.resume_candidates(view))? {
            match command {
                Command::ResumeTrial(target) => self.enqueue_resume_if_paused(target)?,
            }
        }
        self.try_resume(now)
    }

    /// Queues `target` for resume only if it is still [`Paused`](TrialState::Paused),
    /// deduped — the lenient enqueue the slot-driven path (FIX B) uses.
    ///
    /// Unlike [`resume_command`](Study::resume_command) a non-paused target is
    /// never an error here: the slot-driven candidate is read from a live view of
    /// the paused set, so a target that has since been woken or finished is a
    /// benign race, not a scheduler bug.
    pub(super) fn enqueue_resume_if_paused(&self, target: TrialId) -> Result<()> {
        if self.storage.get_trial(target)?.state == TrialState::Paused {
            self.push_resume_deduped(target)?;
        }
        Ok(())
    }

    /// Pushes `target` onto the resume queue unless it is already queued.
    ///
    /// The de-duplication half of the idempotent resume dispatch (FIX D): a trial
    /// named for resume more than once — a doubled command, or two workers'
    /// decisions — is enqueued once, so [`try_resume`](Study::try_resume) never
    /// pops a stale second copy.
    fn push_resume_deduped(&self, target: TrialId) -> Result<()> {
        let mut queue = self.lock_resume_queue()?;
        if !queue.contains(&target) {
            queue.push_back(target);
        }
        Ok(())
    }

    /// Claims one local trial slot, or reports the handle's known budget spent.
    ///
    /// A compare-and-swap rather than a check-then-increment prevents two
    /// threads on this handle from both reaching storage for its known last
    /// slot. The storage lifecycle reservation is the cross-handle authority.
    fn claim_trial_slot(&self) -> bool {
        let Some(limit) = self.budget.max_trials else {
            self.reserved.fetch_add(1, Ordering::SeqCst);
            return true;
        };
        let mut current = self.reserved.load(Ordering::SeqCst);
        loop {
            if current >= limit {
                return false;
            }
            match self.reserved.compare_exchange_weak(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }

    /// Returns a claimed slot to this handle's local budget gate.
    ///
    /// Called only when an [`ask`](Study::ask) that claimed a slot then failed
    /// before starting a trial this handle owns. Releasing does not undo a
    /// durable lifecycle reservation; the backend's created-record count still
    /// decides whether another trial may be created. Saturating at zero keeps
    /// the local accounting balanced if an error path is revisited.
    ///
    /// An unbounded budget still counts (the claim was still made), so the two
    /// stay balanced whether or not `max_trials` is set.
    fn release_trial_slot(&self) {
        let mut current = self.reserved.load(Ordering::SeqCst);
        while current > 0 {
            match self.reserved.compare_exchange_weak(
                current,
                current - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return,
                Err(observed) => current = observed,
            }
        }
    }

    /// Resumes a paused trial from its checkpoint, if one is queued.
    ///
    /// Drains the resume queue (populated by
    /// [`resume_command`](Study::resume_command)), wakes the trial
    /// `Paused -> Running` and returns a context that **replays** its recorded
    /// configuration (so nothing is re-sampled or re-written) and carries the
    /// trial's own latest checkpoint reference for the objective to restore
    /// from. A lost wake — another worker resumed or failed it first, or it is
    /// no longer paused — is skipped, and the next queued resume is tried.
    ///
    /// `Ok(None)` means nothing is waiting to resume, which is the common case;
    /// the caller then creates a fresh trial instead.
    pub(super) fn try_resume(&self, now: u64) -> Result<Option<TrialCtx<'_>>> {
        loop {
            let Some(target) = self.lock_resume_queue()?.pop_front() else {
                return Ok(None);
            };
            let record = match self.storage.get_trial(target) {
                Ok(record) => record,
                Err(error) => {
                    self.lock_resume_queue()?.push_front(target);
                    return Err(error);
                }
            };
            if record.state != TrialState::Paused {
                // Lost the wake (already resumed/failed by someone else); try
                // the next queued resume rather than giving up.
                continue;
            }

            // A resume is a fresh unit of work: the trial's previous span
            // ended when it was paused, and the wake through to the next
            // terminal transition is what this id covers. It is minted before
            // the claim so the backend — which may be another process — sees
            // the same id the events on this side will carry.
            let operation = OperationId::next();
            // Every error below that leaves the trial `Paused` hands the
            // popped target back first, so this handle never drops a resume.
            let Some((lifecycle, token)) = self.claim_resume_target(target, operation, now)? else {
                continue;
            };

            let lease = match LeaseGuard::start(&self.storage, &self.renewals, token, operation) {
                Ok(lease) => lease,
                Err(error) => {
                    let rollback = self.rollback_resumed_claim(lifecycle, target, token, &error);
                    return Err(match rollback {
                        Ok(()) => error,
                        Err(cleanup) => super::coordination::combine_errors(
                            "resume setup failed and rollback cleanup failed",
                            &error,
                            &cleanup,
                        ),
                    });
                }
            };
            let mut ctx = match self.build_resume_ctx(record, lease, operation) {
                Ok(ctx) => ctx,
                Err(error) => {
                    let rollback = self.rollback_resumed_claim(lifecycle, target, token, &error);
                    return Err(match rollback {
                        Ok(()) => error,
                        Err(cleanup) => super::coordination::combine_errors(
                            "resume setup failed and rollback cleanup failed",
                            &error,
                            &cleanup,
                        ),
                    });
                }
            };
            if let Err(error) = self.begin_trial_operation(target, operation) {
                ctx.stop_lease();
                let pause = lifecycle.fenced_mutate(crate::storage::FencedMutationRequest::new(
                    token,
                    FencedMutation::Pause,
                ));
                let queue = self.lock_resume_queue().map(|mut queue| {
                    queue.push_front(target);
                });
                let cleanup = match (pause, queue) {
                    (Ok(()), Ok(())) => Ok(()),
                    (Err(pause), Ok(())) => Err(pause),
                    (Ok(()), Err(queue)) => Err(queue),
                    (Err(pause), Err(queue)) => Err(super::coordination::combine_errors(
                        "resume rollback and queue restoration both failed",
                        &pause,
                        &queue,
                    )),
                };
                return Err(match cleanup {
                    Ok(()) => error,
                    Err(cleanup) => super::coordination::combine_errors(
                        "operation registration failed and resume rollback failed",
                        &error,
                        &cleanup,
                    ),
                });
            }
            self.emit(StudyEvent::TrialStateChanged {
                study: self.id,
                trial: target,
                number: ctx.meta().number,
                worker: self.worker,
                from: TrialState::Paused,
                to: TrialState::Running,
                operation,
            });
            return Ok(Some(ctx));
        }
    }

    /// Claims one queued paused trial, restoring it to the queue when a
    /// backend error leaves it paused and skipping a lost wake.
    fn claim_resume_target(
        &self,
        target: TrialId,
        operation: OperationId,
        now: u64,
    ) -> Result<Option<(&dyn TrialLifecycleStorage, TrialOwnerToken)>> {
        let lifecycle = match self.lifecycle() {
            Ok(lifecycle) => lifecycle,
            Err(error) => {
                self.lock_resume_queue()?.push_front(target);
                return Err(error);
            }
        };
        let claim = ClaimRequest::new(ClaimTarget::new_with_paused(target), self.worker, now)
            .with_operation(operation);
        let token = match lifecycle.claim(claim) {
            Ok(token) => token,
            Err(Error::LeaseLost) => return Ok(None),
            Err(error) => {
                let observation = match lifecycle.observe(target) {
                    Ok(observation) => observation,
                    Err(observe) => {
                        self.lock_resume_queue()?.push_front(target);
                        return Err(observe);
                    }
                };
                if observation.state() == TrialState::Running
                    && observation.owner() == Some(self.worker)
                    && observation.epoch() > 0
                {
                    TrialOwnerToken::new(target, self.worker, observation.epoch())
                } else if observation.state() == TrialState::Paused {
                    self.lock_resume_queue()?.push_front(target);
                    return Err(error);
                } else {
                    return Ok(None);
                }
            }
        };
        Ok(Some((lifecycle, token)))
    }

    /// Returns a claimed resume to `Paused`; if that atomic rollback itself
    /// fails, terminal failure prevents a live owner from becoming permanently
    /// inaccessible. Both rollback failures remain visible to the caller.
    fn rollback_resumed_claim(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        target: TrialId,
        token: TrialOwnerToken,
        cause: &Error,
    ) -> Result<()> {
        match lifecycle.fenced_mutate(crate::storage::FencedMutationRequest::new(
            token,
            FencedMutation::Pause,
        )) {
            Ok(()) => {
                self.lock_resume_queue()?.push_front(target);
                Ok(())
            }
            Err(pause_error) => {
                let terminal = self.finalize_owned(
                    token,
                    TerminalOutcome::Failed(format!("resume setup failed: {cause}")),
                );
                match terminal {
                    Ok(()) => Err(pause_error),
                    Err(terminal_error) => {
                        // Neither write is known to have landed, so keep the
                        // wake rather than drop it: nothing in the runtime
                        // re-queues a `Paused` trial. If the pause landed but
                        // its response was lost, the next `ask` resumes the
                        // trial; if it is still `Running` (or terminal), that
                        // `ask` skips it as no longer `Paused`, and an orphaned
                        // `Running` row is left to stale-lease fail-over.
                        self.lock_resume_queue()?.push_front(target);
                        Err(super::coordination::combine_errors(
                            "resume pause rollback and terminal fallback failed",
                            &pause_error,
                            &terminal_error,
                        ))
                    }
                }
            }
        }
    }

    /// Builds the replay context for a just-woken paused trial.
    ///
    /// The trial's recorded parameters become `fixed` and the context is
    /// read-only over them, so a `suggest` replays the exact recorded value
    /// without a redundant `write_params` (the sampler is not consulted — the
    /// configuration is settled). The trial resumes from its **own** latest
    /// checkpoint reference, exposed through
    /// [`TrialCtx::parent_checkpoint`](crate::objective::TrialCtx::parent_checkpoint).
    fn build_resume_ctx(
        &self,
        record: FrozenTrial,
        lease: LeaseGuard,
        operation: OperationId,
    ) -> Result<TrialCtx<'_>> {
        let target = record.id;
        let view = self.view()?;
        let meta = record.meta(self.config.seed());
        // A resumed retry child keeps its persisted attempt, so the retry
        // policy's bound counts every failure of the lineage, not only those
        // after the latest wake.
        let attempt = self.retry_record(target)?.map_or(0, |retry| retry.attempt);
        let origin = self.checkpoint_origin(target)?;
        let (checkpoint, checkpoint_step) = match origin.latest {
            Some(checkpoint) => (Some(checkpoint.reference), Some(checkpoint.step)),
            None => (None, None),
        };
        Ok(TrialCtx::new(
            meta,
            self.config.seed(),
            &self.budget,
            TrialRuntime {
                study: self.id,
                storage: &*self.storage,
                finalization: &self.finalization,
                operation,
                lease: Some(lease),
                sampler: &*self.sampler,
                scheduler: &*self.scheduler,
                view,
                space: SpaceSchema::new(),
                relative: Assignment::new(),
                // The trial's recorded distributions ride along (evaluated
                // before `record.params` moves the record): a resumed
                // objective that must render a categorical needs the choices
                // its recorded index points into, and the trial's own audit
                // trail is the one honest source.
                recorded: record.distributions.clone(),
                fixed: record.params,
                resolved: Assignment::new(),
                policy_memo: BTreeMap::new(),
                attempt,
                pruned: false,
                paused: false,
                forks: Vec::new(),
                parent_checkpoint: checkpoint,
                parent_step: checkpoint_step,
                restart: None,
                evaluation: None,
                recipe: None,
                replicate_parents: origin.replicates,
                fan: None,
                // A resumed trial is live, not finished: only its *parameters*
                // are settled, and it may still record constraints and
                // checkpoints as it runs.
                writes: WriteScope::ParamsSettled,
            },
        ))
    }
}
