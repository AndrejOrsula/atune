use super::{
    Assignment, BTreeMap, ClaimRequest, ClaimTarget, Clock, Command, Error, FencedMutation,
    FrozenTrial, LeaseGuard, Ordering, PendingReplacement, Queued, RETRY_STATE, ReplacementRestart,
    ReservationOutcome, ReserveAndCreateRequest, Result, RetryRecord, SpaceSchema, StartTrial,
    Study, StudyEvent, StudyView, TerminalOutcome, TrialCtx, TrialId, TrialLifecycleStorage,
    TrialMeta, TrialNumber, TrialOwnerToken, TrialReservation, TrialRuntime, TrialState,
    TrialTemplate, WriteScope,
};
use crate::seed::Stream;
use crate::storage::{FencedMutationRequest, ParamWrite, Scope, StateBlob};
use crate::study::{ForkOrigin, Restart, lineage, runtime};
use crate::telemetry::{Metric, OperationId, Outcome};
use crate::{seed, telemetry};
use std::mem;
use std::result::Result as StdResult;

type PreparedSideState = Option<(Scope, StateBlob)>;
type ParentCheckpoint = (Option<String>, Option<u64>, BTreeMap<u32, (u64, String)>);
type PreparedLineage = (Option<ForkOrigin>, PreparedSideState);

struct TrialStartPlan {
    trial: TrialId,
    template: Option<TrialTemplate>,
    restart: Option<ReplacementRestart>,
}

#[derive(Clone, Copy)]
struct LineageStart {
    is_retry: bool,
    restart: Option<ReplacementRestart>,
    parent: Option<TrialId>,
    parent_step: Option<u64>,
    trial: TrialId,
    number: TrialNumber,
}

struct TrialStartReservation {
    reservation: TrialReservation,
    template: Option<TrialTemplate>,
    attempt: u32,
    retry_of: Option<TrialId>,
    durable_replacement: bool,
    restart: Option<ReplacementRestart>,
}

enum TrialStartAdmission {
    Ready(TrialStartReservation),
    Exhausted,
    ReplacementUnavailable,
}

enum TrialClaim {
    Owned(TrialOwnerToken),
    ReplacementUnavailable,
}

impl TrialClaim {
    fn into_owned(self) -> Option<TrialOwnerToken> {
        match self {
            Self::Owned(token) => Some(token),
            Self::ReplacementUnavailable => None,
        }
    }
}

struct PreparedTrialStart {
    trial: TrialId,
    meta: TrialMeta,
    parent_checkpoint: Option<String>,
    parent_step: Option<u64>,
    replicate_parents: BTreeMap<u32, (u64, String)>,
    origin: Option<ForkOrigin>,
    fixed: Assignment,
    space: SpaceSchema,
    relative: Assignment,
    batch: Vec<ParamWrite>,
    retry_state: PreparedSideState,
    lineage_state: PreparedSideState,
}

#[derive(Clone, Copy)]
struct ReservationContext<'a> {
    lifecycle: &'a dyn TrialLifecycleStorage,
    reservation: TrialReservation,
    durable_replacement: bool,
    operation: OperationId,
}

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
        let (should_start_fresh, ctx) = self.try_pre_sync_work(now)?;
        if let Some(ctx) = ctx {
            return Ok(Some(ctx));
        }
        if !should_start_fresh {
            return Ok(None);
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

        self.start_fresh_trial(now)
    }

    fn try_pre_sync_work(&self, now: u64) -> Result<(bool, Option<TrialCtx<'_>>)> {
        if self.target_reached()? {
            return Ok((false, None));
        }
        // ---- 1a′. a paused trial already queued to resume outranks new work -
        // A resume wakes an *existing* trial from its checkpoint, so it neither
        // claims a fresh `max_trials` slot nor is blocked by a spent one: the
        // trial was counted when it was first created. It does respect the
        // deadline, which is why it sits just below that check. This drains the
        // queue `on_trial_end` populated on a terminal completion.
        if let Some(ctx) = self.try_resume(now)? {
            return Ok((true, Some(ctx)));
        }
        // Outbox-created replacements already consumed their durable record
        // budget, so they must be claimable even when the fresh-trial budget
        // is exactly spent.
        if let Some(ctx) = self.try_replacement(now)? {
            return Ok((true, Some(ctx)));
        }
        Ok((true, None))
    }

    fn start_fresh_trial(&self, now: u64) -> Result<Option<TrialCtx<'_>>> {
        // ---- 2. the single sync of this decision point ---------------------
        // One sync feeds both the maintained fidelity tally and the slot-driven
        // resume decision below.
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
        self.create_claimed_trial(view, now)
    }

    fn create_claimed_trial(&self, view: StudyView, now: u64) -> Result<Option<TrialCtx<'_>>> {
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
    pub(super) fn start_trial(
        &self,
        view: StudyView,
        queued: Option<Queued>,
        pending: Option<PendingReplacement>,
        now: u64,
    ) -> Result<StartTrial<'_>> {
        let lifecycle = self.lifecycle()?;
        // ---- 3. reserve and create the trial atomically -------------------
        // Reserve and create together so storage assigns the contiguous,
        // race-safe trial number under the authoritative budget check.
        // The whole ask is one operation, including the abandonment of a
        // reservation it fails to claim: minting the id here rather than at the
        // emit sites is what makes the trial's start and its terminal
        // transition correlate.
        let operation = OperationId::next();

        let reservation = match self.reserve_start_trial(lifecycle, queued, pending, operation)? {
            Ok(reservation) => reservation,
            Err(outcome) => return Ok(outcome),
        };
        let TrialStartReservation {
            reservation,
            template,
            attempt,
            retry_of,
            durable_replacement,
            restart,
        } = reservation;
        let trial = reservation.trial_id();
        let reservation_context = ReservationContext {
            lifecycle,
            reservation,
            durable_replacement,
            operation,
        };
        let (record, retry_state) =
            self.load_reserved_trial(reservation_context, trial, retry_of, attempt)?;

        let mut prepared = self.prepare_trial_start(
            &view,
            TrialStartPlan {
                trial,
                template,
                restart,
            },
            &record,
            retry_state,
            reservation_context,
        )?;

        let claim = self.claim_trial(
            reservation_context,
            trial,
            prepared.meta.number,
            now,
            mem::take(&mut prepared.batch),
            prepared
                .retry_state
                .take()
                .or_else(|| prepared.lineage_state.take()),
        )?;
        let Some(token) = claim.into_owned() else {
            return Ok(StartTrial::ReplacementUnavailable);
        };
        let lease =
            self.start_owned_trial(lifecycle, token, trial, prepared.meta.number, operation)?;
        Ok(self.finish_started_trial(prepared, attempt, operation, lease, view))
    }

    fn reserve_start_trial(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        queued: Option<Queued>,
        pending: Option<PendingReplacement>,
        operation: OperationId,
    ) -> Result<StdResult<TrialStartReservation, StartTrial<'_>>> {
        let admission = self.reserve_trial(lifecycle, queued, pending, operation)?;
        Ok(match admission {
            TrialStartAdmission::Ready(reservation) => Ok(reservation),
            TrialStartAdmission::Exhausted => Err(StartTrial::BudgetExhausted),
            TrialStartAdmission::ReplacementUnavailable => Err(StartTrial::ReplacementUnavailable),
        })
    }

    fn finish_started_trial(
        &self,
        prepared: PreparedTrialStart,
        attempt: u32,
        operation: OperationId,
        lease: LeaseGuard,
        view: StudyView,
    ) -> StartTrial<'_> {
        let PreparedTrialStart {
            trial,
            meta,
            parent_checkpoint,
            parent_step,
            replicate_parents,
            origin,
            fixed,
            space,
            relative,
            ..
        } = prepared;
        self.emit(StudyEvent::TrialStateChanged {
            study: self.id,
            trial,
            number: meta.number,
            worker: self.worker,
            from: TrialState::Waiting,
            to: TrialState::Running,
            operation,
        });
        StartTrial::Started(TrialCtx::new(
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
        ))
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
    ///
    /// The local claim is released on every path that does not return a started
    /// trial. This only reopens the cheap per-handle gate: the lifecycle backend
    /// remains authoritative and still counts any trial record it durably
    /// created, including a record made terminal after a post-create start
    /// failure.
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

    fn prepare_trial_start(
        &self,
        view: &StudyView,
        plan: TrialStartPlan,
        record: &FrozenTrial,
        retry_state: Option<(Scope, StateBlob)>,
        context: ReservationContext<'_>,
    ) -> Result<PreparedTrialStart> {
        let TrialStartPlan {
            trial,
            template,
            restart,
        } = plan;
        // ---- 4. the trial's seeds, derived from the number -----------------
        // Sampler and objective streams derive from the durable trial number,
        // so parallel asks keep a stable seed assignment.
        // ---- 4. the trial's seeds, derived from the *number* ---------------
        let meta = TrialMeta::new_with_study_seed(trial, record.number, self.config.seed());
        let parent = template.as_ref().and_then(|template| template.parent);
        // A forked child starts from its parent's latest checkpoint reference
        // (`docs/extending/objective-and-executor.md`): resolve it now so the objective (and the subprocess it
        // launches) can restore from it, and keep the *step* it was recorded at
        // so a resuming objective can continue the resource axis rather than
        // restart it at zero (`TrialCtx::parent_step`). Both `None` for an
        // ordinary trial.
        // A fanned parent also hands each replicate its own latest reference.
        let (parent_checkpoint, parent_step, replicate_parents) = self.resolve_parent_checkpoint(
            parent,
            context.lifecycle,
            context.reservation,
            record.number,
            context.durable_replacement,
            context.operation,
        )?;
        // A fork or restart child records its provenance — the donor, the step
        // of the checkpoint it starts from, and any restart mode and seed — in
        // its `atune.lineage` record, written atomically with the claim below.
        // A retry carries its own claim state and is never a fork.
        let (origin, lineage_state) = self.prepare_lineage_state(
            LineageStart {
                is_retry: retry_state.is_some(),
                restart,
                parent,
                parent_step,
                trial,
                number: record.number,
            },
            context,
        )?;
        // ---- 5. infer and sample the relative space ------------------------
        let fixed = template.map_or_else(Assignment::new, |template| template.fixed);
        let (space, relative, batch) =
            self.sample_trial_space(view, &meta, &fixed, record, context)?;
        Ok(PreparedTrialStart {
            trial,
            meta,
            parent_checkpoint,
            parent_step,
            replicate_parents,
            origin,
            fixed,
            space,
            relative,
            batch,
            retry_state,
            lineage_state,
        })
    }

    fn reserve_trial(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        queued: Option<Queued>,
        pending: Option<PendingReplacement>,
        operation: OperationId,
    ) -> Result<TrialStartAdmission> {
        if let Some(pending) = pending {
            let record = self.storage.get_trial(pending.reservation.trial_id())?;
            if record.state != TrialState::Waiting {
                return Ok(TrialStartAdmission::ReplacementUnavailable);
            }
            return Ok(TrialStartAdmission::Ready(TrialStartReservation {
                reservation: pending.reservation,
                template: Some(TrialTemplate {
                    fixed: record.params,
                    parent: record.parent,
                }),
                attempt: pending.attempt,
                retry_of: pending.retry_of,
                durable_replacement: true,
                restart: pending.restart,
            }));
        }
        let (template, attempt, retry_of) = queued.map_or((None, 0, None), |queued| {
            (Some(queued.template), queued.attempt, queued.retry_of)
        });
        let mut request =
            ReserveAndCreateRequest::new(self.id, self.budget.max_trials).with_operation(operation);
        if let Some(template) = template.clone() {
            request = request.with_template(template);
        }
        let reservation = match lifecycle.reserve_and_create_if_budget(request)? {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => return Ok(TrialStartAdmission::Exhausted),
        };
        Ok(TrialStartAdmission::Ready(TrialStartReservation {
            reservation,
            template,
            attempt,
            retry_of,
            durable_replacement: false,
            restart: None,
        }))
    }

    fn load_reserved_trial(
        &self,
        context: ReservationContext<'_>,
        trial: TrialId,
        retry_of: Option<TrialId>,
        attempt: u32,
    ) -> Result<(FrozenTrial, Option<(Scope, StateBlob)>)> {
        let record = self.storage.get_trial(trial).map_err(|error| {
            self.reservation_failure(
                context.lifecycle,
                context.reservation,
                None,
                error,
                context.durable_replacement,
                context.operation,
            )
        })?;
        let retry_of = retry_of.filter(|_| !context.durable_replacement);
        let retry_state = retry_of
            .map(|retry_of| {
                RETRY_STATE.prepare_write(
                    self.storage.as_ref(),
                    self.id,
                    trial,
                    &RetryRecord { attempt, retry_of },
                )
            })
            .transpose()
            .map_err(|error| {
                self.reservation_failure(
                    context.lifecycle,
                    context.reservation,
                    Some(record.number),
                    error,
                    context.durable_replacement,
                    context.operation,
                )
            })?;
        Ok((record, retry_state))
    }

    fn claim_trial(
        &self,
        context: ReservationContext<'_>,
        trial: TrialId,
        number: TrialNumber,
        now: u64,
        batch: Vec<ParamWrite>,
        state: Option<(Scope, StateBlob)>,
    ) -> Result<TrialClaim> {
        // ---- 6/7. parameters, side state, owner and heartbeat are one claim -
        // Parameters, retry/lineage state, ownership, and heartbeat begin in
        // one atomic claim, so no partially prepared trial becomes visible.
        let mut claim = ClaimRequest::new(
            ClaimTarget::Reservation(context.reservation),
            self.worker,
            now,
        )
        .with_operation(context.operation)
        .with_params(batch);
        if let Some((scope, blob)) = state {
            claim = claim.with_state(scope, blob);
        }
        let claimed = context.lifecycle.claim(claim);
        // Study-clock milliseconds, not wall clock: the lease this measures is
        // itself denominated in the study's clock, so a metric on a different
        // time base could not be compared with the grace period it competes
        // against. Under a manual clock it reads zero, which is the honest
        // answer for a clock that did not move.
        record_claim_latency(
            &claimed,
            self.clock.now_millis().saturating_sub(now),
            context.operation,
        );
        match claimed {
            Ok(token) => Ok(TrialClaim::Owned(token)),
            Err(error) => {
                if let Some(token) =
                    self.recover_ambiguous_claim(context.lifecycle, trial, &error)?
                {
                    return Ok(TrialClaim::Owned(token));
                }
                if context.durable_replacement && matches!(error, Error::LeaseLost) {
                    return Ok(TrialClaim::ReplacementUnavailable);
                }
                Err(self.reservation_failure(
                    context.lifecycle,
                    context.reservation,
                    Some(number),
                    error,
                    context.durable_replacement,
                    context.operation,
                ))
            }
        }
    }

    fn start_owned_trial(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        token: TrialOwnerToken,
        trial: TrialId,
        number: TrialNumber,
        operation: OperationId,
    ) -> Result<LeaseGuard> {
        let mut lease = match LeaseGuard::start(&self.storage, &self.renewals, token, operation) {
            Ok(lease) => lease,
            Err(error) => {
                // This thread still holds the ask's seam scope, so a
                // finalization admission could never be granted here.
                let cleanup =
                    self.fail_unstarted_state_free(lifecycle, token, number, &error, operation);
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
                self.fail_unstarted_state_free(lifecycle, token, number, &error, operation);
            return Err(match cleanup {
                Ok(()) => error,
                Err(cleanup) => super::coordination::combine_errors(
                    "operation registration failed and durable terminal cleanup failed",
                    &error,
                    &cleanup,
                ),
            });
        }
        Ok(lease)
    }

    fn prepare_lineage_state(
        &self,
        start: LineageStart,
        context: ReservationContext<'_>,
    ) -> Result<PreparedLineage> {
        let LineageStart {
            is_retry,
            restart,
            parent,
            parent_step,
            trial,
            number,
        } = start;
        if is_retry {
            return Ok((None, None));
        }
        let origin = match (restart, parent) {
            (Some(restart), _) => Some(ForkOrigin::new(
                restart.donor,
                parent_step,
                Some(Restart::new(
                    restart.mode,
                    seed::seed_for(self.config.seed(), number.get(), Stream::Restart),
                )),
            )),
            (None, Some(parent)) => Some(ForkOrigin::new(parent, parent_step, None)),
            (None, None) => None,
        };
        let prepared = origin
            .as_ref()
            .map(|origin| {
                lineage::LINEAGE_STATE.prepare_write(self.storage.as_ref(), self.id, trial, origin)
            })
            .transpose();
        let lineage_state = self.reservation_result(
            context.lifecycle,
            context.reservation,
            Some(number),
            context.durable_replacement,
            context.operation,
            prepared,
        )?;
        Ok((origin, lineage_state))
    }

    fn resolve_parent_checkpoint(
        &self,
        parent: Option<TrialId>,
        lifecycle: &dyn TrialLifecycleStorage,
        reservation: TrialReservation,
        number: TrialNumber,
        durable_replacement: bool,
        operation: OperationId,
    ) -> Result<ParentCheckpoint> {
        let Some(parent) = parent else {
            return Ok((None, None, BTreeMap::new()));
        };
        let origin = self.reservation_result(
            lifecycle,
            reservation,
            Some(number),
            durable_replacement,
            operation,
            self.checkpoint_origin(parent),
        )?;
        Ok(match origin.latest {
            Some(checkpoint) => (
                Some(checkpoint.reference),
                Some(checkpoint.step),
                origin.replicates,
            ),
            None => (None, None, origin.replicates),
        })
    }

    fn sample_trial_space(
        &self,
        view: &StudyView,
        meta: &TrialMeta,
        fixed: &Assignment,
        record: &FrozenTrial,
        context: ReservationContext<'_>,
    ) -> Result<(SpaceSchema, Assignment, Vec<ParamWrite>)> {
        // ---- 5. infer and sample the relative space -----------------------
        // Infer the ask-time space, then apply open-space growth. With no open
        // parameters, growth is a no-op and returns the inferred space unchanged.
        let space = self.reservation_result(
            context.lifecycle,
            context.reservation,
            Some(record.number),
            context.durable_replacement,
            context.operation,
            self.seam_call(|| self.sampler.infer_relative_space(view)),
        )?;
        // The ask-time space with growth applied — a
        // no-op returning `space` untouched for every study without an open
        // parameter.
        let space = self.reservation_result(
            context.lifecycle,
            context.reservation,
            Some(record.number),
            context.durable_replacement,
            context.operation,
            self.widened_space(view, space, context.operation),
        )?;
        let drawn = self.reservation_result(
            context.lifecycle,
            context.reservation,
            Some(record.number),
            context.durable_replacement,
            context.operation,
            self.seam_call(|| self.sampler.sample_relative(view, meta, &space)),
        )?;
        let (relative, batch) =
            self.assign_relative_values(&space, fixed, &drawn, record, context)?;
        Ok((space, relative, batch))
    }

    fn assign_relative_values(
        &self,
        space: &SpaceSchema,
        fixed: &Assignment,
        drawn: &Assignment,
        record: &FrozenTrial,
        context: ReservationContext<'_>,
    ) -> Result<(Assignment, Vec<ParamWrite>)> {
        // A fixed parameter is not sampled, and a single-valued one is
        // assigned rather than sampled — priority steps 2 and 3, applied here
        // so that they hold whatever a sampler chose to return.
        let mut relative = Assignment::new();
        let mut batch = Vec::with_capacity(space.len());
        for spec in space {
            let (name, dist) = (spec.name(), spec.distribution());
            if fixed.contains(name) {
                // Fixed template values are not sampled.
                continue;
            }
            let value = if dist.is_single_valued() {
                // Assign a sole supported value directly; do not ask the
                // sampler to choose from a one-value distribution.
                self.reservation_result(
                    context.lifecycle,
                    context.reservation,
                    Some(record.number),
                    context.durable_replacement,
                    context.operation,
                    runtime::sole_value(dist),
                )?
            } else if let Some(value) = drawn.get(name) {
                *value
            } else {
                // A sampler may omit names from its relative space; suggest
                // resolves those independently when the objective asks.
                // A sampler that bound fewer names than the space declares
                // leaves those to the independent path at suggest time.
                continue;
            };
            if !dist.contains(&value) {
                let error = Error::Sampler(format!(
                    "sampled {value:?} for `{name}`, which is outside {dist:?}"
                ));
                return Err(self.reservation_failure(
                    context.lifecycle,
                    context.reservation,
                    Some(record.number),
                    error,
                    context.durable_replacement,
                    context.operation,
                ));
            }
            relative.insert(name, value);
            batch.push(ParamWrite {
                name: name.to_owned(),
                distribution: dist.clone(),
                value,
            });
        }
        Ok((relative, batch))
    }

    fn reservation_result<T>(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        reservation: TrialReservation,
        number: Option<TrialNumber>,
        durable_replacement: bool,
        operation: OperationId,
        result: Result<T>,
    ) -> Result<T> {
        result.map_err(|error| {
            self.reservation_failure(
                lifecycle,
                reservation,
                number,
                error,
                durable_replacement,
                operation,
            )
        })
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
            return self.resume_claimed(target, record, lifecycle, token, operation);
        }
    }

    fn resume_claimed(
        &self,
        target: TrialId,
        record: FrozenTrial,
        lifecycle: &dyn TrialLifecycleStorage,
        token: TrialOwnerToken,
        operation: OperationId,
    ) -> Result<Option<TrialCtx<'_>>> {
        let lease = LeaseGuard::start(&self.storage, &self.renewals, token, operation)
            .map_err(|error| self.rollback_resume_error(lifecycle, target, token, error))?;
        let mut ctx = match self.build_resume_ctx(record, lease, operation) {
            Ok(ctx) => ctx,
            Err(error) => return Err(self.rollback_resume_error(lifecycle, target, token, error)),
        };
        if let Err(error) = self.begin_trial_operation(target, operation) {
            return Err(
                self.rollback_resume_registration(&mut ctx, lifecycle, target, token, error)
            );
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
        Ok(Some(ctx))
    }

    fn rollback_resume_error(
        &self,
        lifecycle: &dyn TrialLifecycleStorage,
        target: TrialId,
        token: TrialOwnerToken,
        error: Error,
    ) -> Error {
        match self.rollback_resumed_claim(lifecycle, target, token, &error) {
            Ok(()) => error,
            Err(cleanup) => super::coordination::combine_errors(
                "resume setup failed and rollback cleanup failed",
                &error,
                &cleanup,
            ),
        }
    }

    fn rollback_resume_registration(
        &self,
        ctx: &mut TrialCtx<'_>,
        lifecycle: &dyn TrialLifecycleStorage,
        target: TrialId,
        token: TrialOwnerToken,
        error: Error,
    ) -> Error {
        ctx.stop_lease();
        let pause =
            lifecycle.fenced_mutate(FencedMutationRequest::new(token, FencedMutation::Pause));
        let queue = self
            .lock_resume_queue()
            .map(|mut queue| queue.push_front(target));
        let cleanup = combine_resume_cleanup(pause, queue);
        match cleanup {
            Ok(()) => error,
            Err(cleanup) => super::coordination::combine_errors(
                "operation registration failed and resume rollback failed",
                &error,
                &cleanup,
            ),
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
            Err(error) => return self.recover_resume_claim(lifecycle, target, error),
        };
        Ok(Some((lifecycle, token)))
    }

    fn recover_resume_claim<'storage>(
        &self,
        lifecycle: &'storage dyn TrialLifecycleStorage,
        target: TrialId,
        claim_error: Error,
    ) -> Result<Option<(&'storage dyn TrialLifecycleStorage, TrialOwnerToken)>> {
        let observation = match lifecycle.observe(target) {
            Ok(observation) => observation,
            Err(observe_error) => {
                self.lock_resume_queue()?.push_front(target);
                return Err(observe_error);
            }
        };
        if observation.state() == TrialState::Running
            && observation.owner() == Some(self.worker)
            && observation.epoch() > 0
        {
            return Ok(Some((
                lifecycle,
                TrialOwnerToken::new(target, self.worker, observation.epoch()),
            )));
        }
        if observation.state() == TrialState::Paused {
            self.lock_resume_queue()?.push_front(target);
            return Err(claim_error);
        }
        Ok(None)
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
        match lifecycle.fenced_mutate(FencedMutationRequest::new(token, FencedMutation::Pause)) {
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

fn combine_resume_cleanup(pause: Result<()>, queue: Result<()>) -> Result<()> {
    match (pause, queue) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
        (Err(pause), Err(queue)) => Err(super::coordination::combine_errors(
            "resume rollback and queue restoration both failed",
            &pause,
            &queue,
        )),
    }
}

fn record_claim_latency(
    claim: &Result<TrialOwnerToken>,
    elapsed_millis: u64,
    operation: OperationId,
) {
    let outcome = match claim {
        Ok(_) => Outcome::Ok,
        Err(Error::LeaseLost) => Outcome::Lost,
        Err(_) => Outcome::Failed,
    };
    telemetry::record(Metric::ClaimLatency, outcome, elapsed_millis, operation);
}

#[cfg(test)]
mod tests {
    use super::{Study, combine_resume_cleanup};
    use crate::clock::ManualClock;
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::space::Assignment;
    use crate::storage::{
        AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutationRequest,
        FinalizationAcquireRequest, FinalizationObservation, FinalizationToken, LeaseObservation,
        MemStorage, OutboxPage, OutboxPageRequest, ParamWrite, RenewRequest, ReplacementSpec,
        ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage, SyncPage,
        TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
    };
    use crate::study::{Budget, StudyConfig};
    use crate::telemetry::OperationId;
    use crate::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[derive(Clone, Copy)]
    enum ClaimFailure {
        BeforeCommit,
        // Only the journal-backed snapshot test commits first.
        #[cfg(feature = "system")]
        AfterCommit,
    }

    struct ClaimFailureLifecycle<T> {
        inner: Arc<T>,
        claim_failure: ClaimFailure,
        observation: Option<LeaseObservation>,
    }

    impl<T: TrialLifecycleStorage> TrialLifecycleStorage for ClaimFailureLifecycle<T> {
        fn reserve_and_create_if_budget(
            &self,
            request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            TrialLifecycleStorage::reserve_and_create_if_budget(self.inner.as_ref(), request)
        }

        fn abandon(&self, request: AbandonRequest) -> Result<bool> {
            TrialLifecycleStorage::abandon(self.inner.as_ref(), request)
        }

        fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
            self.observation.map_or_else(
                || TrialLifecycleStorage::observe(self.inner.as_ref(), trial),
                Ok,
            )
        }

        fn observe_finalization(&self, study: StudyId) -> Result<FinalizationObservation> {
            TrialLifecycleStorage::observe_finalization(self.inner.as_ref(), study)
        }

        fn acquire_finalization(
            &self,
            request: FinalizationAcquireRequest,
        ) -> Result<FinalizationToken> {
            TrialLifecycleStorage::acquire_finalization(self.inner.as_ref(), request)
        }

        fn renew_finalization(&self, token: FinalizationToken) -> Result<FinalizationObservation> {
            TrialLifecycleStorage::renew_finalization(self.inner.as_ref(), token)
        }

        fn release_finalization(&self, token: FinalizationToken) -> Result<()> {
            TrialLifecycleStorage::release_finalization(self.inner.as_ref(), token)
        }

        fn list_outbox_page(&self, request: OutboxPageRequest) -> Result<OutboxPage> {
            TrialLifecycleStorage::list_outbox_page(self.inner.as_ref(), request)
        }

        fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
            match self.claim_failure {
                // Storage never sees the request.
                ClaimFailure::BeforeCommit => {
                    let _ = request;
                }
                #[cfg(feature = "system")]
                ClaimFailure::AfterCommit => {
                    TrialLifecycleStorage::claim(self.inner.as_ref(), request)?;
                }
            }
            Err(Error::Storage("injected ambiguous claim failure".into()))
        }

        fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
            TrialLifecycleStorage::renew(self.inner.as_ref(), request)
        }

        fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
            TrialLifecycleStorage::fail_stale(self.inner.as_ref(), request)
        }

        fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
            TrialLifecycleStorage::fenced_mutate(self.inner.as_ref(), request)
        }

        fn terminal(&self, request: TerminalRequest) -> Result<()> {
            TrialLifecycleStorage::terminal(self.inner.as_ref(), request)
        }
    }

    impl<T: Storage + TrialLifecycleStorage> Storage for ClaimFailureLifecycle<T> {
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

    /// Claims one selected trial after returning its stored snapshot.
    #[derive(Debug)]
    struct ClaimAfterReadStorage {
        inner: MemStorage,
        claim_after_read: Mutex<Option<TrialId>>,
    }

    impl Storage for ClaimAfterReadStorage {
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
            self.inner.trial_lifecycle()
        }

        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
            self.inner.sync(study, cursor)
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            let record = self.inner.get_trial(trial)?;
            let claim_after_read = {
                let mut target = self.claim_after_read.lock().unwrap();
                if *target == Some(trial) {
                    *target = None;
                    true
                } else {
                    false
                }
            };
            if claim_after_read {
                self.inner
                    .trial_lifecycle()
                    .expect("memory storage lifecycle")
                    .claim(
                        ClaimRequest::new(ClaimTarget::new_with_paused(trial), WorkerId::new(9), 0)
                            .with_operation(OperationId::next()),
                    )?;
            }
            Ok(record)
        }
    }

    fn study(name: &str) -> Study {
        Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(2))
            .create(StudyConfig::new(name))
            .unwrap()
    }

    #[test]
    fn failed_resume_claim_recovers_only_a_matching_live_owner() {
        let owned_study = study("recover-resume-owner");
        let ctx = owned_study.ask().unwrap().expect("fresh trial");
        let target = ctx.meta().id;
        owned_study.tell_paused(ctx).unwrap();
        let lifecycle = owned_study.lifecycle().unwrap();
        let operation = OperationId::next();
        let owner = lifecycle
            .claim(
                ClaimRequest::new(ClaimTarget::new_with_paused(target), owned_study.worker, 0)
                    .with_operation(operation),
            )
            .unwrap();

        let recovered = owned_study
            .recover_resume_claim(
                lifecycle,
                target,
                Error::Storage("ambiguous claim result".into()),
            )
            .unwrap()
            .expect("matching running owner is recovered");
        assert_eq!(recovered.1, owner);

        let paused_study = study("recover-resume-paused");
        let ctx = paused_study.ask().unwrap().expect("fresh trial");
        let paused = ctx.meta().id;
        paused_study.tell_paused(ctx).unwrap();
        let lifecycle = paused_study.lifecycle().unwrap();
        let Err(error) = paused_study.recover_resume_claim(
            lifecycle,
            paused,
            Error::Storage("claim failed".into()),
        ) else {
            panic!("paused claim failure must be returned");
        };
        assert!(matches!(error, Error::Storage(message) if message == "claim failed"));
        assert_eq!(*paused_study.lock_resume_queue().unwrap(), [paused]);

        let other_owner_study = study("recover-resume-other-owner");
        let ctx = other_owner_study.ask().unwrap().expect("fresh trial");
        let other_owned = ctx.meta().id;
        other_owner_study.tell_paused(ctx).unwrap();
        let lifecycle = other_owner_study.lifecycle().unwrap();
        lifecycle
            .claim(
                ClaimRequest::new(
                    ClaimTarget::new_with_paused(other_owned),
                    WorkerId::new(9),
                    0,
                )
                .with_operation(OperationId::next()),
            )
            .unwrap();
        assert!(
            other_owner_study
                .recover_resume_claim(
                    lifecycle,
                    other_owned,
                    Error::Storage("claim failed".into()),
                )
                .unwrap()
                .is_none()
        );

        let completed_study = study("recover-resume-completed");
        let ctx = completed_study.ask().unwrap().expect("fresh trial");
        let completed = ctx.meta().id;
        completed_study.tell(ctx, 1.0.into()).unwrap();
        assert!(
            completed_study
                .recover_resume_claim(
                    completed_study.lifecycle().unwrap(),
                    completed,
                    Error::Storage("claim failed".into()),
                )
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_failed_resume_claim_does_not_recover_an_epoch_zero_observation() {
        let storage = Arc::new(MemStorage::new());
        let study = Study::builder()
            .storage(Arc::<MemStorage>::clone(&storage))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("resume-epoch-zero"))
            .unwrap();
        let ctx = study.ask().unwrap().expect("fresh trial");
        let target = ctx.meta().id;
        let study_id = study.id;
        let worker = study.worker;
        study.tell_paused(ctx).unwrap();
        drop(study);

        let lifecycle = ClaimFailureLifecycle {
            inner: storage,
            claim_failure: ClaimFailure::BeforeCommit,
            observation: Some(LeaseObservation::new(
                target,
                TrialState::Running,
                Some(worker),
                0,
                None,
                0,
            )),
        };
        let study = Study::builder()
            .storage(Arc::new(lifecycle))
            .clock(Arc::new(ManualClock::new(0)))
            .load(study_id)
            .unwrap();
        study.resume_command(target).unwrap();

        assert!(study.try_resume(0).unwrap().is_none());
    }

    // The snapshot this test edits is the journal's, which needs `system`.
    #[cfg(feature = "system")]
    #[test]
    fn a_failed_resume_claim_recovers_the_next_epoch_from_a_snapshot() {
        use crate::storage::JournalStorage;
        use crate::test_support::TempDir;
        use std::fs;

        let directory = TempDir::new("resume-epoch-snapshot");
        let path = directory.join("study.jsonl");
        let storage = Arc::new(JournalStorage::try_new(&path).unwrap());
        let study = Study::builder()
            .storage(Arc::<JournalStorage>::clone(&storage))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("resume-next-epoch"))
            .unwrap();
        let study_id = study.id;
        let ctx = study.ask().unwrap().expect("fresh trial");
        let target = ctx.meta().id;
        study.tell_paused(ctx).unwrap();
        assert_eq!(
            study.storage.get_trial(target).unwrap().state,
            TrialState::Paused
        );
        storage.snapshot().unwrap();
        drop(study);
        drop(storage);

        let snapshot_path = directory.join("study.jsonl.snapshot");
        let mut snapshot: serde_json::Value =
            serde_json::from_slice(&fs::read(&snapshot_path).unwrap()).unwrap();
        let lifecycle = &mut snapshot["state"]["lifecycle"][0];
        assert_eq!(lifecycle["epoch"], 1);
        lifecycle["epoch"] = 0.into();
        fs::write(&snapshot_path, serde_json::to_vec(&snapshot).unwrap()).unwrap();

        let reopened = Arc::new(JournalStorage::try_new(&path).unwrap());
        assert_eq!(
            reopened.get_trial(target).unwrap().state,
            TrialState::Paused
        );
        let lifecycle = ClaimFailureLifecycle {
            inner: Arc::<JournalStorage>::clone(&reopened),
            claim_failure: ClaimFailure::AfterCommit,
            observation: None,
        };
        let study = Study::builder()
            .storage(Arc::new(lifecycle))
            .clock(Arc::new(ManualClock::new(0)))
            .load(study_id)
            .unwrap();
        assert_eq!(
            study.storage.get_trial(target).unwrap().state,
            TrialState::Paused
        );
        study.resume_command(target).unwrap();
        assert_eq!(
            study.storage.get_trial(target).unwrap().state,
            TrialState::Paused
        );
        let resumed = study.try_resume(0).unwrap();
        assert!(
            resumed.is_some(),
            "committed claim is recovered from its next epoch: {:?}",
            reopened
                .trial_lifecycle()
                .expect("journal lifecycle")
                .observe(target)
                .unwrap()
        );

        assert_eq!(resumed.unwrap().meta().id, target);
    }

    #[test]
    fn resume_cleanup_combines_both_failures_and_preserves_single_failures() {
        combine_resume_cleanup(Ok(()), Ok(())).unwrap();

        let pause_error =
            combine_resume_cleanup(Err(Error::Storage("pause failed".into())), Ok(())).unwrap_err();
        assert!(matches!(pause_error, Error::Storage(message) if message == "pause failed"));

        let queue_error =
            combine_resume_cleanup(Ok(()), Err(Error::Storage("queue failed".into()))).unwrap_err();
        assert!(matches!(queue_error, Error::Storage(message) if message == "queue failed"));

        let combined = combine_resume_cleanup(
            Err(Error::Storage("pause failed".into())),
            Err(Error::Storage("queue failed".into())),
        )
        .unwrap_err();
        assert!(matches!(combined, Error::Storage(message)
            if message.contains("pause failed") && message.contains("queue failed")));
    }

    #[test]
    fn fresh_trial_start_failure_restores_queue_and_releases_local_slot() {
        let study = study("fresh-start-cleanup");
        study
            .enqueue(TrialTemplate::new_with_fixed_params(Assignment::new()))
            .unwrap();

        thread::scope(|scope| {
            assert!(
                scope
                    .spawn(|| {
                        let _guard = study.operations.lock().unwrap();
                        panic!("poison the operation map");
                    })
                    .join()
                    .is_err()
            );
        });

        let Err(error) = study.ask() else {
            panic!("poisoned operation map must refuse startup");
        };
        assert!(matches!(error, Error::Storage(_)));
        assert_eq!(study.reserved.load(Ordering::SeqCst), 0);
        assert_eq!(study.queue.lock().unwrap().len(), 1);
        let trial = study.storage.get_trial(TrialId::new(0)).unwrap();
        assert_eq!(trial.state, TrialState::Failed);
    }

    #[test]
    fn poisoned_template_queue_releases_the_claimed_slot() {
        let study = study("fresh-queue-cleanup");
        thread::scope(|scope| {
            assert!(
                scope
                    .spawn(|| {
                        let _guard = study.queue.lock().unwrap();
                        panic!("poison the template queue");
                    })
                    .join()
                    .is_err()
            );
        });

        let Err(error) = study.ask() else {
            panic!("poisoned template queue must refuse startup");
        };
        assert!(matches!(error, Error::Storage(_)));
        assert_eq!(study.reserved.load(Ordering::SeqCst), 0);
        assert_eq!(study.trial_count().unwrap(), 0);
    }

    #[test]
    fn failed_resume_registration_pauses_and_requeues_trial() {
        let study = study("resume-registration-cleanup");
        let ctx = study.ask().unwrap().expect("fresh trial");
        let target = ctx.meta().id;
        study.tell_paused(ctx).unwrap();
        study.resume_command(target).unwrap();

        thread::scope(|scope| {
            assert!(
                scope
                    .spawn(|| {
                        let _guard = study.operations.lock().unwrap();
                        panic!("poison the operation map");
                    })
                    .join()
                    .is_err()
            );
        });

        assert!(matches!(study.try_resume(0), Err(Error::Storage(_))));
        assert_eq!(
            study.storage.get_trial(target).unwrap().state,
            TrialState::Paused
        );
        assert_eq!(*study.lock_resume_queue().unwrap(), [target]);
    }

    #[test]
    fn ask_reports_missing_resume_target_and_keeps_it_queued() {
        let study = study("resume-read-cleanup");
        let missing = TrialId::new(u64::MAX);
        study.lock_resume_queue().unwrap().push_back(missing);

        let Err(error) = study.ask() else {
            panic!("a missing queued resume target must refuse startup");
        };
        assert!(matches!(error, Error::NotFound(message) if message == missing.to_string()));
        assert_eq!(*study.lock_resume_queue().unwrap(), [missing]);
    }

    #[test]
    fn ask_skips_a_stale_resume_and_resumes_the_next_queued_trial() {
        let study = study("resume-stale-wake");
        let completed_ctx = study.ask().unwrap().expect("first trial");
        let completed = completed_ctx.meta().id;
        study.tell(completed_ctx, 1.0.into()).unwrap();

        let paused_ctx = study.ask().unwrap().expect("second trial");
        let paused = paused_ctx.meta().id;
        study.tell_paused(paused_ctx).unwrap();
        study.resume_command(paused).unwrap();
        study.lock_resume_queue().unwrap().push_front(completed);

        let resumed = study.ask().unwrap().expect("next paused trial");
        assert_eq!(resumed.meta().id, paused);
        assert_eq!(
            study.storage.get_trial(paused).unwrap().state,
            TrialState::Running
        );
        assert!(study.lock_resume_queue().unwrap().is_empty());
        study.tell(resumed, 2.0.into()).unwrap();
    }

    #[test]
    fn ask_skips_a_resume_claimed_after_read_and_resumes_the_next_queued_trial() {
        let storage = Arc::new(ClaimAfterReadStorage {
            inner: MemStorage::new(),
            claim_after_read: Mutex::new(None),
        });
        let study_storage: Arc<dyn Storage> = Arc::<ClaimAfterReadStorage>::clone(&storage);
        let study = Study::builder()
            .storage(study_storage)
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(2))
            .create(StudyConfig::new("resume-lost-wake"))
            .unwrap();

        let first_ctx = study.ask().unwrap().expect("first trial");
        let first = first_ctx.meta().id;
        study.tell_paused(first_ctx).unwrap();
        let next_ctx = study.ask().unwrap().expect("second trial");
        let next = next_ctx.meta().id;
        study.tell_paused(next_ctx).unwrap();
        study.resume_command(first).unwrap();
        study.resume_command(next).unwrap();
        *storage.claim_after_read.lock().unwrap() = Some(first);

        let resumed = study.ask().unwrap().expect("next queued resume");
        assert_eq!(resumed.meta().id, next);
        assert_eq!(
            study.storage.get_trial(first).unwrap().state,
            TrialState::Running
        );
        assert_eq!(
            study.storage.get_trial(next).unwrap().state,
            TrialState::Running
        );
        assert!(study.lock_resume_queue().unwrap().is_empty());
        study.tell(resumed, 1.0.into()).unwrap();
    }

    #[test]
    fn ask_starts_durable_retry_without_rewriting_retry_state() {
        let study = study("durable-retry-start");
        let source_ctx = study.ask().unwrap().expect("source trial");
        let source = source_ctx.meta().id;
        study.tell(source_ctx, 1.0.into()).unwrap();

        let lifecycle = study.lifecycle().unwrap();
        let reservation = match lifecycle
            .reserve_and_create_if_budget(
                ReserveAndCreateRequest::new(study.id, Some(2)).with_operation(OperationId::next()),
            )
            .unwrap()
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("durable retry reservation should fit"),
        };
        let spec = ReplacementSpec::new(
            TrialTemplate::new_with_fixed_params(Assignment::new()),
            1,
            Some(source),
        );
        study.queue_replacement(reservation, &spec).unwrap();

        let retry = study.ask().unwrap().expect("reserved retry");
        assert_eq!(retry.meta().id, reservation.trial_id());
        assert_eq!(study.retry_record(reservation.trial_id()).unwrap(), None);
        study.tell(retry, 2.0.into()).unwrap();
    }

    #[test]
    fn pre_sync_resume_still_allows_fresh_trial_start() {
        let study = study("pre-sync-resume-admission");
        let ctx = study.ask().unwrap().expect("fresh trial");
        let target = ctx.meta().id;
        study.tell_paused(ctx).unwrap();
        study.resume_command(target).unwrap();

        let (should_start_fresh, resumed) = study.try_pre_sync_work(0).unwrap();
        assert!(should_start_fresh);
        let resumed = resumed.expect("queued paused trial resumes");
        assert_eq!(resumed.meta().id, target);
        study.tell(resumed, 1.0.into()).unwrap();
    }

    #[test]
    fn pre_sync_replacement_still_allows_fresh_trial_start() {
        let study = study("pre-sync-replacement-admission");
        let source_ctx = study.ask().unwrap().expect("source trial");
        let source = source_ctx.meta().id;
        study.tell(source_ctx, 1.0.into()).unwrap();

        let lifecycle = study.lifecycle().unwrap();
        let reservation = match lifecycle
            .reserve_and_create_if_budget(
                ReserveAndCreateRequest::new(study.id, Some(2)).with_operation(OperationId::next()),
            )
            .unwrap()
        {
            ReservationOutcome::Created(reservation) => reservation,
            ReservationOutcome::Exhausted => panic!("durable retry reservation should fit"),
        };
        let spec = ReplacementSpec::new(
            TrialTemplate::new_with_fixed_params(Assignment::new()),
            1,
            Some(source),
        );
        study.queue_replacement(reservation, &spec).unwrap();

        let (should_start_fresh, replacement) = study.try_pre_sync_work(0).unwrap();
        assert!(should_start_fresh);
        let replacement = replacement.expect("reserved replacement starts");
        assert_eq!(replacement.meta().id, reservation.trial_id());
        study.tell(replacement, 2.0.into()).unwrap();
    }
}
