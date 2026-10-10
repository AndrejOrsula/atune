use super::{
    BTreeMap, CONSTRAINT_STATE, Error, FAN_STATE, FencedMutation, FinalizedStateRequest,
    FrozenTrial, MAX_CONSECUTIVE_LOST_RACES, Objective, Outcome, ReplicateFan, ReplicateResult,
    Result, Study, StudyEvent, TrialConstraints, TrialCtx, TrialId, aggregate_columns, evaluate,
    worst_constraints,
};
use crate::telemetry::OperationId;
use std::sync::atomic::{AtomicBool, Ordering};

impl Study {
    /// The per-seed replicate fan of a multi-seed trial, if it has one.
    ///
    /// `Ok(None)` for a single-seed trial before optional re-evaluation (no fan
    /// was stored). The fan carries both the tune replicates the sampler's
    /// objective aggregates over and — if the final
    /// [`reevaluate`](Study::reevaluate) stage has run — the disjoint test
    /// replicates. A fan-free study may therefore have a test-only fan after
    /// re-evaluation.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if a same-version fan violates the producer's row
    /// shape; [`Error::Storage`] if the blob cannot be decoded or the backend
    /// faults.
    pub fn trial_fan(&self, trial: TrialId) -> Result<Option<ReplicateFan>> {
        FAN_STATE
            .read(self.storage.as_ref(), self.id, trial)?
            .map(|fan: ReplicateFan| {
                fan.validate_for_study(self.config.directions().len())?;
                Ok(fan)
            })
            .transpose()
    }

    /// A trial's snapshot with its per-seed fan attached.
    ///
    /// [`get_trial`](crate::storage::Storage::get_trial) leaves
    /// [`FrozenTrial::replicates`](crate::trial::FrozenTrial::replicates) empty —
    /// storage is fan-agnostic and the sampler never needs it — so this reader
    /// fills it from the trial's fan blob for a caller that *does* want the
    /// per-seed sub-results (a report, a dashboard, the Wilcoxon pruner). It
    /// carries the **tune** replicates; the test replicates stay in
    /// [`trial_fan`](Study::trial_fan).
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the trial does not exist; [`Error::Storage`] on a
    /// backend fault.
    pub fn trial_with_fan(&self, trial: TrialId) -> Result<FrozenTrial> {
        let mut frozen = self.storage.get_trial(trial)?;
        if let Some(fan) = self.trial_fan(trial)? {
            frozen.replicates = fan.tune;
        }
        Ok(frozen)
    }

    /// Runs trials until the budget is spent.
    ///
    /// A convenience loop over ask/tell and nothing more — anything it can do,
    /// a caller can do by
    /// hand with [`ask`](Study::ask) and [`tell`](Study::tell).
    ///
    /// Sequential by default. With
    /// [`parallelism(n)`](crate::study::StudyBuilder::parallelism) and `n > 1`
    /// the trials run
    /// on [`std::thread::scope`], which needs the `system` feature; with
    /// `n == 1` the code path contains **no thread spawn at all**, which is
    /// what keeps `optimize` usable on `wasm32-unknown-unknown`.
    ///
    /// # What stops the loop
    ///
    /// | Condition | Result |
    /// |---|---|
    /// | budget spent | `Ok(())` |
    /// | [`Error::SpaceExhausted`] from the sampler | `Ok(())` — a grid search ends this way |
    /// | a failing objective | the trial is recorded `Failed` (and maybe retried); the loop continues |
    /// | a panicking objective | as a failure, when it can be caught — see below |
    /// | a storage or sampler fault | `Err(..)`, after the trial in flight is recorded |
    ///
    /// # Panics in the objective
    ///
    /// With the `system` feature the objective is run inside
    /// [`std::panic::catch_unwind`] and a panic is recorded as a failed trial,
    /// so one bad configuration cannot poison the study. **Two cases cannot be
    /// caught and are documented rather than papered over**: a build without
    /// the `system` feature (there is no `catch_unwind` on the wasm path), and
    /// a profile compiled with `panic = "abort"`. In both, a panicking
    /// objective takes the process down and the trial is left `Running` for a
    /// later fail-over.
    ///
    /// # Determinism
    ///
    /// [Trial-number-indexed
    /// determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
    /// — trial *n* gets the same parameters however many workers ran
    /// — holds for a **stateless sampler with an empty template queue**. Both
    /// [`enqueue`](Study::enqueue) and a non-zero
    /// [`RetryPolicy`](crate::study::RetryPolicy) make the
    /// number-to-template mapping order-dependent, because *when* a template is
    /// queued is itself thread-scheduling dependent; such a study is
    /// **replayable** rather than **pre-determined**. Under `parallelism(1)`
    /// the mapping is fixed in both cases.
    ///
    /// # Errors
    ///
    /// The first error any worker reports; the other workers finish the trial
    /// they hold first and then stop, rather than running out the remaining
    /// budget. [`Error::Conflict`] if `parallelism > 1` was requested from a
    /// build without the `system` feature.
    pub fn optimize<F>(&self, objective: F) -> Result<()>
    where
        F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
    {
        self.optimize_with(&objective)
    }

    /// [`optimize`](Study::optimize) for an [`Objective`] that is not a closure.
    ///
    /// The general entry point, and the one both forms share: a hand-written
    /// `impl Objective`, a boxed trait object, an objective chosen at run time.
    /// [`optimize`](Study::optimize) exists alongside it purely so that a
    /// closure needs no type annotation — a bound of `impl Objective` gives the
    /// compiler nothing to infer a closure's argument type from, whereas a
    /// function-trait bound does.
    ///
    /// # Errors
    ///
    /// As [`optimize`](Study::optimize).
    pub fn optimize_with(&self, objective: &dyn Objective) -> Result<()> {
        // One run is one operation from the outside: the pair of events that
        // brackets it shares an id, so a consumer can measure the run without
        // matching on timestamps.
        let operation = OperationId::next();
        self.emit(StudyEvent::OptimizationStarted {
            study: self.id,
            worker: self.worker,
            parallelism: self.parallelism,
            operation,
        });
        let result = if self.parallelism <= 1 {
            self.run_worker(objective, None)
        } else {
            #[cfg(feature = "system")]
            {
                self.optimize_scoped(objective)
            }
            #[cfg(not(feature = "system"))]
            {
                Err(Error::Conflict(format!(
                    "parallelism({}) needs threads, which this build does not have: enable the `system` feature or use parallelism(1)",
                    self.parallelism
                )))
            }
        };
        // A terminal call that raced an in-flight seam callback may have
        // committed a state-free outbox without becoming its drainer. All
        // parallel workers have left their callbacks by this point, so one
        // final recovery pass closes that deferred handoff before optimize
        // reports success.
        let recovery = self.recover_finalizations();
        let result = match (result, recovery) {
            (Ok(()), Ok(())) => Ok(()),
            (Ok(()), Err(error)) | (Err(error), _) => Err(error),
        };
        self.emit(StudyEvent::OptimizationFinished {
            study: self.id,
            worker: self.worker,
            succeeded: result.is_ok(),
            operation,
        });
        result
    }

    /// `optimize` on scoped threads.
    ///
    /// Scoped rather than detached so the objective may borrow: no `'static`
    /// bound is imposed on user code.
    ///
    /// The workers share a stop flag. Any worker about to return an error sets
    /// it, and every worker checks it before asking for its next trial — so a
    /// fatal backend fault costs at most one further trial per worker instead of
    /// the whole remaining budget. For the RL workload that is hours rather
    /// than seconds of wasted compute.
    #[cfg(feature = "system")]
    fn optimize_scoped(&self, objective: &dyn Objective) -> Result<()> {
        let mut first_error = None;
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..self.parallelism)
                .map(|_| {
                    let stop = &stop;
                    scope.spawn(move || self.run_worker(objective, Some(stop)))
                })
                .collect();
            for handle in handles {
                let outcome = handle.join().unwrap_or_else(|_| {
                    // A worker that unwound past `catch_unwind` is a fault like
                    // any other: the survivors must not keep spending.
                    stop.store(true, Ordering::SeqCst);
                    Err(Error::Storage(
                        "a worker thread panicked outside the objective".into(),
                    ))
                });
                if let Err(err) = outcome
                    && first_error.is_none()
                {
                    first_error = Some(err);
                }
            }
        });
        first_error.map_or(Ok(()), Err)
    }

    /// One worker's loop: ask, evaluate, tell, repeat.
    ///
    /// `stop` is the shared cancellation flag of a parallel run (`None` for the
    /// sequential path, which has nobody to coordinate with). It is checked
    /// before each `ask` and set by this worker on the way out of an error, so
    /// the promise on [`optimize`](Study::optimize) — "the other workers finish
    /// the trial they hold first" — is true rather than aspirational.
    fn run_worker(&self, objective: &dyn Objective, stop: Option<&AtomicBool>) -> Result<()> {
        let result = self.worker_loop(objective, stop);
        if result.is_err()
            && let Some(stop) = stop
        {
            stop.store(true, Ordering::SeqCst);
        }
        result
    }

    /// The loop itself; [`run_worker`](Study::run_worker) wraps it to publish
    /// the stop flag on every exit path.
    fn worker_loop(&self, objective: &dyn Objective, stop: Option<&AtomicBool>) -> Result<()> {
        let mut lost = 0_u32;
        loop {
            if stop.is_some_and(|stop| stop.load(Ordering::SeqCst)) {
                // Another worker has failed. This one holds nothing (the trial
                // it held finished on the previous iteration), so it stops
                // without claiming a further slot.
                return Ok(());
            }
            match self.ask() {
                Ok(Some(ctx)) => {
                    lost = 0;
                    self.run_trial(objective, ctx)?;
                }
                // The budget is spent, or an exhaustive sampler has handed out
                // every point. Both are how a study ends, not how it fails.
                Ok(None) | Err(Error::SpaceExhausted) => return Ok(()),
                // Finalization callbacks reject seam admission immediately so
                // a callback may join a worker that touches this handle. This
                // branch retries only the pre-objective ask boundary; any
                // already-running objective still follows its normal terminal
                // result path and is never replayed here.
                Err(Error::Backpressure(_)) => std::thread::yield_now(),
                Err(err) if err.is_retryable() => {
                    lost += 1;
                    if lost > MAX_CONSECUTIVE_LOST_RACES {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Evaluates one trial and tells the result.
    ///
    /// The **context** decides whether the trial was pruned or paused, not the
    /// objective's return value: a scheduler's
    /// [`Decision::Prune`](crate::scheduler::Decision::Prune) /
    /// [`Decision::Pause`](crate::scheduler::Decision::Pause) is recorded on
    /// the context by [`TrialCtx::report`], and an objective that discards that
    /// call's `Result` — `let _ = ctx.report(step, &[loss]);`, a common shape in
    /// a training loop — would otherwise run to completion and be told as
    /// `Complete` with a value the scheduler had already refused. Asking the
    /// context first is what makes the decision authoritative for both shapes,
    /// and it is what ASHA relies on.
    ///
    /// [`Fork`](crate::scheduler::Decision::Fork) requests do **not** stop the
    /// trial (they spawn a sibling), so they are drained off the context and
    /// materialized into child trials *after* this trial is told, whatever its
    /// own fate.
    fn run_trial(&self, objective: &dyn Objective, mut ctx: TrialCtx<'_>) -> Result<()> {
        if self.protocol.fans() {
            return self.run_fan(objective, ctx);
        }
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let result = evaluate(objective, &mut ctx);
        // Tell the trial its own terminal (or paused) state first.
        if ctx.is_pruned() {
            self.tell_pruned(ctx)?;
        } else if ctx.is_paused() {
            self.tell_paused(ctx)?;
        } else {
            match result {
                Ok(outcome) => {
                    let expected = self.config.directions().len();
                    if outcome.len() == expected {
                        self.tell(ctx, outcome)?;
                    } else {
                        // A shape mismatch is the objective's mistake, so it
                        // fails that trial rather than the study.
                        let message = format!(
                            "objective returned {} value(s) for a study with {expected} direction(s)",
                            outcome.len()
                        );
                        self.fail(ctx, &message, trial, attempt)?;
                    }
                }
                Err(err) if err.is_pruned() => self.tell_pruned(ctx)?,
                Err(err) if err.is_paused() => self.tell_paused(ctx)?,
                Err(err) => {
                    let message = err.to_string();
                    self.fail(ctx, &message, trial, attempt)?;
                }
            }
        }

        Ok(())
    }

    /// Evaluates one trial as a **fan of `k` replicates** under a
    /// [`SeedProtocol`](crate::seed_protocol::SeedProtocol).
    ///
    /// The configuration was sampled once, at ask time; this runs the objective
    /// `k` times over it, each under replicate *j*'s seed (the objective reads
    /// it through
    /// [`TrialCtx::replicate_seed`](crate::objective::TrialCtx::replicate_seed)),
    /// collects the `k` per-seed values, stores them as the trial's fan, and
    /// tells the [`Aggregate`](crate::seed_protocol::Aggregate) as the trial's
    /// objective — the one number the sampler ranks. The determinism guarantee holds
    /// exactly as for a single-seed study: the params are a pure function of
    /// `(study_seed, number, space)` and the replicate seeds are deterministic,
    /// so trial *n*'s fan is reproducible however many workers ran.
    ///
    /// # Constraints are aggregated too, and conservatively
    ///
    /// An objective that calls
    /// [`record_constraints`](crate::objective::TrialCtx::record_constraints)
    /// calls it once per replicate. Each replicate's vector is kept on its
    /// [`ReplicateResult::constraints`](crate::seed_protocol::ReplicateResult::constraints)
    /// — the analogue of keeping its per-seed objective values — and the trial's
    /// own vector is their componentwise **worst**
    /// ([`worst_constraints`]), because a configuration is feasible only if it is
    /// feasible under **every** seed. Storing the last replicate's values instead
    /// would rank a configuration that violated on two seeds out of three as
    /// feasible.
    ///
    /// # Rung-synchronous fans
    ///
    /// With [`fan_sync_steps`](crate::study::StudyBuilder::fan_sync_steps) the
    /// replicates run in segments instead ([`run_synced_fan`](Self::run_synced_fan)).
    fn run_fan(&self, objective: &dyn Objective, mut ctx: TrialCtx<'_>) -> Result<()> {
        if !self.fan_sync.is_empty() {
            return self.run_synced_fan(objective, ctx);
        }
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let number = ctx.meta().number.get();
        let expected = self.config.directions().len();
        let k = self.protocol.effective_tune_seeds();

        // Env-steps consumed across the replicates run so far. Every replicate
        // adds its highest reported step the moment its capture is taken, so
        // this is correct on *every* exit path — success, and the fail/prune
        // early-returns that a fan can take mid-way (a diverged RL replicate is
        // normal).
        let mut consumed: u64 = 0;
        let mut replicates = Vec::with_capacity(k);
        for replicate in 0..k {
            let index = u32::try_from(replicate).unwrap_or(u32::MAX);
            let seed = self.protocol.tune_seed(self.config.seed(), number, index);
            ctx.begin_replicate(index, seed, None, None);
            let result = evaluate(objective, &mut ctx);
            let captured = ctx.take_replicate_capture();
            let recorded = ctx.take_replicate_constraints();
            consumed =
                consumed.saturating_add(captured.iter().map(|(step, _)| *step).max().unwrap_or(0));
            match result {
                Ok(outcome) if outcome.len() == expected => {
                    replicates.push(ReplicateResult {
                        replicate: index,
                        seed,
                        values: outcome.into_values(),
                        intermediates: captured,
                        constraints: recorded.unwrap_or_default(),
                    });
                }
                Ok(outcome) => {
                    let message = format!(
                        "objective returned {} value(s) for a study with {expected} direction(s) \
                         (replicate {index})",
                        outcome.len()
                    );
                    Self::charge_fan_fidelity(&ctx, consumed, expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
                // A replicate that signals a prune cuts the whole fan short.
                // Persist an empty-valued consumption marker first: fidelity
                // accounting reads the step, while `FrozenTrial` deliberately
                // does not treat an empty report as an objective value.
                Err(err) if err.is_pruned() => {
                    if let Err(error) = Self::charge_pruned_fan_fidelity(&ctx, consumed) {
                        let message = format!("could not persist pruned fan fidelity: {error}");
                        return self.fail(ctx, &message, trial, attempt);
                    }
                    return self.tell_pruned(ctx);
                }
                Err(err) => {
                    let message = format!("replicate {index}: {err}");
                    Self::charge_fan_fidelity(&ctx, consumed, expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
            }
        }

        self.conclude_fan(ctx, &replicates, consumed, None, None)
    }

    /// Runs a multi-seed fan in segments that end at each
    /// [fan sync step](crate::study::StudyBuilder::fan_sync_steps).
    ///
    /// Every unfinished replicate runs until its first report at or past the
    /// segment's sync step, where it yields; the scheduler then receives the
    /// aggregate of each aligned step the segment completed, exactly as a
    /// sequential fan delivers them at its end. A prune or pause there ends
    /// the fan without running any replicate further. After the last sync step
    /// the remaining replicates run to completion and the fan concludes like a
    /// sequential one. A later segment starts each replicate from the latest
    /// checkpoint it recorded, falling back to where the trial started.
    ///
    /// A fan cut short at a sync step stores no fan and no constraint
    /// aggregate, as a sequential fan pruned mid-replicate does: there is no
    /// complete replicate set to aggregate.
    fn run_synced_fan(&self, objective: &dyn Objective, mut ctx: TrialCtx<'_>) -> Result<()> {
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let number = ctx.meta().number.get();
        let expected = self.config.directions().len();
        let k = self.protocol.effective_tune_seeds();

        let mut lanes: Vec<SyncLane> = (0..k)
            .map(|replicate| {
                let index = u32::try_from(replicate).unwrap_or(u32::MAX);
                SyncLane::new(
                    index,
                    self.protocol.tune_seed(self.config.seed(), number, index),
                )
            })
            .collect();
        let consumed = |lanes: &[SyncLane]| {
            lanes
                .iter()
                .fold(0_u64, |total, lane| total.saturating_add(lane.consumed))
        };
        let mut reported_through = None;
        let mut last_aligned = None;
        let boundaries = self.fan_sync.iter().copied().map(Some).chain([None]);
        for boundary in boundaries {
            let mut exit = None;
            for lane in lanes.iter_mut().filter(|lane| lane.values.is_none()) {
                exit = lane.run_segment(objective, &mut ctx, boundary, expected);
                if exit.is_some() {
                    break;
                }
            }
            match exit {
                Some(LaneExit::Pruned) => {
                    if let Err(error) = Self::charge_pruned_fan_fidelity(&ctx, consumed(&lanes)) {
                        let message = format!("could not persist pruned fan fidelity: {error}");
                        return self.fail(ctx, &message, trial, attempt);
                    }
                    return self.tell_pruned(ctx);
                }
                Some(LaneExit::Failed(message)) => {
                    Self::charge_fan_fidelity(&ctx, consumed(&lanes), expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
                None => {}
            }
            let Some(through) = boundary else {
                break;
            };
            let rows: Vec<ReplicateResult> = lanes.iter().map(SyncLane::progress).collect();
            match self.report_aligned_fan(&mut ctx, &rows, reported_through, Some(through)) {
                Ok(Some(aggregate)) => last_aligned = Some(aggregate),
                Ok(None) => {}
                Err(err) => {
                    let message = err.to_string();
                    Self::charge_fan_fidelity(&ctx, consumed(&lanes), expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
            }
            reported_through = Some(through);
            if ctx.is_pruned() || ctx.is_paused() {
                if lanes.iter().any(|lane| lane.values.is_none()) {
                    return self.stop_synced_fan(
                        ctx,
                        consumed(&lanes),
                        last_aligned,
                        trial,
                        attempt,
                    );
                }
                break;
            }
        }

        let consumed = consumed(&lanes);
        let replicates: Vec<ReplicateResult> = lanes.into_iter().map(SyncLane::finish).collect();
        self.conclude_fan(ctx, &replicates, consumed, reported_through, last_aligned)
    }

    /// Ends a rung-synchronous fan the scheduler pruned or paused at a sync
    /// step while some replicates were unfinished.
    fn stop_synced_fan(
        &self,
        ctx: TrialCtx<'_>,
        consumed: u64,
        last_aligned: Option<Vec<f64>>,
        trial: TrialId,
        attempt: u32,
    ) -> Result<()> {
        if ctx.is_paused() {
            return self.tell_paused(ctx);
        }
        // The last aligned aggregate is the pruned fan's objective, recorded at
        // its consumed fidelity as a sequential pruned fan records it.
        let charged = match last_aligned {
            Some(values) if consumed > 0 => ctx.fenced_mutate(FencedMutation::Report {
                step: consumed,
                values,
            }),
            _ => Self::charge_pruned_fan_fidelity(&ctx, consumed),
        };
        if let Err(error) = charged {
            let message = format!("could not persist pruned fan fidelity: {error}");
            return self.fail(ctx, &message, trial, attempt);
        }
        self.tell_pruned(ctx)
    }

    /// Aggregates, persists, and tells a fan whose every replicate finished.
    ///
    /// Steps up to `reported_through` were already handed to the scheduler,
    /// and `prior_aligned` is the last aggregate among them.
    fn conclude_fan(
        &self,
        mut ctx: TrialCtx<'_>,
        replicates: &[ReplicateResult],
        consumed: u64,
        reported_through: Option<u64>,
        prior_aligned: Option<Vec<f64>>,
    ) -> Result<()> {
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let expected = self.config.directions().len();
        // Aggregate per objective dimension, then persist the fan and tell.
        let rows: Vec<Vec<f64>> = replicates.iter().map(|r| r.values.clone()).collect();
        let aggregate = match aggregate_columns(&rows, self.protocol.aggregate()) {
            Ok(values) => values,
            Err(err) => {
                let message = err.to_string();
                Self::charge_fan_fidelity(&ctx, consumed, expected);
                return self.fail(ctx, &message, trial, attempt);
            }
        };
        // A synced fan the scheduler stopped at its last sync step has no
        // further aggregate to hand it.
        let reported = if ctx.is_pruned() || ctx.is_paused() {
            Ok(None)
        } else {
            self.report_aligned_fan(&mut ctx, replicates, reported_through, None)
        };
        let last_aligned = match reported {
            Ok(last) => last.or(prior_aligned),
            Err(err) => {
                let message = err.to_string();
                Self::charge_fan_fidelity(&ctx, consumed, expected);
                return self.fail(ctx, &message, trial, attempt);
            }
        };
        // Record the fan's total consumed fidelity as one trial-level
        // intermediate so a `max_fidelity_units` budget — an env-step cap, the
        // first-class RL knob (`docs/extending/objective-and-executor.md`) — counts all `k` replicates. Per-replicate
        // reports live on the fan blob and never reach storage, so without this
        // a fanned study's fidelity budget is a silent no-op (a `k`-fan actually
        // burns `k`× the steps). Guarded by `> 0` so a fan that reported no
        // intermediate steps records nothing.
        if !ctx.is_paused()
            && consumed > 0
            && let Err(err) = ctx.fenced_mutate(FencedMutation::Report {
                step: consumed,
                values: if ctx.is_pruned() {
                    last_aligned.unwrap_or_else(|| aggregate.clone())
                } else {
                    aggregate.clone()
                },
            })
        {
            let message = err.to_string();
            return self.fail(ctx, &message, trial, attempt);
        }
        // The fan's constraint aggregate, written **before** the tell — `finish`
        // reads the trial's constraint blob to fill `FrozenTrial::constraints`
        // for `after_trial`, so a sampler that ranks feasibility-first must find
        // the aggregate already there.
        // No `charge_fan_fidelity` on this path — the report above already
        // recorded the fan's consumed steps, and charging twice would overwrite
        // that intermediate with the `NaN` marker.
        if let Err(err) = Self::store_fan_constraints(&ctx, replicates) {
            let message = err.to_string();
            return self.fail(ctx, &message, trial, attempt);
        }
        if let Err(err) = Self::store_live_fan(&ctx, &ReplicateFan::from_tune(replicates.to_vec()))
        {
            let message = err.to_string();
            return self.fail(ctx, &message, trial, attempt);
        }
        if ctx.is_pruned() {
            return self.tell_pruned(ctx);
        }
        if ctx.is_paused() {
            return self.tell_paused(ctx);
        }
        self.tell(ctx, aggregate.into())
    }

    /// Aggregates only resource steps reported by every fan replicate, in
    /// sorted step order, and applies each scheduler decision to the whole fan.
    ///
    /// Only steps after `after` and up to `through` are aggregated and
    /// checked for alignment; `None` leaves that side open.
    fn report_aligned_fan(
        &self,
        ctx: &mut TrialCtx<'_>,
        replicates: &[ReplicateResult],
        after: Option<u64>,
        through: Option<u64>,
    ) -> Result<Option<Vec<f64>>> {
        let in_window = |step: u64| {
            after.is_none_or(|after| step > after) && through.is_none_or(|through| step <= through)
        };
        let expected_values = self.config.directions().len();
        let mut rows = Vec::with_capacity(replicates.len());
        for replicate in replicates {
            let mut row = BTreeMap::new();
            for (step, values) in &replicate.intermediates {
                if values.len() != expected_values || values.iter().any(|value| !value.is_finite())
                {
                    return Err(Error::Conflict(format!(
                        "fan replicate {} reported invalid objective values at step {step}",
                        replicate.replicate
                    )));
                }
                if in_window(*step) {
                    row.insert(*step, values.as_slice());
                }
            }
            rows.push(row);
        }
        let Some(first) = rows.first() else {
            return Ok(None);
        };
        let aligned_steps = first.keys().copied().collect::<Vec<_>>();
        if rows
            .iter()
            .skip(1)
            .any(|row| row.keys().copied().ne(aligned_steps.iter().copied()))
        {
            return Err(Error::Conflict(
                "fan replicates must report the same resource steps".into(),
            ));
        }
        let mut last_aggregate = None;
        for step in aligned_steps {
            let values = rows
                .iter()
                .map(|row| {
                    row.get(&step).map(|values| values.to_vec()).ok_or_else(|| {
                        Error::Conflict("fan alignment changed during aggregation".into())
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let aggregate = aggregate_columns(&values, self.protocol.aggregate())?;
            last_aggregate = Some(aggregate.clone());
            match ctx.report_fan_aggregate(step, &aggregate) {
                Ok(()) => {}
                Err(error) if error.is_pruned() || error.is_paused() => break,
                Err(error) => return Err(error),
            }
        }
        Ok(last_aggregate)
    }

    /// Writes a fanned trial's constraint values: the componentwise **worst**
    /// over its replicates ([`worst_constraints`]).
    ///
    /// A no-op when no replicate recorded anything, so an unconstrained fanned
    /// study writes no constraint state — exactly like an unconstrained
    /// single-seed one.
    fn store_fan_constraints(ctx: &TrialCtx<'_>, replicates: &[ReplicateResult]) -> Result<()> {
        let per_replicate: Vec<&[f64]> = replicates
            .iter()
            .map(|replicate| replicate.constraints.as_slice())
            .collect();
        let worst = worst_constraints(&per_replicate);
        if worst.is_empty() {
            return Ok(());
        }
        if worst.iter().any(|value| !value.is_finite()) {
            return Err(Error::Conflict(
                "fan replicates recorded different constraint dimensions".into(),
            ));
        }
        let arity = u32::try_from(worst.len()).map_err(|_| Error::OutOfRange {
            param: "constraints".into(),
            detail: "constraint vector has more than u32::MAX dimensions".into(),
        })?;
        let constraints = TrialConstraints::new(worst);
        let (scope, blob) = ctx.prepare_trial_state(CONSTRAINT_STATE, &constraints)?;
        ctx.fenced_mutate(FencedMutation::PutConstraints { scope, blob, arity })
    }

    /// Charges a *failing* fan's consumed env-steps to the fidelity budget.
    ///
    /// A fanned trial's per-replicate reports never reach storage, so a fan
    /// that ends `Failed` mid-way would otherwise contribute nothing to
    /// [`max_fidelity_units`](crate::study::Budget) even though its replicates
    /// ran — inconsistent with the single-seed path, where a failed trial's
    /// reports are already durable. This records the consumed steps as one
    /// trial-level intermediate (best-effort: a storage fault here must not
    /// mask the real failure that is about to be recorded). It is safe only for
    /// the `Failed` path, where `objective_value` ignores intermediates; a
    /// `Pruned` fan must not use it (it would adopt the marker as its value).
    fn charge_fan_fidelity(ctx: &TrialCtx<'_>, consumed: u64, expected: usize) {
        if consumed > 0 {
            let marker = vec![f64::NAN; expected.max(1)];
            let _ = ctx.fenced_mutate(FencedMutation::Report {
                step: consumed,
                values: marker,
            });
        }
    }

    /// Charges a fan that was pruned before a complete aggregate existed.
    ///
    /// Empty report values cannot be a valid study objective (every study has
    /// at least one direction), so the step is an unambiguous durable fidelity
    /// marker. [`FrozenTrial::objective_value`](crate::trial::FrozenTrial::objective_value)
    /// ignores it and keeps the cut-short fan objective-less.
    fn charge_pruned_fan_fidelity(ctx: &TrialCtx<'_>, consumed: u64) -> Result<()> {
        if consumed > 0 {
            ctx.fenced_mutate(FencedMutation::Report {
                step: consumed,
                values: Vec::new(),
            })?;
        }
        Ok(())
    }

    /// Persists a live trial's replicate fan under its owner/epoch fence.
    fn store_live_fan(ctx: &TrialCtx<'_>, fan: &ReplicateFan) -> Result<()> {
        let (scope, blob) = ctx.prepare_trial_state(FAN_STATE, fan)?;
        ctx.fenced_mutate(FencedMutation::PutState { scope, blob })
    }

    /// Persists a finished trial's held-out replicate fan on its own scope.
    ///
    /// This is the frozen-trait-respecting home for the per-seed sub-results:
    /// the [`Storage`] trait has no method to write them onto the trial record,
    /// so they ride [`put_state`](Storage::put_state) on the independent
    /// [`fan_scope`]. A state write is legal on a
    /// finished trial (it is not a trial mutation), which is what lets the
    /// re-evaluation stage attach test replicates after the trial is
    /// `Complete`.
    pub(super) fn store_finalized_fan(
        &self,
        trial: TrialId,
        fan: &ReplicateFan,
        operation: OperationId,
    ) -> Result<()> {
        let (scope, blob) = FAN_STATE.prepare_write(self.storage.as_ref(), self.id, trial, fan)?;
        self.lifecycle()?.put_finalized_state_with_operation(
            FinalizedStateRequest::new(trial, scope, blob),
            operation,
        )
    }
}

/// One replicate's state across the segments of a rung-synchronous fan.
struct SyncLane {
    /// The replicate's index in the fan.
    index: u32,
    /// The seed every segment of this replicate runs under.
    seed: u64,
    /// Every report so far, keyed by step; a re-reported step keeps the
    /// latest value.
    intermediates: BTreeMap<u64, Vec<f64>>,
    /// The constraint values the replicate last recorded.
    constraints: Option<Vec<f64>>,
    /// The latest checkpoint the replicate recorded, where its next segment
    /// starts.
    resume: Option<(u64, String)>,
    /// The objective values once the replicate has finished.
    values: Option<Vec<f64>>,
    /// The highest step the replicate reported.
    consumed: u64,
}

/// A replicate segment that ends the whole fan.
enum LaneExit {
    /// The objective signalled a prune.
    Pruned,
    /// The objective failed or returned the wrong arity; the message says how.
    Failed(String),
}

impl SyncLane {
    /// A replicate that has not run yet.
    const fn new(index: u32, seed: u64) -> Self {
        Self {
            index,
            seed,
            intermediates: BTreeMap::new(),
            constraints: None,
            resume: None,
            values: None,
            consumed: 0,
        }
    }

    /// Runs one segment of this replicate, up to `boundary` or to completion,
    /// and folds what it reported into the lane.
    ///
    /// `Some` when the segment ends the whole fan.
    fn run_segment(
        &mut self,
        objective: &dyn Objective,
        ctx: &mut TrialCtx<'_>,
        boundary: Option<u64>,
        expected: usize,
    ) -> Option<LaneExit> {
        ctx.begin_replicate(self.index, self.seed, self.resume.clone(), boundary);
        let result = evaluate(objective, ctx);
        let captured = ctx.take_replicate_capture();
        let recorded = ctx.take_replicate_constraints();
        let (yielded, checkpoint) = ctx.take_replicate_progress();
        let highest = captured.iter().map(|(step, _)| *step).max().unwrap_or(0);
        self.consumed = self.consumed.max(highest);
        self.intermediates.extend(captured);
        if recorded.is_some() {
            self.constraints = recorded;
        }
        if checkpoint.is_some() {
            self.resume = checkpoint;
        }
        match result {
            Ok(outcome) if outcome.len() == expected => {
                self.values = Some(outcome.into_values());
                None
            }
            Ok(outcome) => Some(LaneExit::Failed(format!(
                "objective returned {} value(s) for a study with {expected} direction(s) \
                 (replicate {})",
                outcome.len(),
                self.index
            ))),
            // Yielding at the sync step is the expected end of a segment.
            Err(err) if yielded && err.is_paused() => None,
            Err(err) if err.is_pruned() => Some(LaneExit::Pruned),
            Err(err) => Some(LaneExit::Failed(format!("replicate {}: {err}", self.index))),
        }
    }

    /// The reports so far, as a result row for window aggregation.
    fn progress(&self) -> ReplicateResult {
        ReplicateResult {
            replicate: self.index,
            seed: self.seed,
            values: self.values.clone().unwrap_or_default(),
            intermediates: self
                .intermediates
                .iter()
                .map(|(step, values)| (*step, values.clone()))
                .collect(),
            constraints: self.constraints.clone().unwrap_or_default(),
        }
    }

    /// The finished replicate's result.
    fn finish(self) -> ReplicateResult {
        ReplicateResult {
            replicate: self.index,
            seed: self.seed,
            values: self.values.unwrap_or_default(),
            intermediates: self.intermediates.into_iter().collect(),
            constraints: self.constraints.unwrap_or_default(),
        }
    }
}
