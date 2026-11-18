use super::{
    BTreeMap, CONSTRAINT_STATE, Error, FAN_STATE, FencedMutation, FrozenTrial, Objective,
    ReplicateFan, ReplicateResult, Result, Study, TrialConstraints, TrialCtx, TrialId,
};
use crate::pareto::constraint;
use crate::seed_protocol;
use crate::telemetry::OperationId;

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
    pub(super) fn run_fan(&self, objective: &dyn Objective, mut ctx: TrialCtx<'_>) -> Result<()> {
        if !self.fan_sync.is_empty() {
            return self.run_synced_fan(objective, ctx);
        }
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let number = ctx.meta().number.get();
        let expected = self.config.directions().len();
        let k = self.protocol.effective_tune_seeds();
        let base = match self.fork_base(trial) {
            Ok(base) => base,
            Err(error) => {
                let message = format!("could not read the fan's fidelity charge base: {error}");
                return self.fail(ctx, &message, trial, attempt);
            }
        };

        // Where each replicate run so far started and the highest step it
        // reported, taken the moment its capture is, so the charge is correct
        // on *every* exit path — success, and the fail/prune early-returns
        // that a fan can take mid-way (a diverged RL replicate is normal).
        let mut runs = Vec::with_capacity(k);
        let consumed = |runs: &[(u64, u64)]| fan_fidelity(base, runs.iter().copied());
        let mut replicates = Vec::with_capacity(k);
        for replicate in 0..k {
            let index = u32::try_from(replicate).unwrap_or(u32::MAX);
            let seed = self.protocol.tune_seed(self.config.seed(), number, index);
            ctx.begin_replicate(index, seed, None, None);
            let start = ctx.parent_step().unwrap_or(0);
            let result = super::optimize::evaluate(objective, &mut ctx);
            let captured = ctx.take_replicate_capture();
            let recorded = ctx.take_replicate_constraints();
            let highest = captured.iter().map(|(step, _)| *step).max().unwrap_or(0);
            runs.push((start, highest));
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
                    Self::charge_fan_fidelity(&ctx, consumed(&runs), expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
                // A replicate that signals a prune cuts the whole fan short.
                // Persist an empty-valued consumption marker first: fidelity
                // accounting reads the step, while `FrozenTrial` deliberately
                // does not treat an empty report as an objective value.
                Err(err) if err.is_pruned() => {
                    if let Err(error) = Self::charge_pruned_fan_fidelity(&ctx, consumed(&runs)) {
                        let message = format!("could not persist pruned fan fidelity: {error}");
                        return self.fail(ctx, &message, trial, attempt);
                    }
                    return self.tell_pruned(ctx);
                }
                Err(err) => {
                    let message = format!("replicate {index}: {err}");
                    Self::charge_fan_fidelity(&ctx, consumed(&runs), expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
            }
        }

        self.conclude_fan(ctx, &replicates, consumed(&runs), None, None)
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
    fn run_synced_fan(&self, objective: &dyn Objective, ctx: TrialCtx<'_>) -> Result<()> {
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let base = match self.fork_base(trial) {
            Ok(base) => base,
            Err(error) => {
                let message = format!("could not read the fan's fidelity charge base: {error}");
                return self.fail(ctx, &message, trial, attempt);
            }
        };
        self.run_synced_fan_from_base(objective, ctx, base, trial, attempt)
    }

    /// Runs the synchronized fan after resolving its fidelity charge base.
    fn run_synced_fan_from_base(
        &self,
        objective: &dyn Objective,
        mut ctx: TrialCtx<'_>,
        base: u64,
        trial: TrialId,
        attempt: u32,
    ) -> Result<()> {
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
            fan_fidelity(
                base,
                lanes
                    .iter()
                    .filter_map(|lane| lane.start.map(|start| (start, lane.consumed))),
            )
        };
        let mut reported_through = None;
        let mut last_aligned = None;
        let boundaries = self.fan_sync.iter().copied().map(Some).chain([None]);
        for boundary in boundaries {
            let exit = run_synced_boundary(objective, &mut ctx, &mut lanes, boundary, expected);
            if let Some(exit) = exit {
                return self.finish_synced_lane_exit(
                    ctx,
                    exit,
                    consumed(&lanes),
                    expected,
                    trial,
                    attempt,
                );
            }
            let Some(through) = boundary else {
                break;
            };
            match self.report_synced_boundary(&mut ctx, &lanes, reported_through, through) {
                Ok(aggregate) => last_aligned = aggregate.or(last_aligned),
                Err(err) => {
                    let message = err.to_string();
                    Self::charge_fan_fidelity(&ctx, consumed(&lanes), expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
            }
            reported_through = Some(through);
            match synced_scheduler_action(&ctx, &lanes) {
                SyncedSchedulerAction::Continue => {}
                SyncedSchedulerAction::Stop => {
                    return self.stop_synced_fan(
                        ctx,
                        consumed(&lanes),
                        last_aligned,
                        trial,
                        attempt,
                    );
                }
                SyncedSchedulerAction::End => break,
            }
        }

        let consumed = consumed(&lanes);
        let replicates: Vec<ReplicateResult> = lanes.into_iter().map(SyncLane::finish).collect();
        self.conclude_fan(ctx, &replicates, consumed, reported_through, last_aligned)
    }

    /// Persists a terminal lane exit and ends the fan.
    fn finish_synced_lane_exit(
        &self,
        ctx: TrialCtx<'_>,
        exit: LaneExit,
        consumed: u64,
        expected: usize,
        trial: TrialId,
        attempt: u32,
    ) -> Result<()> {
        match exit {
            LaneExit::Pruned => {
                if let Err(error) = Self::charge_pruned_fan_fidelity(&ctx, consumed) {
                    let message = format!("could not persist pruned fan fidelity: {error}");
                    self.fail(ctx, &message, trial, attempt)
                } else {
                    self.tell_pruned(ctx)
                }
            }
            LaneExit::Failed(message) => {
                Self::charge_fan_fidelity(&ctx, consumed, expected);
                self.fail(ctx, &message, trial, attempt)
            }
        }
    }

    /// Reports the aligned aggregate at one sync boundary.
    fn report_synced_boundary(
        &self,
        ctx: &mut TrialCtx<'_>,
        lanes: &[SyncLane],
        reported_through: Option<u64>,
        through: u64,
    ) -> Result<Option<Vec<f64>>> {
        let rows: Vec<ReplicateResult> = lanes.iter().map(SyncLane::progress).collect();
        self.report_aligned_fan(ctx, &rows, reported_through, Some(through))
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
        let aggregate = match seed_protocol::aggregate_columns(&rows, self.protocol.aggregate()) {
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
        if let Err(err) =
            Self::store_live_fan(&ctx, &ReplicateFan::new_with_tune(replicates.to_vec()))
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
        let aligned_steps: Vec<_> = first.keys().copied().collect();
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
            let values: Vec<_> = rows
                .iter()
                .map(|row| {
                    row.get(&step).map(|values| values.to_vec()).ok_or_else(|| {
                        Error::Conflict("fan alignment changed during aggregation".into())
                    })
                })
                .collect::<Result<_>>()?;
            let aggregate = seed_protocol::aggregate_columns(&values, self.protocol.aggregate())?;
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
        let worst = constraint::worst_constraints(&per_replicate);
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
        self.store_finalized_state(trial, FAN_STATE, fan, operation)
    }
}

/// The step a fan's fidelity marker is written at, `0` when its replicates
/// trained nothing.
///
/// The ledger charges a trial its highest reported step less its charge base
/// `base`, the lineage fork step ([`charge_base`](crate::study::ledger::charge_base)),
/// so the marker is `base` plus every replicate's work: each `(start, highest)`
/// run counts from where it started, or from `base` when it resumed past it,
/// so a resumed fan is charged for its runs before the pause too. A forked
/// replicate that started below `base`, because its parent's replicates
/// checkpointed at different steps, is charged exactly on its first run and
/// that gap too little after a resume, which no longer knows where it began.
fn fan_fidelity(base: u64, runs: impl IntoIterator<Item = (u64, u64)>) -> u64 {
    let work = runs.into_iter().fold(0_u64, |work, (start, highest)| {
        work.saturating_add(highest.max(start).saturating_sub(start.min(base)))
    });
    if work == 0 {
        0
    } else {
        base.saturating_add(work)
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
    /// Where the replicate's first segment started, once it has run.
    start: Option<u64>,
}

/// A replicate segment that ends the whole fan.
enum LaneExit {
    /// The objective signalled a prune.
    Pruned,
    /// The objective failed or returned the wrong arity; the message says how.
    Failed(String),
}

/// The scheduler action at a synchronized fan boundary.
enum SyncedSchedulerAction {
    Continue,
    Stop,
    End,
}

/// Runs unfinished lanes in order until each yields or one ends the fan.
fn run_synced_boundary(
    objective: &dyn Objective,
    ctx: &mut TrialCtx<'_>,
    lanes: &mut [SyncLane],
    boundary: Option<u64>,
    expected: usize,
) -> Option<LaneExit> {
    let unfinished = lanes.iter_mut().filter(|lane| lane.values.is_none());
    for lane in unfinished {
        if let Some(exit) = lane.run_segment(objective, ctx, boundary, expected) {
            return Some(exit);
        }
    }
    None
}

/// Whether any replicate remains unfinished at a scheduler decision.
fn has_unfinished_synced_lane(lanes: &[SyncLane]) -> bool {
    lanes.iter().any(|lane| lane.values.is_none())
}

/// Resolves whether the fan continues, stops early, or has no lanes left.
fn synced_scheduler_action(ctx: &TrialCtx<'_>, lanes: &[SyncLane]) -> SyncedSchedulerAction {
    if ctx.is_pruned() || ctx.is_paused() {
        if has_unfinished_synced_lane(lanes) {
            SyncedSchedulerAction::Stop
        } else {
            SyncedSchedulerAction::End
        }
    } else {
        SyncedSchedulerAction::Continue
    }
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
            start: None,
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
        if self.start.is_none() {
            self.start = Some(ctx.parent_step().unwrap_or(0));
        }
        let result = super::optimize::evaluate(objective, ctx);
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
