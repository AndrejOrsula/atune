use super::{
    Assignment, BTreeMap, Error, FinalReport, FrozenTrial, Objective, Outcome, ReevalEntry,
    ReplicateResult, Result, SpaceSchema, Study, StudySnapshot, StudyView, TrialCtx, TrialId,
    TrialRuntime, WriteScope,
};
use crate::id::TrialNumber;
use crate::pareto::{Point, constraint};
use crate::space::Distribution;
use crate::study::estimate::{
    ESTIMATE_STATE, EstimateRecord, EstimateSource, Evaluation, TrialEstimates,
};
use crate::study::{Direction, Recipe};
use crate::telemetry::OperationId;
use crate::trial::Intermediate;
use crate::{pareto, seed_protocol};
use core::{cmp, slice};

/// Largest test-seed replicate count preallocated by one call.
const TEST_SEED_PREALLOC_CAP: usize = 1024;

impl Study {
    // ---------------------------------------------------------- reevaluation

    /// The final re-evaluation stage: re-rank the top configurations on the
    /// held-out **test seeds** ([re-evaluate on held-out
    /// seeds](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)).
    ///
    /// This is the guard against the ICML-2023 failure mode — configurations
    /// that overfit their tuning seeds. After the optimization budget is spent,
    /// it takes the `top_k` completed trials by the canonical constraint-aware
    /// **tune** ranking (feasibility first, then aggregate), re-evaluates each
    /// one's configuration under the protocol's disjoint test seeds, and
    /// reports:
    ///
    /// - the **test-seed-ranked** best (which is *not* necessarily the
    ///   tune-ranked best — that is the whole point), ranked feasibility-first
    ///   on the componentwise worst of the constraints its test replicates
    ///   recorded, then by test value;
    /// - per configuration, its tune value, its test value, and the signed
    ///   [`overfit_gap`](crate::seed_protocol::overfit_gap) between them.
    ///
    /// The test replicates are stored on each re-evaluated trial's fan (readable
    /// through [`trial_fan`](Study::trial_fan)); the trial's sampler-visible
    /// objective — its `values`, and therefore the sampler's observation — is
    /// **left untouched**, so the tune aggregate remains the objective used by
    /// the sampler. Study-owned ranking continues to apply the recorded
    /// constraints first. In other words:
    ///
    /// - **before / without** `reevaluate`: [`best_trial`](Study::best_trial) is
    ///   the canonical constraint-aware tune-ranked best.
    /// - **after** `reevaluate`: [`best_trial`](Study::best_trial) is *still* the
    ///   canonical constraint-aware tune-ranked best; the test-ranked best is
    ///   [`FinalReport::best`], which is the study's honest answer.
    ///
    /// Nothing else changes about a study, and calling it is optional — it runs
    /// only when the caller invokes it, and only if the protocol declares test
    /// seeds.
    ///
    /// # A stored test set is reused
    ///
    /// A candidate whose fan already holds a complete test set from an earlier
    /// call — one replicate per test seed, in index order, each under exactly
    /// the seed the protocol derives now, each with a finite objective vector
    /// of the study's arity, and each with a recorded constraint vector when
    /// the trial declares tune-stage constraints — is ranked from that set
    /// without running the objective again, and its fan is not rewritten. Any
    /// other stored set (missing, partial, failed, or recorded under other
    /// seeds) is discarded and rerun in full, so a resumed study repeats only
    /// the held-out work an interruption lost.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if the study is multi-objective (there is no total
    /// order to rank a test best by) or if the protocol declares no test seeds;
    /// plus anything storage or the objective reports.
    pub fn reevaluate<F>(&self, objective: F, top_k: usize) -> Result<FinalReport>
    where
        F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
    {
        self.reevaluate_with(&objective, top_k)
    }

    /// [`reevaluate`](Study::reevaluate) for an [`Objective`] that is not a
    /// closure (the [`Subprocess`](crate::exec) executor, a boxed trait object).
    ///
    /// # Errors
    ///
    /// As [`reevaluate`](Study::reevaluate).
    pub fn reevaluate_with(&self, objective: &dyn Objective, top_k: usize) -> Result<FinalReport> {
        self.final_stage(objective, top_k, None)
    }

    /// The checkpoint estimand: evaluate each of the `top_k` tune-ranked
    /// trials' **latest checkpoint** under the held-out test seeds, without
    /// training.
    ///
    /// The candidates, test seeds, eligibility gate, ranking, and report are
    /// exactly [`reevaluate`](Study::reevaluate)'s. Each replicate's context
    /// reports [`Evaluation::Checkpoint`] from
    /// [`TrialCtx::evaluation`], carries the trial's latest checkpoint as
    /// [`parent_checkpoint`](TrialCtx::parent_checkpoint) and its step as
    /// [`parent_step`](TrialCtx::parent_step), and `suggest` returns the
    /// trial's recorded configuration; a [`Subprocess`](crate::exec) child
    /// sees `ATUNE_EVALUATE=checkpoint` and `ATUNE_CHECKPOINT`. The objective
    /// loads that checkpoint and evaluates it; it must not train. A trial that
    /// recorded no checkpoint is an ineligible entry (`test_value` NaN) and the
    /// objective does not run for it.
    ///
    /// The replicates are stored in the trial's `atune.estimate` record
    /// ([`StudySnapshot::estimate`]) beside the checkpoint they evaluated; the
    /// trial's values and its fan's test replicates are untouched. A stored
    /// set is reused under the same conditions as
    /// [`reevaluate`](Study::reevaluate)'s, and only when it evaluated the
    /// same checkpoint step and reference; otherwise it is rerun and this
    /// estimand's record replaced.
    ///
    /// # Errors
    ///
    /// As [`reevaluate`](Study::reevaluate).
    pub fn evaluate_checkpoints<F>(&self, objective: F, top_k: usize) -> Result<FinalReport>
    where
        F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
    {
        self.evaluate_checkpoints_with(&objective, top_k)
    }

    /// [`evaluate_checkpoints`](Study::evaluate_checkpoints) for an
    /// [`Objective`] that is not a closure.
    ///
    /// # Errors
    ///
    /// As [`reevaluate`](Study::reevaluate).
    pub fn evaluate_checkpoints_with(
        &self,
        objective: &dyn Objective,
        top_k: usize,
    ) -> Result<FinalReport> {
        self.final_stage(objective, top_k, Some(Evaluation::Checkpoint))
    }

    /// The recipe estimand: train each of the `top_k` tune-ranked trials
    /// afresh **following its recipe** under the held-out test seeds.
    ///
    /// The candidates, test seeds, eligibility gate, ranking, and report are
    /// exactly [`reevaluate`](Study::reevaluate)'s. Each replicate's context
    /// reports [`Evaluation::Recipe`] from [`TrialCtx::evaluation`] and the
    /// trial's [`Recipe`] from [`TrialCtx::recipe`]; `suggest` returns the
    /// recipe's first-segment configuration, the one training starts with,
    /// and there is no parent checkpoint. The objective trains from scratch
    /// and switches configuration at each segment boundary
    /// ([`Recipe::params_at`]). A [`Subprocess`](crate::exec) child sees
    /// `ATUNE_EVALUATE=recipe` and the recipe as compact JSON in
    /// `ATUNE_RECIPE`. The result is reported as measured; it is not assumed
    /// to equal the checkpoint's.
    ///
    /// The replicates are stored in the trial's `atune.estimate` record
    /// beside the recipe's exact JSON; a stored set is reused only for the
    /// same recipe bytes and otherwise rerun, as for
    /// [`evaluate_checkpoints`](Study::evaluate_checkpoints).
    ///
    /// # Errors
    ///
    /// As [`reevaluate`](Study::reevaluate), plus the
    /// [`recipe`](Study::recipe) error ([`Error::Lineage`] or
    /// [`Error::NotFound`]) of any candidate, which fails the whole call before
    /// any objective runs.
    pub fn replay_recipes<F>(&self, objective: F, top_k: usize) -> Result<FinalReport>
    where
        F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
    {
        self.replay_recipes_with(&objective, top_k)
    }

    /// [`replay_recipes`](Study::replay_recipes) for an [`Objective`] that is
    /// not a closure.
    ///
    /// # Errors
    ///
    /// As [`replay_recipes`](Study::replay_recipes).
    pub fn replay_recipes_with(
        &self,
        objective: &dyn Objective,
        top_k: usize,
    ) -> Result<FinalReport> {
        self.final_stage(objective, top_k, Some(Evaluation::Recipe))
    }

    /// The shared final stage: rank the top `top_k` trials by the canonical
    /// tune ranking, estimate each under the test seeds — configuration
    /// re-evaluation for `None`, otherwise the given estimand — and report.
    fn final_stage(
        &self,
        objective: &dyn Objective,
        top_k: usize,
        evaluation: Option<Evaluation>,
    ) -> Result<FinalReport> {
        let [direction] = *self.config.directions() else {
            return Err(Error::Conflict(
                "the test-seed re-evaluation stage ranks a single objective; a multi-objective \
                 study has no total order to pick a test best by"
                    .into(),
            ));
        };
        let test_seeds = self.protocol.test_seeds();
        if test_seeds == 0 {
            return Err(Error::Conflict(
                "the seed protocol declares no test seeds: set with_test_seeds(m) to enable the \
                 re-evaluation stage"
                    .into(),
            ));
        }
        // One re-evaluation call is one caller operation. Carry this genuine
        // operation through each finalized-state write; it is independent of
        // the remote replay id and remains NONE only for recovery paths that
        // have no live caller.
        let operation = OperationId::next();
        let expected = self.config.directions().len();

        // Rank the completed trials by their tune aggregate (their `values`),
        // using the same hydrated, feasibility-first population as
        // `Study::best_trial`/`pareto_front`, then take the top `top_k`.
        // `StudyView` remains the sampler-facing raw API, but a storage read
        // does not carry typed constraint state on its trial records. The
        // snapshot supplies that state once for this whole reporting call.
        let snapshot = self.snapshot()?;
        let view = snapshot.view();
        let mut ranked: Vec<FrozenTrial> = view
            .completed()
            .filter(|trial| trial.single_objective_value().is_some_and(|v| !v.is_nan()))
            .cloned()
            .collect();
        ranked.sort_by(|a, b| canonical_order(a, b, direction));
        ranked.truncate(top_k);

        // Resolve every candidate's replay before any objective runs, so a
        // recipe error fails the call without spending evaluations.
        let plans: Vec<_> = ranked
            .iter()
            .map(|trial| self.replay_plan(&snapshot, trial, evaluation))
            .collect::<Result<_>>()?;

        let mut entries = Vec::with_capacity(ranked.len());
        // Each entry's test-stage constraints: the componentwise worst over
        // its test replicates, exactly as a tune fan aggregates its own.
        let mut test_constraints = Vec::with_capacity(ranked.len());
        for (trial, plan) in ranked.iter().zip(plans) {
            let tune_value = trial
                .single_objective_value()
                .unwrap_or_else(|| direction.worst_value());
            let (replicates, store) =
                self.candidate_replicates(objective, &snapshot, trial, plan, test_seeds);
            let test_value = self.test_value(&replicates, test_seeds, expected)?;

            test_constraints.push(constraint::worst_constraints(
                &replicates
                    .iter()
                    .map(|replicate| replicate.constraints.as_slice())
                    .collect::<Vec<_>>(),
            ));

            // Store fresh replicates; a reused set is already stored exactly.
            if let Some(source) = store {
                self.store_replicates(&snapshot, trial.id, source, replicates, operation)?;
            }

            entries.push(ReevalEntry {
                trial: trial.id,
                number: trial.number,
                tune_value,
                test_value,
                overfit_gap: seed_protocol::overfit_gap(direction, tune_value, test_value),
            });
        }

        let best = test_best(&entries, &test_constraints, direction);
        Ok(FinalReport {
            direction,
            best,
            entries,
        })
    }

    /// The aggregate of a candidate's held-out replicates, or `NaN` when the set
    /// is not eligible evidence.
    ///
    /// Eligibility is a prerequisite for aggregation. A robust aggregate may
    /// trim a bad replicate, but it must never turn a failed, non-finite, or
    /// wrong-arity held-out run into evidence of success. An ineligible
    /// candidate gets the public report's existing `NaN` sentinel instead.
    fn test_value(
        &self,
        replicates: &[ReplicateResult],
        test_seeds: u32,
        expected: usize,
    ) -> Result<f64> {
        if replicates.len() != test_seeds as usize {
            return Ok(f64::NAN);
        }
        let eligible_values: Option<Vec<f64>> = replicates
            .iter()
            .map(|replicate| eligible_first_value(replicate, expected))
            .collect();
        match eligible_values {
            Some(values) => self.protocol.aggregate().apply(&values),
            None => Ok(f64::NAN),
        }
    }

    /// One candidate's test replicates: a stored set when it can be reused,
    /// otherwise a fresh run, which is returned with where it must be stored.
    /// A candidate without a plan (no checkpoint to evaluate) is an ineligible
    /// entry: nothing runs and nothing is stored.
    fn candidate_replicates(
        &self,
        objective: &dyn Objective,
        snapshot: &StudySnapshot,
        trial: &FrozenTrial,
        plan: Option<ReplayPlan>,
        test_seeds: u32,
    ) -> (Vec<ReplicateResult>, Option<Source>) {
        let Some(plan) = plan else {
            return (Vec::new(), None);
        };
        let reused = stored_set(snapshot, trial.id, &plan.source)
            .and_then(|stored| self.reusable_test_set(trial, stored, test_seeds));
        if let Some(replicates) = reused {
            return (replicates, None);
        }
        let replicates = self.eval_test_replicates(
            objective,
            snapshot.view(),
            trial,
            &plan,
            test_seeds,
            OperationId::NONE,
        );
        (replicates, Some(plan.source))
    }

    /// Stores fresh replicates where `source` says: merged into the trial's
    /// fan as its test set (preserving tune), or as this estimand's
    /// `atune.estimate` record, leaving the other estimand's record alone.
    fn store_replicates(
        &self,
        snapshot: &StudySnapshot,
        trial: TrialId,
        source: Source,
        replicates: Vec<ReplicateResult>,
        operation: OperationId,
    ) -> Result<()> {
        match source {
            Source::Configuration => {
                let mut fan = snapshot.trial_fan(trial).cloned().unwrap_or_default();
                fan.test = replicates;
                self.store_finalized_fan(trial, &fan, operation)
            }
            Source::Estimate(evaluation, source) => {
                // Re-read the record rather than trusting the call's
                // snapshot: the other estimand may have finished for this
                // trial while this one's objectives ran.
                let mut estimates = ESTIMATE_STATE
                    .read::<TrialEstimates>(self.storage.as_ref(), self.id, trial)?
                    .unwrap_or_default();
                estimates.set(evaluation, EstimateRecord::new(source, replicates));
                self.store_finalized_estimates(trial, &estimates, operation)
            }
        }
    }

    /// How `trial` is replayed for `evaluation`, or `None` when the
    /// checkpoint estimand has no checkpoint to evaluate.
    fn replay_plan(
        &self,
        snapshot: &StudySnapshot,
        trial: &FrozenTrial,
        evaluation: Option<Evaluation>,
    ) -> Result<Option<ReplayPlan>> {
        let configuration = || ReplayPlan {
            fixed: trial.params.clone(),
            recorded: trial.distributions.clone(),
            parent: None,
            recipe: None,
            source: Source::Configuration,
        };
        let Some(evaluation) = evaluation else {
            return Ok(Some(configuration()));
        };
        match evaluation {
            Evaluation::Checkpoint => {
                let latest = self.checkpoint_origin(trial.id)?.latest;
                Ok(latest.map(|checkpoint| {
                    let step = checkpoint.step;
                    let reference = checkpoint.reference;
                    ReplayPlan {
                        parent: Some((step, reference.clone())),
                        source: Source::Estimate(
                            evaluation,
                            EstimateSource::Checkpoint { step, reference },
                        ),
                        ..configuration()
                    }
                }))
            }
            Evaluation::Recipe => {
                let recipe = snapshot.recipe(trial.id)?;
                let json = recipe.to_compact_json()?;
                // Training starts with the first segment's configuration,
                // under the distributions that trial recorded it with.
                let first = recipe.segments.first();
                let start =
                    first.and_then(|segment| snapshot.view().get(TrialNumber::new(segment.trial)));
                Ok(Some(ReplayPlan {
                    fixed: first
                        .map_or_else(|| trial.params.clone(), |segment| segment.params.clone()),
                    recorded: start.map_or_else(
                        || trial.distributions.clone(),
                        |start| start.distributions.clone(),
                    ),
                    parent: None,
                    recipe: Some(recipe),
                    source: Source::Estimate(evaluation, EstimateSource::Recipe { json }),
                }))
            }
        }
    }

    /// Replaces a terminal trial's `atune.estimate` record through the
    /// finalized-state lifecycle write, like a fan's test replicates.
    fn store_finalized_estimates(
        &self,
        trial: TrialId,
        estimates: &TrialEstimates,
        operation: OperationId,
    ) -> Result<()> {
        self.store_finalized_state(trial, ESTIMATE_STATE, estimates, operation)
    }

    /// The stored test set for `trial`, if it can stand in for a rerun: one
    /// eligible replicate per test seed, in index order, under the seed the
    /// protocol derives now, carrying constraints whenever the trial declares
    /// tune-stage constraints (a set stored before test constraints were
    /// captured lacks them).
    fn reusable_test_set(
        &self,
        trial: &FrozenTrial,
        stored: &[ReplicateResult],
        test_seeds: u32,
    ) -> Option<Vec<ReplicateResult>> {
        let expected = self.config.directions().len();
        let constrained = trial.declared_constraints().is_some();
        let complete = stored.len() == test_seeds as usize
            && stored.iter().zip(0..test_seeds).all(|(replicate, index)| {
                replicate.replicate == index
                    && replicate.seed
                        == self
                            .protocol
                            .test_seed(self.config.seed(), trial.number.get(), index)
                    && replicate.values.len() == expected
                    && replicate.values.iter().all(|value| value.is_finite())
                    && (!constrained || !replicate.constraints.is_empty())
            });
        complete.then(|| stored.to_vec())
    }

    /// Runs the objective as `plan` describes for each test seed, without
    /// touching the (finished, immutable) trial.
    fn eval_test_replicates(
        &self,
        objective: &dyn Objective,
        view: &StudyView,
        trial: &FrozenTrial,
        plan: &ReplayPlan,
        test_seeds: u32,
        operation: OperationId,
    ) -> Vec<ReplicateResult> {
        let expected = self.config.directions().len();
        let meta = trial.meta(self.config.seed());
        let (parent_step, parent_checkpoint) = plan.parent.clone().unzip();
        // One read-only context, replayed under each test seed: `fixed` is the
        // configuration to replay, so `suggest` returns it without ever
        // writing to the immutable trial.
        let mut ctx = TrialCtx::new(
            meta,
            self.config.seed(),
            &self.budget,
            TrialRuntime {
                study: self.id,
                storage: &*self.storage,
                finalization: &self.finalization,
                operation,
                lease: None,
                sampler: &*self.sampler,
                scheduler: &*self.scheduler,
                view: view.clone(),
                space: SpaceSchema::new(),
                relative: Assignment::new(),
                fixed: plan.fixed.clone(),
                resolved: Assignment::new(),
                policy_memo: BTreeMap::new(),
                // The per-trial audit trail: the distribution each replayed
                // value was actually drawn under. Prefilled so
                // `TrialCtx::distribution` can answer during the replay — a
                // categorical's label is unrenderable without its choices, and
                // the record is the one honest source (nothing is invented).
                recorded: plan.recorded.clone(),
                attempt: 0,
                pruned: false,
                paused: false,
                forks: Vec::new(),
                // Every test replicate of the checkpoint estimand starts from
                // the trial-level latest checkpoint, so none is replicate-keyed.
                parent_checkpoint,
                parent_step,
                restart: None,
                evaluation: plan.source.evaluation(),
                recipe: plan.recipe.clone(),
                replicate_parents: BTreeMap::new(),
                fan: None,
                // The trial being replayed is finished, so nothing this context
                // does may reach it (see `WriteScope::FinishedReplay`).
                writes: WriteScope::FinishedReplay,
            },
        );

        let mut replicates = Vec::with_capacity((test_seeds as usize).min(TEST_SEED_PREALLOC_CAP));
        for replicate in 0..test_seeds {
            let seed = self
                .protocol
                .test_seed(self.config.seed(), trial.number.get(), replicate);
            ctx.begin_replicate(replicate, seed, None, None);
            let result = super::optimize::evaluate(objective, &mut ctx);
            let captured = ctx.take_replicate_capture();
            let constraints = ctx.take_replicate_constraints().unwrap_or_default();
            // A failed test replicate has no objective vector to preserve, so
            // record the existing NaN sentinel. Successful outcomes retain
            // their exact vector, including wrong arity and non-finite values;
            // final_stage applies the fail-closed eligibility gate before
            // any robust aggregate can inspect them.
            let values = match result {
                Ok(outcome) => outcome.into_values(),
                Err(_) => vec![f64::NAN; expected.max(1)],
            };
            replicates.push(ReplicateResult {
                replicate,
                seed,
                values,
                intermediates: captured.into_iter().map(Intermediate::from).collect(),
                // Captured per replicate, never written to the finished trial:
                // `record_constraints` routes a fan's values to the replicate.
                constraints,
            });
        }
        replicates
    }
}

/// Where one candidate's final-stage replicates are stored.
enum Source {
    /// The fan's test replicates ([`Study::reevaluate`]).
    Configuration,
    /// One estimand's `atune.estimate` record, against the checkpoint or recipe
    /// it evaluated.
    Estimate(Evaluation, EstimateSource),
}

impl Source {
    /// The estimand the replay context reports.
    const fn evaluation(&self) -> Option<Evaluation> {
        match self {
            Self::Configuration => None,
            Self::Estimate(evaluation, _) => Some(*evaluation),
        }
    }
}

/// How one candidate is replayed under the test seeds.
struct ReplayPlan {
    /// The configuration `suggest` returns.
    fixed: Assignment,
    /// The distributions that configuration was recorded under.
    recorded: BTreeMap<String, Distribution>,
    /// The checkpoint every replicate starts from, as `(step, reference)`.
    parent: Option<(u64, String)>,
    /// The recipe the replay follows.
    recipe: Option<Recipe>,
    /// Where the replicates are stored, and against what.
    source: Source,
}

/// The replicates stored for `source`'s estimand against that same source, if
/// any: the fan's test set, or the estimand's record when it evaluated the
/// same checkpoint or recipe.
fn stored_set<'s>(
    snapshot: &'s StudySnapshot,
    trial: TrialId,
    source: &Source,
) -> Option<&'s [ReplicateResult]> {
    match source {
        Source::Configuration => snapshot.trial_fan(trial).map(|fan| fan.test.as_slice()),
        Source::Estimate(evaluation, source) => snapshot
            .estimate(trial)
            .and_then(|estimates| estimates.get(*evaluation))
            .filter(|record| record.source == *source)
            .map(|record| record.replicates.as_slice()),
    }
}

/// The test-seed-ranked best of `entries`.
///
/// The canonical quality order: feasibility on the test constraints first,
/// then test value. The tune-ranked position breaks remaining ties, so the
/// earlier tune candidate keeps an exact tie.
fn test_best(
    entries: &[ReevalEntry],
    test_constraints: &[Vec<f64>],
    direction: Direction,
) -> Option<TrialNumber> {
    let directions = [direction];
    entries
        .iter()
        .zip(test_constraints)
        .enumerate()
        .filter(|(_, (entry, _))| !entry.test_value.is_nan())
        .min_by(
            |(a_rank, (a, a_constraints)), (b_rank, (b, b_constraints))| {
                pareto::quality_cmp(
                    Point::new(slice::from_ref(&a.test_value), a_constraints),
                    *a_rank as u64,
                    Point::new(slice::from_ref(&b.test_value), b_constraints),
                    *b_rank as u64,
                    &directions,
                )
            },
        )
        .map(|(_, (entry, _))| entry.number)
}

/// Best-first ordering for the single-objective re-evaluation population.
///
/// This delegates the semantic relation to the canonical Pareto layer so
/// declared constraints, feasibility, violation magnitude, objective direction,
/// malformed objectives, and the unconstrained fallback cannot drift from the
/// study ranking helpers. The inputs have already passed the finite,
/// single-objective eligibility filter; the trial number is the deterministic
/// final tie-break when neither point strictly dominates the other.
fn canonical_order(a: &FrozenTrial, b: &FrozenTrial, direction: Direction) -> cmp::Ordering {
    let directions = [direction];
    let a_point = Point::new(
        a.objective_value().unwrap_or(&[]),
        a.declared_constraints().unwrap_or(&[]),
    );
    let b_point = Point::new(
        b.objective_value().unwrap_or(&[]),
        b.declared_constraints().unwrap_or(&[]),
    );
    pareto::quality_cmp(
        a_point,
        a.number.get(),
        b_point,
        b.number.get(),
        &directions,
    )
}

/// The first objective value of a held-out replicate that may count as
/// evidence: the replicate has `expected` values and every one is finite.
fn eligible_first_value(replicate: &ReplicateResult, expected: usize) -> Option<f64> {
    match replicate.values.as_slice() {
        [first, ..] if seed_protocol::is_finite_row(&replicate.values, expected) => Some(*first),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::seed_protocol::ReplicateResult;

    #[test]
    fn an_eligible_replicate_yields_its_first_objective_value() {
        let replicate = ReplicateResult::new(0, 7, vec![1.5, -2.0]);
        assert_eq!(super::eligible_first_value(&replicate, 2), Some(1.5));
    }

    #[test]
    fn a_wrong_arity_replicate_is_not_evidence() {
        for (values, arity) in [(vec![1.5], 2), (vec![1.5, 2.0, 3.0], 2), (Vec::new(), 0)] {
            let replicate = ReplicateResult::new(0, 7, values.clone());
            assert_eq!(
                super::eligible_first_value(&replicate, arity),
                None,
                "{values:?} against arity {arity}"
            );
        }
    }

    #[test]
    fn a_non_finite_replicate_is_not_evidence() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let later = ReplicateResult::new(0, 7, vec![1.5, bad]);
            assert_eq!(super::eligible_first_value(&later, 2), None, "{bad}");
            let first = ReplicateResult::new(0, 7, vec![bad, 1.5]);
            assert_eq!(super::eligible_first_value(&first, 2), None, "{bad}");
        }
    }
}
