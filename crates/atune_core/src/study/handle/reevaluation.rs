use super::{
    Assignment, BTreeMap, Error, FinalReport, FrozenTrial, Objective, Outcome, ReevalEntry,
    ReplicateResult, Result, SpaceSchema, Study, StudyView, TEST_SEED_PREALLOC_CAP, TrialCtx,
    TrialRuntime, WriteScope, evaluate, overfit_gap,
};
use crate::pareto::{Point, quality_cmp, worst_constraints};
use crate::telemetry::OperationId;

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

        let mut entries = Vec::with_capacity(ranked.len());
        // Each entry's test-stage constraints: the componentwise worst over
        // its test replicates, exactly as a tune fan aggregates its own.
        let mut test_constraints = Vec::with_capacity(ranked.len());
        for trial in &ranked {
            let tune_value = trial
                .single_objective_value()
                .unwrap_or(direction.worst_value());
            let stored = snapshot.trial_fan(trial.id);
            let reused =
                stored.and_then(|fan| self.reusable_test_set(trial, &fan.test, test_seeds));
            let fresh = reused.is_none();
            let replicates = reused.unwrap_or_else(|| {
                self.eval_test_replicates(objective, view, trial, test_seeds, OperationId::NONE)
            });
            // Eligibility is a prerequisite for aggregation. A robust
            // aggregate may trim a bad replicate, but it must never turn a
            // failed, non-finite, or wrong-arity held-out run into evidence of
            // success. Keep all rows in the fan below; an ineligible candidate
            // gets the public report's existing NaN sentinel instead.
            let eligible = replicates.len() == test_seeds as usize
                && replicates.iter().all(|replicate| {
                    replicate.values.len() == expected
                        && replicate.values.iter().all(|value| value.is_finite())
                });
            let test_value = if eligible {
                let values = replicates
                    .iter()
                    .map(|replicate| replicate.values[0])
                    .collect::<Vec<_>>();
                self.protocol.aggregate().apply(&values)?
            } else {
                f64::NAN
            };

            test_constraints.push(worst_constraints(
                &replicates
                    .iter()
                    .map(|replicate| replicate.constraints.as_slice())
                    .collect::<Vec<_>>(),
            ));

            // Merge fresh test replicates into the trial's fan (preserving
            // tune); a reused set is already stored exactly.
            if fresh {
                let mut fan = stored.cloned().unwrap_or_default();
                fan.test = replicates;
                self.store_finalized_fan(trial.id, &fan, operation)?;
            }

            entries.push(ReevalEntry {
                trial: trial.id,
                number: trial.number,
                tune_value,
                test_value,
                overfit_gap: overfit_gap(direction, tune_value, test_value),
            });
        }

        // The study best is test-seed-ranked by the canonical quality order:
        // feasibility on the test constraints first, then test value. The
        // tune-ranked position breaks remaining ties, so the earlier tune
        // candidate keeps an exact tie.
        let directions = [direction];
        let best = entries
            .iter()
            .zip(&test_constraints)
            .enumerate()
            .filter(|(_, (entry, _))| !entry.test_value.is_nan())
            .min_by(
                |(a_rank, (a, a_constraints)), (b_rank, (b, b_constraints))| {
                    quality_cmp(
                        Point::new(core::slice::from_ref(&a.test_value), a_constraints),
                        *a_rank as u64,
                        Point::new(core::slice::from_ref(&b.test_value), b_constraints),
                        *b_rank as u64,
                        &directions,
                    )
                },
            )
            .map(|(_, (entry, _))| entry.number);

        Ok(FinalReport {
            direction,
            best,
            entries,
        })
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

    /// Runs the objective under `trial`'s fixed configuration for each test
    /// seed, without touching the (finished, immutable) trial.
    fn eval_test_replicates(
        &self,
        objective: &dyn Objective,
        view: &StudyView,
        trial: &FrozenTrial,
        test_seeds: u32,
        operation: OperationId,
    ) -> Vec<ReplicateResult> {
        let expected = self.config.directions().len();
        let meta = trial.meta(self.config.seed());
        // One read-only context, replayed under each test seed: `fixed` is the
        // trial's recorded configuration, so `suggest` returns it without ever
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
                space: SpaceSchema::empty(),
                relative: Assignment::new(),
                fixed: trial.params.clone(),
                resolved: Assignment::new(),
                policy_memo: BTreeMap::new(),
                // The trial's own per-trial audit trail: the distribution each
                // recorded value was actually drawn under. Prefilled so
                // `TrialCtx::distribution` can answer during the replay — a
                // categorical's label is unrenderable without its choices, and
                // the record is the one honest source (nothing is invented; a
                // 4/4-green live suite went red on exactly this gap when the
                // oniro executors migrated to `suggest_declared`).
                recorded: trial.distributions.clone(),
                attempt: 0,
                pruned: false,
                paused: false,
                forks: Vec::new(),
                parent_checkpoint: None,
                parent_step: None,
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
            let result = evaluate(objective, &mut ctx);
            let captured = ctx.take_replicate_capture();
            let constraints = ctx.take_replicate_constraints().unwrap_or_default();
            // A failed test replicate has no objective vector to preserve, so
            // record the existing NaN sentinel. Successful outcomes retain
            // their exact vector, including wrong arity and non-finite values;
            // reevaluate_with applies the fail-closed eligibility gate before
            // any robust aggregate can inspect them.
            let values = match result {
                Ok(outcome) => outcome.into_values(),
                Err(_) => vec![f64::NAN; expected.max(1)],
            };
            replicates.push(ReplicateResult {
                replicate,
                seed,
                values,
                intermediates: captured,
                // Captured per replicate, never written to the finished trial:
                // `record_constraints` routes a fan's values to the replicate.
                constraints,
            });
        }
        replicates
    }
}

/// Best-first ordering for the single-objective re-evaluation population.
///
/// This delegates the semantic relation to the canonical Pareto layer so
/// declared constraints, feasibility, violation magnitude, objective direction,
/// malformed objectives, and the unconstrained fallback cannot drift from the
/// study ranking helpers. The inputs have already passed the finite,
/// single-objective eligibility filter; the trial number is the deterministic
/// final tie-break when neither point strictly dominates the other.
fn canonical_order(
    a: &FrozenTrial,
    b: &FrozenTrial,
    direction: crate::study::Direction,
) -> core::cmp::Ordering {
    let directions = [direction];
    let a_point = Point::new(
        a.objective_value().unwrap_or(&[]),
        a.declared_constraints().unwrap_or(&[]),
    );
    let b_point = Point::new(
        b.objective_value().unwrap_or(&[]),
        b.declared_constraints().unwrap_or(&[]),
    );
    quality_cmp(
        a_point,
        a.number.get(),
        b_point,
        b.number.get(),
        &directions,
    )
}
