use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialNumber};
use crate::pareto::Point;
use crate::space::SpaceSchema;
use crate::storage::Cursor;
use crate::trial::{FrozenTrial, TrialDelta, TrialState};
use serde::{Deserialize, Serialize};

use super::IncumbentPoint;
use super::trials::Trials;

/// A consistent, incrementally maintained view of a study.
///
/// One storage sync per decision point, incremental afterwards: the study loop
/// calls [`Storage::sync`](crate::storage::Storage::sync) once, folds the
/// deltas in with [`apply`](StudyView::apply), and hands the result to the
/// sampler and the scheduler. That is what removes Optuna's per-suggest
/// chattiness and its N+1 re-reads by construction.
///
/// # Visibility rules (architecture invariants, not preferences)
///
/// - [`visible`](StudyView::visible) — what a **sampler** may learn from:
///   `Complete` and `Pruned` trials. **Failed trials are invisible.** Their
///   records survive (with parameters and error text) but a crashed run must
///   not teach the sampler that its parameters were bad.
/// - [`running`](StudyView::running) — `Running` *and* `Paused` trials.
///   Pending-trial awareness is a loop-level guarantee, so constant-liar and
///   qEI-style repulsion work for every sampler, not just the ones that
///   remembered to ask.
/// - Iteration is **always by trial number**, so two workers folding the same
///   deltas in a different order still see the same sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyView {
    study: StudyId,
    directions: Vec<Direction>,
    space: Option<SpaceSchema>,
    /// Keyed by trial number: within one study the number is a stable
    /// bijection with the id, and it is the order everything must iterate in.
    trials: Trials,
    cursor: Cursor,
}

impl StudyView {
    /// An empty view positioned at [`Cursor::BEGIN`].
    #[must_use]
    pub fn new(study: StudyId, directions: Vec<Direction>, space: Option<SpaceSchema>) -> Self {
        Self {
            study,
            directions,
            space,
            trials: Trials::default(),
            cursor: Cursor::BEGIN,
        }
    }

    /// The study this view belongs to.
    #[must_use]
    pub const fn study(&self) -> StudyId {
        self.study
    }

    /// The objective directions.
    #[must_use]
    pub fn directions(&self) -> &[Direction] {
        &self.directions
    }

    /// The statically declared search space, if the study has one.
    #[must_use]
    pub const fn space(&self) -> Option<&SpaceSchema> {
        self.space.as_ref()
    }

    /// The position this view has folded up to.
    #[must_use]
    pub const fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// Every trial the view knows about, ordered by trial number.
    pub fn all(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.trials.values()
    }

    /// The number of known trials.
    #[must_use]
    pub fn len(&self) -> usize {
        self.trials.len()
    }

    /// `true` if no trial is known yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trials.is_empty()
    }

    /// The trial with this number, if the view has it.
    #[must_use]
    pub fn get(&self, number: TrialNumber) -> Option<&FrozenTrial> {
        self.trials.get(number)
    }

    /// How many finished trials are numbered at or below `number`, in
    /// `O(log n)`: what lets the growth replay notice a late finish below its
    /// watermark without rescanning the view.
    pub(crate) fn finished_through(&self, number: TrialNumber) -> usize {
        self.trials.finished_through(number)
    }

    /// The trials numbered above `number`, ordered by trial number.
    pub(crate) fn after(&self, number: TrialNumber) -> impl Iterator<Item = &FrozenTrial> {
        self.trials.values_after(number)
    }

    /// The trials a **sampler** may learn from: `Complete` and `Pruned`.
    ///
    /// Failed trials are deliberately excluded.
    pub fn visible(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.all()
            .filter(|trial| matches!(trial.state, TrialState::Complete | TrialState::Pruned))
    }

    /// Colocated scalar records for the single-float sampler marginal.
    pub(crate) fn scalar_float_history<'a>(
        &'a self,
        name: &'a str,
    ) -> impl Iterator<
        Item = (
            u64,
            TrialState,
            Option<f64>,
            crate::pareto::ViolationRank,
            Option<f64>,
        ),
    > + 'a {
        self.trials.scalar_float_history(name)
    }

    /// The successfully completed trials only.
    pub fn completed(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.all()
            .filter(|trial| trial.state == TrialState::Complete)
    }

    /// The in-flight trials: `Running` and `Paused`.
    ///
    /// A paused trial still occupies a slot in the population and still holds
    /// a checkpoint, so parallel-repulsion samplers must see it.
    pub fn running(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.trials.pending_values()
    }

    /// The failed trials.
    ///
    /// Not visible to samplers; exposed here because reports, retry policies
    /// and humans all want them.
    pub fn failed(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.all().filter(|trial| trial.state == TrialState::Failed)
    }

    /// The best trial of a **single-objective** study, **feasibility first**.
    ///
    /// Returns `None` for a multi-objective study — there is no total order on
    /// a Pareto front, and silently picking the first objective would be a
    /// lie. Pruned trials compete on their last intermediate value
    /// ([`FrozenTrial::objective_value`]). Ties go to the lower trial number,
    /// so the answer does not depend on completion order.
    ///
    /// # Constraints outrank the objective
    ///
    /// Ranking is [`constrained_dominates`](crate::pareto::constrained_dominates),
    /// the same relation [`pareto_front`](StudyView::pareto_front) uses, so a
    /// trial that recorded constraints
    /// ([`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints))
    /// and satisfies them beats one that violates them whatever their objectives
    /// say, and two infeasible trials are ranked by total violation. That is what
    /// "typed constraints, feasibility-first best" means
    /// ([Constraints](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)):
    /// a constrained study whose `best` was an
    /// illegal configuration would be reporting an answer the user cannot use.
    /// A study where **no** trial recorded constraints is ranked by the objective
    /// alone, exactly as before — the relation degenerates to
    /// [`Direction::is_better`](crate::study::Direction::is_better) for one
    /// objective.
    ///
    /// # A view synced from storage carries no constraints
    ///
    /// The same caveat [`pareto_front`](StudyView::pareto_front) carries, and for
    /// the same reason: [`FrozenTrial::constraints`] is empty on a snapshot read
    /// straight from storage (the frozen [`Storage`](crate::storage::Storage)
    /// seam cannot write it), so **this method is constraint-blind unless the
    /// caller has attached them**.
    /// [`Study::best_trial`](crate::study::Study::best_trial) is the
    /// constrained-aware entry point.
    #[must_use]
    pub fn best(&self) -> Option<&FrozenTrial> {
        if self.directions.len() != 1 {
            return None;
        }
        let mut best: Option<(&FrozenTrial, Point<'_>)> = None;
        for (trial, values, constraints) in self.comparable() {
            let candidate = Point::new(values, constraints);
            // Strict: a tie answers `false`, so the incumbent (the lower trial
            // number, since iteration is by number) keeps the slot.
            let better = best.is_none_or(|(incumbent_trial, incumbent)| {
                crate::pareto::quality_cmp(
                    candidate,
                    trial.number.get(),
                    incumbent,
                    incumbent_trial.number.get(),
                    &self.directions,
                )
                .is_lt()
            });
            if better {
                best = Some((trial, candidate));
            }
        }
        best.map(|(trial, _)| trial)
    }

    /// The best-so-far (incumbent) curve of a **single-objective** study: one
    /// point per counted trial, in trial-number order, carrying the trial's
    /// own value and the incumbent's value after it.
    ///
    /// The one semantics `atune report`, `atune top` and the GUI history view
    /// draw. Like [`best`](StudyView::best), it is empty for a
    /// multi-objective study: no total order means no single curve. It walks
    /// [`visible`](StudyView::visible) trials, so a pruned trial competes on its
    /// last intermediate value, and it counts a trial only when its objective
    /// vector has the study's arity and its value is finite; a value count that
    /// differs from the study's, or a non-finite value that a chart cannot
    /// plot, adds no point. [`best`](StudyView::best) refuses only `NaN`, so an
    /// infinite value can be the best trial and still be absent from the
    /// curve. The incumbent is feasibility-first
    /// ([`constrained_dominates`](crate::pareto::constrained_dominates), strict,
    /// so a tie keeps the lower trial number). On a view synced from storage
    /// the constraints are absent unless the caller attached them, as
    /// [`best`](StudyView::best) documents.
    #[must_use]
    pub fn incumbent_curve(&self) -> Vec<IncumbentPoint> {
        let [direction] = self.directions.as_slice() else {
            return Vec::new();
        };
        let directions = core::slice::from_ref(direction);
        let mut curve = Vec::new();
        let mut best: Option<(Point<'_>, f64)> = None;
        for trial in self.visible() {
            let Some(values @ [value]) = trial.objective_value() else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            let candidate = Point::new(values, trial.constraints.as_slice());
            if best.is_none_or(|(incumbent, _)| {
                crate::pareto::constrained_dominates(candidate, incumbent, directions)
            }) {
                best = Some((candidate, *value));
            }
            if let Some((_, incumbent)) = best {
                curve.push(IncumbentPoint {
                    number: trial.number,
                    value: *value,
                    best: incumbent,
                });
            }
        }
        curve
    }

    /// The **Pareto front**: the non-dominated set of trials a sampler may learn
    /// from.
    ///
    /// The multi-objective answer to [`best`](StudyView::best), which returns
    /// `None` for a multi-objective study on purpose — there is no total order
    /// on a front, so the honest answer is a *set* ([read the front, not the
    /// best](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)). Trials come back in **trial-number
    /// order**, so the answer does not depend on completion order.
    ///
    /// Candidates are [`visible`](StudyView::visible) trials with an objective
    /// vector of the right arity (a pruned trial uses its stored objectives,
    /// or its last intermediate when absent); a trial with a `NaN` objective is
    /// dominated by every well-formed one and can never reach the front
    /// ([`dominates`](crate::pareto::dominates)). Ranking is
    /// [`constrained_dominates`](crate::pareto::constrained_dominates) over each
    /// trial's [`constraints`](FrozenTrial::constraints), so a feasible trial
    /// outranks an infeasible one.
    ///
    /// # A view synced from storage carries no constraints
    ///
    /// [`FrozenTrial::constraints`] is empty on a snapshot read straight from
    /// storage (the frozen [`Storage`](crate::storage::Storage) seam cannot
    /// write it), so **this method is constraint-blind unless the caller has
    /// attached them**. [`Study::pareto_front`](crate::study::Study::pareto_front)
    /// is the constrained-aware entry point: it attaches each trial's recorded
    /// values first. For an unconstrained study the two agree exactly.
    ///
    /// # Complexity
    ///
    /// `O(M·N²)` in the number of comparable trials — a reporting call, not a
    /// per-suggest one.
    #[must_use]
    pub fn pareto_front(&self) -> Vec<&FrozenTrial> {
        let candidates = self.comparable();
        let points: Vec<Point<'_>> = candidates
            .iter()
            .map(|(_, values, constraints)| Point::new(values, constraints))
            .collect();
        crate::pareto::pareto_front_indices(&points, &self.directions)
            .into_iter()
            .filter_map(|index| candidates.get(index).map(|(trial, _, _)| *trial))
            .collect()
    }

    /// The **nadir point** of the comparable trials: the componentwise worst
    /// objective value observed.
    ///
    /// The conventional default reference for [`hypervolume`](StudyView::hypervolume).
    /// It is taken over **every** comparable trial rather than over the front
    /// alone, so it is the more stable of the two choices; a hypervolume history
    /// must still be measured against one *fixed* reference (see
    /// [`nadir_point`](crate::pareto::nadir_point)). `None` when nothing is
    /// comparable yet.
    #[must_use]
    pub fn nadir_point(&self) -> Option<Vec<f64>> {
        let values: Vec<Vec<f64>> = self
            .comparable()
            .into_iter()
            .map(|(_, values, _)| values.to_vec())
            .collect();
        crate::pareto::nadir_point(&values, &self.directions)
    }

    /// The **hypervolume** the front covers, bounded by `reference`.
    ///
    /// Computed over the [`pareto_front`](StudyView::pareto_front), keeping only
    /// its **feasible** members: an infeasible solution has not earned the
    /// objective space it appears to cover. (It reaches the front at all only
    /// when nothing feasible exists.)
    ///
    /// # Errors
    ///
    /// Everything [`hypervolume`](crate::pareto::hypervolume) reports — notably
    /// [`Error::InvalidSpace`] above
    /// [`MAX_EXACT_HYPERVOLUME_DIM`](crate::pareto::MAX_EXACT_HYPERVOLUME_DIM)
    /// objectives.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        let front: Vec<Vec<f64>> = self
            .pareto_front()
            .into_iter()
            .filter(|trial| {
                trial
                    .declared_constraints()
                    .is_none_or(crate::pareto::is_feasible)
            })
            .filter_map(|trial| trial.objective_value().map(<[f64]>::to_vec))
            .collect();
        crate::pareto::hypervolume(&front, reference, &self.directions)
    }

    /// The visible trials that carry a comparable objective vector, with their
    /// values and constraints borrowed for comparison.
    ///
    /// A vector is comparable only when it has the study's arity and contains
    /// no `NaN`. In trial-number order, because [`all`](StudyView::all) is.
    fn comparable(&self) -> Vec<(&FrozenTrial, &[f64], &[f64])> {
        self.visible()
            .filter_map(|trial| {
                let values = trial.objective_value()?;
                (values.len() == self.directions.len()
                    && values.iter().all(|value| !value.is_nan()))
                .then_some((trial, values, trial.constraints.as_slice()))
            })
            .collect()
    }

    /// Folds storage deltas in and advances the cursor.
    ///
    /// Each delta carries a whole-trial snapshot, so merging is a replace
    /// keyed by trial number (which is a stable bijection with the trial id
    /// inside one study).
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if `cursor` moves **backwards**. A cursor is
    /// monotone by contract; a backwards move means the caller mixed up two
    /// storages or two studies, and silently accepting it would corrupt the
    /// view. Applying the same cursor twice is allowed (a no-op resync).
    pub fn apply(&mut self, deltas: Vec<TrialDelta>, cursor: Cursor) -> Result<()> {
        if cursor < self.cursor {
            return Err(Error::Conflict(format!(
                "cursor moved backwards: {} -> {cursor}",
                self.cursor
            )));
        }
        for delta in deltas {
            self.upsert(delta.trial);
        }
        self.cursor = cursor;
        Ok(())
    }

    /// Reads the cached visible intersection, validating only surviving names.
    /// Kept private to the crate so Random remains a stateless unit struct.
    pub(crate) fn intersection_space(&self) -> Result<SpaceSchema> {
        let mut schema = SpaceSchema::new();
        if let Some(common) = self.trials.common() {
            for (name, distribution) in common {
                schema.declare(name, distribution.clone())?;
            }
        }
        Ok(schema)
    }

    /// Assignment names across every state, for growth-policy discovery.
    pub(crate) fn parameter_names(&self) -> impl Iterator<Item = &str> {
        self.trials.names()
    }

    /// Inserts or replaces a trial without touching the cursor.
    ///
    /// The escape hatch for building a view by hand — tests, and the study
    /// loop's own just-created trial, which it already holds and need not wait
    /// for a sync to see.
    pub fn upsert(&mut self, trial: FrozenTrial) {
        self.trials.insert(trial.number, trial);
    }
}
