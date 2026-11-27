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
use crate::pareto;
use crate::pareto::ViolationRank;
use core::slice;

/// A consistent, incrementally maintained view of a study.
///
/// The study loop calls [`Storage::sync`](crate::storage::Storage::sync) once
/// per decision point, applies the deltas with [`apply`](StudyView::apply),
/// then passes the view to the sampler and scheduler. Later updates are
/// incremental, avoiding a storage read for each parameter suggestion.
///
/// # Visibility rules (architecture invariants, not preferences)
///
/// - [`visible`](StudyView::visible) yields `Complete` and `Pruned` trials for
///   samplers. Failed trials remain in the view with their parameters and
///   error text, but do not inform sampling.
/// - [`running`](StudyView::running) yields `Running` and `Paused` trials. The
///   study loop makes pending trials available to every sampler, including
///   constant-liar and qEI-style repulsion methods.
/// - Iteration follows trial number, so workers that apply the same deltas in
///   different orders see the same sequence.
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
    /// Creates an empty view positioned at [`Cursor::BEGIN`].
    ///
    /// The cursor invariant means it contains no storage deltas; use
    /// [`apply`](StudyView::apply) to fold them in.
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

    /// The study's objective directions.
    #[must_use]
    pub fn directions(&self) -> &[Direction] {
        &self.directions
    }

    /// The statically declared search space, if any.
    #[must_use]
    pub const fn space(&self) -> Option<&SpaceSchema> {
        self.space.as_ref()
    }

    /// The storage cursor through which this view has applied deltas.
    #[must_use]
    pub const fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// Iterates over known trials in trial-number order.
    pub fn all(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.trials.values()
    }

    /// The number of known trials.
    #[must_use]
    pub fn len(&self) -> usize {
        self.trials.len()
    }

    /// Whether this view contains no trials.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trials.is_empty()
    }

    /// The trial with `number`, if the view contains it.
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
    ) -> impl Iterator<Item = (u64, TrialState, Option<f64>, ViolationRank, Option<f64>)> + 'a {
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
    /// Returns `None` for a multi-objective study or when no visible trial has
    /// a comparable objective vector. A pruned trial uses its recorded values
    /// when present, falling back to its last intermediate value otherwise
    /// ([`FrozenTrial::objective_value`]). Vectors with the wrong arity or a
    /// `NaN` are skipped; infinities can still rank. Ties go to the lower trial
    /// number, so the answer does not depend on completion order.
    ///
    /// # Constraints outrank the objective
    ///
    /// Ranking is [`constrained_dominates`](crate::pareto::constrained_dominates),
    /// the same relation [`pareto_front`](StudyView::pareto_front) uses, so a
    /// trial that recorded constraints
    /// ([`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints))
    /// and satisfies them beats one that violates them whatever their objectives
    /// say, and two infeasible trials are ranked by total violation
    /// ([Constraints](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)).
    /// A study where no trial recorded constraints is ranked by the objective
    /// alone. The relation then reduces to
    /// [`Direction::is_better`](crate::study::Direction::is_better) for one
    /// objective.
    ///
    /// # A view synced from storage carries no constraints
    ///
    /// The same caveat [`pareto_front`](StudyView::pareto_front) carries, and for
    /// the same reason: [`FrozenTrial::constraints`] is empty on a snapshot read
    /// straight from storage because [`Storage`](crate::storage::Storage)
    /// cannot write them. This method uses constraints only when the caller
    /// has attached them.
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
                pareto::quality_cmp(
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
    /// [`visible`](StudyView::visible) trials. A pruned trial uses its recorded
    /// values when present, otherwise its last intermediate value. The curve
    /// includes a trial only when that value has the study's arity and is
    /// finite. [`best`](StudyView::best) skips `NaN` but accepts infinities, so
    /// an infinite value can be the best trial and still be absent from the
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
        let directions = slice::from_ref(direction);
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
                pareto::constrained_dominates(candidate, incumbent, directions)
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
    /// The multi-objective counterpart to [`best`](StudyView::best). It returns
    /// a set because a front has no total order ([read the front, not the
    /// best](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)). Trials come back in **trial-number
    /// order**, so the answer does not depend on completion order.
    ///
    /// Candidates are [`visible`](StudyView::visible) trials with an objective
    /// vector of the right arity (a pruned trial uses its stored objectives,
    /// or its last intermediate when absent); a trial with a `NaN` objective is
    /// dominated by every well-formed one and can never reach the front
    /// ([`dominates`](crate::pareto::dominates)). Ranking uses
    /// [`constrained_dominates`](crate::pareto::constrained_dominates) over each
    /// trial's [`constraints`](FrozenTrial::constraints), so a feasible trial
    /// outranks an infeasible one.
    ///
    /// # A view synced from storage carries no constraints
    ///
    /// [`FrozenTrial::constraints`] is empty on a snapshot read straight from
    /// storage because [`Storage`](crate::storage::Storage) cannot write it.
    /// This method uses constraints only when the caller has attached them.
    /// [`Study::pareto_front`](crate::study::Study::pareto_front)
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
        pareto::pareto_front_indices(&points, &self.directions)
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
        pareto::nadir_point(&values, &self.directions)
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
    /// Any error reported by [`hypervolume`](crate::pareto::hypervolume), including
    /// [`Error::InvalidSpace`] above
    /// [`MAX_EXACT_HYPERVOLUME_DIM`](crate::pareto::MAX_EXACT_HYPERVOLUME_DIM)
    /// objectives.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        let front: Vec<Vec<f64>> = self
            .pareto_front()
            .into_iter()
            .filter(|trial| trial.declared_constraints().is_none_or(pareto::is_feasible))
            .filter_map(|trial| trial.objective_value().map(<[f64]>::to_vec))
            .collect();
        pareto::hypervolume(&front, reference, &self.directions)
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
    /// [`Error::Conflict`] if `cursor` is less than the current cursor. Cursors
    /// are monotone, so this can indicate that the caller mixed up two storages
    /// or studies. Applying the same cursor twice is allowed and does nothing.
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

    // Kept private to the crate so that `Random` remains a stateless unit struct.
    /// Reads the cached visible intersection, validating only surviving names.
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
    /// Used to build a view by hand in tests or to add the study loop's newly
    /// created trial before the next sync.
    pub fn upsert(&mut self, trial: FrozenTrial) {
        self.trials.insert(trial.number, trial);
    }
}
