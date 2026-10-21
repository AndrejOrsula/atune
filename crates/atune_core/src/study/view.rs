//! The read snapshot samplers and schedulers see.

use crate::error::{Error, Result};
use crate::id::{StudyId, TrialNumber};
use crate::pareto::{Point, constrained_dominates, pareto_front_indices, quality_cmp};
use crate::space::SpaceSchema;
use crate::storage::Cursor;
use crate::study::Direction;
use crate::trial::{FrozenTrial, TrialDelta, TrialState};
use serde::{Deserialize, Serialize};
mod trials;
use trials::Trials;

/// One trial on a single-objective study's best-so-far (incumbent) curve
/// ([`StudyView::incumbent_curve`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IncumbentPoint {
    /// The trial's number.
    pub number: TrialNumber,
    /// The trial's own objective value.
    pub value: f64,
    /// The incumbent's objective value once this trial is counted.
    pub best: f64,
}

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
    ) -> impl Iterator<Item = (u64, TrialState, Option<f64>, f64, Option<f64>)> + 'a {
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
                quality_cmp(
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
                constrained_dominates(candidate, incumbent, directions)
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
    /// vector of the right arity (a pruned trial competes on its last
    /// intermediate, as everywhere else); a trial with a `NaN` objective is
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
        pareto_front_indices(&points, &self.directions)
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
        let mut schema = SpaceSchema::empty();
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

#[cfg(test)]
mod tests {
    use super::StudyView;
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::storage::Cursor;
    use crate::study::Direction;
    use crate::trial::{FrozenTrial, TrialDelta, TrialState};

    const STUDY: StudyId = StudyId::new(1);

    fn empty_view(directions: Vec<Direction>) -> StudyView {
        StudyView::new(STUDY, directions, None)
    }

    fn trial(number: u64, state: TrialState, value: Option<f64>) -> FrozenTrial {
        let mut trial = FrozenTrial::new(
            TrialId::new(1000 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = state;
        trial.values = value.map(|v| vec![v]);
        trial
    }

    fn populated() -> StudyView {
        let mut view = empty_view(vec![Direction::Minimize]);
        // Inserted out of order on purpose: iteration must not follow it.
        view.upsert(trial(3, TrialState::Failed, None));
        view.upsert(trial(1, TrialState::Complete, Some(0.5)));
        view.upsert(trial(0, TrialState::Complete, Some(1.5)));
        view.upsert(trial(2, TrialState::Running, None));
        let mut pruned = trial(4, TrialState::Pruned, None);
        pruned.intermediates.push((1, vec![0.25]));
        view.upsert(pruned);
        view.upsert(trial(5, TrialState::Paused, None));
        view
    }

    #[test]
    fn cloned_view_shares_finished_records_and_updates_are_isolated() {
        let mut view = populated();
        let snapshot = view.clone();
        let finished = TrialNumber::new(0);
        assert!(std::ptr::eq(
            view.get(finished).unwrap(),
            snapshot.get(finished).unwrap()
        ));
        view.upsert(trial(6, TrialState::Running, None));
        view.upsert(trial(2, TrialState::Complete, Some(0.1)));
        assert!(std::ptr::eq(
            view.get(finished).unwrap(),
            snapshot.get(finished).unwrap()
        ));
        assert!(snapshot.get(TrialNumber::new(6)).is_none());
        assert_eq!(
            snapshot.get(TrialNumber::new(2)).unwrap().state,
            TrialState::Running
        );
    }

    #[test]
    fn persistent_trials_preserve_the_legacy_serde_map() {
        #[derive(serde::Serialize)]
        struct LegacyView<'a> {
            study: StudyId,
            directions: &'a [Direction],
            space: Option<&'a crate::space::SpaceSchema>,
            trials: std::collections::BTreeMap<TrialNumber, &'a FrozenTrial>,
            cursor: Cursor,
        }
        let mut view = populated();
        view.upsert(trial(u64::MAX - 1000, TrialState::Complete, Some(2.0)));
        let legacy = LegacyView {
            study: view.study(),
            directions: view.directions(),
            space: view.space(),
            trials: view.all().map(|trial| (trial.number, trial)).collect(),
            cursor: view.cursor(),
        };
        let encoded = serde_json::to_string(&view).unwrap();
        assert_eq!(encoded, serde_json::to_string(&legacy).unwrap());
        let decoded: StudyView = serde_json::from_str(&encoded).unwrap();
        assert_eq!(view, decoded);
        assert_eq!(
            view.intersection_space().unwrap(),
            decoded.intersection_space().unwrap()
        );
    }

    #[test]
    fn cached_parameter_names_include_all_states_and_remove_replaced_names() {
        let mut view = populated();
        for (number, state) in [
            (0, TrialState::Complete),
            (1, TrialState::Failed),
            (2, TrialState::Running),
            (3, TrialState::Paused),
            (4, TrialState::Pruned),
        ] {
            let mut record = trial(number, state, None);
            record
                .params
                .insert(format!("p{number}"), crate::space::ParamValue::Bool(true));
            view.upsert(record);
        }
        let snapshot = view.clone();
        view.upsert(trial(1, TrialState::Failed, None));
        view.upsert(trial(0, TrialState::Running, None));
        assert_eq!(
            view.parameter_names().collect::<Vec<_>>(),
            ["p2", "p3", "p4"]
        );
        assert_eq!(
            snapshot.parameter_names().collect::<Vec<_>>(),
            ["p0", "p1", "p2", "p3", "p4"]
        );
        let decoded: StudyView =
            serde_json::from_str(&serde_json::to_string(&view).unwrap()).unwrap();
        assert_eq!(
            view.parameter_names().collect::<Vec<_>>(),
            decoded.parameter_names().collect::<Vec<_>>()
        );
    }

    #[test]
    fn iteration_is_by_trial_number_not_insertion_order() {
        let numbers: Vec<u64> = populated().all().map(|t| t.number.get()).collect();
        assert_eq!(numbers, [0, 1, 2, 3, 4, 5]);
    }

    /// The architecture invariant: failed trials are invisible to samplers,
    /// running and paused ones are visible as pending.
    #[test]
    fn visibility_filters_match_the_contract() {
        let view = populated();

        let visible: Vec<u64> = view.visible().map(|t| t.number.get()).collect();
        assert_eq!(visible, [0, 1, 4], "Complete + Pruned only");
        assert!(
            !visible.contains(&3),
            "failed trials must be invisible to samplers"
        );

        let completed: Vec<u64> = view.completed().map(|t| t.number.get()).collect();
        assert_eq!(completed, [0, 1]);

        let running: Vec<u64> = view.running().map(|t| t.number.get()).collect();
        assert_eq!(running, [2, 5], "Running + Paused are both pending");

        let failed: Vec<u64> = view.failed().map(|t| t.number.get()).collect();
        assert_eq!(failed, [3], "but the record survives");

        assert_eq!(view.len(), 6);
        assert!(!view.is_empty());
        assert!(view.get(TrialNumber::new(3)).is_some());
    }

    #[test]
    fn best_uses_the_direction_and_counts_pruned_trials() {
        let view = populated();
        // Minimize: 1.5, 0.5, and the pruned trial's last intermediate 0.25.
        assert_eq!(view.best().map(|t| t.number.get()), Some(4));

        let mut maximizing = empty_view(vec![Direction::Maximize]);
        maximizing.upsert(trial(0, TrialState::Complete, Some(1.5)));
        maximizing.upsert(trial(1, TrialState::Complete, Some(0.5)));
        assert_eq!(maximizing.best().map(|t| t.number.get()), Some(0));
    }

    #[test]
    fn best_ignores_failures_nans_and_unfinished_trials() {
        let mut view = empty_view(vec![Direction::Minimize]);
        view.upsert(trial(0, TrialState::Failed, Some(-100.0)));
        view.upsert(trial(1, TrialState::Running, Some(-50.0)));
        view.upsert(trial(2, TrialState::Complete, Some(f64::NAN)));
        let mut wrong_arity = trial(3, TrialState::Complete, Some(-75.0));
        wrong_arity.values = Some(vec![-75.0, 1.0]);
        view.upsert(wrong_arity);
        assert_eq!(view.best(), None, "nothing comparable yet");

        view.upsert(trial(4, TrialState::Complete, Some(2.0)));
        assert_eq!(view.best().map(|t| t.number.get()), Some(4));
    }

    #[test]
    fn best_breaks_ties_by_trial_number() {
        let mut view = empty_view(vec![Direction::Minimize]);
        view.upsert(trial(1, TrialState::Complete, Some(1.0)));
        view.upsert(trial(0, TrialState::Complete, Some(1.0)));
        assert_eq!(view.best().map(|t| t.number.get()), Some(0));
    }

    /// Multi-objective studies have no single best trial, and must say so
    /// rather than pretending objective 0 is the answer.
    #[test]
    fn best_is_none_for_multi_objective_studies() {
        let mut view = empty_view(vec![Direction::Minimize, Direction::Maximize]);
        let mut trial = trial(0, TrialState::Complete, None);
        trial.values = Some(vec![1.0, 2.0]);
        view.upsert(trial);
        assert_eq!(view.best(), None);
    }

    /// The best-so-far curve walks `visible` in trial-number order, so
    /// it ends at the trial `best` names, a pruned one included.
    #[test]
    fn incumbent_curve_walks_visible_trials_and_ends_at_best() {
        let view = populated();
        let curve: Vec<(u64, f64, f64)> = view
            .incumbent_curve()
            .iter()
            .map(|point| (point.number.get(), point.value, point.best))
            .collect();
        assert_eq!(curve, [(0, 1.5, 1.5), (1, 0.5, 0.5), (4, 0.25, 0.25)]);
        assert_eq!(
            view.best().and_then(FrozenTrial::single_objective_value),
            curve.last().map(|&(_, _, best)| best)
        );

        let mut maximizing = empty_view(vec![Direction::Maximize]);
        for (number, value) in [(0, 1.0), (1, 3.0), (2, 2.0)] {
            maximizing.upsert(trial(number, TrialState::Complete, Some(value)));
        }
        let best: Vec<f64> = maximizing
            .incumbent_curve()
            .iter()
            .map(|point| point.best)
            .collect();
        assert_eq!(best, [1.0, 3.0, 3.0]);
    }

    /// A value count that differs from the study's, or a value a chart cannot
    /// plot, adds no point and cannot become the incumbent.
    #[test]
    fn incumbent_curve_skips_the_wrong_arity_and_non_finite_values() {
        let mut view = empty_view(vec![Direction::Minimize]);
        view.upsert(trial(0, TrialState::Complete, Some(3.0)));
        let mut wide = trial(1, TrialState::Complete, None);
        wide.values = Some(vec![-10.0, 0.0]);
        view.upsert(wide);
        let mut empty = trial(2, TrialState::Complete, None);
        empty.values = Some(Vec::new());
        view.upsert(empty);
        view.upsert(trial(3, TrialState::Complete, Some(f64::NEG_INFINITY)));
        view.upsert(trial(4, TrialState::Complete, Some(f64::NAN)));
        view.upsert(trial(5, TrialState::Complete, Some(2.0)));
        let curve: Vec<(u64, f64)> = view
            .incumbent_curve()
            .iter()
            .map(|point| (point.number.get(), point.best))
            .collect();
        assert_eq!(curve, [(0, 3.0), (5, 2.0)]);
    }

    /// The incumbent is feasibility-first: an attractive infeasible or
    /// undeclared value cannot displace a feasible one.
    #[test]
    fn incumbent_curve_ranks_feasibility_first() {
        let mut view = empty_view(vec![Direction::Minimize]);
        let mut infeasible = trial(0, TrialState::Complete, Some(0.0));
        infeasible.constraints = vec![5.0];
        view.upsert(infeasible);
        let mut feasible = trial(1, TrialState::Complete, Some(10.0));
        feasible.constraints = vec![-1.0];
        view.upsert(feasible);
        view.upsert(trial(2, TrialState::Complete, Some(-100.0)));
        let best: Vec<f64> = view
            .incumbent_curve()
            .iter()
            .map(|point| point.best)
            .collect();
        assert_eq!(best, [0.0, 10.0, 10.0]);
    }

    /// A multi-objective study has no curve, even for a trial that reports a
    /// single value.
    #[test]
    fn incumbent_curve_is_empty_for_multi_objective_studies() {
        let mut view = empty_view(vec![Direction::Minimize, Direction::Maximize]);
        view.upsert(trial(0, TrialState::Complete, Some(1.0)));
        let mut pair = trial(1, TrialState::Complete, None);
        pair.values = Some(vec![1.0, 2.0]);
        view.upsert(pair);
        assert!(
            view.incumbent_curve().is_empty(),
            "no total order, so no single curve"
        );
    }

    /// The multi-objective answer `best` refuses to give: a front, in
    /// trial-number order.
    #[test]
    fn pareto_front_is_the_non_dominated_set_in_trial_number_order() {
        let mut view = empty_view(vec![Direction::Minimize, Direction::Maximize]);
        let multi = |number: u64, state: TrialState, values: Vec<f64>| {
            let mut trial = trial(number, state, None);
            trial.values = Some(values);
            trial
        };
        // 0 and 2 trade off; 1 is dominated by 0; 3 failed (invisible);
        // 4 carries a NaN and can never reach the front.
        view.upsert(multi(0, TrialState::Complete, vec![1.0, 10.0]));
        view.upsert(multi(1, TrialState::Complete, vec![2.0, 9.0]));
        view.upsert(multi(2, TrialState::Complete, vec![5.0, 20.0]));
        view.upsert(multi(3, TrialState::Failed, vec![0.0, 100.0]));
        view.upsert(multi(4, TrialState::Complete, vec![f64::NAN, 100.0]));

        let front: Vec<u64> = view
            .pareto_front()
            .into_iter()
            .map(|trial| trial.number.get())
            .collect();
        assert_eq!(front, [0, 2]);

        // The nadir is over every comparable trial, worst per direction.
        assert_eq!(view.nadir_point(), Some(vec![5.0, 9.0]));

        // A single-objective study degenerates to the (possibly tied) best.
        let mut single = empty_view(vec![Direction::Minimize]);
        single.upsert(trial(0, TrialState::Complete, Some(1.0)));
        single.upsert(trial(1, TrialState::Complete, Some(1.0)));
        single.upsert(trial(2, TrialState::Complete, Some(2.0)));
        let front: Vec<u64> = single
            .pareto_front()
            .into_iter()
            .map(|trial| trial.number.get())
            .collect();
        assert_eq!(front, [0, 1]);
    }

    #[test]
    fn all_invalid_objectives_produce_no_best_or_front() {
        let mut single = empty_view(vec![Direction::Minimize]);
        single.upsert(trial(0, TrialState::Complete, Some(f64::NAN)));
        let mut wrong_arity = trial(1, TrialState::Complete, Some(0.0));
        wrong_arity.values = Some(vec![0.0, 1.0]);
        single.upsert(wrong_arity);

        assert!(single.best().is_none());
        assert_eq!(single.pareto_front(), [] as [&FrozenTrial; 0]);
        assert!(single.nadir_point().is_none());

        let mut multi = empty_view(vec![Direction::Minimize, Direction::Maximize]);
        let mut nan = trial(0, TrialState::Complete, None);
        nan.values = Some(vec![f64::NAN, 1.0]);
        multi.upsert(nan);
        let mut wrong_arity = trial(1, TrialState::Complete, None);
        wrong_arity.values = Some(vec![0.0]);
        multi.upsert(wrong_arity);

        assert_eq!(multi.pareto_front(), [] as [&FrozenTrial; 0]);
        assert!(multi.nadir_point().is_none());
    }

    /// A feasible trial outranks an infeasible one whatever its objectives say.
    #[test]
    fn pareto_front_is_feasibility_first_when_constraints_are_attached() {
        let mut view = empty_view(vec![Direction::Minimize, Direction::Minimize]);
        let with = |number: u64, values: Vec<f64>, constraints: Vec<f64>| {
            let mut trial = trial(number, TrialState::Complete, None);
            trial.values = Some(values);
            trial.constraints = constraints;
            trial
        };
        view.upsert(with(0, vec![0.0, 0.0], vec![2.0])); // unbeatable but violating
        view.upsert(with(1, vec![9.0, 1.0], vec![-1.0]));
        view.upsert(with(2, vec![1.0, 9.0], vec![-1.0]));

        let front: Vec<u64> = view
            .pareto_front()
            .into_iter()
            .map(|trial| trial.number.get())
            .collect();
        assert_eq!(front, [1, 2], "the infeasible best-objective trial sinks");
    }

    /// The hypervolume of a hand-computed front, read through the view.
    #[test]
    #[allow(clippy::float_cmp, reason = "exact hand-computed constants")]
    fn hypervolume_reads_the_front_and_refuses_high_dimensions() {
        let mut view = empty_view(vec![Direction::Minimize, Direction::Minimize]);
        let point = |number: u64, values: Vec<f64>| {
            let mut trial = trial(number, TrialState::Complete, None);
            trial.values = Some(values);
            trial
        };
        view.upsert(point(0, vec![1.0, 3.0]));
        view.upsert(point(1, vec![2.0, 2.0]));
        view.upsert(point(2, vec![3.0, 1.0]));
        // The 2-D golden: 3 + 2 + 1.
        assert_eq!(view.hypervolume(&[4.0, 4.0]).unwrap(), 6.0);

        // A study where every trial declares constraints: the violating one has
        // unbeatable objectives but must not be credited with the space it
        // appears to cover.
        let mut constrained = empty_view(vec![Direction::Minimize, Direction::Minimize]);
        for (number, values) in [
            (0, vec![1.0, 3.0]),
            (1, vec![2.0, 2.0]),
            (2, vec![3.0, 1.0]),
        ] {
            let mut trial = point(number, values);
            trial.constraints = vec![-1.0];
            constrained.upsert(trial);
        }
        let mut infeasible = point(3, vec![0.0, 0.0]);
        infeasible.constraints = vec![1.0];
        constrained.upsert(infeasible);
        assert_eq!(
            constrained.hypervolume(&[4.0, 4.0]).unwrap(),
            6.0,
            "the violating point contributes nothing"
        );

        let wide = empty_view(vec![Direction::Minimize; 4]);
        wide.hypervolume(&[1.0; 4])
            .expect_err("four-objective hypervolume is unsupported");
        assert_eq!(empty_view(vec![Direction::Minimize]).nadir_point(), None);
    }

    #[test]
    fn apply_merges_by_trial_number_and_advances_the_cursor() {
        let mut view = empty_view(vec![Direction::Minimize]);
        assert_eq!(view.cursor(), Cursor::BEGIN);

        view.apply(
            vec![
                TrialDelta::new(1, trial(0, TrialState::Running, None)),
                TrialDelta::new(2, trial(1, TrialState::Running, None)),
            ],
            Cursor::new(2),
        )
        .unwrap();
        assert_eq!(view.cursor(), Cursor::new(2));
        assert_eq!(view.len(), 2);
        assert_eq!(view.completed().count(), 0);

        // A later delta for the same trial replaces the snapshot.
        view.apply(
            vec![TrialDelta::new(
                3,
                trial(0, TrialState::Complete, Some(0.1)),
            )],
            Cursor::new(3),
        )
        .unwrap();
        assert_eq!(view.len(), 2, "replace, not append");
        assert_eq!(
            view.get(TrialNumber::new(0)).unwrap().state,
            TrialState::Complete
        );
        assert_eq!(view.best().map(|t| t.number.get()), Some(0));
    }

    #[test]
    fn apply_accepts_an_unchanged_cursor_and_rejects_a_backwards_one() {
        let mut view = empty_view(vec![Direction::Minimize]);
        view.apply(vec![], Cursor::new(5)).unwrap();
        view.apply(vec![], Cursor::new(5)).unwrap();
        assert_eq!(view.cursor(), Cursor::new(5));

        let err = view
            .apply(
                vec![TrialDelta::new(
                    1,
                    trial(0, TrialState::Complete, Some(1.0)),
                )],
                Cursor::new(4),
            )
            .unwrap_err();
        assert!(matches!(err, Error::Conflict(_)), "got {err:?}");
        assert_eq!(view.cursor(), Cursor::new(5), "and the view is untouched");
        assert!(view.is_empty());
    }

    #[test]
    fn view_round_trips_through_serde() {
        let view = populated();
        let json = serde_json::to_string(&view).unwrap();
        let back: StudyView = serde_json::from_str(&json).unwrap();
        assert_eq!(back, view);
        assert_eq!(back.study(), STUDY);
        assert_eq!(back.directions(), [Direction::Minimize]);
        assert_eq!(back.space(), None);
    }
}
