//! The read snapshot samplers and schedulers see.

use crate::error::{Error, Result};
use crate::id::{StudyId, TrialNumber};
use crate::space::SpaceSchema;
use crate::storage::Cursor;
use crate::study::Direction;
use crate::trial::{FrozenTrial, TrialDelta, TrialState};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A consistent, incrementally maintained view of a study.
///
/// One storage sync per decision point, incremental afterwards: the study loop
/// calls [`Storage::sync`](crate::storage::Storage::sync) once, folds the
/// deltas in with [`apply`](StudyView::apply), and hands the result to the
/// sampler and the scheduler. That is what removes Optuna's per-suggest
/// chattiness and its N+1 re-reads by construction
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
    trials: BTreeMap<TrialNumber, FrozenTrial>,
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
            trials: BTreeMap::new(),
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
        self.trials.get(&number)
    }

    /// The trials a **sampler** may learn from: `Complete` and `Pruned`.
    ///
    /// Failed trials are deliberately excluded.
    pub fn visible(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.all()
            .filter(|trial| matches!(trial.state, TrialState::Complete | TrialState::Pruned))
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
        self.all()
            .filter(|trial| matches!(trial.state, TrialState::Running | TrialState::Paused))
    }

    /// The failed trials.
    ///
    /// Not visible to samplers; exposed here because reports, retry policies
    /// and humans all want them.
    pub fn failed(&self) -> impl Iterator<Item = &FrozenTrial> {
        self.all().filter(|trial| trial.state == TrialState::Failed)
    }

    /// The best trial of a **single-objective** study.
    ///
    /// Returns `None` for a multi-objective study — there is no total order on
    /// a Pareto front, and silently picking the first objective would be a
    /// lie. Pruned trials compete on their last intermediate value
    /// ([`FrozenTrial::objective_value`]). Ties go to the lower trial number,
    /// so the answer does not depend on completion order.
    #[must_use]
    pub fn best(&self) -> Option<&FrozenTrial> {
        let [direction] = self.directions.as_slice() else {
            return None;
        };
        let mut best: Option<(&FrozenTrial, f64)> = None;
        for trial in self.visible() {
            let Some(value) = trial.single_objective_value() else {
                continue;
            };
            if value.is_nan() {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, incumbent)) => direction.is_better(value, incumbent),
            };
            if better {
                best = Some((trial, value));
            }
        }
        best.map(|(trial, _)| trial)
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
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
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
        assert_eq!(view.best(), None, "nothing comparable yet");

        view.upsert(trial(3, TrialState::Complete, Some(2.0)));
        assert_eq!(view.best().map(|t| t.number.get()), Some(3));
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
