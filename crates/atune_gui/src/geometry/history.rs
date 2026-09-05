//! View 1 — optimization history + running trials.
//!
//! The visible trials' objective values plotted against trial number, with the
//! **incumbent** (best-so-far) curve overlaid — the standard convergence chart.
//! Data comes straight from [`StudyView::visible`] and the study's
//! [`Direction`], using the same feasibility-first relation as
//! [`StudyView::best`]; the running count the app shows beside it is
//! [`StudyView::running`].

use super::{P, index_fraction, norm};
use atune_core::pareto::{Point, constrained_dominates};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::FrozenTrial;

/// One completed trial on the history chart.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HistoryPoint {
    /// The trial number (x axis, by order).
    pub number: u64,
    /// The trial's objective value for objective `0`.
    pub value: f64,
    /// The best value seen up to and including this trial, per the study
    /// direction (the incumbent curve).
    pub best: f64,
}

/// The *visible* trials of objective `0`, in trial-number order, each carrying
/// the running incumbent.
///
/// A trial without a finite single-objective value is skipped (multi-objective
/// studies have no single history curve — use the Pareto view instead).
///
/// # Why `visible` and not `completed`
///
/// [`StudyView::visible`] is `Complete` and `Pruned`; [`StudyView::completed`]
/// is `Complete` alone. The distinction matters here because the app draws this
/// curve directly beneath the `best:` label it takes from
/// [`StudyView::best`] — which ranks over `visible`. Built from `completed`, the
/// incumbent line stops at the best *completed* trial while the label states the
/// best *visible* one, so a study whose best trial was pruned showed a number
/// and a chart that disagreed, on screen, at the same time.
///
/// `visible` is `atune_core`'s definition of "the trials that count" and the one
/// `atune report` and `atune top` also draw their curve over. A viewer's job is
/// to ask that question, not to answer it again. [`pareto`](super::pareto) had
/// already reached the same conclusion for the same reason — an overlay has to
/// be backed by the population it is ranked out of — and this view is the copy
/// that missed it.
pub(crate) fn history(view: &StudyView) -> Vec<HistoryPoint> {
    let direction = view
        .directions()
        .first()
        .copied()
        .unwrap_or(Direction::Minimize);
    let mut out = Vec::new();
    let mut best: Option<&FrozenTrial> = None;
    let directions = std::slice::from_ref(&direction);
    for trial in view.visible() {
        let Some(values) = trial.objective_value() else {
            continue;
        };
        if values.len() != 1 || !values[0].is_finite() {
            continue;
        }
        let candidate = Point::new(values, trial.constraints.as_slice());
        let better = best.is_none_or(|incumbent| {
            let Some(incumbent_values) = incumbent.objective_value() else {
                return false;
            };
            constrained_dominates(
                candidate,
                Point::new(incumbent_values, incumbent.constraints.as_slice()),
                directions,
            )
        });
        if better {
            best = Some(trial);
        }
        let Some(best_trial) = best else {
            continue;
        };
        let Some(best_value) = best_trial.single_objective_value() else {
            continue;
        };
        out.push(HistoryPoint {
            number: trial.number.get(),
            value: values[0],
            best: best_value,
        });
    }
    out
}

/// The screen-independent geometry of the history chart.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HistoryGeometry {
    /// One marker per completed trial, at `(order, value)`.
    pub markers: Vec<P>,
    /// The incumbent polyline, left to right.
    pub best_line: Vec<P>,
    /// The value range the y axis spans, `(lo, hi)` (for the app's axis labels).
    pub y_range: (f64, f64),
}

/// Maps [`history`] points into the normalized plot box.
///
/// x is the trial's order (`0 .. n-1`) as a fraction; y is the value normalized
/// over the observed range. The incumbent line uses the same mapping, so it sits
/// exactly on the markers it touches.
pub(crate) fn history_geometry(points: &[HistoryPoint]) -> HistoryGeometry {
    let (lo, hi) = super::bounds(points.iter().map(|p| p.value));
    let n = points.len();
    let markers = points
        .iter()
        .enumerate()
        .map(|(i, p)| P::new(index_fraction(i, n), norm(p.value, lo, hi)))
        .collect();
    let best_line = points
        .iter()
        .enumerate()
        .map(|(i, p)| P::new(index_fraction(i, n), norm(p.best, lo, hi)))
        .collect();
    HistoryGeometry {
        markers,
        best_line,
        y_range: (lo, hi),
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    clippy::expect_used,
    reason = "geometry maps exact hand-computed constants, and a test may panic"
)]
mod tests {
    use super::{history, history_geometry};
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, TrialState};

    fn completed(number: u64, value: f64) -> FrozenTrial {
        let mut t = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(0),
            0,
        );
        t.state = TrialState::Complete;
        t.values = Some(vec![value]);
        t
    }

    #[test]
    fn incumbent_is_monotone_and_tracks_the_direction() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        for (n, v) in [(0, 5.0), (1, 7.0), (2, 3.0), (3, 4.0), (4, 1.0)] {
            view.upsert(completed(n, v));
        }
        let points = history(&view);
        let best: Vec<f64> = points.iter().map(|p| p.best).collect();
        // Minimizing: the incumbent only ever falls.
        assert_eq!(best, [5.0, 5.0, 3.0, 3.0, 1.0]);
        assert!(best.windows(2).all(|w| w[1] <= w[0]));
    }

    #[test]
    fn geometry_maps_the_value_range_to_the_unit_box() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        for (n, v) in [(0, 10.0), (1, 20.0), (2, 30.0)] {
            view.upsert(completed(n, v));
        }
        let geo = history_geometry(&history(&view));
        assert_eq!(geo.y_range, (10.0, 30.0));
        // Worst value at the bottom, best at the top of the normalized box.
        assert_eq!(geo.markers.first().map(|p| p.y), Some(0.0));
        assert_eq!(geo.markers.last().map(|p| p.y), Some(1.0));
        // x spans the full width across three trials.
        assert_eq!(geo.markers.first().map(|p| p.x), Some(0.0));
        assert_eq!(geo.markers.last().map(|p| p.x), Some(1.0));
    }

    #[test]
    fn multi_objective_trials_have_no_history_curve() {
        let mut view = StudyView::new(
            StudyId::new(0),
            vec![Direction::Minimize, Direction::Minimize],
            None,
        );
        let mut t = completed(0, 1.0);
        t.values = Some(vec![1.0, 2.0]);
        view.upsert(t);
        assert!(
            history(&view).is_empty(),
            "no single-objective value to plot"
        );
    }

    #[test]
    fn the_incumbent_reaches_the_best_the_app_prints_beside_it() {
        // The app draws this curve directly under a `best:` label it takes from
        // `StudyView::best`, which ranks over `visible` — `Complete` *and*
        // `Pruned`. Built from `completed` alone the line stopped at the best
        // completed trial, so a study whose best trial was pruned showed a
        // number and a chart that disagreed, on screen, at the same time.
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        view.upsert(completed(0, 5.0));
        let mut pruned = completed(1, 1.0);
        pruned.state = TrialState::Pruned;
        view.upsert(pruned);
        view.upsert(completed(2, 4.0));

        let label = view
            .best()
            .and_then(FrozenTrial::single_objective_value)
            .expect("a single-objective study has a best trial");
        assert_eq!(label, 1.0, "core ranks a pruned trial into `best`");

        let points = history(&view);
        assert_eq!(
            points.last().map(|p| p.best),
            Some(label),
            "the incumbent has to end where the label says it does"
        );
        assert_eq!(
            points.iter().map(|p| p.number).collect::<Vec<_>>(),
            [0, 1, 2],
            "and the pruned trial is a plotted observation, not just an incumbent"
        );
    }

    #[test]
    fn constrained_trials_keep_infeasible_and_undeclared_values_out_of_the_incumbent() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        let mut infeasible = completed(0, 0.0);
        infeasible.constraints = vec![5.0];
        view.upsert(infeasible);
        let mut feasible = completed(1, 10.0);
        feasible.constraints = vec![-1.0];
        view.upsert(feasible);
        view.upsert(completed(2, -100.0));
        let mut later_infeasible = completed(3, -50.0);
        later_infeasible.constraints = vec![1.0];
        view.upsert(later_infeasible);

        let points = history(&view);
        assert_eq!(
            points.iter().map(|point| point.best).collect::<Vec<_>>(),
            [0.0, 10.0, 10.0, 10.0],
            "feasibility-first ranking must not let attractive unchecked values win"
        );
        assert_eq!(
            view.best().map(FrozenTrial::single_objective_value),
            Some(Some(10.0))
        );
    }

    #[test]
    fn a_failed_trial_is_still_excluded() {
        // Widening from `completed` to `visible` must not widen past it:
        // `visible` is `Complete | Pruned`, and core's own wording is that
        // "failed trials are deliberately excluded".
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        view.upsert(completed(0, 5.0));
        let mut failed = completed(1, -100.0);
        failed.state = TrialState::Failed;
        view.upsert(failed);

        let points = history(&view);
        assert_eq!(
            points.iter().map(|p| p.number).collect::<Vec<_>>(),
            [0],
            "a failed trial is neither plotted nor allowed to become the incumbent"
        );
    }

    #[test]
    fn the_demo_single_objective_study_has_a_convergence_curve() {
        let data = &demo::demo_studies()[0];
        let points = history(&data.view);
        assert!(points.len() >= 3, "the demo has several completed trials");
        let best: Vec<f64> = points.iter().map(|p| p.best).collect();
        assert!(
            best.windows(2).all(|w| w[1] <= w[0]),
            "minimizing demo: incumbent falls"
        );
    }
}
