//! View 1 — optimization history + running trials.
//!
//! The completed trials' objective values plotted against trial number, with the
//! **incumbent** (best-so-far) curve overlaid — the standard convergence chart.
//! Data comes straight from [`StudyView::completed`] and the study's
//! [`Direction`]; the running count the app shows beside it is
//! [`StudyView::running`].

use super::{P, index_fraction, norm};
use atune_core::study::{Direction, StudyView};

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

/// The completed trials of objective `0`, in trial-number order, each carrying
/// the running incumbent.
///
/// A trial without a finite single-objective value is skipped (multi-objective
/// studies have no single history curve — use the Pareto view instead).
pub(crate) fn history(view: &StudyView) -> Vec<HistoryPoint> {
    let direction = view
        .directions()
        .first()
        .copied()
        .unwrap_or(Direction::Minimize);
    let mut out = Vec::new();
    let mut best: Option<f64> = None;
    for trial in view.completed() {
        let Some(value) = trial.single_objective_value() else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        let new_best = match best {
            Some(current) if !direction.is_better(value, current) => current,
            _ => value,
        };
        best = Some(new_best);
        out.push(HistoryPoint {
            number: trial.number.get(),
            value,
            best: new_best,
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
    reason = "geometry maps exact hand-computed constants"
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
