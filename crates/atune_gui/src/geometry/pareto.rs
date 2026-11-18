//! View 5 — the Pareto front of a two-objective study.
//!
//! Every comparable trial — [`StudyView::visible`], i.e. completed **or pruned**,
//! the exact population [`StudyView::pareto_front`] ranks over — is plotted as
//! `(objective 0, objective 1)`; the non-dominated set is highlighted and
//! connected into the frontier line. Reading the scatter (and the axis bounds)
//! from the same set as the front is what guarantees every highlighted front point
//! has a backing dot and lands inside the plotted range — a pruned trial on the
//! front (it competes on its last intermediate) would otherwise be unbacked and
//! could normalize outside the box. Meaningful only for a two-objective study
//! (`view.directions().len() == 2`); the app shows an explanatory note otherwise.

use super::shared::P;
use atune_core::study::StudyView;
use atune_core::trial::FrozenTrial;

/// The screen-independent geometry of the Pareto view.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParetoGeometry {
    /// Every comparable trial (completed or pruned), at `(obj0, obj1)` — the same
    /// population the front is drawn from, so the front is always a subset of it.
    pub all: Vec<P>,
    /// The non-dominated trials only, sorted along objective 0 so the frontier
    /// polyline connects them in order.
    pub front: Vec<P>,
    /// The objective-0 range spanned, `(lo, hi)`.
    pub x_range: (f64, f64),
    /// The objective-1 range spanned, `(lo, hi)`.
    pub y_range: (f64, f64),
}

/// Builds the Pareto geometry for a two-objective study.
///
/// Returns an empty geometry (no points) for a study that is not two-objective,
/// so the caller can detect "nothing to draw" without a separate arity check.
pub(crate) fn pareto_geometry(view: &StudyView) -> ParetoGeometry {
    if view.directions().len() != 2 {
        return ParetoGeometry {
            all: Vec::new(),
            front: Vec::new(),
            x_range: (0.0, 1.0),
            y_range: (0.0, 1.0),
        };
    }

    // Read the scatter (and thus the normalization bounds) from `visible()` —
    // completed OR pruned — the same set `pareto_front()` ranks over, so every
    // front point is backed by a scatter dot and lies within the plotted range.
    let all_values: Vec<(f64, f64)> = view
        .visible()
        .filter_map(pair)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .collect();
    let mut front_values: Vec<(f64, f64)> = view
        .pareto_front()
        .into_iter()
        .filter_map(pair)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .collect();
    front_values.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (x_lo, x_hi) = super::shared::bounds(all_values.iter().map(|(a, _)| *a));
    let (y_lo, y_hi) = super::shared::bounds(all_values.iter().map(|(_, b)| *b));
    let map = |(a, b): (f64, f64)| {
        P::new(
            super::shared::norm(a, x_lo, x_hi),
            super::shared::norm(b, y_lo, y_hi),
        )
    };

    ParetoGeometry {
        all: all_values.iter().copied().map(map).collect(),
        front: front_values.into_iter().map(map).collect(),
        x_range: (x_lo, x_hi),
        y_range: (y_lo, y_hi),
    }
}

/// The `(objective 0, objective 1)` pair of a trial, if it has exactly two.
fn pair(trial: &FrozenTrial) -> Option<(f64, f64)> {
    match trial.objective_value() {
        Some([a, b]) => Some((*a, *b)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::pareto_geometry;
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, Intermediate, TrialState};

    fn point(number: u64, a: f64, b: f64) -> FrozenTrial {
        let mut t = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(0),
            0,
        );
        t.state = TrialState::Complete;
        t.values = Some(vec![a, b]);
        t
    }

    #[test]
    fn front_is_the_non_dominated_set_sorted_along_objective_zero() {
        let mut view = StudyView::new(
            StudyId::new(0),
            vec![Direction::Minimize, Direction::Minimize],
            None,
        );
        // (1,3),(2,2),(3,1) all non-dominated; (3,3) dominated by all.
        view.upsert(point(0, 3.0, 1.0));
        view.upsert(point(1, 1.0, 3.0));
        view.upsert(point(2, 2.0, 2.0));
        view.upsert(point(3, 3.0, 3.0));
        let geo = pareto_geometry(&view);
        assert_eq!(geo.all.len(), 4, "every completed trial is a point");
        assert_eq!(
            geo.front.len(),
            3,
            "the dominated trial is not on the front"
        );
        // Sorted by objective 0 (x ascending).
        assert!(geo.front.windows(2).all(|w| w[0].x <= w[1].x));
        assert_eq!(geo.x_range, (1.0, 3.0));
        assert_eq!(geo.y_range, (1.0, 3.0));
    }

    #[test]
    fn a_single_objective_study_draws_nothing() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        let mut t = point(0, 1.0, 2.0);
        t.values = Some(vec![1.0]);
        view.upsert(t);
        let geo = pareto_geometry(&view);
        assert!(geo.all.is_empty() && geo.front.is_empty());
    }

    #[test]
    fn the_demo_multiobjective_study_has_a_front() {
        // Study index 1 is the two-objective demo.
        let data = &demo::demo_studies()[1];
        let geo = pareto_geometry(&data.view);
        assert!(geo.front.len() >= 2, "a spread-out demo front");
        assert!(geo.all.len() > geo.front.len(), "and some dominated trials");
    }

    /// A PRUNED trial can legitimately reach the front (it competes on its last
    /// intermediate). The scatter + axis bounds are read from the same `visible()`
    /// population as the front, so such a point is backed by a scatter dot AND lands
    /// inside the plotted `[0,1]²` box — the review's set-mismatch fix. Reading
    /// the cloud from `completed()` alone (the old code) would leave this front point
    /// unbacked and, since its obj0 sits below the completed cloud, normalized to a
    /// negative x outside the axis frame.
    #[test]
    fn a_pruned_trial_on_the_front_is_backed_and_in_bounds() {
        let mut view = StudyView::new(
            StudyId::new(0),
            vec![Direction::Minimize, Direction::Minimize],
            None,
        );
        // Two completed non-dominated points…
        view.upsert(point(0, 1.0, 3.0));
        view.upsert(point(1, 3.0, 1.0));
        // …and a PRUNED trial whose last intermediate (0.5, 3.5) is non-dominated
        // and whose obj0 (0.5) is below the completed cloud's minimum (1.0).
        let mut pruned = FrozenTrial::new(TrialId::new(3), TrialNumber::new(2), StudyId::new(0), 0);
        pruned.state = TrialState::Pruned;
        pruned.intermediates = vec![Intermediate {
            step: 1,
            values: vec![0.5, 3.5],
        }];
        view.upsert(pruned);

        let geo = pareto_geometry(&view);
        // The pruned point is on the front (3 non-dominated of 3).
        assert_eq!(geo.front.len(), 3, "the pruned trial reaches the front");
        // Every scatter/front point (incl. the pruned one) is a backed, in-box
        // point: bounds now come from the same visible() set, so nothing escapes.
        assert_eq!(
            geo.all.len(),
            3,
            "the pruned trial is a backing scatter dot"
        );
        let front_and_scatter_points = geo.front.iter().chain(geo.all.iter());
        for p in front_and_scatter_points {
            assert!(
                (0.0..=1.0).contains(&p.x) && (0.0..=1.0).contains(&p.y),
                "point ({}, {}) must be inside the plotted [0,1]² box",
                p.x,
                p.y
            );
        }
    }
}
