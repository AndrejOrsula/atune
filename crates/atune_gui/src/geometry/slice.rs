//! View 7 — slice plots.
//!
//! For one chosen parameter, the objective plotted against that parameter's
//! value across the completed trials — the one-dimensional "slice" through the
//! search space that shows how a single knob relates to the objective. Numeric
//! values map linearly over their observed range; categoricals and booleans map
//! by index.

use super::{P, norm};
use atune_core::space::ParamValue;
use atune_core::study::StudyView;

/// One point on a slice plot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SlicePoint {
    /// The parameter's encoded value (raw, for the x-axis label).
    pub raw: f64,
    /// The trial's objective value.
    pub value: f64,
}

/// The `(parameter, objective)` points for `param`, over the completed trials
/// that set it, in trial-number order.
pub(crate) fn slice_points(view: &StudyView, param: &str, obj: usize) -> Vec<SlicePoint> {
    let objective_count = view.directions().len();
    view.completed()
        .filter_map(|t| {
            let raw = t.params.get(param).map(encode)?;
            let values = t.objective_value()?;
            if values.len() != objective_count {
                return None;
            }
            let value = values.get(obj).copied()?;
            (raw.is_finite() && value.is_finite()).then_some(SlicePoint { raw, value })
        })
        .collect()
}

/// The screen-independent geometry of a slice plot.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SliceGeometry {
    /// One marker per point.
    pub markers: Vec<P>,
    /// The parameter range spanned, `(lo, hi)`.
    pub x_range: (f64, f64),
    /// The objective range spanned, `(lo, hi)`.
    pub y_range: (f64, f64),
}

/// Maps slice points into the normalized plot box.
pub(crate) fn slice_geometry(points: &[SlicePoint]) -> SliceGeometry {
    let (x_lo, x_hi) = super::bounds(points.iter().map(|p| p.raw));
    let (y_lo, y_hi) = super::bounds(points.iter().map(|p| p.value));
    let markers = points
        .iter()
        .map(|p| P::new(norm(p.raw, x_lo, x_hi), norm(p.value, y_lo, y_hi)))
        .collect();
    SliceGeometry {
        markers,
        x_range: (x_lo, x_hi),
        y_range: (y_lo, y_hi),
    }
}

/// Encodes a typed value to a scalar (categoricals/booleans by index).
#[allow(
    clippy::cast_precision_loss,
    reason = "parameter magnitudes shown in a GUI are far within f64's exact-integer range"
)]
fn encode(value: &ParamValue) -> f64 {
    match value {
        ParamValue::F64(x) => *x,
        ParamValue::I64(x) => *x as f64,
        ParamValue::Cat(i) => f64::from(*i),
        ParamValue::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "geometry maps exact hand-computed constants"
)]
mod tests {
    use super::{slice_geometry, slice_points};
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::space::ParamValue;
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, TrialState};

    fn trial(number: u64, lr: f64, value: f64) -> FrozenTrial {
        let mut t = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(0),
            0,
        );
        t.state = TrialState::Complete;
        t.params.insert("lr", ParamValue::F64(lr));
        t.values = Some(vec![value]);
        t
    }

    #[test]
    fn points_pair_the_param_with_the_objective() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        view.upsert(trial(0, 0.1, 5.0));
        view.upsert(trial(1, 0.3, 1.0));
        let points = slice_points(&view, "lr", 0);
        assert_eq!(points.len(), 2);
        let geo = slice_geometry(&points);
        assert_eq!(geo.x_range, (0.1, 0.3));
        assert_eq!(geo.y_range, (1.0, 5.0));
        assert_eq!(geo.markers[0], super::P::new(0.0, 1.0));
        assert_eq!(geo.markers[1], super::P::new(1.0, 0.0));
    }

    #[test]
    fn a_missing_param_yields_no_points() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        view.upsert(trial(0, 0.1, 5.0));
        assert_eq!(
            slice_points(&view, "nonexistent", 0),
            [] as [crate::geometry::slice::SlicePoint; 0]
        );
    }

    #[test]
    fn the_demo_slices_its_learning_rate() {
        let data = &demo::demo_studies()[0];
        let points = slice_points(&data.view, "lr", 0);
        assert!(points.len() >= 3, "several trials set lr");
    }

    #[test]
    fn a_trial_with_wrong_objective_arity_is_omitted_from_scalar_slice() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        let mut wrong = trial(0, 0.1, 5.0);
        wrong.values = Some(vec![5.0, 6.0]);
        view.upsert(wrong);

        assert!(
            slice_points(&view, "lr", 0).is_empty(),
            "a scalar slice must not accept a multi-objective trial"
        );
    }
}
