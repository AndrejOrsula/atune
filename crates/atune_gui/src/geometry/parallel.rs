//! View 3 — parallel coordinates.
//!
//! Each completed trial is a polyline crossing one vertical axis per
//! hyperparameter (plus a final objective axis) at its value on that axis;
//! reading the bundle shows which regions of the joint space the good trials
//! occupy. Axes are the parameters present in **every** completed trial (the
//! intersection space, in name order), each numeric value encoded to a scalar
//! (categoricals by choice index, booleans as `0/1`) and normalized over the
//! observed range.

use atune_core::space::ParamValue;
use atune_core::study::StudyView;

/// One vertical axis: a parameter (or the trailing objective), with the value
/// range it spans.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Axis {
    /// The axis label (a parameter name, or `"objective"`).
    pub name: String,
    /// The lowest encoded value observed on this axis.
    pub lo: f64,
    /// The highest encoded value observed on this axis.
    pub hi: f64,
}

/// One trial's polyline: its normalized position on each axis, plus its raw
/// objective value (so the app can colour the line by objective).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParallelLine {
    /// Normalized `[0, 1]` position on each axis, aligned with [`ParallelCoords::axes`].
    pub coords: Vec<f64>,
    /// The raw objective value, for colouring.
    pub objective: f64,
}

/// The whole parallel-coordinates plot.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParallelCoords {
    /// The axes, left to right: the intersection parameters then `objective`.
    pub axes: Vec<Axis>,
    /// One polyline per completed trial that has a value on every axis.
    pub lines: Vec<ParallelLine>,
    /// The objective range, `(lo, hi)`, for the colour legend.
    pub obj_range: (f64, f64),
}

/// Builds the parallel-coordinates plot for objective `obj`.
pub(crate) fn parallel_coords(view: &StudyView, obj: usize) -> ParallelCoords {
    let objective_count = view.directions().len();
    let trials: Vec<&atune_core::trial::FrozenTrial> = view
        .completed()
        .filter(|t| {
            t.objective_value().is_some_and(|values| {
                values.len() == objective_count
                    && values.get(obj).is_some_and(|value| value.is_finite())
            })
        })
        .collect();

    // The intersection parameter names, in name order, that encode to a scalar
    // on every trial.
    let names = intersection_params(&trials);

    // Per-axis observed range (parameters, then the objective).
    let mut axes: Vec<Axis> = names
        .iter()
        .map(|name| {
            let (lo, hi) =
                super::bounds(trials.iter().filter_map(|t| t.params.get(name).map(encode)));
            Axis {
                name: name.clone(),
                lo,
                hi,
            }
        })
        .collect();
    let (obj_lo, obj_hi) = super::bounds(trials.iter().filter_map(|t| objective(t, obj)));
    axes.push(Axis {
        name: "objective".to_owned(),
        lo: obj_lo,
        hi: obj_hi,
    });

    let lines = trials
        .iter()
        .map(|t| {
            let mut coords: Vec<f64> = names
                .iter()
                .zip(&axes)
                .map(|(name, axis)| {
                    t.params
                        .get(name)
                        .map(encode)
                        .map_or(0.5, |v| super::norm(v, axis.lo, axis.hi))
                })
                .collect();
            let objective = objective(t, obj).unwrap_or(f64::NAN);
            coords.push(super::norm(objective, obj_lo, obj_hi));
            ParallelLine { coords, objective }
        })
        .collect();

    ParallelCoords {
        axes,
        lines,
        obj_range: (obj_lo, obj_hi),
    }
}

/// The parameter names present on every trial, in name order.
fn intersection_params(trials: &[&atune_core::trial::FrozenTrial]) -> Vec<String> {
    let Some(first) = trials.first() else {
        return Vec::new();
    };
    first
        .params
        .names()
        .filter(|name| trials.iter().all(|t| t.params.contains(name)))
        .cloned()
        .collect()
}

/// A trial's objective-`obj` value, if finite.
fn objective(trial: &atune_core::trial::FrozenTrial, obj: usize) -> Option<f64> {
    trial
        .objective_value()
        .and_then(|v| v.get(obj))
        .copied()
        .filter(|v| v.is_finite())
}

/// Encodes a typed value to the scalar its axis is normalized over
/// (categoricals by choice index, booleans as `0/1`).
#[expect(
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
    use super::parallel_coords;
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::space::ParamValue;
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, TrialState};

    fn trial(number: u64, lr: f64, width: i64, value: f64) -> FrozenTrial {
        let mut t = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(0),
            0,
        );
        t.state = TrialState::Complete;
        t.params.insert("lr", ParamValue::F64(lr));
        t.params.insert("width", ParamValue::I64(width));
        t.values = Some(vec![value]);
        t
    }

    #[test]
    fn axes_are_the_intersection_params_plus_the_objective() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        view.upsert(trial(0, 0.1, 16, 5.0));
        view.upsert(trial(1, 0.2, 32, 3.0));
        let pc = parallel_coords(&view, 0);
        let names: Vec<&str> = pc.axes.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["lr", "width", "objective"]);
        assert_eq!(pc.lines.len(), 2);
        // Each line crosses every axis (params + objective).
        assert!(pc.lines.iter().all(|l| l.coords.len() == 3));
        // lr axis: 0.1 → 0.0, 0.2 → 1.0 over its range.
        assert_eq!(pc.lines[0].coords[0], 0.0);
        assert_eq!(pc.lines[1].coords[0], 1.0);
    }

    #[test]
    fn the_demo_has_several_axes() {
        let data = &demo::demo_studies()[0];
        let pc = parallel_coords(&data.view, 0);
        assert!(
            pc.axes.len() >= 3,
            "several hyperparameters plus the objective"
        );
        assert_ne!(pc.lines, [] as [crate::geometry::parallel::ParallelLine; 0]);
    }

    #[test]
    fn a_trial_with_wrong_objective_arity_is_omitted_from_scalar_coordinates() {
        let mut view = StudyView::new(StudyId::new(0), vec![Direction::Minimize], None);
        let mut wrong = trial(0, 0.1, 16, 5.0);
        wrong.values = Some(vec![5.0, 6.0]);
        view.upsert(wrong);

        assert!(
            parallel_coords(&view, 0).lines.is_empty(),
            "a scalar coordinate plot must not accept a multi-objective trial"
        );
    }
}
