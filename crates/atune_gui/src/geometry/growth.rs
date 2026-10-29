//! View 8 — bounds over time for an open search space.
//!
//! For one chosen numeric parameter, the range each trial was **actually
//! drawn from**, plotted against the trial number — the strip that makes a
//! grown bound visible. The data source is deliberately the per-trial
//! recorded distributions rather than any policy replay: the record is the
//! authoritative account of what each trial saw (`docs/concepts/determinism.md`,
//! "recorded ⊆ replayed"), it exists for closed studies too (where the strip
//! is simply flat), and it needs nothing this `wasm32`-clean crate cannot
//! have.

use super::shared::P;
use atune_core::space::Distribution;
use atune_core::study::StudyView;

/// One trial's recorded range for the chosen parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BoundsAt {
    /// The trial number (the x-axis).
    pub number: u64,
    /// The recorded lower bound.
    pub low: f64,
    /// The recorded upper bound.
    pub high: f64,
}

/// The `(number, low, high)` series for `param` over the finished trials, in
/// trial-number order. Numeric parameters only — a categorical has no bounds
/// to plot — and only trials that recorded a distribution for `param`
/// contribute, so a define-by-run study that skipped the parameter for a
/// while shows a gap-free series of what was actually drawn.
#[expect(
    clippy::cast_precision_loss,
    reason = "integer bounds shown in a GUI are far within f64's exact-integer range"
)]
pub(crate) fn bounds_series(view: &StudyView, param: &str) -> Vec<BoundsAt> {
    let mut series: Vec<BoundsAt> = view
        .all()
        .filter(|t| t.state.is_finished())
        .filter_map(|t| {
            let (low, high) = match t.distributions.get(param)? {
                Distribution::Float { low, high, .. } => (*low, *high),
                Distribution::Int { low, high, .. } => (*low as f64, *high as f64),
                Distribution::Cat { .. } | Distribution::Bool => return None,
            };
            (low.is_finite() && high.is_finite()).then_some(BoundsAt {
                number: t.number.get(),
                low,
                high,
            })
        })
        .collect();
    series.sort_by_key(|b| b.number);
    series
}

/// The screen-independent geometry of a bounds-over-time strip.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BoundsGeometry {
    /// The lower-bound step line, one vertex per trial.
    pub lows: Vec<P>,
    /// The upper-bound step line, one vertex per trial.
    pub highs: Vec<P>,
    /// The trial numbers spanned, `(first, last)`.
    pub x_range: (f64, f64),
    /// The value range spanned by the widest recorded bounds, `(lo, hi)`.
    pub y_range: (f64, f64),
}

/// Maps a bounds series into the normalized plot box. The y-range is the
/// union of every recorded range, so the seed range and the widest grown
/// range are both on screen and a flat (never-grown) strip reads as two
/// horizontal lines.
#[expect(
    clippy::cast_precision_loss,
    reason = "trial numbers shown in a GUI are far within f64's exact-integer range"
)]
pub(crate) fn bounds_geometry(series: &[BoundsAt]) -> BoundsGeometry {
    let (x_lo, x_hi) = super::shared::bounds(series.iter().map(|b| b.number as f64));
    let (y_lo, y_hi) = super::shared::bounds(series.iter().flat_map(|b| [b.low, b.high]));
    let place = |b: &BoundsAt, value: f64| {
        P::new(
            super::shared::norm(b.number as f64, x_lo, x_hi),
            super::shared::norm(value, y_lo, y_hi),
        )
    };
    BoundsGeometry {
        lows: series.iter().map(|b| place(b, b.low)).collect(),
        highs: series.iter().map(|b| place(b, b.high)).collect(),
        x_range: (x_lo, x_hi),
        y_range: (y_lo, y_hi),
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests compare exact normalized coordinates"
)]
mod tests {
    use super::{BoundsAt, bounds_geometry, bounds_series};
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::space::{Distribution, ParamValue};
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, TrialState};

    const STUDY: StudyId = StudyId::new(0);

    fn trial(number: u64, high: f64) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![1.0]);
        trial.params.insert("x", ParamValue::F64(1.0));
        trial.distributions.insert(
            "x".to_owned(),
            Distribution::try_new_with_float(0.0, high).unwrap(),
        );
        trial
    }

    /// A grown study's strip: per-trial recorded ranges in trial order, with
    /// the y-range spanning seed and widest alike.
    #[test]
    fn a_grown_bound_produces_a_rising_strip() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(0, 10.0));
        view.upsert(trial(1, 10.0));
        view.upsert(trial(2, 20.0));
        let series = bounds_series(&view, "x");
        assert_eq!(
            series,
            vec![
                BoundsAt {
                    number: 0,
                    low: 0.0,
                    high: 10.0
                },
                BoundsAt {
                    number: 1,
                    low: 0.0,
                    high: 10.0
                },
                BoundsAt {
                    number: 2,
                    low: 0.0,
                    high: 20.0
                },
            ]
        );
        let geo = bounds_geometry(&series);
        assert_eq!(geo.y_range, (0.0, 20.0), "the union of every range");
        assert_eq!(geo.highs[0].y, 0.5, "the seed ceiling sits mid-box");
        assert_eq!(geo.highs[2].y, 1.0, "the grown ceiling tops the box");
        assert!(geo.lows.iter().all(|p| p.y == 0.0), "the floor never moved");
    }

    /// A categorical has no bounds; an absent parameter contributes nothing.
    #[test]
    fn non_numeric_and_absent_parameters_are_empty() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let mut t = trial(0, 10.0);
        t.distributions.insert(
            "algo".to_owned(),
            Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap(),
        );
        view.upsert(t);
        assert_eq!(bounds_series(&view, "algo"), [] as [BoundsAt; 0]);
        assert_eq!(bounds_series(&view, "missing"), [] as [BoundsAt; 0]);
    }
}
