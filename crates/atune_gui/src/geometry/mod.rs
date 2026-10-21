//! Pure chart geometry: data → normalized coordinates, no window, no GPU.
//!
//! Every function here is a pure function of a [`StudyView`](atune_core::study::StudyView)
//! (or the small derived inputs the app precomputes) that returns coordinates in
//! a normalized `[0, 1]` plot box with **y pointing up**. The eframe app maps
//! that box onto a screen [`egui::Rect`]; keeping the two apart is exactly what
//! makes the charts unit-testable with no window and no GPU — the same split
//! `atune report` uses for its inline-SVG geometry and `atune top` uses for its
//! `render_into`.
//!
//! The submodules are one per view, in priority order: [`history`], [`bands`]
//! (the unique multi-seed view), [`parallel`], [`importance`], [`pareto`],
//! [`lineage`] (the unique PBT tree) and [`slice`] — plus [`growth`], the
//! open-search-space bounds-over-time strip.

pub(crate) mod bands;
pub(crate) mod growth;
pub(crate) mod history;
pub(crate) mod importance;
pub(crate) mod lineage;
pub(crate) mod parallel;
pub(crate) mod pareto;
pub(crate) mod slice;

/// Encodes a typed value to the scalar its axis is normalized over.
#[expect(
    clippy::cast_precision_loss,
    reason = "parameter magnitudes shown in a GUI are far within f64's exact-integer range"
)]
pub(super) fn encode(value: &atune_core::space::ParamValue) -> f64 {
    use atune_core::space::ParamValue;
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

/// A point in the normalized `[0, 1]²` plot box, with **y pointing up** (`0` is
/// the bottom, `1` is the top). The app flips y when it maps onto a screen rect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct P {
    /// Horizontal position, `0` = left, `1` = right.
    pub x: f64,
    /// Vertical position, `0` = bottom, `1` = top.
    pub y: f64,
}

impl P {
    /// A normalized plot point.
    pub(crate) const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Normalizes `value` into `[0, 1]` over `[lo, hi]`, centring a degenerate range
/// at `0.5` so a constant series never divides by zero.
///
/// A copy of `atune_cli`'s `summary::norm`, which `atune report` and `atune top`
/// share, and it must stay one: the three viewers charting the same study must
/// place the same trial in the same place. The copy is not for want of a library
/// target — `atune_cli` has one — but because that library exports only `cli`,
/// with `summary` and every other module private, and because this crate builds
/// for `wasm32` where the host-only CLI cannot follow. The rest of this
/// comment is why the obvious one-line body is not the right body — the same
/// reasoning, recorded here as well, because the drift this guards against is
/// precisely someone reading the one-liner and thinking it is complete.
///
/// A zero-width range is not the only way the direct quotient fails. A range as
/// wide as `[-f64::MAX, f64::MAX]` is legal — `Distribution::float` requires
/// only that both bounds are finite, and nothing bounds their span — so
/// `hi - lo` can overflow to infinity, `value - lo` overflows with it, and the
/// quotient is `inf / inf`, which is `NaN`. Every caller here feeds the result
/// straight into a [`P`], so that `NaN` becomes a plot coordinate: the
/// `clamp(0.0, 1.0)` in the app does not rescue it, because clamping `NaN`
/// yields `NaN`. When the span overflows, every operand is scaled by the largest
/// magnitude first, so the division is between finite numbers and still reaches
/// both endpoints — the same technique, for the same reason, as
/// `atune_core::space::distribution`'s `ratio`.
pub(crate) fn norm(value: f64, lo: f64, hi: f64) -> f64 {
    let span = hi - lo;
    if span <= 0.0 {
        return 0.5;
    }
    let raw = if span.is_finite() {
        (value - lo) / span
    } else {
        // Non-zero: the three magnitudes cannot all be zero, or the span would
        // have been zero and returned above.
        let scale = lo.abs().max(hi.abs()).max(value.abs());
        (value / scale - lo / scale) / (hi / scale - lo / scale)
    };
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// The `(min, max)` of a series. Returns `(0.0, 1.0)` for an empty one so a
/// caller that maps against it never produces `NaN`.
pub(crate) fn bounds(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut seen = false;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for value in values.filter(|v| v.is_finite()) {
        seen = true;
        lo = lo.min(value);
        hi = hi.max(value);
    }
    if seen { (lo, hi) } else { (0.0, 1.0) }
}

/// The fraction `i / (n - 1)` a categorical/index axis maps to, centred at `0.5`
/// when there is a single item. Used to place trials along the x axis and axes
/// along a parallel-coordinates plot.
#[expect(
    clippy::cast_precision_loss,
    reason = "indices are small counts of trials/axes; f64 is exact far past any count a GUI renders"
)]
pub(crate) fn index_fraction(i: usize, n: usize) -> f64 {
    if n <= 1 {
        0.5
    } else {
        i as f64 / (n - 1) as f64
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "geometry maps exact hand-computed constants"
)]
mod tests {
    use super::norm;

    #[test]
    fn a_range_whose_span_overflows_still_yields_a_finite_coordinate() {
        // `Distribution::float(-f64::MAX, f64::MAX)` is a legal space: both
        // bounds are finite and nothing bounds their difference. The direct
        // quotient computes `inf / inf` at the upper endpoint and hands the
        // caller a `NaN` to plot with.
        let (lo, hi) = (-f64::MAX, f64::MAX);
        for value in [lo, 0.0, hi] {
            let mapped = norm(value, lo, hi);
            assert!(
                mapped.is_finite(),
                "norm({value}, {lo}, {hi}) must be a plottable coordinate, got {mapped}"
            );
            assert!((0.0..=1.0).contains(&mapped), "and inside the plot box");
        }
        // Both endpoints are still reached, so the scaled path is a rescue
        // rather than a collapse to the middle.
        assert_eq!(norm(lo, lo, hi), 0.0, "the low endpoint maps to the left");
        assert_eq!(norm(hi, lo, hi), 1.0, "the high endpoint maps to the right");
    }

    #[test]
    fn a_small_magnitude_series_is_spread_rather_than_flattened() {
        // The degeneracy test is on the span's sign, not on an absolute epsilon:
        // a loss that varies from `1e-20` to `3e-20` varies threefold and must
        // chart as such.
        assert_eq!(norm(1e-20, 1e-20, 3e-20), 0.0);
        assert_eq!(norm(3e-20, 1e-20, 3e-20), 1.0);
        // The midpoint is a binary fraction of an inexact ratio, so it lands
        // *at* the middle rather than exactly on it; what matters is that the
        // three are distinct, not that the middle one is a round number.
        assert!((norm(2e-20, 1e-20, 3e-20) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_constant_series_is_still_centred() {
        assert_eq!(norm(7.0, 7.0, 7.0), 0.5, "a zero-width range centres");
        assert_eq!(norm(7.0, 9.0, 3.0), 0.5, "so does an inverted one");
    }
}
