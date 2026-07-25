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
//! The submodules are one per view, in the priority order of `:
//! [`history`], [`bands`] (the unique multi-seed view), [`parallel`],
//! [`importance`], [`pareto`], [`lineage`] (the unique PBT tree) and [`slice`].

pub(crate) mod bands;
pub(crate) mod history;
pub(crate) mod importance;
pub(crate) mod lineage;
pub(crate) mod parallel;
pub(crate) mod pareto;
pub(crate) mod slice;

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

/// Normalizes `value` into `[0, 1]` over `[lo, hi]`, centring a zero-width range
/// at `0.5` so a constant series never divides by zero (mirrors `atune report`'s
/// `norm`).
pub(crate) fn norm(value: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        0.5
    } else {
        (value - lo) / (hi - lo)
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
#[allow(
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
