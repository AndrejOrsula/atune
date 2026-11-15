//! The report's inline SVG charts: the plot geometry, the per-parameter
//! scatter series, and the chart drawing itself.

use atune::trial::TrialState;

use crate::summary::{self, StudySummary};

// ------------------------------------------------------------- chart geometry

/// The SVG chart viewBox width, in user units.
const CHART_W: f64 = 760.0;
/// The SVG chart viewBox height, in user units.
const CHART_H: f64 = 260.0;
/// Left margin (room for the y-axis tick labels).
const M_LEFT: f64 = 64.0;
/// Right margin.
const M_RIGHT: f64 = 20.0;
/// Top margin.
const M_TOP: f64 = 20.0;
/// Bottom margin (room for the x-axis tick labels).
const M_BOTTOM: f64 = 40.0;

/// Maps a fraction in `[0, 1]` to an x pixel inside the plot area.
fn plot_x(frac: f64) -> f64 {
    M_LEFT + frac * (CHART_W - M_LEFT - M_RIGHT)
}

/// Maps a fraction in `[0, 1]` to a y pixel (0 at the bottom axis).
fn plot_y(frac: f64) -> f64 {
    CHART_H - M_BOTTOM - frac * (CHART_H - M_TOP - M_BOTTOM)
}

/// The min and max of a data series (both `0.0` for an empty one — never used).
fn minmax(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
    })
}

/// A pixel coordinate, fixed to two decimals so the SVG is deterministic.
fn coord(value: f64) -> String {
    format!("{value:.2}")
}

/// The `(param x, objective)` scatter points for one parameter over the
/// completed trials that set it.
pub(super) fn param_points(summary: &StudySummary, name: &str) -> Vec<(f64, f64)> {
    summary
        .trials
        .iter()
        .filter(|trial| trial.state == TrialState::Complete)
        .filter_map(|trial| {
            let value = trial.params.get(name)?;
            let objective = trial.single_objective_value()?;
            // A non-finite objective (`±inf` as well as `NaN`) cannot be a
            // chart coordinate and would poison the axis min/max.
            if !objective.is_finite() {
                return None;
            }
            let (x, _label) = summary::param_point(trial.distributions.get(name), value);
            Some((x, objective))
        })
        .collect()
}

/// Selects how a chart series is drawn.
#[derive(Clone, Copy)]
pub(super) enum Marks {
    /// Draws points connected by a polyline.
    Line,
    /// Draws points without connecting them.
    Points,
}

/// Draws a chart: axes, series marks, and numeric tick labels. Empty input
/// yields an empty-state paragraph rather than a blank SVG.
pub(super) fn chart_svg(points: &[(f64, f64)], marks: Marks) -> String {
    use core::fmt::Write as _;
    // Belt-and-braces: the series builders already drop non-finite objectives,
    // but a chart coordinate must never be `NaN`/`inf` (it emits invalid SVG
    // like `cy="NaN"`), so filter here too — no coordinate can escape.
    let points: Vec<(f64, f64)> = points
        .iter()
        .copied()
        .filter(|&(x, y)| x.is_finite() && y.is_finite())
        .collect();
    let points = points.as_slice();
    if points.is_empty() {
        return "<p class=\"empty\">No data.</p>".to_owned();
    }
    let (xmin, xmax) = minmax(points.iter().map(|p| p.0));
    let (ymin, ymax) = minmax(points.iter().map(|p| p.1));
    let mapped: Vec<(f64, f64)> = points
        .iter()
        .map(|&(x, y)| {
            (
                plot_x(summary::norm(x, xmin, xmax)),
                plot_y(summary::norm(y, ymin, ymax)),
            )
        })
        .collect();

    let mut svg = format!(
        "<svg class=\"chart\" viewBox=\"0 0 {CHART_W} {CHART_H}\" role=\"img\" \
         aria-label=\"chart\" preserveAspectRatio=\"xMidYMid meet\">"
    );
    // Axes.
    let _ = write!(
        svg,
        "<line class=\"axis\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" />",
        coord(plot_x(0.0)),
        coord(plot_y(0.0)),
        coord(plot_x(1.0)),
        coord(plot_y(0.0)),
    );
    let _ = write!(
        svg,
        "<line class=\"axis\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" />",
        coord(plot_x(0.0)),
        coord(plot_y(0.0)),
        coord(plot_x(0.0)),
        coord(plot_y(1.0)),
    );
    // The connecting line, for the (monotone) history curve.
    if matches!(marks, Marks::Line) && mapped.len() > 1 {
        let path = mapped
            .iter()
            .map(|&(x, y)| format!("{},{}", coord(x), coord(y)))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = write!(svg, "<polyline class=\"series\" points=\"{path}\" />");
    }
    // Points.
    for &(x, y) in &mapped {
        let _ = write!(
            svg,
            "<circle class=\"dot\" cx=\"{}\" cy=\"{}\" r=\"3\" />",
            coord(x),
            coord(y)
        );
    }
    // Numeric tick labels (min/max on each axis).
    let _ = write!(
        svg,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"start\">{}</text>",
        coord(plot_x(0.0)),
        coord(CHART_H - 14.0),
        super::document::esc(&summary::format_f64(xmin)),
    );
    let _ = write!(
        svg,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>",
        coord(plot_x(1.0)),
        coord(CHART_H - 14.0),
        super::document::esc(&summary::format_f64(xmax)),
    );
    let _ = write!(
        svg,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>",
        coord(M_LEFT - 8.0),
        coord(plot_y(0.0) + 4.0),
        super::document::esc(&summary::format_f64(ymin)),
    );
    let _ = write!(
        svg,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>",
        coord(M_LEFT - 8.0),
        coord(plot_y(1.0) + 4.0),
        super::document::esc(&summary::format_f64(ymax)),
    );
    svg.push_str("</svg>");
    svg
}
