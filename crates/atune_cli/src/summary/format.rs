//! Value and cell formatting shared by both viewers: the normalization onto a
//! chart axis, the `f64`, objective, parameter and state renderings, and the
//! per-parameter scatter coordinate.

use atune::space::{Distribution, ParamValue};
use atune::trial::FrozenTrial;

use crate::common;

/// Normalizes `value` into `[0, 1]` over `[lo, hi]`, centring a degenerate range
/// at `0.5` so a constant series never divides by zero.
///
/// Shared by both viewers, and that is the point: this used to be written out
/// separately in `report`'s SVG geometry and in `top`'s sparkline, with a third
/// copy in `atune_gui`, and the three did not agree. The direct
/// `(value - lo) / (hi - lo)` is wrong in two ways that a chart hides rather
/// than reports.
///
/// A range as wide as `[-f64::MAX, f64::MAX]` is legal —
/// [`Distribution::try_new_with_float`] requires only that both bounds are finite, and
/// nothing bounds their difference — so `hi - lo` can overflow to infinity.
/// `value - lo` then overflows with it and the quotient is `inf / inf`, which is
/// `NaN`: in the report that reaches the document as `cx="NaN"`, which the
/// non-finite filters around the chart cannot catch because they check the
/// *inputs* and this is manufactured from two finite ones. When the span
/// overflows, every operand is scaled by the largest magnitude first, so the
/// division is between finite numbers and both endpoints stay reachable — the
/// same technique, for the same reason, as `atune_core::space::distribution`'s
/// `ratio`.
///
/// The degeneracy test is on the span's *sign*. An absolute `f64::EPSILON`
/// threshold — which is what `report` and `top` each used — is a bound on the
/// span's value rather than on its significance, so it flattened any
/// small-magnitude series (a loss around `1e-20`, say) into one mid-height line
/// however much it actually varied.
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
    // A non-finite `value` (a diverged objective the caller did not filter)
    // lands here too, and is centred rather than plotted.
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Formats an `f64` the way both viewers show a value: shortest round-tripping
/// for a finite number, and readable words for the non-finite cases (a raw
/// `inf`/`NaN` is clearer in a report than a blank cell).
pub(crate) fn format_f64(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_owned()
    } else if value.is_infinite() {
        if value < 0.0 { "-inf" } else { "inf" }.to_owned()
    } else {
        format!("{value}")
    }
}

/// A trial's objective, formatted for a one-line cell: `f = v` for a single
/// objective, `[a, b]` for several, `—` when it has none yet.
pub(crate) fn objective_cell(trial: &FrozenTrial) -> String {
    match trial.objective_value() {
        Some([value]) => format_f64(*value),
        Some(values) => format!(
            "[{}]",
            values
                .iter()
                .map(|v| format_f64(*v))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        None => "—".to_owned(),
    }
}

/// A trial's parameters as `name=value, …`, sorted by name, categoricals by
/// label — identical to what `atune best`/`run` render.
pub(crate) fn params_inline(trial: &FrozenTrial) -> String {
    trial
        .params
        .iter()
        .map(|(name, value)| {
            format!(
                "{name}={}",
                common::render_value(trial.distributions.get(name), value)
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// A numeric x-coordinate and an axis label for one parameter value, for the
/// per-parameter scatter in `atune report`.
///
/// Numerics use their own value (log10 when the parameter is log-scaled and the
/// value is positive, so a log range spreads out rather than bunching against
/// zero); a boolean is `0`/`1`; a categorical is its choice index, labelled by
/// the choice name. Total: an unknown categorical index falls back to `#index`.
pub(crate) fn param_point(dist: Option<&Distribution>, value: &ParamValue) -> (f64, String) {
    match value {
        ParamValue::F64(value) => float_param_point(dist, *value),
        ParamValue::I64(value) => integer_param_point(dist, *value),
        ParamValue::Bool(b) => (if *b { 1.0 } else { 0.0 }, b.to_string()),
        ParamValue::Cat(index) => {
            let label = common::render_value(dist, value);
            (f64::from(*index), label)
        }
    }
}

/// The plotted coordinate and label for one floating-point parameter.
fn float_param_point(dist: Option<&Distribution>, value: f64) -> (f64, String) {
    let log = matches!(dist, Some(Distribution::Float { log: true, .. }));
    let x = if log && value > 0.0 {
        value.log10()
    } else {
        value
    };
    (x, format_f64(value))
}

/// The plotted coordinate and label for one integer parameter.
fn integer_param_point(dist: Option<&Distribution>, value: i64) -> (f64, String) {
    let log = matches!(dist, Some(Distribution::Int { log: true, .. }));
    #[expect(clippy::cast_precision_loss, reason = "display coordinate only")]
    let raw = value as f64;
    let x = if log && raw > 0.0 { raw.log10() } else { raw };
    (x, value.to_string())
}

/// Why a single-objective study has no best trial, in the words `best`, the
/// `run` summary and `top` all use. `any_complete` tells "nothing has
/// completed" apart from "every completed trial scored NaN", which the
/// ranking skips.
pub(crate) const fn no_best_reason(any_complete: bool) -> &'static str {
    if any_complete {
        "no best trial: no completed trial has a non-NaN objective value"
    } else {
        "no completed trials yet"
    }
}

#[cfg(test)]
mod tests {
    use super::{float_param_point, integer_param_point};
    use atune::space::{Distribution, Scale};

    #[test]
    fn float_param_points_use_log_scale_only_for_positive_log_values() {
        let log = Distribution::try_new_with_float_options(1.0, 100.0, Scale::Log, None)
            .expect("valid log float distribution");
        assert_eq!(float_param_point(Some(&log), 10.0), (1.0, "10".to_owned()));

        let linear =
            Distribution::try_new_with_float(0.0, 100.0).expect("valid linear float distribution");
        assert_eq!(
            float_param_point(Some(&linear), 10.0),
            (10.0, "10".to_owned())
        );
        assert_eq!(float_param_point(Some(&log), 0.0), (0.0, "0".to_owned()));
    }

    #[test]
    fn integer_param_points_use_log_scale_only_for_positive_log_values() {
        let log = Distribution::try_new_with_int_options(1, 100, Scale::Log, 1)
            .expect("valid log integer distribution");
        assert_eq!(integer_param_point(Some(&log), 10), (1.0, "10".to_owned()));

        let linear =
            Distribution::try_new_with_int(0, 100).expect("valid linear integer distribution");
        assert_eq!(
            integer_param_point(Some(&linear), 10),
            (10.0, "10".to_owned())
        );
        assert_eq!(integer_param_point(Some(&log), 0), (0.0, "0".to_owned()));
    }
}
