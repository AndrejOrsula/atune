//! View 4 — parameter importance (PED-ANOVA).
//!
//! A horizontal bar chart of the study's hyperparameter importances. The values
//! are precomputed by the app with
//! [`atune::importance::param_importances`](atune::importance::param_importances)
//! and [`normalized`](atune::importance::normalized) (they sum to one), most
//! important first; this module only turns them into bar geometry, so the
//! heavy-math dependency stays out of the pure layer.

/// One importance bar.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ImportanceBar {
    /// The parameter name.
    pub name: String,
    /// Its (normalized) importance in `[0, 1]`.
    pub value: f64,
    /// Bar length relative to the largest importance, or zero if all values are zero.
    pub frac: f64,
}

/// Turns `(name, importance)` pairs — already most-important-first — into bars.
///
/// `frac` is each value divided by the maximum, so the chart reads clearly even
/// when one parameter dominates. An empty input yields no bars.
pub(crate) fn importance_bars(importances: &[(String, f64)]) -> Vec<ImportanceBar> {
    let max = importances
        .iter()
        .map(|(_, v)| *v)
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    importances
        .iter()
        .map(|(name, value)| {
            let frac = if max > 0.0 { value / max } else { 0.0 };
            ImportanceBar {
                name: name.clone(),
                value: *value,
                frac,
            }
        })
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "geometry maps exact hand-computed constants"
)]
mod tests {
    use super::importance_bars;
    use crate::demo;
    use crate::geometry::importance::ImportanceBar;

    #[test]
    fn the_top_bar_fills_the_axis() {
        let importances = vec![
            ("lr".to_owned(), 0.6),
            ("momentum".to_owned(), 0.3),
            ("dropout".to_owned(), 0.0),
        ];
        let bars = importance_bars(&importances);
        let [first, second, third] = bars.as_slice() else {
            panic!("expected three importance bars");
        };
        assert_eq!(first.frac, 1.0, "the most important bar is full width");
        assert_eq!(second.frac, 0.5);
        assert_eq!(third.frac, 0.0);
    }

    #[test]
    fn an_empty_input_yields_no_bars() {
        assert_eq!(importance_bars(&[]), [] as [ImportanceBar; 0]);
    }

    #[test]
    fn the_demo_importances_are_ranked_and_lr_dominates() {
        let data = &demo::demo_studies()[0];
        let bars = importance_bars(&data.importances);
        assert!(
            !bars.is_empty(),
            "the demo computes real PED-ANOVA importances"
        );
        // Precomputed most-important-first, so the first bar is the widest.
        assert_eq!(bars[0].frac, 1.0);
        assert_eq!(
            bars[0].name, "lr",
            "lr drives the demo objective by construction"
        );
    }
}
