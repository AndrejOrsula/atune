//! The custom objective: a [`Formula`] on the fixed box `[-5, 5]²`.
//!
//! The module also holds the grid statistics the page, the heatmap, and the
//! simulated training curve need, and the brush that draws valleys and hills
//! into the formula.

use crate::formula::{Formula, MAX_LEN};

/// Lower bound of both axes.
pub const LOW: f64 = -5.0;

/// Upper bound of both axes.
pub const HIGH: f64 = 5.0;

/// Points per axis of the grid a landscape is checked and scanned on.
pub const SCAN: usize = 129;

/// The most valleys or hills one stroke adds.
pub const MAX_STROKE: usize = 32;

/// The formula the custom function starts from: a shallow bowl with one
/// off-centre well, written the way the brush writes its terms.
pub const DEFAULT_FORMULA: &str = "0.1*(x^2 + y^2) - 3*exp(-((x - 2)^2 + (y + 1)^2)/2)";

/// What the brush adds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BrushKind {
    /// A Gaussian dip.
    Valley,
    /// A Gaussian bump.
    Hill,
}

impl BrushKind {
    /// Every kind, in display order.
    pub const ALL: [Self; 2] = [Self::Valley, Self::Hill];

    /// The stable identifier used in form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Valley => "valley",
            Self::Hill => "hill",
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.slug() == slug)
    }
}

/// How wide the brush is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BrushSize {
    /// Radius 0.4.
    Small,
    /// Radius 0.8.
    Medium,
    /// Radius 1.6.
    Large,
}

impl BrushSize {
    /// Every size, in display order.
    pub const ALL: [Self; 3] = [Self::Small, Self::Medium, Self::Large];

    /// The stable identifier used in form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|size| size.slug() == slug)
    }

    /// The Gaussian's radius in parameter units: a term falls to `1/e` of its
    /// depth at this distance from its centre.
    #[must_use]
    pub const fn radius(self) -> f64 {
        match self {
            Self::Small => 0.4,
            Self::Medium => 0.8,
            Self::Large => 1.6,
        }
    }
}

/// A custom function, checked finite on the scan grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Landscape {
    formula: Formula,
    lowest: [[f64; 2]; 1],
    min: f64,
    max: f64,
}

impl Landscape {
    /// Compiles `source` and scans it on the [`SCAN`] × [`SCAN`] grid of the
    /// box.
    ///
    /// # Errors
    ///
    /// The source is not a formula, or the function is not finite at a grid
    /// point; the message says where.
    pub fn parse(source: &str) -> Result<Self, String> {
        let formula = Formula::parse(source).map_err(|error| error.to_string())?;
        let mut lowest = [0.0, 0.0];
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for j in 0..SCAN {
            let y = grid(j);
            for i in 0..SCAN {
                let x = grid(i);
                let value = formula.evaluate(x, y);
                if !value.is_finite() {
                    return Err(format!(
                        "f is not finite at x = {}, y = {} (it is {value})",
                        short(x),
                        short(y)
                    ));
                }
                if value < min {
                    min = value;
                    lowest = [x, y];
                }
                max = max.max(value);
            }
        }
        Ok(Self {
            formula,
            lowest: [lowest],
            min,
            max,
        })
    }

    /// The default custom function.
    #[must_use]
    #[expect(
        clippy::missing_panics_doc,
        clippy::expect_used,
        reason = "the default formula is a constant that a test parses"
    )]
    pub fn new() -> Self {
        Self::parse(DEFAULT_FORMULA).expect("the default formula parses")
    }

    /// The formula's source text.
    #[must_use]
    pub fn source(&self) -> &str {
        self.formula.source()
    }

    /// Evaluates the function at `(x, y)`.
    #[must_use]
    pub fn evaluate(&self, x: f64, y: f64) -> f64 {
        self.formula.evaluate(x, y)
    }

    /// The scan grid's lowest point (the first one on a tie).
    #[must_use]
    pub const fn lowest(&self) -> &[[f64; 2]] {
        &self.lowest
    }

    /// The scan grid's lowest value.
    #[must_use]
    pub const fn lowest_value(&self) -> f64 {
        self.min
    }

    /// The scan grid's highest value.
    #[must_use]
    pub const fn highest_value(&self) -> f64 {
        self.max
    }

    /// The loss a simulated training run starts from: a quarter of the grid's
    /// range above its highest value, since the function may peak between
    /// grid points.
    #[must_use]
    pub fn ceiling(&self) -> f64 {
        self.max + 0.25 * (self.max - self.min).max(1.0)
    }

    /// Appends one Gaussian term per stroke point, each `0.4` of the grid's
    /// current range deep (1 for a flat function) with the brush's radius.
    ///
    /// # Errors
    ///
    /// The stroke is empty, or the longer formula no longer fits
    /// [`MAX_LEN`] or fails to parse.
    pub fn with_stroke(
        &self,
        kind: BrushKind,
        size: BrushSize,
        points: &[[f64; 2]],
    ) -> Result<Self, String> {
        use core::fmt::Write as _;

        if points.is_empty() {
            return Err("the stroke has no points".to_owned());
        }
        let span = self.max - self.min;
        let depth = round_significant(if span > 1e-9 { 0.4 * span } else { 1.0 }, 2);
        let radius = size.radius();
        let width = round_significant(radius * radius, 3);
        let sign = match kind {
            BrushKind::Valley => '-',
            BrushKind::Hill => '+',
        };
        let mut source = self.source().to_owned();
        for [x, y] in points.iter().take(MAX_STROKE) {
            // Writing to a `String` cannot fail.
            let _ = write!(
                source,
                " {sign} {depth}*exp(-({} + {})/{width})",
                squared('x', round_decimals(*x, 2)),
                squared('y', round_decimals(*y, 2)),
            );
        }
        if source.len() > MAX_LEN {
            return Err(format!(
                "the formula would be longer than {MAX_LEN} characters; edit it or start a new one"
            ));
        }
        Self::parse(&source)
    }
}

impl Default for Landscape {
    fn default() -> Self {
        Self::new()
    }
}

/// `(v - c)^2`, `(v + c)^2`, or `v^2` for a centre at 0.
fn squared(variable: char, centre: f64) -> String {
    if centre > 0.0 {
        format!("({variable} - {centre})^2")
    } else if centre < 0.0 {
        format!("({variable} + {})^2", -centre)
    } else {
        format!("{variable}^2")
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "grid indices are at most a few hundred"
)]
fn grid(index: usize) -> f64 {
    LOW + (HIGH - LOW) * index as f64 / (SCAN - 1) as f64
}

fn round_decimals(value: f64, decimals: i32) -> f64 {
    let scale = 10_f64.powi(decimals);
    let rounded = (value * scale).round() / scale;
    // No negative zero in the text.
    rounded + 0.0
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a finite positive float's decimal exponent fits i32"
)]
fn round_significant(value: f64, digits: i32) -> f64 {
    if !value.is_normal() {
        return value;
    }
    let exponent = value.abs().log10().floor() as i32;
    round_decimals(value, digits - 1 - exponent)
}

/// A short decimal rendering for messages: at most four decimals.
#[must_use]
pub fn short(value: f64) -> String {
    let text = format!("{value:.4}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" {
        "0".to_owned()
    } else {
        text.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::{BrushKind, BrushSize, DEFAULT_FORMULA, HIGH, LOW, Landscape, MAX_STROKE};

    #[test]
    fn the_default_has_its_well_near_two_minus_one() {
        let landscape = Landscape::new();
        assert_eq!(landscape.source(), DEFAULT_FORMULA);
        let [[x, y]] = landscape.lowest() else {
            panic!("one lowest point")
        };
        assert!(
            (x - 1.875).abs() < 0.2 && (y + 0.9375).abs() < 0.2,
            "{x}, {y}"
        );
        assert!(landscape.lowest_value() < -2.0);
        assert!(landscape.ceiling() > landscape.highest_value());
        // The four corners are the highest points of the bowl.
        let corner = landscape.evaluate(HIGH, HIGH);
        assert!((landscape.highest_value() - corner).abs() < 0.1);
    }

    #[test]
    fn a_function_must_be_finite_on_the_grid() {
        let error = Landscape::parse("1 / x").unwrap_err();
        assert!(error.contains("not finite at x = 0, y = -5"), "{error}");
        let error = Landscape::parse("log(x)").unwrap_err();
        assert!(error.contains("x = -5"), "{error}");
        assert!(
            Landscape::parse("sin(")
                .unwrap_err()
                .starts_with("column 5")
        );
        // Singular only off the grid: accepted, and the run reports it then.
        Landscape::parse("1 / (x - 0.01)").expect("singularity outside sampled grid is accepted");
    }

    #[test]
    fn strokes_append_terms_that_dig_and_raise() {
        let flat = Landscape::parse("0").unwrap();
        let valley = flat
            .with_stroke(BrushKind::Valley, BrushSize::Medium, &[[1.234, -2.0]])
            .unwrap();
        assert_eq!(
            valley.source(),
            "0 - 1*exp(-((x - 1.23)^2 + (y + 2)^2)/0.64)"
        );
        let [[x, y]] = valley.lowest() else { panic!() };
        assert!(
            (x - 1.25).abs() < 0.05 && (y + 2.0).abs() < 0.05,
            "{x}, {y}"
        );
        assert!((valley.lowest_value() + 1.0).abs() < 0.01);
        let hill = valley
            .with_stroke(BrushKind::Hill, BrushSize::Small, &[[0.0, 0.0]])
            .unwrap();
        // 0.4 of the range (≈ 1) deep.
        assert!(
            hill.source().ends_with(" + 0.4*exp(-(x^2 + y^2)/0.16)"),
            "{}",
            hill.source()
        );
        assert!((hill.evaluate(0.0, 0.0) - 0.4).abs() < 1e-3);
        // A stroke adds at most MAX_STROKE terms.
        let points = vec![[0.5, 0.5]; MAX_STROKE + 5];
        let long = flat
            .with_stroke(BrushKind::Hill, BrushSize::Large, &points)
            .unwrap();
        assert_eq!(long.source().matches("exp").count(), MAX_STROKE);
        flat.with_stroke(BrushKind::Hill, BrushSize::Large, &[])
            .expect_err("empty stroke must fail");
    }

    #[test]
    #[expect(clippy::cast_precision_loss, reason = "at most 32 points")]
    fn a_full_formula_refuses_more_strokes() {
        let mut landscape = Landscape::parse("0").unwrap();
        let points: Vec<[f64; 2]> = (0..MAX_STROKE)
            .map(|i| [LOW + 0.3 * i as f64, HIGH - 0.3 * i as f64])
            .collect();
        let mut refused = None;
        for _ in 0..10 {
            match landscape.with_stroke(BrushKind::Valley, BrushSize::Small, &points) {
                Ok(next) => landscape = next,
                Err(error) => {
                    refused = Some(error);
                    break;
                }
            }
        }
        let error = refused.expect("the formula fills up");
        assert!(error.contains("longer than 4096"), "{error}");
        assert!(landscape.source().len() <= 4096);
    }

    #[test]
    fn rounding_and_messages() {
        assert_eq!(
            super::round_significant(1234.5, 2).to_bits(),
            1200.0_f64.to_bits()
        );
        assert_eq!(
            super::round_significant(0.012_34, 2).to_bits(),
            0.012_f64.to_bits()
        );
        assert_eq!(super::short(0.0), "0");
        assert_eq!(super::short(-0.000_01), "0");
        assert_eq!(super::short(-4.921_88), "-4.9219");
        assert_eq!(super::short(2.5), "2.5");
    }
}
