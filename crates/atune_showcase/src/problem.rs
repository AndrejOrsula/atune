//! The objectives the demo optimizes.
//!
//! Each problem declares its box-bounded parameters, so model-based samplers
//! (CMA-ES, GP-EI) see the whole search space up front. The test
//! functions evaluate in closed form, so a test can recompute every reported
//! value independently; the custom function is a user formula; and
//! Cart-pole is a real training run of [`crate::cartpole`].

use core::f64::consts::{E, PI};
use std::borrow::Cow;
use std::sync::Arc;

use crate::cartpole;
use crate::landscape::{self, Landscape};

/// One box-bounded continuous parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bound {
    /// The parameter name the study records, the trial table's column and
    /// the share link's reading of it: `x` or `y`.
    pub name: &'static str,
    /// What the parameter is, as the page labels axes and readings.
    pub label: &'static str,
    /// Inclusive lower bound.
    pub low: f64,
    /// Inclusive upper bound.
    pub high: f64,
}

/// A minimization problem.
#[derive(Debug, Clone, PartialEq)]
pub enum Problem {
    /// CartPole-v1 balanced by a linear policy that Augmented Random Search
    /// trains: `x = log10` step size and `y = log10` exploration noise
    /// on `[-2.5, 0]²`, and the value is the run's mean shortfall from 500
    /// steps over its [`crate::training::STEPS`] epochs (the area above its
    /// learning curve). 0 is a lower bound; no location of it is claimed.
    Cartpole,
    /// The 2-D Rastrigin function on `[-5.12, 5.12]²`; global minimum 0 at
    /// the origin, surrounded by a regular grid of local minima.
    Rastrigin,
    /// The 2-D Ackley function on `[-5, 5]²`; global minimum 0 at the origin,
    /// in a narrow funnel on a nearly flat, rippled plateau.
    Ackley,
    /// The Rosenbrock function on `[-2, 2] × [-1, 3]`; global minimum 0 at
    /// `(1, 1)`, at the end of a long, flat, curved valley.
    Rosenbrock,
    /// Himmelblau's function on `[-5, 5]²`; four global minima of value 0.
    Himmelblau,
    /// `(x - 1.25)²` on `[-5, 5]`; minimum 0 at `x = 1.25`. A one-dimensional
    /// regression fixture, not shown in the browser.
    ShiftedQuadratic,
    /// A user formula on `[-5, 5]²`.
    Custom(Arc<Landscape>),
}

/// `x` and `y`, both on `[low, high]`.
const fn square(low: f64, high: f64) -> [Bound; 2] {
    [
        Bound {
            name: "x",
            label: "x",
            low,
            high,
        },
        Bound {
            name: "y",
            label: "y",
            low,
            high,
        },
    ]
}

const RASTRIGIN: [Bound; 2] = square(-5.12, 5.12);
const ACKLEY: [Bound; 2] = square(-5.0, 5.0);
const HIMMELBLAU: [Bound; 2] = square(-5.0, 5.0);
const CUSTOM: [Bound; 2] = square(landscape::LOW, landscape::HIGH);
const ROSENBROCK: [Bound; 2] = [
    Bound {
        name: "x",
        label: "x",
        low: -2.0,
        high: 2.0,
    },
    Bound {
        name: "y",
        label: "y",
        low: -1.0,
        high: 3.0,
    },
];
const QUADRATIC: [Bound; 1] = [Bound {
    name: "x",
    label: "x",
    low: -5.0,
    high: 5.0,
}];
/// Cart-pole's box: `x` and `y` keep the table and link semantics, and
/// the labels say what they are.
const CARTPOLE: [Bound; 2] = [
    Bound {
        name: "x",
        label: "log10 step size",
        low: -2.5,
        high: 0.0,
    },
    Bound {
        name: "y",
        label: "log10 noise",
        low: -2.5,
        high: 0.0,
    },
];

/// Himmelblau's four global minima (value 0), to six decimals.
const HIMMELBLAU_MINIMA: [[f64; 2]; 4] = [
    [3.0, 2.0],
    [-2.805_118, 3.131_312],
    [-3.779_310, -3.283_186],
    [3.584_428, -1.848_126],
];

impl Problem {
    /// The test functions the browser offers, in display order, after
    /// Cart-pole.
    pub const SHOWN: [Self; 4] = [
        Self::Rastrigin,
        Self::Ackley,
        Self::Rosenbrock,
        Self::Himmelblau,
    ];

    /// Every built-in problem the browser offers, in display order: cart-pole
    /// (the default), then the test functions.
    pub const BUILT_IN: [Self; 5] = [
        Self::Cartpole,
        Self::Rastrigin,
        Self::Ackley,
        Self::Rosenbrock,
        Self::Himmelblau,
    ];

    /// The slug of [`Self::Cartpole`].
    pub const CARTPOLE_SLUG: &'static str = "cartpole";

    /// The slug of [`Self::Custom`].
    pub const CUSTOM_SLUG: &'static str = "custom";

    /// The custom function of `landscape`.
    #[must_use]
    pub fn custom(landscape: Landscape) -> Self {
        Self::Custom(Arc::new(landscape))
    }

    /// The stable identifier used in URLs and form values.
    #[must_use]
    pub const fn slug(&self) -> &'static str {
        match self {
            Self::Cartpole => Self::CARTPOLE_SLUG,
            Self::Rastrigin => "rastrigin",
            Self::Ackley => "ackley",
            Self::Rosenbrock => "rosenbrock",
            Self::Himmelblau => "himmelblau",
            Self::ShiftedQuadratic => "quadratic",
            Self::Custom(_) => Self::CUSTOM_SLUG,
        }
    }

    /// The custom function's landscape.
    #[must_use]
    pub fn landscape(&self) -> Option<&Arc<Landscape>> {
        match self {
            Self::Custom(landscape) => Some(landscape),
            _ => None,
        }
    }

    /// Whether a trial trains a policy ([`Self::Cartpole`]) rather than
    /// evaluating a formula.
    #[must_use]
    pub const fn is_learner(&self) -> bool {
        matches!(self, Self::Cartpole)
    }

    /// Parses a [`Self::slug`] of a [built-in](Self::BUILT_IN) problem.
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::BUILT_IN
            .into_iter()
            .find(|problem| problem.slug() == slug)
    }

    /// The display name.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Cartpole => "CartPole",
            Self::Rastrigin => "Rastrigin",
            Self::Ackley => "Ackley",
            Self::Rosenbrock => "Rosenbrock",
            Self::Himmelblau => "Himmelblau",
            Self::ShiftedQuadratic => "Shifted quadratic",
            Self::Custom(_) => "Custom",
        }
    }

    /// The study name used for this problem.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Cartpole => "cartpole-ars",
            Self::Rastrigin => "rastrigin-2d",
            Self::Ackley => "ackley-2d",
            Self::Rosenbrock => "rosenbrock-2d",
            Self::Himmelblau => "himmelblau-2d",
            Self::ShiftedQuadratic => "shifted-quadratic-1d",
            Self::Custom(_) => "custom-2d",
        }
    }

    /// The closed form, as the page prints it; for cart-pole, what a value
    /// is.
    #[must_use]
    pub fn formula(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            Self::Cartpole => {
                "value = mean over epochs 1…9 of (500 − mean evaluation episode length after that epoch)"
            }
            Self::Rastrigin => "f(x, y) = 20 + x² + y² − 10 cos(2πx) − 10 cos(2πy)",
            Self::Ackley => {
                "f(x, y) = −20 exp(−0.2 √(0.5 (x² + y²))) − exp(0.5 (cos 2πx + cos 2πy)) + e + 20"
            }
            Self::Rosenbrock => "f(x, y) = (1 − x)² + 100 (y − x²)²",
            Self::Himmelblau => "f(x, y) = (x² + y − 11)² + (x + y² − 7)²",
            Self::ShiftedQuadratic => "f(x) = (x − 1.25)²",
            Self::Custom(landscape) => {
                return Cow::Owned(format!("f(x, y) = {}", landscape.source()));
            }
        })
    }

    /// The closed form in the custom formula language, so a built-in function
    /// can seed a custom one; `None` for cart-pole, the custom function itself
    /// and the one-dimensional fixture.
    #[must_use]
    pub const fn expression(&self) -> Option<&'static str> {
        Some(match self {
            Self::Rastrigin => "20 + x^2 + y^2 - 10*cos(2*pi*x) - 10*cos(2*pi*y)",
            Self::Ackley => {
                "-20*exp(-0.2*sqrt(0.5*(x^2 + y^2))) - exp(0.5*(cos(2*pi*x) + cos(2*pi*y))) + e + 20"
            }
            Self::Rosenbrock => "(1 - x)^2 + 100*(y - x^2)^2",
            Self::Himmelblau => "(x^2 + y - 11)^2 + (x + y^2 - 7)^2",
            Self::Cartpole | Self::ShiftedQuadratic | Self::Custom(_) => return None,
        })
    }

    /// One factual sentence on the function's shape and minima; for
    /// Cart-pole, on what a trial trains and what its value is.
    #[must_use]
    pub fn description(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self {
            Self::Cartpole => {
                "CartPole-v1: every trial trains a linear policy with Augmented Random Search in your browser, at a step size α and an exploration noise ν with log10 α and log10 ν in [−2.5, 0]. After each epoch, 3 fixed evaluation episodes measure the policy's shortfall from 500 steps; the trial's value is the mean shortfall over its epochs, the area above its learning curve, so learning fast scores lower than learning late. 0 is a lower bound: the policy would have to balance the pole for all 500 steps from the first epoch on. The page claims no location for it."
            }
            Self::Rastrigin => {
                "Rastrigin on [−5.12, 5.12]²: the global minimum is 0 at the origin, surrounded by a regular grid of local minima."
            }
            Self::Ackley => {
                "Ackley on [−5, 5]²: the global minimum is 0 at the origin, in a narrow funnel on a nearly flat, rippled plateau."
            }
            Self::Rosenbrock => {
                "Rosenbrock on [−2, 2] × [−1, 3]: the global minimum is 0 at (1, 1), at the end of a long, flat, curved valley."
            }
            Self::Himmelblau => {
                "Himmelblau on [−5, 5]²: four global minima of value 0, one of them at (3, 2)."
            }
            Self::ShiftedQuadratic => "A one-dimensional quadratic with its minimum 0 at 1.25.",
            Self::Custom(landscape) => {
                let [x, y] = landscape.lowest().first().copied().unwrap_or_default();
                return Cow::Owned(format!(
                    "Your function on [−5, 5]²: its global minimum is not known; the lowest of a {n} × {n} grid of points is {} at ({}, {}).",
                    landscape::short(landscape.lowest_value()),
                    landscape::short(x),
                    landscape::short(y),
                    n = landscape::SCAN,
                ));
            }
        })
    }

    /// The declared parameters, in suggestion order.
    #[must_use]
    pub const fn bounds(&self) -> &'static [Bound] {
        match self {
            Self::Cartpole => &CARTPOLE,
            Self::Rastrigin => &RASTRIGIN,
            Self::Ackley => &ACKLEY,
            Self::Rosenbrock => &ROSENBROCK,
            Self::Himmelblau => &HIMMELBLAU,
            Self::ShiftedQuadratic => &QUADRATIC,
            Self::Custom(_) => &CUSTOM,
        }
    }

    /// Whether [`Self::optimum`] is the exact global minimum value, rather
    /// than the custom function's lowest scanned value. For cart-pole the
    /// value 0 is exact but [`Self::minimizers`] is empty: no location is
    /// claimed.
    #[must_use]
    pub const fn optimum_is_known(&self) -> bool {
        !matches!(self, Self::Custom(_))
    }

    /// The known global minimum value; for the custom function, the lowest
    /// scanned value.
    #[must_use]
    pub fn optimum(&self) -> f64 {
        match self {
            Self::Custom(landscape) => landscape.lowest_value(),
            _ => 0.0,
        }
    }

    /// Every global minimizer of a two-parameter test function, or the custom
    /// function's lowest scanned point; empty for cart-pole, whose best value
    /// is reached in a region of training runs the page does not claim, and
    /// for the one-dimensional fixture.
    #[must_use]
    pub fn minimizers(&self) -> &[[f64; 2]] {
        match self {
            Self::Rastrigin | Self::Ackley => &[[0.0, 0.0]],
            Self::Rosenbrock => &[[1.0, 1.0]],
            Self::Himmelblau => &HIMMELBLAU_MINIMA,
            Self::Cartpole | Self::ShiftedQuadratic => &[],
            Self::Custom(landscape) => landscape.lowest(),
        }
    }

    /// An upper bound of the function over its box: the loss a simulated
    /// training run starts from (`training`), so every curve descends. For a
    /// built-in function it is analytic (cart-pole's value is at most 500);
    /// for the custom function it is a margin above the highest scanned
    /// value, and the controller still starts a trial no lower than its own
    /// value.
    #[must_use]
    pub fn ceiling(&self) -> f64 {
        match self {
            // An episode lasts at least one step.
            Self::Cartpole => f64::from(cartpole::MAX_STEPS),
            // Per axis, x² ≤ 5.12² and 10 − 10 cos(2πx) ≤ 20.
            Self::Rastrigin => 2.0 * (5.12 * 5.12 + 20.0),
            // Both exponential terms are subtracted and positive.
            Self::Ackley => 20.0 + E,
            // (1 − x)² ≤ 9 and |y − x²| ≤ 5 on the box.
            Self::Rosenbrock => 9.0 + 100.0 * 25.0,
            // |x² + y − 11| ≤ 19 and |x + y² − 7| ≤ 23 on the box.
            Self::Himmelblau => 19.0 * 19.0 + 23.0 * 23.0,
            Self::ShiftedQuadratic => 6.25 * 6.25,
            Self::Custom(landscape) => landscape.ceiling(),
        }
    }

    /// Compresses a value for the heatmap's color ramp. Rosenbrock and
    /// Himmelblau span three orders of magnitude, so they take a logarithm; the
    /// others (cart-pole included) a square root (of the height above the
    /// lowest scanned value, for the custom function), which keeps the shallow
    /// basins near the optimum distinguishable from the high ridges at the box
    /// edges.
    #[must_use]
    pub fn shade(&self, value: f64) -> f64 {
        match self {
            Self::Rosenbrock | Self::Himmelblau => value.max(0.0).ln_1p(),
            Self::Custom(landscape) => (value - landscape.lowest_value()).max(0.0).sqrt(),
            _ => value.max(0.0).sqrt(),
        }
    }

    /// Evaluates the objective at `params` (one value per [`Self::bounds`]
    /// entry, in order). For cart-pole this is a whole fixed-seed training run
    /// ([`cartpole::objective`]), a millisecond or so.
    #[must_use]
    pub fn evaluate(&self, params: &[f64]) -> f64 {
        match (self, params) {
            (Self::Cartpole, [x, y]) => cartpole::objective(*x, *y),
            // `libm`'s `cos` and `exp`, not the platform's, so the browser
            // evaluates every point bit for bit as the host does.
            (Self::Rastrigin, _) => params
                .iter()
                .map(|v| 10.0 + v * v - 10.0 * libm::cos(2.0 * PI * v))
                .sum(),
            (Self::Ackley, [x, y]) => {
                -20.0 * libm::exp(-0.2 * (0.5 * (x * x + y * y)).sqrt())
                    - libm::exp(0.5 * (libm::cos(2.0 * PI * x) + libm::cos(2.0 * PI * y)))
                    + E
                    + 20.0
            }
            (Self::Rosenbrock, [x, y]) => (1.0 - x).powi(2) + 100.0 * (y - x * x).powi(2),
            (Self::Himmelblau, [x, y]) => (x * x + y - 11.0).powi(2) + (x + y * y - 7.0).powi(2),
            (Self::ShiftedQuadratic, _) => params.iter().map(|v| (v - 1.25) * (v - 1.25)).sum(),
            (Self::Custom(landscape), [x, y]) => landscape.evaluate(*x, *y),
            // A two-parameter problem evaluated at the wrong dimension.
            _ => f64::NAN,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Problem;

    #[test]
    fn rastrigin_matches_its_closed_form() {
        let at = |x: f64, y: f64| {
            20.0 + x * x + y * y
                - 10.0 * (2.0 * core::f64::consts::PI * x).cos()
                - 10.0 * (2.0 * core::f64::consts::PI * y).cos()
        };
        for (x, y) in [(0.0, 0.0), (1.0, -2.0), (-5.12, 5.12), (0.5, 0.25)] {
            let got = Problem::Rastrigin.evaluate(&[x, y]);
            assert!((got - at(x, y)).abs() < 1e-12, "({x}, {y}): {got}");
        }
        assert!(Problem::Rastrigin.evaluate(&[0.0, 0.0]).abs() < 1e-12);
    }

    #[test]
    fn every_minimizer_attains_the_optimum() {
        for problem in Problem::SHOWN {
            assert!(!problem.minimizers().is_empty(), "{problem:?}");
            for point in problem.minimizers() {
                let value = problem.evaluate(point);
                // Himmelblau's irrational minimizers are given to six decimals.
                assert!(value.abs() < 1e-9, "{problem:?} at {point:?}: {value}");
                for (bound, coord) in problem.bounds().iter().zip(point) {
                    assert!((bound.low..=bound.high).contains(coord));
                }
            }
        }
        // Rosenbrock and Ackley spot values against their closed forms.
        assert!((Problem::Rosenbrock.evaluate(&[0.0, 0.0]) - 1.0).abs() < 1e-12);
        assert!((Problem::Rosenbrock.evaluate(&[-1.0, 2.0]) - 104.0).abs() < 1e-12);
        assert!((Problem::Himmelblau.evaluate(&[0.0, 0.0]) - 170.0).abs() < 1e-12);
        assert!(
            (Problem::Ackley.evaluate(&[1.0, 0.0]) - 2.637_531_092_108_304).abs() < 1e-12,
            "{}",
            Problem::Ackley.evaluate(&[1.0, 0.0])
        );
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        reason = "grid indices are at most a few hundred"
    )]
    fn the_ceiling_bounds_every_problem_on_its_box() {
        const N: usize = 257;
        for problem in Problem::SHOWN {
            let [bx, by] = problem.bounds() else {
                panic!("{problem:?} is two-dimensional");
            };
            let mut highest = f64::NEG_INFINITY;
            for i in 0..N {
                for j in 0..N {
                    let x = bx.low + (bx.high - bx.low) * i as f64 / (N - 1) as f64;
                    let y = by.low + (by.high - by.low) * j as f64 / (N - 1) as f64;
                    highest = highest.max(problem.evaluate(&[x, y]));
                }
            }
            assert!(highest <= problem.ceiling(), "{problem:?}: {highest}");
            // Not so loose that a training curve spends its run far above f.
            assert!(highest > 0.5 * problem.ceiling(), "{problem:?}: {highest}");
        }
    }

    #[test]
    fn slugs_round_trip_and_the_fixture_is_not_offered() {
        for problem in Problem::BUILT_IN {
            assert_eq!(Problem::from_slug(problem.slug()), Some(problem));
        }
        assert_eq!(Problem::BUILT_IN[0], Problem::Cartpole);
        assert_eq!(Problem::BUILT_IN[1..], Problem::SHOWN);
        assert_eq!(Problem::from_slug("quadratic"), None);
        assert_eq!(Problem::ShiftedQuadratic.minimizers().len(), 0);
    }

    /// Each built-in's formula-language expression is its closed form, so the
    /// parser is checked against four independent implementations.
    #[test]
    #[allow(
        clippy::cast_precision_loss,
        reason = "grid indices are at most a few dozen"
    )]
    fn every_expression_is_its_closed_form() {
        use crate::formula::Formula;
        for problem in Problem::SHOWN {
            let source = problem.expression().expect("a shown problem has one");
            let formula = Formula::parse(source).unwrap_or_else(|e| panic!("{source}: {e}"));
            let [bx, by] = problem.bounds() else {
                panic!("{problem:?} is two-dimensional");
            };
            for i in 0..=20 {
                for j in 0..=20 {
                    let x = bx.low + (bx.high - bx.low) * f64::from(i) / 20.0;
                    let y = by.low + (by.high - by.low) * f64::from(j) / 20.0;
                    let want = problem.evaluate(&[x, y]);
                    let got = formula.evaluate(x, y);
                    assert!(
                        (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                        "{problem:?} at ({x}, {y}): {got} != {want}"
                    );
                }
            }
        }
        assert_eq!(Problem::ShiftedQuadratic.expression(), None);
    }

    #[test]
    fn the_custom_problem_reports_its_scan() {
        use crate::landscape::Landscape;
        let problem = Problem::custom(Landscape::default_landscape());
        assert_eq!(problem.slug(), "custom");
        assert_eq!(
            Problem::from_slug("custom"),
            None,
            "built only from a formula"
        );
        assert!(!problem.optimum_is_known());
        assert_eq!(problem.minimizers().len(), 1);
        let lowest = problem.minimizers()[0];
        assert_eq!(
            problem.evaluate(&lowest).to_bits(),
            problem.optimum().to_bits()
        );
        assert!(problem.formula().starts_with("f(x, y) = 0.1*(x^2"));
        let description = problem.description();
        assert!(description.contains("not known"), "{description}");
        assert!(description.contains("129 × 129"), "{description}");
        assert!(problem.ceiling() > 4.9);
        assert!(problem.shade(problem.optimum()).abs() < 1e-12);
        assert!(problem.evaluate(&[0.0]).is_nan());
    }

    #[test]
    fn cartpole_labels_its_axes_and_claims_no_minimizer() {
        let problem = Problem::Cartpole;
        assert_eq!(Problem::from_slug("cartpole"), Some(Problem::Cartpole));
        assert!(problem.is_learner() && !Problem::Rastrigin.is_learner());
        let [bx, by] = problem.bounds() else {
            panic!("two-dimensional");
        };
        assert_eq!((bx.name, by.name), ("x", "y"), "Keeps x and y");
        assert_eq!((bx.label, by.label), ("log10 step size", "log10 noise"));
        assert_eq!((bx.low, bx.high, by.low, by.high), (-2.5, 0.0, -2.5, 0.0));
        assert!(problem.optimum_is_known());
        assert_eq!(problem.optimum().to_bits(), 0.0_f64.to_bits());
        assert_eq!(problem.minimizers(), &[] as &[[f64; 2]]);
        assert_eq!(problem.expression(), None);
        assert!((problem.ceiling() - 500.0).abs() < 1e-12);
        assert_eq!(
            problem.evaluate(&[-1.5, -1.5]).to_bits(),
            crate::cartpole::objective(-1.5, -1.5).to_bits()
        );
        assert!(problem.evaluate(&[0.0]).is_nan());
        let description = problem.description();
        assert!(description.contains("claims no location"), "{description}");
    }

    #[test]
    fn quadratic_minimum_is_at_one_and_a_quarter() {
        assert!(Problem::ShiftedQuadratic.evaluate(&[1.25]).abs() < 1e-15);
        assert!((Problem::ShiftedQuadratic.evaluate(&[3.25]) - 4.0).abs() < 1e-12);
    }
}
