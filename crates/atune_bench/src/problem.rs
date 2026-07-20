//! Standard black-box optimization problems and the best-value curve.
//!
//! Every problem here is a **minimization** problem (kurobako's convention, and
//! the direction the [`harness`](crate::harness) drives), continuous, with a
//! known global minimum. They are the classic synthetic test functions —
//! sphere, Rastrigin, Ackley, Branin — chosen so that a *smooth* one (sphere,
//! Branin) makes a learning sampler's advantage over uniform random
//! unmistakable, while the *multimodal* ones (Rastrigin, Ackley) keep the
//! comparison honest.
//!
//! The objective functions are pure and in-house: the reference clones
//! under `references/` were consulted for the canonical formulae and domains,
//! none of their code is used.

use atune_core::Result;
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use std::f64::consts::{E, PI};

/// The best objective value seen up to and including each trial.
///
/// A best-so-far curve is monotonically non-increasing (the problems minimize),
/// and it is the thing a benchmark actually compares: not the value of trial
/// `n`, but the best of trials `0..=n`. Two samplers are ranked by how fast this
/// curve descends at a matched budget.
#[derive(Debug, Clone, PartialEq)]
pub struct Curve(Vec<f64>);

impl Curve {
    /// Wraps a raw best-so-far series.
    #[must_use]
    pub const fn new(values: Vec<f64>) -> Self {
        Self(values)
    }

    /// The series, one entry per trial.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.0
    }

    /// The number of trials the curve covers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` if the curve has no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The best value reached by the end of the budget.
    ///
    /// `f64::INFINITY` for an empty curve — the honest "nothing evaluated yet".
    #[must_use]
    pub fn final_best(&self) -> f64 {
        self.0.last().copied().unwrap_or(f64::INFINITY)
    }
}

/// One decision variable: a name and an inclusive linear range.
///
/// The standard test functions are all defined over boxed continuous domains,
/// so a variable is exactly a `[low, high]` interval. Kept private; problems are
/// built through the named constructors.
#[derive(Debug, Clone)]
struct Var {
    /// The parameter name, e.g. `x0`.
    name: String,
    /// Inclusive lower bound.
    low: f64,
    /// Inclusive upper bound.
    high: f64,
}

/// A synthetic benchmark problem: a boxed continuous domain and a pure
/// objective to minimize.
///
/// Build one with a named constructor ([`Problem::sphere`],
/// [`Problem::rastrigin`], [`Problem::ackley`], [`Problem::branin`]) and hand it
/// to [`harness::optimize`](crate::harness::optimize).
#[derive(Debug, Clone)]
pub struct Problem {
    /// A short label, used in reports and golden keys.
    name: String,
    /// The decision variables, in the order the objective reads them.
    vars: Vec<Var>,
    /// A per-variable offset subtracted before the objective is applied, so a
    /// problem's optimum can be moved off the domain centre (and off Sobol's
    /// grid). Zero for the classic centred problems.
    offsets: Vec<f64>,
    /// The objective, a pure function of the (offset-corrected) variables in
    /// declaration order.
    objective: fn(&[f64]) -> f64,
    /// The known global minimum value, for reporting the gap to optimum.
    optimum: f64,
}

impl Problem {
    /// The problem's label.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The number of decision variables.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.vars.len()
    }

    /// The known global minimum value.
    #[must_use]
    pub const fn optimum(&self) -> f64 {
        self.optimum
    }

    /// The search space, one linear float parameter per variable, in order.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if a bound is
    /// not finite or a name repeats — which the built-in constructors never
    /// produce, so this is infallible in practice and exists only because the
    /// underlying builders are fallible.
    pub fn schema(&self) -> Result<SpaceSchema> {
        let mut specs = Vec::with_capacity(self.vars.len());
        for var in &self.vars {
            specs.push(ParamSpec::new(
                var.name.clone(),
                Distribution::float(var.low, var.high)?,
            )?);
        }
        SpaceSchema::new(specs)
    }

    /// Evaluates the objective at `assignment`.
    ///
    /// Reads each variable by name in declaration order. A parameter that is
    /// missing or not a float yields `NaN` for that coordinate rather than
    /// panicking; a `NaN` objective simply never improves the best-so-far curve,
    /// so a malformed assignment degrades gracefully instead of aborting a run.
    #[must_use]
    pub fn eval(&self, assignment: &Assignment) -> f64 {
        let point: Vec<f64> = self
            .vars
            .iter()
            .zip(&self.offsets)
            .map(|(var, offset)| {
                assignment
                    .get(&var.name)
                    .and_then(ParamValue::as_f64)
                    .map_or(f64::NAN, |v| v - offset)
            })
            .collect();
        (self.objective)(&point)
    }

    /// Builds a problem from named ranges and an objective, unshifted.
    fn build(
        name: &str,
        ranges: Vec<(String, f64, f64)>,
        objective: fn(&[f64]) -> f64,
        optimum: f64,
    ) -> Self {
        let offsets = vec![0.0; ranges.len()];
        let vars = ranges
            .into_iter()
            .map(|(name, low, high)| Var { name, low, high })
            .collect();
        Self {
            name: name.to_owned(),
            vars,
            offsets,
            objective,
            optimum,
        }
    }

    /// A `dim`-dimensional box `[low, high]^dim` with variables `x0..x{dim-1}`.
    fn boxed(dim: usize, low: f64, high: f64) -> Vec<(String, f64, f64)> {
        (0..dim).map(|i| (format!("x{i}"), low, high)).collect()
    }

    /// The **sphere** function, `f(x) = Σ xᵢ²`, over `[-5.12, 5.12]^dim`.
    ///
    /// The canonical smooth, convex, unimodal test problem. Minimum `0` at the
    /// origin. This is the problem on which a learning sampler must beat uniform
    /// random cleanly — if it cannot separate here, nothing else matters.
    #[must_use]
    pub fn sphere(dim: usize) -> Self {
        Self::build(
            &format!("sphere{dim}d"),
            Self::boxed(dim, -5.12, 5.12),
            |x| x.iter().map(|v| v * v).sum(),
            0.0,
        )
    }

    /// The **shifted sphere**, `f(x) = Σ (xᵢ − cᵢ)²`, over `[-5.12, 5.12]^dim`.
    ///
    /// The offset `cᵢ` alternates `+1.234 / −2.345` so the minimizer is at a
    /// point that is **not** a Sobol grid node — unlike the centered
    /// [`sphere`](Problem::sphere), whose optimum a Sobol point lands on exactly
    /// at index 1. This is the problem on which the Sobol-beats-random claim is a
    /// genuine low-discrepancy-coverage result rather than a lucky exact hit.
    /// Minimum `0` at `c`.
    #[must_use]
    pub fn shifted_sphere(dim: usize) -> Self {
        // `fn` pointers cannot close over the offset, so the shift lives in the
        // `offsets` field that `eval` subtracts before applying the plain
        // sum-of-squares.
        let mut problem = Self::build(
            &format!("shifted_sphere{dim}d"),
            Self::boxed(dim, -5.12, 5.12),
            |x| x.iter().map(|v| v * v).sum(),
            0.0,
        );
        problem.offsets = (0..dim)
            .map(|i| if i % 2 == 0 { 1.234 } else { -2.345 })
            .collect();
        problem
    }

    /// The **Rastrigin** function over `[-5.12, 5.12]^dim`.
    ///
    /// `f(x) = 10·dim + Σ (xᵢ² − 10·cos(2π·xᵢ))`. Highly multimodal (a
    /// grid of local minima) but with a smooth global bowl, minimum `0` at the
    /// origin. A learning sampler should still beat random here, by a smaller
    /// margin than on the sphere.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        reason = "the dimension count is tiny; casting it to f64 is exact"
    )]
    pub fn rastrigin(dim: usize) -> Self {
        Self::build(
            &format!("rastrigin{dim}d"),
            Self::boxed(dim, -5.12, 5.12),
            |x| {
                10.0 * x.len() as f64
                    + x.iter()
                        .map(|v| v.mul_add(*v, -10.0 * (2.0 * PI * v).cos()))
                        .sum::<f64>()
            },
            0.0,
        )
    }

    /// The **Ackley** function over `[-32.768, 32.768]^dim`.
    ///
    /// A nearly-flat outer region around a sharp central funnel; minimum `0` at
    /// the origin. Punishing for uniform random (the funnel is a small target),
    /// which is exactly why a sampler that concentrates its draws does better.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        reason = "the dimension count is tiny; casting it to f64 is exact"
    )]
    pub fn ackley(dim: usize) -> Self {
        Self::build(
            &format!("ackley{dim}d"),
            Self::boxed(dim, -32.768, 32.768),
            |x| {
                let n = x.len() as f64;
                let sum_sq: f64 = x.iter().map(|v| v * v).sum();
                let sum_cos: f64 = x.iter().map(|v| (2.0 * PI * v).cos()).sum();
                (-0.2 * (sum_sq / n).sqrt()).exp().mul_add(-20.0, 20.0) - (sum_cos / n).exp() + E
            },
            0.0,
        )
    }

    /// The **Branin** (Branin-Hoo) function, a smooth 2-D problem.
    ///
    /// `x0 ∈ [-5, 10]`, `x1 ∈ [0, 15]`. Three equal global minima of value
    /// ≈ `0.397887`. Smooth and low-dimensional, so — like the sphere — a
    /// clear separator between a learning sampler and random.
    #[must_use]
    #[allow(
        clippy::many_single_char_names,
        reason = "a, b, c, r, s, t are the standard, conventionally-named Branin coefficients"
    )]
    pub fn branin() -> Self {
        Self::build(
            "branin",
            vec![("x0".to_owned(), -5.0, 10.0), ("x1".to_owned(), 0.0, 15.0)],
            |x| {
                // Branin-Hoo with the standard coefficients (a = 1).
                let (x0, x1) = (x[0], x[1]);
                let b = 5.1 / (4.0 * PI * PI);
                let c = 5.0 / PI;
                let r = 6.0;
                let s = 10.0;
                let t = 1.0 / (8.0 * PI);
                let term = b.mul_add(-x0 * x0, c.mul_add(x0, -r)) + x1;
                term.mul_add(term, s * (1.0 - t) * x0.cos()) + s
            },
            0.397_887,
        )
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::{Curve, Problem};
    use atune_core::space::{Assignment, ParamValue};

    /// Sets `x0..x{n-1}` to `coords`.
    fn point(coords: &[f64]) -> Assignment {
        let mut a = Assignment::new();
        for (i, &c) in coords.iter().enumerate() {
            a.insert(format!("x{i}"), ParamValue::F64(c));
        }
        a
    }

    #[test]
    fn each_problem_is_zero_or_its_optimum_at_the_known_minimizer() {
        // Sphere / Rastrigin / Ackley all minimize to 0 at the origin.
        for dim in [2usize, 3, 5] {
            assert!(Problem::sphere(dim).eval(&point(&vec![0.0; dim])).abs() < 1e-12);
            assert!(Problem::rastrigin(dim).eval(&point(&vec![0.0; dim])).abs() < 1e-9);
            assert!(Problem::ackley(dim).eval(&point(&vec![0.0; dim])).abs() < 1e-9);
        }
        // Branin's three global minimizers all reach ≈ 0.397887.
        let branin = Problem::branin();
        for (x0, x1) in [(-PI_APPROX, 12.275), (PI_APPROX, 2.275), (9.424_778, 2.475)] {
            let v = branin.eval(&point(&[x0, x1]));
            assert!((v - 0.397_887).abs() < 1e-3, "branin({x0},{x1}) = {v}");
        }
    }

    const PI_APPROX: f64 = std::f64::consts::PI;

    #[test]
    fn the_schema_has_one_float_per_dimension_in_order() {
        let schema = Problem::sphere(3).schema().unwrap();
        assert_eq!(schema.names().collect::<Vec<_>>(), ["x0", "x1", "x2"]);
        let branin = Problem::branin().schema().unwrap();
        assert_eq!(branin.len(), 2);
    }

    #[test]
    fn a_missing_or_non_float_coordinate_yields_nan_not_a_panic() {
        let mut a = Assignment::new();
        a.insert("x0", ParamValue::I64(3)); // wrong kind
        // x1 missing entirely.
        assert!(Problem::branin().eval(&a).is_nan());
    }

    #[test]
    fn a_curve_reports_its_final_best_and_shape() {
        let curve = Curve::new(vec![5.0, 5.0, 2.0, 2.0, 1.0]);
        assert_eq!(curve.len(), 5);
        assert!(!curve.is_empty());
        assert_eq!(curve.final_best(), 1.0);
        assert_eq!(Curve::new(Vec::new()).final_best(), f64::INFINITY);
    }
}
