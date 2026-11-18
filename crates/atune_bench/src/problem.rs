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

use crate::kernel;
use atune_core::Result;
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use std::f64::consts::{E, PI};

/// One float coordinate of an assignment that a problem's own space produced.
///
/// A missing or non-float coordinate means the space and the problem have
/// drifted apart — a wiring defect in the harness, never a search outcome — and
/// the old silent `NaN` turned it into a benchmark row that merely never won.
/// The value contract stays total, because these oracles are called from
/// infallible objective closures and this crate does not panic in library code;
/// what changes is that a debug build stops on it instead of averaging it in.
fn coordinate(assignment: &Assignment, name: &str) -> f64 {
    let value = assignment.get(name).and_then(ParamValue::as_f64);
    debug_assert!(
        value.is_some(),
        "the problem declared `{name}` but the assignment does not bind it to a float"
    );
    value.unwrap_or(f64::NAN)
}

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
/// so a variable is exactly a `[low, high]` interval.
// Kept private: problems are built through the named constructors.
#[derive(Debug, Clone)]
struct Var {
    /// The parameter name, e.g. `x0`.
    name: String,
    /// Inclusive lower bound.
    low: f64,
    /// Inclusive upper bound.
    high: f64,
    /// Sample uniformly in `ln(value)` instead of `value` — [`Problem::schema`]
    /// then emits [`Distribution::try_new_with_log_float`]. Every classic constructor is
    /// linear; only [`Problem::new_with_log_sphere_centered`] and
    /// [`Problem::new_with_log_sphere_displaced`] set this, because the log
    /// growth factor is the calibration a benchmark most needs to move and a
    /// harness whose every arm is linear cannot measure it.
    log: bool,
}

/// A synthetic benchmark problem: a boxed continuous domain and a pure
/// objective to minimize.
///
/// Build one with a named constructor ([`Problem::new_with_sphere`],
/// [`Problem::new_with_rastrigin`], [`Problem::new_with_ackley`], [`Problem::new_with_branin`]) and hand it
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
            let dist = if var.log {
                Distribution::try_new_with_log_float(var.low, var.high)?
            } else {
                Distribution::try_new_with_float(var.low, var.high)?
            };
            specs.push(ParamSpec::try_new(var.name.clone(), dist)?);
        }
        SpaceSchema::try_new(specs)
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
    fn new_with_objective(
        name: &str,
        ranges: Vec<(String, f64, f64)>,
        objective: fn(&[f64]) -> f64,
        optimum: f64,
    ) -> Self {
        let offsets = vec![0.0; ranges.len()];
        let vars: Vec<Var> = ranges
            .into_iter()
            .map(|(name, low, high)| Var {
                name,
                low,
                high,
                log: false,
            })
            .collect();
        Self {
            name: name.to_owned(),
            vars,
            offsets,
            objective,
            optimum,
        }
    }

    /// Replaces the per-variable offsets, moving the optimum off the domain
    /// centre — or, with an offset larger than the half-width, **outside the
    /// box entirely**, which is the misplaced-optimum arm of the open-range
    /// benchmark: nothing clamps an offset to the domain, and the objective is
    /// a pure function that is perfectly happy to be evaluated wherever a
    /// widened range sends it.
    ///
    /// `offsets` must have one entry per variable; a debug build stops on a
    /// mismatch, a release build zips and ignores the excess exactly as
    /// [`Problem::eval`] would.
    #[must_use]
    pub fn with_offsets(mut self, offsets: Vec<f64>) -> Self {
        debug_assert_eq!(
            offsets.len(),
            self.vars.len(),
            "one offset per variable ({} vars, {} offsets)",
            self.vars.len(),
            offsets.len()
        );
        self.offsets = offsets;
        self
    }

    /// A `dim`-dimensional **log-scaled sphere**: `f(x) = Σ (ln xᵢ − ln c)²`
    /// over `[low, high]^dim` searched in log space, minimum `0` at `xᵢ = c`.
    ///
    /// The log arm of the open-range benchmark. Displacement is expressed
    /// through the fixed centre `c` rather than through
    /// [`Problem::with_offsets`], because `eval`'s raw-coordinate subtraction
    /// can push a log-scaled variable to zero or below, where its logarithm —
    /// and the whole objective — stops existing; moving the optimum
    /// multiplicatively keeps every evaluation inside the function's own
    /// domain, which is also how a log parameter is misplaced in practice:
    /// the right learning rate is 10× above the guessed range, not shifted by
    /// an additive constant. The objective is a plain `fn` pointer, so `c`
    /// cannot be a runtime argument; each arm is its own named constructor
    /// with its centre baked in.
    ///
    /// [`Problem::new_with_log_sphere_centered`] puts `c = 1`; pick `low < 1 < high`
    /// and the optimum is inside the box (the control arm).
    #[must_use]
    pub fn new_with_log_sphere_centered(dim: usize, low: f64, high: f64) -> Self {
        fn objective(point: &[f64]) -> f64 {
            point.iter().map(|&v| v.ln() * v.ln()).sum()
        }
        let mut problem = Self::new_with_objective(
            "log_sphere(c=1)",
            Self::boxed(dim, low, high),
            objective,
            0.0,
        );
        for var in &mut problem.vars {
            var.log = true;
        }
        problem
    }

    /// The misplaced arm of [`Problem::new_with_log_sphere_centered`]: the same
    /// objective with its centre at `c = 10`. Pick a box whose `high` sits
    /// below `10` — say `[1e-4, 1e-1]`, three decades short, the classic
    /// too-timid learning-rate guess — and the optimum is outside it by a
    /// factor of `high / 10`.
    #[must_use]
    pub fn new_with_log_sphere_displaced(dim: usize, low: f64, high: f64) -> Self {
        fn objective(point: &[f64]) -> f64 {
            point
                .iter()
                .map(|&v| {
                    let d = v.ln() - 10.0_f64.ln();
                    d * d
                })
                .sum()
        }
        let mut problem = Self::new_with_objective(
            "log_sphere(c=10)",
            Self::boxed(dim, low, high),
            objective,
            0.0,
        );
        for var in &mut problem.vars {
            var.log = true;
        }
        problem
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
    pub fn new_with_sphere(dim: usize) -> Self {
        Self::new_with_objective(
            &format!("sphere{dim}d"),
            Self::boxed(dim, -5.12, 5.12),
            kernel::sphere,
            0.0,
        )
    }

    /// The **shifted sphere**, `f(x) = Σ (xᵢ − cᵢ)²`, over `[-5.12, 5.12]^dim`.
    ///
    /// The offset `cᵢ` alternates `+1.234 / −2.345` so the minimizer is at a
    /// point that is **not** a Sobol grid node — unlike the centered
    /// [`sphere`](Problem::new_with_sphere), whose optimum a Sobol point lands on exactly
    /// at index 1. This is the problem on which the Sobol-beats-random claim is a
    /// genuine low-discrepancy-coverage result rather than a lucky exact hit.
    /// Minimum `0` at `c`.
    #[must_use]
    pub fn new_with_shifted_sphere(dim: usize) -> Self {
        // `fn` pointers cannot close over the offset, so the shift lives in the
        // `offsets` field that `eval` subtracts before applying the plain
        // sum-of-squares.
        let mut problem = Self::new_with_objective(
            &format!("shifted_sphere{dim}d"),
            Self::boxed(dim, -5.12, 5.12),
            kernel::sphere,
            0.0,
        );
        problem.offsets = (0..dim)
            .map(|i| if i % 2 == 0 { 1.234 } else { -2.345 })
            .collect();
        problem
    }

    /// The **ill-scaled ellipsoid**, `f(x) = Σ 10^(2i/(d−1))·(xᵢ − cᵢ)²`, over
    /// `[-5.12, 5.12]^dim` with the minimizer shifted **off** the Sobol grid.
    ///
    /// A smooth convex bowl like the [`sphere`](Problem::new_with_sphere), but **badly
    /// anisotropic**: the per-axis curvature spans a factor of `100` (condition
    /// number `10^2` for `dim ≥ 2`), so the correlation length of the objective
    /// is genuinely different along each axis. A single median-heuristic
    /// lengthscale — the original GP-EI default — is a poor compromise for such a
    /// surface, whereas an **MLE-fitted** lengthscale (and noise) adapts to it.
    /// This is the problem the marginal-likelihood fit is meant to help on, and
    /// the `HyperFit::Mle`-vs-`HyperFit::MedianHeuristic` ablation runs here.
    ///
    /// The offset `cᵢ` alternates `+1.234 / −2.345` exactly as
    /// [`shifted_sphere`](Problem::new_with_shifted_sphere), so the optimum is not a Sobol
    /// warmup node (no "lucky exact hit" — the vacuous-oracle trap,
    /// `docs/project/contributing.md#numerical-validation`).
    /// Minimum `0` at `c`.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the dimension count and index are tiny; casting to f64 is exact"
    )]
    pub fn new_with_ill_scaled_ellipsoid(dim: usize) -> Self {
        let mut problem = Self::new_with_objective(
            &format!("ill_scaled_ellipsoid{dim}d"),
            Self::boxed(dim, -5.12, 5.12),
            |x| {
                let n = x.len();
                x.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let weight = if n <= 1 {
                            1.0
                        } else {
                            10.0_f64.powf(2.0 * i as f64 / (n as f64 - 1.0))
                        };
                        weight * v * v
                    })
                    .sum()
            },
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
    #[expect(
        clippy::cast_precision_loss,
        reason = "the dimension count is tiny; casting it to f64 is exact"
    )]
    pub fn new_with_rastrigin(dim: usize) -> Self {
        Self::new_with_objective(
            &format!("rastrigin{dim}d"),
            Self::boxed(dim, -5.12, 5.12),
            |x| kernel::rastrigin(x.len() as f64, x),
            0.0,
        )
    }

    /// The **Ackley** function over `[-32.768, 32.768]^dim`.
    ///
    /// A nearly-flat outer region around a sharp central funnel; minimum `0` at
    /// the origin. Punishing for uniform random (the funnel is a small target),
    /// which is exactly why a sampler that concentrates its draws does better.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the dimension count is tiny; casting it to f64 is exact"
    )]
    pub fn new_with_ackley(dim: usize) -> Self {
        Self::new_with_objective(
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
    #[expect(
        clippy::many_single_char_names,
        reason = "a, b, c, r, s, t are the standard, conventionally-named Branin coefficients"
    )]
    pub fn new_with_branin() -> Self {
        Self::new_with_objective(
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

/// A **cost-varying** two-objective problem for the CARBS oracle: a bowl in the
/// tuning parameters whose loss is bought down by a **resource** knob that also
/// makes each evaluation more expensive.
///
/// The point is that **cost varies across the space and cost-awareness pays**.
/// Concretely, over tuning parameters `x0..x{d-1} ∈ [-5, 5]` and a resource
/// `r ∈ [0, 1]`:
///
/// - **performance loss** (minimize): `f(x, r) = Σ (xᵢ − cᵢ)² − gain·r`. The bowl
///   is shifted **off the Sobol grid** (`cᵢ` alternating `+1.234 / −2.345`, the
///   vacuous-oracle guard), and more resource lowers the loss — so the *global*
///   optimum sits at the **most expensive** corner `r = 1`.
/// - **cost** (minimize): `cost(r) = exp(cost_rate·r)`, independent of `x`,
///   growing from `1` at `r = 0` to `exp(cost_rate)` at `r = 1`.
///
/// A **cost-blind** optimizer chases the global loss optimum and is drawn to the
/// expensive `r → 1` corner; a **cost-aware** one (CARBS) discovers that a
/// well-tuned `x` at *small* `r` is nearly as good for a fraction of the cost, and
/// concentrates there. The efficiency metric that separates them is
/// [`capped_best_performance`](Self::capped_best_performance): the best loss reached among
/// trials whose cost stays under [`cost_cap`](Self::cost_cap) (here the cost at
/// `r = 0.25`). A cost-aware search fills the cheap region with well-tuned points
/// and wins it; a cost-blind search wastes its budget above the cap.
#[derive(Debug, Clone)]
pub struct CostProblem {
    /// The number of tuning dimensions (the resource `r` is one more axis).
    tuning_dims: usize,
    /// The per-tuning-axis off-grid optimum offsets `cᵢ`.
    offsets: Vec<f64>,
    /// The resource gain: how much a full resource lowers the loss.
    gain: f64,
    /// The exponential cost rate: `cost(r) = exp(cost_rate·r)`.
    cost_rate: f64,
    /// The resource level the affordability cap sits at.
    cap_resource: f64,
}

impl CostProblem {
    /// The tuning bound: `xᵢ ∈ [−TUNING_BOUND, TUNING_BOUND]`.
    const TUNING_BOUND: f64 = 5.0;

    /// The canonical resource-bowl instance: `tuning_dims` tuning axes, a gain of
    /// `5`, a cost rate of `ln(20)` (cost ranges `1..20`), and an affordability cap
    /// at `r = 0.25`.
    #[must_use]
    pub fn new_with_resource_bowl(tuning_dims: usize) -> Self {
        let offsets: Vec<f64> = (0..tuning_dims)
            .map(|i| if i % 2 == 0 { 1.234 } else { -2.345 })
            .collect();
        Self {
            tuning_dims,
            offsets,
            gain: 5.0,
            cost_rate: 20.0_f64.ln(),
            cap_resource: 0.25,
        }
    }

    /// The search space: one linear float per tuning axis (`x0..`), then the
    /// resource `r ∈ [0, 1]`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if a bound is not
    /// finite — which never happens for the built-in instance.
    pub fn schema(&self) -> Result<SpaceSchema> {
        let mut specs = Vec::with_capacity(self.tuning_dims + 1);
        for i in 0..self.tuning_dims {
            specs.push(ParamSpec::try_new(
                format!("x{i}"),
                Distribution::try_new_with_float(-Self::TUNING_BOUND, Self::TUNING_BOUND)?,
            )?);
        }
        specs.push(ParamSpec::try_new(
            "r",
            Distribution::try_new_with_float(0.0, 1.0)?,
        )?);
        SpaceSchema::try_new(specs)
    }

    /// Evaluates the problem at `assignment`, returning `(performance loss, cost)`
    /// — both **minimized**.
    ///
    /// A coordinate this problem declared but the assignment does not bind is a
    /// wiring mistake, not a search outcome: it trips a debug assertion rather
    /// than becoming a `NaN` row that merely never wins. Release builds keep
    /// the total `NaN` contract: an unbound coordinate reads as `NaN` and the
    /// row is scored as one, rather than aborting a benchmark sweep.
    #[must_use]
    pub fn eval(&self, assignment: &Assignment) -> (f64, f64) {
        let resource = coordinate(assignment, "r");
        let loss: f64 = (0..self.tuning_dims)
            .map(|i| {
                let x = coordinate(assignment, &format!("x{i}"));
                let centered = x - self.offsets.get(i).copied().unwrap_or(0.0);
                centered * centered
            })
            .sum();
        let perf = self.gain.mul_add(-resource, loss);
        let cost = (self.cost_rate * resource).exp();
        (perf, cost)
    }

    /// The affordability cap on cost: the cost at the [`cap_resource`](Self)
    /// level. A trial is "cheap" iff its cost does not exceed this.
    #[must_use]
    pub fn cost_cap(&self) -> f64 {
        (self.cost_rate * self.cap_resource).exp()
    }

    /// The best (lowest) performance loss among `(perf, cost)` records whose cost
    /// is within [`cost_cap`](Self::cost_cap) — the performance-per-cost metric the
    /// CARBS ablation is scored on. `f64::INFINITY` if no record is affordable.
    #[must_use]
    pub fn capped_best_performance(&self, records: &[(f64, f64)]) -> f64 {
        let cap = self.cost_cap();
        records
            .iter()
            .filter(|(perf, cost)| perf.is_finite() && *cost <= cap)
            .map(|(perf, _)| *perf)
            .fold(f64::INFINITY, f64::min)
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{CostProblem, Curve, Problem};
    use atune_core::space::{Assignment, ParamValue};
    use std::f64::consts;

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
            assert!(
                Problem::new_with_sphere(dim)
                    .eval(&point(&vec![0.0; dim]))
                    .abs()
                    < 1e-12
            );
            assert!(
                Problem::new_with_rastrigin(dim)
                    .eval(&point(&vec![0.0; dim]))
                    .abs()
                    < 1e-9
            );
            assert!(
                Problem::new_with_ackley(dim)
                    .eval(&point(&vec![0.0; dim]))
                    .abs()
                    < 1e-9
            );
        }
        // Branin's three global minimizers all reach ≈ 0.397887.
        let branin = Problem::new_with_branin();
        for (x0, x1) in [(-PI_APPROX, 12.275), (PI_APPROX, 2.275), (9.424_778, 2.475)] {
            let v = branin.eval(&point(&[x0, x1]));
            assert!((v - 0.397_887).abs() < 1e-3, "branin({x0},{x1}) = {v}");
        }
    }

    const PI_APPROX: f64 = consts::PI;

    #[test]
    fn the_schema_has_one_float_per_dimension_in_order() {
        let schema = Problem::new_with_sphere(3).schema().unwrap();
        assert_eq!(schema.names().collect::<Vec<_>>(), ["x0", "x1", "x2"]);
        let branin = Problem::new_with_branin().schema().unwrap();
        assert_eq!(branin.len(), 2);
    }

    #[test]
    fn a_missing_or_non_float_coordinate_yields_nan_not_a_panic() {
        let mut a = Assignment::new();
        a.insert("x0", ParamValue::I64(3)); // wrong kind
        // x1 missing entirely.
        assert!(Problem::new_with_branin().eval(&a).is_nan());
    }

    #[test]
    fn the_cost_problem_is_cheap_at_low_resource_and_rewards_tuning() {
        let problem = CostProblem::new_with_resource_bowl(2);
        // The schema is x0, x1, then the resource r.
        assert_eq!(
            problem.schema().unwrap().names().collect::<Vec<_>>(),
            ["x0", "x1", "r"]
        );
        // The tuned optimum at r = 0 has loss 0 and cost 1 (the cheapest point).
        let mut tuned = Assignment::new();
        tuned.insert("x0", ParamValue::F64(1.234));
        tuned.insert("x1", ParamValue::F64(-2.345));
        tuned.insert("r", ParamValue::F64(0.0));
        let (perf, cost) = problem.eval(&tuned);
        assert!(perf.abs() < 1e-12, "tuned loss at r=0 is 0, got {perf}");
        assert!((cost - 1.0).abs() < 1e-12, "cost at r=0 is 1, got {cost}");

        // Full resource lowers the loss by the gain but costs the most.
        let mut full = tuned.clone();
        full.insert("r", ParamValue::F64(1.0));
        let (perf_full, cost_full) = problem.eval(&full);
        assert!((perf_full + 5.0).abs() < 1e-12, "loss at r=1 is -gain");
        assert!(
            (cost_full - 20.0).abs() < 1e-9,
            "cost at r=1 is 20, got {cost_full}"
        );

        // The cap sits at r = 0.25 (cost 20^0.25 ≈ 2.11); a cheap well-tuned trial
        // beats an expensive poorly-tuned one on the capped metric.
        let cheap_tuned = (-1.25, problem.cost_cap() - 0.01); // r≈0.25, x tuned
        let expensive_tuned = (-5.0, 20.0); // the global optimum, disqualified
        let cheap_untuned = (8.0, 1.5); // cheap but badly tuned
        assert_eq!(
            problem.capped_best_performance(&[cheap_tuned, expensive_tuned, cheap_untuned]),
            -1.25,
            "the capped metric ignores the over-budget global optimum"
        );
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
