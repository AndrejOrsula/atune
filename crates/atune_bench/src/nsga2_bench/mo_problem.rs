use super::suite;
use super::suite::SuiteKind;
use atune_core::Result;
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::Direction;
use std::f64::consts::FRAC_PI_2;

/// How many points the analytic Pareto fronts are discretized into.
///
/// The 2-D fronts are curves with no closed-form point-to-curve distance, so
/// [`MoProblem::distance_to_front`] scans this discretization and then
/// **refines** the winner by ternary search on the curve's own parametrization
/// ([`REFINEMENTS`]) — so the reported distance is exact to roughly `10⁻⁹`
/// whatever the local curvature, rather than being bounded by the sample
/// spacing. The discretization is still what
/// [`front_span`](MoProblem::front_span) measures, and there the endpoints are
/// captured exactly.
const FRONT_SAMPLES: usize = 1024;

/// How many ternary-search steps refine the nearest front point.
///
/// Each step shrinks the bracket by a third, so `40` takes a bracket of
/// `2/1023 ≈ 2·10⁻³` down to about `10⁻¹⁰` of the curve's parameter — far below
/// anything this oracle asserts on, for 80 extra objective evaluations.
const REFINEMENTS: usize = 40;

/// About how many true-front points
/// [`MoReport::inverted_generational_distance`](super::MoReport::inverted_generational_distance) measures coverage against.
///
/// The reference set has to be dense enough that a *gap* in a reported front is
/// visible (a front that covers half the true front must score roughly twice the
/// IGD of one that covers all of it) and small enough that the `O(|R|·|front|)`
/// double loop stays a rounding error next to the run that produced the front.
const REFERENCE_SET_SIZE: usize = 128;

/// A parametrization of a true Pareto front: `u ∈ [0, 1]` to an objective
/// vector.
///
/// A plain `fn` pointer rather than a boxed closure so [`MoProblem`] stays
/// `Clone` and `Debug` (the study loop's objective closure has to own a copy).
pub(super) type FrontCurve = fn(f64) -> Vec<f64>;

/// A parametrization of a two-dimensional true Pareto front: `(u, v) ∈ [0, 1]²`
/// to an objective vector — the surface analogue of [`FrontCurve`], for a
/// three-objective front with no closed-form distance (DTLZ7).
pub(super) type FrontSurface = fn(f64, f64) -> Vec<f64>;

// ==================================================================== the problems

/// Which multi-objective test problem a [`MoProblem`] evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// ZDT1: `f₁ = x₀`, `f₂ = g(1 − √(f₁/g))`, `g = 1 + 9·mean(x₁..)`.
    Zdt1,
    /// ZDT2: as ZDT1 with `f₂ = g(1 − (f₁/g)²)` — a **concave** front.
    Zdt2,
    /// DTLZ2 with three objectives: the unit sphere octant.
    Dtlz2,
    /// Deb's CONSTR: `f₁ = x₀`, `f₂ = (1 + x₁)/x₀`, two inequality constraints.
    ConstrEx,
    /// One of the extended ZDT/DTLZ problems, evaluated by the `suite`
    /// submodule.
    Suite(SuiteKind),
}

/// One decision variable: a name and an inclusive linear range.
#[derive(Debug, Clone)]
pub(super) struct Var {
    /// The parameter name: `x0`, `x1` and so on.
    pub(super) name: String,
    /// Inclusive lower bound.
    pub(super) low: f64,
    /// Inclusive upper bound.
    pub(super) high: f64,
}

/// A multi-objective benchmark problem: a boxed continuous domain, a vector
/// objective, optional constraints, and a **known** Pareto front.
///
/// Every objective is minimized (the convention the whole crate drives), and
/// every problem's true front is analytic — which is what makes the convergence
/// axis measurable at all rather than a comparison of two searchers against each
/// other.
///
/// Build one with a named constructor and hand it to [`run`](super::run).
#[derive(Debug, Clone)]
pub struct MoProblem {
    /// Which function this is.
    kind: Kind,
    /// A short label, used in reports and assertion messages.
    name: String,
    /// The decision variables, in the order the objective reads them.
    vars: Vec<Var>,
    /// The declared search space, one unstepped float per variable.
    schema: SpaceSchema,
    /// How many objectives the problem reports.
    n_objectives: usize,
    /// Everything known about the true Pareto front.
    front: TrueFront,
    /// The hypervolume reference point this oracle measures against.
    reference: Vec<f64>,
}

impl MoProblem {
    /// The problem's label.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The declared search space.
    #[must_use]
    pub const fn schema(&self) -> &SpaceSchema {
        &self.schema
    }

    /// The decision-variable bounds, in declaration order (`x0`, `x1`, …).
    #[must_use]
    pub fn bounds(&self) -> Vec<(f64, f64)> {
        self.vars.iter().map(|var| (var.low, var.high)).collect()
    }

    /// How many objectives the problem reports.
    #[must_use]
    pub const fn n_objectives(&self) -> usize {
        self.n_objectives
    }

    /// The study directions: minimize, one per objective.
    #[must_use]
    pub fn directions(&self) -> Vec<Direction> {
        vec![Direction::Minimize; self.n_objectives]
    }

    /// `true` if the problem declares inequality constraints.
    #[must_use]
    pub const fn is_constrained(&self) -> bool {
        matches!(self.kind, Kind::ConstrEx)
    }

    /// The **fixed** hypervolume reference point this oracle measures against.
    ///
    /// Fixed, and a property of the problem rather than of a run, because a
    /// reference recomputed from each run's own nadir makes two runs'
    /// hypervolumes incomparable — exactly the trap
    /// [`nadir_point`](atune_core::pareto::nadir_point) documents. Each one is
    /// the nadir of the **true** front plus a 10 % margin, which is the
    /// convention the ZDT/DTLZ literature uses: a solution only earns
    /// hypervolume by getting inside the box the true front spans, so a
    /// scattered cloud of far-from-front points scores nothing rather than being
    /// credited for its spread.
    #[must_use]
    pub fn reference(&self) -> &[f64] {
        &self.reference
    }

    /// A **generous** hypervolume reference: far enough out that even a
    /// completely unconverged cloud of points encloses volume.
    ///
    /// Kept because a reference point is a *choice*, and a claim that only holds
    /// under one choice is not a claim. Under [`reference`] a searcher that never
    /// reaches the front scores exactly zero, which can make a margin look total
    /// when it merely means "the loser scored nothing"; under this one every
    /// evaluated point encloses volume, so the comparison is a ratio of two
    /// positive numbers. Measured at the oracle's budget the ranking is the same
    /// either way — NSGA-II beats random search on `0.969` (ZDT1) and `1.000`
    /// (ZDT2) of 64 seeds under this generous reference, against `0.953` /
    /// `0.969` under the tight one — so the headline does not depend on the
    /// choice. It is the *less* converged regimes where a generous reference
    /// flatters a scattered sample, which is why the choice is documented
    /// rather than incidental.
    ///
    /// [`reference`]: MoProblem::reference
    #[must_use]
    pub fn wide_reference(&self) -> Vec<f64> {
        match self.kind {
            Kind::Zdt1 | Kind::Zdt2 => vec![1.1, 7.0],
            Kind::Dtlz2 => vec![3.0, 3.0, 3.0],
            Kind::ConstrEx => vec![1.1, 60.0],
            Kind::Suite(which) => which.wide_reference(self.vars.len()),
        }
    }

    /// The span of the **true** front in each objective — the denominator
    /// [`MoReport::spread`](super::MoReport::spread) normalizes by.
    ///
    /// "The front is spread" only means something against the range there is to
    /// spread over, and that range is a property of the problem, not of the run.
    #[must_use]
    pub fn front_span(&self) -> Vec<f64> {
        let mut span = vec![0.0; self.n_objectives];
        for objective in 0..self.n_objectives {
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            for point in &self.front.samples {
                if let Some(value) = point.get(objective) {
                    low = low.min(*value);
                    high = high.max(*value);
                }
            }
            if let Some(slot) = span.get_mut(objective) {
                *slot = (high - low).max(0.0);
            }
        }
        span
    }

    /// A discretization of the true Pareto front, in objective space.
    #[must_use]
    pub fn true_front(&self) -> &[Vec<f64>] {
        &self.front.samples
    }

    /// An evenly-distributed subsample of the true front, about 128 points — the
    /// target set
    /// [`MoReport::inverted_generational_distance`](super::MoReport::inverted_generational_distance) measures coverage against.
    ///
    /// Built at construction rather than strided out of
    /// [`true_front`](MoProblem::true_front), because striding a *lattice*
    /// (DTLZ2's front is a surface, sampled row-major) would silently collapse the
    /// set onto a couple of meridians and make IGD blind to a whole axis.
    #[must_use]
    pub fn reference_set(&self) -> &[Vec<f64>] {
        &self.front.reference_set
    }

    /// The objective vector at `point`.
    ///
    /// A parameter that is missing or not a float yields `NaN` for that
    /// coordinate rather than panicking — a `NaN` objective is never admitted to
    /// an NSGA-II population and can never win a Pareto comparison, so a
    /// malformed assignment degrades instead of aborting a run.
    #[must_use]
    pub fn eval(&self, point: &Assignment) -> Vec<f64> {
        let x = self.coordinates(point);
        match self.kind {
            Kind::Zdt1 | Kind::Zdt2 => {
                let f1 = x.first().copied().unwrap_or(f64::NAN);
                let g = zdt_g(&x);
                let ratio = f1 / g;
                let f2 = match self.kind {
                    Kind::Zdt2 => g * ratio.mul_add(-ratio, 1.0),
                    _ => g * (1.0 - ratio.sqrt()),
                };
                vec![f1, f2]
            }
            Kind::Dtlz2 => {
                let g: f64 = x.iter().skip(2).map(|v| (v - 0.5) * (v - 0.5)).sum();
                let (x0, x1) = (
                    x.first().copied().unwrap_or(f64::NAN),
                    x.get(1).copied().unwrap_or(f64::NAN),
                );
                let radius = 1.0 + g;
                vec![
                    radius * (x0 * FRAC_PI_2).cos() * (x1 * FRAC_PI_2).cos(),
                    radius * (x0 * FRAC_PI_2).cos() * (x1 * FRAC_PI_2).sin(),
                    radius * (x0 * FRAC_PI_2).sin(),
                ]
            }
            Kind::ConstrEx => {
                let (x0, x1) = (
                    x.first().copied().unwrap_or(f64::NAN),
                    x.get(1).copied().unwrap_or(f64::NAN),
                );
                vec![x0, (1.0 + x1) / x0]
            }
            Kind::Suite(which) => which.evaluate(&x),
        }
    }

    /// The constraint values at `point` — **`≤ 0` is satisfied**, atune's (and
    /// Optuna's) sign convention.
    ///
    /// Empty for an unconstrained problem, which is a *declaration of nothing*
    /// rather than a declaration of feasibility
    /// ([`Point::new`](atune_core::pareto::Point::new)).
    #[must_use]
    pub fn constraints(&self, point: &Assignment) -> Vec<f64> {
        match self.kind {
            Kind::ConstrEx => {
                let x = self.coordinates(point);
                let (x0, x1) = (
                    x.first().copied().unwrap_or(f64::NAN),
                    x.get(1).copied().unwrap_or(f64::NAN),
                );
                // g₁: x₁ + 9x₀ ≥ 6   and   g₂: −x₁ + 9x₀ ≥ 1, as ≤ 0 violations.
                vec![6.0 - x1 - 9.0 * x0, 1.0 + x1 - 9.0 * x0]
            }
            _ => Vec::new(),
        }
    }

    /// The Euclidean distance from an objective vector to the **true** Pareto
    /// front.
    ///
    /// The convergence axis, and the reason every problem here has an analytic
    /// front. For [`dtlz2`](MoProblem::try_new_with_dtlz2) the answer is closed-form
    /// (`|‖f‖ − 1|`, since the front is the unit sphere and the nearest point on
    /// a sphere lies along the ray), as it is for DTLZ3 and DTLZ4 and for
    /// DTLZ1's simplex (a Euclidean projection); for a curve front it is a scan
    /// of 1024 curve points followed by 40 ternary-search steps between the
    /// winner's neighbours, and for DTLZ7's surface front a lattice scan
    /// followed by Gauss–Newton steps on the surface's parametrization, so the
    /// answer is a property of the front rather than of the sampling density.
    ///
    /// A malformed vector (wrong arity, non-finite) yields
    /// [`f64::INFINITY`] — unmeasurably far, never accidentally good.
    #[must_use]
    pub fn distance_to_front(&self, values: &[f64]) -> f64 {
        if values.len() != self.n_objectives || values.iter().any(|v| !v.is_finite()) {
            return f64::INFINITY;
        }
        if self.kind == Kind::Dtlz2 {
            let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
            return (norm - 1.0).abs();
        }
        if let Kind::Suite(which) = self.kind
            && let Some(distance) = which.closed_form_distance(values)
        {
            return distance;
        }
        self.sampled_front_distance(values)
    }

    fn sampled_front_distance(&self, values: &[f64]) -> f64 {
        let (nearest, mut best) = self.nearest_sample(values);
        if let Some((surface, steps)) = self.front.surface {
            return suite::refine_on_surface(values, surface, steps, nearest, best);
        }
        let Some(curve) = self.front.curve else {
            return best;
        };
        // Refine inside the bracket the scan won, so the answer is a property of
        // the curve rather than of the sampling density.
        let last = FRONT_SAMPLES.saturating_sub(1);
        let mut low = fraction(nearest.saturating_sub(1), last);
        let mut high = fraction((nearest + 1).min(last), last);
        for _ in 0..REFINEMENTS {
            let third = (high - low) / 3.0;
            let (left, right) = (low + third, high - third);
            let (d_left, d_right) = (euclid(values, &curve(left)), euclid(values, &curve(right)));
            best = best.min(d_left).min(d_right);
            if d_left < d_right {
                high = right;
            } else {
                low = left;
            }
        }
        best
    }

    fn nearest_sample(&self, values: &[f64]) -> (usize, f64) {
        let mut best = f64::INFINITY;
        let mut nearest = 0;
        for (index, target) in self.front.samples.iter().enumerate() {
            let distance = euclid(values, target);
            if distance < best {
                best = distance;
                nearest = index;
            }
        }
        (nearest, best)
    }

    /// Reads the decision variables out of an assignment, in declaration order.
    fn coordinates(&self, point: &Assignment) -> Vec<f64> {
        self.vars
            .iter()
            .map(|var| {
                point
                    .get(&var.name)
                    .and_then(ParamValue::as_f64)
                    .unwrap_or(f64::NAN)
            })
            .collect()
    }

    /// Builds a problem from its variables and its analytic front.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if a bound is not
    /// finite or a name repeats — which the named constructors never produce.
    pub(super) fn try_new_with_definition(
        kind: Kind,
        name: &str,
        ranges: &[(f64, f64)],
        n_objectives: usize,
        front: TrueFront,
        reference: Vec<f64>,
    ) -> Result<Self> {
        let vars: Vec<Var> = ranges
            .iter()
            .enumerate()
            .map(|(index, (low, high))| Var {
                name: format!("x{index}"),
                low: *low,
                high: *high,
            })
            .collect();
        let mut specs = Vec::with_capacity(vars.len());
        for var in &vars {
            specs.push(ParamSpec::try_new(
                var.name.clone(),
                Distribution::try_new_with_float(var.low, var.high)?,
            )?);
        }
        Ok(Self {
            kind,
            name: name.to_owned(),
            vars,
            schema: SpaceSchema::try_new(specs)?,
            n_objectives,
            front,
            reference,
        })
    }

    /// **ZDT1** in `dim` dimensions over `[0, 1]^dim`.
    ///
    /// `f₁ = x₀`, `g = 1 + 9·mean(x₁..x_{d−1})`, `f₂ = g·(1 − √(f₁/g))`. Every
    /// Pareto-optimal solution has `x₁.. = 0`, i.e. `g = 1`, so the true front is
    /// the convex curve `f₂ = 1 − √f₁` for `f₁ ∈ [0, 1]`.
    ///
    /// The standard multi-objective baseline: unimodal, separable, and with a
    /// *knowable* answer, so "did the front converge" is a measurement rather
    /// than an opinion.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if the schema is
    /// malformed — never for `dim ≥ 2`.
    pub fn try_new_with_zdt1(dim: usize) -> Result<Self> {
        /// The convex front `f₂ = 1 − √f₁`.
        fn curve(u: f64) -> Vec<f64> {
            vec![u, 1.0 - u.sqrt()]
        }
        Self::try_new_with_definition(
            Kind::Zdt1,
            &format!("zdt1-{dim}d"),
            &vec![(0.0, 1.0); dim],
            2,
            TrueFront::new(curve),
            vec![1.1, 1.1],
        )
    }

    /// **ZDT2** in `dim` dimensions over `[0, 1]^dim`.
    ///
    /// As [`zdt1`](MoProblem::try_new_with_zdt1) but `f₂ = g·(1 − (f₁/g)²)`, so the true front
    /// is the **concave** curve `f₂ = 1 − f₁²`.
    ///
    /// Concavity is the point: a weighted-sum scalarization can only ever return
    /// points on the *convex hull* of the front, so on ZDT2 it reaches the two
    /// extremes and nothing between them. Only a dominance-based ranking — which
    /// is what NSGA-II is — covers the interior, and this is the problem that
    /// shows it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if the schema is
    /// malformed — never for `dim ≥ 2`.
    pub fn try_new_with_zdt2(dim: usize) -> Result<Self> {
        /// The concave front `f₂ = 1 − f₁²`.
        fn curve(u: f64) -> Vec<f64> {
            vec![u, u.mul_add(-u, 1.0)]
        }
        Self::try_new_with_definition(
            Kind::Zdt2,
            &format!("zdt2-{dim}d"),
            &vec![(0.0, 1.0); dim],
            2,
            TrueFront::new(curve),
            vec![1.1, 1.1],
        )
    }

    /// **DTLZ2** with three objectives in `dim` dimensions over `[0, 1]^dim`.
    ///
    /// `g = Σ_{i≥2} (xᵢ − ½)²`, and with `r = 1 + g`
    ///
    /// ```text
    /// f₁ = r·cos(x₀π/2)·cos(x₁π/2)
    /// f₂ = r·cos(x₀π/2)·sin(x₁π/2)
    /// f₃ = r·sin(x₀π/2)
    /// ```
    ///
    /// The true front is `g = 0` — the positive octant of the **unit sphere**,
    /// `Σ fᵢ² = 1` — which is why the distance to it is closed-form here.
    ///
    /// Three objectives are not two: the crowding distance sums over one more
    /// axis, the hypervolume switches from the `O(N log N)` staircase sweep to
    /// the `O(N² log N)` dimension sweep, and a front is a surface rather than a
    /// curve. A two-objective-only oracle would leave all of that unmeasured.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if the schema is
    /// malformed — never for `dim ≥ 3`.
    pub fn try_new_with_dtlz2(dim: usize) -> Result<Self> {
        // The sphere octant on a regular (θ, φ) lattice: 64² for the front (which
        // `front_span` reads; `distance_to_front` is analytic here) and 12² ≈
        // `REFERENCE_SET_SIZE` for the IGD target set. The coarse set is built
        // separately rather than strided out of the fine one, because striding a
        // row-major lattice keeps only a couple of meridians.
        Self::try_new_with_definition(
            Kind::Dtlz2,
            &format!("dtlz2-{dim}d"),
            &vec![(0.0, 1.0); dim],
            3,
            TrueFront {
                samples: octant_lattice(64),
                curve: None,
                surface: None,
                reference_set: octant_lattice(12),
            },
            vec![1.1, 1.1, 1.1],
        )
    }

    /// Deb's **CONSTR**: the constrained two-objective problem whose
    /// unconstrained optimum is illegal.
    ///
    /// `x₀ ∈ [0.1, 1]`, `x₁ ∈ [0, 5]`, minimize `f₁ = x₀` and `f₂ = (1 + x₁)/x₀`
    /// subject to
    ///
    /// ```text
    /// g₁:  x₁ + 9x₀ ≥ 6        →   6 − x₁ − 9x₀ ≤ 0
    /// g₂: −x₁ + 9x₀ ≥ 1        →   1 + x₁ − 9x₀ ≤ 0
    /// ```
    ///
    /// The *unconstrained* front is `x₁ = 0`, `f₂ = 1/f₁` over the whole
    /// `f₁ ∈ [0.1, 1]` — and its left half violates `g₁`. The constrained front
    /// is therefore `f₂ = (7 − 9f₁)/f₁` on the `g₁` boundary for
    /// `f₁ ∈ [7/18, 2/3]` and `f₂ = 1/f₁` for `f₁ ∈ [2/3, 1]`.
    ///
    /// That geometry is exactly what makes the problem a feasibility test with
    /// teeth: an infeasible point such as `(x₀, x₁) = (0.2, 0)` has objectives
    /// `(0.2, 5)`, which **dominates** most of the legal front. A sampler that
    /// ranks by objectives alone will fill its population with it; a
    /// feasibility-first one will not
    /// ([`constrained_dominates`](atune_core::pareto::constrained_dominates)).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if the schema is
    /// malformed — never, for these fixed bounds.
    pub fn try_new_with_constr_ex() -> Result<Self> {
        /// `u ∈ [0, 1]` parametrizes `f₁` over `[7/18, 1]` along the two arcs.
        fn curve(u: f64) -> Vec<f64> {
            let f1 = (7.0_f64 / 18.0).mul_add(1.0 - u, u);
            let f2 = if f1 <= 2.0 / 3.0 {
                9.0_f64.mul_add(-f1, 7.0) / f1
            } else {
                1.0 / f1
            };
            vec![f1, f2]
        }
        Self::try_new_with_definition(
            Kind::ConstrEx,
            "constr-ex",
            &[(0.1, 1.0), (0.0, 5.0)],
            2,
            TrueFront::new(curve),
            vec![1.1, 9.9],
        )
    }
}

/// ZDT's shared `g`: `1` exactly on the true Pareto set, up to `10` away from it.
pub(super) fn zdt_g(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    let tail = &x[1..];
    9.0f64.mul_add(tail.iter().sum::<f64>() / count(tail.len()), 1.0)
}

/// A count as an exact `f64`, without an `as` cast. The `u32` hop is lossless
/// for any count whose vectors fit in memory.
///
/// **Numerators only.** `0` maps to `0.0`, which is what a count of nothing
/// means; [`count`] is the clamped form and is for denominators.
pub(super) fn exact_count(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// A **denominator** as an exact `f64`, never zero.
///
/// The `.max(1)` is a division guard and nothing more, so this must never be
/// used for the numerator of a rate: a fully-infeasible 8-trial run would then
/// report `1/8` feasible instead of `0`. Use [`exact_count`] there — the split
/// exists because that bug shipped once.
pub(super) fn count(n: usize) -> f64 {
    exact_count(n.max(1))
}

/// `i / n` as an exact fraction, without an `as` cast.
pub(super) fn fraction(i: usize, n: usize) -> f64 {
    exact_count(i) / count(n)
}

/// Everything the oracle knows about a problem's true Pareto front: a fine
/// discretization to scan, the parametrization to refine against, and the coarse
/// target set IGD measures coverage over.
///
/// One struct rather than three constructor arguments, because the three are
/// only ever built together and only ever make sense together.
#[derive(Debug, Clone)]
pub(super) struct TrueFront {
    /// A fine discretization, in objective space ([`FRONT_SAMPLES`] points for a
    /// curve).
    pub(super) samples: Vec<Vec<f64>>,
    /// The front's own parametrization, for
    /// [`distance_to_front`](MoProblem::distance_to_front)'s refinement pass;
    /// `None` where the distance is closed-form (DTLZ2's sphere) or the front is
    /// a surface.
    pub(super) curve: Option<FrontCurve>,
    /// A surface front's parametrization and the side of the row-major
    /// `steps × steps` lattice [`samples`](TrueFront::samples) was taken on, for
    /// the surface refinement pass; `None` for a curve or a closed-form front.
    pub(super) surface: Option<(FrontSurface, usize)>,
    /// An evenly-distributed subsample — the target set
    /// [`MoReport::inverted_generational_distance`](super::MoReport::inverted_generational_distance) measures coverage against.
    pub(super) reference_set: Vec<Vec<f64>>,
}

impl TrueFront {
    /// The front of a parametric curve, sampled at both densities.
    pub(super) fn new(curve: FrontCurve) -> Self {
        Self {
            samples: (0..FRONT_SAMPLES)
                .map(|index| curve(fraction(index, FRONT_SAMPLES - 1)))
                .collect(),
            curve: Some(curve),
            surface: None,
            reference_set: (0..REFERENCE_SET_SIZE)
                .map(|index| curve(fraction(index, REFERENCE_SET_SIZE - 1)))
                .collect(),
        }
    }
}

/// The positive octant of the unit sphere on a regular `steps × steps` (θ, φ)
/// lattice — DTLZ2's true front.
pub(super) fn octant_lattice(steps: usize) -> Vec<Vec<f64>> {
    let mut points = Vec::with_capacity(steps * steps);
    for i in 0..steps {
        for j in 0..steps {
            let theta = FRAC_PI_2 * fraction(i, steps - 1);
            let phi = FRAC_PI_2 * fraction(j, steps - 1);
            points.push(vec![
                theta.cos() * phi.cos(),
                theta.cos() * phi.sin(),
                theta.sin(),
            ]);
        }
    }
    points
}

/// The Euclidean distance between two objective vectors.
pub(super) fn euclid(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::{Kind, MoProblem, TrueFront};

    fn problem_with_samples(samples: Vec<Vec<f64>>) -> MoProblem {
        MoProblem::try_new_with_definition(
            Kind::Zdt1,
            "nearest-sample-test",
            &[(0.0, 1.0)],
            2,
            TrueFront {
                samples,
                curve: None,
                surface: None,
                reference_set: Vec::new(),
            },
            vec![1.0, 1.0],
        )
        .unwrap()
    }

    #[test]
    fn nearest_sample_keeps_zero_for_empty_samples_and_first_exact_tie() {
        let empty = problem_with_samples(Vec::new());
        let (index, distance) = empty.nearest_sample(&[3.0, 4.0]);
        assert_eq!(index, 0);
        assert!(distance.is_infinite());

        let tied = problem_with_samples(vec![vec![0.0, 0.0], vec![2.0, 0.0]]);
        let (index, distance) = tied.nearest_sample(&[1.0, 0.0]);
        assert_eq!(index, 0);
        assert_eq!(distance.to_bits(), 1.0_f64.to_bits());
    }
}
