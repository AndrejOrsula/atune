//! The NSGA-II oracle's driver: prove [`Nsga2`] finds a **Pareto front**, not a
//! point.
//!
//! This is to NSGA-II what [`cmaes_bench`](crate::cmaes_bench) is to CMA-ES and
//! [`dehb_bench`](crate::dehb_bench) is to DEHB, with one difference that changes
//! everything about how quality is measured: a multi-objective study has **no
//! best value**. [`StudyView::best`](atune_core::study::StudyView::best)
//! deliberately answers `None` (`docs/extending/sampler.md`), so the
//! best-so-far [`Curve`](crate::problem::Curve) every other oracle here compares
//! does not exist. What is compared instead is the *front*, along the three axes
//! the multi-objective literature separates on purpose:
//!
//! | Axis | Question | Measured by |
//! |---|---|---|
//! | **Coverage** | how much objective space does the front dominate? | [`MoReport::hypervolume`] |
//! | **Convergence** | how far is the front from the *true* one? | [`MoReport::convergence`] |
//! | **Diversity** | is the front *spread*, or one point cloned? | [`MoReport::spread`], [`MoReport::spacing`] |
//!
//! Hypervolume alone is not enough, which is the whole reason the other two are
//! here: it is a single scalar that a front can raise either by converging or by
//! spreading, so a sampler that collapses onto one excellent corner and a sampler
//! that scatters weakly can score alike. Crowding distance — NSGA-II's entire
//! diversity mechanism — is only visible on the third row, and
//! [`CrowdlessNsga2`] is the sentinel
//! that proves the third row bites.
//!
//! # The problems, and why each one is here
//!
//! | Problem | Objectives | True front | What it is for |
//! |---|---|---|---|
//! | [`MoProblem::zdt1`] | 2 | convex, `f₂ = 1 − √f₁` | the standard baseline; a *knowable* answer to converge to |
//! | [`MoProblem::zdt2`] | 2 | **non-convex**, `f₂ = 1 − f₁²` | the case a scalarizing (weighted-sum) searcher provably cannot cover — only dominance-based ranking reaches the interior of a concave front |
//! | [`MoProblem::dtlz2`] | 3 | the unit sphere octant | three objectives: crowding distance and the hypervolume sweep both change shape at `m = 3` |
//! | [`MoProblem::constr_ex`] | 2 + 2 constraints | piecewise analytic | feasibility-first: the *unconstrained* optimum is infeasible, so a constraint-blind front is full of points that look better and are not allowed |
//!
//! All four are in-house: the canonical formulae come from Deb's papers,
//! no reference implementation's code is used.
//!
//! # The extended suite
//!
//! The four fixtures above are what the NSGA-II oracle gates on. The rest of
//! the standard continuous ZDT and DTLZ families — ZDT3, ZDT4, ZDT6 and DTLZ1,
//! DTLZ3–DTLZ7 — are built the same way (an analytic front, a fixed reference
//! point, the same three axes) by the `suite` submodule, so any of them can be
//! handed to [`run`]; [`MoProblem::suite`] lists the whole family at the
//! literature's canonical dimensions. They are benchmark problems, not gate
//! fixtures: no oracle threshold is asserted on them.
//!
//! # How the claims are stated
//!
//! Win-**rates** over a seed set with thresholds taken from a measured 64-seed
//! sweep, never per-seed universals (`docs/project/contributing.md#numerical-validation`). The
//! measured numbers live in the `nsga2_oracle` integration test's doc comments,
//! next to the thresholds they justify.
//!
//! # Determinism
//!
//! Every run is single-worker with a fixed study seed, a
//! [`ManualClock`] and a pure objective, so [`run`] is a pure function of
//! `(searcher, problem, budget, population, seed)`. NSGA-II is population-based
//! and therefore history-dependent: that is single-worker determinism plus
//! replayability, never trial-number-indexed determinism
//! (`docs/concepts/determinism.md`).
//!
//! [`Nsga2`]: atune_core::sampler::Nsga2

use crate::crowdless_nsga2::CrowdlessNsga2;
use crate::sampler::SamplerKind;
use atune_core::Result;
use atune_core::clock::ManualClock;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::pareto::{dominates, hypervolume, is_feasible};
use atune_core::sampler::{Nsga2, Nsga3, Sampler, Tpe};
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::{Budget, Direction, Study, StudyConfig};
use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

mod suite;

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
/// [`MoReport::inverted_generational_distance`] measures coverage against.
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
type FrontCurve = fn(f64) -> Vec<f64>;

/// A parametrization of a two-dimensional true Pareto front: `(u, v) ∈ [0, 1]²`
/// to an objective vector — the surface analogue of [`FrontCurve`], for a
/// three-objective front with no closed-form distance (DTLZ7).
type FrontSurface = fn(f64, f64) -> Vec<f64>;

/// The population size every NSGA-II comparison in this oracle runs.
///
/// A genetic algorithm's front resolution can never exceed its population, and
/// its convergence speed is measured in **generations** — one generation costs
/// `population` trials, so the two pull against each other under a fixed budget.
/// `16` is where the measured sweep landed: large enough to resolve a front (the
/// oracle asserts at least 8 distinct trade-offs), small enough that a
/// gate-sized budget buys the ~30 generations a population needs to *arrive*
/// (measured on ZDT1: mean `g` falls 5.8 → 3.7 over 20 generations and only
/// reaches 1.1 by 30; at 100 it is 1.05 and the population spans the whole
/// front). Every quality claim in the oracle is a claim about a population that
/// has arrived; below 20 generations the measurement is of the budget, not of
/// the algorithm.
pub const POPULATION: usize = 16;

// ==================================================================== the problems

/// Which multi-objective test problem a [`MoProblem`] evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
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
    Suite(suite::SuiteKind),
}

/// One decision variable: a name and an inclusive linear range.
#[derive(Debug, Clone)]
struct Var {
    /// The parameter name, `x0`, `x1`, …
    name: String,
    /// Inclusive lower bound.
    low: f64,
    /// Inclusive upper bound.
    high: f64,
}

/// A multi-objective benchmark problem: a boxed continuous domain, a vector
/// objective, optional constraints, and a **known** Pareto front.
///
/// Every objective is minimized (the convention the whole crate drives), and
/// every problem's true front is analytic — which is what makes the convergence
/// axis measurable at all rather than a comparison of two searchers against each
/// other.
///
/// Build one with a named constructor and hand it to [`run`].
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
    /// [`MoReport::spread`] normalizes by.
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
    /// [`MoReport::inverted_generational_distance`] measures coverage against.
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
    /// front. For [`dtlz2`](MoProblem::dtlz2) the answer is closed-form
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

        let mut best = f64::INFINITY;
        let mut nearest = 0;
        for (index, target) in self.front.samples.iter().enumerate() {
            let distance = euclid(values, target);
            if distance < best {
                best = distance;
                nearest = index;
            }
        }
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
    fn build(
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
            specs.push(ParamSpec::new(
                var.name.clone(),
                Distribution::float(var.low, var.high)?,
            )?);
        }
        Ok(Self {
            kind,
            name: name.to_owned(),
            vars,
            schema: SpaceSchema::new(specs)?,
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
    pub fn zdt1(dim: usize) -> Result<Self> {
        /// The convex front `f₂ = 1 − √f₁`.
        fn curve(u: f64) -> Vec<f64> {
            vec![u, 1.0 - u.sqrt()]
        }
        Self::build(
            Kind::Zdt1,
            &format!("zdt1-{dim}d"),
            &vec![(0.0, 1.0); dim],
            2,
            TrueFront::parametric(curve),
            vec![1.1, 1.1],
        )
    }

    /// **ZDT2** in `dim` dimensions over `[0, 1]^dim`.
    ///
    /// As [`zdt1`](MoProblem::zdt1) but `f₂ = g·(1 − (f₁/g)²)`, so the true front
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
    pub fn zdt2(dim: usize) -> Result<Self> {
        /// The concave front `f₂ = 1 − f₁²`.
        fn curve(u: f64) -> Vec<f64> {
            vec![u, u.mul_add(-u, 1.0)]
        }
        Self::build(
            Kind::Zdt2,
            &format!("zdt2-{dim}d"),
            &vec![(0.0, 1.0); dim],
            2,
            TrueFront::parametric(curve),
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
    pub fn dtlz2(dim: usize) -> Result<Self> {
        // The sphere octant on a regular (θ, φ) lattice: 64² for the front (which
        // `front_span` reads; `distance_to_front` is analytic here) and 12² ≈
        // `REFERENCE_SET_SIZE` for the IGD target set. The coarse set is built
        // separately rather than strided out of the fine one, because striding a
        // row-major lattice keeps only a couple of meridians.
        Self::build(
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
    pub fn constr_ex() -> Result<Self> {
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
        Self::build(
            Kind::ConstrEx,
            "constr-ex",
            &[(0.1, 1.0), (0.0, 5.0)],
            2,
            TrueFront::parametric(curve),
            vec![1.1, 9.9],
        )
    }
}

/// ZDT's shared `g`: `1` exactly on the true Pareto set, up to `10` away from it.
fn zdt_g(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    let tail = &x[1..];
    9.0f64.mul_add(tail.iter().sum::<f64>() / count(tail.len()), 1.0)
}

/// A count as an exact `f64` (the counts here are tiny, so the `u16` hop is
/// lossless and no `as` cast is needed).
///
/// **Numerators only.** `0` maps to `0.0`, which is what a count of nothing
/// means; [`count`] is the clamped form and is for denominators.
fn exact_count(n: usize) -> f64 {
    f64::from(u16::try_from(n).unwrap_or(u16::MAX))
}

/// A **denominator** as an exact `f64`, never zero.
///
/// The `.max(1)` is a division guard and nothing more, so this must never be
/// used for the numerator of a rate: a fully-infeasible 8-trial run would then
/// report `1/8` feasible instead of `0`. Use [`exact_count`] there — the split
/// exists because that bug shipped once.
fn count(n: usize) -> f64 {
    exact_count(n.max(1))
}

/// `i / n` as an exact fraction, without an `as` cast (both are small counts).
fn fraction(i: usize, n: usize) -> f64 {
    f64::from(u16::try_from(i).unwrap_or(u16::MAX))
        / f64::from(u16::try_from(n.max(1)).unwrap_or(u16::MAX))
}

/// Everything the oracle knows about a problem's true Pareto front: a fine
/// discretization to scan, the parametrization to refine against, and the coarse
/// target set IGD measures coverage over.
///
/// One struct rather than three constructor arguments, because the three are
/// only ever built together and only ever make sense together.
#[derive(Debug, Clone)]
struct TrueFront {
    /// A fine discretization, in objective space ([`FRONT_SAMPLES`] points for a
    /// curve).
    samples: Vec<Vec<f64>>,
    /// The front's own parametrization, for
    /// [`distance_to_front`](MoProblem::distance_to_front)'s refinement pass;
    /// `None` where the distance is closed-form (DTLZ2's sphere) or the front is
    /// a surface.
    curve: Option<FrontCurve>,
    /// A surface front's parametrization and the side of the row-major
    /// `steps × steps` lattice [`samples`](TrueFront::samples) was taken on, for
    /// the surface refinement pass; `None` for a curve or a closed-form front.
    surface: Option<(FrontSurface, usize)>,
    /// An evenly-distributed subsample — the target set
    /// [`MoReport::inverted_generational_distance`] measures coverage against.
    reference_set: Vec<Vec<f64>>,
}

impl TrueFront {
    /// The front of a parametric curve, sampled at both densities.
    fn parametric(curve: FrontCurve) -> Self {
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
fn octant_lattice(steps: usize) -> Vec<Vec<f64>> {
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
fn euclid(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

// =================================================================== the searchers

/// Which searcher a [`run`] drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoSearcher {
    /// Uniform independent sampling — the baseline every claim is measured
    /// against.
    Random,
    /// The Tree-structured Parzen Estimator at its **defaults**. Recorded
    /// honestly rather than omitted: default [`Tpe`] is *not*
    /// multi-objective-aware — with more than one direction it falls back to
    /// the uniform [`Random`](atune_core::sampler::Random) draw (the legacy
    /// behavior [`Tpe::with_hssp`] documents), so on these problems it samples
    /// exactly what [`Random`](MoSearcher::Random) samples. The MOTPE split is
    /// the opt-in [`TpeHssp`](MoSearcher::TpeHssp).
    Tpe,
    /// The real [`Nsga2`].
    Nsga2,
    /// The regression sentinel: NSGA-II with **crowding distance deleted**
    /// ([`CrowdlessNsga2`]).
    CrowdBlind,
    /// [`Tpe`] with the opt-in Optuna 5-style multi-objective split
    /// ([`Tpe::with_hssp`]): nondomination-rank fronts, HSSP (exact
    /// hypervolume subset selection) on the partial front — MOTPE. Measured by
    /// the `atune-mo-suite` harness, not gated by the oracle.
    TpeHssp,
    /// The opt-in reference-point [`Nsga3`], at the same population as
    /// [`Nsga2`](MoSearcher::Nsga2). Measured by the `atune-mo-suite` harness,
    /// not gated by the oracle.
    Nsga3,
}

impl MoSearcher {
    /// Every searcher, in a fixed order.
    pub const ALL: [Self; 4] = [Self::Random, Self::Tpe, Self::Nsga2, Self::CrowdBlind];

    /// The arms the `atune-mo-suite` measurement harness runs by default, in a
    /// fixed order: the baseline, both TPE configurations, and both genetic
    /// algorithms. Separate from [`ALL`](MoSearcher::ALL), which is the
    /// oracle's gated set and stays unchanged.
    pub const MEASURED: [Self; 5] = [
        Self::Random,
        Self::Tpe,
        Self::TpeHssp,
        Self::Nsga2,
        Self::Nsga3,
    ];

    /// Every searcher this module can build, in a fixed order.
    pub const EVERY: [Self; 6] = [
        Self::Random,
        Self::Tpe,
        Self::TpeHssp,
        Self::Nsga2,
        Self::Nsga3,
        Self::CrowdBlind,
    ];

    /// The searcher whose [`label`](MoSearcher::label) is `label`, if any.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::EVERY
            .into_iter()
            .find(|searcher| searcher.label() == label)
    }

    /// The lowercase label used in reports and assertion messages.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Tpe => "tpe",
            Self::Nsga2 => "nsga2",
            Self::CrowdBlind => "nsga2-no-crowding",
            Self::TpeHssp => "tpe-hssp",
            Self::Nsga3 => "nsga3",
        }
    }

    /// Builds a fresh sampler of this kind.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if `population`
    /// is outside the legal range (the population-based kinds only).
    pub fn build(self, population: usize) -> Result<Arc<dyn Sampler>> {
        Ok(match self {
            Self::Random => SamplerKind::Random.build(),
            Self::Tpe => SamplerKind::Tpe.build(),
            Self::Nsga2 => Arc::new(Nsga2::with_population_size(population)?),
            Self::CrowdBlind => Arc::new(CrowdlessNsga2::with_population_size(population)?),
            Self::TpeHssp => Arc::new(Tpe::new().with_hssp(true)),
            Self::Nsga3 => Arc::new(Nsga3::with_population_size(population)?),
        })
    }
}

// ====================================================================== the report

/// One searcher's run over one multi-objective problem, and the front metrics
/// computed from it.
///
/// The front is the one the **framework itself** reports
/// ([`Study::pareto_front`]) — copied **verbatim**, not recomputed and not
/// filtered here, so an assertion about it is an assertion about what a user
/// would actually get. In particular
/// [`front_is_feasible`](MoReport::front_is_feasible) is a statement about
/// atune's constrained ranking rather than about this module's bookkeeping.
#[derive(Debug, Clone, PartialEq)]
pub struct MoReport {
    /// The searcher's label.
    pub label: String,
    /// The study directions the objectives were ranked under.
    pub directions: Vec<Direction>,
    /// Every completed trial's objective vector, in trial-number order.
    pub values: Vec<Vec<f64>>,
    /// Each trial's constraint values, parallel to [`values`](MoReport::values);
    /// an empty entry means the trial declared none.
    pub constraints: Vec<Vec<f64>>,
    /// The Pareto front the study reports, in trial-number order.
    pub front: Vec<Vec<f64>>,
    /// Each front member's constraint values, parallel to
    /// [`front`](MoReport::front).
    pub front_constraints: Vec<Vec<f64>>,
}

impl MoReport {
    /// How many trials the run completed.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        self.values.len()
    }

    /// How many points the reported front holds.
    #[must_use]
    pub fn front_size(&self) -> usize {
        self.front.len()
    }

    /// `true` if **every** member of the reported front is feasible.
    ///
    /// The feasibility-first claim, stated on the framework's own answer: because
    /// [`constrained_dominates`](atune_core::pareto::constrained_dominates) ranks
    /// any feasible solution above any infeasible one, a study that evaluated at
    /// least one feasible point must report a wholly feasible front. Trivially
    /// `true` for an unconstrained problem, where nothing declared feasibility
    /// either way.
    #[must_use]
    pub fn front_is_feasible(&self) -> bool {
        self.front_constraints
            .iter()
            .all(|values| is_feasible(values))
    }

    /// The **hypervolume** the front covers against `reference` — the coverage
    /// axis.
    ///
    /// Computed over the front's **feasible** members, exactly as
    /// [`StudyView::hypervolume`](atune_core::study::StudyView::hypervolume)
    /// does: an infeasible solution has not earned the objective space it appears
    /// to cover. (It reaches the front at all only when nothing feasible exists,
    /// which none of the fixtures here produce — see
    /// [`front_is_feasible`](MoReport::front_is_feasible).)
    ///
    /// # Errors
    ///
    /// Everything [`hypervolume`] reports.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        let feasible: Vec<Vec<f64>> = self
            .front
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                self.front_constraints
                    .get(*index)
                    .is_none_or(|values| is_feasible(values))
            })
            .map(|(_, point)| point.clone())
            .collect();
        hypervolume(&feasible, reference, &self.directions)
    }

    /// The front's span in one objective: `max − min` over its members.
    ///
    /// `0` for an empty or single-point front — which is the honest answer, and
    /// the reason a clone farm fails [`spread`](MoReport::spread).
    #[must_use]
    pub fn span(&self, objective: usize) -> f64 {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for point in &self.front {
            if let Some(value) = point.get(objective).filter(|v| v.is_finite()) {
                low = low.min(*value);
                high = high.max(*value);
            }
        }
        if low > high { 0.0 } else { high - low }
    }

    /// The **diversity** axis: the smallest fraction of the true front's span
    /// that the reported front covers, over all objectives.
    ///
    /// `1.0` means the front reaches from one extreme of the true front to the
    /// other in *every* objective; `0.0` means it is a single point. The minimum
    /// over objectives — not the mean — because a front that spreads along one
    /// axis and collapses along another has not covered the trade-off, and a mean
    /// would hide exactly that.
    ///
    /// This is the measurement crowding distance exists to move: a sampler that
    /// finds one good point and clones it scores `0` here while still scoring
    /// respectably on hypervolume, which is why the oracle asserts both.
    #[must_use]
    pub fn spread(&self, problem: &MoProblem) -> f64 {
        problem
            .front_span()
            .iter()
            .enumerate()
            .map(|(objective, reachable)| {
                if *reachable <= 0.0 {
                    0.0
                } else {
                    (self.span(objective) / reachable).clamp(0.0, 1.0)
                }
            })
            .fold(f64::INFINITY, f64::min)
            .min(1.0)
    }

    /// Schott's **spacing** metric: the standard deviation of each front member's
    /// distance to its nearest neighbour on the front.
    ///
    /// Lower is more evenly distributed. Reported rather than gated, and
    /// deliberately so: spacing measures *evenness*, not *extent*, so a front
    /// collapsed onto a single cluster scores a perfect `0`. It is the classic
    /// example of a diversity metric that a degenerate front games, which is why
    /// [`spread`](MoReport::spread) is the one the assertions use.
    ///
    /// `0` for a front of fewer than two points.
    #[must_use]
    pub fn spacing(&self) -> f64 {
        if self.front.len() < 2 {
            return 0.0;
        }
        let nearest: Vec<f64> = self
            .front
            .iter()
            .enumerate()
            .map(|(index, point)| {
                self.front
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != index)
                    .map(|(_, other)| euclid(point, other))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let mean = nearest.iter().sum::<f64>() / count(nearest.len());
        (nearest
            .iter()
            .map(|distance| (distance - mean) * (distance - mean))
            .sum::<f64>()
            / count(nearest.len()))
        .sqrt()
    }

    /// The **convergence** axis: the mean distance from the reported front to the
    /// true one (the generational distance).
    ///
    /// [`f64::INFINITY`] for an empty front — nothing to measure, never
    /// accidentally good.
    #[must_use]
    pub fn convergence(&self, problem: &MoProblem) -> f64 {
        if self.front.is_empty() {
            return f64::INFINITY;
        }
        self.front
            .iter()
            .map(|point| problem.distance_to_front(point))
            .sum::<f64>()
            / count(self.front.len())
    }

    /// The **inverted generational distance**: the mean, over a dense sample of
    /// the *true* front, of the distance to the nearest reported front member.
    ///
    /// The metric that measures convergence **and** coverage in one number, and
    /// the one this oracle leads with. [`convergence`](MoReport::convergence)
    /// (the plain generational distance) asks "is what I found near the front",
    /// which a run can score well on while covering a tenth of it — and which an
    /// *archive* front is unfairly punished by, since a study's reported front
    /// keeps every historical extreme, including the first trial's stray minimum
    /// in one objective. IGD asks the complementary question, "is every part of
    /// the front near something I found", so a gap costs and a stray does not.
    ///
    /// [`f64::INFINITY`] for an empty front.
    #[must_use]
    pub fn inverted_generational_distance(&self, problem: &MoProblem) -> f64 {
        if self.front.is_empty() {
            return f64::INFINITY;
        }
        let targets = problem.reference_set();
        if targets.is_empty() {
            return f64::INFINITY;
        }
        targets
            .iter()
            .map(|target| {
                self.front
                    .iter()
                    .map(|member| euclid(member, target))
                    .fold(f64::INFINITY, f64::min)
            })
            .sum::<f64>()
            / count(targets.len())
    }

    /// The mean distance to the true front of the **last `1/divisor`** of the
    /// evaluated points — where the search *ended up*, as opposed to what it
    /// archived.
    ///
    /// The complement to the two front metrics, and the sharpest statement of
    /// what a population-based sampler does: NSGA-II's last generation *is* its
    /// answer, while a study's reported front is an archive that keeps every
    /// historical extreme, and uniform random search's "front" is the lucky tail
    /// of a stationary cloud. Measuring the tail of the trial sequence compares
    /// the searchers where they actually differ.
    ///
    /// `tail_convergence(problem, 4)` is the last quarter. [`f64::INFINITY`] for
    /// an empty run.
    #[must_use]
    pub fn tail_convergence(&self, problem: &MoProblem, divisor: usize) -> f64 {
        let total = self.values.len();
        if total == 0 {
            return f64::INFINITY;
        }
        let keep = (total / divisor.max(1)).max(1);
        let tail = self.values.get(total.saturating_sub(keep)..).unwrap_or(&[]);
        if tail.is_empty() {
            return f64::INFINITY;
        }
        tail.iter()
            .map(|point| problem.distance_to_front(point))
            .sum::<f64>()
            / count(tail.len())
    }

    /// The fraction of completed trials that were **feasible**.
    ///
    /// `1.0` for an unconstrained problem (a trial that declared no constraints
    /// is not infeasible — it said nothing about feasibility).
    #[must_use]
    pub fn feasible_rate(&self) -> f64 {
        if self.constraints.is_empty() {
            return 1.0;
        }
        let feasible = self
            .constraints
            .iter()
            .filter(|values| is_feasible(values))
            .count();
        exact_count(feasible) / count(self.constraints.len())
    }

    /// The feasible fraction of the **last `1/divisor`** of the run.
    ///
    /// Where the population *ended up*, as opposed to where it started: the first
    /// generation is a uniform random draw whatever the sampler, so a whole-run
    /// feasibility rate is diluted by it. `tail_feasible_rate(4)` is the last
    /// quarter.
    #[must_use]
    pub fn tail_feasible_rate(&self, divisor: usize) -> f64 {
        let total = self.constraints.len();
        if total == 0 {
            return 1.0;
        }
        let keep = (total / divisor.max(1)).max(1);
        let tail = self
            .constraints
            .get(total.saturating_sub(keep)..)
            .unwrap_or(&[]);
        let feasible = tail.iter().filter(|values| is_feasible(values)).count();
        exact_count(feasible) / count(tail.len())
    }

    /// How many evaluated points were **infeasible yet dominate** a member of the
    /// reported front on the raw objectives alone.
    ///
    /// The feasibility-first claim, stated so it can fail: if this is `0` the
    /// constrained problem never actually tempted the sampler, and asserting that
    /// the front is feasible would prove nothing. A positive count means the run
    /// really did evaluate better-looking illegal points and the front declined
    /// them.
    #[must_use]
    pub fn infeasible_dominators(&self) -> usize {
        self.values
            .iter()
            .zip(&self.constraints)
            .filter(|(values, constraints)| {
                !is_feasible(constraints)
                    && self
                        .front
                        .iter()
                        .any(|member| dominates(values, member, &self.directions))
            })
            .count()
    }
}

// ====================================================================== the driver

/// Runs `searcher` on `problem` for `budget` trials under study seed `seed`, with
/// the default [`POPULATION`].
///
/// # Errors
///
/// As [`run_with_population`].
pub fn run(searcher: MoSearcher, problem: &MoProblem, budget: u64, seed: u64) -> Result<MoReport> {
    run_with_population(searcher, problem, budget, seed, POPULATION)
}

/// [`run`] with an explicit NSGA-II/NSGA-III population size (ignored by the
/// samplers that have no population).
///
/// Drives the **real** [`Study`] loop — single worker,
/// [`ManualClock`], [`MemStorage`](atune_core::storage::MemStorage) — rather than
/// the sampler seam directly, for the same reason
/// [`cmaes_bench`](crate::cmaes_bench) does: a stateful sampler only learns
/// through [`after_trial`](Sampler::after_trial), which
/// [`harness::optimize`](crate::harness::optimize) deliberately never calls. It
/// is also the only way to exercise
/// [`record_constraints`](TrialCtx::record_constraints), which is a study-loop
/// facility.
///
/// # Errors
///
/// Whatever the study reports: a malformed space, a refused population size, or
/// a constraint value the loop rejects (the built-in problems never produce one).
pub fn run_with_population(
    searcher: MoSearcher,
    problem: &MoProblem,
    budget: u64,
    seed: u64,
    population: usize,
) -> Result<MoReport> {
    let config = StudyConfig::new(problem.name())
        .with_seed(seed)
        .with_directions(problem.directions())?
        .with_space(problem.schema().clone());
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(searcher.build(population)?)
        .budget(Budget::trials(budget))
        .create(config)?;

    let evaluated = problem.clone();
    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let mut point = Assignment::new();
        for spec in evaluated.schema() {
            let value = ctx.suggest_declared(spec.name())?;
            point.insert(spec.name(), value);
        }
        let constraints = evaluated.constraints(&point);
        if !constraints.is_empty() {
            ctx.record_constraints(&constraints)?;
        }
        Ok(evaluated.eval(&point).into())
    })?;

    report_from_study(problem, &study, searcher.label())
}

/// Reads a finished run back out of storage.
fn report_from_study(problem: &MoProblem, study: &Study, label: &str) -> Result<MoReport> {
    let view = study.view()?;
    let mut values = Vec::new();
    let mut constraints = Vec::new();
    for trial in view.completed() {
        let Some(objective) = trial.objective_value() else {
            continue;
        };
        values.push(objective.to_vec());
        if problem.is_constrained() {
            constraints.push(study.trial_constraints(trial.id)?.unwrap_or_default());
        }
    }

    // The framework's own answer, verbatim: `Study::pareto_front` attaches each
    // trial's recorded constraints and ranks by `constrained_dominates`, so this
    // is the front a user reads — feasibility included, not imposed here.
    let mut front = Vec::new();
    let mut front_constraints = Vec::new();
    for trial in study.pareto_front()? {
        let Some(objective) = trial.objective_value() else {
            continue;
        };
        front.push(objective.to_vec());
        front_constraints.push(trial.constraints.clone());
    }

    Ok(MoReport {
        label: label.to_owned(),
        directions: problem.directions(),
        values,
        constraints,
        front,
        front_constraints,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::{MoProblem, MoReport, MoSearcher, run};
    use atune_core::space::{Assignment, ParamValue};
    use atune_core::study::Direction;

    /// The assignment at problem coordinates `coords`.
    fn point(coords: &[f64]) -> Assignment {
        let mut a = Assignment::new();
        for (index, value) in coords.iter().enumerate() {
            a.insert(format!("x{index}"), ParamValue::F64(*value));
        }
        a
    }

    /// A report holding exactly `front` as its front.
    fn report_of(front: Vec<Vec<f64>>, n_objectives: usize) -> MoReport {
        MoReport {
            label: "test".to_owned(),
            directions: vec![Direction::Minimize; n_objectives],
            values: front.clone(),
            constraints: Vec::new(),
            front,
            front_constraints: Vec::new(),
        }
    }

    #[test]
    fn a_true_pareto_point_is_at_distance_zero_and_an_interior_point_is_not() {
        // ZDT1's front is g = 1, i.e. x₁.. = 0. f = (x₀, 1 − √x₀).
        let zdt1 = MoProblem::zdt1(6).unwrap();
        let on_front = zdt1.eval(&point(&[0.36, 0.0, 0.0, 0.0, 0.0, 0.0]));
        assert!((on_front[1] - 0.4).abs() < 1e-12, "f₂ = 1 − √0.36 = 0.4");
        assert!(
            zdt1.distance_to_front(&on_front) < 1e-3,
            "a true front point must measure as converged, got {}",
            zdt1.distance_to_front(&on_front)
        );
        let off_front = zdt1.eval(&point(&[0.36, 1.0, 1.0, 1.0, 1.0, 1.0]));
        assert!(
            zdt1.distance_to_front(&off_front) > 1.0,
            "a point with g = 10 must measure as far away"
        );

        // ZDT2's front is the concave f₂ = 1 − f₁².
        let zdt2 = MoProblem::zdt2(6).unwrap();
        let on_front = zdt2.eval(&point(&[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]));
        assert!((on_front[1] - 0.75).abs() < 1e-12, "f₂ = 1 − 0.25");
        assert!(zdt2.distance_to_front(&on_front) < 1e-3);

        // DTLZ2's front is the unit sphere octant, so ‖f‖ = 1 exactly.
        let dtlz2 = MoProblem::dtlz2(5).unwrap();
        let on_front = dtlz2.eval(&point(&[0.3, 0.7, 0.5, 0.5, 0.5]));
        let norm = on_front.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-12,
            "‖f‖ = 1 on the front, got {norm}"
        );
        assert!(dtlz2.distance_to_front(&on_front) < 1e-12);
    }

    #[test]
    fn constr_ex_makes_the_unconstrained_optimum_illegal() {
        let problem = MoProblem::constr_ex().unwrap();
        assert!(problem.is_constrained());

        // (0.2, 0) is the unconstrained shape: small f₁, small f₂ — and illegal.
        let tempting = point(&[0.2, 0.0]);
        let values = problem.eval(&tempting);
        assert_eq!(values, vec![0.2, 5.0]);
        let constraints = problem.constraints(&tempting);
        assert!(
            constraints.iter().any(|value| *value > 0.0),
            "the tempting point must violate a constraint, got {constraints:?}"
        );

        // …and it really does dominate part of the legal front.
        let dominated = problem
            .true_front()
            .iter()
            .filter(|member| member[0] >= 0.2 && member[1] >= 5.0)
            .count();
        assert!(dominated > 0, "the trap must actually bite");

        // A point on the g₁ boundary is feasible and on the front.
        let legal = point(&[0.5, 1.5]);
        assert!(problem.constraints(&legal).iter().all(|v| *v <= 1e-12));
        assert!(problem.distance_to_front(&problem.eval(&legal)) < 1e-3);
    }

    #[test]
    fn spread_is_zero_for_a_cloned_front_and_one_for_a_full_one() {
        let problem = MoProblem::zdt1(6).unwrap();
        let cloned = report_of(vec![vec![0.5, 0.5]; 8], 2);
        assert_eq!(cloned.spread(&problem), 0.0, "a clone farm has no spread");
        // …and the metric spacing games: a cloned front scores a *perfect* 0.
        assert_eq!(cloned.spacing(), 0.0);

        let full = report_of(
            (0..9)
                .map(|i| {
                    let u = f64::from(i) / 8.0;
                    vec![u, 1.0 - u.sqrt()]
                })
                .collect(),
            2,
        );
        assert!(
            full.spread(&problem) > 0.99,
            "a front reaching both extremes spans the range, got {}",
            full.spread(&problem)
        );
        assert!(full.convergence(&problem) < 1e-3);
    }

    #[test]
    fn the_hypervolume_of_the_true_front_is_the_analytic_area() {
        // ZDT1 against (1.1, 1.1): ∫₀¹ (1.1 − (1 − √u)) du + 0.1·1.1
        //                        = 0.1 + 2/3 + 0.11 = 0.87667.
        let problem = MoProblem::zdt1(6).unwrap();
        let report = report_of(problem.true_front().to_vec(), 2);
        let hv = report.hypervolume(problem.reference()).unwrap();
        assert!(
            (hv - 0.876_67).abs() < 1e-3,
            "the true front's hypervolume must match the integral, got {hv}"
        );
    }

    #[test]
    fn a_run_is_a_pure_function_of_its_inputs() {
        let problem = MoProblem::zdt1(6).unwrap();
        for searcher in MoSearcher::ALL {
            let a = run(searcher, &problem, 48, 3).unwrap();
            let b = run(searcher, &problem, 48, 3).unwrap();
            assert_eq!(a, b, "{} is not reproducible", searcher.label());
        }
    }

    #[test]
    fn the_measured_arms_are_reproducible_and_labelled_uniquely() {
        let problem = MoProblem::zdt1(6).unwrap();
        for searcher in [MoSearcher::TpeHssp, MoSearcher::Nsga3] {
            let a = run(searcher, &problem, 48, 3).unwrap();
            let b = run(searcher, &problem, 48, 3).unwrap();
            assert_eq!(a, b, "{} is not reproducible", searcher.label());
            assert_eq!(a.evaluations(), 48);
        }
        for searcher in MoSearcher::EVERY {
            assert_eq!(MoSearcher::from_label(searcher.label()), Some(searcher));
        }
        assert_eq!(MoSearcher::from_label("motpe"), None);
    }

    /// Default TPE has no multi-objective model: on a multi-objective study it
    /// draws exactly what uniform random search draws, and only the opt-in HSSP
    /// split departs from it. The measurement harness depends on knowing which
    /// arm is MOTPE.
    #[test]
    fn default_tpe_is_random_on_a_multi_objective_study_and_hssp_is_not() {
        let problem = MoProblem::zdt1(6).unwrap();
        let random = run(MoSearcher::Random, &problem, 48, 5).unwrap();
        let tpe = run(MoSearcher::Tpe, &problem, 48, 5).unwrap();
        let motpe = run(MoSearcher::TpeHssp, &problem, 48, 5).unwrap();
        assert_eq!(tpe.values, random.values);
        assert_ne!(motpe.values, random.values);
    }

    /// The feasibility **rates** count what actually happened, including nothing.
    ///
    /// Regression test. Both rates used to build their numerator with the
    /// division guard `count`, whose `.max(1)` is meaningless for a numerator: a
    /// run in which *every* trial violated reported `1/8` feasible instead of
    /// `0`, and the last-quarter rate — whose tail is two trials at this size —
    /// reported `0.5`. That is a feasibility claim the run did not earn, in the
    /// two numbers the constrained oracle reads.
    #[test]
    fn feasibility_rates_report_zero_when_nothing_is_feasible() {
        let with_constraints = |constraints: Vec<Vec<f64>>| MoReport {
            label: "test".to_owned(),
            directions: vec![Direction::Minimize; 2],
            values: vec![vec![0.0, 0.0]; constraints.len()],
            constraints,
            front: Vec::new(),
            front_constraints: Vec::new(),
        };

        let none = with_constraints(vec![vec![1.0]; 8]);
        assert_eq!(none.feasible_rate(), 0.0, "no trial satisfied anything");
        assert_eq!(none.tail_feasible_rate(4), 0.0);

        let all = with_constraints(vec![vec![-1.0]; 8]);
        assert_eq!(all.feasible_rate(), 1.0);
        assert_eq!(all.tail_feasible_rate(4), 1.0);

        // A genuine mix, so the fix is not just "always zero": 2 of 8 feasible
        // overall, and the last quarter (2 trials) half feasible.
        let mixed = with_constraints(vec![
            vec![-1.0],
            vec![1.0],
            vec![1.0],
            vec![1.0],
            vec![1.0],
            vec![1.0],
            vec![-1.0],
            vec![1.0],
        ]);
        assert_eq!(mixed.feasible_rate(), 0.25);
        assert_eq!(mixed.tail_feasible_rate(4), 0.5);

        // An unconstrained run declared nothing, which is not infeasibility.
        let plain = with_constraints(Vec::new());
        assert_eq!(plain.feasible_rate(), 1.0);
        assert_eq!(plain.tail_feasible_rate(4), 1.0);
    }

    #[test]
    fn a_constrained_run_records_and_reads_back_its_constraints() {
        let problem = MoProblem::constr_ex().unwrap();
        let report = run(MoSearcher::Nsga2, &problem, 48, 1).unwrap();
        assert_eq!(report.evaluations(), 48);
        assert_eq!(report.constraints.len(), 48);
        assert!(
            report.constraints.iter().all(|values| values.len() == 2),
            "every trial must record both constraint values"
        );
        assert!(report.front_size() > 0);
    }
}
