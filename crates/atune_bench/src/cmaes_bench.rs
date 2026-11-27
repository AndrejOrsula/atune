//! The CMA-ES benchmark checks whether [`Cmaes`] earns its place as the
//! continuous black-box optimizer — and prove it where the *covariance* is what
//! does the earning.
//!
//! This is to CMA-ES what [`dehb_bench`](crate::dehb_bench) is to DEHB and
//! [`pbt_bench`](crate::pbt_bench) is to PBT. The comparison axis here is the
//! plain one — **matched trial count** — because CMA-ES is a single-fidelity
//! sampler: every searcher gets the same number of evaluations of the same
//! objective, and the winner is whoever ends lower.
//!
//! # What is actually being claimed
//!
//! "Beats random search on a smooth bowl" is table stakes; TPE already clears
//! that bar. CMA-ES's distinguishing claim is narrower and much sharper:
//!
//! > it adapts a full covariance, so it solves an **ill-conditioned** problem
//! > whose valley runs at an angle to the coordinate axes — the case an
//! > axis-aligned searcher (uniform random, or a TPE that models each dimension
//! > with its own 1-D density) has no representation for.
//!
//! [`Landscape::try_new_with_rotated_ellipsoid`] is that problem, and it is built so the two
//! ingredients can be separated rather than asserted as a bundle:
//!
//! | Fixture | Conditioning | Frame | What it isolates |
//! |---|---|---|---|
//! | [`Landscape::try_new_with_sphere`] | `1` | — | the baseline every sampler must clear |
//! | [`Landscape::try_new_with_ellipsoid`] | `1e4` | axis-aligned | conditioning **alone** — an axis-aligned searcher can still solve it coordinate by coordinate |
//! | [`Landscape::try_new_with_rotated_ellipsoid`] | `1e4` | rotated | conditioning **off the coordinate frame** — the covariance is the only way in |
//!
//! If CMA-ES could not beat an axis-aligned searcher on the third row, its
//! covariance update would be wrong; that is a finding, not a tuning problem, and
//! [`cmaes_oracle`](../../cmaes_oracle/index.html) is where it would surface.
//!
//! # The fixtures are shifted, on purpose
//!
//! Every landscape's minimizer is displaced from the centre of its box
//! ([`Landscape::shift`]). CMA-ES starts its mean at the centre of the unit
//! hypercube — which *is* the centre of the box — so a centred optimum would hand
//! it the answer before the first generation and make every margin below a
//! measurement of the fixture rather than of the sampler. The shift is
//! irrational-looking and never lands on a Sobol node, for the same reason
//! [`Problem::new_with_shifted_sphere`](crate::problem::Problem::new_with_shifted_sphere) exists.
//!
//! # How the claims are stated
//!
//! Win-**rates** over a seed set, with thresholds taken from a measured 64-seed
//! sweep, never per-seed universals (`docs/project/contributing.md#numerical-validation`). An earlier DEHB
//! test treated a property true on about 94% of seeds as universal. Structural
//! properties of the fixtures (the condition number, the orthogonality of the
//! rotation, the location of the optimum) stay hard assertions, because those
//! really are universal.
//!
//! # Determinism
//!
//! Every run is single-worker with a fixed study seed, a
//! [`ManualClock`] and a pure objective, so a whole
//! run is reproducible ([`run`] is a pure function of
//! `(searcher, landscape, budget, seed)`). CMA-ES is stateful and
//! history-dependent, so that is single-worker determinism plus replayability,
//! never trial-number-indexed determinism (`docs/concepts/determinism.md`).
//!
//! [`Cmaes`]: atune::cmaes::Cmaes

use crate::isotropic_es::IsotropicEs;
use crate::kernel;
use crate::sampler::SamplerKind;
use atune::cmaes::Cmaes;
use atune_core::Result;
use atune_core::clock::ManualClock;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::sampler::{Qmc, Sampler, Tpe};
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::{Budget, Direction, Study, StudyConfig};
use std::f64::consts;
use std::sync::Arc;

/// The condition number every ill-conditioned fixture uses.
///
/// `1e4` is the ratio between the stiffest and the flattest axis of the
/// ellipsoid's Hessian: a step that is right for one axis is wrong by two orders
/// of magnitude for the other, which is precisely the regime an isotropic search
/// distribution cannot cover. (BBOB's own ellipsoid uses `1e6`; `1e4` keeps the
/// problem solvable inside a benchmark-sized budget while still being hopeless
/// for a searcher with no notion of scale.)
pub const CONDITION: f64 = 1e4;

/// A dimension count as an exact `f64`, without an `as` cast. The `u32` hop is
/// lossless for any dimension whose vectors fit in memory.
fn exact(n: usize) -> f64 {
    f64::from(u32::try_from(n.max(1)).unwrap_or(u32::MAX))
}

// ================================================================== the landscapes

/// Which base function a [`Landscape`] evaluates, in its own (shifted, rotated)
/// frame. Every one of them has its global minimum `0` at the origin of that
/// frame, so "the minimizer is [`Landscape::shift`]" holds uniformly.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// `Σ yᵢ²` — smooth, convex, perfectly conditioned.
    Sphere,
    /// `Σ 100(uᵢ₊₁ − uᵢ²)² + (1 − uᵢ)²` with `u = y + 1` — the banana valley.
    Rosenbrock,
    /// `10d + Σ (yᵢ² − 10 cos 2π yᵢ)` — a lattice of local minima in a bowl.
    Rastrigin,
    /// `Σ cond^(i/(d−1))·yᵢ²` — the ill-conditioned quadratic.
    Ellipsoid {
        /// The ratio between the stiffest and flattest axis.
        condition: f64,
    },
}

/// A continuous minimization problem: a boxed domain, a displaced minimizer, an
/// optional rotation, and a base function.
///
/// Build one with a named constructor and hand it to [`run`]. Every landscape
/// declares one unstepped [`Distribution::Float`] per dimension, named
/// `x0..x{d−1}` — so **every** dimension is CMA-ES-driven and the comparison is
/// about the algorithm rather than about which parameters it models.
#[derive(Debug, Clone)]
pub struct Landscape {
    /// A short label, used in reports and assertion messages.
    name: String,
    /// The inclusive lower bound of every coordinate.
    low: f64,
    /// The inclusive upper bound of every coordinate.
    high: f64,
    /// The global minimizer, in problem coordinates.
    shift: Vec<f64>,
    /// The rotation `R` applied to `x − shift`, row-major `d × d`, or `None` for
    /// an axis-aligned problem.
    rotation: Option<Vec<f64>>,
    /// The base function.
    kind: Kind,
    /// The declared search space, built once.
    schema: SpaceSchema,
}

impl Landscape {
    /// Builds a landscape over `[low, high]^dim`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if the box is
    /// degenerate — which the named constructors never produce.
    fn try_new_with_definition(
        name: &str,
        dim: usize,
        low: f64,
        high: f64,
        kind: Kind,
        rotate: bool,
    ) -> Result<Self> {
        let mut specs = Vec::with_capacity(dim);
        for i in 0..dim {
            specs.push(ParamSpec::try_new(
                format!("x{i}"),
                Distribution::try_new_with_float(low, high)?,
            )?);
        }
        Ok(Self {
            name: name.to_owned(),
            low,
            high,
            shift: default_shift(dim, low, high),
            rotation: rotate.then(|| rotation_matrix(dim)),
            kind,
            schema: SpaceSchema::try_new(specs)?,
        })
    }

    /// The **sphere**, `Σ (xᵢ − cᵢ)²` over `[-5.12, 5.12]^dim`.
    ///
    /// Smooth, convex, perfectly conditioned: the problem on which any sampler
    /// worth shipping must beat uniform random cleanly.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if a bound is not
    /// finite or a name repeats — which this constructor never produces.
    pub fn try_new_with_sphere(dim: usize) -> Result<Self> {
        Self::try_new_with_definition("sphere", dim, -5.12, 5.12, Kind::Sphere, false)
    }

    /// The **Rosenbrock** banana over `[-5, 5]^dim`.
    ///
    /// A narrow, *curved* valley: the gradient points across it almost
    /// everywhere, so progress needs a search distribution that has learned the
    /// valley's local direction. Non-convex and non-separable — the classic case
    /// for a covariance, and (unlike the ellipsoid) one where the right
    /// covariance keeps changing as the search advances.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if a bound is not
    /// finite or a name repeats — which this constructor never produces.
    pub fn try_new_with_rosenbrock(dim: usize) -> Result<Self> {
        Self::try_new_with_definition("rosenbrock", dim, -5.0, 5.0, Kind::Rosenbrock, false)
    }

    /// The **Rastrigin** lattice over `[-5.12, 5.12]^dim`.
    ///
    /// Highly multimodal with a smooth global bowl. CMA-ES is a local-ish
    /// searcher at the default population size, so this is the honest hard case,
    /// not a showcase.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if a bound is not
    /// finite or a name repeats — which this constructor never produces.
    pub fn try_new_with_rastrigin(dim: usize) -> Result<Self> {
        Self::try_new_with_definition("rastrigin", dim, -5.12, 5.12, Kind::Rastrigin, false)
    }

    /// The **axis-aligned ellipsoid**, `Σ cond^(i/(d−1))·(xᵢ − cᵢ)²` over
    /// `[-5, 5]^dim`.
    ///
    /// Ill-conditioned but *separable*: an axis-aligned searcher can still make
    /// progress one coordinate at a time. It exists to isolate conditioning from
    /// rotation — the contrast that says the headline result is about the
    /// **frame**, not merely about the condition number.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if a bound is not
    /// finite or a name repeats — which this constructor never produces.
    pub fn try_new_with_ellipsoid(dim: usize, condition: f64) -> Result<Self> {
        Self::try_new_with_definition(
            "ellipsoid",
            dim,
            -5.0,
            5.0,
            Kind::Ellipsoid { condition },
            false,
        )
    }

    /// **The distinguishing fixture**: the same ellipsoid, rotated off the
    /// coordinate frame.
    ///
    /// `f(x) = Σ cond^(i/(d−1))·yᵢ²` with `y = R(x − c)` for a fixed orthogonal
    /// `R` ([`rotation_matrix`]) that mixes every axis into every other. The
    /// spectrum is unchanged — same condition number, same difficulty for a
    /// method that understands scale — but no coordinate is now a descent
    /// direction, so a sampler that models dimensions independently is left with
    /// a problem it cannot represent. This is where covariance adaptation earns
    /// its keep or does not.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace) if a bound is not
    /// finite or a name repeats — which this constructor never produces.
    pub fn try_new_with_rotated_ellipsoid(dim: usize, condition: f64) -> Result<Self> {
        Self::try_new_with_definition(
            "rotated_ellipsoid",
            dim,
            -5.0,
            5.0,
            Kind::Ellipsoid { condition },
            true,
        )
    }

    /// The landscape's label.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The number of decision variables.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.shift.len()
    }

    /// The declared search space.
    #[must_use]
    pub const fn schema(&self) -> &SpaceSchema {
        &self.schema
    }

    /// The global minimizer, in problem coordinates.
    #[must_use]
    pub fn shift(&self) -> &[f64] {
        &self.shift
    }

    /// The rotation `R`, row-major, or `None` for an axis-aligned landscape.
    #[must_use]
    pub fn rotation(&self) -> Option<&[f64]> {
        self.rotation.as_deref()
    }

    /// The condition number of the Hessian: `1` for every fixture but the
    /// ellipsoids.
    ///
    /// Rotation does not change it — an orthogonal change of basis preserves the
    /// spectrum — which is exactly why the rotated fixture isolates the *frame*.
    #[must_use]
    pub const fn condition(&self) -> f64 {
        match self.kind {
            Kind::Ellipsoid { condition } => condition,
            Kind::Sphere | Kind::Rosenbrock | Kind::Rastrigin => 1.0,
        }
    }

    /// The **flattest** direction of an ellipsoid, in problem coordinates: the
    /// axis along which the objective grows most slowly, and therefore the one a
    /// working covariance must stretch along.
    ///
    /// `y = R(x − c)`, so the direction that maps to `y = e₀` (coefficient
    /// `cond⁰ = 1`) is row `0` of `R` — the coordinate axis `e₀` itself when the
    /// landscape is unrotated. `None` for a non-ellipsoid.
    #[must_use]
    pub fn flat_direction(&self) -> Option<Vec<f64>> {
        matches!(self.kind, Kind::Ellipsoid { .. }).then(|| self.axis_direction(0))
    }

    /// The **stiffest** direction of an ellipsoid (coefficient `cond`), the
    /// counterpart of [`flat_direction`](Landscape::flat_direction).
    #[must_use]
    pub fn steep_direction(&self) -> Option<Vec<f64>> {
        matches!(self.kind, Kind::Ellipsoid { .. })
            .then(|| self.axis_direction(self.dimension().saturating_sub(1)))
    }

    /// Row `k` of `R` (or `e_k` when unrotated) — the problem-space direction the
    /// rotated frame's `k`-th axis points along.
    fn axis_direction(&self, k: usize) -> Vec<f64> {
        let dim = self.dimension();
        match &self.rotation {
            Some(r) => (0..dim)
                .map(|j| r.get(k * dim + j).copied().unwrap_or(0.0))
                .collect(),
            None => (0..dim).map(|j| f64::from(u8::from(j == k))).collect(),
        }
    }

    /// Evaluates the objective at `assignment`.
    ///
    /// Reads `x0..x{d−1}` in order; a missing or wrong-kinded parameter yields
    /// `NaN` rather than panicking (a `NaN` never improves a best-so-far curve,
    /// so a malformed assignment degrades instead of aborting a run).
    #[must_use]
    pub fn eval(&self, assignment: &Assignment) -> f64 {
        let dim = self.dimension();
        let z: Vec<f64> = (0..dim)
            .map(|i| {
                assignment
                    .get(&format!("x{i}"))
                    .and_then(ParamValue::as_f64)
                    .map_or(f64::NAN, |v| v - self.shift.get(i).copied().unwrap_or(0.0))
            })
            .collect();
        let y = match &self.rotation {
            Some(r) => (0..dim)
                .map(|i| {
                    (0..dim)
                        .map(|j| {
                            r.get(i * dim + j).copied().unwrap_or(0.0)
                                * z.get(j).copied().unwrap_or(0.0)
                        })
                        .sum()
                })
                .collect(),
            None => z,
        };
        base_value(self.kind, &y)
    }

    /// The unit-hypercube coordinate of the global minimizer, per dimension.
    ///
    /// Used by the fixture checks to prove the optimum is not sitting at the
    /// centre of the box — i.e. not on CMA-ES's initial mean.
    #[must_use]
    pub fn optimum_in_unit_space(&self) -> Vec<f64> {
        self.shift
            .iter()
            .map(|c| (c - self.low) / (self.high - self.low))
            .collect()
    }
}

/// The base function of `kind` at `y`, whose global minimum is `0` at `y = 0`.
fn base_value(kind: Kind, y: &[f64]) -> f64 {
    match kind {
        Kind::Sphere => kernel::sphere(y),
        Kind::Rosenbrock => {
            // Written in `u = y + 1` so the classic minimizer `u = 1` becomes
            // `y = 0`, keeping "the minimizer is `shift`" true for every kind.
            let u: Vec<f64> = y.iter().map(|v| v + 1.0).collect();
            u.windows(2)
                .map(|w| {
                    // `windows(2)` yields exactly two entries, but `get` keeps the
                    // function total by construction rather than by argument.
                    let (a, b) = (
                        w.first().copied().unwrap_or(0.0),
                        w.get(1).copied().unwrap_or(0.0),
                    );
                    let valley = b - a * a;
                    let ridge = 1.0 - a;
                    100.0f64.mul_add(valley * valley, ridge * ridge)
                })
                .sum()
        }
        Kind::Rastrigin => kernel::rastrigin(exact(y.len()), y),
        Kind::Ellipsoid { condition } => {
            // Coefficient `cond^(i/(d−1))`: `1` on the flattest axis, `cond` on
            // the stiffest, geometrically spaced in between — so the Hessian's
            // condition number is exactly `cond`. A one-dimensional ellipsoid is
            // a sphere; the `max(1.0)` keeps that total rather than `0/0`.
            let last = (exact(y.len()) - 1.0).max(1.0);
            y.iter()
                .enumerate()
                .map(|(i, v)| {
                    // `exact(i + 1) − 1` is `i` exactly (`exact` clamps at 1).
                    let exponent = (exact(i + 1) - 1.0) / last;
                    condition.powf(exponent) * v * v
                })
                .sum()
        }
    }
}

/// The per-dimension shift that displaces a landscape's minimizer off the centre
/// of its box.
///
/// A three-way cycle of `+0.213 / −0.317 / +0.131` of the half-width, so in the
/// transform layer's unit coordinates the optimum sits at `0.607 / 0.342 / 0.566`
/// — `0.53σ₀ / 0.79σ₀ / 0.33σ₀` from CMA-ES's initial mean at `0.5`. Far enough
/// that the centre is not the answer, close enough that the optimum stays well
/// inside the box (a minimizer near a bound would measure the clamping treatment
/// of the box constraint rather than the search).
///
/// **Stated rather than implied**: a shift of this size is mildly *favourable* to
/// CMA-ES, whose distribution starts centred. It cannot manufacture the headline,
/// because that claim is a **contrast** — the rotated and the axis-aligned
/// ellipsoid carry the identical shift, and the result flips between them.
/// Whatever the shift is worth, both fixtures are worth it equally.
fn default_shift(dim: usize, low: f64, high: f64) -> Vec<f64> {
    let half = (high - low) / 2.0;
    (0..dim)
        .map(|i| {
            let fraction = match i % 3 {
                0 => 0.213,
                1 => -0.317,
                _ => 0.131,
            };
            f64::midpoint(low, high) + fraction * half
        })
        .collect()
}

/// A fixed orthogonal `d × d` rotation that mixes **every** axis into every
/// other, row-major: the **DCT-IV** matrix
/// `R[k][j] = √(2/d)·cos(π(2k+1)(2j+1)/(4d))`.
///
/// Three properties, all of which the fixture needs and none of which is tuned:
///
/// - **Orthogonal**, by the classical DCT-IV identity (`RᵀR = I` — asserted in
///   this module's tests to `1e-12`, and it is its own inverse). No eigensolver,
///   no Gram–Schmidt, no numerical fragility in the benchmark crate.
/// - **Maximally mixing**: every entry is bounded by `√(2/d)` (`0.498` at
///   `d = 8`), so *no* rotated axis can be close to a coordinate axis. That is the
///   property the headline rests on — a rotation that left one axis nearly
///   coordinate-aligned would leave the problem partly separable and hand an
///   axis-aligned searcher a foothold. A product of Givens rotations with
///   ad-hoc angles does not guarantee this (a golden-ratio angle schedule leaves
///   a `0.926` component at `d = 8`, measured), and picking the angle constant
///   that happens to minimize the worst entry would be fitting the fixture.
/// - **No constant row**, unlike DCT-II, whose first row is the box diagonal.
///
/// The rotation is a pure function of `dim`, so it is the same on every machine
/// and every run.
#[must_use]
pub fn rotation_matrix(dim: usize) -> Vec<f64> {
    let n = exact(dim);
    let scale = (2.0 / n).sqrt();
    let mut r = vec![0.0; dim.saturating_mul(dim)];
    for k in 0..dim {
        for j in 0..dim {
            // `2k + 1` and `2j + 1` stay far inside `u32` for any dimension
            // whose `dim × dim` matrix fits in memory, so `exact` is lossless.
            let angle = consts::PI * exact(2 * k + 1) * exact(2 * j + 1) / (4.0 * n);
            if let Some(slot) = r.get_mut(k * dim + j) {
                *slot = scale * angle.cos();
            }
        }
    }
    r
}

/// The Rayleigh quotient `uᵀ C u / uᵀu` — how much variance the covariance `C`
/// carries along the direction `u`.
///
/// `1` for `C = I` whatever `u` is, so the quotient reads directly as "how many
/// times more (or less) than an isotropic distribution". This is what turns
/// "CMA-ES scored better" into "CMA-ES **stretched its search distribution along
/// the landscape's flat axis**", which is the mechanism the headline claims.
///
/// The covariance lives in the **unit** hypercube while
/// [`Landscape::flat_direction`] is in **problem** coordinates — but every
/// landscape gives all its coordinates the same `[low, high]`, so the two frames
/// differ by a single global scale factor, which the quotient's own
/// normalization cancels. A direction can therefore be handed straight across.
#[must_use]
pub fn rayleigh(cov: &[Vec<f64>], direction: &[f64]) -> f64 {
    let denominator: f64 = direction.iter().map(|v| v * v).sum();
    if denominator <= 0.0 {
        return f64::NAN;
    }
    let mut numerator = 0.0;
    for (i, row) in cov.iter().enumerate() {
        let ui = direction.get(i).copied().unwrap_or(0.0);
        for (j, entry) in row.iter().enumerate() {
            numerator += ui * entry * direction.get(j).copied().unwrap_or(0.0);
        }
    }
    numerator / denominator
}

// =================================================================== the searchers

/// Which searcher a [`run`] drives.
///
/// The three from the sampler regression suite ([`SamplerKind`]) plus the two
/// CMA-ES-specific ones: the real [`Cmaes`] and the covariance-free ablation
/// ([`IsotropicEs`]) its regression sentinel measures against.
///
/// Sobol, TPE and CMA-ES run their **earlier defaults** (each promoted
/// setting's `with_*(false)`: sorted-name QMC, univariate TPE, and CMA-ES
/// without Optuna initialization). Those are the configurations the
/// measured table and floors were taken on, and the ones the rotation argument
/// needs: the default TPE is multivariate, so it *can* represent a rotated
/// valley, and the ablation mirrors the earlier CMA-ES initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Searcher {
    /// Uniform independent sampling — the baseline, and axis-aligned by
    /// definition.
    Random,
    /// The Sobol low-discrepancy sequence — space-filling, and also axis-aligned.
    Sobol,
    /// The univariate Tree-structured Parzen Estimator (the earlier default,
    /// every promoted setting off): the strong learning baseline, whose
    /// densities are per-dimension, so it has no representation of a rotated
    /// valley.
    Tpe,
    /// The real CMA-ES, without Optuna initialization (the earlier default).
    Cmaes,
    /// CMA-ES with the covariance update deleted (`C ≡ I`) — the sentinel.
    IsotropicEs,
}

impl Searcher {
    /// Every searcher, in a fixed order.
    pub const ALL: [Self; 5] = [
        Self::Random,
        Self::Sobol,
        Self::Tpe,
        Self::Cmaes,
        Self::IsotropicEs,
    ];

    /// The lowercase label used in reports and assertion messages.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Sobol => "sobol",
            Self::Tpe => "tpe",
            Self::Cmaes => "cmaes",
            Self::IsotropicEs => "isotropic-es",
        }
    }

    /// Whether this searcher models the dimensions **independently** — i.e.
    /// whether its search distribution has no off-diagonal terms.
    ///
    /// This is the property the rotated fixture attacks, and it is `true` for
    /// four of the five: uniform random and Sobol draw each coordinate on its
    /// own, TPE fits a 1-D Parzen density per dimension, and the ablation's
    /// covariance is the identity by construction. Only [`Cmaes`] can represent a
    /// valley that runs at an angle to the axes.
    ///
    /// Note the ablation is *isotropic*, not literally axis-preferring — a
    /// spherical distribution has no favourite direction at all. What it shares
    /// with the other three is the thing that matters here: no way to encode a
    /// correlation between two parameters.
    #[must_use]
    pub const fn models_dimensions_independently(self) -> bool {
        match self {
            Self::Random | Self::Sobol | Self::Tpe | Self::IsotropicEs => true,
            Self::Cmaes => false,
        }
    }

    /// Builds a fresh sampler of this kind.
    #[must_use]
    pub fn build(self) -> Arc<dyn Sampler> {
        match self {
            Self::Random => SamplerKind::Random.build(),
            Self::Sobol => Arc::new(Qmc::new().with_schema_order(false)),
            Self::Tpe => Arc::new(
                Tpe::new()
                    .with_multivariate(false)
                    .with_discrete_kernels(false)
                    .with_log_scoring(false)
                    .with_linear_split(false)
                    .with_optuna_bandwidth(false)
                    .with_sharpening(false),
            ),
            Self::Cmaes => Arc::new(earlier_cmaes()),
            Self::IsotropicEs => Arc::new(IsotropicEs::new()),
        }
    }
}

/// CMA-ES as this benchmark measures it: the earlier default, without Optuna
/// initialization.
fn earlier_cmaes() -> Cmaes {
    Cmaes::new().with_optuna_init(false)
}

// ====================================================================== the driver

/// One searcher's run over one landscape.
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    /// The searcher's label.
    pub label: String,
    /// The best objective value reached, over the whole budget.
    pub best: f64,
    /// The best-so-far curve, one entry per trial.
    pub curve: Vec<f64>,
    /// Every trial's evaluated point, in trial-number order.
    pub points: Vec<Assignment>,
}

impl RunReport {
    /// The number of trials the run completed.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        self.curve.len()
    }
}

/// Runs `searcher` on `landscape` for `budget` trials under study seed `seed`.
///
/// Drives the **real** [`Study`] loop (single worker, [`ManualClock`],
/// [`MemStorage`](atune_core::storage::MemStorage)) rather than the sampler seam
/// directly, because a stateful sampler only learns through
/// [`after_trial`](Sampler::after_trial) — which the loop calls and
/// [`harness::optimize`](crate::harness::optimize) deliberately does not. This is
/// the same reason [`dehb_bench`](crate::dehb_bench) drives the loop.
///
/// # Errors
///
/// Whatever the study reports: a malformed space, or a sampler that refuses the
/// study (CMA-ES refuses a space with no continuous dimension — the built-in
/// landscapes never are).
pub fn run(searcher: Searcher, landscape: &Landscape, budget: u64, seed: u64) -> Result<RunReport> {
    let study = build_study(landscape, seed, budget, searcher.build())?;
    let problem = landscape.clone();
    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let mut point = Assignment::new();
        for spec in problem.schema() {
            let value = ctx.suggest_declared(spec.name())?;
            point.insert(spec.name(), value);
        }
        Ok(problem.eval(&point).into())
    })?;
    report_from_study(landscape, &study, searcher.label())
}

/// [`run`] for CMA-ES (the earlier default, as [`Searcher::Cmaes`]), handing
/// back the sampler so a test can inspect the distribution it learned
/// (generation count, step size, covariance).
///
/// # Errors
///
/// As [`run`].
pub fn run_cmaes(landscape: &Landscape, budget: u64, seed: u64) -> Result<(RunReport, Arc<Cmaes>)> {
    let cmaes = Arc::new(earlier_cmaes());
    let study = build_study(
        landscape,
        seed,
        budget,
        Arc::clone(&cmaes) as Arc<dyn Sampler>,
    )?;
    let problem = landscape.clone();
    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let mut point = Assignment::new();
        for spec in problem.schema() {
            let value = ctx.suggest_declared(spec.name())?;
            point.insert(spec.name(), value);
        }
        Ok(problem.eval(&point).into())
    })?;
    let report = report_from_study(landscape, &study, "cmaes")?;
    Ok((report, cmaes))
}

/// Builds the single-worker, trial-budgeted study every driver runs.
fn build_study(
    landscape: &Landscape,
    seed: u64,
    budget: u64,
    sampler: Arc<dyn Sampler>,
) -> Result<Study> {
    let config = StudyConfig::new("cmaes-oracle")
        .with_seed(seed)
        .with_directions([Direction::Minimize])?
        .with_space(landscape.schema().clone());
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(sampler)
        .budget(Budget::new_with_trials(budget))
        .create(config)
}

/// Reads the run back from storage and builds its best-so-far curve.
fn report_from_study(landscape: &Landscape, study: &Study, label: &str) -> Result<RunReport> {
    let view = study.view()?;
    let mut trials: Vec<_> = view.all().collect();
    trials.sort_by_key(|trial| trial.number.get());

    let mut best = f64::INFINITY;
    let mut curve = Vec::with_capacity(trials.len());
    let mut points = Vec::with_capacity(trials.len());
    for trial in &trials {
        let value = landscape.eval(&trial.params);
        // An explicit comparison rather than `min`: a `NaN` must never become the
        // best-so-far, and `f64::min` would silently let one through.
        if value < best {
            best = value;
        }
        curve.push(best);
        points.push(trial.params.clone());
    }

    Ok(RunReport {
        label: label.to_owned(),
        best,
        curve,
        points,
    })
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{CONDITION, Landscape, Searcher};
    use atune_core::space::{Assignment, ParamValue};

    /// The assignment at problem coordinates `coords`.
    fn point(coords: &[f64]) -> Assignment {
        let mut a = Assignment::new();
        for (i, &c) in coords.iter().enumerate() {
            a.insert(format!("x{i}"), ParamValue::F64(c));
        }
        a
    }

    #[test]
    fn every_landscape_is_zero_at_its_declared_minimizer() {
        let all = [
            Landscape::try_new_with_sphere(4).unwrap(),
            Landscape::try_new_with_rosenbrock(4).unwrap(),
            Landscape::try_new_with_rastrigin(4).unwrap(),
            Landscape::try_new_with_ellipsoid(4, CONDITION).unwrap(),
            Landscape::try_new_with_rotated_ellipsoid(4, CONDITION).unwrap(),
        ];
        for landscape in &all {
            let value = landscape.eval(&point(landscape.shift()));
            assert!(
                value.abs() < 1e-9,
                "{}: f(minimizer) = {value}",
                landscape.name()
            );
        }
    }

    #[test]
    fn rastrigin_stays_zero_at_its_minimizer_past_u16_dimensions() {
        let landscape = Landscape::try_new_with_rastrigin(70_000).unwrap();
        let value = landscape.eval(&point(landscape.shift()));
        assert!(value.abs() < 1e-9, "f(minimizer) = {value}");
    }

    #[test]
    fn a_missing_coordinate_yields_nan_not_a_panic() {
        let landscape = Landscape::try_new_with_sphere(3).unwrap();
        assert!(landscape.eval(&Assignment::new()).is_nan());
    }

    #[test]
    fn the_rotation_is_orthogonal_and_mixes_every_axis() {
        for dim in [2usize, 3, 4, 5, 8] {
            let r = super::rotation_matrix(dim);
            // RᵀR = I to floating-point tolerance.
            for i in 0..dim {
                for j in 0..dim {
                    let dot: f64 = (0..dim).map(|k| r[k * dim + i] * r[k * dim + j]).sum();
                    let expected = f64::from(u8::from(i == j));
                    assert!(
                        (dot - expected).abs() < 1e-12,
                        "dim {dim}: RᵀR[{i}][{j}] = {dot}"
                    );
                }
            }
            // No row is nearly a coordinate axis: every one spreads over at
            // least two coordinates.
            for i in 0..dim {
                let biggest = (0..dim)
                    .map(|j| r[i * dim + j].abs())
                    .fold(0.0f64, f64::max);
                assert!(biggest < 0.95, "dim {dim}: row {i} is nearly axis-aligned");
            }
        }
    }

    #[test]
    fn rayleigh_reads_one_for_the_identity() {
        let identity = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert!((super::rayleigh(&identity, &[1.0, 0.0]) - 1.0).abs() < 1e-12);
        assert!((super::rayleigh(&identity, &[3.0, 4.0]) - 1.0).abs() < 1e-12);
        let stretched = vec![vec![9.0, 0.0], vec![0.0, 1.0]];
        assert!((super::rayleigh(&stretched, &[1.0, 0.0]) - 9.0).abs() < 1e-12);
    }

    #[test]
    fn a_run_is_a_pure_function_of_its_inputs() {
        let landscape = Landscape::try_new_with_sphere(3).unwrap();
        for searcher in Searcher::ALL {
            let a = super::run(searcher, &landscape, 40, 5).unwrap();
            let b = super::run(searcher, &landscape, 40, 5).unwrap();
            assert_eq!(a, b, "{} is not reproducible", searcher.label());
        }
    }

    #[test]
    fn the_curve_is_monotone_and_full_length() {
        let landscape = Landscape::try_new_with_rotated_ellipsoid(4, CONDITION).unwrap();
        let report = super::run(Searcher::Cmaes, &landscape, 64, 1).unwrap();
        assert_eq!(report.evaluations(), 64);
        for window in report.curve.windows(2) {
            assert!(window[1] <= window[0], "best-so-far must never rise");
        }
        assert_eq!(report.best, *report.curve.last().unwrap());
    }
}
