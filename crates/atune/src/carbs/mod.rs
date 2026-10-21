//! CARBS — Cost-Aware pareto-Regional Bayesian Search, a **cost-aware**
//! Bayesian-optimization
//! [`Sampler`] in the facade behind the `carbs` feature (which implies `gp`).
//!
//! CARBS (Fetterman et al. 2023) is Bayesian optimization that treats **cost** as
//! a first-class objective. Where [`GpEi`](crate::gp::GpEi) chases the single best
//! performance a posterior can reach, CARBS asks a different question — *how much
//! performance can I buy per unit cost?* — and searches the cost-vs-performance
//! Pareto frontier for the point that most improves it. On a tuning problem where
//! high performance is expensive but a good-enough configuration is cheap, that is
//! the difference between burning the budget on the expensive optimum and finding
//! the efficient one.
//!
//! # The cost convention: cost is a declared objective
//!
//! A CARBS study is **two-objective**: `directions = [<performance>, Minimize]`.
//! The sampler reads
//!
//! - <code>values[[PERF_INDEX]]</code> (default `0`) — **performance**, optimized in the
//!   study's declared direction (either [`Minimize`](Direction::Minimize) or
//!   [`Maximize`](Direction::Maximize)); and
//! - <code>values[[COST_INDEX]]</code> (default `1`) — **cost**, a user-returned scalar
//!   the study **minimizes**: wall-clock seconds, FLOPs, dollars — whatever the
//!   objective reports. It is a *value the user returns*, exactly as CARBS's
//!   `ObservationInParam.cost` is, and deliberately **not** measured from the
//!   trial's own wall-clock: a clock-derived cost would break the determinism
//!   contract and be meaningless under
//!   [`ManualClock`](atune_core::clock::ManualClock).
//!
//! [`Carbs::with_cost_objective`] swaps which index is the cost. The convention is
//! validated in [`infer_relative_space`](Sampler::infer_relative_space): a study
//! that does not declare exactly two objectives, or whose cost objective is not
//! [`Minimize`](Direction::Minimize), is refused with [`Error::Sampler`] rather
//! than silently optimizing the wrong thing. Reusing the multi-objective
//! `values`/`directions`/[`pareto`](atune_core::pareto) seams this way is what
//! lets CARBS be a pure facade sampler with **zero** core change.
//!
//! # Where it lives, and why
//!
//! In the **facade**, behind the `carbs` feature — never in `atune_core`, exactly
//! like [`GpEi`](crate::gp::GpEi), [`Cmaes`](crate::cmaes::Cmaes) and
//! [`Pb2`](crate::pb2::Pb2). Browser-specific dependencies stay outside `atune_core`.
//! CARBS reuses the `gp`
//! feature's [`Gp`] (the `faer` Cholesky, the Matérn-5/2 kernel and
//! the numerically-stable [`logEI`](crate::gp::log_ei)) for all three of its
//! Gaussian processes, so it pulls **no new dependency** and `atune_core` never
//! gains a `faer` edge in any feature combination — the wasm gate stays green by
//! construction.
//!
//! # The three Gaussian processes (following `carbs.py`/`model.py`)
//!
//! Everything happens in the transform layer's **unit hypercube** `[0, 1]^d` (as
//! every model-based sampler here does): each driven parameter is mapped there
//! with [`Distribution::to_unit`], so one kernel covers every kind, and the winner
//! is mapped back with [`Distribution::from_unit`], always landing on a legal
//! support point. From the [`completed`](StudyView::completed) (feasible,
//! finite-performance, positive-cost) trials CARBS fits:
//!
//! 1. a **performance GP** over oriented performance (higher is better);
//! 2. a **log-cost GP** over `log(cost)` — the cost is log-transformed
//!    (guarding non-positive cost) and standardized inside the [`Gp`], as CARBS
//!    models `log(cost)`; and
//! 3. a **1-D per-cost baseline GP** mapping `log-cost → oriented performance`,
//!    fit on the trials of the **Pareto frontier** of the 2-D `(performance,
//!    cost)` points ([`pareto_front_indices`]). This is the "best performance the
//!    search has already reached at each cost" surrogate the acquisition improves
//!    against.
//!
//! The cost-blind ablation ([`Carbs::with_cost_aware`] set to `false`) reads
//! neither cost model, so it fits only the performance GP.
//!
//! The performance and cost GPs use the configured hyperparameter source
//! ([`HyperFit`], default the deterministic closed-form median heuristic); the 1-D
//! baseline always uses the closed-form heuristic (it is cheap and needs no
//! seed). Every fit is a pure function of the data (and, under
//! [`HyperFit::Mle`](crate::gp::HyperFit), the trial seed), so the whole model is
//! deterministic.
//!
//! # The acquisition
//!
//! Gaussian-ball local search around the frontier, scored by Expected Improvement
//! over the per-cost baseline — see [`expected_improvement`] and the acquisition
//! submodule. In one line: draw candidates
//! `θ ~ clamp(frontier point + N(0, r²·I))` from a seeded [`ChaCha8Rng`], score
//! each by `EI(μ = perf GP mean, σ, best_mu = baseline GP at the candidate's
//! predicted log-cost) × ball-weight`, and take the argmax. The success-GP factor
//! and the cost-quantile clamp of the reference are **deferred in v1** (named
//! below).
//!
//! # v1 scope
//!
//! - **Continuous and integer** parameters are driven by the model
//!   ([`Distribution::Float`] and [`Distribution::Int`], log-scaled or not; integers
//!   are handled by [`from_unit`](Distribution::from_unit)'s rounding, exactly as
//!   CARBS rounds). **Categoricals and booleans are not modeled** — CARBS is a
//!   real-valued search (`carbs.py:91-93`); each is drawn independently with the
//!   built-in [`Random`] keyed on `(seed, name)`, the same fallback
//!   [`Cmaes`](crate::cmaes::Cmaes) uses. A space with **no** driven dimension is
//!   refused with [`Error::Sampler`].
//! - **Failed trials are excluded** from the GPs (a success-probability GP — the
//!   reference's fourth model — is deferred to a v-next; its acquisition factor is
//!   a constant `1` here).
//! - The **cost-quantile clamp** (`carbs.py:504-529`, biasing exploration toward
//!   higher cost) is deferred; the exploration bias `ξ` is `0` by default.
//!
//! # Determinism
//!
//! CARBS is **stateless-by-recomputation**, like [`GpEi`](crate::gp::GpEi): it
//! keeps no hidden mutable state, refits its GPs from the [`StudyView`]'s
//! completed trials on every decision, and [`state`](Sampler::state) returns
//! `None`. It is **history-dependent** (what it samples depends on which trials
//! have completed), so it does **not** get the trial-number-indexed promise of
//! the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/).
//! The only randomness is the acquisition's
//! Gaussian-ball candidate set, seeded from the trial's
//! [`sampler_seed`](atune_core::trial::TrialMeta::sampler_seed) (never ambient
//! entropy), so it gets
//!
//! - **single-worker + fixed seed → fully reproducible** (tested), and
//! - **parallel → replayable, not pre-determined**.
//!
//! [`Distribution::to_unit`]: atune_core::space::Distribution::to_unit
//! [`Distribution::from_unit`]: atune_core::space::Distribution::from_unit
//! [`from_unit`]: atune_core::space::Distribution::from_unit
//! [`Distribution::Float`]: atune_core::space::Distribution::Float
//! [`Distribution::Int`]: atune_core::space::Distribution::Int
//! [`pareto_front_indices`]: atune_core::pareto::pareto_front_indices
//! [`ChaCha8Rng`]: rand_chacha::ChaCha8Rng

mod acquisition;

pub use acquisition::expected_improvement;

use crate::gp::{Gp, HyperFit};
use atune_core::error::{Error, Result};
use atune_core::pareto::{Point, pareto_front_indices};
use atune_core::sampler::{Qmc, Random, Sampler, SamplerState};
use atune_core::seed::{rng_from_seed, seed_for_name};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta};
use serde::{Deserialize, Serialize};

/// The default performance objective index — `values[0]`.
pub const PERF_INDEX: usize = 0;

/// The default cost objective index — `values[1]`.
pub const COST_INDEX: usize = 1;

/// The number of objectives a CARBS study declares: performance and cost.
const OBJECTIVES: usize = 2;

/// The default number of Gaussian-ball candidates drawn around each frontier
/// origin per decision.
pub const DEFAULT_CANDIDATES_PER_ORIGIN: usize = 24;

/// The default Gaussian-ball search radius `r`, the per-axis standard deviation of
/// the local perturbation in unit-hypercube coordinates.
///
/// A quarter of the `[0, 1]` box: wide enough that the ball around a frontier
/// point explores a real neighbourhood, narrow enough to stay a *local* search
/// rather than a global one.
pub const DEFAULT_SEARCH_RADIUS: f64 = 0.25;

/// The smallest warmup floor: below this many usable completed trials the GPs are
/// not fit and CARBS draws the space-filling [`Qmc`] sequence instead. The default
/// floor is `max(MIN_WARMUP, 2·d)`.
pub const MIN_WARMUP: usize = 5;

/// The largest candidates-per-origin [`Carbs::with_candidates`] accepts.
pub const MAX_CANDIDATES_PER_ORIGIN: usize = 512;

/// The largest number of completed trials the GPs are fit on (an unbiased sliding
/// window of the most recent, since the Cholesky is `O(n³)`), mirroring
/// [`GpEi`](crate::gp::GpEi)'s cap.
pub const MAX_TRAIN: usize = 512;

/// The largest number of frontier origins the ball search fans out from; a longer
/// frontier is subsampled evenly. Bounds the candidate work at
/// `MAX_ORIGINS · candidates_per_origin` per decision.
const MAX_ORIGINS: usize = 64;

/// The named stream the acquisition RNG is derived on.
const ACQ_STREAM: &str = "carbs-acquisition";

/// The named streams the MLE hyperparameter fits are seeded on.
const PERF_STREAM: &str = "carbs-perf-mle";
/// See [`PERF_STREAM`].
const COST_STREAM: &str = "carbs-cost-mle";

/// The default warmup floor for a `d`-dimensional driven space:
/// <code>max([MIN_WARMUP], 2·d)</code>.
fn default_warmup(dim: usize) -> usize {
    dim.saturating_mul(2).max(MIN_WARMUP)
}

/// A value oriented so **higher is better** for either direction — the frame the
/// performance GP, the baseline and the acquisition work in.
fn orient(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Maximize => value,
        Direction::Minimize => -value,
    }
}

/// Whether CARBS **drives** this distribution with the model (a real-valued axis)
/// or draws it independently (a categorical or boolean).
///
/// Written out rather than with a wildcard so a new [`Distribution`] variant is a
/// compile error here, not a silent "not driven".
fn is_driven(dist: &Distribution) -> bool {
    match dist {
        Distribution::Float { .. } | Distribution::Int { .. } => true,
        Distribution::Cat { .. } | Distribution::Bool => false,
    }
}

/// The log of a strictly-positive cost; `None` for a non-positive or non-finite
/// cost, which is dropped from the training set.
///
/// CARBS models `log(cost)`, so a zero or negative cost has no place on the axis;
/// exposed so the exact log-cost transform can be pinned by a golden.
///
/// ```
/// use atune::carbs::log_cost;
///
/// assert_eq!(log_cost(1.0), Some(0.0));
/// assert!((log_cost(std::f64::consts::E).unwrap() - 1.0).abs() < 1e-15);
/// assert_eq!(log_cost(0.0), None);
/// assert_eq!(log_cost(-1.0), None);
/// ```
#[must_use]
pub fn log_cost(cost: f64) -> Option<f64> {
    (cost.is_finite() && cost > 0.0).then(|| cost.ln())
}

/// The resolved two-objective layout: which index is performance, which is cost,
/// and the performance direction.
#[derive(Debug, Clone, Copy)]
struct Layout {
    /// The performance objective index.
    perf_index: usize,
    /// The cost objective index.
    cost_index: usize,
    /// The direction performance is optimized in.
    perf_dir: Direction,
}

/// The training set read from the study's usable completed trials.
struct Training {
    /// One unit-space row per usable trial, over the driven axes in schema order.
    inputs: Vec<Vec<f64>>,
    /// Oriented performance (higher is better), aligned with [`inputs`](Self::inputs).
    oriented_perf: Vec<f64>,
    /// `log(cost)`, aligned with [`inputs`](Self::inputs).
    log_cost: Vec<f64>,
    /// The raw `[performance, cost]` points for the Pareto frontier, aligned with
    /// [`inputs`](Self::inputs).
    points: Vec<[f64; 2]>,
}

/// The fitted GPs plus the acquisition origins, owned so
/// [`acquisition::Surrogates`] can borrow them.
struct Fitted {
    /// The performance GP over oriented performance.
    perf_gp: Gp,
    /// The cost model (the cost GP and the per-cost baseline), or `None` in
    /// the cost-blind ablation, which reads neither and so fits neither.
    cost_model: Option<CostFit>,
    /// The unit-space origins the Gaussian ball search fans out from.
    origins: Vec<Vec<f64>>,
    /// The best oriented performance observed (the cost-blind incumbent).
    global_best_oriented: f64,
}

/// The cost-aware GPs, owned; borrowed as an [`acquisition::CostModel`].
struct CostFit {
    /// The cost GP over `log(cost)`.
    cost_gp: Gp,
    /// The 1-D per-cost baseline GP.
    baseline_gp: Gp,
}

/// The knobs a caller may set before the search starts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Config {
    /// Gaussian-ball candidates drawn per frontier origin.
    candidates_per_origin: usize,
    /// The Gaussian-ball search radius `r`.
    search_radius: f64,
    /// An explicit warmup floor, or `None` for `max(MIN_WARMUP, 2·d)`.
    warmup: Option<usize>,
    /// The cost objective index (performance is the other of the two).
    cost_index: usize,
    /// Where the performance/cost GP hyperparameters come from.
    hyper_fit: HyperFit,
    /// `true` for cost-aware CARBS (the per-cost baseline incumbent); `false` for
    /// the cost-blind ablation (the global-best incumbent).
    cost_aware: bool,
    /// The exploration bias `ξ` added to the incumbent in the acquisition.
    exploration_bias: f64,
}

/// CARBS — a cost-aware Bayesian-optimization [`Sampler`].
///
/// A **stateless-by-recomputation** sampler over a two-objective
/// `(performance, cost)` study: it refits its three Gaussian processes from the
/// study's completed trials on every decision and persists nothing
/// ([`state`](Sampler::state) is `None`). See the [module documentation](self) for
/// the cost convention, the model, the acquisition, the v1 scope and the
/// determinism statement.
///
/// ```
/// use atune::sampler::Carbs;
///
/// let carbs = Carbs::new().with_search_radius(0.3).with_candidates(32);
/// assert_eq!(carbs.search_radius(), 0.3);
/// assert_eq!(carbs.candidates_per_origin(), 32);
/// // Performance is index 0, cost is index 1 by default.
/// assert_eq!(carbs.cost_objective(), 1);
/// ```
#[derive(Debug, Clone)]
pub struct Carbs {
    /// The immutable configuration.
    config: Config,
}

impl Default for Carbs {
    /// [`Carbs::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Carbs {
    /// A CARBS sampler with the standard defaults: performance at
    /// [`PERF_INDEX`], cost at [`COST_INDEX`], [`DEFAULT_CANDIDATES_PER_ORIGIN`]
    /// candidates per origin, a [`DEFAULT_SEARCH_RADIUS`] ball, the
    /// <code>max([MIN_WARMUP], 2·d)</code> warmup floor, the deterministic median-heuristic
    /// hyperparameters, cost-awareness **on** and no exploration bias.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            config: Config {
                candidates_per_origin: DEFAULT_CANDIDATES_PER_ORIGIN,
                search_radius: DEFAULT_SEARCH_RADIUS,
                warmup: None,
                cost_index: COST_INDEX,
                hyper_fit: HyperFit::MedianHeuristic,
                cost_aware: true,
                exploration_bias: 0.0,
            },
        }
    }

    /// Sets the number of Gaussian-ball candidates drawn per frontier origin,
    /// clamped to <code>1..=[MAX_CANDIDATES_PER_ORIGIN]</code>.
    #[must_use]
    pub const fn with_candidates(mut self, candidates: usize) -> Self {
        self.config.candidates_per_origin = if candidates < 1 {
            1
        } else if candidates > MAX_CANDIDATES_PER_ORIGIN {
            MAX_CANDIDATES_PER_ORIGIN
        } else {
            candidates
        };
        self
    }

    /// Sets the Gaussian-ball search radius `r`, in unit-hypercube coordinates. A
    /// non-finite or non-positive value is ignored (the default is kept).
    #[must_use]
    pub fn with_search_radius(mut self, radius: f64) -> Self {
        if radius.is_finite() && radius > 0.0 {
            self.config.search_radius = radius;
        }
        self
    }

    /// Overrides the warmup floor: below this many usable completed trials CARBS
    /// draws from [`Qmc`] rather than fitting its GPs. At least `2` (a GP needs two
    /// points for the median heuristic).
    #[must_use]
    pub const fn with_warmup(mut self, warmup: usize) -> Self {
        self.config.warmup = Some(if warmup < 2 { 2 } else { warmup });
        self
    }

    /// Sets which objective index carries the **cost** (the other of the two is
    /// performance). The default is [`COST_INDEX`]. An out-of-range index is
    /// rejected later, by [`infer_relative_space`](Sampler::infer_relative_space).
    #[must_use]
    pub const fn with_cost_objective(mut self, index: usize) -> Self {
        self.config.cost_index = index;
        self
    }

    /// Selects the performance/cost GP hyperparameter source:
    /// [`HyperFit::MedianHeuristic`](crate::gp::HyperFit) (the default — the exact
    /// closed-form heuristic, fully deterministic with no seed) or
    /// [`HyperFit::Mle`](crate::gp::HyperFit) (marginal-likelihood fitting, seeded
    /// from the trial seed).
    #[must_use]
    pub const fn with_hyperparameter_fit(mut self, hyper_fit: HyperFit) -> Self {
        self.config.hyper_fit = hyper_fit;
        self
    }

    /// Turns **cost-awareness off** (`false`): the acquisition then scores every
    /// candidate against the single global-best incumbent (plain EI on performance)
    /// and fans out from the best-performance trials instead of the cost-vs-
    /// performance frontier.
    ///
    /// This is the ablation's **control arm** — it isolates the
    /// cost-awareness: a win that survives here would not be CARBS's cost model
    /// doing it. Default `true` (cost-aware).
    #[must_use]
    pub const fn with_cost_aware(mut self, cost_aware: bool) -> Self {
        self.config.cost_aware = cost_aware;
        self
    }

    /// Sets the exploration bias `ξ ≥ 0` added to the acquisition incumbent (a
    /// larger `ξ` demands a bigger predicted gain before a candidate looks
    /// improving). A non-finite or negative value is ignored. Default `0`.
    #[must_use]
    pub fn with_exploration_bias(mut self, bias: f64) -> Self {
        if bias.is_finite() && bias >= 0.0 {
            self.config.exploration_bias = bias;
        }
        self
    }

    /// The configured number of candidates per frontier origin.
    #[must_use]
    pub const fn candidates_per_origin(&self) -> usize {
        self.config.candidates_per_origin
    }

    /// The configured Gaussian-ball search radius `r`.
    #[must_use]
    pub const fn search_radius(&self) -> f64 {
        self.config.search_radius
    }

    /// The configured cost objective index.
    #[must_use]
    pub const fn cost_objective(&self) -> usize {
        self.config.cost_index
    }

    /// `true` if cost-awareness is on (the default).
    #[must_use]
    pub const fn cost_aware(&self) -> bool {
        self.config.cost_aware
    }

    /// The configured performance/cost hyperparameter source.
    #[must_use]
    pub const fn hyperparameter_fit(&self) -> HyperFit {
        self.config.hyper_fit
    }

    /// The warmup floor for a `d`-dimensional driven space (the explicit override,
    /// or <code>max([MIN_WARMUP], 2·d)</code>).
    #[must_use]
    pub fn warmup(&self, dim: usize) -> usize {
        self.config.warmup.unwrap_or_else(|| default_warmup(dim))
    }

    /// Resolves and validates the two-objective layout from the study's directions.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the study does not declare exactly two objectives, the
    /// cost index is out of range, or the cost objective is not
    /// [`Minimize`](Direction::Minimize).
    fn layout(&self, study: &StudyView) -> Result<Layout> {
        let directions = study.directions();
        if directions.len() != OBJECTIVES {
            return Err(Error::Sampler(format!(
                "carbs is a cost-aware two-objective sampler: it needs exactly {OBJECTIVES} \
                 objectives [<performance>, Minimize(cost)], but the study declares {}. Declare \
                 the cost you want minimized as a second objective and return it as values[{}]",
                directions.len(),
                self.config.cost_index
            )));
        }
        let cost_index = self.config.cost_index;
        if cost_index >= OBJECTIVES {
            return Err(Error::Sampler(format!(
                "carbs cost objective index {cost_index} is out of range for a {OBJECTIVES}-objective \
                 study (valid indices are 0 and 1)"
            )));
        }
        let perf_index = OBJECTIVES - 1 - cost_index;
        let Some(&cost_dir) = directions.get(cost_index) else {
            return Err(Error::Sampler(
                "carbs could not read the cost objective direction".into(),
            ));
        };
        if cost_dir != Direction::Minimize {
            return Err(Error::Sampler(format!(
                "carbs requires the cost objective (index {cost_index}) to be Minimize — cost is a \
                 quantity to spend less of — but it is declared {cost_dir:?}. Put the performance \
                 objective at the other index, or swap them with Carbs::with_cost_objective"
            )));
        }
        let Some(&perf_dir) = directions.get(perf_index) else {
            return Err(Error::Sampler(
                "carbs could not read the performance objective direction".into(),
            ));
        };
        Ok(Layout {
            perf_index,
            cost_index,
            perf_dir,
        })
    }

    /// The driven (real-valued) axes of `space` in schema order, as
    /// `(name, distribution)` pairs.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the space has **no** driven dimension at all (only
    /// categoricals/booleans) — CARBS is a real-valued search and there is nothing
    /// for its GPs to model.
    fn driven_axes(space: &SpaceSchema) -> Result<Vec<(String, Distribution)>> {
        let axes: Vec<(String, Distribution)> = space
            .iter()
            .filter(|spec| is_driven(spec.distribution()))
            .map(|spec| (spec.name().to_owned(), spec.distribution().clone()))
            .collect();
        if axes.is_empty() {
            return Err(Error::Sampler(format!(
                "carbs has no continuous or integer dimension to model: none of the {} declared \
                 parameter(s) is a float or int range. CARBS is a real-valued search; a purely \
                 categorical space has nothing for its Gaussian processes to fit. Use Tpe or \
                 Nsga2 for this space",
                space.len()
            )));
        }
        Ok(axes)
    }

    /// The `HyperFit`-directed GP fit for a `(inputs, targets)` set, seeded on
    /// `stream` when the source is MLE.
    fn fit(&self, inputs: &[Vec<f64>], targets: &[f64], seed: u64, stream: &str) -> Result<Gp> {
        match self.config.hyper_fit {
            HyperFit::Mle => Gp::fit_mle(inputs, targets, seed_for_name(seed, stream)),
            HyperFit::MedianHeuristic => Gp::fit(inputs, targets),
        }
    }

    /// Fits the GPs the configured search reads and assembles the acquisition
    /// origins: the performance GP always, the cost GP and the per-cost
    /// baseline only when cost-aware. The cost-blind ablation never reads the
    /// cost model, so it never fits it — a fit failure of a model nobody uses
    /// must not force the space-filling fallback.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if a fitted GP's covariance cannot be made positive
    /// definite — the caller then falls back to the space-filling draw rather
    /// than failing the trial.
    fn fit_models(&self, training: &Training, layout: &Layout, seed: u64) -> Result<Fitted> {
        let perf_gp = self.fit(&training.inputs, &training.oriented_perf, seed, PERF_STREAM)?;
        let global_best_oriented = training
            .oriented_perf
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        if self.config.cost_aware {
            let cost_gp = self.fit(&training.inputs, &training.log_cost, seed, COST_STREAM)?;
            let directions = [layout.perf_dir, Direction::Minimize];
            let points: Vec<Point<'_>> = training
                .points
                .iter()
                .map(|p| Point::unconstrained(p.as_slice()))
                .collect();
            let frontier = pareto_front_indices(&points, &directions);

            let baseline_inputs: Vec<Vec<f64>> = frontier
                .iter()
                .filter_map(|&i| training.log_cost.get(i).map(|c| vec![*c]))
                .collect();
            let baseline_targets: Vec<f64> = frontier
                .iter()
                .filter_map(|&i| training.oriented_perf.get(i).copied())
                .collect();
            // The 1-D baseline always uses the closed-form heuristic: it is cheap
            // and its determinism needs no seed.
            let baseline_gp = Gp::fit(&baseline_inputs, &baseline_targets)?;

            let origins = subsample(
                frontier
                    .iter()
                    .filter_map(|&i| training.inputs.get(i).cloned())
                    .collect(),
                MAX_ORIGINS,
            );
            if origins.is_empty() {
                return Err(Error::Sampler("carbs found no frontier origin".into()));
            }
            Ok(Fitted {
                perf_gp,
                cost_model: Some(CostFit {
                    cost_gp,
                    baseline_gp,
                }),
                origins,
                global_best_oriented,
            })
        } else {
            let origins = top_perf_origins(&training.inputs, &training.oriented_perf, MAX_ORIGINS);
            if origins.is_empty() {
                return Err(Error::Sampler("carbs found no origin".into()));
            }
            Ok(Fitted {
                perf_gp,
                cost_model: None,
                origins,
                global_best_oriented,
            })
        }
    }
}

/// Collects the usable completed trials as training rows.
///
/// A trial contributes iff it declares both objectives with a **finite**
/// performance and a **finite, strictly positive** cost, and records every driven
/// parameter with an encodable value. The most recent [`MAX_TRAIN`] are kept.
fn collect_training(
    study: &StudyView,
    driven: &[(String, Distribution)],
    layout: &Layout,
) -> Training {
    let mut inputs: Vec<Vec<f64>> = Vec::new();
    let mut oriented_perf: Vec<f64> = Vec::new();
    let mut log_costs: Vec<f64> = Vec::new();
    let mut points: Vec<[f64; 2]> = Vec::new();

    for trial in study.completed() {
        let Some(values) = trial.objective_value() else {
            continue;
        };
        let (Some(&perf), Some(&cost)) =
            (values.get(layout.perf_index), values.get(layout.cost_index))
        else {
            continue;
        };
        if !perf.is_finite() {
            continue;
        }
        let Some(log_c) = log_cost(cost) else {
            continue;
        };
        let mut point = Vec::with_capacity(driven.len());
        let mut complete = true;
        for (name, dist) in driven {
            let Some(recorded) = trial.params.get(name) else {
                complete = false;
                break;
            };
            let Ok(coord) = dist.to_unit(recorded) else {
                complete = false;
                break;
            };
            point.push(coord);
        }
        if !complete {
            continue;
        }
        inputs.push(point);
        oriented_perf.push(orient(perf, layout.perf_dir));
        log_costs.push(log_c);
        points.push([perf, cost]);
    }

    if inputs.len() > MAX_TRAIN {
        let drop = inputs.len() - MAX_TRAIN;
        inputs.drain(0..drop);
        oriented_perf.drain(0..drop);
        log_costs.drain(0..drop);
        points.drain(0..drop);
    }

    Training {
        inputs,
        oriented_perf,
        log_cost: log_costs,
        points,
    }
}

/// Evenly subsamples `origins` down to at most `cap`, keeping the endpoints.
fn subsample(origins: Vec<Vec<f64>>, cap: usize) -> Vec<Vec<f64>> {
    let n = origins.len();
    if n <= cap || cap == 0 {
        return origins;
    }
    if cap == 1 {
        return origins.into_iter().take(1).collect();
    }
    (0..cap)
        .filter_map(|k| origins.get(k * (n - 1) / (cap - 1)).cloned())
        .collect()
}

/// The unit-space inputs of the best-performance trials, most-performant first,
/// capped at `cap` — the cost-blind ablation's origins.
fn top_perf_origins(inputs: &[Vec<f64>], oriented_perf: &[f64], cap: usize) -> Vec<Vec<f64>> {
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by(|&a, &b| {
        let (va, vb) = (
            oriented_perf.get(a).copied().unwrap_or(f64::NEG_INFINITY),
            oriented_perf.get(b).copied().unwrap_or(f64::NEG_INFINITY),
        );
        vb.total_cmp(&va)
    });
    order
        .into_iter()
        .take(cap)
        .filter_map(|i| inputs.get(i).cloned())
        .collect()
}

/// The space-filling fallback used below the warmup floor and whenever a fit is
/// degenerate: the deterministic [`Qmc`] draw, in sorted-name dimension order.
/// That order is CARBS's own established fallback, kept when `Qmc`'s default
/// became declaration order.
fn warmup_draw(study: &StudyView, trial: &TrialMeta, space: &SpaceSchema) -> Result<Assignment> {
    Qmc::new()
        .with_schema_order(false)
        .sample_relative(study, trial, space)
}

impl Sampler for Carbs {
    /// The study's declared space, verbatim — after validating the two-objective
    /// cost convention. A define-by-run study (no declared space) yields an empty
    /// relative space, routing every parameter through
    /// [`sample_independent`](Sampler::sample_independent).
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the study does not declare exactly two objectives, or
    /// its cost objective is not [`Minimize`](Direction::Minimize) — the cost
    /// convention this sampler rests on.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        self.layout(study)?;
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::empty))
    }

    /// Proposes the Gaussian-ball candidate that maximizes EI over the per-cost
    /// baseline, or the space-filling [`Qmc`] draw below the warmup floor (or when
    /// a GP fit is degenerate).
    ///
    /// Every returned value lies in its declared support: the winning unit
    /// coordinate is mapped through
    /// [`from_unit`](atune_core::space::Distribution::from_unit) for driven axes,
    /// and any categorical/boolean axis is drawn with [`Random`].
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the two-objective convention is violated or the space
    /// has no driven dimension; [`Error::InvalidSpace`] if a declared distribution
    /// is malformed; anything the [`Qmc`] fallback reports.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        if space.is_empty() {
            return Ok(Assignment::new());
        }
        let layout = self.layout(study)?;
        let driven = Self::driven_axes(space)?;
        let dim = driven.len();

        let training = collect_training(study, &driven, &layout);
        if training.inputs.len() < self.warmup(dim).max(2) {
            return warmup_draw(study, trial, space);
        }

        let Ok(fitted) = self.fit_models(&training, &layout, trial.sampler_seed) else {
            // A pathological covariance: fall back rather than fail the trial.
            return warmup_draw(study, trial, space);
        };

        let surrogates = acquisition::Surrogates {
            perf_gp: &fitted.perf_gp,
            cost: fitted
                .cost_model
                .as_ref()
                .map(|model| acquisition::CostModel {
                    cost_gp: &model.cost_gp,
                    baseline_gp: &model.baseline_gp,
                }),
            global_best_oriented: fitted.global_best_oriented,
            exploration_bias: self.config.exploration_bias,
        };

        let mut rng = rng_from_seed(seed_for_name(trial.sampler_seed, ACQ_STREAM));
        let Some(winner) = acquisition::select_candidate(
            &surrogates,
            &fitted.origins,
            dim,
            self.config.search_radius,
            self.config.candidates_per_origin,
            &mut rng,
        ) else {
            return warmup_draw(study, trial, space);
        };

        let mut assignment = Assignment::new();
        let mut next = 0usize;
        for spec in space {
            let value = if is_driven(spec.distribution()) {
                let coord = winner.get(next).copied().unwrap_or(0.5);
                next += 1;
                spec.distribution().from_unit(coord)?
            } else {
                Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?
            };
            assignment.insert(spec.name(), value);
        }
        Ok(assignment)
    }

    /// The uniform [`Random`] draw for a parameter the relative space did not
    /// cover — keyed on `(sampler seed, name)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `dist` is malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    /// A no-op: CARBS recomputes its whole model from the [`StudyView`] each
    /// decision, so there is nothing to update on trial end.
    ///
    /// # Errors
    ///
    /// Never.
    fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
        Ok(())
    }

    /// `None`: CARBS is stateless-by-recomputation and persists nothing, exactly
    /// as [`GpEi`](crate::gp::GpEi) does.
    ///
    /// # Errors
    ///
    /// Never.
    fn state(&self) -> Result<Option<SamplerState>> {
        Ok(None)
    }

    /// A no-op: CARBS's only randomness is the acquisition candidate set, keyed on
    /// [`TrialMeta::sampler_seed`](atune_core::trial::TrialMeta::sampler_seed), so
    /// there is no auxiliary stream for a reseed to move.
    fn reseed(&self, _seed: u64) {}
}

#[cfg(test)]
mod tests;
