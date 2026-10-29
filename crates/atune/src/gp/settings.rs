//! Public GP-EI configuration and its serialized settings model.

use super::mle::HyperFit;
use super::model::Gp;
use atune_core::seed;
use atune_core::study::Direction;
use rand::RngExt;
use serde::{Deserialize, Serialize};

/// The default number of random acquisition candidates evaluated per trial.
pub const DEFAULT_CANDIDATES: usize = 512;

/// The default number of deterministic coordinate-refinement rounds applied to
/// the best candidate.
pub const DEFAULT_REFINEMENT_ROUNDS: usize = 8;

/// The smallest warmup floor: below this many completed trials the GP is not fit
/// and the sampler draws from [`Qmc`](crate::Qmc) instead.
///
/// The default floor is `max(MIN_WARMUP, 2·d)`; this constant is its lower bound,
/// so a 1-D study still collects a handful of space-filling points before the GP
/// takes over.
pub const MIN_WARMUP: usize = 5;

/// The number of finished trials drawn independently before the Optuna-style
/// GP search starts.
pub const OPTUNA_STARTUP_TRIALS: usize = 10;

/// The number of Sobol candidates evaluated by the Optuna-style search.
pub const OPTUNA_CANDIDATES: usize = 2048;

/// The maximum number of local quasi-Newton starts in the Optuna-style search.
pub const OPTUNA_LOCAL_STARTS: usize = 10;

/// The largest acquisition candidate set [`GpEi::with_candidates`] accepts.
pub const MAX_CANDIDATES: usize = 8192;

/// The largest number of refinement rounds [`GpEi::with_refinement_rounds`]
/// accepts.
pub const MAX_REFINEMENT_ROUNDS: usize = 64;

/// The initial half-width of the coordinate-refinement search, in unit
/// coordinates; halved each round.
pub(super) const INITIAL_REFINE_STEP: f64 = 0.2;

/// The named stream the acquisition RNG is derived on (never shared with the
/// objective or any other consumer).
pub(super) const ACQ_STREAM: &str = "gp-ei-acquisition";

/// The default warmup floor for a `d`-dimensional space: <code>max([MIN_WARMUP], 2·d)</code>.
fn default_warmup(dim: usize) -> usize {
    dim.saturating_mul(2).max(MIN_WARMUP)
}

/// The Gaussian-process sampler with the numerically-stable logEI acquisition.
///
/// A **stateless-by-recomputation** [`atune_core::sampler::Sampler`]: it refits the GP from the
/// study's completed trials on every decision and persists nothing
/// ([`state`](atune_core::sampler::Sampler::state) is `None`). See the [GP-EI module documentation](crate::gp)
/// for the model, the heuristic hyperparameters, the acquisition and the
/// determinism statement.
///
/// ```
/// use atune::sampler::GpEi;
///
/// // The candidate count and refinement rounds drive the search used with
/// // the Optuna-style search off.
/// let gp = GpEi::new()
///     .with_optuna_search(false)
///     .with_candidates(1024)
///     .with_refinement_rounds(6);
/// assert_eq!(gp.candidates(), 1024);
/// assert_eq!(gp.refinement_rounds(), 6);
/// ```
#[derive(Debug, Clone)]
pub struct GpEi {
    /// The immutable configuration.
    pub(super) config: Config,
}

/// The knobs a caller may set before the search starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Config {
    /// The number of random acquisition candidates evaluated per trial.
    pub(super) candidates: usize,
    /// The number of deterministic coordinate-refinement rounds.
    pub(super) refinement_rounds: usize,
    /// An explicit warmup floor, or `None` for <code>max(MIN_WARMUP, 2·d)</code>.
    pub(super) warmup: Option<usize>,
    /// Where the GP hyperparameters come from — MLE (default) or the
    /// median heuristic.
    pub(super) hyper_fit: HyperFit,
    /// The model-depth and search settings, a set of `DEPTH_*` bits (only
    /// [`DEPTH_OPTUNA_SEARCH`] on by default).
    pub(super) depth: u8,
}

/// [`GpEi::with_ard`]: one lengthscale per dimension, fitted by MAP.
pub(super) const DEPTH_ARD: u8 = 1;
/// [`GpEi::with_mixed_space`]: the Hamming kernel and the discrete search.
pub(super) const DEPTH_MIXED: u8 = 1 << 1;
/// [`GpEi::with_constraints`]: per-constraint GPs and the feasibility terms.
pub(super) const DEPTH_CONSTRAINTS: u8 = 1 << 2;
/// [`GpEi::with_pending_points`]: kriging-believer conditioning.
pub(super) const DEPTH_PENDING: u8 = 1 << 3;
/// [`GpEi::with_multi_objective`]: log EHVI.
pub(super) const DEPTH_MULTI: u8 = 1 << 4;
/// [`GpEi::with_optuna_search`]: Sobol candidates and bounded local search.
pub(super) const DEPTH_OPTUNA_SEARCH: u8 = 1 << 5;

impl Config {
    /// Whether the `flag` setting is on.
    pub(super) const fn has(&self, flag: u8) -> bool {
        self.depth & flag != 0
    }

    /// The configuration with the `flag` setting turned on or off.
    const fn with(mut self, flag: u8, on: bool) -> Self {
        self.depth = if on {
            self.depth | flag
        } else {
            self.depth & !flag
        };
        self
    }
}

impl Default for GpEi {
    /// [`GpEi::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl GpEi {
    /// A GP-EI sampler with the standard defaults: the Optuna-style startup
    /// and acquisition search ([`with_optuna_search`](Self::with_optuna_search))
    /// **on**, every model-depth setting off, and, for the search used with
    /// it off, [`DEFAULT_CANDIDATES`], [`DEFAULT_REFINEMENT_ROUNDS`] and the
    /// <code>max([`crate::gp::MIN_WARMUP`], 2·d)</code> warmup floor.
    ///
    /// The Optuna-style search became the default after the others; add
    /// `.with_optuna_search(false)` for the earlier default's seeded output.
    ///
    /// ```
    /// use atune::sampler::GpEi;
    ///
    /// assert!(GpEi::new().optuna_search());
    /// assert!(!GpEi::new().with_optuna_search(false).optuna_search());
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        Self {
            config: Config {
                candidates: DEFAULT_CANDIDATES,
                refinement_rounds: DEFAULT_REFINEMENT_ROUNDS,
                warmup: None,
                hyper_fit: HyperFit::Mle,
                depth: DEPTH_OPTUNA_SEARCH,
            },
        }
    }

    /// Sets the number of random acquisition candidates, clamped to
    /// <code>1..=[MAX_CANDIDATES]</code>.
    ///
    /// Read only with [`with_optuna_search(false)`](Self::with_optuna_search);
    /// the default Optuna-style search uses [`crate::gp::OPTUNA_CANDIDATES`].
    #[must_use]
    pub const fn with_candidates(mut self, candidates: usize) -> Self {
        self.config.candidates = if candidates < 1 {
            1
        } else if candidates > MAX_CANDIDATES {
            MAX_CANDIDATES
        } else {
            candidates
        };
        self
    }

    /// Sets the number of deterministic refinement rounds, clamped to
    /// <code>0..=[MAX_REFINEMENT_ROUNDS]</code>.
    ///
    /// Read only with [`with_optuna_search(false)`](Self::with_optuna_search),
    /// whose search these rounds polish.
    #[must_use]
    pub const fn with_refinement_rounds(mut self, rounds: usize) -> Self {
        self.config.refinement_rounds = if rounds > MAX_REFINEMENT_ROUNDS {
            MAX_REFINEMENT_ROUNDS
        } else {
            rounds
        };
        self
    }

    /// Overrides the warmup floor: below this many completed trials the sampler
    /// draws from [`Qmc`](atune_core::sampler::Qmc) rather than fitting a GP. At least `2` (a GP needs two
    /// points for the median heuristic).
    ///
    /// Read only with [`with_optuna_search(false)`](Self::with_optuna_search);
    /// the default search draws its first [`crate::gp::OPTUNA_STARTUP_TRIALS`]
    /// independently instead.
    #[must_use]
    pub const fn with_warmup(mut self, warmup: usize) -> Self {
        self.config.warmup = Some(if warmup < 2 { 2 } else { warmup });
        self
    }

    /// Selects the GP hyperparameter source: [`HyperFit::Mle`] (the default —
    /// marginal-likelihood fitting) or [`HyperFit::MedianHeuristic`] (the exact
    /// closed-form heuristics, kept for A/B comparison and as the fitter's own
    /// fallback).
    #[must_use]
    pub const fn with_hyperparameter_fit(mut self, hyper_fit: HyperFit) -> Self {
        self.config.hyper_fit = hyper_fit;
        self
    }

    /// The configured hyperparameter source.
    #[must_use]
    pub const fn hyperparameter_fit(&self) -> HyperFit {
        self.config.hyper_fit
    }

    /// Turns **automatic relevance determination** on or off.
    ///
    /// Off by default (one shared lengthscale, the [`HyperFit`] source). On, the
    /// GP uses [`ArdMatern52`](super::ArdMatern52) with one lengthscale per dimension, fitted with
    /// [`Gp::try_new_with_map`] — the marginal likelihood plus Optuna's prior, as
    /// Optuna's `GPSampler` (`optuna/_gp/gp.py`, `optuna/_gp/prior.py`) — so an
    /// irrelevant parameter stops diluting the distance. The ARD fit replaces
    /// [`HyperFit`] for every model of the decision.
    ///
    /// ```
    /// use atune::sampler::GpEi;
    ///
    /// assert!(!GpEi::new().ard());
    /// assert!(GpEi::new().with_ard(true).ard());
    /// ```
    #[must_use]
    pub const fn with_ard(mut self, on: bool) -> Self {
        self.config = self.config.with(DEPTH_ARD, on);
        self
    }

    /// Turns the Optuna-style startup and acquisition search on or off.
    ///
    /// On by default. On, the first [`crate::gp::OPTUNA_STARTUP_TRIALS`] completed trials
    /// are sampled independently. Thereafter acquisition search evaluates
    /// [`crate::gp::OPTUNA_CANDIDATES`] seeded Sobol points and refines up to
    /// [`crate::gp::OPTUNA_LOCAL_STARTS`] starts with bounded L-BFGS. Off restores the
    /// earlier default: a [`Qmc`](atune_core::sampler::Qmc) warmup, a seeded random candidate set and
    /// coordinate refinement, bit for bit. It pairs with
    /// [`with_ard`](Self::with_ard) for Optuna's ARD model.
    ///
    /// This overrides [`with_warmup`](Self::with_warmup),
    /// [`with_candidates`](Self::with_candidates), and
    /// [`with_refinement_rounds`](Self::with_refinement_rounds). It composes
    /// with all model-depth settings. The Sobol implementation and derived
    /// seeds are atune's, so this does not reproduce `SciPy`'s seeded points.
    /// The best Sobol point, acquisition-weighted roulette samples without
    /// replacement, and incumbent warm starts are all locally refined.
    /// Continuous coordinates are preconditioned by their model lengthscales;
    /// finite axes use discrete search and half-step padded numeric bounds.
    /// Scalar unconstrained logEI uses analytic Matérn-5/2 gradients; other
    /// acquisitions use bounded differences in the preconditioned space.
    /// Bounded L-BFGS uses a projected Cauchy path, an approximate free-coordinate
    /// correction and a strong-Wolfe line search; Optuna uses L-BFGS-B. Beyond
    /// [`SOBOL_DIMENSIONS`](atune_core::sampler::SOBOL_DIMENSIONS),
    /// candidate axes use QMC's deterministic uniform fallback.
    /// Large discrete grids use deterministic moves at decreasing grid
    /// strides; Optuna uses scalar Brent search on an interpolated acquisition.
    #[must_use]
    pub const fn with_optuna_search(mut self, on: bool) -> Self {
        self.config = self.config.with(DEPTH_OPTUNA_SEARCH, on);
        self
    }

    /// Whether the Optuna-style startup and acquisition search are on.
    #[must_use]
    pub const fn optuna_search(&self) -> bool {
        self.config.has(DEPTH_OPTUNA_SEARCH)
    }

    /// Whether automatic relevance determination is on.
    #[must_use]
    pub const fn ard(&self) -> bool {
        self.config.has(DEPTH_ARD)
    }

    /// Turns the **mixed-space** (categorical-aware) treatment on or off.
    ///
    /// Off by default (every axis is its unit encoding under the Euclidean
    /// kernel, and the winner is snapped once at the end). On, following Optuna
    /// (`optuna/_gp/gp.py`, `optuna/_gp/optim_mixed.py`): categorical and boolean
    /// axes use the **Hamming distance** in the kernel (fitted with
    /// [`Gp::try_new_with_map`]; a shared lengthscale unless [`with_ard`](Self::with_ard)
    /// is also on); acquisition candidates are snapped to legal values; and the
    /// coordinate refinement tries **every choice** of a categorical axis, or of
    /// a discrete axis with at most 16 values, instead of a continuous step.
    #[must_use]
    pub const fn with_mixed_space(mut self, on: bool) -> Self {
        self.config = self.config.with(DEPTH_MIXED, on);
        self
    }

    /// Whether the mixed-space treatment is on.
    #[must_use]
    pub const fn mixed_space(&self) -> bool {
        self.config.has(DEPTH_MIXED)
    }

    /// Turns the **constrained acquisition** on or off.
    ///
    /// Off by default (constraints are ignored and the view stays raw). On, each
    /// recorded constraint (**`≤ 0` satisfied**) gets its own GP, and the
    /// acquisition is `log EI + Σ_j ln P[c_j(x) ≤ 0]` against the best
    /// **feasible** trial — Optuna's `LogCEI` (`optuna/_gp/acqf.py`; Gardner et
    /// al. 2014). While no trial is feasible only the feasibility terms count.
    /// A constraint is modeled from the trials that recorded it; a trial that
    /// recorded none counts as feasible. The study attaches constraint values to
    /// the ask-time view
    /// ([`reads_constraints`](atune_core::sampler::Sampler::reads_constraints)).
    #[must_use]
    pub const fn with_constraints(mut self, on: bool) -> Self {
        self.config = self.config.with(DEPTH_CONSTRAINTS, on);
        self
    }

    /// Whether the constrained acquisition is on.
    #[must_use]
    pub const fn constraints(&self) -> bool {
        self.config.has(DEPTH_CONSTRAINTS)
    }

    /// Turns **pending-point** conditioning for parallel asks on or off.
    ///
    /// Off by default. On, every running trial with all parameters recorded (the
    /// most recent [`MAX_PENDING`](crate::gp::MAX_PENDING)) is added to each GP at its posterior mean —
    /// the kriging believer ([`Gp::condition_on_pending`]) — so parallel workers
    /// stop proposing the same point. As in the classic kriging believer, a
    /// believed value counts as observed: it can become the logEI incumbent or
    /// join the EHVI front (never a warm start), when every constraint model
    /// believes it feasible. Without that, a running trial whose believed value
    /// already beats the incumbent leaves EI unchanged and the next ask repeats
    /// it. Parallel output stays replayable, not pre-determined, as for every
    /// history-dependent sampler.
    #[must_use]
    pub const fn with_pending_points(mut self, on: bool) -> Self {
        self.config = self.config.with(DEPTH_PENDING, on);
        self
    }

    /// Whether pending-point conditioning is on.
    #[must_use]
    pub const fn pending_points(&self) -> bool {
        self.config.has(DEPTH_PENDING)
    }

    /// Turns the **multi-objective** acquisition on or off.
    ///
    /// Off by default (a multi-objective study falls back to the space-filling
    /// draw). On, each objective gets its own GP and the acquisition is the log
    /// expected hypervolume improvement over the (feasible) observed front —
    /// Optuna's `LogEHVI` (`optuna/_gp/acqf.py`; Daulton et al. 2020) with a
    /// seeded Monte-Carlo estimate. A front whose box partition exceeds 2048
    /// boxes falls back to the space-filling draw.
    #[must_use]
    pub const fn with_multi_objective(mut self, on: bool) -> Self {
        self.config = self.config.with(DEPTH_MULTI, on);
        self
    }

    /// Whether the multi-objective acquisition is on.
    #[must_use]
    pub const fn multi_objective(&self) -> bool {
        self.config.has(DEPTH_MULTI)
    }

    /// The configured number of acquisition candidates.
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.config.candidates
    }

    /// The configured number of refinement rounds.
    #[must_use]
    pub const fn refinement_rounds(&self) -> usize {
        self.config.refinement_rounds
    }

    /// The warmup floor for a `d`-dimensional space (the explicit override, or
    /// <code>max(MIN_WARMUP, 2·d)</code>).
    #[must_use]
    pub fn warmup(&self, dim: usize) -> usize {
        self.config.warmup.unwrap_or_else(|| default_warmup(dim))
    }

    /// Maximizes logEI over `[0, 1]^d`: a seeded random candidate set plus the
    /// incumbent, followed by deterministic coordinate refinement.
    pub(super) fn maximize_acquisition(
        &self,
        gp: &Gp,
        dim: usize,
        direction: Direction,
        seed: u64,
    ) -> Vec<f64> {
        let mut rng = seed::rng_from_seed(seed::seed_for_name(seed, ACQ_STREAM));
        let mut best_x = gp.best_input(direction).unwrap_or_else(|| vec![0.5; dim]);
        let mut best_acq = gp.log_ei(&best_x, direction);

        for _ in 0..self.config.candidates {
            let candidate: Vec<f64> = (0..dim).map(|_| rng.random::<f64>()).collect();
            let acq = gp.log_ei(&candidate, direction);
            if acq > best_acq {
                best_acq = acq;
                best_x = candidate;
            }
        }

        // Deterministic coordinate refinement: shrink the step each round, try
        // ±step on each axis, keep any improvement. No randomness, so a resume
        // reproduces it exactly.
        let mut step = INITIAL_REFINE_STEP;
        for _ in 0..self.config.refinement_rounds {
            for axis in 0..dim {
                for &delta in &[step, -step] {
                    let mut candidate = best_x.clone();
                    if let Some(slot) = candidate.get_mut(axis) {
                        *slot = (*slot + delta).clamp(0.0, 1.0);
                    }
                    let acq = gp.log_ei(&candidate, direction);
                    if acq > best_acq {
                        best_acq = acq;
                        best_x = candidate;
                    }
                }
            }
            step *= 0.5;
        }
        best_x
    }
}
