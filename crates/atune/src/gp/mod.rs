//! GP-EI — the in-house Gaussian-process sampler with the logEI mandate.
//!
//! GP-EI is the classical model-based optimizer: it fits a **Gaussian process**
//! to the trials seen so far and proposes the point that maximizes an
//! **acquisition function** over that posterior. Where [`Tpe`](crate::Tpe) models
//! a density ratio and [`Cmaes`](crate::cmaes::Cmaes) evolves a search
//! distribution, GP-EI models the objective *surface itself* — a posterior mean
//! and a calibrated posterior variance at every point — and trades exploitation
//! (low mean) against exploration (high variance) analytically.
//!
//! # Where it lives, and why
//!
//! The GP-EI sampler lives in the facade behind the `gp` feature, alongside
//! [`Cmaes`](crate::cmaes::Cmaes). Its Cholesky
//! factorization pulls [`faer`], the heaviest edge in the graph, so keeping GP-EI
//! here is what lets `atune_core` stay tiny and `wasm32`-green in **every**
//! feature combination — the wasm gate
//! (`cargo check -p atune_core --target wasm32-unknown-unknown
//! --no-default-features`) holds by construction rather than by inspection. All
//! `faer` use is isolated in the `linalg` submodule.
//!
//! # The Gaussian process, precisely
//!
//! Everything happens in the transform layer's **unit hypercube** `[0, 1]^d`
//! (as [`Cmaes`](crate::cmaes::Cmaes) and [`Dehb`](crate::Dehb) do): every
//! parameter — float, log-float, int, categorical, boolean — is mapped there
//! with [`Distribution::to_unit`], so **one Matérn kernel covers every kind**,
//! and the acquisition winner is mapped back with
//! [`Distribution::from_unit`], always landing on a legal support point.
//!
//! - **Kernel** — the Matérn-5/2 ([`Matern52`]) covariance
//!   `k(r) = σ_f²·(1 + √5·r/ℓ + 5r²/(3ℓ²))·exp(−√5·r/ℓ)` over the Euclidean
//!   distance `r = ‖x − x'‖` in unit space, with a single shared lengthscale `ℓ`
//!   (isotropic by default; per-dimension lengthscales are the opt-in
//!   [`GpEi::with_ard`]).
//! - **Heuristic hyperparameters (v1)** — no marginal-likelihood fitting (that is
//!   the separate MLE path, and the split is deliberate). The objective is
//!   **standardized** (subtract the mean, divide by the standard deviation) so the
//!   GP sees zero-mean unit-variance targets; the lengthscale `ℓ` is the **median
//!   pairwise distance** of the training inputs (the median heuristic, with the
//!   degenerate 0-/1-point and all-coincident cases guarded); the signal variance
//!   `σ_f²` is `1` (the variance of the standardized targets by construction); and
//!   the noise `σ_n²` is a small fixed `1e-6·σ_f²` jitter. Every step is a closed
//!   form, so the fit is **fully deterministic** — no optimizer, no seed.
//! - **Posterior** — form `K = k(X, X) + σ_n²·I`, take its Cholesky
//!   `K = L·Lᵀ` (increasing the jitter and retrying on a non-PD failure, the
//!   standard GP robustness step), and answer
//!   `μ(x*) = k(x*, X)·α` with `α = K⁻¹·y`, and
//!   `σ²(x*) = k(x*, x*) − vᵀv` with `v = L⁻¹·k(x*, X)`. The posterior mean is
//!   un-standardized back into the objective's own units.
//!
//! # logEI — the numerically-stable acquisition (the mandate)
//!
//! GP-EI maximizes **Log Expected Improvement**, not Expected Improvement, from
//! day one. `EI = σ·(φ(u) + u·Φ(u))` and its gradient underflow to **exactly
//! zero** for `u ≲ −10` — the low-improvement regions that dominate a real search
//! at scale — so a naive `ln(EI)` hands the acquisition optimizer `−∞` with no
//! gradient exactly where it needs one. The stable analytic form (Ament et al.
//! 2023, `BoTorch`'s default) computes `log EI = ln σ + log_h(u)` with a
//! three-branch `log_h` and an in-house [`erfcx`] (the one special function
//! neither `std` nor `libm` provides). See [`log_h`] for the branches and the
//! identities.
//!
//! # Acquisition optimization (deterministic)
//!
//! By default GP-EI runs the Optuna-style startup and acquisition search of
//! [`GpEi::with_optuna_search`] (see [below](self#model-depth-and-search)).
//! With that setting off — the earlier default — logEI is maximized over
//! `[0, 1]^d` by a **seeded** candidate search: a
//! [`ChaCha8Rng`] keyed on the trial's
//! [`sampler_seed`](atune_core::trial::TrialMeta::sampler_seed) (never ambient
//! entropy) draws a candidate set, the incumbent best point is
//! added, logEI is evaluated at each, and the winner is polished with a few
//! rounds of deterministic coordinate refinement. Below the GP's **warmup floor**
//! (too few trials to fit — <code>max([MIN_WARMUP], 2·d)</code> by default), the sampler
//! falls back to the space-filling quasi-random [`Qmc`] draw, exactly as
//! [`Tpe`](crate::Tpe) starts on random draws before its density model has data.
//!
//! # Determinism
//!
//! GP-EI is **stateless-by-recomputation**, like [`Tpe`](crate::Tpe): it keeps no
//! hidden mutable state, recomputes the whole GP from the [`StudyView`]'s
//! completed trials on every decision, and [`state`](Sampler::state) returns
//! `None`. It is therefore **history-dependent** — what it samples depends on
//! which trials have *completed* — so it does **not** get trial-number-indexed
//! determinism under parallelism (the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)). It gets
//!
//! - **single-worker + fixed seed → fully reproducible** (tested), and
//! - **parallel → replayable, not pre-determined**.
//!
//! The only randomness is the acquisition candidate set, and it is seeded from
//! the trial seed, so a resume reproduces it bit for bit. v1's heuristic
//! hyperparameters keep even the fit deterministic; the MLE fit must seed its
//! multi-start the same way.
//!
//! # Single-objective, and the mixed-space stance
//!
//! Expected Improvement is a scalar acquisition, so GP-EI targets a
//! **single-objective** study; by default a multi-objective study (or a
//! define-by-run study with no declared space, or a study still under its warmup
//! floor) falls back to the [`Qmc`] draw rather than pretending EI is defined
//! ([`GpEi::with_multi_objective`] models it instead). Unlike
//! [`Cmaes`](crate::cmaes::Cmaes), GP-EI drives **every** parameter kind through
//! the one unit-space kernel; a categorical or integer axis is modeled as its
//! unit encoding and the winner snapped back through
//! [`from_unit`](Distribution::from_unit), which is a coarse but honest v1
//! (the opt-in [`GpEi::with_mixed_space`] is the kind-aware treatment).
//!
//! # Model depth and search
//!
//! Five model-depth settings and one acquisition-search setting follow
//! Optuna's `GPSampler` (`optuna/samplers/_gp/sampler.py`, `optuna/_gp/`).
//! The acquisition search, [`GpEi::with_optuna_search`], is **on by default**,
//! promoted after paired benchmark-suite runs showed it losing no problem to
//! the earlier default; `with_optuna_search(false)` restores the earlier
//! default's search and seeded output bit for bit. The model-depth settings
//! are each **off by default** (ARD lost problems against the promoted
//! search, so it stays opt-in):
//!
//! - [`GpEi::with_ard`] — one lengthscale per dimension ([`ArdMatern52`]),
//!   fitted by marginal likelihood plus Optuna's prior ([`Gp::fit_map`]).
//! - [`GpEi::with_constraints`] — one GP per recorded constraint and
//!   `log EI + Σ ln P[c_j ≤ 0]` against the best feasible trial (`LogCEI`).
//! - [`GpEi::with_pending_points`] — running trials conditioned on at their
//!   posterior mean, the kriging believer ([`Gp::condition_on_pending`]); a
//!   feasible believed value counts as observed for the incumbent or front.
//! - [`GpEi::with_mixed_space`] — the Hamming distance on categorical axes,
//!   snapped candidates and an exhaustive search over small discrete axes
//!   (`optim_mixed.py`).
//! - [`GpEi::with_multi_objective`] — one GP per objective and log expected
//!   hypervolume improvement (`LogEHVI`).
//! - [`GpEi::with_optuna_search`] (on by default) — ten independent startup
//!   trials followed by 2048 seeded Sobol candidates and up to ten bounded
//!   quasi-Newton starts.
//!
//! The settings compose, and a model-depth setting with nothing to act on (no
//! constraint recorded, nothing running, one objective) reproduces the
//! proposal without it bit for bit.
//!
//! [`Distribution::to_unit`]: atune_core::space::Distribution::to_unit
//! [`Distribution::from_unit`]: atune_core::space::Distribution::from_unit
//! [`from_unit`]: atune_core::space::Distribution::from_unit
//! [`ChaCha8Rng`]: rand_chacha::ChaCha8Rng

mod acquisition;
mod ard;
mod ehvi;
mod erfcx;
mod kernel;
// `pub(crate)` (not `pub`) so the sibling `pb2` facade scheduler can reuse the
// `faer` Cholesky (`factor`/`solve`/`solve_lower`/`log_det`) for its own
// time-varying GP without re-implementing it — the public API is unchanged.
pub(crate) mod linalg;
mod logei;
mod mle;

pub use acquisition::MAX_PENDING;
pub use erfcx::{ASYMPTOTIC_THRESHOLD, erfcx};
pub use kernel::{
    ArdMatern52, Matern52, SQRT5, euclidean_distance, matern52, matern52_dlengthscale,
    matern52_squared,
};
pub use logei::{
    HALF_LN_2PI, HALF_LN_PI_2, NEG_INV_SQRT_EPS, log_ei, log_h, log_std_normal_cdf,
    log_std_normal_pdf, log1mexp, std_normal_cdf,
};
pub use mle::HyperFit;

use atune_core::error::{Error, Result};
use atune_core::sampler::{Qmc, Random, Sampler, SamplerState};
use atune_core::seed::{rng_from_seed, seed_for_name};
use atune_core::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta};
use kernel::Matern52 as Kernel;
use linalg::{Cholesky, count_as_f64, dot};
use rand::RngExt;
use serde::{Deserialize, Serialize};

/// The default number of random acquisition candidates evaluated per trial.
pub const DEFAULT_CANDIDATES: usize = 512;

/// The default number of deterministic coordinate-refinement rounds applied to
/// the best candidate.
pub const DEFAULT_REFINEMENT_ROUNDS: usize = 8;

/// The smallest warmup floor: below this many completed trials the GP is not fit
/// and the sampler draws from [`Qmc`] instead.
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

/// The largest number of completed trials the GP is fit on.
///
/// The Cholesky is `O(n³)` in the training-set size, so an unbounded study would
/// make each suggestion pathologically slow and size an `O(n²)` covariance
/// allocation by the trial count. Above the cap the **most
/// recent** [`MAX_TRAIN`] completed trials are used — an unbiased sliding window,
/// not the best-`n` (which would starve exploration).
pub const MAX_TRAIN: usize = 512;

/// The signal variance `σ_f²` after standardization (the variance of zero-mean
/// unit-variance targets is `1` by construction).
///
/// Crate-visible so the [`mle`] fitter can pin the heuristic multi-start to the
/// exact same `σ_f²` [`Gp::fit`] uses (the monotonic guarantee).
pub(crate) const SIGNAL_VARIANCE: f64 = 1.0;

/// The noise `σ_n²` as a fraction of `σ_f²` — a small fixed jitter.
///
/// Crate-visible for the same reason as [`SIGNAL_VARIANCE`].
pub(crate) const NOISE_FRACTION: f64 = 1e-6;

/// The lengthscale used when the median heuristic is degenerate (a single point,
/// or all inputs coincident).
const DEFAULT_LENGTHSCALE: f64 = 1.0;

/// The smallest lengthscale the median heuristic may return before falling back
/// to [`DEFAULT_LENGTHSCALE`].
const LENGTHSCALE_FLOOR: f64 = 1e-6;

/// The smallest target standard deviation treated as non-degenerate; below it the
/// surface is flat and standardization uses `1.0` (the GP then explores).
const STD_FLOOR: f64 = 1e-12;

/// The initial half-width of the coordinate-refinement search, in unit
/// coordinates; halved each round.
const INITIAL_REFINE_STEP: f64 = 0.2;

/// The named stream the acquisition RNG is derived on (never shared with the
/// objective or any other consumer).
const ACQ_STREAM: &str = "gp-ei-acquisition";

/// The default warmup floor for a `d`-dimensional space: <code>max([MIN_WARMUP], 2·d)</code>.
fn default_warmup(dim: usize) -> usize {
    dim.saturating_mul(2).max(MIN_WARMUP)
}

/// The median of the pairwise Euclidean distances of the training inputs — the
/// median-heuristic lengthscale.
///
/// `None` when there are fewer than two points (no pairs to measure).
fn median_pairwise_distance(inputs: &[Vec<f64>]) -> Option<f64> {
    let n = inputs.len();
    if n < 2 {
        return None;
    }
    let mut distances = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)) / 2);
    for (i, xi) in inputs.iter().enumerate() {
        for xj in inputs.iter().skip(i + 1) {
            distances.push(euclidean_distance(xi, xj));
        }
    }
    if distances.is_empty() {
        return None;
    }
    distances.sort_by(f64::total_cmp);
    let mid = distances.len() / 2;
    if distances.len() % 2 == 1 {
        distances.get(mid).copied()
    } else {
        let lower = distances.get(mid.saturating_sub(1)).copied()?;
        let upper = distances.get(mid).copied()?;
        Some(f64::midpoint(lower, upper))
    }
}

/// Standardizes `targets` to zero mean and unit variance, returning
/// `(mean, std, standardized)`.
///
/// This is the exact transform [`Gp::fit`] and [`Gp::fit_mle`] share; see
/// [`standardize_labeled`].
fn standardize(targets: &[f64]) -> Result<(f64, f64, Vec<f64>)> {
    standardize_labeled(targets, "gp")
}

/// Standardizes `targets` to zero mean and unit variance, returning
/// `(mean, std, standardized)`, and names the caller as `label` in every error.
///
/// A degenerate flat spread falls back to a `std` of `1.0` so a flat surface
/// standardizes to zeros rather than dividing by zero. Overflowing finite inputs
/// use a scaled frame when representable, or fail at the fit boundary. The one
/// transform [`Gp`] and PB2's time-varying GP share, so they cannot drift apart.
pub(crate) fn standardize_labeled(targets: &[f64], label: &str) -> Result<(f64, f64, Vec<f64>)> {
    let n = targets.len();
    let mean = targets.iter().sum::<f64>() / count_as_f64(n);
    let variance = targets
        .iter()
        .map(|t| {
            let centered = t - mean;
            centered * centered
        })
        .sum::<f64>()
        / count_as_f64(n);
    let raw_std = variance.sqrt();
    let std = if raw_std.is_finite() && raw_std > STD_FLOOR {
        raw_std
    } else {
        1.0
    };
    let standardized: Vec<f64> = targets.iter().map(|t| (t - mean) / std).collect();
    // Keep the established arithmetic for ordinary inputs, including its exact
    // rounding. Use a scaled frame only when that path overflows or poisons data.
    if mean.is_finite()
        && variance.is_finite()
        && std.is_finite()
        && (std * std).is_finite()
        && standardized.iter().all(|value| value.is_finite())
    {
        return Ok((mean, std, standardized));
    }

    if targets.iter().any(|target| !target.is_finite()) {
        return Err(Error::Sampler(format!(
            "{label} targets must be finite to standardize"
        )));
    }
    let scale = targets
        .iter()
        .map(|target| target.abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok((0.0, 1.0, vec![0.0; n]));
    }

    let scaled_mean = targets.iter().map(|target| target / scale).sum::<f64>() / count_as_f64(n);
    let scaled_variance = targets
        .iter()
        .map(|target| {
            let centered = target / scale - scaled_mean;
            centered * centered
        })
        .sum::<f64>()
        / count_as_f64(n);
    let scaled_std = scaled_variance.sqrt();
    let mean = scaled_mean * scale;
    if !mean.is_finite() || !scaled_std.is_finite() {
        return Err(Error::Sampler(format!(
            "{label} target mean or spread cannot be represented"
        )));
    }
    if scaled_std == 0.0 || scaled_std * scale <= STD_FLOOR {
        let standardized: Vec<f64> = targets.iter().map(|target| target - mean).collect();
        if standardized.iter().all(|value| value.is_finite()) {
            return Ok((mean, 1.0, standardized));
        }
        return Err(Error::Sampler(format!(
            "{label} standardized targets cannot be represented"
        )));
    }
    let std = scaled_std * scale;
    if !std.is_finite() || !(std * std).is_finite() {
        return Err(Error::Sampler(format!(
            "{label} target variance cannot be represented"
        )));
    }
    let standardized: Vec<f64> = targets
        .iter()
        .map(|target| (target / scale - scaled_mean) / scaled_std)
        .collect();
    if standardized.iter().any(|value| !value.is_finite()) {
        return Err(Error::Sampler(format!(
            "{label} standardized targets cannot be represented"
        )));
    }
    Ok((mean, std, standardized))
}

/// The median-heuristic lengthscale of `inputs`, with the degenerate case
/// (fewer than two points, all coincident, or a non-finite median) falling back
/// to [`DEFAULT_LENGTHSCALE`]. Shared by [`Gp::fit`] and [`Gp::fit_mle`] so the
/// MLE's heuristic multi-start matches [`Gp::fit`] exactly.
fn heuristic_lengthscale(inputs: &[Vec<f64>]) -> f64 {
    median_pairwise_distance(inputs)
        .filter(|l| l.is_finite() && *l > LENGTHSCALE_FLOOR)
        .unwrap_or(DEFAULT_LENGTHSCALE)
}

/// Reject ragged training data before distance or kernel calculations can
/// silently compare only the shared prefix of each pair of rows.
fn validate_input_dimensions(inputs: &[Vec<f64>]) -> Result<usize> {
    let dim = inputs.first().map_or(0, Vec::len);
    if inputs.iter().any(|input| input.len() != dim) {
        return Err(Error::Sampler(
            "gp training inputs have rows of different dimensions".into(),
        ));
    }
    Ok(dim)
}

/// The covariance a [`Gp`] uses: the default isotropic Matérn-5/2, or the opt-in
/// ARD/Hamming one.
#[derive(Debug, Clone)]
enum GpKernel {
    /// One shared lengthscale over the Euclidean distance (the default).
    Iso(Kernel),
    /// One lengthscale per dimension, with the Hamming distance on categorical
    /// axes.
    Ard(ArdMatern52),
}

impl GpKernel {
    /// The covariance between two unit-space points.
    fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        match self {
            Self::Iso(kernel) => kernel.eval(a, b),
            Self::Ard(kernel) => kernel.eval(a, b),
        }
    }

    /// The prior variance `k(x, x) = σ_f²`.
    const fn signal_variance(&self) -> f64 {
        match self {
            Self::Iso(kernel) => kernel.signal_variance(),
            Self::Ard(kernel) => kernel.signal_variance(),
        }
    }

    /// The isotropic lengthscale, or the ARD kernel's geometric mean.
    const fn lengthscale(&self) -> f64 {
        match self {
            Self::Iso(kernel) => kernel.lengthscale(),
            Self::Ard(kernel) => kernel.mean_lengthscale(),
        }
    }
}

/// A fitted Gaussian process over the unit hypercube: a posterior mean and
/// variance at any point, and the logEI acquisition over it.
///
/// This is the model behind [`GpEi`], exposed so the posterior can be inspected
/// and pinned by an exact golden ([`Gp::with_hyperparameters`]) and so the
/// marginal-likelihood fitting has a seam to plug into. Construct it either with
/// the v1 heuristic hyperparameters ([`Gp::fit`]) or with explicit ones
/// ([`Gp::with_hyperparameters`]). See the [module documentation](self) for the
/// kernel and the posterior equations.
#[derive(Debug)]
pub struct Gp {
    /// The training inputs, in unit space (one row per completed trial).
    inputs: Vec<Vec<f64>>,
    /// The (standardized) training targets, one per input.
    targets: Vec<f64>,
    /// The Matérn-5/2 kernel with its fixed hyperparameters.
    kernel: GpKernel,
    /// The observation noise `σ_n²`.
    noise_variance: f64,
    /// The Cholesky factor of `K = k(X, X) + σ_n²·I`.
    chol: Cholesky,
    /// `α = K⁻¹·y`, the posterior weight vector.
    alpha: Vec<f64>,
    /// The mean subtracted during standardization (added back on un-standardize).
    target_mean: f64,
    /// The standard deviation divided out during standardization.
    target_std: f64,
    /// The input dimension.
    dim: usize,
    /// How many leading rows are real observations; the rest are kriging-believer
    /// fantasies ([`Gp::condition_on_pending`]). Incumbents read only these.
    observed: usize,
}

impl Gp {
    /// Fits a GP with the **v1 heuristic hyperparameters** — standardized targets,
    /// a median-heuristic lengthscale, `σ_f² = 1` and `σ_n² = 1e-6` — over the
    /// given unit-space `inputs` and objective `targets`.
    ///
    /// Fully deterministic: every hyperparameter is a closed form of the data.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when `inputs` is empty, disagrees with `targets` in
    /// length, has rows of different dimensions, the targets or their
    /// normalization and inverse scaling cannot be represented finitely, or its
    /// covariance cannot be made positive definite even after jitter escalation.
    /// Nonfinite posterior weights are refused.
    pub fn fit(inputs: &[Vec<f64>], targets: &[f64]) -> Result<Self> {
        let n = targets.len();
        if n == 0 {
            return Err(Error::Sampler(
                "gp fit needs at least one observation".into(),
            ));
        }
        validate_input_dimensions(inputs)?;
        let (mean, std, standardized) = standardize(targets)?;
        let lengthscale = heuristic_lengthscale(inputs);
        Self::build(
            inputs.to_vec(),
            standardized,
            Kernel::new(lengthscale, SIGNAL_VARIANCE),
            NOISE_FRACTION * SIGNAL_VARIANCE,
            mean,
            std,
        )
    }

    /// Fits a GP with **marginal-likelihood-optimized** hyperparameters:
    /// standardizes exactly as [`Gp::fit`] does, then chooses `(ℓ, σ_f², σ_n²)`
    /// by maximizing the log marginal likelihood of the standardized data with a
    /// seeded multi-start (`mle::fit_hyperparameters`), and builds the posterior
    /// with them.
    ///
    /// `seed` is the trial's sampler seed; the fit is fully deterministic in
    /// `(inputs, targets, seed)`. Because the
    /// multi-start always includes — and floors the search at — the exact
    /// median-heuristic point, the fitted hyperparameters never score a *lower*
    /// marginal likelihood than [`Gp::fit`]'s.
    ///
    /// # Errors
    ///
    /// Never fails where [`Gp::fit`] would succeed: if the selected model cannot
    /// be represented finitely or its covariance is degenerate, it falls back
    /// to the heuristic [`Gp::fit`]. It propagates [`Error::Sampler`] only when
    /// normalization or that fallback also fails; see [`Gp::fit`], including its
    /// error for input rows with different dimensions.
    pub fn fit_mle(inputs: &[Vec<f64>], targets: &[f64], seed: u64) -> Result<Self> {
        let n = targets.len();
        if n == 0 {
            return Err(Error::Sampler(
                "gp fit needs at least one observation".into(),
            ));
        }
        validate_input_dimensions(inputs)?;
        let (mean, std, standardized) = standardize(targets)?;
        let median = heuristic_lengthscale(inputs);
        let hyper = mle::fit_hyperparameters(inputs, &standardized, median, seed);
        Self::build(
            inputs.to_vec(),
            standardized,
            Kernel::new(hyper.lengthscale, hyper.signal_variance),
            hyper.noise_variance,
            mean,
            std,
        )
        // A pathological fit must never fail a trial: fall back to the heuristic
        // (which escalates jitter of its own), exactly as the sampler would.
        .or_else(|_| Self::fit(inputs, targets))
    }

    /// Fits a GP with **explicit** hyperparameters and **no** standardization —
    /// the targets are the GP's targets verbatim, so the posterior is returned in
    /// the same units.
    ///
    /// This is the "bypass the median heuristic" entry the exact posterior
    /// golden pins, and the seam the MLE-fitted hyperparameters plug into.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when `inputs` is empty, disagrees with `targets` in
    /// length, has rows of different dimensions, the targets or posterior
    /// weights are nonfinite, the prior variance is not representable, or its
    /// covariance cannot be made positive definite even after jitter escalation.
    pub fn with_hyperparameters(
        inputs: &[Vec<f64>],
        targets: &[f64],
        lengthscale: f64,
        signal_variance: f64,
        noise_variance: f64,
    ) -> Result<Self> {
        validate_input_dimensions(inputs)?;
        Self::build(
            inputs.to_vec(),
            targets.to_vec(),
            Kernel::new(lengthscale, signal_variance),
            noise_variance,
            0.0,
            1.0,
        )
    }

    /// Fits a GP with the **ARD Matérn-5/2** kernel ([`ArdMatern52`]) by
    /// maximum a posteriori: standardizes exactly as [`Gp::fit`], then fits one
    /// inverse squared lengthscale per dimension (or one shared value when `ard`
    /// is `false`), `σ_f²` and `σ_n² ≥ 1e-6` by maximizing the log marginal
    /// likelihood plus Optuna's prior — Optuna's `fit_kernel_params`
    /// (`optuna/_gp/gp.py`) with `default_log_prior` (`optuna/_gp/prior.py`).
    ///
    /// `categorical` marks the dimensions that use the Hamming distance; it may
    /// be empty (every dimension continuous). The fit is deterministic (a
    /// projected L-BFGS from Optuna's all-ones start, no randomness). If the
    /// fitted model cannot be built, Optuna's all-ones default is used instead.
    ///
    /// ```
    /// use atune::gp::Gp;
    ///
    /// // y varies along x0 only.
    /// let inputs: Vec<Vec<f64>> = (0..12)
    ///     .map(|i| vec![f64::from(i) / 11.0, f64::from((i * 7) % 12) / 11.0])
    ///     .collect();
    /// let targets: Vec<f64> = inputs.iter().map(|x| (6.0 * x[0]).sin()).collect();
    /// let gp = Gp::fit_map(&inputs, &targets, &[], true)?;
    /// let ls = gp.lengthscales();
    /// assert!(ls[0] < ls[1], "the relevant axis gets the shorter lengthscale");
    /// # Ok::<(), atune::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when `inputs` is empty, disagrees with `targets` in
    /// length, has rows of different dimensions, `categorical` is non-empty and
    /// not one entry per dimension, the targets cannot be standardized, or even
    /// the default model's covariance is not positive definite.
    pub fn fit_map(
        inputs: &[Vec<f64>],
        targets: &[f64],
        categorical: &[bool],
        ard: bool,
    ) -> Result<Self> {
        let n = targets.len();
        if n == 0 || inputs.len() != n {
            return Err(Error::Sampler(
                "gp fit needs one input per observation, and at least one".into(),
            ));
        }
        let dim = validate_input_dimensions(inputs)?;
        if !categorical.is_empty() && categorical.len() != dim {
            return Err(Error::Sampler(
                "gp inputs and categorical mask disagree in dimension".into(),
            ));
        }
        let (mean, std, standardized) = standardize(targets)?;
        let fit = ard::fit_map(inputs, &standardized, categorical, !ard);
        let build = |fit: ard::MapFit| {
            Self::build_general(
                inputs.to_vec(),
                standardized.clone(),
                GpKernel::Ard(ArdMatern52::new(
                    fit.inverse_squared_lengthscales,
                    fit.signal_variance,
                    categorical.to_vec(),
                )),
                fit.noise_variance,
                mean,
                std,
                n,
            )
        };
        build(fit).or_else(|_| build(ard::MapFit::default_for(dim)))
    }

    /// The **kriging believer**: this model conditioned on `pending` points at
    /// its own posterior mean (Ginsbourger et al. 2010, *Kriging Is Well-Suited
    /// to Parallelize Optimization*; the strategy Optuna's `LogEHVI` and
    /// constraint `LogPI` use for running trials, `optuna/_gp/acqf.py`).
    ///
    /// The hyperparameters, standardization and incumbent are unchanged: the
    /// fantasies only collapse the posterior variance near each pending point,
    /// so an acquisition stops proposing a point a sibling is already evaluating.
    /// The posterior mean at a pending point is unchanged up to the noise term.
    ///
    /// ```
    /// use atune::gp::Gp;
    /// use atune::study::Direction;
    ///
    /// let gp = Gp::fit(&[vec![0.1], vec![0.5], vec![0.9]], &[1.0, 0.2, 0.8])?;
    /// let pending = vec![vec![0.3]];
    /// let believer = gp.condition_on_pending(&pending)?;
    /// assert_eq!(believer.n_observed(), 3);
    /// assert_eq!(believer.n_train(), 4);
    /// assert!(believer.log_ei(&[0.3], Direction::Minimize) < gp.log_ei(&[0.3], Direction::Minimize));
    /// # Ok::<(), atune::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when a pending point's dimension differs from the
    /// model's, or the augmented covariance cannot be factored.
    pub fn condition_on_pending(&self, pending: &[Vec<f64>]) -> Result<Self> {
        if pending.iter().any(|x| x.len() != self.dim) {
            return Err(Error::Sampler(
                "pending point dimension differs from the gp's".into(),
            ));
        }
        let mut inputs = self.inputs.clone();
        let mut targets = self.targets.clone();
        for x in pending {
            targets.push(self.posterior_standardized(x).0);
            inputs.push(x.clone());
        }
        Self::build_general(
            inputs,
            targets,
            self.kernel.clone(),
            self.noise_variance,
            self.target_mean,
            self.target_std,
            self.observed,
        )
    }

    /// `ln P[f(x) ≤ threshold]` under the posterior at unit-space point `x`, with
    /// `threshold` in the **objective's own units** — the log probability of
    /// feasibility of a constraint `c(x) ≤ threshold` (Optuna's `LogPI`,
    /// `optuna/_gp/acqf.py`, with its `1e-12` stabilizing variance).
    ///
    /// ```
    /// use atune::gp::{Gp, log_std_normal_cdf};
    ///
    /// let gp = Gp::with_hyperparameters(&[vec![0.0], vec![1.0]], &[-1.0, 1.0], 1.0, 1.0, 1e-6)?;
    /// let (mean, variance) = gp.posterior(&[0.25]);
    /// let want = log_std_normal_cdf((0.0 - mean) / (variance + 1e-12).sqrt());
    /// assert!((gp.log_prob_below(&[0.25], 0.0) - want).abs() < 1e-12);
    /// # Ok::<(), atune::Error>(())
    /// ```
    #[must_use]
    pub fn log_prob_below(&self, x: &[f64], threshold: f64) -> f64 {
        let (mean, variance) = self.posterior_standardized(x);
        let threshold = (threshold - self.target_mean) / self.target_std;
        let sigma = (variance + 1e-12).sqrt();
        log_std_normal_cdf((threshold - mean) / sigma)
    }

    /// The shared construction with every observation real.
    fn build(
        inputs: Vec<Vec<f64>>,
        targets: Vec<f64>,
        kernel: Kernel,
        noise_variance: f64,
        target_mean: f64,
        target_std: f64,
    ) -> Result<Self> {
        let observed = inputs.len();
        Self::build_general(
            inputs,
            targets,
            GpKernel::Iso(kernel),
            noise_variance,
            target_mean,
            target_std,
            observed,
        )
    }

    /// The shared construction: build `K`, factor it, solve for `α`.
    fn build_general(
        inputs: Vec<Vec<f64>>,
        targets: Vec<f64>,
        kernel: GpKernel,
        noise_variance: f64,
        target_mean: f64,
        target_std: f64,
        observed: usize,
    ) -> Result<Self> {
        let n = inputs.len();
        if n == 0 {
            return Err(Error::Sampler(
                "gp needs at least one training point".into(),
            ));
        }
        if targets.len() != n {
            return Err(Error::Sampler(
                "gp inputs and targets disagree in length".into(),
            ));
        }
        let prior_variance = kernel.signal_variance();
        if targets.iter().any(|target| !target.is_finite())
            || !target_mean.is_finite()
            || !target_std.is_finite()
            || !(target_std * target_std).is_finite()
            // The posterior variance is bounded by the kernel's prior variance.
            // Check that bound in the same multiplication order as `posterior`
            // so every accepted model can return a finite variance at any query.
            || !(prior_variance * target_std * target_std).is_finite()
        {
            return Err(Error::Sampler(
                "gp targets or inverse scaling are not finite".into(),
            ));
        }
        let dim = inputs.first().map_or(0, Vec::len);
        let mut covariance = vec![0.0; n.saturating_mul(n)];
        for (i, xi) in inputs.iter().enumerate() {
            for (j, xj) in inputs.iter().enumerate() {
                let mut entry = kernel.eval(xi, xj);
                if i == j {
                    entry += noise_variance;
                }
                if let Some(slot) = covariance.get_mut(i * n + j) {
                    *slot = entry;
                }
            }
        }
        let chol = Cholesky::factor(&covariance, n, 0.0).ok_or_else(|| {
            Error::Sampler("gp covariance is not positive definite even after jitter".into())
        })?;
        let alpha = chol.solve(&targets);
        if alpha.iter().any(|weight| !weight.is_finite()) {
            return Err(Error::Sampler("gp posterior weights are not finite".into()));
        }
        Ok(Self {
            inputs,
            targets,
            kernel,
            noise_variance,
            chol,
            alpha,
            target_mean,
            target_std,
            dim,
            observed: observed.min(n),
        })
    }

    /// The posterior mean and variance at unit-space point `x`, in the
    /// **objective's own units** (the standardization is undone).
    ///
    /// The variance is clamped at `0` — a rounding error near a training point can
    /// make the raw `k(x*, x*) − vᵀv` marginally negative.
    #[must_use]
    pub fn posterior(&self, x: &[f64]) -> (f64, f64) {
        let (mean, variance) = self.posterior_standardized(x);
        (
            mean.mul_add(self.target_std, self.target_mean),
            variance * self.target_std * self.target_std,
        )
    }

    /// The posterior mean and variance in **standardized** space (zero-mean,
    /// unit-variance targets) — the space the acquisition works in.
    fn posterior_standardized(&self, x: &[f64]) -> (f64, f64) {
        let cross: Vec<f64> = self
            .inputs
            .iter()
            .map(|xi| self.kernel.eval(x, xi))
            .collect();
        let mean = dot(&cross, &self.alpha);
        let whitened = self.chol.solve_lower(&cross);
        let variance = (self.kernel.signal_variance() - dot(&whitened, &whitened)).max(0.0);
        (mean, variance)
    }

    /// The logEI acquisition at unit-space point `x`, against the best observed
    /// (standardized) target, directed by `direction`.
    ///
    /// Kriging-believer fantasies ([`Gp::condition_on_pending`]) never become the
    /// incumbent: only real observations count.
    #[must_use]
    pub fn log_ei(&self, x: &[f64], direction: Direction) -> f64 {
        self.log_ei_with_best(x, direction, self.best_target(direction))
    }

    /// The logEI acquisition at `x` against an explicit standardized incumbent.
    fn log_ei_with_best(&self, x: &[f64], direction: Direction, best: f64) -> f64 {
        let (mean, variance) = self.posterior_standardized(x);
        log_ei(mean, variance.sqrt(), best, direction)
    }

    /// The best observed (standardized) target for `direction`.
    fn best_target(&self, direction: Direction) -> f64 {
        let observed = self.targets.iter().copied().take(self.observed);
        match direction {
            Direction::Minimize => observed.fold(f64::INFINITY, f64::min),
            Direction::Maximize => observed.fold(f64::NEG_INFINITY, f64::max),
        }
    }

    /// The unit-space input of the best observed trial, the incumbent seed for
    /// the acquisition search.
    fn best_input(&self, direction: Direction) -> Option<Vec<f64>> {
        let mut best: Option<(usize, f64)> = None;
        for (index, &target) in self.targets.iter().take(self.observed).enumerate() {
            let better = best.is_none_or(|(_, incumbent)| match direction {
                Direction::Minimize => target < incumbent,
                Direction::Maximize => target > incumbent,
            });
            if better {
                best = Some((index, target));
            }
        }
        let (index, _) = best?;
        self.inputs.get(index).cloned()
    }

    /// The number of training points, including kriging-believer fantasies.
    #[must_use]
    pub fn n_train(&self) -> usize {
        self.inputs.len()
    }

    /// The number of real observations (training points that are not
    /// kriging-believer fantasies).
    #[must_use]
    pub const fn n_observed(&self) -> usize {
        self.observed
    }

    /// The per-dimension lengthscales: the shared `ℓ` repeated for the default
    /// isotropic kernel, `1/√w_d` for the ARD kernel ([`Gp::fit_map`]).
    #[must_use]
    pub fn lengthscales(&self) -> Vec<f64> {
        match &self.kernel {
            GpKernel::Iso(kernel) => vec![kernel.lengthscale(); self.dim],
            GpKernel::Ard(kernel) => kernel.lengthscales(),
        }
    }

    /// The input dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// The kernel lengthscale `ℓ` — for the ARD kernel ([`Gp::fit_map`]), the
    /// geometric mean of [`Gp::lengthscales`].
    #[must_use]
    pub const fn lengthscale(&self) -> f64 {
        self.kernel.lengthscale()
    }

    /// The kernel signal variance `σ_f²`.
    #[must_use]
    pub const fn signal_variance(&self) -> f64 {
        self.kernel.signal_variance()
    }

    /// The observation noise `σ_n²`.
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// The diagonal jitter the Cholesky needed (`0.0` on a well-conditioned `K`).
    #[must_use]
    pub fn jitter(&self) -> f64 {
        self.chol.jitter()
    }
}

/// The Gaussian-process sampler with the numerically-stable logEI acquisition.
///
/// A **stateless-by-recomputation** [`Sampler`]: it refits the GP from the
/// study's completed trials on every decision and persists nothing
/// ([`state`](Sampler::state) is `None`). See the [module documentation](self)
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
    config: Config,
}

/// The knobs a caller may set before the search starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct Config {
    /// The number of random acquisition candidates evaluated per trial.
    candidates: usize,
    /// The number of deterministic coordinate-refinement rounds.
    refinement_rounds: usize,
    /// An explicit warmup floor, or `None` for `max(MIN_WARMUP, 2·d)`.
    warmup: Option<usize>,
    /// Where the GP hyperparameters come from — MLE (default) or the
    /// median heuristic.
    hyper_fit: HyperFit,
    /// The model-depth and search settings, a set of `DEPTH_*` bits (only
    /// [`DEPTH_OPTUNA_SEARCH`] on by default).
    depth: u8,
}

/// [`GpEi::with_ard`]: one lengthscale per dimension, fitted by MAP.
const DEPTH_ARD: u8 = 1;
/// [`GpEi::with_mixed_space`]: the Hamming kernel and the discrete search.
const DEPTH_MIXED: u8 = 1 << 1;
/// [`GpEi::with_constraints`]: per-constraint GPs and the feasibility terms.
const DEPTH_CONSTRAINTS: u8 = 1 << 2;
/// [`GpEi::with_pending_points`]: kriging-believer conditioning.
const DEPTH_PENDING: u8 = 1 << 3;
/// [`GpEi::with_multi_objective`]: log EHVI.
const DEPTH_MULTI: u8 = 1 << 4;
/// [`GpEi::with_optuna_search`]: Sobol candidates and bounded local search.
const DEPTH_OPTUNA_SEARCH: u8 = 1 << 5;

impl Config {
    /// Whether the `flag` setting is on.
    const fn has(&self, flag: u8) -> bool {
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
    /// <code>max([MIN_WARMUP], 2·d)</code> warmup floor.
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
    /// the default Optuna-style search uses [`OPTUNA_CANDIDATES`].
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
    /// draws from [`Qmc`] rather than fitting a GP. At least `2` (a GP needs two
    /// points for the median heuristic).
    ///
    /// Read only with [`with_optuna_search(false)`](Self::with_optuna_search);
    /// the default search draws its first [`OPTUNA_STARTUP_TRIALS`]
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
    /// GP uses [`ArdMatern52`] with one lengthscale per dimension, fitted with
    /// [`Gp::fit_map`] — the marginal likelihood plus Optuna's prior, as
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
    /// On by default. On, the first [`OPTUNA_STARTUP_TRIALS`] completed trials
    /// are sampled independently. Thereafter acquisition search evaluates
    /// [`OPTUNA_CANDIDATES`] seeded Sobol points and refines up to
    /// [`OPTUNA_LOCAL_STARTS`] starts with bounded L-BFGS. Off restores the
    /// earlier default: a [`Qmc`] warmup, a seeded random candidate set and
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
    /// [`Gp::fit_map`]; a shared lengthscale unless [`with_ard`](Self::with_ard)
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
    /// the ask-time view ([`reads_constraints`](Sampler::reads_constraints)).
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
    /// most recent [`MAX_PENDING`]) is added to each GP at its posterior mean —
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
    /// <code>max([MIN_WARMUP], 2·d)</code>).
    #[must_use]
    pub fn warmup(&self, dim: usize) -> usize {
        self.config.warmup.unwrap_or_else(|| default_warmup(dim))
    }

    /// Maximizes logEI over `[0, 1]^d`: a seeded random candidate set plus the
    /// incumbent, followed by deterministic coordinate refinement.
    fn maximize_acquisition(
        &self,
        gp: &Gp,
        dim: usize,
        direction: Direction,
        seed: u64,
    ) -> Vec<f64> {
        let mut rng = rng_from_seed(seed_for_name(seed, ACQ_STREAM));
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

/// The space-filling fallback used below the warmup floor and for any study
/// GP-EI does not model (multi-objective, define-by-run): the deterministic
/// [`Qmc`] draw, in sorted-name dimension order. That order is GP-EI's own
/// established fallback, kept when `Qmc`'s default became declaration order.
fn warmup_draw(study: &StudyView, trial: &TrialMeta, space: &SpaceSchema) -> Result<Assignment> {
    Qmc::new()
        .with_schema_order(false)
        .sample_relative(study, trial, space)
}

/// Collects the completed trials as `(unit-space input, objective)` training
/// pairs, keeping only trials that recorded every declared parameter with a
/// finite objective, capped at the most recent [`MAX_TRAIN`].
fn training_data(study: &StudyView, space: &SpaceSchema) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut inputs: Vec<Vec<f64>> = Vec::new();
    let mut targets: Vec<f64> = Vec::new();
    for trial in study.completed() {
        let Some(value) = trial.single_objective_value() else {
            continue;
        };
        if !value.is_finite() {
            continue;
        }
        let mut point = Vec::with_capacity(space.len());
        let mut complete = true;
        for spec in space {
            let Some(recorded) = trial.params.get(spec.name()) else {
                complete = false;
                break;
            };
            let Ok(coord) = spec.distribution().to_unit(recorded) else {
                complete = false;
                break;
            };
            point.push(coord);
        }
        if complete {
            inputs.push(point);
            targets.push(value);
        }
    }
    if inputs.len() > MAX_TRAIN {
        let drop = inputs.len() - MAX_TRAIN;
        inputs.drain(0..drop);
        targets.drain(0..drop);
    }
    (inputs, targets)
}

impl Sampler for GpEi {
    /// The study's declared space, verbatim; an empty space for a define-by-run
    /// study (every parameter then routes through
    /// [`sample_independent`](Sampler::sample_independent)).
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::empty))
    }

    /// Proposes the logEI-maximizing point of the refitted GP posterior, or the
    /// space-filling [`Qmc`] draw below the warmup floor (or for a study GP-EI
    /// does not model).
    ///
    /// Every returned value lies in its declared support: the acquisition winner
    /// is a unit coordinate mapped through
    /// [`Distribution::from_unit`](atune_core::space::Distribution::from_unit), so
    /// [`contains`](atune_core::space::Distribution::contains) holds for every
    /// kind.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a declared distribution is malformed;
    /// [`Error::Sampler`] propagated from the [`Qmc`] fallback.
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        if space.is_empty() {
            return Ok(Assignment::new());
        }
        if self.uses_extended_path() {
            return self.sample_extended(study, trial, space);
        }
        // Expected Improvement is a scalar acquisition: a multi-objective study
        // is not modeled, and falls back to the space-filling draw.
        let [direction] = study.directions() else {
            return warmup_draw(study, trial, space);
        };
        let direction = *direction;
        let dim = space.len();

        let (inputs, targets) = training_data(study, space);
        if inputs.len() < self.warmup(dim).max(2) {
            return warmup_draw(study, trial, space);
        }

        let fit = match self.config.hyper_fit {
            // MLE seeds its multi-start from the trial seed — deterministic,
            // never ambient entropy — and floors at the heuristic.
            HyperFit::Mle => Gp::fit_mle(&inputs, &targets, trial.sampler_seed),
            HyperFit::MedianHeuristic => Gp::fit(&inputs, &targets),
        };
        let Ok(gp) = fit else {
            // A pathological covariance: fall back rather than fail the trial.
            return warmup_draw(study, trial, space);
        };

        let winner = self.maximize_acquisition(&gp, dim, direction, trial.sampler_seed);

        let mut assignment = Assignment::new();
        for (axis, spec) in space.into_iter().enumerate() {
            let coord = winner.get(axis).copied().unwrap_or(0.5);
            assignment.insert(spec.name(), spec.distribution().from_unit(coord)?);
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

    /// A no-op: GP-EI recomputes the whole model from the [`StudyView`] each
    /// decision, so there is nothing to update on trial end.
    ///
    /// # Errors
    ///
    /// Never.
    fn after_trial(&self, _study: &StudyView, _trial: &FrozenTrial) -> Result<()> {
        Ok(())
    }

    /// `None`: GP-EI is stateless-by-recomputation and persists nothing, exactly
    /// as [`Tpe`](crate::Tpe) does.
    ///
    /// # Errors
    ///
    /// Never.
    fn state(&self) -> Result<Option<SamplerState>> {
        Ok(None)
    }

    /// `true` exactly when [`GpEi::with_constraints`] is on.
    fn reads_constraints(&self) -> bool {
        self.config.has(DEPTH_CONSTRAINTS)
    }

    /// A no-op: GP-EI's only randomness is the acquisition candidate set, keyed on
    /// [`TrialMeta::sampler_seed`](atune_core::trial::TrialMeta::sampler_seed), so
    /// there is no auxiliary stream for a reseed to move — the same argument
    /// [`Tpe`](crate::Tpe) documents.
    fn reseed(&self, _seed: u64) {}
}

#[cfg(test)]
mod depth_tests;
#[cfg(test)]
mod tests;
