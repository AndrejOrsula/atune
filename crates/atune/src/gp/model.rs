//! Fitting and querying the Gaussian-process posterior.

use super::ard::MapFit;
use super::kernel::{self, ArdMatern52, Matern52 as Kernel};
use super::linalg::{self, Cholesky};
use super::{ard, logei as logei_functions, mle};
use atune_core::error::{Error, Result};
use atune_core::study::Direction;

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
/// Crate-visible so the [`super::mle`] fitter can pin the heuristic multi-start to the
/// exact same `σ_f²` [`Gp::try_new`] uses (the monotonic guarantee).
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
            distances.push(kernel::euclidean_distance(xi, xj));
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

/// Factors the `targets.len()`-square `covariance` and solves it for the
/// posterior weights `α`; `label` names the model in the error.
///
/// # Errors
///
/// [`Error::Sampler`] if `covariance` is not positive definite or a weight is
/// not finite.
pub(crate) fn posterior_weights(
    covariance: &[f64],
    targets: &[f64],
    label: &str,
) -> Result<(Cholesky, Vec<f64>)> {
    let chol = Cholesky::factor(covariance, targets.len(), 0.0).ok_or_else(|| {
        Error::Sampler(format!(
            "{label} covariance is not positive definite even after jitter"
        ))
    })?;
    let alpha = chol.solve(targets);
    if alpha.iter().any(|weight| !weight.is_finite()) {
        return Err(Error::Sampler(format!(
            "{label} posterior weights are not finite"
        )));
    }
    Ok((chol, alpha))
}

/// Whether `targets` and the frame `(target_mean, target_std)` that maps
/// them back to objective units are finite, the squared spread included.
pub(crate) fn finite_targets_frame(targets: &[f64], target_mean: f64, target_std: f64) -> bool {
    targets.iter().all(|target| target.is_finite())
        && target_mean.is_finite()
        && target_std.is_finite()
        && (target_std * target_std).is_finite()
}

/// Whether `targets` and the frame `(target_mean, target_std)` are finite and
/// the prior variance stays finite in objective units.
fn finite_frame(targets: &[f64], target_mean: f64, target_std: f64, prior_variance: f64) -> bool {
    finite_targets_frame(targets, target_mean, target_std)
        // The posterior variance is bounded by the kernel's prior variance.
        // Check that bound in the same multiplication order as `posterior`
        // so every accepted model can return a finite variance at any query.
        && (prior_variance * target_std * target_std).is_finite()
}

/// The row-major training covariance `K + σ²I`.
fn covariance_matrix(inputs: &[Vec<f64>], kernel: &GpKernel, noise_variance: f64) -> Vec<f64> {
    let mut covariance = Vec::with_capacity(inputs.len().saturating_mul(inputs.len()));
    for (i, xi) in inputs.iter().enumerate() {
        for (j, xj) in inputs.iter().enumerate() {
            let mut entry = kernel.eval(xi, xj);
            if i == j {
                entry += noise_variance;
            }
            covariance.push(entry);
        }
    }
    covariance
}

/// Targets standardized to zero mean and unit variance, with the frame that
/// maps them back.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Standardized {
    /// The mean subtracted from every target.
    pub(crate) mean: f64,
    /// The standard deviation every centered target was divided by.
    pub(crate) std: f64,
    /// The standardized targets, in input order.
    pub(crate) values: Vec<f64>,
}

/// Standardizes `targets` to zero mean and unit variance.
///
/// This is the exact transform [`Gp::try_new`] and [`Gp::try_new_with_mle`] share; see
/// [`standardize_labeled`].
fn standardize(targets: &[f64]) -> Result<Standardized> {
    standardize_labeled(targets, "gp")
}

/// Standardizes `targets` to zero mean and unit variance, and names the caller
/// as `label` in every error.
///
/// A degenerate flat spread falls back to a `std` of `1.0` so a flat surface
/// standardizes to zeros rather than dividing by zero. Overflowing finite inputs
/// use a scaled frame when representable, or fail at the fit boundary. The one
/// transform [`Gp`] and PB2's time-varying GP share, so they cannot drift apart.
pub(crate) fn standardize_labeled(targets: &[f64], label: &str) -> Result<Standardized> {
    // Keep the established arithmetic for ordinary inputs, including its exact
    // rounding. Use a scaled frame only when that path overflows or poisons data.
    if let Some(standardized) = standardize_directly(targets) {
        return Ok(standardized);
    }
    if targets.iter().any(|target| !target.is_finite()) {
        return Err(Error::Sampler(format!(
            "{label} targets must be finite to standardize"
        )));
    }
    standardize_scaled(targets, label)
}

/// The ordinary standardization, or `None` when its mean, spread or a
/// standardized value is not finite.
fn standardize_directly(targets: &[f64]) -> Option<Standardized> {
    let n = targets.len();
    let mean = targets.iter().sum::<f64>() / linalg::count_as_f64(n);
    let variance = targets
        .iter()
        .map(|t| {
            let centered = t - mean;
            centered * centered
        })
        .sum::<f64>()
        / linalg::count_as_f64(n);
    let raw_std = variance.sqrt();
    let std = if raw_std.is_finite() && raw_std > STD_FLOOR {
        raw_std
    } else {
        1.0
    };
    let standardized: Vec<f64> = targets.iter().map(|t| (t - mean) / std).collect();
    // A finite variance has a finite squared spread: the largest finite
    // `f64` has a square root whose square is still finite.
    let representable = mean.is_finite()
        && variance.is_finite()
        && standardized.iter().all(|value| value.is_finite());
    representable.then_some(Standardized {
        mean,
        std,
        values: standardized,
    })
}

/// Standardizes finite `targets` in a frame scaled by their largest magnitude,
/// for inputs whose ordinary mean or variance overflows.
///
/// Every scaled target lies in `[-1, 1]`, so the scaled mean and spread, the
/// mean in the original frame (at most the scale in magnitude) and every
/// standardized value are finite; only the squared spread in the original
/// frame can overflow.
fn standardize_scaled(targets: &[f64], label: &str) -> Result<Standardized> {
    let n = targets.len();
    let scale = targets
        .iter()
        .map(|target| target.abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(Standardized {
            mean: 0.0,
            std: 1.0,
            values: vec![0.0; n],
        });
    }

    let scaled_mean =
        targets.iter().map(|target| target / scale).sum::<f64>() / linalg::count_as_f64(n);
    let scaled_variance = targets
        .iter()
        .map(|target| {
            let centered = target / scale - scaled_mean;
            centered * centered
        })
        .sum::<f64>()
        / linalg::count_as_f64(n);
    let scaled_std = scaled_variance.sqrt();
    let mean = scaled_mean * scale;
    if scaled_std == 0.0 || scaled_std * scale <= STD_FLOOR {
        // A flat spread only centers, as the ordinary path does.
        return Ok(Standardized {
            mean,
            std: 1.0,
            values: targets.iter().map(|target| target - mean).collect(),
        });
    }
    let std = scaled_std * scale;
    if !(std * std).is_finite() {
        return Err(Error::Sampler(format!(
            "{label} target variance cannot be represented"
        )));
    }
    Ok(Standardized {
        mean,
        std,
        values: targets
            .iter()
            .map(|target| (target / scale - scaled_mean) / scaled_std)
            .collect(),
    })
}

/// The median-heuristic lengthscale of `inputs`, with the degenerate case
/// (fewer than two points, a median at or below [`LENGTHSCALE_FLOOR`], or a
/// non-finite median) falling back to [`DEFAULT_LENGTHSCALE`]. Shared by
/// [`Gp::try_new`], [`Gp::try_new_with_mle`] and PB2's time-varying GP so
/// every heuristic start is the same.
pub(crate) fn heuristic_lengthscale(inputs: &[Vec<f64>]) -> f64 {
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
pub(super) enum GpKernel {
    /// One shared lengthscale over the Euclidean distance (the default).
    Iso(Kernel),
    /// One lengthscale per dimension, with the Hamming distance on categorical
    /// axes.
    Ard(ArdMatern52),
}

impl GpKernel {
    /// The covariance between two unit-space points.
    pub(super) fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        match self {
            Self::Iso(kernel) => kernel.eval(a, b),
            Self::Ard(kernel) => kernel.eval(a, b),
        }
    }

    /// The prior variance `k(x, x) = σ_f²`.
    pub(super) const fn signal_variance(&self) -> f64 {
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

/// The Gaussian-process posterior at one query point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Posterior {
    /// The posterior mean.
    pub mean: f64,
    /// The posterior variance.
    pub variance: f64,
}

impl Posterior {
    /// This standardized-space posterior in the objective's own units, for
    /// targets standardized to zero mean and unit variance from `mean` and
    /// `std`.
    pub(crate) fn unstandardized(self, mean: f64, std: f64) -> Self {
        Self {
            mean: self.mean.mul_add(std, mean),
            variance: self.variance * std * std,
        }
    }
}

/// A fitted Gaussian process over the unit hypercube: a posterior mean and
/// variance at any point, and the logEI acquisition over it.
///
/// This is the model behind [`GpEi`](super::GpEi), exposed so the posterior can be inspected
/// and checked against fixed values ([`Gp::try_new_with_hyperparameters`]) and so the
/// marginal-likelihood fitting has a seam to plug into. Construct it either with
/// the v1 heuristic hyperparameters ([`Gp::try_new`]) or with explicit ones
/// ([`Gp::try_new_with_hyperparameters`]). See the [GP-EI module documentation](crate::gp) for the
/// kernel and the posterior equations.
#[derive(Debug)]
pub struct Gp {
    /// The training inputs, in unit space (one row per completed trial).
    pub(super) inputs: Vec<Vec<f64>>,
    /// The (standardized) training targets, one per input.
    pub(super) targets: Vec<f64>,
    /// The Matérn-5/2 kernel with its fixed hyperparameters.
    pub(super) kernel: GpKernel,
    /// The observation noise `σ_n²`.
    pub(super) noise_variance: f64,
    /// The Cholesky factor of `K = k(X, X) + σ_n²·I`.
    pub(super) chol: Cholesky,
    /// `α = K⁻¹·y`, the posterior weight vector.
    pub(super) alpha: Vec<f64>,
    /// The mean subtracted during standardization (added back on un-standardize).
    pub(super) target_mean: f64,
    /// The standard deviation divided out during standardization.
    pub(super) target_std: f64,
    /// The input dimension.
    pub(super) dim: usize,
    /// How many leading rows are real observations; the rest are kriging-believer
    /// fantasies ([`Gp::condition_on_pending`]). Incumbents read only these.
    pub(super) observed: usize,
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
    pub fn try_new(inputs: &[Vec<f64>], targets: &[f64]) -> Result<Self> {
        let n = targets.len();
        if n == 0 {
            return Err(Error::Sampler(
                "gp fit needs at least one observation".into(),
            ));
        }
        validate_input_dimensions(inputs)?;
        let Standardized {
            mean,
            std,
            values: standardized,
        } = standardize(targets)?;
        let lengthscale = heuristic_lengthscale(inputs);
        Self::try_new_with_kernel(
            inputs.to_vec(),
            standardized,
            Kernel::new(lengthscale, SIGNAL_VARIANCE),
            NOISE_FRACTION * SIGNAL_VARIANCE,
            mean,
            std,
        )
    }

    /// Fits a GP with **marginal-likelihood-optimized** hyperparameters:
    /// standardizes exactly as [`Gp::try_new`] does, then chooses `(ℓ, σ_f², σ_n²)`
    /// by maximizing the log marginal likelihood of the standardized data with a
    /// seeded multi-start (`mle::fit_hyperparameters`), and builds the posterior
    /// with them.
    ///
    /// `seed` is the trial's sampler seed; the fit is fully deterministic in
    /// `(inputs, targets, seed)`. Because the
    /// multi-start always includes — and floors the search at — the exact
    /// median-heuristic point, the fitted hyperparameters never score a *lower*
    /// marginal likelihood than [`Gp::try_new`]'s.
    ///
    /// # Errors
    ///
    /// Never fails where [`Gp::try_new`] would succeed: if the selected model cannot
    /// be represented finitely or its covariance is degenerate, it falls back
    /// to the heuristic [`Gp::try_new`]. It propagates [`Error::Sampler`] only when
    /// normalization or that fallback also fails; see [`Gp::try_new`], including its
    /// error for input rows with different dimensions.
    pub fn try_new_with_mle(inputs: &[Vec<f64>], targets: &[f64], seed: u64) -> Result<Self> {
        let n = targets.len();
        if n == 0 {
            return Err(Error::Sampler(
                "gp fit needs at least one observation".into(),
            ));
        }
        validate_input_dimensions(inputs)?;
        let Standardized {
            mean,
            std,
            values: standardized,
        } = standardize(targets)?;
        let median = heuristic_lengthscale(inputs);
        let hyper = mle::fit_hyperparameters(inputs, &standardized, median, seed);
        Self::try_new_with_kernel(
            inputs.to_vec(),
            standardized,
            Kernel::new(hyper.lengthscale, hyper.signal_variance),
            hyper.noise_variance,
            mean,
            std,
        )
        // A pathological fit must never fail a trial: fall back to the heuristic
        // (which escalates jitter of its own), exactly as the sampler would.
        .or_else(|_| Self::try_new(inputs, targets))
    }

    /// Fits a GP with **explicit** hyperparameters and **no** standardization —
    /// the targets are the GP's targets verbatim, so the posterior is returned in
    /// the same units.
    ///
    /// This bypasses the median heuristic. Fixed-value tests check the exact
    /// posterior, and MLE-fitted hyperparameters use this constructor.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when `inputs` is empty, disagrees with `targets` in
    /// length, has rows of different dimensions, the targets or posterior
    /// weights are nonfinite, the prior variance is not representable, or its
    /// covariance cannot be made positive definite even after jitter escalation.
    pub fn try_new_with_hyperparameters(
        inputs: &[Vec<f64>],
        targets: &[f64],
        lengthscale: f64,
        signal_variance: f64,
        noise_variance: f64,
    ) -> Result<Self> {
        validate_input_dimensions(inputs)?;
        Self::try_new_with_kernel(
            inputs.to_vec(),
            targets.to_vec(),
            Kernel::new(lengthscale, signal_variance),
            noise_variance,
            0.0,
            1.0,
        )
    }

    /// Fits a GP with the **ARD Matérn-5/2** kernel ([`ArdMatern52`]) by
    /// maximum a posteriori: standardizes exactly as [`Gp::try_new`], then fits one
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
    /// let gp = Gp::try_new_with_map(&inputs, &targets, &[], /* ard */ true)?;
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
    pub fn try_new_with_map(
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
        let Standardized {
            mean,
            std,
            values: standardized,
        } = standardize(targets)?;
        let fit = ard::fit_map(inputs, &standardized, categorical, !ard);
        let build = |fit: MapFit| {
            Self::try_new_with_gp_kernel(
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
        build(fit).or_else(|_| build(MapFit::new(dim)))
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
    /// let gp = Gp::try_new(&[vec![0.1], vec![0.5], vec![0.9]], &[1.0, 0.2, 0.8])?;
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
            targets.push(self.posterior_standardized(x).mean);
            inputs.push(x.clone());
        }
        Self::try_new_with_gp_kernel(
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
    /// use atune::gp::{Gp, Posterior, log_std_normal_cdf};
    ///
    /// let gp = Gp::try_new_with_hyperparameters(&[vec![0.0], vec![1.0]], &[-1.0, 1.0], 1.0, 1.0, 1e-6)?;
    /// let Posterior { mean, variance } = gp.posterior(&[0.25]);
    /// let want = log_std_normal_cdf((0.0 - mean) / (variance + 1e-12).sqrt());
    /// assert!((gp.log_prob_below(&[0.25], 0.0) - want).abs() < 1e-12);
    /// # Ok::<(), atune::Error>(())
    /// ```
    #[must_use]
    pub fn log_prob_below(&self, x: &[f64], threshold: f64) -> f64 {
        let Posterior { mean, variance } = self.posterior_standardized(x);
        let threshold = (threshold - self.target_mean) / self.target_std;
        let sigma = (variance + 1e-12).sqrt();
        logei_functions::log_std_normal_cdf((threshold - mean) / sigma)
    }

    /// The shared construction with every observation real.
    pub(in crate::gp) fn try_new_with_kernel(
        inputs: Vec<Vec<f64>>,
        targets: Vec<f64>,
        kernel: Kernel,
        noise_variance: f64,
        target_mean: f64,
        target_std: f64,
    ) -> Result<Self> {
        let observed = inputs.len();
        Self::try_new_with_gp_kernel(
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
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if there is no training point, the inputs and
    /// targets disagree in shape, a value or the frame is not finite, `K` is
    /// not positive definite, or the posterior weights are not finite.
    pub(super) fn try_new_with_gp_kernel(
        inputs: Vec<Vec<f64>>,
        targets: Vec<f64>,
        kernel: GpKernel,
        noise_variance: f64,
        target_mean: f64,
        target_std: f64,
        observed: usize,
    ) -> Result<Self> {
        let n = inputs.len();
        let Some(dim) = inputs.first().map(Vec::len) else {
            return Err(Error::Sampler(
                "gp needs at least one training point".into(),
            ));
        };
        if targets.len() != n {
            return Err(Error::Sampler(
                "gp inputs and targets disagree in length".into(),
            ));
        }
        if !finite_frame(&targets, target_mean, target_std, kernel.signal_variance()) {
            return Err(Error::Sampler(
                "gp targets or inverse scaling are not finite".into(),
            ));
        }
        let covariance = covariance_matrix(&inputs, &kernel, noise_variance);
        let (chol, alpha) = posterior_weights(&covariance, &targets, "gp")?;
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
    pub fn posterior(&self, x: &[f64]) -> Posterior {
        self.posterior_standardized(x)
            .unstandardized(self.target_mean, self.target_std)
    }

    /// The posterior mean and variance in **standardized** space (zero-mean,
    /// unit-variance targets) — the space the acquisition works in.
    pub(super) fn posterior_standardized(&self, x: &[f64]) -> Posterior {
        let cross: Vec<f64> = self
            .inputs
            .iter()
            .map(|xi| self.kernel.eval(x, xi))
            .collect();
        let mean = linalg::dot(&cross, &self.alpha);
        let whitened = self.chol.solve_lower(&cross);
        let variance = (self.kernel.signal_variance() - linalg::dot(&whitened, &whitened)).max(0.0);
        Posterior { mean, variance }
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
    pub(super) fn log_ei_with_best(&self, x: &[f64], direction: Direction, best: f64) -> f64 {
        let Posterior { mean, variance } = self.posterior_standardized(x);
        logei_functions::log_ei(mean, variance.sqrt(), best, direction)
    }

    /// The best observed (standardized) target for `direction`.
    pub(super) fn best_target(&self, direction: Direction) -> f64 {
        let observed = self.targets.iter().copied().take(self.observed);
        match direction {
            Direction::Minimize => observed.fold(f64::INFINITY, f64::min),
            Direction::Maximize => observed.fold(f64::NEG_INFINITY, f64::max),
        }
    }

    /// The unit-space input of the best observed trial, the incumbent seed for
    /// the acquisition search.
    pub(super) fn best_input(&self, direction: Direction) -> Option<Vec<f64>> {
        let mut best: Option<(&Vec<f64>, f64)> = None;
        let observed = self.inputs.iter().zip(&self.targets).take(self.observed);
        for (input, &target) in observed {
            if best.is_none_or(|(_, incumbent)| direction.is_better(target, incumbent)) {
                best = Some((input, target));
            }
        }
        best.map(|(input, _)| input.clone())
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
    /// isotropic kernel, `1/√w_d` for the ARD kernel ([`Gp::try_new_with_map`]).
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

    /// The kernel lengthscale `ℓ` — for the ARD kernel ([`Gp::try_new_with_map`]), the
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

#[cfg(test)]
mod tests {
    use super::{Gp, GpKernel, Standardized};
    use crate::gp::Matern52;
    use atune_core::Error;
    use atune_core::study::Direction;

    /// A model over one-dimensional inputs `0, 1, 2, …` with these
    /// standardized `targets`, the first `observed` of them real.
    fn model(targets: &[f64], observed: usize) -> Gp {
        let inputs = (0..targets.len())
            .map(|index| vec![f64::from(u8::try_from(index).unwrap())])
            .collect();
        let kernel = GpKernel::Iso(Matern52::new(1.0, 1.0));
        Gp::try_new_with_gp_kernel(inputs, targets.to_vec(), kernel, 1e-6, 0.0, 1.0, observed)
            .unwrap()
    }

    #[test]
    fn the_heuristic_lengthscale_is_the_median_distance_above_the_floor() {
        let spread = [vec![0.0], vec![1.0], vec![3.0]];
        assert_eq!(
            super::heuristic_lengthscale(&spread).to_bits(),
            2.0_f64.to_bits()
        );
        let at_floor = [vec![0.0], vec![super::LENGTHSCALE_FLOOR]];
        let coincident = [vec![0.5], vec![0.5]];
        let unbounded = [vec![f64::MAX], vec![-f64::MAX]];
        for degenerate in [&at_floor[..], &coincident[..], &unbounded[..], &spread[..1]] {
            assert_eq!(
                super::heuristic_lengthscale(degenerate).to_bits(),
                super::DEFAULT_LENGTHSCALE.to_bits(),
                "{degenerate:?}"
            );
        }
    }

    #[test]
    fn the_best_input_follows_the_direction() {
        let gp = model(&[0.5, -1.0, 2.0], 3);
        assert_eq!(gp.best_input(Direction::Minimize), Some(vec![1.0]));
        assert_eq!(gp.best_input(Direction::Maximize), Some(vec![2.0]));
    }

    #[test]
    fn the_first_of_tied_best_targets_is_the_best_input() {
        let gp = model(&[1.0, 1.0, 1.0], 3);
        assert_eq!(gp.best_input(Direction::Minimize), Some(vec![0.0]));
        assert_eq!(gp.best_input(Direction::Maximize), Some(vec![0.0]));
    }

    #[test]
    fn a_fantasy_is_never_the_best_input() {
        let gp = model(&[0.5, 0.0, -9.0, 9.0], 2);
        assert_eq!(gp.best_input(Direction::Minimize), Some(vec![1.0]));
        assert_eq!(gp.best_input(Direction::Maximize), Some(vec![0.0]));
    }

    #[test]
    fn a_model_without_real_observations_has_no_best_input() {
        let gp = model(&[0.5], 0);
        assert_eq!(gp.best_input(Direction::Minimize), None);
    }

    #[test]
    fn a_finite_frame_over_finite_targets_is_accepted() {
        assert!(super::finite_targets_frame(&[0.0, 1.0], 3.0, 2.0));
    }

    #[test]
    fn a_frame_with_a_non_finite_part_is_refused() {
        let refused: [(&[f64], f64, f64); 4] = [
            (&[0.0, f64::NAN], 3.0, 2.0),
            (&[0.0], f64::INFINITY, 2.0),
            (&[0.0], 3.0, f64::NAN),
            // The spread is finite; its square is not.
            (&[0.0], 3.0, 1e200),
        ];
        for (targets, mean, spread) in refused {
            assert!(
                !super::finite_targets_frame(targets, mean, spread),
                "targets {targets:?}, mean {mean}, spread {spread}"
            );
        }
    }

    #[test]
    fn a_model_whose_posterior_variance_could_overflow_is_refused() {
        let kernel = GpKernel::Iso(Matern52::new(1.0, 1e200));
        let refused =
            Gp::try_new_with_gp_kernel(vec![vec![0.0]], vec![0.0], kernel, 1e-6, 0.0, 1e100, 1)
                .unwrap_err();
        assert!(
            matches!(&refused, Error::Sampler(message) if message == "gp targets or inverse scaling are not finite"),
            "{refused:?}"
        );
    }

    #[test]
    fn ordinary_targets_standardize_directly() {
        assert_eq!(
            super::standardize_labeled(&[1.0, 3.0], "gp").unwrap(),
            Standardized {
                mean: 2.0,
                std: 1.0,
                values: vec![-1.0, 1.0],
            }
        );
        assert_eq!(
            super::standardize_directly(&[5.0, 5.0]),
            Some(Standardized {
                mean: 5.0,
                std: 1.0,
                values: vec![0.0, 0.0],
            }),
            "a flat spread only centers"
        );
        assert_eq!(
            super::standardize_directly(&[0.0, 2e-12]).map(|flat| flat.std),
            Some(1.0),
            "a spread at the floor counts as flat"
        );
        assert_eq!(
            super::standardize_directly(&[0.0, 4e-12]).map(|spread| spread.std),
            Some(2e-12),
            "a spread above the floor is kept"
        );
    }

    #[test]
    fn overflowing_or_non_finite_targets_leave_the_direct_path() {
        assert_eq!(super::standardize_directly(&[1e308, 1e308]), None, "mean");
        assert_eq!(
            super::standardize_directly(&[-1e200, 1e200]),
            None,
            "variance"
        );
        assert_eq!(super::standardize_directly(&[f64::NAN, 1.0]), None, "NaN");
    }

    #[test]
    fn non_finite_targets_are_refused_under_the_callers_label() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = super::standardize_labeled(&[1.0, bad], "caller").unwrap_err();
            assert!(
                matches!(&error, Error::Sampler(message)
                    if message == "caller targets must be finite to standardize"),
                "{bad}: {error}"
            );
        }
    }

    #[test]
    fn the_scaled_frame_matches_the_direct_one_where_both_apply() {
        for targets in [[2.0, 4.0], [-4.0, -8.0]] {
            assert_eq!(
                super::standardize_scaled(&targets, "gp").unwrap(),
                super::standardize_directly(&targets).unwrap(),
                "{targets:?}"
            );
        }
        assert_eq!(
            super::standardize_scaled(&[-4.0, -8.0], "gp").unwrap(),
            Standardized {
                mean: -6.0,
                std: 2.0,
                values: vec![1.0, -1.0],
            },
            "the scale is the largest magnitude, not the largest value"
        );
    }

    #[test]
    fn the_scaled_frame_keeps_flat_and_zero_targets_centered() {
        assert_eq!(
            super::standardize_scaled(&[0.0, 0.0], "gp").unwrap(),
            Standardized {
                mean: 0.0,
                std: 1.0,
                values: vec![0.0, 0.0],
            }
        );
        assert_eq!(
            super::standardize_labeled(&[1e308, 1e308], "gp").unwrap(),
            Standardized {
                mean: 1e308,
                std: 1.0,
                values: vec![0.0, 0.0],
            }
        );
        assert_eq!(
            super::standardize_scaled(&[0.0, 2e-12], "gp")
                .unwrap()
                .std
                .to_bits(),
            1.0_f64.to_bits(),
            "a spread at the floor counts as flat"
        );
        assert_eq!(
            super::standardize_scaled(&[0.0, 4e-12], "gp")
                .unwrap()
                .std
                .to_bits(),
            2e-12_f64.to_bits(),
            "a spread above the floor is kept"
        );
    }

    #[test]
    fn an_unrepresentable_variance_is_refused_under_the_callers_label() {
        let error = super::standardize_labeled(&[-1e308, 1e308], "caller").unwrap_err();
        assert!(
            matches!(&error, Error::Sampler(message)
                if message == "caller target variance cannot be represented"),
            "{error}"
        );
        let largest = super::standardize_scaled(&[-1e154, 1e154], "gp").unwrap();
        assert_eq!(
            largest.std.to_bits(),
            1e154_f64.to_bits(),
            "a squared spread of 1e308 still fits"
        );
    }
}
