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
pub(super) fn median_pairwise_distance(inputs: &[Vec<f64>]) -> Option<f64> {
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

/// Standardizes `targets` to zero mean and unit variance, returning
/// `(mean, std, standardized)`.
///
/// This is the exact transform [`Gp::try_new`] and [`Gp::try_new_with_mle`] share; see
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
/// to [`DEFAULT_LENGTHSCALE`]. Shared by [`Gp::try_new`] and [`Gp::try_new_with_mle`] so the
/// MLE's heuristic multi-start matches [`Gp::try_new`] exactly.
pub(super) fn heuristic_lengthscale(inputs: &[Vec<f64>]) -> f64 {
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

/// A fitted Gaussian process over the unit hypercube: a posterior mean and
/// variance at any point, and the logEI acquisition over it.
///
/// This is the model behind [`GpEi`](super::GpEi), exposed so the posterior can be inspected
/// and pinned by an exact golden ([`Gp::try_new_with_hyperparameters`]) and so the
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
        let (mean, std, standardized) = standardize(targets)?;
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
        let (mean, std, standardized) = standardize(targets)?;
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
    /// This is the "bypass the median heuristic" entry the exact posterior
    /// golden pins, and the seam the MLE-fitted hyperparameters plug into.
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
    /// let gp = Gp::try_new_with_map(&inputs, &targets, &[], true)?;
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
        let (mean, std, standardized) = standardize(targets)?;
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
            targets.push(self.posterior_standardized(x).0);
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
        let (mean, variance) = self.posterior_standardized(x);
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
    pub fn posterior(&self, x: &[f64]) -> Posterior {
        let (mean, variance) = self.posterior_standardized(x);
        Posterior {
            mean: mean.mul_add(self.target_std, self.target_mean),
            variance: variance * self.target_std * self.target_std,
        }
    }

    /// The posterior mean and variance in **standardized** space (zero-mean,
    /// unit-variance targets) — the space the acquisition works in.
    pub(super) fn posterior_standardized(&self, x: &[f64]) -> (f64, f64) {
        let cross: Vec<f64> = self
            .inputs
            .iter()
            .map(|xi| self.kernel.eval(x, xi))
            .collect();
        let mean = linalg::dot(&cross, &self.alpha);
        let whitened = self.chol.solve_lower(&cross);
        let variance = (self.kernel.signal_variance() - linalg::dot(&whitened, &whitened)).max(0.0);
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
    pub(super) fn log_ei_with_best(&self, x: &[f64], direction: Direction, best: f64) -> f64 {
        let (mean, variance) = self.posterior_standardized(x);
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
        let mut best: Option<(usize, f64)> = None;
        let observed_targets_with_indices = self.targets.iter().take(self.observed).enumerate();
        for (index, &target) in observed_targets_with_indices {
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
