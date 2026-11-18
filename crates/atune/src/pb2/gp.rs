//! The bespoke **time-varying Gaussian process** PB2 fits over `(t, θ) → y`
//! observations.
//!
//! [`GpEi`](crate::gp::GpEi)'s [`Gp`](crate::gp::Gp) is hard-wired to a stationary
//! Matérn kernel and cannot express the temporal forgetting factor PB2 needs, so
//! PB2 carries its own GP here. It is otherwise the same machinery — assemble
//! `K + σ_n²·I`, factor it with the reused [`faer` Cholesky](crate::gp::Gp)
//! (`Par::Seq`, deterministic), solve for
//! `α = K⁻¹y`, and answer a posterior mean and variance at a query `(t*, θ)` —
//! but over the augmented input `(t, θ)` and through the [`TvKernel`].
//!
//! # What `t`, `θ` and `y` are, and the fit
//!
//! `θ` is a point of the `[0, 1]^d` unit hypercube (a trial's scalar
//! hyperparameters, [`Distribution::to_unit`](atune_core::space::Distribution::to_unit)-encoded);
//! `t` is the (normalized) training time; `y` is the per-unit-time **improvement**
//! the observation earned — exactly PB2's `df['y'] = Δreward / Δt` (`pb2.py`
//! `explore`). The scheduler assembles those triples from the population's
//! learning curves ([`Pb2`](super::Pb2)); this module only fits and predicts.
//!
//! Two constructors:
//!
//! - [`TvGp::try_new_with_hyperparameters`] — explicit `(ε, ℓ, σ_f², σ_n²)` and **no**
//!   standardization (targets used verbatim). This is the seam the exact
//!   goldens pin.
//! - [`TvGp::try_new`] — the deterministic heuristic fit the scheduler uses:
//!   standardize `y` to zero mean / unit variance, take `ℓ` as the **median
//!   pairwise distance** of the `θ` (the same median heuristic
//!   [`Gp::try_new`](crate::gp::Gp) uses), fix `σ_f² = 1` and `σ_n² = 1e-6`, and
//!   choose the forgetting rate `ε` from a fixed grid by **maximizing the log
//!   marginal likelihood** — the deterministic stand-in for PB2's
//!   `m.optimize()` (which fits `ε` by marginal likelihood too), with no ambient
//!   entropy and no seed.
// Design provenance: the determinism contract — `docs/concepts/determinism.md`;
// the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

use super::kernel::{MAX_EPSILON, TvKernel};
use crate::gp::linalg::Cholesky;
use crate::gp::{self, HALF_LN_2PI, Posterior, linalg};
use atune_core::error::{Error, Result};

/// The signal variance `σ_f²` after standardization (unit-variance targets).
const SIGNAL_VARIANCE: f64 = 1.0;

/// The observation noise `σ_n²` as a fraction of `σ_f²` — a small fixed jitter,
/// matching [`Gp`](crate::gp::Gp)'s `NOISE_FRACTION`.
const NOISE_VARIANCE: f64 = 1e-6;

/// The lengthscale used when the median heuristic is degenerate (a single point,
/// or all `θ` coincident).
const DEFAULT_LENGTHSCALE: f64 = 1.0;

/// The smallest lengthscale the median heuristic may return before falling back
/// to [`DEFAULT_LENGTHSCALE`].
const LENGTHSCALE_FLOOR: f64 = 1e-6;

/// The `ε` grid the heuristic fit maximizes the log marginal likelihood over.
///
/// Six equally-spaced points spanning <code>[0, [MAX_EPSILON]]</code> (PB2 caps `ε` at
/// `0.5`). A grid keeps the fit closed-form and deterministic — no optimizer, no
/// seed — which is the property the whole determinism story rests on.
const EPSILON_GRID: [f64; 6] = [0.0, 0.1, 0.2, 0.3, 0.4, MAX_EPSILON];

/// The `σ_n²` grid [`TvGp::try_new_with_noise`] searches jointly with [`EPSILON_GRID`],
/// as fractions of the unit (standardized) signal variance: from PB2's jitter to
/// a signal-to-noise ratio of one.
const NOISE_GRID: [f64; 6] = [NOISE_VARIANCE, 1e-3, 1e-2, 0.1, 0.3, 1.0];

/// Standardizes `targets` to zero mean and unit variance, returning
/// `(mean, std, standardized)`; a flat spread falls back to `std = 1`, while
/// overflowing finite inputs use a scaled frame or fail if the result is not
/// representable. The same transform [`Gp`](crate::gp::Gp) uses, with
/// `pb2 tv-gp` naming this caller in its errors.
fn standardize(targets: &[f64]) -> Result<(f64, f64, Vec<f64>)> {
    gp::standardize_labeled(targets, "pb2 tv-gp")
}

/// The median-heuristic lengthscale over the `θ` (spatial) inputs, with the
/// degenerate case falling back to [`DEFAULT_LENGTHSCALE`].
fn heuristic_lengthscale(thetas: &[Vec<f64>]) -> f64 {
    let n = thetas.len();
    if n < 2 {
        return DEFAULT_LENGTHSCALE;
    }
    let mut distances = Vec::with_capacity(n.saturating_mul(n.saturating_sub(1)) / 2);
    for (i, xi) in thetas.iter().enumerate() {
        for xj in thetas.iter().skip(i + 1) {
            distances.push(gp::euclidean_distance(xi, xj));
        }
    }
    if distances.is_empty() {
        return DEFAULT_LENGTHSCALE;
    }
    distances.sort_by(f64::total_cmp);
    let mid = distances.len() / 2;
    let median = if distances.len() % 2 == 1 {
        distances.get(mid).copied().unwrap_or(DEFAULT_LENGTHSCALE)
    } else {
        let lower = distances.get(mid.saturating_sub(1)).copied();
        let upper = distances.get(mid).copied();
        match (lower, upper) {
            (Some(a), Some(b)) => f64::midpoint(a, b),
            _ => DEFAULT_LENGTHSCALE,
        }
    };
    if median.is_finite() && median > LENGTHSCALE_FLOOR {
        median
    } else {
        DEFAULT_LENGTHSCALE
    }
}

/// Refuses training rows of unequal width.
///
/// The TV kernel compares two `θ` coordinate by coordinate and is only
/// meaningful between rows of one width (see [`TvKernel::eval`]); a ragged row
/// would silently be compared on the shorter prefix. Every row must match the
/// first row's width, which is then the width every query must have.
fn ensure_rectangular(thetas: &[Vec<f64>]) -> Result<()> {
    let Some(width) = thetas.first().map(Vec::len) else {
        return Ok(());
    };
    match thetas.iter().position(|theta| theta.len() != width) {
        None => Ok(()),
        Some(row) => Err(Error::Sampler(format!(
            "pb2 tv-gp theta rows disagree in width: row 0 has {width} coordinate(s), row {row} \
             has {}",
            thetas.get(row).map_or(0, Vec::len)
        ))),
    }
}

/// A fitted time-varying Gaussian process over augmented `(t, θ)` inputs.
///
/// Construct with [`TvGp::try_new_with_hyperparameters`] (explicit hyperparameters, no
/// standardization — the golden seam) or [`TvGp::try_new`] (the scheduler's
/// deterministic heuristic fit). See the [module documentation](self).
#[derive(Debug)]
pub struct TvGp {
    /// The training times (normalized), one per observation.
    times: Vec<f64>,
    /// The training `θ` inputs (unit space), one per observation.
    thetas: Vec<Vec<f64>>,
    /// The **standardized** training targets actually fed to the GP.
    std_targets: Vec<f64>,
    /// The time-varying kernel with its fixed hyperparameters.
    kernel: TvKernel,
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
}

impl TvGp {
    /// Fits a TV-GP with **explicit** hyperparameters and **no** standardization —
    /// the targets are used verbatim, so the posterior is returned in the same
    /// units. The seam the exact goldens pin.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the inputs are empty, disagree in length, carry
    /// `θ` rows of unequal width (checked before any kernel work), or the
    /// covariance cannot be made positive definite even after the jitter
    /// escalation.
    pub fn try_new_with_hyperparameters(
        times: &[f64],
        thetas: &[Vec<f64>],
        targets: &[f64],
        epsilon: f64,
        lengthscale: f64,
        signal_variance: f64,
        noise_variance: f64,
    ) -> Result<Self> {
        Self::try_new_with_kernel(
            times.to_vec(),
            thetas.to_vec(),
            targets.to_vec(),
            TvKernel::new(epsilon, lengthscale, signal_variance),
            noise_variance,
            0.0,
            1.0,
        )
    }

    /// Fits a TV-GP with the deterministic **heuristic** hyperparameters:
    /// standardized targets, a median-heuristic spatial lengthscale, `σ_f² = 1`,
    /// `σ_n² = 1e-6`, and the forgetting rate `ε` chosen from the `EPSILON_GRID` by
    /// maximizing the log marginal likelihood. Fully deterministic — no optimizer,
    /// no seed (see the [module documentation](self)).
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the inputs are empty, disagree in length, carry
    /// `θ` rows of unequal width (checked before any kernel work), or the
    /// covariance is non-PD for **every** grid `ε` even after jitter.
    pub fn try_new(times: &[f64], thetas: &[Vec<f64>], targets: &[f64]) -> Result<Self> {
        if targets.is_empty() {
            return Err(Error::Sampler("pb2 tv-gp fit needs an observation".into()));
        }
        ensure_rectangular(thetas)?;
        let (mean, std, standardized) = standardize(targets)?;
        let lengthscale = heuristic_lengthscale(thetas);
        let epsilon = Self::select_epsilon(times, thetas, &standardized, lengthscale);
        Self::try_new_with_kernel(
            times.to_vec(),
            thetas.to_vec(),
            standardized,
            TvKernel::new(epsilon, lengthscale, SIGNAL_VARIANCE),
            NOISE_VARIANCE,
            mean,
            std,
        )
    }

    /// Fits a TV-GP like [`TvGp::try_new`], but also estimates the observation
    /// noise: `(ε, σ_n²)` jointly maximize the log marginal likelihood over the
    /// `ε` grid × a fixed noise grid (fractions of the unit signal variance).
    ///
    /// RL improvement signals are noisy; with the fixed `1e-6` jitter of
    /// [`TvGp::try_new`] the GP interpolates noise and the UCB chases it. This
    /// constructor leaves [`TvGp::try_new`] (and so [`Pb2`](super::Pb2)'s seeded
    /// output) unchanged. Fully deterministic: grids, no optimizer, no seed.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] when the inputs are empty, disagree in length, carry
    /// `θ` rows of unequal width (checked before any kernel work), or the
    /// covariance is non-PD for every grid point even after jitter.
    pub fn try_new_with_noise(times: &[f64], thetas: &[Vec<f64>], targets: &[f64]) -> Result<Self> {
        if targets.is_empty() {
            return Err(Error::Sampler("pb2 tv-gp fit needs an observation".into()));
        }
        ensure_rectangular(thetas)?;
        let (mean, std, standardized) = standardize(targets)?;
        let lengthscale = heuristic_lengthscale(thetas);
        let mut best = (0.0, NOISE_VARIANCE, f64::NEG_INFINITY);
        for &noise in &NOISE_GRID {
            for &epsilon in &EPSILON_GRID {
                let kernel = TvKernel::new(epsilon, lengthscale, SIGNAL_VARIANCE);
                if let Some(lml) =
                    log_marginal_likelihood(times, thetas, &standardized, &kernel, noise)
                    && lml > best.2
                {
                    best = (epsilon, noise, lml);
                }
            }
        }
        Self::try_new_with_kernel(
            times.to_vec(),
            thetas.to_vec(),
            standardized,
            TvKernel::new(best.0, lengthscale, SIGNAL_VARIANCE),
            best.1,
            mean,
            std,
        )
    }

    /// The fitted observation noise `σ_n²` (standardized units for the
    /// heuristic fits).
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// The grid `ε` that maximizes the log marginal likelihood of the
    /// (already-standardized) data, or `0.0` (a stationary kernel) if none can be
    /// evaluated — the deterministic stand-in for PB2's marginal-likelihood
    /// `ε` fit.
    fn select_epsilon(
        times: &[f64],
        thetas: &[Vec<f64>],
        std_targets: &[f64],
        lengthscale: f64,
    ) -> f64 {
        let mut best = (0.0, f64::NEG_INFINITY);
        for &epsilon in &EPSILON_GRID {
            let kernel = TvKernel::new(epsilon, lengthscale, SIGNAL_VARIANCE);
            if let Some(lml) =
                log_marginal_likelihood(times, thetas, std_targets, &kernel, NOISE_VARIANCE)
                && lml > best.1
            {
                best = (epsilon, lml);
            }
        }
        best.0
    }

    /// The shared construction: assemble `K`, factor it, solve for `α`.
    fn try_new_with_kernel(
        times: Vec<f64>,
        thetas: Vec<Vec<f64>>,
        std_targets: Vec<f64>,
        kernel: TvKernel,
        noise_variance: f64,
        target_mean: f64,
        target_std: f64,
    ) -> Result<Self> {
        let n = times.len();
        if n == 0 {
            return Err(Error::Sampler(
                "pb2 tv-gp needs at least one training point".into(),
            ));
        }
        if thetas.len() != n || std_targets.len() != n {
            return Err(Error::Sampler(
                "pb2 tv-gp times, thetas and targets disagree in length".into(),
            ));
        }
        ensure_rectangular(&thetas)?;
        if std_targets.iter().any(|target| !target.is_finite())
            || !target_mean.is_finite()
            || !target_std.is_finite()
            || !(target_std * target_std).is_finite()
        {
            return Err(Error::Sampler(
                "pb2 tv-gp targets or inverse scaling are not finite".into(),
            ));
        }
        let covariance = covariance_matrix(&times, &thetas, &kernel, noise_variance);
        let chol = Cholesky::factor(&covariance, n, 0.0).ok_or_else(|| {
            Error::Sampler("pb2 tv-gp covariance is not positive definite even after jitter".into())
        })?;
        let alpha = chol.solve(&std_targets);
        if alpha.iter().any(|weight| !weight.is_finite()) {
            return Err(Error::Sampler(
                "pb2 tv-gp posterior weights are not finite".into(),
            ));
        }
        Ok(Self {
            times,
            thetas,
            std_targets,
            kernel,
            noise_variance,
            chol,
            alpha,
            target_mean,
            target_std,
        })
    }

    /// A sibling TV-GP that adds `pending` `θ` observations **at the query time**
    /// `query_time`, with a standardized target of `0` each — PB2's pending-point
    /// handling (`pb2.py`: `m1` pads the already-chosen batch points with
    /// `ypad = zeros` and predicts *variance* from it). It reuses this GP's fitted
    /// hyperparameters, so only the **variance** it reports is affected (the extra
    /// points shrink it near an already-chosen `θ`, repelling a duplicate
    /// suggestion).
    ///
    /// Returns `None` when `pending` is empty (the caller should use this GP itself
    /// for the variance) **or** the padded covariance cannot be factored — both
    /// resolve to "use the pending-free variance", so the caller need not
    /// distinguish them.
    #[must_use]
    pub fn with_pending(&self, query_time: f64, pending: &[Vec<f64>]) -> Option<Self> {
        if pending.is_empty() {
            return None;
        }
        let mut times = self.times.clone();
        let mut thetas = self.thetas.clone();
        let mut std_targets = self.std_targets.clone();
        for theta in pending {
            times.push(query_time);
            thetas.push(theta.clone());
            std_targets.push(0.0);
        }
        Self::try_new_with_kernel(
            times,
            thetas,
            std_targets,
            self.kernel,
            self.noise_variance,
            self.target_mean,
            self.target_std,
        )
        .ok()
    }

    /// The posterior mean and variance at `(t, theta)` in the objective's own
    /// units (the standardization is undone).
    #[must_use]
    pub fn posterior(&self, t: f64, theta: &[f64]) -> Posterior {
        let Posterior { mean, variance } = self.posterior_standardized(t, theta);
        Posterior {
            mean: mean.mul_add(self.target_std, self.target_mean),
            variance: variance * self.target_std * self.target_std,
        }
    }

    /// The posterior mean and variance in **standardized** space — the space the
    /// UCB acquisition works in.
    ///
    /// `theta` must have the training rows' width (the constructors refuse
    /// ragged rows, so there is exactly one). A query of any other width has no
    /// posterior: both moments are `NaN` in every build, so it can never pass
    /// for a prediction.
    #[must_use]
    pub fn posterior_standardized(&self, t: f64, theta: &[f64]) -> Posterior {
        self.cross_covariance(t, theta).map_or(
            Posterior {
                mean: f64::NAN,
                variance: f64::NAN,
            },
            |cross| Posterior {
                mean: self.mean_from(&cross),
                variance: self.variance_from(&cross),
            },
        )
    }

    /// The kernel row between `(t, theta)` and every training input, or `None`
    /// for a query of the wrong width (whose moments are `NaN`).
    fn cross_covariance(&self, t: f64, theta: &[f64]) -> Option<Vec<f64>> {
        if self
            .thetas
            .first()
            .is_some_and(|row| row.len() != theta.len())
        {
            return None;
        }
        Some(
            self.times
                .iter()
                .zip(self.thetas.iter())
                .map(|(&ti, thi)| self.kernel.eval(t, theta, ti, thi))
                .collect(),
        )
    }

    /// The standardized posterior mean from a [cross-covariance row](Self::cross_covariance).
    fn mean_from(&self, cross: &[f64]) -> f64 {
        linalg::dot(cross, &self.alpha)
    }

    /// The standardized posterior variance from a
    /// [cross-covariance row](Self::cross_covariance): the one triangular
    /// solve, which a mean-only query skips.
    fn variance_from(&self, cross: &[f64]) -> f64 {
        let whitened = self.chol.solve_lower(cross);
        (self.kernel.signal_variance() - linalg::dot(&whitened, &whitened)).max(0.0)
    }

    /// The **GP-UCB** acquisition `μ(t, θ) + β·σ(t, θ)` in standardized space,
    /// using `variance`'s model for the variance (PB2's `m1`) — pass `self` for
    /// the pending-free case.
    ///
    /// `β` weights exploration: PB2 uses the TV-GP-UCB schedule `β_t =
    /// √(c₁·ln(c₂·N))`; this takes an already-computed `β` so the caller owns that
    /// policy. The standardized frame is monotone in the objective's units
    /// (`σ > 0`), so the `argmax` over `θ` is identical either way.
    #[must_use]
    pub fn ucb(&self, variance_model: &Self, t: f64, theta: &[f64], beta: f64) -> f64 {
        // Each model contributes only the moment it is used for, so the mean
        // model skips its variance solve. Bit-identical to reading both
        // moments from `posterior_standardized`.
        let mean = self
            .cross_covariance(t, theta)
            .map_or(f64::NAN, |cross| self.mean_from(&cross));
        let variance = variance_model
            .cross_covariance(t, theta)
            .map_or(f64::NAN, |cross| variance_model.variance_from(&cross));
        beta.mul_add(variance.max(0.0).sqrt(), mean)
    }

    /// The number of training observations.
    #[must_use]
    pub fn n_train(&self) -> usize {
        self.times.len()
    }

    /// The fitted forgetting rate `ε`.
    #[must_use]
    pub const fn epsilon(&self) -> f64 {
        self.kernel.epsilon()
    }

    /// The fitted spatial lengthscale `ℓ`.
    #[must_use]
    pub const fn lengthscale(&self) -> f64 {
        self.kernel.lengthscale()
    }
}

/// The row-major `n × n` covariance `K = k(X, X) + σ_n²·I` for the TV kernel over
/// the augmented `(times, thetas)` inputs.
fn covariance_matrix(
    times: &[f64],
    thetas: &[Vec<f64>],
    kernel: &TvKernel,
    noise_variance: f64,
) -> Vec<f64> {
    let n = times.len();
    let mut covariance = vec![0.0; n.saturating_mul(n)];
    for i in 0..n {
        for j in 0..n {
            let (Some(&ti), Some(thi), Some(&tj), Some(thj)) =
                (times.get(i), thetas.get(i), times.get(j), thetas.get(j))
            else {
                continue;
            };
            let mut entry = kernel.eval(ti, thi, tj, thj);
            if i == j {
                entry += noise_variance;
            }
            if let Some(slot) = covariance.get_mut(i * n + j) {
                *slot = entry;
            }
        }
    }
    covariance
}

/// The log marginal likelihood `−½·yᵀK⁻¹y − ½·ln|K| − (n/2)·ln(2π)` of the
/// standardized `targets` under the TV kernel; `None` when `K` is non-factorable.
///
/// The same closed form [`mle`](crate::gp) uses for the stationary GP, over the
/// TV kernel — the objective the [`EPSILON_GRID`] search maximizes.
fn log_marginal_likelihood(
    times: &[f64],
    thetas: &[Vec<f64>],
    targets: &[f64],
    kernel: &TvKernel,
    noise_variance: f64,
) -> Option<f64> {
    let n = targets.len();
    if n == 0 || times.len() != n || thetas.len() != n {
        return None;
    }
    let covariance = covariance_matrix(times, thetas, kernel, noise_variance);
    let chol = Cholesky::factor(&covariance, n, 0.0)?;
    let alpha = chol.solve(targets);
    let quad = linalg::dot(targets, &alpha);
    let logdet = chol.log_det();
    Some(0.5f64.mul_add(-quad, -0.5 * logdet) - linalg::count_as_f64(n) * HALF_LN_2PI)
}

#[cfg(test)]
#[expect(
    clippy::excessive_precision,
    reason = "tests pin full-precision reference constants"
)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{Posterior, TvGp};
    use crate::gp;
    use std::f64::consts;

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol + tol * want.abs(),
            "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e}",
            (got - want).abs()
        );
    }

    /// `fit_noisy` estimates a large noise for structureless targets and a small
    /// one for a smooth function, and leaves `fit`'s fixed jitter untouched.
    #[test]
    fn fit_noisy_separates_noise_from_signal() {
        let n: u32 = 24;
        let thetas: Vec<Vec<f64>> = (0..n)
            .map(|i| vec![f64::from(i) / f64::from(n - 1)])
            .collect();
        let times = vec![0.0; thetas.len()];
        // A deterministic pseudo-random sequence: no relation to θ.
        let noise: Vec<f64> = (0..n)
            .map(|i| (f64::from(i * 7919 % 101) / 101.0) - 0.5)
            .collect();
        let smooth: Vec<f64> = thetas.iter().map(|t| (3.0 * t[0]).sin()).collect();
        let noisy_fit = TvGp::try_new_with_noise(&times, &thetas, &noise).unwrap();
        let smooth_fit = TvGp::try_new_with_noise(&times, &thetas, &smooth).unwrap();
        assert!(
            noisy_fit.noise_variance() >= 0.1,
            "{}",
            noisy_fit.noise_variance()
        );
        assert!(
            smooth_fit.noise_variance() <= 1e-2,
            "{}",
            smooth_fit.noise_variance()
        );
        assert_eq!(
            TvGp::try_new(&times, &thetas, &noise)
                .unwrap()
                .noise_variance(),
            1e-6
        );
    }

    /// THE `fit_noisy` GRID ORACLE: the selected `(ε, σ_n²)` is the argmax of an
    /// INDEPENDENT log marginal likelihood over the full 6 × 6 grid (own
    /// kernel, own Cholesky, median lengthscale 0.35 computed by hand), and
    /// the fitted posterior is the explicit GP at that choice. An independent
    /// Python oracle (review, 2026-10-10) selects (0.5, 0.3), LML ≈ −7.46185.
    #[test]
    fn fit_noisy_matches_an_independent_grid_oracle() {
        let times: [f64; 5] = [0.0, 1.0, 2.0, 3.0, 4.0];
        let thetas: [Vec<f64>; 5] = [vec![0.1], vec![0.4], vec![0.5], vec![0.9], vec![0.3]];
        let targets = [1.0, 0.2, -0.4, 0.8, 0.1];
        let mean = targets.iter().sum::<f64>() / 5.0;
        let std = (targets.iter().map(|y| (y - mean) * (y - mean)).sum::<f64>() / 5.0).sqrt();
        let y: Vec<f64> = targets.iter().map(|v| (v - mean) / std).collect();
        let lengthscale = 0.35;
        let kernel = |i: usize, j: usize, eps: f64| {
            let r = (thetas[i][0] - thetas[j][0]).abs();
            let a = 5.0_f64.sqrt() * r / lengthscale;
            let spatial = (1.0 + a + 5.0 * r * r / (3.0 * lengthscale * lengthscale)) * (-a).exp();
            (1.0 - eps).powf((times[i] - times[j]).abs() / 2.0) * spatial
        };
        let lml = |eps: f64, noise: f64| {
            let n = 5;
            let mut l = [[0.0_f64; 5]; 5];
            for i in 0..n {
                for j in 0..=i {
                    let dot: f64 = l[i][..j].iter().zip(&l[j][..j]).map(|(a, b)| a * b).sum();
                    let sum = kernel(i, j, eps) + (if i == j { noise } else { 0.0 }) - dot;
                    l[i][j] = if i == j { sum.sqrt() } else { sum / l[j][j] };
                }
            }
            let mut z = [0.0_f64; 5];
            for i in 0..n {
                let dot: f64 = l[i][..i].iter().zip(&z[..i]).map(|(a, b)| a * b).sum();
                z[i] = (y[i] - dot) / l[i][i];
            }
            let quad: f64 = z.iter().map(|v| v * v).sum();
            let logdet: f64 = (0..n).map(|i| 2.0 * l[i][i].ln()).sum();
            -0.5 * quad - 0.5 * logdet - 2.5 * (2.0 * consts::PI).ln()
        };
        let mut best = (0.0, 0.0, f64::NEG_INFINITY);
        for noise in [1e-6, 1e-3, 1e-2, 0.1, 0.3, 1.0] {
            for eps in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5] {
                let value = lml(eps, noise);
                if value > best.2 {
                    best = (eps, noise, value);
                }
            }
        }
        assert_eq!((best.0, best.1), (0.5, 0.3), "independent oracle choice");
        close(best.2, -7.461_850_452_1, 1e-9, "oracle LML");
        let fit = TvGp::try_new_with_noise(&times, &thetas, &targets).unwrap();
        close(fit.lengthscale(), lengthscale, 1e-12, "median lengthscale");
        assert_eq!((fit.epsilon(), fit.noise_variance()), (best.0, best.1));
        let standardized: Vec<f64> = targets.iter().map(|y| (y - mean) / std).collect();
        let explicit = TvGp::try_new_with_hyperparameters(
            &times,
            &thetas,
            &standardized,
            fit.epsilon(),
            fit.lengthscale(),
            1.0,
            fit.noise_variance(),
        )
        .unwrap();
        for (t, theta) in [(2.5, 0.6), (5.0, 0.2)] {
            let Posterior {
                mean: m_fit,
                variance: v_fit,
            } = fit.posterior_standardized(t, &[theta]);
            let Posterior {
                mean: m_exp,
                variance: v_exp,
            } = explicit.posterior_standardized(t, &[theta]);
            close(m_fit, m_exp, 1e-12, "mean");
            close(v_fit, v_exp, 1e-12, "variance");
        }
    }

    /// The three golden training points shared by the posterior/UCB goldens.
    fn golden_gp() -> TvGp {
        // (t, θ, y): (0,[0.2],1.0), (1,[0.8],-0.5), (2,[0.5],0.3); ε=0.2, ℓ=0.4,
        // σ_f²=1.0, σ_n²=1e-6. Explicit hyperparameters, no standardization.
        TvGp::try_new_with_hyperparameters(
            &[0.0, 1.0, 2.0],
            &[vec![0.2], vec![0.8], vec![0.5]],
            &[1.0, -0.5, 0.3],
            0.2,
            0.4,
            1.0,
            1e-6,
        )
        .unwrap()
    }

    /// THE TV-GP posterior GOLDEN: mean and
    /// variance at two fixed queries, against an INDEPENDENT 60-dps `mpmath`
    /// reference (Cholesky solve done in `mpmath`). A temporal-factor sign slip or
    /// a Cholesky misuse reddens this.
    #[test]
    fn tv_gp_posterior_matches_the_independent_oracle() {
        let gp = golden_gp();

        // Query exactly on a training point (t=2, θ=0.5): mean recovers y₂=0.3 and
        // variance collapses to ≈ σ_n². mpmath: 0.2999997139257536656,
        // 9.9999789200134233119e-7.
        let Posterior {
            mean,
            variance: var,
        } = gp.posterior(2.0, &[0.5]);
        close(
            mean,
            0.299_999_713_925_753_665_6,
            1e-9,
            "posterior mean (on point)",
        );
        close(
            var,
            9.999_978_920_013_423_311_9e-7,
            1e-9,
            "posterior var (on point)",
        );

        // A genuine interpolation query (t=1.5, θ=0.35) — discriminating in the
        // temporal factor. mpmath: 0.65785731462410857507, 0.15029881443130252661.
        let Posterior {
            mean: mean2,
            variance: var2,
        } = gp.posterior(1.5, &[0.35]);
        close(
            mean2,
            0.657_857_314_624_108_575_07,
            1e-9,
            "posterior mean (interp)",
        );
        close(
            var2,
            0.150_298_814_431_302_526_61,
            1e-9,
            "posterior var (interp)",
        );
    }

    /// THE GP-UCB GOLDEN: `μ + β·σ` at the
    /// interpolation query with `β = 2`, against the `mpmath` reference. With
    /// `try_new_with_hyperparameters` (no standardization) the standardized UCB equals the
    /// raw one.
    #[test]
    fn tv_gp_ucb_matches_the_independent_oracle() {
        let gp = golden_gp();
        // mpmath μ+2σ at (t=1.5, θ=0.35): 1.4332251355486102558.
        let ucb = gp.ucb(&gp, 1.5, &[0.35], 2.0);
        close(ucb, 1.433_225_135_548_610_255_8, 1e-9, "ucb (interp, β=2)");

        // And at the on-point query (β=2): 0.30199971181775389701.
        close(
            gp.ucb(&gp, 2.0, &[0.5], 2.0),
            0.301_999_711_817_753_897_01,
            1e-9,
            "ucb (on point, β=2)",
        );
    }

    /// A sign flip in the temporal exponent (forgetting the *future* instead of
    /// the past, i.e. `(1-ε)^(-|Δt|/2)`) genuinely moves the interpolation
    /// posterior — the guard the golden's 1e-9 tolerance enforces. Here we prove
    /// the query is temporally sensitive at all: the same `θ` at a different `t`
    /// gives a different mean.
    #[test]
    fn the_posterior_is_time_sensitive() {
        let gp = golden_gp();
        let Posterior { mean: m_early, .. } = gp.posterior(0.5, &[0.35]);
        let Posterior { mean: m_late, .. } = gp.posterior(1.9, &[0.35]);
        assert_ne!(
            m_early, m_late,
            "a time-varying GP must give a θ a different mean at a different time"
        );
    }

    /// `with_pending` only shrinks the variance (repels a duplicate) and leaves
    /// the mean untouched — PB2's `m`/`m1` split.
    #[test]
    fn pending_points_shrink_variance_without_moving_the_mean() {
        let gp = golden_gp();
        let query_theta = [0.35];
        let Posterior {
            mean,
            variance: base_var,
        } = gp.posterior_standardized(1.5, &query_theta);

        // A pending suggestion right at the query θ, at the query time.
        let padded = gp.with_pending(1.5, &[query_theta.to_vec()]).unwrap();
        let Posterior { mean: mean_m, .. } = gp.posterior_standardized(1.5, &query_theta);
        let Posterior {
            variance: padded_var,
            ..
        } = padded.posterior_standardized(1.5, &query_theta);

        assert_eq!(mean, mean_m, "the mean model is unchanged");
        assert!(
            padded_var < base_var,
            "a pending point at the query must shrink the variance there: {padded_var} < \
             {base_var}"
        );
        // Empty pending returns `None` — the caller then uses the pending-free
        // variance (this GP itself).
        assert!(gp.with_pending(1.5, &[]).is_none());
    }

    /// The heuristic fit is deterministic and picks a grid `ε` — same data, same
    /// fit, bit-for-bit.
    #[test]
    fn the_heuristic_fit_is_deterministic() {
        let times = [0.0, 0.25, 0.5, 0.75, 1.0];
        let thetas = [vec![0.1], vec![0.3], vec![0.5], vec![0.7], vec![0.9]];
        let targets = [0.2, 0.5, 0.9, 0.6, 0.1];
        let a = TvGp::try_new(&times, &thetas, &targets).unwrap();
        let b = TvGp::try_new(&times, &thetas, &targets).unwrap();
        assert_eq!(a.epsilon(), b.epsilon());
        assert_eq!(a.lengthscale(), b.lengthscale());
        assert_eq!(
            a.posterior(0.5, &[0.5]),
            b.posterior(0.5, &[0.5]),
            "same data → identical posterior"
        );
        // ε is one of the grid points.
        assert!(super::EPSILON_GRID.contains(&a.epsilon()));
    }

    /// Finite targets with an unrepresentable squared spread must not produce an
    /// accepted TV-GP with poisoned standardized data or posterior values.
    #[test]
    fn extreme_target_spread_is_finite_or_refused() {
        let times = [0.0, 1.0];
        let thetas = [vec![0.5], vec![0.5]];
        let targets = [-1e308, 1e308];

        if let Ok(gp) = TvGp::try_new(&times, &thetas, &targets) {
            assert!(gp.std_targets.iter().all(|value| value.is_finite()));
            assert!(gp.alpha.iter().all(|value| value.is_finite()));
            let Posterior { mean, variance } = gp.posterior(0.5, &[0.5]);
            assert!(mean.is_finite(), "accepted TV-GP has finite mean: {mean}");
            assert!(
                variance.is_finite(),
                "accepted TV-GP has finite variance: {variance}"
            );
        }
    }

    /// The posterior returns to the objective's scale: scaling every target by
    /// three leaves the standardized posterior unchanged, triples the mean and
    /// multiplies the variance by nine.
    #[test]
    fn posterior_undoes_target_standardization() {
        let times = [0.0, 1.0, 2.0];
        let thetas = [vec![0.2], vec![0.5], vec![0.9]];
        let targets = [1.0, 2.0, 4.0];
        let scaled: Vec<f64> = targets.iter().map(|value| 3.0 * value).collect();
        let fit = |targets: &[f64]| {
            TvGp::try_new(&times, &thetas, targets).expect("three distinct rows fit")
        };
        let (base, tripled) = (fit(&targets), fit(&scaled));
        assert!(
            base.target_std > 1.0,
            "the targets are not already standardized"
        );
        let standardized = base.posterior_standardized(1.5, &[0.4]);
        let standardized_tripled = tripled.posterior_standardized(1.5, &[0.4]);
        assert!(
            (standardized.mean - standardized_tripled.mean).abs() < 1e-12
                && (standardized.variance - standardized_tripled.variance).abs() < 1e-12,
            "standardization removes the scale: {standardized:?} vs {standardized_tripled:?}"
        );
        let raw = base.posterior(1.5, &[0.4]);
        let raw_tripled = tripled.posterior(1.5, &[0.4]);
        assert!(
            (raw_tripled.mean - 3.0 * raw.mean).abs() < 1e-9,
            "mean scales with the targets: {raw:?} vs {raw_tripled:?}"
        );
        assert!(
            (raw_tripled.variance - 9.0 * raw.variance).abs() < 1e-9 * raw_tripled.variance,
            "variance scales with the square: {raw:?} vs {raw_tripled:?}"
        );
        assert!(
            (raw.variance - standardized.variance * base.target_std * base.target_std).abs()
                < 1e-12,
            "variance is the standardized variance times the target variance"
        );
    }

    /// Large finite constants have representable zero variance and must keep
    /// their objective scale through standardization and inverse scaling.
    #[test]
    fn large_constant_targets_remain_finite() {
        let times = [0.0, 1.0];
        let thetas = [vec![0.25], vec![0.75]];
        let targets = [1e308, 1e308];
        let gp = TvGp::try_new(&times, &thetas, &targets)
            .expect("a finite constant target has representable variance");
        let Posterior { mean, variance } = gp.posterior(0.5, &[0.5]);
        assert!(mean.is_finite(), "accepted TV-GP has finite mean: {mean}");
        assert!(
            variance.is_finite(),
            "accepted TV-GP has finite variance: {variance}"
        );
        assert_eq!(mean, 1e308, "constant objective scale is preserved");
    }

    /// Degenerate inputs are refused cleanly, never a panic.
    #[test]
    fn degenerate_inputs_are_refused() {
        let _ = TvGp::try_new(&[], &[], &[]).unwrap_err();

        let _ = TvGp::try_new_with_hyperparameters(
            &[0.0],
            &[vec![0.5]],
            &[1.0, 2.0],
            0.1,
            0.4,
            1.0,
            1e-6,
        )
        .expect_err("length mismatch is refused");
    }

    /// **Ragged `θ` rows are refused before any kernel work.** Every
    /// constructor (and the pending padding) checks each row against the first
    /// row's width; the kernel used to walk the shorter prefix of a mismatched
    /// pair and fit a silently wrong distance. Rectangular inputs fit exactly
    /// as before.
    #[test]
    fn ragged_theta_rows_are_refused() {
        let times = [0.0, 0.5, 1.0];
        let ragged = [vec![0.1, 0.2], vec![0.3], vec![0.5, 0.6]];
        let targets = [0.2, 0.5, 0.9];
        let refusals = [
            TvGp::try_new(&times, &ragged, &targets).unwrap_err(),
            TvGp::try_new_with_noise(&times, &ragged, &targets).unwrap_err(),
            TvGp::try_new_with_hyperparameters(&times, &ragged, &targets, 0.1, 0.4, 1.0, 1e-6)
                .unwrap_err(),
        ];
        for error in refusals {
            let message = error.to_string();
            assert!(
                matches!(error, atune_core::Error::Sampler(_))
                    && message.contains("row 0 has 2 coordinate(s), row 1 has 1"),
                "{message}"
            );
        }

        // The same data, rectangular, fits through every constructor (the
        // oracle goldens above pin that a well-formed fit is unchanged).
        let rectangular = [vec![0.1, 0.2], vec![0.3, 0.4], vec![0.5, 0.6]];
        let fitted = TvGp::try_new(&times, &rectangular, &targets).unwrap();
        let Posterior { mean, variance } = fitted.posterior(0.5, &[0.3, 0.4]);
        assert!(mean.is_finite() && variance.is_finite());
        TvGp::try_new_with_noise(&times, &rectangular, &targets).unwrap();
        TvGp::try_new_with_hyperparameters(&times, &rectangular, &targets, 0.1, 0.4, 1.0, 1e-6)
            .unwrap();

        // A pending row of the wrong width cannot pad the variance model: the
        // caller falls back to the pending-free variance.
        assert!(fitted.with_pending(0.5, &[vec![0.3]]).is_none());
        assert!(fitted.with_pending(0.5, &[vec![0.3, 0.4]]).is_some());

        // A query of another width has no posterior in any build: the kernel
        // would otherwise compare the shared prefix and return a plausible
        // but meaningless prediction.
        for query in [&[0.3][..], &[0.3, 0.4, 0.5][..]] {
            let Posterior { mean, variance } = fitted.posterior(0.5, query);
            assert!(mean.is_nan() && variance.is_nan(), "{query:?}");
            assert!(fitted.ucb(&fitted, 0.5, query, 2.0).is_nan(), "{query:?}");
        }
    }

    /// PB2 shares `Gp`'s standardization but keeps its own error prefix, and the
    /// shared helper returns the same frame for either label.
    #[test]
    fn standardize_keeps_the_pb2_error_prefix() {
        let error = super::standardize(&[1e308, -1e308, f64::NAN]).unwrap_err();
        assert_eq!(
            error.to_string(),
            atune_core::Error::Sampler("pb2 tv-gp targets must be finite to standardize".into())
                .to_string()
        );
        let targets = [1.0, 2.0, 4.0];
        assert_eq!(
            super::standardize(&targets).unwrap(),
            gp::standardize_labeled(&targets, "gp").unwrap()
        );
    }
}
