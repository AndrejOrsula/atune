//! The Parzen density estimators TPE scores candidates with.
//!
//! Two shapes, one per family of parameter:
//!
//! - [`NumericParzen`] — a mixture of **truncated Gaussians** on the unit
//!   interval `[0, 1]`, one component per weighted observation plus the broad
//!   prior Gaussian. Used for every `Float` and `Int` parameter, which the
//!   transform layer has already mapped into unit space (so a log-scaled axis
//!   is uniform-in-log here, handled once).
//! - [`CategoricalParzen`] — a weighted categorical distribution with uniform
//!   prior mass. Used for `Cat` and `Bool`.
//!
//! Both expose the same two operations TPE needs: **sample** a point (used to
//! propose candidates from `l(x)`, the good-trial estimator) and evaluate the
//! **log density** at a point (used to score a candidate by `log l − log g`).
//! Everything is finite by construction — sigmas are clamped strictly
//! positive, the truncation mass is floored, and densities are floored before
//! the logarithm — so no value a TPE decision rests on is ever NaN or `±∞`.

use std::iter;

use crate::sampler::tpe::math;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

/// The broadest a component may be, in unit space: the whole interval.
const PRIOR_SIGMA: f64 = 1.0;

/// A density below this is treated as this, so its logarithm stays finite.
///
/// `l(x)` and `g(x)` are both floored the same way, so the floor never flips
/// the sign of `log l − log g`; it only stops a `log 0 = −∞` from poisoning the
/// argmax when a candidate lands in the far tail of one estimator.
pub(super) const DENSITY_FLOOR: f64 = 1e-12;

/// How an estimator sets its observations' bandwidths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Bandwidth {
    /// The default: neighbour gaps measured with the prior's mean among the
    /// neighbours, clamped into `[floor, width]` by a floor the caller shares
    /// between `l` and `g`.
    Floor(f64),
    /// Optuna's rule, per estimator: neighbour gaps among the observations
    /// alone, the outermost using their inner gap, clamped into
    /// `[width / min(100, n + 2), width]` for `n` observations.
    Optuna,
    /// Optuna's gaps with a lower floor for a mixture over this many
    /// dimensions: see [`sharpened_sigmas`].
    Sharpened(usize),
}

impl From<f64> for Bandwidth {
    fn from(floor: f64) -> Self {
        Self::Floor(floor)
    }
}

/// Optuna's bandwidths for observations `mus` on `[lo, hi]`, in input order.
///
/// `_ParzenEstimator._calculate_numerical_distributions` in
/// `optuna/samplers/_tpe/parzen_estimator.py` (Optuna 5.0.0) with its default
/// `consider_endpoints=False` and `consider_magic_clip=True`: each sigma is the
/// larger gap to the neighbouring observations, with `lo` and `hi` as the
/// outer neighbours of a lone observation, and the clip's floor counts the
/// prior as one more kernel.
pub(crate) fn optuna_sigmas(mus: &[f64], lo: f64, hi: f64) -> Vec<f64> {
    gap_sigmas(mus, lo, hi, magic_clip(mus.len(), hi - lo))
}

/// The coefficient of the sharpened floor, in widths.
const SHARPEN_SCALE: f64 = 0.08;

/// Optuna's gaps for observations `mus` on `[lo, hi]` in a mixture over
/// `dims` dimensions, with a floor that shrinks as the observations' spacing
/// does.
///
/// The floor is the smaller of Optuna's magic clip and
/// `0.08 · width · (n + 2)^(−1/dims)`, the second scaling as the typical
/// nearest-neighbour spacing of `n + 2` points in a `dims`-dimensional cube.
/// It never exceeds Optuna's floor, so the kernels may only be sharper; they
/// are sharpest relative to Optuna in few dimensions, where a handful of
/// points already sits densely.
#[expect(
    clippy::cast_precision_loss,
    reason = "observation and dimension counts are far below 2^53"
)]
pub(crate) fn sharpened_sigmas(mus: &[f64], lo: f64, hi: f64, dims: usize) -> Vec<f64> {
    let n = mus.len();
    let width = hi - lo;
    let spacing = SHARPEN_SCALE * (n as f64 + 2.0).powf(-1.0 / dims.max(1) as f64) * width;
    gap_sigmas(mus, lo, hi, spacing.min(magic_clip(n, width)))
}

/// Optuna's magic-clip floor for `n` observations on an interval of `width`;
/// the prior counts as one more kernel.
#[expect(
    clippy::cast_precision_loss,
    reason = "observation counts are far below 2^53"
)]
fn magic_clip(n: usize, width: f64) -> f64 {
    width / 100.0_f64.min(n as f64 + 2.0)
}

/// Optuna's neighbour gaps for `mus` on `[lo, hi]`, clamped into
/// `[floor, width]`, in input order.
fn gap_sigmas(mus: &[f64], lo: f64, hi: f64, floor: f64) -> Vec<f64> {
    let n = mus.len();
    let width = hi - lo;
    let floor = floor.min(width);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| mus[a].total_cmp(&mus[b]));
    let mut extended = Vec::with_capacity(n + 2);
    extended.push(lo);
    extended.extend(order.iter().map(|&i| mus[i]));
    extended.push(hi);
    let mut sorted: Vec<f64> = (1..=n)
        .map(|i| (extended[i] - extended[i - 1]).max(extended[i + 1] - extended[i]))
        .collect();
    if n >= 2 {
        sorted[0] = extended[2] - extended[1];
        sorted[n - 1] = extended[n] - extended[n - 1];
    }
    let mut sigmas = vec![width; n];
    for (&index, sigma) in order.iter().zip(sorted) {
        sigmas[index] = sigma.clamp(floor, width);
    }
    sigmas
}

/// One truncated-Gaussian component of a [`NumericParzen`].
#[derive(Debug, Clone, Copy)]
struct Component {
    /// Mean in unit space, in `[0, 1]`.
    mu: f64,
    /// Standard deviation, strictly positive.
    sigma: f64,
    /// Mixture weight; the components' weights sum to 1.
    weight: f64,
    /// `ln σ`, computed once so a density evaluation takes no logarithm per
    /// component (the value the expression would compute, so sums are
    /// unchanged bit for bit; likewise the two below).
    ln_sigma: f64,
    /// The log of the normal mass inside `[0, 1]`,
    /// `Φ((1−μ)/σ) − Φ((0−μ)/σ)`, floored strictly positive so the truncated
    /// density integrates to 1.
    ln_mass: f64,
    /// The log of the mixture weight.
    ln_weight: f64,
}

/// A mixture of truncated Gaussians on `[0, 1]`.
///
/// This is the adaptive-Parzen estimator of Hyperopt and Optuna, reimplemented
/// in-house. The construction is documented on [`NumericParzen::new`].
#[derive(Debug, Clone)]
pub(crate) struct NumericParzen {
    /// The mixture components, in ascending `mu` order.
    components: Vec<Component>,
}

impl NumericParzen {
    /// Builds the estimator from weighted observations in unit space.
    ///
    /// `observations` are `(coordinate, weight)` pairs with coordinates in
    /// `[0, 1]`; the weights need not be normalized. `prior_weight` is the mass
    /// given to the prior Gaussian centred at `0.5` with the full-range sigma.
    /// `bandwidth` is the bandwidth rule: by default a floor the caller
    /// shrinks as the study accumulates evidence, so early estimates stay
    /// smooth and late ones can sharpen onto a converging cluster, or
    /// [`Bandwidth::Optuna`].
    ///
    /// # The adaptive bandwidth
    ///
    /// Component means are the observation coordinates together with the prior
    /// mean `0.5`. Sorted ascending, each observation's sigma is the larger of
    /// the gaps to its two neighbours (an endpoint uses its single gap), which
    /// makes the estimate tight where points cluster and loose where they are
    /// sparse. Sigmas are clamped into `[sigma_min, 1]`, and the prior keeps the
    /// full-range sigma `1`. [`Bandwidth::Optuna`] replaces the gaps and the
    /// clamp with [`optuna_sigmas`] on `[0, 1]`. All weights are normalized to
    /// sum to 1.
    ///
    /// An empty observation set yields the prior alone — a broad bump at `0.5`,
    /// which is the honest "we know nothing yet" density.
    pub(crate) fn new(
        observations: &[(f64, f64)],
        prior_weight: f64,
        bandwidth: impl Into<Bandwidth>,
    ) -> Self {
        let bandwidth: Bandwidth = bandwidth.into();
        let sigma_min = numeric_sigma_min(bandwidth);
        let coords = numeric_coords(observations);
        let optuna = numeric_optuna_sigmas(bandwidth, &coords);
        let means = numeric_means(observations, &coords, prior_weight);
        let (mut components, weight_sum) = numeric_components(&means, optuna.as_deref(), sigma_min);
        normalize_numeric_weights(&mut components, weight_sum);
        Self { components }
    }

    /// The natural logarithm of the mixture density at unit coordinate `x`.
    ///
    /// Finite for every `x`: the linear mixture is floored at [`DENSITY_FLOOR`]
    /// before the logarithm.
    pub(crate) fn log_density(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        let mut density = 0.0;
        for component in &self.components {
            let z = (x - component.mu) / component.sigma;
            // A truncated-normal density: the untruncated density divided by
            // the mass inside `[0, 1]`.
            let ln_component =
                math::ln_norm_pdf(z) - component.ln_sigma - component.ln_mass + component.ln_weight;
            density += ln_component.exp();
        }
        density.max(DENSITY_FLOOR).ln()
    }

    /// The same log density computed in log space: `logsumexp` over the
    /// components' log terms, with no floor.
    ///
    /// The [`with_log_scoring`](super::Tpe::with_log_scoring) path.
    /// Every term is the one [`log_density`](Self::log_density)
    /// exponentiates, so where no component underflows the two agree to
    /// rounding; where every component underflows (a candidate hundreds of
    /// bandwidths from all of them) this stays finite and ordered while the
    /// linear sum collapses to the floor, and with it the `l/g` ratio to `1`.
    pub(crate) fn log_density_log_space(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        math::log_sum_exp(self.components.iter().map(|component| {
            let z = (x - component.mu) / component.sigma;
            math::ln_norm_pdf(z) - component.ln_sigma - component.ln_mass + component.ln_weight
        }))
    }

    /// Draws one unit coordinate from the mixture.
    ///
    /// Picks a component by weight, then inverts the truncated normal CDF, so
    /// the result is always in `[0, 1]`.
    pub(crate) fn sample(&self, rng: &mut ChaCha8Rng) -> f64 {
        let component = self.pick(rng);
        // The truncation bounds in CDF space, then inverse-transform sample.
        let lo = math::norm_cdf(-component.mu / component.sigma);
        let hi = math::norm_cdf((1.0 - component.mu) / component.sigma);
        let draw = rng.random::<f64>();
        // `p` lies strictly inside `(lo, hi) ⊆ (0, 1)` up to the floors, so
        // `norm_ppf` (itself clamped) returns a finite standardized quantile.
        let p = draw.mul_add(hi - lo, lo);
        let quantile = math::norm_ppf(p);
        quantile
            .mul_add(component.sigma, component.mu)
            .clamp(0.0, 1.0)
    }

    /// Selects a component index by weight; returns the last on a rounding
    /// shortfall so the function is total.
    fn pick(&self, rng: &mut ChaCha8Rng) -> &Component {
        let target = rng.random::<f64>();
        let mut cumulative = 0.0;
        for component in &self.components {
            cumulative += component.weight;
            if target < cumulative {
                return component;
            }
        }
        // Weights sum to ~1; only floating-point shortfall reaches here.
        self.components.last().unwrap_or(&Component {
            mu: 0.5,
            sigma: PRIOR_SIGMA,
            weight: 1.0,
            ln_sigma: 0.0,
            ln_mass: 0.0,
            ln_weight: 0.0,
        })
    }
}

/// A positive, in-range floor for observation bandwidths.
///
/// A non-positive or NaN request would make a component degenerate, so it is
/// clamped defensively.
fn numeric_sigma_min(bandwidth: Bandwidth) -> f64 {
    match bandwidth {
        Bandwidth::Floor(floor) if floor.is_finite() && floor > 0.0 => floor.min(PRIOR_SIGMA),
        Bandwidth::Floor(_) | Bandwidth::Optuna | Bandwidth::Sharpened(_) => PRIOR_SIGMA,
    }
}

/// Clamps observation coordinates to the estimator's unit interval.
///
/// A coordinate can only have arrived through `to_unit`, so it is in `[0, 1]`;
/// the clamp is defensive rather than trusting it.
fn numeric_coords(observations: &[(f64, f64)]) -> Vec<f64> {
    observations
        .iter()
        .map(|&(coord, _)| coord.clamp(0.0, 1.0))
        .collect()
}

/// Selects the optional Optuna-style bandwidth vector for the observations.
fn numeric_optuna_sigmas(bandwidth: Bandwidth, coords: &[f64]) -> Option<Vec<f64>> {
    match bandwidth {
        Bandwidth::Floor(_) => None,
        Bandwidth::Optuna => Some(optuna_sigmas(coords, 0.0, 1.0)),
        Bandwidth::Sharpened(dims) => Some(sharpened_sigmas(coords, 0.0, 1.0, dims)),
    }
}

/// Sorts observation means and the prior, retaining input order for ties.
fn numeric_means(
    observations: &[(f64, f64)],
    coords: &[f64],
    prior_weight: f64,
) -> Vec<(f64, f64, usize)> {
    // usize::MAX identifies the prior; every observation index is smaller.
    // A plain index avoids Option's extra word in these sorted rows.
    let observed = coords.iter().zip(observations).enumerate();
    let prior = (0.5, prior_weight.max(0.0), usize::MAX);
    let mut means: Vec<(f64, f64, usize)> = observed
        .map(|(index, (&coord, &(_, weight)))| (coord, weight.max(0.0), index))
        .chain(iter::once(prior))
        .collect();
    // The index reproduces stable input order for equal means, including
    // the appended prior. The total key allows an in-place unstable sort.
    means.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
    means
}

/// Gets one observation sigma from the selected rule or neighbouring means.
fn numeric_sigma(
    means: &[(f64, f64, usize)],
    index: usize,
    sigma_min: f64,
    optuna: Option<&[f64]>,
) -> f64 {
    let (mu, _, component_index) = means[index];
    match (component_index, optuna) {
        (usize::MAX, _) => PRIOR_SIGMA,
        (component_index, Some(sigmas)) => sigmas[component_index],
        (_, None) => {
            let left = index.checked_sub(1).map(|previous| mu - means[previous].0);
            let right = means.get(index + 1).map(|next| next.0 - mu);
            let gap = match (left, right) {
                (Some(left), Some(right)) => left.max(right),
                // An endpoint uses its single gap.
                (Some(gap), None) | (None, Some(gap)) => gap,
                // Unreachable while the prior is among the means.
                (None, None) => PRIOR_SIGMA,
            };
            gap.clamp(sigma_min, PRIOR_SIGMA)
        }
    }
}

/// Creates components in sorted order and retain the original weight sum.
fn numeric_components(
    means: &[(f64, f64, usize)],
    optuna: Option<&[f64]>,
    sigma_min: f64,
) -> (Vec<Component>, f64) {
    let count = means.len();
    let mut components = Vec::with_capacity(count);
    let mut weight_sum = 0.0;
    for i in 0..count {
        let (mu, weight, _) = means[i];
        let sigma = numeric_sigma(means, i, sigma_min, optuna);
        let mass =
            (math::norm_cdf((1.0 - mu) / sigma) - math::norm_cdf(-mu / sigma)).max(DENSITY_FLOOR);
        weight_sum += weight;
        components.push(Component {
            mu,
            sigma,
            weight,
            ln_sigma: sigma.ln(),
            ln_mass: mass.ln(),
            ln_weight: 0.0,
        });
    }
    (components, weight_sum)
}

/// Normalizes component weights in the same order used to build the mixture.
fn normalize_numeric_weights(components: &mut [Component], weight_sum: f64) {
    // `weight_sum > 0` because the prior weight is positive by contract; the
    // guard keeps it total regardless.
    let inv = if weight_sum > 0.0 {
        1.0 / weight_sum
    } else {
        1.0
    };
    for component in components {
        component.weight *= inv;
        component.ln_weight = component.weight.ln();
    }
}

/// A weighted categorical distribution with uniform prior mass.
///
/// The categorical counterpart of [`NumericParzen`]: probabilities are the
/// recency-weighted counts of each category among the observations, plus a
/// prior pseudo-count spread uniformly, then normalized. The prior guarantees
/// every category keeps positive probability, so `log p` is always finite and
/// no category can make `log l − log g` diverge.
#[derive(Debug, Clone)]
pub(crate) struct CategoricalParzen {
    /// Probability of each category; strictly positive, sums to 1.
    probabilities: Vec<f64>,
    /// The natural logarithm of each category's unfloored probability, for
    /// log-space scoring.
    log_probabilities: Vec<f64>,
}

impl CategoricalParzen {
    /// Builds the estimator over `categories` categories.
    ///
    /// `observations` are `(category index, weight)` pairs; out-of-range
    /// indices are ignored. `prior_weight` is the total prior mass, spread
    /// uniformly across the categories.
    pub(crate) fn new(observations: &[(u32, f64)], categories: u32, prior_weight: f64) -> Self {
        let k = (categories as usize).max(1);
        // Start every category at the uniform share of the prior mass.
        // `categories` is a `u32`, so the conversion is lossless. A positive
        // but tiny prior weight (a subnormal one, say) can underflow that share
        // to zero — or leave it subnormal — and an unobserved category would
        // then log to `-inf`. Floor the share at the smallest normal `f64`,
        // which keeps every log finite; any share already at or above it (every
        // ordinary prior) is used unchanged, bit for bit.
        let prior_each =
            (prior_weight.max(0.0) / f64::from(categories.max(1))).max(f64::MIN_POSITIVE);
        let mut counts = vec![prior_each; k];
        for &(index, weight) in observations {
            if let Some(slot) = counts.get_mut(index as usize) {
                *slot += weight.max(0.0);
            }
        }
        let total: f64 = counts.iter().sum();
        let ln_total = if total > 0.0 { total.ln() } else { 0.0 };
        let log_probabilities: Vec<f64> =
            counts.iter().map(|&count| count.ln() - ln_total).collect();
        let inv = if total > 0.0 { 1.0 / total } else { 1.0 };
        for slot in &mut counts {
            // Never exactly zero: `prior_each` is floored positive above.
            *slot = (*slot * inv).max(DENSITY_FLOOR);
        }
        Self {
            probabilities: counts,
            log_probabilities,
        }
    }

    /// The log probability of category `index`.
    ///
    /// An out-of-range index scores the floor, so it is finite and maximally
    /// unattractive rather than a panic.
    pub(crate) fn log_density(&self, index: u32) -> f64 {
        self.probabilities
            .get(index as usize)
            .copied()
            .unwrap_or(DENSITY_FLOOR)
            .ln()
    }

    /// The log probability of category `index`, unfloored.
    ///
    /// The log-space counterpart of [`log_density`](Self::log_density):
    /// equal to it whenever the probability is above the floor, which the
    /// prior guarantees for any sane prior weight. An out-of-range index scores
    /// `f64::MIN`, finite and below every real category.
    pub(crate) fn log_density_log_space(&self, index: u32) -> f64 {
        self.log_probabilities
            .get(index as usize)
            .copied()
            .unwrap_or(f64::MIN)
            .max(f64::MIN)
    }

    /// Draws a category by its probability.
    pub(crate) fn sample(&self, rng: &mut ChaCha8Rng) -> u32 {
        let target = rng.random::<f64>();
        let mut cumulative = 0.0;
        for (index, &p) in self.probabilities.iter().enumerate() {
            cumulative += p;
            if target < cumulative {
                // `index < k <= u32::MAX` for any real categorical.
                return u32::try_from(index).unwrap_or(0);
            }
        }
        u32::try_from(self.probabilities.len().saturating_sub(1)).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::{Bandwidth, CategoricalParzen, NumericParzen, PRIOR_SIGMA};
    use rand_chacha::ChaCha8Rng;

    fn rng(seed: u64) -> ChaCha8Rng {
        use rand::SeedableRng;
        ChaCha8Rng::seed_from_u64(seed)
    }

    /// The sigma of the component centred at `mu`, matched bit for bit.
    fn sigma_at(parzen: &NumericParzen, mu: f64) -> f64 {
        parzen
            .components
            .iter()
            .find(|component| component.mu.to_bits() == mu.to_bits())
            .map_or_else(
                || panic!("no component at {mu}"),
                |component| component.sigma,
            )
    }

    /// An observation's sigma is the larger of the gaps to its two sorted
    /// neighbours, the prior's mean `0.5` among them; an endpoint takes its
    /// single gap.
    #[test]
    fn an_observation_takes_the_larger_of_its_neighbour_gaps() {
        let parzen = NumericParzen::new(&[(0.1, 1.0), (0.2, 1.0), (0.9, 1.0)], 1.0, 0.01);
        // Sorted means: 0.1, 0.2, 0.5 (the prior), 0.9.
        assert_eq!(sigma_at(&parzen, 0.1).to_bits(), (0.2_f64 - 0.1).to_bits());
        assert_eq!(sigma_at(&parzen, 0.2).to_bits(), (0.5_f64 - 0.2).to_bits());
        assert_eq!(sigma_at(&parzen, 0.9).to_bits(), (0.9_f64 - 0.5).to_bits());
    }

    /// A floor that is not a positive number cannot bound a sigma from below,
    /// so every component falls back to the full-range sigma instead of
    /// collapsing onto a duplicate observation.
    #[test]
    fn a_floor_that_is_not_positive_falls_back_to_the_full_range_sigma() {
        for floor in [0.0, -0.5, f64::NAN] {
            let parzen =
                NumericParzen::new(&[(0.3, 1.0), (0.3, 1.0)], 1.0, Bandwidth::Floor(floor));
            for component in &parzen.components {
                assert_eq!(
                    component.sigma.to_bits(),
                    PRIOR_SIGMA.to_bits(),
                    "floor {floor}"
                );
            }
            assert!(parzen.log_density(0.3).is_finite(), "floor {floor}");
        }
    }

    /// With no positive weight anywhere (a zero prior weight, which the
    /// sampler's configuration rejects, and zero-weight observations), the
    /// normalization leaves every weight at zero instead of dividing by zero.
    #[test]
    fn a_zero_weight_sum_leaves_the_weights_at_zero() {
        let parzen = NumericParzen::new(&[(0.3, 0.0)], 0.0, 0.01);
        for component in &parzen.components {
            assert_eq!(component.weight.to_bits(), 0.0_f64.to_bits());
        }
    }

    /// A subnormal positive prior weight underflows the per-category prior
    /// share; the floor keeps every category's log probability finite (it
    /// used to be `-inf` for an unobserved category, and `NaN` scores
    /// followed), while an ordinary prior is untouched.
    #[test]
    fn a_subnormal_prior_weight_keeps_log_probabilities_finite() {
        let observations = [(0_u32, 1.0), (0, 0.5)];
        for prior_weight in [f64::from_bits(1), 1e-310, f64::MIN_POSITIVE] {
            let parzen = CategoricalParzen::new(&observations, 3, prior_weight);
            for (index, &log_p) in parzen.log_probabilities.iter().enumerate() {
                assert!(
                    log_p.is_finite() && log_p > f64::MIN,
                    "prior {prior_weight:e}: category {index} logs to {log_p}"
                );
            }
            for index in 0..3 {
                assert!(parzen.log_density_log_space(index).is_finite());
                assert!(parzen.log_density(index).is_finite());
            }
        }
        // An ordinary prior keeps the unfloored counts bit for bit.
        let parzen = CategoricalParzen::new(&observations, 3, 1.0);
        let prior_each = 1.0 / 3.0;
        let counts = [prior_each + 1.0 + 0.5, prior_each, prior_each];
        let total: f64 = counts.iter().sum();
        for (index, count) in counts.iter().enumerate() {
            assert_eq!(
                parzen.log_probabilities[index].to_bits(),
                (count.ln() - total.ln()).to_bits(),
                "category {index}"
            );
        }
    }

    /// Samples from a numeric estimator must land in `[0, 1]`, always.
    #[test]
    fn numeric_samples_are_in_the_unit_interval() {
        let parzen = NumericParzen::new(&[(0.1, 1.0), (0.9, 1.0), (0.5, 2.0)], 1.0, 0.01);
        let mut rng = rng(1);
        for _ in 0..10_000 {
            let x = parzen.sample(&mut rng);
            assert!((0.0..=1.0).contains(&x), "sampled {x}");
            assert!(parzen.log_density(x).is_finite());
        }
    }

    /// The density must be higher near an observation cluster than far from it.
    #[test]
    fn numeric_density_peaks_where_the_data_is() {
        // Everything clustered tightly near 0.2.
        let obs: Vec<(f64, f64)> = (0..20).map(|_| (0.2, 1.0)).collect();
        let parzen = NumericParzen::new(&obs, 1.0, 0.01);
        let near = parzen.log_density(0.2);
        let far = parzen.log_density(0.8);
        assert!(near > far, "near = {near}, far = {far}");
    }

    /// An empty estimator is the prior alone: a broad, finite bump at 0.5.
    #[test]
    fn empty_numeric_estimator_is_the_prior() {
        let parzen = NumericParzen::new(&[], 1.0, 0.01);
        let at_centre = parzen.log_density(0.5);
        let at_edge = parzen.log_density(0.02);
        assert!(at_centre.is_finite() && at_edge.is_finite());
        assert!(at_centre >= at_edge, "the prior peaks at its centre");
        let mut rng = rng(7);
        for _ in 0..1_000 {
            assert!((0.0..=1.0).contains(&parzen.sample(&mut rng)));
        }
    }

    /// Sampling frequencies must track the estimated density: a tight cluster
    /// draws far more often than the sparse tail.
    #[test]
    fn numeric_sampling_concentrates_on_the_cluster() {
        let obs: Vec<(f64, f64)> = (0..30).map(|_| (0.15, 1.0)).collect();
        let parzen = NumericParzen::new(&obs, 1.0, 0.01);
        let mut rng = rng(99);
        let mut near = 0;
        for _ in 0..5_000 {
            if parzen.sample(&mut rng) < 0.3 {
                near += 1;
            }
        }
        assert!(near > 3_000, "expected concentration near 0.15, got {near}");
    }

    /// A categorical estimator must put more mass on the observed category, and
    /// keep every category strictly positive thanks to the prior.
    #[test]
    fn categorical_reflects_counts_with_a_positive_prior() {
        let obs = [(1_u32, 3.0), (1, 2.0), (2, 1.0)];
        let parzen = CategoricalParzen::new(&obs, 3, 1.0);
        // Category 1 dominates; 0 was never seen but still has positive mass.
        assert!(parzen.log_density(1) > parzen.log_density(2));
        assert!(parzen.log_density(2) > parzen.log_density(0));
        assert!(parzen.log_density(0).is_finite(), "prior keeps it positive");

        let mut rng = rng(3);
        let mut counts = [0_u32; 3];
        for _ in 0..6_000 {
            counts[parzen.sample(&mut rng) as usize] += 1;
        }
        assert!(counts[1] > counts[2], "category 1 should draw most often");
        assert!(
            counts[0] >= 1,
            "the prior lets even the unseen category draw"
        );
    }

    /// An out-of-range category is finite and unattractive, not a panic.
    #[test]
    fn categorical_tolerates_out_of_range_indices() {
        let parzen = CategoricalParzen::new(&[(0_u32, 1.0)], 2, 1.0);
        assert!(parzen.log_density(99).is_finite());
        assert!(parzen.log_density(99) <= parzen.log_density(0));
    }

    /// The sharpened floor is `0.08 · width · (n + 2)^(−1/dims)` below
    /// Optuna's magic clip and the magic clip above it, over Optuna's gaps.
    #[test]
    fn sharpened_sigmas_lower_only_the_floor() {
        let close = |got: Vec<f64>, want: &[f64]| {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-12, "{got:?} vs {want:?}");
            }
        };
        let cluster = [0.5, 0.51, 0.52];
        // Five kernels' spacing: 0.08/5 in one dimension, 0.08·5^(−1/8) in
        // eight, both under the magic clip 1/5.
        close(super::sharpened_sigmas(&cluster, 0.0, 1.0, 1), &[0.016; 3]);
        let eight = 0.08 * 5.0_f64.powf(-1.0 / 8.0);
        close(super::sharpened_sigmas(&cluster, 0.0, 1.0, 8), &[eight; 3]);
        // Wide gaps are Optuna's, untouched.
        close(
            super::sharpened_sigmas(&[0.9, 0.2, 0.5], 0.0, 1.0, 2),
            &super::optuna_sigmas(&[0.9, 0.2, 0.5], 0.0, 1.0),
        );
        // Where the clip is lower (98 observations, eight dimensions), the
        // rule is Optuna's exactly; a zero dimension count reads as one.
        let many: Vec<f64> = (0..98).map(|i| f64::from(i) / 97.0).collect();
        assert_eq!(
            super::sharpened_sigmas(&many, 0.0, 1.0, 8),
            super::optuna_sigmas(&many, 0.0, 1.0)
        );
        assert_eq!(
            super::sharpened_sigmas(&cluster, 0.0, 1.0, 0),
            super::sharpened_sigmas(&cluster, 0.0, 1.0, 1)
        );
        assert_eq!(super::sharpened_sigmas(&[], 0.0, 1.0, 3), Vec::<f64>::new());
        // The 1-D estimator takes the same sigmas.
        let obs = [(0.5, 1.0), (0.51, 1.0), (0.52, 1.0)];
        let sharp = NumericParzen::new(&obs, 1.0, Bandwidth::Sharpened(1));
        let optuna = NumericParzen::new(&obs, 1.0, Bandwidth::Optuna);
        assert!(sharp.log_density(0.51) > optuna.log_density(0.51));
    }

    /// Reference values from Optuna 5.0.0's `_ParzenEstimator` (defaults:
    /// `consider_endpoints=False`, `consider_magic_clip=True`), including an
    /// `IntDistribution(0, 5)` whose cell-extended width is 6, here scaled
    /// to the unit grid's `[-0.1, 1.1]`.
    #[test]
    fn optuna_sigmas_match_optunas_parzen_estimator() {
        let close = |got: Vec<f64>, want: &[f64]| {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-12, "{got:?} vs {want:?}");
            }
        };
        close(
            super::optuna_sigmas(&[0.9, 0.2, 0.5], 0.0, 1.0),
            &[0.4, 0.3, 0.4],
        );
        close(super::optuna_sigmas(&[0.7], 0.0, 1.0), &[0.7]);
        close(
            super::optuna_sigmas(&[0.5, 0.51, 0.52], 0.0, 1.0),
            &[0.2; 3],
        );
        close(
            super::optuna_sigmas(&[0.0, 1.0, 0.3, 0.31], 0.0, 1.0),
            &[0.3, 0.69, 0.3, 0.69],
        );
        close(
            super::optuna_sigmas(&[0.2, 0.6, 0.8], -0.1, 1.1),
            &[2.0 / 6.0 * 1.2, 2.0 / 6.0 * 1.2, 1.2 / 6.0 * 1.2],
        );
        assert_eq!(super::optuna_sigmas(&[], 0.0, 1.0), Vec::<f64>::new());
    }

    /// The Optuna rule ignores the prior's mean and sets each estimator's
    /// floor from its own count, so a lone pair far from 0.5 keeps its gap.
    #[test]
    fn optuna_bandwidth_changes_the_numeric_estimator_only_when_chosen() {
        let obs = [(0.1, 1.0), (0.2, 1.0)];
        let floor = NumericParzen::new(&obs, 1.0, 0.01);
        let optuna = NumericParzen::new(&obs, 1.0, Bandwidth::Optuna);
        assert_eq!(
            floor.log_density(0.15).to_bits(),
            NumericParzen::new(&obs, 1.0, Bandwidth::Floor(0.01))
                .log_density(0.15)
                .to_bits()
        );
        // Floor: gaps 0.1 and 0.3 (to the prior's 0.5); Optuna: both 0.25,
        // the floor `1 / min(100, 4)`.
        assert!(optuna.log_density(0.15) < floor.log_density(0.15));
        assert!(optuna.log_density(0.45) > floor.log_density(0.45));
    }
}
