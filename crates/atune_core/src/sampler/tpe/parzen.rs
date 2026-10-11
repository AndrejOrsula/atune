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

use crate::sampler::tpe::math::{ln_norm_pdf, log_sum_exp, norm_cdf, norm_ppf};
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

/// One truncated-Gaussian component of a [`NumericParzen`].
#[derive(Debug, Clone, Copy)]
struct Component {
    /// Mean in unit space, in `[0, 1]`.
    mu: f64,
    /// Standard deviation, strictly positive.
    sigma: f64,
    /// Mixture weight; the components' weights sum to 1.
    weight: f64,
    /// The normal mass inside `[0, 1]`, `Φ((1−μ)/σ) − Φ((0−μ)/σ)`, floored
    /// strictly positive so the truncated density integrates to 1.
    mass: f64,
}

/// A mixture of truncated Gaussians on `[0, 1]`.
///
/// This is the adaptive-Parzen estimator of Hyperopt and Optuna, reimplemented
/// in-house. The construction is documented on [`NumericParzen::build`].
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
    /// `sigma_min` is the bandwidth floor — the caller shrinks it as the study
    /// accumulates evidence, so early estimates stay smooth and late ones can
    /// sharpen onto a converging cluster.
    ///
    /// # The adaptive bandwidth
    ///
    /// Component means are the observation coordinates together with the prior
    /// mean `0.5`. Sorted ascending, each observation's sigma is the larger of
    /// the gaps to its two neighbours (an endpoint uses its single gap), which
    /// makes the estimate tight where points cluster and loose where they are
    /// sparse. Sigmas are clamped into `[sigma_min, 1]`, and the prior keeps the
    /// full-range sigma `1`. All weights are normalized to sum to 1.
    ///
    /// An empty observation set yields the prior alone — a broad bump at `0.5`,
    /// which is the honest "we know nothing yet" density.
    pub(crate) fn build(observations: &[(f64, f64)], prior_weight: f64, sigma_min: f64) -> Self {
        // A positive, in-range floor: a non-positive or NaN request would make a
        // component degenerate, so it is clamped defensively.
        let sigma_min = if sigma_min.is_finite() && sigma_min > 0.0 {
            sigma_min.min(PRIOR_SIGMA)
        } else {
            PRIOR_SIGMA
        };
        // Every mean, tagged with whether it is the prior (which keeps a fixed
        // sigma) and its raw weight.
        let mut means: Vec<(f64, f64, bool)> = Vec::with_capacity(observations.len() + 1);
        for &(coord, weight) in observations {
            // A coordinate can only have arrived through `to_unit`, so it is in
            // `[0, 1]`; clamp defensively rather than trust it.
            means.push((coord.clamp(0.0, 1.0), weight.max(0.0), false));
        }
        means.push((0.5, prior_weight.max(0.0), true));
        means.sort_by(|a, b| a.0.total_cmp(&b.0));

        let count = means.len();
        let mut components = Vec::with_capacity(count);
        let mut weight_sum = 0.0;
        for i in 0..count {
            let (mu, weight, is_prior) = means[i];
            let sigma = if is_prior {
                PRIOR_SIGMA
            } else {
                let left = if i == 0 {
                    // Gap to the right neighbour only.
                    means.get(1).map_or(PRIOR_SIGMA, |n| n.0 - mu)
                } else {
                    mu - means[i - 1].0
                };
                let right = if i + 1 >= count {
                    // Gap to the left neighbour only (already in `left`).
                    left
                } else {
                    means[i + 1].0 - mu
                };
                left.max(right).clamp(sigma_min, PRIOR_SIGMA)
            };
            let mass = (norm_cdf((1.0 - mu) / sigma) - norm_cdf(-mu / sigma)).max(DENSITY_FLOOR);
            weight_sum += weight;
            components.push(Component {
                mu,
                sigma,
                weight,
                mass,
            });
        }

        // Normalize the weights. `weight_sum > 0` because the prior weight is
        // positive by contract; the guard keeps it total regardless.
        let inv = if weight_sum > 0.0 {
            1.0 / weight_sum
        } else {
            1.0
        };
        for component in &mut components {
            component.weight *= inv;
        }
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
                ln_norm_pdf(z) - component.sigma.ln() - component.mass.ln() + component.weight.ln();
            density += ln_component.exp();
        }
        density.max(DENSITY_FLOOR).ln()
    }

    /// The same log density computed in log space: `logsumexp` over the
    /// components' log terms, with no floor.
    ///
    /// The opt-in [`with_log_scoring`](super::Tpe::with_log_scoring) path.
    /// Every term is the one [`log_density`](Self::log_density)
    /// exponentiates, so where no component underflows the two agree to
    /// rounding; where every component underflows (a candidate hundreds of
    /// bandwidths from all of them) this stays finite and ordered while the
    /// linear sum collapses to the floor, and with it the `l/g` ratio to `1`.
    pub(crate) fn log_density_log_space(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        log_sum_exp(self.components.iter().map(|component| {
            let z = (x - component.mu) / component.sigma;
            ln_norm_pdf(z) - component.sigma.ln() - component.mass.ln() + component.weight.ln()
        }))
    }

    /// Draws one unit coordinate from the mixture.
    ///
    /// Picks a component by weight, then inverts the truncated normal CDF, so
    /// the result is always in `[0, 1]`.
    pub(crate) fn sample(&self, rng: &mut ChaCha8Rng) -> f64 {
        let component = self.pick(rng);
        // The truncation bounds in CDF space, then inverse-transform sample.
        let lo = norm_cdf(-component.mu / component.sigma);
        let hi = norm_cdf((1.0 - component.mu) / component.sigma);
        let draw = rng.random::<f64>();
        // `p` lies strictly inside `(lo, hi) ⊆ (0, 1)` up to the floors, so
        // `norm_ppf` (itself clamped) returns a finite standardized quantile.
        let p = draw.mul_add(hi - lo, lo);
        let quantile = norm_ppf(p);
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
            mass: 1.0,
        })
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
    pub(crate) fn build(observations: &[(u32, f64)], categories: u32, prior_weight: f64) -> Self {
        let k = (categories as usize).max(1);
        // Start every category at the uniform share of the prior mass.
        // `categories` is a `u32`, so the conversion is lossless.
        let prior_each = prior_weight.max(0.0) / f64::from(categories.max(1));
        let mut counts = vec![prior_each; k];
        for &(index, weight) in observations {
            if let Some(slot) = counts.get_mut(index as usize) {
                *slot += weight.max(0.0);
            }
        }
        let total: f64 = counts.iter().sum();
        let ln_total = if total > 0.0 { total.ln() } else { 0.0 };
        let log_probabilities = counts.iter().map(|&count| count.ln() - ln_total).collect();
        let inv = if total > 0.0 { 1.0 / total } else { 1.0 };
        for slot in &mut counts {
            // Never exactly zero: `prior_each` is positive whenever
            // `prior_weight` is, which the caller guarantees.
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
    /// The opt-in log-space counterpart of [`log_density`](Self::log_density):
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
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::{CategoricalParzen, NumericParzen};
    use rand_chacha::ChaCha8Rng;

    fn rng(seed: u64) -> ChaCha8Rng {
        use rand::SeedableRng;
        ChaCha8Rng::seed_from_u64(seed)
    }

    /// Samples from a numeric estimator must land in `[0, 1]`, always.
    #[test]
    fn numeric_samples_are_in_the_unit_interval() {
        let parzen = NumericParzen::build(&[(0.1, 1.0), (0.9, 1.0), (0.5, 2.0)], 1.0, 0.01);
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
        let parzen = NumericParzen::build(&obs, 1.0, 0.01);
        let near = parzen.log_density(0.2);
        let far = parzen.log_density(0.8);
        assert!(near > far, "near = {near}, far = {far}");
    }

    /// An empty estimator is the prior alone: a broad, finite bump at 0.5.
    #[test]
    fn empty_numeric_estimator_is_the_prior() {
        let parzen = NumericParzen::build(&[], 1.0, 0.01);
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
        let parzen = NumericParzen::build(&obs, 1.0, 0.01);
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
        let parzen = CategoricalParzen::build(&obs, 3, 1.0);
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
        let parzen = CategoricalParzen::build(&[(0_u32, 1.0)], 2, 1.0);
        assert!(parzen.log_density(99).is_finite());
        assert!(parzen.log_density(99) <= parzen.log_density(0));
    }
}
