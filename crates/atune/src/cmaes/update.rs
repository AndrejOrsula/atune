//! The generation update: covariance update, eigendecomposition, step-size
//! adaptation and the finite-state invariant.

use super::{
    ACTIVE_EPS, CmaesState, Constants, DEFAULT_INITIAL_SIGMA, SIGMA_MAX, SIGMA_MIN, linalg, margin,
};
#[cfg(doc)]
use atune_core::sampler::Sampler;
use std::mem;

impl CmaesState {
    /// The generation update: rank, recombine, cumulate, adapt.
    ///
    /// Total by construction — every fallible step has a documented recovery, so
    /// this cannot fail a trial. See the [module documentation](super) for the
    /// equations and the constants.
    pub(super) fn advance_generation(&mut self) {
        let constants = self.constants();
        let dim = self.dim;
        // y_i = (x_i − m)/σ for the ranked offspring; y_w = Σ_{i<μ} w_i y_i.
        // Under margin the step is y_i = A⁻¹(x_i − m)/σ (Hamano et al. 2022,
        // Algorithm 1); off margin `A_i = 1` and `y / 1.0` is exactly `y`.
        let sigma = self.sigma;
        let steps = self.ranked_steps(dim, sigma);
        let y_w = weighted_step(&constants.weights, &steps, dim);
        self.update_mean(&y_w, sigma, dim);
        let (p_sigma_norm, h_sigma) = self.update_paths(&constants, &y_w, dim);
        // Covariance: rank-one + rank-μ, with the Heaviside variance restored.
        self.cov = self.updated_covariance(
            &constants,
            &steps,
            (1.0 - h_sigma) * constants.c_c * (2.0 - constants.c_c),
        );
        // Cumulative step-size adaptation.
        self.sigma *= ((constants.c_sigma / constants.d_sigma)
            * ((p_sigma_norm / constants.chi_n) - 1.0))
            .exp();

        self.generation = self.generation.saturating_add(1);
        self.sanitize();

        if self.generation.saturating_sub(self.eigen_generation) >= constants.eigen_interval {
            self.refresh_decomposition();
        }
        if self.settings.margin {
            self.apply_margin();
        }
    }

    fn ranked_steps(&mut self, dim: usize, sigma: f64) -> Vec<Vec<f64>> {
        let mut ranked = mem::take(&mut self.population);
        // A stable sort on a total order: equal losses keep arrival order, so a
        // flat landscape ranks deterministically instead of by sort internals.
        ranked.sort_by(|a, b| a.loss.total_cmp(&b.loss));
        // `y_i = (x_i − m) / σ`; under margin it is `A⁻¹(x_i − m) / σ`
        // (Hamano et al. 2022, Algorithm 1). Off margin `A_i = 1`, so the
        // division by one leaves the ordinary step unchanged.
        ranked
            .iter()
            .map(|member| {
                (0..dim)
                    .map(|i| {
                        let x = member.x.get(i).copied().unwrap_or(0.5);
                        let m = self.mean.get(i).copied().unwrap_or(0.5);
                        (x - m) / sigma / self.axis_scale(i)
                    })
                    .collect()
            })
            .collect()
    }

    fn update_mean(&mut self, y_w: &[f64], sigma: f64, dim: usize) {
        // Mean: m ← m + c_m·σ·y_w with c_m = 1. Because Σw = 1 this is exactly
        // Σ w_i x_i, a convex combination of in-box points.
        for i in 0..dim {
            let scaled_sigma = sigma * self.axis_scale(i);
            if let Some(slot) = self.mean.get_mut(i) {
                *slot = scaled_sigma.mul_add(y_w.get(i).copied().unwrap_or(0.0), *slot);
            }
        }
    }

    fn update_paths(&mut self, constants: &Constants, y_w: &[f64], dim: usize) -> (f64, f64) {
        // Step-size path: p_σ ← (1−c_σ)p_σ + √(c_σ(2−c_σ)μ_eff)·C^(−1/2)·y_w.
        let c_sigma = constants.c_sigma;
        let sigma_gain = (c_sigma * (2.0 - c_sigma) * constants.mu_eff).sqrt();
        let whitened = linalg::mat_vec(&self.inv_sqrt, dim, y_w);
        // `p_σ ← (1−c_σ)p_σ + √(c_σ(2−c_σ)μ_eff)·C^(−1/2)·y_w`.
        for i in 0..dim {
            if let Some(slot) = self.p_sigma.get_mut(i) {
                *slot = (1.0 - c_sigma)
                    .mul_add(*slot, sigma_gain * whitened.get(i).copied().unwrap_or(0.0));
            }
        }
        let p_sigma_norm = norm(&self.p_sigma);
        let h_sigma = calculate_h_sigma(
            self.generation,
            self.settings.optuna_init && self.settings.separable && dim > 1,
            c_sigma,
            p_sigma_norm,
            dim,
            constants.chi_n,
        );
        // Heaviside step: test whether the path length fits a converging
        // search. The exponent is bounded, keeping conversion total; beyond
        // ~2^20 the correction factor rounds to 1.0. SepCMA increments its
        // generation before this test, so its first update uses exponent 4.
        // Preserve exponent 2 otherwise; the offset is for the explicit
        // Optuna-compatible separable path only.
        // Covariance path: p_c ← (1−c_c)p_c + h_σ·√(c_c(2−c_c)μ_eff)·y_w.
        let path_gain = h_sigma * (constants.c_c * (2.0 - constants.c_c) * constants.mu_eff).sqrt();
        // `p_c ← (1−c_c)p_c + h_σ·√(c_c(2−c_c)μ_eff)·y_w`.
        for i in 0..dim {
            if let Some(slot) = self.p_c.get_mut(i) {
                *slot = (1.0 - constants.c_c)
                    .mul_add(*slot, path_gain * y_w.get(i).copied().unwrap_or(0.0));
            }
        }
        (p_sigma_norm, h_sigma)
    }

    /// The covariance update `C ← decay·C + c₁·p_c p_cᵀ + c_μ·Σ wᵢ yᵢyᵢᵀ` for
    /// the ranked steps `yᵢ`, with `p_c` already updated.
    ///
    /// `decay = 1 + c₁δ_h − c₁ − c_μΣⱼwⱼ`; `Σⱼwⱼ` is exactly `1` off the active
    /// update, so the default decay is the textbook `1 + c₁δ_h − c₁ − c_μ` bit
    /// for bit. Under the active update the negative ranks join the rank-μ sum
    /// with `w°ᵢ = wᵢ·d/‖C^(−1/2)yᵢ‖²`; in separable mode only the diagonal is
    /// computed and every off-diagonal entry is zero.
    pub(super) fn updated_covariance(
        &self,
        constants: &Constants,
        steps: &[Vec<f64>],
        delta_h: f64,
    ) -> Vec<f64> {
        // Rank-one plus rank-μ covariance update, with the Heaviside variance
        // restored in the decay term below.
        let dim = self.dim;
        let n = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
        let decay =
            1.0 + constants.c_1 * delta_h - constants.c_1 - constants.c_mu * constants.weight_sum;
        let negative: Vec<(f64, &[f64])> = constants
            .negative_weights
            .iter()
            .enumerate()
            .filter_map(|(k, weight)| {
                let step = steps.get(self.mu + k)?;
                let whitened = linalg::mat_vec(&self.inv_sqrt, dim, step);
                let length = whitened.iter().map(|v| v * v).sum::<f64>() + ACTIVE_EPS;
                Some((weight * n / length, step.as_slice()))
            })
            .collect();
        let separable = self.settings.separable;
        let mut cov = vec![0.0; dim.saturating_mul(dim)];
        for i in 0..dim {
            for j in 0..dim {
                if separable && i != j {
                    // sep-CMA-ES learns the diagonal only.
                    continue;
                }
                let mut value = decay * linalg::at(&self.cov, dim, i, j);
                value += constants.c_1
                    * self.p_c.get(i).copied().unwrap_or(0.0)
                    * self.p_c.get(j).copied().unwrap_or(0.0);
                let mut rank_mu = 0.0;
                for (k, weight) in constants.weights.iter().enumerate() {
                    let Some(step) = steps.get(k) else { continue };
                    rank_mu += weight
                        * step.get(i).copied().unwrap_or(0.0)
                        * step.get(j).copied().unwrap_or(0.0);
                }
                for (weight, step) in &negative {
                    rank_mu += weight
                        * step.get(i).copied().unwrap_or(0.0)
                        * step.get(j).copied().unwrap_or(0.0);
                }
                value += constants.c_mu * rank_mu;
                if let Some(slot) = cov.get_mut(i * dim + j) {
                    *slot = value;
                }
            }
        }
        linalg::symmetrize(&mut cov, dim);
        cov
    }

    /// CMA-ES with margin's correction (see the `margin` submodule): on every
    /// discrete axis, lower-bound the probability of leaving the mean's cell by
    /// `α = 1/(d·λ)`, moving the mean and the axis scaling `A` with `σ` and `C`
    /// fixed.
    ///
    /// A no-op on a continuous axis, and on every axis when the live space has
    /// not been seen yet (`discrete` empty, e.g. straight after a restore with
    /// no tell or sample in between — the tell path refreshes it first).
    fn apply_margin(&mut self) {
        let dim = self.dim;
        let d_lambda = dim.saturating_mul(self.lambda).max(1);
        let alpha = 1.0 / f64::from(u32::try_from(d_lambda).unwrap_or(u32::MAX));
        for i in 0..dim {
            let Some(Some(dist)) = self.discrete.get(i) else {
                continue;
            };
            let Some(&mean) = self.mean.get(i) else {
                continue;
            };
            let Some(limits) = margin::cell_limits(dist, mean) else {
                continue;
            };
            let variance = linalg::at(&self.cov, dim, i, i);
            if !(variance.is_finite() && variance > 0.0) {
                continue;
            }
            let base_sd = self.sigma * variance.sqrt();
            let corrected = margin::correct(mean, base_sd, self.axis_scale(i), alpha, limits);
            if let Some(slot) = self.mean.get_mut(i) {
                *slot = corrected.mean;
            }
            if let Some(slot) = self.margin_scale.get_mut(i) {
                *slot = corrected.scale;
            }
        }
        self.sanitize();
    }

    /// Recomputes `B`, `D` and `C^(−1/2)`, repairing or resetting a degenerate
    /// covariance rather than propagating one.
    pub(super) fn refresh_decomposition(&mut self) {
        if self.settings.separable {
            self.refresh_diagonal();
            return;
        }
        let dim = self.dim;
        linalg::symmetrize(&mut self.cov, dim);
        if let Some(decomposition) = linalg::decompose(&self.cov, dim) {
            if let Some(repaired) = decomposition.repaired {
                self.cov = repaired;
            }
            self.basis = decomposition.basis;
            self.scales = decomposition.scales;
            self.inv_sqrt = linalg::inv_sqrt(&self.basis, &self.scales, dim);
        } else {
            // The documented recovery: the covariance has stopped meaning
            // anything, so it goes back to the identity while the mean, the step
            // size and the generation counter — all still meaningful — are kept.
            // Counted so it is observable.
            self.cov = linalg::identity(dim);
            self.basis = linalg::identity(dim);
            self.scales = vec![1.0; dim];
            self.inv_sqrt = linalg::identity(dim);
            self.p_c = vec![0.0; dim];
            self.p_sigma = vec![0.0; dim];
            self.resets = self.resets.saturating_add(1);
        }
        self.eigen_generation = self.generation;
    }

    /// Separable mode's decomposition: `B = I`, `D = √diag(C)`, with the same
    /// spectrum floor and reset-to-identity recovery as the full one. The
    /// `largest / MAX_CONDITION` diagonal floor is a port safety guard absent
    /// from `_sepcma.py`; it is inactive for well-conditioned covariances.
    /// Off-diagonal entries are zeroed, so `C` is diagonal by invariant.
    fn refresh_diagonal(&mut self) {
        let dim = self.dim;
        let mut diagonal: Vec<f64> = (0..dim).map(|i| linalg::at(&self.cov, dim, i, i)).collect();
        let largest = diagonal.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if dim == 0 || !linalg::all_finite(&diagonal) || !largest.is_finite() || largest <= 0.0 {
            self.cov = linalg::identity(dim);
            self.basis = linalg::identity(dim);
            self.scales = vec![1.0; dim];
            self.inv_sqrt = linalg::identity(dim);
            self.p_c = vec![0.0; dim];
            self.p_sigma = vec![0.0; dim];
            self.resets = self.resets.saturating_add(1);
        } else {
            let floor = largest / linalg::MAX_CONDITION;
            for value in &mut diagonal {
                *value = value.max(floor);
            }
            let mut cov = vec![0.0; dim.saturating_mul(dim)];
            for (i, value) in diagonal.iter().enumerate() {
                if let Some(slot) = cov.get_mut(i * dim + i) {
                    *slot = *value;
                }
            }
            self.cov = cov;
            self.basis = linalg::identity(dim);
            self.scales = diagonal.iter().map(|v| v.sqrt()).collect();
            self.inv_sqrt = linalg::inv_sqrt(&self.basis, &self.scales, dim);
        }
        self.eigen_generation = self.generation;
    }

    /// Restores the invariant that **every** persisted float is finite, `σ` is
    /// positive, the mean is in the box and the cached decomposition is usable.
    ///
    /// This is the structural half of the "no non-finite float in a state blob"
    /// trap: the arithmetic half is refusing a non-finite
    /// loss in [`after_trial`](Sampler::after_trial), which keeps `NaN` out of
    /// the equations in the first place. Together they make a `null` in the JSON
    /// payload unreachable rather than unlikely.
    pub(super) fn sanitize(&mut self) {
        let dim = self.dim;
        self.sanitize_sigma();
        self.sanitize_mean(dim);
        self.sanitize_paths(dim);
        self.sanitize_covariance(dim);
        self.sanitize_decomposition(dim);
        self.population.retain(|member| member.loss.is_finite());
        self.sanitize_margin(dim);
    }

    fn sanitize_sigma(&mut self) {
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            self.sigma = DEFAULT_INITIAL_SIGMA;
        }
        self.sigma = self.sigma.clamp(SIGMA_MIN, SIGMA_MAX);
    }

    fn sanitize_mean(&mut self, dim: usize) {
        for value in &mut self.mean {
            *value = if value.is_finite() {
                value.clamp(0.0, 1.0)
            } else {
                0.5
            };
        }
        if self.mean.len() != dim {
            self.mean.resize(dim, 0.5);
        }
    }

    fn sanitize_paths(&mut self, dim: usize) {
        for path in [&mut self.p_sigma, &mut self.p_c] {
            if path.len() != dim || !linalg::all_finite(path) {
                *path = vec![0.0; dim];
            }
        }
    }

    fn sanitize_covariance(&mut self, dim: usize) {
        if self.cov.len() != dim.saturating_mul(dim) || !linalg::all_finite(&self.cov) {
            self.cov = linalg::identity(dim);
            self.basis = linalg::identity(dim);
            self.scales = vec![1.0; dim];
            self.inv_sqrt = linalg::identity(dim);
            self.resets = self.resets.saturating_add(1);
        }
    }

    fn sanitize_decomposition(&mut self, dim: usize) {
        if self.basis.len() != dim.saturating_mul(dim)
            || !linalg::all_finite(&self.basis)
            || self.scales.len() != dim
            || !linalg::all_finite(&self.scales)
            || self.scales.iter().any(|s| *s <= 0.0)
        {
            self.basis = linalg::identity(dim);
            self.scales = vec![1.0; dim];
            self.inv_sqrt = linalg::identity(dim);
        }
        if self.inv_sqrt.len() != dim.saturating_mul(dim) || !linalg::all_finite(&self.inv_sqrt) {
            self.inv_sqrt = linalg::inv_sqrt(&self.basis, &self.scales, dim);
        }
    }

    fn sanitize_margin(&mut self, dim: usize) {
        if self.settings.margin {
            if self.margin_scale.len() != dim {
                self.margin_scale = vec![1.0; dim];
            }
            for value in &mut self.margin_scale {
                *value = if value.is_finite() && *value > 0.0 {
                    *value
                } else {
                    1.0
                };
            }
        } else if !self.margin_scale.is_empty() {
            self.margin_scale.clear();
        }
    }
}

fn weighted_step(weights: &[f64], steps: &[Vec<f64>], dim: usize) -> Vec<f64> {
    let mut result = vec![0.0; dim];
    for (k, weight) in weights.iter().enumerate() {
        let Some(step) = steps.get(k) else { continue };
        for i in 0..dim {
            if let Some(slot) = result.get_mut(i) {
                *slot += weight * step.get(i).copied().unwrap_or(0.0);
            }
        }
    }
    result
}

fn calculate_h_sigma(
    generation: u64,
    generation_offset: bool,
    c_sigma: f64,
    p_sigma_norm: f64,
    dim: usize,
    chi_n: f64,
) -> f64 {
    // Heaviside step: is the path length what a converging search would show?
    // The exponent is bounded so the conversion is total; past ~2^20 the
    // correction factor is 1 to every last bit anyway.
    // SepCMA increments its generation before testing h_sigma, so its
    // first update uses exponent 4. Preserve the historical exponent 2
    // unless the Optuna-compatible separable path is explicitly enabled.
    let offset = u64::from(generation_offset);
    let exponent = generation
        .saturating_add(1)
        .saturating_add(offset)
        .saturating_mul(2)
        .min(1 << 20);
    // Bound the exponent so conversion and `powi` are total; beyond 2^20 the
    // correction rounds to 1.0 at f64 precision.
    let exponent = i32::try_from(exponent).unwrap_or(i32::MAX);
    let correction = (1.0 - (1.0 - c_sigma).powi(exponent)).sqrt();
    let n = f64::from(u16::try_from(dim.max(1)).unwrap_or(u16::MAX));
    if correction > 0.0 && p_sigma_norm / correction < (1.4 + 2.0 / (n + 1.0)) * chi_n {
        1.0
    } else {
        0.0
    }
}

/// The Euclidean length of a vector.
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::calculate_h_sigma;

    #[test]
    fn h_sigma_uses_at_least_one_dimension_for_its_threshold() {
        let c_sigma: f64 = 0.5;
        let correction = (1.0 - (1.0 - c_sigma).powi(2)).sqrt();
        let p_sigma_norm = 2.8 * correction;

        let h_sigma = calculate_h_sigma(0, false, c_sigma, p_sigma_norm, 0, 1.0);
        assert!(
            h_sigma.abs() < f64::EPSILON,
            "zero dimensions use the one-dimensional threshold, 2.4 χₙ; h_sigma={h_sigma}"
        );
    }

    #[test]
    fn h_sigma_threshold_is_strict_at_the_boundary() {
        let threshold = 1.4 + 2.0 / 2.0;

        let h_sigma = calculate_h_sigma(0, false, 1.0, threshold, 1, 1.0);
        assert!(
            h_sigma.abs() < f64::EPSILON,
            "an exactly boundary-length path takes the zero branch; h_sigma={h_sigma}"
        );
    }

    #[test]
    fn h_sigma_is_zero_when_the_path_correction_is_zero() {
        let h_sigma = calculate_h_sigma(0, false, 0.0, 0.0, 1, 1.0);

        assert!(
            h_sigma.abs() < f64::EPSILON,
            "a zero correction cannot qualify the path; h_sigma={h_sigma}"
        );
    }
}
