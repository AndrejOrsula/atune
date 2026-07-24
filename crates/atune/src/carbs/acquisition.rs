//! The CARBS acquisition: analytic Expected Improvement over a per-cost Pareto
//! baseline, maximized by a **Gaussian-ball local search** around the cost-vs-
//! performance Pareto frontier.
//!
//! This is the piece that makes the sampler CARBS rather than plain Bayesian
//! optimization. Where [`GpEi`](crate::gp::GpEi) scores a candidate's improvement
//! against the single global incumbent, CARBS scores it against
//! `best_mu = baseline_gp(predicted log-cost of the candidate)` — the best
//! performance the frontier has already reached *at that cost*. A candidate that
//! is predicted to be **cheap** is measured against the cheap end of the frontier
//! (a low bar, so a genuine improvement there scores high), while an expensive
//! candidate is measured against the expensive end (a high bar). That is what
//! steers the search toward good performance *per unit cost* instead of chasing
//! the globally-best-but-expensive optimum (`carbs.py:455-584`,
//! `utils.py:204-219`).
//!
//! # Expected Improvement, the analytic form
//!
//! For a posterior `N(μ, σ²)` over **oriented** performance (higher is better),
//! an incumbent `best_mu` and an exploration bias `ξ ≥ 0`,
//!
//! ```text
//! z  = (μ − best_mu − ξ) / σ
//! EI = σ·(φ(z) + z·Φ(z))
//! ```
//!
//! ([`expected_improvement`]). This is exactly the reference's simplified EI
//! (`utils.py:204-219`, whose `Re(wofz(−z·i/√2)) = erfcx(−z/√2)` gives
//! `Φ(z)/φ(z) = √(π/2)·erfcx(−z/√2)`, so `σ·φ(z)·(1 + z·√(π/2)·erfcx(−z/√2)) =
//! σ·(φ(z) + z·Φ(z))`). The **argmax** is taken over the numerically-stable
//! [`log_ei`](crate::gp::log_ei) of the same quantity (with `best_mu + ξ` as the
//! incumbent and [`Direction::Maximize`], since performance is oriented so higher
//! is better) — a candidate deep in the low-improvement tail underflows `EI` to an
//! exact `0` but keeps a finite, comparable `log EI`, the same mandate GP-EI rests
//! on. [`expected_improvement`] and `exp(log_ei(...))` agree in the safe regime,
//! which the module's own tests pin.
//!
//! # The Gaussian ball, and the mixture weight
//!
//! Candidates are drawn `θ ~ clamp(origin + N(0, r²·I))` in `[0, 1]^d` unit space
//! around each **origin** (a Pareto-frontier point), from a seeded
//! [`ChaCha8Rng`] — never ambient entropy. Each candidate's EI is
//! multiplied by a **prior ball weight** — the density of the mixture of the
//! per-origin Gaussians, `mean_j exp(−‖θ − o_j‖²/(2r²))` — exactly the reference's
//! `ei_value * probabilities` (`carbs.py:559-565`). It keeps the argmax inside the
//! basin the frontier spans rather than letting a lone high-variance corner of the
//! clamped box win on EI alone. The success-probability GP factor
//! (`carbs.py:562`) is deferred in v1 (its factor is a constant `1`), so the
//! acquisition is `EI × ball-weight`.

use crate::gp::{Gp, euclidean_distance, log_ei, log_std_normal_pdf, std_normal_cdf};
use atune_core::study::Direction;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

/// The analytic Expected Improvement `σ·(φ(z) + z·Φ(z))` of a posterior
/// `N(mu, sigma²)` over **oriented** performance against incumbent `best_mu`,
/// with exploration bias `bias`, where `z = (mu − best_mu − bias)/sigma`.
///
/// Returns `0.0` for a non-positive or non-finite `sigma`: a point the model
/// already knows exactly offers no *expected* improvement, which is the finite
/// counterpart of [`log_ei`]'s `−∞` sentinel (`exp(−∞) = 0`).
///
/// ```
/// use atune::carbs::expected_improvement;
///
/// // μ one σ above the incumbent (z = 1), no bias.
/// let ei = expected_improvement(1.5, 0.5, 1.0, 0.0);
/// assert!((ei - 0.541_657_735_293_843_15).abs() < 1e-12);
/// ```
#[must_use]
pub fn expected_improvement(mu: f64, sigma: f64, best_mu: f64, bias: f64) -> f64 {
    if !sigma.is_finite() || sigma <= 0.0 {
        return 0.0;
    }
    let z = (mu - best_mu - bias) / sigma;
    let phi = log_std_normal_pdf(z).exp();
    let cdf = std_normal_cdf(z);
    sigma * z.mul_add(cdf, phi)
}

/// The fitted surrogates the acquisition scores a candidate against.
///
/// `baseline_gp` is `Some` for cost-aware CARBS (the per-cost Pareto baseline
/// `log-cost → oriented performance`) and `None` for the **cost-blind ablation**,
/// where every candidate is scored against the single `global_best_oriented`
/// incumbent instead — the regression-bite that proves the win is the
/// cost-awareness and not the GP.
#[derive(Debug)]
pub(crate) struct Surrogates<'a> {
    /// The performance GP over oriented performance (higher is better).
    pub perf_gp: &'a Gp,
    /// The cost GP over `log(cost)`, used to predict a candidate's cost.
    pub cost_gp: &'a Gp,
    /// The 1-D per-cost baseline GP (`log-cost → oriented performance`), or
    /// `None` in the cost-blind ablation.
    pub baseline_gp: Option<&'a Gp>,
    /// The best oriented performance observed — the cost-blind incumbent.
    pub global_best_oriented: f64,
    /// The exploration bias `ξ`.
    pub exploration_bias: f64,
}

impl Surrogates<'_> {
    /// The `best_mu` a candidate at unit point `theta` is scored against: the
    /// per-cost baseline at the candidate's *predicted* log-cost (cost-aware), or
    /// the global incumbent (cost-blind).
    fn best_mu(&self, theta: &[f64]) -> f64 {
        match self.baseline_gp {
            Some(baseline) => {
                let predicted_log_cost = self.cost_gp.posterior(theta).0;
                baseline.posterior(&[predicted_log_cost]).0
            }
            None => self.global_best_oriented,
        }
    }

    /// The stable `log(EI × ball-weight)` acquisition score at `theta`.
    fn score(&self, theta: &[f64], origins: &[Vec<f64>], search_radius: f64) -> f64 {
        let (mean, variance) = self.perf_gp.posterior(theta);
        let sigma = variance.max(0.0).sqrt();
        let best_mu = self.best_mu(theta);
        let ei_log = log_ei(
            mean,
            sigma,
            best_mu + self.exploration_bias,
            Direction::Maximize,
        );
        ei_log + log_ball_weight(theta, origins, search_radius)
    }
}

/// The log of the Gaussian-mixture ball weight
/// `mean_j exp(−‖θ − o_j‖²/(2r²))`, evaluated with a log-sum-exp so it never
/// under/overflows. Empty origins (impossible in the caller) weigh `0` in log.
fn log_ball_weight(theta: &[f64], origins: &[Vec<f64>], search_radius: f64) -> f64 {
    if origins.is_empty() {
        return 0.0;
    }
    let inv_two_r2 = 1.0 / (2.0 * search_radius * search_radius);
    let logs = origins.iter().map(|origin| {
        let d = euclidean_distance(theta, origin);
        -(d * d) * inv_two_r2
    });
    let max = logs.clone().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum_exp: f64 = logs.map(|value| (value - max).exp()).sum();
    let count = f64::from(u32::try_from(origins.len()).unwrap_or(u32::MAX));
    max + sum_exp.ln() - count.ln()
}

/// Two standard-normal deviates from a pair of uniforms via Box–Muller. `u1` must
/// lie in `(0, 1]` so `ln u1` is finite; both outputs are finite for every
/// admissible input.
fn box_muller(u1: f64, u2: f64) -> (f64, f64) {
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = std::f64::consts::TAU * u2;
    let (sin, cos) = angle.sin_cos();
    (radius * cos, radius * sin)
}

/// Draws `dim` standard-normal deviates from `rng`, consuming exactly two
/// uniforms per pair in `(u1, u2)` order.
fn standard_normals(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(dim);
    while out.len() < dim {
        let u1 = 1.0 - rng.random::<f64>();
        let u2 = rng.random::<f64>();
        let (z0, z1) = box_muller(u1, u2);
        out.push(z0);
        if out.len() < dim {
            out.push(z1);
        }
    }
    out
}

/// Maximizes `log(EI × ball-weight)` over a seeded Gaussian-ball candidate set
/// around each `origin`, returning the winning unit point, or `None` if no
/// candidate scored finite (the caller then falls back to the space-filling
/// draw).
///
/// Every candidate is `clamp(origin + r·z)` with `z ~ N(0, I)` from `rng`, so the
/// whole search is a pure function of the seed the caller derived. The origins are
/// scored too, so a run never returns something strictly worse than a frontier
/// point on a degenerate model.
pub(crate) fn select_candidate(
    surrogates: &Surrogates<'_>,
    origins: &[Vec<f64>],
    dim: usize,
    search_radius: f64,
    candidates_per_origin: usize,
    rng: &mut ChaCha8Rng,
) -> Option<Vec<f64>> {
    let mut best: Option<(f64, Vec<f64>)> = None;
    let consider = |theta: Vec<f64>, best: &mut Option<(f64, Vec<f64>)>| {
        let score = surrogates.score(&theta, origins, search_radius);
        if score.is_finite() && best.as_ref().is_none_or(|(top, _)| score > *top) {
            *best = Some((score, theta));
        }
    };

    for origin in origins {
        // The origin itself: a valid (if usually low-EI) candidate, so the search
        // is never empty.
        consider(origin.clone(), &mut best);
        for _ in 0..candidates_per_origin {
            let z = standard_normals(rng, dim);
            let candidate: Vec<f64> = origin
                .iter()
                .zip(z.iter())
                .map(|(&o, &zi)| search_radius.mul_add(zi, o).clamp(0.0, 1.0))
                .collect();
            consider(candidate, &mut best);
        }
    }

    best.map(|(_, theta)| theta)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::excessive_precision,
    clippy::float_cmp,
    reason = "a unit test may unwrap and compare exact constants"
)]
mod tests {
    use super::Surrogates;
    use crate::gp::Gp;

    /// THE `best_mu` CHAIN GOLDEN. Pins the one line that makes
    /// CARBS cost-aware and that no other golden reaches: `Surrogates::best_mu`
    /// composes the COST GP (a candidate `θ` → its predicted log-cost) with the
    /// per-cost BASELINE GP (that log-cost → the frontier's performance there).
    /// The baseline→EI half is pinned in `carbs::tests`; this pins the cost-GP →
    /// baseline composition, so a swap of the two GPs — or feeding raw cost where
    /// log-cost is expected (the classic dropped-`ln` bug the units rest on) —
    /// reddens here rather than shipping green. References are an independent
    /// 60-dps `mpmath` chain of the two Matérn-5/2 posteriors.
    #[test]
    fn best_mu_composes_the_cost_and_baseline_gps() {
        // Cost GP: 2-D θ → log-cost, on three points.
        let cost_gp = Gp::with_hyperparameters(
            &[vec![0.2, 0.8], vec![0.6, 0.1], vec![0.9, 0.5]],
            &[0.0, 1.0, 2.0],
            0.7,
            1.0,
            1e-6,
        )
        .unwrap();
        // Baseline GP: 1-D log-cost → oriented performance, on the same log-costs.
        let baseline_gp = Gp::with_hyperparameters(
            &[vec![0.0], vec![1.0], vec![2.0]],
            &[0.5, 1.2, 1.5],
            0.7,
            1.0,
            1e-6,
        )
        .unwrap();

        let theta = [0.35, 0.4];
        // The intermediate the chain hinges on: the cost GP's predicted log-cost.
        let predicted_log_cost = cost_gp.posterior(&theta).0;
        assert!(
            (predicted_log_cost - 0.584_036_533_971_091_160_09).abs() < 1e-9,
            "predicted log-cost {predicted_log_cost:.18e}"
        );

        // The production composition. `perf_gp` is unused by `best_mu`; any GP fills
        // the field.
        let surrogates = Surrogates {
            perf_gp: &baseline_gp,
            cost_gp: &cost_gp,
            baseline_gp: Some(&baseline_gp),
            global_best_oriented: 0.0,
            exploration_bias: 0.0,
        };
        let best_mu = surrogates.best_mu(&theta);
        assert!(
            (best_mu - 0.879_015_679_367_537_668_87).abs() < 1e-9,
            "best_mu {best_mu:.18e}"
        );

        // Cost-blind: the baseline is dropped and `best_mu` is the global incumbent
        // verbatim, no GP composition.
        let blind = Surrogates {
            baseline_gp: None,
            global_best_oriented: 1.234,
            ..surrogates
        };
        assert_eq!(blind.best_mu(&theta), 1.234);
    }
}
