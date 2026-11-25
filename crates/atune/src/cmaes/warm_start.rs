//! Warm starting CMA-ES from a related study's trials (WS-CMA-ES).
//!
//! Nomura, Watanabe, Akimoto, Ozaki and Onishi, *Warm Starting CMA-ES for
//! Hyperparameter Optimization*, AAAI 2021 — the method behind Optuna's
//! `CmaEsSampler(source_trials=...)` (`optuna/samplers/_cmaes.py`, which calls
//! the `cmaes` package's `get_warm_start_mgd` with its default `γ = 0.1` and
//! `α = 0.1`).
//!
//! # The estimate
//!
//! The source trials are mapped into the live space's unit hypercube, ranked by
//! direction-normalized loss, and the best `⌊γ·N⌋` of them, `x₁ … x_k`, define
//! a Gaussian through the KL-optimal fit with an isotropic prior:
//!
//! ```text
//! μ = (1/k) Σ xᵢ
//! Σ = α²·I + (1/k) Σ xᵢ xᵢᵀ − μ μᵀ
//! σ₀ = det(Σ)^(1/(2d)),    C₀ = Σ / det(Σ)^(1/d)
//! ```
//!
//! so `σ₀²·C₀ = Σ` and `det C₀ = 1`. The search then starts from
//! `N(μ, σ₀²·C₀)` instead of the centre of the box with `C = I`.

use super::linalg;
use atune_core::error::{Error, Result};
use atune_core::space::{Assignment, Distribution, SpaceSchema};
use atune_core::study::Direction;
use atune_core::trial::{FrozenTrial, TrialState};
use std::collections::BTreeMap;

/// One usable source trial: its parameters, their recorded distributions and
/// its finite single objective value.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Source {
    /// The parameters the source trial evaluated.
    params: Assignment,
    /// The distributions the source trial recorded for them.
    distributions: BTreeMap<String, Distribution>,
    /// The raw objective value (normalized against the live direction later).
    value: f64,
}

/// The completed, single-objective trials with a finite value, in input order.
///
/// What Optuna keeps too (`TrialState.COMPLETE`), minus the trials whose value
/// could never be ranked.
pub(super) fn sources(trials: impl IntoIterator<Item = FrozenTrial>) -> Vec<Source> {
    trials
        .into_iter()
        .filter(|trial| trial.state == TrialState::Complete)
        .filter_map(|trial| {
            let value = trial.single_objective_value()?;
            value.is_finite().then_some(Source {
                params: trial.params,
                distributions: trial.distributions,
                value,
            })
        })
        .collect()
}

/// The warm-start distribution: unit-space mean, step size and covariance
/// (row-major `d × d`, determinant one).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Estimate {
    /// `μ`.
    pub mean: Vec<f64>,
    /// `σ₀ = det(Σ)^(1/(2d))`.
    pub sigma: f64,
    /// `C₀ = Σ / det(Σ)^(1/d)`.
    pub cov: Vec<f64>,
}

/// Maps the sources into the unit hypercube of the driven parameters.
///
/// A source contributes only if its parameter and recorded distribution name
/// sets exactly match the live search space and every value is contained by
/// the corresponding live distribution. This mirrors Optuna's
/// `_is_compatible_search_space` key-set test before transforming a source
/// trial; distribution kinds are not compared.
fn unit_points(
    sources: &[Source],
    space: &SpaceSchema,
    driven: &[String],
    direction: Direction,
) -> Vec<(Vec<f64>, f64)> {
    sources
        .iter()
        .filter_map(|source| {
            if !source_matches_space(source, space) {
                return None;
            }
            let coords: Vec<f64> = driven
                .iter()
                .map(|name| {
                    let live = space.distribution(name)?;
                    live.to_unit(source.params.get(name)?).ok()
                })
                .collect::<Option<_>>()?;
            let loss = match direction {
                Direction::Minimize => source.value,
                Direction::Maximize => -source.value,
            };
            Some((coords, loss))
        })
        .collect()
}

fn source_matches_space(source: &Source, space: &SpaceSchema) -> bool {
    source.params.len() == space.len()
        && source.distributions.len() == space.len()
        && space.iter().all(|spec| {
            source.params.contains(spec.name()) && source.distributions.contains_key(spec.name())
        })
}

/// `⌊len·γ⌋`, computed without a lossy integer cast reaching the result.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "len·γ with γ in (0, 1] is clamped into [0, len] and floored before \
              the conversion back, so it is exact and in range"
)]
fn top_count(len: usize, gamma: f64) -> usize {
    let target = (len as f64 * gamma).floor();
    if !target.is_finite() || target < 1.0 {
        return 0;
    }
    (target as usize).min(len)
}

/// The warm-start distribution for the live space.
///
/// # Errors
///
/// [`Error::Sampler`] when no source is compatible with the driven parameters,
/// when `⌊γ·N⌋` selects no source at all (the reference asserts the same), or
/// when the estimated covariance cannot be decomposed.
pub(super) fn estimate(
    sources: &[Source],
    space: &SpaceSchema,
    driven: &[String],
    direction: Direction,
    gamma: f64,
    alpha: f64,
) -> Result<Estimate> {
    let mut points = unit_points(sources, space, driven, direction);
    if points.is_empty() {
        return Err(Error::Sampler(format!(
            "cma-es warm start found no matching source trial: none of the {} usable \
             source(s) has the live search space's parameter and distribution names and values \
             inside its support for driven parameters {driven:?}",
            sources.len()
        )));
    }
    // Stable on a total order: tied losses keep the caller's order.
    points.sort_by(|a, b| a.1.total_cmp(&b.1));
    let k = top_count(points.len(), gamma);
    if k == 0 {
        return Err(Error::Sampler(format!(
            "cma-es warm start selects the best floor({gamma}·{}) = 0 source trial(s); pass at \
             least {} compatible source trials",
            points.len(),
            (1.0 / gamma).ceil()
        )));
    }
    let top = points.get(..k).unwrap_or(&points);
    estimate_top(top, driven.len(), alpha)
}

fn estimate_top(top: &[(Vec<f64>, f64)], dim: usize, alpha: f64) -> Result<Estimate> {
    let k_f = f64::from(u32::try_from(top.len()).unwrap_or(u32::MAX));
    let (mean, second) = moments(top, dim, k_f);
    let mut sigma_matrix = regularized_covariance(&mean, &second, dim, k_f, alpha);
    linalg::symmetrize(&mut sigma_matrix, dim);

    let decomposition = linalg::decompose(&sigma_matrix, dim).ok_or_else(|| {
        Error::Sampler("cma-es warm start produced a covariance that cannot be decomposed".into())
    })?;
    let (sigma, cov) = scale_covariance(&sigma_matrix, &decomposition.scales, dim);
    if !(sigma.is_finite() && sigma > 0.0 && linalg::all_finite(&cov) && linalg::all_finite(&mean))
    {
        return Err(Error::Sampler(
            "cma-es warm start produced a non-finite distribution".into(),
        ));
    }
    Ok(Estimate { mean, sigma, cov })
}

fn moments(top: &[(Vec<f64>, f64)], dim: usize, k_f: f64) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0; dim];
    let mut second = vec![0.0; dim.saturating_mul(dim)];
    for (x, _) in top {
        for i in 0..dim {
            let xi = x.get(i).copied().unwrap_or(0.0);
            if let Some(slot) = mean.get_mut(i) {
                *slot += xi;
            }
            for j in 0..dim {
                if let Some(slot) = second.get_mut(i * dim + j) {
                    *slot += xi * x.get(j).copied().unwrap_or(0.0);
                }
            }
        }
    }
    for value in &mut mean {
        *value /= k_f;
    }
    (mean, second)
}

fn regularized_covariance(
    mean: &[f64],
    second: &[f64],
    dim: usize,
    k_f: f64,
    alpha: f64,
) -> Vec<f64> {
    let prior = alpha * alpha;
    let mut sigma_matrix = vec![0.0; dim.saturating_mul(dim)];
    for i in 0..dim {
        for j in 0..dim {
            let mi = mean.get(i).copied().unwrap_or(0.0);
            let mj = mean.get(j).copied().unwrap_or(0.0);
            let diagonal = if i == j { prior } else { 0.0 };
            if let Some(slot) = sigma_matrix.get_mut(i * dim + j) {
                *slot = diagonal + linalg::at(second, dim, i, j) / k_f - mi * mj;
            }
        }
    }
    sigma_matrix
}

fn scale_covariance(sigma_matrix: &[f64], scales: &[f64], dim: usize) -> (f64, Vec<f64>) {
    // ln det Σ = Σ ln λ_k = 2 Σ ln D_k; the logarithm keeps a 64-dimensional
    // determinant of α²-sized eigenvalues from underflowing.
    let log_det: f64 = scales.iter().map(|s| 2.0 * s.ln()).sum();
    let dim_f = f64::from(u32::try_from(dim.max(1)).unwrap_or(u32::MAX));
    let sigma = (log_det / (2.0 * dim_f)).exp();
    let normalizer = (-log_det / dim_f).exp();
    let cov: Vec<f64> = sigma_matrix.iter().map(|v| v * normalizer).collect();
    (sigma, cov)
}

#[cfg(test)]
mod tests {
    use super::{Source, estimate};
    use atune_core::error::Error;
    use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
    use atune_core::study::Direction;
    use std::collections::BTreeMap;
    use std::iter;

    fn space() -> SpaceSchema {
        SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap()
    }

    fn source(params: Assignment, distributions: BTreeMap<String, Distribution>) -> Source {
        Source {
            params,
            distributions,
            value: 1.0,
        }
    }

    fn params_with_x() -> Assignment {
        iter::once(("x", ParamValue::F64(0.25))).collect()
    }

    fn x_distribution() -> Distribution {
        Distribution::try_new_with_float(0.0, 1.0).unwrap()
    }

    #[test]
    fn estimate_returns_the_warm_start_distribution_for_a_single_source() {
        // With one selected x = 0.25 source and α = 0.1, the hand-derived
        // distribution is μ = 0.25, σ = 0.1, and C = [1].
        let result = estimate(
            &[source(
                params_with_x(),
                iter::once(("x".to_owned(), x_distribution())).collect(),
            )],
            &space(),
            &["x".to_owned()],
            Direction::Minimize,
            1.0,
            0.1,
        )
        .expect("a matching finite source defines a warm-start distribution");

        assert_eq!(result.mean[0].to_bits(), 0.25_f64.to_bits());
        assert!((result.sigma - 0.1).abs() < 1e-15);
        assert!((result.cov[0] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn estimate_rejects_an_extra_source_parameter() {
        let params = [
            ("x", ParamValue::F64(0.25)),
            ("extra", ParamValue::F64(0.5)),
        ]
        .into_iter()
        .collect();
        let distributions = iter::once(("x".to_owned(), x_distribution())).collect();

        let result = estimate(
            &[source(params, distributions)],
            &space(),
            &["x".to_owned()],
            Direction::Minimize,
            1.0,
            0.1,
        );

        assert!(
            matches!(result, Err(Error::Sampler(message)) if message.contains("no matching source trial"))
        );
    }

    #[test]
    fn estimate_rejects_an_extra_source_distribution() {
        let params = params_with_x();
        let distributions = [
            ("x".to_owned(), x_distribution()),
            ("extra".to_owned(), x_distribution()),
        ]
        .into_iter()
        .collect();

        let result = estimate(
            &[source(params, distributions)],
            &space(),
            &["x".to_owned()],
            Direction::Minimize,
            1.0,
            0.1,
        );

        assert!(
            matches!(result, Err(Error::Sampler(message)) if message.contains("no matching source trial"))
        );
    }

    #[test]
    fn estimate_rejects_a_distribution_missing_a_live_name() {
        let params = params_with_x();
        let distributions = iter::once(("other".to_owned(), x_distribution())).collect();

        let result = estimate(
            &[source(params, distributions)],
            &space(),
            &["x".to_owned()],
            Direction::Minimize,
            1.0,
            0.1,
        );

        assert!(
            matches!(result, Err(Error::Sampler(message)) if message.contains("no matching source trial"))
        );
    }
}
