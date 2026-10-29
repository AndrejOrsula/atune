//! The time-varying GP proposal model and its copula target transform.

use super::super::TvGp;
use super::controller::TrainingRow;
use crate::gp::std_normal_cdf;

#[derive(Debug)]
pub(super) struct ProposalModel {
    pub(super) gp: TvGp,
    pub(super) time: f64,
    pub(super) context: f64,
}

impl ProposalModel {
    pub(super) fn new(
        data: &[TrainingRow],
        context: f64,
        time: f64,
        pending: &[Vec<f64>],
    ) -> Option<Self> {
        if data.is_empty() {
            return None;
        }
        let scale = |value: f64, context_axis: bool| {
            let mut lo = if context_axis { context } else { time };
            let mut hi = lo;
            for row in data {
                let x = if context_axis { row.context } else { row.time };
                lo = lo.min(x);
                hi = hi.max(x);
            }
            if lo.total_cmp(&hi).is_eq() {
                return 0.5;
            } // equivalent to +/-1e-8 equal bounds
            let span = hi - lo;
            if span.is_finite() {
                (value - lo) / span
            } else {
                (value / 2.0 - lo / 2.0) / (hi / 2.0 - lo / 2.0)
            }
        };
        let query_time = scale(time, false);
        let query_context = scale(context, true);
        let mut times: Vec<f64> = data.iter().map(|r| scale(r.time, false)).collect();
        let mut inputs: Vec<Vec<f64>> = data
            .iter()
            .map(|r| {
                let mut theta = r.theta.clone();
                theta.push(scale(r.context, true));
                theta
            })
            .collect();
        let copula = copula_standardize(&data.iter().map(|r| r.y).collect::<Vec<_>>());
        let gp = TvGp::try_new_with_noise(&times, &inputs, &copula).ok()?;
        let mean = copula.iter().sum::<f64>() / crate::gp::linalg::count_as_f64(copula.len());
        let std = (copula.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
            / crate::gp::linalg::count_as_f64(copula.len()))
        .sqrt();
        let std = if std > 1e-12 { std } else { 1.0 };
        let mut targets: Vec<f64> = copula.iter().map(|v| (v - mean) / std).collect();
        for point in pending {
            let mut theta = point.clone();
            theta.push(query_context);
            targets.push(gp.posterior_standardized(query_time, &theta).0);
            inputs.push(theta);
            times.push(query_time);
        }
        let gp = TvGp::try_new_with_hyperparameters(
            &times,
            &inputs,
            &targets,
            gp.epsilon(),
            gp.lengthscale(),
            1.0,
            gp.noise_variance(),
        )
        .ok()?;
        Some(Self {
            gp,
            time: query_time,
            context: query_context,
        })
    }

    pub(super) fn acquisition(&self, theta: &[f64]) -> f64 {
        let mut input = theta.to_vec();
        input.push(self.context);
        let (mean, variance) = self.gp.posterior_standardized(self.time, &input);
        -mean + 3.0 * (variance + self.gp.noise_variance()).sqrt()
    }
}

// Reference uses the upper rank for ties, not an averaged rank.
pub(super) fn copula_standardize(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .map(|&v| {
            let rank = values.iter().filter(|&&other| other <= v).count();
            normal_quantile(
                crate::gp::linalg::count_as_f64(rank)
                    / (crate::gp::linalg::count_as_f64(values.len()) + 1.0),
            )
        })
        .collect()
}

fn normal_quantile(p: f64) -> f64 {
    // Bisection of the existing libm-backed normal CDF: all ranks lie strictly
    // inside (0,1), and +/-10 covers every bounded proposal data set.
    let (mut low, mut high) = (-10.0, 10.0);
    for _ in 0..64 {
        let mid = (low + high) / 2.0;
        if std_normal_cdf(mid) < p {
            low = mid;
        } else {
            high = mid;
        }
    }
    (low + high) / 2.0
}
