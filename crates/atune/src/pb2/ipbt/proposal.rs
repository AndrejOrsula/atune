//! The time-varying GP proposal model and its copula target transform.

use super::super::TvGp;
use super::controller::TrainingRow;
use crate::gp::{self, Posterior, linalg};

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
        let time_axis = AxisSpan::of(time, data.iter().map(|r| r.time));
        let context_axis = AxisSpan::of(context, data.iter().map(|r| r.context));
        let query_time = time_axis.unit(time);
        let query_context = context_axis.unit(context);
        let mut times: Vec<f64> = data.iter().map(|r| time_axis.unit(r.time)).collect();
        let mut inputs: Vec<Vec<f64>> = data
            .iter()
            .map(|r| {
                let mut theta = r.theta.clone();
                theta.push(context_axis.unit(r.context));
                theta
            })
            .collect();
        let copula = copula_standardize(&data.iter().map(|r| r.y).collect::<Vec<_>>());
        let gp = TvGp::try_new_with_noise(&times, &inputs, &copula).ok()?;
        let mut targets = standardize(&copula);
        for point in pending {
            let mut theta = point.clone();
            theta.push(query_context);
            targets.push(gp.posterior_standardized(query_time, &theta).mean);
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
        let Posterior { mean, variance } = self.gp.posterior_standardized(self.time, &input);
        -mean + 3.0 * (variance + self.gp.noise_variance()).sqrt()
    }
}

/// One input axis's range over the training rows and the query point.
#[derive(Debug, Clone, Copy)]
struct AxisSpan {
    lo: f64,
    hi: f64,
}

impl AxisSpan {
    /// The range of `query` and every value of the axis.
    fn of(query: f64, values: impl Iterator<Item = f64>) -> Self {
        values.fold(
            Self {
                lo: query,
                hi: query,
            },
            |span, x| Self {
                lo: span.lo.min(x),
                hi: span.hi.max(x),
            },
        )
    }

    /// `value` mapped onto `[0, 1]` over the span; `0.5` when the span is a
    /// single point, which is equivalent to +/-1e-8 equal bounds.
    fn unit(self, value: f64) -> f64 {
        if self.lo.total_cmp(&self.hi).is_eq() {
            return 0.5;
        }
        let span = self.hi - self.lo;
        if span.is_finite() {
            (value - self.lo) / span
        } else {
            (value / 2.0 - self.lo / 2.0) / (self.hi / 2.0 - self.lo / 2.0)
        }
    }
}

/// `values` shifted to mean zero and scaled to unit population standard
/// deviation; a constant input keeps scale one.
fn standardize(values: &[f64]) -> Vec<f64> {
    let count = linalg::count_as_f64(values.len());
    let mean = values.iter().sum::<f64>() / count;
    let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / count).sqrt();
    let std = if std > 1e-12 { std } else { 1.0 };
    values.iter().map(|v| (v - mean) / std).collect()
}

// Reference uses the upper rank for ties, not an averaged rank.
pub(super) fn copula_standardize(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .map(|&v| {
            let rank = values.iter().filter(|&&other| other <= v).count();
            normal_quantile(linalg::count_as_f64(rank) / (linalg::count_as_f64(values.len()) + 1.0))
        })
        .collect()
}

fn normal_quantile(p: f64) -> f64 {
    // Bisection of the existing libm-backed normal CDF: all ranks lie strictly
    // inside (0,1), and +/-10 covers every bounded proposal data set.
    let (mut low, mut high) = (-10.0, 10.0);
    for _ in 0..64 {
        let mid = (low + high) / 2.0;
        if gp::std_normal_cdf(mid) < p {
            low = mid;
        } else {
            high = mid;
        }
    }
    (low + high) / 2.0
}

#[cfg(test)]
mod tests {
    use super::AxisSpan;

    /// Asserts `actual` is exactly `expected`, bit for bit.
    #[track_caller]
    fn assert_exact(actual: f64, expected: f64) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn an_axis_span_covers_the_query_and_every_value() {
        let span = AxisSpan::of(2.0, [4.0, 3.0, 6.0].into_iter());
        assert_exact(span.unit(2.0), 0.0);
        assert_exact(span.unit(6.0), 1.0);
        assert_exact(span.unit(3.0), 0.25);
        let below = AxisSpan::of(5.0, [1.0, 3.0].into_iter());
        assert_exact(below.unit(1.0), 0.0);
        assert_exact(below.unit(5.0), 1.0);
    }

    #[test]
    fn a_point_span_maps_to_the_middle() {
        let span = AxisSpan::of(3.0, [3.0, 3.0].into_iter());
        assert_exact(span.unit(3.0), 0.5);
        assert_exact(span.unit(7.0), 0.5);
    }

    #[test]
    fn an_overflowing_span_halves_before_subtracting() {
        let span = AxisSpan::of(-f64::MAX, [f64::MAX].into_iter());
        assert_exact(span.unit(0.0), 0.5);
        assert_exact(span.unit(f64::MAX), 1.0);
        assert_exact(span.unit(-f64::MAX), 0.0);
    }

    #[test]
    fn standardize_uses_the_population_deviation() {
        assert_eq!(super::standardize(&[1.0, 3.0]), vec![-1.0, 1.0]);
        assert_exact(
            super::standardize(&[2.0, 4.0, 6.0, 8.0])[3],
            3.0 / 5.0_f64.sqrt(),
        );
        assert_eq!(super::standardize(&[5.0, 5.0]), vec![0.0, 0.0]);
    }

    /// A deviation at the `1e-12` floor counts as constant: the values are
    /// only shifted, never scaled up by it.
    #[test]
    fn a_deviation_at_the_floor_keeps_scale_one() {
        let floor = [-1e-12, 1e-12];
        let standardized = super::standardize(&floor);
        assert_exact(standardized[0], -1e-12);
        assert_exact(standardized[1], 1e-12);
    }
}
