//! A simulated training run reported by a scheduled trial.
//!
//! Pruners and population schedulers decide on intermediate reports, which a
//! closed-form function does not have. With a scheduler, or with DEHB, a trial
//! is therefore a short training run at its point `(x, y)`: its loss starts at
//! the problem's [`ceiling`](crate::problem::Problem::ceiling) and its gap to
//! `f(x, y)` shrinks quadratically to zero over [`STEPS`] steps. Each report
//! multiplies that gap by `1 + NOISE·u`, with `u ∈ [−1, 1)` drawn from the
//! trial's seed and the step, so curves wiggle like real ones without ever
//! reporting below `f`, and a full-length run ends exactly at `f`.
//!
//! Every function here is pure and uses only integer hashing and basic float
//! arithmetic, so the browser build reports the same curves as the host.

/// Steps in one full training run; also the top of the schedulers' ladder.
pub const STEPS: u64 = 9;

/// The relative noise on a report's gap to `f(x, y)`.
pub const NOISE: f64 = 0.5;

/// The training loss at `step` of a segment that started at `start` with loss
/// `start_loss` and converges to `value` at `horizon`. Past the horizon it
/// stays at `value`.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "step counts are at most a few dozen"
)]
pub fn loss(value: f64, start_loss: f64, start: u64, horizon: u64, step: u64) -> f64 {
    if step >= horizon || horizon <= start {
        return value;
    }
    let remaining = (horizon - step) as f64 / (horizon - start) as f64;
    value + (start_loss - value) * remaining * remaining
}

/// The value a trial reports at `step`: the training `loss` with deterministic
/// noise on its gap to `value`.
#[must_use]
pub fn reported(value: f64, loss: f64, trial_seed: u64, step: u64) -> f64 {
    value + (loss - value) * (1.0 + NOISE * unit_noise(trial_seed, step))
}

/// A value in `[−1, 1)` from `seed` and `step` (`SplitMix64` finalizer).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "a 53-bit integer converts to f64 exactly"
)]
pub fn unit_noise(seed: u64, step: u64) -> f64 {
    let mut z = seed ^ step.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::{NOISE, STEPS};

    #[test]
    fn a_full_run_descends_to_the_value_and_never_reports_below_it() {
        let (value, ceiling) = (3.5, 92.4);
        for seed in [0, 1, 42, u64::MAX] {
            let mut previous = ceiling;
            for step in 1..=STEPS {
                let clean = super::loss(value, ceiling, 0, STEPS, step);
                assert!(clean < previous && clean >= value, "{seed} {step}");
                previous = clean;
                let report = super::reported(value, clean, seed, step);
                assert!(report >= value, "{seed} {step}: {report}");
                assert!(report <= value + (clean - value) * (1.0 + NOISE));
            }
            assert_eq!(
                super::loss(value, ceiling, 0, STEPS, STEPS).to_bits(),
                value.to_bits()
            );
            assert_eq!(
                super::reported(value, value, seed, STEPS).to_bits(),
                value.to_bits()
            );
        }
    }

    #[test]
    fn resuming_a_segment_continues_the_same_curve() {
        let (value, ceiling) = (1.25, 40.0);
        for paused_at in 1..STEPS {
            let checkpoint = super::loss(value, ceiling, 0, STEPS, paused_at);
            for step in paused_at + 1..=STEPS {
                let whole = super::loss(value, ceiling, 0, STEPS, step);
                let resumed = super::loss(value, checkpoint, paused_at, STEPS, step);
                assert!(
                    (whole - resumed).abs() <= 1e-12 * ceiling,
                    "{paused_at} {step}"
                );
            }
        }
    }

    #[test]
    fn noise_is_in_range_and_varies() {
        let draws: Vec<f64> = (0..256).map(|step| super::unit_noise(42, step)).collect();
        assert!(draws.iter().all(|u| (-1.0..1.0).contains(u)));
        assert!(draws.iter().any(|u| *u > 0.5) && draws.iter().any(|u| *u < -0.5));
        assert_eq!(
            super::unit_noise(7, 3).to_bits(),
            super::unit_noise(7, 3).to_bits()
        );
        assert_ne!(
            super::unit_noise(7, 3).to_bits(),
            super::unit_noise(8, 3).to_bits()
        );
    }
}
