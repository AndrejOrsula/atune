//! The online-tuner ablation's driver: a synthetic **non-stationary** in-loop
//! tuning problem and three strategies compared on it.
//!
//! The whole point of an in-loop tuner is a reward whose optimum **moves during
//! training** — a single fixed hyperparameter cannot be right the whole way. So
//! the problem here is a knob `x ∈ [0, 1]` whose ideal value drifts across three
//! equal regimes, and the reward is how close the knob sits to that moving target:
//!
//! ```text
//! x*(round) = ARMS[(round / REGIME_LEN) mod 3]      // the drifting optimum
//! reward    = 1 − (x − x*(round))²  + noise·ξ(seed, round)
//! ```
//!
//! Three strategies are driven over the **same** reward realizations (same seed ⇒
//! same noise), so the comparison is fair:
//!
//! - **online** — an [`OnlineTuner`] with the clustered sliding-window UCB
//!   [`Mabc`] policy over the discrete `ARMS`; it should *track* the drift.
//! - **static** — the single best fixed arm **in hindsight** (the strongest
//!   static baseline: it already knows which one arm maximizes total reward).
//! - **pbt-lite** — an [`OnlineTuner`] with the [`PbtLite`] continuous-knob
//!   policy, chasing the drift by perturbation.
//!
//! Everything is a pure function of `(seed, noise)`; on the noise-free instance
//! it is a pure function of nothing, so the mechanical claims are seed-free
//! (`docs/concepts/determinism.md`). The `online_oracle` integration test
//! turns these reports into the seed-sweep ablation.

use crate::synthetic;
use atune_core::online::{Mabc, OnlineTuner, PbtLite};
use atune_core::study::Direction;

/// The three candidate knob values — also the three regime optima, so the best
/// arm rotates `0 → 1 → 2` across the run.
pub const ARMS: [f64; 3] = [0.0, 0.5, 1.0];

/// The number of rounds per regime.
pub const REGIME_LEN: u64 = 30;

/// The number of regimes (and distinct optima) in one run.
pub const N_REGIMES: u64 = 3;

/// The total number of rounds in one run.
pub const N_ROUNDS: u64 = REGIME_LEN * N_REGIMES;

/// The regime (and therefore the optimal arm index) active at `round`.
#[must_use]
pub fn optimal_arm(round: u64) -> usize {
    // `round / REGIME_LEN` is 0,1,2,…; wrap into the three regimes.
    usize::try_from((round / REGIME_LEN) % N_REGIMES).unwrap_or(0)
}

/// The drifting optimum `x*(round)`.
#[must_use]
pub fn x_star(round: u64) -> f64 {
    ARMS[optimal_arm(round)]
}

/// The reward for placing the knob at `x` on `round`, under noise `noise_amp`
/// keyed by `seed`. Noise-free when `noise_amp == 0` (then `seed` is ignored).
#[must_use]
pub fn reward(round: u64, x: f64, noise_amp: f64, seed: u64) -> f64 {
    let gap = x - x_star(round);
    let base = gap.mul_add(-gap, 1.0); // 1 − gap²
    if noise_amp == 0.0 {
        base
    } else {
        noise_amp.mul_add(unit_noise(seed, round), base)
    }
}

/// The arm index whose value equals `x` (the online tuner only ever suggests an
/// arm value), or `ARMS.len()` if it matches none (never, in practice).
#[expect(
    clippy::float_cmp,
    reason = "x is one of the exact ARMS values the tuner suggested, so equality is exact"
)]
fn arm_index_of(x: f64) -> usize {
    ARMS.iter().position(|&v| v == x).unwrap_or(ARMS.len())
}

/// What one online run produced.
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineReport {
    /// The total reward accumulated over the run.
    pub total: f64,
    /// The number of distinct arms the tuner selected across the run — its
    /// *adaptivity* (a static strategy would report 1).
    pub distinct_arms: usize,
    /// Per regime, the fraction of that regime's rounds on which the tuner chose
    /// the regime's optimal arm — its *tracking* quality.
    pub per_regime_optimal_frac: [f64; 3],
}

/// Runs the online UCB tuner over the drift problem and reports its behaviour.
///
/// `window` is the sliding-window length and `c` the UCB exploration constant.
///
/// # Panics
///
/// If the tuner configuration is invalid (it is not — `window ≥ 1`, finite arms).
#[must_use]
#[expect(
    clippy::expect_used,
    reason = "the tuner config is a compile-time constant and always valid"
)]
pub fn run_online(window: u32, c: f64, noise_amp: f64, seed: u64) -> OnlineReport {
    let mut tuner = OnlineTuner::builder()
        .cluster("x", &ARMS)
        .policy(Mabc::new_with_ucb(window).exploration(c))
        .direction(Direction::Maximize)
        .build()
        .expect("valid online tuner configuration");

    let mut total = 0.0_f64;
    let mut chosen = [false; ARMS.len()];
    let mut regime_hits = [0_u64; 3];
    for round in 0..N_ROUNDS {
        let x = {
            let choice = tuner.suggest();
            choice.value_at(0).unwrap_or(f64::NAN)
        };
        let arm = arm_index_of(x);
        if let Some(seen) = chosen.get_mut(arm) {
            *seen = true;
        }
        if arm == optimal_arm(round)
            && let Some(hits) = regime_hits.get_mut(optimal_arm(round))
        {
            *hits += 1;
        }
        let r = reward(round, x, noise_amp, seed);
        tuner.observe(r);
        total += r;
    }

    let per_regime = f64::from(u32::try_from(REGIME_LEN).unwrap_or(u32::MAX));
    OnlineReport {
        total,
        distinct_arms: chosen.iter().filter(|seen| **seen).count(),
        per_regime_optimal_frac: [
            f64::from(u32::try_from(regime_hits[0]).unwrap_or(u32::MAX)) / per_regime,
            f64::from(u32::try_from(regime_hits[1]).unwrap_or(u32::MAX)) / per_regime,
            f64::from(u32::try_from(regime_hits[2]).unwrap_or(u32::MAX)) / per_regime,
        ],
    }
}

/// The **best fixed arm in hindsight** and its total reward.
///
/// For each arm, the total reward if that arm were used every round under this
/// seed's noise; returns the best arm. This is the strongest static baseline —
/// it already knows the single best constant choice.
#[must_use]
pub fn run_static_best(noise_amp: f64, seed: u64) -> StaticBest {
    let mut best = StaticBest {
        arm: 0,
        total: f64::NEG_INFINITY,
    };
    for (arm, &x) in ARMS.iter().enumerate() {
        let total: f64 = (0..N_ROUNDS)
            .map(|round| reward(round, x, noise_amp, seed))
            .sum();
        if total > best.total {
            best = StaticBest { arm, total };
        }
    }
    best
}

/// The best fixed arm in hindsight, from [`run_static_best`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticBest {
    /// The arm's index into the arm grid.
    pub arm: usize,
    /// Its total reward over every round.
    pub total: f64,
}

/// Runs the PBT-lite continuous-knob tuner over the drift problem; returns its
/// total reward. The knob's feasible range is `[0, 1]` and it starts mid-range.
///
/// # Panics
///
/// If the tuner configuration is invalid (it is not).
#[must_use]
#[expect(
    clippy::expect_used,
    reason = "the tuner config is a compile-time constant and always valid"
)]
pub fn run_pbt_lite(period: u32, noise_amp: f64, seed: u64) -> f64 {
    // Values ordered so the knob starts at 0.5 (the multiplicative perturbation
    // cannot escape a start of exactly 0.0); lo/hi come from the min/max = [0,1].
    let mut tuner = OnlineTuner::builder()
        .cluster("x", &[0.5, 0.0, 1.0])
        .policy(PbtLite::new(period))
        .direction(Direction::Maximize)
        .build()
        .expect("valid PBT-lite tuner configuration");

    let mut total = 0.0_f64;
    for round in 0..N_ROUNDS {
        let x = {
            let choice = tuner.suggest();
            choice.value_at(0).unwrap_or(f64::NAN)
        };
        let r = reward(round, x, noise_amp, seed);
        tuner.observe(r);
        total += r;
    }
    total
}

/// One seed's ablation row: the total reward each strategy achieved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AblationRow {
    /// The seed this row was measured on.
    pub seed: u64,
    /// The online UCB tuner's total reward.
    pub online: f64,
    /// The best-fixed-arm (hindsight) total reward.
    pub static_best: f64,
    /// The PBT-lite tuner's total reward.
    pub pbt_lite: f64,
}

/// Measures all three strategies on one seed with a shared configuration.
#[must_use]
pub fn ablation_row(seed: u64, noise_amp: f64, window: u32, c: f64, period: u32) -> AblationRow {
    AblationRow {
        seed,
        online: run_online(window, c, noise_amp, seed).total,
        static_best: run_static_best(noise_amp, seed).total,
        pbt_lite: run_pbt_lite(period, noise_amp, seed),
    }
}

/// A bounded deterministic wobble in `[-1, 1)`, keyed by `(seed, round)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "only the top 53 bits are taken, which form an exact f64 mantissa"
)]
fn unit_noise(seed: u64, round: u64) -> f64 {
    let hashed =
        synthetic::splitmix64(seed ^ synthetic::splitmix64(round.wrapping_add(0x9e37_79b9)));
    let unit = (hashed >> 11) as f64 / ((1_u64 << 53) as f64);
    2.0_f64.mul_add(unit, -1.0)
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "unit tests compare exact constants")]
mod tests {
    use super::ARMS;

    #[test]
    fn the_optimum_drifts_across_three_regimes() {
        assert_eq!(super::optimal_arm(0), 0);
        assert_eq!(super::optimal_arm(29), 0);
        assert_eq!(super::optimal_arm(30), 1);
        assert_eq!(super::optimal_arm(60), 2);
        assert_eq!(super::x_star(0), ARMS[0]);
        assert_eq!(super::x_star(45), ARMS[1]);
    }

    #[test]
    fn reward_peaks_at_the_moving_optimum() {
        // On the noise-free instance the best arm scores the full 1.0 each round.
        for round in [0, 15, 30, 59, 60, 89] {
            let opt = ARMS[super::optimal_arm(round)];
            assert_eq!(super::reward(round, opt, 0.0, 0), 1.0);
            for &x in &ARMS {
                assert!(super::reward(round, x, 0.0, 0) <= super::reward(round, opt, 0.0, 0));
            }
        }
    }

    #[test]
    fn noise_free_run_is_seed_independent() {
        let a = super::run_online(10, 0.7, 0.0, 1);
        let b = super::run_online(10, 0.7, 0.0, 999);
        assert_eq!(a, b, "no noise ⇒ the run does not depend on the seed");
    }

    #[test]
    fn static_best_is_the_middle_arm_on_the_symmetric_noise_free_problem() {
        // Arm 1 (x = 0.5) is closest on average to a symmetric drift, so it is the
        // hindsight-best fixed arm; assert the total is finite and it beats arm 0.
        let super::StaticBest { arm, total } = super::run_static_best(0.0, 0);
        assert_eq!(arm, 1, "the middle arm is the best fixed choice");
        assert!(
            total < 90.0,
            "no fixed arm is optimal every one of the 90 rounds"
        );
    }
}
