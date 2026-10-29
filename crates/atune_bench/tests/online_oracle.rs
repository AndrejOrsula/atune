//! The online-tuner ablation — the honest evaluation.
//!
//! The in-loop [`OnlineTuner`](atune_core::online::OnlineTuner) exists to solve a
//! problem a study-loop tuner cannot: a reward whose optimum **moves during a
//! single run**, where no fixed hyperparameter is right the whole way
//! ([`online_bench`](atune_bench::online_bench) builds exactly that — a knob
//! whose ideal value drifts across three regimes). This oracle drives three
//! strategies over the same reward realizations and makes two kinds of claim, in
//! the verification discipline of `docs/project/contributing.md#numerical-validation`:
//!
//! 1. **A mechanical, seed-free claim, asserted HARD.** On the *noise-free*
//!    instance the online UCB tuner tracks each regime's optimum and therefore
//!    beats the best fixed arm **in hindsight** — a deterministic fact that holds
//!    with no randomness at all (the "lead with the structural property"
//!    lesson). It selects all three optima; a fixed choice, by definition, one.
//! 2. **A quality claim, asserted only in the form that survives a sweep.** Over
//!    64 noisy seeds the online tuner's total return beats static's on the
//!    overwhelming majority of seeds — asserted as a *rate with headroom* below
//!    the measured value, never per-seed dominance — with the margins measured
//!    and the full ablation table printed. The PBT-lite baseline rides along,
//!    reported honestly whichever way it falls.
//!
//! The pinned configuration (window 14, `c = 0.4`, noise 0.25, PBT period 6) was
//! chosen from a measured grid; the numbers quoted in the asserts are what that
//! grid reported, and the thresholds sit well below them.

#![expect(
    clippy::print_stdout,
    clippy::cast_precision_loss,
    reason = "an integration oracle casts tiny counts and prints margins"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration oracle compares exact reproduced values"
)]

use atune_bench::online_bench::N_ROUNDS;

/// The pinned sliding-window length.
const WINDOW: u32 = 14;
/// The pinned UCB exploration constant.
const C: f64 = 0.4;
/// The pinned PBT-lite perturbation period.
const PERIOD: u32 = 6;
/// The pinned noise amplitude for the sweep.
const NOISE: f64 = 0.25;
/// The sweep width.
const N_SEEDS: u64 = 64;

/// The lead claim — the mechanical, **seed-free** one: on the noise-free problem
/// the online tuner tracks the drifting optimum and beats the best fixed arm.
///
/// Measured: online total 80.25 vs static 75.00 (margin +5.25); three distinct
/// arms selected; per-regime optimal-arm fraction ≈ [0.73, 0.63, 0.73].
#[test]
fn online_tracks_the_drift_and_beats_the_best_fixed_arm_noise_free() {
    let online = atune_bench::online_bench::run_online(WINDOW, C, 0.0, 0);
    let (static_arm, static_total) = atune_bench::online_bench::run_static_best(0.0, 0);

    // The hindsight-best fixed arm is a *single* arm; the online tuner uses all
    // three regime optima. This is the adaptivity a fixed choice cannot have.
    assert_eq!(
        online.distinct_arms, 3,
        "the online tuner selects all three regime optima (adaptive), \
         while the best fixed strategy uses arm {static_arm} alone"
    );

    // It tracks: in every regime it spends a majority of rounds on that regime's
    // optimal arm (measured ≥ 0.63; a non-adaptive or wrong-sign bandit could not).
    for (regime, &frac) in online.per_regime_optimal_frac.iter().enumerate() {
        assert!(
            frac > 0.5,
            "regime {regime}: online is on the optimal arm a majority of the time \
             (measured ≈ {frac:.2})"
        );
    }

    // And so it beats the strongest static baseline outright — deterministically,
    // no seed involved (measured margin ≈ +5.25).
    assert!(
        online.total > static_total,
        "online {:.2} beats the best fixed arm {static_total:.2} on the non-stationary problem",
        online.total
    );
}

/// The quality claim as a distribution, plus the printed ablation table
/// (the in-repo artifact).
///
/// Measured over 64 seeds at noise 0.25: online beats static on **64/64** seeds
/// (worst per-seed margin +3.25); mean totals online 80.12 / static 74.93 /
/// pbt-lite 69.35. The asserts sit well below those numbers.
#[test]
fn online_beats_static_over_a_seed_sweep_with_the_table_printed() {
    let mut rows = Vec::with_capacity(usize::try_from(N_SEEDS).unwrap());
    for seed in 0..N_SEEDS {
        rows.push(atune_bench::online_bench::ablation_row(
            seed, NOISE, WINDOW, C, PERIOD,
        ));
    }

    let mut wins_over_static = 0_u64;
    let mut wins_over_pbt = 0_u64;
    let mut worst_static_margin = f64::INFINITY;
    let (mut sum_online, mut sum_static, mut sum_pbt) = (0.0_f64, 0.0_f64, 0.0_f64);
    for row in &rows {
        if row.online > row.static_best {
            wins_over_static += 1;
        }
        if row.online > row.pbt_lite {
            wins_over_pbt += 1;
        }
        worst_static_margin = worst_static_margin.min(row.online - row.static_best);
        sum_online += row.online;
        sum_static += row.static_best;
        sum_pbt += row.pbt_lite;
    }
    let n = N_SEEDS as f64;
    let (mean_online, mean_static, mean_pbt) = (sum_online / n, sum_static / n, sum_pbt / n);

    // ---- the ablation table --------------------------------
    println!(
        "\nonline-tuner ablation — non-stationary in-loop tuning \
         ({N_ROUNDS} rounds, 3 drifting regimes; window={WINDOW}, c={C}, noise={NOISE})"
    );
    println!(" seed |   online |   static | pbt-lite | online-static");
    println!("------+----------+----------+----------+--------------");
    for row in rows.iter().take(12) {
        println!(
            " {:>4} | {:>8.3} | {:>8.3} | {:>8.3} | {:>+8.3}",
            row.seed,
            row.online,
            row.static_best,
            row.pbt_lite,
            row.online - row.static_best
        );
    }
    println!("  ... | (52 more seeds) ...");
    println!("------+----------+----------+----------+--------------");
    println!(
        " mean | {mean_online:>8.3} | {mean_static:>8.3} | {mean_pbt:>8.3} | {:>+8.3}",
        mean_online - mean_static
    );
    println!(
        "online>static on {wins_over_static}/{N_SEEDS} seeds \
         (worst per-seed margin {worst_static_margin:+.3}); \
         online>pbt-lite on {wins_over_pbt}/{N_SEEDS} seeds"
    );

    // ---- the asserted, sweep-surviving properties --------------------------
    // HARD, aggregate: the mean online return beats the mean static return.
    assert!(
        mean_online > mean_static,
        "mean online return {mean_online:.3} beats mean static {mean_static:.3}"
    );
    // A win-*rate* with real headroom below the measured 64/64 (assert 85%).
    assert!(
        wins_over_static * 100 >= N_SEEDS * 85,
        "online beats static on the overwhelming majority of seeds \
         (measured {wins_over_static}/{N_SEEDS})"
    );
    // PBT-lite is the weaker baseline on this discrete-optimum problem (its
    // multiplicative knob chases the drift poorly): assert online is at least
    // competitive on the majority, and let the printed margin carry the rest.
    assert!(
        wins_over_pbt * 100 >= N_SEEDS * 75,
        "online is at least competitive with PBT-lite on most seeds \
         (measured {wins_over_pbt}/{N_SEEDS})"
    );
}

/// The whole ablation is a pure function of its inputs: identical rows both times.
#[test]
fn the_ablation_is_deterministic() {
    for seed in [0_u64, 7, 31, 63] {
        assert_eq!(
            atune_bench::online_bench::ablation_row(seed, NOISE, WINDOW, C, PERIOD),
            atune_bench::online_bench::ablation_row(seed, NOISE, WINDOW, C, PERIOD),
            "seed {seed} replays identically"
        );
    }
    // The online run itself, twice.
    assert_eq!(
        atune_bench::online_bench::run_online(WINDOW, C, NOISE, 5),
        atune_bench::online_bench::run_online(WINDOW, C, NOISE, 5),
        "the online run is reproducible"
    );
    assert_eq!(
        atune_bench::online_bench::run_pbt_lite(PERIOD, NOISE, 5),
        atune_bench::online_bench::run_pbt_lite(PERIOD, NOISE, 5),
        "the PBT-lite run is reproducible"
    );
}
