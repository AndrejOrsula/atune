//! Multi-seed evaluation and a held-out re-evaluation.
//!
//! [`with_tune_seeds`] evaluates replicates per trial; [`with_test_seeds`]
//! reserves disjoint held-out seeds. Interquartile-mean aggregation limits lucky
//! seed effects, and [`reevaluate`] re-ranks the top trials. A different
//! test-ranked best signals overfitting to the tuning seeds.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example multiseed
//! ```
//!
//! # The parity block
//!
//! The Rust and Python versions print the same `atune-parity/1` block;
//! `cargo dev check-parity` compares every field, including floats **bit for
//! bit**.
//!
//! `best.*` reports the **test-ranked** best. Each trial is evaluated on three
//! tuning replicates, aggregated by interquartile mean; the top ten are
//! re-evaluated on two disjoint test seeds, aggregated, and ranked again. Thus
//! the full protocol affects the compared fields. The tune-ranked best and
//! overfit gaps appear above the block and are not compared.
//!
//! Two details make the objective reproducible and expose overfitting:
//!
//! - Seed noise comes from a `SplitMix64` finalizer over [`replicate_seed`], not
//!   a language RNG. Taking the top 53 bits and dividing by 2^53 uses exact
//!   integer arithmetic and the same operations in both languages.
//! - With [`Pairing::Paired`], tune seeds are shared across trials. Seed-only
//!   noise would add the same offset to every trial, leaving the ranking
//!   unchanged. Instead, each seed shifts the bowl's minimum, so a configuration
//!   can fit tuning seeds and miss held-out ones.
//!
//! [`with_tune_seeds`]: atune::SeedProtocol::with_tune_seeds
//! [`with_test_seeds`]: atune::SeedProtocol::with_test_seeds
//! [`reevaluate`]: atune::study::Study::reevaluate
//! [`replicate_seed`]: atune::objective::TrialCtx::replicate_seed

use atune::{
    Aggregate, Budget, Direction, Error, FrozenTrial, Outcome, Pairing, ParamValue, Result, Scale,
    SeedProtocol, Study, StudyConfig, TrialCtx,
};

/// The study's name, which is also the parity block's `study` field.
const STUDY: &str = "multiseed";

const TRIALS: u64 = 60;

/// One worker keeps this deterministic parity run reproducible.
const THREADS: usize = 1;

/// Root for all derived seeds.
const SEED: u64 = 42;

const SAMPLER: &str = "Random";

/// Tune replicates per trial.
const TUNE_SEEDS: u32 = 3;

/// Disjoint held-out seeds, used only by [`reevaluate`](Study::reevaluate).
const TEST_SEEDS: u32 = 2;

/// Replicate aggregation shown in the summary.
const AGGREGATE: &str = "iqm";

/// Number of tune-ranked trials to re-evaluate.
const TOP_K: usize = 10;

/// Where the bowl's minimum sits before any seed shifts it.
const TARGET: f64 = 0.7;

/// Width of the per-seed optimum range, `TARGET ± SHIFT_SPREAD / 2`.
/// Wide enough for held-out seeds to change the ranking.
const SHIFT_SPREAD: f64 = 2.0;

/// 2^53, the number of representable `f64` fractions in `[0, 1)`.
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

// --8<-- [start:objective]
/// Maps `unit = (z >> 11) / 2^53` to `SHIFT_SPREAD * (unit - 0.5)` around
/// [`TARGET`]. Wrapping arithmetic and division by 2^53 match in both arms;
/// 53 bits convert exactly to `f64`.
fn seed_shift(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    #[allow(
        clippy::cast_precision_loss,
        reason = "`z >> 11` is 53 bits, which an f64 holds exactly — that is the point of the shift"
    )]
    let unit = (z >> 11) as f64 / TWO_POW_53;
    SHIFT_SPREAD * (unit - 0.5)
}
// --8<-- [end:objective]

// --8<-- [start:parity]
/// Prints the `atune-parity/1` block.
fn print_parity_block(best: &FrozenTrial, value: f64) {
    println!("atune-parity/1");
    println!("study: {STUDY}");
    println!("seed: {SEED}");
    println!("trials: {TRIALS}");
    println!("sampler: {SAMPLER}");
    println!("best.number: {}", best.number.get());
    println!("best.value: {value:?}");

    let mut params: Vec<(&String, &ParamValue)> = best.params.iter().collect();
    params.sort_by_key(|(name, _)| *name);
    for (name, param) in params {
        println!("best.param.{name}: {}", parity_value(*param));
    }
}

fn parity_value(value: ParamValue) -> String {
    match value {
        // `{}` on an `f64` prints `1` where Python's `repr` prints `1.0`; `{:?}`
        // is the shortest-round-trip spelling the two languages share.
        ParamValue::F64(v) => format!("{v:?}"),
        other => other.to_string(),
    }
}
// --8<-- [end:parity]

fn main() -> Result<()> {
    // --8<-- [start:study]
    // Use this replicate's protocol seed for objective randomness.
    let objective = |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let x = ctx.suggest_f64("x", -5.0..=5.0, Scale::Linear)?;
        let distance = x - TARGET - seed_shift(ctx.replicate_seed());
        Ok((distance * distance).into())
    };

    let study = Study::builder()
        .parallelism(THREADS)
        .budget(Budget::new_with_trials(TRIALS))
        .seed_protocol(
            SeedProtocol::new()
                .with_tune_seeds(TUNE_SEEDS)
                .with_test_seeds(TEST_SEEDS)
                .with_aggregate(Aggregate::Iqm)
                // Paired tuning seeds enable common-random-number comparisons.
                .with_pairing(Pairing::Paired),
        )
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;

    study.optimize(objective)?;

    // Re-rank the top trials on disjoint test seeds.
    let report = study.reevaluate(objective, TOP_K)?;
    // --8<-- [end:study]

    let tune_best = study
        .best_trial()?
        .ok_or_else(|| Error::NotFound("no trial completed".to_owned()))?;
    let tune_value = tune_best
        .single_objective_value()
        .ok_or_else(|| Error::NotFound("the best trial has no objective value".to_owned()))?;
    let entry = *report
        .best_entry()
        .ok_or_else(|| Error::NotFound("the re-evaluation ranked no trial".to_owned()))?;

    println!("{TRIALS} trials, {TUNE_SEEDS} tune seeds + {TEST_SEEDS} test seeds, {AGGREGATE}");
    println!(
        "tune-ranked best : trial {}, value {tune_value:+.6}",
        tune_best.number.get()
    );
    println!(
        "test-ranked best : trial {} ({})",
        entry.number.get(),
        direction_label(report.direction)
    );
    println!("overfit gaps (tune -> test), top {TOP_K} by tune value:");
    for line in &report.entries {
        println!(
            "  trial {:3}: tune {:+.6}  test {:+.6}  gap {:+.6}",
            line.number.get(),
            line.tune_value,
            line.test_value,
            line.overfit_gap
        );
    }

    // Report the test-ranked trial and its test aggregate.
    let best = study.view()?.get(entry.number).cloned().ok_or_else(|| {
        Error::NotFound("the test-ranked best trial is not in the view".to_owned())
    })?;

    // Keep the parity block last; the comparator starts at its header.
    print_parity_block(&best, entry.test_value);
    Ok(())
}

/// The direction, spelled as the Python binding spells it.
const fn direction_label(direction: Direction) -> &'static str {
    match direction {
        Direction::Minimize => "minimize",
        Direction::Maximize => "maximize",
    }
}
