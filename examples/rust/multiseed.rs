//! Multi-seed evaluation and a held-out re-evaluation.
//!
//! RL configurations overfit their tuning seeds. atune makes the fix
//! first-class: [`with_tune_seeds`] replicates per trial and
//! [`with_test_seeds`] disjoint held-out seeds, aggregated (here with the
//! interquartile mean, robust to a lucky seed). [`reevaluate`] re-ranks the best
//! trials on the held-out seeds — and the test-ranked best can differ from the
//! tune-ranked best, which *is* the overfitting signal.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example multiseed
//! ```
//!
//! # The parity block
//!
//! `examples/python/multiseed.py` is this same program in Python, and both
//! versions end by printing the same `atune-parity/1` block. `cargo dev
//! check-parity` runs both and compares the two blocks field by field, floats
//! **bit for bit**.
//!
//! `best.*` here is the **test-ranked** best — the study's honest answer, not the
//! tune-ranked one. That is deliberate: it puts the whole protocol upstream of
//! every compared field. To print those three lines a run has to fan each trial
//! into three tune replicates under the protocol's seeds, aggregate them with the
//! interquartile mean, rank the trials on that aggregate to pick the top ten,
//! re-evaluate each of those under two disjoint test seeds, aggregate again and
//! re-rank. A change anywhere in that chain moves the block. The tune-ranked best
//! and the per-configuration overfit gaps are printed above the block, where a
//! reader can see them and the comparator ignores them.
//!
//! Making the two arms agree took two changes to the objective, and both are
//! worth reading before writing your own:
//!
//! - **The seed noise is derived arithmetically from the seed atune hands you**,
//!   not drawn from a language RNG. Python's `random.gauss` draws from a
//!   process-global Mersenne Twister that nothing seeds, and `std` has no
//!   Mersenne Twister at all — no two libraries agree on how to turn one into a
//!   Gaussian either. So the noise is a `SplitMix64` finalizer over
//!   [`replicate_seed`] and a division by 2^53: exact integer arithmetic and one
//!   exact division, spelled identically in both arms.
//! - **The noise has to interact with the configuration**, or the example shows
//!   nothing. Under the default [`Pairing::Paired`] the tune seeds are *common
//!   across trials* (common random numbers, the variance reduction that makes
//!   small fans useful), so noise that depended on the seed alone would add the
//!   **same** offset to every trial's aggregate: every overfit gap identical, and
//!   the test ranking a copy of the tune ranking. Here each seed shifts the
//!   *location* of the bowl's minimum instead — every seed's environment has its
//!   own optimum, which is what an RL seed actually does — so a configuration can
//!   fit the tune seeds and miss the held-out ones.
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

/// How many configurations to evaluate.
const TRIALS: u64 = 60;

/// How many of them to evaluate at a time.
const THREADS: usize = 1;

/// The seed that makes this run reproducible — every derived seed comes from it.
const SEED: u64 = 42;

/// The sampler this study runs under, for the parity block.
///
/// Written out rather than queried: building the study *without* `.sampler(…)`
/// is what selects the default `Random`, and the `Sampler` trait exposes no name
/// for a printer to ask for.
const SAMPLER: &str = "Random";

/// Tune replicates per trial: the fan the sampler's objective is aggregated over.
const TUNE_SEEDS: u32 = 3;

/// Disjoint held-out seeds, used only by [`reevaluate`](Study::reevaluate).
const TEST_SEEDS: u32 = 2;

/// How the replicates of one trial become one number, for the summary line.
const AGGREGATE: &str = "iqm";

/// How many tune-ranked trials are re-evaluated on the held-out seeds.
const TOP_K: usize = 10;

/// Where the bowl's minimum sits before any seed shifts it.
const TARGET: f64 = 0.7;

/// The width of the per-seed shift of that minimum: each seed's optimum lands in
/// `TARGET ± SHIFT_SPREAD / 2`.
///
/// Deliberately wide. A narrow spread would let one configuration be best on
/// every seed, and this example would then have nothing to show; at this width
/// the held-out seeds disagree with the tune ranking, which is the phenomenon.
const SHIFT_SPREAD: f64 = 2.0;

/// 2^53, the number of representable `f64` fractions in `[0, 1)`.
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

// --8<-- [start:objective]
/// Where this seed puts the bowl's minimum, relative to [`TARGET`].
///
/// A `SplitMix64` finalizer over `seed`, its top 53 bits divided by 2^53 to give a
/// fraction in `[0, 1)`, mapped onto `±SHIFT_SPREAD / 2`. Every step is exact —
/// wrapping 64-bit integer arithmetic, then one division by a power of two — so
/// the Python arm's unbounded-integer version produces the same bits rather than
/// approximately the same number. `z >> 11` leaves 53 bits, which is exactly what
/// an `f64` can hold without rounding.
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
/// Prints the `atune-parity/1` block: the last thing this program writes, and
/// the only part `cargo dev check-parity` reads.
///
/// One `key: value` per line, one space after the colon, the fixed keys first
/// and the `best.param.*` lines last — **sorted here, by name**, rather than
/// left to the iteration order of whatever map holds the parameters.
///
/// `best` is the test-ranked trial and `value` its **test** aggregate (see the
/// module header). Floats print with `{:?}`, which is shortest-round-trip: the
/// text parses back to the same bits on the other side.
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

/// One parameter value, spelled so that Python's `repr` of the same value is
/// byte-identical.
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
    // `replicate_seed` is the seed *this replicate* must run under — common
    // across trials inside a fan, disjoint from the test seeds. A reproducible
    // objective takes all of its randomness from it and none from ambient
    // entropy.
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
                // The default, written out because it is one of the protocol's
                // four decisions: trials share tuning seeds (common random
                // numbers), so comparisons subtract the seed's contribution.
                .with_pairing(Pairing::Paired),
        )
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;

    study.optimize(objective)?;

    // Re-rank the top tune-ranked trials on the disjoint test seeds.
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

    // The honest answer: the test-ranked trial, and its test aggregate.
    let best = study.view()?.get(entry.number).cloned().ok_or_else(|| {
        Error::NotFound("the test-ranked best trial is not in the view".to_owned())
    })?;

    // Last, always: the comparator starts at the header line and ignores
    // everything a reader-friendly example prints above it.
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
