//! Tunes the 2-D Rastrigin function, as a program.
//!
//! Rastrigin is the standard multimodal benchmark: a quadratic bowl with a
//! cosine ripple laid over it, minimised at the origin with `f(0, 0) = 0` and
//! littered with local minima that a hill climber falls into. Random search
//! does not solve it; it does get close enough to show that the loop works.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example rastrigin
//! ```
//!
//! The seed is fixed, so the printed best trial is the same on every run and
//! on any number of threads: for the stateless samplers the parameters of
//! trial number *n* are a pure function of `(study seed, n, space)`.
//!
//! # The parity block
//!
//! `examples/python/rastrigin.py` is this same program in Python, and both
//! versions end by printing the same `atune-parity/1` block — the trial number,
//! the objective value and every parameter, at full precision.
//! `cargo dev check-parity` runs both and compares the two blocks field by
//! field, floats **bit for bit**. "The same seed gives the same answer in both
//! languages" is therefore a test, not a claim in a README.
//!
//! Two things about the arithmetic follow from that, and neither is obvious
//! from reading the objective:
//!
//! - **No fused multiply-add.** `x.mul_add(x, c)` is the spelling a Rust author
//!   reaches for, and it is a *different computation* from `x * x + c`: the
//!   fused instruction rounds once where the separate multiply and add round
//!   twice. Python has no `math.fma` before 3.13, so the Python arm cannot
//!   spell the fused form at all. The two spellings happen to agree at these
//!   inputs — that is a property of these numbers, not of the expression, so
//!   this example does not lean on it.
//! - **The sum is grouped left to right in both arms**, `(acc + 10.0) + …`.
//!   Floating-point addition is not associative, so the grouping is part of the
//!   answer and not a matter of taste. In Rust that is what `fold` does; the
//!   Python arm spells the same accumulation out rather than using `+=`, which
//!   would group the other way.
//!
//! `cos` is still the platform's libm, which is not required to be correctly
//! rounded, so the two arms are compared **on one machine**, and the committed
//! Rust golden names the platform it was blessed on.

use atune::{Budget, Error, FrozenTrial, ParamValue, Result, Scale, Study, StudyConfig};
use std::f64::consts;

/// The study's name, which is also the parity block's `study` field.
const STUDY: &str = "rastrigin";

/// How many configurations to evaluate.
const TRIALS: u64 = 256;

/// How many of them to evaluate at a time.
const THREADS: usize = 4;

/// The seed that makes this run reproducible.
const SEED: u64 = 42;

/// The sampler this study runs under, for the parity block.
///
/// Written out rather than queried: building the study *without* `.sampler(…)`
/// is what selects the default `Random`, and the `Sampler` trait exposes no name
/// for a printer to ask for.
const SAMPLER: &str = "Random";

/// 2π — the same `f64` the Python arm gets from `math.tau`.
const TAU: f64 = consts::TAU;

// --8<-- [start:objective]
/// The Rastrigin function, `f(x) = 10n + Σ xᵢ² − 10·cos(2π·xᵢ)`.
///
/// The `10n` term is folded in per dimension, which avoids counting the
/// dimensions through a lossy `usize`-to-`f64` cast. `x * x` is written out
/// rather than fused into `x.mul_add(x, …)` so that the Python arm computes the
/// identical expression (see the module header).
fn rastrigin(xs: &[f64]) -> f64 {
    xs.iter()
        .fold(0.0, |acc, &x| acc + 10.0 + (x * x - 10.0 * (TAU * x).cos()))
}
// --8<-- [end:objective]

// --8<-- [start:parity]
/// Prints the `atune-parity/1` block: the last thing this program writes, and
/// the only part `cargo dev check-parity` reads.
///
/// One `key: value` per line, one space after the colon, the fixed keys first
/// and the `best.param.*` lines last — **sorted here, by name**, rather than
/// left to the iteration order of whatever map holds the parameters. The
/// block's contract is the printer's job.
///
/// Floats print with `{:?}`, which is shortest-round-trip: the text parses back
/// to the same bits on the other side. A precision-limited format like `{:.6}`
/// would throw the comparison away, which is why the human-readable summary
/// above the block is *not* what the gate reads.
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
        // `{}` on an `f64` prints `1` where Python's `repr` prints `1.0`, and
        // both are shortest-round-trip; `{:?}` is the spelling the two
        // languages share. This example's space is float-only, so the other
        // kinds are here for completeness rather than exercised by the gate.
        ParamValue::F64(v) => format!("{v:?}"),
        other => other.to_string(),
    }
}
// --8<-- [end:parity]

fn main() -> Result<()> {
    // --8<-- [start:study]
    let study = Study::builder()
        .parallelism(THREADS)
        .budget(Budget::new_with_trials(TRIALS))
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;

    study.optimize(|ctx| {
        let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
        let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
        Ok(rastrigin(&[x, y]).into())
    })?;
    // --8<-- [end:study]

    let best = study
        .best_trial()?
        .ok_or_else(|| Error::NotFound("no trial completed".to_owned()))?;
    let value = best
        .single_objective_value()
        .ok_or_else(|| Error::NotFound("the best trial has no objective value".to_owned()))?;

    println!("{TRIALS} trials on {THREADS} threads, seed {SEED} (minimum: 0 at x = y = 0)");
    println!("best trial #{}: f = {value:.6}", best.number.get());
    for (name, param) in &best.params {
        println!("  {name} = {param}");
    }

    // Last, always: the comparator starts at the header line and ignores
    // everything a reader-friendly example prints above it.
    print_parity_block(&best, value);
    Ok(())
}
