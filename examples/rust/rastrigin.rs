//! Tunes the 2-D Rastrigin function.
//!
//! The cosine-rippled bowl has minimum `f(0, 0) = 0`. Random search approaches
//! it despite local minima.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example rastrigin
//! ```
//!
//! The fixed seed gives the same best trial on every run. For stateless
//! samplers, trial *n* depends only on `(study seed, n, space)`.
//!
//! # The parity block
//!
//! `cargo dev check-parity` compares the Rust and Python `atune-parity/1`
//! fields: trial number, objective, and parameters, including float bits.
//!
//! Keep the arithmetic identical in Rust and Python:
//!
//! - Do not use fused multiply-add: `x.mul_add(x, c)` rounds once. Python before
//!   3.13 has no `math.fma`.
//! - Add left to right with `(acc + 10.0) + …`; floating-point addition is not
//!   associative.
//!
//! `cos` uses platform `libm`, so results can vary by machine. Run both examples
//! on the same machine. The committed Rust reference records the platform.

use atune::{Budget, Error, FrozenTrial, ParamValue, Result, Scale, Study, StudyConfig};
use std::f64::consts;

const STUDY: &str = "rastrigin";

const TRIALS: u64 = 256;

const THREADS: usize = 4;

const SEED: u64 = 42;

const SAMPLER: &str = "Random";

/// 2π, matching the Python example's `math.tau` value.
const TAU: f64 = consts::TAU;

// --8<-- [start:objective]
/// The Rastrigin function, `f(x) = 10n + Σ xᵢ² − 10·cos(2π·xᵢ)`.
fn rastrigin(xs: &[f64]) -> f64 {
    xs.iter()
        .fold(0.0, |acc, &x| acc + 10.0 + (x * x - 10.0 * (TAU * x).cos()))
}
// --8<-- [end:objective]

// --8<-- [start:parity]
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
        // `{}` on an `f64` prints `1` where Python's `repr` prints `1.0`, and
        // both are shortest-round-trip; `{:?}` is the spelling the two
        // languages share. This example's space is float-only, so the other
        // kinds are here for completeness. This example uses only floats.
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

    // The parity check reads this block through the end of output.
    print_parity_block(&best, value);
    Ok(())
}
