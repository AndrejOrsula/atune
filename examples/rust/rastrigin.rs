//! Tunes the 2-D Rastrigin function, as a program.
//!
//! The Rastrigin function has a cosine-rippled quadratic bowl, with minimum
//! `f(0, 0) = 0`. Random search approaches the minimum despite local minima.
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
//! The Python and Rust versions print the same `atune-parity/1` block: trial
//! number, objective, and parameters at full precision.
//! `cargo dev check-parity` compares each field, including floats **bit for
//! bit**.
//!
//! Bitwise parity depends on two arithmetic details:
//!
//! - **No fused multiply-add:** `x.mul_add(x, c)` rounds once, unlike `x * x + c`;
//!   Python before 3.13 has no `math.fma`. The forms happen to agree here, but
//!   the example does not rely on that.
//! - **Left-to-right summation:** both arms use `(acc + 10.0) + …`. Floating-
//!   point addition is not associative; Rust `fold` and the explicit Python
//!   accumulation preserve the same grouping.
//!
//! `cos` uses platform libm, which need not be correctly rounded. Compare the
//! arms **on one machine**; the committed Rust golden names its platform.

use atune::{Budget, Error, FrozenTrial, ParamValue, Result, Scale, Study, StudyConfig};
use std::f64::consts;

/// The study's name, which is also the parity block's `study` field.
const STUDY: &str = "rastrigin";

const TRIALS: u64 = 256;

const THREADS: usize = 4;

const SEED: u64 = 42;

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

    // Keep the parity block last; the comparator starts at its header.
    print_parity_block(&best, value);
    Ok(())
}
