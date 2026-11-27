//! Two-objective tuning with a Pareto front.
//!
//! A study returns the **Pareto front**: configurations no other one beats on
//! every objective. This example uses [`Nsga2`] to trade off error and cost.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example multiobjective
//! ```
//!
//! # The parity block
//!
//! `cargo dev check-parity` compares the Rust and Python `atune-parity/1`
//! blocks, including float bits. The block reports the lowest-error front
//! member, with ties broken by trial number; the full front can vary.
//!
//! # The objectives
//!
//! `cost` is `width * depth`; `error` decreases with capacity and increases as
//! the learning rate moves from its optimum. That penalty creates dominated
//! trials; without it, all 48 trials were on the front. The current front is 9
//! of 48.
//!
//! Integer `depth` checks parity formatting for non-float parameters.

use std::sync::Arc;

use atune::{
    Budget, Direction, Error, FrozenTrial, Nsga2, Outcome, ParamValue, Result, Scale, Study,
    StudyConfig, TrialCtx,
};

const STUDY: &str = "multiobjective";

const TRIALS: u64 = 48;

/// One worker keeps the history-dependent sampler's run reproducible.
const THREADS: usize = 1;

const SEED: u64 = 42;

const SAMPLER: &str = "Nsga2";

/// Smaller than the default 50 so this 48-trial run can fill a generation.
const POPULATION: usize = 16;

const METRICS: [&str; 2] = ["error", "cost"];

/// The learning rate the error term is best at.
const LR_STAR: f64 = 0.1;

// --8<-- [start:objective]
/// Evaluates one configuration as `[error, cost]`.
///
/// Capacity reduces error and cost; a poor learning rate can waste capacity and
/// produce a dominated configuration.
fn evaluate(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let width = ctx.suggest_f64("width", 1.0..=64.0, Scale::Linear)?;
    let depth = ctx.suggest_int("depth", 1..=8, Scale::Linear)?;
    let lr = ctx.suggest_f64("lr", 0.001..=1.0, Scale::Linear)?;

    // `f64::from` on an `i32` is lossless. Python's `float(depth)` widens it the
    // same way, so both examples multiply the same numbers.
    let capacity = width * f64::from(i32::try_from(depth).unwrap_or(i32::MAX));
    let off = lr - LR_STAR;
    let error = 1.0 / (1.0 + capacity) + off * off;
    Ok(vec![error, capacity].into())
}
// --8<-- [end:objective]

// --8<-- [start:parity]
fn print_parity_block(best: &FrozenTrial, values: &[f64]) {
    println!("atune-parity/1");
    println!("study: {STUDY}");
    println!("seed: {SEED}");
    println!("trials: {TRIALS}");
    println!("sampler: {SAMPLER}");
    println!("best.number: {}", best.number.get());

    let mut metrics: Vec<(&str, f64)> = METRICS
        .iter()
        .copied()
        .zip(values.iter().copied())
        .collect();
    metrics.sort_by_key(|(name, _)| *name);
    for (name, value) in metrics {
        println!("best.value.{name}: {value:?}");
    }

    let mut params: Vec<(&String, &ParamValue)> = best.params.iter().collect();
    params.sort_by_key(|(name, _)| *name);
    for (name, param) in params {
        println!("best.param.{name}: {}", parity_value(*param));
    }
}

fn parity_value(value: ParamValue) -> String {
    match value {
        // `{}` on an `f64` prints `1` where Python's `repr` prints `1.0`; `{:?}`
        // is the shortest-round-trip spelling the two languages share. An `I64`
        // needs neither — `Display` already prints what `repr` does.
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
        .sampler(Arc::new(Nsga2::try_new_with_population_size(POPULATION)?))
        .create(
            StudyConfig::new(STUDY)
                .with_directions([Direction::Minimize, Direction::Minimize])?
                .with_metric_names(METRICS)?
                .with_seed(SEED),
        )?;

    study.optimize(evaluate)?;

    // Every configuration not dominated on either objective.
    let mut front = study.pareto_front()?;
    front.sort_by_key(|trial| trial.number);
    // --8<-- [end:study]

    if front.is_empty() {
        return Err(Error::NotFound(
            "a completed multi-objective study has a non-empty front".to_owned(),
        ));
    }

    println!("{TRIALS} trials, sampler {SAMPLER} (population {POPULATION}), seed {SEED}");
    println!("pareto front: {} of {TRIALS} trials", front.len());
    for trial in &front {
        let values = objective_vector(trial)?;
        println!(
            "  #{:2} error {:.6}  cost {:8.3}   width {:.3}  depth {}  lr {:.4}",
            trial.number.get(),
            values[0],
            values[1],
            param_f64(trial, "width")?,
            param_i64(trial, "depth")?,
            param_f64(trial, "lr")?,
        );
    }

    // Report the lowest-error front member, breaking ties by trial number.
    let best = front
        .iter()
        .min_by(|a, b| {
            let (left, right) = (first_objective(a), first_objective(b));
            left.total_cmp(&right).then(a.number.cmp(&b.number))
        })
        .ok_or_else(|| Error::NotFound("the front is empty".to_owned()))?;
    let values = objective_vector(best)?;
    println!("lowest-error member: #{}", best.number.get());

    // The parity check reads this block through the end of output.
    print_parity_block(best, values);
    Ok(())
}

/// A trial's objective vector, or an error naming the trial.
fn objective_vector(trial: &FrozenTrial) -> Result<&[f64]> {
    trial.values.as_deref().ok_or_else(|| {
        Error::NotFound(format!(
            "trial #{} is on the front but has no objective vector",
            trial.number.get()
        ))
    })
}

/// A trial's first objective, or infinity so a broken trial sorts last.
fn first_objective(trial: &FrozenTrial) -> f64 {
    trial
        .values
        .as_ref()
        .and_then(|values| values.first().copied())
        .unwrap_or(f64::INFINITY)
}

/// One float parameter, for the human-readable table.
///
/// `ParamValue`'s `Display` ignores a format precision (`{:.3}` on it prints the
/// whole value), so the table reads the number out rather than formatting the
/// wrapper. This keeps the Rust and Python tables identical.
fn param_f64(trial: &FrozenTrial, name: &str) -> Result<f64> {
    match trial.params.get(name) {
        Some(ParamValue::F64(value)) => Ok(*value),
        _ => Err(Error::NotFound(format!("trial has no float `{name}`"))),
    }
}

/// One integer parameter, for the human-readable table.
fn param_i64(trial: &FrozenTrial, name: &str) -> Result<i64> {
    match trial.params.get(name) {
        Some(ParamValue::I64(value)) => Ok(*value),
        _ => Err(Error::NotFound(format!("trial has no integer `{name}`"))),
    }
}
