//! Two objectives at once: a Pareto front, not a winner.
//!
//! A multi-objective study optimises a *vector*. Nothing in it is "the best
//! trial": the answer is the **Pareto front** — the set of configurations no
//! other configuration beats on every objective at once. Here a model is tuned
//! for two objectives that genuinely conflict, error and cost, with [`Nsga2`]
//! doing the ranking and the crowding-distance spread.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example multiobjective
//! ```
//!
//! # The parity block
//!
//! `examples/python/multiobjective.py` is this same program in Python, and both
//! versions end by printing the same `atune-parity/1` block. `cargo dev
//! check-parity` runs both and compares the two blocks field by field, floats
//! **bit for bit**.
//!
//! A multi-objective block prints `best.value.<metric-name>` in place of
//! `best.value`, sorted by metric name — so this one carries `best.value.cost`
//! and `best.value.error`. Two things follow, and the second is a real limit
//! rather than a preference:
//!
//! - **The block needs one trial, and a front has no single best.** This example
//!   prints the front's **lowest-error member**, ties broken by trial number: a
//!   defensible answer ("the most accurate configuration nobody beats outright")
//!   and a deterministic one. It is *a* point on the front, chosen by the
//!   example, and the whole front is printed above the block.
//! - **The front itself is not compared.** The block's key set is fixed, so its
//!   size and its members cannot be spelled in it, and an invented key would be
//!   compared as *text* — where Rust and Python spell the same float differently
//!   (`1e-7` against `1e-07`) and a true run would go red. The comparison
//!   therefore covers one member of the front rather than the front. What saves
//!   this from being cosmetic is that the member is *selected* by the front:
//!   NSGA-II's population, its non-domination ranking and the dominance filter
//!   all run upstream of the three numbers that get compared. The front's size is
//!   printed and eyeballed, not gated.
//!
//! # The objectives
//!
//! `cost` is capacity, `width * depth` — nothing else. `error` falls with
//! capacity *and* rises with a badly chosen learning rate. That second term is
//! what makes the front interesting: without it every trial would trade error
//! against cost along one curve and **nothing would ever be dominated** —
//! measured, an earlier version of this example put all 48 trials on the front,
//! which is a Pareto front the way a list is a tree. With it, a trial with the
//! same capacity but a worse learning rate is dominated outright, and the front
//! is 9 of 48.
//!
//! `depth` is an integer parameter, and it is the reason this pair is worth
//! running: it is the first example whose parity block carries a non-float
//! parameter, so it checks that `5` and `5` agree where `5.0` and `5` would not.

use std::sync::Arc;

use atune::{
    Budget, Direction, Error, FrozenTrial, Nsga2, Outcome, ParamValue, Result, Scale, Study,
    StudyConfig, TrialCtx,
};

/// The study's name, which is also the parity block's `study` field.
const STUDY: &str = "multiobjective";

/// How many configurations to evaluate.
const TRIALS: u64 = 48;

/// How many of them to evaluate at a time. NSGA-II is history-dependent — it
/// breeds the next generation from the ranked population it can see — so a
/// parity example runs one worker.
const THREADS: usize = 1;

/// The seed that makes this run reproducible.
const SEED: u64 = 42;

/// The sampler this study runs under, for the parity block.
const SAMPLER: &str = "Nsga2";

/// The generation size. Smaller than the default 50 on purpose: a population that
/// never fills cannot breed, and 48 trials would not fill 50.
const POPULATION: usize = 16;

/// The objectives, in the order the objective function returns them.
const METRICS: [&str; 2] = ["error", "cost"];

/// The learning rate the error term is best at.
const LR_STAR: f64 = 0.1;

// --8<-- [start:objective]
/// Evaluates one configuration, returning `[error, cost]`.
///
/// Capacity buys accuracy and costs money; the learning rate buys accuracy for
/// free. A configuration that wastes its capacity on a bad learning rate is
/// dominated by one that does not, which is what gives the front a shape.
fn evaluate(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let width = ctx.suggest_f64("width", 1.0..=64.0, Scale::Linear)?;
    let depth = ctx.suggest_int("depth", 1..=8, Scale::Linear)?;
    let lr = ctx.suggest_f64("lr", 0.001..=1.0, Scale::Linear)?;

    // `f64::from` on an `i32` is lossless; the Python arm's `float(depth)` is the
    // same widening, so both arms multiply the same two numbers.
    let capacity = width * f64::from(i32::try_from(depth).unwrap_or(i32::MAX));
    let off = lr - LR_STAR;
    let error = 1.0 / (1.0 + capacity) + off * off;
    Ok(vec![error, capacity].into())
}
// --8<-- [end:objective]

// --8<-- [start:parity]
/// Prints the `atune-parity/1` block, in its multi-objective form.
///
/// `best.value.<metric>` in place of `best.value`, **sorted here by metric
/// name** exactly as the parameters are sorted by parameter name: the block's
/// order is the printer's job, not the study's.
///
/// Floats print with `{:?}`, which is shortest-round-trip. An integer parameter
/// prints as an integer — `ParamValue::I64`'s `Display` is `5`, and Python's
/// `repr(5)` is the same, where a float-formatted `5.0` would not match.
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

/// One parameter value, spelled so that Python's `repr` of the same value is
/// byte-identical.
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

    // The answer: every configuration nothing else beats on both objectives.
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

    // A front has no single best, so the block reports the one this example
    // names: lowest error, ties by trial number.
    let best = front
        .iter()
        .min_by(|a, b| {
            let (left, right) = (first_objective(a), first_objective(b));
            left.total_cmp(&right).then(a.number.cmp(&b.number))
        })
        .ok_or_else(|| Error::NotFound("the front is empty".to_owned()))?;
    let values = objective_vector(best)?;
    println!("lowest-error member: #{}", best.number.get());

    // Last, always: the comparator starts at the header line and ignores
    // everything a reader-friendly example prints above it.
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
/// wrapper — which is also what keeps this arm's table identical to the Python
/// arm's.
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
