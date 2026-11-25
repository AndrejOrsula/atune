//! Grows an open search range when the seed's initial guess excludes the optimum.
//!
//! The range starts at `[0, 10]`, while the optimum is `x = 100`. It can grow
//! upward to 200 as the best trials crowd the bound; each trial retains the
//! range it used. With one worker and a fixed seed, growth is reproducible. The
//! Python twin prints the same parity block, including the growth trajectory,
//! checked bit for bit by `cargo dev check-parity`.

use std::sync::Arc;

use atune::space::{Distribution, Open, ParamValue};
use atune::trial::FrozenTrial;
use atune::{Budget, Error, Result, Study, StudyConfig, Tpe};

const STUDY: &str = "open-range";
const SEED: u64 = 7;
const TRIALS: u64 = 120;
const SAMPLER: &str = "Tpe";

// --8<-- [start:objective]
/// Minimised at `x = 100` — far above the seed range's ceiling of `10`.
fn objective(x: f64) -> f64 {
    let d = x - 100.0;
    d * d
}
// --8<-- [end:objective]

// --8<-- [start:parity]
/// Prints the parity block, including the recorded upper bound.
fn print_parity_block(best: &FrozenTrial, value: f64) {
    println!("atune-parity/1");
    println!("study: {STUDY}");
    println!("seed: {SEED}");
    println!("trials: {TRIALS}");
    println!("sampler: {SAMPLER}");
    println!("best.number: {}", best.number.get());
    println!("best.value: {value:?}");
    if let Some(Distribution::Float { high, .. }) = best.distributions.get("x") {
        println!("live.high: {high:?}");
    }
    let mut params: Vec<(&String, &ParamValue)> = best.params.iter().collect();
    params.sort_by_key(|(name, _)| *name);
    for (name, param) in params {
        if let ParamValue::F64(v) = param {
            println!("best.param.{name}: {v:?}");
        }
    }
}
// --8<-- [end:parity]

fn main() -> Result<()> {
    // --8<-- [start:study]
    let study = Study::builder()
        // TPE concentrates promising trials near a bound, where growth fires.
        .sampler(Arc::new(Tpe::new()))
        .budget(Budget::new_with_trials(TRIALS))
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;

    study.optimize(|ctx| {
        // Declare the `[0, 10]` seed range; only the upper bound can grow, to 200.
        let x =
            ctx.suggest_open_f64("x", Open::new_with_linear(0.0..=10.0).up().limit(..=200.0))?;
        Ok(objective(x).into())
    })?;
    // --8<-- [end:study]

    let best = study
        .best_trial()?
        .ok_or_else(|| Error::NotFound("no trial completed".to_owned()))?;
    let value = best
        .single_objective_value()
        .ok_or_else(|| Error::NotFound("the best trial has no objective value".to_owned()))?;

    println!("{TRIALS} trials, seed {SEED} (optimum: 0 at x = 100, seeded [0, 10])");
    println!("best trial #{}: f = {value:.6}", best.number.get());
    for (name, param) in &best.params {
        println!("  {name} = {param}");
    }
    if let Some(dist) = best.distributions.get("x") {
        println!("  drawn from {dist}");
    }

    print_parity_block(&best, value);
    Ok(())
}
