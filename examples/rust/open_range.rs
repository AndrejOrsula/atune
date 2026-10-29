//! An open search range that grows to find an optimum the seed excluded.
//!
//! The guess is `[0, 10]`; the true optimum sits at `x = 100`. Declaring the
//! range `open` (upward, capped at 200) lets the study *report and fix* the
//! bad guess while it runs: whenever the best trials crowd the upper bound,
//! the bound doubles its span — and every trial's own record keeps the range
//! it was actually drawn from, so nothing is rewritten after the fact.
//!
//! Single worker on purpose: with one worker and a fixed seed an open study
//! is **fully reproducible** — the growth decisions replay identically — and
//! the Python twin (`examples/python/open_range.py`) ends by printing the
//! same `atune-parity/1` block, growth trajectory included, compared bit for
//! bit by `cargo dev check-parity`.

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
/// Prints the `atune-parity/1` block — the only part the parity gate reads.
///
/// Beyond the usual keys, `live.high` pins the upper bound of the range the
/// best trial was **drawn from**, straight off its own recorded
/// distribution: the growth trajectory is part of the cross-language
/// contract, not just the winning value.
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
        // TPE, not the default Random: growth fires when the *best* trials
        // crowd a bound, and a learning sampler is what concentrates them
        // there — uniform draws leave the outer band at ~2% forever (the
        // benchmark's own `Random`-detection finding).
        .sampler(Arc::new(Tpe::new()))
        .budget(Budget::new_with_trials(TRIALS))
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;

    study.optimize(|ctx| {
        // The first call IS the declaration (define-by-run): the seed is
        // `[0, 10]`, only the upper bound may move, and it may never pass
        // `200`. The returned value may exceed the seed — the method's name
        // says so.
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
