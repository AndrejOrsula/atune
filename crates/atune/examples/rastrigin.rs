//! Tunes the 2-D Rastrigin function — the public behavior criterion, as a program.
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

use atune::prelude::*;

/// How many configurations to evaluate.
const TRIALS: u64 = 256;

/// How many of them to evaluate at a time.
const THREADS: usize = 4;

/// The seed that makes this run reproducible.
const SEED: u64 = 42;

/// The Rastrigin function, `f(x) = 10n + Σ xᵢ² − 10·cos(2π·xᵢ)`.
///
/// The `10n` term is folded in per dimension, which avoids counting the
/// dimensions through a lossy `usize`-to-`f64` cast.
fn rastrigin(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0, |acc, &x| {
        acc + 10.0 + x.mul_add(x, -10.0 * (std::f64::consts::TAU * x).cos())
    })
}

fn main() -> Result<()> {
    let study = Study::builder()
        .parallelism(THREADS)
        .budget(Budget::trials(TRIALS))
        .create(StudyConfig::new("rastrigin").with_seed(SEED))?;

    study.optimize(|ctx| {
        let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
        let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
        Ok(rastrigin(&[x, y]).into())
    })?;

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
    Ok(())
}
