//! Prunes weak trials with asynchronous successive halving. [`AshaPruner`]
//! compares reports on a 1..27 resource ladder with reduction factor 3; the
//! study records a pruned trial's last intermediate as its objective value.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example pruning
//! ```
//!
//! # The parity block
//!
//! The Python twin prints the same `atune-parity/1` block. `cargo dev
//! check-parity` compares its fields, including float bits.
//!
//! The block reports the best trial, not the prune count. [`Tpe`] includes
//! pruned trials in its model, so rung decisions affect the learned history and
//! can change the preferred configuration.
//!
//! Key choices:
//!
//! - **One worker.** TPE fits a model to finished trials, and ASHA compares
//!   reports from trials at each rung. Multiple workers make those histories
//!   depend on thread scheduling; one worker makes this history-dependent study
//!   deterministic and replayable. Stateless samplers such as [`Random`],
//!   [`Grid`], and [`Qmc`] have the stronger per-trial seed guarantee.
//! - **Falling loss.** A pruned trial's objective is its last intermediate, so
//!   loss must decrease with resource; otherwise early pruning could look better
//!   than completing. This curve falls toward the configuration's floor `x`.
//! - **Lossless step conversion.** `f64::from(step)` widens a `u32` exactly,
//!   matching Python's `float(step)` for parity.
//!
//! [`Random`]: atune::Random
//! [`Grid`]: atune::Grid
//! [`Qmc`]: atune::Qmc

use std::sync::Arc;

use atune::scheduler::AshaPruner;
use atune::{
    Budget, Error, FrozenTrial, ParamValue, Result, Scale, Study, StudyConfig, Tpe, TrialState,
};

/// The study's name, which is also the parity block's `study` field.
const STUDY: &str = "pruning";

const TRIALS: u64 = 60;

/// Concurrent workers; one keeps history-dependent decisions deterministic.
const THREADS: usize = 1;

const SEED: u64 = 42;

const SAMPLER: &str = "Tpe";

/// The bottom of the ASHA ladder: the first rung, in resource units.
const MIN_RESOURCE: u32 = 1;

/// The top of the ladder — a trial that reaches it has run to completion.
const MAX_RESOURCE: u32 = 27;

/// Fraction of each rung that survives.
const REDUCTION_FACTOR: u32 = 3;

/// The bottom of the one hyperparameter's range.
const LOW: f64 = 0.0;

/// The top of the range; large `x` yields a high loss and should prune early.
const HIGH: f64 = 10.0;

/// Initial gap above the floor `x` in the curve `x + LATE_PENALTY / step`.
const LATE_PENALTY: f64 = 8.0;

// --8<-- [start:objective]
/// The loss of configuration `x` after `step` resource units.
///
/// Decays toward `x`; `f64::from` widens the `u32` step losslessly for parity.
fn learning_curve(x: f64, step: u32) -> f64 {
    x + LATE_PENALTY / f64::from(step)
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
    let study = Study::builder()
        .parallelism(THREADS)
        .budget(Budget::new_with_trials(TRIALS))
        // Successive halving over a 1..27 ladder: rungs at 1, 3 and 9.
        .scheduler(Arc::new(AshaPruner::try_new(
            u64::from(MIN_RESOURCE),
            u64::from(MAX_RESOURCE),
            REDUCTION_FACTOR,
        )?))
        .sampler(Arc::new(Tpe::new()))
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;

    study.optimize(|ctx| {
        let x = ctx.suggest_f64("x", LOW..=HIGH, Scale::Linear)?;
        for step in MIN_RESOURCE..=MAX_RESOURCE {
            // Propagate `TrialPruned`; storage retains the last report as objective.
            ctx.report(u64::from(step), &[learning_curve(x, step)])?;
        }
        // A survivor receives its final loss.
        Ok(learning_curve(x, MAX_RESOURCE).into())
    })?;
    // --8<-- [end:study]

    // --8<-- [start:counts]
    let view = study.view()?;
    let total = view.len();
    let pruned = view
        .all()
        .filter(|trial| trial.state == TrialState::Pruned)
        .count();
    let complete = view
        .all()
        .filter(|trial| trial.state == TrialState::Complete)
        .count();
    // --8<-- [end:counts]

    let best = study
        .best_trial()?
        .ok_or_else(|| Error::NotFound("no trial completed".to_owned()))?;
    let value = best
        .single_objective_value()
        .ok_or_else(|| Error::NotFound("the best trial has no objective value".to_owned()))?;

    println!("trials     : {total} ({complete} complete, {pruned} pruned)");
    println!("ladder     : {MIN_RESOURCE}..{MAX_RESOURCE}, reduction factor {REDUCTION_FACTOR}");
    println!("best trial : #{}, loss {value:.6}", best.number.get());
    for (name, param) in &best.params {
        println!("  {name} = {param}");
    }

    // The comparator reads from the header and ignores the preceding output.
    print_parity_block(&best, value);
    Ok(())
}
