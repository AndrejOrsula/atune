//! Prunes weak trials early with a scheduler.
//!
//! A scheduler decides the fate of a running trial from its intermediate
//! reports. Here an [`AshaPruner`] — asynchronous successive halving over a
//! 1..27 resource ladder, reduction factor 3 — stops trials that fall behind at
//! a rung. The objective simply propagates the error [`report`] returns, and the
//! study loop records the trial as `Pruned` with its last intermediate as its
//! objective value.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example pruning
//! ```
//!
//! # The parity block
//!
//! `examples/python/pruning.py` is this same program in Python, and both
//! versions end by printing the same `atune-parity/1` block — the trial number,
//! the objective value and every parameter, at full precision. `cargo dev
//! check-parity` runs both and compares the two blocks field by field, floats
//! **bit for bit**.
//!
//! The block carries the best trial rather than the prune count, and it still
//! covers the pruner: [`Tpe`] fits its model to the trials it can see, **pruned
//! ones included**, so every prune decision changes the history the sampler
//! learns from and therefore changes which configuration this study ends up
//! preferring. Move a rung and the block moves.
//!
//! Three things this pair had to settle, and none of them is visible in the
//! objective:
//!
//! - **One worker, not four.** [`Tpe`] and [`AshaPruner`] are
//!   *history-dependent*: TPE fits a density ratio to the trials that have
//!   finished, and ASHA compares a trial to the others that reached its rung.
//!   With four workers, *which* trials those are at any moment is up to the
//!   thread scheduler — so a four-worker run is replayable but not reproducible,
//!   and measurably so: set `THREADS = 4` below and three runs report 38, 41 and
//!   37 pruned trials out of 60. atune's unconditional "trial *n* is a pure
//!   function of the seed" promise belongs to the stateless samplers ([`Random`],
//!   [`Grid`], [`Qmc`]); a history-dependent sampler promises single-worker
//!   determinism plus replay, and says so in its own documentation. A pruning
//!   example is therefore a one-worker example.
//! - **The learning curve falls as the resource grows.** A pruned trial's
//!   objective *is* its last intermediate, so a curve that rose with the step
//!   would make pruning a reward — a trial stopped at step 1 would record a
//!   smaller number than one that ran to step 27 and would then win the study.
//!   The curve here is a loss decaying towards a floor set by `x`, which is the
//!   shape a real learning curve has, so a pruned trial records a *worse* value
//!   than a survivor and the sampler learns what the pruner was telling it.
//! - **The step is converted to float losslessly.** `f64::from(step)` on a `u32`
//!   is a widening conversion that cannot round, where `step as f64` on a `u64`
//!   is a cast that can. Python's `float(step)` is the same widening, so both
//!   arms divide by exactly the same number.
//!
//! [`report`]: atune::objective::TrialCtx::report
//! [`Grid`]: atune::Grid
//! [`Qmc`]: atune::Qmc

use std::sync::Arc;

use atune::scheduler::AshaPruner;
use atune::{
    Budget, Error, FrozenTrial, ParamValue, Result, Scale, Study, StudyConfig, Tpe, TrialState,
};

/// The study's name, which is also the parity block's `study` field.
const STUDY: &str = "pruning";

/// How many configurations to evaluate.
const TRIALS: u64 = 60;

/// How many of them to evaluate at a time — see the module header.
const THREADS: usize = 1;

/// The seed that makes this run reproducible.
const SEED: u64 = 42;

/// The sampler this study runs under, for the parity block.
const SAMPLER: &str = "Tpe";

/// The bottom of the ASHA ladder: the first rung, in resource units.
const MIN_RESOURCE: u32 = 1;

/// The top of the ladder — a trial that reaches it has run to completion.
const MAX_RESOURCE: u32 = 27;

/// How much of each rung survives it: the top `1 / REDUCTION_FACTOR`.
const REDUCTION_FACTOR: u32 = 3;

/// The bottom of the one hyperparameter's range.
const LOW: f64 = 0.0;

/// The top of it. A large `x` is a configuration whose loss plateaus high — the
/// kind a pruner should stop early.
const HIGH: f64 = 10.0;

/// How far a surviving trial's loss still has to fall at step 1.
///
/// The whole curve is `x + LATE_PENALTY / step`: a loss that starts
/// `LATE_PENALTY` above its floor and decays towards `x`, the floor this
/// configuration is capable of.
const LATE_PENALTY: f64 = 8.0;

// --8<-- [start:objective]
/// The loss of configuration `x` after `step` resource units.
///
/// `x + LATE_PENALTY / step` — decaying towards `x`, so more resource is always
/// better and a pruned trial records a *worse* number than a survivor (see the
/// module header). `f64::from` on a `u32` is a lossless widening, matching the
/// Python arm's `float(step)`.
fn learning_curve(x: f64, step: u32) -> f64 {
    x + LATE_PENALTY / f64::from(step)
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
/// Floats print with `{:?}`, which is shortest-round-trip: the text parses back
/// to the same bits on the other side.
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
            // `report` returns `Error::TrialPruned` when the scheduler prunes;
            // letting `?` propagate it is the idiomatic path. The trial is then
            // recorded `Pruned` and keeps the intermediate it last reported —
            // which is why the curve has to *fall* (see the module header).
            ctx.report(u64::from(step), &[learning_curve(x, step)])?;
        }
        // A trial that survives the ladder is worth its converged loss.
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

    // Last, always: the comparator starts at the header line and ignores
    // everything a reader-friendly example prints above it.
    print_parity_block(&best, value);
    Ok(())
}
