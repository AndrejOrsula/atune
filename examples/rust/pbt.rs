//! Population-based training: a scheduler that forks promising trials.
//!
//! Every [`INTERVAL`] resource units, [`Pbt`] ranks reporting trials. An
//! underperformer exploits a top performer by copying its parameters and
//! checkpoint, then explores by perturbing scalar hyperparameters. The result
//! is a trial genealogy; the best trial can be a fork of a fork.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example pbt
//! ```
//!
//! # The parity block
//!
//! The Python twin prints the same `atune-parity/1` block. `cargo dev
//! check-parity` compares every field, including float bits.
//!
//! The fixed block omits genealogy, but reports the best trial, which is a
//! second-generation fork. Its fields depend on ranking, perturbation,
//! checkpoint transfer, and warm restart. The tree prints above the block and
//! is ignored by the comparator.
//!
//! # What this example had to get right
//!
//! - **One worker.** PBT ranks the population visible at each decision. With
//!   multiple workers, thread scheduling changes which trials have reported;
//!   one worker makes this history-dependent example deterministic and replayable.
//! - **Checkpoint references.** atune stores the string passed to
//!   [`record_checkpoint`], not the referenced bytes. Here the loss itself is
//!   serialized with `{:?}` and parsed back to preserve its exact bits. Roots
//!   start cold at [`INITIAL_LOSS`]; forks resume warm from the parent's loss.
//! - **A falling learning curve.** Loss decays geometrically toward a floor set
//!   by the learning rate, so later reports rank better and expose each
//!   configuration's attainable floor and convergence rate.
//! - **Warm starts matter.** Eight steps at `DECAY = 0.6` leave 1.7% of the
//!   initial gap, letting a fork finish below a cold trial with the same rate.
//!
//! [`record_checkpoint`]: atune::objective::TrialCtx::record_checkpoint

use std::sync::Arc;

use atune::scheduler::Pbt;
use atune::{
    Budget, Error, FrozenTrial, Outcome, ParamValue, Result, Scale, Study, StudyConfig, TrialCtx,
};
use std::collections::BTreeMap;

/// The study's name, which is also the parity block's `study` field.
const STUDY: &str = "pbt";

/// Total configurations, including fork children.
const TRIALS: u64 = 24;

/// Concurrent workers; one keeps history-dependent decisions deterministic.
const THREADS: usize = 1;

const SEED: u64 = 42;

const SAMPLER: &str = "Random";

/// The learning rate's lower bound. A fork's perturbation is clamped back into
/// the bounds, so a child never leaves the search space.
const LR_LOW: f64 = 0.001;

/// The learning rate's upper bound.
const LR_HIGH: f64 = 1.0;

/// The learning rate this problem is best at.
const LR_STAR: f64 = 0.1;

/// How often the scheduler ranks the population, in resource units.
const INTERVAL: u32 = 2;

/// How much resource one trial gets — four PBT decision points per trial.
const STEPS: u32 = 8;

/// The loss a cold trial starts from.
const INITIAL_LOSS: f64 = 1.0;

/// What fraction of the remaining gap survives one step.
const DECAY: f64 = 0.6;

/// The best floor any configuration can reach.
const FLOOR_MIN: f64 = 0.01;

/// How fast the floor rises as the learning rate leaves [`LR_STAR`].
const FLOOR_SLOPE: f64 = 0.5;

// --8<-- [start:objective]
/// The loss this learning rate converges to — what it is *capable* of.
///
/// A quadratic bowl around [`LR_STAR`]: exactly [`FLOOR_MIN`] at the optimum and
/// worse either side of it. Pure arithmetic, in the same order as the Python arm,
/// so both arms compute the same bits.
fn floor_for(lr: f64) -> f64 {
    let off = lr - LR_STAR;
    FLOOR_MIN + FLOOR_SLOPE * (off * off)
}

/// Trains one segment, warm-starting from the parent's checkpoint if there is one.
fn train(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let lr = ctx.suggest_f64("lr", LR_LOW..=LR_HIGH, Scale::Linear)?;

    // Forks inherit the parent's checkpoint string; parsing preserves the loss bits.
    let mut loss = match ctx.parent_checkpoint() {
        None => INITIAL_LOSS,
        Some(reference) => reference.parse::<f64>().map_err(|error| {
            Error::Objective(
                format!("checkpoint reference {reference:?} is not a loss: {error}").into(),
            )
        })?,
    };

    let floor = floor_for(lr);
    for step in 1..=STEPS {
        loss = floor + (loss - floor) * DECAY;
        if step % INTERVAL == 0 {
            // Record the checkpoint before `report`, where the scheduler may fork.
            ctx.record_checkpoint(u64::from(step), format!("{loss:?}"))?;
            ctx.report(u64::from(step), &[loss])?;
        }
    }
    Ok(loss.into())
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
        // Rank every INTERVAL units; the bottom 20% fork the top 20%, with 0.8/1.2 perturbations.
        .scheduler(Arc::new(Pbt::try_new(u64::from(INTERVAL))?))
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;

    study.optimize(train)?;

    // Rebuild genealogy from storage; PBT persists no scheduler state.
    let lineage = study.lineage()?;
    // --8<-- [end:study]

    // Resolve storage-global parent ids to per-study trial numbers.
    let view = study.view()?;
    let number_of: BTreeMap<_, _> = view.all().map(|trial| (trial.id, trial.number)).collect();

    let forks = lineage.iter().filter(|node| node.is_fork()).count();
    let best = study
        .best_trial()?
        .ok_or_else(|| Error::NotFound("no trial completed".to_owned()))?;
    let value = best
        .single_objective_value()
        .ok_or_else(|| Error::NotFound("the best trial has no objective value".to_owned()))?;

    println!("{TRIALS} trials, {forks} of them forks, {STEPS} steps each");
    println!(
        "interval   : {INTERVAL} (so {} decision points per trial)",
        STEPS / INTERVAL
    );
    println!("genealogy  :");
    for node in &lineage {
        let parent = match node.parent.and_then(|id| number_of.get(&id)) {
            None => "root".to_owned(),
            Some(number) => format!("fork of #{}", number.get()),
        };
        println!(
            "  #{:2} {parent:<12} loss {:.6}",
            node.number.get(),
            node.value.unwrap_or(f64::NAN)
        );
    }
    println!("best trial : #{}, loss {value:.6}", best.number.get());
    for (name, param) in &best.params {
        println!("  {name} = {param}");
    }

    // The comparator reads from the header and ignores the preceding output.
    print_parity_block(&best, value);
    Ok(())
}
