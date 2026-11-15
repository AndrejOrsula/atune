//! Population-based training: a scheduler that forks the winners.
//!
//! [`Pbt`] is the first scheduler with **fork rights**. Every [`INTERVAL`]
//! resource units each reporting trial is ranked against the population; an
//! underperformer *exploits* a top performer — copying its parameters **and its
//! checkpoint** — and *explores* by perturbing the copied scalar
//! hyperparameters up or down. The result is a genealogy rather than a flat list
//! of trials, and the study's best answer is usually a fork of a fork.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p atune --example pbt
//! ```
//!
//! # The parity block
//!
//! `examples/python/pbt.py` is this same program in Python, and both versions
//! end by printing the same `atune-parity/1` block. `cargo dev check-parity` runs
//! both and compares the two blocks field by field, floats **bit for bit**.
//!
//! The block cannot carry the genealogy — its key set is fixed — but it does not
//! have to: the best trial of this study *is* a second-generation fork, so
//! `best.number`, `best.value` and `best.param.lr` only exist because the
//! population mechanism ran. They are downstream of the ranking, of the
//! perturbation draw, of the checkpoint round trip and of the warm restart.
//! Change any of those and the block moves. The tree itself is printed above the
//! block, where a reader can see it and the comparator ignores it.
//!
//! # What this example had to get right
//!
//! - **One worker.** PBT ranks the population it can see at ask time, so under
//!   four workers *which* trials are finished when a decision is taken is up to
//!   the thread scheduler. Like every history-dependent seam, PBT is
//!   single-worker deterministic and replayable, not pre-determined — and a
//!   parity example must therefore run one worker.
//! - **The checkpoint is a reference, and this example uses a real one.** atune
//!   stores the *string* an objective hands to [`record_checkpoint`] and never
//!   the bytes behind it — a run directory, an artifact id, an S3 key. Here the
//!   training state is one number (the loss), so the reference *is* that number,
//!   written with `{:?}` and read back with `str::parse`: shortest-round-trip, so
//!   the child resumes from exactly the parent's bits. A child that finds no
//!   reference starts cold from [`INITIAL_LOSS`]. Both paths are exercised in one
//!   run — the roots start cold, the forks warm.
//! - **The curve falls with the resource.** A loss that rose would make the
//!   scheduler's job meaningless and would invert every ranking it takes. Here
//!   the loss converges geometrically toward a floor set by the learning rate,
//!   which is the shape a real training curve has: the floor is what a
//!   configuration is *capable* of, and the decay is how fast it gets there.
//! - **Exploit only pays because the warm start is real.** The segment is short
//!   enough (8 steps at `DECAY = 0.6`, so 1.7% of the initial gap survives it)
//!   that a child inheriting a parent's loss ends measurably below a cold trial
//!   with the same learning rate. If the segment were long, every trial would
//!   reach its floor regardless of where it started, and the example would show
//!   forking without showing why forking helps.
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

/// How many configurations to evaluate — fork children included, since a fork is
/// an ordinary trial that happens to have a parent.
const TRIALS: u64 = 24;

/// How many of them to evaluate at a time — see the module header.
const THREADS: usize = 1;

/// The seed that makes this run reproducible.
const SEED: u64 = 42;

/// The sampler this study runs under, for the parity block.
///
/// Written out rather than queried: building the study *without* `.sampler(…)`
/// is what selects the default `Random`, and the `Sampler` trait exposes no name
/// for a printer to ask for.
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

    // The exploit half of PBT: a fork child inherits its parent's checkpoint
    // reference. atune stored the string, not the state — here the state is one
    // number, so the string is `{loss:?}` and `parse` recovers its exact bits.
    // Parsed into an owned `f64` immediately: the borrow of the context ends
    // here, before the loop needs it mutably again.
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
            // Checkpoint *before* reporting: `report` is the scheduler's decision
            // point, and a fork decided there copies the reference recorded here.
            ctx.record_checkpoint(u64::from(step), format!("{loss:?}"))?;
            ctx.report(u64::from(step), &[loss])?;
        }
    }
    Ok(loss.into())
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
        // Rank every INTERVAL units; Jaderberg defaults for the rest (the bottom
        // 20% exploit a random member of the top 20%, perturbing by 0.8 / 1.2).
        .scheduler(Arc::new(Pbt::try_new(u64::from(INTERVAL))?))
        .create(StudyConfig::new(STUDY).with_seed(SEED))?;

    study.optimize(train)?;

    // The genealogy, rebuilt from storage: who forked from whom, and with what
    // perturbation. PBT persists no scheduler state — the tree *is* the record.
    let lineage = study.lineage()?;
    // --8<-- [end:study]

    // `LineageEntry::parent` is a storage-global id; a reader thinks in per-study
    // numbers, so resolve one to the other through the view.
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

    // Last, always: the comparator starts at the header line and ignores
    // everything a reader-friendly example prints above it.
    print_parity_block(&best, value);
    Ok(())
}
