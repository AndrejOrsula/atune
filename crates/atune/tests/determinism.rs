//! The trial-number-indexed determinism property, asserted end to end through
//! the facade.
//!
//! Trial-number-indexed determinism (`docs/concepts/determinism.md`): under
//! a stateless sampler the parameters of trial number *n* are a pure function of
//! `(study seed, n, space)` — independent of wall clock, thread interleaving,
//! completion order and worker count. What that buys a user is the claim the
//! quickstart makes: **a fixed seed evaluates the same configurations whether
//! the study runs on one thread or many.**
//!
//! The unit tests in `atune_core` assert this on the samplers in isolation.
//! This file asserts it on the thing a user actually runs — `Study::optimize`
//! through the `atune` facade, with the real storage backend, the real study
//! loop and real threads — by comparing the whole trial-number-to-assignment
//! map.

#![expect(
    clippy::unwrap_used,
    reason = "a failing assertion is the point of a test"
)]

use atune::Result;
use atune::clock::ManualClock;
use atune::objective::{Outcome, TrialCtx};
use atune::space::{Assignment, Scale};
use atune::study::{Budget, Study, StudyConfig};
use std::collections::BTreeMap;
use std::f64::consts;
use std::sync::Arc;

/// How many trials each run evaluates.
const TRIALS: u64 = 64;

/// The seed both runs share.
const SEED: u64 = 20_260_720;

/// What two runs must agree on, exactly.
type ParamsByNumber = BTreeMap<u64, Assignment>;

/// The 2-D Rastrigin objective the quickstart and the example use.
fn objective(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let x = ctx.suggest_f64("x", -5.12..=5.12, Scale::Linear)?;
    let y = ctx.suggest_f64("y", -5.12..=5.12, Scale::Linear)?;
    let bowl = |v: f64| v.mul_add(v, -10.0 * (consts::TAU * v).cos());
    Ok((20.0 + bowl(x) + bowl(y)).into())
}

/// Runs a whole study on `parallelism` threads and returns what it sampled.
///
/// A fresh [`atune::storage::MemStorage`] every time, so nothing survives between runs but the
/// seed. The clock is a [`ManualClock`] frozen at `0`: if any result depended
/// on wall time, this would be the run that proves it.
fn run(parallelism: usize) -> ParamsByNumber {
    let study = Study::builder()
        .parallelism(parallelism)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(TRIALS))
        .create(StudyConfig::new("rastrigin").with_seed(SEED))
        .unwrap();

    study.optimize(objective).unwrap();

    let view = study.view().unwrap();
    let expected = usize::try_from(TRIALS).unwrap();
    assert_eq!(view.len(), expected, "the budget was not spent");
    assert_eq!(
        view.completed().count(),
        expected,
        "every trial should have completed"
    );
    view.all()
        .map(|trial| (trial.number.get(), trial.params.clone()))
        .collect()
}

/// Two sequential runs of the same seed sample identically — the baseline the
/// parallel claim is measured against.
#[test]
fn a_fixed_seed_reproduces_itself() {
    assert_eq!(run(1), run(1));
}

/// The headline property: the same seed, run on four threads and on one, produces
/// the *same* trial-number-to-assignment map.
///
/// Completion order and the best value at any instant may differ; the set of
/// configurations evaluated may not.
#[cfg(feature = "system")]
#[test]
fn parallel_and_sequential_runs_sample_identically() {
    let sequential = run(1);
    let parallel = run(4);

    assert_eq!(
        parallel.keys().copied().collect::<Vec<_>>(),
        (0..TRIALS).collect::<Vec<_>>(),
        "trial numbers must be contiguous and zero-based"
    );
    assert_eq!(
        parallel, sequential,
        "a parallel run must evaluate exactly the configurations a sequential run does"
    );

    // And it is stable across repetitions, not merely equal to one neighbour.
    assert_eq!(run(4), parallel);
    assert_eq!(run(8), parallel, "the worker count is not an input");
}

/// A *different* seed must produce different configurations — otherwise the
/// test above would pass on a sampler that ignores the seed entirely.
#[test]
fn a_different_seed_samples_differently() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(TRIALS))
        .create(StudyConfig::new("rastrigin").with_seed(SEED + 1))
        .unwrap();
    study.optimize(objective).unwrap();

    let other: ParamsByNumber = study
        .view()
        .unwrap()
        .all()
        .map(|trial| (trial.number.get(), trial.params.clone()))
        .collect();

    assert_ne!(other, run(1));
}
