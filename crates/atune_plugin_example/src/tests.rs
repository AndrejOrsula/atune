use super::Antithetic;
use atune_core::error::{Error, Result};
use atune_core::sampler::Sampler;
use atune_core::space::{Distribution, ParamSpec, Scale, SpaceSchema};
use atune_core::study::{Budget, Study, StudyConfig, StudyView};
use std::sync::Arc;

/// The bounds of both parameters.
const LOW: f64 = -5.0;
/// The upper bound of both parameters.
const HIGH: f64 = 5.0;
/// An even number of trials, so every pair is complete.
const TRIALS: u64 = 16;
/// The seed that makes the run reproducible.
const SEED: u64 = 42;

/// Reports a broken invariant as an error the assertions can print.
fn broken(detail: String) -> Error {
    Error::Conflict(detail)
}

/// The two-parameter space both studies below search.
fn space() -> Result<SpaceSchema> {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(LOW, HIGH)?)?,
        ParamSpec::try_new("y", Distribution::try_new_with_float(LOW, HIGH)?)?,
    ])
}

/// Runs a short study under the sampler and returns `x` per trial number.
///
/// This is the registration a plugin author is looking for: a study takes an
/// `Arc<dyn Sampler>`, and an out-of-tree type goes exactly where `Random`
/// would. Everything else here is the assertion machinery.
fn run(sampler: Arc<dyn Sampler>) -> Result<Vec<(u64, f64)>> {
    let space = space()?;
    let study = Study::builder()
        .sampler(sampler)
        .budget(Budget::new_with_trials(TRIALS))
        .create(
            StudyConfig::new("atune_plugin_example")
                .with_seed(SEED)
                .with_space(space.clone()),
        )?;

    // A quadratic bowl: dull on purpose, because the sampler is the subject.
    study.optimize(|ctx| {
        let x = ctx.suggest_f64("x", LOW..=HIGH, Scale::Linear)?;
        let y = ctx.suggest_f64("y", LOW..=HIGH, Scale::Linear)?;
        Ok((x * x + y * y).into())
    })?;

    let view = study.view()?;
    let distribution = space
        .distribution("x")
        .ok_or_else(|| broken("the space has no `x`".to_owned()))?;
    completed_x_units(&view, distribution)
}

fn completed_x_units(view: &StudyView, distribution: &Distribution) -> Result<Vec<(u64, f64)>> {
    let mut units: Vec<(u64, f64)> = Vec::new();
    for trial in view.completed() {
        let value = trial
            .params
            .get("x")
            .ok_or_else(|| broken("a completed trial has no `x`".to_owned()))?;
        units.push((trial.number.get(), distribution.to_unit(value)?));
    }
    units.sort_by_key(|(number, _)| *number);
    Ok(units)
}

#[test]
fn a_study_runs_under_an_out_of_tree_sampler() -> Result<()> {
    let units = run(Arc::new(Antithetic::new()))?;
    assert_eq!(
        units.len(),
        usize::try_from(TRIALS).unwrap(),
        "every trial completed"
    );
    for (_, unit) in &units {
        assert!(
            (0.0..1.0).contains(unit),
            "a drawn value must lie in its support: {unit}"
        );
    }
    Ok(())
}

#[test]
fn each_pair_of_trials_is_mirrored() -> Result<()> {
    let units = run(Arc::new(Antithetic::new()))?;
    for pair in units.chunks(2) {
        let [(even, first), (odd, second)] = pair else {
            panic!("an even trial count yields whole pairs, got {pair:?}");
        };
        assert_eq!(even % 2, 0, "the first of a pair is the even trial");
        assert_eq!(odd, &(even + 1), "a pair is consecutive");
        // Not an exact equality: `1.0 - u` is exact, but the value makes a
        // round trip through `from_unit`/`to_unit` and the parameter's own
        // representation, which is not promised to be bit-exact.
        let sum = first + second;
        assert!(
            (sum - 1.0).abs() < 1e-9,
            "trials {even}/{odd} must mirror: {first} + {second} = {sum}"
        );
    }
    Ok(())
}

#[test]
fn the_sampler_is_deterministic_across_studies() -> Result<()> {
    // The promise the trait asks of a history-dependent sampler run on one
    // worker, checked rather than claimed: same seed, same space, same
    // draws — in a second study built from scratch.
    let once = run(Arc::new(Antithetic::new()))?;
    let twice = run(Arc::new(Antithetic::new()))?;
    assert_eq!(
        once, twice,
        "a single-worker history-dependent sampler repeats exactly"
    );
    Ok(())
}

#[test]
fn nothing_is_persisted() -> Result<()> {
    // A sampler with nothing of its own to persist that returned a blob here
    // would be asking the framework to restore it, and `restore_state` would then have to undo
    // whatever the trial number already decided.
    assert!(Antithetic::new().state()?.is_none());
    Ok(())
}
