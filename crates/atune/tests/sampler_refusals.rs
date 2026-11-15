#![expect(clippy::unwrap_used, reason = "an integration test may panic")]
//! The open-search-space sampler refusal, asserted mechanically over the
//! built-in samplers (a registry sweep): a study with an open search space
//! refuses every bound-coupled sampler at `create`, and the refusal
//! criterion is a checkable predicate rather than a hand-kept list — so a
//! future sampler with persisted state cannot join the allowed set by
//! omission.

use std::sync::Arc;

#[cfg(feature = "carbs")]
use atune::sampler::Carbs;
#[cfg(feature = "cmaes")]
use atune::sampler::Cmaes;
#[cfg(feature = "gp")]
use atune::sampler::GpEi;
use atune::sampler::{Dehb, Grid, Nsga2, Qmc, Random, Sampler, Tpe};
use atune::space::{Distribution, ParamSpec, SpaceSchema};
use atune::{Budget, Error, Study, StudyConfig};
use atune_core::space::{Open, SpacePolicy};

/// The space the snapshotting sampler is built over — discrete, so
/// `Grid::try_new` accepts it.
fn grid_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("k", Distribution::try_new_with_int(0, 4).unwrap()).unwrap(),
    ])
    .unwrap()
}

/// The refusal criterion, exactly as production applies it: clause 1 is
/// the sampler's own declaration, clause 2 is `state()` being `Some`.
fn refused(sampler: &dyn Sampler) -> bool {
    sampler.snapshots_space() || sampler.state().unwrap().is_some()
}

/// Every constructible built-in, by name, under the features this test was
/// compiled with.
fn registry() -> Vec<(&'static str, Arc<dyn Sampler>)> {
    #[allow(
        unused_mut,
        reason = "the pushes below are feature-gated; a featureless build never mutates"
    )]
    let mut all: Vec<(&'static str, Arc<dyn Sampler>)> = vec![
        ("Random", Arc::new(Random::new())),
        ("Qmc", Arc::new(Qmc::new())),
        ("Tpe", Arc::new(Tpe::new())),
        ("Grid", Arc::new(Grid::try_new(grid_space()).unwrap())),
        ("Nsga2", Arc::new(Nsga2::new())),
        ("Dehb", Arc::new(Dehb::try_new(1, 9).unwrap())),
    ];
    #[cfg(feature = "gp")]
    all.push(("GpEi", Arc::new(GpEi::default())));
    #[cfg(feature = "cmaes")]
    all.push(("Cmaes", Arc::new(Cmaes::new())));
    #[cfg(feature = "carbs")]
    all.push(("Carbs", Arc::new(Carbs::default())));
    all
}

/// The registry sweep: the refused set is exactly the four bound-coupled
/// built-ins (of those compiled in), and — the fail-closed half — any
/// sampler whose `state()` is `Some` is refused, so a new stateful sampler
/// is refused by default rather than allowed by omission.
#[test]
fn the_refusal_criterion_partitions_the_built_ins() {
    let expected_refused = ["Grid", "Cmaes", "Dehb", "Nsga2"];
    for (name, sampler) in registry() {
        let want = expected_refused.contains(&name);
        assert_eq!(
            refused(sampler.as_ref()),
            want,
            "`{name}` should be {}",
            if want { "refused" } else { "allowed" },
        );
        if sampler.state().unwrap().is_some() {
            assert!(
                expected_refused.contains(&name),
                "`{name}` persists state but is missing from the open-space refusal set",
            );
        }
    }
}

/// The refusal fires at `create`, before a single trial runs, and names the
/// conflict (`Unsupported`, not `InvalidSpace` — the space is
/// well-formed, the sampler cannot honour a growing one).
#[test]
fn a_bound_coupled_sampler_is_refused_at_create() {
    let policy = SpacePolicy::new()
        .insert(
            "k",
            Open::new(Distribution::try_new_with_int(0, 4).unwrap()).up(),
        )
        .unwrap();
    let refused_at_create: Vec<(&str, Arc<dyn Sampler>)> = vec![
        ("Grid", Arc::new(Grid::try_new(grid_space()).unwrap())),
        ("Nsga2", Arc::new(Nsga2::new())),
        ("Dehb", Arc::new(Dehb::try_new(1, 9).unwrap())),
        #[cfg(feature = "cmaes")]
        ("Cmaes", Arc::new(Cmaes::new())),
    ];
    for (name, sampler) in refused_at_create {
        let err = Study::builder()
            .sampler(sampler)
            .policy(policy.clone())
            .budget(Budget::new_with_trials(4))
            .create(StudyConfig::new(format!("refuse-{name}")).with_space(grid_space()))
            .err()
            .unwrap_or_else(|| panic!("`{name}` with an open space must not create"));
        assert!(
            matches!(err, Error::Unsupported(_)),
            "`{name}`: expected Unsupported, got {err}",
        );
    }

    // And an allowed sampler with the same policy creates fine.
    Study::builder()
        .sampler(Arc::new(Tpe::new()))
        .policy(policy)
        .budget(Budget::new_with_trials(4))
        .create(StudyConfig::new("allow-tpe").with_space(grid_space()))
        .expect("Tpe recomputes from history and must be allowed");
}
