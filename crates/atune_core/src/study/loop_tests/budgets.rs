//! Budgets: trial, deadline and fidelity limits, and space exhaustion as a normal stop.

#[cfg(feature = "system")]
use super::support::{HookedStorage, LeaseHooks};
use crate::clock::{Clock, ManualClock};
use crate::error::Result;
use crate::objective::{Outcome, TrialCtx};
use crate::sampler::Grid;
#[cfg(feature = "system")]
use crate::space::Scale;
use crate::space::{Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::storage::MemStorage;
#[cfg(feature = "system")]
use crate::storage::Storage;
use crate::study::{Budget, Study, StudyConfig};
use crate::trial::{Intermediate, TrialState};
use std::sync::Arc;
#[cfg(feature = "system")]
use std::sync::atomic::Ordering;

// ------------------------------------------------------------------ budgets

/// `max_trials` is respected **exactly** by concurrent threads: local claims
/// reduce redundant calls and the lifecycle reservation is authoritative.
#[cfg(feature = "system")]
#[test]
fn the_trial_budget_is_exact_under_parallelism() {
    for limit in [1_u64, 7, 10] {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(limit))
            .parallelism(4)
            .create(StudyConfig::new("budget").with_seed(53))
            .unwrap();

        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                Ok(x.into())
            })
            .unwrap();

        assert_eq!(
            study.trial_count().unwrap(),
            usize::try_from(limit).unwrap(),
            "no over-run and no under-run at limit {limit}"
        );
    }
}

/// The deadline is measured against the **injected** clock, never wall time.
#[test]
fn a_deadline_stops_the_loop_on_the_injected_clock() {
    let clock = Arc::new(ManualClock::new(0));
    let study = Study::builder()
        .clock(Arc::<ManualClock>::clone(&clock))
        .budget(Budget::default().with_deadline_millis(1_000))
        .create(StudyConfig::new("deadline").with_seed(59))
        .unwrap();

    study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> {
            clock.advance(400);
            Ok(1.0.into())
        })
        .unwrap();

    // 0, 400 and 800 are inside the deadline; 1200 is not.
    assert_eq!(study.trial_count().unwrap(), 3);
    assert_eq!(clock.now_millis(), 1_200);
}

/// The fidelity budget counts reported steps, and stops the loop when spent.
#[test]
fn the_fidelity_budget_counts_reported_steps() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::default().with_fidelity_units(25))
        .create(StudyConfig::new("fidelity").with_seed(61))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            ctx.report(10, &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap();

    // Each trial charges 10 units: after three, 30 >= 25.
    assert_eq!(study.trial_count().unwrap(), 3);
}

/// `max_fidelity_units` is a cooperative stop signal, and the overshoot it
/// permits is bounded rather than unknown.
///
/// The fidelity budget is a cooperative ask-time stop rather than
/// a hard, atomic, cross-process reservation. Nothing in the supported
/// deployments needs one — the budget stops a search, it does not meter a paid
/// resource — so the cooperative contract stands, and what it owes the caller
/// instead is a
/// *number*: with at most `P` trials in flight at once (across handles and
/// each handle's parallel workers) and a per-trial charge of at most `F`,
/// admission stops the moment the durable total reaches the limit, so the
/// total can exceed the limit by at most the work already in flight,
/// `(P - 1) * F`, plus the charge of the trial that crossed it.
///
/// One sequential handle here because that is where the bound is exact and
/// checkable: `P = 1` means the only overshoot is the crossing trial's own
/// charge.
#[test]
fn the_cooperative_fidelity_budget_overshoots_by_at_most_the_crossing_trial() {
    const LIMIT: u64 = 25;
    const PER_TRIAL: u64 = 10;

    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::default().with_fidelity_units(LIMIT))
        .create(StudyConfig::new("fidelity-overshoot").with_seed(61))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            ctx.report(PER_TRIAL, &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap();

    let view = study.view().unwrap();
    let consumed: u64 = view
        .all()
        .filter_map(|trial| {
            trial
                .intermediates
                .last()
                .map(|Intermediate { step, .. }| *step)
        })
        .sum();

    assert!(
        consumed >= LIMIT,
        "the budget must actually be spent, not merely approached: {consumed} < {LIMIT}"
    );
    assert!(
        consumed < LIMIT + PER_TRIAL,
        "a single handle may exceed the budget by at most the trial that crossed it: {consumed} \
         >= {LIMIT} + {PER_TRIAL}"
    );
    // Stated as an invariant, not just an observation: admission is decided
    // before a trial runs, so the last trial admitted saw a total below the
    // limit and every unit above it belongs to that one trial.
    assert_eq!(
        u64::try_from(study.trial_count().unwrap()).unwrap(),
        LIMIT.div_ceil(PER_TRIAL)
    );
}

#[cfg(feature = "system")]
#[test]
fn a_no_report_trial_renews_its_lease_independently() {
    let hooks = Arc::new(LeaseHooks::default());
    let storage = Arc::new(HookedStorage::new(&hooks));
    let clock = Arc::new(ManualClock::new(0));
    let study = Study::builder()
        .storage(Arc::<HookedStorage>::clone(&storage))
        .clock(Arc::<ManualClock>::clone(&clock))
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("independent-lease"))
        .unwrap();
    let ctx = study.ask().unwrap().unwrap();
    clock.set(77);
    // No report or other call renews the lease, so every `renew` comes from
    // the trial's own renewer, one call at a time. The call after `seen` may
    // have read the clock before the change; the one after that was built
    // once that call began, so it reads 77; and the third begins only after
    // the second has committed. Waiting on the hook's signal (the timeout is
    // a diagnostic, never a pass condition) replaces any sleep.
    let seen = hooks.progress().renewals;
    hooks.wait_until("three renewals after the clock change", |progress| {
        progress.renewals >= seen + 3
    });
    let observation = storage
        .trial_lifecycle()
        .unwrap()
        .observe(ctx.meta().id)
        .unwrap();
    assert!(observation.heartbeat_seq() > 1);
    assert_eq!(observation.heartbeat_millis(), Some(77));
    study.tell(ctx, 1.0.into()).unwrap();
}

/// Under a fidelity budget a lineage record that cannot be read fails the
/// budget check, and only that: the view still syncs, a load (with the
/// finalization recovery it runs) still succeeds, and asking resumes once the
/// record reads again.
#[cfg(feature = "system")]
#[test]
fn a_failed_lineage_read_fails_only_the_budget_check() {
    let hooks = Arc::new(LeaseHooks::default());
    let storage = Arc::new(HookedStorage::new(&hooks));
    let builder = || {
        Study::builder()
            .storage(Arc::<HookedStorage>::clone(&storage))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::default().with_fidelity_units(12))
    };
    let study = builder()
        .create(StudyConfig::new("lineage-read-fault"))
        .unwrap();
    let mut first = study.ask().unwrap().unwrap();
    first.report(4, &[1.0]).unwrap();
    study.tell(first, 1.0.into()).unwrap();

    hooks
        .lineage_read_failures
        .store(usize::MAX, Ordering::SeqCst);
    let loaded = builder().load(study.id()).unwrap();
    assert_eq!(loaded.view().unwrap().len(), 1);
    let error = loaded.ask().unwrap_err();
    assert!(
        error.to_string().contains("injected: lineage read"),
        "{error}"
    );

    hooks.lineage_read_failures.store(0, Ordering::SeqCst);
    let second = loaded.ask().unwrap().unwrap();
    loaded.tell(second, 1.0.into()).unwrap();
}

/// An exhausted grid stops the loop normally — it is how a grid search ends,
/// not a failure.
#[test]
fn space_exhaustion_is_a_normal_stop() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::new(Grid::try_new(space.clone()).unwrap()))
        .create(StudyConfig::new("grid").with_seed(67).with_space(space))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let opt = ctx.suggest_cat("opt", &["adam", "sgd"])?;
            let amp = ctx.suggest_bool("amp")?;
            #[expect(clippy::cast_precision_loss, reason = "two small indices")]
            Ok((opt as f64 + f64::from(amp)).into())
        })
        .unwrap();

    let view = study.view().unwrap();
    assert_eq!(view.completed().count(), 4, "every grid point, once");
    // Compare against the whole grid: an adjacent-pairs check would pass a
    // repeated point such as A, B, A, B.
    let mut points: Vec<(u32, bool)> = view
        .completed()
        .map(|trial| {
            assert_eq!(trial.params.len(), 2, "a grid point: {:?}", trial.params);
            match (trial.params.get("opt"), trial.params.get("amp")) {
                (Some(ParamValue::Cat(opt)), Some(ParamValue::Bool(amp))) => (*opt, *amp),
                other => panic!("not a grid point: {other:?}"),
            }
        })
        .collect();
    points.sort_unstable();
    assert_eq!(
        points,
        [(0, false), (0, true), (1, false), (1, true)],
        "every grid point exactly once"
    );
    // The durably created record that discovered exhaustion is failed with the
    // reason recorded, and is invisible to samplers and pending repulsion.
    let abandoned = view
        .all()
        .find(|trial| trial.state == TrialState::Failed)
        .expect("the ask that discovered exhaustion left its trial behind");
    assert!(
        abandoned
            .error
            .clone()
            .unwrap_or_default()
            .contains("exhausted")
    );
    assert_eq!(view.running().count(), 0);
    assert_eq!(view.visible().count(), 4);
}
