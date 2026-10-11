//! Behavioural tests for the study loop.
//!
//! Each test pins one invariant the study loop is judged on
//! the doc comment on each says
//! which.
// Design provenance:
// the determinism contract and the cursor/read-model design —
// `docs/concepts/determinism.md`, `docs/extending/sampler.md`.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::float_cmp,
    clippy::panic,
    reason = "tests may panic and compare exact constants"
)]

use crate::clock::{Clock, ManualClock};
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::objective::{Outcome, TrialCtx};
use crate::sampler::{Grid, Random, Sampler};
use crate::scheduler::{Command, Decision, NopScheduler, Scheduler, ScriptedSchedulerCapability};
use crate::seed_protocol::{
    FAN_BLOB_KIND, FAN_BLOB_VERSION, ReplicateFan, ReplicateResult, fan_scope,
};
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
use crate::storage::{
    AbandonRequest, ClaimRequest, ClaimTarget, Cursor, FailStaleRequest, FencedMutationRequest,
    FinalizationAcquireRequest, FinalizationIntent, LeaseObservation, MemStorage,
    OutboxAdvanceRequest, OutboxEffectIntent, OutboxPhase, RenewRequest, ReplacementSpec,
    ReservationOutcome, ReserveAndCreateRequest, Scope, StateBlob, Storage, TerminalOutcome,
    TerminalRequest, TrialLifecycleStorage, TrialOwnerToken,
};
use crate::study::{Budget, Direction, RetryPolicy, Study, StudyConfig, StudyView};
use crate::trial::{FrozenTrial, TrialDelta, TrialMeta, TrialRecord, TrialState, TrialTemplate};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------- fixtures

/// Two Rastrigin dimensions — the quickstart example.
fn rastrigin_space() -> SpaceSchema {
    SpaceSchema::new([
        ParamSpec::new("x0", Distribution::float(-5.12, 5.12).unwrap()).unwrap(),
        ParamSpec::new("x1", Distribution::float(-5.12, 5.12).unwrap()).unwrap(),
    ])
    .unwrap()
}

/// The Rastrigin function, define-by-run against the declared space.
fn rastrigin(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let mut total = 0.0;
    for name in ["x0", "x1"] {
        let x = ctx.suggest_f64(name, -5.12..=5.12, Scale::Linear)?;
        total += 10.0f64.mul_add(
            1.0,
            x.mul_add(x, -(10.0 * (2.0 * core::f64::consts::PI * x).cos())),
        );
    }
    Ok(total.into())
}

/// A single continuous parameter, for the priority-chain tests.
fn one_param_space() -> SpaceSchema {
    SpaceSchema::new([ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap()])
        .unwrap()
}

/// A study on a fresh in-memory backend and a frozen clock.
fn study(cfg: StudyConfig) -> Study {
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .create(cfg)
        .unwrap()
}

/// The trial-number-to-assignment map, which is what the determinism guarantee is
/// actually about.
fn assignments(study: &Study) -> BTreeMap<u64, Assignment> {
    study
        .view()
        .unwrap()
        .all()
        .map(|trial| (trial.number.get(), trial.params.clone()))
        .collect()
}

#[test]
fn study_reads_a_fan_from_its_independent_typed_scope() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(storage.clone())
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("typed-fan"))
        .unwrap();
    let trial = storage.create_trial(study.id(), None).unwrap().id;
    let fan = ReplicateFan::from_tune(vec![ReplicateResult::new(0, 7, vec![1.0])]);
    storage
        .put_state(
            fan_scope(study.id(), trial),
            StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, &fan).unwrap(),
        )
        .unwrap();

    assert_eq!(study.trial_fan(trial).unwrap(), Some(fan));
}

/// A scheduler supplied by a library caller is never silently represented as
/// the CLI's no-op scheduler.
#[test]
fn study_creation_persists_a_fail_closed_scheduler_capability() {
    struct ExternalScheduler;

    impl Scheduler for ExternalScheduler {
        fn on_report(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _step: u64,
            _values: &[f64],
        ) -> Result<Decision> {
            Ok(Decision::Continue)
        }
    }

    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let external = Study::builder()
        .storage(storage.clone())
        .scheduler(Arc::new(ExternalScheduler))
        .create(StudyConfig::new("external-scheduler"))
        .unwrap();
    assert_eq!(
        external.config().scheduler_capability(),
        Some(ScriptedSchedulerCapability::Unsupported)
    );

    let nop = Study::builder()
        .storage(storage)
        .scheduler(Arc::new(NopScheduler::new()))
        .create(StudyConfig::new("nop-scheduler"))
        .unwrap();
    assert_eq!(
        nop.config().scheduler_capability(),
        Some(ScriptedSchedulerCapability::Nop)
    );
}

// ------------------------------------------------------- the headline promise

/// **The determinism guarantee**: a multithreaded
/// study evaluates exactly the configuration set a single-threaded one does.
/// The assertion is the whole trial-number-to-assignment map, not the best
/// value — a matching optimum could be luck.
#[cfg(feature = "system")]
#[test]
fn parallel_and_sequential_studies_agree_on_every_assignment() {
    let run = |threads: usize| {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(32))
            .parallelism(threads)
            .create(
                StudyConfig::new("rastrigin")
                    .with_seed(20_260_720)
                    .with_space(rastrigin_space()),
            )
            .unwrap();
        study.optimize(rastrigin).unwrap();
        assignments(&study)
    };

    let sequential = run(1);
    let parallel = run(4);

    assert_eq!(sequential.len(), 32, "the trial budget is spent exactly");
    assert_eq!(
        sequential, parallel,
        "trial n must get the same parameters however many workers ran"
    );
    assert!(
        sequential.values().any(|params| *params != sequential[&0]),
        "and the study actually explored, rather than repeating one point"
    );
}

/// The same promise without threads, so that the property is pinned on every
/// target — including `wasm32-unknown-unknown`, where the test above cannot
/// build: two runs of one seed produce the same assignments.
#[test]
fn the_same_seed_replays_the_same_assignments() {
    let run = || {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(8))
            .create(
                StudyConfig::new("rastrigin")
                    .with_seed(20_260_720)
                    .with_space(rastrigin_space()),
            )
            .unwrap();
        study.optimize(rastrigin).unwrap();
        assignments(&study)
    };
    let first = run();
    assert_eq!(first.len(), 8);
    assert_eq!(first, run());
}

/// The same promise for a **define-by-run** study whose bounds widen mid-run.
///
/// Regression test for the sharpest determinism hole the early loop had. With no declared
/// space the relative space is
/// [`intersection_space`](crate::sampler::Random) over the *completed* trials,
/// so under `parallelism(4)` it is empty for the first four trials and
/// populated afterwards. Step 4 of the priority chain used to accept the
/// ask-time draw whenever the requested support merely *contained* it — and
/// numeric bound drift is compatible — so from trial 4 on the value depended on
/// whether the inferred space existed yet, i.e. on thread interleaving. The
/// assertion is the whole trial-number-to-assignment map on 4 threads against
/// 1.
#[cfg(feature = "system")]
#[test]
fn a_define_by_run_space_that_widens_is_still_number_deterministic() {
    let run = |threads: usize| {
        // Under parallelism the first `threads` trials are held open together,
        // so their asks provably all happen before any of them completes: that
        // is the window in which the inferred space is empty for one run and
        // populated for another, and therefore the window the bug lived in.
        let barrier = (threads > 1).then(|| std::sync::Barrier::new(threads));
        let overlapping = u64::try_from(threads).unwrap();

        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(16))
            .parallelism(threads)
            // No `with_space`: the relative space is inferred from history.
            .create(StudyConfig::new("widening").with_seed(20_260_720))
            .unwrap();
        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                let number = ctx.meta().number.get();
                if let Some(barrier) = &barrier
                    && number < overlapping
                {
                    barrier.wait();
                }
                // Trial 0 records `x` over `[-1, 1]`; every later trial asks
                // for `[-10, 10]`. So from trial 1 on the inferred space — when
                // there is one — declares a support that is *compatible with*
                // but not *equal to* the one being asked for.
                let bound = if number == 0 { 1.0 } else { 10.0 };
                let x = ctx.suggest_f64("x", -bound..=bound, Scale::Linear)?;
                Ok(x.into())
            })
            .unwrap();
        assignments(&study)
    };

    let sequential = run(1);
    assert_eq!(sequential.len(), 16);
    assert_eq!(
        sequential,
        run(4),
        "a widened define-by-run parameter must not depend on thread interleaving"
    );
    // Repeated, so the equality above cannot be one lucky interleaving.
    assert_eq!(sequential, run(4));
    assert_eq!(sequential, run(8), "the worker count is not an input");
}

// ------------------------------------------------------- the priority chain

/// Priority step 2: an enqueued fixed parameter outranks the sampler, and is
/// persisted with the distribution the objective supplied.
#[test]
fn an_enqueued_fixed_param_wins_over_sampling() {
    let study = study(
        StudyConfig::new("enqueued")
            .with_seed(1)
            .with_space(one_param_space()),
    );

    let mut fixed = Assignment::new();
    fixed.insert("x", ParamValue::F64(0.125));
    study.enqueue(TrialTemplate::fixed(fixed)).unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let enqueued = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    assert_eq!(enqueued, 0.125, "the enqueued value, not a sampled one");
    study.tell(ctx, enqueued.into()).unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let sampled = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    study.tell(ctx, sampled.into()).unwrap();
    assert_ne!(sampled, 0.125, "the queue is FIFO and now empty");

    let view = study.view().unwrap();
    let first = view.get(crate::id::TrialNumber::new(0)).unwrap();
    assert_eq!(first.params.get("x"), Some(&ParamValue::F64(0.125)));
    assert!(
        first.distributions.contains_key("x"),
        "the fixed value is recorded with the distribution it was suggested with"
    );
}

/// Priority step 3: a single-valued support is assigned, never sampled — the
/// sampler is not even asked.
#[test]
fn a_single_valued_distribution_is_not_sampled() {
    let sampler = Arc::new(CountingSampler::default());
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(sampler.clone())
        .create(StudyConfig::new("single-valued").with_seed(3))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    assert_eq!(ctx.suggest_int("k", 7..=7, Scale::Linear).unwrap(), 7);
    assert_eq!(ctx.suggest_cat("mode", &["only"]).unwrap(), 0);
    assert_eq!(
        sampler.independent.load(Ordering::SeqCst),
        0,
        "no sampler call is needed to know the only legal value"
    );

    let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    assert!((0.0..=1.0).contains(&x));
    assert_eq!(
        sampler.independent.load(Ordering::SeqCst),
        1,
        "but a real support does go to the sampler"
    );
}

/// A repeat suggest **replays** the recorded value instead of resampling —
/// proven with a sampler that would answer differently every time.
#[test]
fn a_repeat_suggest_replays_the_recorded_value() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::new(WalkingSampler::default()))
        .create(StudyConfig::new("replay").with_seed(5))
        .unwrap();

    let mut ctx = study.ask().unwrap().unwrap();
    let first = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    let again = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap();
    assert_eq!(first, again, "the second call must not resample");

    // Numeric bound drift is accepted, and still replays.
    let drifted = ctx.suggest_f64("x", 0.0..=2.0, Scale::Linear).unwrap();
    assert_eq!(drifted, first);

    // A fresh name does move the walking sampler on, so the test above was
    // not merely observing a constant sampler.
    let other = ctx.suggest_f64("y", 0.0..=1.0, Scale::Linear).unwrap();
    assert_ne!(other, first);
}

/// A categorical choice-set change is rejected; a log-flag change too.
#[test]
fn an_incompatible_repeat_suggest_is_rejected() {
    let study = study(StudyConfig::new("incompatible").with_seed(7));
    let mut ctx = study.ask().unwrap().unwrap();

    ctx.suggest_cat("opt", &["adam", "sgd"]).unwrap();
    let err = ctx
        .suggest_cat("opt", &["adam", "sgd", "rmsprop"])
        .unwrap_err();
    assert!(
        matches!(&err, Error::Incompatible { param, .. } if param == "opt"),
        "got {err:?}"
    );

    ctx.suggest_f64("lr", 0.1..=1.0, Scale::Linear).unwrap();
    let err = ctx.suggest_f64("lr", 0.1..=1.0, Scale::Log).unwrap_err();
    assert!(matches!(err, Error::Incompatible { .. }), "got {err:?}");
}

/// The whole chain in order, including the relative sample landing in storage
/// as **one** batch write rather than one write per suggest
/// (the Optuna chattiness fix).
#[test]
fn one_batch_write_covers_the_whole_relative_sample() {
    let counting = Arc::new(CountingStorage::new());
    let space = SpaceSchema::new([
        ParamSpec::new("a", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
        ParamSpec::new("b", Distribution::int(1, 9).unwrap()).unwrap(),
        ParamSpec::new("c", Distribution::boolean()).unwrap(),
    ])
    .unwrap();
    let study = Study::builder()
        .storage(counting.clone())
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("batched").with_seed(11).with_space(space))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let a = ctx.suggest_f64("a", 0.0..=1.0, Scale::Linear)?;
            let b = ctx.suggest_int("b", 1..=9, Scale::Linear)?;
            let c = ctx.suggest_bool("c")?;
            #[allow(clippy::cast_precision_loss, reason = "b is in 1..=9")]
            let scalar = a + b as f64;
            Ok(f64::from(i32::from(c)).mul_add(0.5, scalar).into())
        })
        .unwrap();

    assert_eq!(
        counting.write_params.load(Ordering::SeqCst),
        1,
        "three suggests, one parameter write"
    );
    // Read before the assertions below, which sync themselves.
    let syncs = counting.syncs.load(Ordering::SeqCst);
    assert_eq!(
        syncs, 2,
        "one sync at ask, one when the trial ends — no per-suggest re-read"
    );
    let trial = study
        .view()
        .unwrap()
        .get(crate::id::TrialNumber::new(0))
        .cloned()
        .unwrap();
    assert_eq!(trial.params.len(), 3);
    assert_eq!(trial.distributions.len(), 3);
}

/// Every value a suggest returns lies in the support it was asked for, across
/// every distribution kind and both scales.
#[test]
fn every_suggested_value_is_in_its_support() {
    let study = study(StudyConfig::new("supports").with_seed(13));
    for _ in 0..16 {
        let mut ctx = study.ask().unwrap().unwrap();
        let linear = ctx.suggest_f64("f", -2.0..=3.5, Scale::Linear).unwrap();
        let logarithmic = ctx.suggest_f64("l", 1e-5..=1e-1, Scale::Log).unwrap();
        let integer = ctx.suggest_int("i", -4..=9, Scale::Linear).unwrap();
        let log_integer = ctx.suggest_int("g", 1..=512, Scale::Log).unwrap();
        let choice = ctx.suggest_cat("c", &["a", "b", "c"]).unwrap();
        let _ = ctx.suggest_bool("t").unwrap();
        assert!((-2.0..=3.5).contains(&linear), "{linear}");
        assert!((1e-5..=1e-1).contains(&logarithmic), "{logarithmic}");
        assert!((-4..=9).contains(&integer), "{integer}");
        assert!((1..=512).contains(&log_integer), "{log_integer}");
        assert!(choice < 3, "{choice}");
        study.tell(ctx, linear.into()).unwrap();
    }
}

// -------------------------------------------------------------- pruning

/// End to end: the scheduler prunes at step `k`, the objective observes
/// [`Error::TrialPruned`] through `?`, and the trial keeps its last
/// intermediate as its objective value (the ASHA-critical rule).
#[test]
fn pruning_leaves_the_last_intermediate_as_the_objective_value() {
    let observed = AtomicBool::new(false);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(PruneAtStep { step: 3 }))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("pruned").with_seed(17))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            for step in 0..10_u64 {
                #[allow(clippy::cast_precision_loss, reason = "small test values")]
                let loss = 1.0 / (step as f64 + 1.0);
                if let Err(err) = ctx.report(step, &[loss]) {
                    assert!(err.is_pruned(), "got {err:?}");
                    observed.store(true, Ordering::SeqCst);
                    // And the sentinel is `?`-able from `should_stop` too.
                    ctx.should_stop()?;
                    panic!("should_stop must not return Ok after a prune");
                }
            }
            Ok(0.0.into())
        })
        .unwrap();

    assert!(
        observed.load(Ordering::SeqCst),
        "the objective saw the prune"
    );

    let view = study.view().unwrap();
    let trial = view.get(crate::id::TrialNumber::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(
        trial.values, None,
        "the loop writes no second source of truth"
    );
    assert_eq!(trial.last_intermediate().map(|(step, _)| *step), Some(3));
    assert_eq!(trial.single_objective_value(), Some(0.25));
    assert_eq!(
        view.best().map(|t| t.number.get()),
        Some(0),
        "and a pruned trial competes on that value"
    );
}

/// The **scheduler's** prune decides the trial's fate, not the objective's
/// return value.
///
/// Regression test. The loop used to route purely on what the objective
/// returned, so `let _ = ctx.report(step, &[loss]);` — a very common shape in a
/// training loop, where the report result is not the interesting one — kept
/// running, returned `Ok`, and the trial was recorded `Complete` with an
/// arbitrary value: the exact opposite of what the scheduler had decided. Both
/// shapes must now end `Pruned`, with the last intermediate as the objective
/// value and no written values at all.
#[test]
fn a_pruned_trial_is_pruned_whether_or_not_the_objective_propagates_it() {
    for propagates in [true, false] {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(Arc::new(PruneAtStep { step: 0 }))
            .budget(Budget::trials(1))
            .create(StudyConfig::new("ignored-prune").with_seed(83))
            .unwrap();

        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                if propagates {
                    // The disciplined shape: `?` carries the sentinel out.
                    ctx.report(0, &[0.75])?;
                } else {
                    // The careless (and common) shape: the result is dropped
                    // and the objective runs to a "successful" conclusion.
                    let _ = ctx.report(0, &[0.75]);
                }
                Ok(99.0.into())
            })
            .unwrap();

        let view = study.view().unwrap();
        let trial = view.get(crate::id::TrialNumber::new(0)).unwrap();
        assert_eq!(
            trial.state,
            TrialState::Pruned,
            "propagates = {propagates}: the scheduler's decision is authoritative"
        );
        assert_eq!(
            trial.values, None,
            "propagates = {propagates}: no objective value is written for a pruned trial"
        );
        assert_eq!(
            trial.single_objective_value(),
            Some(0.75),
            "propagates = {propagates}: the last intermediate is the value"
        );
        assert_ne!(
            trial.single_objective_value(),
            Some(99.0),
            "propagates = {propagates}: the discarded return value must not win"
        );
    }
}

/// A trial pruned before its first report has no objective value — the honest
/// answer, rather than an invented one.
#[test]
fn a_trial_pruned_without_reports_has_no_objective_value() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("prune-early").with_seed(19))
        .unwrap();
    let ctx = study.ask().unwrap().unwrap();
    study.tell_pruned(ctx).unwrap();

    let view = study.view().unwrap();
    let trial = view.get(crate::id::TrialNumber::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.objective_value(), None);
    assert_eq!(view.best(), None);
}

/// A `Pause` decision suspends the trial: it becomes
/// `Paused` — a resumable, non-terminal state — keeping its checkpoint
/// reference, rather than being failed or completed.
#[test]
fn a_pause_decision_suspends_the_trial_and_keeps_its_checkpoint() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(FixedDecision(Decision::Pause)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("pause").with_seed(23))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            ctx.record_checkpoint(5, "ckpt/pause-0")?;
            ctx.report(1, &[0.5])?; // FixedDecision(Pause) -> Err(TrialPaused)
            Ok(0.5.into())
        })
        .unwrap();

    let view = study.view().unwrap();
    let trial = view.get(crate::id::TrialNumber::new(0)).unwrap();
    assert_eq!(
        trial.state,
        TrialState::Paused,
        "a paused trial is suspended, not failed or completed"
    );
    assert_eq!(trial.values, None, "a paused trial has no objective value");
    // The checkpoint reference recorded before the pause survives and is
    // readable — it is what a resume would restart from.
    assert_eq!(
        study.latest_checkpoint(trial.id).unwrap().as_deref(),
        Some("ckpt/pause-0")
    );
}

/// Resuming a trial that is **not** paused is a scheduler error, refused
/// loudly rather than moving a finished trial back to `Running`.
#[test]
fn resuming_a_non_paused_trial_is_refused() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(CommandingScheduler))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("commands").with_seed(29))
        .unwrap();

    // CommandingScheduler asks to resume the trial that just *completed*, which
    // is not Paused, so the command is refused.
    let err = study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .unwrap_err();
    assert!(
        matches!(&err, Error::Scheduler(message) if message.contains("ResumeTrial") && message.contains("not Paused")),
        "got {err:?}"
    );
    // The trial itself still completed: the command is refused *after* it.
    assert_eq!(
        study.view().unwrap().completed().count(),
        1,
        "the trial is durable before the callbacks run"
    );
}

/// A scheduler that fails is "no decision", not a failed trial — the contract
/// `Scheduler::on_report` states.
#[test]
fn a_failing_scheduler_does_not_fail_the_trial() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(BrokenScheduler))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("broken-scheduler").with_seed(31))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            ctx.report(1, &[0.25])?;
            Ok(0.25.into())
        })
        .unwrap();

    assert_eq!(study.view().unwrap().completed().count(), 1);
}

// --------------------------------------------------------- failure and retry

/// A failing objective yields a `Failed` record that keeps its error text and
/// its parameters, is invisible to samplers, and is retried the configured
/// number of times with **identical** parameters.
#[test]
fn a_failing_trial_is_recorded_invisible_and_retried_with_the_same_params() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(3))
        .retry_policy(RetryPolicy::times(2))
        .create(
            StudyConfig::new("retries")
                .with_seed(37)
                .with_space(one_param_space()),
        )
        .unwrap();

    let attempts = AtomicUsize::new(0);
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            attempts.fetch_add(1, Ordering::SeqCst);
            Err(Error::objective(std::io::Error::other("simulator crashed")))
        })
        .unwrap();

    assert_eq!(
        attempts.load(Ordering::SeqCst),
        3,
        "one attempt plus two retries"
    );

    let view = study.view().unwrap();
    assert_eq!(view.failed().count(), 3);
    assert_eq!(
        view.visible().count(),
        0,
        "failures teach the sampler nothing"
    );

    let params: Vec<&Assignment> = view.all().map(|trial| &trial.params).collect();
    assert_eq!(
        params[0], params[1],
        "a retry re-runs the same configuration"
    );
    assert_eq!(params[1], params[2]);

    for trial in view.all() {
        let error = trial.error.clone().unwrap_or_default();
        assert!(error.contains("simulator crashed"), "{error}");
        assert!(!trial.params.is_empty(), "and the parameters survive");
    }

    // The lineage is recorded, since `FrozenTrial::retries` has no writer in the
    // frozen `Storage` seam: only the lifecycle replacement path stamps it, and
    // a `RetryPolicy` retry does not go through that path.
    let ids: Vec<TrialId> = view.all().map(|trial| trial.id).collect();
    assert_eq!(study.retry_record(ids[0]).unwrap(), None);
    let first_retry = study.retry_record(ids[1]).unwrap().unwrap();
    assert_eq!(first_retry.attempt, 1);
    assert_eq!(first_retry.retry_of, ids[0]);
    assert_eq!(study.retry_record(ids[2]).unwrap().unwrap().attempt, 2);
}

/// A retry mapping is fixed **sequentially**, and pinned here so it cannot
/// drift unnoticed.
///
/// The complementary half of the caveat on [`RetryPolicy`]: under parallelism
/// the trial number a retry template lands on is thread-scheduling dependent
/// and is *documented* as such, because the enqueue happens when the failure is
/// observed and that moment is not orderable. Sequentially it is completely
/// determined, so that is the half a test can hold still.
#[test]
fn a_sequential_retry_map_is_fixed() {
    let retries_by_number = || {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(16))
            .retry_policy(RetryPolicy::times(1))
            .create(
                StudyConfig::new("retry-map")
                    .with_seed(1)
                    .with_space(one_param_space()),
            )
            .unwrap();

        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
                if x < 0.5 {
                    return Err(Error::objective(std::io::Error::other("too small")));
                }
                Ok(x.into())
            })
            .unwrap();

        // Which trial numbers are retries, and of what: the mapping the caveat
        // is about.
        let view = study.view().unwrap();
        let map: BTreeMap<u64, Option<u32>> = view
            .all()
            .map(|trial| {
                (
                    trial.number.get(),
                    study
                        .retry_record(trial.id)
                        .unwrap()
                        .map(|record| record.attempt),
                )
            })
            .collect();
        (map, assignments(&study))
    };

    let (map, params) = retries_by_number();
    assert_eq!(map.len(), 16);
    // Reproducible, run to run.
    let (again, params_again) = retries_by_number();
    assert_eq!(map, again, "a sequential retry map must replay exactly");
    assert_eq!(params, params_again);

    // And pinned by value, so a change of behaviour shows up as a diff here
    // rather than as a silent shift in which configuration got a second run.
    let retried: Vec<u64> = map
        .iter()
        .filter_map(|(number, attempt)| attempt.map(|_| *number))
        .collect();
    assert_eq!(
        retried,
        vec![1, 4, 10, 12, 15],
        "the trial numbers carrying a retry template are fixed sequentially"
    );
    for number in &retried {
        assert_eq!(
            map[number],
            Some(1),
            "RetryPolicy::times(1) gives exactly one extra attempt"
        );
        assert_eq!(
            params[number],
            params[&(number - 1)],
            "a retry re-runs the configuration of the trial before it"
        );
    }
}

/// Without a retry policy a failure is final.
#[test]
fn without_a_policy_a_failed_trial_is_not_retried() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(2))
        .create(StudyConfig::new("no-retry").with_seed(41))
        .unwrap();

    let seen: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            seen.lock().unwrap().push(ctx.meta().number.get());
            Err(Error::Sampler("nope".into()))
        })
        .unwrap();

    assert_eq!(
        *seen.lock().unwrap(),
        vec![0, 1],
        "two fresh trials, no repeat"
    );
    assert_eq!(study.view().unwrap().failed().count(), 2);
}

/// An objective returning the wrong number of values fails its own trial
/// rather than the study.
#[test]
fn a_wrong_shaped_outcome_fails_only_its_trial() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(
            StudyConfig::new("shape")
                .with_seed(43)
                .with_directions([Direction::Minimize, Direction::Maximize])
                .unwrap(),
        )
        .unwrap();

    study
        .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) })
        .unwrap();

    let view = study.view().unwrap();
    let trial = view.get(crate::id::TrialNumber::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Failed);
    assert!(
        trial
            .error
            .clone()
            .unwrap_or_default()
            .contains("2 direction(s)"),
        "{:?}",
        trial.error
    );
}

/// A panicking objective is recorded as a failed trial instead of poisoning
/// the study — where the platform lets the panic be caught.
#[cfg(feature = "system")]
#[test]
fn a_panicking_objective_fails_only_its_trial() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(2))
        .create(StudyConfig::new("panic").with_seed(47))
        .unwrap();

    // The default hook would print the backtrace of a panic we expect.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = study.optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        assert!(ctx.meta().number.get() != 0, "objective exploded");
        Ok(1.0.into())
    });
    std::panic::set_hook(previous);
    result.unwrap();

    let view = study.view().unwrap();
    assert_eq!(view.failed().count(), 1);
    assert_eq!(view.completed().count(), 1, "the study kept going");
    let failed = view.failed().next().unwrap();
    let error = failed.error.clone().unwrap_or_default();
    assert!(error.contains("objective exploded"), "{error}");
}

// ------------------------------------------------------------------ budgets

/// `max_trials` is respected **exactly** by concurrent threads: local claims
/// reduce redundant calls and the lifecycle reservation is authoritative.
#[cfg(feature = "system")]
#[test]
fn the_trial_budget_is_exact_under_parallelism() {
    for limit in [1_u64, 7, 10] {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(limit))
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
        .clock(clock.clone())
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
/// *number*: with `P` handles running concurrently and a per-trial charge of at
/// most `F`, admission stops the moment the durable total reaches the limit, so
/// the total can exceed the limit by at most the work already in flight,
/// `(P - 1) * F`, plus the charge of the trial that crossed it.
///
/// Single-handle here because that is where the bound is exact and checkable:
/// `P = 1` means the only overshoot is the crossing trial's own charge.
#[test]
fn the_cooperative_fidelity_budget_overshoots_by_at_most_the_crossing_trial() {
    const LIMIT: u64 = 25;
    const PER_TRIAL: u64 = 10;

    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(storage.clone())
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
        .filter_map(|trial| trial.intermediates.last().map(|(step, _)| *step))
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
    let storage = Arc::new(MemStorage::new());
    let clock = Arc::new(ManualClock::new(0));
    let study = Study::builder()
        .storage(storage.clone())
        .clock(clock.clone())
        .budget(Budget::trials(1))
        .create(StudyConfig::new("independent-lease"))
        .unwrap();
    let ctx = study.ask().unwrap().unwrap();
    clock.set(77);
    std::thread::sleep(std::time::Duration::from_millis(40));
    let observation = storage
        .trial_lifecycle()
        .unwrap()
        .observe(ctx.meta().id)
        .unwrap();
    assert!(observation.heartbeat_seq() > 1);
    assert_eq!(observation.heartbeat_millis(), Some(77));
    study.tell(ctx, 1.0.into()).unwrap();
}

/// An exhausted grid stops the loop normally — it is how a grid search ends,
/// not a failure.
#[test]
fn space_exhaustion_is_a_normal_stop() {
    let space = SpaceSchema::new([
        ParamSpec::new("opt", Distribution::cat_labels(["adam", "sgd"]).unwrap()).unwrap(),
        ParamSpec::new("amp", Distribution::boolean()).unwrap(),
    ])
    .unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::new(Grid::new(space.clone()).unwrap()))
        .create(StudyConfig::new("grid").with_seed(67).with_space(space))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let opt = ctx.suggest_cat("opt", &["adam", "sgd"])?;
            let amp = ctx.suggest_bool("amp")?;
            #[allow(clippy::cast_precision_loss, reason = "two small indices")]
            Ok((opt as f64 + f64::from(amp)).into())
        })
        .unwrap();

    let view = study.view().unwrap();
    assert_eq!(view.completed().count(), 4, "every grid point, once");
    let points: Vec<Assignment> = view.completed().map(|t| t.params.clone()).collect();
    for (left, right) in points.iter().zip(points.iter().skip(1)) {
        assert_ne!(left, right);
    }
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

// ------------------------------------------------- the template-queue guard

/// A failed [`ask`](Study::ask) must not consume the template it took.
///
/// Regression test. `ask` popped the queue *before* creating the trial and
/// every later failure path returned without putting it back, so a user's
/// explicitly enqueued configuration was destroyed by a lost race, a backend
/// fault or an exhausted sampler — silently, and forever. Each reachable
/// failure stage is forced here in turn, and each time the very next successful
/// `ask` must still evaluate the enqueued configuration.
#[test]
fn a_failed_ask_returns_its_template_to_the_queue() {
    for (fault, stage) in [
        (FAULT_CREATE_TRIAL, "create_trial"),
        (FAULT_WRITE_PARAMS, "write_params"),
        (FAULT_LOST_RACE, "try_transition"),
        (FAULT_INFER_SPACE, "infer_relative_space"),
        (FAULT_SAMPLE_RELATIVE, "sample_relative"),
    ] {
        let switch = Arc::new(AtomicU8::new(FAULT_NONE));
        let study = Study::builder()
            .storage(Arc::new(FaultyStorage::new(&switch)))
            .sampler(Arc::new(FaultySampler::new(&switch)))
            .clock(Arc::new(ManualClock::new(0)))
            .create(
                StudyConfig::new("guarded")
                    .with_seed(89)
                    .with_space(one_param_space()),
            )
            .unwrap();

        let mut fixed = Assignment::new();
        fixed.insert("x", ParamValue::F64(0.125));
        study.enqueue(TrialTemplate::fixed(fixed)).unwrap();

        switch.store(fault, Ordering::SeqCst);
        let err = study
            .ask()
            .expect_err("the injected fault must surface")
            .to_string();
        assert!(!err.is_empty(), "{stage}");

        switch.store(FAULT_NONE, Ordering::SeqCst);
        let mut ctx = study
            .ask()
            .unwrap()
            .expect("the budget is unbounded, so a trial is always available");
        assert_eq!(
            ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap(),
            0.125,
            "{stage}: the enqueued configuration was lost by the failed ask"
        );
        study.tell(ctx, 0.125.into()).unwrap();
    }
}

/// Restoring a template must not reorder the queue.
#[test]
fn a_restored_template_keeps_its_place_in_the_queue() {
    let switch = Arc::new(AtomicU8::new(FAULT_NONE));
    let study = Study::builder()
        .storage(Arc::new(FaultyStorage::new(&switch)))
        .sampler(Arc::new(FaultySampler::new(&switch)))
        .clock(Arc::new(ManualClock::new(0)))
        .create(
            StudyConfig::new("ordered")
                .with_seed(97)
                .with_space(one_param_space()),
        )
        .unwrap();

    for value in [0.125_f64, 0.375, 0.625] {
        let mut fixed = Assignment::new();
        fixed.insert("x", ParamValue::F64(value));
        study.enqueue(TrialTemplate::fixed(fixed)).unwrap();
    }

    switch.store(FAULT_LOST_RACE, Ordering::SeqCst);
    assert!(study.ask().is_err());
    switch.store(FAULT_NONE, Ordering::SeqCst);

    let mut served = Vec::new();
    for _ in 0..3 {
        let mut ctx = study.ask().unwrap().unwrap();
        served.push(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap());
        study.tell(ctx, 1.0.into()).unwrap();
    }
    assert_eq!(
        served,
        vec![0.125, 0.375, 0.625],
        "FIFO order survives a restore"
    );
}

// ------------------------------------------------------- worker cancellation

/// A hard error stops the other workers instead of letting them run the budget
/// out.
///
/// The `# Errors` section of [`optimize`](Study::optimize) promises the other
/// workers "finish the trial they hold first" — which was aspirational: nothing
/// cancelled them, so a storage fault on the third trial of a 500-trial study
/// still produced 500 evaluations before the error surfaced. For an RL workload
/// (trials measured in minutes to hours) that is the whole point of failing
/// fast.
#[cfg(feature = "system")]
#[test]
fn a_hard_error_stops_the_surviving_workers() {
    const WORKERS: usize = 4;
    const BUDGET: u64 = 500;
    /// Which `create_trial` call faults. Two trials therefore precede it.
    const FAULT_AT: usize = 3;

    let storage = Arc::new(FaultOnce::new(FAULT_AT));
    let evaluations = AtomicUsize::new(0);
    let study = Study::builder()
        .storage(storage.clone())
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(BUDGET))
        .parallelism(WORKERS)
        .create(StudyConfig::new("cancelled").with_seed(101))
        .unwrap();

    let err = study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            evaluations.fetch_add(1, Ordering::SeqCst);
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .expect_err("the storage fault must reach the caller");
    assert!(matches!(err, Error::Storage(_)), "got {err:?}");

    let done = evaluations.load(Ordering::SeqCst);
    // Each surviving worker may finish the trial it holds; none may start
    // another. The bound is therefore the worker count, not the budget.
    assert!(
        done <= FAULT_AT - 1 + WORKERS,
        "{done} evaluations after a fault on trial {FAULT_AT}: the survivors were not stopped"
    );
    assert!(
        study.trial_count().unwrap() < usize::try_from(BUDGET).unwrap(),
        "the budget must not have been run out"
    );
}

/// A forged worker with the real trial and epoch cannot replay a terminal
/// outbox and execute its replacement effect.
#[test]
fn wrong_worker_cannot_replay_same_epoch_finalization() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(storage.clone())
        .worker(WorkerId::new(7))
        .create(StudyConfig::new("owner-fenced-finalization"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study.id(), Some(2)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("reservation unexpectedly exhausted"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(7),
            10,
        ))
        .unwrap();
    let intent = FinalizationIntent::new().with_effect(OutboxEffectIntent::replacement(
        0,
        ReplacementSpec::new(TrialTemplate::default(), 1, Some(reservation.trial_id()))
            .with_max_trials(Some(2)),
    ));
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("durable failure".into())),
            intent,
        )
        .unwrap();
    let forged = TrialOwnerToken::from_parts(token.trial_id(), WorkerId::new(8), token.epoch());

    assert!(matches!(
        study.finalize_owned(forged, TerminalOutcome::Failed("durable failure".into()),),
        Err(Error::LeaseLost)
    ));
    let record = lifecycle.get_outbox(key).unwrap().unwrap();
    assert_eq!(record.key.worker(), WorkerId::new(7));
    assert_eq!(record.phase, OutboxPhase::Initial);
    assert_eq!(
        storage.get_trial(reservation.trial_id()).unwrap().state,
        TrialState::Failed
    );
    assert_eq!(study.trial_count().unwrap(), 1);
}

// ------------------------------------------------------------------- resume

/// A study written by one handle is picked up by a second one against the same
/// storage, with the same configuration and contiguous numbering.
#[test]
fn a_second_handle_resumes_the_study() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let space = one_param_space();

    let first = Study::builder()
        .storage(storage.clone())
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(3))
        .worker(WorkerId::new(1))
        .create(
            StudyConfig::new("resumable")
                .with_seed(71)
                .with_space(space),
        )
        .unwrap();
    first
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .unwrap();
    let before = assignments(&first);
    let id = first.id();
    drop(first);

    let second = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(5))
        .worker(WorkerId::new(2))
        .load(id)
        .unwrap();
    assert_eq!(second.config().seed(), 71, "the seed comes from storage");
    assert_eq!(second.worker(), WorkerId::new(2));

    second
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
        })
        .unwrap();

    let after = assignments(&second);
    assert_eq!(
        after.keys().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4],
        "numbering continues, contiguous, from where storage left it"
    );
    for (number, params) in &before {
        assert_eq!(after.get(number), Some(params), "history is not rewritten");
    }
    assert_eq!(
        second.trial_count().unwrap(),
        5,
        "the trial budget counts the trials already in the study"
    );
}

/// Two handles against one storage interleave without colliding — the
/// multi-worker case in miniature.
#[test]
fn two_handles_share_one_study_without_colliding() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let cfg = StudyConfig::new("shared").with_seed(73);
    let a = Study::builder()
        .storage(storage.clone())
        .clock(Arc::new(ManualClock::new(0)))
        .worker(WorkerId::new(1))
        .create(cfg)
        .unwrap();
    let b = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .worker(WorkerId::new(2))
        .load(a.id())
        .unwrap();

    let mut numbers = Vec::new();
    for _ in 0..3 {
        let ctx_a = a.ask().unwrap().unwrap();
        let ctx_b = b.ask().unwrap().unwrap();
        numbers.push(ctx_a.meta().number.get());
        numbers.push(ctx_b.meta().number.get());
        a.tell(ctx_a, 1.0.into()).unwrap();
        b.tell(ctx_b, 2.0.into()).unwrap();
    }
    numbers.sort_unstable();
    assert_eq!(numbers, vec![0, 1, 2, 3, 4, 5], "no gaps, no duplicates");
    assert_eq!(a.trial_count().unwrap(), 6);
}

/// `ask` reports a spent budget as `Ok(None)` — a normal stop, not an error.
#[test]
fn ask_reports_a_spent_budget_as_none() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(StudyConfig::new("spent").with_seed(79))
        .unwrap();

    let ctx = study.ask().unwrap().expect("the first slot is free");
    study.tell(ctx, 1.0.into()).unwrap();
    assert!(study.ask().unwrap().is_none());
}

// -------------------------------------------------------- the entry points

/// A closure objective needs **no type annotation**, and the trait-object form
/// reaches the same implementation.
///
/// The quickstart is three lines, and
/// `study.optimize(|ctx| { .. })` used to fail with `error[E0282]: type
/// annotations needed`: a bound of `impl Objective` gives the compiler nothing
/// to deduce a closure's argument type from. [`Study::optimize`] is therefore
/// bound by a *function trait*, which does, and
/// [`Study::optimize_with`] keeps the general `&dyn Objective` path. This test
/// is really a compile-time assertion; the equality is the cheap proof that one
/// implementation serves both.
#[test]
fn both_entry_points_agree_and_a_closure_needs_no_annotation() {
    let run = |use_trait_object: bool| {
        // No `.storage(..)` either: in-memory is the default.
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(8))
            .create(StudyConfig::new("entry-points").with_seed(103))
            .unwrap();

        if use_trait_object {
            let objective: &dyn crate::objective::Objective =
                &|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                    Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into())
                };
            study.optimize_with(objective).unwrap();
        } else {
            // Note the bare `ctx` — this line is the regression test.
            study
                .optimize(|ctx| Ok(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?.into()))
                .unwrap();
        }
        assignments(&study)
    };

    assert_eq!(run(false).len(), 8, "the default storage really stores");
    assert_eq!(
        run(false),
        run(true),
        "`optimize` and `optimize_with` must be one implementation"
    );
}

// ------------------------------------------------------------------- doubles

/// A sampler that records how often the independent fallback is taken.
#[derive(Debug, Default)]
struct CountingSampler {
    /// The uniform draw everything is delegated to.
    inner: Random,
    /// How many independent samples were requested.
    independent: AtomicUsize,
}

impl Sampler for CountingSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(SpaceSchema::empty())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.independent.fetch_add(1, Ordering::SeqCst);
        self.inner.draw(trial.sampler_seed, name, dist)
    }

    fn reseed(&self, _seed: u64) {}
}

/// A normal sampler whose first terminal state snapshot fails. The next state
/// call succeeds so the fallback's durable outbox can finish and expose the
/// retained retry effect deterministically.
#[derive(Debug)]
struct StateFailsOnceSampler {
    inner: Random,
    fail_state: AtomicBool,
}

impl StateFailsOnceSampler {
    fn new() -> Self {
        Self {
            inner: Random::new(),
            fail_state: AtomicBool::new(true),
        }
    }
}

impl Sampler for StateFailsOnceSampler {
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        self.inner.infer_relative_space(study)
    }

    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        self.inner.sample_relative(study, trial, space)
    }

    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.inner.sample_independent(study, trial, name, dist)
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        if self.fail_state.swap(false, Ordering::SeqCst) {
            Err(Error::Sampler("injected sampler state failure".into()))
        } else {
            Ok(None)
        }
    }

    fn reseed(&self, seed: u64) {
        self.inner.reseed(seed);
    }
}

/// A sampler that answers differently on every call, so that a replayed value
/// is distinguishable from a resampled one.
#[derive(Debug, Default)]
struct WalkingSampler {
    /// How many draws have been served.
    calls: AtomicU64,
}

impl Sampler for WalkingSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(SpaceSchema::empty())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _space: &SpaceSchema,
    ) -> Result<Assignment> {
        Ok(Assignment::new())
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        let step = self.calls.fetch_add(1, Ordering::SeqCst);
        #[allow(clippy::cast_precision_loss, reason = "a handful of test draws")]
        let unit = (step as f64) / 10.0;
        dist.from_unit(unit)
    }

    fn reseed(&self, _seed: u64) {}
}

/// Prunes every trial at (or after) a fixed step.
#[derive(Debug)]
struct PruneAtStep {
    /// The step at which the trial is stopped.
    step: u64,
}

impl Scheduler for PruneAtStep {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(if step >= self.step {
            Decision::Prune
        } else {
            Decision::Continue
        })
    }
}

/// Answers one decision, whatever happened.
#[derive(Debug)]
struct FixedDecision(Decision);

impl Scheduler for FixedDecision {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(self.0.clone())
    }
}

/// Pauses once and fails exactly its first durable scheduler-state capture.
#[derive(Debug)]
struct StateFailsOncePauseScheduler {
    fail_state: AtomicBool,
}

impl StateFailsOncePauseScheduler {
    fn new() -> Self {
        Self {
            fail_state: AtomicBool::new(true),
        }
    }
}

impl Scheduler for StateFailsOncePauseScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Pause)
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        if self.fail_state.swap(false, Ordering::SeqCst) {
            Err(Error::Scheduler("injected scheduler state failure".into()))
        } else {
            Ok(None)
        }
    }
}

/// Emits a command the loop cannot execute.
#[derive(Debug)]
struct CommandingScheduler;

impl Scheduler for CommandingScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        Ok(vec![Command::ResumeTrial(trial.id)])
    }
}

/// Fails to reach a decision, every time.
#[derive(Debug)]
struct BrokenScheduler;

impl Scheduler for BrokenScheduler {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Err(Error::Scheduler("no idea".into()))
    }
}

// ---------------------------------------------------------- fault injection

/// No fault: both doubles below behave exactly like the real thing.
const FAULT_NONE: u8 = 0;
/// [`Storage::create_trial`] reports a backend fault.
const FAULT_CREATE_TRIAL: u8 = 1;
/// [`Storage::write_params`] reports a backend fault.
const FAULT_WRITE_PARAMS: u8 = 2;
/// [`Storage::try_transition`] loses the `Waiting -> Running` race.
const FAULT_LOST_RACE: u8 = 3;
/// [`Sampler::infer_relative_space`] fails.
const FAULT_INFER_SPACE: u8 = 4;
/// [`Sampler::sample_relative`] reports the space exhausted.
const FAULT_SAMPLE_RELATIVE: u8 = 5;

/// Implements the unchanged lifecycle operations for test storage proxies,
/// while allowing reservation and claim fault hooks to stay explicit.
macro_rules! lifecycle_proxy {
    (
        $ty:ty,
        reserve |$reserve_self:ident, $reserve_request:ident| $reserve_body:block,
        claim |$claim_self:ident, $claim_request:ident| $claim_body:block $(,)?
    ) => {
        impl TrialLifecycleStorage for $ty {
            fn reserve_and_create_if_budget(
                &self,
                $reserve_request: ReserveAndCreateRequest,
            ) -> Result<ReservationOutcome> {
                let $reserve_self = self;
                $reserve_body
            }

            fn abandon(&self, request: AbandonRequest) -> Result<bool> {
                TrialLifecycleStorage::abandon(&self.inner, request)
            }

            fn observe(&self, trial: TrialId) -> Result<LeaseObservation> {
                TrialLifecycleStorage::observe(&self.inner, trial)
            }

            fn observe_finalization(
                &self,
                study: StudyId,
            ) -> Result<crate::storage::FinalizationObservation> {
                TrialLifecycleStorage::observe_finalization(&self.inner, study)
            }

            fn acquire_finalization(
                &self,
                request: crate::storage::FinalizationAcquireRequest,
            ) -> Result<crate::storage::FinalizationToken> {
                TrialLifecycleStorage::acquire_finalization(&self.inner, request)
            }

            fn renew_finalization(
                &self,
                token: crate::storage::FinalizationToken,
            ) -> Result<crate::storage::FinalizationObservation> {
                TrialLifecycleStorage::renew_finalization(&self.inner, token)
            }

            fn release_finalization(&self, token: crate::storage::FinalizationToken) -> Result<()> {
                TrialLifecycleStorage::release_finalization(&self.inner, token)
            }

            fn claim(&self, $claim_request: ClaimRequest) -> Result<TrialOwnerToken> {
                let $claim_self = self;
                $claim_body
            }

            fn renew(&self, request: RenewRequest) -> Result<LeaseObservation> {
                TrialLifecycleStorage::renew(&self.inner, request)
            }

            fn fail_stale(&self, request: FailStaleRequest) -> Result<bool> {
                TrialLifecycleStorage::fail_stale(&self.inner, request)
            }

            fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
                TrialLifecycleStorage::fenced_mutate(&self.inner, request)
            }

            fn terminal(&self, request: TerminalRequest) -> Result<()> {
                TrialLifecycleStorage::terminal(&self.inner, request)
            }

            fn terminal_with_intent(
                &self,
                request: TerminalRequest,
                intent: crate::storage::FinalizationIntent,
            ) -> Result<crate::storage::OutboxKey> {
                TrialLifecycleStorage::terminal_with_intent(&self.inner, request, intent)
            }

            fn terminal_with_intent_owned(
                &self,
                owner: crate::storage::FinalizationToken,
                request: TerminalRequest,
                intent: crate::storage::FinalizationIntent,
            ) -> Result<crate::storage::OutboxKey> {
                TrialLifecycleStorage::terminal_with_intent_owned(
                    &self.inner,
                    owner,
                    request,
                    intent,
                )
            }

            fn advance_outbox(
                &self,
                request: crate::storage::OutboxAdvanceRequest,
            ) -> Result<crate::storage::OutboxPhase> {
                TrialLifecycleStorage::advance_outbox(&self.inner, request)
            }

            fn mutate_owned(
                &self,
                owner: crate::storage::FinalizationToken,
                request: FencedMutationRequest,
            ) -> Result<()> {
                TrialLifecycleStorage::mutate_owned(&self.inner, owner, request)
            }

            fn advance_outbox_owned(
                &self,
                owner: crate::storage::FinalizationToken,
                request: crate::storage::OutboxAdvanceRequest,
                operation: crate::OperationId,
            ) -> Result<crate::storage::OutboxPhase> {
                TrialLifecycleStorage::advance_outbox_owned(&self.inner, owner, request, operation)
            }

            fn get_outbox(
                &self,
                key: crate::storage::OutboxKey,
            ) -> Result<Option<crate::storage::OutboxRecord>> {
                TrialLifecycleStorage::get_outbox(&self.inner, key)
            }

            fn list_outbox(&self) -> Result<Vec<crate::storage::OutboxRecord>> {
                TrialLifecycleStorage::list_outbox(&self.inner)
            }

            fn list_outbox_page(
                &self,
                request: crate::storage::OutboxPageRequest,
            ) -> Result<crate::storage::OutboxPage> {
                TrialLifecycleStorage::list_outbox_page(&self.inner, request)
            }

            fn complete_outbox_effect(
                &self,
                request: crate::storage::OutboxEffectCompletion,
            ) -> Result<()> {
                TrialLifecycleStorage::complete_outbox_effect(&self.inner, request)
            }

            fn create_replacement(
                &self,
                effect: crate::storage::OutboxEffectKey,
            ) -> Result<crate::storage::ReplacementOutcome> {
                TrialLifecycleStorage::create_replacement(&self.inner, effect)
            }

            fn put_finalized_state(
                &self,
                request: crate::storage::FinalizedStateRequest,
            ) -> Result<()> {
                TrialLifecycleStorage::put_finalized_state(&self.inner, request)
            }
        }
    };
}

/// [`MemStorage`], breakable at one stage at a time.
///
/// It shares its switch with [`FaultySampler`], so one setting selects the
/// failure stage across both seams and a test can walk every reachable failure
/// path of [`Study::ask`] in one loop.
#[derive(Debug)]
struct FaultyStorage {
    /// The real backend.
    inner: MemStorage,
    /// Which stage to break, if any.
    fault: Arc<AtomicU8>,
}

impl FaultyStorage {
    /// A backend that breaks whatever `fault` currently selects.
    fn new(fault: &Arc<AtomicU8>) -> Self {
        Self {
            inner: MemStorage::new(),
            fault: Arc::clone(fault),
        }
    }

    /// `true` if `fault` is the stage currently selected.
    fn breaks(&self, fault: u8) -> bool {
        self.fault.load(Ordering::SeqCst) == fault
    }
}

impl Storage for FaultyStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        if self.breaks(FAULT_CREATE_TRIAL) {
            return Err(Error::Storage("injected: create_trial".into()));
        }
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        if self.breaks(FAULT_LOST_RACE) && to == TrialState::Running {
            // A lost race, which is `Ok(false)` by contract, never an error.
            return Ok(false);
        }
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        if self.breaks(FAULT_WRITE_PARAMS) {
            return Err(Error::Storage("injected: write_params".into()));
        }
        self.inner.write_params(trial, batch)
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.inner.report(trial, step, values)
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.inner.set_values(trial, values)
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.inner.set_error(trial, message)
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

lifecycle_proxy!(
    FaultyStorage,
    reserve | this,
    request | {
        if this.breaks(FAULT_CREATE_TRIAL) {
            Err(Error::Storage("injected: reserve_and_create".into()))
        } else {
            TrialLifecycleStorage::reserve_and_create_if_budget(&this.inner, request)
        }
    },
    claim | this,
    request | {
        if this.breaks(FAULT_WRITE_PARAMS) {
            Err(Error::Storage("injected: atomic parameter claim".into()))
        } else if this.breaks(FAULT_LOST_RACE) {
            Err(Error::LeaseLost)
        } else {
            TrialLifecycleStorage::claim(&this.inner, request)
        }
    },
);

/// [`Random`], breakable at one stage at a time; see [`FaultyStorage`].
#[derive(Debug)]
struct FaultySampler {
    /// The real sampler.
    inner: Random,
    /// Which stage to break, if any.
    fault: Arc<AtomicU8>,
}

impl FaultySampler {
    /// A sampler that breaks whatever `fault` currently selects.
    fn new(fault: &Arc<AtomicU8>) -> Self {
        Self {
            inner: Random::new(),
            fault: Arc::clone(fault),
        }
    }

    /// `true` if `fault` is the stage currently selected.
    fn breaks(&self, fault: u8) -> bool {
        self.fault.load(Ordering::SeqCst) == fault
    }
}

impl Sampler for FaultySampler {
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        if self.breaks(FAULT_INFER_SPACE) {
            return Err(Error::Sampler("injected: infer_relative_space".into()));
        }
        self.inner.infer_relative_space(study)
    }

    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        if self.breaks(FAULT_SAMPLE_RELATIVE) {
            return Err(Error::SpaceExhausted);
        }
        self.inner.sample_relative(study, trial, space)
    }

    fn sample_independent(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        self.inner.sample_independent(study, trial, name, dist)
    }

    fn reseed(&self, seed: u64) {
        self.inner.reseed(seed);
    }
}

/// [`MemStorage`] whose `n`-th `create_trial` faults, exactly once.
///
/// Only the worker-cancellation test needs it, and that test needs threads.
#[cfg(feature = "system")]
#[derive(Debug)]
struct FaultOnce {
    /// The real backend.
    inner: MemStorage,
    /// How many `create_trial` calls have been served.
    calls: AtomicUsize,
    /// Which call number faults.
    fault_at: usize,
}

#[cfg(feature = "system")]
impl FaultOnce {
    /// A backend whose `fault_at`-th `create_trial` fails.
    fn new(fault_at: usize) -> Self {
        Self {
            inner: MemStorage::new(),
            calls: AtomicUsize::new(0),
            fault_at,
        }
    }
}

#[cfg(feature = "system")]
impl Storage for FaultOnce {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        if self.calls.fetch_add(1, Ordering::SeqCst) + 1 == self.fault_at {
            return Err(Error::Storage("injected: the backend went away".into()));
        }
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        self.inner.write_params(trial, batch)
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.inner.report(trial, step, values)
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.inner.set_values(trial, values)
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.inner.set_error(trial, message)
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

#[cfg(feature = "system")]
lifecycle_proxy!(
    FaultOnce,
    reserve | this,
    request | {
        if this.calls.fetch_add(1, Ordering::SeqCst) + 1 == this.fault_at {
            Err(Error::Storage("injected: the backend went away".into()))
        } else {
            TrialLifecycleStorage::reserve_and_create_if_budget(&this.inner, request)
        }
    },
    claim | this,
    request | { TrialLifecycleStorage::claim(&this.inner, request) },
);

/// [`MemStorage`] plus counters, to observe how chatty the loop is.
#[derive(Debug)]
struct CountingStorage {
    /// The real backend.
    inner: MemStorage,
    /// How many parameter batches were written.
    write_params: AtomicUsize,
    /// How many incremental reads were made.
    syncs: AtomicUsize,
}

impl CountingStorage {
    /// An empty counting backend.
    fn new() -> Self {
        Self {
            inner: MemStorage::new(),
            write_params: AtomicUsize::new(0),
            syncs: AtomicUsize::new(0),
        }
    }
}

impl Storage for CountingStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        self.inner.create_trial(study, template)
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.inner.try_transition(trial, from, to)
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        self.write_params.fetch_add(1, Ordering::SeqCst);
        self.inner.write_params(trial, batch)
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.inner.report(trial, step, values)
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.inner.set_values(trial, values)
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.inner.set_error(trial, message)
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        self.syncs.fetch_add(1, Ordering::SeqCst);
        self.inner.sync(study, cursor)
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

lifecycle_proxy!(
    CountingStorage,
    reserve | this,
    request | { TrialLifecycleStorage::reserve_and_create_if_budget(&this.inner, request) },
    claim | this,
    request | {
        if !request.params.is_empty() {
            this.write_params.fetch_add(1, Ordering::SeqCst);
        }
        TrialLifecycleStorage::claim(&this.inner, request)
    },
);

// =========================================================================
// Sampler/scheduler STATE PERSISTENCE
//
// The acceptance oracle stateful samplers such as CMA-ES rely on: a study torn
// down and resumed must reproduce, bit for bit, what a never-closed study would
// sample next (`docs/concepts/determinism.md`). Proven with a deliberately
// *stateful* sampler whose next draw is a pure function of internal state that
// cannot be recomputed from the StudyView — over both MemStorage and (behind
// `system`) a JournalStorage reopened from disk, so the journal's
// float-exactness path is exercised through a state blob carrying floats.
// =========================================================================

/// How many trials each half of the resume test runs.
const COUNTER_N: usize = 6;

/// The single tuned parameter, identical in the space and in the objective's
/// `suggest`, so step 4 of the priority chain replays the ask-time draw exactly.
fn dist_x() -> Distribution {
    Distribution::float(0.0, 1.0).unwrap()
}

/// A one-parameter space over [`dist_x`].
fn counter_space() -> SpaceSchema {
    SpaceSchema::new([ParamSpec::new("x", dist_x()).unwrap()]).unwrap()
}

/// State that cannot be recomputed from history: a step counter and a running
/// sum of objective values, both floats (so the journal round-trip is under
/// test).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
struct CounterState {
    counter: f64,
    running_sum: f64,
}

/// The CMA-ES stand-in: its next draw depends on state advanced at ask time
/// (the counter) and at trial end (the running sum), neither derivable from the
/// [`StudyView`]. If the state seam fails to persist or restore it — or a
/// journal reopen drifts the float sum by even one ULP — the resumed study
/// diverges from the never-closed one and the test catches it.
struct CounterSampler {
    state: Mutex<CounterState>,
    dist: Distribution,
}

impl CounterSampler {
    fn new() -> Self {
        Self {
            state: Mutex::new(CounterState {
                counter: 0.0,
                running_sum: 0.0,
            }),
            dist: dist_x(),
        }
    }
}

impl Sampler for CounterSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(counter_space())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut state = self.state.lock().unwrap();
        // A value derived from BOTH counter and running sum — a wrong (or
        // float-drifted) state produces a different draw.
        let u = (state.counter * 0.013_7 + state.running_sum * 0.031).rem_euclid(1.0);
        let value = self.dist.from_unit(u)?;
        state.counter += 1.0;
        let mut assignment = Assignment::new();
        for spec in space {
            assignment.insert(spec.name(), value);
        }
        Ok(assignment)
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        // Never reached: the objective asks for the exact declared distribution,
        // so the ask-time relative draw is replayed (step 4 of the chain).
        dist.from_unit(0.5)
    }

    fn after_trial(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        if let Some(value) = trial.single_objective_value() {
            self.state.lock().unwrap().running_sum += value;
        }
        Ok(())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        let state = *self.state.lock().unwrap();
        Ok(Some(StateBlob::encode("test.counter", 1, &state)?))
    }

    fn restore_state(&self, blob: &StateBlob) -> Result<()> {
        *self.state.lock().unwrap() = blob.decode()?;
        Ok(())
    }

    fn reseed(&self, _seed: u64) {}
}

/// The objective under test: suggest `x` under the exact declared distribution
/// and return it, so the running sum accumulates the drawn values.
fn counter_objective(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let value = ctx.suggest("x", &dist_x())?.as_f64().unwrap();
    Ok(value.into())
}

/// Each trial's `x`, in trial-number order.
fn collect_x(study: &Study) -> Vec<f64> {
    study
        .view()
        .unwrap()
        .all()
        .map(|trial| trial.params.get("x").unwrap().as_f64().unwrap())
        .collect()
}

/// A never-closed reference run of `trials` trials in one handle.
fn counter_reference(trials: usize) -> Vec<f64> {
    let study = Study::builder()
        .storage(Arc::new(MemStorage::new()))
        .sampler(Arc::new(CounterSampler::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(u64::try_from(trials).unwrap()))
        .create(
            StudyConfig::new("counter")
                .with_seed(7)
                .with_space(counter_space()),
        )
        .unwrap();
    study.optimize(counter_objective).unwrap();
    collect_x(&study)
}

#[test]
fn a_stateful_sampler_resumes_with_identical_state_over_memstorage() {
    let reference = counter_reference(2 * COUNTER_N);

    // One shared backend; two handles with independent (fresh) sampler
    // instances — the resume must carry state through storage, not the object.
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let id = {
        let study = Study::builder()
            .storage(Arc::clone(&storage))
            .sampler(Arc::new(CounterSampler::new()))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(u64::try_from(COUNTER_N).unwrap()))
            .create(
                StudyConfig::new("counter")
                    .with_seed(7)
                    .with_space(counter_space()),
            )
            .unwrap();
        study.optimize(counter_objective).unwrap();
        study.id()
    };
    let study = Study::builder()
        .storage(Arc::clone(&storage))
        .sampler(Arc::new(CounterSampler::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(u64::try_from(2 * COUNTER_N).unwrap()))
        .load(id)
        .unwrap();
    study.optimize(counter_objective).unwrap();
    let resumed = collect_x(&study);

    // The sampler is genuinely stateful: the second half differs from the first,
    // so a broken restore (state reset to zero) would reproduce the *first* half
    // and diverge from the reference — which is exactly what this catches.
    assert_ne!(
        reference[..COUNTER_N],
        reference[COUNTER_N..],
        "the stateful sampler must be non-constant for the test to bite"
    );
    assert_eq!(
        resumed, reference,
        "a resumed study must reproduce the never-closed draws exactly"
    );
}

#[cfg(feature = "system")]
#[test]
fn a_stateful_sampler_resumes_over_a_journal_with_float_exact_state() {
    use crate::storage::JournalStorage;
    use std::path::PathBuf;

    struct TempDir {
        path: PathBuf,
    }
    impl TempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("atune-pstate-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    let reference = counter_reference(2 * COUNTER_N);

    let dir = TempDir::new();
    let path = dir.path.join("study.atj");

    // First handle: create + run half, persisting sampler state to the journal,
    // then drop everything so the reopen must read state back from disk.
    let id = {
        let storage: Arc<dyn Storage> = Arc::new(JournalStorage::open(&path).unwrap());
        let study = Study::builder()
            .storage(storage)
            .sampler(Arc::new(CounterSampler::new()))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(u64::try_from(COUNTER_N).unwrap()))
            .create(
                StudyConfig::new("counter")
                    .with_seed(7)
                    .with_space(counter_space()),
            )
            .unwrap();
        study.optimize(counter_objective).unwrap();
        study.id()
    };

    // Reopen from disk (replay): the persisted state — including its float
    // running-sum — must round-trip exactly for the resumed draws to match.
    let storage: Arc<dyn Storage> = Arc::new(JournalStorage::open(&path).unwrap());
    let study = Study::builder()
        .storage(storage)
        .sampler(Arc::new(CounterSampler::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(u64::try_from(2 * COUNTER_N).unwrap()))
        .load(id)
        .unwrap();
    study.optimize(counter_objective).unwrap();
    let resumed = collect_x(&study);

    assert_ne!(
        reference[..COUNTER_N],
        reference[COUNTER_N..],
        "the stateful sampler must be non-constant for the test to bite"
    );
    assert_eq!(
        resumed, reference,
        "state restored from a reopened journal must reproduce the exact draws, floats included"
    );
}

// =========================================================================
// The CHECKPOINT CONTRACT + Pause/Fork/Resume EXECUTION
// =========================================================================

/// Pauses the first trial to report (once), then resumes it when a *different*
/// trial completes (once) — a minimal pause/resume policy, no real PBT.
#[derive(Debug)]
struct PauseThenResume {
    paused: Mutex<Option<TrialId>>,
    resumed: AtomicBool,
}

impl PauseThenResume {
    fn new() -> Self {
        Self {
            paused: Mutex::new(None),
            resumed: AtomicBool::new(false),
        }
    }
}

impl Scheduler for PauseThenResume {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        let mut paused = self.paused.lock().unwrap();
        if paused.is_none() {
            *paused = Some(trial.id);
            return Ok(Decision::Pause);
        }
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let paused = *self.paused.lock().unwrap();
        if let Some(target) = paused
            && target != trial.id
            && !self.resumed.swap(true, Ordering::SeqCst)
        {
            return Ok(vec![Command::ResumeTrial(target)]);
        }
        Ok(Vec::new())
    }
}

#[test]
fn a_paused_trial_is_resumed_from_its_checkpoint_and_completes() {
    let runs: Arc<Mutex<BTreeMap<TrialId, u32>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let resume_had_checkpoint = Arc::new(AtomicBool::new(false));
    // The step the resumed run was told its checkpoint sits at (`u64::MAX` = it
    // saw `None`), so the resume can continue the resource axis (fix: parent_step).
    let resume_saw_step = Arc::new(AtomicU64::new(u64::MAX));

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(PauseThenResume::new()))
        .budget(Budget::trials(2))
        .create(StudyConfig::new("resume").with_seed(41))
        .unwrap();

    let runs_obj = Arc::clone(&runs);
    let had_ckpt_obj = Arc::clone(&resume_had_checkpoint);
    let saw_step_obj = Arc::clone(&resume_saw_step);
    study
        .optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let run = {
                let mut map = runs_obj.lock().unwrap();
                let count = map.entry(ctx.meta().id).or_insert(0);
                *count += 1;
                *count
            };
            if run == 1 {
                // First run: record a checkpoint reference at step 7, then report
                // (which may pause this trial).
                ctx.record_checkpoint(7, format!("ckpt/{}", ctx.meta().id.get()))?;
                ctx.report(1, &[0.5])?;
                Ok(0.5.into())
            } else {
                // Resumed run: the trial was handed its own checkpoint back, at
                // the step it was recorded at, so it can continue from there.
                had_ckpt_obj.store(ctx.parent_checkpoint().is_some(), Ordering::SeqCst);
                saw_step_obj.store(ctx.parent_step().unwrap_or(u64::MAX), Ordering::SeqCst);
                ctx.report(2, &[0.4])?;
                Ok(0.4.into())
            }
        })
        .unwrap();

    let view = study.view().unwrap();
    let trial0 = view.get(crate::id::TrialNumber::new(0)).unwrap();
    let trial1 = view.get(crate::id::TrialNumber::new(1)).unwrap();

    // Trial 0 was paused on its first report, then resumed and completed.
    assert_eq!(
        trial0.state,
        TrialState::Complete,
        "the resumed trial ran to completion"
    );
    assert_eq!(
        runs.lock().unwrap().get(&trial0.id).copied(),
        Some(2),
        "the resumed trial ran twice: once before the pause, once after the resume"
    );
    assert!(
        resume_had_checkpoint.load(Ordering::SeqCst),
        "the resumed trial was handed its own checkpoint reference"
    );
    assert_eq!(
        resume_saw_step.load(Ordering::SeqCst),
        7,
        "the resumed trial was told the step its checkpoint sits at, so it can \
         continue the resource axis rather than restart at zero"
    );
    // Trial 1 (which triggered the resume) ran once and completed.
    assert_eq!(trial1.state, TrialState::Complete);
    assert_eq!(runs.lock().unwrap().get(&trial1.id).copied(), Some(1));
}

/// Forks a child of the first reporting trial exactly once, with a fixed
/// mutation.
#[derive(Debug)]
struct ForkOnce {
    forked: AtomicBool,
    mutation: Assignment,
}

impl Scheduler for ForkOnce {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if self.forked.swap(true, Ordering::SeqCst) {
            return Ok(Decision::Continue);
        }
        Ok(Decision::Fork {
            parent: trial.id,
            mutation: self.mutation.clone(),
        })
    }
}

#[test]
fn a_fork_creates_a_child_with_the_parent_lineage_and_mutation() {
    let space = SpaceSchema::new([
        ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
        ParamSpec::new("y", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
    ])
    .unwrap();
    let mut mutation = Assignment::new();
    mutation.insert("x", ParamValue::F64(0.9)); // a scalar (allowed) perturbation

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        }))
        .budget(Budget::trials(3))
        .create(StudyConfig::new("fork").with_seed(5).with_space(space))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            let y = ctx.suggest_f64("y", 0.0..=1.0, Scale::Linear)?;
            ctx.report(1, &[x + y])?;
            Ok((x + y).into())
        })
        .unwrap();

    let view = study.view().unwrap();
    let parent = view.get(crate::id::TrialNumber::new(0)).unwrap();
    let child = view.get(crate::id::TrialNumber::new(1)).unwrap();

    // The lineage is recorded and readable: the child points at its parent.
    assert_eq!(
        child.parent,
        Some(parent.id),
        "the forked child records its parent trial"
    );
    // Its mutated parameter is the fork's value; unmutated ones are inherited
    // from the parent verbatim.
    assert_eq!(
        child.params.get("x"),
        Some(&ParamValue::F64(0.9)),
        "the mutated parameter takes the fork's value"
    );
    assert_eq!(
        child.params.get("y"),
        parent.params.get("y"),
        "an unmutated parameter is inherited from the parent"
    );
}

#[test]
fn a_fork_mutation_of_a_shape_parameter_is_refused() {
    let space = SpaceSchema::new([ParamSpec::new(
        "opt",
        Distribution::cat_labels(["adam", "sgd"]).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let mut mutation = Assignment::new();
    mutation.insert("opt", ParamValue::Cat(1)); // a categorical (shape) mutation

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        }))
        .budget(Budget::trials(2))
        .retry_policy(RetryPolicy::times(1))
        .create(
            StudyConfig::new("fork-shape")
                .with_seed(5)
                .with_space(space),
        )
        .unwrap();

    let err = study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_cat("opt", &["adam", "sgd"])?;
            ctx.report(1, &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap_err();
    assert!(
        matches!(&err, Error::InvalidSpace(message) if message.contains("scalar") && message.contains("shape")),
        "a shape mutation must be refused loudly: {err:?}"
    );
    let view = study.view().unwrap();
    assert_eq!(
        view.running().count(),
        0,
        "invalid fork prep cannot strand Running"
    );
    let failed = view
        .failed()
        .next()
        .expect("source trial is terminally failed");
    let retry = view
        .all()
        .find(|trial| trial.state == TrialState::Waiting)
        .expect("the failed source retains its retry intent");
    assert_eq!(study.retry_record(retry.id).unwrap().unwrap().attempt, 1);
    assert_eq!(
        retry.params, failed.params,
        "retry uses the full context configuration"
    );
}

#[test]
fn sampler_state_failure_terminalizes_and_keeps_the_full_retry_configuration() {
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let study = Study::builder()
        .storage(storage_trait)
        .sampler(Arc::new(StateFailsOnceSampler::new()))
        .budget(Budget::trials(2))
        .retry_policy(RetryPolicy::times(1))
        .create(
            StudyConfig::new("sampler-state-fallback")
                .with_seed(7)
                .with_space(one_param_space()),
        )
        .unwrap();

    let error = study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            Err(Error::Sampler(
                "objective failed before finalization".into(),
            ))
        })
        .unwrap_err();
    assert!(error.to_string().contains("injected sampler state failure"));

    let view = study.view().unwrap();
    assert_eq!(
        view.running().count(),
        0,
        "state capture cannot strand Running"
    );
    let failed = view.failed().next().expect("source trial is failed");
    let failed_params = failed.params.clone();
    let pending = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .list_outbox()
        .expect("list pending finalizations");
    assert_eq!(pending.len(), 1, "failed source retains one retry outbox");
    assert_eq!(pending[0].phase, OutboxPhase::Initial);
    assert!(
        matches!(
            study.recover_finalizations(),
            Err(Error::Conflict(message)) if message.contains("seam runtime is poisoned")
        ),
        "the poisoned runtime cannot retry callbacks"
    );

    let fresh = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(Random::new()))
        .scheduler(Arc::new(NopScheduler::new()))
        .worker(WorkerId::new(701))
        .load(study.id())
        .expect("fresh seams recover the retained retry outbox");
    let view = fresh.view().unwrap();
    let retry = view
        .all()
        .find(|trial| trial.state == TrialState::Waiting)
        .expect("the fresh runtime applies the retained retry effect");
    assert_eq!(fresh.retry_record(retry.id).unwrap().unwrap().attempt, 1);
    assert_eq!(
        retry.params, failed_params,
        "retry retained the complete configuration"
    );
}

#[test]
fn scheduler_pause_state_failure_terminalizes_and_keeps_the_retry_intent() {
    let storage = Arc::new(MemStorage::new());
    let storage_trait: Arc<dyn Storage> = Arc::clone(&storage) as Arc<dyn Storage>;
    let study = Study::builder()
        .storage(storage_trait)
        .scheduler(Arc::new(StateFailsOncePauseScheduler::new()))
        .budget(Budget::trials(2))
        .retry_policy(RetryPolicy::times(1))
        .create(
            StudyConfig::new("scheduler-state-fallback")
                .with_seed(11)
                .with_space(one_param_space()),
        )
        .unwrap();

    let error = study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            ctx.report(1, &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected scheduler state failure")
    );

    let view = study.view().unwrap();
    assert_eq!(
        view.running().count(),
        0,
        "pause-state failure cannot strand Running"
    );
    let failed = view.failed().next().expect("paused source is failed");
    let failed_params = failed.params.clone();
    let pending = storage
        .trial_lifecycle()
        .expect("memory lifecycle capability")
        .list_outbox()
        .expect("list pending finalizations");
    assert_eq!(
        pending.len(),
        1,
        "failed paused source retains one retry outbox"
    );
    assert_eq!(pending[0].phase, OutboxPhase::Initial);
    assert!(
        matches!(
            study.recover_finalizations(),
            Err(Error::Conflict(message)) if message.contains("seam runtime is poisoned")
        ),
        "the poisoned runtime cannot retry callbacks"
    );

    let fresh = Study::builder()
        .storage(Arc::clone(&storage) as Arc<dyn Storage>)
        .sampler(Arc::new(Random::new()))
        .scheduler(Arc::new(NopScheduler::new()))
        .worker(WorkerId::new(702))
        .load(study.id())
        .expect("fresh seams recover the retained pause retry outbox");
    let view = fresh.view().unwrap();
    let retry = view
        .all()
        .find(|trial| trial.state == TrialState::Waiting)
        .expect("the fresh runtime applies the retained pause retry effect");
    assert_eq!(fresh.retry_record(retry.id).unwrap().unwrap().attempt, 1);
    assert_eq!(
        retry.params, failed_params,
        "pause retry retained the full configuration"
    );
}

#[test]
fn durable_resume_replay_acknowledges_a_terminal_race_but_direct_resume_does_not() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(storage.clone())
        .budget(Budget::trials(3))
        .create(StudyConfig::new("resume-race"))
        .unwrap();
    let lifecycle = storage.trial_lifecycle().unwrap();

    let target = study.ask().unwrap().unwrap();
    let target_id = target.meta().id;
    study.tell_paused(target).unwrap();

    let source = study.ask().unwrap().unwrap();
    let source_token = source.handoff_token().unwrap();
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(source_token, TerminalOutcome::Complete(vec![1.0])),
            FinalizationIntent::new().with_effect(OutboxEffectIntent::resume(0, target_id)),
        )
        .unwrap();

    // Move the durable source outbox through validation while the target is
    // still paused. The target is then terminalized before effect application,
    // reproducing the replay race without timing dependence.
    let finalization = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study.id()))
        .unwrap();
    for phase in [
        OutboxPhase::Initial,
        OutboxPhase::Sampler,
        OutboxPhase::Scheduler,
        OutboxPhase::Resume,
    ] {
        lifecycle
            .advance_outbox_owned(
                finalization,
                OutboxAdvanceRequest::new(key, phase),
                crate::OperationId::NONE,
            )
            .unwrap();
    }
    lifecycle.release_finalization(finalization).unwrap();
    let target_token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Paused(target_id),
            WorkerId::new(9),
            0,
        ))
        .unwrap();
    lifecycle
        .terminal_with_intent(
            TerminalRequest::new(target_token, TerminalOutcome::Complete(vec![2.0])),
            FinalizationIntent::new(),
        )
        .unwrap();

    study.recover_finalizations().unwrap();
    let replayed = lifecycle.get_outbox(key).unwrap().unwrap();
    assert_eq!(replayed.phase, OutboxPhase::Done);
    assert_eq!(
        storage.get_trial(target_id).unwrap().state,
        TrialState::Complete
    );
    // `resuming_a_non_paused_trial_is_refused` separately pins the direct
    // scheduler-command path: the replay-only race tolerance must not widen
    // that validation.
}

// =========================================================================
// Scheduler FAN VISIBILITY
//
// A scheduler at trial end can read the finishing trial's per-seed fan through
// FrozenTrial::replicates (populated by the loop for a fanned study).
// =========================================================================

/// Records how many replicates each finishing trial carried at `on_trial_end`.
#[derive(Debug)]
struct FanWatcher {
    seen: Arc<Mutex<Vec<usize>>>,
}

impl Scheduler for FanWatcher {
    fn fan_report_mode(&self) -> crate::scheduler::FanReportMode {
        crate::scheduler::FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }

    fn on_trial_end(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        self.seen.lock().unwrap().push(trial.replicates.len());
        Ok(Vec::new())
    }
}

#[test]
fn a_scheduler_reads_the_finishing_trials_fan_at_trial_end() {
    use crate::seed_protocol::SeedProtocol;

    let seen = Arc::new(Mutex::new(Vec::new()));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(FanWatcher {
            seen: Arc::clone(&seen),
        }))
        .budget(Budget::trials(2))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .create(
            StudyConfig::new("fan-visible")
                .with_seed(11)
                .with_space(counter_space()),
        )
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let value = ctx.suggest("x", &dist_x())?.as_f64().unwrap();
            Ok(value.into())
        })
        .unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2, "on_trial_end ran for both fanned trials");
    assert!(
        seen.iter().all(|&k| k == 3),
        "each finishing trial carried its 3-seed fan through the seam: {seen:?}"
    );
}

#[derive(Debug)]
struct DefaultFanMode;

impl Scheduler for DefaultFanMode {
    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        Ok(Decision::Continue)
    }
}

#[test]
fn a_custom_scheduler_must_opt_in_before_a_fan_study_is_created() {
    use crate::seed_protocol::SeedProtocol;

    let storage = Arc::new(MemStorage::new());
    let result = Study::builder()
        .storage(storage.clone())
        .scheduler(Arc::new(DefaultFanMode))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("fan-rejected"));
    assert!(matches!(result, Err(Error::Unsupported(_))));
    assert_eq!(
        storage.study_count().unwrap(),
        0,
        "configuration rejection must precede durable study creation"
    );
}

#[test]
fn patient_preserves_both_positive_and_rejected_fan_capabilities() {
    use crate::scheduler::Patient;
    use crate::seed_protocol::SeedProtocol;

    let rejected_storage = Arc::new(MemStorage::new());
    let rejected = Study::builder()
        .storage(rejected_storage.clone())
        .scheduler(Arc::new(Patient::new(1, Arc::new(DefaultFanMode))))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("patient-fan-rejected"));
    assert!(matches!(rejected, Err(Error::Unsupported(_))));
    assert_eq!(rejected_storage.study_count().unwrap(), 0);

    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler = Patient::new(
        0,
        Arc::new(AggregateFanPruner {
            seen: Arc::clone(&seen),
        }),
    );
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(scheduler))
        .budget(Budget::trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("patient-fan-aligned"))
        .unwrap();
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            ctx.report(1, &[0.5])?;
            ctx.report(2, &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap();

    assert_eq!(&*seen.lock().unwrap(), &[(1, vec![0.5]), (2, vec![1.0])]);
    assert_eq!(
        study.view().unwrap().all().next().unwrap().state,
        TrialState::Pruned
    );
}

#[derive(Debug)]
struct AggregateFanPruner {
    seen: FanReports,
}

type FanReports = Arc<Mutex<Vec<(u64, Vec<f64>)>>>;

impl Scheduler for AggregateFanPruner {
    fn fan_report_mode(&self) -> crate::scheduler::FanReportMode {
        crate::scheduler::FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        self.seen.lock().unwrap().push((step, values.to_vec()));
        Ok(if step == 2 {
            Decision::Prune
        } else {
            Decision::Continue
        })
    }
}

#[test]
fn aligned_fan_reports_are_aggregated_and_one_decision_prunes_the_whole_fan() {
    use crate::seed_protocol::SeedProtocol;

    let seen = Arc::new(Mutex::new(Vec::new()));
    let calls = AtomicUsize::new(0);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(AggregateFanPruner {
            seen: Arc::clone(&seen),
        }))
        .budget(Budget::trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .create(StudyConfig::new("fan-aggregate"))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let replicate = f64::from(u32::try_from(calls.fetch_add(1, Ordering::SeqCst)).unwrap());
            ctx.report(1, &[replicate])?;
            ctx.report(2, &[replicate * 2.0])?;
            Ok(replicate.into())
        })
        .unwrap();

    assert_eq!(&*seen.lock().unwrap(), &[(1, vec![1.0]), (2, vec![2.0])]);
    let view = study.view().unwrap();
    let trial = view.all().next().unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(trial.objective_value(), Some(&[2.0][..]));
    assert_eq!(study.trial_fan(trial.id).unwrap().unwrap().tune.len(), 3);
}

#[test]
fn a_cut_short_pruned_fan_still_consumes_the_durable_fidelity_budget() {
    use crate::seed_protocol::SeedProtocol;

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(3).with_fidelity_units(3))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("pruned-fan-fidelity"))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            ctx.report(2, &[1.0])?;
            Err(Error::TrialPruned)
        })
        .unwrap();

    let view = study.view().unwrap();
    assert_eq!(view.len(), 2, "two 2-unit fans spend a 3-unit budget");
    for trial in view.all() {
        assert_eq!(trial.state, TrialState::Pruned);
        assert_eq!(trial.intermediates, vec![(2, Vec::<f64>::new())]);
        assert_eq!(
            trial.objective_value(),
            None,
            "the fidelity marker is not a fabricated objective"
        );
    }
}

/// Every core built-in traverses the real two-seed aligned-report path. This
/// complements the declaration catalog: adding a built-in mode without a
/// composable Study execution now fails here.
#[test]
fn every_core_builtin_executes_an_aligned_two_seed_report() {
    use crate::scheduler::{
        AshaPruner, FreezeThaw, HyperbandPruner, MedianPruner, NopScheduler, Pbt, WilcoxonPruner,
    };
    use crate::seed_protocol::SeedProtocol;

    let schedulers: Vec<(&str, Arc<dyn Scheduler>)> = vec![
        ("nop", Arc::new(NopScheduler::new())),
        ("asha", Arc::new(AshaPruner::new(10, 90, 3).unwrap())),
        (
            "hyperband",
            Arc::new(HyperbandPruner::new(10, 90, 3).unwrap()),
        ),
        ("median", Arc::new(MedianPruner::new())),
        ("wilcoxon", Arc::new(WilcoxonPruner::new())),
        ("freeze-thaw", Arc::new(FreezeThaw::new(100).unwrap())),
        ("pbt", Arc::new(Pbt::new(100).unwrap())),
    ];

    for (name, scheduler) in schedulers {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(scheduler)
            .budget(Budget::trials(1))
            .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
            .create(StudyConfig::new(format!("fan-{name}")))
            .unwrap_or_else(|error| panic!("{name} rejected fan creation: {error}"));
        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                ctx.report(1, &[2.0])?;
                Ok(2.0.into())
            })
            .unwrap_or_else(|error| panic!("{name} failed fan execution: {error}"));
        let view = study.view().unwrap();
        let trial = view.all().next().unwrap();
        assert_eq!(trial.state, TrialState::Complete, "{name}");
        assert_eq!(
            trial.intermediates,
            vec![(1, vec![2.0]), (2, vec![2.0])],
            "{name}: aligned report plus total fan-fidelity charge"
        );
        assert_eq!(
            study.trial_fan(trial.id).unwrap().unwrap().tune.len(),
            2,
            "{name}"
        );
    }
}

#[test]
fn misaligned_fan_steps_fail_loudly() {
    use crate::seed_protocol::SeedProtocol;

    let calls = AtomicUsize::new(0);
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("fan-misaligned"))
        .unwrap();
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let replicate = calls.fetch_add(1, Ordering::SeqCst);
            ctx.report(u64::try_from(replicate + 1).unwrap(), &[1.0])?;
            Ok(1.0.into())
        })
        .unwrap();

    let view = study.view().unwrap();
    let trial = view.all().next().unwrap();
    assert_eq!(trial.state, TrialState::Failed);
    assert!(
        trial
            .error
            .as_deref()
            .is_some_and(|message| message.contains("same resource steps"))
    );
}

/// A whole optimize run emits the lifecycle measurements, with honest outcomes.
///
/// The metric *shape* is pinned in `telemetry`'s own tests; what those cannot
/// show is that any code path ever emits one. A metric nothing records is a
/// dashboard that stays at zero and is read as "healthy".
#[test]
fn an_optimize_run_records_its_claim_and_outbox_measurements() {
    use crate::telemetry::{METRICS_TARGET, Metric};
    use std::sync::{Arc as StdArc, Mutex as StdMutex};

    #[derive(Debug, Default)]
    struct Seen {
        metrics: StdArc<StdMutex<Vec<(String, String)>>>,
    }

    #[derive(Debug, Default)]
    struct Row {
        metric: String,
        outcome: String,
    }

    impl tracing::field::Visit for Row {
        fn record_debug(&mut self, _field: &tracing::field::Field, _value: &dyn std::fmt::Debug) {}

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            match field.name() {
                "metric" => self.metric = value.to_owned(),
                "outcome" => self.outcome = value.to_owned(),
                _ => {}
            }
        }
    }

    impl tracing::Subscriber for Seen {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == METRICS_TARGET
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut row = Row::default();
            event.record(&mut row);
            self.metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((row.metric, row.outcome));
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    let seen = Seen::default();
    let rows = StdArc::clone(&seen.metrics);
    tracing::subscriber::with_default(seen, || {
        let study = Study::builder()
            .budget(Budget::trials(3))
            .create(StudyConfig::new("measured"))
            .unwrap();
        study
            .optimize(|_ctx: &mut TrialCtx<'_>| Ok(1.0.into()))
            .unwrap();
    });

    let rows = rows.lock().unwrap();
    let claims: Vec<&(String, String)> = rows
        .iter()
        .filter(|(metric, _)| metric == Metric::ClaimLatency.name())
        .collect();
    assert_eq!(
        claims.len(),
        3,
        "one measurement per claimed trial: {rows:?}"
    );
    assert!(
        claims.iter().all(|(_, outcome)| outcome == "ok"),
        "a healthy run claims cleanly: {claims:?}"
    );

    let lag: Vec<&(String, String)> = rows
        .iter()
        .filter(|(metric, _)| metric == Metric::OutboxLag.name())
        .collect();
    assert_eq!(lag.len(), 3, "one drain per finalized trial: {rows:?}");
    assert!(
        lag.iter().all(|(_, outcome)| outcome == "ok"),
        "nothing was left behind by a previous process: {lag:?}"
    );
}

/// Restarts the first reporting trial exactly once, with a fixed mutation.
#[derive(Debug)]
struct RestartOnce {
    fired: AtomicBool,
    mode: crate::scheduler::RestartMode,
}

impl Scheduler for RestartOnce {
    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        _step: u64,
        _values: &[f64],
    ) -> Result<Decision> {
        if self.fired.swap(true, Ordering::SeqCst) {
            return Ok(Decision::Continue);
        }
        let mut mutation = Assignment::new();
        mutation.insert("x", ParamValue::F64(0.9));
        Ok(Decision::Restart {
            parent: trial.id,
            mutation,
            mode: self.mode,
        })
    }
}

/// What each trial's objective saw: its inherited checkpoint and restart.
type Inherited =
    Arc<Mutex<BTreeMap<u64, (Option<String>, Option<u64>, Option<crate::study::Restart>)>>>;

/// Reports two four-step segments from wherever the trial starts, recording a
/// checkpoint at each, and notes what the trial inherited.
fn segment_objective(
    inherited: &Inherited,
) -> impl Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Sync + '_ {
    move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
        inherited.lock().unwrap().insert(
            ctx.meta().number.get(),
            (
                ctx.parent_checkpoint().map(str::to_owned),
                ctx.parent_step(),
                ctx.restart(),
            ),
        );
        let start = ctx.parent_step().unwrap_or(0);
        for step in [start + 4, start + 8] {
            ctx.record_checkpoint(step, format!("ckpt/{}/{step}", ctx.meta().number.get()))?;
            ctx.report(step, &[x])?;
        }
        Ok(x.into())
    }
}

fn x_space() -> SpaceSchema {
    SpaceSchema::new([ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap()])
        .unwrap()
}

/// A plain fork writes its `atune.lineage` record with the step of the
/// checkpoint it started from, and the recipe spans parent and child.
#[test]
fn a_fork_records_its_fork_step() {
    let mut mutation = Assignment::new();
    mutation.insert("x", ParamValue::F64(0.9));
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        }))
        .budget(Budget::trials(2))
        .create(
            StudyConfig::new("fork-step")
                .with_seed(5)
                .with_space(x_space()),
        )
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();

    let snapshot = study.snapshot().unwrap();
    let parent = snapshot
        .view()
        .get(crate::id::TrialNumber::new(0))
        .unwrap()
        .id;
    let child = snapshot
        .view()
        .get(crate::id::TrialNumber::new(1))
        .unwrap()
        .id;
    let origin = snapshot.fork_origin(child).copied().unwrap();
    assert_eq!(origin, crate::study::ForkOrigin::new(parent, Some(8), None));
    assert!(
        snapshot.fork_origin(parent).is_none(),
        "a root has no record"
    );
    assert_eq!(
        inherited.lock().unwrap()[&1],
        (Some("ckpt/0/8".into()), Some(8), None)
    );

    let recipe = study.recipe(child).unwrap();
    let spans: Vec<_> = recipe
        .segments
        .iter()
        .map(|segment| (segment.trial, segment.start_step, segment.end_step))
        .collect();
    assert_eq!(spans, [(0, 0, Some(8)), (1, 8, Some(16))]);
}

/// A fresh restart inherits the donor's configuration and mutation but no
/// checkpoint: no parent link, a donor edge from its record, and a seeded
/// restart the objective can read.
#[test]
fn a_fresh_restart_starts_cold_with_a_seeded_donor_edge() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(RestartOnce {
            fired: AtomicBool::new(false),
            mode: crate::scheduler::RestartMode::Fresh,
        }))
        .budget(Budget::trials(2))
        .create(StudyConfig::new("fresh").with_seed(5).with_space(x_space()))
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();

    let snapshot = study.snapshot().unwrap();
    let donor = snapshot.view().get(crate::id::TrialNumber::new(0)).unwrap();
    let child = snapshot.view().get(crate::id::TrialNumber::new(1)).unwrap();
    assert_eq!(child.parent, None, "a fresh restart inherits no checkpoint");
    assert_eq!(child.params.get("x"), Some(&ParamValue::F64(0.9)));
    let restart = crate::study::Restart::new(
        crate::scheduler::RestartMode::Fresh,
        crate::seed::seed_for(5, 1, crate::seed::Stream::Restart),
    );
    assert_eq!(inherited.lock().unwrap()[&1], (None, None, Some(restart)));
    assert_eq!(
        snapshot.fork_origin(child.id).copied(),
        Some(crate::study::ForkOrigin::new(donor.id, None, Some(restart)))
    );
    let lineage = study.lineage().unwrap();
    assert_eq!(lineage[1].parent, Some(donor.id));
    assert!(lineage[1].is_restart());

    let recipe = study.recipe(child.id).unwrap();
    assert_eq!(
        recipe.segments.len(),
        1,
        "a fresh restart begins its recipe"
    );
    assert_eq!(recipe.segments[0].end_step, Some(8));
}

/// A shrink-and-perturb restart inherits the donor's checkpoint like a fork,
/// and carries its mode and seed.
#[test]
fn a_shrink_perturb_restart_inherits_the_checkpoint() {
    let mode = crate::scheduler::RestartMode::shrink_perturb(0.4, 0.1).unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(RestartOnce {
            fired: AtomicBool::new(false),
            mode,
        }))
        .budget(Budget::trials(2))
        .create(
            StudyConfig::new("shrink")
                .with_seed(5)
                .with_space(x_space()),
        )
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();

    let snapshot = study.snapshot().unwrap();
    let donor = snapshot
        .view()
        .get(crate::id::TrialNumber::new(0))
        .unwrap()
        .id;
    let child = snapshot.view().get(crate::id::TrialNumber::new(1)).unwrap();
    assert_eq!(child.parent, Some(donor));
    let (checkpoint, step, restart) = inherited.lock().unwrap()[&1].clone();
    assert_eq!((checkpoint.as_deref(), step), (Some("ckpt/0/8"), Some(8)));
    assert_eq!(restart.map(|restart| restart.mode), Some(mode));
    assert_eq!(
        snapshot
            .fork_origin(child.id)
            .and_then(|origin| origin.fork_step),
        Some(8)
    );
    let recipe = study.recipe(child.id).unwrap();
    assert_eq!(recipe.segments.len(), 2);
    assert_eq!(
        recipe.segments[1]
            .event
            .as_ref()
            .map(|event| event.kind.as_str()),
        Some("restart")
    );
}

/// a trial is charged its highest step less the step it forked at, so a
/// fork's inherited prefix is charged once — whatever its state, however many
/// descendants share it, and however far the parent continues.
#[test]
fn the_fidelity_charge_subtracts_each_fork_base() {
    use crate::id::TrialNumber;
    let mut view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
    let mut add = |number: u64, state: TrialState, steps: &[u64]| {
        let mut trial = FrozenTrial::new(
            TrialId::new(number + 1),
            TrialNumber::new(number),
            StudyId::new(1),
            0,
        );
        trial.state = state;
        trial.intermediates = steps.iter().map(|step| (*step, vec![1.0])).collect();
        view.upsert(trial);
    };
    add(0, TrialState::Complete, &[4, 8, 16]); // parent, continued past its fork
    add(1, TrialState::Complete, &[12]); // fork at 8
    add(2, TrialState::Failed, &[10]); // failed fork at 8
    add(3, TrialState::Pruned, &[16]); // second descendant at 8
    add(4, TrialState::Complete, &[8]); // fresh restart, base 0
    add(5, TrialState::Running, &[]); // never reported
    let bases = BTreeMap::from([
        (TrialId::new(2), 8),
        (TrialId::new(3), 8),
        (TrialId::new(4), 8),
    ]);
    let used = super::handle::fidelity_used(&view, |trial| bases.get(&trial).copied().unwrap_or(0));
    assert_eq!(used, 16 + 4 + 2 + 8 + 8);
    // A base past the highest report saturates rather than wrapping.
    assert_eq!(super::handle::fidelity_used(&view, |_| 100), 0);
}

/// Through the loop: the fork child's inherited eight steps are not charged
/// again, so the budget admits one more trial than full-step charging would,
/// and a reopened handle reads the bases back from storage.
#[cfg(feature = "system")]
#[test]
fn the_fidelity_budget_charges_a_fork_prefix_once_across_a_reopen() {
    use crate::storage::JournalStorage;

    let dir = std::env::temp_dir().join(format!(
        "atune-lineage-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("study.atj");
    let builder = |limit: u64, scheduler: Arc<dyn Scheduler>| {
        Study::builder()
            .storage(Arc::new(JournalStorage::open(&path).unwrap()) as Arc<dyn Storage>)
            .clock(Arc::new(ManualClock::new(0)))
            .scheduler(scheduler)
            .budget(Budget::default().with_fidelity_units(limit))
    };
    let mut mutation = Assignment::new();
    mutation.insert("x", ParamValue::F64(0.9));
    let inherited = Inherited::default();

    // Trial 0 charges 8, its fork 16 - 8, trial 2 another 8: 24 < 25 admits a
    // fourth. Charging the fork's full 16 would stop at three.
    let id = {
        let fork = Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        });
        let study = builder(25, fork)
            .create(
                StudyConfig::new("lineage")
                    .with_seed(5)
                    .with_space(x_space()),
            )
            .unwrap();
        study.optimize(segment_objective(&inherited)).unwrap();
        assert_eq!(study.trial_count().unwrap(), 4);
        study.id()
    };

    // 32 used; a limit of 33 admits exactly one more only if the reopened
    // handle still subtracts the fork's base. No scheduler forks this time:
    // a fork child is an already-reserved replacement, which the fidelity gate
    // does not hold back.
    let study = builder(33, Arc::new(NopScheduler)).load(id).unwrap();
    study.optimize(segment_objective(&inherited)).unwrap();
    assert_eq!(study.trial_count().unwrap(), 5);
    drop(study);
    std::fs::remove_dir_all(&dir).unwrap();
}

// ------------------------------------------------- final-stage estimands

/// What one final-stage replay saw: its trial number, estimand, inherited
/// checkpoint and step, recipe, and the configuration `suggest` returned.
#[derive(Debug, Clone, PartialEq)]
struct Replayed {
    number: u64,
    evaluation: Option<crate::study::Evaluation>,
    checkpoint: Option<String>,
    step: Option<u64>,
    recipe: Option<crate::study::Recipe>,
    x: f64,
}

type Replays = Arc<Mutex<Vec<Replayed>>>;

/// A replay objective that notes what it saw, then trains a little like
/// [`segment_objective`] — reporting and checkpointing — so a test can prove
/// none of it reaches the finished trial. Scores `x + 0.5`.
fn replay_objective(
    replays: &Replays,
) -> impl Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Sync + '_ {
    move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
        replays.lock().unwrap().push(Replayed {
            number: ctx.meta().number.get(),
            evaluation: ctx.evaluation(),
            checkpoint: ctx.parent_checkpoint().map(str::to_owned),
            step: ctx.parent_step(),
            recipe: ctx.recipe().cloned(),
            x,
        });
        let start = ctx.parent_step().unwrap_or(0);
        ctx.record_checkpoint(start + 100, "replay/ckpt")?;
        ctx.report(start + 100, &[x])?;
        Ok((x + 0.5).into())
    }
}

/// Two test seeds and the `x` space.
fn estimand_config(name: &str) -> StudyConfig {
    StudyConfig::new(name)
        .with_seed(5)
        .with_space(x_space())
        .with_seed_protocol(crate::seed_protocol::SeedProtocol::new().with_test_seeds(2))
}

/// A study whose trial 0 forks trial 1 at step 8 (x = 0.9), both trained by
/// [`segment_objective`], on `storage`.
fn forked_estimand_study(storage: Arc<dyn Storage>, name: &str) -> Study {
    let mut mutation = Assignment::new();
    mutation.insert("x", ParamValue::F64(0.9));
    let study = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(ForkOnce {
            forked: AtomicBool::new(false),
            mutation,
        }))
        .budget(Budget::trials(2))
        .create(estimand_config(name))
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();
    study
}

fn by_id(view: &StudyView, id: TrialId) -> Option<&FrozenTrial> {
    view.all().find(|trial| trial.id == id)
}

fn trial_id(study: &Study, number: u64) -> TrialId {
    study
        .snapshot()
        .unwrap()
        .view()
        .get(crate::id::TrialNumber::new(number))
        .unwrap()
        .id
}

/// The checkpoint estimand hands every test replicate the trial's latest
/// checkpoint and step under `Evaluation::Checkpoint`, with the recorded
/// configuration; nothing the replay reports or checkpoints reaches the
/// finished trial; its replicates land in the `atune.estimate` record, not
/// the fan; and a trial that never checkpointed is ineligible without running.
#[test]
fn the_checkpoint_estimand_evaluates_the_latest_checkpoint_without_training() {
    use crate::study::{EstimateSource, Evaluation};

    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(2))
        .create(estimand_config("checkpoint-estimand"))
        .unwrap();
    // Trial 0 checkpoints at 4 and 8; trial 1 never checkpoints.
    let inherited = Inherited::default();
    let train = segment_objective(&inherited);
    study
        .optimize(|ctx: &mut TrialCtx<'_>| {
            if ctx.meta().number.get() == 0 {
                return train(ctx);
            }
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            ctx.report(4, &[x])?;
            Ok(x.into())
        })
        .unwrap();
    let (first, second) = (trial_id(&study, 0), trial_id(&study, 1));
    let before = study.snapshot().unwrap();
    let checkpoints_before = study.trial_checkpoints(first).unwrap();

    let replays = Replays::default();
    let report = study
        .evaluate_checkpoints(replay_objective(&replays), 2)
        .unwrap();
    assert_eq!(report.entries.len(), 2);
    let entry = |number: u64| {
        report
            .entries
            .iter()
            .find(|entry| entry.number.get() == number)
            .unwrap()
    };
    let x0 = before
        .view()
        .get(crate::id::TrialNumber::new(0))
        .unwrap()
        .params
        .get("x")
        .copied();
    let Some(ParamValue::F64(x0)) = x0 else {
        panic!("trial 0 recorded x")
    };
    assert_eq!(entry(0).test_value, x0 + 0.5);
    assert!(
        entry(1).test_value.is_nan(),
        "a trial without a checkpoint is ineligible"
    );
    assert_eq!(report.best.map(crate::id::TrialNumber::get), Some(0));

    let seen = replays.lock().unwrap().clone();
    assert_eq!(seen.len(), 2, "two test seeds, and none for trial 1");
    for replay in &seen {
        assert_eq!(
            replay,
            &Replayed {
                number: 0,
                evaluation: Some(Evaluation::Checkpoint),
                checkpoint: Some("ckpt/0/8".into()),
                step: Some(8),
                recipe: None,
                x: x0,
            }
        );
    }

    let after = study.snapshot().unwrap();
    for id in [first, second] {
        let (old, new) = (by_id(before.view(), id), by_id(after.view(), id));
        assert_eq!(old, new, "the finished trial is untouched");
    }
    assert_eq!(study.trial_checkpoints(first).unwrap(), checkpoints_before);
    assert!(
        after.trial_fan(first).is_none(),
        "the fan's test set is untouched"
    );
    let record = after
        .estimate(first)
        .and_then(|estimates| estimates.get(Evaluation::Checkpoint))
        .unwrap();
    assert_eq!(
        record.source,
        EstimateSource::Checkpoint {
            step: 8,
            reference: "ckpt/0/8".into()
        }
    );
    assert_eq!(record.replicates.len(), 2);
    assert!(
        record.replicates[0]
            .intermediates
            .iter()
            .any(|(step, _)| *step == 108),
        "the replay's reports are captured on its replicate"
    );
    assert!(after.estimate(first).unwrap().recipe.is_none());
    assert!(
        after.estimate(second).is_none(),
        "nothing is stored for trial 1"
    );
}

/// A stored checkpoint estimate is reused for the same checkpoint and rerun,
/// overwriting only that estimand's record, when it evaluated another.
#[test]
fn a_checkpoint_estimate_is_reused_only_for_the_same_checkpoint() {
    use crate::study::estimate::{ESTIMATE_STATE, EstimateRecord, TrialEstimates};
    use crate::study::{EstimateSource, Evaluation};

    let mem = Arc::new(MemStorage::new());
    let study = forked_estimand_study(Arc::clone(&mem) as Arc<dyn Storage>, "reuse");
    let replays = Replays::default();
    let first = study
        .evaluate_checkpoints(replay_objective(&replays), 1)
        .unwrap();
    let ran = replays.lock().unwrap().len();
    assert_eq!(ran, 2);
    let again = study
        .evaluate_checkpoints(replay_objective(&replays), 1)
        .unwrap();
    assert_eq!(
        replays.lock().unwrap().len(),
        ran,
        "a complete set is reused"
    );
    assert_eq!(first, again);
    let ranked = first.entries[0].trial;

    // Pretend the stored set evaluated an older checkpoint, beside a recipe
    // record that must survive the rerun.
    let stored = study.snapshot().unwrap().estimate(ranked).cloned().unwrap();
    let mut stale = TrialEstimates::default();
    let replicates = stored.checkpoint.unwrap().replicates;
    stale.set(
        Evaluation::Checkpoint,
        EstimateRecord::new(
            EstimateSource::Checkpoint {
                step: 4,
                reference: "old".into(),
            },
            replicates.clone(),
        ),
    );
    stale.set(
        Evaluation::Recipe,
        EstimateRecord::new(EstimateSource::Recipe { json: "{}".into() }, replicates),
    );
    let (scope, blob) = ESTIMATE_STATE
        .prepare_write(mem.as_ref(), study.id(), ranked, &stale)
        .unwrap();
    TrialLifecycleStorage::put_finalized_state(
        mem.as_ref(),
        crate::storage::FinalizedStateRequest::new(ranked, scope, blob),
    )
    .unwrap();

    study
        .evaluate_checkpoints(replay_objective(&replays), 1)
        .unwrap();
    assert_eq!(
        replays.lock().unwrap().len(),
        ran + 2,
        "another checkpoint reruns"
    );
    let estimates = study.snapshot().unwrap().estimate(ranked).cloned().unwrap();
    assert!(matches!(
        estimates.checkpoint.unwrap().source,
        EstimateSource::Checkpoint { step, .. } if step != 4
    ));
    assert_eq!(
        estimates.recipe.unwrap().source,
        EstimateSource::Recipe { json: "{}".into() },
        "only the rerun estimand's record is replaced"
    );
}

/// The recipe estimand hands the replay the trial's recipe and its first
/// segment's configuration, with no checkpoint; a reevaluate replay sees no
/// estimand; the stored source is the recipe's exact compact JSON.
#[test]
fn the_recipe_estimand_replays_the_schedule_from_its_first_configuration() {
    use crate::study::{EstimateSource, Evaluation};

    let study = forked_estimand_study(Arc::new(MemStorage::new()), "recipe-estimand");
    let (root, child) = (trial_id(&study, 0), trial_id(&study, 1));
    let snapshot = study.snapshot().unwrap();
    let Some(&ParamValue::F64(root_x)) = by_id(snapshot.view(), root).unwrap().params.get("x")
    else {
        panic!("the root recorded x")
    };

    let replays = Replays::default();
    let report = study.replay_recipes(replay_objective(&replays), 2).unwrap();
    assert_eq!(report.entries.len(), 2);
    let seen = replays.lock().unwrap().clone();
    assert_eq!(seen.len(), 4);
    let recipe = study.recipe(child).unwrap();
    assert_eq!(recipe.segments.len(), 2);
    for replay in seen.iter().filter(|replay| replay.number == 1) {
        assert_eq!(replay.evaluation, Some(Evaluation::Recipe));
        assert_eq!(replay.recipe.as_ref(), Some(&recipe));
        assert_eq!((replay.checkpoint.as_ref(), replay.step), (None, None));
        assert_eq!(
            replay.x, root_x,
            "suggest returns the first segment's configuration, not the leaf's 0.9"
        );
    }
    let child_entry = report
        .entries
        .iter()
        .find(|entry| entry.trial == child)
        .unwrap();
    assert_eq!(child_entry.test_value, root_x + 0.5);

    let record = study
        .snapshot()
        .unwrap()
        .estimate(child)
        .and_then(|estimates| estimates.recipe.clone())
        .unwrap();
    assert_eq!(
        record.source,
        EstimateSource::Recipe {
            json: recipe.to_compact_json().unwrap()
        }
    );
    study.replay_recipes(replay_objective(&replays), 2).unwrap();
    assert_eq!(
        replays.lock().unwrap().len(),
        4,
        "the same recipe is reused"
    );

    // Configuration re-evaluation is not an estimand.
    replays.lock().unwrap().clear();
    study.reevaluate(replay_objective(&replays), 1).unwrap();
    assert!(
        replays
            .lock()
            .unwrap()
            .iter()
            .all(|replay| replay.evaluation.is_none() && replay.recipe.is_none())
    );
}

/// A legacy fork (a parent link without an `atune.lineage` record) has no
/// recipe, so the whole call fails before any objective runs.
#[test]
fn the_recipe_estimand_refuses_a_legacy_fork() {
    let mem = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::clone(&mem) as Arc<dyn Storage>)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(1))
        .create(estimand_config("legacy"))
        .unwrap();
    let inherited = Inherited::default();
    study.optimize(segment_objective(&inherited)).unwrap();
    let root = trial_id(&study, 0);
    // Written the way a pre-lineage writer did: a raw fork, completed.
    let legacy = mem
        .create_trial(
            study.id(),
            Some(TrialTemplate::fork(root, Assignment::new())),
        )
        .unwrap()
        .id;
    assert!(
        mem.try_transition(legacy, TrialState::Waiting, TrialState::Running)
            .unwrap()
    );
    mem.set_values(legacy, &[0.0]).unwrap();
    assert!(
        mem.try_transition(legacy, TrialState::Running, TrialState::Complete)
            .unwrap()
    );

    let replays = Replays::default();
    let error = study
        .replay_recipes(replay_objective(&replays), 2)
        .unwrap_err();
    assert!(
        matches!(error, Error::Lineage { trial: 1, .. }),
        "{error:?}"
    );
    assert!(replays.lock().unwrap().is_empty(), "nothing ran");
    assert!(study.snapshot().unwrap().estimate(root).is_none());
}

/// Both estimands' records survive a journal reopen and are reused by the
/// reopened handle.
#[cfg(feature = "system")]
#[test]
fn estimates_persist_across_a_journal_reopen() {
    use crate::storage::JournalStorage;
    use crate::study::Evaluation;

    let dir = std::env::temp_dir().join(format!(
        "atune-estimand-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("study.atj");
    let open = || Arc::new(JournalStorage::open(&path).unwrap()) as Arc<dyn Storage>;
    let replays = Replays::default();
    let (id, child, reports) = {
        let study = forked_estimand_study(open(), "estimand");
        let checkpoint = study
            .evaluate_checkpoints(replay_objective(&replays), 2)
            .unwrap();
        let recipe = study.replay_recipes(replay_objective(&replays), 2).unwrap();
        (study.id(), trial_id(&study, 1), (checkpoint, recipe))
    };
    let ran = replays.lock().unwrap().len();
    assert_eq!(ran, 8);

    let study = Study::builder()
        .storage(open())
        .clock(Arc::new(ManualClock::new(0)))
        .load(id)
        .unwrap();
    let estimates = study.snapshot().unwrap().estimate(child).cloned().unwrap();
    assert_eq!(
        estimates
            .records()
            .map(|(evaluation, record)| (evaluation, record.replicates.len()))
            .collect::<Vec<_>>(),
        [(Evaluation::Checkpoint, 2), (Evaluation::Recipe, 2)]
    );
    let checkpoint = study
        .evaluate_checkpoints(replay_objective(&replays), 2)
        .unwrap();
    let recipe = study.replay_recipes(replay_objective(&replays), 2).unwrap();
    assert_eq!(
        replays.lock().unwrap().len(),
        ran,
        "the reopened handle reuses both"
    );
    assert_eq!((checkpoint, recipe), reports);
    drop(study);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Overlapping estimands keep each other's records: both calls snapshot
/// before either writes, the checkpoint call finishes first, and the recipe
/// call's later write still carries the checkpoint record.
#[test]
fn overlapping_estimands_keep_each_others_records() {
    use crate::study::Evaluation;
    use std::sync::Barrier;

    let study = forked_estimand_study(Arc::new(MemStorage::new()), "overlap");
    let child = trial_id(&study, 1);
    let replays = Replays::default();
    let replay = replay_objective(&replays);
    let (started, checkpointed) = (Barrier::new(2), Barrier::new(2));
    let (first_checkpoint, first_recipe) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            study
                .evaluate_checkpoints(
                    |ctx: &mut TrialCtx<'_>| {
                        if !first_checkpoint.swap(true, Ordering::SeqCst) {
                            started.wait();
                        }
                        replay(ctx)
                    },
                    2,
                )
                .unwrap();
            checkpointed.wait();
        });
        study
            .replay_recipes(
                |ctx: &mut TrialCtx<'_>| {
                    if !first_recipe.swap(true, Ordering::SeqCst) {
                        started.wait();
                        checkpointed.wait();
                    }
                    replay(ctx)
                },
                2,
            )
            .unwrap();
    });
    let estimates = study.snapshot().unwrap().estimate(child).cloned().unwrap();
    assert_eq!(
        estimates
            .records()
            .map(|(evaluation, _)| evaluation)
            .collect::<Vec<_>>(),
        [Evaluation::Checkpoint, Evaluation::Recipe]
    );
}

// ------------------------------------------------------ resource ledger

/// Through the loop: a fork child is charged only what it trained, ages
/// along its donor's chain, and lists each evaluation stage; a
/// shrink-and-perturb child's age restarts at its fork step; the total is the
/// fidelity-budget charge.
#[test]
fn the_resource_ledger_reports_charge_lineage_age_and_evaluations() {
    use crate::study::{Evaluation, EvaluationStage};

    let study = forked_estimand_study(Arc::new(MemStorage::new()), "ledger");
    let replays = Replays::default();
    study.reevaluate(replay_objective(&replays), 2).unwrap();
    study
        .evaluate_checkpoints(replay_objective(&replays), 2)
        .unwrap();
    let replayed = report_number(&study.replay_recipes(replay_objective(&replays), 1).unwrap());
    let snapshot = study.snapshot().unwrap();
    let ledger = study.resource_ledger().unwrap();
    assert_eq!(ledger, snapshot.resource_ledger());
    assert_eq!(ledger.unit, crate::study::ResourceUnit::Steps);
    let rows: Vec<_> = ledger
        .trials
        .iter()
        .map(|entry| (entry.number.get(), entry.trained, entry.lineage, entry.age))
        .collect();
    assert_eq!(rows, [(0, 8, 8, 8), (1, 8, 16, 16)]);
    assert_eq!(
        ledger.total,
        super::handle::fidelity_used(snapshot.view(), |trial| {
            super::ledger::charge_base(snapshot.fork_origin(trial))
        })
    );
    assert_eq!(
        ledger.total, 16,
        "the inherited eight steps are charged once"
    );
    let stages = |number: usize| -> Vec<_> {
        ledger.trials[number]
            .evaluations
            .iter()
            .map(|evaluation| (evaluation.stage, evaluation.replicates))
            .collect()
    };
    let both = [
        (EvaluationStage::Configuration, 2),
        (EvaluationStage::Estimate(Evaluation::Checkpoint), 2),
    ];
    for number in [0_usize, 1] {
        let mut want = both.to_vec();
        if number as u64 == replayed {
            want.push((EvaluationStage::Estimate(Evaluation::Recipe), 2));
        }
        assert_eq!(stages(number), want, "trial {number}");
    }

    let mode = crate::scheduler::RestartMode::shrink_perturb(0.5, 0.1).unwrap();
    let restarted = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(RestartOnce {
            fired: AtomicBool::new(false),
            mode,
        }))
        .budget(Budget::trials(2))
        .create(estimand_config("ledger-restart"))
        .unwrap();
    let inherited = Inherited::default();
    restarted.optimize(segment_objective(&inherited)).unwrap();
    let ledger = restarted.resource_ledger().unwrap();
    let rows: Vec<_> = ledger
        .trials
        .iter()
        .map(|entry| (entry.trained, entry.lineage, entry.age))
        .collect();
    assert_eq!(rows, [(8, 8, 8), (8, 16, 8)], "the restart resets the age");
    assert!(
        ledger
            .trials
            .iter()
            .all(|entry| entry.evaluations.is_empty())
    );
}

/// The number of the single entry of a one-candidate report.
fn report_number(report: &crate::study::FinalReport) -> u64 {
    assert_eq!(report.entries.len(), 1);
    report.entries[0].number.get()
}
