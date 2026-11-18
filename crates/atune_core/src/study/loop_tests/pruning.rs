//! Pruning and pausing: scheduler decisions and what a cut-short trial records.

use super::support::{BrokenScheduler, CommandingScheduler, FixedDecision, PruneAtStep};
use crate::clock::ManualClock;
use crate::error::{Error, Result};
use crate::id::TrialNumber;
use crate::objective::{Outcome, TrialCtx};
use crate::scheduler::Decision;
use crate::space::Scale;
use crate::study::{Budget, Study, StudyConfig};
use crate::trial::{Intermediate, TrialState};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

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
        .budget(Budget::new_with_trials(1))
        .create(StudyConfig::new("pruned").with_seed(17))
        .unwrap();

    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            for step in 0..10_u64 {
                #[expect(clippy::cast_precision_loss, reason = "small test values")]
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
    let trial = view.get(TrialNumber::new(0)).unwrap();
    assert_eq!(trial.state, TrialState::Pruned);
    assert_eq!(
        trial.values, None,
        "the loop writes no second source of truth"
    );
    assert_eq!(
        trial
            .last_intermediate()
            .map(|Intermediate { step, .. }| *step),
        Some(3)
    );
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
            .budget(Budget::new_with_trials(1))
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
        let trial = view.get(TrialNumber::new(0)).unwrap();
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

/// An objective may end its own trial with the prune or pause sentinel when
/// no scheduler decided anything: the trial is recorded `Pruned` or `Paused`,
/// not `Failed`.
#[test]
fn an_objectives_own_sentinel_prunes_or_pauses_its_trial() {
    for (sentinel, state) in [
        (Error::TrialPruned, TrialState::Pruned),
        (Error::TrialPaused, TrialState::Paused),
    ] {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(1))
            .create(StudyConfig::new("own-sentinel").with_seed(17))
            .unwrap();
        let sentinel = Mutex::new(Some(sentinel));

        study
            .optimize(|_: &mut TrialCtx<'_>| -> Result<Outcome> {
                Err(sentinel.lock().unwrap().take().expect("one trial"))
            })
            .unwrap();

        let trial = study.view().unwrap().all().next().cloned().unwrap();
        assert_eq!(trial.state, state);
        assert_eq!(trial.values, None);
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
    let trial = view.get(TrialNumber::new(0)).unwrap();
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
        .budget(Budget::new_with_trials(1))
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
    let trial = view.get(TrialNumber::new(0)).unwrap();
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
        .budget(Budget::new_with_trials(1))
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
        .budget(Budget::new_with_trials(1))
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
