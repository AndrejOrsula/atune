//! The `FreezeThaw` oracle's driver: run a real [`Study`] with
//! [`FreezeThaw`](atune_core::scheduler::FreezeThaw) over synthetic curves and
//! record the **exact** set of trials it pauses and the exact set it resumes.
//!
//! This is the `FreezeThaw` gate. Where
//! [`scheduler_bench`] records what a *pruner* pruned,
//! this records what the freeze-thaw scheduler **froze and thawed** — because
//! [`FreezeThaw`](atune_core::scheduler::FreezeThaw) is the first scheduler
//! that emits [`Decision::Pause`] and [`Command::ResumeTrial`], and the whole
//! point of the gate is that those two, long wired into the study loop but
//! unused by any built-in scheduler, actually execute end to end.
//!
//! # How pause and resume are driven and observed
//!
//! The scheduler under test is wrapped in a [`RecordingScheduler`], which
//! delegates every decision to the real scheduler and, alongside, logs each
//! [`Decision::Pause`] (with the trial and
//! step) and each [`Command::ResumeTrial`]
//! it returns. The objective **continues from its checkpoint**: a resumed trial
//! reads [`TrialCtx::parent_step`](atune_core::objective::TrialCtx::parent_step)
//! and reports only the steps beyond it, so a thawed trial advances its own curve
//! rather than restarting — which is exactly what makes the resume a *resume* and
//! not a fresh run.
//!
//! Everything is single-worker (`parallelism(1)`, the wasm-clean path) with a
//! fixed seed, so the whole pause/resume trajectory — and therefore the exact
//! paused and resumed sets — is reproducible
//! (`docs/concepts/determinism.md`).

use crate::synthetic::LabeledCurve;
use crate::{scheduler_bench, synthetic};
use atune_core::clock::ManualClock;
use atune_core::id::TrialId;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::scheduler::{Command, Decision, Scheduler};
use atune_core::storage::StateBlob;
use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
use atune_core::{Error, Result};
use std::fmt::{self, Debug, Formatter};
use std::sync::{Arc, Mutex, MutexGuard};

/// The decisions a [`RecordingScheduler`] observed, keyed by trial id.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecisionLog {
    /// Every [`Decision::Pause`] as
    /// `(trial, step)`, in the order they were decided.
    pub pauses: Vec<(TrialId, u64)>,
    /// Every [`Command::ResumeTrial`]
    /// target, in the order they were emitted.
    pub resumes: Vec<TrialId>,
}

/// A [`Scheduler`] decorator that records the pauses and resumes of the scheduler
/// it wraps, delegating every decision (and its persisted state) unchanged.
///
/// The transparency is the point: it must not alter a single decision, only
/// observe it, so the oracle asserts what the *real* scheduler did.
pub struct RecordingScheduler {
    inner: Arc<dyn Scheduler>,
    log: Mutex<DecisionLog>,
}

impl Debug for RecordingScheduler {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecordingScheduler")
            .field("log", &self.log)
            .finish_non_exhaustive()
    }
}

impl RecordingScheduler {
    /// Wraps `inner`, recording its pause and resume decisions.
    #[must_use]
    pub fn new(inner: Arc<dyn Scheduler>) -> Self {
        Self {
            inner,
            log: Mutex::new(DecisionLog::default()),
        }
    }

    /// A snapshot of the decisions observed so far.
    ///
    /// # Errors
    /// Returns [`Error::Scheduler`] if the recording log mutex is poisoned.
    pub fn log(&self) -> Result<DecisionLog> {
        Ok(self.lock()?.clone())
    }

    fn lock(&self) -> Result<MutexGuard<'_, DecisionLog>> {
        self.log
            .lock()
            .map_err(|_| Error::Scheduler("recording scheduler log mutex poisoned".into()))
    }

    /// Appends every [`Command::ResumeTrial`] target in `commands` to the
    /// recorded resume log.
    fn record_resume_commands(&self, commands: &[Command]) -> Result<()> {
        for command in commands {
            match command {
                Command::ResumeTrial(target) => self.lock()?.resumes.push(*target),
                _ => return Err(Error::Unsupported("unsupported scheduler command".into())),
            }
        }
        Ok(())
    }
}

impl Scheduler for RecordingScheduler {
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        let decision = self.inner.on_report(study, trial, step, values)?;
        match &decision {
            Decision::Pause => self.lock()?.pauses.push((trial.id, step)),
            Decision::Continue
            | Decision::Prune
            | Decision::Fork { .. }
            | Decision::Restart { .. } => {}
            _ => return Err(Error::Unsupported("unsupported scheduler decision".into())),
        }
        Ok(decision)
    }

    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let commands = self.inner.on_trial_end(study, trial)?;
        self.record_resume_commands(&commands)?;
        Ok(commands)
    }

    fn resume_candidates(&self, study: &StudyView) -> Result<Vec<Command>> {
        // The slot-driven resume path (FIX B) is a decision like any other, so the
        // recorder must delegate and log it too — otherwise a trial thawed on a
        // freed slot (rather than on a terminal completion) would go unseen and
        // the oracle would under-count the thawed set.
        let commands = self.inner.resume_candidates(study)?;
        self.record_resume_commands(&commands)?;
        Ok(commands)
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        self.inner.state()
    }

    fn restore_state(&self, blob: &StateBlob) -> Result<()> {
        self.inner.restore_state(blob)
    }
}

/// What one trial did under the freeze-thaw scheduler.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialOutcome {
    /// The trial's per-study number (and its index into the scenario).
    pub number: u64,
    /// The trial's storage id (what the decision log is keyed by).
    pub id: TrialId,
    /// The role label of the curve it ran (from [`LabeledCurve::label`]).
    pub label: String,
    /// Its final life-cycle state — `Paused` for a frozen trial that was never
    /// thawed to completion, `Complete` otherwise.
    pub state: TrialState,
    /// The objective value the study ranks it by, if any.
    pub value: Option<f64>,
    /// The highest step it reported — its resource consumption, the budget a
    /// frozen trial shrinks.
    pub steps_consumed: u64,
    /// The steps at which the scheduler paused this trial (empty if never).
    pub paused_at: Vec<u64>,
    /// Whether the scheduler resumed this trial at least once.
    pub resumed: bool,
    /// The step of the trial's most advanced recorded checkpoint reference, if
    /// any — proof that a paused trial *keeps* its checkpoint (atune moves the
    /// reference, never the bytes, `docs/extending/objective-and-executor.md`).
    pub latest_checkpoint_step: Option<u64>,
}

/// The result of driving a whole scenario through the freeze-thaw scheduler.
#[derive(Debug, Clone, PartialEq)]
pub struct FreezeThawReport {
    /// One entry per trial, in trial-number order.
    pub outcomes: Vec<TrialOutcome>,
    /// The total resource spent — the sum of every trial's
    /// [`steps_consumed`](TrialOutcome::steps_consumed).
    pub total_steps: u64,
    /// The study's best trial number, if any.
    pub best_number: Option<u64>,
    /// The best objective value, if any.
    pub best_value: Option<f64>,
    /// The raw decision log, keyed by trial id.
    pub log: DecisionLog,
}

impl FreezeThawReport {
    /// The numbers of the trials that were paused at least once, ascending — the
    /// **frozen set**.
    #[must_use]
    pub fn paused_numbers(&self) -> Vec<u64> {
        self.outcomes
            .iter()
            .filter(|o| !o.paused_at.is_empty())
            .map(|o| o.number)
            .collect()
    }

    /// The numbers of the trials that were resumed at least once, ascending — the
    /// **thawed set**.
    #[must_use]
    pub fn resumed_numbers(&self) -> Vec<u64> {
        self.outcomes
            .iter()
            .filter(|o| o.resumed)
            .map(|o| o.number)
            .collect()
    }

    /// The numbers of the trials that ended `Paused` (frozen and never thawed to
    /// completion), ascending.
    #[must_use]
    pub fn still_paused_numbers(&self) -> Vec<u64> {
        self.outcomes
            .iter()
            .filter(|o| o.state == TrialState::Paused)
            .map(|o| o.number)
            .collect()
    }

    /// The outcome of the trial with this number, if it exists.
    #[must_use]
    pub fn outcome(&self, number: u64) -> Option<&TrialOutcome> {
        self.outcomes.iter().find(|o| o.number == number)
    }
}

/// Runs `scheduler` over `curves` and records the exact freeze/thaw behaviour.
///
/// Builds a single-objective study in `direction`, one trial per curve, and runs
/// each trial's objective so that it reports `curves[i].value_at(step)` at every
/// integer step in `1..=final_step` that lies **beyond its checkpoint** — so a
/// resumed trial continues rather than restarts — recording a checkpoint
/// reference at each step. The scheduler's
/// [`Decision::Pause`] and
/// [`Command::ResumeTrial`] are
/// executed by the loop and observed through a [`RecordingScheduler`].
///
/// `seed` is the study seed; it also derives each trial's independent noise
/// realization ([`crate::synthetic::noise_seed`]), so the whole run is reproducible from it.
///
/// # Errors
///
/// Anything storage or the loop reports. A paused trial is **not** an error — the
/// loop records it and carries on.
pub fn run(
    scheduler: Arc<dyn Scheduler>,
    curves: &[LabeledCurve],
    direction: Direction,
    final_step: u64,
    seed: u64,
) -> Result<FreezeThawReport> {
    let count = u64::try_from(curves.len()).unwrap_or(u64::MAX);
    let recording = Arc::new(RecordingScheduler::new(scheduler));
    let config = StudyConfig::new("freeze-thaw-oracle")
        .with_seed(seed)
        .with_directions([direction])?;
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::<RecordingScheduler>::clone(&recording))
        .budget(Budget::new_with_trials(count))
        .create(config)?;

    study.optimize(|ctx: &mut TrialCtx<'_>| run_curve(ctx, curves, final_step, seed))?;

    let view = study.view()?;
    let log = recording.log()?;

    let (outcomes, total_steps) = collect_outcomes(&study, &view, &log, curves)?;

    let best = study.best_trial()?;
    Ok(FreezeThawReport {
        outcomes,
        total_steps,
        best_number: best.as_ref().map(|t| t.number.get()),
        best_value: best.as_ref().and_then(FrozenTrial::single_objective_value),
        log,
    })
}

/// Runs one trial along its synthetic learning curve, checkpointing each step.
fn run_curve(
    ctx: &mut TrialCtx<'_>,
    curves: &[LabeledCurve],
    final_step: u64,
    seed: u64,
) -> Result<Outcome> {
    let number = ctx.meta().number.get();
    let curve = &scheduler_bench::curve_at(curves, number)?.curve;
    let trial_seed = synthetic::noise_seed(seed, number);
    let id = ctx.meta().id.get();
    // Continue from the checkpoint a resume handed us, so a thawed trial
    // advances rather than replays (`docs/extending/objective-and-executor.md`).
    let start = ctx.parent_step().unwrap_or(0);
    for step in (start + 1)..=final_step {
        ctx.record_checkpoint(step, format!("ckpt/{id}/{step}"))?;
        // `?` propagates a pause (`Error::TrialPaused`), which the loop turns
        // into a `Paused` trial — the whole mechanism under test.
        ctx.report(step, &[curve.value_at(step, trial_seed)])?;
    }
    Ok(curve.value_at(final_step, trial_seed).into())
}

/// Collects every trial's outcome and the total steps the study consumed.
fn collect_outcomes(
    study: &Study,
    view: &StudyView,
    log: &DecisionLog,
    curves: &[LabeledCurve],
) -> Result<(Vec<TrialOutcome>, u64)> {
    let mut outcomes = Vec::with_capacity(curves.len());
    let mut total_steps = 0_u64;
    for trial in view.all() {
        let (outcome, steps_consumed) = collect_trial_outcome(study, trial, log, curves)?;
        total_steps = total_steps.saturating_add(steps_consumed);
        outcomes.push(outcome);
    }
    Ok((outcomes, total_steps))
}

/// Collects one trial's outcome and the steps it consumed.
fn collect_trial_outcome(
    study: &Study,
    trial: &FrozenTrial,
    log: &DecisionLog,
    curves: &[LabeledCurve],
) -> Result<(TrialOutcome, u64)> {
    let number = trial.number.get();
    let steps_consumed = trial
        .intermediates
        .iter()
        .map(|intermediate| intermediate.step)
        .max()
        .unwrap_or(0);
    let paused_at: Vec<u64> = log
        .pauses
        .iter()
        .filter(|(id, _)| *id == trial.id)
        .map(|(_, step)| *step)
        .collect();
    let resumed = log.resumes.contains(&trial.id);
    let label = scheduler_bench::curve_at(curves, number)
        .map_or_else(|_| String::new(), |c| c.label.clone());
    let latest_checkpoint_step = study
        .trial_checkpoints(trial.id)?
        .and_then(|checkpoints| checkpoints.latest().map(|checkpoint| checkpoint.step));
    Ok((
        TrialOutcome {
            number,
            id: trial.id,
            label,
            state: trial.state,
            value: trial.single_objective_value(),
            steps_consumed,
            paused_at,
            resumed,
            latest_checkpoint_step,
        },
        steps_consumed,
    ))
}

#[cfg(test)]
mod tests {

    use crate::synthetic::{LabeledCurve, LearningCurve};
    use atune_core::Result;
    use atune_core::scheduler::{Decision, FreezeThaw, NopScheduler, Scheduler};
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::TrialMeta;
    use std::sync::{Arc, Mutex};
    use std::thread;

    /// With the no-op scheduler nothing is frozen: every trial completes and
    /// spends the full budget.
    #[test]
    fn nop_scheduler_freezes_nothing() {
        let curves = vec![
            LabeledCurve::new("a".to_owned(), LearningCurve::new_with_saturating(0.6, 2.0)),
            LabeledCurve::new("b".to_owned(), LearningCurve::new_with_saturating(0.9, 0.5)),
        ];
        let report = super::run(
            Arc::new(NopScheduler::new()),
            &curves,
            Direction::Maximize,
            8,
            0,
        )
        .unwrap();
        assert_eq!(report.paused_numbers(), [] as [u64; 0]);
        assert_eq!(report.resumed_numbers(), [] as [u64; 0]);
        assert_eq!(report.total_steps, 16, "both trials ran to step 8");
    }

    /// The driver is a pure function of the seed: same seed, identical report.
    #[test]
    fn a_run_is_reproducible() {
        let curves = vec![
            LabeledCurve::new(
                "win".to_owned(),
                LearningCurve::new_with_saturating(0.95, 0.9),
            ),
            LabeledCurve::new("dec".to_owned(), LearningCurve::new_with_deceptive(0.6)),
            LabeledCurve::new("dec".to_owned(), LearningCurve::new_with_deceptive(0.6)),
        ];
        let ft = || Arc::new(FreezeThaw::try_new(1).unwrap());
        let once = super::run(ft(), &curves, Direction::Maximize, 8, 7).unwrap();
        let twice = super::run(ft(), &curves, Direction::Maximize, 8, 7).unwrap();
        assert_eq!(once, twice);
    }

    /// Records every `(trial number, step)` it is shown and always continues.
    #[derive(Default)]
    struct StepLog(Mutex<Vec<(u64, u64)>>);

    impl Scheduler for StepLog {
        fn on_report(
            &self,
            _study: &StudyView,
            trial: &TrialMeta,
            step: u64,
            _values: &[f64],
        ) -> Result<Decision> {
            self.0
                .lock()
                .expect("step log mutex")
                .push((trial.number.get(), step));
            Ok(Decision::Continue)
        }
    }

    /// A fresh trial reports each step from 1 to the final step exactly once:
    /// step 0 is the untrained start, never a report.
    #[test]
    fn a_fresh_trial_reports_steps_one_through_final() {
        let curves = vec![LabeledCurve::new(
            "a".to_owned(),
            LearningCurve::new_with_saturating(0.6, 2.0),
        )];
        let log = Arc::new(StepLog::default());
        super::run(
            Arc::<StepLog>::clone(&log),
            &curves,
            Direction::Maximize,
            3,
            0,
        )
        .unwrap();
        let steps = log.0.lock().expect("step log mutex").clone();
        assert_eq!(steps, [(0, 1), (0, 2), (0, 3)]);
    }

    #[test]
    fn poisoned_decision_log_returns_a_typed_error() {
        let recorder = Arc::new(super::RecordingScheduler::new(
            Arc::new(NopScheduler::new()),
        ));
        let joined = thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _guard = recorder.log.lock().expect("fresh log mutex");
                    panic!("poison recorder log");
                })
                .join()
        });
        assert!(joined.is_err(), "the scoped worker panic is observed");
        assert!(
            matches!(recorder.log(), Err(atune_core::Error::Scheduler(message)) if message == "recording scheduler log mutex poisoned"),
            "a poisoned log is reported, never recovered"
        );
    }
}
