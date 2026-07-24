//! The `FreezeThaw` oracle's driver: run a real [`Study`] with
//! [`FreezeThaw`](atune_core::scheduler::FreezeThaw) over synthetic curves and
//! record the **exact** set of trials it pauses and the exact set it resumes.
//!
//! This is the gate. Where
//! [`scheduler_bench`](crate::scheduler_bench) records what a *pruner* pruned,
//! this records what the freeze-thaw scheduler **froze and thawed** — because
//! [`FreezeThaw`](atune_core::scheduler::FreezeThaw) is the first scheduler that
//! emits [`Decision::Pause`] and
//! [`Command::ResumeTrial`], and the
//! whole point of this bench is that those two, wired but previously unused,
//! actually execute end to end.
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
//! paused and resumed sets — is reproducible.

use crate::synthetic::{LabeledCurve, noise_seed};
use atune_core::id::TrialId;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::scheduler::{Command, Decision, Scheduler};
use atune_core::study::{Budget, Direction, Study, StudyConfig};
use atune_core::trial::{FrozenTrial, TrialState};
use atune_core::{Error, Result};
use std::sync::{Arc, Mutex, PoisonError};

/// The decisions a [`RecordingScheduler`] observed, keyed by trial id.
#[derive(Debug, Clone, Default, PartialEq)]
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

impl std::fmt::Debug for RecordingScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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
    #[must_use]
    pub fn log(&self) -> DecisionLog {
        self.lock().clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, DecisionLog> {
        self.log.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Scheduler for RecordingScheduler {
    fn on_report(
        &self,
        study: &atune_core::study::StudyView,
        trial: &atune_core::trial::TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        let decision = self.inner.on_report(study, trial, step, values)?;
        if matches!(decision, Decision::Pause) {
            self.lock().pauses.push((trial.id, step));
        }
        Ok(decision)
    }

    fn on_trial_end(
        &self,
        study: &atune_core::study::StudyView,
        trial: &FrozenTrial,
    ) -> Result<Vec<Command>> {
        let commands = self.inner.on_trial_end(study, trial)?;
        for command in &commands {
            match command {
                Command::ResumeTrial(target) => self.lock().resumes.push(*target),
            }
        }
        Ok(commands)
    }

    fn resume_candidates(&self, study: &atune_core::study::StudyView) -> Result<Vec<Command>> {
        // The slot-driven resume path (FIX B) is a decision like any other, so the
        // recorder must delegate and log it too — otherwise a trial thawed on a
        // freed slot (rather than on a terminal completion) would go unseen and
        // the oracle would under-count the thawed set.
        let commands = self.inner.resume_candidates(study)?;
        for command in &commands {
            match command {
                Command::ResumeTrial(target) => self.lock().resumes.push(*target),
            }
        }
        Ok(commands)
    }

    fn state(&self) -> Result<Option<atune_core::storage::StateBlob>> {
        self.inner.state()
    }

    fn restore_state(&self, blob: &atune_core::storage::StateBlob) -> Result<()> {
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
    /// reference, never the bytes).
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

    /// The numbers of every trial carrying `label`, ascending.
    #[must_use]
    pub fn numbers_with_label(&self, label: &str) -> Vec<u64> {
        self.outcomes
            .iter()
            .filter(|o| o.label == label)
            .map(|o| o.number)
            .collect()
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
/// realization ([`noise_seed`]), so the whole run is reproducible from it.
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
        .clock(Arc::new(atune_core::clock::ManualClock::new(0)))
        .scheduler(recording.clone())
        .budget(Budget::trials(count))
        .create(config)?;

    study.optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let number = ctx.meta().number.get();
        let curve = &curve_at(curves, number)?.curve;
        let trial_seed = noise_seed(seed, number);
        let id = ctx.meta().id.get();
        // Continue from the checkpoint a resume handed us, so a thawed trial
        // advances rather than replays.
        let start = ctx.parent_step().unwrap_or(0);
        for step in (start + 1)..=final_step {
            ctx.record_checkpoint(step, format!("ckpt/{id}/{step}"))?;
            // `?` propagates a pause (`Error::TrialPaused`), which the loop turns
            // into a `Paused` trial — the whole mechanism under test.
            ctx.report(step, &[curve.value_at(step, trial_seed)])?;
        }
        Ok(curve.value_at(final_step, trial_seed).into())
    })?;

    let view = study.view()?;
    let log = recording.log();

    let mut outcomes = Vec::with_capacity(curves.len());
    let mut total_steps = 0_u64;
    for trial in view.all() {
        let number = trial.number.get();
        let steps_consumed = trial
            .intermediates
            .iter()
            .map(|(step, _)| *step)
            .max()
            .unwrap_or(0);
        let paused_at: Vec<u64> = log
            .pauses
            .iter()
            .filter(|(id, _)| *id == trial.id)
            .map(|(_, step)| *step)
            .collect();
        let resumed = log.resumes.contains(&trial.id);
        let label = curve_at(curves, number).map_or_else(|_| String::new(), |c| c.label.clone());
        let latest_checkpoint_step = study
            .trial_checkpoints(trial.id)?
            .and_then(|checkpoints| checkpoints.latest().map(|(step, _)| step));
        total_steps = total_steps.saturating_add(steps_consumed);
        outcomes.push(TrialOutcome {
            number,
            id: trial.id,
            label,
            state: trial.state,
            value: trial.single_objective_value(),
            steps_consumed,
            paused_at,
            resumed,
            latest_checkpoint_step,
        });
    }

    let best = study.best_trial()?;
    Ok(FreezeThawReport {
        outcomes,
        total_steps,
        best_number: best.as_ref().map(|t| t.number.get()),
        best_value: best.as_ref().and_then(FrozenTrial::single_objective_value),
        log,
    })
}

/// The scenario entry for a trial number, or a clean error if it is out of range
/// (which the fixed `budget = curves.len()` guarantees never happens).
fn curve_at(curves: &[LabeledCurve], number: u64) -> Result<&LabeledCurve> {
    usize::try_from(number)
        .ok()
        .and_then(|index| curves.get(index))
        .ok_or_else(|| Error::Sampler(format!("scenario has no curve for trial {number}")))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "unit tests may panic and compare exact constants"
)]
mod tests {
    use super::run;
    use crate::synthetic::{LabeledCurve, LearningCurve};
    use atune_core::scheduler::{FreezeThaw, NopScheduler};
    use atune_core::study::Direction;
    use std::sync::Arc;

    /// With the no-op scheduler nothing is frozen: every trial completes and
    /// spends the full budget.
    #[test]
    fn nop_scheduler_freezes_nothing() {
        let curves = vec![
            LabeledCurve::new("a", LearningCurve::saturating(0.6, 2.0)),
            LabeledCurve::new("b", LearningCurve::saturating(0.9, 0.5)),
        ];
        let report = run(
            Arc::new(NopScheduler::new()),
            &curves,
            Direction::Maximize,
            8,
            0,
        )
        .unwrap();
        assert!(report.paused_numbers().is_empty());
        assert!(report.resumed_numbers().is_empty());
        assert_eq!(report.total_steps, 16, "both trials ran to step 8");
    }

    /// The driver is a pure function of the seed: same seed, identical report.
    #[test]
    fn a_run_is_reproducible() {
        let curves = vec![
            LabeledCurve::new("win", LearningCurve::saturating(0.95, 0.9)),
            LabeledCurve::new("dec", LearningCurve::deceptive(0.6)),
            LabeledCurve::new("dec", LearningCurve::deceptive(0.6)),
        ];
        let ft = || Arc::new(FreezeThaw::new(1).unwrap());
        let once = run(ft(), &curves, Direction::Maximize, 8, 7).unwrap();
        let twice = run(ft(), &curves, Direction::Maximize, 8, 7).unwrap();
        assert_eq!(once, twice);
    }
}
