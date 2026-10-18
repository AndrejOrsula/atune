//! [`Patient`]: a decorator that holds back an inner scheduler's prune until
//! the trial has gone `patience` reports without improving its own best.

use crate::error::{Error, Result};
use crate::id::TrialId;
use crate::scheduler::forwarding::SchedulerForwarder;
use crate::scheduler::{Command, Decision, Scheduler, SchedulerState, ScriptedSchedulerCapability};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialMeta};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

// -------------------------------------------------------------------- Patient

/// A per-trial improvement tracker for [`Patient`].
#[derive(Debug, Clone, Copy)]
struct PatientTracker {
    /// The best objective value the trial has reported so far.
    best: f64,
    /// Consecutive reports since the last improvement.
    stale: u32,
}

/// A decorator that delays an inner scheduler's prune until a trial has stopped
/// improving.
///
/// It forwards every call to the wrapped [`Scheduler`], with one change: an inner
/// [`Decision::Prune`] is **suppressed** (turned into [`Decision::Continue`])
/// until the trial has gone `patience` consecutive reports without improving its
/// own best objective value. `Pause`, `Fork` and `Continue` pass through
/// untouched, as does everything from [`on_trial_end`](Scheduler::on_trial_end)
/// and [`state`](Scheduler::state) (Patient adds no persistent state of its own).
///
/// This dampens the failure mode the design warns about — a noisy RL curve that
/// dips for one report and is pruned by an over-eager inner rule even though it
/// was about to recover ([prune and
/// schedule](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)). Compose it over any
/// pruner: `Patient::new(3, Arc::new(AshaPruner::new(1, 27, 3)?))`.
///
/// # Why it tracks per-trial state
///
/// "Improving its own best" needs the trial's own report history, which the
/// ask-time [`StudyView`] does not contain (the reporting trial is not in it) and
/// which no storage handle is offered for. Patient therefore keeps a tiny
/// `{best, stale}` record per live trial behind a mutex, cleared on
/// [`on_trial_end`](Scheduler::on_trial_end) — transient bookkeeping, not study
/// state.
///
/// # Determinism
///
/// The improvement count is a deterministic function of the trial's own reports
/// (which arrive in order on one worker); the inner decision carries whatever
/// determinism the inner scheduler has. Replayable, not pre-determined, under
/// parallelism.
pub struct Patient {
    /// Consecutive non-improving reports required before an inner prune is
    /// honored.
    patience: u32,
    /// Which objective dimension defines "improvement".
    obj: usize,
    /// The wrapped scheduler.
    inner: SchedulerForwarder,
    /// Per-trial improvement trackers — transient live-run bookkeeping.
    trackers: Mutex<BTreeMap<TrialId, PatientTracker>>,
}

impl core::fmt::Debug for Patient {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Patient")
            .field("patience", &self.patience)
            .field("obj", &self.obj)
            .finish_non_exhaustive()
    }
}

impl Patient {
    /// Wraps `inner`, honoring its prunes only after `patience` non-improving
    /// reports.
    #[must_use]
    pub fn new(patience: u32, inner: Arc<dyn Scheduler>) -> Self {
        Self {
            patience,
            obj: 0,
            inner: SchedulerForwarder::new(inner),
            trackers: Mutex::new(BTreeMap::new()),
        }
    }

    /// Selects which objective dimension defines "improvement" (default `0`).
    #[must_use]
    pub fn with_objective(mut self, obj: usize) -> Self {
        self.obj = obj;
        self
    }

    /// Updates the trial's tracker with `value` and returns its staleness — the
    /// number of consecutive reports without a new best.
    ///
    /// A poisoned lock degrades to `0` (fully patient — never let the inner
    /// prune), which is the safe direction.
    fn observe(&self, trial: TrialId, value: f64, direction: Direction) -> u32 {
        let Ok(mut trackers) = self.trackers.lock() else {
            return 0;
        };
        let tracker = trackers.entry(trial).or_insert_with(|| PatientTracker {
            best: direction.worst_value(),
            stale: 0,
        });
        if direction.is_better(value, tracker.best) {
            tracker.best = value;
            tracker.stale = 0;
        } else {
            tracker.stale = tracker.stale.saturating_add(1);
        }
        tracker.stale
    }

    /// Resolves the configured objective against the report's declared shape.
    ///
    /// Patient cannot validate the selector in `with_objective` because the
    /// study's objective count is supplied only at the scheduler seam. Fail
    /// closed here instead of silently tracking objective zero or pretending a
    /// missing selected value was a valid report.
    fn selected_value(&self, study: &StudyView, values: &[f64]) -> Result<(Direction, f64)> {
        let direction =
            study
                .directions()
                .get(self.obj)
                .copied()
                .ok_or_else(|| Error::OutOfRange {
                    param: "objective".to_owned(),
                    detail: format!(
                        "study has {} objective(s); requested objective index {}",
                        study.directions().len(),
                        self.obj
                    ),
                })?;
        let value = values
            .get(self.obj)
            .copied()
            .ok_or_else(|| Error::OutOfRange {
                param: "objective".to_owned(),
                detail: format!(
                    "report has {} objective value(s); requested objective index {}",
                    values.len(),
                    self.obj
                ),
            })?;
        Ok((direction, value))
    }
}

impl Scheduler for Patient {
    fn scripted_capability(&self) -> ScriptedSchedulerCapability {
        ScriptedSchedulerCapability::Unsupported
    }

    fn fan_report_mode(&self) -> super::FanReportMode {
        self.inner.fan_report_mode()
    }

    fn population_report_mode(&self) -> super::PopulationReportMode {
        self.inner.population_report_mode()
    }

    fn on_population_report(
        &self,
        study: &StudyView,
        reports: &[super::PopulationReport],
    ) -> Result<Vec<super::PopulationDecision>> {
        let selected: Vec<_> = reports
            .iter()
            .map(|report| self.selected_value(study, &report.values))
            .collect::<Result<_>>()?;
        let mut decisions = self.inner.on_population_report(study, reports)?;
        if decisions.len() != reports.len() {
            return Err(Error::Scheduler(format!(
                "inner population scheduler returned {} decision(s) for {} report(s)",
                decisions.len(),
                reports.len()
            )));
        }
        for ((report, (direction, value)), response) in
            reports.iter().zip(selected).zip(&mut decisions)
        {
            let stale = self.observe(report.trial.id, value, direction);
            if response.decision == Decision::Prune && stale < self.patience {
                response.decision = Decision::Continue;
            }
        }
        Ok(decisions)
    }

    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        let (direction, value) = self.selected_value(study, values)?;
        let stale = self.observe(trial.id, value, direction);

        let decision = self.inner.on_report(study, trial, step, values)?;
        if decision == Decision::Prune && stale < self.patience {
            // The trial improved too recently — give it its patience.
            return Ok(Decision::Continue);
        }
        Ok(decision)
    }

    /// Forwards to the inner scheduler and clears the finished trial's tracker.
    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        if let Ok(mut trackers) = self.trackers.lock() {
            trackers.remove(&trial.id);
        }
        self.inner.on_trial_end(study, trial)
    }

    /// The inner scheduler's state — Patient adds none of its own.
    fn state(&self) -> Result<Option<SchedulerState>> {
        self.inner.state()
    }

    /// Forwards slot-driven wakeups without changing the inner scheduler's
    /// command semantics.
    fn resume_candidates(&self, study: &StudyView) -> Result<Vec<Command>> {
        self.inner.resume_candidates(study)
    }

    /// Restores the wrapped scheduler's state; Patient has no state of its own.
    fn restore_state(&self, blob: &SchedulerState) -> Result<()> {
        self.inner.restore_state(blob)
    }
}
