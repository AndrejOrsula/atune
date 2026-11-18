//! [`Patient`]: a decorator that holds back an inner scheduler's prune until
//! the trial has gone `patience` reports without improving its own best.

use super::FanReportMode;
use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::id::TrialId;
use crate::scheduler::forwarding::SchedulerForwarder;
use crate::scheduler::{Command, Decision, Scheduler, SchedulerState, ScriptedSchedulerCapability};
use crate::trial::{FrozenTrial, TrialMeta};
use crate::view::StudyView;
use core::fmt;
use core::fmt::{Debug, Formatter};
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
/// pruner: `Patient::new(3, Arc::new(AshaPruner::try_new(1, 27, 3)?))`.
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

impl Debug for Patient {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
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
    pub fn with_objective(mut self, objective_index: usize) -> Self {
        self.obj = objective_index;
        self
    }

    /// Updates the trial's tracker with `value` and returns its staleness — the
    /// number of consecutive reports without a new best.
    ///
    /// Refuses to make a decision from unavailable tracker state.
    fn observe(&self, trial: TrialId, value: f64, direction: Direction) -> Result<u32> {
        let mut trackers = self
            .trackers
            .lock()
            .map_err(|_| Self::poisoned_trackers_error())?;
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
        Ok(tracker.stale)
    }

    /// Checks tracker availability before a population callback is invoked.
    /// The guard is dropped here, so the mutex is never held across a callback.
    fn ensure_trackers_available(&self) -> Result<()> {
        self.trackers
            .lock()
            .map(|_| ())
            .map_err(|_| Self::poisoned_trackers_error())
    }

    fn poisoned_trackers_error() -> Error {
        Error::Scheduler("Patient tracker mutex is poisoned".to_owned())
    }

    /// Resolves the configured objective against the report's declared shape.
    ///
    /// Patient cannot validate `objective_index` in
    /// [`with_objective`](Self::with_objective) because the study's objective
    /// count is supplied only at the scheduler seam. Fail closed here instead of
    /// silently tracking objective zero or pretending a missing selected value
    /// was a valid report.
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

    fn fan_report_mode(&self) -> FanReportMode {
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
        self.ensure_trackers_available()?;
        let mut decisions = self.inner.on_population_report(study, reports)?;
        if decisions.len() != reports.len() {
            return Err(Error::Scheduler(format!(
                "inner population scheduler returned {} decision(s) for {} report(s)",
                decisions.len(),
                reports.len()
            )));
        }
        let report_decisions = reports.iter().zip(selected).zip(&mut decisions);
        for ((report, (direction, value)), response) in report_decisions {
            let stale = self.observe(report.trial.id, value, direction)?;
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
        let stale = self.observe(trial.id, value, direction)?;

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

#[cfg(test)]
mod poison_tests {
    use super::Patient;
    use crate::direction::Direction;
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::{
        Command, Decision, PopulationDecision, PopulationReport, PopulationReportMode, Scheduler,
    };
    use crate::trial::{FrozenTrial, TrialMeta};
    use crate::view::StudyView;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::{slice, thread};

    #[derive(Debug)]
    struct CallbackSpy {
        calls: AtomicUsize,
    }

    impl Scheduler for CallbackSpy {
        fn on_report(&self, _: &StudyView, _: &TrialMeta, _: u64, _: &[f64]) -> Result<Decision> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Decision::Prune)
        }

        fn population_report_mode(&self) -> PopulationReportMode {
            PopulationReportMode::Batched
        }

        fn on_population_report(
            &self,
            _: &StudyView,
            reports: &[PopulationReport],
        ) -> Result<Vec<PopulationDecision>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(reports
                .iter()
                .map(|report| PopulationDecision {
                    trial: report.trial.id,
                    decision: Decision::Prune,
                })
                .collect())
        }

        fn on_trial_end(&self, _: &StudyView, _: &FrozenTrial) -> Result<Vec<Command>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Vec::new())
        }
    }

    fn poison(patient: Arc<Patient>) {
        let join = thread::spawn(move || {
            let _guard = patient.trackers.lock().unwrap();
            panic!("poison Patient tracker mutex");
        })
        .join();
        assert!(join.is_err(), "the poisoning thread must panic");
    }

    fn patient() -> (Arc<Patient>, Arc<CallbackSpy>) {
        let inner = Arc::new(CallbackSpy {
            calls: AtomicUsize::new(0),
        });
        (
            Arc::new(Patient::new(1, Arc::<CallbackSpy>::clone(&inner))),
            inner,
        )
    }

    #[test]
    fn poisoned_tracker_returns_scheduler_error_from_on_report() {
        let (patient, inner) = patient();
        poison(Arc::clone(&patient));
        let view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);

        assert!(matches!(
            patient.on_report(
                &view,
                &TrialMeta::new(TrialId::new(1), TrialNumber::new(0), 0),
                1,
                &[1.0]
            ),
            Err(Error::Scheduler(_))
        ));
        assert_eq!(inner.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn poisoned_tracker_rejects_population_before_inner_callback() {
        let (patient, inner) = patient();
        poison(Arc::clone(&patient));
        let view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
        let report = PopulationReport::new(
            TrialMeta::new(TrialId::new(1), TrialNumber::new(0), 0),
            1,
            vec![1.0],
        );

        assert!(matches!(
            patient.on_population_report(&view, &[report]),
            Err(Error::Scheduler(_))
        ));
        assert_eq!(inner.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn poisoned_tracker_does_not_block_cleanup_callback() {
        let (patient, inner) = patient();
        poison(Arc::clone(&patient));
        let view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
        let trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(1), 0);

        assert_eq!(
            patient.on_trial_end(&view, &trial).unwrap(),
            [] as [Command; 0]
        );
        assert_eq!(inner.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn healthy_tracker_preserves_report_and_population_pruning() {
        let (patient, inner) = patient();
        let view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
        let trial = TrialMeta::new(TrialId::new(1), TrialNumber::new(0), 0);
        assert_eq!(
            patient.on_report(&view, &trial, 1, &[1.0]).unwrap(),
            Decision::Continue
        );
        assert_eq!(
            patient.on_report(&view, &trial, 2, &[1.0]).unwrap(),
            Decision::Prune
        );

        let population_patient = Patient::new(
            1,
            Arc::new(CallbackSpy {
                calls: AtomicUsize::new(0),
            }),
        );
        let report = PopulationReport::new(trial, 1, vec![1.0]);
        let decisions = population_patient
            .on_population_report(&view, slice::from_ref(&report))
            .unwrap();
        assert_eq!(decisions[0].decision, Decision::Continue);
        let decisions = population_patient
            .on_population_report(&view, &[report])
            .unwrap();
        assert_eq!(decisions[0].decision, Decision::Prune);
        assert_eq!(inner.calls.load(Ordering::SeqCst), 2);
    }
}
