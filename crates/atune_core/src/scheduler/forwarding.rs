//! Private forwarding support for scheduler decorators.

use super::api::{
    Command, Decision, FanReportMode, PopulationDecision, PopulationReport, PopulationReportMode,
    Scheduler, SchedulerState,
};
use crate::error::Result;
use crate::study::StudyView;
use crate::trial::{FrozenTrial, TrialMeta};
use std::sync::Arc;

/// The exact inner-scheduler seam shared by scheduler decorators.
pub(super) struct SchedulerForwarder {
    inner: Arc<dyn Scheduler>,
}

impl SchedulerForwarder {
    /// Wraps an inner scheduler without exposing another public trait.
    pub(super) fn new(inner: Arc<dyn Scheduler>) -> Self {
        Self { inner }
    }

    /// Forwards the fan-report declaration.
    pub(super) fn fan_report_mode(&self) -> FanReportMode {
        self.inner.fan_report_mode()
    }

    /// Forwards the population-report declaration.
    pub(super) fn population_report_mode(&self) -> PopulationReportMode {
        self.inner.population_report_mode()
    }

    /// Forwards a shared population boundary.
    pub(super) fn on_population_report(
        &self,
        study: &StudyView,
        reports: &[PopulationReport],
    ) -> Result<Vec<PopulationDecision>> {
        self.inner.on_population_report(study, reports)
    }

    /// Forwards an intermediate report.
    pub(super) fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision> {
        self.inner.on_report(study, trial, step, values)
    }

    /// Forwards terminal-trial handling.
    pub(super) fn on_trial_end(
        &self,
        study: &StudyView,
        trial: &FrozenTrial,
    ) -> Result<Vec<Command>> {
        self.inner.on_trial_end(study, trial)
    }

    /// Forwards slot-driven resume candidates.
    pub(super) fn resume_candidates(&self, study: &StudyView) -> Result<Vec<Command>> {
        self.inner.resume_candidates(study)
    }

    /// Forwards persisted scheduler state.
    pub(super) fn state(&self) -> Result<Option<SchedulerState>> {
        self.inner.state()
    }

    /// Forwards scheduler-state restoration.
    pub(super) fn restore_state(&self, blob: &SchedulerState) -> Result<()> {
        self.inner.restore_state(blob)
    }
}
