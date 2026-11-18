//! Validation and snapshot construction for batched population reports.

use super::api::PopulationReport;
use crate::error::{Error, Result};
use crate::trial::{Intermediate, TrialState};
use crate::view::StudyView;
use std::collections::BTreeSet;

/// Validates a population boundary and adds its reports to a private snapshot.
///
/// The caller receives the one shared view every member decision must use;
/// mutations never reach the study's original view or storage.
///
/// # Errors
///
/// Returns a typed error for an empty batch, inconsistent resource step,
/// wrong objective arity, duplicate/unknown member, identity mismatch, or a
/// member that is not running.
pub fn population_view(study: &StudyView, reports: &[PopulationReport]) -> Result<StudyView> {
    let Some(first) = reports.first() else {
        return Err(Error::Scheduler(
            "a population report batch must contain at least one member".into(),
        ));
    };
    let step = first.step;
    let arity = study.directions().len();
    if arity == 0 {
        return Err(Error::Scheduler(
            "population reports require at least one objective".into(),
        ));
    }
    let mut ids = BTreeSet::new();
    let mut view = study.clone();
    for report in reports {
        if report.step != step {
            return Err(Error::Scheduler(
                "all population reports must use the same resource step".into(),
            ));
        }
        if report.values.len() != arity {
            return Err(Error::Scheduler(format!(
                "population report for trial {} has {} value(s), expected {arity}",
                report.trial.id,
                report.values.len()
            )));
        }
        if !ids.insert(report.trial.id) {
            return Err(Error::Conflict(format!(
                "population report batch repeats trial {}",
                report.trial.id
            )));
        }
        // By number first, the view's index; the id scan only runs when that
        // misses, so a mismatched identity keeps its exact error.
        let Some(existing) = view
            .get(report.trial.number)
            .filter(|trial| trial.id == report.trial.id)
            .or_else(|| view.all().find(|trial| trial.id == report.trial.id))
            .cloned()
        else {
            return Err(Error::NotFound(format!(
                "population member trial {} is absent from the study view",
                report.trial.id
            )));
        };
        if existing.number != report.trial.number || existing.study != view.study() {
            return Err(Error::Conflict(format!(
                "population report identity does not match trial {}",
                report.trial.id
            )));
        }
        if existing.state != TrialState::Running {
            return Err(Error::Conflict(format!(
                "population member trial {} is {:?}, not running",
                report.trial.id, existing.state
            )));
        }
        let mut updated = existing;
        updated.intermediates.retain(
            |Intermediate {
                 step: reported_step,
                 ..
             }| *reported_step != step,
        );
        updated.intermediates.push(Intermediate {
            step,
            values: report.values.clone(),
        });
        view.upsert(updated);
    }
    Ok(view)
}
