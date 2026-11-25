//! Read-only advice for open search spaces.
//!
//! [`Diagnosis::compute`] analyzes a study and reports findings without
//! sampling, mutating, or persisting state. It accepts an optional configured
//! sampler for sampler-related rules. Use [`Diagnosis::compute_with_policy`]
//! or [`Diagnosis::compute_snapshot`] to include policy-aware growth findings.
//!
//! | Rule | Finding |
//! |---|---|
//! | [`Rule::BoundaryPressure`] | a search-space bound is crowded |
//! | [`Rule::ScaleMismatch`] | the top trials fit another scale better |
//! | [`Rule::Inert`] | a parameter has negligible PED-ANOVA importance |
//! | [`Rule::Interior`] | top trials occupy a narrow interior range |
//! | [`Rule::GrowthStopped`] | policy replay identifies why growth stopped |
//! | [`Rule::SamplerMismatch`] | configured sampler differs from `auto_sampler_choice` |
//! | [`Rule::BudgetStarved`] | trial budget is below the sampler's floor |
//!
//! Below [`MIN_TRIALS_TO_DIAGNOSE`] completed trials, diagnosis reports
//! [`Diagnosis::insufficient_data`]. Rules that cannot be evaluated are listed
//! in [`Diagnosis::unchecked`], so an empty findings list is conclusive only
//! when `unchecked` is empty too.
//!
//! # Policy-aware diagnosis
//!
//! Policy-free diagnosis evaluates general findings. Snapshot diagnosis reads
//! the persisted space policy, allowing it to report [`Rule::GrowthStopped`]
//! and suppress boundary pressure on a braked side. Growth policy and replay
//! are implemented in `atune_core`.

mod diagnosis;
mod rules;

pub use diagnosis::{
    Diagnosis, Finding, Fix, INERT_THRESHOLD, MIN_TRIALS_FOR_INERT, MIN_TRIALS_TO_DIAGNOSE, Rule,
    Unchecked,
};

#[cfg(test)]
mod tests;
