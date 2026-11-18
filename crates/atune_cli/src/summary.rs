//! The read-only study snapshot both `atune top` and `atune report` render.
//!
//! Neither viewer touches the study loop: they open the journal through a
//! [`atune::study::StudyReader`], hydrate a full
//! [`atune::study::StudySnapshot`], and reduce it to the handful of numbers a
//! human wants to see — the counts, the best trial, the
//! optimization-history curve. Keeping that reduction in one pure place
//! (the shared `new_with_rankings` implementation, which needs no storage at
//! all) is what makes the rendering testable without a terminal or a temp
//! file: a test builds a known [`atune::study::StudyView`], summarizes it, and
//! both viewers render exactly that summary.

mod format;
mod growth;
mod observer;
mod reduction;
mod study_summary;

pub(crate) use format::{
    format_f64, no_best_reason, norm, objective_cell, param_point, params_inline,
};
#[cfg(test)]
pub(crate) use observer::observer_status_lines;
pub(crate) use observer::{emit_observer_status, observer_status_text, pending_finalization_text};
pub(crate) use reduction::canonical_ranking;
#[cfg(test)]
pub(crate) use reduction::constrained_fixture;
pub(crate) use study_summary::StudySummary;

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "the normalization maps exact hand-computed constants"
)]
mod tests;
