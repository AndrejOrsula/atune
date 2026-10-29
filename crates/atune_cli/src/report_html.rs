//! `atune report` — a self-contained static HTML report of a study.
//!
//! It reads the journal **read-only** and reduces it through the same
//! [`StudySummary`] the live `top` view uses, so both views agree on every
//! number. The output is deterministic: the same study always produces
//! byte-identical HTML, with stable ordering and no timestamps or randomness.
//! It contains the study summary, best trial and parameters, trials table,
//! optimization-history chart and per-parameter scatter, with charts as inline
//! SVG so the file stands alone.
#[cfg(doc)]
use crate::summary::StudySummary;

mod chart;
mod document;
mod write;

pub(crate) use document::render_html;
pub(crate) use write::report;
