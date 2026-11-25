//! The objective seam: the user's code, and the handle it talks to.
//!
//! [`TrialCtx`] provides parameter suggestions, reports, checkpoints, and
//! trial-scoped seeds to objective code. The study loop manages storage and
//! scheduling around each evaluation.

mod outcome;
mod suggest;
mod trial_ctx;

pub use outcome::Outcome;
pub use trial_ctx::{Objective, TrialCtx};
