//! The objective interface and its trial context.
//!
//! [`TrialCtx`] gives objective code parameter suggestions, reporting,
//! checkpoint, and trial-seed access. The study loop handles storage and
//! scheduling for each evaluation.

mod outcome;
mod suggest;
mod trial_ctx;

pub use outcome::Outcome;
pub use trial_ctx::{Objective, TrialCtx};
