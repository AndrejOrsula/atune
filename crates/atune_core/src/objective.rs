//! The objective seam: the user's code, and the handle it talks to.
//!
//! [`TrialCtx`]'s method signatures are the frozen contract samplers,
//! schedulers and storage are written against. The plumbing a context needs
//! lives in [`study::runtime`](crate::study) and is deliberately not public, so
//! it can keep growing without touching the methods an objective calls.

// Design provenance: the sampling priority chain and the checkpoint contract
// are `docs/concepts/search-spaces.md`, `docs/extending/objective-and-executor.md`.

mod outcome;
mod suggest;
mod trial_ctx;

pub use outcome::Outcome;
pub use trial_ctx::{Objective, TrialCtx};
