#![forbid(unsafe_code)]
//! Procedural macros for `atune`.
//!
//! **This crate is empty and exports nothing.** It ships as a placeholder so
//! that the workspace layout, the crate name and the release gate are real.
//!
//! The derive macros are not implemented yet. Define search
//! spaces through `atune::TrialCtx` or build an `atune::SpaceSchema` by hand.
//!
//! Do not depend on this crate directly. The `atune` facade will re-export the
//! macros once they exist; today it does not depend on this crate at all,
//! because an unused dependency is dead weight.

// Intentionally empty for now. A proc-macro crate is allowed to
// export nothing; it still builds, links and gates like any other member.
