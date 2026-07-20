#![forbid(unsafe_code)]
//! Procedural macros for `atune`.
//!
//! This crate will provide `#[derive(Space)]` (and `#[derive(Categorical)]`),
//! which turn a plain configuration struct into a typed search space — see
//! . The derives are planned; the
//! crate ships empty until then so that the workspace layout, the crate name
//! and the release gate are real.
//!
//! Do not depend on this crate directly: the `atune` facade re-exports the
//! macros once they exist.

// Intentionally empty.
