//! Search spaces: values, distributions, transforms, schemas.
//!
//! The layer is four types deep and no deeper:
//!
//! | Type | Answers |
//! |---|---|
//! | [`ParamValue`] | *what* one parameter is set to, with its type intact |
//! | [`Distribution`] | *which* values are legal, and how to map them to `[0, 1]` |
//! | [`Assignment`] | what a whole trial was set to (sorted by name) |
//! | [`SpaceSchema`] | which parameters a study declares (in declaration order) |
//!
//! Two invariants run through all of them — the guide states them under [the
//! four kinds of parameter](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/):
//!
//! - **Parameters are identified by stable string names, values are typed.**
//!   Nothing is keyed on declaration order (the footgun that global-counter
//!   designs hit), and a boolean never becomes the integer `1` (the collapse
//!   that Optuna's `f64` union suffers).
//! - **There is exactly one transform layer.** [`Distribution::to_unit`] and
//!   [`Distribution::from_unit`] are the only implementations of log scaling,
//!   step snapping and categorical indexing in the codebase; a sampler that
//!   wants numeric vectors goes through them explicitly.
//!
//! Declared conditional parameters (`enabled_if`) do not exist; a conditional
//! is written define-by-run, by suggesting a parameter only on the branch that
//! uses it.

// Design provenance: the two-layer space model and its invariants are
// `docs/concepts/search-spaces.md`.

mod assignment;
mod derive_support;
mod distribution;
mod growth;
mod schema;
mod value;

pub mod dsl;

pub use assignment::Assignment;
pub use derive_support::Space;
pub use distribution::{Distribution, MAX_GRID_POINTS, Scale};
pub use growth::{
    Band, GrowthDecision, GrowthReason, GrowthReplay, LimitBound, Open, Side, Sides, SpacePolicy,
    Spread, band, pressure, top_set, widen, widen_with,
};
pub use schema::{ParamSpec, SpaceSchema};
#[cfg(feature = "system")]
pub(crate) use value::CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER;
pub use value::{CatChoiceValue, CatChoices, ParamValue, ValueKind};
