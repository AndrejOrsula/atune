//! Thread-aware ownership for live Python ask/tell trials.
//!
//! A core [`atune_facade::objective::TrialCtx`] is borrowed from a core study, so it cannot simply be
//! put in a Python object and forgotten. The parked path gives the context an
//! owning `Arc` state, checks the creating thread before every operation, and
//! keeps a thread-safe owner token for finalization. A Python reference may
//! therefore be released on any thread without asking `PyO3` to dereference the
//! context there.
//!
//! # Evidence for a cleanup that fails
//!
//! Releasing that reference runs [`ParkedTrial::drop`], which terminalizes the
//! abandoned trial. `Drop` has no error return channel and must not panic, so
//! when the durable side of that cleanup fails — a remote backend that
//! disconnected mid-finalization is the motivating case — nothing can be
//! returned to the Python caller, who has by then already let go of the handle.
//! Rather than invent a fallible `Drop`, this module writes one structured
//! `tracing` event per failure on the [`CLEANUP_TARGET`] target and leaves the
//! decision about where it goes to the application, exactly as
//! `atune_core::telemetry` does. Nothing here installs a subscriber; with no
//! subscriber the emit site is a disabled-callsite check and a return, and the
//! observable behaviour of a drop is identical either way.
//!
//! The event is deliberately thin. Its fields and privacy boundary are
//! documented beside the parked owner implementation.

use pyo3::prelude::PyErr;

use crate::errors::AtuneError;

mod active_run;

pub(crate) use active_run::{ActiveRunGuard, ActiveRunSlot, RunStop};

mod parked;

pub(crate) use parked::{ParkedTrial, trial_user_attrs};

mod borrowed_ctx;

pub(crate) use borrowed_ctx::{BorrowedCtx, expired_trial, reentrant_trial, wrong_thread};

mod term;

pub(crate) use term::{Term, parse_term};

/// Error returned when essential Python ownership state is poisoned.
pub(crate) fn poisoned_ownership_state() -> PyErr {
    AtuneError::new_err("Python ownership state is poisoned")
}

/// The `tracing` target every best-effort-cleanup failure event is emitted on.
///
/// Deliberately *not* `atune_core::telemetry::METRICS_TARGET`. That target's
/// contract is a fixed four-field measurement whose `metric` label comes from a
/// closed enum in `atune_core`; a cleanup failure is neither a measurement nor
/// one of those metrics, and widening that field set on that target would break
/// the exporters bound to it. Stable in the same sense the core's target is: an
/// exporter filters on this string, so changing it silently disconnects a
/// deployed filter instead of failing a build.
pub(crate) const CLEANUP_TARGET: &str = "atune_py::cleanup";

#[cfg(test)]
mod tests;
