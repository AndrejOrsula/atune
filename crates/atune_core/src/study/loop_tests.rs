//! Behavioural tests for the study loop.
//!
//! Each test pins one invariant the study loop is judged on
//! the doc comment on each says
//! which.
// Design provenance:
// the determinism contract and the cursor/read-model design —
// `docs/concepts/determinism.md`, `docs/extending/sampler.md`.

#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

#[cfg(feature = "system")]
mod ask_retries;
mod budgets;
mod cancellation;
mod checkpoints;
#[cfg(feature = "system")]
mod coalescing;
mod determinism;
mod entry_points;
mod fan;
mod growth;
mod lineage;
mod priority;
mod pruning;
mod resume;
mod retry;
#[cfg(feature = "system")]
mod state_free;
mod telemetry;
mod template_queue;

mod support;
