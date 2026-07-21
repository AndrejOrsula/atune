#![forbid(unsafe_code)]
//! Benchmark surface for `atune`: the sampler-quality gate.
//!
//! This crate is the standing oracle that guards sampler quality from the moment
//! a non-trivial sampler exists (TPE). It has two faces over one shared
//! engine ([`harness`]):
//!
//! - **The self-contained oracle** (this library + its tests). A set of standard
//!   problems ([`problem`]) run against each built-in sampler ([`sampler`]) for
//!   a fixed budget and seed, producing best-value curves. The regression test
//!   asserts the quality **ordering** that must always hold — TPE and Sobol beat
//!   Random at a matched budget on smooth problems, by a margin — and pins a
//!   TPE baseline curve with a documented tolerance so a quality regression
//!   fails the build. It is a normal `cargo test`, so it runs in the release
//!   gate as well as the nightly benchmark job. The `atune-bench` binary prints
//!   the same curves for a human to read.
//!
//! - **The kurobako solver adapter** ([`kurobako`]). A program (`atune-solver`)
//!   that speaks kurobako's JSON solver protocol on stdin/stdout, so Optuna's
//!   `kurobako` benchmark harness can drive atune as a solver on a machine that
//!   has kurobako installed. kurobako is *not* installed here, so this half is
//!   guarded by protocol-shape and end-to-end message-cycle unit tests rather
//!   than a live run.
//!
//! Both faces drive the real `atune_core` samplers at the sampler seam
//! nothing here re-implements a sampler, and
//! everything is deterministic given `(sampler, problem, seed, budget)`
//! ([`harness`]).
//!
//! # The scheduler oracle
//!
//! A third surface guards the *schedulers* rather than the samplers. Where the
//! sampler gate asks "does the sampler find good points", the scheduler oracle
//! asks "does the pruner stop the **right** trials" — a pruner that stops a
//! would-have-won trial still "runs", so merely observing that pruning happened
//! proves nothing. [`synthetic`] fabricates reproducible learning curves (noisy,
//! saturating, deceptive, slow-starting) and [`scheduler_bench`] runs the real
//! [`Study`](atune_core::study::Study) loop over them under a given scheduler,
//! recording *which* trials were pruned, at what step, and with what value. The
//! `scheduler_oracle` integration test turns those records into the assertions
//! that define the scheduler oracle's acceptance criteria.

pub mod harness;
pub mod kurobako;
pub mod problem;
pub mod sampler;
pub mod scheduler_bench;
pub mod synthetic;

pub use harness::optimize;
pub use problem::{Curve, Problem};
pub use sampler::SamplerKind;
pub use scheduler_bench::{BenchReport, TrialOutcome, run as run_scheduler};
pub use synthetic::{LabeledCurve, LearningCurve};
