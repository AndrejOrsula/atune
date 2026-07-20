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

pub mod harness;
pub mod kurobako;
pub mod problem;
pub mod sampler;

pub use harness::optimize;
pub use problem::{Curve, Problem};
pub use sampler::SamplerKind;
