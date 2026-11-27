#![forbid(unsafe_code)]
//! A sampler and scheduler implemented outside `atune_core`.
//!
//! <a id="why-this-crate-exists"></a>
//!
//! [`Antithetic`] mirrors each even trial's unit-space draws in the next odd
//! trial. An incomplete predecessor or missing parameter uses an independent
//! draw. Per-name seeds keep values stable as parameters are added.
//!
//! # Sampler
//!
//! <a id="the-sampler"></a>
//! <a id="what-writing-it-found-out-and-what-it-costs"></a>
//!
//! Mirroring uses history because each trial has its own sampler seed.
//! Fixed-seed single-worker runs are reproducible. Parallel runs are replayable,
//! but may pair trials differently. The sampler stores no separate state; the
//! example uses one worker.
//!
//! <a id="what-it-proves-and-what-it-does-not"></a>
//!
//! [`Ceiling`] is a stateless scheduler that prunes when the first objective is
//! worse than a fixed bound at or after a specified step. It reads the current
//! report and supports either objective direction.
//!
//! # Scheduler
//!
//! <a id="the-scheduler"></a>
//!
//! The crate exercises the sampler and scheduler seams. Run
//! `cargo test -p atune_plugin_example` to check them with `atune_core` as the
//! only dependency and its default features disabled. The workspace build
//! compiles the crate with workspace feature unification enabled too.

mod antithetic;
mod ceiling;

pub use antithetic::Antithetic;
pub use ceiling::Ceiling;

#[cfg(test)]
mod tests;
