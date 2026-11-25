#![forbid(unsafe_code)]
//! An external-style sampler and scheduler implemented with `atune_core`.
//!
//! <a id="why-this-crate-exists"></a>
//!
//! [`Antithetic`] mirrors each even trial's unit-space draws for the following
//! odd trial. If the earlier trial has not completed with its parameters
//! recorded, the odd trial uses an independent draw. Per-name seed derivation
//! keeps a parameter's value stable when another parameter is added.
//!
//! # Sampler
//!
//! <a id="the-sampler"></a>
//! <a id="what-writing-it-found-out-and-what-it-costs"></a>
//!
//! Mirroring requires history because each trial has its own sampler seed.
//! Consequently, the sampler is history-dependent: fixed-seed single-worker
//! runs are reproducible, while parallel runs are replayable and may pair trials
//! differently. It stores no separate state. The example uses one worker.
//!
//! <a id="what-it-proves-and-what-it-does-not"></a>
//!
//! [`Ceiling`] demonstrates a stateless scheduler that prunes when the first
//! objective is worse than a fixed bound after a specified step. It reads the
//! current report and works with either objective direction.
//!
//! # Scheduler
//!
//! <a id="the-scheduler"></a>
//!
//! The crate demonstrates sampler and scheduler seams only. Run
//! `cargo test -p atune_plugin_example` to check them with `atune_core` as the
//! sole dependency and default features disabled. The workspace build also
//! compiles the crate, with workspace feature unification enabled.

mod antithetic;
mod ceiling;

pub use antithetic::Antithetic;
pub use ceiling::Ceiling;

#[cfg(test)]
mod tests;
