//! The demo's run controller: one seeded study, advanced one trial at a time.
//!
//! The controller owns all mutable optimizer state. A frame calls
//! [`Controller::tick`], which runs at most one `ask`/evaluate/`tell`
//! transaction and returns; the page then refreshes its read-only views from
//! the controller's accessors and latest
//! [`atune_core::study::StudySnapshot`]. Pausing therefore always lands
//! between transactions, and nothing here needs a window, a clock, or a
//! browser, so host tests drive the exact sequence the browser build replays.
//!
//! Every sampler and scheduler the facade ships is offered. Without a
//! scheduler a trial is one exact evaluation of the problem; for cart-pole that
//! evaluation is itself a full training run of [`crate::cartpole`]. With a
//! scheduler, or with DEHB, a trial reports after every step: a test function
//! from the simulated training curve of [`crate::training`], cart-pole from
//! its real training epochs, with the policy's state as its checkpoint. The
//! scheduler's answer is executed through the public ask/tell API. A prune becomes `tell_pruned`, a pause becomes
//! `tell_paused`, a fork materializes at `tell`, and `ask` hands back paused
//! trials, so one transaction may also be a fork child or a resumed trial.

mod config;
mod sampler;
mod scheduler;
mod status;
mod trial_record;

pub use config::{
    DEFAULT_BUDGET, DEFAULT_SEED, MAX_GRID_SIDE, MIN_BUDGET, RunConfig, clamp_budget,
};
pub use sampler::{NSGA2_POPULATION, SamplerChoice};
pub use scheduler::{POPULATION_INTERVAL, REDUCTION_FACTOR, SchedulerChoice};
pub use status::{PauseReason, Status};
pub use trial_record::{TrialOrigin, TrialOutcome, TrialRecord};

mod engine;

pub use engine::{Controller, SearchDistribution, cost_at};
#[cfg(test)]
use engine::{fresh_loss, plan_segment};

#[cfg(test)]
mod tests;
