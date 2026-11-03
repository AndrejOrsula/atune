//! The study's data model, below the seams.
//!
//! [`StudyConfig`], [`Budget`], [`ResourceUnit`],
//! [`ScriptedSchedulerCapability`] and [`RestartMode`] are plain data that
//! storage, the objective context, the schedulers and the study loop all
//! exchange. They live in this crate-private module rather than in `study` or
//! `scheduler` so a seam can name them without importing the module that
//! drives it: this module depends on the domain modules
//! (`error`, `space`, `seed_protocol`, `direction`) and on no seam and not on
//! `study`. Their public paths are unchanged — `study::{StudyConfig, Budget,
//! ResourceUnit}` and `scheduler::{ScriptedSchedulerCapability, RestartMode}`
//! re-export them.

mod budget;
mod config;
mod restart_mode;
mod scheduler_capability;

pub use budget::{Budget, ResourceUnit};
pub use config::StudyConfig;
pub use restart_mode::RestartMode;
pub use scheduler_capability::ScriptedSchedulerCapability;
