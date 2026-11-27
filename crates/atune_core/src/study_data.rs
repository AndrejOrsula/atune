//! Data types shared by the study and scheduler APIs.
//!
//! Storage, objectives, schedulers, and the study loop exchange
//! [`StudyConfig`], [`Budget`], [`ResourceUnit`],
//! [`ScriptedSchedulerCapability`], and [`RestartMode`]. Their definitions
//! live here so the seams can use them without depending on the study loop
//! The public paths remain `study::{StudyConfig, Budget,
//! ResourceUnit}` and `scheduler::{ScriptedSchedulerCapability, RestartMode}`.

mod budget;
mod config;
mod restart_mode;
mod scheduler_capability;

pub use budget::{Budget, ResourceUnit};
pub use config::StudyConfig;
pub use restart_mode::RestartMode;
pub use scheduler_capability::ScriptedSchedulerCapability;
