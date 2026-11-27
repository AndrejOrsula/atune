//! The scheduler seam: how a running trial's fate is decided.
//!
//! A scheduler decides whether a trial continues, ends, pauses, or produces a
//! child. A pruner is a scheduler that only returns
//! [`Decision::Continue`] or [`Decision::Prune`]. Reports carry all objective
//! values and a `step` in the study's declared
//! [`ResourceUnit`](crate::study::ResourceUnit).
//!
//! # The built-in schedulers
//!
//! | Scheduler | Kind | Acts when |
//! |---|---|---|
//! | [`NopScheduler`] | none | never — the default |
//! | [`MedianPruner`] | pruner | worse than the percentile of the completed trials at the same step (variance-aware variant available) |
//! | [`AshaPruner`] | pruner | not in the top `1/η` of the trials that reached a rung |
//! | [`HyperbandPruner`] | pruner | as ASHA, within a `crc32(study, trial)`-assigned bracket |
//! | [`FreezeThaw`] | scheduler | pauses underperformers by extrapolated learning-curve asymptotes and resumes promising paused trials when a slot opens |
//! | [`Patient`] | decorator | delays an inner prune until `N` non-improving reports |
//! | [`WilcoxonPruner`] | pruner | significantly worse than the incumbent under a paired signed-rank test |
//! | [`Pbt`] | scheduler | forks an underperformer from a top performer at each interval (exploit + explore) |
//!
//! [`Pbt`] can fork a trial from another trial's checkpoint and mutate its
//! parameters. See the [population-based training
//! guide](https://andrejorsula.github.io/atune/latest/howto/population-based-training/).
//!
//! <a id="determinism-honesty"></a>
//!
//! # Determinism
//!
//! History-based scheduler decisions can depend on completion order under
//! parallelism. Their recorded history is replayable. With one worker and a
//! fixed seed, decisions are reproducible. See the
//! [determinism contract](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/).

mod api;
mod asha;
mod forwarding;
mod freeze_thaw;
mod hyperband;
mod median;
mod nop;
mod pbt;
mod population;
mod rung;
mod wrappers;

pub use api::{
    Command, Decision, FanReportMode, PopulationDecision, PopulationReport, PopulationReportMode,
    Scheduler, SchedulerState,
};
// Defined beside the `StudyConfig` that records them; this module
// stays their public path. `RestartMode` lives there so storage's outbox can
// name it without importing `scheduler`.
pub use crate::study_data::{RestartMode, ScriptedSchedulerCapability};
pub use asha::{AshaPruner, DEFAULT_REDUCTION_FACTOR};
pub use freeze_thaw::{
    DEFAULT_FREEZE_FACTOR, DEFAULT_KAPPA, DEFAULT_MIN_POINTS, FREEZE_THAW_BLOB_KIND,
    FREEZE_THAW_BLOB_VERSION, FreezeThaw, MIN_ALPHA, Pow3Fit, REMAINING_FACTOR, fit_pow3,
};
pub use hyperband::HyperbandPruner;
pub use median::{Dispersion, MedianPruner};
pub use nop::NopScheduler;
pub use pbt::{
    DEFAULT_BOTTOM_FRACTION, DEFAULT_PERTURB_DOWN, DEFAULT_PERTURB_UP, DEFAULT_TOP_FRACTION, Pbt,
    Perturb, TieBreak,
};
pub use population::population_view;
pub use rung::{
    MIN_REDUCTION_FACTOR, RungLadder, RungOccupancy, RungTable, bracket_of, crc32_ieee,
    is_promotable,
};
// The scheduler helpers PBT and the facade's PB2 share, following
// `atune_core::special`: one copy, so their populations and quantiles
// agree bit for bit. Hidden because it is a cross-crate seam, not supported API.
#[doc(hidden)]
pub mod shared {
    //! Scheduler helpers shared with the facade's PB2; not supported API.
    pub use super::pbt::quantile_count;
    pub use super::rung::{occupies_population, value_at_step};
}
pub use wrappers::{
    DEFAULT_ALPHA, DEFAULT_MIN_PAIRS, Patient, WilcoxonPruner, WilcoxonReport,
    wilcoxon_signed_rank, wilcoxon_worse,
};

#[cfg(test)]
mod tests;
