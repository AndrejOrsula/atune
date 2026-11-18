//! The scheduler seam: how a running trial's fate is decided.
//!
//! A scheduler is a **superset of a pruner**. Conflating the two — as Optuna
//! does — makes pause, resume and fork inexpressible, which rules out the
//! entire PBT/PASHA family ([the
//! scheduler](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/)). Here a pruner is
//! simply a scheduler that only ever answers [`Decision::Continue`] or
//! [`Decision::Prune`].
//!
//! Two shapes are load-bearing:
//!
//! - [`Scheduler::on_report`] takes a **slice** of values, because pruning is
//!   multi-objective-aware from day one (an acknowledged gap in prior art);
//! - `step` is counted in the study's declared
//!   [`ResourceUnit`](crate::study::ResourceUnit), so multi-fidelity
//!   arithmetic is explicit rather than "whatever `step` meant to the caller".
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
//! [`Pbt`] is the first scheduler that uses [`Decision::Fork`] rights — a
//! population of trials in which an underperformer copies and perturbs a top
//! performer's checkpoint (the guide's [population-based
//! training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/) walks it end to end).
//!
//! ASHA and Hyperband share a reusable rung core — the [`RungLadder`] of
//! resource levels, the [`is_promotable`] promotion rule, and the storage-free
//! [`bracket_of`] bracket assignment — which DEHB reuses unchanged.
//!
//! # Determinism honesty
//!
//! Every real scheduler here decides from the ask-time
//! [`crate::study::StudyView`] — median/percentile against the trials
//! completed by then, ASHA/Hyperband against whichever trials had filled a rung.
//! That set is **completion-order dependent under parallelism**, so a scheduled
//! study is *replayable* (its recorded history explains every prune) rather than
//! *pre-determined* (computable from the seed before it runs) — exactly the
//! standing of a history-dependent sampler ([determinism,
//! honestly](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/)).
//! Under a single worker with a fixed seed the completion order is fixed, so the
//! pruning is fully reproducible. Each scheduler restates this in its own docs.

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
