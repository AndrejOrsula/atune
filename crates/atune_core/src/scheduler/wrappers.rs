//! Scheduler decorators and the in-house Wilcoxon signed-rank pruner.
//!
//! Two things live here:
//!
//! - [`Patient`] — a decorator over *any* [`Scheduler`] that refuses to let the
//!   inner one prune until a trial has gone `patience` reports without improving
//!   its own best. It dampens the noisy early pruning that hurts RL curves.
//! - [`WilcoxonPruner`] — a statistical pruner built on the in-house
//!   [`wilcoxon_signed_rank`] statistic. It prunes a trial that is *significantly
//!   worse* than the incumbent under a paired signed-rank test.
//!
//! # What a scheduler can actually see — fanned vs single-seed (read this)
//!
//! The design imagines a Wilcoxon prune "over a fan's per-seed samples".
//! The frozen seams expose aligned aggregate reports during a fan, but not the
//! individual replicate samples at each decision point:
//!
//! - **Single-seed study.** The objective streams a value per report; the
//!   scheduler's [`on_report`](Scheduler::on_report) is called for each. So a
//!   *per-report* paired test against the incumbent's values at the same steps
//!   is honestly wired — and that is exactly what [`WilcoxonPruner`] does. Use it
//!   when each reported step is an **independent, comparable sub-evaluation** (a
//!   problem instance, a held-out episode reported inline), not a point on a
//!   monotone learning curve — for curves use [`AshaPruner`](super::AshaPruner)
//!   or [`MedianPruner`](super::MedianPruner).
//! - **Multi-seed fan study.** During a fan the loop captures each replicate's
//!   reports, verifies identical step sets and arities, then sends one
//!   deterministic aggregate per aligned step to
//!   [`on_report`](Scheduler::on_report). A decision applies to the whole fan;
//!   a per-replicate or partially evaluated mid-fan Wilcoxon prune is therefore
//!   not possible. The loop
//!   *does* hand [`on_trial_end`](Scheduler::on_trial_end) the finishing trial's
//!   fan — its per-seed [`replicates`](FrozenTrial::replicates) are populated for
//!   a fanned study — so a scheduler can read the just-finished trial's per-seed
//!   samples through the seam. What it still cannot read there is *another*
//!   trial's fan: the [`StudyView`] stays fan-agnostic, so every other trial in
//!   it has an empty `replicates`. A between-trials fan comparison (this trial's
//!   fan against an incumbent's) therefore remains a caller-side operation:
//!   read both fans through [`Study::trial_fan`](crate::study::Study::trial_fan)
//!   and call [`wilcoxon_worse`]. The fan's paired common-random-numbers seeds
//!   (replicate *j* shares a seed across trials) are exactly the paired structure
//!   the signed-rank test wants — see the free function's docs.

#[cfg(doc)]
use super::{AshaPruner, MedianPruner, Scheduler};
use super::{FanReportMode, PopulationDecision, PopulationReport, PopulationReportMode};
#[cfg(doc)]
use crate::trial::FrozenTrial;
#[cfg(doc)]
use crate::view::StudyView;

mod patient;
mod wilcoxon;

pub use patient::Patient;
pub use wilcoxon::{
    DEFAULT_ALPHA, DEFAULT_MIN_PAIRS, WilcoxonPruner, WilcoxonReport, wilcoxon_signed_rank,
    wilcoxon_worse,
};

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests;
