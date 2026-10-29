//! `atune doctor`'s advisory engine for [open search
//! spaces](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/).
//!
//! [`Diagnosis::compute`] reads a finished or in-progress study and reports
//! findings a user can act on. **Nothing here samples, mutates or persists
//! anything** — every rule is a pure function of a [`StudyView`](atune_core::study::StudyView), plus, for
//! two rules, the sampler the study is actually configured with (a fact the
//! view itself cannot carry — see [`Diagnosis::compute`]'s own
//! documentation). A caller with a [`SpacePolicy`](atune_core::space::SpacePolicy) can use
//! [`Diagnosis::compute_with_policy`] (or [`Diagnosis::compute_snapshot`]) to
//! include the policy-aware growth finding; the policy-free [`Diagnosis::compute`] entry
//! point deliberately evaluates only the general findings.
//!
//! | Rule | Fires when | Fix |
//! |---|---|---|
//! | [`Rule::BoundaryPressure`] | a bound is crowded — the growth rule's own band/pressure test, eagerly (no warmup/cooldown/freeze — see below) | widen that bound |
//! | [`Rule::ScaleMismatch`] | the top set fits the other scale far better | flip `linear`/`log` (never automated) |
//! | [`Rule::Inert`] | PED-ANOVA importance is below [`INERT_THRESHOLD`] on every objective, over at least [`MIN_TRIALS_FOR_INERT`] completed trials | fix it to a good trial's value |
//! | [`Rule::Interior`] | no boundary pressure, and the top set is concentrated in one factor-of-2 window | narrow to the observed window |
//! | [`Rule::GrowthStopped`] | a policy-open side stopped, and replay identifies the brake | inspect the brake or raise its limit |
//! | [`Rule::SamplerMismatch`] | `auto_sampler_choice` disagrees with the configured sampler | switch samplers |
//! | [`Rule::BudgetStarved`] | fewer completed trials than the configured sampler wants | more trials, or fewer parameters |
//!
//! Below [`MIN_TRIALS_TO_DIAGNOSE`] completed trials, [`Diagnosis::compute`]
//! reports [`Diagnosis::insufficient_data`] rather than guessing from noise —
//! a tool whose first output on a 3-trial study is a page of confident advice
//! would teach users to ignore it.
//!
//! Above it, a rule that still could not be evaluated is listed in
//! [`Diagnosis::unchecked`] with its reason — the two sampler rules without a
//! configured sampler, [`Rule::Inert`] below its own trial floor — so an empty
//! [`Diagnosis::findings`] is an all-clear only when `unchecked` is empty too.
//!
//! # Policy-aware diagnosis
//!
//! `GrowthStopped` needs a policy to identify the brake (and, for a rolled-back
//! side, the ceiling it discovered). [`Diagnosis::compute`] supplies an empty
//! policy and therefore stays policy-free; the native doctor supplies the
//! persisted policy through [`Diagnosis::compute_snapshot`], so native doctor,
//! report, and GUI surfaces can report `GrowthStopped` and suppress
//! [`Rule::BoundaryPressure`] on a braked side. Direct raw-view callers and
//! synthetic fixtures without persisted policy use the policy-free entry point.
//!
//! The growth vocabulary and replay engine live in `atune_core`; this module
//! consumes their decisions while keeping diagnosis read-only.

mod diagnosis;
mod rules;

pub use diagnosis::{
    Diagnosis, Finding, Fix, INERT_THRESHOLD, MIN_TRIALS_FOR_INERT, MIN_TRIALS_TO_DIAGNOSE, Rule,
    Unchecked,
};

#[cfg(test)]
mod tests;
