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
//! [`StudyView`] — median/percentile against the trials
//! completed by then, ASHA/Hyperband against whichever trials had filled a rung.
//! That set is **completion-order dependent under parallelism**, so a scheduled
//! study is *replayable* (its recorded history explains every prune) rather than
//! *pre-determined* (computable from the seed before it runs) — exactly the
//! standing of a history-dependent sampler ([determinism,
//! honestly](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/)).
//! Under a single worker with a fixed seed the completion order is fixed, so the
//! pruning is fully reproducible. Each scheduler restates this in its own docs.

mod asha;
mod forwarding;
mod freeze_thaw;
mod hyperband;
mod median;
mod nop;
mod pbt;
mod rung;
mod wrappers;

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
pub use rung::{
    MIN_REDUCTION_FACTOR, RungLadder, RungOccupancy, RungTable, bracket_of, crc32_ieee,
    is_promotable,
};
pub use wrappers::{
    DEFAULT_ALPHA, DEFAULT_MIN_PAIRS, Patient, WilcoxonPruner, WilcoxonReport,
    wilcoxon_signed_rank, wilcoxon_worse,
};

use crate::error::{Error, Result};
use crate::id::TrialId;
use crate::space::Assignment;
use crate::storage::StateBlob;
use crate::study::StudyView;
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Validates a population boundary and adds its reports to a private snapshot.
///
/// The caller receives the one shared view every member decision must use;
/// mutations never reach the study's original view or storage.
///
/// # Errors
///
/// Returns a typed error for an empty batch, inconsistent resource step,
/// wrong objective arity, duplicate/unknown member, identity mismatch, or a
/// member that is not running.
pub fn population_view(study: &StudyView, reports: &[PopulationReport]) -> Result<StudyView> {
    let Some(first) = reports.first() else {
        return Err(Error::Scheduler(
            "a population report batch must contain at least one member".into(),
        ));
    };
    let step = first.step;
    let arity = study.directions().len();
    if arity == 0 {
        return Err(Error::Scheduler(
            "population reports require at least one objective".into(),
        ));
    }
    let mut ids = BTreeSet::new();
    let mut view = study.clone();
    for report in reports {
        if report.step != step {
            return Err(Error::Scheduler(
                "all population reports must use the same resource step".into(),
            ));
        }
        if report.values.len() != arity {
            return Err(Error::Scheduler(format!(
                "population report for trial {} has {} value(s), expected {arity}",
                report.trial.id,
                report.values.len()
            )));
        }
        if !ids.insert(report.trial.id) {
            return Err(Error::Conflict(format!(
                "population report batch repeats trial {}",
                report.trial.id
            )));
        }
        // By number first, the view's index; the id scan only runs when that
        // misses, so a mismatched identity keeps its exact error.
        let Some(existing) = view
            .get(report.trial.number)
            .filter(|trial| trial.id == report.trial.id)
            .or_else(|| view.all().find(|trial| trial.id == report.trial.id))
            .cloned()
        else {
            return Err(Error::NotFound(format!(
                "population member trial {} is absent from the study view",
                report.trial.id
            )));
        };
        if existing.number != report.trial.number || existing.study != view.study() {
            return Err(Error::Conflict(format!(
                "population report identity does not match trial {}",
                report.trial.id
            )));
        }
        if existing.state != TrialState::Running {
            return Err(Error::Conflict(format!(
                "population member trial {} is {:?}, not running",
                report.trial.id, existing.state
            )));
        }
        let mut updated = existing;
        updated
            .intermediates
            .retain(|(reported_step, _)| *reported_step != step);
        updated.intermediates.push((step, report.values.clone()));
        view.upsert(updated);
    }
    Ok(view)
}

/// Scheduler state as the framework persists it.
///
/// See [`SamplerState`](crate::sampler::SamplerState) — same idea, different
/// [`Scope`](crate::storage::Scope).
pub type SchedulerState = StateBlob;

/// Scheduler behavior that the scripted CLI can reconstruct exactly in a new
/// process.
///
/// The marker is deliberately narrow. `Unsupported` covers pruning, stateful,
/// custom, and legacy-ambiguous schedulers; the CLI must never substitute a
/// [`NopScheduler`] for any of those cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptedSchedulerCapability {
    /// The scheduler is exactly [`NopScheduler`].
    Nop,
    /// The scheduler cannot be reconstructed by scripted `ask`/`tell`.
    Unsupported,
}

/// What should happen to a trial that just reported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Decision {
    /// Keep going.
    Continue,
    /// Stop now. The trial's last intermediate value becomes its objective
    /// value ([`FrozenTrial::objective_value`]).
    Prune,
    /// Suspend, keeping the checkpoint. The trial may be resumed later via
    /// [`Command::ResumeTrial`].
    ///
    /// Executed by the study loop, which transitions the
    /// trial to [`TrialState::Paused`] — a
    /// resumable, non-terminal state that keeps the trial's checkpoint
    /// reference — instead of completing, pruning or failing it.
    Pause,
    /// Start a child of `parent` with mutated parameters — PBT's
    /// exploit-and-explore step.
    ///
    /// Executed by the study loop. A fork does **not** stop the
    /// trial that reported it (see [`stops_the_trial`](Decision::stops_the_trial)):
    /// the study loop materializes a *new* trial whose
    /// [`TrialTemplate`](crate::trial::TrialTemplate) carries the parent
    /// reference and whose parameters are the parent's with `mutation` applied,
    /// and the child starts from the parent's checkpoint reference. Only
    /// **scalar** perturbations are allowed in `mutation` — a shape/categorical
    /// parameter is resume-blocked because the parent checkpoint would not
    /// load — and one that is not is refused loudly.
    Fork {
        /// The trial to copy the checkpoint from.
        parent: TrialId,
        /// Parameters that differ from the parent's.
        mutation: Assignment,
    },
    /// Start a child of `parent` that restarts rather than continues — the
    /// fresh or shrink-and-perturb variant of [`Fork`](Decision::Fork).
    ///
    /// Executed by the study loop exactly like a fork, and like a fork it does
    /// not stop the reporting trial. The child's parameters are the parent's
    /// with `mutation` applied, and its
    /// [`TrialCtx::restart`](crate::objective::TrialCtx::restart) carries `mode`
    /// and a restart seed derived from the study seed and the child's number.
    /// A [`RestartMode::Fresh`] child gets no parent checkpoint and records the
    /// donor only in its lineage, so `mutation` may change any parameter; a
    /// [`RestartMode::ShrinkPerturb`] child starts from the donor's checkpoint
    /// like a fork, so only scalar perturbations are allowed.
    Restart {
        /// The donor trial whose configuration (and, for
        /// [`RestartMode::ShrinkPerturb`], checkpoint) the child starts from.
        parent: TrialId,
        /// Parameters that differ from the donor's.
        mutation: Assignment,
        /// How the child restarts.
        mode: RestartMode,
    },
}

impl Decision {
    /// `true` if the trial should stop making progress right now.
    #[must_use]
    pub const fn stops_the_trial(&self) -> bool {
        matches!(self, Self::Prune | Self::Pause)
    }
}

/// How a [`Decision::Restart`] child begins.
///
/// atune never touches learner state: the mode travels to the objective
/// through [`TrialCtx::restart`](crate::objective::TrialCtx::restart) (and, for a
/// subprocess trial, the `ATUNE_RESTART_*` environment variables), and the
/// objective applies it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestartMode {
    /// Re-initialize from scratch with the donor's (mutated) configuration and
    /// no checkpoint.
    Fresh,
    /// Load the donor's checkpoint, then shrink its weights toward zero by
    /// `shrink` and add noise of scale `noise` (Ash & Adams' shrink-and-perturb).
    ShrinkPerturb {
        /// The multiplicative factor applied to the inherited weights, in
        /// `(0, 1]`.
        shrink: f64,
        /// The scale of the added noise; finite and non-negative.
        noise: f64,
    },
}

impl RestartMode {
    /// A validated [`RestartMode::ShrinkPerturb`].
    ///
    /// # Errors
    ///
    /// As [`validate`](RestartMode::validate).
    pub fn shrink_perturb(shrink: f64, noise: f64) -> Result<Self> {
        let mode = Self::ShrinkPerturb { shrink, noise };
        mode.validate()?;
        Ok(mode)
    }

    /// Checks the mode's parameters.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`] if `shrink` is not in `(0, 1]` or `noise` is not
    /// finite and non-negative.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Fresh => Ok(()),
            Self::ShrinkPerturb { shrink, noise } => {
                if !(shrink > 0.0 && shrink <= 1.0) {
                    return Err(Error::Scheduler(format!(
                        "a shrink-and-perturb restart needs shrink in (0, 1], got {shrink}"
                    )));
                }
                if !(noise.is_finite() && noise >= 0.0) {
                    return Err(Error::Scheduler(format!(
                        "a shrink-and-perturb restart needs finite, non-negative noise, got \
                         {noise}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// `true` for a mode whose child starts from the donor's checkpoint.
    #[must_use]
    pub const fn inherits_checkpoint(&self) -> bool {
        matches!(self, Self::ShrinkPerturb { .. })
    }

    /// The mode's stable name: `"fresh"` or `"shrink_perturb"`.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::ShrinkPerturb { .. } => "shrink_perturb",
        }
    }
}

/// Something a scheduler asks the study loop to do.
///
/// Kept intentionally small: a command must be something the loop can
/// honestly execute or honestly ignore. Population operations grow this enum
/// only when there is a scheduler that emits them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Command {
    /// Put a paused trial back into the pool of work.
    ResumeTrial(TrialId),
}

/// How a scheduler composes with a multi-seed trial fan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanReportMode {
    /// Accept one deterministic aggregate after every replicate reported the
    /// same resource step.
    AlignedAggregate,
    /// Fan reports have no defined semantics for this scheduler.
    Unsupported,
}

/// Whether a scheduler can consume a population boundary in one call.
///
/// This is separate from [`FanReportMode`]: a fan combines replicates of one
/// logical trial, while a population batch contains reports from several
/// distinct trials. The default fails closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopulationReportMode {
    /// The scheduler accepts one report from each member in a shared batch.
    Batched,
    /// Population batches have no defined semantics for this scheduler.
    Unsupported,
}

/// One member's report at a population boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopulationReport {
    /// Deterministic identity and scheduler seed for the reporting trial.
    pub trial: TrialMeta,
    /// Resource step shared by every member in a batch.
    pub step: u64,
    /// The objective vector reported at `step`.
    pub values: Vec<f64>,
}

impl PopulationReport {
    /// Builds one member report.
    #[must_use]
    pub const fn new(trial: TrialMeta, step: u64, values: Vec<f64>) -> Self {
        Self {
            trial,
            step,
            values,
        }
    }
}

/// The scheduler's response for one population member.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopulationDecision {
    /// Member whose report produced this response.
    pub trial: TrialId,
    /// Continue, or the exploit/explore fork to execute for this member.
    pub decision: Decision,
}

/// Decides the fate of running trials.
///
/// Object-safe and `Send + Sync`: the study holds `Arc<dyn Scheduler>` and
/// calls it from every worker.
pub trait Scheduler: Send + Sync {
    /// Declares whether scripted `ask`/`tell` can recreate this scheduler.
    ///
    /// External and custom schedulers fail closed by default. A scheduler may
    /// opt into the narrow `Nop` marker only when its behavior is exactly the
    /// built-in [`NopScheduler`]; the marker is persisted with the study at
    /// creation so a later CLI process can validate it before loading work.
    fn scripted_capability(&self) -> ScriptedSchedulerCapability {
        ScriptedSchedulerCapability::Unsupported
    }

    /// Declares whether this scheduler accepts aligned aggregate fan reports.
    ///
    /// The default is fail-closed so an external scheduler cannot silently lose
    /// every report when a study's fan width is greater than one.
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::Unsupported
    }

    /// Declares whether this scheduler accepts one shared report batch from
    /// several population members. This is distinct from fanned replicate
    /// reports. The default is fail-closed.
    fn population_report_mode(&self) -> PopulationReportMode {
        PopulationReportMode::Unsupported
    }

    /// Decides all members at one population boundary from the same snapshot.
    ///
    /// Implementations must return one result per input report in input order.
    /// The default refuses the operation, so an external runner cannot silently
    /// substitute per-member decisions for a batched population decision.
    ///
    /// # Errors
    ///
    /// Returns `Unsupported` by default. An opted-in scheduler may return its
    /// configuration or batch validation error without producing decisions.
    fn on_population_report(
        &self,
        study: &StudyView,
        reports: &[PopulationReport],
    ) -> Result<Vec<PopulationDecision>> {
        let _ = (study, reports);
        Err(Error::Unsupported(
            "scheduler does not support batched population reports".into(),
        ))
    }

    /// Called on every intermediate report.
    ///
    /// `values` is a slice: a multi-objective study reports every objective at
    /// every step, and a scheduler is entitled to look at all of them.
    /// `step` is in the study's declared
    /// [`ResourceUnit`](crate::study::ResourceUnit).
    ///
    /// Implementations must be cheap — this runs inside the objective's inner
    /// loop — and must not block on storage beyond the view they were handed.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`] on failure. The
    /// study loop treats an error as "no decision", not as a trial failure.
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision>;

    /// Called once a trial reaches a terminal state.
    ///
    /// The place where rung tables are updated and where a promotion decides
    /// to wake a paused trial (by returning
    /// [`Command::ResumeTrial`]). The default does nothing.
    ///
    /// This runs inside the study's finalization. It must not block on a
    /// [`Study::optimize`](crate::study::Study::optimize) of the same study
    /// (for example by joining the thread running it): that loop's `ask` is
    /// refused with backpressure until this returns, and it retries rather
    /// than fails, so neither ever finishes.
    ///
    /// # What is visible for a fanned trial
    ///
    /// For a study running a multi-seed [`SeedProtocol`](crate::seed_protocol),
    /// the `trial` handed here carries its **per-seed fan** in
    /// [`FrozenTrial::replicates`](crate::trial::FrozenTrial::replicates) — the
    /// study loop fills it before this call. So a scheduler can read the
    /// just-finished trial's per-seed samples (values and intermediates) at
    /// trial end, which is what a fan-aware decision needs. Two limits are
    /// deliberate and unchanged by this: the *other* trials reachable through
    /// `study` still have an **empty** `replicates` (the [`StudyView`] stays
    /// fan-agnostic so the sampler hot path pays nothing for fans), and
    /// per-replicate reports are captured and only **aligned aggregate** reports
    /// are sent to [`on_report`](Scheduler::on_report). A between-trials fan
    /// comparison (this trial's fan against an incumbent's) therefore still
    /// needs the incumbent's fan, read caller-side through
    /// [`Study::trial_fan`](crate::study::Study::trial_fan). For a single-seed
    /// study `replicates` is empty, exactly as before.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`] on failure.
    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let _ = (study, trial);
        Ok(Vec::new())
    }

    /// Paused trials worth waking on a **freed work slot**, in priority order.
    ///
    /// The slot-driven companion to [`on_trial_end`](Scheduler::on_trial_end)'s
    /// resume: the study loop consults this in [`ask`](crate::study::Study::ask)
    /// each time it is about to start fresh work, *before* creating a new trial.
    /// [`on_trial_end`](Scheduler::on_trial_end) only fires on a **terminal**
    /// completion, so a scheduler
    /// that pauses trials which no later completion ever thaws (freeze-thaw's
    /// exact regime — a slot is freed by a *pause*, not a finish) would otherwise
    /// strand its frozen winners: the paused pool is never drained. Returning the
    /// paused trial it would thaw here drains it on the next freed slot.
    ///
    /// A returned [`Command::ResumeTrial`] whose target is no longer
    /// [`Paused`](crate::trial::TrialState::Paused) — another worker won the wake
    /// under [`parallelism`](crate::study::StudyBuilder::parallelism) — is a safe
    /// no-op in the loop, so this may be called concurrently and need not
    /// re-check liveness itself.
    ///
    /// The default returns nothing, correct for every scheduler that never emits
    /// [`Decision::Pause`] ([`NopScheduler`], the pruners, [`Pbt`]): with no
    /// paused trials to drain there is nothing to wake on a freed slot, and the
    /// loop's fresh-trial path is unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`] on failure.
    fn resume_candidates(&self, study: &StudyView) -> Result<Vec<Command>> {
        let _ = study;
        Ok(Vec::new())
    }

    /// The scheduler's persistable state, if it has any.
    ///
    /// Written to [`Scope::Scheduler`](crate::storage::Scope). ASHA's rung
    /// tables live here as typed data — not as attribute-string hacks.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`] if the state
    /// cannot be serialized.
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }

    /// Restores a scheduler from a previously [persisted](Scheduler::state) blob.
    ///
    /// The framework calls this **once**, when a study is constructed or
    /// resumed, before any decision: it reads
    /// [`Scope::Scheduler`](crate::storage::Scope) and, if a blob is present,
    /// hands it here so a stateful scheduler (a PBT population it carries, a
    /// promotion ladder it must not recompute) continues from where the last
    /// handle left off. State lives behind interior mutability, so `&self`
    /// suffices.
    ///
    /// The default rejects a blob: stateless schedulers persist nothing, so a
    /// blob here belongs to a different scheduler or an incompatible prior
    /// implementation. Silently accepting it would make an algorithm switch
    /// look like a successful resume. Built-in stateless schedulers
    /// ([`NopScheduler`], [`MedianPruner`], [`AshaPruner`], [`HyperbandPruner`],
    /// [`Patient`], [`WilcoxonPruner`]) recompute their decisions from the
    /// [`StudyView`] and are unaffected when no blob is present.
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] if the default restore receives a blob;
    /// [`Error::Scheduler`] if an overriding implementation cannot decode it.
    fn restore_state(&self, blob: &SchedulerState) -> Result<()> {
        Err(Error::Incompatible {
            param: "scheduler state".into(),
            reason: format!(
                "stateless scheduler cannot restore `{}` v{}",
                blob.kind, blob.version
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AshaPruner, Command, Decision, FanReportMode, FreezeThaw, HyperbandPruner, MedianPruner,
        NopScheduler, Patient, Pbt, PopulationReport, PopulationReportMode, RestartMode, Scheduler,
        WilcoxonPruner,
    };
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId};
    use crate::space::Assignment;
    use crate::study::StudyView;
    use crate::trial::TrialMeta;

    /// Proves the seam is implementable with only `on_report`.
    #[derive(Debug)]
    struct AlwaysContinue;

    impl Scheduler for AlwaysContinue {
        fn on_report(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _step: u64,
            _values: &[f64],
        ) -> Result<Decision> {
            Ok(Decision::Continue)
        }
    }

    #[test]
    fn population_view_finds_members_by_number_and_keeps_identity_errors() {
        use crate::id::TrialNumber;
        use crate::trial::{FrozenTrial, TrialState};
        let study = StudyId::new(0);
        let mut view = StudyView::new(study, vec![crate::study::Direction::Minimize], None);
        for n in 0..3_u64 {
            let mut trial = FrozenTrial::new(TrialId::new(10 + n), TrialNumber::new(n), study, 0);
            trial.state = TrialState::Running;
            view.upsert(trial);
        }
        let report = |id, number| {
            PopulationReport::new(
                TrialMeta::new(TrialId::new(id), TrialNumber::new(number), 0),
                4,
                vec![0.5],
            )
        };

        let merged = super::population_view(&view, &[report(11, 1)]).unwrap();
        assert_eq!(
            merged.get(TrialNumber::new(1)).unwrap().intermediates,
            vec![(4, vec![0.5])]
        );
        // A known id under another member's number is an identity conflict.
        assert!(matches!(
            super::population_view(&view, &[report(11, 2)]),
            Err(Error::Conflict(message)) if message.contains("identity does not match")
        ));
        // An unknown id is absent, even when its number names a member.
        assert!(matches!(
            super::population_view(&view, &[report(99, 1)]),
            Err(Error::NotFound(message)) if message.contains("absent from the study view")
        ));
    }

    #[test]
    fn the_seam_is_object_safe_and_defaults_are_inert() {
        let scheduler: std::sync::Arc<dyn Scheduler> = std::sync::Arc::new(AlwaysContinue);
        assert_eq!(scheduler.fan_report_mode(), FanReportMode::Unsupported);
        assert_eq!(
            scheduler.population_report_mode(),
            PopulationReportMode::Unsupported
        );
        let view = StudyView::new(StudyId::new(0), vec![], None);
        let meta = TrialMeta::new(TrialId::new(1), crate::id::TrialNumber::new(0), 0);
        assert_eq!(
            scheduler.on_report(&view, &meta, 1, &[0.5, 0.25]).unwrap(),
            Decision::Continue
        );
        assert!(matches!(
            scheduler
                .on_population_report(&view, &[PopulationReport::new(meta, 1, vec![0.5, 0.25])]),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(
            scheduler
                .on_trial_end(
                    &view,
                    &super::FrozenTrial::new(
                        TrialId::new(1),
                        crate::id::TrialNumber::new(0),
                        StudyId::new(0),
                        0
                    )
                )
                .unwrap(),
            [] as [Command; 0]
        );
        assert!(scheduler.state().unwrap().is_none());
        // The default `resume_candidates` is inert: a scheduler that never pauses
        // offers no slot-driven resume, so the loop's fresh-trial path is
        // unchanged (ASHA/Median/Hyperband/PBT/Nop all inherit this).
        assert_eq!(
            scheduler.resume_candidates(&view).unwrap(),
            [] as [Command; 0]
        );
        // A stateless scheduler must not silently accept state from another
        // algorithm, which would make a scheduler switch look like a resume.
        assert!(matches!(
            scheduler.restore_state(&crate::storage::StateBlob::new(
                "another-scheduler",
                1,
                serde_json::json!({}),
            )),
            Err(Error::Incompatible { .. })
        ));
    }

    #[test]
    fn nop_scheduler_rejects_foreign_state() {
        let scheduler = NopScheduler::new();
        assert!(scheduler.state().unwrap().is_none());
        assert!(matches!(
            scheduler.restore_state(&crate::storage::StateBlob::new(
                "stateful-scheduler",
                1,
                serde_json::json!({ "generation": 3 }),
            )),
            Err(Error::Incompatible { .. })
        ));
    }

    #[test]
    fn every_core_builtin_declares_aligned_fan_reports() {
        let schedulers: Vec<Box<dyn Scheduler>> = vec![
            Box::new(NopScheduler::new()),
            Box::new(MedianPruner::new()),
            Box::new(AshaPruner::new(1, 9, 3).unwrap()),
            Box::new(HyperbandPruner::new(1, 9, 3).unwrap()),
            Box::new(WilcoxonPruner::new()),
            Box::new(Pbt::new(1).unwrap()),
            Box::new(FreezeThaw::new(1).unwrap()),
            Box::new(Patient::new(1, std::sync::Arc::new(NopScheduler::new()))),
        ];
        for scheduler in schedulers {
            assert_eq!(scheduler.fan_report_mode(), FanReportMode::AlignedAggregate);
        }
    }

    #[test]
    fn restart_modes_validate_their_parameters() {
        RestartMode::Fresh
            .validate()
            .expect("fresh restart mode is valid");
        assert!(!RestartMode::Fresh.inherits_checkpoint());
        let mode = RestartMode::shrink_perturb(1.0, 0.0).unwrap();
        assert!(mode.inherits_checkpoint());
        assert_eq!(mode.name(), "shrink_perturb");
        assert_eq!(RestartMode::Fresh.name(), "fresh");
        for (shrink, noise) in [
            (0.0, 0.1),
            (1.5, 0.1),
            (-0.1, 0.1),
            (f64::NAN, 0.1),
            (0.5, -0.1),
            (0.5, f64::INFINITY),
            (0.5, f64::NAN),
        ] {
            assert!(
                matches!(
                    RestartMode::shrink_perturb(shrink, noise),
                    Err(Error::Scheduler(_))
                ),
                "({shrink}, {noise}) must be rejected"
            );
        }
        assert_eq!(
            serde_json::to_string(&RestartMode::Fresh).unwrap(),
            "\"fresh\""
        );
        assert_eq!(
            serde_json::to_string(&mode).unwrap(),
            r#"{"shrink_perturb":{"shrink":1.0,"noise":0.0}}"#
        );
    }

    #[test]
    fn decisions_classify_correctly_and_round_trip() {
        assert!(!Decision::Continue.stops_the_trial());
        assert!(Decision::Prune.stops_the_trial());
        assert!(Decision::Pause.stops_the_trial());

        let fork = Decision::Fork {
            parent: TrialId::new(3),
            mutation: Assignment::new(),
        };
        assert!(!fork.stops_the_trial(), "a fork does not stop the parent");

        let restart = Decision::Restart {
            parent: TrialId::new(3),
            mutation: Assignment::new(),
            mode: RestartMode::shrink_perturb(0.4, 0.01).unwrap(),
        };
        assert!(
            !restart.stops_the_trial(),
            "a restart does not stop the parent"
        );

        for decision in [
            Decision::Continue,
            Decision::Prune,
            Decision::Pause,
            fork,
            restart,
        ] {
            let json = serde_json::to_string(&decision).unwrap();
            assert_eq!(serde_json::from_str::<Decision>(&json).unwrap(), decision);
        }
        let command = Command::ResumeTrial(TrialId::new(9));
        let json = serde_json::to_string(&command).unwrap();
        assert_eq!(serde_json::from_str::<Command>(&json).unwrap(), command);
    }
}
