use crate::error::{Error, Result};
use crate::id::TrialId;
use crate::space::Assignment;
use crate::storage::StateBlob;
use crate::study::StudyView;
use crate::trial::{FrozenTrial, TrialMeta};
use serde::{Deserialize, Serialize};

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
/// [`crate::scheduler::NopScheduler`] for any of those cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ScriptedSchedulerCapability {
    /// The scheduler is exactly [`crate::scheduler::NopScheduler`].
    Nop,
    /// The scheduler cannot be reconstructed by scripted `ask`/`tell`.
    Unsupported,
}

/// What should happen to a trial that just reported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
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
    /// trial to [`crate::trial::TrialState::Paused`] — a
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
    pub fn try_new_with_shrink_perturb(shrink: f64, noise: f64) -> Result<Self> {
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
#[non_exhaustive]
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
#[non_exhaustive]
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
#[non_exhaustive]
pub struct PopulationDecision {
    /// Member whose report produced this response.
    pub trial: TrialId,
    /// Continue, or the exploit/explore fork to execute for this member.
    pub decision: Decision,
}

impl PopulationDecision {
    /// Builds one member's scheduler response.
    #[must_use]
    pub const fn new(trial: TrialId, decision: Decision) -> Self {
        Self { trial, decision }
    }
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
    /// built-in [`crate::scheduler::NopScheduler`]; the marker is persisted with the study at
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
    /// This runs inside the study's finalization, so it must not wait on the
    /// study's workers: not on a
    /// [`Study::optimize`](crate::study::Study::optimize) of the same study
    /// (for example by joining the thread running it), whose `ask` is refused
    /// with backpressure until this returns and retries rather than fails,
    /// and not on a thread using one of the study's live
    /// [`TrialCtx`](crate::objective::TrialCtx) values, whose suggest and
    /// report calls wait until this returns. Either way neither ever finishes.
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
    /// [`Decision::Pause`] ([`crate::scheduler::NopScheduler`], the pruners, [`crate::scheduler::Pbt`]): with no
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
    /// ([`crate::scheduler::NopScheduler`], [`crate::scheduler::MedianPruner`], [`crate::scheduler::AshaPruner`], [`crate::scheduler::HyperbandPruner`],
    /// [`crate::scheduler::Patient`], [`crate::scheduler::WilcoxonPruner`]) recompute their decisions from the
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
