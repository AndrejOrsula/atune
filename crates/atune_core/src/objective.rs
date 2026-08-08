//! The objective seam: the user's code, and the handle it talks to.
//!
//! # Status
//!
//! Complete. [`TrialCtx`]'s signatures were frozen in so that samplers,
//! schedulers and storage could be written against them; slice filled the
//! bodies against the study loop. The plumbing a context needs lives in
//! [`study::runtime`](crate::study) and is deliberately not public, so it can
//! keep growing without touching the methods an objective calls.

use crate::attrs::validate_user_attr_key;
use crate::checkpoint::{CHECKPOINT_STATE, TrialCheckpoints};
use crate::error::{Error, Result};
use crate::pareto::constraint::{CONSTRAINT_STATE, TrialConstraints};
use crate::scheduler::Decision;
use crate::seed::{Stream, seed_for};
use crate::space::{Assignment, Distribution, ParamValue, Scale};
use crate::storage::trial_state::TrialStateSpec;
use crate::storage::{FencedMutation, Scope, StateBlob};
use crate::study::Budget;
use crate::study::runtime::{FanContext, ForkRequest, TrialRuntime, sole_value};
use crate::trial::TrialMeta;
use core::ops::RangeInclusive;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// What an objective returns: one value per study direction.
///
/// Multi-objective from day one — a single-objective study simply has one
/// value.
///
/// ```
/// use atune_core::objective::Outcome;
///
/// let single: Outcome = 0.25.into();
/// assert_eq!(single.values(), [0.25]);
///
/// let multi: Outcome = vec![0.25, 10.0].into();
/// assert_eq!(multi.len(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Outcome {
    values: Vec<f64>,
}

impl Outcome {
    /// Wraps objective values.
    #[must_use]
    pub const fn new(values: Vec<f64>) -> Self {
        Self { values }
    }

    /// The values, in the study's direction order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Consumes the outcome, yielding its values.
    #[must_use]
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }

    /// How many objectives were reported.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` if no value was reported at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl From<f64> for Outcome {
    fn from(value: f64) -> Self {
        Self::new(vec![value])
    }
}

impl From<Vec<f64>> for Outcome {
    fn from(values: Vec<f64>) -> Self {
        Self::new(values)
    }
}

impl From<&[f64]> for Outcome {
    fn from(values: &[f64]) -> Self {
        Self::new(values.to_vec())
    }
}

/// The user's code under evaluation.
///
/// `Send + Sync` because `optimize` may run trials on several threads; the
/// blanket implementation below covers closures, which is how most objectives
/// are written.
///
/// ```
/// use atune_core::error::Result;
/// use atune_core::objective::{Objective, Outcome, TrialCtx};
///
/// fn takes_an_objective(_: impl Objective) {}
///
/// takes_an_objective(|_ctx: &mut TrialCtx<'_>| -> Result<Outcome> { Ok(1.0.into()) });
/// ```
pub trait Objective: Send + Sync {
    /// Evaluates one trial.
    ///
    /// # Errors
    ///
    /// [`Error::TrialPruned`] — propagated from
    /// [`TrialCtx::should_stop`] with `?` — records the trial as pruned rather
    /// than failed. Any other error fails the trial, keeping the message in
    /// the trial record.
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome>;
}

impl<F> Objective for F
where
    F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
{
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        self(ctx)
    }
}

/// The handle an objective uses to talk to the study.
///
/// It carries the trial's identity and seeds, the suggest API (the
/// define-by-run path), intermediate reporting, the prune signal, and a view
/// of the budget.
///
/// # The sampling priority chain
///
/// Every `suggest_*` resolves a name through exactly one chain — the guide
/// summarises it under [what a trial's parameters actually
/// are](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/) — in this order:
///
/// 1. **replay** — a name already suggested in this trial returns the recorded
///    value after a compatibility check, and is never resampled;
/// 2. **enqueued/fixed** — a parameter fixed by the trial's
///    [`TrialTemplate`](crate::trial::TrialTemplate) wins over any sampler;
/// 3. **single-valued** — a support with one point is assigned, not sampled;
/// 4. **relative** — the joint sample the sampler drew at ask time, if it
///    covers the name **under exactly the distribution being asked for** and
///    the value lies in that support;
/// 5. **independent** — otherwise
///    [`Sampler::sample_independent`](crate::sampler::Sampler::sample_independent).
///
/// Step 4 deliberately demands an exact distribution match rather than mere
/// [compatibility](crate::space::Distribution::is_compatible_with): a draw made
/// under a *drifted* support is a different value, and for a define-by-run
/// study which support the inferred space carries depends on what had completed
/// when the trial was asked. Falling through to step 5 keeps the resolved value
/// a pure function of `(sampler seed, name, distribution)` — the [determinism
/// contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
/// — instead of a function of thread interleaving.
///
/// # Determinism
///
/// [`seed`](TrialCtx::seed) is the objective's supply of randomness. Use it —
/// `ctx.seed(Stream::Objective)` for the environment, `Stream::Replicate(k)`
/// for the *k*-th repetition of a multi-seed evaluation — rather than any
/// ambient entropy, and a trial becomes reproducible from `(study seed, trial
/// number)` alone.
pub struct TrialCtx<'a> {
    meta: TrialMeta,
    study_seed: u64,
    budget: &'a Budget,
    run: TrialRuntime<'a>,
}

impl core::fmt::Debug for TrialCtx<'_> {
    /// Shows the trial's identity and what it has resolved so far.
    ///
    /// The storage, sampler and scheduler handles are omitted: none of the
    /// three seams requires `Debug`, and a context is not the place to demand
    /// it.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TrialCtx")
            .field("meta", &self.meta)
            .field("budget", &self.budget)
            .field("params", &self.run.resolved)
            .field("attempt", &self.run.attempt)
            .field("pruned", &self.run.pruned)
            .finish_non_exhaustive()
    }
}

impl<'a> TrialCtx<'a> {
    /// Builds a context.
    ///
    /// **Crate-internal on purpose.** The study loop constructs contexts; user
    /// code receives one. Keeping it unexported is what let slice grow
    /// the parameter list (storage, sampler, scheduler and clock handles all
    /// arrive through [`TrialRuntime`]) without a breaking change — the frozen
    /// public contract is the *methods* below, which is what objectives
    /// actually call.
    #[must_use]
    pub(crate) const fn new(
        meta: TrialMeta,
        study_seed: u64,
        budget: &'a Budget,
        run: TrialRuntime<'a>,
    ) -> Self {
        Self {
            meta,
            study_seed,
            budget,
            run,
        }
    }

    /// Which retry attempt this trial is; `0` for a first attempt.
    pub(crate) const fn attempt(&self) -> u32 {
        self.run.attempt
    }

    /// The study that owns this operation.
    #[cfg(feature = "system")]
    pub(crate) const fn study_id(&self) -> crate::id::StudyId {
        self.run.study
    }

    /// The ownership fence carried by a live context.
    pub(crate) fn owner_token(&self) -> Result<crate::storage::TrialOwnerToken> {
        self.run.owner_token()
    }

    /// Returns live mutation authority, omitting it for held-out replay.
    #[cfg(feature = "system")]
    pub(crate) fn owner_token_if_live(&self) -> Result<Option<crate::storage::TrialOwnerToken>> {
        self.run.owner_token_if_live()
    }

    /// Returns the exact owner/epoch token for a durable scripted handoff.
    ///
    /// This is adapter plumbing, not an authorization bypass: every backend
    /// validates the token again on each lifecycle operation.
    #[doc(hidden)]
    pub fn handoff_token(&self) -> Result<crate::storage::TrialOwnerToken> {
        self.owner_token()
    }

    /// Applies one Study-owned mutation through this context's fence.
    pub(crate) fn fenced_mutate(&self, mutation: FencedMutation) -> Result<()> {
        self.run.fenced_mutate(mutation)
    }

    /// Prepares a replacement for one canonical trial side-resource.
    pub(crate) fn prepare_trial_state<T>(
        &self,
        spec: TrialStateSpec,
        value: &T,
    ) -> Result<(Scope, StateBlob)>
    where
        T: Serialize + DeserializeOwned,
    {
        spec.prepare_write(self.run.storage, self.run.study, self.meta.id, value)
    }

    /// Stops independent lease renewal after pause or terminal commit.
    pub(crate) fn stop_lease(&mut self) {
        self.run.stop_lease();
    }

    /// Persists one aligned fan aggregate and applies the scheduler's decision
    /// to the whole logical trial.
    pub(crate) fn report_fan_aggregate(&mut self, step: u64, values: &[f64]) -> Result<()> {
        self.run.fenced_mutate(FencedMutation::Report {
            step,
            values: values.to_vec(),
        })?;
        let decision = self
            .run
            .scheduler
            .on_report(&self.run.view, &self.meta, step, values)
            .unwrap_or(Decision::Continue);
        self.apply_scheduler_decision(decision)
    }

    /// Records the effect of one scheduler decision on this live context.
    fn apply_scheduler_decision(&mut self, decision: Decision) -> Result<()> {
        match decision {
            Decision::Continue => Ok(()),
            Decision::Prune => {
                self.run.pruned = true;
                Err(Error::TrialPruned)
            }
            Decision::Pause => {
                self.run.paused = true;
                Err(Error::TrialPaused)
            }
            Decision::Fork { parent, mutation } => {
                self.run.forks.push(ForkRequest { parent, mutation });
                Ok(())
            }
        }
    }

    /// `true` once a scheduler has answered
    /// [`Decision::Prune`] for this trial.
    ///
    /// The study loop consults this rather than trusting the objective's return
    /// value: `let _ = ctx.report(step, &[loss]);` discards the sentinel, and a
    /// trial whose fate the scheduler has already decided must not be recorded
    /// as `Complete` merely because the user's loop kept going. An out-of-tree
    /// driver (the `atune_py` bindings run their own ask/tell loop) must consult
    /// it for the same reason — a Python objective that catches `atune.Pruned`
    /// and returns a value has still been pruned.
    #[must_use]
    pub const fn is_pruned(&self) -> bool {
        self.run.pruned
    }

    /// `true` once a scheduler has answered
    /// [`Decision::Pause`] for this trial.
    ///
    /// Consulted by the study loop (and any out-of-tree driver such as the
    /// `atune_py` bindings) like [`is_pruned`](TrialCtx::is_pruned): the pause is
    /// authoritative whether or not the objective propagated the
    /// [`Error::TrialPaused`] sentinel.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.run.paused
    }

    /// Borrows buffered fork requests while terminal intent is being prepared.
    pub(crate) fn forks(&self) -> &[ForkRequest] {
        &self.run.forks
    }

    /// Returns the configuration this context can replay in full.
    ///
    /// `params()` intentionally exposes only values the objective has already
    /// resolved. Lifecycle recovery needs the stronger snapshot: ask-time
    /// fixed and relative values may already be durable even when the
    /// objective has not reached their `suggest` calls, while resolved values
    /// include independent samples taken later. The merge order mirrors the
    /// suggestion priority chain and is crate-private because it is recovery
    /// plumbing rather than a user-facing view.
    pub(crate) fn configuration_snapshot(&self) -> Assignment {
        let mut configuration = self.run.fixed.clone();
        configuration.merge_from(&self.run.relative);
        configuration.merge_from(&self.run.resolved);
        configuration
    }

    /// The trial's identity and precomputed sampler seed.
    #[must_use]
    pub const fn meta(&self) -> &TrialMeta {
        &self.meta
    }

    /// What this study is allowed to spend.
    ///
    /// RL objectives need it: a run that does not know its step budget cannot
    /// size its own schedule.
    #[must_use]
    pub const fn budget(&self) -> &Budget {
        self.budget
    }

    /// What this trial's `suggest_*` calls have resolved **so far**, by name.
    ///
    /// The objective's own view of its configuration mid-run — what a log line,
    /// a checkpoint directory name or a `Trial.params` binding reads. It grows as
    /// the objective suggests: a name it has not asked for yet is absent even
    /// when a template fixed the value, because until it is suggested no
    /// distribution has been attached to it and the trial has not decided it.
    /// Every entry is exactly what a repeat `suggest` of that name would replay
    /// (step 1 of the priority chain).
    #[must_use]
    pub const fn params(&self) -> &Assignment {
        &self.run.resolved
    }

    /// The distribution `name` was suggested under in this trial, or `None` if
    /// it has not been suggested.
    ///
    /// The companion of [`params`](TrialCtx::params), and not a convenience: a
    /// categorical's [`ParamValue::Cat`] is an *index* into the choice set of the
    /// distribution it was drawn from, so a reader that resolves a parameter back
    /// to a value needs both halves.
    #[must_use]
    pub fn distribution(&self, name: &str) -> Option<&Distribution> {
        self.run.recorded.get(name)
    }

    /// A seed for one of this trial's random streams.
    ///
    /// Equal to `seed_for(study_seed, trial_number, stream)` — a pure function
    /// of the trial *number*, so it does not depend on which worker ran the
    /// trial.
    #[must_use]
    pub const fn seed(&self, stream: Stream) -> u64 {
        seed_for(self.study_seed, self.meta.number.get(), stream)
    }

    /// The replicate index currently being evaluated, if this trial is one
    /// replicate of a multi-seed fan.
    ///
    /// `None` for an ordinary single-seed evaluation.
    #[must_use]
    pub fn replicate_index(&self) -> Option<u32> {
        self.run.fan.as_ref().map(|fan| fan.replicate)
    }

    /// The seed the objective should run its environment under.
    ///
    /// This is the accessor a multi-seed objective reads instead of
    /// `seed(Stream::Objective)`: when the study loop is driving a
    /// [`SeedProtocol`](crate::seed_protocol::SeedProtocol) fan it returns the
    /// **replicate's** seed — common across trials under
    /// [`Pairing::Paired`](crate::seed_protocol::Pairing::Paired), which is the
    /// common-random-numbers variance reduction — so trial *i* and trial
    /// *i + 1* evaluate their replicate *j* under identical randomness. Outside a
    /// fan it is exactly `seed(Stream::Objective)`, so an objective written for
    /// multi-seed still works in a single-seed study.
    #[must_use]
    pub fn replicate_seed(&self) -> u64 {
        match self.run.fan.as_ref() {
            Some(fan) => fan.seed,
            None => self.seed(Stream::Objective),
        }
    }

    /// The checkpoint reference this trial should start from, if any.
    ///
    /// `Some` in exactly two cases, both resolved by the study loop at ask
    /// time (see [population-based training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)):
    ///
    /// - a **forked** child — the reference is the *parent's* latest checkpoint,
    ///   so the child continues the parent's run (PBT exploit);
    /// - a **resumed** trial — the reference is the trial's *own* latest
    ///   checkpoint, recorded before it was paused.
    ///
    /// `None` for an ordinary trial. It is an opaque reference — a run-directory
    /// path, an artifact id — that atune never reads
    /// ([`record_checkpoint`](TrialCtx::record_checkpoint) wrote it); an
    /// objective (or the subprocess it launches) is what restores from it. For a
    /// [`Subprocess`](crate::exec::Subprocess) trial the same reference is handed
    /// to the child as the [`ENV_CHECKPOINT`](crate::exec::ENV_CHECKPOINT)
    /// environment variable.
    #[must_use]
    pub fn parent_checkpoint(&self) -> Option<&str> {
        self.run.parent_checkpoint.as_deref()
    }

    /// The resource **step** the [`parent_checkpoint`](TrialCtx::parent_checkpoint)
    /// was recorded at, if this trial starts from one.
    ///
    /// `Some(step)` in exactly the two cases
    /// [`parent_checkpoint`](TrialCtx::parent_checkpoint) is `Some` — a **forked**
    /// child (the parent's latest checkpoint step) or a **resumed** trial (its own
    /// latest checkpoint step) — and `None` for an ordinary trial, both resolved
    /// by the study loop at ask time from the very `(step, reference)` pair the
    /// checkpoint reference itself came from.
    ///
    /// An objective that reports intermediate values against a resource axis uses
    /// this to **continue** that axis across the boundary. A fork child inherits
    /// its parent's carried training, so its first report must land at
    /// `parent_step + its own progress` — not back at zero, where a
    /// successive-halving scheduler
    /// ([`Pbt`](crate::scheduler::Pbt)/[`AshaPruner`](crate::scheduler::AshaPruner))
    /// would rank it against a rung cohort it has already outgrown (the PBT
    /// depth contract). An ordinary trial reads `None` and reports from zero,
    /// exactly as before.
    #[must_use]
    pub fn parent_step(&self) -> Option<u64> {
        self.run.parent_step
    }

    /// Inserts or replaces one JSON user attribute on this trial.
    ///
    /// Keys beginning with `atune:` are reserved for generated
    /// interoperability metadata. Like other live-trial writes, this is
    /// ownership-fenced and becomes visible in the next storage sync.
    /// Read-only held-out replay leaves the finished source trial unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] for a reserved key; otherwise any lifecycle/storage
    /// error from the fenced mutation.
    pub fn set_user_attr(
        &mut self,
        key: impl Into<String>,
        value: impl Into<serde_json::Value>,
    ) -> Result<()> {
        let key = key.into();
        validate_user_attr_key(&key)?;
        if self.run.trial_is_immutable() {
            return Ok(());
        }
        self.run.fenced_mutate(FencedMutation::SetUserAttr {
            key,
            value: value.into(),
        })
    }

    /// Records a checkpoint **reference** for this trial at `step`.
    ///
    /// atune stores the reference and never reads its bytes: `reference` is
    /// whatever the objective
    /// wrote — a run-directory path, an artifact id — and the framework only
    /// hands it back to a later [`Fork`](crate::scheduler::Decision::Fork) or
    /// [`resume`](crate::scheduler::Command::ResumeTrial) of the trial, through
    /// [`parent_checkpoint`](TrialCtx::parent_checkpoint). Recording a reference
    /// at a `step` already present replaces it; the most advanced one is what a
    /// fork or resume starts from.
    ///
    /// It is kept as typed state
    /// ([`Scope::Named`], keyed by the trial), so
    /// it survives a resume and is readable through
    /// [`Study::trial_checkpoints`](crate::study::Study::trial_checkpoints). A
    /// study that never calls this writes no checkpoint state.
    ///
    /// # It is a no-op on a read-only replay
    ///
    /// Like [`record_constraints`](TrialCtx::record_constraints), and for the
    /// same reason: the held-out re-evaluation stage
    /// ([`Study::reevaluate`](crate::study::Study::reevaluate)) replays a
    /// **finished** trial's configuration under the test seeds, and a finished
    /// trial is immutable. A reference recorded there would replace the trial's
    /// most advanced tune-stage checkpoint, so a later
    /// [`Fork`](crate::scheduler::Decision::Fork) of that trial would resume from
    /// a *test-seed* run. A **resumed** trial is not affected — it is live, and
    /// records normally.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the reference cannot be written or an existing one
    /// cannot be decoded.
    pub fn record_checkpoint(&mut self, step: u64, reference: impl Into<String>) -> Result<()> {
        if self.run.trial_is_immutable() {
            return Ok(());
        }
        let mut checkpoints = CHECKPOINT_STATE
            .read(self.run.storage, self.run.study, self.meta.id)?
            .unwrap_or_else(TrialCheckpoints::default);
        checkpoints.record(step, reference);
        let (scope, blob) = CHECKPOINT_STATE.prepare_write(
            self.run.storage,
            self.run.study,
            self.meta.id,
            &checkpoints,
        )?;
        self.run
            .fenced_mutate(FencedMutation::PutState { scope, blob })
    }

    /// Records this trial's **constraint values** — the feasibility-first
    /// side-channel described under
    /// [Constraints](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/).
    ///
    /// **`≤ 0` is satisfied, `> 0` is violated** (Optuna's convention, so a
    /// constraint function ported from there keeps its sign). The magnitude
    /// matters: it is what ranks two infeasible configurations against each
    /// other, driving an infeasible population back toward the feasible region
    /// rather than leaving it to drift.
    ///
    /// A multi-objective sampler ([`Nsga2`](crate::sampler::Nsga2)) then ranks by
    /// [`constrained_dominates`](crate::pareto::constrained_dominates) — a
    /// feasible solution beats an infeasible one whatever their objectives say —
    /// and
    /// [`Study::pareto_front`](crate::study::Study::pareto_front) reports the
    /// **feasible** front. A study whose trials never call this is ranked by
    /// plain Pareto dominance and writes no constraint state at all.
    ///
    /// The values are kept as **typed state**
    /// ([`Scope::Named`], keyed by the trial —
    /// never an extra objective column and never a new storage operation, see
    /// [`pareto::constraint`](crate::pareto::constraint)), so they survive a
    /// resume, are readable through
    /// [`Study::trial_constraints`](crate::study::Study::trial_constraints), and
    /// reach the sampler through
    /// [`FrozenTrial::constraints`](crate::trial::FrozenTrial::constraints).
    /// Calling it twice **within one evaluation** replaces the previous values.
    ///
    /// # A multi-seed fan records one vector per replicate
    ///
    /// Under a [`SeedProtocol`](crate::seed_protocol::SeedProtocol) fan the
    /// objective runs `k` times for one trial, so this is called once per
    /// replicate and the calls do **not** overwrite each other. Each replicate's
    /// vector is kept on its
    /// [`ReplicateResult::constraints`](crate::seed_protocol::ReplicateResult::constraints)
    /// — exactly where its per-seed objective values are kept — and the trial
    /// carries their componentwise **worst**
    /// ([`worst_constraints`](crate::pareto::worst_constraints)), because a
    /// configuration counts as feasible only if it is feasible under **every**
    /// seed. A configuration that satisfies its constraints on two replicates and
    /// violates them on the third is therefore ranked infeasible, which is the
    /// conservative reading and the only one that makes the fan's aggregate
    /// objective trustworthy.
    ///
    /// # It is a no-op on a read-only replay
    ///
    /// [`Study::reevaluate`](crate::study::Study::reevaluate) replays a
    /// **finished** trial's fixed configuration under the held-out test seeds. A
    /// finished trial is immutable, so that
    /// context resolves parameters without writing them — and this method
    /// likewise records nothing and returns `Ok(())`. Its arguments are still
    /// validated, so a non-finite value is still an error wherever it is called.
    /// Without the gate the test stage would overwrite the trial's *tune-stage*
    /// constraints with the last test replicate's, silently changing which trials
    /// [`Study::pareto_front`](crate::study::Study::pareto_front) reports.
    ///
    /// A **resumed** trial is deliberately *not* covered: it is live rather than
    /// finished (only its parameters are settled), so it records its constraints
    /// exactly as any other running trial does.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] if any value is **non-finite**: a `NaN` constraint
    /// is a constraint that could not be evaluated, and a `±∞` one cannot
    /// survive the JSON state blob (it round-trips as `null`), so both are
    /// refused at the source rather than silently changing meaning later.
    /// [`Error::Storage`] if the values cannot be written.
    ///
    /// ```
    /// # use atune_core::prelude::*;
    /// # use atune_core::study::{Budget, Study};
    /// # use std::sync::Arc;
    /// # let study = Study::builder()
    /// #     .clock(Arc::new(ManualClock::new(0)))
    /// #     .budget(Budget::trials(1))
    /// #     .create(StudyConfig::new("constrained"))?;
    /// study.optimize(|ctx| {
    ///     let x = ctx.suggest_f64("x", 0.0..=10.0, Scale::Linear)?;
    ///     // "x must be at most 4": satisfied while x - 4 <= 0.
    ///     ctx.record_constraints(&[x - 4.0])?;
    ///     Ok(x.into())
    /// })?;
    /// # Ok::<(), atune_core::Error>(())
    /// ```
    pub fn record_constraints(&mut self, values: &[f64]) -> Result<()> {
        if let Some(bad) = values.iter().find(|value| !value.is_finite()) {
            return Err(Error::OutOfRange {
                param: "constraints".into(),
                detail: format!(
                    "a constraint value must be finite, got {bad}: a NaN is a constraint that \
                     could not be evaluated and an infinity cannot survive the state blob"
                ),
            });
        }
        // A replay of a finished trial must not touch it — the same rule
        // `suggest` follows for parameters, applied to the side-table this
        // method writes.
        if self.run.trial_is_immutable() {
            return Ok(());
        }
        // Inside a fan the values belong to *this replicate*, not to the shared
        // trial: the study loop drains them per replicate and stores their
        // componentwise worst as the trial's own vector.
        if let Some(fan) = self.run.fan.as_mut() {
            fan.constraints = Some(values.to_vec());
            return Ok(());
        }
        let arity = u32::try_from(values.len()).map_err(|_| Error::OutOfRange {
            param: "constraints".into(),
            detail: "constraint vector has more than u32::MAX dimensions".into(),
        })?;
        let constraints = TrialConstraints::new(values.to_vec());
        let (scope, blob) = CONSTRAINT_STATE.prepare_write(
            self.run.storage,
            self.run.study,
            self.meta.id,
            &constraints,
        )?;
        self.run
            .fenced_mutate(FencedMutation::PutConstraints { scope, blob, arity })?;
        Ok(())
    }

    /// Begins a replicate: routes the objective's seed and captured reports to
    /// this replicate. Study-loop internal.
    pub(crate) fn begin_replicate(&mut self, replicate: u32, seed: u64) {
        self.run.fan = Some(FanContext {
            replicate,
            seed,
            captured: Vec::new(),
            constraints: None,
        });
        // A replicate is a fresh evaluation: it must not inherit a prior
        // replicate's prune signal.
        self.run.pruned = false;
    }

    /// Ends a replicate, taking whatever it reported. Study-loop internal.
    pub(crate) fn take_replicate_capture(&mut self) -> Vec<(u64, Vec<f64>)> {
        self.run
            .fan
            .as_mut()
            .map(|fan| core::mem::take(&mut fan.captured))
            .unwrap_or_default()
    }

    /// Takes the constraint values this replicate recorded, if any.
    /// Study-loop internal.
    pub(crate) fn take_replicate_constraints(&mut self) -> Option<Vec<f64>> {
        self.run.fan.as_mut().and_then(|fan| fan.constraints.take())
    }

    /// Suggests a float in `range`.
    ///
    /// The first call for a name samples and persists the value; a repeat call
    /// replays the stored value after a [compatibility
    /// check](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the range is malformed (see
    /// [`Distribution::new_float`]); [`Error::Incompatible`] if the name was
    /// already used with an incompatible distribution;
    /// [`Error::TrialPruned`] if the trial was pruned meanwhile.
    pub fn suggest_f64(
        &mut self,
        name: &str,
        range: RangeInclusive<f64>,
        scale: Scale,
    ) -> Result<f64> {
        let dist = Distribution::new_float(*range.start(), *range.end(), scale.is_log(), None)?;
        let value = self.suggest(name, &dist)?;
        value
            .as_f64()
            .ok_or_else(|| wrong_kind(name, "float", value))
    }

    /// Suggests an integer in `range`.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64).
    pub fn suggest_int(
        &mut self,
        name: &str,
        range: RangeInclusive<i64>,
        scale: Scale,
    ) -> Result<i64> {
        let dist = Distribution::new_int(*range.start(), *range.end(), scale.is_log(), 1)?;
        let value = self.suggest(name, &dist)?;
        value
            .as_i64()
            .ok_or_else(|| wrong_kind(name, "integer", value))
    }

    /// Suggests one of `choices`, returning its index.
    ///
    /// The index refers to `choices` as given; the labels are persisted with
    /// the trial, so a later run that passes a *different* choice set is
    /// rejected rather than silently reinterpreted.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64), plus
    /// [`Error::InvalidSpace`] if `choices` is empty or contains duplicates.
    pub fn suggest_cat(&mut self, name: &str, choices: &[&str]) -> Result<usize> {
        let dist = Distribution::cat_labels(choices.iter().copied())?;
        let value = self.suggest(name, &dist)?;
        let index = value
            .as_cat()
            .ok_or_else(|| wrong_kind(name, "categorical", value))?;
        // `usize` is at least 32 bits on every target this crate supports, so
        // the conversion is infallible in practice; it is still checked rather
        // than cast, because a lossy index would silently pick another choice.
        usize::try_from(index).map_err(|_| Error::OutOfRange {
            param: name.to_owned(),
            detail: format!("choice index {index} does not fit in a usize"),
        })
    }

    /// Suggests a boolean.
    ///
    /// # Errors
    ///
    /// As [`suggest_f64`](TrialCtx::suggest_f64).
    pub fn suggest_bool(&mut self, name: &str) -> Result<bool> {
        let value = self.suggest(name, &Distribution::boolean())?;
        value
            .as_bool()
            .ok_or_else(|| wrong_kind(name, "boolean", value))
    }

    /// Suggests a value from an explicit distribution.
    ///
    /// The primitive the typed helpers above are written in terms of; also the
    /// path a generated `impl Space` takes. It walks the priority chain
    /// documented on [`TrialCtx`] and persists whatever it resolves, so that
    /// the trial record always explains itself.
    ///
    /// The returned value always satisfies
    /// [`Distribution::contains`] for `dist` — with one documented exception:
    /// a **repeat** suggest replays exactly what was recorded, even if `dist`
    /// has meanwhile narrowed around it (Optuna's rule; the recorded value is
    /// the truth about what was evaluated).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `dist` is malformed;
    /// [`Error::Incompatible`] if the name was already recorded — in this trial
    /// or, through storage's study-wide gate, in an earlier one — with an
    /// incompatible distribution;
    /// [`Error::OutOfRange`] if an enqueued fixed value does not lie in
    /// `dist`; [`Error::Sampler`] if the sampler answers outside the support;
    /// [`Error::TrialPruned`] if the trial has already been pruned;
    /// [`Error::Storage`] on a backend fault.
    pub fn suggest(&mut self, name: &str, dist: &Distribution) -> Result<ParamValue> {
        dist.validate()?;
        if self.run.pruned {
            return Err(Error::TrialPruned);
        }

        // 1. Replay. A name suggested twice in one trial keeps its value; only
        //    the compatibility of the two distributions is checked.
        if let Some(previous) = self.run.recorded.get(name) {
            if !previous.is_compatible_with(dist) {
                return Err(Error::Incompatible {
                    param: name.to_owned(),
                    reason: format!("suggested as {previous:?}, then as {dist:?}"),
                });
            }
            if let Some(value) = self.run.resolved.get(name) {
                return Ok(*value);
            }
        }

        let (value, already_persisted) = self.resolve(name, dist)?;
        // The re-evaluation stage replays a finished trial's fixed configuration
        // and must not write to that immutable record, so a read-only context
        // resolves the value without persisting it.
        if !already_persisted && !self.run.params_are_settled() {
            self.run.fenced_mutate(FencedMutation::WriteParams(vec![(
                name.to_owned(),
                dist.clone(),
                value,
            )]))?;
        }
        self.run.resolved.insert(name, value);
        self.run.recorded.insert(name.to_owned(), dist.clone());
        Ok(value)
    }

    /// Steps 2–5 of the priority chain.
    ///
    /// Returns the value and whether the ask-time batch write already
    /// persisted it under exactly this distribution — which is what keeps a
    /// declared-space study at **one** parameter write per trial instead of
    /// one per suggest.
    fn resolve(&self, name: &str, dist: &Distribution) -> Result<(ParamValue, bool)> {
        // 2. An enqueued (or forked, or retried) fixed parameter outranks
        //    every sampler. It is persisted by the caller with the
        //    distribution the objective just supplied, which is also what
        //    range-checks it.
        if let Some(fixed) = self.run.fixed.get(name) {
            return Ok((*fixed, false));
        }

        // 3. A single-valued support is assigned, never sampled.
        if dist.is_single_valued() {
            let value = sole_value(dist)?;
            let persisted = self.run.space.distribution(name) == Some(dist)
                && self.run.relative.get(name) == Some(&value);
            return Ok((value, persisted));
        }

        // 4. The joint sample drawn at ask time.
        if let Some(value) = self.run.relative.get(name)
            && let Some(declared) = self.run.space.distribution(name)
        {
            if !declared.is_compatible_with(dist) {
                return Err(Error::Incompatible {
                    param: name.to_owned(),
                    reason: format!("the relative space declares {declared:?}, suggested {dist:?}"),
                });
            }
            // The joint draw is accepted only if it was made under **exactly**
            // the distribution the objective is now asking for.
            //
            // Compatibility is not enough, and this is the determinism-critical
            // line of the whole chain. A relative draw is
            // `from_unit(u)` of the *declared* support; the same `u` through a
            // different support is a different value, so accepting a merely
            // compatible draw (numeric bound drift is compatible) would make
            // the returned value a function of which distribution the inferred
            // space happened to carry. For a define-by-run study that space is
            // the intersection of the **completed** trials, which under
            // `parallelism(n)` is empty for the first `n` trials and populated
            // afterwards — so the value of trial `n` would depend on thread
            // interleaving, breaking the determinism contract
            //
            // Everything else falls through to step 5, which is keyed on
            // `(sampler seed, name, dist)` and is therefore a pure function of
            // inputs the trial number determines. For `Random` the two agree
            // whenever `declared == dist`, so a declared-space study still
            // costs exactly one parameter write.
            if declared == dist && dist.contains(value) {
                return Ok((*value, true));
            }
        }

        // 5. Anything the relative space did not cover.
        let value = self
            .run
            .sampler
            .sample_independent(&self.run.view, &self.meta, name, dist)?;
        if !dist.contains(&value) {
            return Err(Error::Sampler(format!(
                "sampled {value:?} for `{name}`, which is outside {dist:?}"
            )));
        }
        Ok((value, false))
    }

    /// Reports intermediate values at `step`.
    ///
    /// `step` counts the study's declared
    /// [`ResourceUnit`](crate::study::ResourceUnit). A live trial renews its
    /// lease independently of reporting; this call persists the report and
    /// gives the scheduler its decision point. Call
    /// [`should_stop`](TrialCtx::should_stop) right after to act on it — or
    /// simply propagate this call's own error, which carries the same signal.
    ///
    /// # What the scheduler's answer does
    ///
    /// | [`Decision`] | Effect |
    /// |---|---|
    /// | `Continue` | `Ok(())` |
    /// | `Prune` | the trial is marked pruned and [`Error::TrialPruned`] is returned |
    /// | `Pause` | the trial is marked paused and [`Error::TrialPaused`] is returned |
    /// | `Fork` | the fork is buffered for the study loop; `Ok(())` — a fork does not stop this trial |
    ///
    /// **`Pause` and `Fork` are executed by the study loop.** A `Pause` stops the
    /// trial and the study
    /// loop records it [`Paused`](crate::trial::TrialState::Paused) — a
    /// resumable, non-terminal state that keeps the trial's checkpoint
    /// reference. A `Fork` does **not** stop the reporting trial
    /// ([`Decision::Fork`] is PBT's
    /// exploit-and-explore, which spawns a *sibling*): it is recorded on the
    /// context and the study loop materializes a child trial from it once this
    /// trial ends. No built-in scheduler produces either
    /// ([`NopScheduler`](crate::scheduler::NopScheduler) and the pruners
    /// answer only `Continue`/`Prune`), so both fire only for a population
    /// scheduler.
    ///
    /// A scheduler that **fails** is treated as "no decision" and the trial
    /// continues, exactly as
    /// [`Scheduler::on_report`](crate::scheduler::Scheduler::on_report)
    /// specifies. The view it is handed is the ask-time snapshot: a report
    /// happens inside the objective's inner loop and must not cost a storage
    /// round trip.
    ///
    /// # Errors
    ///
    /// [`Error::TrialPruned`] if the scheduler pruned the trial;
    /// [`Error::TrialPaused`] if the scheduler paused the trial;
    /// [`Error::Conflict`] if the trial has already finished;
    /// [`Error::Storage`] on a backend fault.
    pub fn report(&mut self, step: u64, values: &[f64]) -> Result<()> {
        // Inside a multi-seed fan a report belongs to *this replicate*, not to
        // the shared trial: the trial's intermediate stream is a fan of `k`
        // runs, and writing `k` replicates' reports onto one trial (keyed by
        // step) would have them clobber each other. Capture per replicate
        // instead; the study loop stores them on the replicate's sub-result.
        // Once every replicate finishes, the loop verifies that their report
        // steps and arities align, aggregates each step deterministically, and
        // gives the scheduler one decision that applies to the whole fan.
        if let Some(fan) = self.run.fan.as_mut() {
            if let Some(slot) = fan.captured.iter_mut().find(|(seen, _)| *seen == step) {
                slot.1 = values.to_vec();
            } else {
                fan.captured.push((step, values.to_vec()));
            }
            return Ok(());
        }

        self.run.fenced_mutate(FencedMutation::Report {
            step,
            values: values.to_vec(),
        })?;

        // A scheduler that cannot reach a decision does not stop the trial:
        // "the study loop treats an error as *no decision*, not as a trial
        // failure" (`Scheduler::on_report`).
        let decision = self
            .run
            .scheduler
            .on_report(&self.run.view, &self.meta, step, values)
            .unwrap_or(Decision::Continue);

        self.apply_scheduler_decision(decision)
    }

    /// Asks whether the trial should stop.
    ///
    /// Returns `Ok(())` to continue and [`Error::TrialPruned`] to stop, so an
    /// objective can simply write `ctx.should_stop()?;` in its training loop
    /// and let `?` do the rest.
    ///
    /// ```no_run
    /// # use atune_core::error::Result;
    /// # use atune_core::objective::{Outcome, TrialCtx};
    /// fn train(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    ///     for step in 0..100_u32 {
    ///         let loss = 1.0 / f64::from(step + 1);
    ///         ctx.report(step.into(), &[loss])?;
    ///         ctx.should_stop()?; // returns `Error::TrialPruned` when pruned
    ///     }
    ///     Ok(0.0.into())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::TrialPruned`] if a scheduler decided to prune this trial;
    /// [`Error::TrialPaused`] if a scheduler decided to pause it.
    ///
    /// It answers from the decision [`report`](TrialCtx::report) already
    /// obtained rather than re-reading storage: the check sits in an inner
    /// training loop and must stay free. A trial pruned by *another* worker is
    /// therefore not observed here — no built-in scheduler prunes a trial it
    /// does not own, and the executor is what makes remote prunes real.
    pub fn should_stop(&mut self) -> Result<()> {
        if self.run.pruned {
            return Err(Error::TrialPruned);
        }
        if self.run.paused {
            return Err(Error::TrialPaused);
        }
        Ok(())
    }
}

/// The error for a stored value whose kind does not match the typed helper.
///
/// Unreachable through the public API — storage's compatibility gate refuses a
/// distribution-kind change for a name — but the helpers convert rather than
/// assume, because unchecked casts are avoided on library paths.
fn wrong_kind(name: &str, expected: &str, value: ParamValue) -> Error {
    Error::OutOfRange {
        param: name.to_owned(),
        detail: format!("expected a {expected} value, got {value:?}"),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{Objective, Outcome, TrialCtx};
    use crate::clock::ManualClock;
    use crate::error::Result;
    use crate::sampler::Random;
    use crate::seed::{Stream, seed_for};
    use crate::space::{Distribution, ParamSpec, SpaceSchema};
    use crate::study::{Budget, Study, StudyConfig};
    use std::sync::Arc;

    /// A study whose contexts are real: every method below is exercised
    /// against the loop that produces them, not against a hand-built stub.
    fn study(budget: Budget) -> Study {
        Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(budget)
            .create(StudyConfig::new("objective-tests").with_seed(42))
            .unwrap()
    }

    /// The context of trial number `n`.
    fn ctx_at(study: &Study, number: u64) -> TrialCtx<'_> {
        let mut ctx = study.ask().unwrap().unwrap();
        for _ in 0..number {
            ctx = study.ask().unwrap().unwrap();
        }
        assert_eq!(ctx.meta().number.get(), number);
        ctx
    }

    #[test]
    fn outcomes_convert_from_the_obvious_shapes() {
        assert_eq!(Outcome::from(1.5).values(), [1.5]);
        assert_eq!(Outcome::from(vec![1.0, 2.0]).len(), 2);
        assert_eq!(Outcome::from(&[3.0][..]).values(), [3.0]);
        assert!(Outcome::default().is_empty());
        assert_eq!(Outcome::new(vec![1.0]).into_values(), vec![1.0]);

        let json = serde_json::to_string(&Outcome::from(vec![1.0, 2.0])).unwrap();
        assert_eq!(json, "[1.0,2.0]");
        assert_eq!(
            serde_json::from_str::<Outcome>(&json).unwrap(),
            Outcome::from(vec![1.0, 2.0])
        );
    }

    #[test]
    fn closures_are_objectives() {
        let study = study(Budget::unbounded());
        let mut ctx = ctx_at(&study, 2);
        let objective = |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            Ok(f64::from(u32::try_from(ctx.meta().number.get()).unwrap()).into())
        };
        assert_eq!(objective.evaluate(&mut ctx).unwrap().values(), [2.0]);

        // And the trait is object-safe.
        let dynamic: &dyn Objective = &objective;
        assert_eq!(dynamic.evaluate(&mut ctx).unwrap().values(), [2.0]);
    }

    /// The seeds an objective draws must be pure functions of the trial
    /// number, and must differ per stream.
    #[test]
    fn context_seeds_are_derived_not_ambient() {
        let study = study(Budget::unbounded());
        let ctx = ctx_at(&study, 2);
        assert_eq!(
            ctx.seed(Stream::Objective),
            seed_for(42, 2, Stream::Objective)
        );
        assert_ne!(ctx.seed(Stream::Objective), ctx.seed(Stream::Replicate(0)));
        assert_eq!(ctx.meta().sampler_seed, seed_for(42, 2, Stream::Sampler));
        assert_eq!(ctx.budget(), &Budget::unbounded());
    }

    /// The budget an objective reads is the study's, not a copy that can drift.
    #[test]
    fn contexts_expose_the_studys_budget() {
        let budget = Budget::trials(8).with_fidelity_units(1_000);
        let study = study(budget);
        let ctx = ctx_at(&study, 0);
        assert_eq!(ctx.budget(), &budget);
        assert_eq!(ctx.budget().max_fidelity_units, Some(1_000));
    }

    /// Step 4 of the priority chain accepts the ask-time relative draw **only**
    /// under exactly the requested distribution.
    ///
    /// Regression test. The guard used to be `dist.contains(value)`, which a
    /// merely *compatible* (numeric bound drift) request passes — so the
    /// objective was handed `from_unit(u)` of a **different** support than the
    /// one it asked for. That made the value a function of whichever
    /// distribution the inferred relative space happened to carry, and for a
    /// define-by-run study under parallelism that is thread interleaving.
    #[test]
    fn a_drifted_declared_distribution_does_not_replay_the_relative_draw() {
        let narrow = Distribution::float(0.0, 1.0).unwrap();
        let wide = Distribution::float(-10.0, 10.0).unwrap();
        let space = SpaceSchema::new([ParamSpec::new("x", narrow.clone()).unwrap()]).unwrap();
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .create(StudyConfig::new("drift").with_seed(42).with_space(space))
            .unwrap();

        // Asked for exactly what the space declares: the joint draw is used.
        let mut ctx = study.ask().unwrap().unwrap();
        let seed = ctx.meta().sampler_seed;
        assert_eq!(
            ctx.suggest("x", &narrow).unwrap(),
            Random::new().draw(seed, "x", &narrow).unwrap(),
            "an exact match must reuse the ask-time draw"
        );
        study.tell(ctx, 0.0.into()).unwrap();

        // Asked for a *drifted but compatible* support: the joint draw is
        // dropped and the independent path — keyed on the requested
        // distribution — answers.
        let mut ctx = study.ask().unwrap().unwrap();
        let seed = ctx.meta().sampler_seed;
        let drifted = ctx.suggest("x", &wide).unwrap();
        assert_eq!(
            drifted,
            Random::new().draw(seed, "x", &wide).unwrap(),
            "a drifted request must be answered under the distribution it named"
        );
        assert_ne!(
            drifted,
            Random::new().draw(seed, "x", &narrow).unwrap(),
            "the declared-support draw must not be replayed through another support"
        );
        assert!(wide.contains(&drifted));
    }

    /// A context is `Debug` without demanding `Debug` of the four seams.
    #[test]
    fn contexts_render_their_identity() {
        let study = study(Budget::unbounded());
        let rendered = format!("{:?}", ctx_at(&study, 0));
        assert!(rendered.starts_with("TrialCtx"), "{rendered}");
        assert!(rendered.contains("pruned: false"), "{rendered}");
    }
}
