//! The study handle: ask/tell, budgets, retries and `optimize`.
//!
//! [`Study`] binds the four seams together and is the only place in the crate
//! that drives them. Everything it offers is ask/tell underneath
//! [`optimize`](Study::optimize) is a
//! convenience loop over [`ask`](Study::ask) and [`tell`](Study::tell), which
//! is what keeps in-process threads, CLI workers and (later) remote workers on
//! one code path.
use crate::checkpoint::{
    CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, TrialCheckpoints, checkpoint_scope,
};
use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::pareto::constraint::{
    CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints, constraint_blob,
    constraint_scope, worst_constraints,
};
use crate::sampler::{Random, Sampler};
use crate::scheduler::{Command, NopScheduler, Scheduler};
use crate::seed_protocol::{
    FAN_BLOB_KIND, FAN_BLOB_VERSION, ReplicateFan, ReplicateResult, SeedProtocol,
    aggregate_columns, overfit_gap,
};
use crate::space::{Assignment, ParamValue, SpaceSchema};
use crate::storage::{Scope, StateBlob, Storage};
use crate::study::runtime::{ForkRequest, TrialRuntime, WriteScope, sole_value};
use crate::study::{Budget, StudyConfig, StudyView};
use crate::trial::{FrozenTrial, TrialMeta, TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// How many consecutive lost races a worker tolerates before giving up.
///
/// A lost race is normal and is retried; an *endless* stream of them is a
/// broken backend, and looping forever would hide it.
const MAX_CONSECUTIVE_LOST_RACES: u32 = 64;

/// The largest test-seed replicate count to **preallocate** for in one call.
///
/// `test_seeds` is an unbounded user `u32` (`--test-seeds`, `with_test_seeds`),
/// and sizing a [`Vec::with_capacity`] by it directly lets an absurd value abort
/// the process on the speculative reservation *before a single evaluation runs*
/// — the [`Vec::with_capacity`] allocation limit names by hand. The
/// vector still grows past this cap to hold every replicate as the loop fills it
/// (each element is one real, expensive evaluation); the cap only bounds the
/// up-front hint, so realistic counts (a handful of seeds) are unaffected.
const TEST_SEED_PREALLOC_CAP: usize = 1024;

/// One entry of the template queue.
///
/// What to fix, which attempt it is, and — for a retry — which trial's failure
/// produced it.
type Queued = (TrialTemplate, u32, Option<TrialId>);

/// The `kind` of the state blob a retried trial carries.
const RETRY_BLOB_KIND: &str = "atune.retry";

/// The schema version of [`RETRY_BLOB_KIND`].
const RETRY_BLOB_VERSION: u32 = 1;

/// What a failed trial is allowed to cost before the study gives up on it.
///
/// RL objectives crash: a CUDA OOM, a NaN, a flaky simulator. Re-running the
/// *same parameters* is usually the right answer and is a policy, not a
/// sampler concern.
///
/// A retry is a **new trial**: it gets its own number, its own record and its
/// own slot against [`Budget::max_trials`], and its parameters are pinned by a
/// [`TrialTemplate`] taken from the failed trial's record. Anything the
/// objective suggests that the failed run never reached is therefore sampled
/// afresh, under the new trial's seed.
///
/// # Determinism: a retrying study is replayable, not pre-determined
///
/// [Trial-number-indexed
/// determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
/// holds for a stateless sampler **with an empty template queue**. A non-zero
/// retry policy empties that precondition: the failed configuration is pushed
/// onto the queue at the moment the failure is *observed*, and under
/// [`parallelism(n)`](StudyBuilder::parallelism) with `n > 1` that moment is
/// thread-scheduling dependent — so the retry template lands on whichever trial
/// number the next [`ask`](Study::ask) happens to claim. Two runs of the same
/// seed then agree on the *multiset* of configurations they retry, but not
/// necessarily on which trial number carries which. Sequentially the mapping is
/// fixed and reproducible.
///
/// This is not fixable by locking: the enqueue *time* is itself order-dependent,
/// so a study with retries is **replayable** (its recorded history explains
/// itself completely) rather than **pre-determined** (computable from the seed
/// before it runs). Use `parallelism(1)` when the number-to-configuration map
/// itself has to be reproducible.
///
/// ```
/// use atune_core::study::RetryPolicy;
///
/// assert_eq!(RetryPolicy::default(), RetryPolicy::none());
/// assert_eq!(RetryPolicy::times(2).max_retries, 2);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// How many *additional* attempts a failed configuration gets. `0`
    /// disables retrying.
    pub max_retries: u32,
}

impl RetryPolicy {
    /// No retries: a failed trial stays failed.
    #[must_use]
    pub const fn none() -> Self {
        Self { max_retries: 0 }
    }

    /// Re-enqueue a failed configuration up to `max_retries` times.
    #[must_use]
    pub const fn times(max_retries: u32) -> Self {
        Self { max_retries }
    }
}

/// What a retried trial records about its origin.
///
/// [`FrozenTrial::retries`](crate::trial::FrozenTrial::retries) is the natural
/// home for this, but the frozen [`Storage`] seam has no method that writes
/// it, so the loop records the lineage as typed state on
/// [`Scope::Trial`](crate::storage::Scope::Trial) instead — which is exactly
/// what typed state blobs are for. Read it back with
/// [`Study::retry_record`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryRecord {
    /// Which attempt this trial is; `1` for the first retry.
    pub attempt: u32,
    /// The trial whose failure caused this one to be enqueued.
    pub retry_of: TrialId,
}

/// The outcome of the final test-seed re-evaluation stage
/// ([`Study::reevaluate`]).
///
/// It carries the study's honest, held-out-seed answer — [`best`](FinalReport::best),
/// the test-seed-ranked best trial — alongside the per-configuration tune-vs-test
/// comparison that exposes overfitting.
#[derive(Debug, Clone, PartialEq)]
pub struct FinalReport {
    /// The study's single objective direction (the stage is single-objective).
    pub direction: crate::study::Direction,
    /// The **test-seed-ranked** best trial, by its per-study number; `None` if
    /// nothing was re-evaluated or every re-evaluation diverged.
    pub best: Option<TrialNumber>,
    /// One entry per re-evaluated configuration, in tune-ranked order.
    pub entries: Vec<ReevalEntry>,
}

impl FinalReport {
    /// The re-evaluation entry for the test-ranked [`best`](FinalReport::best)
    /// trial, if there is one.
    #[must_use]
    pub fn best_entry(&self) -> Option<&ReevalEntry> {
        let best = self.best?;
        self.entries.iter().find(|entry| entry.number == best)
    }

    /// Whether the test-ranked best differs from the tune-ranked best — the
    /// signal that tuning overfit its seeds.
    ///
    /// `true` when re-ranking on held-out seeds moved a *different*
    /// configuration to the top than the one the tune aggregate preferred.
    #[must_use]
    pub fn best_changed_under_test(&self) -> bool {
        // Entries are in tune-ranked order, so `entries[0]` is the tune best.
        match (self.best, self.entries.first()) {
            (Some(best), Some(tune_best)) => best != tune_best.number,
            _ => false,
        }
    }
}

/// One configuration's tune-vs-test comparison in a [`FinalReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReevalEntry {
    /// The re-evaluated trial.
    pub trial: TrialId,
    /// Its per-study number.
    pub number: TrialNumber,
    /// Its objective aggregated over the **tune** seeds — what the sampler saw.
    pub tune_value: f64,
    /// Its objective aggregated over the disjoint **test** seeds.
    pub test_value: f64,
    /// The signed [`overfit_gap`](crate::seed_protocol::overfit_gap): positive
    /// when the configuration looked better on tune seeds than it held up on
    /// test seeds.
    pub overfit_gap: f64,
}

/// A study: storage, sampler, scheduler, clock and configuration, bound.
///
/// A handle is **one worker**. Several handles — threads, processes, machines —
/// may drive the same study through the same storage at the same time; they
/// coordinate through storage alone and never through each other ([several
/// workers, one study](https://andrejorsula.github.io/atune/latest/concepts/storage/)).
///
/// ```
/// use atune_core::clock::ManualClock;
/// use atune_core::space::Scale;
/// use atune_core::study::{Budget, Study, StudyConfig};
/// use std::sync::Arc;
///
/// let study = Study::builder()
///     .clock(Arc::new(ManualClock::new(0)))
///     .budget(Budget::trials(16))
///     .create(StudyConfig::new("quadratic").with_seed(7))?;
///
/// study.optimize(|ctx| {
///     let x = ctx.suggest_f64("x", -5.0..=5.0, Scale::Linear)?;
///     Ok((x * x).into())
/// })?;
///
/// assert_eq!(study.trial_count()?, 16);
/// assert!(study.best_trial()?.is_some());
/// # Ok::<(), atune_core::Error>(())
/// ```
pub struct Study {
    /// Which study in the backend.
    id: StudyId,
    /// The configuration the study was created with (or resumed from).
    config: StudyConfig,
    /// The backend every worker coordinates through.
    storage: Arc<dyn Storage>,
    /// Chooses parameters.
    sampler: Arc<dyn Sampler>,
    /// Decides the fate of running trials.
    scheduler: Arc<dyn Scheduler>,
    /// The only source of time.
    clock: Arc<dyn Clock>,
    /// This handle's identity among the study's workers.
    worker: WorkerId,
    /// What the study may spend.
    budget: Budget,
    /// How many trials this handle evaluates at once.
    parallelism: usize,
    /// What a failed trial costs before it is abandoned.
    retry: RetryPolicy,
    /// The multi-seed protocol, single-seed (no fan) by default.
    ///
    /// Derived from [`config`](Self::config) at assembly and never set from any
    /// other source: the [`StudyConfig`] is the one persisted home of the
    /// protocol, so a resumed study evaluates its trials under the *stored*
    /// protocol, not one the resuming caller happened to pass.
    protocol: SeedProtocol,
    /// The incrementally maintained snapshot; one sync per decision point.
    view: Mutex<StudyView>,
    /// Trials waiting to be created, with the attempt number each carries.
    queue: Mutex<VecDeque<Queued>>,
    /// Paused trials a scheduler has asked to wake, via
    /// [`Command::ResumeTrial`](crate::scheduler::Command::ResumeTrial).
    ///
    /// [`ask`](Study::ask) drains this **before** creating a fresh trial, so a
    /// resumed trial is re-driven from its checkpoint rather than starting
    /// anew, and it never claims a fresh `max_trials`
    /// slot (the trial already exists and was counted).
    resume_queue: Mutex<VecDeque<TrialId>>,
    /// Trial slots this handle has claimed, for the `max_trials` budget.
    reserved: AtomicU64,
    /// Whether any trial of this handle has recorded constraint values.
    ///
    /// The gate on the per-trial constraint read in [`finish`](Study::finish):
    /// an unconstrained study never records one, so it never pays for the
    /// lookup — the same shape as the `protocol.fans()` gate on the replicate
    /// fan. Set by
    /// [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)
    /// through the borrow the runtime carries.
    constraints_recorded: AtomicBool,
}

impl core::fmt::Debug for Study {
    /// The identity and the knobs; the seam handles are opaque by design.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Study")
            .field("id", &self.id)
            .field("name", &self.config.name())
            .field("worker", &self.worker)
            .field("budget", &self.budget)
            .field("parallelism", &self.parallelism)
            .field("retry", &self.retry)
            .field("protocol", &self.protocol)
            .finish_non_exhaustive()
    }
}

impl Study {
    /// Starts building a study.
    ///
    /// Storage is [in-memory by default](StudyBuilder::storage); call
    /// [`storage`](StudyBuilder::storage) for anything durable.
    #[must_use]
    pub fn builder() -> StudyBuilder {
        StudyBuilder::new()
    }

    /// The study's identity in its backend.
    #[must_use]
    pub const fn id(&self) -> StudyId {
        self.id
    }

    /// The configuration the study was created with.
    ///
    /// Read from storage when the study was [loaded](StudyBuilder::load), so a
    /// resumed study reproduces the original seed rather than a new one.
    #[must_use]
    pub const fn config(&self) -> &StudyConfig {
        &self.config
    }

    /// What the study is allowed to spend.
    #[must_use]
    pub const fn budget(&self) -> &Budget {
        &self.budget
    }

    /// This handle's worker identity.
    ///
    /// **Reserved and unwritten in **: see
    /// [`StudyBuilder::worker`] — nothing stamps it onto a trial record yet.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// The retry policy failed trials are subject to.
    #[must_use]
    pub const fn retry_policy(&self) -> RetryPolicy {
        self.retry
    }

    /// The multi-seed protocol this study evaluates trials under.
    ///
    /// The default is single-seed ([`SeedProtocol::new`]): no fan, and every
    /// trial is one evaluation.
    #[must_use]
    pub const fn seed_protocol(&self) -> SeedProtocol {
        self.protocol
    }

    // ------------------------------------------------------------ convenience

    /// A fresh snapshot of the study.
    ///
    /// Syncs once — incrementally, from the handle's cursor — and returns the
    /// folded view. This is the read path every convenience method below goes
    /// through, and the one a caller should use too: re-reading the whole
    /// study per question is exactly the chattiness the cursor exists to
    /// kill.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study vanished from storage;
    /// [`Error::Storage`] on a backend fault or a poisoned internal lock.
    pub fn view(&self) -> Result<StudyView> {
        let mut guard = self.lock_view()?;
        let (deltas, cursor) = self.storage.sync(self.id, guard.cursor())?;
        guard.apply(deltas, cursor)?;
        Ok(guard.clone())
    }

    /// The best trial of a single-objective study, if there is one —
    /// **feasibility first**.
    ///
    /// `None` for a multi-objective study, whose honest answer is
    /// [`pareto_front`](Study::pareto_front) — see [`StudyView::best`].
    ///
    /// Like [`pareto_front`](Study::pareto_front) this attaches each visible
    /// trial's recorded constraint values before ranking (storage cannot carry
    /// them on the record), so a trial that violated its constraints never wins
    /// while a feasible one exists, whatever the objectives say. That is the same
    /// relation the Pareto front uses, so the two answers cannot disagree about
    /// feasibility. An unconstrained study is unaffected: with nothing recorded
    /// the ranking is the plain objective comparison it always was.
    ///
    /// # Cost
    ///
    /// A **reporting** call: one sync plus one
    /// [`get_state`](Storage::get_state) per visible trial, exactly as
    /// [`pareto_front`](Study::pareto_front) costs. It is not a per-suggest path.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus [`Error::Storage`] if a constraint blob
    /// cannot be decoded.
    pub fn best_trial(&self) -> Result<Option<FrozenTrial>> {
        Ok(self.pareto_view()?.best().cloned())
    }

    /// How many trials the study has, in any state.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn trial_count(&self) -> Result<usize> {
        Ok(self.view()?.len())
    }

    /// What a trial records about being a retry, if it is one.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn retry_record(&self, trial: TrialId) -> Result<Option<RetryRecord>> {
        let Some(blob) = self.storage.get_state(Scope::Trial(trial))? else {
            return Ok(None);
        };
        if !blob.is(RETRY_BLOB_KIND, RETRY_BLOB_VERSION) {
            return Ok(None);
        }
        blob.decode().map(Some)
    }

    /// The per-seed replicate fan of a multi-seed trial, if it has one.
    ///
    /// `Ok(None)` for a single-seed trial (no fan was stored). The fan carries
    /// both the tune replicates the sampler's objective aggregates over and — if
    /// the final [`reevaluate`](Study::reevaluate) stage has run — the disjoint
    /// test replicates.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn trial_fan(&self, trial: TrialId) -> Result<Option<ReplicateFan>> {
        let Some(blob) = self.storage.get_state(Scope::Trial(trial))? else {
            return Ok(None);
        };
        if !blob.is(FAN_BLOB_KIND, FAN_BLOB_VERSION) {
            return Ok(None);
        }
        blob.decode().map(Some)
    }

    /// A trial's snapshot with its per-seed fan attached.
    ///
    /// [`get_trial`](Storage::get_trial) leaves
    /// [`FrozenTrial::replicates`](crate::trial::FrozenTrial::replicates) empty —
    /// storage is fan-agnostic and the sampler never needs it — so this reader
    /// fills it from the trial's fan blob for a caller that *does* want the
    /// per-seed sub-results (a report, a dashboard, a Wilcoxon pruner). It
    /// carries the **tune** replicates; the test replicates stay in
    /// [`trial_fan`](Study::trial_fan).
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the trial does not exist; [`Error::Storage`] on a
    /// backend fault.
    pub fn trial_with_fan(&self, trial: TrialId) -> Result<FrozenTrial> {
        let mut frozen = self.storage.get_trial(trial)?;
        if let Some(fan) = self.trial_fan(trial)? {
            frozen.replicates = fan.tune;
        }
        Ok(frozen)
    }

    /// The checkpoint references a trial recorded, if any.
    ///
    /// atune stores checkpoint **references**, never bytes
    /// ([population-based
    /// training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)): each entry maps a resource
    /// [`step`](crate::study::ResourceUnit) to an opaque reference string that an
    /// objective wrote through
    /// [`TrialCtx::record_checkpoint`](crate::objective::TrialCtx::record_checkpoint).
    /// `Ok(None)` when the trial recorded none.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn trial_checkpoints(&self, trial: TrialId) -> Result<Option<TrialCheckpoints>> {
        let Some(blob) = self.storage.get_state(checkpoint_scope(self.id, trial))? else {
            return Ok(None);
        };
        if !blob.is(CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION) {
            return Ok(None);
        }
        blob.decode().map(Some)
    }

    /// A trial's most advanced checkpoint reference, if it recorded one.
    ///
    /// This is the reference a [`Fork`](crate::scheduler::Decision::Fork) child
    /// or a resumed trial starts from.
    ///
    /// # Errors
    ///
    /// As [`trial_checkpoints`](Study::trial_checkpoints).
    pub fn latest_checkpoint(&self, trial: TrialId) -> Result<Option<String>> {
        Ok(self
            .latest_checkpoint_at(trial)?
            .map(|(_, reference)| reference))
    }

    /// A trial's most advanced checkpoint as `(step, reference)`, if it recorded
    /// one.
    ///
    /// The step-preserving sibling of [`latest_checkpoint`](Study::latest_checkpoint):
    /// the study loop needs the *step* as well as the reference so a fork child or
    /// a resumed trial can continue the resource axis from where its predecessor
    /// left off ([`TrialCtx::parent_step`](crate::objective::TrialCtx::parent_step)),
    /// rather than restart it at zero. Kept crate-internal — the public accessor
    /// stays reference-only.
    ///
    /// # Errors
    ///
    /// As [`trial_checkpoints`](Study::trial_checkpoints).
    pub(crate) fn latest_checkpoint_at(&self, trial: TrialId) -> Result<Option<(u64, String)>> {
        Ok(self.trial_checkpoints(trial)?.and_then(|checkpoints| {
            checkpoints
                .latest()
                .map(|(step, reference)| (step, reference.to_owned()))
        }))
    }

    /// The constraint values a trial recorded, if it recorded any.
    ///
    /// **`≤ 0` is satisfied, `> 0` is violated**
    /// ([`pareto::constraint`](crate::pareto::constraint)). `Ok(None)` when the
    /// trial declared none — which is *not* the same as declaring an empty list,
    /// and is *not* the same as being feasible.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the blob cannot be decoded or the backend faults.
    pub fn trial_constraints(&self, trial: TrialId) -> Result<Option<Vec<f64>>> {
        let Some(blob) = self.storage.get_state(constraint_scope(self.id, trial))? else {
            return Ok(None);
        };
        if !blob.is(CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION) {
            return Ok(None);
        }
        let constraints: TrialConstraints = blob.decode()?;
        Ok(Some(constraints.values))
    }

    /// The study's **Pareto front**: the non-dominated set of completed trials.
    ///
    /// The multi-objective analogue of [`best_trial`](Study::best_trial), which
    /// correctly answers `None` for a multi-objective study because a front has
    /// no total order ([read the front, not the
    /// best](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)). Trials are returned in
    /// **trial-number order**, so the answer does not depend on completion
    /// order, and a single-objective study gets the (possibly tied) best trials
    /// — the degenerate case, not a special case.
    ///
    /// Ranking is [`constrained_dominates`](crate::pareto::constrained_dominates):
    /// if trials recorded constraint values, a feasible trial outranks an
    /// infeasible one whatever their objectives say, and the front is the
    /// feasible one whenever any trial is feasible.
    ///
    /// # Cost
    ///
    /// This is a **reporting** call, not a hot path. It syncs the view once and
    /// then, if any trial of this handle has recorded constraints, reads one
    /// state blob per candidate trial to attach them (storage cannot carry them
    /// on the record — see
    /// [`FrozenTrial::constraints`](crate::trial::FrozenTrial::constraints)),
    /// exactly as [`trial_with_fan`](Study::trial_with_fan) does for the
    /// replicate fan. Ranking itself is `O(M·N²)`.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus [`Error::Storage`] if a constraint blob
    /// cannot be decoded.
    pub fn pareto_front(&self) -> Result<Vec<FrozenTrial>> {
        let view = self.pareto_view()?;
        Ok(view.pareto_front().into_iter().cloned().collect())
    }

    /// The **nadir point** of the study's comparable trials: the componentwise
    /// worst objective value observed.
    ///
    /// The conventional default reference for [`hypervolume`](Study::hypervolume)
    /// — see [`nadir_point`](crate::pareto::nadir_point) for why a hypervolume
    /// *history* must nonetheless be measured against one **fixed** reference
    /// rather than a moving nadir. `Ok(None)` when no trial has a comparable
    /// objective vector yet.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn nadir_point(&self) -> Result<Option<Vec<f64>>> {
        Ok(self.view()?.nadir_point())
    }

    /// The **hypervolume** the study's Pareto front covers, bounded by
    /// `reference`.
    ///
    /// The standard scalar quality measure of a multi-objective run: it rewards
    /// a front for converging *and* for spreading out, which no single number
    /// derived from one objective can. Larger is better whatever the directions
    /// are. Only **feasible** front members count.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view), plus everything
    /// [`hypervolume`](crate::pareto::hypervolume) reports — notably
    /// [`Error::InvalidSpace`] above
    /// [`MAX_EXACT_HYPERVOLUME_DIM`](crate::pareto::MAX_EXACT_HYPERVOLUME_DIM)
    /// objectives, where an exact computation would take exponential time and is
    /// refused rather than silently attempted.
    pub fn hypervolume(&self, reference: &[f64]) -> Result<f64> {
        self.pareto_view()?.hypervolume(reference)
    }

    /// A view whose trials carry their recorded constraint values.
    ///
    /// Storage cannot write constraints onto a trial record (the seam is
    /// frozen), so the read-side Pareto answers attach them here — one
    /// [`get_state`](Storage::get_state) per visible trial, the same shape as
    /// [`trial_with_fan`](Study::trial_with_fan).
    ///
    /// Deliberately **not** gated on the `constraints_recorded` flag the way the
    /// per-trial fill in [`finish`](Study::finish) is. That flag is per *handle*:
    /// a study **resumed** in a fresh process has it clear even though its
    /// trials' constraint blobs are sitting in storage, and a report that
    /// silently forgot them would show an infeasible Pareto front as the answer.
    /// The hot path can afford to be optimistic because a constrained objective
    /// sets the flag on its very first trial, before that trial finishes; a
    /// reporting call cannot.
    fn pareto_view(&self) -> Result<StudyView> {
        let mut view = self.view()?;
        let candidates: Vec<FrozenTrial> = view.visible().cloned().collect();
        for mut trial in candidates {
            if let Some(values) = self.trial_constraints(trial.id)? {
                trial.constraints = values;
                view.upsert(trial);
            }
        }
        Ok(view)
    }

    /// The study's fork genealogy — the population tree a forking scheduler
    /// (such as [`Pbt`](crate::scheduler::Pbt)) builds.
    ///
    /// Syncs the view once and reconstructs, per trial, its parent and the
    /// recovered explore perturbation (the parameter difference from its parent).
    /// This is the inspectable lineage the design calls the headline PBT
    /// artifact and the tree the GUI renders ([read the
    /// genealogy](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)); the pure
    /// reconstruction is [`fork_lineage`](crate::study::fork_lineage). Entries are
    /// in trial-number order, so the answer does not depend on completion order.
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn lineage(&self) -> Result<Vec<crate::study::LineageEntry>> {
        Ok(crate::study::fork_lineage(&self.view()?))
    }

    /// Queues a trial to be created with something already decided.
    ///
    /// The enqueued parameters outrank every sampler: they are step 2 of the
    /// priority chain documented on [`TrialCtx`]. Templates are consumed in
    /// FIFO order by [`ask`](Study::ask); once the queue is empty, trials are
    /// sampled normally again. An `ask` that takes a template but then fails
    /// before the trial is running puts it back at the **front** of the queue,
    /// so an explicitly requested configuration is never lost.
    ///
    /// # Determinism: an enqueued study is replayable, not pre-determined
    ///
    /// [Trial-number-indexed
    /// determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
    /// holds for a stateless sampler **with an empty template
    /// queue**. Enqueuing makes the number-to-template mapping order-dependent:
    /// which trial number a template lands on is decided by which
    /// [`ask`](Study::ask) claims it, and under
    /// [`parallelism(n)`](StudyBuilder::parallelism) with `n > 1` that is
    /// thread scheduling. The *values* a template fixes are of course exactly
    /// what was enqueued; it is the pairing with a trial number that floats.
    /// Such a study is **replayable** (its history explains itself) rather than
    /// **pre-determined** (computable from the seed before it runs).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the internal queue lock is poisoned.
    pub fn enqueue(&self, template: TrialTemplate) -> Result<()> {
        self.lock_queue()?.push_back((template, 0, None));
        Ok(())
    }

    // ---------------------------------------------------------------- ask/tell

    /// Creates the next trial and samples it.
    ///
    /// The sequence is fixed:
    ///
    /// 1. check the budget — deadline against the injected clock, fidelity
    ///    against the synced view, trial count against an atomic reservation;
    /// 2. **one** storage sync, folded into the handle's view through its
    ///    cursor;
    /// 3. create the trial (storage assigns the contiguous, race-safe number);
    /// 4. derive `sampler_seed = seed_for(study_seed, number, Stream::Sampler)`;
    /// 5. infer the relative space and sample it jointly;
    /// 6. persist the whole sample as **one** batch write;
    /// 7. transition `Waiting -> Running` and hand back the context.
    ///
    /// `Ok(None)` means the budget is spent — a normal stop, not a failure.
    ///
    /// # Budgets under parallelism
    ///
    /// The trial-count budget is claimed with an atomic compare-and-swap
    /// *before* the trial is created, so two threads can never both pass the
    /// last slot. It is therefore exact for every worker sharing this handle.
    /// Across *processes* it is per-handle: enforcing one shared count would
    /// need a storage-side reservation primitive, which the [`Storage`]
    /// seam does not have. A resumed handle starts its count at the number of
    /// trials already in the study, so `max_trials` means "trials in this
    /// study", not "trials since the resume".
    ///
    /// # What the batch write costs a define-by-run study
    ///
    /// Persisting the joint sample up front is what makes a declared-space
    /// trial cost **one** parameter write instead of one per suggest. It has
    /// one consequence worth stating: a parameter that the *inferred* relative
    /// space contains but the objective does not go on to suggest — a
    /// conditional branch not taken — is still recorded on the trial. For a
    /// study with a declared [`SpaceSchema`](crate::space::SpaceSchema) that is
    /// exactly right (the space is the space). For a define-by-run study the
    /// inferred space depends on what had completed when the trial was asked,
    /// so under parallelism two runs may record *different unsuggested extras*
    /// on the same trial number. The values actually suggested are unaffected:
    /// a relative draw is used only when it was made under **exactly** the
    /// distribution the objective asks for (step 4 of the chain on
    /// [`TrialCtx`]), and otherwise the independent path — keyed on
    /// `(sampler seed, name, distribution)` — answers. The determinism contract
    /// therefore holds for everything the objective read.
    ///
    /// # Errors
    ///
    /// [`Error::SpaceExhausted`] when an exhaustive sampler has handed out
    /// every configuration — a normal stop condition that
    /// [`optimize`](Study::optimize) treats as the end of the study. The trial
    /// it was discovered on keeps its number, stays `Waiting` with the reason
    /// recorded, and is invisible to samplers;
    /// [`Error::LostRace`] if another worker claimed the freshly created trial
    /// before this handle could start it; plus anything storage or the sampler
    /// reports.
    ///
    /// **A failed `ask` does not consume a queued template.** Every error path
    /// below returns the template to the front of the queue, so an
    /// [`enqueue`](Study::enqueue)d configuration or a pending retry survives a
    /// lost race, a backend fault or an exhausted sampler and is used by the
    /// next successful `ask`.
    pub fn ask(&self) -> Result<Option<TrialCtx<'_>>> {
        // ---- 1a. deadline: the cheapest check, and it needs no storage -----
        let now = self.clock.now_millis();
        if self.budget.deadline_millis.is_some_and(|at| now >= at) {
            return Ok(None);
        }
        // ---- 1a′. a paused trial already queued to resume outranks new work -
        // A resume wakes an *existing* trial from its checkpoint, so it neither
        // claims a fresh `max_trials` slot nor is blocked by a spent one: the
        // trial was counted when it was first created. It does respect the
        // deadline, which is why it sits just below that check. This drains the
        // queue `on_trial_end` populated on a terminal completion.
        if let Some(ctx) = self.try_resume(now)? {
            return Ok(Some(ctx));
        }
        // A spent trial budget is visible without touching storage, and saying
        // so here is what keeps the *last* ask of a study from costing a sync.
        // It is only a fast path: the authoritative claim is the
        // compare-and-swap below, so being optimistic here is harmless.
        if self
            .budget
            .max_trials
            .is_some_and(|limit| self.reserved.load(Ordering::SeqCst) >= limit)
        {
            return Ok(None);
        }

        // ---- 2. the single sync of this decision point ---------------------
        let view = self.view()?;

        // ---- 1a″. a slot-driven resume precedes creating a brand-new trial ---
        // The budget allows new work, but the scheduler may hold a paused trial
        // worth this freed slot that no terminal completion will ever thaw —
        // freeze-thaw's regime, where a slot is freed by a *pause* rather than a
        // finish, so `on_trial_end` never fires for it (FIX B). Waking it reuses
        // the sync just taken and claims no fresh `max_trials` slot (the trial was
        // counted when first created), so it is consulted here, before the slot
        // claim below, and resumed in preference to starting fresh work that may
        // only freeze again. The default `resume_candidates` is empty, so a
        // scheduler that never pauses reaches this with no extra cost.
        if let Some(ctx) = self.try_scheduler_resume(&view, now)? {
            return Ok(Some(ctx));
        }

        // ---- 1b. fidelity, from the snapshot just taken --------------------
        if self
            .budget
            .max_fidelity_units
            .is_some_and(|limit| fidelity_used(&view) >= limit)
        {
            return Ok(None);
        }

        // ---- 1c. claim a trial slot ---------------------------------------
        if !self.claim_trial_slot() {
            return Ok(None);
        }

        // ---- 3. take the queued template, under a restore guard ------------
        // The queue is only truly consumed once the trial is *owned* (step 7).
        // Until then any failure hands the template straight back, in order.
        //
        // The claimed slot is released on **every** path that does not return a
        // started trial — a queue-lock fault, a lost race, a backend fault, an
        // exhausted sampler. Otherwise a study with a flaky backend under-runs
        // `max_trials`: a failed `ask` would burn a slot it never spent, and a
        // study asked for 100 trials against a backend that faults one ask in
        // ten would evaluate ~90. The rule is exactly "a slot is spent iff this
        // `ask` yields a trial", which is what keeps the budget counting trials
        // this worker actually runs.
        let started = self.next_template().and_then(|queued| {
            self.start_trial(view, queued.clone(), now)
                .inspect_err(|_| {
                    if let Some(queued) = queued {
                        self.restore_template(queued);
                    }
                })
        });
        match started {
            Ok(ctx) => Ok(Some(ctx)),
            Err(err) => {
                self.release_trial_slot();
                Err(err)
            }
        }
    }

    /// Steps 3–7 of [`ask`](Study::ask): create, sample, persist, own.
    ///
    /// Split out so that [`ask`](Study::ask) can hold the queued template
    /// across *every* failure path in one place rather than remembering to
    /// restore it at seven separate `return`s.
    #[allow(
        clippy::too_many_lines,
        reason = "the ask sequence is one contract; splitting it further would hide the order"
    )]
    fn start_trial(
        &self,
        view: StudyView,
        queued: Option<Queued>,
        now: u64,
    ) -> Result<TrialCtx<'_>> {
        // ---- 3. create the trial ------------------------------------------
        let (template, attempt, retry_of) =
            queued.map_or((None, 0, None), |(t, attempt, of)| (Some(t), attempt, of));
        let record = self.storage.create_trial(self.id, template.clone())?;
        let trial = record.id;
        if let Some(retry_of) = retry_of {
            let blob = StateBlob::encode(
                RETRY_BLOB_KIND,
                RETRY_BLOB_VERSION,
                &RetryRecord { attempt, retry_of },
            )?;
            self.storage.put_state(Scope::Trial(trial), blob)?;
        }

        // ---- 4. the trial's seeds, derived from the *number* ---------------
        let meta = TrialMeta::derive(trial, record.number, self.config.seed());

        // A forked child starts from its parent's latest checkpoint reference
        // resolve it now so the objective (and the subprocess it
        // launches) can restore from it, and keep the *step* it was recorded at
        // so a resuming objective can continue the resource axis rather than
        // restart it at zero (`TrialCtx::parent_step`). Both `None` for an
        // ordinary trial.
        let (parent_checkpoint, parent_step) = match template.as_ref().and_then(|t| t.parent) {
            Some(parent) => match self.latest_checkpoint_at(parent)? {
                Some((step, reference)) => (Some(reference), Some(step)),
                None => (None, None),
            },
            None => (None, None),
        };

        // ---- 5. infer and sample the relative space ------------------------
        let fixed = template.map(|t| t.fixed).unwrap_or_default();
        let space = match self.sampler.infer_relative_space(&view) {
            Ok(space) => space,
            Err(err) => return Err(self.abandon(trial, err)),
        };
        let drawn = match self.sampler.sample_relative(&view, &meta, &space) {
            Ok(assignment) => assignment,
            Err(err) => return Err(self.abandon(trial, err)),
        };

        // A fixed parameter is not sampled, and a single-valued one is
        // assigned rather than sampled — priority steps 2 and 3, applied here
        // so that they hold whatever a sampler chose to return.
        let mut relative = Assignment::new();
        let mut batch = Vec::with_capacity(space.len());
        for spec in &space {
            let (name, dist) = (spec.name(), spec.distribution());
            if fixed.contains(name) {
                continue;
            }
            let value = if dist.is_single_valued() {
                sole_value(dist)?
            } else if let Some(value) = drawn.get(name) {
                *value
            } else {
                // A sampler that bound fewer names than the space declares
                // leaves those to the independent path at suggest time.
                continue;
            };
            if !dist.contains(&value) {
                let err = Error::Sampler(format!(
                    "sampled {value:?} for `{name}`, which is outside {dist:?}"
                ));
                return Err(self.abandon(trial, err));
            }
            relative.insert(name, value);
            batch.push((name.to_owned(), dist.clone(), value));
        }

        // ---- 6. one batch write for the whole joint sample -----------------
        if let Err(err) = self.storage.write_params(trial, &batch) {
            return Err(self.abandon(trial, err));
        }

        // ---- 7. take ownership --------------------------------------------
        if !self
            .storage
            .try_transition(trial, TrialState::Waiting, TrialState::Running)?
        {
            // Somebody else owns this trial now. That is a race, not a fault:
            // the loop simply asks again.
            return Err(Error::LostRace);
        }
        self.storage.heartbeat(trial, now)?;

        Ok(TrialCtx::new(
            meta,
            self.config.seed(),
            &self.budget,
            TrialRuntime {
                study: self.id,
                storage: &*self.storage,
                sampler: &*self.sampler,
                scheduler: &*self.scheduler,
                clock: &*self.clock,
                view,
                space,
                relative,
                fixed,
                resolved: Assignment::new(),
                recorded: std::collections::BTreeMap::new(),
                attempt,
                pruned: false,
                paused: false,
                forks: Vec::new(),
                parent_checkpoint,
                parent_step,
                fan: None,
                constraints_recorded: &self.constraints_recorded,
                writes: WriteScope::Full,
            },
        ))
    }

    /// Completes a trial with its objective values.
    ///
    /// Values are made durable *before* the state changes, because a finished
    /// trial is immutable: a trial that reaches `Complete` therefore always
    /// carries its values.
    ///
    /// # Lost races
    ///
    /// If the `Running -> Complete` transition returns `Ok(false)`, another
    /// worker owns the trial (it failed this one over, say). That is **not an
    /// error**: this call returns `Ok(())` without running `after_trial` or
    /// `on_trial_end`, because the worker that won the race owns those
    /// callbacks too.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if the value count does not match the study's
    /// directions or the trial has already finished; [`Error::Scheduler`] if the
    /// scheduler asks to resume a trial that is not paused; plus anything storage
    /// or a stateful seam reports.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consuming the context is the point: the handle of a finished trial must not stay usable"
    )]
    pub fn tell(&self, ctx: TrialCtx<'_>, outcome: Outcome) -> Result<()> {
        let trial = ctx.meta().id;
        let values = outcome.into_values();
        self.storage.set_values(trial, &values)?;
        if !self
            .storage
            .try_transition(trial, TrialState::Running, TrialState::Complete)?
        {
            return Ok(());
        }
        self.finish(trial)
    }

    /// Records a trial as pruned.
    ///
    /// **No values are written.** A pruned trial's objective value *is* its
    /// last intermediate report
    /// ([`FrozenTrial::objective_value`](crate::trial::FrozenTrial::objective_value)),
    /// and writing a copy of it would only create a second source of truth
    /// that could disagree. A trial pruned before its first report therefore
    /// has no objective value at all, which is the honest answer.
    ///
    /// A lost race is handled exactly as in [`tell`](Study::tell).
    ///
    /// # Errors
    ///
    /// As [`tell`](Study::tell), minus the value-count conflict.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consuming the context is the point: the handle of a finished trial must not stay usable"
    )]
    pub fn tell_pruned(&self, ctx: TrialCtx<'_>) -> Result<()> {
        let trial = ctx.meta().id;
        if !self
            .storage
            .try_transition(trial, TrialState::Running, TrialState::Pruned)?
        {
            return Ok(());
        }
        self.finish(trial)
    }

    /// Records a trial as failed, keeping `message`.
    ///
    /// The error text is written *first* and the state changes second, because
    /// finished trials are immutable and the message would otherwise be
    /// unrecordable. The record, its parameters and the message all survive;
    /// only the sampler's view of the trial does not
    /// ([`StudyView::visible`] filters failures out).
    ///
    /// A lost race is handled exactly as in [`tell`](Study::tell).
    ///
    /// # Errors
    ///
    /// As [`tell`](Study::tell).
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consuming the context is the point: the handle of a finished trial must not stay usable"
    )]
    pub fn tell_failed(&self, ctx: TrialCtx<'_>, message: &str) -> Result<()> {
        let trial = ctx.meta().id;
        self.storage.set_error(trial, message)?;
        if !self
            .storage
            .try_transition(trial, TrialState::Running, TrialState::Failed)?
        {
            return Ok(());
        }
        self.finish(trial)
    }

    /// Suspends a trial, keeping its checkpoint — the execution of
    /// [`Decision::Pause`](crate::scheduler::Decision::Pause).
    ///
    /// The trial moves `Running -> Paused`, a **non-terminal** state: no values
    /// are written, its recorded checkpoint reference is left in place, and it
    /// can be woken later with
    /// [`Command::ResumeTrial`](crate::scheduler::Command::ResumeTrial). Because
    /// a paused trial is not finished, the sampler's
    /// [`after_trial`](crate::sampler::Sampler::after_trial) and the scheduler's
    /// [`on_trial_end`](crate::scheduler::Scheduler::on_trial_end) — both defined
    /// as terminal-state callbacks — do **not** run here; the seam state that a
    /// pause decision may have mutated (in
    /// [`on_report`](crate::scheduler::Scheduler::on_report)) is persisted so a
    /// resume across a reopen is exact.
    ///
    /// A lost race is handled exactly as in [`tell`](Study::tell).
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] on a backend fault; anything a stateful sampler's or
    /// scheduler's [`state`](crate::sampler::Sampler::state) reports while its
    /// blob is persisted.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "consuming the context is the point: the handle of a suspended trial must not stay usable"
    )]
    pub fn tell_paused(&self, ctx: TrialCtx<'_>) -> Result<()> {
        let trial = ctx.meta().id;
        if !self
            .storage
            .try_transition(trial, TrialState::Running, TrialState::Paused)?
        {
            return Ok(());
        }
        self.persist_seam_state()
    }

    // ---------------------------------------------------------------- optimize

    /// Runs trials until the budget is spent.
    ///
    /// A convenience loop over ask/tell and nothing more — anything it can do,
    /// a caller can do by
    /// hand with [`ask`](Study::ask) and [`tell`](Study::tell).
    ///
    /// Sequential by default. With
    /// [`parallelism(n)`](StudyBuilder::parallelism) and `n > 1` the trials run
    /// on [`std::thread::scope`], which needs the `system` feature; with
    /// `n == 1` the code path contains **no thread spawn at all**, which is
    /// what keeps `optimize` usable on `wasm32-unknown-unknown`.
    ///
    /// # What stops the loop
    ///
    /// | Condition | Result |
    /// |---|---|
    /// | budget spent | `Ok(())` |
    /// | [`Error::SpaceExhausted`] from the sampler | `Ok(())` — a grid search ends this way |
    /// | a failing objective | the trial is recorded `Failed` (and maybe retried); the loop continues |
    /// | a panicking objective | as a failure, when it can be caught — see below |
    /// | a storage or sampler fault | `Err(..)`, after the trial in flight is recorded |
    ///
    /// # Panics in the objective
    ///
    /// With the `system` feature the objective is run inside
    /// [`std::panic::catch_unwind`] and a panic is recorded as a failed trial,
    /// so one bad configuration cannot poison the study. **Two cases cannot be
    /// caught and are documented rather than papered over**: a build without
    /// the `system` feature (there is no `catch_unwind` on the wasm path), and
    /// a profile compiled with `panic = "abort"`. In both, a panicking
    /// objective takes the process down and the trial is left `Running` for a
    /// later fail-over.
    ///
    /// # Determinism
    ///
    /// [Trial-number-indexed
    /// determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
    /// — trial *n* gets the same parameters however many workers ran
    /// — holds for a **stateless sampler with an empty template queue**. Both
    /// [`enqueue`](Study::enqueue) and a non-zero [`RetryPolicy`] make the
    /// number-to-template mapping order-dependent, because *when* a template is
    /// queued is itself thread-scheduling dependent; such a study is
    /// **replayable** rather than **pre-determined**. Under `parallelism(1)`
    /// the mapping is fixed in both cases.
    ///
    /// # Errors
    ///
    /// The first error any worker reports; the other workers finish the trial
    /// they hold first and then stop, rather than running out the remaining
    /// budget. [`Error::Conflict`] if `parallelism > 1` was requested from a
    /// build without the `system` feature.
    pub fn optimize<F>(&self, objective: F) -> Result<()>
    where
        F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
    {
        self.optimize_with(&objective)
    }

    /// [`optimize`](Study::optimize) for an [`Objective`] that is not a closure.
    ///
    /// The general entry point, and the one both forms share: a hand-written
    /// `impl Objective`, a boxed trait object, an objective chosen at run time.
    /// [`optimize`](Study::optimize) exists alongside it purely so that a
    /// closure needs no type annotation — a bound of `impl Objective` gives the
    /// compiler nothing to infer a closure's argument type from, whereas a
    /// function-trait bound does.
    ///
    /// # Errors
    ///
    /// As [`optimize`](Study::optimize).
    pub fn optimize_with(&self, objective: &dyn Objective) -> Result<()> {
        if self.parallelism <= 1 {
            return self.run_worker(objective, None);
        }
        #[cfg(feature = "system")]
        {
            self.optimize_scoped(objective)
        }
        #[cfg(not(feature = "system"))]
        {
            Err(Error::Conflict(format!(
                "parallelism({}) needs threads, which this build does not have: enable the `system` feature or use parallelism(1)",
                self.parallelism
            )))
        }
    }

    // ---------------------------------------------------------- reevaluation

    /// The final re-evaluation stage: re-rank the top configurations on the
    /// held-out **test seeds** ([re-evaluate on held-out
    /// seeds](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)).
    ///
    /// This is the guard against the ICML-2023 failure mode — configurations
    /// that overfit their tuning seeds. After the optimization budget is spent,
    /// it takes the `top_k` completed trials by their **tune** aggregate,
    /// re-evaluates each one's configuration under the protocol's disjoint test
    /// seeds, and reports:
    ///
    /// - the **test-seed-ranked** best (which is *not* necessarily the
    ///   tune-ranked best — that is the whole point);
    /// - per configuration, its tune value, its test value, and the signed
    ///   [`overfit_gap`](crate::seed_protocol::overfit_gap) between them.
    ///
    /// The test replicates are stored on each re-evaluated trial's fan (readable
    /// through [`trial_fan`](Study::trial_fan)); the trial's sampler-visible
    /// objective — its `values`, and therefore [`best_trial`](Study::best_trial)
    /// — is **left untouched**, so the sampler's view stays a pure function of
    /// the tune aggregate. In other words:
    ///
    /// - **before / without** `reevaluate`: [`best_trial`](Study::best_trial) is
    ///   the tune-seed-ranked best.
    /// - **after** `reevaluate`: [`best_trial`](Study::best_trial) is *still* the
    ///   tune-ranked best; the test-ranked best is
    ///   [`FinalReport::best`], which is the study's honest answer.
    ///
    /// Nothing else changes about a study, and calling it is optional — it runs
    /// only when the caller invokes it, and only if the protocol declares test
    /// seeds.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if the study is multi-objective (there is no total
    /// order to rank a test best by) or if the protocol declares no test seeds;
    /// plus anything storage or the objective reports.
    pub fn reevaluate<F>(&self, objective: F, top_k: usize) -> Result<FinalReport>
    where
        F: Fn(&mut TrialCtx<'_>) -> Result<Outcome> + Send + Sync,
    {
        self.reevaluate_with(&objective, top_k)
    }

    /// [`reevaluate`](Study::reevaluate) for an [`Objective`] that is not a
    /// closure (the [`Subprocess`](crate::exec) executor, a boxed trait object).
    ///
    /// # Errors
    ///
    /// As [`reevaluate`](Study::reevaluate).
    pub fn reevaluate_with(&self, objective: &dyn Objective, top_k: usize) -> Result<FinalReport> {
        let [direction] = *self.config.directions() else {
            return Err(Error::Conflict(
                "the test-seed re-evaluation stage ranks a single objective; a multi-objective \
                 study has no total order to pick a test best by"
                    .into(),
            ));
        };
        let test_seeds = self.protocol.test_seeds();
        if test_seeds == 0 {
            return Err(Error::Conflict(
                "the seed protocol declares no test seeds: set with_test_seeds(m) to enable the \
                 re-evaluation stage"
                    .into(),
            ));
        }

        // Rank the completed trials by their tune aggregate (their `values`),
        // best first, ties by lower number, and take the top `top_k`.
        let view = self.view()?;
        let mut ranked: Vec<FrozenTrial> = view
            .completed()
            .filter(|trial| trial.single_objective_value().is_some_and(|v| !v.is_nan()))
            .cloned()
            .collect();
        ranked.sort_by(|a, b| {
            let (va, vb) = (
                a.single_objective_value()
                    .unwrap_or(direction.worst_value()),
                b.single_objective_value()
                    .unwrap_or(direction.worst_value()),
            );
            if direction.is_better(va, vb) {
                core::cmp::Ordering::Less
            } else if direction.is_better(vb, va) {
                core::cmp::Ordering::Greater
            } else {
                a.number.get().cmp(&b.number.get())
            }
        });
        ranked.truncate(top_k);

        let mut entries = Vec::with_capacity(ranked.len());
        for trial in &ranked {
            let tune_value = trial
                .single_objective_value()
                .unwrap_or(direction.worst_value());
            let replicates = self.eval_test_replicates(objective, &view, trial, test_seeds);
            let test_value = self.protocol.aggregate().apply(
                &replicates
                    .iter()
                    .filter_map(|r| r.value(0))
                    .collect::<Vec<_>>(),
            )?;

            // Merge the test replicates into the trial's fan (preserving tune).
            let mut fan = self.trial_fan(trial.id)?.unwrap_or_default();
            fan.test = replicates;
            self.store_fan(trial.id, &fan)?;

            entries.push(ReevalEntry {
                trial: trial.id,
                number: trial.number,
                tune_value,
                test_value,
                overfit_gap: overfit_gap(direction, tune_value, test_value),
            });
        }

        // The study best is test-seed-ranked: best test value, ties by number.
        let best = entries
            .iter()
            .filter(|entry| !entry.test_value.is_nan())
            .fold(None::<&ReevalEntry>, |best, entry| match best {
                Some(current) if !direction.is_better(entry.test_value, current.test_value) => {
                    Some(current)
                }
                _ => Some(entry),
            })
            .map(|entry| entry.number);

        Ok(FinalReport {
            direction,
            best,
            entries,
        })
    }

    /// Runs the objective under `trial`'s fixed configuration for each test
    /// seed, without touching the (finished, immutable) trial.
    fn eval_test_replicates(
        &self,
        objective: &dyn Objective,
        view: &StudyView,
        trial: &FrozenTrial,
        test_seeds: u32,
    ) -> Vec<ReplicateResult> {
        let expected = self.config.directions().len();
        let meta = trial.meta(self.config.seed());
        // One read-only context, replayed under each test seed: `fixed` is the
        // trial's recorded configuration, so `suggest` returns it without ever
        // writing to the immutable trial.
        let mut ctx = TrialCtx::new(
            meta,
            self.config.seed(),
            &self.budget,
            TrialRuntime {
                study: self.id,
                storage: &*self.storage,
                sampler: &*self.sampler,
                scheduler: &*self.scheduler,
                clock: &*self.clock,
                view: view.clone(),
                space: SpaceSchema::empty(),
                relative: Assignment::new(),
                fixed: trial.params.clone(),
                resolved: Assignment::new(),
                recorded: std::collections::BTreeMap::new(),
                attempt: 0,
                pruned: false,
                paused: false,
                forks: Vec::new(),
                parent_checkpoint: None,
                parent_step: None,
                fan: None,
                constraints_recorded: &self.constraints_recorded,
                // The trial being replayed is finished, so nothing this context
                // does may reach it (see `WriteScope::FinishedReplay`).
                writes: WriteScope::FinishedReplay,
            },
        );

        let mut replicates = Vec::with_capacity((test_seeds as usize).min(TEST_SEED_PREALLOC_CAP));
        for replicate in 0..test_seeds {
            let seed = self
                .protocol
                .test_seed(self.config.seed(), trial.number.get(), replicate);
            ctx.begin_replicate(replicate, seed);
            let result = evaluate(objective, &mut ctx);
            let captured = ctx.take_replicate_capture();
            // A test replicate that fails or diverges is recorded as a NaN
            // sub-result rather than aborting the stage: a configuration that
            // cannot survive its held-out seeds should be *penalised* (a NaN
            // test aggregate never wins), not allowed to hide the failure.
            let values = match result {
                Ok(outcome) if outcome.len() == expected => outcome.into_values(),
                _ => vec![f64::NAN; expected.max(1)],
            };
            replicates.push(ReplicateResult {
                replicate,
                seed,
                values,
                intermediates: captured,
                // Empty by construction: this context is read-only, so
                // `record_constraints` deliberately records nothing (it must not
                // touch the finished, immutable trial it is replaying).
                constraints: Vec::new(),
            });
        }
        replicates
    }

    /// `optimize` on scoped threads.
    ///
    /// Scoped rather than detached so the objective may borrow: no `'static`
    /// bound is imposed on user code.
    ///
    /// The workers share a stop flag. Any worker about to return an error sets
    /// it, and every worker checks it before asking for its next trial — so a
    /// fatal backend fault costs at most one further trial per worker instead of
    /// the whole remaining budget. For the RL workload that is hours rather
    /// than seconds of wasted compute.
    #[cfg(feature = "system")]
    fn optimize_scoped(&self, objective: &dyn Objective) -> Result<()> {
        let mut first_error = None;
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..self.parallelism)
                .map(|_| {
                    let stop = &stop;
                    scope.spawn(move || self.run_worker(objective, Some(stop)))
                })
                .collect();
            for handle in handles {
                let outcome = handle.join().unwrap_or_else(|_| {
                    // A worker that unwound past `catch_unwind` is a fault like
                    // any other: the survivors must not keep spending.
                    stop.store(true, Ordering::SeqCst);
                    Err(Error::Storage(
                        "a worker thread panicked outside the objective".into(),
                    ))
                });
                if let Err(err) = outcome
                    && first_error.is_none()
                {
                    first_error = Some(err);
                }
            }
        });
        first_error.map_or(Ok(()), Err)
    }

    /// One worker's loop: ask, evaluate, tell, repeat.
    ///
    /// `stop` is the shared cancellation flag of a parallel run (`None` for the
    /// sequential path, which has nobody to coordinate with). It is checked
    /// before each `ask` and set by this worker on the way out of an error, so
    /// the promise on [`optimize`](Study::optimize) — "the other workers finish
    /// the trial they hold first" — is true rather than aspirational.
    fn run_worker(&self, objective: &dyn Objective, stop: Option<&AtomicBool>) -> Result<()> {
        let result = self.worker_loop(objective, stop);
        if result.is_err()
            && let Some(stop) = stop
        {
            stop.store(true, Ordering::SeqCst);
        }
        result
    }

    /// The loop itself; [`run_worker`](Study::run_worker) wraps it to publish
    /// the stop flag on every exit path.
    fn worker_loop(&self, objective: &dyn Objective, stop: Option<&AtomicBool>) -> Result<()> {
        let mut lost = 0_u32;
        loop {
            if stop.is_some_and(|stop| stop.load(Ordering::SeqCst)) {
                // Another worker has failed. This one holds nothing (the trial
                // it held finished on the previous iteration), so it stops
                // without claiming a further slot.
                return Ok(());
            }
            match self.ask() {
                Ok(Some(ctx)) => {
                    lost = 0;
                    self.run_trial(objective, ctx)?;
                }
                // The budget is spent, or an exhaustive sampler has handed out
                // every point. Both are how a study ends, not how it fails.
                Ok(None) | Err(Error::SpaceExhausted) => return Ok(()),
                Err(err) if err.is_retryable() => {
                    lost += 1;
                    if lost > MAX_CONSECUTIVE_LOST_RACES {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Evaluates one trial and tells the result.
    ///
    /// The **context** decides whether the trial was pruned or paused, not the
    /// objective's return value: a scheduler's
    /// [`Decision::Prune`](crate::scheduler::Decision::Prune) /
    /// [`Decision::Pause`](crate::scheduler::Decision::Pause) is recorded on
    /// the context by [`TrialCtx::report`], and an objective that discards that
    /// call's `Result` — `let _ = ctx.report(step, &[loss]);`, a common shape in
    /// a training loop — would otherwise run to completion and be told as
    /// `Complete` with a value the scheduler had already refused. Asking the
    /// context first is what makes the decision authoritative for both shapes,
    /// and it is what ASHA relies on.
    ///
    /// [`Fork`](crate::scheduler::Decision::Fork) requests do **not** stop the
    /// trial (they spawn a sibling), so they are drained off the context and
    /// materialized into child trials *after* this trial is told, whatever its
    /// own fate.
    fn run_trial(&self, objective: &dyn Objective, mut ctx: TrialCtx<'_>) -> Result<()> {
        if self.protocol.fans() {
            return self.run_fan(objective, ctx);
        }
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let result = evaluate(objective, &mut ctx);
        // Drain fork requests before the context is consumed by a tell.
        let forks = ctx.take_forks();

        // Tell the trial its own terminal (or paused) state first.
        if ctx.is_pruned() {
            self.tell_pruned(ctx)?;
        } else if ctx.is_paused() {
            self.tell_paused(ctx)?;
        } else {
            match result {
                Ok(outcome) => {
                    let expected = self.config.directions().len();
                    if outcome.len() == expected {
                        self.tell(ctx, outcome)?;
                    } else {
                        // A shape mismatch is the objective's mistake, so it
                        // fails that trial rather than the study.
                        let message = format!(
                            "objective returned {} value(s) for a study with {expected} direction(s)",
                            outcome.len()
                        );
                        self.fail(ctx, &message, trial, attempt)?;
                    }
                }
                Err(err) if err.is_pruned() => self.tell_pruned(ctx)?,
                Err(err) if err.is_paused() => self.tell_paused(ctx)?,
                Err(err) => {
                    let message = err.to_string();
                    self.fail(ctx, &message, trial, attempt)?;
                }
            }
        }

        // Now enqueue any forked children (a bad mutation is refused loudly).
        self.materialize_forks(forks)
    }

    /// Evaluates one trial as a **fan of `k` replicates** under a
    /// [`SeedProtocol`](crate::seed_protocol::SeedProtocol).
    ///
    /// The configuration was sampled once, at ask time; this runs the objective
    /// `k` times over it, each under replicate *j*'s seed (the objective reads
    /// it through
    /// [`TrialCtx::replicate_seed`](crate::objective::TrialCtx::replicate_seed)),
    /// collects the `k` per-seed values, stores them as the trial's fan, and
    /// tells the [`Aggregate`](crate::seed_protocol::Aggregate) as the trial's
    /// objective — the one number the sampler ranks. The determinism guarantee holds
    /// exactly as for a single-seed study: the params are a pure function of
    /// `(study_seed, number, space)` and the replicate seeds are deterministic,
    /// so trial *n*'s fan is reproducible however many workers ran.
    ///
    /// # Constraints are aggregated too, and conservatively
    ///
    /// An objective that calls
    /// [`record_constraints`](crate::objective::TrialCtx::record_constraints)
    /// calls it once per replicate. Each replicate's vector is kept on its
    /// [`ReplicateResult::constraints`](crate::seed_protocol::ReplicateResult::constraints)
    /// — the analogue of keeping its per-seed objective values — and the trial's
    /// own vector is their componentwise **worst**
    /// ([`worst_constraints`]), because a configuration is feasible only if it is
    /// feasible under **every** seed. Storing the last replicate's values instead
    /// would rank a configuration that violated on two seeds out of three as
    /// feasible.
    fn run_fan(&self, objective: &dyn Objective, mut ctx: TrialCtx<'_>) -> Result<()> {
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let number = ctx.meta().number.get();
        let expected = self.config.directions().len();
        let k = self.protocol.effective_tune_seeds();

        // Env-steps consumed across the replicates run so far. Every replicate
        // adds its highest reported step the moment its capture is taken, so
        // this is correct on *every* exit path — success, and the fail/prune
        // early-returns that a fan can take mid-way (a diverged RL replicate is
        // normal, A.4).
        let mut consumed: u64 = 0;
        let mut replicates = Vec::with_capacity(k);
        for replicate in 0..k {
            let index = u32::try_from(replicate).unwrap_or(u32::MAX);
            let seed = self.protocol.tune_seed(self.config.seed(), number, index);
            ctx.begin_replicate(index, seed);
            let result = evaluate(objective, &mut ctx);
            let captured = ctx.take_replicate_capture();
            let recorded = ctx.take_replicate_constraints();
            consumed =
                consumed.saturating_add(captured.iter().map(|(step, _)| *step).max().unwrap_or(0));
            match result {
                Ok(outcome) if outcome.len() == expected => {
                    replicates.push(ReplicateResult {
                        replicate: index,
                        seed,
                        values: outcome.into_values(),
                        intermediates: captured,
                        constraints: recorded.unwrap_or_default(),
                    });
                }
                Ok(outcome) => {
                    let message = format!(
                        "objective returned {} value(s) for a study with {expected} direction(s) \
                         (replicate {index})",
                        outcome.len()
                    );
                    self.charge_fan_fidelity(trial, consumed, expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
                // A replicate that signals a prune (no scheduler does, but
                // an objective may) prunes the whole fan: per-replicate pruning
                // is not supported. A pruned fan writes no aggregate, so its objective
                // value is absent — the honest answer for a fan cut short. Its
                // partial fidelity is deliberately NOT charged: the only way to
                // record it is a trial-level intermediate, which a Pruned trial
                // would then adopt as its objective value, corrupting the
                // absent-objective semantics. A pruned fan's uncounted steps are
                // a documented, `max_trials`-bounded limitation.
                Err(err) if err.is_pruned() => return self.tell_pruned(ctx),
                Err(err) => {
                    let message = format!("replicate {index}: {err}");
                    self.charge_fan_fidelity(trial, consumed, expected);
                    return self.fail(ctx, &message, trial, attempt);
                }
            }
        }

        // Aggregate per objective dimension, then persist the fan and tell.
        let rows: Vec<Vec<f64>> = replicates.iter().map(|r| r.values.clone()).collect();
        let aggregate = match aggregate_columns(&rows, self.protocol.aggregate()) {
            Ok(values) => values,
            Err(err) => {
                let message = err.to_string();
                self.charge_fan_fidelity(trial, consumed, expected);
                return self.fail(ctx, &message, trial, attempt);
            }
        };
        // Record the fan's total consumed fidelity as one trial-level
        // intermediate so a `max_fidelity_units` budget — an env-step cap, the
        // first-class RL knob — counts all `k` replicates. Per-replicate
        // reports live on the fan blob and never reach storage, so without this
        // a fanned study's fidelity budget is a silent no-op (a `k`-fan actually
        // burns `k`× the steps). Guarded by `> 0` so a fan that reported no
        // intermediate steps records nothing.
        if consumed > 0
            && let Err(err) = self.storage.report(trial, consumed, &aggregate)
        {
            let message = err.to_string();
            return self.fail(ctx, &message, trial, attempt);
        }
        // The fan's constraint aggregate, written **before** the tell — `finish`
        // reads the trial's constraint blob to fill `FrozenTrial::constraints`
        // for `after_trial`, so a sampler that ranks feasibility-first must find
        // the aggregate already there.
        // No `charge_fan_fidelity` on this path — the report above already
        // recorded the fan's consumed steps, and charging twice would overwrite
        // that intermediate with the `NaN` marker.
        if let Err(err) = self.store_fan_constraints(trial, &replicates) {
            let message = err.to_string();
            return self.fail(ctx, &message, trial, attempt);
        }
        if let Err(err) = self.store_fan(trial, &ReplicateFan::from_tune(replicates)) {
            let message = err.to_string();
            return self.fail(ctx, &message, trial, attempt);
        }
        self.tell(ctx, aggregate.into())
    }

    /// Writes a fanned trial's constraint values: the componentwise **worst**
    /// over its replicates ([`worst_constraints`]).
    ///
    /// A no-op when no replicate recorded anything, so an unconstrained fanned
    /// study writes no constraint state — exactly like an unconstrained
    /// single-seed one.
    fn store_fan_constraints(&self, trial: TrialId, replicates: &[ReplicateResult]) -> Result<()> {
        let per_replicate: Vec<&[f64]> = replicates
            .iter()
            .map(|replicate| replicate.constraints.as_slice())
            .collect();
        let worst = worst_constraints(&per_replicate);
        if worst.is_empty() {
            return Ok(());
        }
        self.storage
            .put_state(constraint_scope(self.id, trial), constraint_blob(worst)?)
    }

    /// Charges a *failing* fan's consumed env-steps to the fidelity budget.
    ///
    /// A fanned trial's per-replicate reports never reach storage, so a fan
    /// that ends `Failed` mid-way would otherwise contribute nothing to
    /// [`max_fidelity_units`](crate::study::Budget) even though its replicates
    /// ran — inconsistent with the single-seed path, where a failed trial's
    /// reports are already durable. This records the consumed steps as one
    /// trial-level intermediate (best-effort: a storage fault here must not
    /// mask the real failure that is about to be recorded). It is safe only for
    /// the `Failed` path, where `objective_value` ignores intermediates; a
    /// `Pruned` fan must not use it (it would adopt the marker as its value).
    fn charge_fan_fidelity(&self, trial: TrialId, consumed: u64, expected: usize) {
        if consumed > 0 {
            let marker = vec![f64::NAN; expected.max(1)];
            let _ = self.storage.report(trial, consumed, &marker);
        }
    }

    /// Records a failure and re-enqueues the configuration if it may retry.
    ///
    /// The re-enqueue happens when the failure is *observed*, which under
    /// parallelism is thread-scheduling dependent — the caveat
    /// [`RetryPolicy`] documents. It is not fixable by locking here: the
    /// ordering is in the observation, not in the queue.
    fn fail(&self, ctx: TrialCtx<'_>, message: &str, trial: TrialId, attempt: u32) -> Result<()> {
        self.tell_failed(ctx, message)?;
        if attempt >= self.retry.max_retries {
            return Ok(());
        }
        // The *same* parameters, taken from the record rather than
        // reconstructed, so a retry cannot drift from what actually ran.
        let params = self.storage.get_trial(trial)?.params;
        self.lock_queue()?
            .push_back((TrialTemplate::fixed(params), attempt + 1, Some(trial)));
        Ok(())
    }

    // ----------------------------------------------------------------- private

    /// The callbacks every terminal state runs, in order.
    fn finish(&self, trial: TrialId) -> Result<()> {
        // A trial ending is a decision point, so it gets its own single sync —
        // and it happens after the transition, so the snapshot the sampler and
        // the scheduler see already contains the finished trial.
        let view = self.view()?;
        let mut frozen = self.storage.get_trial(trial)?;
        // Fan visibility: for a fanned study, hand the scheduler (and the
        // sampler) the finishing trial's per-seed replicates through the
        // otherwise-empty `FrozenTrial::replicates`, so a fan-aware decision can
        // read the per-seed samples at trial end. Gated on `fans()`, so a
        // single-seed study pays nothing and sees the identical empty-replicates
        // snapshot it always did.
        if self.protocol.fans()
            && let Some(fan) = self.trial_fan(trial)?
        {
            frozen.replicates = fan.tune;
        }
        // Constraint visibility, the same channel and the same shape: a
        // trial's constraint values live in a typed blob because the frozen
        // `Storage` seam cannot write them onto the record, so the loop copies
        // them onto the finishing trial for `after_trial` — which is how
        // `Nsga2` ranks feasibility-first. Gated on the flag, so a study that
        // never records a constraint pays nothing and sees the identical
        // empty-constraints snapshot it always did.
        if self.constraints_recorded.load(Ordering::SeqCst)
            && let Some(values) = self.trial_constraints(trial)?
        {
            frozen.constraints = values;
        }
        self.sampler.after_trial(&view, &frozen)?;
        let commands = self.scheduler.on_trial_end(&view, &frozen)?;

        // Persist sampler and scheduler state after the callbacks that mutate
        // it. A stateless seam returns `None` and nothing is written — no
        // blob, no journal op, no behaviour change — so this is free for every
        // built-in sampler and scheduler.
        self.persist_seam_state()?;

        // Execute the scheduler's commands. `ResumeTrial` wakes a paused trial
        // by queueing it for the next `ask`, which re-drives it from its
        // checkpoint — the execution of what earlier stages could only
        // refuse.
        for command in commands {
            match command {
                Command::ResumeTrial(target) => self.resume_command(target)?,
            }
        }
        Ok(())
    }

    /// Reads the persisted sampler and scheduler state and restores it into the
    /// seams — once, on study construction or resume.
    ///
    /// Reads [`Scope::Sampler`] and [`Scope::Scheduler`] and, when a blob is
    /// present, hands it to
    /// [`Sampler::restore_state`](crate::sampler::Sampler::restore_state) /
    /// [`Scheduler::restore_state`](crate::scheduler::Scheduler::restore_state).
    /// For a freshly created study both scopes are empty and this is a no-op;
    /// for a resumed one it is what lets a stateful sampler (CMA-ES) or scheduler
    /// (PBT) continue with the exact state the previous handle left behind. A
    /// stateless seam ignores the call (its `restore_state` default is a no-op).
    fn restore_seam_state(&self) -> Result<()> {
        if let Some(blob) = self.storage.get_state(Scope::Sampler(self.id))? {
            self.sampler.restore_state(&blob)?;
        }
        if let Some(blob) = self.storage.get_state(Scope::Scheduler(self.id))? {
            self.scheduler.restore_state(&blob)?;
        }
        Ok(())
    }

    /// Persists the sampler's and scheduler's state to their scopes, if they
    /// have any.
    ///
    /// Called after a decision point that may have mutated a stateful seam
    /// (a terminal [`finish`](Study::finish), or a
    /// [`tell_paused`](Study::tell_paused) whose pause decision was reached in
    /// `on_report`). A seam that returns `Some` has its blob written to
    /// [`Scope::Sampler`] / [`Scope::Scheduler`]; a stateless one returns `None`
    /// and nothing is written — no blob, no cost, no behaviour change. This is
    /// what makes a stateful sampler survive a study torn down and resumed, and
    /// its restore exact through a journal state blob carrying floats
    /// state.
    fn persist_seam_state(&self) -> Result<()> {
        if let Some(blob) = self.sampler.state()? {
            self.storage.put_state(Scope::Sampler(self.id), blob)?;
        }
        if let Some(blob) = self.scheduler.state()? {
            self.storage.put_state(Scope::Scheduler(self.id), blob)?;
        }
        Ok(())
    }

    /// Queues a paused trial to be resumed — the execution of a terminal-path
    /// [`Command::ResumeTrial`](crate::scheduler::Command::ResumeTrial).
    ///
    /// The wake itself (the `Paused -> Running` transition) happens in
    /// [`try_resume`](Study::try_resume) when a worker claims the work, so it is
    /// atomic with picking the trial up; this only records the intent.
    ///
    /// # Idempotent under parallelism (FIX D)
    ///
    /// [`decide_resume`](crate::scheduler::FreezeThaw) is a pure function of the
    /// [`StudyView`], so two workers finishing near-simultaneously can both name
    /// the same best paused trial. The dispatch is therefore idempotent:
    ///
    /// - **[`Paused`](TrialState::Paused)** — the trial is queued, but only if it
    ///   is not queued already, so a doubled command cannot enqueue it twice.
    /// - **[`Running`](TrialState::Running)** — another worker has already woken it
    ///   (`Paused -> Running`) between the pure decision and here. This is a
    ///   benign race, skipped cleanly — not an error — exactly as a lost
    ///   `try_transition` yields `Ok(false)` rather than failing
    ///   [`try_resume`](Study::try_resume)'s
    ///   atomic CAS already guarantees the wake happens exactly once.
    /// - **any other state** (terminal, or still `Waiting`) — the trial was never
    ///   resumable, which is a scheduler *bug* rather than a race, so it is
    ///   refused loudly.
    fn resume_command(&self, target: TrialId) -> Result<()> {
        match self.storage.get_trial(target)?.state {
            TrialState::Paused => self.push_resume_deduped(target),
            TrialState::Running => Ok(()),
            other => Err(Error::Scheduler(format!(
                "Command::ResumeTrial({target}) names a trial in {other:?}, not Paused; only a \
                 paused trial can be resumed"
            ))),
        }
    }

    /// Consults the scheduler for a paused trial to wake on a **freed work slot**
    /// and resumes it if one is offered (FIX B) — the slot-driven companion to the
    /// `on_trial_end` resume [`ask`](Study::ask) runs before it would start fresh
    /// work.
    ///
    /// Each offered target came from the scheduler's read of the *paused* trials
    /// in this very view, so a target that is no longer paused by the time it is
    /// enqueued is only a concurrent wake by another worker — skipped silently
    /// (via [`enqueue_resume_if_paused`](Study::enqueue_resume_if_paused)) rather
    /// than refused, since the scheduler did nothing wrong. Whatever is genuinely
    /// still paused is then drained by [`try_resume`](Study::try_resume). Returns
    /// the resumed trial's context, or `Ok(None)` when the scheduler offers
    /// nothing (the default and the common case) or every offer lost its wake.
    fn try_scheduler_resume(&self, view: &StudyView, now: u64) -> Result<Option<TrialCtx<'_>>> {
        for command in self.scheduler.resume_candidates(view)? {
            match command {
                Command::ResumeTrial(target) => self.enqueue_resume_if_paused(target)?,
            }
        }
        self.try_resume(now)
    }

    /// Queues `target` for resume only if it is still [`Paused`](TrialState::Paused),
    /// deduped — the lenient enqueue the slot-driven path (FIX B) uses.
    ///
    /// Unlike [`resume_command`](Study::resume_command) a non-paused target is
    /// never an error here: the slot-driven candidate is read from a live view of
    /// the paused set, so a target that has since been woken or finished is a
    /// benign race, not a scheduler bug.
    fn enqueue_resume_if_paused(&self, target: TrialId) -> Result<()> {
        if self.storage.get_trial(target)?.state == TrialState::Paused {
            self.push_resume_deduped(target)?;
        }
        Ok(())
    }

    /// Pushes `target` onto the resume queue unless it is already queued.
    ///
    /// The de-duplication half of the idempotent resume dispatch (FIX D): a trial
    /// named for resume more than once — a doubled command, or two workers'
    /// decisions — is enqueued once, so [`try_resume`](Study::try_resume) never
    /// pops a stale second copy.
    fn push_resume_deduped(&self, target: TrialId) -> Result<()> {
        let mut queue = self.lock_resume_queue()?;
        if !queue.contains(&target) {
            queue.push_back(target);
        }
        Ok(())
    }

    /// Records why a trial that never started was abandoned.
    ///
    /// Best effort by design: the caller is already returning `cause`, and a
    /// secondary storage fault must not replace it. An abandoned trial keeps
    /// its number and stays `Waiting`, where it is invisible to samplers
    /// ([`StudyView::visible`]) and to pending-trial repulsion
    /// ([`StudyView::running`]).
    fn abandon(&self, trial: TrialId, cause: Error) -> Error {
        let _ = self.storage.set_error(trial, &cause.to_string());
        cause
    }

    /// Persists a trial's replicate fan as a typed state blob on its own scope.
    ///
    /// This is the frozen-trait-respecting home for the per-seed sub-results:
    /// the [`Storage`] trait has no method to write them onto the trial record,
    /// so — exactly as retry lineage is stored — they ride
    /// [`put_state`](Storage::put_state) on
    /// [`Scope::Trial`](crate::storage::Scope). A state write is legal on a
    /// finished trial (it is not a trial mutation), which is what lets the
    /// re-evaluation stage attach test replicates after the trial is
    /// `Complete`.
    fn store_fan(&self, trial: TrialId, fan: &ReplicateFan) -> Result<()> {
        let blob = StateBlob::encode(FAN_BLOB_KIND, FAN_BLOB_VERSION, fan)?;
        self.storage.put_state(Scope::Trial(trial), blob)
    }

    /// Claims one trial slot, or reports the trial budget spent.
    ///
    /// A compare-and-swap rather than a check-then-increment: two threads must
    /// not both see the last slot free.
    fn claim_trial_slot(&self) -> bool {
        let Some(limit) = self.budget.max_trials else {
            self.reserved.fetch_add(1, Ordering::SeqCst);
            return true;
        };
        let mut current = self.reserved.load(Ordering::SeqCst);
        loop {
            if current >= limit {
                return false;
            }
            match self.reserved.compare_exchange_weak(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }

    /// Returns a claimed trial slot to the budget.
    ///
    /// Called only when an [`ask`](Study::ask) that claimed a slot then failed
    /// before starting a trial this handle owns: the slot was reserved but
    /// nothing was evaluated against it, so a flaky backend must not be able to
    /// silently shrink the study below its `max_trials`. Saturating at zero,
    /// because releasing more than was claimed would let the budget run away —
    /// though by construction a release always pairs with an earlier claim.
    ///
    /// An unbounded budget still counts (the claim was still made), so the two
    /// stay balanced whether or not `max_trials` is set.
    fn release_trial_slot(&self) {
        let mut current = self.reserved.load(Ordering::SeqCst);
        while current > 0 {
            match self.reserved.compare_exchange_weak(
                current,
                current - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return,
                Err(observed) => current = observed,
            }
        }
    }

    /// Resumes a paused trial from its checkpoint, if one is queued.
    ///
    /// Drains the resume queue (populated by
    /// [`resume_command`](Study::resume_command)), wakes the trial
    /// `Paused -> Running` and returns a context that **replays** its recorded
    /// configuration (so nothing is re-sampled or re-written) and carries the
    /// trial's own latest checkpoint reference for the objective to restore
    /// from. A lost wake — another worker resumed or failed it first, or it is
    /// no longer paused — is skipped, and the next queued resume is tried.
    ///
    /// `Ok(None)` means nothing is waiting to resume, which is the common case;
    /// the caller then creates a fresh trial instead.
    fn try_resume(&self, now: u64) -> Result<Option<TrialCtx<'_>>> {
        loop {
            let Some(target) = self.lock_resume_queue()?.pop_front() else {
                return Ok(None);
            };
            if self
                .storage
                .try_transition(target, TrialState::Paused, TrialState::Running)?
            {
                self.storage.heartbeat(target, now)?;
                return self.build_resume_ctx(target).map(Some);
            }
            // Lost the wake (already resumed/failed by someone else); try the
            // next queued resume rather than giving up.
        }
    }

    /// Builds the replay context for a just-woken paused trial.
    ///
    /// The trial's recorded parameters become `fixed` and the context is
    /// read-only over them, so a `suggest` replays the exact recorded value
    /// without a redundant `write_params` (the sampler is not consulted — the
    /// configuration is settled). The trial resumes from its **own** latest
    /// checkpoint reference, exposed through
    /// [`TrialCtx::parent_checkpoint`](crate::objective::TrialCtx::parent_checkpoint).
    fn build_resume_ctx(&self, target: TrialId) -> Result<TrialCtx<'_>> {
        let view = self.view()?;
        let record = self.storage.get_trial(target)?;
        let meta = record.meta(self.config.seed());
        let (checkpoint, checkpoint_step) = match self.latest_checkpoint_at(target)? {
            Some((step, reference)) => (Some(reference), Some(step)),
            None => (None, None),
        };
        Ok(TrialCtx::new(
            meta,
            self.config.seed(),
            &self.budget,
            TrialRuntime {
                study: self.id,
                storage: &*self.storage,
                sampler: &*self.sampler,
                scheduler: &*self.scheduler,
                clock: &*self.clock,
                view,
                space: SpaceSchema::empty(),
                relative: Assignment::new(),
                fixed: record.params,
                resolved: Assignment::new(),
                recorded: std::collections::BTreeMap::new(),
                attempt: 0,
                pruned: false,
                paused: false,
                forks: Vec::new(),
                parent_checkpoint: checkpoint,
                parent_step: checkpoint_step,
                fan: None,
                constraints_recorded: &self.constraints_recorded,
                // A resumed trial is live, not finished: only its *parameters*
                // are settled, and it may still record constraints and
                // checkpoints as it runs.
                writes: WriteScope::ParamsSettled,
            },
        ))
    }

    /// Materializes the [`Fork`](crate::scheduler::Decision::Fork) requests a
    /// trial collected into child trials on the template queue.
    ///
    /// Each child inherits the parent's full configuration with the fork's
    /// mutation applied, carries the parent reference for lineage, and starts
    /// from the parent's checkpoint (resolved at ask time). A mutation that is
    /// not scalar is refused loudly — see
    /// [`build_fork_template`](Study::build_fork_template).
    fn materialize_forks(&self, forks: Vec<ForkRequest>) -> Result<()> {
        for fork in forks {
            let child = self.build_fork_template(fork.parent, &fork.mutation)?;
            self.lock_queue()?.push_back((child, 0, None));
        }
        Ok(())
    }

    /// Builds a fork child's template: the parent's parameters with `mutation`
    /// applied, and the parent recorded as lineage.
    ///
    /// The child's `fixed` parameters are the parent's params overridden by the
    /// mutation, so the child reproduces the parent's configuration and only the
    /// perturbed dimensions differ (PBT exploit-and-explore). The parent
    /// reference rides [`TrialTemplate::parent`] into
    /// [`FrozenTrial::parent`](crate::trial::FrozenTrial::parent).
    ///
    /// # Scalar mutations only
    ///
    /// A fork child resumes from the parent's checkpoint, so a mutation may only
    /// perturb **scalar** (numeric) hyperparameters — a learning rate, a clip
    /// range. A categorical or boolean mutation changes the *shape* of the
    /// model (its architecture, which components exist), and the parent
    /// checkpoint would not load into it; such
    /// a mutation is refused with [`Error::InvalidSpace`] rather than producing
    /// a child that cannot start.
    fn build_fork_template(&self, parent: TrialId, mutation: &Assignment) -> Result<TrialTemplate> {
        for (name, value) in mutation {
            if !is_scalar_mutation(value) {
                return Err(Error::InvalidSpace(format!(
                    "fork mutation for `{name}` is {value:?}, which is not a scalar: a fork may \
                     only perturb continuous hyperparameters — a shape (categorical/boolean) \
                     parameter is resume-blocked because the parent checkpoint would not load \
                     (https://andrejorsula.github.io/atune/latest/howto/population-based-training/)"
                )));
            }
        }
        let mut params = self.storage.get_trial(parent)?.params;
        for (name, value) in mutation {
            params.insert(name.clone(), *value);
        }
        Ok(TrialTemplate::fork(parent, params))
    }

    /// The next queued template, if any, with its attempt number.
    fn next_template(&self) -> Result<Option<Queued>> {
        Ok(self.lock_queue()?.pop_front())
    }

    /// Returns a template that was taken but never spent.
    ///
    /// It goes to the **front**, because it was the front: an `ask` that failed
    /// must not reorder what the user enqueued. Best effort by design — the
    /// caller is already returning the real error, and a poisoned queue lock
    /// must not replace it. (Under `parallelism > 1` a restore can still land
    /// behind a template another worker took in the meantime; the queue is
    /// order-dependent under parallelism anyway, which is exactly what
    /// [`enqueue`](Study::enqueue) documents.)
    fn restore_template(&self, queued: Queued) {
        if let Ok(mut queue) = self.queue.lock() {
            queue.push_front(queued);
        }
    }

    /// Locks the view, reporting poisoning as a storage fault.
    fn lock_view(&self) -> Result<std::sync::MutexGuard<'_, StudyView>> {
        self.view
            .lock()
            .map_err(|_| Error::Storage("the study view lock is poisoned".into()))
    }

    /// Locks the template queue, reporting poisoning as a storage fault.
    fn lock_queue(&self) -> Result<std::sync::MutexGuard<'_, VecDeque<Queued>>> {
        self.queue
            .lock()
            .map_err(|_| Error::Storage("the study queue lock is poisoned".into()))
    }

    /// Locks the resume queue, reporting poisoning as a storage fault.
    fn lock_resume_queue(&self) -> Result<std::sync::MutexGuard<'_, VecDeque<TrialId>>> {
        self.resume_queue
            .lock()
            .map_err(|_| Error::Storage("the study resume queue lock is poisoned".into()))
    }
}

/// `true` if `value` is a scalar (numeric) parameter a fork may perturb.
///
/// Continuous hyperparameters ([`F64`](ParamValue::F64), [`I64`](ParamValue::I64))
/// are scalar. A categorical or boolean value selects a *shape* — an
/// architecture, whether a component exists — which a fork must not change,
/// because the parent checkpoint the child resumes from would not load
/// into it.
const fn is_scalar_mutation(value: &ParamValue) -> bool {
    matches!(value, ParamValue::F64(_) | ParamValue::I64(_))
}

/// Runs the objective, catching a panic where the platform allows it.
#[cfg(feature = "system")]
fn evaluate(objective: &dyn Objective, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    // `AssertUnwindSafe` is the honest annotation here: the context *is*
    // mutated before the panic, and that is fine — the only thing done with it
    // afterwards is recording the trial as failed.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| objective.evaluate(ctx)))
        .unwrap_or_else(|payload| Err(Error::objective(ObjectivePanic(describe_panic(&payload)))))
}

/// Runs the objective. A panic cannot be caught in this configuration.
#[cfg(not(feature = "system"))]
fn evaluate(objective: &dyn Objective, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    objective.evaluate(ctx)
}

/// The message of a caught panic, when it has one.
#[cfg(feature = "system")]
fn describe_panic(payload: &Box<dyn core::any::Any + Send>) -> String {
    payload.downcast_ref::<&str>().map_or_else(
        || {
            payload
                .downcast_ref::<String>()
                .map_or_else(|| "panicked".to_owned(), Clone::clone)
        },
        |message| (*message).to_owned(),
    )
}

/// The error recorded for a trial whose objective panicked.
#[cfg(feature = "system")]
#[derive(Debug)]
struct ObjectivePanic(String);

#[cfg(feature = "system")]
impl core::fmt::Display for ObjectivePanic {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "objective panicked: {}", self.0)
    }
}

#[cfg(feature = "system")]
impl core::error::Error for ObjectivePanic {}

/// The fidelity a study has consumed, in its declared
/// [`ResourceUnit`](crate::study::ResourceUnit).
///
/// Each trial is charged its highest reported step, which is what "fidelity
/// units spent on this configuration" means for a run that reports
/// monotonically. Saturating, because a budget must never wrap.
fn fidelity_used(view: &StudyView) -> u64 {
    view.all()
        .map(|trial| {
            trial
                .intermediates
                .iter()
                .map(|(step, _)| *step)
                .max()
                .unwrap_or(0)
        })
        .fold(0_u64, u64::saturating_add)
}

/// Builds a [`Study`], injecting the handles it drives.
///
/// Every seam is injected and every default is stated: a study never
/// constructs a clock, reaches for the system time, or picks a storage backend
/// on the caller's behalf.
///
/// | Knob | Default |
/// |---|---|
/// | storage | [`MemStorage`](crate::storage::MemStorage) — in memory, nothing survives the process |
/// | sampler | [`Random`] |
/// | scheduler | [`NopScheduler`] — nothing is ever pruned |
/// | clock | [`SystemClock`](crate::clock::SystemClock) with the `system` feature, otherwise a [`ManualClock`](crate::clock::ManualClock) frozen at `0` |
/// | worker | `WorkerId(0)` |
/// | budget | [`Budget::unbounded`] |
/// | parallelism | `1` |
/// | retry policy | [`RetryPolicy::none`] |
///
/// ```
/// use atune_core::clock::ManualClock;
/// use atune_core::sampler::Grid;
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
/// use atune_core::study::{Study, StudyConfig};
/// use std::sync::Arc;
///
/// let space = SpaceSchema::new([
///     ParamSpec::new("opt", Distribution::cat_labels(["adam", "sgd"])?)?,
/// ])?;
/// let study = Study::builder()
///     .sampler(Arc::new(Grid::new(space.clone())?))
///     .clock(Arc::new(ManualClock::new(0)))
///     .create(StudyConfig::new("grid").with_space(space))?;
///
/// assert_eq!(study.trial_count()?, 0);
/// # Ok::<(), atune_core::Error>(())
/// ```
pub struct StudyBuilder {
    /// The backend the study is created in or loaded from; in-memory if unset.
    storage: Option<Arc<dyn Storage>>,
    /// Overrides the default [`Random`] sampler.
    sampler: Option<Arc<dyn Sampler>>,
    /// Overrides the default [`NopScheduler`].
    scheduler: Option<Arc<dyn Scheduler>>,
    /// Overrides the default clock.
    clock: Option<Arc<dyn Clock>>,
    /// This handle's worker identity.
    worker: WorkerId,
    /// What the study may spend.
    budget: Budget,
    /// How many trials to evaluate at once.
    parallelism: usize,
    /// What a failed trial costs before it is abandoned.
    retry: RetryPolicy,
    /// A multi-seed protocol to write into a **newly created** study's config.
    ///
    /// `None` means "leave the config's protocol as it is". It is consulted only
    /// by [`create`](StudyBuilder::create) — [`load`](StudyBuilder::load) takes
    /// the stored config's protocol, so the config is the single source of truth.
    protocol: Option<SeedProtocol>,
}

impl core::fmt::Debug for StudyBuilder {
    /// The knobs; the seam handles are opaque by design.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudyBuilder")
            .field("worker", &self.worker)
            .field("budget", &self.budget)
            .field("parallelism", &self.parallelism)
            .field("retry", &self.retry)
            .field("protocol", &self.protocol)
            .finish_non_exhaustive()
    }
}

impl Default for StudyBuilder {
    /// As [`new`](StudyBuilder::new).
    fn default() -> Self {
        Self::new()
    }
}

impl StudyBuilder {
    /// Starts a builder with every seam at its default.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            storage: None,
            sampler: None,
            scheduler: None,
            clock: None,
            worker: WorkerId::new(0),
            budget: Budget::unbounded(),
            parallelism: 1,
            retry: RetryPolicy::none(),
            protocol: None,
        }
    }

    /// Uses `storage` as the study's backend.
    ///
    /// **In-memory by default**: a study built without this call runs against a
    /// fresh [`MemStorage`](crate::storage::MemStorage), which is right for a
    /// first program, a test and a study whose results are read before the
    /// process exits — and wrong for anything durable, resumable or shared
    /// between processes. Call this for those.
    #[must_use]
    pub fn storage(mut self, storage: Arc<dyn Storage>) -> Self {
        self.storage = Some(storage);
        self
    }

    /// Uses `sampler` instead of [`Random`].
    #[must_use]
    pub fn sampler(mut self, sampler: Arc<dyn Sampler>) -> Self {
        self.sampler = Some(sampler);
        self
    }

    /// Uses `scheduler` instead of [`NopScheduler`].
    #[must_use]
    pub fn scheduler(mut self, scheduler: Arc<dyn Scheduler>) -> Self {
        self.scheduler = Some(scheduler);
        self
    }

    /// Uses `clock` as the study's only source of time.
    #[must_use]
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Names this handle among the study's workers.
    ///
    /// **Reserved, and unwritten.** The identity is carried by the handle
    /// and readable through [`Study::worker`], but nothing stamps it onto a
    /// trial record: the frozen [`Storage`] seam has no method that could, and
    /// that extension is deferred. Until then
    /// [`FrozenTrial::worker`](crate::trial::FrozenTrial::worker) is `None` on
    /// every trial this crate produces — the same situation as
    /// [`FrozenTrial::retries`](crate::trial::FrozenTrial::retries), whose
    /// lineage the loop records as typed state instead (see [`RetryRecord`]).
    /// Journal storage brings heartbeat-driven fail-over, which is the feature that
    /// needs "who owns this trial" to be durable — and is therefore the
    /// release that gives this field a writer.
    #[must_use]
    pub const fn worker(mut self, worker: WorkerId) -> Self {
        self.worker = worker;
        self
    }

    /// Limits what the study may spend.
    #[must_use]
    pub const fn budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Evaluates `n` trials at once.
    ///
    /// `n <= 1` is sequential and spawns nothing, which is the only form
    /// available on `wasm32-unknown-unknown`; `n > 1` needs the `system`
    /// feature and is rejected by [`Study::optimize`] without it.
    #[must_use]
    pub const fn parallelism(mut self, n: usize) -> Self {
        self.parallelism = n;
        self
    }

    /// Re-enqueues failed configurations according to `policy`.
    #[must_use]
    pub const fn retry_policy(mut self, policy: RetryPolicy) -> Self {
        self.retry = policy;
        self
    }

    /// Evaluates each trial as a multi-seed fan under `protocol`.
    ///
    /// The default is [`SeedProtocol::new`] (single-seed, no fan), which takes
    /// the ordinary one-evaluation-per-trial path. A protocol with a fan width
    /// above one turns a trial into `k` replicates of the same configuration
    /// under `k` seeds, aggregated into the sampler-visible objective
    /// ([multi-seed
    /// protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)). See
    /// [`Study::reevaluate`] for the final held-out-seed stage.
    ///
    /// # This applies only when [`create`](StudyBuilder::create)-ing
    ///
    /// The protocol is a persisted property of the study
    /// ([`StudyConfig::seed_protocol`]): `create` writes what you set here into
    /// the config it stores, and the study evaluates trials under it. On
    /// [`load`](StudyBuilder::load) this setting is **ignored** — a resumed study
    /// takes the protocol from its stored config, so it can never silently mix a
    /// fanned study's aggregate objective with fan-free raw draws. Passing a
    /// protocol here and then `load`-ing is therefore a no-op, not an override.
    #[must_use]
    pub const fn seed_protocol(mut self, protocol: SeedProtocol) -> Self {
        self.protocol = Some(protocol);
        self
    }

    /// Creates a new study in storage.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the configuration does not validate;
    /// [`Error::Conflict`] if the backend enforces unique names and the name
    /// is taken; [`Error::Storage`] on a backend fault.
    pub fn create(mut self, cfg: StudyConfig) -> Result<Study> {
        // The protocol is a persisted property of the study: fold a builder-set
        // protocol into the config *before* it is stored, so it is written to
        // the backend and restored on every later resume. If none was set here,
        // the config keeps whatever protocol it already carries.
        let cfg = match self.protocol.take() {
            Some(protocol) => cfg.with_seed_protocol(protocol),
            None => cfg,
        };
        let storage = self.backend();
        let id = storage.create_study(cfg.clone())?;
        let view = StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        let study = self.assemble(id, cfg, view, 0);
        // A fresh study has no persisted seam state, so this is a no-op — but it
        // is the same call the resume path makes, so the two are symmetric and a
        // stateful sampler/scheduler is restored the moment it exists.
        study.restore_seam_state()?;
        Ok(study)
    }

    /// Loads an existing study — the resume path.
    ///
    /// The configuration (and therefore the seed **and the
    /// [`SeedProtocol`](crate::seed_protocol::SeedProtocol)**) comes from
    /// storage, so a second handle reproduces the first one's sampling *and* its
    /// per-trial fan: a study created with a `k`-seed fan resumes as a `k`-seed
    /// fan even from a plain builder that set no protocol. Any protocol passed to
    /// this builder via [`seed_protocol`](StudyBuilder::seed_protocol) is
    /// ignored. Trial numbering continues where storage left it, and the trial
    /// budget counts the trials already in the study.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does not exist; [`Error::Storage`] on
    /// a backend fault.
    pub fn load(mut self, id: StudyId) -> Result<Study> {
        let storage = self.backend();
        let cfg = storage.study_config(id)?;
        let mut view = StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        let (deltas, cursor) = storage.sync(id, crate::storage::Cursor::BEGIN)?;
        // Folded rather than counted: a backend is free to emit one delta per
        // *mutation*, so `deltas.len()` is not the trial count. The handle
        // starts warm on this view, which is also one fewer read later.
        view.apply(deltas, cursor)?;
        let existing = u64::try_from(view.len()).unwrap_or(u64::MAX);
        let study = self.assemble(id, cfg, view, existing);
        // The resume path: read the persisted sampler and scheduler state back
        // and hand it to the seams, so a stateful sampler (CMA-ES) or scheduler
        // (PBT) continues from exactly where the previous handle left off.
        study.restore_seam_state()?;
        Ok(study)
    }

    /// The chosen backend, defaulting to a fresh in-memory one.
    ///
    /// Resolved once and memoized, so that `create`/`load` and `assemble` can
    /// never end up talking to two different default backends.
    fn backend(&mut self) -> Arc<dyn Storage> {
        Arc::clone(
            self.storage
                .get_or_insert_with(|| Arc::new(crate::storage::MemStorage::new())),
        )
    }

    /// Builds the handle once the study's identity and configuration are known.
    fn assemble(
        mut self,
        id: StudyId,
        cfg: StudyConfig,
        view: StudyView,
        existing_trials: u64,
    ) -> Study {
        let storage = self.backend();
        Study {
            id,
            storage,
            sampler: self.sampler.unwrap_or_else(|| Arc::new(Random::new())),
            scheduler: self
                .scheduler
                .unwrap_or_else(|| Arc::new(NopScheduler::new())),
            clock: self.clock.unwrap_or_else(default_clock),
            worker: self.worker,
            budget: self.budget,
            parallelism: self.parallelism,
            retry: self.retry,
            // The config is the source of truth for the protocol; a builder-set
            // protocol was already folded into `cfg` by `create`, and `load`
            // took `cfg` from storage. Either way it rides the config from here.
            protocol: cfg.seed_protocol(),
            config: cfg,
            view: Mutex::new(view),
            queue: Mutex::new(VecDeque::new()),
            resume_queue: Mutex::new(VecDeque::new()),
            reserved: AtomicU64::new(existing_trials),
            constraints_recorded: AtomicBool::new(false),
        }
    }
}

/// The clock a study uses when the caller injects none.
///
/// The wall clock where there is one; a clock frozen at `0` where there is
/// not, because `wasm32-unknown-unknown` has no time and a study must still
/// build there.
fn default_clock() -> Arc<dyn Clock> {
    #[cfg(feature = "system")]
    {
        Arc::new(crate::clock::SystemClock::new())
    }
    #[cfg(not(feature = "system"))]
    {
        Arc::new(crate::clock::ManualClock::new(0))
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod carryover_tests {
    //! A failed `ask` must not burn a
    //! `max_trials` slot. `ask` claims
    //! a slot before it starts the trial, and every error path now returns it,
    //! so a study with a flaky backend still runs its whole budget.

    use super::Study;
    use crate::clock::ManualClock;
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId};
    use crate::space::{Distribution, ParamValue};
    use crate::storage::{Cursor, MemStorage, Scope, StateBlob, Storage};
    use crate::study::{Budget, StudyConfig};
    use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// [`MemStorage`] whose first `n` `create_trial` calls fault, once each.
    #[derive(Debug)]
    struct FaultCreate {
        /// The real backend everything else delegates to.
        inner: MemStorage,
        /// How many `create_trial` calls have arrived.
        seen: AtomicUsize,
        /// How many of the first calls fault before one is allowed through.
        faults: usize,
    }

    impl FaultCreate {
        fn new(faults: usize) -> Self {
            Self {
                inner: MemStorage::new(),
                seen: AtomicUsize::new(0),
                faults,
            }
        }
    }

    impl Storage for FaultCreate {
        fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
            self.inner.create_study(cfg)
        }
        fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
            self.inner.study_config(study)
        }
        fn create_trial(
            &self,
            study: StudyId,
            template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            if self.seen.fetch_add(1, Ordering::SeqCst) < self.faults {
                return Err(Error::Storage("injected: create_trial faulted".into()));
            }
            self.inner.create_trial(study, template)
        }
        fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
            self.inner.try_transition(trial, from, to)
        }
        fn write_params(
            &self,
            trial: TrialId,
            batch: &[(String, Distribution, ParamValue)],
        ) -> Result<()> {
            self.inner.write_params(trial, batch)
        }
        fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
            self.inner.report(trial, step, values)
        }
        fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
            self.inner.set_values(trial, values)
        }
        fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
            self.inner.set_error(trial, message)
        }
        fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
            self.inner.heartbeat(trial, now_millis)
        }
        fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
            self.inner.put_state(scope, blob)
        }
        fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
            self.inner.get_state(scope)
        }
        fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
            self.inner.sync(study, cursor)
        }
        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.inner.get_trial(trial)
        }
    }

    /// A study whose backend faults `faults` asks, with a budget of `budget`.
    fn study(faults: usize, budget: u64) -> Study {
        Study::builder()
            .storage(Arc::new(FaultCreate::new(faults)))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(budget))
            .create(StudyConfig::new("carryover").with_seed(1))
            .unwrap()
    }

    #[test]
    fn a_failed_ask_does_not_consume_a_trial_slot() {
        let study = study(1, 2);

        // The first ask hits the injected fault.
        assert!(study.ask().is_err(), "the injected fault must surface");

        // The slot it claimed is back: the full budget of two trials is still
        // available. Without the fix, the faulted ask would have burned a slot
        // and only one trial would run.
        let mut completed = 0;
        while let Some(ctx) = study.ask().unwrap() {
            study.tell(ctx, 0.5.into()).unwrap();
            completed += 1;
        }
        assert_eq!(
            completed, 2,
            "a flaky backend must not shrink the study below its max_trials"
        );
    }

    #[test]
    fn repeated_ask_faults_still_leave_the_whole_budget() {
        // Five faults before anything succeeds, budget of three: every fault
        // returns its slot, so all three trials still run.
        let study = study(5, 3);
        let mut errors = 0;
        let mut completed = 0;
        // Drive it until the budget is spent, tolerating the injected faults.
        loop {
            match study.ask() {
                Ok(Some(ctx)) => {
                    study.tell(ctx, 1.0.into()).unwrap();
                    completed += 1;
                }
                Ok(None) => break,
                Err(_) => errors += 1,
            }
        }
        assert_eq!(errors, 5, "each injected fault surfaced once");
        assert_eq!(completed, 3, "the budget survived every fault");
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod resume_dispatch_tests {
    //! FIX D — the resume dispatch is idempotent and de-duplicated, so two
    //! workers finishing near-simultaneously (whose pure `decide_resume` both
    //! name the same best paused trial) resume it **exactly once**, never as a
    //! double run and never as a spurious error.

    use super::Study;
    use crate::clock::ManualClock;
    use crate::error::Error;
    use crate::study::{Budget, Direction, StudyConfig};
    use std::sync::Arc;

    fn study() -> Study {
        Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::trials(4))
            .create(
                StudyConfig::new("resume-idem")
                    .with_seed(1)
                    .with_directions([Direction::Maximize])
                    .unwrap(),
            )
            .unwrap()
    }

    #[test]
    fn a_double_resume_wakes_a_paused_trial_exactly_once() {
        let study = study();

        // Create a trial and pause it (as a scheduler's Decision::Pause would).
        let ctx = study.ask().unwrap().expect("a fresh trial");
        let paused = ctx.meta().id;
        study.tell_paused(ctx).unwrap();

        // Two ResumeTrial commands for the same paused trial — the doubled command
        // a TOCTOU race produces — enqueue it once, not twice (the FIX D dedup).
        study.resume_command(paused).unwrap();
        study.resume_command(paused).unwrap();
        assert_eq!(
            study.lock_resume_queue().unwrap().len(),
            1,
            "the doubled resume command is de-duplicated to a single queue entry"
        );

        // The wake is a single atomic Paused -> Running transition.
        let resumed = study
            .try_resume(0)
            .unwrap()
            .expect("the paused trial is resumed");
        assert_eq!(
            resumed.meta().id,
            paused,
            "the queued trial is the one woken"
        );

        // A further resume command for the now-Running trial is the benign
        // double-resume race: a clean no-op, not an error, and it does not
        // re-enqueue (so no double run).
        study.resume_command(paused).unwrap();
        assert!(
            study.lock_resume_queue().unwrap().is_empty(),
            "a resume for an already-running target is skipped, not re-enqueued"
        );

        study.tell(resumed, 0.5.into()).unwrap();

        // A resume naming the now-Complete trial — a scheduler *bug*, not a race —
        // is still refused loudly (the contract the loop tests pin).
        let err = study.resume_command(paused).unwrap_err();
        assert!(
            matches!(err, Error::Scheduler(ref m) if m.contains("ResumeTrial") && m.contains("not Paused")),
            "a terminal resume target is refused: {err:?}"
        );
    }

    #[test]
    fn the_lenient_slot_driven_enqueue_never_errors_on_a_non_paused_target() {
        let study = study();

        // A completed trial is not a valid resume target, but the slot-driven path
        // reads its candidates from a live view of the paused set, so a target that
        // has since finished is a benign race — skipped silently, never an error
        // (unlike the strict on_trial_end resume_command).
        let ctx = study.ask().unwrap().expect("a fresh trial");
        let done = ctx.meta().id;
        study.tell(ctx, 0.5.into()).unwrap();

        study.enqueue_resume_if_paused(done).unwrap();
        assert!(
            study.lock_resume_queue().unwrap().is_empty(),
            "a non-paused slot-driven candidate is skipped, not queued"
        );
    }
}
