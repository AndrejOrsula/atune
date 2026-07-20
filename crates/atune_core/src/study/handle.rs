//! The study handle: ask/tell, budgets, retries and `optimize`.
//!
//! [`Study`] binds the four seams together and is the only place in the crate
//! that drives them. Everything it offers is ask/tell underneath
//! [`optimize`](Study::optimize) is a
//! convenience loop over [`ask`](Study::ask) and [`tell`](Study::tell), which
//! is what keeps in-process threads, CLI workers and (later) remote workers on
//! one code path.

use crate::clock::Clock;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId, WorkerId};
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::sampler::{Random, Sampler};
use crate::scheduler::{Command, NopScheduler, Scheduler};
use crate::space::Assignment;
use crate::storage::{Scope, StateBlob, Storage};
use crate::study::runtime::{TrialRuntime, sole_value};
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
/// Trial-number-indexed determinism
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

/// A study: storage, sampler, scheduler, clock and configuration, bound.
///
/// A handle is **one worker**. Several handles — threads, processes, machines —
/// may drive the same study through the same storage at the same time; they
/// coordinate through storage alone and never through each other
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
    /// The incrementally maintained snapshot; one sync per decision point.
    view: Mutex<StudyView>,
    /// Trials waiting to be created, with the attempt number each carries.
    queue: Mutex<VecDeque<Queued>>,
    /// Trial slots this handle has claimed, for the `max_trials` budget.
    reserved: AtomicU64,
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

    // ------------------------------------------------------------ convenience

    /// A fresh snapshot of the study.
    ///
    /// Syncs once — incrementally, from the handle's cursor — and returns the
    /// folded view. This is the read path every convenience method below goes
    /// through, and the one a caller should use too: re-reading the whole
    /// study per question is exactly the chattiness the cursor exists to kill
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

    /// The best trial of a single-objective study, if there is one.
    ///
    /// `None` for a multi-objective study — see [`StudyView::best`].
    ///
    /// # Errors
    ///
    /// As [`view`](Study::view).
    pub fn best_trial(&self) -> Result<Option<FrozenTrial>> {
        Ok(self.view()?.best().cloned())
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
    /// Trial-number-indexed determinism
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
    /// directions or the trial has already finished; [`Error::Scheduler`] for
    /// a [`Command`] cannot execute; plus anything storage reports.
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

    // ---------------------------------------------------------------- optimize

    /// Runs trials until the budget is spent.
    ///
    /// A convenience loop over ask/tell and nothing more
    /// — anything it can do, a caller can do by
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
    /// Trial-number-indexed determinism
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
    /// The **context** decides whether the trial was pruned, not the
    /// objective's return value: a scheduler's
    /// [`Decision::Prune`](crate::scheduler::Decision::Prune) is recorded on
    /// the context by [`TrialCtx::report`], and an objective that discards that
    /// call's `Result` — `let _ = ctx.report(step, &[loss]);`, a common shape in
    /// a training loop — would otherwise run to completion and be told as
    /// `Complete` with a value the scheduler had already refused. Asking the
    /// context first is what makes the prune authoritative for both shapes, and
    /// it is what ASHA will rely on.
    fn run_trial(&self, objective: &dyn Objective, mut ctx: TrialCtx<'_>) -> Result<()> {
        let attempt = ctx.attempt();
        let trial = ctx.meta().id;
        let result = evaluate(objective, &mut ctx);
        if ctx.is_pruned() {
            return self.tell_pruned(ctx);
        }
        match result {
            Ok(outcome) => {
                let expected = self.config.directions().len();
                if outcome.len() == expected {
                    self.tell(ctx, outcome)
                } else {
                    // A shape mismatch is the objective's mistake, so it fails
                    // that trial rather than the study.
                    let message = format!(
                        "objective returned {} value(s) for a study with {expected} direction(s)",
                        outcome.len()
                    );
                    self.fail(ctx, &message, trial, attempt)
                }
            }
            Err(err) if err.is_pruned() => self.tell_pruned(ctx),
            Err(err) => {
                let message = err.to_string();
                self.fail(ctx, &message, trial, attempt)
            }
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
        let frozen = self.storage.get_trial(trial)?;
        self.sampler.after_trial(&view, &frozen)?;
        // Every command knows is one it cannot execute, so the first is
        // enough to refuse on; the `for` shape returns when the enum grows.
        if let Some(command) = self
            .scheduler
            .on_trial_end(&view, &frozen)?
            .into_iter()
            .next()
        {
            match command {
                // Resuming is executor-mediated (
                // the trial has to be handed to a worker that can restore
                // its checkpoint. has no executor, so the honest answer is
                // to refuse rather than to move a trial to `Running` that
                // nothing will advance. No built-in scheduler emits commands.
                Command::ResumeTrial(target) => {
                    return Err(Error::Scheduler(format!(
                        "Command::ResumeTrial({target}) is unsupported: this API has no executor to checkpoint and resume a trial"
                    )));
                }
            }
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
}

impl core::fmt::Debug for StudyBuilder {
    /// The knobs; the seam handles are opaque by design.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudyBuilder")
            .field("worker", &self.worker)
            .field("budget", &self.budget)
            .field("parallelism", &self.parallelism)
            .field("retry", &self.retry)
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

    /// Creates a new study in storage.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the configuration does not validate;
    /// [`Error::Conflict`] if the backend enforces unique names and the name
    /// is taken; [`Error::Storage`] on a backend fault.
    pub fn create(mut self, cfg: StudyConfig) -> Result<Study> {
        let storage = self.backend();
        let id = storage.create_study(cfg.clone())?;
        let view = StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        Ok(self.assemble(id, cfg, view, 0))
    }

    /// Loads an existing study — the resume path.
    ///
    /// The configuration (and therefore the seed) comes from storage, so a
    /// second handle reproduces the first one's sampling. Trial numbering
    /// continues where storage left it, and the trial budget counts the trials
    /// already in the study.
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
        Ok(self.assemble(id, cfg, view, existing))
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
            config: cfg,
            view: Mutex::new(view),
            queue: Mutex::new(VecDeque::new()),
            reserved: AtomicU64::new(existing_trials),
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
