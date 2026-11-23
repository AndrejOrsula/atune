//! The study builder: seam injection, defaults, and `create`/`load`.

use super::{
    Arc, AtomicU64, BTreeMap, Budget, CachedView, Clock, Error, FanReportMode, FinalizationRuntime,
    GrowthCache, Mutex, NopScheduler, OperationId, Queued, Random, Result, RetryPolicy, Sampler,
    Scheduler, ScriptedSchedulerCapability, SeedProtocol, SpacePolicy, Storage, Study, StudyConfig,
    StudyEvent, StudyId, StudyObserver, StudyView, VecDeque, WorkerId,
};
#[cfg(doc)]
use super::{TrialCtx, TrialLifecycleStorage};
#[cfg(not(feature = "system"))]
use crate::clock::ManualClock;
#[cfg(feature = "system")]
use crate::clock::SystemClock;
use crate::storage::{Cursor, MemStorage};
use crate::study::{StopHandle, runtime};
use core::fmt::{Debug, Formatter};
use core::{fmt, mem};
use std::sync::atomic::AtomicBool;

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
/// | observer | none (structured tracing events are still emitted) |
/// | worker | `WorkerId(0)` |
/// | budget | [`Budget::new`] |
/// | parallelism | `1` |
/// | retry policy | [`RetryPolicy::new`] |
///
/// ```
/// use atune_core::clock::ManualClock;
/// use atune_core::sampler::Grid;
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
/// use atune_core::study::{Study, StudyConfig};
/// use std::sync::Arc;
///
/// let space = SpaceSchema::try_new([
///     ParamSpec::try_new("opt", Distribution::try_new_with_categorical_labels(["adam", "sgd"])?)?,
/// ])?;
/// let study = Study::builder()
///     .sampler(Arc::new(Grid::try_new(space.clone())?))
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
    /// Receives typed lifecycle events from the assembled handle.
    observer: Option<Arc<dyn StudyObserver>>,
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
    /// The growth policy to persist for a **newly created** study — one
    /// [`Scope::Named`](crate::storage::Scope::Named) slot per parameter.
    /// Consulted only by [`create`](StudyBuilder::create);
    /// [`load`](StudyBuilder::load) reads slots on demand, never this field.
    pub(super) policy: SpacePolicy,
    /// A queue borrowed from an existing study for a compatible load.
    shared_queue: Option<SharedQueue>,
    /// Finalization admission borrowed from an existing study for a compatible
    /// load. This is separate from [`shared_queue`](Self::shared_queue): queue
    /// sharing alone must not imply that opaque sampler/scheduler state is
    /// shared safely.
    shared_finalization: Option<SharedFinalization>,
    /// The handle's target objective value, if any.
    target: Option<f64>,
    /// The handle's fan synchronization steps, as given.
    fan_sync: Vec<u64>,
}

/// The narrow state a builder needs to share template ownership with a study.
///
/// Keeping the queue and its compatibility identity together means a loaded
/// handle can borrow the queue without retaining the source handle (or any
/// callbacks attached to it).
struct SharedQueue {
    queue: Arc<Mutex<VecDeque<Queued>>>,
    source_id: StudyId,
    storage: Arc<dyn Storage>,
}

/// The narrow state a builder needs to share finalization admission with a
/// study whose sampler and scheduler `Arc`s are also reused by the caller.
struct SharedFinalization {
    runtime: Arc<FinalizationRuntime>,
    source_id: StudyId,
    storage: Arc<dyn Storage>,
}

impl Debug for StudyBuilder {
    /// The knobs; the seam handles are opaque by design.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("StudyBuilder")
            .field("worker", &self.worker)
            .field("budget", &self.budget)
            .field("parallelism", &self.parallelism)
            .field("retry", &self.retry)
            .field("protocol", &self.protocol)
            .field("policy", &self.policy)
            .field("target", &self.target)
            .field("fan_sync", &self.fan_sync)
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
            observer: None,
            worker: WorkerId::new(0),
            budget: Budget::new(),
            parallelism: 1,
            retry: RetryPolicy::new(),
            protocol: None,
            policy: SpacePolicy::new(),
            shared_queue: None,
            shared_finalization: None,
            target: None,
            fan_sync: Vec::new(),
        }
    }

    /// Stops this handle's search once the study's best trial reaches
    /// `value`.
    ///
    /// Before each [`ask`](Study::ask) the handle reads the canonical
    /// constraint-aware [`best_trial`](Study::best_trial); when that trial is
    /// feasible (or declares no constraints) and its value is at least as good
    /// as `value` in the study's direction, `ask` returns `Ok(None)` and
    /// [`optimize`](Study::optimize) ends normally. A resumed study whose best
    /// already meets the target therefore starts no trial. The check costs one
    /// extra snapshot read per `ask`, and only when a target is set.
    ///
    /// The target belongs to this handle and is not persisted. It needs a
    /// single-objective study and a finite value;
    /// [`create`](StudyBuilder::create) and [`load`](StudyBuilder::load) refuse
    /// anything else.
    #[must_use]
    pub const fn target_value(mut self, value: f64) -> Self {
        self.target = Some(value);
        self
    }

    /// Makes a multi-seed fan **rung-synchronous** at `steps`.
    ///
    /// A fan normally runs each replicate to completion before the scheduler
    /// sees any aggregate, so a pruner can only cut a fan after all of its
    /// replicates have finished. With sync steps, the study runs every
    /// replicate up to the first step, hands the scheduler the aggregate of
    /// each aligned step reported so far, and only then runs the replicates on
    /// to the next step. A [`Decision::Prune`](crate::scheduler::Decision::Prune)
    /// or [`Decision::Pause`](crate::scheduler::Decision::Pause) at a sync step
    /// therefore stops every replicate there. Pass a scheduler's rung steps,
    /// such as [`RungLadder::rungs`](crate::scheduler::RungLadder::rungs).
    ///
    /// A replicate yields on its first [`report`](TrialCtx::report) at or past
    /// a sync step: that call returns [`Error::TrialPaused`], and
    /// [`should_stop`](TrialCtx::should_stop) does too. The objective must be
    /// resumable: record a checkpoint with
    /// [`record_checkpoint`](TrialCtx::record_checkpoint) before reporting,
    /// return the error, and on its next run continue from
    /// [`parent_checkpoint`](TrialCtx::parent_checkpoint) and
    /// [`parent_step`](TrialCtx::parent_step), which hold that replicate's own
    /// latest reference. An objective that keeps no checkpoint restarts and
    /// reaches the same reports, at the cost of repeated work.
    ///
    /// The steps belong to this handle and are not persisted. Duplicates are
    /// ignored and order does not matter. [`create`](StudyBuilder::create) and
    /// [`load`](StudyBuilder::load) refuse a zero step, and any step on a study
    /// whose fan is not wider than one seed.
    #[must_use]
    pub fn fan_sync_steps(mut self, steps: impl IntoIterator<Item = u64>) -> Self {
        self.fan_sync = steps.into_iter().collect();
        self
    }

    /// Rejects fan sync steps the study cannot honour, and normalizes the
    /// rest to ascending distinct order.
    fn validate_fan_sync(&mut self, cfg: &StudyConfig) -> Result<()> {
        if self.fan_sync.is_empty() {
            return Ok(());
        }
        if self.fan_sync.contains(&0) {
            return Err(Error::OutOfRange {
                param: "fan_sync_steps".into(),
                detail: "a fan sync step must be positive; step 0 precedes every report".into(),
            });
        }
        if !cfg.seed_protocol().fans() {
            return Err(Error::Conflict(
                "fan sync steps need a seed protocol with more than one tune seed".into(),
            ));
        }
        self.fan_sync.sort_unstable();
        self.fan_sync.dedup();
        Ok(())
    }

    /// Rejects a target the study cannot rank against.
    fn validate_target(&self, cfg: &StudyConfig) -> Result<()> {
        let Some(target) = self.target else {
            return Ok(());
        };
        if !target.is_finite() {
            return Err(Error::OutOfRange {
                param: "target_value".into(),
                detail: format!("a target objective value must be finite, got {target}"),
            });
        }
        if cfg.directions().len() != 1 {
            return Err(Error::Conflict(
                "a target objective value needs a single-objective study; a multi-objective \
                 study has no total order to compare its best against"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Uses `storage` as the study's backend.
    ///
    /// **In-memory by default**: a study built without this call runs against a
    /// fresh [`MemStorage`](crate::storage::MemStorage), which is right for a
    /// first program, a test and a study whose results are read before the
    /// process exits — and wrong for anything durable, resumable or shared
    /// between processes. Call this for those.
    ///
    /// A backend used for `Study`-driven trial execution must expose
    /// [`TrialLifecycleStorage`] through [`Storage::trial_lifecycle`]. The base
    /// [`Storage`] trait alone supports direct CRUD and observation, but
    /// [`Study::ask`] and [`Study::optimize`] return [`Error::Unsupported`] when
    /// the atomic lifecycle capability is absent.
    #[must_use]
    pub fn storage(mut self, storage: Arc<dyn Storage>) -> Self {
        self.storage = Some(storage);
        self
    }

    /// Shares template-queue ownership with `source` for a compatible load.
    ///
    /// The queue is the only source state retained. A subsequent
    /// [`load`](Self::load) must name the same study and use the exact same
    /// storage `Arc`; otherwise it fails before reading or recovering the
    /// backend. This method is intentionally incompatible with
    /// [`create`](Self::create), which rejects it before creating anything.
    #[must_use]
    pub fn share_queue_from(mut self, source: &Study) -> Self {
        self.storage = Some(Arc::clone(&source.storage));
        self.shared_queue = Some(SharedQueue {
            queue: Arc::clone(&source.queue),
            source_id: source.id,
            storage: Arc::clone(&source.storage),
        });
        self
    }

    /// Shares finalization admission with `source` for a compatible load.
    ///
    /// This is an explicit companion to [`share_queue_from`](Self::share_queue_from)
    /// for adapters that rebuild a handle while reusing the same underlying
    /// mutable sampler and scheduler state. Transparent wrappers may delegate
    /// to those seams; this method does not select or verify the seam objects.
    /// It shares only the local finalization runtime, and queue ownership
    /// remains independent unless [`share_queue_from`](Self::share_queue_from)
    /// is also used. A subsequent [`load`](Self::load) must name the same study
    /// and use the exact same storage `Arc`; otherwise it fails before reading
    /// or recovering the backend. This method is intentionally incompatible
    /// with [`create`](Self::create), which rejects it before creating anything.
    #[must_use]
    pub fn share_finalization_runtime_from(mut self, source: &Study) -> Self {
        self.storage = Some(Arc::clone(&source.storage));
        self.shared_finalization = Some(SharedFinalization {
            runtime: Arc::clone(&source.finalization),
            source_id: source.id,
            storage: Arc::clone(&source.storage),
        });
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

    /// Sends typed lifecycle events to `observer`.
    ///
    /// Delivery is synchronous with each emitting operation; parallel trials
    /// may invoke the observer concurrently. Observer failures never become
    /// study errors. Implementations should enqueue lightweight notifications
    /// and perform blocking work elsewhere.
    #[must_use]
    pub fn observer(mut self, observer: Arc<dyn StudyObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Names this handle among the study's workers.
    ///
    /// Two workers sharing a study must not share an id: it is what a lease
    /// names as its owner, what
    /// [`FrozenTrial::worker`](crate::trial::FrozenTrial::worker) records, and
    /// therefore what tells a fail-over sweep — and a human reading the study —
    /// whose trial a stale heartbeat belongs to. The identity is readable back
    /// through [`Study::worker`], and every lease this handle claims stamps it
    /// onto the trial record.
    ///
    /// It names the *handle*, not the [`Storage`] behind it. A backend that
    /// carries its own worker option
    /// ([`JournalOptions::worker`](crate::storage::JournalOptions::worker),
    /// `SqliteOptions::worker`) stamps that one on the writes it performs
    /// itself — see
    /// [`FrozenTrial::worker`](crate::trial::FrozenTrial::worker) for the full
    /// rule.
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
        self.validate_create()?;
        // The protocol is a persisted property of the study: fold a builder-set
        // protocol into the config *before* it is stored, so it is written to
        // the backend and restored on every later resume. If none was set here,
        // the config keeps whatever protocol it already carries.
        let cfg = match self.protocol.take() {
            Some(protocol) => cfg.with_seed_protocol(protocol),
            None => cfg,
        };
        let capability = self.scheduler.as_deref().map_or(
            ScriptedSchedulerCapability::Nop,
            Scheduler::scripted_capability,
        );
        let cfg = cfg.with_scheduler_capability(capability);
        self.validate_fan_scheduler(&cfg)?;
        self.validate_fan_sync(&cfg)?;
        self.validate_target(&cfg)?;
        let storage = self.backend();
        let policy = mem::take(&mut self.policy);
        let id = storage.create_study(cfg.clone())?;
        let view = StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        let study = self.assemble(id, cfg, view, 0);
        study.register_policy(&policy)?;
        study.emit(StudyEvent::StudyCreated {
            study: study.id,
            worker: study.worker,
            operation: OperationId::next(),
        });
        Ok(study)
    }

    fn validate_create(&self) -> Result<()> {
        if self.shared_queue.is_some() {
            return Err(Error::Conflict(
                "share_queue_from is only valid with load; a shared queue cannot create a new study"
                    .into(),
            ));
        }
        if self.shared_finalization.is_some() {
            return Err(Error::Conflict(
                "share_finalization_runtime_from is only valid with load; shared finalization cannot create a new study"
                    .into(),
            ));
        }
        Ok(())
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
    /// Writable load also recovers durable finalization outboxes before it
    /// returns. If another owner holds the study-wide finalization claim, a
    /// `system` build reclaims it only after the complete claim observation
    /// stays unchanged for three seconds of local monotonic time, using
    /// nominal 100 ms polling. Without `system`, a claim already held when load
    /// first observes it fails immediately with backpressure. This recovery
    /// grace is independent of the Journal's append-lock policy.
    ///
    /// An owner that renews its claim during that grace, or acquires it
    /// between load's observation and its acquisition, is live: load then
    /// returns the opened study without recovering and leaves the outbox drain
    /// to that owner. The owner drains the outboxes it committed; any other
    /// pending outbox waits for a later recovery. The handle's first
    /// [`ask`](Study::ask) then takes the claim through the same recovery
    /// acquisition and restores the stored sampler and scheduler state before
    /// it samples; while the owner still holds the claim, that `ask` returns
    /// [`Error::Backpressure`] without sampling, and [`optimize`](Study::optimize)
    /// retries it.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does not exist; [`Error::Backpressure`]
    /// if this handle's shared finalization runtime is busy, or, without
    /// `system`, if the durable finalization claim is held when load first
    /// observes it;
    /// [`Error::Unsupported`] if the backend lacks finalization ownership or
    /// bounded outbox paging;
    /// [`Error::ResourceLimit`] if recovery cannot traverse its outbox within
    /// the backend's supported bounds; [`Error::Conflict`] or
    /// [`Error::Incompatible`] for invalid persisted state; [`Error::LeaseLost`]
    /// if the exact acquisition observation loses a race; or [`Error::Storage`]
    /// on a backend fault.
    pub fn load(self, id: StudyId) -> Result<Study> {
        let (study, existing) = self.load_inner(id)?;
        study.emit(StudyEvent::StudyLoaded {
            study: study.id,
            worker: study.worker,
            existing_trials: existing,
            operation: OperationId::next(),
        });
        Ok(study)
    }

    fn load_inner(mut self, id: StudyId) -> Result<(Study, u64)> {
        let storage = self.backend();
        self.validate_shared_sources(id, &storage)?;
        let cfg = storage.study_config(id)?;
        self.validate_load_config(&cfg)?;
        let (study, existing) = self.restore_loaded_study(id, &storage, cfg)?;
        study.recover_finalizations_for_load()?;
        Ok((study, existing))
    }

    fn validate_load_config(&mut self, cfg: &StudyConfig) -> Result<()> {
        self.validate_fan_scheduler(cfg)?;
        self.validate_fan_sync(cfg)?;
        self.validate_target(cfg)?;
        Ok(())
    }

    fn restore_loaded_study(
        self,
        id: StudyId,
        storage: &Arc<dyn Storage>,
        cfg: StudyConfig,
    ) -> Result<(Study, u64)> {
        let mut view = StudyView::new(id, cfg.directions().to_vec(), cfg.space().cloned());
        let mut page = storage.sync(id, Cursor::BEGIN)?;
        if self
            .sampler
            .as_ref()
            .is_some_and(|sampler| sampler.reads_constraints())
        {
            super::queries::attach_finished_constraints(storage.as_ref(), id, &mut page.deltas)?;
        }
        // Fold complete snapshots into the warm view. From BEGIN the resolved
        // sync contract yields one latest snapshot per trial, while later
        // cursors may return only the changed subset.
        view.apply(page.deltas, page.cursor)?;
        let existing = u64::try_from(view.len()).unwrap_or(u64::MAX);
        let study = self.assemble(id, cfg, view, existing);
        Ok((study, existing))
    }

    fn validate_shared_sources(&self, id: StudyId, storage: &Arc<dyn Storage>) -> Result<()> {
        if let Some(shared) = self.shared_queue.as_ref() {
            if shared.source_id != id {
                return Err(Error::Conflict(format!(
                    "shared template queue belongs to study {}, but load requested study {}",
                    shared.source_id, id
                )));
            }
            if !Arc::ptr_eq(&shared.storage, storage) {
                return Err(Error::Conflict(
                    "shared template queue requires the exact source storage Arc".into(),
                ));
            }
        }
        if let Some(shared) = self.shared_finalization.as_ref() {
            if shared.source_id != id {
                return Err(Error::Conflict(format!(
                    "shared finalization runtime belongs to study {}, but load requested study {}",
                    shared.source_id, id
                )));
            }
            if !Arc::ptr_eq(&shared.storage, storage) {
                return Err(Error::Conflict(
                    "shared finalization runtime requires the exact source storage Arc".into(),
                ));
            }
        }
        Ok(())
    }

    /// The chosen backend, defaulting to a fresh in-memory one.
    ///
    /// Resolved once and memoized, so that `create`/`load` and `assemble` can
    /// never end up talking to two different default backends.
    fn backend(&mut self) -> Arc<dyn Storage> {
        Arc::clone(
            self.storage
                .get_or_insert_with(|| Arc::new(MemStorage::new())),
        )
    }

    /// Rejects a fan before any trial exists unless the chosen scheduler
    /// explicitly accepts aligned aggregate reports.
    fn validate_fan_scheduler(&self, cfg: &StudyConfig) -> Result<()> {
        if cfg.seed_protocol().effective_tune_seeds() <= 1 {
            return Ok(());
        }
        let mode = self
            .scheduler
            .as_deref()
            .map_or(FanReportMode::AlignedAggregate, Scheduler::fan_report_mode);
        if mode == FanReportMode::Unsupported {
            return Err(Error::Unsupported(
                "multi-seed fan width greater than one requires a scheduler that declares \
                 FanReportMode::AlignedAggregate"
                    .into(),
            ));
        }
        Ok(())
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
        let clock = self.clock.take().unwrap_or_else(default_clock);
        let renewals = runtime::lease_renewals(&storage, &clock);
        let view = CachedView::new(view, self.budget.max_fidelity_units.is_some());
        Study {
            id,
            storage,
            renewals,
            sampler: self.sampler.unwrap_or_else(|| Arc::new(Random::new())),
            scheduler: self
                .scheduler
                .unwrap_or_else(|| Arc::new(NopScheduler::new())),
            clock,
            observer: self.observer,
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
            queue: self.shared_queue.take().map_or_else(
                || Arc::new(Mutex::new(VecDeque::new())),
                |shared| shared.queue,
            ),
            replacements: Mutex::new(VecDeque::new()),
            resume_queue: Mutex::new(VecDeque::new()),
            reserved: AtomicU64::new(existing_trials),
            operations: Mutex::new(BTreeMap::new()),
            growth: Mutex::new(GrowthCache::default()),
            finalization: self.shared_finalization.take().map_or_else(
                || Arc::new(FinalizationRuntime::new()),
                |shared| shared.runtime,
            ),
            seams_unrestored: AtomicBool::new(false),
            stop: StopHandle::new(),
            target: self.target,
            fan_sync: self.fan_sync,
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
        Arc::new(SystemClock::new())
    }
    #[cfg(not(feature = "system"))]
    {
        Arc::new(ManualClock::new(0))
    }
}
