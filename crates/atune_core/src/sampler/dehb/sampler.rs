use super::de::BoundaryFix;
use super::state::{DehbState, Job, Schedule, ScheduleCursor, SubPop};
use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::sampler::{Random, Sampler, SamplerState};
use crate::scheduler::DEFAULT_REDUCTION_FACTOR;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::trial::{FrozenTrial, TrialMeta};
use crate::view::StudyView;
use std::sync::{Mutex, MutexGuard};

/// The default DE scale factor `F` in the rand/1 mutation `x_r1 + F·(x_r2 −
/// x_r3)` (the DEHB reference default).
pub const DEFAULT_MUTATION_FACTOR: f64 = 0.5;

/// The default DE crossover rate `CR` for binomial crossover (the DEHB reference
/// default).
pub const DEFAULT_CROSSOVER_PROB: f64 = 0.5;

/// The hard cap on the DE population **summed over every fidelity**. This cap
/// applies only to stored populations, not pending jobs or the whole state blob.
///
/// The widest Hyperband bracket wants `η^(n_fid−1)` configurations at its entry
/// rung, which grows without bound for a wide fidelity range and a small `η`.
/// Capping the population keeps every allocation bounded (no allocation sized
/// by an unbounded arithmetic-derived count) — the reference's
/// `max_clip`, made mandatory.
///
/// The cap is on the **total** because the schedule keeps one subpopulation per
/// fidelity: a per-subpopulation cap would still let population storage grow as
/// `n_fid × cap × dim` floats, and a plainly realistic RL ladder is wide. A
/// per-fidelity cap of `MAX_TOTAL_POP_SIZE / n_fid` (floored at four, a target
/// plus rand/1's three donors, so every fidelity keeps a population to work in)
/// bounds population coordinates at `MAX_TOTAL_POP_SIZE × dim` regardless of
/// the ladder. Pending jobs stay serialized until completion and are bounded by
/// the caller's outstanding-work workload, not this population cap.
///
/// `512` is deliberately far above any real DEHB population (the reference's
/// largest subpopulation on a four-rung ladder is in the tens), so the cap never
/// bites on a sane schedule: it leaves ~128 individuals per fidelity on a
/// four-rung ladder and ~51 on a ten-rung one, both comfortably above the
/// classical DE range of 20–50.
pub const MAX_TOTAL_POP_SIZE: usize = 512;

/// The state blob producer tag and version.
const STATE_KIND: &str = "dehb";
/// The state blob schema version.
///
/// `2` adds the ladder identity a restore is validated against; a `v1` blob
/// (which carries no ladder) is refused by
/// [`restore_state`](Sampler::restore_state) rather than adopted blindly.
pub(super) const STATE_VERSION: u32 = 2;

/// Differential-Evolution Hyperband: a stateful DE sampler over a Hyperband
/// fidelity schedule.
///
/// Construct with [`Dehb::try_new`] (min/max fidelity, default `η = 3` and the
/// reference `F = CR = 0.5`) and hand it to a study through
/// [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler), ideally paired
/// with a [`HyperbandPruner`](crate::scheduler::HyperbandPruner) over the same
/// `(min, max, η)`. See the [module documentation](crate::sampler::dehb) for the algorithm.
///
/// ```
/// use atune_core::sampler::Dehb;
///
/// // Fidelities 1, 3, 9, 27 (η = 3) — four DE subpopulations.
/// let dehb = Dehb::try_new(1, 27)?;
/// assert_eq!(dehb.fidelities(), [1, 3, 9, 27]);
/// assert_eq!(dehb.reduction_factor(), 3);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug)]
pub struct Dehb {
    /// The immutable schedule derived from `(min, max, η)`.
    schedule: Schedule,
    /// The DE operator parameters.
    params: DeParams,
    /// The evolving state, behind interior mutability so `&self` suffices.
    pub(super) state: Mutex<DehbState>,
}

/// The DE operator knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DeParams {
    /// The scale factor `F`.
    pub(super) f: f64,
    /// The crossover rate `CR`.
    pub(super) cr: f64,
    /// How out-of-range mutant coordinates are repaired.
    pub(super) boundary: BoundaryFix,
}

impl Dehb {
    /// Builds a DEHB sampler over `[min_fidelity, max_fidelity]` with the default
    /// reduction factor
    /// [`η = 3`](crate::scheduler::DEFAULT_REDUCTION_FACTOR) and the reference
    /// `F = CR = 0.5`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for a nonsense ladder — see [`crate::scheduler::RungLadder::try_new`] —
    /// **and** for `min_fidelity == max_fidelity`, which is not a ladder at all
    /// (see [`try_new_with_eta`](Dehb::try_new_with_eta)).
    pub fn try_new(min_fidelity: u64, max_fidelity: u64) -> Result<Self> {
        Self::try_new_with_eta(min_fidelity, max_fidelity, DEFAULT_REDUCTION_FACTOR)
    }

    /// Builds a DEHB sampler with an explicit reduction factor `η`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for a nonsense ladder ([`crate::scheduler::RungLadder::try_new`]) or for
    /// a **single-budget** one (`min_fidelity == max_fidelity`). The latter is
    /// refused rather than degenerated into "plain DE": with one fidelity the
    /// sole subpopulation is also always the target, the donor pool empties, and
    /// every rand/1 donor is a fresh uniform vector — random search wearing a DE
    /// hat. DEHB is a multi-fidelity method; a caller who wants one budget wants
    /// a different sampler.
    pub fn try_new_with_eta(min_fidelity: u64, max_fidelity: u64, eta: u32) -> Result<Self> {
        let schedule = Schedule::try_new(min_fidelity, max_fidelity, eta)?;
        let state = DehbState {
            ladder: schedule.ladder_id(),
            ..DehbState::default()
        };
        Ok(Self {
            schedule,
            params: DeParams {
                f: DEFAULT_MUTATION_FACTOR,
                cr: DEFAULT_CROSSOVER_PROB,
                boundary: BoundaryFix::default(),
            },
            state: Mutex::new(state),
        })
    }

    /// Sets the DE scale factor `F` (default [`DEFAULT_MUTATION_FACTOR`]).
    ///
    /// Clamped to be non-negative; a runaway factor is still made safe by the
    /// [boundary fix](Dehb::with_boundary_fix).
    #[must_use]
    pub fn with_mutation_factor(mut self, f: f64) -> Self {
        self.params.f = if f.is_finite() {
            f.max(0.0)
        } else {
            DEFAULT_MUTATION_FACTOR
        };
        self
    }

    /// Sets the DE crossover rate `CR` (default [`DEFAULT_CROSSOVER_PROB`]),
    /// clamped into `[0, 1]`.
    #[must_use]
    pub fn with_crossover_prob(mut self, cr: f64) -> Self {
        self.params.cr = if cr.is_finite() {
            cr.clamp(0.0, 1.0)
        } else {
            DEFAULT_CROSSOVER_PROB
        };
        self
    }

    /// Sets how out-of-range mutant coordinates are repaired (default
    /// [`BoundaryFix::Clamp`]).
    #[must_use]
    pub const fn with_boundary_fix(mut self, boundary: BoundaryFix) -> Self {
        self.params.boundary = boundary;
        self
    }

    /// The geometric fidelity ladder `[min·η⁰, …, max]`.
    #[must_use]
    pub fn fidelities(&self) -> &[u64] {
        &self.schedule.fidelities
    }

    /// The reduction factor `η`.
    #[must_use]
    pub const fn reduction_factor(&self) -> u32 {
        self.schedule.eta
    }

    /// The lowest fidelity.
    #[must_use]
    pub fn min_fidelity(&self) -> u64 {
        self.schedule.fidelities.first().copied().unwrap_or(1)
    }

    /// The highest fidelity (the finish line).
    #[must_use]
    pub fn max_fidelity(&self) -> u64 {
        self.schedule.fidelities.last().copied().unwrap_or(1)
    }

    /// The DE scale factor `F`.
    #[must_use]
    pub const fn mutation_factor(&self) -> f64 {
        self.params.f
    }

    /// The DE crossover rate `CR`.
    #[must_use]
    pub const fn crossover_prob(&self) -> f64 {
        self.params.cr
    }

    /// The fidelity a still-in-flight trial's configuration was bred for, if the
    /// trial has been sampled and not yet told back.
    ///
    /// This is how an executor learns what budget to run a job to (and, on a
    /// promotion, whether to warm-continue). It reads the pending job map, so a
    /// finished trial (whose job has been consumed by
    /// [`after_trial`](Sampler::after_trial)) returns `None`.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the DEHB state lock is poisoned.
    pub fn target_fidelity(&self, trial_number: u64) -> Result<Option<u64>> {
        let state = self.lock_state()?;
        let Some(job) = state.trial_jobs.get(&trial_number) else {
            return Ok(None);
        };
        Ok(self.schedule.fidelities.get(job.fidelity).copied())
    }

    /// Locks the interior state, mapping a poisoned lock to a sampler error
    /// rather than panicking (the no-panic rule).
    fn lock_state(&self) -> Result<MutexGuard<'_, DehbState>> {
        self.state
            .lock()
            .map_err(|_| Error::Sampler("dehb state lock was poisoned".into()))
    }

    /// Initialises the populations on first use, if not already done.
    ///
    /// Sizes each subpopulation from the schedule and fills it with uniform
    /// vectors seeded from `base_seed` (the first sampled trial's `sampler_seed`,
    /// which depends on the study seed). Idempotent: a restored (already
    /// initialised) state skips this entirely, so a reopen keeps the exact
    /// populations it was handed.
    fn ensure_initialised(&self, state: &mut DehbState, dim: usize, base_seed: u64) {
        if state.initialised {
            return;
        }
        let n_fid = self.schedule.n_fid();
        state.dim = dim;
        state.init_seed = Some(base_seed);
        state.parent_counter = vec![0; n_fid];
        state.subpops = (0..n_fid)
            .map(|i| {
                let size = self.schedule.pop_size(i);
                let mut rng = crate::seed::rng_from_seed(crate::seed::seed_for_name(
                    base_seed,
                    &format!("dehb-init-{i}"),
                ));
                let vectors = (0..size)
                    .map(|_| super::de::random_unit_vector(&mut rng, dim))
                    .collect();
                SubPop {
                    vectors,
                    fitness: vec![None; size],
                }
            })
            .collect();
        state.promotion_queue = vec![Vec::new(); n_fid];
        state.cursor = ScheduleCursor::default();
        state.initialised = true;
    }
}

impl Sampler for Dehb {
    /// The study's declared space, verbatim.
    ///
    /// DEHB evolves a fixed-dimension unit vector, so it wants a declared
    /// [`SpaceSchema`]. A define-by-run study (no declared space) yields an
    /// empty relative space here, which routes every
    /// parameter through [`sample_independent`](Sampler::sample_independent)'s
    /// uniform fallback — DEHB's DE engine is a static-space method.
    ///
    /// # Errors
    ///
    /// Never.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::new))
    }

    /// Breeds this trial's configuration with one DEHB job.
    ///
    /// Every returned value lies in its declared support — it is produced through
    /// [`Distribution::from_unit`](crate::space::Distribution::from_unit) of a
    /// unit coordinate in `[0, 1]`, so `contains` holds for every kind (log,
    /// stepped, categorical, boolean).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a declared distribution is malformed;
    /// [`Error::Sampler`] if the state lock is poisoned or the restored state's
    /// shape does not fit the live schedule (which
    /// [`restore_state`](Sampler::restore_state) already refuses to create — this
    /// is the belt-and-braces path that keeps a shape drift an error rather than
    /// an out-of-bounds panic).
    fn sample_relative(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut assignment = Assignment::new();
        if space.is_empty() {
            return Ok(assignment);
        }
        let dim = space.len();

        let vector = {
            let mut state = self.lock_state()?;
            self.ensure_initialised(&mut state, dim, trial.sampler_seed);
            state.release_failed_jobs(study);
            // A space whose dimension differs from what the populations were
            // sized for (a define-by-run study that drifted its parameter count)
            // cannot ride the fixed-dimension DE engine: fall back to the uniform
            // draw for each parameter, which is exactly Random's.
            if state.dim != dim {
                drop(state);
                for spec in space {
                    let value =
                        Random::new().draw(trial.sampler_seed, spec.name(), spec.distribution())?;
                    assignment.insert(spec.name(), value);
                }
                return Ok(assignment);
            }
            let mut rng =
                crate::seed::rng_from_seed(crate::seed::seed_for_name(trial.sampler_seed, "dehb"));
            let (fidelity, slot, vector) =
                state.next_job(&self.schedule, &self.params, &mut rng)?;
            state.trial_jobs.insert(
                trial.number.get(),
                Job {
                    fidelity,
                    slot,
                    vector: vector.clone(),
                },
            );
            vector
        };

        for (k, spec) in space.iter().enumerate() {
            // `vector` has one coordinate per schema entry by construction.
            let coord = vector.get(k).copied().unwrap_or(0.5);
            assignment.insert(spec.name(), spec.distribution().from_unit(coord)?);
        }
        Ok(assignment)
    }

    /// The uniform draw for a parameter the relative space did not cover — the
    /// same fallback [`Tpe`](crate::sampler::Tpe) uses, keyed on
    /// `(sampler seed, name)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `dist` is malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    /// DE selection: the finished trial's config competes for its target slot.
    ///
    /// The trial's pending job is taken **unconditionally and first** — a job is
    /// pending exactly while its trial is in flight, so every path out of this
    /// method consumes it. That is what keeps `trial_jobs` (and therefore the
    /// persisted state blob, which the loop re-serializes after every trial end)
    /// from growing without bound on the paths that do *not* select: a failed
    /// trial has no value, and a multi-objective study has no single loss.
    ///
    /// The job then feeds selection only if all of the following hold; otherwise
    /// it is simply dropped, which is never an error:
    ///
    /// - the trial has one objective value and the study one direction;
    /// - the evaluated point **is** the bred point. The study loop samples every
    ///   trial, including one created from a
    ///   [`TrialTemplate`](crate::trial::TrialTemplate) (enqueued, retried or
    ///   forked) whose fixed values then override the bred draw. Selection
    ///   re-derives the evaluated configuration from the trial's recorded
    ///   parameters and compares it to the job's vector, so a template's loss can
    ///   never be recorded as the fitness of a configuration nobody ran.
    ///
    /// The objective is normalised to a loss (smaller is better) by the study
    /// direction; if it is at least as good as the slot's current fitness — and
    /// finite — the slot adopts the child.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned.
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        let mut state = self.lock_state()?;
        let Some(job) = state.take_job(trial.number.get()) else {
            return Ok(());
        };
        let Some(value) = trial.single_objective_value() else {
            return Ok(());
        };
        let [direction] = study.directions() else {
            return Ok(());
        };
        // The job was bred against the declared space; a study without one never
        // records a job in the first place (`sample_relative` returns early).
        let Some(space) = study.space() else {
            return Ok(());
        };
        if !crate::sampler::genetic::evaluated_the_bred_config(space, &trial.params, &job.vector) {
            return Ok(());
        }
        state.select(&job, normalize_loss(value, *direction));
        Ok(())
    }

    /// The whole DEHB machine as a versioned blob — populations, counters, the
    /// bracket cursor and the pending-job map.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state lock is poisoned or the state cannot be
    /// serialized.
    fn state(&self) -> Result<Option<SamplerState>> {
        let state = self.lock_state()?;
        Ok(Some(StateBlob::encode(STATE_KIND, STATE_VERSION, &*state)?))
    }

    /// Rebuilds the DEHB machine from a persisted blob so a reopened study
    /// continues identically.
    ///
    /// The blob's **ladder identity** must match this sampler's: the
    /// subpopulations, the parent counters and the promotion queues are all
    /// sized `n_fid`, so adopting a state saved under `Dehb::try_new(1, 9)`
    /// (3 fidelities) into a `Dehb::try_new(1, 27)` (4) would leave every later job
    /// indexing past the end of a vector. Such a resume is rejected rather than
    /// silently reinitialised, because the two ladders are two different searches
    /// and quietly discarding the saved populations would throw away the study's
    /// whole history without telling anyone.
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] if the blob is not a DEHB blob of the expected
    /// version. [`Error::Storage`] if the payload cannot be decoded.
    /// [`Error::Sampler`] if the blob was saved for a different fidelity
    /// ladder or the lock is poisoned.
    fn restore_state(&self, blob: &SamplerState) -> Result<()> {
        blob.ensure_schema(STATE_KIND, STATE_VERSION, "sampler state")?;
        let restored: DehbState = blob.decode()?;
        let live = self.schedule.ladder_id();
        if restored.ladder != live {
            return Err(Error::Sampler(format!(
                "dehb state was saved for a different fidelity ladder (saved \
                 min={} max={} eta={}, this sampler runs min={} max={} eta={}): \
                 reopen the study with the ladder it was created with, or start a new study",
                restored.ladder.min_fidelity,
                restored.ladder.max_fidelity,
                restored.ladder.eta,
                live.min_fidelity,
                live.max_fidelity,
                live.eta,
            )));
        }
        restored.validate(&self.schedule)?;
        let mut state = self.lock_state()?;
        *state = restored;
        Ok(())
    }

    /// A no-op: DEHB's randomness is keyed on
    /// [`TrialMeta::sampler_seed`](crate::trial::TrialMeta::sampler_seed) and the
    /// study seed, so there is no auxiliary stream for a reseed to move — the
    /// same argument [`Tpe`](crate::sampler::Tpe) documents.
    fn reseed(&self, _seed: u64) {}
}

/// Maps an objective to a loss where **smaller is better**, per direction —
/// identical to [`Tpe`](crate::sampler::Tpe)'s.
fn normalize_loss(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Minimize => value,
        Direction::Maximize => -value,
    }
}

/// Whether a `loss` beats (or ties) a slot's current fitness.
///
/// An unevaluated slot (`None`) always yields to a finite loss; a **non-finite**
/// loss never replaces anything. `NaN` is the diverged run; `±∞` is the standard
/// report of a blown-up or infeasible configuration — and it is refused for a
/// second, load-bearing reason: [`StateBlob`] is JSON, which has no spelling for
/// a non-finite `f64`, so [`StateBlob::encode`] refuses a stored `Some(±∞)` and
/// the sampler state could no longer be persisted (`serde_json` alone would
/// write `null`, and the individual would come back from a reopen as "never
/// evaluated"). Refusing it here is what makes the module's "nothing non-finite
/// ever reaches the blob" true.
pub(super) fn should_replace(current: Option<f64>, loss: f64) -> bool {
    if !loss.is_finite() {
        return false;
    }
    current.is_none_or(|existing| loss <= existing)
}
