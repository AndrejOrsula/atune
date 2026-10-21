//! DEHB — Differential-Evolution Hyperband, the low-budget black-box tuner for
//! RL.
//!
//! DEHB is the method the RL-HPO literature singles out as the best cheap
//! black-box tuner — "DEHB with 64 runs beat a 810-run grid" in the ICML-2023
//! study — which is what earns it a slot here.
//! It marries two ideas:
//!
//! - **Hyperband** provides the multi-fidelity *schedule*: a set of successive-
//!   halving brackets over a geometric ladder of resource levels (fidelities).
//!   Each bracket allocates configurations to a low fidelity and promotes the
//!   best `1/η` to the next. This is the very machinery built for
//!   [`AshaPruner`](crate::scheduler::AshaPruner)/[`HyperbandPruner`](crate::scheduler::HyperbandPruner):
//!   [`Dehb`] reuses [`RungLadder`] for the fidelity ladder and the same
//!   successive-halving bracket arithmetic.
//! - **Differential evolution** replaces the *random* configuration generation
//!   plain Hyperband/BOHB use: DEHB keeps a DE **subpopulation per fidelity**,
//!   and a new configuration for a fidelity is bred by DE mutation + crossover
//!   from that subpopulation, seeded across fidelities so a higher budget's
//!   population is grown from the survivors of the lower ones.
//!
//! In `atune` DEHB is a [`Sampler`] — it *generates configurations* — designed
//! to be **paired with a
//! [`HyperbandPruner`](crate::scheduler::HyperbandPruner)** that does the actual
//! multi-fidelity gating over the same ladder. Each `atune` trial is
//! one DEHB *job*: one configuration bred for one target fidelity.
//!
//! # The algorithm, precisely
//!
//! Everything operates in the transform-layer **unit hypercube** `[0, 1]^d`
//! (<code>d = [SpaceSchema::len](crate::space::SpaceSchema::len)</code>), so a single DE
//! implementation covers every distribution kind — the mapping to the declared
//! support is [`Distribution::from_unit`](crate::space::Distribution::from_unit),
//! applied once when the config is assigned. The operators live in the [`de`]
//! module and are unit-tested on hand-computed vectors.
//!
//! ## Fidelity ladder and bracket schedule
//!
//! From `(min_fidelity, max_fidelity, η)` a [`RungLadder`] yields the geometric
//! rungs strictly below the maximum; the **fidelities** are those rungs plus the
//! maximum: `min·η⁰, min·η¹, …, max`, indexed `0..n_fid`. The Hyperband brackets
//! are the standard ones: bracket iteration `it`
//! uses fidelity `s = n_fid − 1 − (it mod n_fid)`, running successive halving
//! over the top `s + 1` fidelities with `n₀ = ⌊n_fid/(s+1)⌋·ηˢ` configurations at
//! its entry rung, `⌊n₀·η⁻ⁱ⌋` at rung `i`. Bracket `0` is the widest (the full
//! ladder, most aggressive early stopping); bracket `n_fid − 1` runs `n_fid`
//! configurations straight at the maximum (no early stopping) — it is the
//! *joint most expensive* bracket, not the cheapest, which matters when sizing a
//! budget from this. `atune` drives the schedule with an **explicit
//! bracket iteration** (a stateful cursor), not the storage-free
//! `crc32` assignment [`bracket_of`](crate::scheduler::bracket_of) — because the
//! per-fidelity DE populations are themselves state DEHB has to carry, so the
//! cursor rides in that same state.
//!
//! ## Per-fidelity DE populations and the cross-budget flow
//!
//! One DE subpopulation of fixed size `pop_size[i]` (the max configurations that
//! fidelity takes across a Hyperband cycle, capped so the *whole* population
//! stays inside [`MAX_TOTAL_POP_SIZE`]) is kept
//! per fidelity `i`, each individual a unit vector with an associated fitness
//! (`None` until evaluated). A job at fidelity `i` selects a **target** by a
//! round-robin parent counter over that subpopulation and produces a child:
//!
//! - **Promotion** (only in the first Hyperband cycle, and only above a
//!   bracket's entry rung): copy the best evaluated configuration from the
//!   *lower* fidelity `i − 1` that is not already in fidelity `i` — a warm
//!   continuation of a promising low-budget config at higher budget.
//! - **DE evolution** (otherwise): the mutation donor pool is the top
//!   `num_configs` survivors of the **lower** fidelity by fitness (filled with
//!   fresh uniform vectors when short of the three rand/1 needs — the degenerate
//!   under-filled case). Three distinct donors give a rand/1 mutant
//!   `x_r1 + F·(x_r2 − x_r3)`; binomial crossover at rate `CR` mixes it with the
//!   target; a [`BoundaryFix`] pulls any stray coordinate back into `[0, 1]`.
//!
//! That "donors from the previous fidelity" rule **is** the DEHB modified-DE
//! flow: a fidelity's population is bred from the fidelity below it, so
//! information earned cheaply at low budget propagates upward.
//!
//! ## Selection
//!
//! When a trial finishes, its objective (direction-normalized to a loss where
//! smaller is better) competes against the fitness of the slot its config
//! targeted: `child` replaces the slot iff `loss ≤ slot_fitness` (the `≤` is
//! deliberate — accepting equals keeps the population moving across flat regions,
//! Storn & Price). A **non-finite** loss — `NaN` or `±∞`, the conventional report
//! of a diverged or infeasible run — never replaces anything, so no fitness the
//! populations hold can fail to survive the JSON state blob (see *State* below).
//!
//! Selection is only applied to a trial that **actually evaluated the bred
//! configuration**. A trial created from a
//! [`TrialTemplate`](crate::trial::TrialTemplate) — enqueued, retried or forked —
//! still passes through [`sample_relative`](Sampler::sample_relative) (the study
//! loop samples every trial), but the loop's suggest-priority chain then hands
//! the objective the *template's* fixed values, not the bred ones. Writing that
//! trial's loss onto the bred vector would record a fitness for a point nobody
//! ran, and then breed donors from it. So [`after_trial`](Sampler::after_trial)
//! re-derives the evaluated point from the trial's recorded parameters and drops
//! the job — without selecting — whenever it differs from the vector the job was
//! bred with.
//!
//! # Promotion as warm continuation
//!
//! A promotion to a higher fidelity is a warm restart of a config at a bigger
//! budget. On an executor that supports it this is the fork/checkpoint
//! resume; on one that does not (oniro today)
//! it is a fresh higher-budget evaluation. `Dehb` generates the *configuration*
//! and records each job's target fidelity ([`Dehb::target_fidelity`]); wiring an
//! executor to run each job to its budget — and to warm-continue promotions — is
//! the paired-scheduler integration. Pairing `Dehb`
//! with a [`HyperbandPruner`](crate::scheduler::HyperbandPruner) over the same
//! ladder realises the multi-fidelity gating through the trial's report cadence.
//!
//! # State: DEHB is stateful
//!
//! Unlike [`Tpe`](crate::sampler::Tpe) (which recomputes from the
//! [`StudyView`]), DEHB carries genuine mutable state — the per-fidelity
//! populations, the parent counters, the bracket cursor, and the trial→job map. It is therefore the framework's **first stateful sampler**
//! and the first real exercise of the sampler-state seam (before CMA-ES):
//! [`state`](Sampler::state) serializes the whole machine and
//! [`restore_state`](Sampler::restore_state) rebuilds it, so a study torn down
//! and reopened continues **identically** — see [determinism,
//! honestly](https://andrejorsula.github.io/atune/latest/concepts/samplers-and-schedulers/). The
//! populations hold only unit coordinates in `[0, 1]` and their fitness as
//! `Option<f64>` — and a non-finite loss is refused at selection — so nothing
//! non-finite ever reaches the JSON state blob, which refuses one rather
//! than write the `null` that would bring a `Some(±∞)` back as `None` and
//! silently turn an evaluated individual into an unevaluated one; the journal's float-exactness
//! path round-trips the coordinates bit for bit, which a reopen test proves.
//!
//! The blob also carries the **ladder identity** `(min_fidelity, max_fidelity,
//! η)` the populations were sized for, and
//! [`restore_state`](Sampler::restore_state) **refuses** a blob saved under a
//! different ladder ([`Error::Sampler`]) rather than adopting subpopulations
//! shaped for a schedule this sampler does not run. Restoring the state of a
//! `Dehb::new(1, 9)` study into a `Dehb::new(1, 27)` one is a user error — the
//! two are different searches — and it is reported as one.
//!
//! # Determinism
//!
//! Every random choice — the initial populations, the three donor draws, the
//! `F`/`CR` crossover coin flips, the boundary repairs — is drawn from a
//! [`ChaCha8Rng`] seeded from the study seed via the per-trial
//! [`sampler_seed`](crate::trial::TrialMeta::sampler_seed), never
//! ambient entropy. Under a **single worker with a fixed seed** DEHB is fully
//! reproducible: the bracket cursor advances one job per ask, the state mutates
//! deterministically at each finish, and a reopen restores it exactly. Under
//! [`parallelism`](crate::study::StudyBuilder::parallelism) the order in which
//! trials finish — and therefore how the populations evolve — depends on thread
//! scheduling, so a parallel DEHB study is **replayable, not pre-determined**,
//! exactly the standing of every history-dependent seam here. It does **not**
//! get the trial-number-indexed promise, and this documents it.
//!
//! ## Where a resume is exact, and where it is not
//!
//! DEHB mutates state at **two** points: at *ask* (the cursor advances and the
//! job is recorded) and at *trial end* (DE selection). The study loop persists
//! seam state after trial end, not after ask — so a resume is exact when the
//! previous handle stopped on a **trial boundary**, which is what a completed
//! `optimize` (or any ask followed by its tell) always does, and is the case the
//! reopen test pins. If a handle is instead torn down *between* an ask and its
//! tell, that trial's cursor advance was never persisted and the resumed study
//! re-issues the job to the next trial number. Nothing is corrupted — the
//! populations stay consistent and an orphaned job is simply ignored by
//! [`after_trial`](Sampler::after_trial) — but the trace is then the replayable,
//! not the pre-determined, one.
// Design provenance:
// the scheduler seam — `docs/extending/scheduler.md`.

pub mod de;

use crate::error::{Error, Result};
use crate::id::TrialNumber;
use crate::sampler::genetic::evaluated_the_bred_config;
use crate::sampler::{Random, Sampler, SamplerState};
use crate::scheduler::{DEFAULT_REDUCTION_FACTOR, RungLadder};
use crate::seed::{rng_from_seed, seed_for_name};
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use de::{BoundaryFix, crossover_bin, mutation_rand1, random_unit_vector, sample_distinct};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The default DE scale factor `F` in the rand/1 mutation `x_r1 + F·(x_r2 −
/// x_r3)` (the DEHB reference default).
pub const DEFAULT_MUTATION_FACTOR: f64 = 0.5;

/// The default DE crossover rate `CR` for binomial crossover (the DEHB reference
/// default).
pub const DEFAULT_CROSSOVER_PROB: f64 = 0.5;

/// The hard cap on the DE population **summed over every fidelity** — the bound
/// on the whole live state, not on one subpopulation.
///
/// The widest Hyperband bracket wants `η^(n_fid−1)` configurations at its entry
/// rung, which grows without bound for a wide fidelity range and a small `η`.
/// Capping the population keeps every allocation bounded (no allocation sized
/// by an unbounded arithmetic-derived count) — the reference's
/// `max_clip`, made mandatory.
///
/// The cap is on the **total** because the schedule keeps one subpopulation per
/// fidelity: a per-subpopulation cap would still let the state grow as
/// `n_fid × cap × dim` floats, and a plainly realistic RL ladder is wide. A
/// per-fidelity cap of `MAX_TOTAL_POP_SIZE / n_fid` (floored at four, a target
/// plus rand/1's three donors, so every fidelity keeps a population to work in)
/// bounds the whole machine — and therefore the [`StateBlob`] the study loop
/// re-serializes after every trial — at `MAX_TOTAL_POP_SIZE × dim` coordinates
/// regardless of the ladder.
///
/// `512` is deliberately far above any real DEHB population (the reference's
/// largest subpopulation on a four-rung ladder is in the tens), so the cap never
/// bites on a sane schedule: it leaves ~128 individuals per fidelity on a
/// four-rung ladder and ~51 on a ten-rung one, both comfortably above the
/// classical DE range of 20–50.
pub const MAX_TOTAL_POP_SIZE: usize = 512;

/// The minimum donor-pool size the rand/1 strategy needs (`r1`, `r2`, `r3`).
const MIN_DONORS: usize = 3;

/// The smallest subpopulation the cap may shrink a fidelity to: a target plus
/// rand/1's three donors.
const MIN_POP_SIZE: usize = MIN_DONORS + 1;

/// The per-fidelity population cap for a ladder of `n_fid` fidelities.
///
/// `MAX_TOTAL_POP_SIZE / n_fid`, floored at [`MIN_POP_SIZE`], so the sum over
/// all fidelities is at most `max(MAX_TOTAL_POP_SIZE, n_fid · MIN_POP_SIZE)` —
/// and the floor only binds above `MAX_TOTAL_POP_SIZE / MIN_POP_SIZE = 128`
/// fidelities, which no `u64` ladder can reach (`η ≥ 2` caps `n_fid` at 64).
const fn pop_cap(n_fid: usize) -> usize {
    if n_fid == 0 {
        return MIN_POP_SIZE;
    }
    let share = MAX_TOTAL_POP_SIZE / n_fid;
    if share < MIN_POP_SIZE {
        MIN_POP_SIZE
    } else {
        share
    }
}

/// The state blob producer tag and version.
const STATE_KIND: &str = "dehb";
/// The state blob schema version.
///
/// `2` adds the ladder identity a restore is validated against; a `v1` blob
/// (which carries no ladder) is refused by
/// [`restore_state`](Sampler::restore_state) rather than adopted blindly.
const STATE_VERSION: u32 = 2;

/// Differential-Evolution Hyperband: a stateful DE sampler over a Hyperband
/// fidelity schedule.
///
/// Construct with [`Dehb::new`] (min/max fidelity, default `η = 3` and the
/// reference `F = CR = 0.5`) and hand it to a study through
/// [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler), ideally paired
/// with a [`HyperbandPruner`](crate::scheduler::HyperbandPruner) over the same
/// `(min, max, η)`. See the [module documentation](self) for the algorithm.
///
/// ```
/// use atune_core::sampler::Dehb;
///
/// // Fidelities 1, 3, 9, 27 (η = 3) — four DE subpopulations.
/// let dehb = Dehb::new(1, 27)?;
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
    state: Mutex<DehbState>,
}

/// The DE operator knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DeParams {
    /// The scale factor `F`.
    f: f64,
    /// The crossover rate `CR`.
    cr: f64,
    /// How out-of-range mutant coordinates are repaired.
    boundary: BoundaryFix,
}

impl Dehb {
    /// Builds a DEHB sampler over `[min_fidelity, max_fidelity]` with the default
    /// reduction factor
    /// [`η = 3`](crate::scheduler::DEFAULT_REDUCTION_FACTOR) and the reference
    /// `F = CR = 0.5`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for a nonsense ladder — see [`RungLadder::new`] —
    /// **and** for `min_fidelity == max_fidelity`, which is not a ladder at all
    /// (see [`with_eta`](Dehb::with_eta)).
    pub fn new(min_fidelity: u64, max_fidelity: u64) -> Result<Self> {
        Self::with_eta(min_fidelity, max_fidelity, DEFAULT_REDUCTION_FACTOR)
    }

    /// Builds a DEHB sampler with an explicit reduction factor `η`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for a nonsense ladder ([`RungLadder::new`]) or for
    /// a **single-budget** one (`min_fidelity == max_fidelity`). The latter is
    /// refused rather than degenerated into "plain DE": with one fidelity the
    /// sole subpopulation is also always the target, the donor pool empties, and
    /// every rand/1 donor is a fresh uniform vector — random search wearing a DE
    /// hat. DEHB is a multi-fidelity method; a caller who wants one budget wants
    /// a different sampler.
    pub fn with_eta(min_fidelity: u64, max_fidelity: u64, eta: u32) -> Result<Self> {
        let schedule = Schedule::new(min_fidelity, max_fidelity, eta)?;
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
    #[must_use]
    pub fn target_fidelity(&self, trial_number: u64) -> Option<u64> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let job = state.trial_jobs.get(&trial_number)?;
        self.schedule.fidelities.get(job.fidelity).copied()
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
                let mut rng = rng_from_seed(seed_for_name(base_seed, &format!("dehb-init-{i}")));
                let vectors = (0..size)
                    .map(|_| random_unit_vector(&mut rng, dim))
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
        Ok(study.space().cloned().unwrap_or_else(SpaceSchema::empty))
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
            let mut rng = rng_from_seed(seed_for_name(trial.sampler_seed, "dehb"));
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
    /// Never — a failure here must not fail the trial, so a poisoned lock is
    /// swallowed (the update is simply skipped).
    fn after_trial(&self, study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        let Ok(mut state) = self.lock_state() else {
            return Ok(());
        };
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
        if !evaluated_the_bred_config(space, &trial.params, &job.vector) {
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
    /// sized `n_fid`, so adopting a state saved under `Dehb::new(1, 9)`
    /// (3 fidelities) into a `Dehb::new(1, 27)` (4) would leave every later job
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
fn should_replace(current: Option<f64>, loss: f64) -> bool {
    if !loss.is_finite() {
        return false;
    }
    current.is_none_or(|existing| loss <= existing)
}

// =========================================================================
// The immutable schedule
// =========================================================================

/// The Hyperband fidelity ladder and per-fidelity population sizes, derived once
/// from `(min, max, η)`.
#[derive(Debug, Clone, PartialEq)]
struct Schedule {
    /// The reduction factor `η`.
    eta: u32,
    /// The geometric fidelity ladder, ascending, ending at `max`.
    fidelities: Vec<u64>,
    /// The DE subpopulation size per fidelity (capped at
    /// <code>[pop_cap]\(n_fid)</code>, so the total stays inside
    /// [`MAX_TOTAL_POP_SIZE`]).
    pop_sizes: Vec<usize>,
}

impl Schedule {
    /// Builds the schedule, validating the ladder through [`RungLadder`].
    fn new(min_fidelity: u64, max_fidelity: u64, eta: u32) -> Result<Self> {
        let ladder = RungLadder::new(min_fidelity, max_fidelity, eta)?;
        if min_fidelity == max_fidelity {
            return Err(Error::InvalidSpace(format!(
                "dehb needs a fidelity ladder with room to trade: min_fidelity == \
                 max_fidelity == {min_fidelity} leaves one budget, no promotions, and a \
                 single-individual population whose donors are all fresh uniform vectors \
                 — random search, not differential evolution"
            )));
        }
        let mut fidelities = ladder.rungs().to_vec();
        // The finish line is the top fidelity; it is never a rung, so no dup.
        fidelities.push(max_fidelity);

        let n_fid = fidelities.len();
        let mut pop_sizes = vec![1usize; n_fid];
        for it in 0..n_fid {
            let (indices, n_configs) = bracket_schedule(n_fid, eta, it as u64);
            for (idx, n) in indices.iter().zip(&n_configs) {
                if let Some(size) = pop_sizes.get_mut(*idx) {
                    *size = (*size).max(*n);
                }
            }
        }
        Ok(Self {
            eta,
            fidelities,
            pop_sizes,
        })
    }

    /// The number of fidelities.
    fn n_fid(&self) -> usize {
        self.fidelities.len()
    }

    /// The ladder identity a persisted state is validated against.
    fn ladder_id(&self) -> LadderId {
        LadderId {
            min_fidelity: self.fidelities.first().copied().unwrap_or(1),
            max_fidelity: self.fidelities.last().copied().unwrap_or(1),
            eta: self.eta,
        }
    }

    /// The subpopulation size at fidelity `i`.
    fn pop_size(&self, i: usize) -> usize {
        self.pop_sizes.get(i).copied().unwrap_or(1)
    }

    /// The `(fidelity indices, config counts)` of bracket iteration `it`.
    fn bracket(&self, it: u64) -> (Vec<usize>, Vec<usize>) {
        bracket_schedule(self.n_fid(), self.eta, it)
    }
}

/// The successive-halving spacing of Hyperband bracket iteration `it` over
/// `n_fid` fidelities and reduction factor `eta`.
///
/// Returns the fidelity indices this bracket touches (ascending) and the number
/// of configurations at each, all counts clamped to
/// <code>\[1, [pop_cap]\(n_fid)]</code> with saturating arithmetic so a wide ladder can
/// never overflow or demand an unbounded allocation.
fn bracket_schedule(n_fid: usize, eta: u32, it: u64) -> (Vec<usize>, Vec<usize>) {
    if n_fid == 0 {
        return (Vec::new(), Vec::new());
    }
    // `start = it mod n_fid` is the bracket's entry (lowest) fidelity index;
    // `s = n_fid - 1 - start` is the number of promotion rungs above it.
    let start = usize::try_from(it % n_fid as u64).unwrap_or(0);
    let s = n_fid - 1 - start;
    let indices: Vec<usize> = (start..n_fid).collect();

    let cap = pop_cap(n_fid);
    let eta64 = u64::from(eta);
    let s_pow = u32::try_from(s).unwrap_or(u32::MAX);
    // n0 = floor(n_fid / (s + 1)) * eta^s, saturating and capped.
    let n0 = ((n_fid / (s + 1)) as u64)
        .saturating_mul(eta64.saturating_pow(s_pow))
        .min(cap as u64);
    let n_configs: Vec<usize> = (0..=s)
        .map(|i| {
            let denom = eta64.saturating_pow(u32::try_from(i).unwrap_or(u32::MAX));
            let n = (n0 / denom.max(1)).max(1).min(cap as u64);
            usize::try_from(n).unwrap_or(cap)
        })
        .collect();
    (indices, n_configs)
}

// =========================================================================
// The evolving state (serialized through the sampler-state seam)
// =========================================================================

/// The mutable DEHB state persisted through [`Scope::Sampler`](crate::storage::Scope).
///
/// Everything the machine needs to continue after a reopen — and nothing that
/// can be recomputed from the schedule, which lives on [`Dehb`] and is
/// reconstructed by the resuming study from the same `(min, max, η)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct DehbState {
    /// The fidelity ladder the populations are shaped for.
    ///
    /// Persisted so a restore can **refuse** a blob from a different ladder
    /// instead of adopting `n_fid`-sized vectors that do not fit this sampler's
    /// schedule (which would leave every later job indexing out of bounds).
    ladder: LadderId,
    /// The configuration dimension the populations were sized for.
    dim: usize,
    /// Whether the populations have been initialised.
    initialised: bool,
    /// The base seed the initial populations were drawn from (the first sampled
    /// trial's `sampler_seed`).
    init_seed: Option<u64>,
    /// The DE subpopulation per fidelity.
    subpops: Vec<SubPop>,
    /// The round-robin target counter per fidelity.
    parent_counter: Vec<usize>,
    /// The bracket-schedule position.
    cursor: ScheduleCursor,
    /// Per fidelity, the queue of configurations still to be promoted into it
    /// from the fidelity below.
    ///
    /// Promotion is a *queue*, not a repeated "pick the best": the candidates are
    /// drawn once from the lower fidelity's survivors and handed out one at a
    /// time, so consecutive promotions into the same rung are **distinct** even
    /// before any of them has reported back. Without it every promotion in a
    /// rung would hand out the same single best lower-fidelity config, and the
    /// rung would evaluate one point `n` times. A refill also skips every
    /// vector an in-flight job of that rung carries (see
    /// [`trial_jobs`](DehbState::trial_jobs)), so a promotion that has left the
    /// queue is not re-issued before its trial reports.
    promotion_queue: Vec<Vec<Vec<f64>>>,
    /// The still-in-flight jobs, `trial number → job`, so
    /// [`after_trial`](Sampler::after_trial) can select against the right slot.
    ///
    /// Also the record of which promotions are in flight: a job's fidelity and
    /// vector reserve that configuration at that rung until the job leaves the
    /// map.
    trial_jobs: BTreeMap<u64, Job>,
}

/// The identity of the fidelity ladder a state was built for.
///
/// Everything shaped `n_fid` in [`DehbState`] is only meaningful under the ladder
/// that produced it, so this travels with the state and a restore compares it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
struct LadderId {
    /// The lowest fidelity.
    min_fidelity: u64,
    /// The highest fidelity (the finish line).
    max_fidelity: u64,
    /// The reduction factor `η`.
    eta: u32,
}

/// One fidelity's DE subpopulation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct SubPop {
    /// The individuals, each a unit vector in `[0, 1]^dim`.
    vectors: Vec<Vec<f64>>,
    /// Each individual's fitness (a loss, smaller better); `None` = unevaluated.
    /// `Option<f64>` rather than a `f64::INFINITY` sentinel keeps the JSON state
    /// blob free of the non-finite values [`StateBlob::encode`] refuses.
    fitness: Vec<Option<f64>>,
}

/// A pending DEHB job — which slot of which fidelity a trial's config targets,
/// and the config itself (kept so selection can place it without re-deriving).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Job {
    /// The target fidelity index.
    fidelity: usize,
    /// The target slot in that fidelity's subpopulation.
    slot: usize,
    /// The bred unit vector.
    vector: Vec<f64>,
}

/// The position in the bracket schedule: which bracket iteration, which rung
/// within it, and which config within the rung.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct ScheduleCursor {
    /// The Hyperband bracket iteration (grows without bound; `mod n_fid` selects
    /// the bracket shape).
    iteration: u64,
    /// The rung index within the current bracket.
    rung: usize,
    /// The config index within the current rung.
    config: usize,
}

/// The scheduled coordinates of one job: which subpopulation slot it targets and
/// the rung context the breeding rules need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct JobSlot {
    /// The fidelity index the job runs at.
    fidelity: usize,
    /// The target slot in that fidelity's subpopulation.
    slot: usize,
    /// How many configurations this rung takes (the promotion/donor width).
    num_configs: usize,
    /// Whether this is the bracket's entry (lowest) rung, which never promotes.
    is_entry: bool,
}

impl DehbState {
    /// Advances the schedule by one job and breeds its configuration.
    ///
    /// Returns `(fidelity index, target slot, unit vector)`.
    ///
    /// # Errors
    ///
    /// [`Error::Sampler`] if the state's shape does not fit the live schedule.
    /// [`restore_state`](Sampler::restore_state) already refuses to build such a
    /// state, so this is unreachable in practice — it exists so that no future
    /// shape drift can turn a library path into an out-of-bounds **panic**.
    fn next_job(
        &mut self,
        schedule: &Schedule,
        params: &DeParams,
        rng: &mut ChaCha8Rng,
    ) -> Result<(usize, usize, Vec<f64>)> {
        let (indices, n_configs) = schedule.bracket(self.cursor.iteration);
        if indices.is_empty() {
            // A zero-fidelity schedule cannot arise: `Schedule::new` rejects a
            // single-budget ladder, so there are always at least two fidelities.
            return Err(Error::Sampler(
                "dehb has no fidelity to schedule a job on".into(),
            ));
        }
        // Defensive against a cursor that a mismatched resume left out of range.
        if self.cursor.rung >= indices.len() {
            self.cursor.rung = 0;
            self.cursor.config = 0;
        }
        let rung_j = self.cursor.rung;
        let (Some(&fidelity), Some(&num_configs)) = (indices.get(rung_j), n_configs.get(rung_j))
        else {
            return Err(Error::Sampler(format!(
                "dehb bracket cursor (rung {rung_j}) is outside the bracket's {} rungs",
                indices.len()
            )));
        };

        // Round-robin target within the fidelity's subpopulation. Checked, not
        // indexed: a state whose vectors are shorter than the live ladder is an
        // error, never a panic.
        let (Some(sub), Some(counter)) = (
            self.subpops.get(fidelity),
            self.parent_counter.get(fidelity),
        ) else {
            return Err(Error::Sampler(format!(
                "dehb state does not fit its schedule: fidelity index {fidelity} against {} \
                 subpopulations and {} parent counters",
                self.subpops.len(),
                self.parent_counter.len()
            )));
        };
        let pop = sub.vectors.len().max(1);
        let slot = *counter % pop;
        if let Some(counter) = self.parent_counter.get_mut(fidelity) {
            *counter = (slot + 1) % pop;
        }

        let job = JobSlot {
            fidelity,
            slot,
            num_configs,
            is_entry: rung_j == 0,
        };
        let vector = self.acquire_config(schedule, params, job, rng);
        self.advance_cursor(indices.len(), &n_configs);
        Ok((fidelity, slot, vector))
    }

    /// Breeds the configuration for one scheduled job.
    fn acquire_config(
        &mut self,
        schedule: &Schedule,
        params: &DeParams,
        job: JobSlot,
        rng: &mut ChaCha8Rng,
    ) -> Vec<f64> {
        let JobSlot {
            fidelity: i,
            slot,
            num_configs,
            is_entry,
        } = job;
        let target = self
            .subpops
            .get(i)
            .and_then(|sub| sub.vectors.get(slot))
            .cloned()
            .unwrap_or_else(|| vec![0.5; self.dim]);
        let lower = i.saturating_sub(1);
        let first_cycle = self.cursor.iteration < schedule.n_fid() as u64;

        // Promotion: in the first Hyperband cycle, a non-entry rung warm-copies
        // survivors of the fidelity below, one per job, from a queue.
        if first_cycle
            && !is_entry
            && let Some(promoted) = self.take_promotion(lower, i, num_configs)
        {
            return promoted;
        }

        // DE evolution: rand/1 mutation from the lower fidelity's survivors,
        // binomial crossover with the target, boundary repair.
        let donors = self.donor_pool(lower, num_configs, &target, rng);
        // `donor_pool` fills to `MIN_DONORS` and `sample_distinct` then yields
        // exactly three in-range indices, so both patterns below always match —
        // they are written as checked destructuring so that neither a degenerate
        // pool nor a future change to either helper can index out of bounds.
        let pick = sample_distinct(rng, donors.len(), MIN_DONORS);
        let &[r1, r2, r3] = pick.as_slice() else {
            // Cannot form a rand/1 mutant — hand back the target unchanged rather
            // than panic (only reachable if the pool is under-filled).
            return target;
        };
        let (Some(x1), Some(x2), Some(x3)) = (donors.get(r1), donors.get(r2), donors.get(r3))
        else {
            return target;
        };
        let mutant = mutation_rand1(x1, x2, x3, params.f);
        let mut child = crossover_bin(&target, &mutant, params.cr, rng);
        params.boundary.apply(&mut child);
        child
    }

    /// The mutation donor pool: the top `num_configs` survivors of fidelity
    /// `lower`, minus the target, filled to at least [`MIN_DONORS`] with fresh
    /// uniform vectors (the under-filled degenerate case).
    fn donor_pool(
        &self,
        lower: usize,
        num_configs: usize,
        target: &[f64],
        rng: &mut ChaCha8Rng,
    ) -> Vec<Vec<f64>> {
        let mut pool: Vec<Vec<f64>> = self
            .evaluated_sorted(lower)
            .into_iter()
            .take(num_configs.max(1))
            .map(|(_, vector)| vector.to_vec())
            .collect();
        pool.retain(|vector| vector.as_slice() != target);
        while pool.len() < MIN_DONORS {
            pool.push(random_unit_vector(rng, self.dim));
        }
        pool
    }

    /// The evaluated individuals of fidelity `i`, best (smallest loss) first.
    fn evaluated_sorted(&self, i: usize) -> Vec<(f64, &[f64])> {
        let Some(sub) = self.subpops.get(i) else {
            return Vec::new();
        };
        let mut evaluated: Vec<(f64, &[f64])> = sub
            .fitness
            .iter()
            .zip(&sub.vectors)
            .filter_map(|(fit, vector)| fit.map(|loss| (loss, vector.as_slice())))
            .collect();
        evaluated.sort_by(|a, b| a.0.total_cmp(&b.0));
        evaluated
    }

    /// Takes the next configuration to promote from fidelity `lower` into
    /// fidelity `i`, refilling the queue when it runs dry.
    ///
    /// A refill takes the best `num_configs` evaluated individuals of the lower
    /// fidelity that are not already **reserved** at fidelity `i` (see
    /// [`is_reserved_at`](Self::is_reserved_at)): held by its population, still
    /// queued, or in flight there. "Not already held" keeps the higher
    /// population diverse and avoids re-evaluating a point it has already seen
    /// (the reference's diversity rule); "not in flight" keeps a promotion that
    /// has left the queue but not yet reported from being handed out a second
    /// time when the queue refills before its trial finishes. `None` when there
    /// is nothing to promote (nothing evaluated below yet, or everything below
    /// is already reserved up here), and the caller then breeds by DE instead.
    fn take_promotion(&mut self, lower: usize, i: usize, num_configs: usize) -> Option<Vec<f64>> {
        if self.promotion_queue.get(i).is_some_and(Vec::is_empty) {
            // Clone out of the immutable borrow before touching the queue.
            let fresh: Vec<Vec<f64>> = if self.subpops.get(i).is_some() {
                self.evaluated_sorted(lower)
                    .into_iter()
                    .filter(|(_, vector)| !self.is_reserved_at(i, vector))
                    .map(|(_, vector)| vector.to_vec())
                    .take(num_configs.max(1))
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(queue) = self.promotion_queue.get_mut(i) {
                *queue = fresh;
            }
        }
        let queue = self.promotion_queue.get_mut(i)?;
        if queue.is_empty() {
            return None;
        }
        Some(queue.remove(0))
    }

    /// Whether `vector` is already spoken for at fidelity `i`: held by its
    /// subpopulation, waiting in its promotion queue, or the configuration of a
    /// still-in-flight job that targets it.
    ///
    /// The in-flight part needs no state of its own: [`trial_jobs`] already
    /// persists every pending job's fidelity and vector, so the reservation is
    /// released exactly when the job leaves the map — at
    /// [`after_trial`](Sampler::after_trial) for a completed, pruned or failed
    /// trial, or at the next ask for a trial the view reports failed without
    /// ever being told back ([`release_failed_jobs`](Self::release_failed_jobs))
    /// — and a snapshot carries it across a restore.
    ///
    /// [`trial_jobs`]: DehbState::trial_jobs
    fn is_reserved_at(&self, i: usize, vector: &[f64]) -> bool {
        let held = self
            .subpops
            .get(i)
            .is_some_and(|sub| sub.vectors.iter().any(|held| held == vector));
        let queued = self
            .promotion_queue
            .get(i)
            .is_some_and(|queue| queue.iter().any(|queued| queued == vector));
        let in_flight = self
            .trial_jobs
            .values()
            .any(|job| job.fidelity == i && job.vector == vector);
        held || queued || in_flight
    }

    /// Drops the pending job of every trial `study` already reports
    /// [`Failed`](TrialState::Failed).
    ///
    /// A failed trial's job is normally consumed by
    /// [`after_trial`](Sampler::after_trial). A reservation the study loop
    /// abandons after sampling (its claim failed) is marked failed in storage
    /// without that callback, so its job would otherwise stay in the map — and
    /// in every later state blob — for the life of the study, and a promotion
    /// it held would stay reserved. A failed trial can never be selected on, so
    /// dropping its job early changes no selection: a later `after_trial` for it
    /// finds no job and returns, exactly as it would after consuming one.
    fn release_failed_jobs(&mut self, study: &StudyView) {
        self.trial_jobs.retain(|&number, _| {
            study
                .get(TrialNumber::new(number))
                .is_none_or(|trial| trial.state != TrialState::Failed)
        });
    }

    /// Steps the cursor: config → rung → bracket iteration.
    fn advance_cursor(&mut self, n_rungs: usize, n_configs: &[usize]) {
        self.cursor.config += 1;
        let rung_capacity = n_configs.get(self.cursor.rung).copied().unwrap_or(1);
        if self.cursor.config >= rung_capacity {
            self.cursor.config = 0;
            self.cursor.rung += 1;
            if self.cursor.rung >= n_rungs {
                self.cursor.rung = 0;
                self.cursor.iteration += 1;
            }
        }
    }

    /// Consumes a finished trial's pending job, if it has one.
    ///
    /// Taking it is unconditional at the top of
    /// [`after_trial`](Sampler::after_trial): a job is pending exactly while its
    /// trial is in flight, so a trial that ends without feeding selection (a
    /// failure, a multi-objective study, a template trial) must still release it
    /// or the map — and the state blob built from it — grows for the life of the
    /// study.
    fn take_job(&mut self, trial_number: u64) -> Option<Job> {
        self.trial_jobs.remove(&trial_number)
    }

    /// DE selection for a finished job: replace its target slot iff its loss
    /// wins.
    fn select(&mut self, job: &Job, loss: f64) {
        let Some(sub) = self.subpops.get_mut(job.fidelity) else {
            return;
        };
        let Some(current) = sub.fitness.get_mut(job.slot) else {
            return;
        };
        if should_replace(*current, loss) {
            *current = Some(loss);
            if let Some(vector) = sub.vectors.get_mut(job.slot) {
                vector.clone_from(&job.vector);
            }
        }
    }
}

#[cfg(test)]
mod tests;
