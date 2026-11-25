use super::de;
use super::sampler::{DeParams, MAX_TOTAL_POP_SIZE};
use crate::error::{Error, Result};
use crate::id::TrialNumber;
use crate::scheduler::RungLadder;
use crate::trial::TrialState;
use crate::view::StudyView;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The minimum donor-pool size the rand/1 strategy needs (`r1`, `r2`, `r3`).
pub(super) const MIN_DONORS: usize = 3;

/// The smallest subpopulation the cap may shrink a fidelity to: a target plus
/// rand/1's three donors.
pub(super) const MIN_POP_SIZE: usize = MIN_DONORS + 1;

/// The per-fidelity population cap for a ladder of `n_fid` fidelities.
///
/// `MAX_TOTAL_POP_SIZE / n_fid`, floored at [`MIN_POP_SIZE`], so the sum over
/// all fidelities is at most `max(MAX_TOTAL_POP_SIZE, n_fid · MIN_POP_SIZE)` —
/// and the floor only binds above `MAX_TOTAL_POP_SIZE / MIN_POP_SIZE = 128`
/// fidelities, which no `u64` ladder can reach (`η ≥ 2` caps `n_fid` at 64).
pub(super) const fn pop_cap(n_fid: usize) -> usize {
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

// =========================================================================
// The immutable schedule
// =========================================================================

/// The Hyperband fidelity ladder and per-fidelity population sizes, derived once
/// from `(min, max, η)`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Schedule {
    /// The reduction factor `η`.
    pub(super) eta: u32,
    /// The geometric fidelity ladder, ascending, ending at `max`.
    pub(super) fidelities: Vec<u64>,
    /// The DE subpopulation size per fidelity (capped at
    /// <code>[pop_cap]\(n_fid)</code>, so the total stays inside
    /// [`MAX_TOTAL_POP_SIZE`]).
    pub(super) pop_sizes: Vec<usize>,
}

impl Schedule {
    /// Builds the schedule, validating the ladder through [`RungLadder`].
    pub(super) fn try_new(min_fidelity: u64, max_fidelity: u64, eta: u32) -> Result<Self> {
        let ladder = RungLadder::try_new(min_fidelity, max_fidelity, eta)?;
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
    pub(super) fn n_fid(&self) -> usize {
        self.fidelities.len()
    }

    /// The ladder identity a persisted state is validated against.
    pub(super) fn ladder_id(&self) -> LadderId {
        LadderId {
            min_fidelity: self.fidelities.first().copied().unwrap_or(1),
            max_fidelity: self.fidelities.last().copied().unwrap_or(1),
            eta: self.eta,
        }
    }

    /// The subpopulation size at fidelity `i`.
    pub(super) fn pop_size(&self, i: usize) -> usize {
        self.pop_sizes.get(i).copied().unwrap_or(1)
    }

    /// The `(fidelity indices, config counts)` of bracket iteration `it`.
    pub(super) fn bracket(&self, it: u64) -> (Vec<usize>, Vec<usize>) {
        bracket_schedule(self.n_fid(), self.eta, it)
    }
}

impl DehbState {
    /// Refuses a persisted state that cannot have been produced by this schedule.
    ///
    /// Keep this check before `Dehb::restore_state` replaces the live state: a
    /// same-ladder blob can still have malformed per-rung shapes or indices.
    pub(super) fn validate(&self, schedule: &Schedule) -> Result<()> {
        if self.ladder != schedule.ladder_id() {
            return Err(invalid_state("fidelity ladder does not match the sampler"));
        }
        if !self.initialised {
            return validate_uninitialised(self);
        }
        let n_fid = schedule.n_fid();
        validate_initialised_shape(self, n_fid)?;
        validate_fidelity_state(self, schedule)?;
        validate_schedule_cursor(self, schedule)?;
        validate_pending_jobs(self, schedule, n_fid)
    }
}

fn invalid_state(why: &str) -> Error {
    Error::Sampler(format!("invalid dehb state: {why}"))
}

fn validate_uninitialised(state: &DehbState) -> Result<()> {
    if state.dim != 0
        || state.init_seed.is_some()
        || !state.subpops.is_empty()
        || !state.parent_counter.is_empty()
        || state.cursor != ScheduleCursor::default()
        || !state.promotion_queue.is_empty()
        || !state.trial_jobs.is_empty()
    {
        return Err(invalid_state("uninitialised state contains live DE data"));
    }
    Ok(())
}

fn validate_initialised_shape(state: &DehbState, n_fid: usize) -> Result<()> {
    if state.dim == 0 || state.init_seed.is_none() {
        return Err(invalid_state("initialised state has no dimension or seed"));
    }
    if state.subpops.len() != n_fid
        || state.parent_counter.len() != n_fid
        || state.promotion_queue.len() != n_fid
    {
        return Err(invalid_state(
            "per-fidelity state does not match the ladder",
        ));
    }
    Ok(())
}

fn validate_fidelity_state(state: &DehbState, schedule: &Schedule) -> Result<()> {
    for (i, (subpop, (counter, queue))) in state
        .subpops
        .iter()
        .zip(state.parent_counter.iter().zip(&state.promotion_queue))
        .enumerate()
    {
        validate_fidelity(state, schedule, i, subpop, *counter, queue)?;
    }
    Ok(())
}

fn validate_fidelity(
    state: &DehbState,
    schedule: &Schedule,
    index: usize,
    subpop: &SubPop,
    counter: usize,
    queue: &[Vec<f64>],
) -> Result<()> {
    let expected = schedule.pop_size(index);
    if subpop.vectors.len() != expected || subpop.fitness.len() != expected {
        return Err(invalid_state(
            "subpopulation and fitness shapes do not match the schedule",
        ));
    }
    if counter >= expected {
        return Err(invalid_state("parent counter is outside its subpopulation"));
    }
    if queue.len() > expected {
        return Err(invalid_state(
            "promotion queue exceeds its target population",
        ));
    }
    if subpop
        .vectors
        .iter()
        .any(|vector| !valid_unit_vector(vector, state.dim))
        || queue
            .iter()
            .any(|vector| !valid_unit_vector(vector, state.dim))
    {
        return Err(invalid_state(
            "population or promotion vector is outside the unit cube",
        ));
    }
    if subpop
        .fitness
        .iter()
        .flatten()
        .any(|fitness| !fitness.is_finite())
    {
        return Err(invalid_state("fitness contains a non-finite value"));
    }
    Ok(())
}

fn validate_schedule_cursor(state: &DehbState, schedule: &Schedule) -> Result<()> {
    let (indices, n_configs) = schedule.bracket(state.cursor.iteration);
    if state.cursor.rung >= indices.len()
        || n_configs
            .get(state.cursor.rung)
            .is_none_or(|limit| state.cursor.config >= *limit)
    {
        return Err(invalid_state("schedule cursor is outside its bracket"));
    }
    if state.cursor.iteration == u64::MAX && cursor_is_last_job(state.cursor, &indices, &n_configs)
    {
        return Err(invalid_state(
            "schedule cursor has exhausted its iteration counter",
        ));
    }
    Ok(())
}

fn validate_pending_jobs(state: &DehbState, schedule: &Schedule, n_fid: usize) -> Result<()> {
    if state.trial_jobs.values().any(|job| {
        job.fidelity >= n_fid
            || job.slot >= schedule.pop_size(job.fidelity)
            || !valid_unit_vector(&job.vector, state.dim)
    }) {
        return Err(invalid_state("pending job is outside its population shape"));
    }
    Ok(())
}

fn valid_unit_vector(vector: &[f64], dim: usize) -> bool {
    vector.len() == dim
        && vector
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
}

fn cursor_is_last_job(cursor: ScheduleCursor, indices: &[usize], n_configs: &[usize]) -> bool {
    cursor.rung + 1 == indices.len()
        && n_configs
            .get(cursor.rung)
            .is_some_and(|limit| cursor.config + 1 == *limit)
}

/// The successive-halving spacing of Hyperband bracket iteration `it` over
/// `n_fid` fidelities and reduction factor `eta`.
///
/// Returns the fidelity indices this bracket touches (ascending) and the number
/// of configurations at each, all counts clamped to
/// <code>\[1, [pop_cap]\(n_fid)]</code> with saturating arithmetic so a wide ladder can
/// never overflow or demand an unbounded allocation.
pub(super) fn bracket_schedule(n_fid: usize, eta: u32, it: u64) -> (Vec<usize>, Vec<usize>) {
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
/// can be recomputed from the schedule, which lives on [`Dehb`](crate::sampler::dehb::Dehb) and is
/// reconstructed by the resuming study from the same `(min, max, η)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct DehbState {
    /// The fidelity ladder the populations are shaped for.
    ///
    /// Persisted so a restore can **refuse** a blob from a different ladder
    /// instead of adopting `n_fid`-sized vectors that do not fit this sampler's
    /// schedule (which would leave every later job indexing out of bounds).
    pub(super) ladder: LadderId,
    /// The configuration dimension the populations were sized for.
    pub(super) dim: usize,
    /// Whether the populations have been initialised.
    pub(super) initialised: bool,
    /// The base seed the initial populations were drawn from (the first sampled
    /// trial's `sampler_seed`).
    pub(super) init_seed: Option<u64>,
    /// The DE subpopulation per fidelity.
    pub(super) subpops: Vec<SubPop>,
    /// The round-robin target counter per fidelity.
    pub(super) parent_counter: Vec<usize>,
    /// The bracket-schedule position.
    pub(super) cursor: ScheduleCursor,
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
    pub(super) promotion_queue: Vec<Vec<Vec<f64>>>,
    /// The still-in-flight jobs, `trial number → job`, so
    /// [`after_trial`](crate::sampler::Sampler::after_trial) can select against the right slot.
    ///
    /// Also the record of which promotions are in flight: a job's fidelity and
    /// vector reserve that configuration at that rung until the job leaves the
    /// map.
    pub(super) trial_jobs: BTreeMap<u64, Job>,
}

/// The identity of the fidelity ladder a state was built for.
///
/// Everything shaped `n_fid` in [`DehbState`] is only meaningful under the ladder
/// that produced it, so this travels with the state and a restore compares it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct LadderId {
    /// The lowest fidelity.
    pub(super) min_fidelity: u64,
    /// The highest fidelity (the finish line).
    pub(super) max_fidelity: u64,
    /// The reduction factor `η`.
    pub(super) eta: u32,
}

/// One fidelity's DE subpopulation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct SubPop {
    /// The individuals, each a unit vector in `[0, 1]^dim`.
    pub(super) vectors: Vec<Vec<f64>>,
    /// Each individual's fitness (a loss, smaller better); `None` = unevaluated.
    /// `Option<f64>` rather than a `f64::INFINITY` sentinel keeps the JSON state
    /// blob free of the non-finite values [`crate::storage::StateBlob::encode`] refuses.
    pub(super) fitness: Vec<Option<f64>>,
}

/// A pending DEHB job — which slot of which fidelity a trial's config targets,
/// and the config itself (kept so selection can place it without re-deriving).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Job {
    /// The target fidelity index.
    pub(super) fidelity: usize,
    /// The target slot in that fidelity's subpopulation.
    pub(super) slot: usize,
    /// The bred unit vector.
    pub(super) vector: Vec<f64>,
}

/// The position in the bracket schedule: which bracket iteration, which rung
/// within it, and which config within the rung.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct ScheduleCursor {
    /// The Hyperband bracket iteration (grows without bound; `mod n_fid` selects
    /// the bracket shape).
    pub(super) iteration: u64,
    /// The rung index within the current bracket.
    pub(super) rung: usize,
    /// The config index within the current rung.
    pub(super) config: usize,
}

/// The scheduled coordinates of one job: which subpopulation slot it targets and
/// the rung context the breeding rules need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct JobSlot {
    /// The fidelity index the job runs at.
    pub(super) fidelity: usize,
    /// The target slot in that fidelity's subpopulation.
    pub(super) slot: usize,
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
    /// [`restore_state`](crate::sampler::Sampler::restore_state) already refuses to build such a
    /// state, so this is unreachable in practice — it exists so that no future
    /// shape drift can turn a library path into an out-of-bounds **panic**.
    pub(super) fn next_job(
        &mut self,
        schedule: &Schedule,
        params: &DeParams,
        rng: &mut ChaCha8Rng,
    ) -> Result<(usize, usize, Vec<f64>)> {
        let (indices, n_configs) = schedule.bracket(self.cursor.iteration);
        if indices.is_empty() {
            // A zero-fidelity schedule cannot arise: `Schedule::try_new` rejects a
            // single-budget ladder, so there are always at least two fidelities.
            return Err(Error::Sampler(
                "dehb has no fidelity to schedule a job on".into(),
            ));
        }
        let rung_j = self.cursor.rung;
        let (Some(&fidelity), Some(&num_configs)) = (indices.get(rung_j), n_configs.get(rung_j))
        else {
            return Err(Error::Sampler(format!(
                "dehb bracket cursor (rung {rung_j}) is outside the bracket's {} rungs",
                indices.len()
            )));
        };
        if self.cursor.config >= num_configs {
            return Err(Error::Sampler(format!(
                "dehb bracket cursor (config {}) is outside rung {rung_j}'s {num_configs} configs",
                self.cursor.config
            )));
        }
        // Preflight advancement before changing counters, queues, populations or RNG.
        let next_cursor = self.advanced_cursor(indices.len(), &n_configs)?;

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
        self.cursor = next_cursor;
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
        let pick = de::sample_distinct(rng, donors.len(), MIN_DONORS);
        let &[r1, r2, r3] = pick.as_slice() else {
            // Cannot form a rand/1 mutant — hand back the target unchanged rather
            // than panic (only reachable if the pool is under-filled).
            return target;
        };
        let (Some(x1), Some(x2), Some(x3)) = (donors.get(r1), donors.get(r2), donors.get(r3))
        else {
            return target;
        };
        let mutant = de::mutation_rand1(x1, x2, x3, params.f);
        let mut child = de::crossover_bin(&target, &mutant, params.cr, rng);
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
            pool.push(de::random_unit_vector(rng, self.dim));
        }
        pool
    }

    /// The evaluated individuals of fidelity `i`, best (smallest loss) first.
    pub(super) fn evaluated_sorted(&self, i: usize) -> Vec<(f64, &[f64])> {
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
    /// [`after_trial`](crate::sampler::Sampler::after_trial) for a completed, pruned or failed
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
    /// [`after_trial`](crate::sampler::Sampler::after_trial). A reservation the study loop
    /// abandons after sampling (its claim failed) is marked failed in storage
    /// without that callback, so its job would otherwise stay in the map — and
    /// in every later state blob — for the life of the study, and a promotion
    /// it held would stay reserved. A failed trial can never be selected on, so
    /// dropping its job early changes no selection: a later `after_trial` for it
    /// finds no job and returns, exactly as it would after consuming one.
    pub(super) fn release_failed_jobs(&mut self, study: &StudyView) {
        self.trial_jobs.retain(|&number, _| {
            study
                .get(TrialNumber::new(number))
                .is_none_or(|trial| trial.state != TrialState::Failed)
        });
    }

    /// Computes the next config → rung → bracket cursor without mutating state.
    fn advanced_cursor(&self, n_rungs: usize, n_configs: &[usize]) -> Result<ScheduleCursor> {
        let mut next = self.cursor;
        next.config = next
            .config
            .checked_add(1)
            .ok_or_else(|| Error::Sampler("dehb schedule config cursor is exhausted".into()))?;
        if next.config >= n_configs[next.rung] {
            next.config = 0;
            next.rung = next
                .rung
                .checked_add(1)
                .ok_or_else(|| Error::Sampler("dehb schedule rung cursor is exhausted".into()))?;
            if next.rung >= n_rungs {
                next.rung = 0;
                next.iteration = next.iteration.checked_add(1).ok_or_else(|| {
                    Error::Sampler("dehb schedule iteration cursor is exhausted".into())
                })?;
            }
        }
        Ok(next)
    }

    /// Consumes a finished trial's pending job, if it has one.
    ///
    /// Taking it is unconditional at the top of
    /// [`after_trial`](crate::sampler::Sampler::after_trial): a job is pending exactly while its
    /// trial is in flight, so a trial that ends without feeding selection (a
    /// failure, a multi-objective study, a template trial) must still release it
    /// or the map — and the state blob built from it — grows for the life of the
    /// study.
    pub(super) fn take_job(&mut self, trial_number: u64) -> Option<Job> {
        self.trial_jobs.remove(&trial_number)
    }

    /// DE selection for a finished job: replace its target slot iff its loss
    /// wins.
    pub(super) fn select(&mut self, job: &Job, loss: f64) {
        let Some(sub) = self.subpops.get_mut(job.fidelity) else {
            return;
        };
        let Some(current) = sub.fitness.get_mut(job.slot) else {
            return;
        };
        if super::sampler::should_replace(*current, loss) {
            *current = Some(loss);
            if let Some(vector) = sub.vectors.get_mut(job.slot) {
                vector.clone_from(&job.vector);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DehbState, Job, Schedule, ScheduleCursor, SubPop};
    use crate::error::Error;
    use std::collections::BTreeMap;

    /// Builds the small schedule shared by the state validation cases.
    fn schedule() -> Schedule {
        Schedule::try_new(1, 9, 3).unwrap()
    }

    /// Builds a valid initialized state for the supplied schedule.
    fn initialised_state(schedule: &Schedule) -> DehbState {
        let n_fid = schedule.n_fid();
        DehbState {
            ladder: schedule.ladder_id(),
            dim: 2,
            initialised: true,
            init_seed: Some(7),
            subpops: schedule
                .pop_sizes
                .iter()
                .map(|&size| SubPop {
                    vectors: vec![vec![0.5; 2]; size],
                    fitness: vec![None; size],
                })
                .collect(),
            parent_counter: vec![0; n_fid],
            cursor: ScheduleCursor::default(),
            promotion_queue: vec![Vec::new(); n_fid],
            trial_jobs: BTreeMap::new(),
        }
    }

    /// Checks that invalid state is rejected as a sampler error.
    fn assert_sampler_error(state: &DehbState, schedule: &Schedule) {
        let error = state
            .validate(schedule)
            .expect_err("invalid state must be rejected");
        assert!(matches!(error, Error::Sampler(_)));
    }

    #[test]
    fn uninitialised_state_rejects_each_kind_of_live_de_data() {
        let schedule = schedule();
        let mut base = DehbState {
            ladder: schedule.ladder_id(),
            ..DehbState::default()
        };

        base.init_seed = Some(7);
        assert_sampler_error(&base, &schedule);

        base = DehbState {
            ladder: schedule.ladder_id(),
            ..DehbState::default()
        };
        base.subpops.push(SubPop::default());
        assert_sampler_error(&base, &schedule);

        base = DehbState {
            ladder: schedule.ladder_id(),
            ..DehbState::default()
        };
        base.parent_counter.push(0);
        assert_sampler_error(&base, &schedule);

        base = DehbState {
            ladder: schedule.ladder_id(),
            ..DehbState::default()
        };
        base.cursor.iteration = 1;
        assert_sampler_error(&base, &schedule);

        base = DehbState {
            ladder: schedule.ladder_id(),
            ..DehbState::default()
        };
        base.promotion_queue.push(Vec::new());
        assert_sampler_error(&base, &schedule);

        base = DehbState {
            ladder: schedule.ladder_id(),
            ..DehbState::default()
        };
        base.trial_jobs.insert(
            1,
            Job {
                fidelity: 0,
                slot: 0,
                vector: vec![0.5; 2],
            },
        );
        assert_sampler_error(&base, &schedule);
    }

    #[test]
    fn initialised_state_requires_a_dimension_and_seed() {
        let schedule = schedule();

        let mut no_dimension = initialised_state(&schedule);
        no_dimension.dim = 0;
        for subpop in &mut no_dimension.subpops {
            for vector in &mut subpop.vectors {
                vector.clear();
            }
        }
        assert_sampler_error(&no_dimension, &schedule);

        let mut no_seed = initialised_state(&schedule);
        no_seed.init_seed = None;
        assert_sampler_error(&no_seed, &schedule);
    }

    #[test]
    fn fidelity_state_checks_counter_and_promotion_queue_capacity() {
        let schedule = schedule();

        let mut counter = initialised_state(&schedule);
        counter.parent_counter[0] = schedule.pop_size(0);
        assert_sampler_error(&counter, &schedule);

        let mut full_queue = initialised_state(&schedule);
        full_queue.promotion_queue[1] = vec![vec![0.5; 2]; schedule.pop_size(1)];
        full_queue
            .validate(&schedule)
            .expect("a queue at capacity is valid");

        let mut oversized_queue = initialised_state(&schedule);
        oversized_queue.promotion_queue[1] = vec![vec![0.5; 2]; schedule.pop_size(1) + 1];
        assert_sampler_error(&oversized_queue, &schedule);
    }

    #[test]
    fn schedule_cursor_rejects_invalid_rung_and_config_independently() {
        let schedule = schedule();

        let mut rung = initialised_state(&schedule);
        rung.cursor.rung = schedule.n_fid();
        assert_sampler_error(&rung, &schedule);

        let mut config = initialised_state(&schedule);
        let (_, config_limits) = schedule.bracket(config.cursor.iteration);
        config.cursor.config = config_limits[config.cursor.rung];
        assert_sampler_error(&config, &schedule);
    }

    #[test]
    fn pending_job_rejects_invalid_fidelity_and_slot_independently() {
        let schedule = schedule();

        let mut fidelity = initialised_state(&schedule);
        fidelity.trial_jobs.insert(
            1,
            Job {
                fidelity: schedule.n_fid(),
                slot: 0,
                vector: vec![0.5; 2],
            },
        );
        assert_sampler_error(&fidelity, &schedule);

        let mut slot = initialised_state(&schedule);
        slot.trial_jobs.insert(
            1,
            Job {
                fidelity: 0,
                slot: schedule.pop_size(0),
                vector: vec![0.5; 2],
            },
        );
        assert_sampler_error(&slot, &schedule);
    }
}
