//! A **storage-free, in-run population controller**.
//!
//! PBT/PB2 exploit and explore for N members that live inside *one* training
//! process and share its expensive substrate (a replay buffer, a world model,
//! an environment pool).
//!
//! The [`Pb2`](super::Pb2) scheduler tunes a population of *trials*: every
//! exploit is a checkpoint fork through storage, and every member pays for its
//! own environment interaction. An in-run population instead keeps all members
//! in memory — SEARL-style shared replay for off-policy learners, disjoint
//! worker blocks for PPO, per-member actor-critics over one shared world model for
//! model-based agents — so an exploit is an in-memory weight copy at an
//! iteration boundary and the population costs gradient compute rather than
//! environment steps. The host owns the learners; this controller owns only the
//! decisions:
//!
//! 1. [`params`](InRunPopulation::params) gives each member its configuration;
//! 2. at each boundary the host [`report`](InRunPopulation::report)s every
//!    member's progress (environment transitions, gradient steps — any
//!    monotone unit), fitness, and feasibility (a health constraint);
//! 3. [`decide`](InRunPopulation::decide) returns the [`Exploit`]s to apply:
//!    copy the donor's learner state into the recipient, then set the
//!    recipient's new parameters.
//!
//! ```
//! use atune::pb2::{Explore, Feasibility, InRunPopulation};
//! use atune::{Distribution, ParamSpec, SpaceSchema};
//!
//! let space = SpaceSchema::try_new([ParamSpec::try_new("lr", Distribution::try_new_with_log_float(1e-5, 1e-2)?)?])?;
//! let mut population = InRunPopulation::builder(space, 4).seed(7).explore(Explore::Pb2).build()?;
//! for boundary in 1..=6_u32 {
//!     for member in 0..population.members() {
//!         let lr = population.params(member).and_then(|p| p.get("lr")).and_then(|v| v.as_f64());
//!         // ...train `member` for one interval with `lr`...
//!         let fitness = -(lr.unwrap_or(1.0).ln() - 3e-4_f64.ln()).abs(); // stand-in
//!         population.report(member, f64::from(boundary) * 1e3, fitness, Feasibility::Feasible)?;
//!     }
//!     for exploit in population.decide()? {
//!         // host: copy learner `exploit.donor` into `exploit.recipient`, then
//!         // apply `exploit.params` to the recipient.
//!         let _ = (exploit.recipient, exploit.donor, &exploit.params);
//!     }
//! }
//! let schedule = population.lineage(population.best().unwrap_or(0));
//! assert!(schedule.is_some_and(|entries| !entries.is_empty()));
//! # Ok::<(), atune::Error>(())
//! ```
//!
//! # What differs from the trial-level [`Pb2`](super::Pb2)
//!
//! - **Every interval is an observation.** Each report after the first yields a
//!   `(round, θ, start fitness) → Δfitness / Δprogress` row, roots included, so
//!   the GP sees N rows per boundary instead of only fork-versus-parent pairs.
//! - **Start fitness is a GP input** (`MultiTaskPB2`, Hog et al., TMLR 2025):
//!   improvement depends on where a learner starts; the query fixes it at the
//!   donor's fitness.
//! - **Estimated noise** ([`TvGp::try_new_with_noise`]) instead of a fixed jitter.
//! - **Time is the decision round**, not a span normalized to `[0, 1]`, so the
//!   forgetting factor `(1 − ε)^(Δround/2)` genuinely discounts old rounds.
//! - **Boundary-local batch diversity**: every kept member's `θ` and every
//!   earlier proposal of the same round enter the variance model as pending
//!   points, and a proposal whose snapped parameters duplicate a live member is
//!   rejected in favour of the next-best candidate.
//! - **A trust region** around the donor (half-width
//!   [`DEFAULT_TRUST_REGION`] per unit axis; BG-PBT, Wan et al., `AutoML` 2022):
//!   GP-UCB over the whole space picks its corners, where a few noisy rows
//!   leave the most variance. In PPO experiments, unbounded PB2 lost
//!   learning-curve area to plain PBT; the trust region recovered most of it.
//! - **Feasibility**: an infeasible member (or one reporting a non-finite
//!   fitness) is never a donor, and is replaced whenever an eligible donor
//!   exists — health signals are constraints, not penalties.
//!
//! # Determinism
//!
//! A pure function of the seed, the space, the configuration, and the report
//! sequence. Round randomness comes from `seed_for(seed, round,
//! Stream::Scheduler)`; the GP fit is a closed-form grid search. A round's
//! improvement rows are committed in member order at
//! [`decide`](InRunPopulation::decide), so the order in which members report
//! within a round does not change any decision. (The host still needs a fixed
//! member order for its own learners to replay.)
//!
//! # Progress
//!
//! `progress` is the host's monotone counter per learner state — normally one
//! run-wide counter shared by all members, such as environment transitions.
//! After an exploit the recipient keeps its own counter; its next improvement
//! is measured from the donor's fitness over the interval it trains.
// Seeded behavior follows the crate determinism contract.

use super::scheduler::{INITIAL_REFINE_STEP, PERTURB_UNIT_STEP};
use super::{
    DEFAULT_CANDIDATES, DEFAULT_REFINEMENT_ROUNDS, Feasibility, MAX_CANDIDATES, MIN_OBSERVATIONS,
    TvGp,
};
use crate::gp::linalg;
use atune_core::error::{Error, Result};
use atune_core::seed;
use atune_core::seed::Stream;
use atune_core::space::{Assignment, Distribution, SpaceSchema};
use atune_core::storage::StateBlob;
use atune_core::study::Direction;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::fmt::Display;
use std::{mem, result};

/// The default fraction of eligible members replaced (and copied from) per
/// round.
pub const DEFAULT_QUANTILE: f64 = 0.25;

/// The default number of reports a member needs since its last change before
/// it may donate or be replaced by ranking.
pub const DEFAULT_READY_REPORTS: u32 = 2;

/// The default probability that [`Explore::Perturb`] resamples an axis
/// uniformly instead of shifting it.
pub const DEFAULT_RESAMPLE_PROBABILITY: f64 = 0.25;

/// The default cap on retained GP observations (oldest dropped first); bounds
/// the `O(n³)` fit per round.
pub const DEFAULT_MAX_OBSERVATIONS: usize = 256;

/// The largest population accepted.
pub const MAX_MEMBERS: usize = 1024;

/// Default half-width of the explore trust region around a donor, in unit
/// coordinates. PB2 without one chased the space's corners in the PPO
/// prototypes; 0.2 recovered its learning-curve area there.
pub const DEFAULT_TRUST_REGION: f64 = 0.2;

/// The `kind` tag of the persisted [`InRunPopulation`] snapshot.
pub const INRUN_BLOB_KIND: &str = "atune.inrun_population";

/// The schema version of the [`INRUN_BLOB_KIND`] payload.
pub const INRUN_BLOB_VERSION: u32 = 1;

/// Proposals tried before a duplicate-rejecting explore step gives up and
/// accepts a duplicate.
const DUPLICATE_RETRIES: usize = 16;

/// How an exploit's recipient gets its new parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Explore {
    /// PBT: each axis of the donor's unit-space `θ` is resampled uniformly with
    /// the resample probability, otherwise shifted by `±0.1` (multiplicative on
    /// a log axis).
    Perturb,
    /// PB2: maximize a time-varying GP-UCB over `(round, θ, start fitness)`,
    /// falling back to [`Explore::Perturb`] until enough observations exist.
    Pb2,
}

/// One exploit decision: copy learner `donor` into `recipient`, then give the
/// recipient `params`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Exploit {
    /// The member whose learner state is overwritten.
    pub recipient: usize,
    /// The member whose learner state is copied.
    pub donor: usize,
    /// The recipient's new parameters (every axis of the space).
    pub params: Assignment,
}

/// One step of a member's schedule: the parameters in force from `progress`
/// onward (in the host's progress units).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageEntry {
    /// The progress at which these parameters took effect.
    pub progress: f64,
    /// The parameters.
    pub params: Assignment,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Member {
    params: Assignment,
    /// Unit-space coordinates of `params`, after snapping.
    theta: Vec<f64>,
    /// The latest `(progress, oriented fitness)` the next improvement is
    /// measured from; after an exploit, the donor's.
    anchor: Option<(f64, f64)>,
    /// The latest progress reported for this learner state (monotonicity).
    progress: Option<f64>,
    /// The member's own latest oriented fitness since its last change.
    fitness: Option<f64>,
    feasible: bool,
    reports_since_change: u32,
    lineage: Vec<LineageEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Observation {
    round: u64,
    theta: Vec<f64>,
    start: f64,
    y: f64,
}

/// The configuration an [`InRunPopulation`] was built with.
#[derive(Debug, Clone, PartialEq)]
struct Config {
    space: SpaceSchema,
    axes: Vec<(String, Distribution)>,
    seed: u64,
    direction: Direction,
    explore: Explore,
    quantile: f64,
    ready_reports: u32,
    resample_probability: f64,
    candidates: usize,
    start_fitness_input: bool,
    max_observations: usize,
    trust_region: Option<f64>,
}

/// A storage-free PBT/PB2 controller for members sharing one training process.
/// See the [module documentation](self).
#[derive(Debug, Clone)]
pub struct InRunPopulation {
    config: Config,
    members: Vec<Member>,
    observations: Vec<Observation>,
    /// This round's rows, tagged by member; committed in member order at the
    /// next [`decide`](Self::decide) so report order cannot change the data.
    staged: Vec<(usize, Observation)>,
    round: u64,
}

impl InRunPopulation {
    /// Starts building a controller for `members` members over `space`, whose
    /// axes must all be `Float` or `Int` distributions.
    #[must_use]
    pub fn builder(space: SpaceSchema, members: usize) -> InRunPopulationBuilder {
        InRunPopulationBuilder {
            space,
            members,
            seed: 0,
            direction: Direction::Maximize,
            explore: Explore::Pb2,
            quantile: DEFAULT_QUANTILE,
            ready_reports: DEFAULT_READY_REPORTS,
            resample_probability: DEFAULT_RESAMPLE_PROBABILITY,
            candidates: DEFAULT_CANDIDATES,
            start_fitness_input: true,
            max_observations: DEFAULT_MAX_OBSERVATIONS,
            trust_region: Some(DEFAULT_TRUST_REGION),
            initial: Vec::new(),
        }
    }

    /// The number of members.
    #[must_use]
    pub fn members(&self) -> usize {
        self.members.len()
    }

    /// The number of completed [`decide`](Self::decide) rounds.
    #[must_use]
    pub const fn round(&self) -> u64 {
        self.round
    }

    /// The number of retained GP observations (committed rows; the current
    /// round's rows join at the next [`decide`](Self::decide)).
    #[must_use]
    pub fn observations(&self) -> usize {
        self.observations.len()
    }

    /// The search space.
    #[must_use]
    pub const fn space(&self) -> &SpaceSchema {
        &self.config.space
    }

    /// `member`'s current parameters, or `None` for an unknown member.
    #[must_use]
    pub fn params(&self, member: usize) -> Option<&Assignment> {
        self.members.get(member).map(|m| &m.params)
    }

    /// `member`'s schedule: the parameters of its learner state's lineage, in
    /// order, inherited through every exploit. Replaying it from scratch is the
    /// recipe export; `None` for an unknown member.
    #[must_use]
    pub fn lineage(&self, member: usize) -> Option<&[LineageEntry]> {
        self.members.get(member).map(|m| m.lineage.as_slice())
    }

    /// The feasible member with the best own fitness since its last change
    /// (ties to the lowest index), or `None` before any such report.
    #[must_use]
    pub fn best(&self) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (index, member) in self.members.iter().enumerate() {
            if !member.feasible {
                continue;
            }
            if let Some(fitness) = member.fitness
                && best.is_none_or(|(_, b)| fitness > b)
            {
                best = Some((index, fitness));
            }
        }
        best.map(|(index, _)| index)
    }

    /// Records `member`'s state at a boundary: `progress` (any monotone unit,
    /// shared by all members, such as environment transitions), its `fitness`,
    /// and whether it satisfies the host's health constraints.
    ///
    /// A non-finite fitness counts as infeasible and measures no improvement.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for an unknown member, or a non-finite or
    /// decreasing `progress`.
    pub fn report(
        &mut self,
        member: usize,
        progress: f64,
        fitness: f64,
        feasibility: Feasibility,
    ) -> Result<()> {
        let direction = self.config.direction;
        let Some(state) = self.members.get_mut(member) else {
            return Err(Error::InvalidSpace(format!(
                "in-run population: member {member} is outside 0..{}",
                self.members.len()
            )));
        };
        if !progress.is_finite() || state.progress.is_some_and(|last| progress < last) {
            return Err(Error::InvalidSpace(format!(
                "in-run population: member {member} progress must be finite and non-decreasing, got {progress}"
            )));
        }
        state.progress = Some(progress);
        state.reports_since_change = state.reports_since_change.saturating_add(1);
        if !fitness.is_finite() {
            state.fitness = None;
            state.anchor = None;
            state.feasible = false;
            return Ok(());
        }
        let value = super::scheduler::oriented(fitness, direction);
        if let Some((start_progress, start)) = state.anchor
            && progress > start_progress
        {
            let y = rate(value, start, progress, start_progress);
            if y.is_finite() {
                self.staged.push((
                    member,
                    Observation {
                        round: self.round,
                        theta: state.theta.clone(),
                        start,
                        y,
                    },
                ));
            }
        }
        state.anchor = Some((progress, value));
        state.fitness = Some(value);
        state.feasible = feasibility == Feasibility::Feasible;
        Ok(())
    }

    /// Runs one exploit/explore round and returns the exploits to apply, in
    /// application order. Ends the round either way.
    ///
    /// Eligible members (feasible, finite fitness, at least the ready number of
    /// reports since their last change) are ranked; the bottom quantile is
    /// replaced by members drawn from the top quantile. Members that reported
    /// infeasible or non-finite since their last change are replaced too.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a proposed coordinate cannot be decoded by the
    /// space (a malformed distribution).
    pub fn decide(&mut self) -> Result<Vec<Exploit>> {
        self.commit_staged();
        let mut rng = seed::rng_from_seed(seed::seed_for(
            self.config.seed,
            self.round,
            Stream::Scheduler,
        ));
        let (recipients, donors) = self.decision_roles();
        let mut exploits = Vec::with_capacity(recipients.len());
        if donors.is_empty() {
            self.round = self.round.saturating_add(1);
            return Ok(exploits);
        }
        let model = if self.config.explore == Explore::Pb2 {
            self.fit_model()
        } else {
            None
        };
        let (new_exploits, proposals) =
            self.decide_proposals(&recipients, &donors, model.as_ref(), &mut rng)?;
        exploits.extend(new_exploits);
        self.apply_exploits(&exploits, proposals);
        self.round = self.round.saturating_add(1);
        Ok(exploits)
    }

    fn decision_roles(&self) -> (Vec<usize>, Vec<usize>) {
        let ready = self.config.ready_reports;
        let mut eligible: Vec<(usize, f64)> = self
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.feasible && m.reports_since_change >= ready)
            .filter_map(|(index, m)| m.fitness.map(|fitness| (index, fitness)))
            .collect();
        eligible.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let k = quantile_count(eligible.len(), self.config.quantile);
        let mut recipients: Vec<usize> = self
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.reports_since_change >= 1 && (!m.feasible || m.fitness.is_none()))
            .map(|(index, _)| index)
            .collect();
        // A lone eligible member still rescues unhealthy ones.
        let donor_count = if k == 0 && !recipients.is_empty() {
            eligible.len().min(1)
        } else {
            k
        };
        let donors: Vec<usize> = eligible
            .iter()
            .take(donor_count)
            .map(|(index, _)| *index)
            .collect();
        let worst_eligible_members = eligible.iter().rev().take(k);
        for (index, _) in worst_eligible_members {
            if !recipients.contains(index) {
                recipients.push(*index);
            }
        }
        recipients.retain(|index| !donors.contains(index));
        (recipients, donors)
    }

    fn decide_proposals(
        &self,
        recipients: &[usize],
        donors: &[usize],
        model: Option<&Model>,
        rng: &mut ChaCha8Rng,
    ) -> Result<(Vec<Exploit>, Vec<Proposal>)> {
        let mut exploits = Vec::with_capacity(recipients.len());
        let mut proposals = Vec::new();
        for &recipient in recipients {
            let donor = donors
                .get(rng.random_range(0..donors.len()))
                .copied()
                .unwrap_or(donors[0]);
            let proposal = self.propose(donor, recipients, &proposals, model, rng)?;
            exploits.push(Exploit {
                recipient,
                donor,
                params: proposal.params.clone(),
            });
            proposals.push(proposal);
        }
        Ok((exploits, proposals))
    }

    fn apply_exploits(
        &mut self,
        exploits: &[Exploit],
        proposals: impl IntoIterator<Item = Proposal>,
    ) {
        for (exploit, proposal) in exploits.iter().zip(proposals) {
            let donor = self.members[exploit.donor].clone();
            // The recipient keeps its own progress coordinate: the next
            // improvement is measured over the interval it actually trains,
            // from the donor's fitness.
            let progress = self.members[exploit.recipient].progress.or(donor.progress);
            let anchor = progress.zip(donor.anchor.map(|(_, fitness)| fitness));
            let mut lineage = donor.lineage;
            lineage.push(LineageEntry {
                progress: progress.unwrap_or(0.0),
                params: exploit.params.clone(),
            });
            self.members[exploit.recipient] = Member {
                params: proposal.params,
                theta: proposal.theta,
                anchor,
                progress,
                fitness: None,
                feasible: true,
                reports_since_change: 0,
                lineage,
            };
        }
    }

    /// Serializes the controller state (not its configuration) into a versioned
    /// [`StateBlob`], for a population checkpoint.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the state cannot be serialized.
    pub fn snapshot(&self) -> Result<StateBlob> {
        let state = SnapshotView {
            axes: &self.config.axes,
            seed: self.config.seed,
            settings: Settings::new(&self.config),
            round: self.round,
            members: &self.members,
            observations: &self.observations,
            staged: &self.staged,
        };
        StateBlob::encode(INRUN_BLOB_KIND, INRUN_BLOB_VERSION, &state)
    }

    /// Restores state from a [`snapshot`](Self::snapshot) taken by a controller
    /// built the same way: the same axes, seed, member count, and builder
    /// settings (direction, explore mode, quantile, ready reports, resample
    /// probability, candidates, start-fitness input, observation cap).
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] if the blob has the wrong kind or version.
    /// [`Error::Storage`] if it cannot be decoded or does not match this
    /// controller.
    pub fn restore(&mut self, blob: &StateBlob) -> Result<()> {
        blob.ensure_schema(
            INRUN_BLOB_KIND,
            INRUN_BLOB_VERSION,
            "in-run population snapshot",
        )?;
        let state: Snapshot = blob.decode()?;
        self.validate_snapshot(&state)
            .map_err(|detail| Error::Storage(format!("in-run population snapshot: {detail}")))?;
        self.round = state.round;
        self.members = state.members;
        self.observations = state.observations;
        self.staged = state.staged;
        Ok(())
    }

    /// Checks a decoded snapshot against this controller and its own
    /// invariants, so a restore never installs state the controller could not
    /// have produced.
    fn validate_snapshot(&self, state: &Snapshot) -> result::Result<(), String> {
        self.validate_snapshot_identity(state)?;
        self.validate_snapshot_members(state)?;
        self.validate_snapshot_observations(state)?;
        if !self.snapshot_rounds_valid(state) {
            return Err("observation rounds are inconsistent".into());
        }
        Ok(())
    }

    fn validate_snapshot_identity(&self, state: &Snapshot) -> result::Result<(), String> {
        let axes = &self.config.axes;
        if state.axes != *axes {
            return Err("axes or their distributions do not match".into());
        }
        if state.seed != self.config.seed {
            return Err("seed does not match".into());
        }
        if state.settings != Settings::new(&self.config) {
            return Err("builder settings do not match".into());
        }
        Ok(())
    }

    fn validate_snapshot_members(&self, state: &Snapshot) -> result::Result<(), String> {
        let axes = &self.config.axes;
        if state.members.len() != self.members.len() {
            return Err("member count does not match".into());
        }
        for (index, member) in state.members.iter().enumerate() {
            Self::validate_member_snapshot(index, axes, member)?;
        }
        Ok(())
    }

    fn validate_snapshot_observations(&self, state: &Snapshot) -> result::Result<(), String> {
        let axes = &self.config.axes;
        if !state
            .observations
            .iter()
            .all(|row| observation_valid(axes, row))
            || !state
                .staged
                .iter()
                .all(|(member, row)| *member < self.members.len() && observation_valid(axes, row))
        {
            return Err("malformed observation".into());
        }
        Ok(())
    }

    fn validate_member_snapshot(
        index: usize,
        axes: &[(String, Distribution)],
        member: &Member,
    ) -> result::Result<(), String> {
        let theta = encode(axes, &member.params)
            .map_err(|e| format!("member {index}: invalid parameters ({e})"))?;
        if theta != member.theta {
            return Err(format!(
                "member {index}: coordinates disagree with parameters"
            ));
        }
        if !member_metrics_valid(member) {
            return Err(format!("member {index}: non-finite progress or fitness"));
        }
        validate_member_lineage(index, axes, member)
    }

    fn snapshot_rounds_valid(&self, state: &Snapshot) -> bool {
        // Committed rows come from earlier rounds in commit order, at most the
        // cap of them; staged rows belong to the current round.
        state.observations.len() <= self.config.max_observations
            && state.observations.iter().all(|row| row.round < state.round)
            && state
                .observations
                .windows(2)
                .all(|pair| pair[0].round <= pair[1].round)
            && state.staged.iter().all(|(_, row)| row.round == state.round)
    }

    /// Moves this round's staged rows into the observation set in member
    /// order (a stable sort keeps each member's own sequence), then trims the
    /// oldest rows beyond the cap.
    fn commit_staged(&mut self) {
        let mut staged = mem::take(&mut self.staged);
        staged.sort_by_key(|(member, _)| *member);
        self.observations
            .extend(staged.into_iter().map(|(_, row)| row));
        let excess = self
            .observations
            .len()
            .saturating_sub(self.config.max_observations);
        if excess > 0 {
            self.observations.drain(..excess);
        }
    }

    /// Fits the improvement GP, or `None` when there are too few observations
    /// or the fit fails (the caller falls back to perturbation).
    fn fit_model(&self) -> Option<Model> {
        if self.observations.len() < MIN_OBSERVATIONS {
            return None;
        }
        let (lo, hi) = self
            .observations
            .iter()
            .map(|o| o.start)
            .chain(self.members.iter().filter_map(|m| m.anchor.map(|(_, f)| f)))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        let start_scale = StartScale { lo, hi };
        let use_start = self.config.start_fitness_input;
        let times: Vec<f64> = self
            .observations
            .iter()
            .map(|o| round_as_f64(o.round))
            .collect();
        let inputs: Vec<Vec<f64>> = self
            .observations
            .iter()
            .map(|o| super::with_start(&o.theta, use_start.then(|| start_scale.unit(o.start))))
            .collect();
        let targets: Vec<f64> = self.observations.iter().map(|o| o.y).collect();
        let gp = TvGp::try_new_with_noise(&times, &inputs, &targets).ok()?;
        Some(Model {
            gp,
            start_scale,
            beta: super::scheduler::auto_beta(self.observations.len()),
        })
    }

    /// The explore step for one recipient copying `donor`: snapped parameters
    /// that avoid duplicating live members and earlier proposals of the round
    /// where possible.
    fn propose(
        &self,
        donor: usize,
        recipients: &[usize],
        proposals: &[Proposal],
        model: Option<&Model>,
        rng: &mut ChaCha8Rng,
    ) -> Result<Proposal> {
        let donor_state = &self.members[donor];
        let donor_start = donor_state.anchor.map(|(_, fitness)| fitness);
        let taken: Vec<Taken<'_>> = self
            .members
            .iter()
            .enumerate()
            .filter(|(index, _)| !recipients.contains(index))
            .map(|(_, m)| Taken {
                theta: &m.theta,
                params: &m.params,
                start: m.anchor.map(|(_, fitness)| fitness),
            })
            .chain(proposals.iter().map(|p| Taken {
                theta: &p.theta,
                params: &p.params,
                start: p.start,
            }))
            .collect();
        let bounds = self.bounds(&donor_state.theta);
        let mut ranked: Vec<Vec<f64>> = match model {
            Some(model) => self.ucb_ranked(model, donor_state, &bounds, &taken, rng),
            None => Vec::new(),
        };
        if ranked.is_empty() {
            ranked = (0..DUPLICATE_RETRIES)
                .map(|_| self.perturb(&donor_state.theta, &bounds, rng))
                .collect();
        }
        self.select_proposal(donor_state, donor_start, &taken, ranked)
    }

    fn select_proposal(
        &self,
        donor_state: &Member,
        donor_start: Option<f64>,
        taken: &[Taken<'_>],
        ranked: Vec<Vec<f64>>,
    ) -> Result<Proposal> {
        let mut fallback = None;
        for theta in ranked {
            let (theta, params) = snap(&self.config.axes, &theta)?;
            let proposal = Proposal {
                theta,
                params,
                start: donor_start,
            };
            if !taken.iter().any(|t| *t.params == proposal.params) {
                return Ok(proposal);
            }
            if fallback.is_none() {
                fallback = Some(proposal);
            }
        }
        match fallback {
            Some(found) => Ok(found),
            None => Ok(Proposal {
                theta: donor_state.theta.clone(),
                params: donor_state.params.clone(),
                start: donor_start,
            }),
        }
    }

    /// Candidate `θ`s ordered by GP-UCB, best first: the donor's `θ`, seeded
    /// uniform candidates, and a coordinate refinement of the best.
    fn ucb_ranked(
        &self,
        model: &Model,
        donor: &Member,
        bounds: &[(f64, f64)],
        taken: &[Taken<'_>],
        rng: &mut ChaCha8Rng,
    ) -> Vec<Vec<f64>> {
        let use_start = self.config.start_fitness_input;
        let start = donor
            .anchor
            .map(|(_, f)| model.start_scale.unit(f))
            .filter(|_| use_start);
        // Predict the coming interval: rows of this round carry `round`.
        let query = round_as_f64(self.round.saturating_add(1));
        // Each pending point keeps its own start fitness (a kept member's
        // anchor, a proposal's donor), falling back to the query's.
        let pending: Vec<Vec<f64>> = taken
            .iter()
            .map(|t| {
                let own = t.start.map(|f| model.start_scale.unit(f)).or(start);
                super::with_start(t.theta, own.filter(|_| use_start))
            })
            .collect();
        let padded = model.gp.with_pending(query, &pending);
        let variance = padded.as_ref().unwrap_or(&model.gp);
        let acquisition = |theta: &[f64]| {
            model.gp.ucb(
                variance,
                query,
                &super::with_start(theta, start),
                model.beta,
            )
        };
        let mut scored: Vec<(f64, Vec<f64>)> = Vec::with_capacity(self.config.candidates + 1);
        scored.push((acquisition(&donor.theta), donor.theta.clone()));
        for _ in 0..self.config.candidates {
            let candidate: Vec<f64> = bounds
                .iter()
                .map(|&(lo, hi)| (hi - lo).mul_add(rng.random::<f64>(), lo))
                .collect();
            scored.push((acquisition(&candidate), candidate));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut best_acq, mut best_x) = scored[0].clone();
        let mut step = INITIAL_REFINE_STEP.min(self.radius());
        for _ in 0..DEFAULT_REFINEMENT_ROUNDS {
            for (axis, &(lo, hi)) in bounds.iter().enumerate() {
                for delta in [step, -step] {
                    let mut candidate = best_x.clone();
                    if let Some(slot) = candidate.get_mut(axis) {
                        *slot = (*slot + delta).clamp(lo, hi);
                    }
                    let acq = acquisition(&candidate);
                    if acq > best_acq {
                        best_acq = acq;
                        best_x = candidate;
                    }
                }
            }
            step *= 0.5;
        }
        let mut ranked = Vec::with_capacity(scored.len() + 1);
        ranked.push(best_x);
        ranked.extend(scored.into_iter().map(|(_, theta)| theta));
        ranked
    }

    /// The per-axis unit box proposals for a donor at `theta` stay in: the
    /// trust region under [`Explore::Pb2`], else the whole space.
    fn bounds(&self, theta: &[f64]) -> Vec<(f64, f64)> {
        let radius = self.radius();
        theta
            .iter()
            .map(|&u| ((u - radius).max(0.0), (u + radius).min(1.0)))
            .collect()
    }

    /// The trust-region half-width in force: PB2's, or the whole space.
    fn radius(&self) -> f64 {
        match (self.config.explore, self.config.trust_region) {
            (Explore::Pb2, Some(radius)) => radius,
            _ => 1.0,
        }
    }

    /// PBT's explore step in unit space, inside `bounds`.
    fn perturb(&self, theta: &[f64], bounds: &[(f64, f64)], rng: &mut ChaCha8Rng) -> Vec<f64> {
        theta
            .iter()
            .zip(bounds)
            .map(|(&u, &(lo, hi))| {
                if rng.random::<f64>() < self.config.resample_probability {
                    (hi - lo).mul_add(rng.random::<f64>(), lo)
                } else if rng.random::<bool>() {
                    (u + PERTURB_UNIT_STEP).min(hi)
                } else {
                    (u - PERTURB_UNIT_STEP).max(lo)
                }
            })
            .collect()
    }
}

/// One explore proposal of the current round.
#[derive(Debug, Clone)]
struct Proposal {
    theta: Vec<f64>,
    params: Assignment,
    /// The donor's oriented fitness, the recipient's start.
    start: Option<f64>,
}

/// A configuration already live (or proposed) this round.
#[derive(Debug, Clone, Copy)]
struct Taken<'candidate_data> {
    theta: &'candidate_data [f64],
    params: &'candidate_data Assignment,
    start: Option<f64>,
}

/// `(value − start) / (progress − start_progress)` without a spurious
/// overflow: if a difference of two finite numbers overflows, both halves are
/// taken first (the ratio is unchanged).
fn rate(value: f64, start: f64, progress: f64, start_progress: f64) -> f64 {
    let (dv, dp) = (value - start, progress - start_progress);
    if dv.is_finite() && dp.is_finite() {
        dv / dp
    } else {
        (0.5 * value - 0.5 * start) / (0.5 * progress - 0.5 * start_progress)
    }
}

/// The unit coordinates of `params` over `axes`; every axis must be present
/// and inside its distribution.
fn encode(axes: &[(String, Distribution)], params: &Assignment) -> Result<Vec<f64>> {
    if params.len() != axes.len() {
        return Err(Error::InvalidSpace(
            "in-run population: parameters must name exactly the space's axes".into(),
        ));
    }
    axes.iter()
        .map(|(name, dist)| {
            let value = params.get(name).ok_or_else(|| {
                Error::InvalidSpace(format!("in-run population: missing axis `{name}`"))
            })?;
            dist.to_unit(value)
        })
        .collect()
}

fn invalid_builder(detail: impl Display) -> Error {
    Error::InvalidSpace(format!("in-run population: {detail}"))
}

fn member_metrics_valid(member: &Member) -> bool {
    anchor_values_valid(member)
        && anchor_matches_member(member)
        && member.progress.is_none_or(f64::is_finite)
        && member.fitness.is_none_or(f64::is_finite)
}

fn anchor_values_valid(member: &Member) -> bool {
    member
        .anchor
        .is_none_or(|(progress, fitness)| progress.is_finite() && fitness.is_finite())
}

fn anchor_matches_member(member: &Member) -> bool {
    member.anchor.is_none_or(|(progress, fitness)| {
        member.progress == Some(progress)
            && member
                .fitness
                .is_none_or(|current| current.to_bits() == fitness.to_bits())
    }) && member.fitness.is_none_or(|fitness| {
        member
            .anchor
            .is_some_and(|(_, anchored)| anchored.to_bits() == fitness.to_bits())
    })
}

fn validate_member_lineage(
    index: usize,
    axes: &[(String, Distribution)],
    member: &Member,
) -> result::Result<(), String> {
    let mut last = f64::NEG_INFINITY;
    for entry in &member.lineage {
        if !entry.progress.is_finite() || entry.progress < last {
            return Err(format!("member {index}: lineage progress is not monotone"));
        }
        last = entry.progress;
        encode(axes, &entry.params)
            .map_err(|e| format!("member {index}: invalid lineage parameters ({e})"))?;
    }
    Ok(())
}

fn observation_valid(axes: &[(String, Distribution)], observation: &Observation) -> bool {
    observation.theta.len() == axes.len()
        && observation.theta.iter().all(|u| (0.0..=1.0).contains(u))
        && observation.start.is_finite()
        && observation.y.is_finite()
}

/// Decodes a unit-space `θ` into parameters and re-encodes them, so integer
/// and stepped axes compare after rounding.
fn snap(axes: &[(String, Distribution)], theta: &[f64]) -> Result<(Vec<f64>, Assignment)> {
    let mut params = Assignment::new();
    let mut snapped = Vec::with_capacity(axes.len());
    for ((name, dist), &u) in axes.iter().zip(theta) {
        let value = dist.from_unit(u)?;
        snapped.push(dist.to_unit(&value)?);
        params.insert(name.clone(), value);
    }
    Ok((snapped, params))
}

/// The number of members replaced (and donating) per round: the quantile of
/// the eligible count, at least one once two members are eligible, and never
/// more than half.
fn quantile_count(eligible: usize, quantile: f64) -> usize {
    if eligible < 2 {
        return 0;
    }
    let target = linalg::count_as_f64(eligible) * quantile;
    let mut k = 1;
    while k < eligible / 2 && linalg::count_as_f64(k + 1) <= target {
        k += 1;
    }
    k.min(eligible / 2)
}

/// `round` as a GP time coordinate: exact below 2^53, monotone above.
fn round_as_f64(round: u64) -> f64 {
    let high = u32::try_from(round >> 32).unwrap_or(u32::MAX);
    let low = u32::try_from(round & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    f64::from(high).mul_add(4_294_967_296.0, f64::from(low))
}

#[derive(Debug)]
struct Model {
    gp: TvGp,
    start_scale: StartScale,
    beta: f64,
}

#[derive(Debug, Clone, Copy)]
struct StartScale {
    lo: f64,
    hi: f64,
}

impl StartScale {
    fn unit(self, value: f64) -> f64 {
        if self.hi <= self.lo {
            return 0.5;
        }
        let span = self.hi - self.lo;
        let unit = if span.is_finite() {
            (value - self.lo) / span
        } else {
            // Halve first: the span of two finite numbers can overflow.
            (0.5 * value - 0.5 * self.lo) / (0.5 * self.hi - 0.5 * self.lo)
        };
        unit.clamp(0.0, 1.0)
    }
}

/// The decision settings a snapshot was taken under; a restore requires them
/// to match, since they change how the restored state is read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Settings {
    direction: Direction,
    explore: Explore,
    quantile: f64,
    ready_reports: u32,
    resample_probability: f64,
    candidates: usize,
    start_fitness_input: bool,
    max_observations: usize,
    trust_region: Option<f64>,
}

impl Settings {
    fn new(config: &Config) -> Self {
        Self {
            direction: config.direction,
            explore: config.explore,
            quantile: config.quantile,
            ready_reports: config.ready_reports,
            resample_probability: config.resample_probability,
            candidates: config.candidates,
            start_fitness_input: config.start_fitness_input,
            max_observations: config.max_observations,
            trust_region: config.trust_region,
        }
    }
}

/// The [`StateBlob`] payload of an [`InRunPopulation`], as decoded.
#[derive(Debug, Serialize, Deserialize)]
struct Snapshot {
    axes: Vec<(String, Distribution)>,
    seed: u64,
    settings: Settings,
    round: u64,
    members: Vec<Member>,
    observations: Vec<Observation>,
    staged: Vec<(usize, Observation)>,
}

/// The payload as [`InRunPopulation::snapshot`] encodes it: [`Snapshot`]'s
/// fields in the same order, borrowed from the controller so a checkpoint does
/// not deep-copy the population. Both serialize to the same bytes.
#[derive(Debug, Serialize)]
struct SnapshotView<'state> {
    axes: &'state [(String, Distribution)],
    seed: u64,
    settings: Settings,
    round: u64,
    members: &'state [Member],
    observations: &'state [Observation],
    staged: &'state [(usize, Observation)],
}

/// A builder for an [`InRunPopulation`].
#[derive(Debug, Clone)]
pub struct InRunPopulationBuilder {
    space: SpaceSchema,
    members: usize,
    seed: u64,
    direction: Direction,
    explore: Explore,
    quantile: f64,
    ready_reports: u32,
    resample_probability: f64,
    candidates: usize,
    start_fitness_input: bool,
    max_observations: usize,
    trust_region: Option<f64>,
    initial: Vec<(usize, Assignment)>,
}

impl InRunPopulationBuilder {
    /// The seed for initial configurations and round randomness (default `0`).
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// The fitness direction (default [`Direction::Maximize`]).
    #[must_use]
    pub const fn direction(mut self, direction: Direction) -> Self {
        self.direction = direction;
        self
    }

    /// The explore step (default [`Explore::Pb2`]).
    #[must_use]
    pub const fn explore(mut self, explore: Explore) -> Self {
        self.explore = explore;
        self
    }

    /// The fraction of eligible members replaced per round, in `(0, 0.5]`
    /// (default [`DEFAULT_QUANTILE`]).
    #[must_use]
    pub const fn quantile(mut self, quantile: f64) -> Self {
        self.quantile = quantile;
        self
    }

    /// Reports a member needs since its last change before ranking may replace
    /// it or copy from it, at least `1` (default [`DEFAULT_READY_REPORTS`]).
    #[must_use]
    pub const fn ready_reports(mut self, reports: u32) -> Self {
        self.ready_reports = reports;
        self
    }

    /// [`Explore::Perturb`]'s per-axis resample probability, in `[0, 1]`
    /// (default [`DEFAULT_RESAMPLE_PROBABILITY`]); also used by the PB2
    /// fallback.
    #[must_use]
    pub const fn resample_probability(mut self, probability: f64) -> Self {
        self.resample_probability = probability;
        self
    }

    /// Random UCB candidates per proposal, in `1..=MAX_CANDIDATES` (default
    /// [`DEFAULT_CANDIDATES`]).
    #[must_use]
    pub const fn candidates(mut self, candidates: usize) -> Self {
        self.candidates = candidates;
        self
    }

    /// Whether start fitness is a GP input (default `true`).
    #[must_use]
    pub const fn start_fitness_input(mut self, enabled: bool) -> Self {
        self.start_fitness_input = enabled;
        self
    }

    /// The cap on retained GP observations, in
    /// [`MIN_OBSERVATIONS`]..=
    /// [`MAX_OBSERVATIONS`](super::MAX_OBSERVATIONS) (default
    /// [`DEFAULT_MAX_OBSERVATIONS`]).
    #[must_use]
    pub const fn max_observations(mut self, cap: usize) -> Self {
        self.max_observations = cap;
        self
    }

    /// Confines [`Explore::Pb2`] proposals, its perturbation fallback
    /// included, to the box of half-width `radius` (unit coordinates, in
    /// `(0, 1]`) around the donor, or lifts the limit with `None` (default
    /// <code>Some([DEFAULT_TRUST_REGION])</code>). GP-UCB over the whole space favours
    /// its corners, where few observations leave the most variance; a trust
    /// region keeps PBT's locality while the model chooses the step.
    /// [`Explore::Perturb`] ignores it.
    #[must_use]
    pub const fn trust_region(mut self, radius: Option<f64>) -> Self {
        self.trust_region = radius;
        self
    }

    /// Starts `member` at `params` (for example a known-good default) instead
    /// of its stratified random draw. Must name every axis.
    #[must_use]
    pub fn initial(mut self, member: usize, params: Assignment) -> Self {
        self.initial.push((member, params));
        self
    }

    /// The space's axes, after validating every knob.
    fn validated_axes(&self) -> Result<Vec<(String, Distribution)>> {
        self.validate_member_count()?;
        let axes = self.validate_space_axes()?;
        self.validate_quantile()?;
        self.validate_ready_reports()?;
        self.validate_resample_probability()?;
        self.validate_candidate_count()?;
        self.validate_trust_region()?;
        self.validate_observation_cap()?;
        Ok(axes)
    }

    fn validate_member_count(&self) -> Result<()> {
        validate_count("members", self.members, 2, MAX_MEMBERS)
    }

    fn validate_space_axes(&self) -> Result<Vec<(String, Distribution)>> {
        if self.space.is_empty() {
            return Err(invalid_builder("the space has no axes"));
        }
        let mut axes = Vec::with_capacity(self.space.len());
        for spec in &self.space {
            let dist = spec.distribution();
            if !matches!(dist, Distribution::Float { .. } | Distribution::Int { .. }) {
                return Err(invalid_builder(format!(
                    "axis `{}` must be a Float or Int distribution",
                    spec.name()
                )));
            }
            dist.validate()?;
            axes.push((spec.name().to_owned(), dist.clone()));
        }
        Ok(axes)
    }

    fn validate_quantile(&self) -> Result<()> {
        if !(self.quantile > 0.0 && self.quantile <= 0.5) {
            return Err(invalid_builder(format!(
                "quantile must be in (0, 0.5], got {}",
                self.quantile
            )));
        }
        Ok(())
    }

    fn validate_ready_reports(&self) -> Result<()> {
        if self.ready_reports == 0 {
            return Err(invalid_builder("ready_reports must be at least 1"));
        }
        Ok(())
    }

    fn validate_resample_probability(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.resample_probability) {
            return Err(invalid_builder(format!(
                "resample_probability must be in [0, 1], got {}",
                self.resample_probability
            )));
        }
        Ok(())
    }

    fn validate_candidate_count(&self) -> Result<()> {
        validate_count("candidates", self.candidates, 1, MAX_CANDIDATES)
    }

    fn validate_trust_region(&self) -> Result<()> {
        if let Some(radius) = self.trust_region
            && !(radius > 0.0 && radius <= 1.0)
        {
            return Err(invalid_builder(format!(
                "trust_region must be in (0, 1], got {radius}"
            )));
        }
        Ok(())
    }

    fn validate_observation_cap(&self) -> Result<()> {
        if !(MIN_OBSERVATIONS..=super::MAX_OBSERVATIONS).contains(&self.max_observations) {
            return Err(invalid_builder(format!(
                "max_observations must be in {MIN_OBSERVATIONS}..={}, got {}",
                super::MAX_OBSERVATIONS,
                self.max_observations
            )));
        }
        Ok(())
    }

    /// Validates and builds the controller. Initial configurations are a
    /// seeded Latin hypercube over the space, overridden by
    /// [`initial`](Self::initial).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for fewer than two or more than [`MAX_MEMBERS`]
    /// members, an empty space or a non-`Float`/`Int` axis, a knob outside its
    /// documented range, or an initial assignment for an unknown member or
    /// missing an axis; [`Error::OutOfRange`] for an initial value outside its
    /// distribution.
    pub fn build(self) -> Result<InRunPopulation> {
        let axes = self.validated_axes()?;
        let mut rng = seed::rng_from_seed(seed::seed_for(self.seed, 0, Stream::Sampler));
        let n = self.members;
        let thetas = Self::initial_thetas(axes.len(), n, &mut rng);
        let mut members = Self::initial_members(&axes, &thetas)?;
        self.apply_initial_overrides(&axes, &mut members)?;
        Ok(InRunPopulation {
            config: Config {
                space: self.space,
                axes,
                seed: self.seed,
                direction: self.direction,
                explore: self.explore,
                quantile: self.quantile,
                ready_reports: self.ready_reports,
                resample_probability: self.resample_probability,
                candidates: self.candidates,
                start_fitness_input: self.start_fitness_input,
                max_observations: self.max_observations,
                trust_region: self.trust_region,
            },
            members,
            observations: Vec::new(),
            staged: Vec::new(),
            round: 0,
        })
    }

    fn initial_thetas(dimensions: usize, members: usize, rng: &mut ChaCha8Rng) -> Vec<Vec<f64>> {
        let mut thetas = vec![vec![0.0; dimensions]; members];
        for axis in 0..dimensions {
            let mut strata: Vec<usize> = (0..members).collect();
            for i in (1..members).rev() {
                strata.swap(i, rng.random_range(0..=i));
            }
            for (theta, stratum) in thetas.iter_mut().zip(strata) {
                theta[axis] = (linalg::count_as_f64(stratum) + rng.random::<f64>())
                    / linalg::count_as_f64(members);
            }
        }
        thetas
    }

    fn initial_members(
        axes: &[(String, Distribution)],
        thetas: &[Vec<f64>],
    ) -> Result<Vec<Member>> {
        let mut members = Vec::with_capacity(thetas.len());
        for theta in thetas {
            let (snapped, params) = snap(axes, theta)?;
            members.push(Member {
                lineage: vec![LineageEntry {
                    progress: 0.0,
                    params: params.clone(),
                }],
                params,
                theta: snapped,
                anchor: None,
                progress: None,
                fitness: None,
                feasible: true,
                reports_since_change: 0,
            });
        }
        Ok(members)
    }

    fn apply_initial_overrides(
        &self,
        axes: &[(String, Distribution)],
        members: &mut [Member],
    ) -> Result<()> {
        for (member, params) in &self.initial {
            let Some(slot) = members.get_mut(*member) else {
                return Err(invalid_builder(format!(
                    "initial member {member} is outside 0..{}",
                    self.members
                )));
            };
            self.space.validate_assignment(params)?;
            let mut exact = Assignment::new();
            for (name, _) in axes {
                let Some(value) = params.get(name) else {
                    return Err(invalid_builder(format!(
                        "initial member {member} is missing axis `{name}`"
                    )));
                };
                exact.insert(name.clone(), *value);
            }
            // The assignment is kept exactly; its coordinates may round.
            slot.theta = encode(axes, &exact)?;
            slot.lineage = vec![LineageEntry {
                progress: 0.0,
                params: exact.clone(),
            }];
            slot.params = exact;
        }
        Ok(())
    }
}

fn validate_count(name: &str, count: usize, minimum: usize, maximum: usize) -> Result<()> {
    if !(minimum..=maximum).contains(&count) {
        return Err(invalid_builder(format!(
            "{name} must be in {minimum}..={maximum}, got {count}"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "a unit test buckets small finite values into `i32` cells"
)]
#[allow(
    clippy::float_cmp,
    reason = "unit tests compare exact reproduced values"
)]
mod tests {
    use super::{Explore, Feasibility, InRunPopulation};
    use atune_core::error;
    use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
    use atune_core::storage::StateBlob;
    use atune_core::study::Direction;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn space() -> SpaceSchema {
        SpaceSchema::try_new([
            ParamSpec::try_new(
                "lr",
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("batch", Distribution::try_new_with_int(16, 512).unwrap()).unwrap(),
        ])
        .unwrap()
    }

    fn lr(population: &InRunPopulation, member: usize) -> f64 {
        population
            .params(member)
            .unwrap()
            .get("lr")
            .unwrap()
            .as_f64()
            .unwrap()
    }

    /// A synthetic task: improvement per unit progress peaks at lr = 1e-3.
    fn drive(population: &mut InRunPopulation, rounds: u32) -> Vec<Vec<super::Exploit>> {
        let n = population.members();
        let mut fitness = vec![0.0; n];
        let mut all = Vec::new();
        let first = u32::try_from(population.round()).unwrap() + 1;
        for round in first..first + rounds {
            for (member, value) in fitness.iter_mut().enumerate() {
                let gain = 1.0 - (lr(population, member).log10() + 3.0).abs() / 2.0;
                *value += gain;
                population
                    .report(member, f64::from(round), *value, Feasibility::Feasible)
                    .unwrap();
            }
            let exploits = population.decide().unwrap();
            for exploit in &exploits {
                fitness[exploit.recipient] = fitness[exploit.donor];
            }
            all.push(exploits);
        }
        all
    }

    #[test]
    fn initial_configurations_are_stratified_and_seeded() {
        let a = InRunPopulation::builder(space(), 4)
            .seed(3)
            .build()
            .unwrap();
        let b = InRunPopulation::builder(space(), 4)
            .seed(3)
            .build()
            .unwrap();
        let c = InRunPopulation::builder(space(), 4)
            .seed(4)
            .build()
            .unwrap();
        let lrs = |p: &InRunPopulation| (0..4).map(|m| lr(p, m)).collect::<Vec<_>>();
        let batches = |p: &InRunPopulation| {
            (0..4)
                .map(|m| p.params(m).unwrap().get("batch").unwrap().as_i64().unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(lrs(&a), lrs(&b));
        assert_ne!(lrs(&a), lrs(&c));
        assert_eq!(batches(&a), batches(&b));
        // One member per quartile of the log-lr axis.
        let mut strata: Vec<i32> = lrs(&a)
            .iter()
            .map(|v| ((v.log10() + 5.0) / 4.0 * 4.0).floor() as i32)
            .collect();
        strata.sort_unstable();
        assert_eq!(strata, vec![0, 1, 2, 3]);
        let mut batch_strata: Vec<i32> = batches(&a)
            .iter()
            .map(|value| {
                let offset = i32::try_from(value - 16).unwrap();
                (f64::from(offset) / 496.0 * 4.0).floor() as i32
            })
            .collect();
        batch_strata.sort_unstable();
        assert_eq!(batch_strata, vec![0, 1, 2, 3]);
    }

    #[test]
    fn initial_override_and_validation() {
        let mut params = Assignment::new();
        params.insert("lr", ParamValue::F64(3e-4));
        params.insert("batch", ParamValue::I64(256));
        let p = InRunPopulation::builder(space(), 2)
            .initial(1, params.clone())
            .build()
            .unwrap();
        assert!((lr(&p, 1) - 3e-4).abs() < 1e-12);
        let mut missing = Assignment::new();
        missing.insert("lr", ParamValue::F64(3e-4));

        let _ = InRunPopulation::builder(space(), 2)
            .initial(0, missing)
            .build()
            .unwrap_err();

        let _ = InRunPopulation::builder(space(), 2)
            .initial(2, params)
            .build()
            .unwrap_err();
        let _ = InRunPopulation::builder(space(), 1).build().unwrap_err();

        let _ = InRunPopulation::builder(space(), 4)
            .quantile(0.6)
            .build()
            .unwrap_err();
        let cat =
            SpaceSchema::try_new([ParamSpec::try_new("a", Distribution::Bool).unwrap()]).unwrap();
        let _ = InRunPopulation::builder(cat, 2).build().unwrap_err();

        // the observation cap is bounded by what the GP can train on.
        let _ = InRunPopulation::builder(space(), 2)
            .max_observations(super::super::MAX_OBSERVATIONS)
            .build()
            .unwrap();
        let _ = InRunPopulation::builder(space(), 2)
            .max_observations(super::super::MAX_OBSERVATIONS + 1)
            .build()
            .unwrap_err();
    }

    #[test]
    fn report_rejects_unknown_members_and_decreasing_progress() {
        let mut p = InRunPopulation::builder(space(), 2).build().unwrap();
        let _ = p.report(2, 1.0, 0.0, Feasibility::Feasible).unwrap_err();
        p.report(0, 2.0, 0.0, Feasibility::Feasible).unwrap();
        let _ = p.report(0, 1.0, 0.0, Feasibility::Feasible).unwrap_err();
        let _ = p
            .report(0, f64::NAN, 0.0, Feasibility::Feasible)
            .unwrap_err();
    }

    #[test]
    fn ready_gating_delays_the_first_exploit() {
        let mut p = InRunPopulation::builder(space(), 4)
            .ready_reports(2)
            .build()
            .unwrap();
        for m in 0..4 {
            p.report(
                m,
                1.0,
                f64::from(u32::try_from(m).unwrap()),
                Feasibility::Feasible,
            )
            .unwrap();
        }
        assert!(p.decide().unwrap().is_empty(), "one report is not ready");
        for m in 0..4 {
            p.report(
                m,
                2.0,
                f64::from(u32::try_from(m).unwrap()),
                Feasibility::Feasible,
            )
            .unwrap();
        }
        let exploits = p.decide().unwrap();
        let [exploit] = exploits.as_slice() else {
            panic!("expected exactly one exploit");
        };
        assert_eq!((exploit.recipient, exploit.donor), (0, 3));
    }

    #[test]
    fn minimize_replaces_the_largest_value() {
        let mut p = InRunPopulation::builder(space(), 4)
            .direction(Direction::Minimize)
            .ready_reports(1)
            .build()
            .unwrap();
        for m in 0..4 {
            p.report(
                m,
                1.0,
                f64::from(u32::try_from(m).unwrap()),
                Feasibility::Feasible,
            )
            .unwrap();
        }
        let exploits = p.decide().unwrap();
        assert_eq!((exploits[0].recipient, exploits[0].donor), (3, 0));
    }

    #[test]
    fn infeasible_members_are_recipients_never_donors() {
        let mut p = InRunPopulation::builder(space(), 4)
            .ready_reports(1)
            .build()
            .unwrap();
        p.report(0, 1.0, 100.0, Feasibility::Infeasible).unwrap(); // best value, but unhealthy
        p.report(1, 1.0, 1.0, Feasibility::Feasible).unwrap();
        p.report(2, 1.0, f64::NAN, Feasibility::Feasible).unwrap();
        p.report(3, 1.0, 2.0, Feasibility::Feasible).unwrap();
        let exploits = p.decide().unwrap();
        let recipients: Vec<usize> = exploits.iter().map(|e| e.recipient).collect();
        assert!(recipients.contains(&0) && recipients.contains(&2));
        assert!(exploits.iter().all(|e| e.donor == 3));
    }

    #[test]
    fn exploit_inherits_the_donor_lineage() {
        let mut p = InRunPopulation::builder(space(), 2)
            .ready_reports(1)
            .build()
            .unwrap();
        p.report(0, 5.0, 0.0, Feasibility::Feasible).unwrap();
        p.report(1, 5.0, 1.0, Feasibility::Feasible).unwrap();
        let exploits = p.decide().unwrap();
        assert_eq!(exploits.len(), 1);
        let lineage = p.lineage(0).unwrap();
        let [first, second] = lineage else {
            panic!("expected exactly two lineage entries");
        };
        assert_eq!(first, &p.lineage(1).unwrap()[0]);
        assert_eq!(second.progress, 5.0);
        assert_eq!(&second.params, p.params(0).unwrap());
        assert_eq!(p.best(), Some(1), "the recipient has no own fitness yet");
    }

    #[test]
    fn decisions_replay_from_the_seed() {
        for explore in [Explore::Perturb, Explore::Pb2] {
            let run = || {
                let mut p = InRunPopulation::builder(space(), 6)
                    .seed(11)
                    .explore(explore)
                    .build()
                    .unwrap();
                let exploits = drive(&mut p, 8);
                (exploits, p.snapshot().unwrap())
            };
            assert_eq!(run(), run());
        }
    }

    #[test]
    fn pb2_uses_every_interval_as_an_observation() {
        let mut p = InRunPopulation::builder(space(), 4)
            .seed(1)
            .build()
            .unwrap();
        drive(&mut p, 3);
        // Round 1 anchors only; rounds 2 and 3 add one row per member.
        assert_eq!(p.observations(), 8);
    }

    /// Reporting members in either order after an exploit admits the same
    /// number of observations and produces identical snapshot bytes.
    #[test]
    fn report_order_after_an_exploit_keeps_observation_snapshots_equal() {
        let run = |reverse: bool| {
            let mut p = InRunPopulation::builder(space(), 2)
                .ready_reports(1)
                .explore(Explore::Perturb)
                .build()
                .unwrap();
            p.report(0, 10.0, 0.0, Feasibility::Feasible).unwrap();
            p.report(1, 10.0, 1.0, Feasibility::Feasible).unwrap();
            let exploits = p.decide().unwrap();
            assert_eq!((exploits[0].recipient, exploits[0].donor), (0, 1));
            let reports = [(0, 5.0), (1, 3.0)];
            let order: Vec<_> = if reverse {
                reports.iter().rev().collect()
            } else {
                reports.iter().collect()
            };
            for &&(member, fitness) in &order {
                p.report(member, 20.0, fitness, Feasibility::Feasible)
                    .unwrap();
            }
            let next_exploits = p.decide().unwrap();
            (p, next_exploits)
        };
        let (p, exploits) = run(false);
        let (q, reversed_exploits) = run(true);
        assert_eq!(p.observations(), 2);
        assert_eq!(exploits, reversed_exploits);
        assert_eq!(p.snapshot().unwrap(), q.snapshot().unwrap());
    }

    /// Report order cannot change decisions, even when the observation cap
    /// trims rows every round.
    #[test]
    fn report_order_does_not_change_decisions_under_trimming() {
        let run = |reverse: bool| {
            let mut p = InRunPopulation::builder(space(), 6)
                .seed(8)
                .max_observations(3)
                .build()
                .unwrap();
            let mut fitness = [0.0_f64; 6];
            let mut all = Vec::new();
            for round in 1..=8_u32 {
                let mut members: Vec<usize> = (0..6).collect();
                if reverse {
                    members.reverse();
                }
                for &member in &members {
                    fitness[member] += 1.0 - (lr(&p, member).log10() + 3.0).abs() / 2.0;
                    p.report(
                        member,
                        f64::from(round),
                        fitness[member],
                        Feasibility::Feasible,
                    )
                    .unwrap();
                }
                let exploits = p.decide().unwrap();
                for e in &exploits {
                    fitness[e.recipient] = fitness[e.donor];
                }
                all.push(exploits);
            }
            (all, p.snapshot().unwrap())
        };
        assert_eq!(run(false), run(true));
    }

    /// A recipient's lineage keeps its own progress in both mismatch
    /// directions, and later reports are admitted as observations.
    #[test]
    fn recipient_progress_is_preserved_and_later_reports_are_admitted() {
        for (recipient_progress, donor_progress) in [(10.0, 100.0), (100.0, 10.0)] {
            let mut p = InRunPopulation::builder(space(), 2)
                .ready_reports(1)
                .build()
                .unwrap();
            p.report(0, recipient_progress, 0.0, Feasibility::Feasible)
                .unwrap();
            p.report(1, donor_progress, 1.0, Feasibility::Feasible)
                .unwrap();
            assert_eq!(p.decide().unwrap()[0].recipient, 0);
            assert_eq!(
                p.lineage(0).unwrap().last().unwrap().progress,
                recipient_progress
            );
            p.report(0, recipient_progress + 10.0, 2.0, Feasibility::Feasible)
                .unwrap();
            p.decide().unwrap();
            assert_eq!(p.observations(), 1);
        }
    }

    #[test]
    fn restore_refuses_other_distributions_and_corrupt_state() {
        let mut p = InRunPopulation::builder(space(), 4)
            .seed(9)
            .build()
            .unwrap();
        drive(&mut p, 2);
        let blob = p.snapshot().unwrap();
        let narrower = SpaceSchema::try_new([
            ParamSpec::try_new(
                "lr",
                Distribution::try_new_with_log_float(1e-4, 1e-1).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("batch", Distribution::try_new_with_int(16, 512).unwrap()).unwrap(),
        ])
        .unwrap();
        let mut other = InRunPopulation::builder(narrower, 4)
            .seed(9)
            .build()
            .unwrap();
        let _ = other.restore(&blob).unwrap_err();

        for (kind, version) in [
            ("atune.ipbt", super::INRUN_BLOB_VERSION),
            (super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION + 1),
        ] {
            let wrong = StateBlob::new(kind, version, blob.data.clone());
            assert!(matches!(
                p.restore(&wrong),
                Err(error::Error::Incompatible { ref param, .. })
                    if param == "in-run population snapshot"
            ));
        }

        let mut state: super::Snapshot = blob.decode().unwrap();
        state.members[1].theta[0] = (state.members[1].theta[0] + 0.25) % 1.0;
        let corrupt =
            StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, &state).unwrap();
        let mut q = InRunPopulation::builder(space(), 4)
            .seed(9)
            .build()
            .unwrap();
        let _ = q.restore(&corrupt).unwrap_err();

        let mut state: super::Snapshot = blob.decode().unwrap();
        state.observations[0].round = u64::MAX;
        let future =
            StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, &state).unwrap();
        let _ = q.restore(&future).unwrap_err();

        let mut minimize = InRunPopulation::builder(space(), 4)
            .seed(9)
            .direction(Direction::Minimize)
            .build()
            .unwrap();
        let _ = minimize.restore(&blob).unwrap_err();
        let mut perturb = InRunPopulation::builder(space(), 4)
            .seed(9)
            .explore(Explore::Perturb)
            .build()
            .unwrap();
        let _ = perturb.restore(&blob).unwrap_err();
        q.restore(&blob).unwrap();
    }

    #[test]
    fn restore_rejects_anchor_inconsistent_with_member_state() {
        let mut source = InRunPopulation::builder(space(), 4)
            .seed(9)
            .build()
            .unwrap();
        drive(&mut source, 2);
        let blob = source.snapshot().unwrap();
        let mut state: super::Snapshot = blob.decode().unwrap();
        let (member, (progress, fitness)) = state
            .members
            .iter_mut()
            .find_map(|member| member.anchor.map(|anchor| (member, anchor)))
            .expect("a driven member has an anchor");
        member.anchor = Some((progress + 1.0, fitness));
        let corrupt =
            StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, &state).unwrap();
        let mut restored = InRunPopulation::builder(space(), 4)
            .seed(9)
            .build()
            .unwrap();
        assert!(matches!(
            restored.restore(&corrupt),
            Err(error::Error::Storage(_))
        ));
    }

    /// Every PB2 proposal stays inside the trust region around its donor,
    /// and invalid radii are refused.
    #[test]
    fn trust_region_bounds_pb2_proposals() {
        let unit = |params: &Assignment| {
            let lr = params.get("lr").unwrap().as_f64().unwrap();
            let batch = params.get("batch").unwrap().as_i64().unwrap();
            [
                (lr.log10() + 5.0) / 4.0,
                (f64::from(i32::try_from(batch).unwrap()) - 16.0) / 496.0,
            ]
        };
        for bad in [0.0, -0.1, 1.5, f64::NAN] {
            let _ = InRunPopulation::builder(space(), 4)
                .trust_region(Some(bad))
                .build()
                .unwrap_err();
        }
        let radius = 0.1;
        let mut p = InRunPopulation::builder(space(), 8)
            .seed(3)
            .ready_reports(1)
            .trust_region(Some(radius))
            .build()
            .unwrap();
        let mut checked = 0;
        for round in 1..=10_u32 {
            for member in 0..8 {
                let fitness = 1.0 - (lr(&p, member).log10() + 3.0).abs();
                p.report(member, f64::from(round), fitness, Feasibility::Feasible)
                    .unwrap();
            }
            let donors: Vec<_> = (0..p.members())
                .map(|m| p.params(m).unwrap().clone())
                .collect();
            for exploit in p.decide().unwrap() {
                let recipient = unit(p.params(exploit.recipient).unwrap());
                let donor = unit(&donors[exploit.donor]);
                assert_eq!(recipient.len(), donor.len());
                for (axis, (u, d)) in recipient.iter().zip(&donor).enumerate() {
                    // Integer axes snap to the nearest grid point.
                    let tolerance = if axis == 1 { 1.0 / 496.0 } else { 1e-12 };
                    assert!((u - d).abs() <= radius + tolerance, "{u} vs donor {d}");
                }
                checked += 1;
            }
        }
        assert!(checked >= 10, "only {checked} proposals checked");
    }

    #[test]
    fn perturb_ignores_the_trust_region() {
        let run = |radius: Option<f64>| {
            let mut p = InRunPopulation::builder(space(), 6)
                .seed(5)
                .explore(Explore::Perturb)
                .trust_region(radius)
                .build()
                .unwrap();
            let exploits = drive(&mut p, 6);
            let params: Vec<_> = (0..6).map(|m| p.params(m).cloned()).collect();
            (exploits, params)
        };
        assert_eq!(run(None), run(Some(0.01)));
    }

    #[test]
    fn round_time_is_exact_past_u32() {
        let past = (1_u64 << 40) + 1;
        assert_eq!(super::round_as_f64(past), 1_099_511_627_777.0);
        let max32 = u64::from(u32::MAX);
        assert!(super::round_as_f64(max32 + 1) > super::round_as_f64(max32));
        assert!(super::round_as_f64(u64::MAX) >= super::round_as_f64(u64::MAX - 1));
    }

    #[test]
    fn extreme_finite_reports_are_admitted_as_an_observation() {
        let mut p = InRunPopulation::builder(space(), 2).build().unwrap();
        p.report(0, 0.0, -1e308, Feasibility::Feasible).unwrap();
        p.report(0, 1e308, 1e308, Feasibility::Feasible).unwrap();
        assert_eq!(p.best(), Some(0));
        p.decide().unwrap();
        assert_eq!(p.observations(), 1);
    }

    #[test]
    fn initial_assignments_are_kept_exactly() {
        let wide = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_int(i64::MIN, i64::MAX).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let mut params = Assignment::new();
        params.insert("x", ParamValue::I64(1));
        let p = InRunPopulation::builder(wide, 2)
            .initial(0, params.clone())
            .build()
            .unwrap();
        assert_eq!(p.params(0), Some(&params));
        assert_eq!(p.lineage(0).unwrap()[0].params, params);
    }

    #[test]
    fn same_round_proposals_are_distinct() {
        let mut p = InRunPopulation::builder(space(), 8)
            .seed(5)
            .quantile(0.5)
            .build()
            .unwrap();
        for exploits in drive(&mut p, 10) {
            for (i, a) in exploits.iter().enumerate() {
                for b in &exploits[i + 1..] {
                    assert_ne!(a.params, b.params);
                }
            }
        }
    }

    /// Quality claim over 64 seeds, with a differential arm: on the synthetic
    /// task PB2 ends closer to the optimum than PBT's perturbation. Measured
    /// 52 of 64 (debug build, 2026-10-10); the bound of 44 leaves headroom.
    #[test]
    fn pb2_beats_perturbation_across_seeds() {
        let distance = |p: &InRunPopulation| {
            (0..p.members())
                .map(|m| (lr(p, m).log10() + 3.0).abs())
                .sum::<f64>()
        };
        let build = |seed, explore| {
            InRunPopulation::builder(space(), 8)
                .seed(seed)
                .explore(explore)
                .candidates(32)
                .max_observations(64)
                .build()
                .unwrap()
        };
        let mut wins = 0;
        for seed in 0..64 {
            let mut pb2 = build(seed, Explore::Pb2);
            let mut perturb = build(seed, Explore::Perturb);
            drive(&mut pb2, 12);
            drive(&mut perturb, 12);
            if distance(&pb2) < distance(&perturb) {
                wins += 1;
            }
        }
        assert!(wins >= 56, "PB2 won {wins} of 64 seeds");
    }

    /// Maximizing `v` and minimizing `-v` make bit-identical decisions.
    #[test]
    fn maximize_and_minimize_of_the_negation_agree() {
        let run = |direction: Direction, sign: f64| {
            let mut p = InRunPopulation::builder(space(), 6)
                .seed(4)
                .direction(direction)
                .build()
                .unwrap();
            let mut fitness = [0.0_f64; 6];
            let mut exploits = Vec::new();
            for round in 1..=8_u32 {
                for (member, value) in fitness.iter_mut().enumerate() {
                    *value += 1.0 - (lr(&p, member).log10() + 3.0).abs() / 2.0;
                    p.report(
                        member,
                        f64::from(round),
                        sign * *value,
                        Feasibility::Feasible,
                    )
                    .unwrap();
                }
                let decided = p.decide().unwrap();
                for e in &decided {
                    fitness[e.recipient] = fitness[e.donor];
                }
                exploits.push(decided);
            }
            exploits
        };
        assert_eq!(
            run(Direction::Maximize, 1.0),
            run(Direction::Minimize, -1.0)
        );
    }

    #[test]
    fn snapshot_restore_round_trips_and_refuses_mismatches() {
        let mut p = InRunPopulation::builder(space(), 4)
            .seed(9)
            .build()
            .unwrap();
        drive(&mut p, 4);
        let blob = p.snapshot().unwrap();
        let mut q = InRunPopulation::builder(space(), 4)
            .seed(9)
            .build()
            .unwrap();
        q.restore(&blob).unwrap();
        assert_eq!(q.snapshot().unwrap(), blob);
        assert_eq!(drive(&mut p, 3), drive(&mut q, 3));
        let mut wrong = InRunPopulation::builder(space(), 5)
            .seed(9)
            .build()
            .unwrap();
        let _ = wrong.restore(&blob).unwrap_err();
    }

    /// Pins the snapshot bytes to the encoding of an owned copy of the state,
    /// so serializing borrowed fields cannot change the persisted blob.
    #[test]
    fn snapshot_bytes_match_an_owned_copy_of_the_state() {
        let mut p = InRunPopulation::builder(space(), 4)
            .seed(9)
            .build()
            .unwrap();
        drive(&mut p, 4);
        assert!(
            !p.observations.is_empty(),
            "the driven population must have observations to pin"
        );
        let owned = super::Snapshot {
            axes: p.config.axes.clone(),
            seed: p.config.seed,
            settings: super::Settings::new(&p.config),
            round: p.round,
            members: p.members.clone(),
            observations: p.observations.clone(),
            staged: p.staged.clone(),
        };
        let expected =
            StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, &owned).unwrap();
        assert_eq!(p.snapshot().unwrap(), expected);
    }

    #[test]
    fn snapshot_validation_checks_observation_and_round_boundaries() {
        let mut population = InRunPopulation::builder(space(), 2)
            .max_observations(super::MIN_OBSERVATIONS)
            .build()
            .unwrap();
        population
            .report(0, 1.0, 0.0, Feasibility::Feasible)
            .unwrap();
        population
            .report(0, 2.0, 1.0, Feasibility::Feasible)
            .unwrap();
        let blob = population.snapshot().unwrap();
        let mut state: super::Snapshot = blob.decode().unwrap();
        let valid = super::Observation {
            round: 0,
            theta: vec![0.5; population.config.axes.len()],
            start: 0.0,
            y: 1.0,
        };
        let assert_rejected = |population: &mut InRunPopulation, state: &super::Snapshot| {
            let invalid =
                StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, state)
                    .unwrap();
            assert!(matches!(
                population.restore(&invalid),
                Err(error::Error::Storage(_))
            ));
        };

        let mut invalid_start = blob.clone();
        invalid_start.data["staged"][0][1]["start"] = serde_json::Value::Null;
        assert!(matches!(
            population.restore(&invalid_start),
            Err(error::Error::Storage(_))
        ));
        let mut invalid_rate = blob;
        invalid_rate.data["staged"][0][1]["y"] = serde_json::Value::Null;
        assert!(matches!(
            population.restore(&invalid_rate),
            Err(error::Error::Storage(_))
        ));
        state.staged.clear();

        state.observations = vec![valid.clone(); super::MIN_OBSERVATIONS];
        state.round = 1;
        let current_round = super::Observation {
            round: state.round,
            ..valid
        };
        let at_cap =
            StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, &state).unwrap();
        population.restore(&at_cap).unwrap();
        assert_eq!(population.observations(), super::MIN_OBSERVATIONS);
        for row in &mut state.observations {
            row.round = state.round;
        }
        assert_rejected(&mut population, &state);
        for row in &mut state.observations {
            row.round = 0;
        }
        state.observations[1].round = 2;
        assert_rejected(&mut population, &state);

        state.observations.truncate(1);
        state.staged = vec![(0, current_round.clone())];
        let valid_staged =
            StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, &state).unwrap();
        population.restore(&valid_staged).unwrap();
        population.decide().unwrap();
        assert_eq!(population.observations(), 2);
        state.staged[0].1.round = 2;
        assert_rejected(&mut population, &state);

        state.staged = vec![(population.members.len(), current_round)];
        assert_rejected(&mut population, &state);
        state.staged[0].0 = 0;
        state.staged[0].1.theta[0] = 2.0;
        assert_rejected(&mut population, &state);
    }

    #[test]
    fn snapshot_validation_checks_finite_anchors_and_monotone_lineage() {
        let mut population = InRunPopulation::builder(space(), 2).build().unwrap();
        population
            .report(0, 1.0, 2.0, Feasibility::Feasible)
            .unwrap();
        let blob = population.snapshot().unwrap();
        let mut state: super::Snapshot = blob.decode().unwrap();
        let mut restored = InRunPopulation::builder(space(), 2).build().unwrap();
        restored.restore(&blob).unwrap();
        assert_eq!(restored.lineage(0), population.lineage(0));

        let mut member = state.members[0].clone();
        for coordinate in [0, 1] {
            let mut corrupt = blob.clone();
            corrupt.data["members"][0]["anchor"][coordinate] = serde_json::Value::Null;
            assert!(matches!(
                restored.restore(&corrupt),
                Err(error::Error::Storage(_))
            ));
        }

        member.lineage.push(super::LineageEntry {
            progress: member.lineage[0].progress,
            params: member.params.clone(),
        });
        state.members[0] = member.clone();
        let equal_progress =
            StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, &state).unwrap();
        restored.restore(&equal_progress).unwrap();
        assert_eq!(restored.lineage(0).unwrap().len(), 2);

        member.lineage[1].progress = -1.0;
        state.members[0] = member;
        let invalid_progress =
            StateBlob::encode(super::INRUN_BLOB_KIND, super::INRUN_BLOB_VERSION, &state).unwrap();
        assert!(matches!(
            restored.restore(&invalid_progress),
            Err(error::Error::Storage(_))
        ));
    }

    #[test]
    fn anchor_values_require_both_values_to_be_finite() {
        let mut population = InRunPopulation::builder(space(), 2).build().unwrap();
        let member = &mut population.members[0];
        member.anchor = Some((f64::NAN, 1.0));
        assert!(!super::anchor_values_valid(member));
        member.anchor = Some((1.0, f64::INFINITY));
        assert!(!super::anchor_values_valid(member));
    }

    #[test]
    fn initial_thetas_preserves_seeded_samples() {
        // Seed 17 selects stratum 0 first and jitters by 0.22375109458918474;
        // its first coordinate is therefore (0 + jitter) / 2.
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let thetas = super::InRunPopulationBuilder::initial_thetas(1, 2, &mut rng);
        assert!((thetas[0][0] - 0.111_875_547_294_592_37).abs() < 1e-15);
    }

    #[test]
    fn candidate_count_has_an_inclusive_positive_lower_bound() {
        let Ok(_) = InRunPopulation::builder(space(), 2).candidates(1).build() else {
            panic!("one candidate is valid");
        };
        let Err(error::Error::InvalidSpace(_)) =
            InRunPopulation::builder(space(), 2).candidates(0).build()
        else {
            panic!("zero candidates are invalid");
        };
    }

    #[test]
    fn empty_decisions_advance_without_replacing_initial_assignments() {
        let mut initial = Assignment::new();
        initial.insert("lr", ParamValue::F64(3e-4));
        initial.insert("batch", ParamValue::I64(256));
        let mut population = InRunPopulation::builder(space(), 4)
            .initial(1, initial.clone())
            .build()
            .unwrap();
        assert_eq!(population.params(1), Some(&initial));
        assert_eq!(population.decide().unwrap().len(), 0);
        assert_eq!(population.round(), 1);
        assert_eq!(population.params(1), Some(&initial));
    }

    /// Exact rows: after an exploit the recipient's next row starts at the
    /// donor's fitness, over the recipient's own progress, at the round it was
    /// reported in, with its new coordinates — and rows commit in member
    /// order whatever the report order.
    #[test]
    fn rows_after_an_exploit_are_exact_and_order_free() {
        let run = |reverse: bool| {
            let mut p = InRunPopulation::builder(space(), 2)
                .ready_reports(1)
                .explore(Explore::Perturb)
                .build()
                .unwrap();
            p.report(0, 10.0, 0.0, Feasibility::Feasible).unwrap();
            p.report(1, 10.0, 1.0, Feasibility::Feasible).unwrap();
            let exploits = p.decide().unwrap();
            assert_eq!((exploits[0].recipient, exploits[0].donor), (0, 1));
            let reports = [(0, 5.0), (1, 3.0)];
            let order: Vec<_> = if reverse {
                reports.iter().rev().collect()
            } else {
                reports.iter().collect()
            };
            for &&(member, fitness) in &order {
                p.report(member, 20.0, fitness, Feasibility::Feasible)
                    .unwrap();
            }
            let trained: Vec<Vec<f64>> = p.members.iter().map(|m| m.theta.clone()).collect();
            p.decide().unwrap();
            (p, trained)
        };
        let (p, trained) = run(false);
        let rows: Vec<(u64, f64, f64)> = p
            .observations
            .iter()
            .map(|o| (o.round, o.start, o.y))
            .collect();
        assert_eq!(rows, vec![(1, 1.0, 0.4), (1, 1.0, 0.2)]);
        assert_eq!(p.observations[0].theta, trained[0]);
        assert_eq!(p.observations[1].theta, trained[1]);
        let (q, _) = run(true);
        assert_eq!(p.observations, q.observations);
        assert_eq!(p.snapshot().unwrap(), q.snapshot().unwrap());
    }

    #[test]
    fn extreme_finite_values_keep_their_information() {
        assert_eq!(super::rate(1e308, -1e308, 1e308, 0.0), 2.0);
        let scale = super::StartScale {
            lo: -1e308,
            hi: 1e308,
        };
        assert_eq!(scale.unit(-1e308), 0.0);
        assert_eq!(scale.unit(0.0), 0.5);
        assert_eq!(scale.unit(1e308), 1.0);
        let mut p = InRunPopulation::builder(space(), 2).build().unwrap();
        p.report(0, 0.0, -1e308, Feasibility::Feasible).unwrap();
        p.report(0, 1e308, 1e308, Feasibility::Feasible).unwrap();
        assert_eq!(p.staged[0].1.y, 2.0);
    }

    /// A recipient keeps its own progress counter in both directions of
    /// mismatch, and its lineage records the step at its own progress.
    #[test]
    fn recipient_keeps_its_own_progress() {
        for (recipient_progress, donor_progress) in [(10.0, 100.0), (100.0, 10.0)] {
            let mut p = InRunPopulation::builder(space(), 2)
                .ready_reports(1)
                .build()
                .unwrap();
            p.report(0, recipient_progress, 0.0, Feasibility::Feasible)
                .unwrap();
            p.report(1, donor_progress, 1.0, Feasibility::Feasible)
                .unwrap();
            assert_eq!(p.decide().unwrap()[0].recipient, 0);
            assert_eq!(
                p.lineage(0).unwrap().last().unwrap().progress,
                recipient_progress
            );
            p.report(0, recipient_progress + 10.0, 2.0, Feasibility::Feasible)
                .unwrap();
            assert_eq!(p.staged[0].1.y, 0.1, "(2 - 1) / 10");
        }
    }
}
