use super::proposal::ProposalModel;
use crate::gp::linalg::Cholesky;
use crate::gp::{self, HALF_LN_2PI, linalg};
use crate::pb2::Feasibility;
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
use std::{cmp, result};

/// Active fixed slots and their next training interval.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Round {
    /// Slots to train, in increasing index order.
    pub slots: Vec<usize>,
    /// Progress units to train per slot (oversampling charges additional cost).
    pub step: f64,
    /// Evaluate and report every slot before training this round.
    pub evaluate_start: bool,
}

/// Weight/checkpoint operations the host must apply in returned order.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Overwrite the recipient's learner state with the donor's.
    Copy {
        /// Slot overwritten.
        recipient: usize,
        /// Slot supplying learner state.
        donor: usize,
    },
    /// Replace weights with `shrink*w + perturb*w_fresh`.
    Reinit {
        /// Slot to reinitialize.
        slot: usize,
        /// Existing weight multiplier.
        shrink: f64,
        /// Fresh weight multiplier.
        perturb: f64,
    },
    /// Stop training this slot until a future Copy/Reinit reactivates it.
    Retire {
        /// Slot retired.
        slot: usize,
    },
    /// Preserve the slot's checkpoint as a completed restart's winner.
    Archive {
        /// Slot supplying the checkpoint.
        slot: usize,
        /// Completed restart's identity (initial generation is 0).
        restart: u32,
    },
}

/// Where the best deliverable checkpoint lives; fitness is in host units.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Best {
    /// Latest fitness of an active member.
    Member {
        /// Fixed slot index.
        slot: usize,
        /// Fitness in the configured direction's original units.
        fitness: f64,
    },
    /// Host-owned checkpoint archived at an earlier restart boundary.
    Archived {
        /// Archive identity.
        restart: u32,
        /// Fitness in the configured direction's original units.
        fitness: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Config {
    axes: Vec<(String, Distribution)>,
    members: usize,
    budget: f64,
    initial_step: f64,
    seed: u64,
    direction: Direction,
    oversample: usize,
    quantile: f64,
    patience: u32,
    slow_window: usize,
    shrink: f64,
    perturb: f64,
    random_params: f64,
    random_weights: f64,
    step_multiplier: f64,
    history: usize,
    candidates: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Member {
    params: Assignment,
    theta: Vec<f64>,
    active: bool,
    trial: u64,
    source: Option<usize>,
    fitness: Option<f64>,
    start: Option<Report>,
    final_report: Option<Report>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
enum Report {
    Valid(f64),
    Invalid,
}

impl Report {
    fn new(value: Option<f64>) -> Self {
        value.map_or(Self::Invalid, Self::Valid)
    }
    fn fitness(self) -> Option<f64> {
        match self {
            Self::Valid(v) => Some(v),
            Self::Invalid => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Query {
    context: f64,
    time: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Row {
    trial: u64,
    time: f64,
    theta: Vec<f64>,
    reward: f64,
    source: usize,
    bo: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Source {
    restart: u32,
    theta: Vec<f64>,
    start: Option<f64>,
    best: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct State {
    members: Vec<Member>,
    rows: Vec<Row>,
    sources: Vec<Source>,
    // One (start, latest end) pair per restart, including the live one.
    spans: Vec<(f64, f64)>,
    archives: Vec<(u32, f64)>,
    clock: f64,
    step: f64,
    evaluate_start: bool,
    divided: bool,
    round: u64,
    restart: u32,
    next_trial: u64,
    failures: u32,
    patience_disabled: bool,
    tr_length: f64,
    successes: u32,
    tr_failures: u32,
}

/// Storage-free synchronous IPBT population controller, behind `pb2`.
#[derive(Debug, Clone)]
pub struct Ipbt {
    config: Config,
    state: State,
}

/// The payload as [`Ipbt::snapshot`] encodes it: [`Snapshot`]'s fields in the
/// same order, borrowed so a checkpoint does not deep-copy the population.
/// Both serialize to the same bytes.
#[derive(Debug, Serialize)]
struct SnapshotView<'state> {
    config: &'state Config,
    state: &'state State,
}

/// The [`StateBlob`] payload of an [`Ipbt`], as decoded.
#[derive(Debug, Serialize, Deserialize)]
struct Snapshot {
    config: Config,
    state: State,
}

fn invalid(detail: impl Display) -> Error {
    Error::InvalidSpace(format!("ipbt: {detail}"))
}

impl Ipbt {
    /// Build over Float/Int axes. Budget uses campaign progress units; an
    /// oversampled interval costs `oversample * step`.
    #[must_use]
    pub fn builder(
        space: SpaceSchema,
        members: usize,
        budget: f64,
        initial_step: f64,
    ) -> IpbtBuilder {
        IpbtBuilder {
            space,
            config: Config {
                axes: Vec::new(),
                members,
                budget,
                initial_step,
                seed: 0,
                direction: Direction::Maximize,
                oversample: 2,
                quantile: 0.25,
                patience: 3,
                slow_window: 15,
                shrink: 0.2,
                perturb: 0.1,
                random_params: 0.5,
                random_weights: 0.5,
                step_multiplier: 2.0,
                history: 100,
                candidates: 3,
            },
        }
    }

    /// Target population size N.
    #[must_use]
    pub const fn members(&self) -> usize {
        self.config.members
    }

    /// Allocated fixed slots N*M, including retired ones.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.state.members.len()
    }

    /// Next round, or None once the campaign budget is spent.
    #[must_use]
    pub fn round(&self) -> Option<Round> {
        (self.state.clock < self.config.budget).then(|| Round {
            slots: self.active(),
            step: self.state.step,
            evaluate_start: self.state.evaluate_start,
        })
    }

    /// Slot's current parameters, including retained parameters of retired slots.
    #[must_use]
    pub fn params(&self, slot: usize) -> Option<&Assignment> {
        self.state.members.get(slot).map(|m| &m.params)
    }

    /// Number of restart boundaries completed.
    #[must_use]
    pub const fn restarts(&self) -> u32 {
        self.state.restart
    }

    /// Campaign progress charged so far.
    #[must_use]
    pub const fn clock(&self) -> f64 {
        self.state.clock
    }

    /// Record pre-training fitness on an initial/restart round. Non-finite
    /// fitness is recorded as invalid; pass `f64::NAN` for an infeasible
    /// start. Finals determine survivor eligibility.
    ///
    /// # Errors
    /// Returns `Error::InvalidSpace` for inactive/unknown slots, duplicate
    /// starts, starts after finals, or a round not requesting a start evaluation.
    pub fn report_start(&mut self, slot: usize, fitness: f64) -> Result<()> {
        if !self.state.evaluate_start {
            return Err(invalid("this round needs no start evaluation"));
        }
        let value = fitness
            .is_finite()
            .then(|| super::super::scheduler::oriented(fitness, self.config.direction));
        let member = self.reportable(slot)?;
        if member.start.is_some() || member.final_report.is_some() {
            return Err(invalid(
                "start already reported or training already reported",
            ));
        }
        member.start = Some(Report::new(value));
        Ok(())
    }

    /// Record final fitness and feasibility, once per active slot. Invalid
    /// fitness is below all finite feasible reports and never enters GP data.
    ///
    /// # Errors
    /// Returns `Error::InvalidSpace` for inactive/unknown slots, duplicate
    /// reports, or a missing required start evaluation.
    pub fn report(&mut self, slot: usize, fitness: f64, feasibility: Feasibility) -> Result<()> {
        let evaluate_start = self.state.evaluate_start;
        let value = (feasibility == Feasibility::Feasible && fitness.is_finite())
            .then(|| super::super::scheduler::oriented(fitness, self.config.direction));
        let member = self.reportable(slot)?;
        if member.final_report.is_some() {
            return Err(invalid("final already reported"));
        }
        if evaluate_start && member.start.is_none() {
            return Err(invalid("missing start evaluation"));
        }
        member.final_report = Some(Report::new(value));
        Ok(())
    }

    fn reportable(&mut self, slot: usize) -> Result<&mut Member> {
        if self.state.clock >= self.config.budget {
            return Err(invalid("budget spent"));
        }
        self.state
            .members
            .get_mut(slot)
            .filter(|m| m.active)
            .ok_or_else(|| invalid(format!("slot {slot} is inactive or unknown")))
    }

    fn allocate_trial(&mut self) -> Result<u64> {
        let trial = self.state.next_trial;
        self.state.next_trial = trial
            .checked_add(1)
            .ok_or_else(|| invalid("trial counter exhausted"))?;
        Ok(trial)
    }

    fn active(&self) -> Vec<usize> {
        self.state
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.active)
            .map(|(i, _)| i)
            .collect()
    }

    // Stable ascending ordering; invalid reports precede all valid ones.
    fn rank(&self) -> Vec<usize> {
        let mut indices = self.active();
        indices.sort_by(|&a, &b| {
            match (self.state.members[a].fitness, self.state.members[b].fitness) {
                (Some(x), Some(y)) => x.partial_cmp(&y).unwrap_or(cmp::Ordering::Equal),
                (None, Some(_)) => cmp::Ordering::Less,
                (Some(_), None) => cmp::Ordering::Greater,
                (None, None) => cmp::Ordering::Equal,
            }
            .then(a.cmp(&b))
        });
        indices
    }

    /// Best latest live or archived checkpoint, in original fitness units.
    /// Ties prefer the live member, then lower slot/archive index.
    #[must_use]
    pub fn best(&self) -> Option<Best> {
        let mut best = None;
        let mut reward = f64::NEG_INFINITY;
        let active_members_with_slots = self
            .state
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.active);
        for (slot, member) in active_members_with_slots {
            if let Some(value) = member.final_report.map_or(member.fitness, Report::fitness)
                && value > reward
            {
                reward = value;
                best = Some(Best::Member {
                    slot,
                    fitness: super::super::scheduler::oriented(value, self.config.direction),
                });
            }
        }
        for &(restart, value) in &self.state.archives {
            if value > reward {
                reward = value;
                best = Some(Best::Archived {
                    restart,
                    fitness: super::super::scheduler::oriented(value, self.config.direction),
                });
            }
        }
        best
    }

    /// Commit all reports in slot order and advance to the next round.
    /// Actions must be applied in their returned order before further training.
    ///
    /// # Errors
    /// `Error::InvalidSpace` when any active report is missing, the budget is
    /// spent, or a proposed parameter cannot be decoded. Errors leave state intact.
    pub fn decide(&mut self) -> Result<Vec<Action>> {
        if self.round().is_none() {
            return Err(invalid("budget spent"));
        }
        if self.state.members.iter().any(|m| {
            m.active
                && (m.final_report.is_none() || (self.state.evaluate_start && m.start.is_none()))
        }) {
            return Err(invalid("every active slot must report before decide"));
        }
        let mut next = self.clone();
        let actions = next.advance()?;
        *self = next;
        Ok(actions)
    }

    fn advance(&mut self) -> Result<Vec<Action>> {
        let mut actions = Vec::new();
        let oversampled = self.state.evaluate_start;
        let cost = self.interval_cost(oversampled);
        let end = (self.state.clock + cost).min(self.config.budget);
        self.commit_member_fitness();
        if oversampled {
            self.start_oversampled_slots(&mut actions)?;
        }
        self.record_final_rows(end);
        if let Some(span) = self.state.spans.last_mut() {
            span.1 = end;
        }
        self.advance_round_counter()?;
        let mut rng = seed::rng_from_seed(seed::seed_for(
            self.config.seed,
            self.state.round,
            Stream::Scheduler,
        ));
        let restarting = self.advance_search(cost, end, &mut actions, &mut rng)?;
        self.state.clock = end;
        self.clear_reports();
        self.state.evaluate_start = restarting;
        self.adjust_step(restarting);
        Ok(actions)
    }

    fn interval_cost(&self, oversampled: bool) -> f64 {
        self.state.step
            * if oversampled {
                linalg::count_as_f64(self.config.oversample)
            } else {
                1.0
            }
    }

    fn commit_member_fitness(&mut self) {
        for member in &mut self.state.members {
            if member.active {
                member.fitness = member.final_report.and_then(Report::fitness);
            }
        }
    }

    fn start_oversampled_slots(&mut self, actions: &mut Vec<Action>) -> Result<()> {
        let rank = self.rank();
        for &slot in rank.iter().take(rank.len() - self.config.members) {
            self.state.members[slot].active = false;
            actions.push(Action::Retire { slot });
        }
        for slot in self.active() {
            self.create_source(slot)?;
        }
        Ok(())
    }

    fn create_source(&mut self, slot: usize) -> Result<()> {
        let trial = self.allocate_trial()?;
        let member = &mut self.state.members[slot];
        let source = self.state.sources.len();
        member.source = Some(source);
        member.trial = trial;
        // Infeasible finals also suppress their pre-training row.
        let start = member
            .start
            .and_then(Report::fitness)
            .filter(|_| member.fitness.is_some());
        self.state.sources.push(Source {
            restart: self.state.restart,
            theta: member.theta.clone(),
            start,
            best: member
                .fitness
                .map(|final_reward| start.map_or(final_reward, |r| r.max(final_reward))),
        });
        if let Some(reward) = start {
            self.state.rows.push(Row {
                trial: member.trial,
                time: self.state.clock,
                theta: member.theta.clone(),
                reward,
                source,
                bo: self.state.restart != 0,
            });
        }
        Ok(())
    }

    fn record_final_rows(&mut self, end: f64) {
        for slot in self.active() {
            let member = &self.state.members[slot];
            if let (Some(reward), Some(source)) = (member.fitness, member.source) {
                self.state.rows.push(Row {
                    trial: member.trial,
                    time: end,
                    theta: member.theta.clone(),
                    reward,
                    source,
                    bo: true,
                });
                let stats = &mut self.state.sources[source];
                stats.best = Some(stats.best.map_or(reward, |best| best.max(reward)));
            }
        }
    }

    fn advance_round_counter(&mut self) -> Result<()> {
        self.state.round = self
            .state
            .round
            .checked_add(1)
            .ok_or_else(|| invalid("round counter exhausted"))?;
        Ok(())
    }

    fn advance_search(
        &mut self,
        cost: f64,
        end: f64,
        actions: &mut Vec<Action>,
        rng: &mut ChaCha8Rng,
    ) -> Result<bool> {
        // Reference tests old clock against the effective (multiplied) interval.
        let mut restarting = false;
        if self.state.clock < self.config.budget - cost {
            self.adjust_tr(end);
            self.stagnation();
            if end + 2.0 * (cost * self.config.step_multiplier) > self.config.budget {
                self.state.patience_disabled = true;
            }
            if !self.state.patience_disabled && self.state.failures >= self.config.patience {
                self.restart(actions, rng)?;
                restarting = true;
            } else {
                self.exploit(actions, rng)?;
            }
        }
        Ok(restarting)
    }

    fn clear_reports(&mut self) {
        for member in &mut self.state.members {
            member.start = None;
            member.final_report = None;
        }
    }

    fn adjust_step(&mut self, restarting: bool) {
        if restarting {
            self.state.step *= self.config.step_multiplier;
        }
        let remaining = self.config.budget - self.state.clock;
        if remaining <= 0.0 {
            return;
        }
        if remaining % self.state.step != 0.0
            && self.state.clock + 2.0 * self.state.step > self.config.budget
        {
            self.state.step = if self.state.divided {
                remaining
            } else {
                self.state.divided = true;
                let half = (remaining / 2.0).floor();
                if half > 0.0 { half } else { remaining }
            };
        }
        let multiplier = if self.state.evaluate_start {
            linalg::count_as_f64(self.config.oversample)
        } else {
            1.0
        };
        self.state.step = self.state.step.min(remaining / multiplier);
        // A finite but unrepresentably small interval must still move the clock.
        if self.state.clock + self.state.step * multiplier <= self.state.clock {
            self.state.step = remaining / multiplier;
        }
    }

    fn adjust_tr(&mut self, end: f64) {
        let rows: Vec<&Row> = self
            .state
            .rows
            .iter()
            .filter(|row| row.time.total_cmp(&end).is_eq())
            .collect();
        let best = rows.iter().map(|r| r.reward).reduce(f64::max);
        let bo_best = rows
            .iter()
            .filter(|r| r.bo)
            .map(|r| r.reward)
            .reduce(f64::max);
        if bo_best.is_none() {
            return;
        }
        if best == bo_best {
            self.state.successes += 1;
            self.state.tr_failures = 0;
        } else {
            self.state.tr_failures += 1;
            self.state.successes = 0;
        }
        if self.state.successes == 3 {
            self.state.tr_length = (self.state.tr_length * 1.5).min(1.0);
            self.state.successes = 0;
        } else if self.state.tr_failures == 10 {
            self.state.tr_length = (self.state.tr_length / 1.5).max(0.15);
            self.state.tr_failures = 0;
        }
    }

    fn stagnation(&mut self) {
        let mut series: Vec<(f64, f64)> = Vec::new();
        let mut rows: Vec<&Row> = self.state.rows.iter().collect();
        rows.sort_by(|a, b| a.time.total_cmp(&b.time));
        for row in rows {
            if let Some(last) = series.last_mut()
                && last.0.total_cmp(&row.time).is_eq()
            {
                last.1 = last.1.max(row.reward);
            } else {
                series.push((row.time, row.reward));
            }
        }
        let values: Vec<f64> = series.iter().skip(1).map(|(_, v)| *v).collect();
        if values.len() < 2 {
            self.state.failures = 0;
            return;
        }
        let z = sample_standardize(&values);
        let slow = if values.len() >= self.config.slow_window {
            let old = z[..=z.len() - self.config.slow_window]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            z.iter().copied().fold(f64::NEG_INFINITY, f64::max) - old < 1.0
        } else {
            false
        };
        let improved = improvement_means(&z).is_some_and(|(before, after)| after > before);
        if slow && !self.state.patience_disabled {
            self.state.failures = self.config.patience;
        }
        if slow || !improved {
            self.state.failures = self.state.failures.saturating_add(1);
        } else {
            self.state.failures = 0;
        }
    }

    fn donors(&self, rank: &[usize]) -> Vec<usize> {
        let count = rounded_count(self.config.quantile, self.config.members);
        let eligible: Vec<usize> = rank
            .iter()
            .copied()
            .filter(|&i| self.state.members[i].fitness.is_some())
            .collect();
        if count == 0 {
            eligible
        } else {
            eligible.iter().rev().take(count).copied().rev().collect()
        }
    }

    fn exploit(&mut self, actions: &mut Vec<Action>, rng: &mut ChaCha8Rng) -> Result<()> {
        let rank = self.rank();
        let donors = self.donors(&rank);
        if donors.is_empty() {
            return Ok(());
        }
        let count = rounded_count(self.config.quantile, self.config.members);
        let mut bottom: Vec<usize> = rank.iter().take(count).copied().collect();
        for &slot in &rank {
            if self.state.members[slot].fitness.is_none() && !bottom.contains(&slot) {
                bottom.push(slot);
            }
        }
        bottom.sort_unstable();
        let mut pending: Vec<Vec<f64>> = self
            .active()
            .into_iter()
            .filter(|i| !bottom.contains(i))
            .map(|i| self.state.members[i].theta.clone())
            .collect();
        for recipient in bottom {
            let donor = donors[rng.random_range(0..donors.len())];
            let base = self.state.members[donor].clone();
            let data = self.training_rows();
            let context = data
                .iter()
                .rev()
                .find(|r| r.trial == base.trial)
                .map_or_else(|| -base.fitness.unwrap_or(0.0), |r| r.context);
            let (params, theta, bo) = self.propose(
                &data,
                &base.theta,
                Query {
                    context,
                    time: self.state.spans.last().map_or(self.state.clock, |s| s.1),
                },
                self.state.tr_length,
                &pending,
                rng,
            )?;
            pending.push(theta.clone());
            let trial = self.allocate_trial()?;
            if let (Some(reward), Some(source)) = (base.fitness, base.source) {
                self.state.rows.push(Row {
                    trial,
                    time: self.state.spans.last().map_or(self.state.clock, |s| s.1),
                    theta: theta.clone(),
                    reward,
                    source,
                    bo,
                });
            }
            self.state.members[recipient] = Member {
                params,
                theta,
                active: true,
                trial,
                source: base.source,
                fitness: base.fitness,
                start: None,
                final_report: None,
            };
            actions.push(Action::Copy { recipient, donor });
        }
        Ok(())
    }

    fn training_rows(&self) -> Vec<TrainingRow> {
        let mut rows: Vec<&Row> = self.state.rows.iter().collect();
        rows.sort_by(|a, b| a.time.total_cmp(&b.time));
        let mut previous: Vec<&Row> = Vec::new();
        let mut data = Vec::new();
        for row in rows {
            if let Some(index) = previous
                .iter()
                .position(|r| r.trial == row.trial && r.theta == row.theta)
            {
                let before = previous[index];
                if row.time > before.time {
                    let y = -(row.reward - before.reward) / (row.time - before.time);
                    if y.is_finite() {
                        data.push(TrainingRow {
                            trial: row.trial,
                            time: row.time,
                            theta: row.theta.clone(),
                            context: -before.reward,
                            y,
                        });
                    }
                }
                previous[index] = row;
            } else {
                previous.push(row);
            }
        }
        let excess = data.len().saturating_sub(self.config.history);
        data.drain(..excess);
        data
    }

    fn restart(&mut self, actions: &mut Vec<Action>, rng: &mut ChaCha8Rng) -> Result<()> {
        let rank = self.rank();
        let donors = self.donors(&rank);
        self.archive_ranked_winner(&rank, actions);
        self.copy_restart_donors(&donors, actions, rng);
        let (data, centre, context) = self.restart_data();
        let time = self
            .state
            .spans
            .last()
            .map_or(self.state.clock, |span| span.1);
        self.propose_restart_members(&data, &centre, context, time, rng)?;
        let (weights, fresh) = self.random_weight_slots(rng);
        self.emit_reinitializations(&weights, fresh, actions);
        self.finish_restart(time)
    }

    fn archive_ranked_winner(&mut self, rank: &[usize], actions: &mut Vec<Action>) {
        if let Some(&slot) = rank
            .iter()
            .rev()
            .find(|&&i| self.state.members[i].fitness.is_some())
        {
            actions.push(Action::Archive {
                slot,
                restart: self.state.restart,
            });
            if let Some(fitness) = self.state.members[slot].fitness {
                self.state.archives.push((self.state.restart, fitness));
            }
        }
    }

    fn copy_restart_donors(
        &mut self,
        donors: &[usize],
        actions: &mut Vec<Action>,
        rng: &mut ChaCha8Rng,
    ) {
        for recipient in 0..self.slots() {
            if !donors.contains(&recipient) && !donors.is_empty() {
                let donor = donors[rng.random_range(0..donors.len())];
                self.state.members[recipient] = self.state.members[donor].clone();
                actions.push(Action::Copy { recipient, donor });
            }
            self.state.members[recipient].active = true;
        }
    }

    fn propose_restart_members(
        &mut self,
        data: &[TrainingRow],
        centre: &[f64],
        context: f64,
        time: f64,
        rng: &mut ChaCha8Rng,
    ) -> Result<()> {
        let mut pending = Vec::new();
        let random = rounded_count(self.config.random_params, self.slots());
        for slot in 0..self.slots() {
            let (params, theta, _) = if slot < random {
                self.uniform(rng)?
            } else {
                self.propose(data, centre, Query { context, time }, 0.4, &pending, rng)?
            };
            pending.push(theta.clone());
            let member = &mut self.state.members[slot];
            member.params = params;
            member.theta = theta;
            member.fitness = None;
            member.source = None;
        }
        Ok(())
    }

    fn random_weight_slots(&self, rng: &mut ChaCha8Rng) -> (Vec<usize>, usize) {
        let mut weights: Vec<usize> = (0..self.slots()).collect();
        let fresh = rounded_count(self.config.random_weights, self.slots());
        // Partial Fisher-Yates: exactly fresh unique slots, fixed draw order.
        for i in 0..fresh {
            let chosen = rng.random_range(i..weights.len());
            weights.swap(i, chosen);
        }
        (weights, fresh)
    }

    fn emit_reinitializations(&self, weights: &[usize], fresh: usize, actions: &mut Vec<Action>) {
        for slot in 0..self.slots() {
            let (shrink, perturb) = if weights[..fresh].contains(&slot) {
                (0.0, 1.0)
            } else {
                (self.config.shrink, self.config.perturb)
            };
            actions.push(Action::Reinit {
                slot,
                shrink,
                perturb,
            });
        }
    }

    fn finish_restart(&mut self, time: f64) -> Result<()> {
        self.state.restart = self
            .state
            .restart
            .checked_add(1)
            .ok_or_else(|| invalid("restart counter exhausted"))?;
        self.state.spans.push((time, time));
        self.state.rows.clear();
        self.state.failures = 0;
        self.state.tr_length = 0.4;
        self.state.successes = 0;
        self.state.tr_failures = 0;
        Ok(())
    }

    fn restart_data(&self) -> (Vec<TrainingRow>, Vec<f64>, f64) {
        let mut data = Vec::new();
        let mut centre = vec![0.5; self.config.axes.len()];
        let mut context = 0.0;
        let mut best = f64::NEG_INFINITY;
        let mut times: Vec<f64> = self.state.spans.iter().map(|s| s.1).collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        for (trial, source) in self.state.sources.iter().enumerate() {
            let Some(&(start_time, end)) = self.state.spans.get(source.restart as usize) else {
                continue;
            };
            let (Some(start), Some(reward)) = (source.start, source.best) else {
                continue;
            };
            let y = -(reward - start) / (end - start_time);
            if !y.is_finite() {
                continue;
            }
            let time = if times.len() > 1 {
                times
                    .iter()
                    .position(|&t| t.total_cmp(&end).is_eq())
                    .and_then(|i| i.checked_sub(1))
                    .map_or(0.0, |i| times[i])
            } else {
                end
            };
            data.push(TrainingRow {
                trial: u64::try_from(trial).unwrap_or(u64::MAX),
                time,
                theta: source.theta.clone(),
                context: -start,
                y,
            });
            if source.restart == self.state.restart && reward > best {
                best = reward;
                centre.clone_from(&source.theta);
                context = -start;
            }
        }
        data.sort_by(|a, b| a.time.total_cmp(&b.time));
        let excess = data.len().saturating_sub(self.config.history);
        data.drain(..excess);
        (data, centre, context)
    }

    fn uniform(&self, rng: &mut ChaCha8Rng) -> Result<(Assignment, Vec<f64>, bool)> {
        let theta: Vec<f64> = self
            .config
            .axes
            .iter()
            .map(|_| rng.random::<f64>())
            .collect();
        let params = decode(&self.config.axes, &theta, false)?;
        let theta = encode(&self.config.axes, &params)?;
        Ok((params, theta, false))
    }

    fn propose(
        &self,
        data: &[TrainingRow],
        centre: &[f64],
        query: Query,
        length: f64,
        pending: &[Vec<f64>],
        rng: &mut ChaCha8Rng,
    ) -> Result<(Assignment, Vec<f64>, bool)> {
        let Some(model) = ProposalModel::new(data, query.context, query.time, pending) else {
            return self.uniform(rng);
        };
        let mut best = None;
        let mut score = f64::NEG_INFINITY;
        for _ in 0..self.config.candidates {
            let theta: Vec<f64> = centre
                .iter()
                .map(|&u| {
                    (u * rng.random_range(0.8..1.2))
                        .clamp((u - length / 2.0).max(0.0), (u + length / 2.0).min(1.0))
                })
                .collect();
            let value = model.acquisition(&theta);
            if value.is_finite() && value > score {
                score = value;
                best = Some(theta);
            }
        }
        let Some(theta) = best else {
            return self.uniform(rng);
        };
        let params = decode(&self.config.axes, &theta, true)?;
        let snapped = encode(&self.config.axes, &params)?;
        Ok((params, snapped, true))
    }

    /// Serialize configuration and state as `atune.ipbt`, version 1.
    ///
    /// Take it before [`decide`](Self::decide) or after the host applied
    /// every action `decide` returned: the snapshot does not hold pending
    /// actions, so a restore cannot replay them.
    ///
    /// # Errors
    /// Returns `Error::Storage` if serialization fails.
    pub fn snapshot(&self) -> Result<StateBlob> {
        StateBlob::encode(
            "atune.ipbt",
            1,
            &SnapshotView {
                config: &self.config,
                state: &self.state,
            },
        )
    }

    /// Restore a snapshot with identical axes, seed, population and settings.
    /// Host learner/checkpoint restoration remains the host's responsibility.
    ///
    /// # Errors
    /// Returns `Error::Incompatible` for a wrong kind/version, and
    /// `Error::Storage` for a wrong configuration, malformed payload, or
    /// inconsistent state. Failure leaves this controller intact.
    pub fn restore(&mut self, blob: &StateBlob) -> Result<()> {
        blob.ensure_schema("atune.ipbt", 1, "ipbt snapshot")?;
        let snapshot: Snapshot = blob.decode()?;
        if snapshot.config != self.config {
            return Err(Error::Storage(
                "ipbt: snapshot configuration differs".into(),
            ));
        }
        self.validate_state(&snapshot.state)
            .map_err(|e| Error::Storage(format!("ipbt: {e}")))?;
        self.state = snapshot.state;
        Ok(())
    }

    fn validate_state(&self, state: &State) -> result::Result<(), String> {
        let fail = || "malformed snapshot state".to_owned();
        if !self.state_values_valid(state)
            || !Self::state_counters_valid(state)
            || !self.state_members_valid(state)
            || !Self::state_spans_valid(state)
            || !self.state_history_valid(state)
        {
            return Err(fail());
        }
        Ok(())
    }

    fn state_values_valid(&self, state: &State) -> bool {
        state.clock.is_finite()
            && (0.0..=self.config.budget).contains(&state.clock)
            && state.step.is_finite()
            && state.step > 0.0
            && (0.15..=1.0).contains(&state.tr_length)
            && state.successes < 3
            && state.tr_failures < 10
    }

    fn state_counters_valid(state: &State) -> bool {
        // `spans.len() == restart + 1`, written so a crafted
        // `restart = u32::MAX` cannot overflow a 32-bit `usize`.
        state.spans.len().checked_sub(1).map(u32::try_from) == Some(Ok(state.restart))
            && state.round != u64::MAX
            && state.next_trial != u64::MAX
            && u64::from(state.restart) <= state.round
    }

    fn state_members_valid(&self, state: &State) -> bool {
        if state.members.len() != self.slots() {
            return false;
        }
        let active = state.members.iter().filter(|m| m.active).count();
        if active
            != (if state.evaluate_start {
                self.slots()
            } else {
                self.members()
            })
        {
            return false;
        }
        state
            .members
            .iter()
            .all(|member| self.state_member_valid(state, member))
    }

    fn state_member_valid(&self, state: &State, member: &Member) -> bool {
        let Ok(theta) = encode(&self.config.axes, &member.params) else {
            return false;
        };
        theta == member.theta
            && member_values_valid(member)
            && member_source_valid(state, member)
            && member_reports_valid(state, member)
    }

    fn state_spans_valid(state: &State) -> bool {
        for (i, &(start, end)) in state.spans.iter().enumerate() {
            if !span_valid(start, end, state.clock)
                || !span_continues(state, i, start)
                || (i == 0 && start != 0.0)
            {
                return false;
            }
        }
        state
            .spans
            .last()
            .is_some_and(|span| span.1.total_cmp(&state.clock).is_eq())
    }

    fn state_history_valid(&self, state: &State) -> bool {
        state
            .sources
            .iter()
            .all(|source| source_valid(self, state, source))
            && state.rows.iter().all(|row| row_valid(self, state, row))
            && state
                .archives
                .iter()
                .all(|&(restart, fitness)| restart < state.restart && fitness.is_finite())
    }
}

fn member_values_valid(member: &Member) -> bool {
    member.fitness.is_none_or(f64::is_finite)
        && member
            .start
            .and_then(Report::fitness)
            .is_none_or(f64::is_finite)
        && member
            .final_report
            .and_then(Report::fitness)
            .is_none_or(f64::is_finite)
}

fn member_source_valid(state: &State, member: &Member) -> bool {
    member
        .source
        .is_none_or(|source| source < state.sources.len())
        && (state.evaluate_start || !member.active || member.source.is_some())
        && (state.evaluate_start
            || !member.active
            || member
                .source
                .is_none_or(|source| state.sources[source].restart == state.restart))
}

fn member_reports_valid(state: &State, member: &Member) -> bool {
    inactive_reports_valid(member)
        && start_report_valid(state, member)
        && final_report_valid(state, member)
        && trial_valid(state, member)
}

fn inactive_reports_valid(member: &Member) -> bool {
    member.active || (member.start.is_none() && member.final_report.is_none())
}

fn start_report_valid(state: &State, member: &Member) -> bool {
    state.evaluate_start || member.start.is_none()
}

fn final_report_valid(state: &State, member: &Member) -> bool {
    !state.evaluate_start || member.final_report.is_none() || member.start.is_some()
}

fn trial_valid(state: &State, member: &Member) -> bool {
    !member.active || state.evaluate_start || member.trial < state.next_trial
}

fn span_valid(start: f64, end: f64, clock: f64) -> bool {
    start.is_finite() && end.is_finite() && start <= end && end <= clock && start >= 0.0
}

fn span_continues(state: &State, index: usize, start: f64) -> bool {
    index == 0 || start.total_cmp(&state.spans[index - 1].1).is_eq()
}

fn source_valid(controller: &Ipbt, state: &State, source: &Source) -> bool {
    source.restart <= state.restart
        && theta_valid(controller, &source.theta)
        && source.start.is_none_or(f64::is_finite)
        && source.best.is_none_or(f64::is_finite)
}

fn theta_valid(controller: &Ipbt, theta: &[f64]) -> bool {
    theta.len() == controller.config.axes.len() && theta.iter().all(|u| (0.0..=1.0).contains(u))
}

fn row_valid(controller: &Ipbt, state: &State, row: &Row) -> bool {
    theta_valid(controller, &row.theta)
        && row.reward.is_finite()
        && row.time.is_finite()
        && row.time >= state.spans.last().map_or(0.0, |span| span.0)
        && row.time <= state.clock
        && row.trial < state.next_trial
        && row.source < state.sources.len()
        && state.sources[row.source].restart == state.restart
}

/// Configures IPBT; defaults are the authors' `config/algo/ipbt.yaml`.
#[derive(Debug, Clone)]
pub struct IpbtBuilder {
    space: SpaceSchema,
    config: Config,
}

impl IpbtBuilder {
    /// Seed for all Scheduler-stream draws (default 0).
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
    /// Fitness direction (default Maximize).
    #[must_use]
    pub const fn direction(mut self, direction: Direction) -> Self {
        self.config.direction = direction;
        self
    }
    /// Initial/restart population multiplier M (default 2, at least 1).
    #[must_use]
    pub const fn oversample(mut self, oversample: usize) -> Self {
        self.config.oversample = oversample;
        self
    }
    /// Both top and bottom quantiles, in (0, 0.5] (default 0.25).
    #[must_use]
    pub const fn quantile(mut self, quantile: f64) -> Self {
        self.config.quantile = quantile;
        self
    }
    /// Consecutive failed rounds required to restart (default 3, positive).
    #[must_use]
    pub const fn patience(mut self, patience: u32) -> Self {
        self.config.patience = patience;
        self
    }
    /// Slow-progress window, at least 2 (default 15).
    #[must_use]
    pub const fn slow_window(mut self, slow_window: usize) -> Self {
        self.config.slow_window = slow_window;
        self
    }
    /// Existing and fresh weight multipliers, each in [0, 1] (default (0.2, 0.1)).
    #[must_use]
    pub const fn shrink_perturb(mut self, pair: (f64, f64)) -> Self {
        self.config.shrink = pair.0;
        self.config.perturb = pair.1;
        self
    }
    /// Fraction of all oversampled slots with uniform restart parameters (default 0.5).
    #[must_use]
    pub const fn random_params_on_restart(mut self, fraction: f64) -> Self {
        self.config.random_params = fraction;
        self
    }
    /// Fraction of all oversampled slots with fresh restart weights (default 0.5).
    #[must_use]
    pub const fn random_weights_on_restart(mut self, fraction: f64) -> Self {
        self.config.random_weights = fraction;
        self
    }
    /// Restart interval multiplier, finite and at least 1 (default 2).
    #[must_use]
    pub const fn step_multiplier(mut self, multiplier: f64) -> Self {
        self.config.step_multiplier = multiplier;
        self
    }
    /// Latest improvement rows used per proposal, in 1..=1024 (default 100).
    #[must_use]
    pub const fn history(mut self, history: usize) -> Self {
        self.config.history = history;
        self
    }
    /// Multiplicative acquisition starts, in 1..=4096 (default 3).
    #[must_use]
    pub const fn candidates(mut self, candidates: usize) -> Self {
        self.config.candidates = candidates;
        self
    }

    /// Validate and allocate initially fresh oversampled slots with uniform parameters.
    ///
    /// # Errors
    /// `Error::InvalidSpace`, prefixed `ipbt:`, for invalid settings, empty or
    /// non-numeric spaces, more than 1024 total slots, or non-positive/non-finite
    /// budget/interval. Initial interval must not exceed budget.
    pub fn build(mut self) -> Result<Ipbt> {
        self.validate_population_size()?;
        self.validate_budget()?;
        self.validate_settings()?;
        self.config.axes = self.validated_axes()?;

        let count = self.config.members * self.config.oversample;
        let step = self.config.initial_step;
        let mut controller = Ipbt {
            config: self.config,
            state: State {
                members: Vec::new(),
                rows: Vec::new(),
                sources: Vec::new(),
                spans: vec![(0.0, 0.0)],
                archives: Vec::new(),
                clock: 0.0,
                step,
                evaluate_start: true,
                divided: false,
                round: 0,
                restart: 0,
                next_trial: 0,
                failures: 0,
                patience_disabled: false,
                tr_length: 0.4,
                successes: 0,
                tr_failures: 0,
            },
        };
        controller.adjust_step(false);
        if controller.state.step <= 0.0 {
            return Err(invalid("oversampled step is unrepresentable"));
        }
        let mut rng =
            seed::rng_from_seed(seed::seed_for(controller.config.seed, 0, Stream::Scheduler));
        for _ in 0..count {
            let (params, theta, _) = controller.uniform(&mut rng)?;
            controller.state.members.push(Member {
                params,
                theta,
                active: true,
                trial: 0,
                source: None,
                fitness: None,
                start: None,
                final_report: None,
            });
        }
        Ok(controller)
    }

    fn validate_population_size(&self) -> Result<()> {
        let c = &self.config;
        if c.members == 0
            || c.oversample == 0
            || c.members.checked_mul(c.oversample).is_none_or(|n| n > 1024)
        {
            return Err(invalid(
                "members and oversample must be positive, total slots at most 1024",
            ));
        }
        Ok(())
    }

    fn validate_budget(&self) -> Result<()> {
        let c = &self.config;
        if !c.budget.is_finite()
            || c.budget <= 0.0
            || !c.initial_step.is_finite()
            || c.initial_step <= 0.0
            || c.initial_step > c.budget
        {
            return Err(invalid(
                "budget and step must be finite and positive, step <= budget",
            ));
        }
        Ok(())
    }

    fn validate_settings(&self) -> Result<()> {
        if !self.valid_patience_settings()
            || !self.valid_restart_fractions()
            || !self.valid_proposal_settings()
        {
            return Err(invalid(
                "invalid quantile, patience, window, fraction, weight multiplier, interval multiplier, history or candidates",
            ));
        }
        Ok(())
    }

    fn valid_patience_settings(&self) -> bool {
        let c = &self.config;
        c.quantile > 0.0 && c.quantile <= 0.5 && c.patience > 0 && c.slow_window >= 2
    }

    fn valid_restart_fractions(&self) -> bool {
        [
            self.config.shrink,
            self.config.perturb,
            self.config.random_params,
            self.config.random_weights,
        ]
        .iter()
        .all(|value| (0.0..=1.0).contains(value))
    }

    fn valid_proposal_settings(&self) -> bool {
        self.config.step_multiplier.is_finite()
            && self.config.step_multiplier >= 1.0
            && (1..=1024).contains(&self.config.history)
            && (1..=4096).contains(&self.config.candidates)
    }

    fn validated_axes(&self) -> Result<Vec<(String, Distribution)>> {
        if self.space.is_empty() {
            return Err(invalid("space has no axes"));
        }
        let mut axes = Vec::with_capacity(self.space.len());
        for spec in &self.space {
            if !matches!(
                spec.distribution(),
                Distribution::Float { .. } | Distribution::Int { .. }
            ) {
                return Err(invalid(format!(
                    "axis `{}` must be Float or Int",
                    spec.name()
                )));
            }
            spec.distribution().validate().map_err(invalid)?;
            axes.push((spec.name().to_owned(), spec.distribution().clone()));
        }
        Ok(axes)
    }
}

fn rounded_count(fraction: f64, n: usize) -> usize {
    // n <= 1024, fraction in [0,1]; conversion is bounded and non-negative.
    let count = (fraction * linalg::count_as_f64(n)).round_ties_even();
    (0..=n)
        .find(|&i| linalg::count_as_f64(i).total_cmp(&count).is_eq())
        .unwrap_or(n)
}

fn encode(axes: &[(String, Distribution)], params: &Assignment) -> Result<Vec<f64>> {
    if params.len() != axes.len() {
        return Err(invalid("assignment does not match axes"));
    }
    axes.iter()
        .map(|(name, dist)| {
            let value = params.get(name).ok_or_else(|| invalid("missing axis"))?;
            let u = dist.to_unit(value).map_err(invalid)?;
            if let Distribution::Int {
                low,
                high,
                log: false,
                ..
            } = dist
            {
                // Wider integer bounds are safe in f64 for modelling; exact host
                // values remain in Assignment and decoding goes through Distribution.
                let span = integer_span(*low, *high);
                Ok((u * span + 0.5) / (span + 1.0))
            } else {
                Ok(u)
            }
        })
        .collect()
}

fn integer_span(low: i64, high: i64) -> f64 {
    // Only a model coordinate: precision loss cannot alter stored assignments.
    #[expect(
        clippy::cast_precision_loss,
        reason = "model coordinates are floating point; host integers remain exact"
    )]
    let span = (i128::from(high) - i128::from(low)) as f64;
    span
}

fn decode(axes: &[(String, Distribution)], theta: &[f64], half_cell: bool) -> Result<Assignment> {
    let mut params = Assignment::new();
    for ((name, dist), &u) in axes.iter().zip(theta) {
        let unit = if half_cell
            && let Distribution::Int {
                low,
                high,
                log: false,
                ..
            } = dist
        {
            let span = integer_span(*low, *high);
            if span > 0.0 {
                ((u * (span + 1.0) - 0.5) / span).clamp(0.0, 1.0)
            } else {
                0.5
            }
        } else {
            u
        };
        params.insert(name.clone(), dist.from_unit(unit).map_err(invalid)?);
    }
    Ok(params)
}

#[derive(Debug, Clone)]
pub(super) struct TrainingRow {
    pub(super) trial: u64,
    pub(super) time: f64,
    pub(super) theta: Vec<f64>,
    pub(super) context: f64,
    pub(super) y: f64,
}

fn sample_standardize(values: &[f64]) -> Vec<f64> {
    let magnitude = values
        .iter()
        .map(|v| v.abs())
        .fold(0.0, f64::max)
        .max(f64::MIN_POSITIVE);
    let scaled: Vec<f64> = values.iter().map(|v| v / magnitude).collect();
    let mean = scaled.iter().sum::<f64>() / linalg::count_as_f64(values.len());
    let std = (scaled.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
        / linalg::count_as_f64(values.len() - 1))
    .sqrt();
    if std == 0.0 {
        return vec![0.0; values.len()];
    }
    scaled.iter().map(|v| (v - mean) / std).collect()
}

fn improvement_means(values: &[f64]) -> Option<(f64, f64)> {
    if values.len() < 2 {
        return None;
    }
    if values.iter().all(|v| v.total_cmp(&values[0]).is_eq()) {
        return Some((values[0], values[0]));
    }
    let n = values.len();
    let x: Vec<f64> = (0..n)
        .map(|i| linalg::count_as_f64(i) / linalg::count_as_f64(n - 1))
        .collect();
    let mut best = None;
    let mut best_lml = f64::NEG_INFINITY;
    for length in [0.05, 0.1, 0.2, 0.4, 0.8] {
        for signal in [0.5, 1.0, 2.0] {
            for noise in [1e-6, 0.01, 0.1] {
                let matrix: Vec<f64> = x
                    .iter()
                    .enumerate()
                    .flat_map(|(i, a)| {
                        x.iter().enumerate().map(move |(j, b)| {
                            gp::matern52((a - b).abs(), length, signal)
                                + if i == j { noise } else { 0.0 }
                        })
                    })
                    .collect();
                let Some(chol) = Cholesky::factor(&matrix, n, 0.0) else {
                    continue;
                };
                let inverse_y = chol.solve(values);
                let inverse_one = chol.solve(&vec![1.0; n]);
                let mean = inverse_y.iter().sum::<f64>() / inverse_one.iter().sum::<f64>();
                let residual: Vec<f64> = values.iter().map(|v| v - mean).collect();
                let alpha = chol.solve(&residual);
                let quad: f64 = residual.iter().zip(&alpha).map(|(a, b)| a * b).sum();
                let lml =
                    -0.5 * quad - 0.5 * chol.log_det() - linalg::count_as_f64(n) * HALF_LN_2PI;
                if lml > best_lml {
                    best_lml = lml;
                    let predict = |query: f64| {
                        mean + x
                            .iter()
                            .zip(&alpha)
                            .map(|(xi, ai)| gp::matern52((query - xi).abs(), length, signal) * ai)
                            .sum::<f64>()
                    };
                    best = Some((predict(x[n - 2]), predict(x[n - 1])));
                }
            }
        }
    }
    best
}

#[cfg(test)]
#[path = "../ipbt_tests.rs"]
mod tests;

#[cfg(test)]
mod restore_and_builder_tests {
    use super::*;
    use atune_core::space::ParamSpec;

    fn controller() -> Ipbt {
        let axes = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        Ipbt::builder(axes, 2, 100.0, 1.0)
            .oversample(1)
            .patience(1)
            .build()
            .unwrap()
    }

    fn complete_round(controller: &mut Ipbt, fitness: f64) {
        for slot in controller.active() {
            let round = controller.round().unwrap();
            if round.evaluate_start {
                controller.report_start(slot, fitness).unwrap();
            }
            controller
                .report(slot, fitness, Feasibility::Feasible)
                .unwrap();
        }
        controller.decide().unwrap();
    }

    fn rejects_snapshot(controller: &mut Ipbt, mutate: impl FnOnce(&mut Snapshot)) {
        let original = controller.snapshot().unwrap();
        let mut snapshot: Snapshot = original.decode().unwrap();
        mutate(&mut snapshot);
        let malformed = StateBlob::encode("atune.ipbt", 1, &snapshot).unwrap();
        assert!(controller.restore(&malformed).is_err());
        assert_eq!(controller.snapshot().unwrap(), original);
    }

    #[test]
    fn rows_are_labeled_by_the_restart_that_created_them() {
        let axes = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let mut controller = Ipbt::builder(axes, 2, 100.0, 1.0)
            .oversample(1)
            .patience(3)
            .build()
            .unwrap();
        complete_round(&mut controller, 1.0);
        let initial_start_rows: Vec<&Row> = controller
            .state
            .rows
            .iter()
            .filter(|row| row.time.total_cmp(&controller.state.spans[0].0).is_eq())
            .collect();
        assert_ne!(initial_start_rows.len(), 0);
        assert!(initial_start_rows.iter().all(|row| !row.bo));
        for _ in 0..4 {
            complete_round(&mut controller, 1.0);
            if controller.restarts() > 0 {
                break;
            }
        }
        assert_eq!(controller.restarts(), 1);
        complete_round(&mut controller, 1.0);
        let restarted_start_rows: Vec<&Row> = controller
            .state
            .rows
            .iter()
            .filter(|row| row.time.total_cmp(&controller.state.spans[1].0).is_eq())
            .collect();
        assert_ne!(restarted_start_rows.len(), 0);
        assert!(restarted_start_rows.iter().all(|row| row.bo));
        for row in &controller.state.rows {
            let restart = controller.state.sources[row.source].restart;
            if row
                .time
                .total_cmp(&controller.state.spans[restart as usize].0)
                .is_eq()
            {
                assert_eq!(row.bo, restart != 0);
            }
        }
    }

    #[test]
    fn member_validation_rejects_non_finite_start_and_final_reports() {
        let mut member = controller().state.members[0].clone();
        assert!(member_values_valid(&member));
        member.start = Some(Report::Valid(f64::NAN));
        assert!(!member_values_valid(&member));
        member.start = Some(Report::Valid(1.0));
        member.final_report = Some(Report::Valid(f64::INFINITY));
        assert!(!member_values_valid(&member));
    }

    #[test]
    fn restore_rejects_active_members_pointing_at_prior_restart_sources() {
        let mut controller = controller();
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        assert_eq!(controller.restarts(), 1);
        complete_round(&mut controller, 1.0);
        assert!(!controller.state.evaluate_start);
        assert!(controller.state.sources[0].restart < controller.restarts());
        rejects_snapshot(&mut controller, |snapshot| {
            let member = snapshot
                .state
                .members
                .iter_mut()
                .find(|member| member.active)
                .unwrap();
            member.source = Some(0);
        });
    }

    #[test]
    fn restore_rejects_each_invalid_span_boundary_and_discontinuity() {
        let mut controller = controller();
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        assert!(controller.state.spans.len() >= 2);

        rejects_snapshot(&mut controller, |snapshot| {
            let clock = snapshot.state.clock;
            snapshot.state.spans.last_mut().unwrap().0 = clock + 1.0;
        });
        rejects_snapshot(&mut controller, |snapshot| {
            let clock = snapshot.state.clock;
            snapshot.state.spans.last_mut().unwrap().1 = clock + 1.0;
        });
        rejects_snapshot(&mut controller, |snapshot| {
            snapshot.state.spans.last_mut().unwrap().0 = -1.0;
        });
        rejects_snapshot(&mut controller, |snapshot| {
            let previous_end = snapshot.state.spans[0].1;
            snapshot.state.spans[1].0 = previous_end + 0.25;
        });
    }

    #[test]
    fn span_predicates_check_each_boundary_and_join() {
        assert!(span_valid(0.0, 1.0, 1.0));
        assert!(!span_valid(f64::NAN, 1.0, 1.0));
        assert!(!span_valid(0.0, f64::INFINITY, 1.0));
        assert!(!span_valid(2.0, 1.0, 1.0));
        assert!(!span_valid(0.0, 2.0, 1.0));
        assert!(!span_valid(-1.0, 1.0, 1.0));

        let mut controller = controller();
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        assert!(span_continues(
            &controller.state,
            1,
            controller.state.spans[0].1
        ));
        assert!(!span_continues(
            &controller.state,
            1,
            controller.state.spans[0].1 + 0.25
        ));
        let mut broken = controller.state.clone();
        broken.spans[1].0 += 0.25;
        assert!(!Ipbt::state_spans_valid(&broken));
    }

    #[test]
    fn builder_rejects_zero_budget_and_invalid_patience_settings() {
        let axes = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        for builder in [
            Ipbt::builder(axes.clone(), 2, 0.0, 1.0),
            Ipbt::builder(axes.clone(), 2, 1.0, 1.0).quantile(0.0),
            Ipbt::builder(axes.clone(), 2, 1.0, 1.0).quantile(0.5 + f64::EPSILON),
            Ipbt::builder(axes.clone(), 2, 1.0, 1.0).patience(0),
            Ipbt::builder(axes, 2, 1.0, 1.0).slow_window(1),
        ] {
            assert!(matches!(builder.build(), Err(Error::InvalidSpace(_))));
        }
    }

    fn axes() -> SpaceSchema {
        SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap()
    }

    #[test]
    fn restore_rejects_a_span_that_breaks_its_join() {
        let mut state = controller().state;
        state.clock = 1.0;
        state.spans = vec![(0.0, 0.0), (0.5, 1.0)];
        assert!(!Ipbt::state_spans_valid(&state));
    }

    #[test]
    fn restore_accepts_active_members_sourced_from_the_live_restart() {
        let mut initial = controller();
        let initial_snapshot = initial.snapshot().unwrap();
        initial
            .restore(&initial_snapshot)
            .expect("initial snapshot is valid");

        let mut controller = controller();
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        assert_eq!(controller.restarts(), 1);
        assert!(!controller.state.evaluate_start);

        let snapshot = controller.snapshot().unwrap();
        let mut restored = controller.clone();
        restored
            .restore(&snapshot)
            .expect("live restart snapshot is valid");
    }

    #[test]
    fn restore_accepts_prior_source_during_restart_start_evaluation() {
        let mut controller = controller();
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        assert_eq!(controller.restarts(), 1);
        assert!(controller.state.evaluate_start);

        let original = controller.snapshot().unwrap();
        let mut snapshot: Snapshot = original.decode().unwrap();
        snapshot.state.members[0].source = Some(0);
        let blob = StateBlob::encode("atune.ipbt", 1, &snapshot).unwrap();

        controller
            .restore(&blob)
            .expect("prior source is valid during restart start evaluation");
    }

    #[test]
    fn restore_accepts_retired_members_without_sources() {
        let mut controller = Ipbt::builder(axes(), 2, 100.0, 1.0)
            .oversample(2)
            .build()
            .unwrap();
        complete_round(&mut controller, 1.0);
        assert!(!controller.state.evaluate_start);
        assert!(
            controller
                .state
                .members
                .iter()
                .any(|member| !member.active && member.source.is_none())
        );

        let snapshot = controller.snapshot().unwrap();
        controller
            .restore(&snapshot)
            .expect("retired member snapshot is valid");
    }

    #[test]
    fn a_nonempty_restart_span_continues_at_the_previous_end() {
        let mut controller = controller();
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        complete_round(&mut controller, 1.0);
        let state = &controller.state;
        assert!(state.spans[1].1 > state.spans[1].0);
        assert!(span_continues(state, 1, state.spans[0].1));
    }

    #[test]
    fn zero_budget_is_invalid_even_when_the_initial_step_is_zero() {
        let builder = Ipbt::builder(axes(), 2, 0.0, 0.0).oversample(1);
        assert!(matches!(builder.build(), Err(Error::InvalidSpace(_))));
    }

    #[test]
    fn non_finite_budget_is_invalid() {
        let builder = Ipbt::builder(axes(), 2, f64::NAN, 1.0).oversample(1);
        assert!(matches!(builder.build(), Err(Error::InvalidSpace(_))));
    }

    #[test]
    fn maximum_quantile_is_valid() {
        Ipbt::builder(axes(), 2, 1.0, 1.0)
            .oversample(1)
            .quantile(0.5)
            .build()
            .expect("maximum quantile is valid");
        Ipbt::builder(axes(), 2, 1.0, 1.0)
            .oversample(1)
            .slow_window(2)
            .build()
            .expect("minimum slow window is valid");
    }
}
