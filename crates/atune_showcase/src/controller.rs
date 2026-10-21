//! The demo's run controller: one seeded study, advanced one trial at a time.
//!
//! The controller owns all mutable optimizer state. A frame calls
//! [`Controller::tick`], which runs at most one `ask`/evaluate/`tell`
//! transaction and returns; the page then refreshes its read-only views from
//! the controller's accessors and latest [`StudySnapshot`]. Pausing therefore
//! always lands between transactions, and nothing here needs a window, a
//! clock, or a browser, so host tests drive the exact sequence the browser
//! build replays.
//!
//! Every sampler and scheduler the facade ships is offered. Without a
//! scheduler a trial is one exact evaluation of the problem; for cart-pole that
//! evaluation is itself a full training run of [`crate::cartpole`]. With a
//! scheduler, or with DEHB, a trial reports after every step: a test function
//! from the simulated training curve of [`crate::training`], cart-pole from
//! its real training epochs, with the policy's state as its checkpoint. The
//! scheduler's answer is executed through the public ask/tell API. A prune becomes `tell_pruned`, a pause becomes
//! `tell_paused`, a fork materializes at `tell`, and `ask` hands back paused
//! trials, so one transaction may also be a fork child or a resumed trial.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use atune::prelude::{Error, Outcome, ParamValue, Study, TrialCtx};
use atune::sampler::{Cmaes, Dehb};
use atune::space::SpaceSchema;
use atune_core::study::StudySnapshot;

use crate::cartpole::{self, Learner};

mod config;
mod sampler;
mod scheduler;

pub use config::{
    DEFAULT_BUDGET, DEFAULT_SEED, MAX_GRID_SIDE, MIN_BUDGET, RunConfig, clamp_budget,
};
pub use sampler::{NSGA2_POPULATION, SamplerChoice};
pub use scheduler::{POPULATION_INTERVAL, REDUCTION_FACTOR, SchedulerChoice};

use crate::problem::Problem;
use crate::training::{self, STEPS};

/// Why a run is paused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseReason {
    /// The user pressed Pause (or stepped manually).
    User,
    /// The page was hidden; the run waits for an explicit Resume.
    Hidden,
}

/// Where a run is in its lifecycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// Created, no trial run yet.
    Ready,
    /// Advancing one trial per tick.
    Running,
    /// Stopped between transactions.
    Paused(PauseReason),
    /// The trial budget is spent.
    Done,
    /// A suggestion, evaluation, or study write failed; the run stopped.
    Failed(String),
}

impl Status {
    /// A short, stable identifier (`ready`, `running`, `paused`, `done`,
    /// `failed`).
    #[must_use]
    pub const fn slug(&self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Running => "running",
            Self::Paused(_) => "paused",
            Self::Done => "done",
            Self::Failed(_) => "failed",
        }
    }
}

/// How one transaction ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialOutcome {
    /// Told complete with its value.
    Complete,
    /// Pruned by the scheduler after reporting `step`.
    Pruned {
        /// The last step reported.
        step: u64,
    },
    /// Paused by the scheduler after reporting `step`; `ask` may resume it.
    Paused {
        /// The last step reported.
        step: u64,
    },
}

/// Where one transaction's trial came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialOrigin {
    /// A new trial the sampler proposed.
    Fresh,
    /// A PBT or PB2 child of trial `parent`, continuing from its checkpoint.
    Fork {
        /// The parent's trial number.
        parent: u64,
    },
    /// A paused trial woken from its own checkpoint.
    Resume,
}

/// One transaction as the demo shows it: a trial run, or a paused trial's
/// resumed remainder.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialRecord {
    /// The per-study trial number (from 0).
    pub number: u64,
    /// The per-trial sampler seed derived from the study seed and number.
    pub sampler_seed: u64,
    /// Parameter values, in [`Problem::bounds`] order.
    pub params: Vec<f64>,
    /// The objective value: the told value of a completed trial, else its last
    /// report.
    pub value: f64,
    /// CARBS's declared cost, the second objective.
    pub cost: Option<f64>,
    /// The lowest completed value up to and including this transaction.
    pub best_so_far: Option<f64>,
    /// How the transaction ended.
    pub outcome: TrialOutcome,
    /// Where its trial came from.
    pub origin: TrialOrigin,
    /// For cart-pole, the trained policy's weights when the transaction
    /// ended.
    pub policy: Option<[f64; cartpole::WEIGHTS]>,
}

impl TrialRecord {
    /// The outcome as the trial table words it.
    #[must_use]
    pub fn outcome_text(&self) -> String {
        let ended = match self.outcome {
            TrialOutcome::Complete => "complete".to_owned(),
            TrialOutcome::Pruned { step } => format!("pruned at step {step}"),
            TrialOutcome::Paused { step } => format!("paused at step {step}"),
        };
        match self.origin {
            TrialOrigin::Fresh => ended,
            TrialOrigin::Fork { parent } => format!("fork of {parent}, {ended}"),
            TrialOrigin::Resume => format!("resumed, {ended}"),
        }
    }
}

/// The training segment a paused trial resumes into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Segment {
    /// The step its loss converges at.
    horizon: u64,
    /// The step it stops at (a DEHB fidelity may stop short of the horizon).
    end: u64,
}

/// CMA-ES's search distribution in unit-square coordinates (`(0, 0)` is the
/// box's bottom-left corner): its next samples are drawn from
/// `N(mean, covariance)`, where `covariance` is `σ²·C`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchDistribution {
    /// The distribution mean.
    pub mean: [f64; 2],
    /// `σ²·C`, symmetric.
    pub covariance: [[f64; 2]; 2],
    /// Completed CMA-ES generations.
    pub generation: u64,
}

/// Drives one seeded study a transaction at a time.
#[derive(Debug)]
pub struct Controller {
    config: RunConfig,
    evaluate: fn(&Problem, &[f64]) -> f64,
    study: Study,
    space: SpaceSchema,
    dehb: Option<Arc<Dehb>>,
    cmaes: Option<Arc<Cmaes>>,
    snapshot: Option<StudySnapshot>,
    status: Status,
    records: Vec<TrialRecord>,
    best: Option<usize>,
    created: BTreeSet<u64>,
    paused: BTreeMap<u64, Segment>,
    generation: u64,
    revision: u64,
}

impl Controller {
    /// Creates a ready run.
    ///
    /// # Errors
    ///
    /// The study could not be created (an invalid space or budget).
    pub fn new(config: RunConfig) -> atune::Result<Self> {
        let built = config::new_study(&config)?;
        Ok(Self {
            config,
            evaluate: Problem::evaluate,
            study: built.study,
            space: built.space,
            dehb: built.dehb,
            cmaes: built.cmaes,
            snapshot: None,
            status: Status::Ready,
            records: Vec::new(),
            best: None,
            created: BTreeSet::new(),
            paused: BTreeMap::new(),
            generation: 0,
            revision: 0,
        })
    }

    /// The run configuration.
    #[must_use]
    pub const fn config(&self) -> &RunConfig {
        &self.config
    }

    /// The lifecycle state.
    #[must_use]
    pub const fn status(&self) -> &Status {
        &self.status
    }

    /// Completed transactions, in the order they ran.
    #[must_use]
    pub fn records(&self) -> &[TrialRecord] {
        &self.records
    }

    /// The completed trial with the lowest value so far (the first one on a
    /// tie).
    #[must_use]
    pub fn best(&self) -> Option<&TrialRecord> {
        let index = self.best?;
        self.records.get(index)
    }

    /// How many distinct trials the run has created (forks included, resumes
    /// not): the count the budget limits.
    #[must_use]
    pub fn trials_created(&self) -> u64 {
        self.created.len() as u64
    }

    /// The study's latest snapshot, refreshed after every transaction.
    #[must_use]
    pub const fn snapshot(&self) -> Option<&StudySnapshot> {
        self.snapshot.as_ref()
    }

    /// The declared search space, in [`Problem::bounds`] order.
    #[must_use]
    pub const fn space(&self) -> &SpaceSchema {
        &self.space
    }

    /// CMA-ES's current search distribution, when CMA-ES is the sampler and
    /// has drawn its first sample.
    #[must_use]
    pub fn cmaes_distribution(&self) -> Option<SearchDistribution> {
        let cmaes = self.cmaes.as_ref()?;
        let sigma = cmaes.sigma()?;
        match (cmaes.mean()?.as_slice(), cmaes.covariance()?.as_slice()) {
            ([mx, my], [row_x, row_y]) => match (row_x.as_slice(), row_y.as_slice()) {
                ([xx, xy], [_, yy]) => Some(SearchDistribution {
                    mean: [*mx, *my],
                    covariance: [
                        [xx * sigma * sigma, xy * sigma * sigma],
                        [xy * sigma * sigma, yy * sigma * sigma],
                    ],
                    generation: cmaes.generation(),
                }),
                _ => None,
            },
            _ => None,
        }
    }

    /// Increments on every reset or configuration change. Callbacks scheduled
    /// for an older generation are stale and must not act.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Increments on every observable change, so views refresh only when
    /// something changed.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether the run can still complete trials.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self.status, Status::Done | Status::Failed(_))
    }

    /// Starts a ready run, or resumes a paused one. Returns whether the state
    /// changed.
    pub fn start(&mut self) -> bool {
        match self.status {
            Status::Ready | Status::Paused(_) => self.set_status(Status::Running),
            _ => false,
        }
    }

    /// Pauses a running run. A [`PauseReason::Hidden`] pause still needs an
    /// explicit [`Self::start`] to continue. Returns whether the state changed.
    pub fn pause(&mut self, reason: PauseReason) -> bool {
        match self.status {
            Status::Running => self.set_status(Status::Paused(reason)),
            _ => false,
        }
    }

    /// Runs one transaction if the run is [`Status::Running`]. Returns whether
    /// a trial ran.
    pub fn tick(&mut self) -> bool {
        self.status == Status::Running && self.transact()
    }

    /// Runs exactly one transaction from a ready or paused run and leaves it
    /// paused. Returns whether a trial ran.
    pub fn step(&mut self) -> bool {
        if !matches!(self.status, Status::Ready | Status::Paused(_)) {
            return false;
        }
        self.set_status(Status::Paused(PauseReason::User));
        self.transact()
    }

    /// Discards the run and creates a fresh study with the same configuration.
    ///
    /// # Errors
    ///
    /// The study could not be created.
    pub fn reset(&mut self) -> atune::Result<()> {
        self.apply(self.config.clone())
    }

    /// Replaces the whole configuration and resets.
    ///
    /// # Errors
    ///
    /// The study could not be created; the controller keeps its previous
    /// configuration and run.
    pub fn apply(&mut self, config: RunConfig) -> atune::Result<()> {
        let built = config::new_study(&config)?;
        self.config = config;
        self.study = built.study;
        self.space = built.space;
        self.dehb = built.dehb;
        self.cmaes = built.cmaes;
        self.snapshot = None;
        self.records.clear();
        self.best = None;
        self.created.clear();
        self.paused.clear();
        self.status = Status::Ready;
        self.generation += 1;
        self.revision += 1;
        Ok(())
    }

    /// Switches the function, sampler and scheduler, and resets.
    ///
    /// # Errors
    ///
    /// The study could not be created.
    pub fn reconfigure(
        &mut self,
        problem: Problem,
        sampler: SamplerChoice,
        scheduler: SchedulerChoice,
    ) -> atune::Result<()> {
        self.apply(RunConfig {
            problem,
            sampler,
            scheduler,
            ..self.config.clone()
        })
    }

    /// Switches sampler and resets.
    ///
    /// # Errors
    ///
    /// The study could not be created.
    pub fn select_sampler(&mut self, sampler: SamplerChoice) -> atune::Result<()> {
        self.reconfigure(self.config.problem.clone(), sampler, self.config.scheduler)
    }

    /// FNV-1a over every transaction's number, sampler seed, parameter bits,
    /// and value bits — a compact fingerprint of the exact sequence, so a
    /// browser build can be compared against a host run. A CARBS trial also
    /// feeds its cost, and a transaction that is not a fresh, completed trial
    /// its outcome and origin, so an unscheduled single-objective run keeps the
    /// same digest as before.
    #[must_use]
    pub fn sequence_digest(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut feed = |word: u64| {
            for byte in word.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for record in &self.records {
            feed(record.number);
            feed(record.sampler_seed);
            for param in &record.params {
                feed(param.to_bits());
            }
            feed(record.value.to_bits());
            if let Some(cost) = record.cost {
                feed(cost.to_bits());
            }
            match record.outcome {
                TrialOutcome::Complete => {}
                TrialOutcome::Pruned { step } => {
                    feed(1);
                    feed(step);
                }
                TrialOutcome::Paused { step } => {
                    feed(2);
                    feed(step);
                }
            }
            match record.origin {
                TrialOrigin::Fresh => {}
                TrialOrigin::Fork { parent } => {
                    feed(3);
                    feed(parent);
                }
                TrialOrigin::Resume => feed(4),
            }
        }
        hash
    }

    fn set_status(&mut self, status: Status) -> bool {
        if self.status == status {
            return false;
        }
        self.status = status;
        self.revision += 1;
        true
    }

    fn fail(&mut self, message: String) -> bool {
        self.set_status(Status::Failed(message));
        false
    }

    /// Whether no further `ask` can produce work: the budget is spent and no
    /// paused trial is left to resume.
    fn exhausted(&self) -> bool {
        self.trials_created() >= self.config.budget && self.paused.is_empty()
    }

    fn transact(&mut self) -> bool {
        if self.exhausted() {
            self.set_status(Status::Done);
            return false;
        }
        let ctx = match self.study.ask() {
            Ok(Some(ctx)) => ctx,
            // An exhaustive sampler that has handed out every point ends the
            // run as normally as a spent budget.
            Ok(None) | Err(Error::SpaceExhausted) => {
                self.set_status(Status::Done);
                return false;
            }
            Err(error) => return self.fail(format!("asking for a trial failed: {error}")),
        };
        let trial = Self::run_trial(
            &self.study,
            &self.config,
            self.evaluate,
            self.dehb.as_deref(),
            &mut self.paused,
            ctx,
        );
        let mut record = match trial {
            Ok(record) => record,
            Err(message) => return self.fail(message),
        };
        let snapshot = match self.study.snapshot() {
            Ok(snapshot) => snapshot,
            Err(error) => return self.fail(format!("reading the study failed: {error}")),
        };
        if let Some(parent) = fork_parent(&snapshot, record.number) {
            record.origin = TrialOrigin::Fork { parent };
        }
        let complete = record.outcome == TrialOutcome::Complete;
        if complete && self.best().is_none_or(|best| record.value < best.value) {
            record.best_so_far = Some(record.value);
            self.best = Some(self.records.len());
        } else {
            record.best_so_far = self.best().map(|best| best.value);
        }
        self.created.insert(record.number);
        self.records.push(record);
        self.snapshot = Some(snapshot);
        self.revision += 1;
        if self.exhausted() {
            self.set_status(Status::Done);
        }
        true
    }

    /// Suggests, evaluates, trains if the run schedules, and tells. A failure
    /// after `ask` is told as a failed trial before it is reported, so the
    /// study records why the run stopped.
    #[expect(
        clippy::too_many_lines,
        reason = "one transaction, read top to bottom; each exit tells the study"
    )]
    fn run_trial(
        study: &Study,
        config: &RunConfig,
        evaluate: fn(&Problem, &[f64]) -> f64,
        dehb: Option<&Dehb>,
        paused: &mut BTreeMap<u64, Segment>,
        mut ctx: TrialCtx<'_>,
    ) -> Result<TrialRecord, String> {
        let problem = &config.problem;
        let meta = *ctx.meta();
        let number = meta.number.get();
        let params = match suggest_point(&mut ctx, problem) {
            Ok(params) => params,
            Err(message) => {
                let _ = study.tell_failed(ctx, &message);
                return Err(message);
            }
        };
        let resumed = paused.remove(&number);
        let origin = if resumed.is_some() {
            TrialOrigin::Resume
        } else {
            TrialOrigin::Fresh
        };
        // A test function is evaluated once up front: its value is the
        // simulated curve's target. Cart-pole's value comes from training.
        let mut trainer = if problem.is_learner() {
            let [x, y] = params[..] else {
                let message = format!("CartPole needs two parameters, got {params:?}");
                let _ = study.tell_failed(ctx, &message);
                return Err(message);
            };
            Trainer::Policy {
                learner: Learner::new(),
                hyper: cartpole::Hyper::at(x, y),
            }
        } else {
            let value = evaluate(problem, &params);
            if !value.is_finite() {
                let message = format!("the objective returned a non-finite value ({value})");
                let _ = study.tell_failed(ctx, &message);
                return Err(message);
            }
            Trainer::Simulated {
                value,
                start_loss: fresh_loss(problem, value),
                start: 0,
            }
        };
        let cost = config.sampler.has_cost().then(|| cost_at(problem, &params));
        let objective_count = 1 + usize::from(cost.is_some());
        let mut objective_values = [0.0; 2];
        if let Some(cost) = cost {
            objective_values[1] = cost;
        }
        let mut record = TrialRecord {
            number,
            sampler_seed: meta.sampler_seed,
            params,
            value: f64::NAN,
            cost,
            best_so_far: None,
            outcome: TrialOutcome::Complete,
            origin,
            policy: None,
        };
        if !config.trains() {
            let value = match &mut trainer {
                Trainer::Simulated { value, .. } => *value,
                Trainer::Policy { learner, hyper } => {
                    for _ in 0..STEPS {
                        let _ = learner.train_epoch(*hyper);
                    }
                    record.policy = Some(learner.weights);
                    learner.value()
                }
            };
            record.value = value;
            objective_values[0] = value;
            study
                .tell(
                    ctx,
                    Outcome::from(objective_values[..objective_count].to_vec()),
                )
                .map_err(|error| format!("recording the trial failed: {error}"))?;
            return Ok(record);
        }

        let fidelity = dehb
            .and_then(|dehb| dehb.target_fidelity(number))
            .unwrap_or(STEPS);
        let restored =
            if let (Some(text), Some(step)) = (ctx.parent_checkpoint(), ctx.parent_step()) {
                if trainer.restore(text, step).is_none() {
                    let message = format!("trial {number} has an unreadable checkpoint");
                    let _ = study.tell_failed(ctx, &message);
                    return Err(message);
                }
                Some(step)
            } else {
                None
            };
        let (start, segment) = plan_segment(restored, resumed, fidelity);
        let mut reported = None;
        for step in start + 1..=segment.end {
            let (value, checkpoint) = trainer.train(segment.horizon, meta.sampler_seed, step);
            reported = Some(value);
            record.value = value;
            record.policy = trainer.policy();
            if let Err(error) = ctx.record_checkpoint(step, checkpoint) {
                let message = format!("recording a checkpoint failed: {error}");
                let _ = study.tell_failed(ctx, &message);
                return Err(message);
            }
            objective_values[0] = value;
            match ctx.report(step, &objective_values[..objective_count]) {
                Ok(()) => {}
                Err(Error::TrialPruned) => {
                    record.outcome = TrialOutcome::Pruned { step };
                    study
                        .tell_pruned(ctx)
                        .map_err(|error| format!("recording a prune failed: {error}"))?;
                    return Ok(record);
                }
                Err(Error::TrialPaused) => {
                    record.outcome = TrialOutcome::Paused { step };
                    study
                        .tell_paused(ctx)
                        .map_err(|error| format!("recording a pause failed: {error}"))?;
                    paused.insert(number, segment);
                    return Ok(record);
                }
                Err(error) => {
                    let message = format!("reporting step {step} failed: {error}");
                    let _ = study.tell_failed(ctx, &message);
                    return Err(message);
                }
            }
        }
        let value = reported.unwrap_or_else(|| trainer.current());
        record.value = value;
        record.policy = trainer.policy();
        objective_values[0] = value;
        study
            .tell(
                ctx,
                Outcome::from(objective_values[..objective_count].to_vec()),
            )
            .map_err(|error| format!("recording the trial failed: {error}"))?;
        Ok(record)
    }

    #[cfg(test)]
    fn with_evaluate(mut self, evaluate: fn(&Problem, &[f64]) -> f64) -> Self {
        self.evaluate = evaluate;
        self
    }
}

/// Suggests every declared parameter of `problem`, in order.
fn suggest_point(ctx: &mut TrialCtx<'_>, problem: &Problem) -> Result<Vec<f64>, String> {
    problem
        .bounds()
        .iter()
        .map(|bound| match ctx.suggest_declared(bound.name) {
            Ok(ParamValue::F64(value)) => Ok(value),
            Ok(value) => Err(format!("{} came back as {value:?}", bound.name)),
            Err(error) => Err(format!("suggesting {} failed: {error}", bound.name)),
        })
        .collect()
}

/// What a scheduled trial trains: a test function's simulated curve toward
/// its value, or a cart-pole policy.
enum Trainer {
    /// [`crate::training`]'s curve from `start_loss` at step `start` to
    /// `value`.
    Simulated {
        value: f64,
        start_loss: f64,
        start: u64,
    },
    /// A real ARS run at fixed hyperparameters.
    Policy {
        learner: Learner,
        hyper: cartpole::Hyper,
    },
}

impl Trainer {
    /// Continues from a checkpoint written at `step`: a simulated loss, or a
    /// learner's state. `None` when the text is not one.
    fn restore(&mut self, text: &str, step: u64) -> Option<()> {
        match self {
            Self::Simulated {
                start_loss, start, ..
            } => {
                let loss = text.parse::<f64>().ok().filter(|loss| loss.is_finite())?;
                *start_loss = loss;
                *start = step;
            }
            Self::Policy { learner, .. } => *learner = Learner::from_checkpoint(text)?,
        }
        Some(())
    }

    /// Trains through `step` of a segment that converges at `horizon`:
    /// returns the value to report and the checkpoint to record.
    fn train(&mut self, horizon: u64, trial_seed: u64, step: u64) -> (f64, String) {
        match self {
            Self::Simulated {
                value,
                start_loss,
                start,
            } => {
                let loss = training::loss(*value, *start_loss, *start, horizon, step);
                (
                    training::reported(*value, loss, trial_seed, step),
                    format!("{loss:?}"),
                )
            }
            Self::Policy { learner, hyper } => {
                let value = learner.train_epoch(*hyper);
                (value, learner.checkpoint())
            }
        }
    }

    /// The value before any step of this segment trains.
    fn current(&self) -> f64 {
        match self {
            Self::Simulated { start_loss, .. } => *start_loss,
            Self::Policy { learner, .. } => learner.value(),
        }
    }

    /// The policy's weights, for cart-pole.
    const fn policy(&self) -> Option<[f64; cartpole::WEIGHTS]> {
        match self {
            Self::Simulated { .. } => None,
            Self::Policy { learner, .. } => Some(learner.weights),
        }
    }
}

/// The loss a fresh simulated trial starts from: the ceiling, never below its
/// own `value` (which only a custom function can exceed it with).
fn fresh_loss(problem: &Problem, value: f64) -> f64 {
    problem.ceiling().max(value)
}

/// Where a scheduled trial's training starts and the segment it trains,
/// given the step its checkpoint was `restored` from: a fresh trial from step
/// 0 to its `fidelity`; a fork for nine more steps from its parent's
/// checkpoint; a resumed trial to its old segment's end.
const fn plan_segment(
    restored: Option<u64>,
    resumed: Option<Segment>,
    fidelity: u64,
) -> (u64, Segment) {
    match (restored, resumed) {
        (Some(step), Some(segment)) => (step, segment),
        (Some(step), None) => (
            step,
            Segment {
                horizon: step + STEPS,
                end: step + STEPS,
            },
        ),
        (None, _) => (
            0,
            Segment {
                horizon: STEPS,
                end: fidelity,
            },
        ),
    }
}

/// CARBS's declared cost: 1 at the box's left edge, rising linearly to 2 at
/// its right edge.
#[must_use]
pub fn cost_at(problem: &Problem, params: &[f64]) -> f64 {
    match (problem.bounds().first(), params.first()) {
        (Some(bound), Some(x)) => 1.0 + (x - bound.low) / (bound.high - bound.low),
        _ => 1.0,
    }
}

/// The number of `number`'s fork parent, if the trial is a fork child.
fn fork_parent(snapshot: &StudySnapshot, number: u64) -> Option<u64> {
    let view = snapshot.view();
    let parent = view
        .all()
        .find(|trial| trial.number.get() == number)?
        .parent?;
    view.all()
        .find(|trial| trial.id == parent)
        .map(|trial| trial.number.get())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use atune::prelude::TrialState;

    use crate::landscape::Landscape;

    use super::{
        Controller, DEFAULT_BUDGET, MAX_GRID_SIDE, MIN_BUDGET, PauseReason, Problem, RunConfig,
        SamplerChoice, SchedulerChoice, Status, TrialOrigin, TrialOutcome, clamp_budget, cost_at,
    };

    fn controller(config: RunConfig) -> Controller {
        Controller::new(config).expect("demo study is valid")
    }

    fn rastrigin(sampler: SamplerChoice) -> RunConfig {
        RunConfig::demo(Problem::Rastrigin, sampler, SchedulerChoice::None)
    }

    fn run_to_end(controller: &mut Controller) {
        assert!(controller.start());
        let mut guard = 0;
        while controller.tick() {
            guard += 1;
            assert!(guard <= 1_000, "run did not finish");
        }
    }

    /// Runs `config` to the end and checks every invariant the page relies on.
    fn check_run(config: &RunConfig) -> Controller {
        let key = config.key();
        let mut run = controller(config.clone());
        run_to_end(&mut run);
        assert_eq!(run.status(), &Status::Done, "{key}");
        if config.sampler == SamplerChoice::Grid {
            // Grid ends once its lattice is spent; forks may add trials.
            let lattice = config.grid_side() * config.grid_side();
            let created = run.trials_created();
            if config.scheduler == SchedulerChoice::None {
                assert_eq!(created, lattice.min(config.budget), "{key}");
            } else {
                assert!(
                    (lattice.min(config.budget)..=config.budget).contains(&created),
                    "{key}: {created} trials"
                );
            }
        } else {
            assert_eq!(run.trials_created(), config.budget, "{key}");
        }
        let mut observed_min: Option<f64> = None;
        let mut numbers = BTreeSet::new();
        for record in run.records() {
            assert_eq!(record.params.len(), config.problem.bounds().len());
            for (value, bound) in record.params.iter().zip(config.problem.bounds()) {
                // Grid's stepped lattice may land a rounding past a bound
                // (`-2.5 + 7 · (2.5 / 7)` is `5.6e-17`), which atune's
                // `Distribution::contains` allows.
                let slack = 1e-12 * (bound.high - bound.low);
                assert!(
                    (bound.low - slack..=bound.high + slack).contains(value),
                    "{key}: {value} outside {bound:?}"
                );
            }
            // Recompute independently of the controller's evaluation call.
            let f = reference(&config.problem, &record.params);
            let tolerance = 1e-9 * f.abs().max(1.0);
            assert_eq!(
                record.policy.is_some(),
                config.problem.is_learner(),
                "{key}"
            );
            if config.problem.is_learner() {
                // Real training reports any value in [0, 500]; a fresh,
                // full-length run is the same fixed-seed training as the
                // heatmap's, so it ends bit for bit at f.
                assert!((0.0..=500.0).contains(&record.value), "{key}: {record:?}");
                let full = record.outcome == TrialOutcome::Complete
                    && record.origin == TrialOrigin::Fresh
                    && config.sampler != SamplerChoice::Dehb;
                if full {
                    assert_eq!(record.value.to_bits(), f.to_bits(), "{key}: {record:?}");
                }
                if !config.trains() {
                    assert_eq!(record.outcome, TrialOutcome::Complete, "{key}");
                }
            } else if config.trains() {
                // Reports never fall below f, and a full run ends exactly at it.
                assert!(record.value >= f - tolerance, "{key}: {record:?}");
                let full =
                    config.sampler != SamplerChoice::Dehb || record.origin != TrialOrigin::Fresh;
                if record.outcome == TrialOutcome::Complete && full {
                    assert!((record.value - f).abs() <= tolerance, "{key}: {record:?}");
                }
            } else {
                assert_eq!(record.outcome, TrialOutcome::Complete, "{key}");
                assert!((record.value - f).abs() <= tolerance, "{key}: {record:?}");
            }
            if record.origin == TrialOrigin::Resume {
                assert!(
                    numbers.contains(&record.number),
                    "{key}: resumed an unseen trial"
                );
            } else {
                assert!(
                    numbers.insert(record.number),
                    "{key}: trial {} twice",
                    record.number
                );
            }
            assert_eq!(record.cost.is_some(), config.sampler.has_cost(), "{key}");
            if let Some(cost) = record.cost {
                assert_eq!(
                    cost.to_bits(),
                    cost_at(&config.problem, &record.params).to_bits()
                );
            }
            if record.outcome == TrialOutcome::Complete {
                observed_min = Some(observed_min.map_or(record.value, |m| m.min(record.value)));
            }
            assert_eq!(
                record.best_so_far.map(f64::to_bits),
                observed_min.map(f64::to_bits),
                "{key}"
            );
        }
        let best = run.best().map(|best| best.value);
        assert_eq!(
            best.map(f64::to_bits),
            observed_min.map(f64::to_bits),
            "{key}"
        );
        check_snapshot(config, &run, best);
        // The budget is spent; further ticks do nothing.
        assert!(!run.tick());
        assert!(!run.step());
        run
    }

    /// The finished run's study holds exactly its trials, none failed, with
    /// the same best value.
    fn check_snapshot(config: &RunConfig, run: &Controller, best: Option<f64>) {
        let key = config.key();
        let snapshot = run.snapshot().expect("a finished run has a snapshot");
        let view = snapshot.view();
        // A fork child takes a trial number, and Grid maps trial numbers to
        // lattice points, so a fork made by the last lattice trial waits in
        // the study: the ask that would run it finds the lattice spent.
        let waiting = view
            .all()
            .filter(|t| t.state == TrialState::Waiting)
            .count();
        if config.sampler == SamplerChoice::Grid
            && matches!(
                config.scheduler,
                SchedulerChoice::Pbt | SchedulerChoice::Pb2
            )
        {
            assert!(waiting <= 1, "{key}");
        } else {
            assert_eq!(waiting, 0, "{key}");
        }
        assert_eq!(
            view.len() as u64,
            run.trials_created() + waiting as u64,
            "{key}"
        );
        let complete = view
            .all()
            .filter(|t| t.state == TrialState::Complete)
            .count();
        let paused = view.all().filter(|t| t.state == TrialState::Paused).count();
        let pruned = view.all().filter(|t| t.state == TrialState::Pruned).count();
        assert_eq!(
            complete + paused + pruned + waiting,
            view.len(),
            "{key}: a failed trial"
        );
        if !config.sampler.has_cost() {
            assert_eq!(
                snapshot
                    .best_trial()
                    .and_then(atune::prelude::FrozenTrial::single_objective_value)
                    .map(f64::to_bits),
                best.map(f64::to_bits),
                "{key}"
            );
        }
    }

    fn reference(problem: &Problem, params: &[f64]) -> f64 {
        use core::f64::consts::{E, PI};
        match (problem, params) {
            (Problem::Cartpole, [x, y]) => crate::cartpole::objective(*x, *y),
            (Problem::Custom(landscape), [x, y])
                if landscape.source() == crate::landscape::DEFAULT_FORMULA =>
            {
                0.1 * (x * x + y * y)
                    - 3.0 * (-((x - 2.0) * (x - 2.0) + (y + 1.0) * (y + 1.0)) / 2.0).exp()
            }
            (Problem::Custom(landscape), [x, y]) => landscape.evaluate(*x, *y),
            (Problem::Rastrigin, [x, y]) => {
                20.0 + x * x + y * y - 10.0 * (2.0 * PI * x).cos() - 10.0 * (2.0 * PI * y).cos()
            }
            (Problem::Ackley, [x, y]) => {
                20.0 + E
                    - 20.0 * (-0.2 * ((x * x + y * y) / 2.0).sqrt()).exp()
                    - (((2.0 * PI * x).cos() + (2.0 * PI * y).cos()) / 2.0).exp()
            }
            (Problem::Rosenbrock, [x, y]) => {
                (1.0 - x) * (1.0 - x) + 100.0 * (y - x * x) * (y - x * x)
            }
            (Problem::Himmelblau, [x, y]) => {
                (x * x + y - 11.0) * (x * x + y - 11.0) + (x + y * y - 7.0) * (x + y * y - 7.0)
            }
            (Problem::ShiftedQuadratic, [x]) => (x - 1.25) * (x - 1.25),
            _ => panic!("{problem:?} at {params:?}"),
        }
    }

    fn sequence(run: &Controller) -> Vec<(u64, u64, Vec<u64>, u64, TrialOutcome)> {
        run.records()
            .iter()
            .map(|record| {
                (
                    record.number,
                    record.sampler_seed,
                    record.params.iter().map(|value| value.to_bits()).collect(),
                    record.value.to_bits(),
                    record.outcome,
                )
            })
            .collect()
    }

    /// Every combination the page offers for `problem`, at a shortened budget
    /// that still passes the GP-EI and CARBS warmups, NSGA-II's first
    /// generation, and several population intervals, run twice. The native
    /// binary runs the full 100-trial matrix the browser check compares
    /// against.
    fn check_matrix(problem: &Problem) {
        for sampler in SamplerChoice::ALL {
            for scheduler in SchedulerChoice::ALL {
                let config = RunConfig {
                    budget: 24,
                    ..RunConfig::demo(problem.clone(), sampler, scheduler)
                };
                assert_eq!(
                    RunConfig::demo(problem.clone(), sampler, scheduler).budget,
                    DEFAULT_BUDGET
                );
                let first = check_run(&config);
                let second = check_run(&config);
                assert_eq!(sequence(&first), sequence(&second), "{}", config.key());
                assert_eq!(first.sequence_digest(), second.sequence_digest());
            }
        }
    }

    #[test]
    fn every_function_sampler_and_scheduler_completes_and_repeats() {
        let problems = Problem::SHOWN
            .into_iter()
            .chain([Problem::custom(Landscape::default_landscape())]);
        for problem in problems {
            check_matrix(&problem);
        }
    }

    /// Cart-pole's matrix trains real policies, so it runs beside the test
    /// functions' rather than after them.
    #[test]
    fn every_cartpole_sampler_and_scheduler_completes_and_repeats() {
        check_matrix(&Problem::Cartpole);
    }

    /// The runs (Rastrigin, no scheduler) keep their sequence: at the
    /// former 64-trial default, Random's digest still matches its former value.
    #[test]
    fn unscheduled_random_keeps_its_digest() {
        let run = check_run(&RunConfig {
            budget: 64,
            ..rastrigin(SamplerChoice::Random)
        });
        assert_eq!(
            format!("{:016x}", run.sequence_digest()),
            "8b9c6acdf20f80b1"
        );
    }

    #[test]
    fn quadratic_fixture_completes_32_trials_for_every_unscheduled_sampler() {
        for sampler in SamplerChoice::ALL {
            if sampler == SamplerChoice::Grid {
                // 64 lattice points do not fit a 32-trial budget's claim of
                // covering the space; the matrix test covers Grid.
                continue;
            }
            let config = RunConfig {
                problem: Problem::ShiftedQuadratic,
                sampler,
                scheduler: SchedulerChoice::None,
                seed: 42,
                budget: 32,
            };
            let first = check_run(&config);
            assert_eq!(sequence(&first), sequence(&check_run(&config)));
        }
    }

    #[test]
    fn samplers_produce_distinct_sequences() {
        let digests: BTreeSet<u64> = SamplerChoice::ALL
            .into_iter()
            .map(|sampler| check_run(&rastrigin(sampler)).sequence_digest())
            .collect();
        assert_eq!(digests.len(), SamplerChoice::ALL.len());
    }

    /// A budget has no upper limit; Grid's lattice stops at atune's
    /// grid bound, and every sampler still builds and runs its first trials.
    #[test]
    fn budgets_have_no_upper_limit_and_grid_stops_at_the_atune_bound() {
        assert_eq!(MAX_GRID_SIDE, 1024);
        assert_eq!(clamp_budget(0), MIN_BUDGET);
        assert_eq!(clamp_budget(3), MIN_BUDGET);
        assert_eq!(clamp_budget(257), 257);
        assert_eq!(clamp_budget(u64::MAX), u64::MAX);
        for (budget, side) in [
            (4, 2),
            (8, 2),
            (9, 3),
            (100, 10),
            (324, 18),
            (1024 * 1024, 1024),
            (1025 * 1025 - 1, 1024),
            (1025 * 1025, 1024),
            (u64::MAX, 1024),
        ] {
            let config = rastrigin(SamplerChoice::Grid).with_budget(budget);
            assert_eq!(config.grid_side(), side, "{budget}");
        }
        let capped = rastrigin(SamplerChoice::Grid).with_budget(u64::MAX);
        assert!(
            capped.sampler_note().contains("1024 × 1024")
                && capped
                    .sampler_note()
                    .contains("the most atune's Grid enumerates"),
            "{}",
            capped.sampler_note()
        );
        let full = rastrigin(SamplerChoice::Grid).with_budget(1024 * 1024);
        assert!(full.sampler_note().contains("the whole budget"));
        for sampler in SamplerChoice::ALL {
            for budget in [257, 1024 * 1024, u64::MAX] {
                let config = rastrigin(sampler).with_budget(budget);
                assert_eq!(config.budget, budget);
                let mut run = controller(config);
                assert!(run.start());
                for _ in 0..3 {
                    assert!(run.tick(), "{sampler:?} at {budget}: {:?}", run.status());
                }
                assert_eq!(run.status(), &Status::Running);
            }
        }
    }

    #[test]
    fn grid_visits_every_lattice_point_once() {
        let run = check_run(&rastrigin(SamplerChoice::Grid));
        let points: BTreeSet<(u64, u64)> = run
            .records()
            .iter()
            .map(|record| (record.params[0].to_bits(), record.params[1].to_bits()))
            .collect();
        assert_eq!(points.len(), 100);
    }

    #[test]
    fn dehb_trains_to_each_bracket_fidelity() {
        let run = check_run(&rastrigin(SamplerChoice::Dehb));
        // Short trials stop above f; a 9-step trial ends exactly at it.
        let short = run
            .records()
            .iter()
            .filter(|record| record.value > reference(&Problem::Rastrigin, &record.params) + 1e-9)
            .count();
        assert!(short > 0 && short < run.records().len(), "{short}");
    }

    #[test]
    fn each_scheduler_acts_on_a_tpe_run() {
        let outcomes = |scheduler| {
            let run = check_run(&RunConfig::demo(
                Problem::Rastrigin,
                SamplerChoice::Tpe,
                scheduler,
            ));
            let count = |keep: &dyn Fn(&super::TrialRecord) -> bool| {
                run.records().iter().filter(|record| keep(record)).count()
            };
            (
                count(&|r| matches!(r.outcome, TrialOutcome::Pruned { .. })),
                count(&|r| matches!(r.outcome, TrialOutcome::Paused { .. })),
                count(&|r| matches!(r.origin, TrialOrigin::Fork { .. })),
                count(&|r| r.origin == TrialOrigin::Resume),
            )
        };
        let median = outcomes(SchedulerChoice::Median).0;
        for pruner in [
            SchedulerChoice::Median,
            SchedulerChoice::Asha,
            SchedulerChoice::Hyperband,
            SchedulerChoice::Wilcoxon,
            SchedulerChoice::Patient,
        ] {
            let (pruned, paused, forks, _) = outcomes(pruner);
            assert!(pruned > 0, "{pruner:?} pruned nothing");
            assert_eq!((paused, forks), (0, 0), "{pruner:?}");
        }
        assert!(
            outcomes(SchedulerChoice::Patient).0 < median,
            "Patient is no gentler"
        );
        for population in [SchedulerChoice::Pbt, SchedulerChoice::Pb2] {
            let (pruned, paused, forks, _) = outcomes(population);
            assert!(forks > 0, "{population:?} forked nothing");
            assert_eq!((pruned, paused), (0, 0), "{population:?}");
        }
        let (_, paused, _, _) = outcomes(SchedulerChoice::FreezeThaw);
        assert!(paused > 0, "freeze-thaw paused nothing");
        // Some freeze-thaw run resumes a paused trial.
        let resumed = SamplerChoice::ALL.into_iter().any(|sampler| {
            check_run(&RunConfig::demo(
                Problem::Rastrigin,
                sampler,
                SchedulerChoice::FreezeThaw,
            ))
            .records()
            .iter()
            .any(|record| record.origin == TrialOrigin::Resume)
        });
        assert!(resumed, "no freeze-thaw run resumed a trial");
    }

    /// Backs [`RunConfig::trial_note`]'s claim that schedulers leave the
    /// two-objective CARBS study alone.
    #[test]
    fn schedulers_leave_the_two_objective_carbs_study_alone() {
        for scheduler in SchedulerChoice::ALL {
            let config = RunConfig::demo(Problem::Rastrigin, SamplerChoice::Carbs, scheduler);
            let run = check_run(&config);
            assert!(
                run.records()
                    .iter()
                    .all(|record| record.outcome == TrialOutcome::Complete
                        && record.origin == TrialOrigin::Fresh),
                "{}",
                config.key()
            );
            let note = config.trial_note();
            assert_eq!(
                note.contains("leaves this two-objective CARBS study alone"),
                scheduler != SchedulerChoice::None,
                "{note}"
            );
        }
        let exact = rastrigin(SamplerChoice::Random).trial_note();
        assert!(exact.contains("once"), "{exact}");
        let trained = RunConfig::demo(
            Problem::Rosenbrock,
            SamplerChoice::Tpe,
            SchedulerChoice::Asha,
        )
        .trial_note();
        assert!(trained.contains("starts near 2509"), "{trained}");
    }

    #[test]
    fn two_objective_carbs_with_asha_reports_every_training_step() {
        let config = RunConfig::demo(
            Problem::Rastrigin,
            SamplerChoice::Carbs,
            SchedulerChoice::Asha,
        )
        .with_seed(42)
        .with_budget(4);
        let run = check_run(&config);
        let trials: Vec<_> = run.study.view().unwrap().all().cloned().collect();
        assert_eq!(trials.len(), 4);
        for trial in trials {
            assert_eq!(trial.state, TrialState::Complete);
            assert_eq!(
                trial
                    .intermediates
                    .iter()
                    .map(|(step, _)| *step)
                    .collect::<Vec<_>>(),
                (1..=9).collect::<Vec<_>>()
            );
            assert!(
                trial
                    .intermediates
                    .iter()
                    .all(|(_, values)| values.len() == 2)
            );
        }
    }

    #[test]
    fn a_fork_continues_for_a_full_segment_and_names_its_parent() {
        let run = check_run(&RunConfig::demo(
            Problem::Rastrigin,
            SamplerChoice::Random,
            SchedulerChoice::Pbt,
        ));
        let forks: Vec<_> = run
            .records()
            .iter()
            .filter_map(|record| match record.origin {
                TrialOrigin::Fork { parent } => Some((record, parent)),
                _ => None,
            })
            .collect();
        assert_ne!(forks.len(), 0);
        for (record, parent) in forks {
            assert!(parent < record.number, "{record:?}");
            assert!(
                record
                    .outcome_text()
                    .starts_with(&format!("fork of {parent}, "))
            );
            assert_eq!(record.outcome, TrialOutcome::Complete);
        }
    }

    #[test]
    fn pause_holds_resume_completes_and_reset_reproduces() {
        for (sampler, scheduler) in [
            (SamplerChoice::Random, SchedulerChoice::None),
            (SamplerChoice::Tpe, SchedulerChoice::None),
            (SamplerChoice::Cmaes, SchedulerChoice::None),
            (SamplerChoice::GpEi, SchedulerChoice::Asha),
            (SamplerChoice::Tpe, SchedulerChoice::FreezeThaw),
            (SamplerChoice::Random, SchedulerChoice::Pb2),
        ] {
            let config = RunConfig::demo(Problem::Rastrigin, sampler, scheduler);
            let reference = check_run(&config);

            let mut run = controller(config.clone());
            assert!(!run.tick(), "a ready run does not advance on its own");
            assert!(run.start());
            for _ in 0..7 {
                assert!(run.tick());
            }
            assert!(run.pause(PauseReason::User));
            for _ in 0..20 {
                assert!(!run.tick());
            }
            assert_eq!(run.records().len(), 7);
            assert_eq!(run.status(), &Status::Paused(PauseReason::User));
            assert!(run.start());
            while run.tick() {}
            assert_eq!(
                sequence(&run),
                sequence(&reference),
                "{} resume",
                config.key()
            );

            let generation = run.generation();
            run.reset().expect("reset succeeds");
            assert_eq!(run.generation(), generation + 1);
            assert_eq!(run.status(), &Status::Ready);
            assert!(run.records().is_empty() && run.best().is_none() && run.snapshot().is_none());
            assert_eq!(run.trials_created(), 0);
            run_to_end(&mut run);
            assert_eq!(
                sequence(&run),
                sequence(&reference),
                "{} reset",
                config.key()
            );
        }
    }

    #[test]
    fn hidden_pause_and_manual_steps_preserve_the_sequence() {
        let config = rastrigin(SamplerChoice::Tpe);
        let reference = check_run(&config);
        let mut run = controller(config);
        assert!(run.step());
        assert_eq!(run.status(), &Status::Paused(PauseReason::User));
        assert!(run.start());
        for _ in 0..11 {
            assert!(run.tick());
        }
        assert!(run.pause(PauseReason::Hidden));
        assert!(!run.pause(PauseReason::User), "already paused");
        assert!(!run.tick());
        assert_eq!(run.status(), &Status::Paused(PauseReason::Hidden));
        for _ in 0..3 {
            assert!(run.step());
        }
        assert!(run.start());
        while run.tick() {}
        assert_eq!(sequence(&run), sequence(&reference));
    }

    #[test]
    fn reconfiguring_resets_the_run() {
        let mut run = controller(rastrigin(SamplerChoice::Random));
        assert!(run.start());
        assert!(run.tick());
        run.select_sampler(SamplerChoice::Cmaes)
            .expect("CMA-ES sampler selection succeeds");
        assert_eq!(run.config().sampler, SamplerChoice::Cmaes);
        assert_eq!(run.status(), &Status::Ready);
        assert_eq!(run.generation(), 1);
        run_to_end(&mut run);
        assert_eq!(
            sequence(&run),
            sequence(&check_run(&rastrigin(SamplerChoice::Cmaes)))
        );
        let target = RunConfig::demo(
            Problem::Himmelblau,
            SamplerChoice::Carbs,
            SchedulerChoice::Hyperband,
        );
        run.reconfigure(target.problem.clone(), target.sampler, target.scheduler)
            .expect("valid target reconfiguration");
        assert_eq!(run.config(), &target);
        assert_eq!(run.generation(), 2);
        run_to_end(&mut run);
        assert_eq!(sequence(&run), sequence(&check_run(&target)));
    }

    #[test]
    fn a_non_finite_value_stops_the_run_and_is_told_failed() {
        fn nan_far_right(problem: &Problem, params: &[f64]) -> f64 {
            // Fails on the first draw with x > 4, after some finite trials.
            if params[0] > 4.0 {
                f64::NAN
            } else {
                problem.evaluate(params)
            }
        }
        for scheduler in [SchedulerChoice::None, SchedulerChoice::Median] {
            let mut run = controller(RunConfig::demo(
                Problem::Rastrigin,
                SamplerChoice::Random,
                scheduler,
            ))
            .with_evaluate(nan_far_right);
            assert!(run.start());
            while run.tick() {}
            let Status::Failed(message) = run.status().clone() else {
                panic!("expected failure, got {:?}", run.status());
            };
            assert!(message.contains("non-finite"), "{message}");
            assert!(run.records().len() < 100);
            assert!(!run.start() && !run.tick() && !run.step());
            let failed = run
                .study
                .view()
                .expect("the failed run's study is readable")
                .all()
                .filter(|trial| trial.state == TrialState::Failed)
                .count();
            assert_eq!(failed, 1);
        }
    }

    #[test]
    fn slugs_round_trip() {
        for sampler in SamplerChoice::ALL {
            assert_eq!(SamplerChoice::from_slug(sampler.slug()), Some(sampler));
        }
        for scheduler in SchedulerChoice::ALL {
            assert_eq!(
                SchedulerChoice::from_slug(scheduler.slug()),
                Some(scheduler)
            );
        }
        assert_eq!(SamplerChoice::from_slug("bogus"), None);
        assert_eq!(SchedulerChoice::from_slug("bogus"), None);
        assert_eq!(
            RunConfig::demo(
                Problem::Ackley,
                SamplerChoice::GpEi,
                SchedulerChoice::FreezeThaw
            )
            .key(),
            "ackley/gp/freeze-thaw"
        );
    }

    /// The page states facts and never ranks; the browser check rejects
    /// these words anywhere on the page.
    #[test]
    fn page_text_makes_no_comparative_claims() {
        const CLAIM_WORDS: [&str; 6] = [
            "outperform",
            "better than",
            "beats",
            "superior",
            "worse than",
            "wins",
        ];
        let mut texts: Vec<String> = Vec::new();
        let problems = Problem::BUILT_IN
            .into_iter()
            .chain([Problem::custom(Landscape::default_landscape())]);
        for problem in problems {
            texts.push(problem.description().into_owned());
            for sampler in SamplerChoice::ALL {
                texts.push(sampler.description().to_owned());
                for scheduler in SchedulerChoice::ALL {
                    let config = RunConfig::demo(problem.clone(), sampler, scheduler);
                    texts.push(config.scheduler_note());
                    texts.push(config.sampler_note());
                    texts.push(config.trial_note());
                }
            }
        }
        for text in texts {
            let lower = text.to_lowercase();
            for word in CLAIM_WORDS {
                assert!(!lower.contains(word), "{word:?} in {text:?}");
            }
        }
    }

    #[test]
    fn a_custom_function_runs_and_trains_from_above_its_values() {
        let problem = Problem::custom(Landscape::parse("x^2 - y").unwrap());
        let config = RunConfig::demo(problem.clone(), SamplerChoice::Cmaes, SchedulerChoice::Pbt);
        assert_eq!(config.key(), "custom/cmaes/pbt");
        let run = check_run(&config);
        assert_eq!(run.records().len(), 100);
        let note = config.trial_note();
        // The grid spans −5 to 30, so the curve starts 8.75 above 30.
        assert!(note.contains("starts near 39"), "{note}");
        // A fresh trial never starts below its own value, even where a custom
        // function exceeds the scanned ceiling between grid points.
        assert_eq!(
            super::fresh_loss(&problem, 1e6).to_bits(),
            1e6_f64.to_bits()
        );
        let (step, segment) = super::plan_segment(None, None, 9);
        assert_eq!((step, segment.horizon, segment.end), (0, 9, 9));
        assert_eq!(
            super::fresh_loss(&problem, 0.0).to_bits(),
            problem.ceiling().to_bits()
        );
    }

    fn cartpole(sampler: SamplerChoice, scheduler: SchedulerChoice) -> RunConfig {
        RunConfig::demo(Problem::Cartpole, sampler, scheduler)
    }

    /// An unscheduled cart-pole trial is the heatmap's fixed-seed training run,
    /// and its record carries the trained policy.
    #[test]
    fn an_unscheduled_cartpole_trial_is_one_full_training_run() {
        let run = check_run(&cartpole(SamplerChoice::Random, SchedulerChoice::None));
        for record in run.records() {
            let (learner, value) = crate::cartpole::train(record.params[0], record.params[1]);
            assert_eq!(record.value.to_bits(), value.to_bits());
            assert_eq!(record.policy, Some(learner.weights));
        }
        let best = run.best().expect("a finished run has a best trial");
        assert!(
            best.value < 100.0,
            "random search found no policy: {best:?}"
        );
        let note = cartpole(SamplerChoice::Random, SchedulerChoice::None).trial_note();
        assert!(note.contains("full training run"), "{note}");
        assert!(note.contains("area above its learning curve"), "{note}");
        assert!(note.contains("after the last epoch"), "{note}");
    }

    /// Schedulers act on real training: pruners stop cart-pole runs, PBT and
    /// PB2 fork them from their parents' weights, and Freeze-thaw resumes
    /// them from their own.
    #[test]
    fn schedulers_act_on_real_cartpole_training() {
        let outcomes = |scheduler| {
            let run = check_run(&cartpole(SamplerChoice::Tpe, scheduler));
            let count = |keep: &dyn Fn(&super::TrialRecord) -> bool| {
                run.records().iter().filter(|record| keep(record)).count()
            };
            (
                count(&|r| matches!(r.outcome, TrialOutcome::Pruned { .. })),
                count(&|r| matches!(r.outcome, TrialOutcome::Paused { .. })),
                count(&|r| matches!(r.origin, TrialOrigin::Fork { .. })),
                count(&|r| r.origin == TrialOrigin::Resume),
            )
        };
        for pruner in [
            SchedulerChoice::Median,
            SchedulerChoice::Asha,
            SchedulerChoice::Hyperband,
        ] {
            let (pruned, paused, forks, _) = outcomes(pruner);
            assert!(pruned > 0, "{pruner:?} pruned nothing");
            assert_eq!((paused, forks), (0, 0), "{pruner:?}");
        }
        for population in [SchedulerChoice::Pbt, SchedulerChoice::Pb2] {
            let (_, _, forks, _) = outcomes(population);
            assert!(forks > 0, "{population:?} forked nothing");
        }
        let (_, paused, _, _) = outcomes(SchedulerChoice::FreezeThaw);
        assert!(paused > 0, "freeze-thaw paused nothing");
        // Some freeze-thaw run resumes a paused policy from its own weights.
        let resumed = SamplerChoice::ALL.into_iter().any(|sampler| {
            check_run(&cartpole(sampler, SchedulerChoice::FreezeThaw))
                .records()
                .iter()
                .any(|record| record.origin == TrialOrigin::Resume)
        });
        assert!(resumed, "no freeze-thaw CartPole run resumed a trial");
        let note = cartpole(SamplerChoice::Tpe, SchedulerChoice::Pbt).trial_note();
        assert!(note.contains("parent's weights"), "{note}");
        let pbt = cartpole(SamplerChoice::Tpe, SchedulerChoice::Pbt).scheduler_note();
        assert!(pbt.contains("log10 step size and log10 noise"), "{pbt}");
        assert!(!pbt.contains("x and y"), "{pbt}");
    }

    /// A fork trains on from its parent's checkpointed weights and shortfall
    /// sum: replaying the parent's epochs, then the child's at its own
    /// hyperparameters, gives the child's reported running mean and policy
    /// bit for bit.
    #[test]
    fn a_cartpole_fork_continues_its_parents_weights() {
        let run = check_run(&cartpole(SamplerChoice::Random, SchedulerChoice::Pbt));
        let records = run.records();
        let mut checked = 0;
        for record in records {
            let TrialOrigin::Fork { parent } = record.origin else {
                continue;
            };
            let parent = records
                .iter()
                .find(|r| r.number == parent)
                .expect("the parent ran first");
            let snapshot = run.snapshot().expect("a finished run has a snapshot");
            let child = snapshot
                .view()
                .all()
                .find(|trial| trial.number.get() == record.number)
                .expect("the child is in the study");
            // The child reports from the step after the one it forked at.
            let (Some(&(first, _)), Some(&(last, _))) =
                (child.intermediates.first(), child.intermediates.last())
            else {
                continue;
            };
            if parent.origin != TrialOrigin::Fresh || record.outcome != TrialOutcome::Complete {
                continue;
            }
            let mut learner = crate::cartpole::Learner::new();
            let before = crate::cartpole::Hyper::at(parent.params[0], parent.params[1]);
            for _ in 1..first {
                let _ = learner.train_epoch(before);
            }
            let after = crate::cartpole::Hyper::at(record.params[0], record.params[1]);
            let mut value = f64::NAN;
            for _ in first..=last {
                value = learner.train_epoch(after);
            }
            assert_eq!(value.to_bits(), record.value.to_bits(), "{record:?}");
            assert_eq!(record.policy, Some(learner.weights));
            checked += 1;
        }
        assert!(checked > 0, "no fork of a fresh parent to check");
    }

    #[test]
    fn cost_rises_from_one_to_two_along_x() {
        for problem in Problem::SHOWN {
            let [bx, _] = problem.bounds() else {
                panic!("two-dimensional")
            };
            assert_eq!(
                cost_at(&problem, &[bx.low, 0.0]).to_bits(),
                1.0_f64.to_bits()
            );
            assert_eq!(
                cost_at(&problem, &[bx.high, 0.0]).to_bits(),
                2.0_f64.to_bits()
            );
        }
    }
}
