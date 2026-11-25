//! The seeded study controller and its transaction implementation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use atune::sampler::{Cmaes, Dehb};
use atune::space::SpaceSchema;
use atune::{Error, Outcome, ParamValue, Study, TrialCtx};
use atune_core::study::StudySnapshot;

use crate::cartpole::{self, Hyper, Learner};
use crate::problem::Problem;
use crate::training::{self, STEPS};

use super::{
    PauseReason, RunConfig, SamplerChoice, SchedulerChoice, Status, TrialOrigin, TrialOutcome,
    TrialRecord,
};

/// The training segment a paused trial resumes into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Segment {
    /// The step its loss converges at.
    pub(super) horizon: u64,
    /// The step it stops at (a DEHB fidelity may stop short of the horizon).
    pub(super) end: u64,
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
    pub(super) study: Study,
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
    pub fn try_new(config: RunConfig) -> atune::Result<Self> {
        let built = super::config::try_new_study(&config)?;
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
    ///
    /// # Errors
    ///
    /// Returns the sampler error if CMA-ES state cannot be read.
    pub fn cmaes_distribution(&self) -> atune::Result<Option<SearchDistribution>> {
        let Some(cmaes) = self.cmaes.as_ref() else {
            return Ok(None);
        };
        let (Some(sigma), Some(mean), Some(covariance)) =
            (cmaes.sigma()?, cmaes.mean()?, cmaes.covariance()?)
        else {
            return Ok(None);
        };
        match (mean.as_slice(), covariance.as_slice()) {
            ([mx, my], [row_x, row_y]) => match (row_x.as_slice(), row_y.as_slice()) {
                ([xx, xy], [_, yy]) => Ok(Some(SearchDistribution {
                    mean: [*mx, *my],
                    covariance: [
                        [xx * sigma * sigma, xy * sigma * sigma],
                        [xy * sigma * sigma, yy * sigma * sigma],
                    ],
                    generation: cmaes.generation()?,
                })),
                _ => Ok(None),
            },
            _ => Ok(None),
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
        let built = super::config::try_new_study(&config)?;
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
        for record in &self.records {
            feed_record(&mut hash, record);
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
        let (record, snapshot) = match asked_trial(
            &self.study,
            &self.config,
            self.evaluate,
            self.dehb.as_deref(),
            &mut self.paused,
            ctx,
        ) {
            Ok(result) => result,
            Err(message) => return self.fail(message),
        };
        self.commit_record(record, snapshot)
    }

    fn commit_record(&mut self, mut record: TrialRecord, snapshot: StudySnapshot) -> bool {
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
        let trainer = match initial_trainer(problem, evaluate, &params) {
            Ok(trainer) => trainer,
            Err(message) => {
                let _ = study.tell_failed(ctx, &message);
                return Err(message);
            }
        };
        let cost = config.sampler.has_cost().then(|| cost_at(problem, &params));
        let objective_count = 1 + usize::from(cost.is_some());
        let record = TrialRecord {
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
            return Self::complete_unscheduled(study, ctx, trainer, record, objective_count);
        }
        Self::complete_scheduled(ScheduledTrial {
            study,
            dehb,
            paused,
            resumed,
            ctx,
            trainer,
            record,
            objective_count,
        })
    }

    fn complete_unscheduled(
        study: &Study,
        ctx: TrialCtx<'_>,
        mut trainer: Trainer,
        mut record: TrialRecord,
        objective_count: usize,
    ) -> Result<TrialRecord, String> {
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
        let objectives = objective_values(value, record.cost);
        study
            .tell(ctx, Outcome::from(objectives[..objective_count].to_vec()))
            .map_err(|error| format!("recording the trial failed: {error}"))?;
        Ok(record)
    }

    fn complete_scheduled(trial: ScheduledTrial<'_>) -> Result<TrialRecord, String> {
        let ScheduledTrial {
            study,
            dehb,
            paused,
            resumed,
            ctx,
            mut trainer,
            record,
            objective_count,
        } = trial;
        let number = record.number;
        let fidelity = match training_fidelity(dehb, number) {
            Ok(fidelity) => fidelity,
            Err(message) => {
                let _ = study.tell_failed(ctx, &message);
                return Err(message);
            }
        };
        let restored = match restored_step(&ctx, &mut trainer, number) {
            Ok(restored) => restored,
            Err(message) => {
                let _ = study.tell_failed(ctx, &message);
                return Err(message);
            }
        };
        let (start, segment) = plan_segment(restored, resumed, fidelity);
        let (ctx, mut record, reported) = match run_segment(SegmentRun {
            study,
            ctx,
            trainer: &mut trainer,
            record,
            paused,
            segment,
            start,
            objective_count,
        })? {
            SegmentProgress::Continue {
                ctx,
                record,
                reported,
            } => (ctx, record, reported),
            SegmentProgress::Finished(record) => return Ok(record),
        };
        let value = reported.unwrap_or_else(|| trainer.current());
        record.value = value;
        record.policy = trainer.policy();
        let objectives = objective_values(value, record.cost);
        study
            .tell(*ctx, Outcome::from(objectives[..objective_count].to_vec()))
            .map_err(|error| format!("recording the trial failed: {error}"))?;
        Ok(record)
    }

    #[cfg(test)]
    pub(super) fn with_evaluate(mut self, evaluate: fn(&Problem, &[f64]) -> f64) -> Self {
        self.evaluate = evaluate;
        self
    }
}

struct ScheduledTrial<'a> {
    study: &'a Study,
    dehb: Option<&'a Dehb>,
    paused: &'a mut BTreeMap<u64, Segment>,
    resumed: Option<Segment>,
    ctx: TrialCtx<'a>,
    trainer: Trainer,
    record: TrialRecord,
    objective_count: usize,
}

struct SegmentRun<'ctx, 'data> {
    study: &'ctx Study,
    ctx: TrialCtx<'ctx>,
    trainer: &'data mut Trainer,
    record: TrialRecord,
    paused: &'data mut BTreeMap<u64, Segment>,
    segment: Segment,
    start: u64,
    objective_count: usize,
}

enum SegmentProgress<'ctx> {
    Continue {
        ctx: Box<TrialCtx<'ctx>>,
        record: TrialRecord,
        reported: Option<f64>,
    },
    Finished(TrialRecord),
}

enum ReportProgress<'ctx> {
    Continue(Box<TrialCtx<'ctx>>),
    Finished,
}

fn run_segment<'ctx>(run: SegmentRun<'ctx, '_>) -> Result<SegmentProgress<'ctx>, String> {
    let SegmentRun {
        study,
        ctx,
        trainer,
        mut record,
        paused,
        segment,
        start,
        objective_count,
    } = run;
    let mut ctx = Box::new(ctx);
    let mut reported = None;
    for step in start + 1..=segment.end {
        let (value, checkpoint) = trainer.train(segment.horizon, record.sampler_seed, step);
        reported = Some(value);
        record.value = value;
        record.policy = trainer.policy();
        if let Err(error) = ctx.record_checkpoint(step, checkpoint) {
            let message = format!("recording a checkpoint failed: {error}");
            let _ = study.tell_failed(*ctx, &message);
            return Err(message);
        }
        let objectives = objective_values(value, record.cost);
        match report_step(
            study,
            ctx,
            step,
            &objectives[..objective_count],
            &mut record,
            paused,
            segment,
        )? {
            ReportProgress::Continue(next_ctx) => ctx = next_ctx,
            ReportProgress::Finished => return Ok(SegmentProgress::Finished(record)),
        }
    }
    Ok(SegmentProgress::Continue {
        ctx,
        record,
        reported,
    })
}

fn report_step<'ctx>(
    study: &'ctx Study,
    mut ctx: Box<TrialCtx<'ctx>>,
    step: u64,
    objectives: &[f64],
    record: &mut TrialRecord,
    paused: &mut BTreeMap<u64, Segment>,
    segment: Segment,
) -> Result<ReportProgress<'ctx>, String> {
    match ctx.report(step, objectives) {
        Ok(()) => Ok(ReportProgress::Continue(ctx)),
        Err(Error::TrialPruned) => {
            record.outcome = TrialOutcome::Pruned { step };
            study
                .tell_pruned(*ctx)
                .map_err(|error| format!("recording a prune failed: {error}"))?;
            Ok(ReportProgress::Finished)
        }
        Err(Error::TrialPaused) => {
            record.outcome = TrialOutcome::Paused { step };
            study
                .tell_paused(*ctx)
                .map_err(|error| format!("recording a pause failed: {error}"))?;
            paused.insert(record.number, segment);
            Ok(ReportProgress::Finished)
        }
        Err(error) => {
            let message = format!("reporting step {step} failed: {error}");
            let _ = study.tell_failed(*ctx, &message);
            Err(message)
        }
    }
}

fn initial_trainer(
    problem: &Problem,
    evaluate: fn(&Problem, &[f64]) -> f64,
    params: &[f64],
) -> Result<Trainer, String> {
    if problem.is_learner() {
        let [x, y] = params else {
            return Err(format!("CartPole needs two parameters, got {params:?}"));
        };
        return Ok(Trainer::Policy {
            learner: Learner::new(),
            hyper: Hyper::new(*x, *y),
        });
    }
    // A test function is evaluated once up front: its value is the
    // simulated curve's target. Cart-pole's value comes from training.
    let value = evaluate(problem, params);
    if !value.is_finite() {
        return Err(format!(
            "the objective returned a non-finite value ({value})"
        ));
    }
    Ok(Trainer::Simulated {
        value,
        start_loss: fresh_loss(problem, value),
        start: 0,
    })
}

fn asked_trial(
    study: &Study,
    config: &RunConfig,
    evaluate: fn(&Problem, &[f64]) -> f64,
    dehb: Option<&Dehb>,
    paused: &mut BTreeMap<u64, Segment>,
    ctx: TrialCtx<'_>,
) -> Result<(TrialRecord, StudySnapshot), String> {
    let mut record = Controller::run_trial(study, config, evaluate, dehb, paused, ctx)?;
    let snapshot = study
        .snapshot()
        .map_err(|error| format!("reading the study failed: {error}"))?;
    if let Some(parent) = fork_parent(&snapshot, record.number) {
        record.origin = TrialOrigin::Fork { parent };
    }
    Ok((record, snapshot))
}

fn training_fidelity(dehb: Option<&Dehb>, number: u64) -> Result<u64, String> {
    match dehb {
        Some(dehb) => dehb
            .target_fidelity(number)
            .map(|fidelity| fidelity.unwrap_or(STEPS))
            .map_err(|error| format!("reading DEHB fidelity failed: {error}")),
        None => Ok(STEPS),
    }
}

fn restored_step(
    ctx: &TrialCtx<'_>,
    trainer: &mut Trainer,
    number: u64,
) -> Result<Option<u64>, String> {
    match (ctx.parent_checkpoint(), ctx.parent_step()) {
        (Some(text), Some(step)) if trainer.restore(text, step).is_none() => {
            Err(format!("trial {number} has an unreadable checkpoint"))
        }
        (Some(_), Some(step)) => Ok(Some(step)),
        _ => Ok(None),
    }
}

fn objective_values(value: f64, cost: Option<f64>) -> [f64; 2] {
    [value, cost.unwrap_or_default()]
}

fn feed_record(hash: &mut u64, record: &TrialRecord) {
    feed_word(hash, record.number);
    feed_word(hash, record.sampler_seed);
    for param in &record.params {
        feed_word(hash, param.to_bits());
    }
    feed_word(hash, record.value.to_bits());
    if let Some(cost) = record.cost {
        feed_word(hash, cost.to_bits());
    }
    match record.outcome {
        TrialOutcome::Complete => {}
        TrialOutcome::Pruned { step } => {
            feed_word(hash, 1);
            feed_word(hash, step);
        }
        TrialOutcome::Paused { step } => {
            feed_word(hash, 2);
            feed_word(hash, step);
        }
    }
    match record.origin {
        TrialOrigin::Fresh => {}
        TrialOrigin::Fork { parent } => {
            feed_word(hash, 3);
            feed_word(hash, parent);
        }
        TrialOrigin::Resume => feed_word(hash, 4),
    }
}

fn feed_word(hash: &mut u64, word: u64) {
    for byte in word.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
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
    Policy { learner: Learner, hyper: Hyper },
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
pub(super) fn fresh_loss(problem: &Problem, value: f64) -> f64 {
    problem.ceiling().max(value)
}

/// Where a scheduled trial's training starts and the segment it trains,
/// given the step its checkpoint was `restored` from: a fresh trial from step
/// 0 to its `fidelity`; a fork for nine more steps from its parent's
/// checkpoint; a resumed trial to its old segment's end.
pub(super) const fn plan_segment(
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
    use super::Controller;
    use crate::controller::{
        RunConfig, SamplerChoice, SchedulerChoice, TrialOrigin, TrialOutcome, TrialRecord,
    };
    use crate::problem::Problem;

    #[test]
    fn sequence_digest_pins_the_pruned_outcome_marker() {
        let config = RunConfig::new_with_demo(
            Problem::Rastrigin,
            SamplerChoice::Random,
            SchedulerChoice::None,
        );
        let mut controller = Controller::try_new(config).expect("valid demo study");
        controller.records.push(TrialRecord {
            number: 7,
            sampler_seed: 42,
            params: vec![1.5, -2.0],
            value: 3.25,
            cost: None,
            best_so_far: None,
            outcome: TrialOutcome::Pruned { step: 4 },
            origin: TrialOrigin::Fresh,
            policy: None,
        });

        assert_eq!(
            format!("{:016x}", controller.sequence_digest()),
            "7f3bdc48683807f2"
        );
    }
}
