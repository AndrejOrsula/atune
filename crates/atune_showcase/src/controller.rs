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

use atune::prelude::{
    Budget, Direction, Error, Outcome, ParamValue, Random, Sampler, Study, StudyConfig, Tpe,
    TrialCtx,
};
use atune::sampler::{Carbs, Cmaes, Dehb, GpEi, Grid, HyperFit, Nsga2, Qmc};
use atune::scheduler::{
    AshaPruner, FreezeThaw, HyperbandPruner, MedianPruner, Patient, Pb2, Pbt, Scheduler,
    WilcoxonPruner,
};
use atune::space::{Distribution, ParamSpec, SpaceSchema};
use atune_core::space::MAX_GRID_POINTS;
use atune_core::study::StudySnapshot;

use crate::cartpole::{self, Learner};
use crate::landscape;
use crate::problem::Problem;
use crate::training::{self, STEPS};

/// The public seed every demo run starts from.
pub const DEFAULT_SEED: u64 = 42;

/// The browser demo's default trial budget.
pub const DEFAULT_BUDGET: u64 = 100;

/// The smallest trial budget the page offers: a 2 × 2 Grid lattice. A budget
/// has no upper limit: GP-EI, CARBS and the model map fit their
/// Gaussian processes to the most recent `atune::gp::MAX_TRAIN` trials, so a
/// trial's cost stops growing there.
pub const MIN_BUDGET: u64 = 4;

/// The most points per axis of Grid's lattice: the side of the largest square
/// within atune's grid bound, [`MAX_GRID_POINTS`] (2²⁰, so 1024).
pub const MAX_GRID_SIDE: u64 = MAX_GRID_POINTS.isqrt();

/// NSGA-II's generation size: six generations fit the default budget.
pub const NSGA2_POPULATION: usize = 16;

/// How many steps apart PBT, PB2 and freeze-thaw decide.
pub const POPULATION_INTERVAL: u64 = 3;

/// The reduction factor of the ASHA, Hyperband and DEHB ladders (`1, 3, 9`).
pub const REDUCTION_FACTOR: u32 = 3;

/// A sampler the demo can run. Each choice is a separate, separately seeded
/// run; the demo never ranks them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerChoice {
    /// Independent uniform draws.
    Random,
    /// An exhaustive square lattice in a fixed order, as large as the budget
    /// holds.
    Grid,
    /// The Sobol low-discrepancy sequence.
    Qmc,
    /// Tree-structured Parzen estimator; its first ten trials are uniform
    /// startup draws before the model takes over.
    Tpe,
    /// Covariance matrix adaptation evolution strategy over the declared box.
    Cmaes,
    /// Gaussian-process expected improvement with closed-form
    /// hyperparameters.
    GpEi,
    /// NSGA-II, an elitist genetic algorithm with one objective.
    Nsga2,
    /// Differential-evolution Hyperband over the `1, 3, 9` step ladder.
    Dehb,
    /// Cost-aware Bayesian optimization over a declared second objective.
    Carbs,
}

impl SamplerChoice {
    /// Every choice, in display order.
    pub const ALL: [Self; 9] = [
        Self::Random,
        Self::Grid,
        Self::Qmc,
        Self::Tpe,
        Self::Cmaes,
        Self::GpEi,
        Self::Nsga2,
        Self::Dehb,
        Self::Carbs,
    ];

    /// The stable identifier used in URLs and form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Grid => "grid",
            Self::Qmc => "qmc",
            Self::Tpe => "tpe",
            Self::Cmaes => "cmaes",
            Self::GpEi => "gp",
            Self::Nsga2 => "nsga2",
            Self::Dehb => "dehb",
            Self::Carbs => "carbs",
        }
    }

    /// The display name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Random => "Random",
            Self::Grid => "Grid",
            Self::Qmc => "QMC (Sobol)",
            Self::Tpe => "TPE",
            Self::Cmaes => "CMA-ES",
            Self::GpEi => "GP-EI",
            Self::Nsga2 => "NSGA-II",
            Self::Dehb => "DEHB",
            Self::Carbs => "CARBS",
        }
    }

    /// One factual sentence on how the sampler proposes trials.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Random => {
                "Random draws each trial uniformly from the box, independent of earlier results."
            }
            Self::Grid => {
                "Grid walks a square lattice over the box in a fixed order, one point per trial: the largest lattice the trial budget holds."
            }
            Self::Qmc => {
                "QMC draws the Sobol low-discrepancy sequence, which spreads points more evenly over the box than independent draws."
            }
            Self::Tpe => {
                "TPE draws its first 10 trials uniformly (startup), then proposes points from density models of the better and worse trials so far."
            }
            Self::Cmaes => {
                "CMA-ES samples generations from a multivariate normal distribution whose mean and covariance adapt to the ranked results."
            }
            Self::GpEi => {
                "GP-EI draws its first 5 trials uniformly, then fits a Gaussian process to the results and proposes the point of highest expected improvement. Here its kernel uses closed-form hyperparameters, so each trial fits in a frame, and it searches a seeded random candidate set (atune's earlier GP-EI search) rather than the default Optuna-style search."
            }
            Self::Nsga2 => {
                "NSGA-II breeds generations of 16 by tournament selection, simulated binary crossover and polynomial mutation; with one objective it is an elitist genetic algorithm."
            }
            Self::Dehb => {
                "DEHB breeds points by differential evolution inside Hyperband brackets. Each trial trains for the 1, 3 or 9 steps its bracket assigns, so a short trial's value is its loss at that step."
            }
            Self::Carbs => {
                "CARBS is cost-aware: this study has a second objective, a declared cost that rises from 1 at the left edge to 2 at the right, and CARBS searches along the frontier of value against cost. The chart shows that frontier."
            }
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|choice| choice.slug() == slug)
    }

    /// Whether the study has CARBS's second, cost objective.
    #[must_use]
    pub const fn has_cost(self) -> bool {
        matches!(self, Self::Carbs)
    }

    /// Builds the sampler over `space`. DEHB and CMA-ES also come back typed,
    /// so the controller can read DEHB's per-trial fidelity and CMA-ES's
    /// search distribution.
    fn build(self, space: &SpaceSchema) -> atune::Result<BuiltSampler> {
        let mut built = BuiltSampler {
            sampler: Arc::new(Random::new()),
            dehb: None,
            cmaes: None,
        };
        built.sampler = match self {
            Self::Random => built.sampler,
            Self::Grid => Arc::new(Grid::new(space.clone())?),
            Self::Qmc => Arc::new(Qmc::new()),
            Self::Tpe => Arc::new(Tpe::new()),
            Self::Cmaes => {
                let cmaes = Arc::new(Cmaes::new());
                built.cmaes = Some(Arc::clone(&cmaes));
                cmaes
            }
            // The earlier search, not the default Optuna-style one: its
            // continuous L-BFGS refinement turns last-bit differences between
            // the native and wasm builds' `exp`, `ln` and faer kernels into
            // fourth-decimal differences, so the page would not list the
            // host's trials to the displayed precision.
            Self::GpEi => Arc::new(
                GpEi::new()
                    .with_optuna_search(false)
                    .with_hyperparameter_fit(HyperFit::MedianHeuristic),
            ),
            Self::Nsga2 => Arc::new(Nsga2::with_population_size(NSGA2_POPULATION)?),
            Self::Dehb => {
                let dehb = Arc::new(Dehb::new(1, STEPS)?);
                built.dehb = Some(Arc::clone(&dehb));
                dehb
            }
            Self::Carbs => Arc::new(Carbs::new()),
        };
        Ok(built)
    }
}

/// A built sampler, plus DEHB or CMA-ES typed when it is the sampler.
struct BuiltSampler {
    sampler: Arc<dyn Sampler>,
    dehb: Option<Arc<Dehb>>,
    cmaes: Option<Arc<Cmaes>>,
}

/// A scheduler (pruner or population scheduler) the demo can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SchedulerChoice {
    /// No scheduler: every trial is one exact evaluation.
    None,
    /// Median stopping.
    Median,
    /// Asynchronous successive halving over `1, 3, 9`.
    Asha,
    /// Asynchronous Hyperband over `1, 3, 9`.
    Hyperband,
    /// Paired Wilcoxon signed-rank pruning against the incumbent.
    Wilcoxon,
    /// Median, honored only once a trial stops improving.
    Patient,
    /// Population-based training.
    Pbt,
    /// Population-based bandits.
    Pb2,
    /// Freeze-thaw: pause, extrapolate, resume.
    FreezeThaw,
}

impl SchedulerChoice {
    /// Every choice, in display order.
    pub const ALL: [Self; 9] = [
        Self::None,
        Self::Median,
        Self::Asha,
        Self::Hyperband,
        Self::Wilcoxon,
        Self::Patient,
        Self::Pbt,
        Self::Pb2,
        Self::FreezeThaw,
    ];

    /// The stable identifier used in URLs and form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Median => "median",
            Self::Asha => "asha",
            Self::Hyperband => "hyperband",
            Self::Wilcoxon => "wilcoxon",
            Self::Patient => "patient",
            Self::Pbt => "pbt",
            Self::Pb2 => "pb2",
            Self::FreezeThaw => "freeze-thaw",
        }
    }

    /// The display name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Median => "Median",
            Self::Asha => "ASHA",
            Self::Hyperband => "Hyperband",
            Self::Wilcoxon => "Wilcoxon",
            Self::Patient => "Patient (Median)",
            Self::Pbt => "PBT",
            Self::Pb2 => "PB2",
            Self::FreezeThaw => "Freeze-thaw",
        }
    }

    /// One factual sentence on what the scheduler decides.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::None => "No scheduler: no trial is stopped early, forked, or paused.",
            Self::Median => {
                "Median prunes a trial whose loss at a step is above the median of the losses that completed trials reported at that step, once 5 trials have completed."
            }
            Self::Asha => {
                "ASHA keeps the best third of the trials that reach step 1 or 3 and prunes the rest (rungs 1, 3 and 9)."
            }
            Self::Hyperband => {
                "Hyperband spreads trials over ASHA brackets that start at different rungs of the same 1, 3, 9 ladder, so some trials are never stopped early."
            }
            Self::Wilcoxon => {
                "Wilcoxon pairs a trial's reports step by step with the best completed trial's and prunes it when a signed-rank test finds it significantly worse."
            }
            Self::Patient => {
                "Patient wraps Median and honors a prune only after a report that did not improve the trial's own best."
            }
            Self::Pbt => {
                "PBT ranks trials every 3 steps; one in the bottom fifth forks a top-fifth trial, scaling its x and y by 0.8 or 1.2, and trains on from that trial's checkpoint."
            }
            Self::Pb2 => {
                "PB2 forks like PBT, but chooses the new x and y with a time-varying Gaussian-process bandit instead of a random scaling."
            }
            Self::FreezeThaw => {
                "Freeze-thaw pauses trials every 3 steps, extrapolates their curves, and resumes the most promising when a slot frees up; trials still paused when the budget runs out stay paused."
            }
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|choice| choice.slug() == slug)
    }

    fn build(self) -> atune::Result<Option<Arc<dyn Scheduler>>> {
        let ladder = || AshaPruner::new(1, STEPS, REDUCTION_FACTOR);
        Ok(Some(match self {
            Self::None => return Ok(None),
            Self::Median => Arc::new(MedianPruner::new()),
            Self::Asha => Arc::new(ladder()?),
            Self::Hyperband => Arc::new(HyperbandPruner::new(1, STEPS, REDUCTION_FACTOR)?),
            Self::Wilcoxon => Arc::new(WilcoxonPruner::new()),
            Self::Patient => Arc::new(Patient::new(1, Arc::new(MedianPruner::new()))),
            Self::Pbt => Arc::new(Pbt::new(POPULATION_INTERVAL)?),
            Self::Pb2 => Arc::new(Pb2::new(POPULATION_INTERVAL)?),
            Self::FreezeThaw => Arc::new(FreezeThaw::new(POPULATION_INTERVAL)?),
        }))
    }
}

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

/// What a run is configured with.
#[derive(Debug, Clone, PartialEq)]
pub struct RunConfig {
    /// The function to minimize.
    pub problem: Problem,
    /// The sampler proposing trials.
    pub sampler: SamplerChoice,
    /// The scheduler deciding on reports.
    pub scheduler: SchedulerChoice,
    /// The study seed.
    pub seed: u64,
    /// How many trials a run creates.
    pub budget: u64,
}

impl RunConfig {
    /// A browser demo run with the defaults: seed 42, 100 trials.
    #[must_use]
    pub const fn demo(
        problem: Problem,
        sampler: SamplerChoice,
        scheduler: SchedulerChoice,
    ) -> Self {
        Self {
            problem,
            sampler,
            scheduler,
            seed: DEFAULT_SEED,
            budget: DEFAULT_BUDGET,
        }
    }

    /// The same run from another study seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// The same run with another trial budget, raised to at least
    /// [`MIN_BUDGET`].
    #[must_use]
    pub const fn with_budget(mut self, budget: u64) -> Self {
        self.budget = clamp_budget(budget);
        self
    }

    /// Points per axis of the Grid sampler's lattice: the largest square the
    /// budget holds, at least 2 and at most [`MAX_GRID_SIDE`].
    #[must_use]
    pub const fn grid_side(&self) -> u64 {
        let side = self.budget.isqrt();
        if side < 2 {
            2
        } else if side > MAX_GRID_SIDE {
            MAX_GRID_SIDE
        } else {
            side
        }
    }

    /// The sampler's sentence for this run: [`SamplerChoice::description`],
    /// with Grid's lattice spelled out for the budget.
    #[must_use]
    pub fn sampler_note(&self) -> String {
        if self.sampler != SamplerChoice::Grid {
            return self.sampler.description().to_owned();
        }
        let side = self.grid_side();
        let points = side * side;
        let fit = match points.cmp(&self.budget) {
            core::cmp::Ordering::Equal => "the whole budget".to_owned(),
            core::cmp::Ordering::Less if self.budget.isqrt() > MAX_GRID_SIDE => format!(
                "the most atune's Grid enumerates, fewer than the {}-trial budget, so the run ends after them",
                self.budget
            ),
            core::cmp::Ordering::Less => format!(
                "the largest square lattice within the {}-trial budget, so the run ends after them",
                self.budget
            ),
            core::cmp::Ordering::Greater => format!(
                "more than the {}-trial budget, so the run stops before the lattice is complete",
                self.budget
            ),
        };
        let forks = if matches!(self.scheduler, SchedulerChoice::Pbt | SchedulerChoice::Pb2) {
            " A fork takes a trial number, so the lattice point of that number is skipped."
        } else {
            ""
        };
        format!(
            "Grid walks a {side} × {side} lattice over the box in a fixed order, one point per trial; the {points} points are {fit}.{forks}"
        )
    }

    /// Whether trials are simulated training runs that report every step
    /// (any scheduler, or DEHB's fidelities), rather than one evaluation.
    #[must_use]
    pub const fn trains(&self) -> bool {
        !matches!(self.scheduler, SchedulerChoice::None)
            || matches!(self.sampler, SamplerChoice::Dehb)
    }

    /// The scheduler's sentence for this run: [`SchedulerChoice::description`],
    /// with cart-pole's parameters named by what they are.
    #[must_use]
    pub fn scheduler_note(&self) -> String {
        let text = self.scheduler.description();
        if self.problem.is_learner() {
            text.replace("its x and y", "its log10 step size and log10 noise")
                .replace("the new x and y", "the new log10 step size and log10 noise")
        } else {
            text.to_owned()
        }
    }

    /// What one trial of this run is, as the page explains it.
    #[must_use]
    pub fn trial_note(&self) -> String {
        if self.problem.is_learner() {
            return self.policy_trial_note();
        }
        if !self.trains() {
            return "Each trial evaluates f(x, y) once, so its value is exact.".to_owned();
        }
        let ceiling = self.problem.ceiling();
        let start = if ceiling.abs() >= 10.0 {
            format!("{ceiling:.0}")
        } else {
            landscape::short(ceiling)
        };
        let mut note = format!(
            "Each trial is a simulated {STEPS}-step training run at its point: the loss starts near {start} and falls, with seeded noise, to exactly f(x, y) at step {STEPS}. A trial stopped early keeps its last reported loss, which lies above f(x, y); the heatmap draws it hollow."
        );
        if self.sampler.has_cost() && self.scheduler != SchedulerChoice::None {
            note.push(' ');
            note.push_str(self.scheduler.label());
            note.push_str(
                " ranks a single objective, so it leaves this two-objective CARBS study alone: every trial trains to the end.",
            );
        }
        note
    }

    /// [`Self::trial_note`] for cart-pole: every trial is a real training run.
    fn policy_trial_note(&self) -> String {
        let episodes = 2 * cartpole::DIRECTIONS;
        let mut note = format!(
            "Each trial is a full training run in your browser: Augmented Random Search trains a fresh linear policy for {STEPS} epochs of {} iterations, each iteration {episodes} episodes at the trial's step size and noise in {} random directions, and after every epoch evaluates it on {} fixed episodes. The trial's value is the mean shortfall from 500 steps over its epochs: the area above its learning curve.",
            cartpole::ITERATIONS,
            cartpole::DIRECTIONS,
            cartpole::EVAL_EPISODES,
        );
        if self.trains() {
            note.push_str(
                " The trial reports that mean so far after every epoch and checkpoints the policy's weights with it, so the scheduler decides on real learning curves: a pruned trial stops training, a PBT or PB2 fork trains on from its parent's weights and running mean with its own step size and noise, and Freeze-thaw resumes paused weights. A trial stopped early keeps its last reported value; the heatmap draws it hollow.",
            );
        } else {
            note.push_str(" It reports once, after the last epoch.");
        }
        if self.sampler.has_cost() && self.scheduler != SchedulerChoice::None {
            note.push(' ');
            note.push_str(self.scheduler.label());
            note.push_str(
                " ranks a single objective, so it leaves this two-objective CARBS study alone: every trial trains to the end.",
            );
        }
        note
    }

    /// The stable run identifier: `problem/sampler/scheduler`. Seed and
    /// budget are separate keys.
    #[must_use]
    pub fn key(&self) -> String {
        format!(
            "{}/{}/{}",
            self.problem.slug(),
            self.sampler.slug(),
            self.scheduler.slug()
        )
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
        let built = new_study(&config)?;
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
        self.best.and_then(|index| self.records.get(index))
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
        let built = new_study(&config)?;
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
    #[allow(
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
        let objectives = |performance: f64| {
            let mut values = vec![performance];
            values.extend(cost);
            values
        };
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
            study
                .tell(ctx, Outcome::from(objectives(value)))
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
            match ctx.report(step, &objectives(value)) {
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
        study
            .tell(ctx, Outcome::from(objectives(value)))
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

/// The declared space: continuous over each bound, or the stepped lattice the
/// Grid sampler enumerates.
fn space(config: &RunConfig) -> atune::Result<SpaceSchema> {
    let specs = config
        .problem
        .bounds()
        .iter()
        .map(|bound| {
            let distribution = if config.sampler == SamplerChoice::Grid {
                let step = (bound.high - bound.low) / grid_intervals(config);
                Distribution::float_step(bound.low, bound.high, step)?
            } else {
                Distribution::float(bound.low, bound.high)?
            };
            ParamSpec::new(bound.name, distribution)
        })
        .collect::<atune::Result<Vec<_>>>()?;
    SpaceSchema::new(specs)
}

/// The intervals per axis of Grid's lattice: one fewer than its points.
#[allow(
    clippy::cast_precision_loss,
    reason = "the side is at most 1024, exact in f64"
)]
fn grid_intervals(config: &RunConfig) -> f64 {
    (config.grid_side() - 1) as f64
}

/// Raises a requested budget to at least [`MIN_BUDGET`]; there is no upper
/// limit.
#[must_use]
pub const fn clamp_budget(budget: u64) -> u64 {
    if budget < MIN_BUDGET {
        MIN_BUDGET
    } else {
        budget
    }
}

/// A fresh study for a configuration, with its space and typed samplers.
struct NewStudy {
    study: Study,
    space: SpaceSchema,
    dehb: Option<Arc<Dehb>>,
    cmaes: Option<Arc<Cmaes>>,
}

fn new_study(config: &RunConfig) -> atune::Result<NewStudy> {
    let space = space(config)?;
    let BuiltSampler {
        sampler,
        dehb,
        cmaes,
    } = config.sampler.build(&space)?;
    let mut study_config = StudyConfig::new(config.problem.name())
        .with_seed(config.seed)
        .with_space(space.clone());
    if config.sampler.has_cost() {
        study_config = study_config.with_directions([Direction::Minimize, Direction::Minimize])?;
    }
    let mut builder = Study::builder()
        .sampler(sampler)
        .budget(Budget::trials(config.budget));
    if let Some(scheduler) = config.scheduler.build()? {
        builder = builder.scheduler(scheduler);
    }
    Ok(NewStudy {
        study: builder.create(study_config)?,
        space,
        dehb,
        cmaes,
    })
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
            assert!(run.reset().is_ok());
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
        assert!(run.select_sampler(SamplerChoice::Cmaes).is_ok());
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
        assert!(
            run.reconfigure(target.problem.clone(), target.sampler, target.scheduler)
                .is_ok()
        );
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
            let failed = run.study.view().map(|view| {
                view.all()
                    .filter(|trial| trial.state == TrialState::Failed)
                    .count()
            });
            assert_eq!(failed.ok(), Some(1));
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
