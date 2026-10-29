//! Run configuration, declared-space construction, and study assembly.

use std::sync::Arc;

use atune::sampler::{Cmaes, Dehb};
use atune::space::{Distribution, ParamSpec, SpaceSchema};
use atune::{Budget, Direction, Study, StudyConfig};
use atune_core::space::MAX_GRID_POINTS;

use crate::cartpole;
use crate::landscape;
use crate::problem::Problem;
use crate::training::STEPS;

use super::sampler::BuiltSampler;
use super::{SamplerChoice, SchedulerChoice};

/// The public seed every demo run starts from.
pub const DEFAULT_SEED: u64 = 42;

/// The browser demo's default trial budget.
pub const DEFAULT_BUDGET: u64 = 100;

/// The smallest trial budget the page offers: a 2 × 2 Grid lattice.
///
/// A budget has no upper limit: GP-EI, CARBS and the model map fit their
/// Gaussian processes to the most recent `atune::gp::MAX_TRAIN` trials, and PB2
/// fits its model to the newest `atune::pb2::MAX_OBSERVATIONS` improvement rows,
/// so a trial's model-fitting cost stops growing there.
pub const MIN_BUDGET: u64 = 4;

/// The most points per axis of Grid's lattice: the side of the largest square
/// within atune's grid bound, [`MAX_GRID_POINTS`] (2²⁰, so 1024).
pub const MAX_GRID_SIDE: u64 = MAX_GRID_POINTS.isqrt();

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
    pub const fn new_with_demo(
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
                Distribution::try_new_with_stepped_float(bound.low, bound.high, step)?
            } else {
                Distribution::try_new_with_float(bound.low, bound.high)?
            };
            ParamSpec::try_new(bound.name, distribution)
        })
        .collect::<atune::Result<Vec<_>>>()?;
    SpaceSchema::try_new(specs)
}

/// The intervals per axis of Grid's lattice: one fewer than its points.
#[expect(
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
pub(super) struct NewStudy {
    pub(super) study: Study,
    pub(super) space: SpaceSchema,
    pub(super) dehb: Option<Arc<Dehb>>,
    pub(super) cmaes: Option<Arc<Cmaes>>,
}

pub(super) fn try_new_study(config: &RunConfig) -> atune::Result<NewStudy> {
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
        .budget(Budget::new_with_trials(config.budget));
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
