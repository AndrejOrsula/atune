use super::POPULATION;
use super::mo_problem::MoProblem;
use super::mo_report::MoReport;
use super::mo_searcher::MoSearcher;
use atune_core::Result;
use atune_core::clock::ManualClock;
use atune_core::objective::Outcome;
use atune_core::objective::TrialCtx;
use atune_core::space::Assignment;
use atune_core::study::Budget;
use atune_core::study::Study;
use atune_core::study::StudyConfig;
use std::sync::Arc;

// ====================================================================== the driver

/// Runs `searcher` on `problem` for `budget` trials under study seed `seed`, with
/// the default [`POPULATION`].
///
/// # Errors
///
/// As [`run_with_population`].
pub fn run(searcher: MoSearcher, problem: &MoProblem, budget: u64, seed: u64) -> Result<MoReport> {
    run_with_population(searcher, problem, budget, seed, POPULATION)
}

/// [`run`] with an explicit NSGA-II/NSGA-III population size (ignored by the
/// samplers that have no population).
///
/// Drives the **real** [`Study`] loop — single worker,
/// [`ManualClock`], [`MemStorage`](atune_core::storage::MemStorage) — rather than
/// the sampler seam directly, for the same reason
/// [`cmaes_bench`](crate::cmaes_bench) does: a stateful sampler only learns
/// through [`after_trial`](atune_core::sampler::Sampler::after_trial), which
/// [`harness::optimize`](crate::harness::optimize) deliberately never calls. It
/// is also the only way to exercise
/// [`record_constraints`](TrialCtx::record_constraints), which is a study-loop
/// facility.
///
/// # Errors
///
/// Whatever the study reports: a malformed space, a refused population size, or
/// a constraint value the loop rejects (the built-in problems never produce one).
pub fn run_with_population(
    searcher: MoSearcher,
    problem: &MoProblem,
    budget: u64,
    seed: u64,
    population: usize,
) -> Result<MoReport> {
    let config = StudyConfig::new(problem.name())
        .with_seed(seed)
        .with_directions(problem.directions())?
        .with_space(problem.schema().clone());
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(searcher.build(population)?)
        .budget(Budget::new_with_trials(budget))
        .create(config)?;

    let evaluated = problem.clone();
    study.optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
        let mut point = Assignment::new();
        for spec in evaluated.schema() {
            let value = ctx.suggest_declared(spec.name())?;
            point.insert(spec.name(), value);
        }
        let constraints = evaluated.constraints(&point);
        if !constraints.is_empty() {
            ctx.record_constraints(&constraints)?;
        }
        Ok(evaluated.eval(&point).into())
    })?;

    report_from_study(problem, &study, searcher.label())
}

/// Reads a finished run back out of storage.
fn report_from_study(problem: &MoProblem, study: &Study, label: &str) -> Result<MoReport> {
    let view = study.view()?;
    let mut values = Vec::new();
    let mut constraints = Vec::new();
    for trial in view.completed() {
        let Some(objective) = trial.objective_value() else {
            continue;
        };
        values.push(objective.to_vec());
        if problem.is_constrained() {
            constraints.push(study.trial_constraints(trial.id)?.unwrap_or_default());
        }
    }

    // The framework's own answer, verbatim: `Study::pareto_front` attaches each
    // trial's recorded constraints and ranks by `constrained_dominates`, so this
    // is the front a user reads — feasibility included, not imposed here.
    let mut front = Vec::new();
    let mut front_constraints = Vec::new();
    for trial in study.pareto_front()? {
        let Some(objective) = trial.objective_value() else {
            continue;
        };
        front.push(objective.to_vec());
        front_constraints.push(trial.constraints.clone());
    }

    Ok(MoReport {
        label: label.to_owned(),
        directions: problem.directions(),
        values,
        constraints,
        front,
        front_constraints,
    })
}
