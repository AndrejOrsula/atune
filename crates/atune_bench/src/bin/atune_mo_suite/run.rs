//! Parallel cell execution in stable input order.

use super::cell::Cell;
use super::cli::Config;
use atune_bench::nsga2_bench::{MoProblem, MoSearcher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Runs one cell.
fn run_cell(
    config: &Config,
    problem_index: usize,
    arm: MoSearcher,
    seed: u64,
) -> Result<Cell, String> {
    let problem = config
        .problems
        .get(problem_index)
        .ok_or_else(|| format!("no problem #{problem_index}"))?;
    let context =
        |err: atune_core::Error| format!("{} {} seed {seed}: {err}", problem.name(), arm.label());
    let started = Instant::now();
    let report = atune_bench::nsga2_bench::run_with_population(
        arm,
        problem,
        config.evaluations,
        seed,
        config.population,
    )
    .map_err(context)?;
    let hypervolume = report.hypervolume(problem.reference()).map_err(context)?;
    let hypervolume_wide = report
        .hypervolume(&problem.wide_reference())
        .map_err(context)?;
    Ok(Cell {
        problem: problem_index,
        arm,
        seed,
        hypervolume,
        hypervolume_wide,
        convergence: report.convergence(problem),
        igd: report.inverted_generational_distance(problem),
        front_size: report.front_size(),
        evaluations: report.evaluations(),
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// Runs every cell on `config.jobs` threads; cells come back in
/// (problem, arm, seed) order whatever the scheduling.
pub(super) fn run_all(config: &Config) -> Result<Vec<Cell>, String> {
    let mut work = Vec::new();
    for problem in 0..config.problems.len() {
        for &arm in &config.arms {
            for offset in 0..config.seed_count {
                work.push((problem, arm, config.seed_start + offset));
            }
        }
    }
    let total = work.len();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<Cell, String>>>> =
        Mutex::new((0..total).map(|_| None).collect());
    let started = Instant::now();

    std::thread::scope(|scope| -> Result<(), String> {
        let mut workers = Vec::new();
        for _ in 0..config.jobs.min(total.max(1)) {
            workers.push(scope.spawn(|| -> Result<(), String> {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(problem, arm, seed)) = work.get(index) else {
                        break;
                    };
                    let result = run_cell(config, problem, arm, seed);
                    let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Ok(cell) = &result {
                        eprintln!(
                            "[{finished}/{total} {:.0}s] {} {} seed {seed}: hv {:.6} hv_wide {:.6} gd {:.4e} ({:.1}s)",
                            started.elapsed().as_secs_f64(),
                            config.problems.get(problem).map_or("?", MoProblem::name),
                            arm.label(),
                            cell.hypervolume,
                            cell.hypervolume_wide,
                            cell.convergence,
                            cell.seconds,
                        );
                    }
                    let mut slots = results
                        .lock()
                        .map_err(|_| "cell result slots mutex poisoned".to_owned())?;
                    if let Some(slot) = slots.get_mut(index) {
                        *slot = Some(result);
                    }
                }
                Ok(())
            }));
        }
        let mut worker_error = None;
        for worker in workers {
            match worker.join() {
                Ok(Ok(())) => {}
                Ok(Err(message)) => {
                    worker_error.get_or_insert(message);
                }
                Err(_) => {
                    worker_error
                        .get_or_insert_with(|| "a multi-objective worker panicked".to_owned());
                }
            }
        }
        if let Some(message) = worker_error {
            return Err(message);
        }
        Ok(())
    })?;

    collect_results(results)
}

/// Returns each cell in its input position and rejects poisoned or missing slots.
pub(super) fn collect_results(
    results: Mutex<Vec<Option<Result<Cell, String>>>>,
) -> Result<Vec<Cell>, String> {
    results
        .into_inner()
        .map_err(|_| "cell result slots mutex poisoned while collecting results".to_owned())?
        .into_iter()
        .map(|slot| slot.ok_or_else(|| "a cell never ran".to_owned())?)
        .collect()
}
