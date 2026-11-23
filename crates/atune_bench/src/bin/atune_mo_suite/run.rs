//! Parallel cell execution in stable input order.

use super::cell::Cell;
use super::cli::Config;
use atune_bench::nsga2_bench;
use atune_bench::nsga2_bench::{MoProblem, MoSearcher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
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
    let report =
        nsga2_bench::run_with_population(arm, problem, config.evaluations, seed, config.population)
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
    let work = build_work(config);
    let total = work.len();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<Cell, String>>>> =
        Mutex::new((0..total).map(|_| None).collect());
    let started = Instant::now();

    thread::scope(|scope| -> Result<(), String> {
        let mut workers = Vec::new();
        for _ in 0..config.jobs.min(total.max(1)) {
            workers.push(
                scope.spawn(|| run_worker(config, &work, &next, &done, &results, started, total)),
            );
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

fn build_work(config: &Config) -> Vec<(usize, MoSearcher, u64)> {
    let mut work = Vec::new();
    for problem in 0..config.problems.len() {
        for &arm in &config.arms {
            for offset in 0..config.seed_count {
                work.push((problem, arm, config.seed_start + offset));
            }
        }
    }
    work
}

fn run_worker(
    config: &Config,
    work: &[(usize, MoSearcher, u64)],
    next: &AtomicUsize,
    done: &AtomicUsize,
    results: &Mutex<Vec<Option<Result<Cell, String>>>>,
    started: Instant,
    total: usize,
) -> Result<(), String> {
    loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        let Some(&(problem, arm, seed)) = work.get(index) else {
            break;
        };
        let result = run_cell(config, problem, arm, seed);
        let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
        if let Ok(cell) = &result {
            log_cell(config, started, (finished, total), problem, arm, seed, cell);
        }
        store_result(results, index, result)?;
    }
    Ok(())
}

fn log_cell(
    config: &Config,
    started: Instant,
    progress: (usize, usize),
    problem: usize,
    arm: MoSearcher,
    seed: u64,
    cell: &Cell,
) {
    let (finished, total) = progress;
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

fn store_result(
    results: &Mutex<Vec<Option<Result<Cell, String>>>>,
    index: usize,
    result: Result<Cell, String>,
) -> Result<(), String> {
    let mut slots = results
        .lock()
        .map_err(|_| "cell result slots mutex poisoned".to_owned())?;
    if let Some(slot) = slots.get_mut(index) {
        *slot = Some(result);
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli;

    fn small_config() -> Config {
        cli::parse(
            [
                "--problems",
                "zdt1:2",
                "--arms",
                "random",
                "--evaluations",
                "8",
                "--population",
                "4",
                "--seeds",
                "40,2",
                "--jobs",
                "2",
            ]
            .map(str::to_owned),
        )
        .expect("valid test configuration")
        .expect("not help")
    }

    #[test]
    fn build_work_keeps_problem_arm_seed_order() {
        let mut config = small_config();
        config.problems.push(config.problems[0].clone());
        config.arms.push(MoSearcher::Tpe);
        config.seed_count = 2;

        assert_eq!(
            build_work(&config),
            [
                (0, MoSearcher::Random, 40),
                (0, MoSearcher::Random, 41),
                (0, MoSearcher::Tpe, 40),
                (0, MoSearcher::Tpe, 41),
                (1, MoSearcher::Random, 40),
                (1, MoSearcher::Random, 41),
                (1, MoSearcher::Tpe, 40),
                (1, MoSearcher::Tpe, 41),
            ]
        );
    }

    #[test]
    fn run_all_returns_cells_in_work_order() {
        let results = run_all(&small_config()).expect("all small cells run");
        let identities: Vec<_> = results
            .iter()
            .map(|cell| (cell.problem, cell.arm, cell.seed))
            .collect();

        assert_eq!(
            identities,
            [(0, MoSearcher::Random, 40), (0, MoSearcher::Random, 41),]
        );
        assert!(results.iter().all(|cell| cell.evaluations == 8));
    }

    #[test]
    fn run_all_with_no_work_returns_no_cells() {
        let mut config = small_config();
        config.problems.clear();

        assert!(run_all(&config).expect("empty work completes").is_empty());
    }

    #[test]
    fn worker_records_cell_errors_and_stops_at_end_of_work() {
        let config = small_config();
        let work = [(usize::MAX, MoSearcher::Random, 40)];
        let next = AtomicUsize::new(0);
        let done = AtomicUsize::new(0);
        let results = Mutex::new(vec![None]);

        run_worker(&config, &work, &next, &done, &results, Instant::now(), 1)
            .expect("cell failures are collected as results");

        assert_eq!(done.load(Ordering::Relaxed), 1);
        let slots = results.into_inner().expect("healthy result slots");
        assert_eq!(slots.len(), 1);
        assert_eq!(
            slots[0]
                .as_ref()
                .expect("worker stored its result")
                .as_ref()
                .expect_err("invalid problem is an error"),
            &format!("no problem #{}", usize::MAX)
        );
    }

    #[test]
    fn store_result_replaces_a_slot_and_ignores_out_of_range_index() {
        let results = Mutex::new(vec![None]);
        store_result(&results, 0, Err("first".to_owned())).expect("slot is healthy");
        store_result(&results, 0, Err("replacement".to_owned())).expect("slot is healthy");
        store_result(&results, 1, Err("outside".to_owned())).expect("out-of-range is ignored");

        let slots = results.into_inner().expect("healthy result slots");
        assert_eq!(slots.len(), 1);
        assert_eq!(
            slots[0]
                .as_ref()
                .expect("replacement result is present")
                .as_ref()
                .expect_err("the stored value remains an error"),
            "replacement"
        );
    }

    #[test]
    fn store_result_reports_a_poisoned_mutex() {
        let results = Mutex::new(vec![None]);
        let _ = thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _guard = results.lock().expect("fresh result slots");
                    panic!("poison result slots");
                })
                .join()
        });

        assert_eq!(
            store_result(&results, 0, Err("failure".to_owned())).unwrap_err(),
            "cell result slots mutex poisoned"
        );
    }
}
