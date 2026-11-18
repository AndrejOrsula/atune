//! The `atune_showcase` binary.
//!
//! In the browser (`trunk build`, `data-bin="atune_showcase"`) it starts the
//! live demo. Natively it runs every problem (`CartPole`, the four built-in
//! functions and the default custom formula), sampler, and scheduler
//! combination the page offers to completion and prints one summary line per
//! run, including the sequence digest the browser build exposes as
//! `data-digest`, so the two can be compared. With `--trials` it also prints every trial as the page's trial
//! table formats it. `--seed N` and `--budget N` run every combination from
//! another study seed or trial budget, as the page's Seed and Trials fields
//! do (the defaults are 42 and 100). `--run function/sampler/scheduler`, given
//! once or more, runs only those combinations.
#[cfg(not(target_arch = "wasm32"))]
use atune_showcase::controller;
#[cfg(target_arch = "wasm32")]
use atune_showcase::web;
#[cfg(not(target_arch = "wasm32"))]
use std::env;
#[cfg(not(target_arch = "wasm32"))]
use std::process::ExitCode;

#[cfg(target_arch = "wasm32")]
fn main() {
    web::start();
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> ExitCode {
    use atune_showcase::controller::{
        Controller, DEFAULT_BUDGET, DEFAULT_SEED, RunConfig, SamplerChoice, SchedulerChoice, Status,
    };
    use atune_showcase::landscape::Landscape;
    use atune_showcase::problem::Problem;

    let mut trials = false;
    let mut seed = DEFAULT_SEED;
    let mut budget = DEFAULT_BUDGET;
    let mut only: Vec<String> = Vec::new();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = |name: &str| match args.next().map(|value| value.parse::<u64>()) {
            Some(Ok(value)) => Ok(value),
            _ => Err(format!("{name} needs a whole number")),
        };
        let parsed = match arg.as_str() {
            "--trials" => {
                trials = true;
                Ok(())
            }
            "--seed" => number("--seed").map(|value| seed = value),
            "--budget" => number("--budget").map(|value| budget = controller::clamp_budget(value)),
            "--run" => args
                .next()
                .map(|key| only.push(key))
                .ok_or_else(|| "--run needs a function/sampler/scheduler key".to_owned()),
            other => Err(format!("unknown argument {other}")),
        };
        if let Err(message) = parsed {
            eprintln!("atune_showcase: {message}");
            return ExitCode::FAILURE;
        }
    }
    let problems = Problem::BUILT_IN
        .into_iter()
        .chain([Problem::new_with_custom(Landscape::new())]);
    for problem in problems {
        for sampler in SamplerChoice::ALL {
            for scheduler in SchedulerChoice::ALL {
                let config = RunConfig::new_with_demo(problem.clone(), sampler, scheduler)
                    .with_seed(seed)
                    .with_budget(budget);
                let key = config.key();
                if !only.is_empty() && !only.contains(&key) {
                    continue;
                }
                let mut controller = match Controller::try_new(config.clone()) {
                    Ok(controller) => controller,
                    Err(error) => {
                        eprintln!("{key}: {error}");
                        return ExitCode::FAILURE;
                    }
                };
                controller.start();
                while controller.tick() {}
                if let Status::Failed(message) = controller.status() {
                    eprintln!("{key}: {message}");
                    return ExitCode::FAILURE;
                }
                if trials {
                    for record in controller.records() {
                        let params: Vec<String> =
                            record.params.iter().map(|v| format!("{v:.4}")).collect();
                        let best = record
                            .best_so_far
                            .map_or_else(|| "—".to_owned(), |best| format!("{best:.4}"));
                        println!(
                            "{key}\t{}\t{}\t{:.4}\t{best}\t{}\t{}",
                            record.number,
                            params.join("\t"),
                            record.value,
                            record.outcome_text(),
                            record.sampler_seed
                        );
                    }
                }
                let best = controller.best().map_or(f64::NAN, |best| best.value);
                println!(
                    "run={key} seed={} budget={} trials={} best={best:.6} digest={:016x}",
                    config.seed,
                    config.budget,
                    controller.records().len(),
                    controller.sequence_digest()
                );
            }
        }
    }
    ExitCode::SUCCESS
}
