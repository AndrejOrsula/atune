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
    native::run()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::{ExitCode, controller, env};
    use atune_showcase::controller::{
        Controller, DEFAULT_BUDGET, DEFAULT_SEED, RunConfig, SamplerChoice, SchedulerChoice, Status,
    };
    use atune_showcase::landscape::Landscape;
    use atune_showcase::problem::Problem;

    struct Options {
        trials: bool,
        seed: u64,
        budget: u64,
        only: Vec<String>,
    }

    pub(super) fn run() -> ExitCode {
        let options = match parse_args(env::args().skip(1)) {
            Ok(options) => options,
            Err(message) => {
                eprintln!("atune_showcase: {message}");
                return ExitCode::FAILURE;
            }
        };
        execute(&options)
    }

    fn parse_args(arguments: impl Iterator<Item = String>) -> Result<Options, String> {
        let mut options = Options {
            trials: false,
            seed: DEFAULT_SEED,
            budget: DEFAULT_BUDGET,
            only: Vec::new(),
        };
        let mut arguments = arguments;
        while let Some(argument) = arguments.next() {
            parse_argument(&argument, &mut arguments, &mut options)?;
        }
        Ok(options)
    }

    fn parse_argument(
        argument: &str,
        arguments: &mut impl Iterator<Item = String>,
        options: &mut Options,
    ) -> Result<(), String> {
        match argument {
            "--trials" => {
                options.trials = true;
                Ok(())
            }
            "--seed" => parse_number(arguments, "--seed").map(|seed| options.seed = seed),
            "--budget" => parse_number(arguments, "--budget")
                .map(|budget| options.budget = controller::clamp_budget(budget)),
            "--run" => arguments
                .next()
                .map(|key| options.only.push(key))
                .ok_or_else(|| "--run needs a function/sampler/scheduler key".to_owned()),
            other => Err(format!("unknown argument {other}")),
        }
    }

    fn parse_number(
        arguments: &mut impl Iterator<Item = String>,
        name: &str,
    ) -> Result<u64, String> {
        match arguments.next().map(|value| value.parse::<u64>()) {
            Some(Ok(value)) => Ok(value),
            _ => Err(format!("{name} needs a whole number")),
        }
    }

    fn execute(options: &Options) -> ExitCode {
        let problems = Problem::BUILT_IN
            .into_iter()
            .chain([Problem::new_with_custom(Landscape::new())]);
        for problem in problems {
            if let Err(message) = execute_problem(&problem, options) {
                eprintln!("{message}");
                return ExitCode::FAILURE;
            }
        }
        ExitCode::SUCCESS
    }

    fn execute_problem(problem: &Problem, options: &Options) -> Result<(), String> {
        for sampler in SamplerChoice::ALL {
            for scheduler in SchedulerChoice::ALL {
                let config = RunConfig::new_with_demo(problem.clone(), sampler, scheduler)
                    .with_seed(options.seed)
                    .with_budget(options.budget);
                let key = config.key();
                if selected(&options.only, &key) {
                    execute_run(&config, options.trials)?;
                }
            }
        }
        Ok(())
    }

    fn selected(only: &[String], key: &str) -> bool {
        only.is_empty() || only.contains(&key.to_owned())
    }

    fn execute_run(config: &RunConfig, trials: bool) -> Result<(), String> {
        let key = config.key();
        let mut controller =
            Controller::try_new(config.clone()).map_err(|error| format!("{key}: {error}"))?;
        controller.start();
        while controller.tick() {}
        if let Status::Failed(message) = controller.status() {
            return Err(format!("{key}: {message}"));
        }
        if trials {
            print_trials(&controller, &key);
        }
        print_summary(&controller, config, &key);
        Ok(())
    }

    fn print_trials(controller: &Controller, key: &str) {
        for record in controller.records() {
            let params: Vec<String> = record.params.iter().map(|v| format!("{v:.4}")).collect();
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

    fn print_summary(controller: &Controller, config: &RunConfig, key: &str) {
        let best = controller.best().map_or(f64::NAN, |best| best.value);
        println!(
            "run={key} seed={} budget={} trials={} best={best:.6} digest={:016x}",
            config.seed,
            config.budget,
            controller.records().len(),
            controller.sequence_digest()
        );
    }

    #[cfg(test)]
    mod tests {
        use super::{DEFAULT_BUDGET, DEFAULT_SEED, parse_args, selected};

        fn arguments<'a>(values: &'a [&'a str]) -> impl Iterator<Item = String> + 'a {
            values.iter().map(|value| (*value).to_owned())
        }

        #[test]
        fn no_options_keep_trial_rows_off_and_use_the_documented_defaults() {
            let options = parse_args(arguments(&[])).expect("empty arguments are valid");

            assert!(!options.trials);
            assert_eq!(options.seed, DEFAULT_SEED);
            assert_eq!(options.budget, DEFAULT_BUDGET);
            assert_eq!(options.only, Vec::<String>::new());
        }

        #[test]
        fn trials_option_enables_trial_rows() {
            let options = parse_args(arguments(&["--trials"])).expect("--trials is a valid option");

            assert!(options.trials);
        }

        #[test]
        fn run_selection_accepts_all_when_unfiltered_and_only_requested_keys() {
            let only = vec!["rastrigin/random/none".to_owned()];

            assert!(selected(&[], "ackley/tpe/asha"));
            assert!(selected(&only, "rastrigin/random/none"));
            assert!(!selected(&only, "ackley/tpe/asha"));
        }
    }
}
