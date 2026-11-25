#![forbid(unsafe_code)]
//! `atune-bench` — the human-facing curve printer.
//!
//! Runs every built-in sampler on every standard problem for a fixed budget and
//! a small fan of seeds, then prints the mean best-value curve (downsampled) and
//! a summary of the final gap to the known optimum. This is the
//! `cargo bench`-style entry point a person reads; the regression test is what
//! CI enforces.
//!
//! ```text
//! cargo run -p atune_bench --bin atune-bench           # default budget/seeds
//! cargo run -p atune_bench --bin atune-bench -- 300 8  # budget=300, seeds=0..8
//! ```
//!
//! A second section prints the **multi-fidelity** curve: DEHB against
//! full-fidelity baselines on the *resource-unit* axis, because a
//! multi-fidelity sampler compared at a matched trial count is being handed
//! `max/min` times the compute (`atune_bench::dehb_bench`).
//!
//! With `ATUNE_BENCH_JSON=<path>` set, the same numbers are additionally
//! written as a JSON artifact — final gaps per (problem, sampler) and the
//! multi-fidelity incumbents — so a documentation page quoting them can cite a
//! committed file instead of transcribed stdout.

use atune_bench::dehb_bench::{DeKnobs, MultiFidelity};
use atune_bench::{Problem, SamplerKind, dehb_bench};
use core::fmt::Display;
use core::str::FromStr;
use serde_json::json;
use std::process::ExitCode;
use std::{env, fs};

/// The default number of trials per run.
const DEFAULT_BUDGET: usize = 200;

/// The default number of seeds to average over.
const DEFAULT_SEEDS: u64 = 8;

/// The default resource budget of the multi-fidelity section, in fidelity units.
const DEFAULT_UNIT_BUDGET: u64 = 1440;

/// The problems the printer sweeps, built fresh each run.
fn problems() -> Vec<Problem> {
    vec![
        Problem::new_with_sphere(2),
        Problem::new_with_sphere(5),
        Problem::new_with_shifted_sphere(2),
        Problem::new_with_shifted_sphere(5),
        Problem::new_with_rastrigin(2),
        Problem::new_with_ackley(2),
        Problem::new_with_branin(),
    ]
}

/// The mean best-value curve of `kind` on `problem` over `seeds` seeds.
fn mean_curve(
    kind: SamplerKind,
    problem: &Problem,
    budget: usize,
    seeds: u64,
) -> Result<Vec<f64>, String> {
    let mut acc = vec![0.0; budget];
    for seed in 0..seeds {
        let curve = atune_bench::optimize(&*kind.build(), problem, seed, budget)
            .map_err(|e| e.to_string())?;
        for (a, v) in acc.iter_mut().zip(curve.values()) {
            *a += *v;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "the seed count is a handful; no precision is lost"
    )]
    let n = seeds.max(1) as f64;
    for a in &mut acc {
        *a /= n;
    }
    Ok(acc)
}

/// Prints a downsampled curve as `trial:value` cells.
fn print_curve(label: &str, curve: &[f64]) {
    let n = curve.len();
    if n == 0 {
        return;
    }
    // Eight checkpoints across the budget, always including the last.
    let mut marks: Vec<usize> = (0..8).map(|i| i * n / 8).collect();
    marks.push(n - 1);
    marks.dedup();
    let cells: Vec<String> = marks
        .iter()
        .map(|&i| format!("{}:{:.4e}", i + 1, curve[i]))
        .collect();
    println!("    {label:<7} {}", cells.join("  "));
}

/// The usage line, printed with any argument complaint so the reader does not
/// have to guess the shape from the error alone.
const USAGE: &str = "usage: atune_bench [BUDGET] [SEEDS]   (both positive integers)";

/// Parses one optional positional argument, or says exactly why it could not.
///
/// A *missing* argument keeps its documented default; a *malformed* one is an
/// error. Silently substituting the default for nonsense was the real defect:
/// `atune_bench 1e4` printed a full, plausible sweep at the default budget, and
/// nothing in the output said the number the caller typed had been discarded.
///
/// # Errors
///
/// A message naming the argument, the value, and what was expected.
fn positional<T>(raw: Option<String>, name: &str, default: T) -> Result<T, String>
where
    T: FromStr + PartialEq + From<u8>,
    T::Err: Display,
{
    let Some(raw) = raw else {
        return Ok(default);
    };
    match raw.parse::<T>() {
        Ok(value) if value == T::from(0) => {
            Err(format!("{name} must be at least 1, got `{raw}`\n{USAGE}"))
        }
        Ok(value) => Ok(value),
        Err(err) => Err(format!(
            "{name} `{raw}` is not a positive integer: {err}\n{USAGE}"
        )),
    }
}

/// Runs the sweep and prints it.
fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let budget = positional(args.next(), "BUDGET", DEFAULT_BUDGET)?;
    let seeds = positional(args.next(), "SEEDS", DEFAULT_SEEDS)?;
    if let Some(extra) = args.next() {
        return Err(format!("unexpected argument `{extra}`\n{USAGE}"));
    }

    println!(
        "atune sampler benchmark — budget {budget} trials, mean of {seeds} seeds\n\
         curves are best-so-far (minimizing); each cell is trial:value\n"
    );

    let mut single = Vec::new();
    for problem in problems() {
        single.push(run_problem(&problem, budget, seeds)?);
        println!();
    }
    let multi = multi_fidelity(seeds)?;
    write_json_artifact(budget, seeds, &single, &multi)
}

fn run_problem(problem: &Problem, budget: usize, seeds: u64) -> Result<serde_json::Value, String> {
    println!(
        "{} (dim {}, optimum {:.6})",
        problem.name(),
        problem.dimension(),
        problem.optimum()
    );
    let mut finals = Vec::new();
    for kind in SamplerKind::ALL {
        let curve = mean_curve(kind, problem, budget, seeds)?;
        let final_best = curve.last().copied().unwrap_or(f64::INFINITY);
        print_curve(kind.label(), &curve);
        finals.push((kind, final_best));
    }
    print_verdicts(problem, &finals);
    let gaps = finals
        .iter()
        .map(|(kind, value)| (kind.label().to_owned(), json!(value - problem.optimum())))
        .collect::<serde_json::Map<_, _>>();
    let record = json!({
        "problem": problem.name(),
        "dimension": problem.dimension(),
        "optimum": problem.optimum(),
        "final_gap": gaps,
    });
    Ok(record)
}

fn print_verdicts(problem: &Problem, finals: &[(SamplerKind, f64)]) {
    // A one-line verdict per sampler: the final gap to optimum, and whether
    // the learning/quasi-random samplers beat uniform random.
    let random = finals
        .iter()
        .find(|(kind, _)| *kind == SamplerKind::Random)
        .map_or(f64::INFINITY, |(_, value)| *value);
    for (kind, value) in finals {
        let gap = value - problem.optimum();
        let verdict = if *kind == SamplerKind::Random {
            String::new()
        } else if *value < random {
            format!("  (beats random by {:.4e})", random - value)
        } else {
            "  (DID NOT beat random)".to_owned()
        };
        println!("      {:<7} final gap {gap:.4e}{verdict}", kind.label());
    }
}

/// Writes the machine-readable half when `ATUNE_BENCH_JSON` names a path.
///
/// The printer's stdout stays the human surface; this file exists so a page
/// quoting the numbers can point at a committed artifact. Absent the variable,
/// nothing is written — the ordinary test-gate invocations stay side-effect
/// free.
fn write_json_artifact(
    budget: usize,
    seeds: u64,
    single: &[serde_json::Value],
    multi_fidelity: &[serde_json::Value],
) -> Result<(), String> {
    let Ok(path) = env::var("ATUNE_BENCH_JSON") else {
        return Ok(());
    };
    let artifact = json!({
        "budget": budget,
        "seeds": seeds,
        "unit_budget": DEFAULT_UNIT_BUDGET,
        "single_fidelity": single,
        "multi_fidelity": multi_fidelity,
    });
    let mut text = serde_json::to_string_pretty(&artifact).map_err(|e| e.to_string())?;
    text.push('\n');
    fs::write(&path, text).map_err(|e| format!("writing `{path}`: {e}"))?;
    println!("json artifact: {path}");
    Ok(())
}

/// Prints the multi-fidelity section: DEHB against full-fidelity searchers at a
/// matched **resource-unit** budget. Returns the same numbers as JSON rows for
/// the optional artifact.
///
/// Each line is a searcher's mean incumbent — the true value of the best
/// configuration it evaluated at the full budget — so the numbers are comparable
/// across searchers that spend their units very differently.
fn multi_fidelity(seeds: u64) -> Result<Vec<serde_json::Value>, String> {
    println!(
        "multi-fidelity — budget {DEFAULT_UNIT_BUDGET} fidelity units, mean of {seeds} seeds\n\
         quality is the true value of the best configuration evaluated at the FULL budget\n"
    );
    let problems = [
        ("bowl", MultiFidelity::try_new_with_bowl()),
        ("rugged", MultiFidelity::try_new_with_rugged()),
        ("wide-bowl", MultiFidelity::try_new_with_wide_bowl()),
    ];
    let mut sections = Vec::new();
    for (label, built) in problems {
        let problem = built.map_err(|e| e.to_string())?;
        let ladder = problem.fidelities().map_err(|e| e.to_string())?;
        println!("{label} ({}, ladder {ladder:?})", problem.name());
        let mut rows: Vec<(String, f64, f64)> = Vec::new();
        for seed in 0..seeds.max(1) {
            let dehb = dehb_bench::run_dehb(&problem, DeKnobs::new(), DEFAULT_UNIT_BUDGET, seed)
                .map_err(|e| e.to_string())?;
            accumulate(&mut rows, "dehb", dehb.incumbent_true, dehb.evaluations());
            for kind in [SamplerKind::Random, SamplerKind::Tpe] {
                let run = dehb_bench::run_full_fidelity(&problem, kind, DEFAULT_UNIT_BUDGET, seed)
                    .map_err(|e| e.to_string())?;
                accumulate(
                    &mut rows,
                    kind.label(),
                    run.incumbent_true,
                    run.evaluations(),
                );
            }
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "the seed count is a handful; no precision is lost"
        )]
        let n = seeds.max(1) as f64;
        for (name, total, evals) in &rows {
            println!(
                "    {name:<7} mean incumbent {:.4e}   ({:.0} evaluations per run)",
                total / n,
                evals / n
            );
        }
        sections.push(json!({
            "label": label,
            "problem": problem.name(),
            "ladder": ladder,
            "mean_incumbent": rows
                .iter()
                .map(|(name, total, _)| (name.clone(), json!(total / n)))
                .collect::<serde_json::Map<_, _>>(),
            "mean_evaluations": rows
                .iter()
                .map(|(name, _, evals)| (name.clone(), json!(evals / n)))
                .collect::<serde_json::Map<_, _>>(),
        }));
        println!();
    }
    Ok(sections)
}

/// Folds one run into the per-searcher accumulator, preserving insertion order.
#[expect(
    clippy::cast_precision_loss,
    reason = "an evaluation count is far below 2^53"
)]
fn accumulate(rows: &mut Vec<(String, f64, f64)>, label: &str, value: f64, evaluations: usize) {
    if let Some(row) = rows.iter_mut().find(|(name, _, _)| name == label) {
        row.1 += value;
        row.2 += evaluations as f64;
    } else {
        rows.push((label.to_owned(), value, evaluations as f64));
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("atune-bench: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_BUDGET, DEFAULT_SEEDS};
    use atune_bench::{Problem, SamplerKind};
    use serde_json::json;
    use std::env;
    use std::process::Command;

    #[test]
    fn a_missing_argument_keeps_its_documented_default() {
        assert_eq!(
            super::positional(None, "BUDGET", DEFAULT_BUDGET).unwrap(),
            DEFAULT_BUDGET
        );
        assert_eq!(
            super::positional(None, "SEEDS", DEFAULT_SEEDS).unwrap(),
            DEFAULT_SEEDS
        );
    }

    #[test]
    fn a_valid_argument_parses_to_exactly_that_value() {
        assert_eq!(
            super::positional(Some("300".to_owned()), "BUDGET", DEFAULT_BUDGET).unwrap(),
            300
        );
        assert_eq!(
            super::positional(Some("1".to_owned()), "SEEDS", DEFAULT_SEEDS).unwrap(),
            1
        );
    }

    /// The defect this closes: each of these used to print a full, plausible
    /// sweep at the default budget, with nothing saying the typed number had
    /// been thrown away.
    #[test]
    fn a_malformed_argument_is_an_error_naming_the_input_not_the_default() {
        for raw in ["1e4", "abc", "-5", "3.5", "200 ", ""] {
            let err = super::positional(Some(raw.to_owned()), "BUDGET", DEFAULT_BUDGET)
                .expect_err("a malformed argument must not become the default");
            assert!(
                err.contains(raw) || raw.is_empty(),
                "the message must quote the offending input: {err}"
            );
            assert!(
                err.contains("BUDGET"),
                "the message must name the argument: {err}"
            );
            assert!(err.contains("usage:"), "the message must show usage: {err}");
        }
    }

    /// Zero is parseable and useless: a budget of zero runs nothing and a seed
    /// count of zero averages nothing, so it is rejected rather than obeyed.
    #[test]
    fn zero_is_rejected_rather_than_silently_running_nothing() {
        let err = super::positional(Some("0".to_owned()), "SEEDS", DEFAULT_SEEDS).unwrap_err();
        assert!(err.contains("at least 1"), "{err}");
    }

    #[test]
    fn mean_curve_averages_seed_runs_and_keeps_empty_seed_curve_zeroed() {
        let problem = Problem::new_with_sphere(2);
        let curve = super::mean_curve(SamplerKind::Random, &problem, 3, 2).unwrap();
        assert_eq!(
            curve,
            vec![
                30.161_746_960_158_514,
                17.977_977_915_421_576,
                13.058_961_620_356_499,
            ]
        );

        assert_eq!(
            super::mean_curve(SamplerKind::Random, &problem, 3, 0).unwrap(),
            vec![0.0; 3]
        );
    }

    #[test]
    fn run_problem_returns_the_documented_final_gap_record() {
        let problem = Problem::new_with_sphere(2);
        let record = super::run_problem(&problem, 1, 1).unwrap();
        assert_eq!(
            record,
            json!({
                "problem": "sphere2d",
                "dimension": 2,
                "optimum": 0.0,
                "final_gap": {
                    "random": 20.728_152_872_244_387,
                    "sobol": 52.4288,
                    "tpe": 20.728_152_872_244_387
                }
            })
        );
        assert_eq!(
            record["final_gap"].as_object().unwrap().len(),
            SamplerKind::ALL.len()
        );
        assert!(SamplerKind::ALL.iter().all(|kind| {
            record["final_gap"][kind.label()]
                .as_f64()
                .is_some_and(f64::is_finite)
        }));
    }

    #[test]
    fn print_verdicts_child() {
        let problem = Problem::new_with_sphere(2);
        super::print_verdicts(
            &problem,
            &[
                (SamplerKind::Random, 5.0),
                (SamplerKind::Sobol, 3.0),
                (SamplerKind::Tpe, 6.0),
            ],
        );
        super::print_verdicts(&problem, &[(SamplerKind::Sobol, 2.0)]);
    }

    #[test]
    fn print_verdicts_reports_gaps_wins_losses_and_missing_random() {
        let output = Command::new(env::current_exe().unwrap())
            .args(["--exact", "tests::print_verdicts_child", "--nocapture"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("random  final gap 5.0000e0\n"), "{stdout}");
        assert!(
            stdout.contains("sobol   final gap 3.0000e0  (beats random by 2.0000e0)\n"),
            "{stdout}"
        );
        assert!(
            stdout.contains("tpe     final gap 6.0000e0  (DID NOT beat random)\n"),
            "{stdout}"
        );
        assert!(
            stdout.contains("sobol   final gap 2.0000e0  (beats random by inf)\n"),
            "{stdout}"
        );
    }

    #[test]
    fn print_verdicts_boundary_child() {
        let problem = Problem::new_with_branin();
        super::print_verdicts(
            &problem,
            &[(SamplerKind::Random, 1.0), (SamplerKind::Sobol, 1.0)],
        );
    }

    #[test]
    fn print_verdicts_reports_nonzero_optimum_gap_and_treats_tie_as_not_beating() {
        let output = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "tests::print_verdicts_boundary_child",
                "--nocapture",
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("random  final gap 6.0211e-1\n"), "{stdout}");
        assert!(
            stdout.contains("sobol   final gap 6.0211e-1  (DID NOT beat random)\n"),
            "{stdout}"
        );
    }
}
