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

use atune_bench::{Problem, SamplerKind, optimize};
use std::process::ExitCode;

/// The default number of trials per run.
const DEFAULT_BUDGET: usize = 200;

/// The default number of seeds to average over.
const DEFAULT_SEEDS: u64 = 8;

/// The problems the printer sweeps, built fresh each run.
fn problems() -> Vec<Problem> {
    vec![
        Problem::sphere(2),
        Problem::sphere(5),
        Problem::shifted_sphere(2),
        Problem::shifted_sphere(5),
        Problem::rastrigin(2),
        Problem::ackley(2),
        Problem::branin(),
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
        let curve = optimize(&*kind.build(), problem, seed, budget).map_err(|e| e.to_string())?;
        for (a, v) in acc.iter_mut().zip(curve.values()) {
            *a += *v;
        }
    }
    #[allow(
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

/// Runs the sweep and prints it.
fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let budget = args
        .next()
        .and_then(|a| a.parse().ok())
        .unwrap_or(DEFAULT_BUDGET);
    let seeds = args
        .next()
        .and_then(|a| a.parse().ok())
        .unwrap_or(DEFAULT_SEEDS);

    println!(
        "atune sampler benchmark — budget {budget} trials, mean of {seeds} seeds\n\
         curves are best-so-far (minimizing); each cell is trial:value\n"
    );

    for problem in problems() {
        println!(
            "{} (dim {}, optimum {:.6})",
            problem.name(),
            problem.dimension(),
            problem.optimum()
        );
        let mut finals = Vec::new();
        for kind in SamplerKind::ALL {
            let curve = mean_curve(kind, &problem, budget, seeds)?;
            let final_best = curve.last().copied().unwrap_or(f64::INFINITY);
            print_curve(kind.label(), &curve);
            finals.push((kind, final_best));
        }
        // A one-line verdict per sampler: the final gap to optimum, and whether
        // the learning/quasi-random samplers beat uniform random.
        let random = finals
            .iter()
            .find(|(k, _)| *k == SamplerKind::Random)
            .map_or(f64::INFINITY, |(_, v)| *v);
        for (kind, value) in &finals {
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
        println!();
    }
    Ok(())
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
