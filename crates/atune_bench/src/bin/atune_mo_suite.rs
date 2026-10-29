#![forbid(unsafe_code)]
//! `atune-mo-suite` — the multi-objective measurement harness.
//!
//! Runs every requested arm on every requested ZDT/DTLZ problem for a fixed
//! evaluation budget over a contiguous block of study seeds, records each
//! cell's final hypervolume and convergence, and compares the arms **paired by
//! seed**: per-problem medians, paired win rates (a tie counts half), and a
//! two-sided Wilcoxon signed-rank p-value for each comparison.
//!
//! ```text
//! cargo run --release -p atune_bench --bin atune-mo-suite -- \
//!     --evaluations 200 --seeds 20260725,20 --jobs 8 --out mo-suite.json
//! ```
//!
//! This is a measurement harness, not a gate: it asserts nothing about who
//! wins. Results are recorded for analysis, never committed as verdicts.
//!
//! # Hypervolume references
//!
//! Every cell records the hypervolume under **both** fixed references the
//! NSGA-II oracle defines, and every comparison is reported under both:
//!
//! - `tight` — [`atune_bench::nsga2_bench::MoProblem::reference`]: the true front's nadir plus 10 %, the
//!   ZDT/DTLZ literature convention and the oracle's headline reference. A
//!   front that never enters the true front's box scores exactly `0`, so
//!   unconverged arms tie at zero on the multimodal problems.
//! - `wide` — [`atune_bench::nsga2_bench::MoProblem::wide_reference`]: each objective's analytic upper
//!   bound over the box, so every evaluated point encloses volume and the
//!   comparison stays informative before convergence.
//!
//! # The Wilcoxon signed-rank test
//!
//! In-house, matching `scipy.stats.wilcoxon(d, zero_method="wilcox",
//! correction=True, alternative="two-sided")`: zero differences are dropped,
//! `|d|` is ranked with average ranks for ties, and the statistic is
//! `W⁺ = Σ rank(dᵢ > 0)`. With `n ≤ 25` non-zero differences and no tied `|d|`
//! the p-value is **exact** (the null distribution of `W⁺` by dynamic
//! programming over the `2ⁿ` sign patterns); otherwise it is the **normal
//! approximation** with continuity correction and the tie-corrected variance
//! `n(n+1)(2n+1)/24 − Σ(t³ − t)/48`. No non-zero difference at all yields
//! `p = 1`.

#[path = "atune_mo_suite/app.rs"]
mod app;
#[path = "atune_mo_suite/cell.rs"]
mod cell;
#[path = "atune_mo_suite/cli.rs"]
mod cli;
#[path = "atune_mo_suite/report.rs"]
mod report;
#[path = "atune_mo_suite/run.rs"]
mod run;
#[path = "atune_mo_suite/stats.rs"]
mod stats;
#[cfg(test)]
#[path = "atune_mo_suite/tests.rs"]
mod tests;

use std::process::ExitCode;

fn main() -> ExitCode {
    match app::run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("atune-mo-suite: {message}");
            ExitCode::FAILURE
        }
    }
}
