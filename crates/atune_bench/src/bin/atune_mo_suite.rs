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
//! - `tight` — [`MoProblem::reference`]: the true front's nadir plus 10 %, the
//!   ZDT/DTLZ literature convention and the oracle's headline reference. A
//!   front that never enters the true front's box scores exactly `0`, so
//!   unconverged arms tie at zero on the multimodal problems.
//! - `wide` — [`MoProblem::wide_reference`]: each objective's analytic upper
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

use atune::gp::erfcx;
use atune_bench::nsga2_bench::{MoProblem, MoSearcher, POPULATION, run_with_population};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// The default problem list: the whole continuous ZDT/DTLZ family.
const DEFAULT_PROBLEMS: &str = "zdt1,zdt2,zdt3,zdt4,zdt6,dtlz1,dtlz2,dtlz3,dtlz4,dtlz5,dtlz6,dtlz7";

/// The default arm list.
const DEFAULT_ARMS: &str = "random,tpe,tpe-hssp,nsga2,nsga3";

/// The default evaluation budget per cell.
const DEFAULT_EVALUATIONS: u64 = 200;

/// The default first study seed.
const DEFAULT_SEED_START: u64 = 20_260_725;

/// The default number of seeds.
const DEFAULT_SEED_COUNT: u64 = 20;

/// The largest non-zero-difference count the exact null distribution is used
/// for.
const EXACT_MAX_N: usize = 25;

/// The JSON report's schema tag.
const SCHEMA: &str = "atune-mo-suite-v1";

/// The usage text, printed with any argument complaint.
const USAGE: &str = "usage: atune-mo-suite [--problems LIST] [--arms LIST] [--evaluations N]
                      [--seeds START,COUNT] [--population P] [--jobs J] [--out PATH]

  --problems     comma-separated NAME or NAME:DIM (default: zdt1,zdt2,zdt3,zdt4,zdt6,
                 dtlz1..dtlz7 at the papers' canonical dimensions)
  --arms         comma-separated arms: random, tpe, tpe-hssp, nsga2, nsga3,
                 nsga2-no-crowding (default: random,tpe,tpe-hssp,nsga2,nsga3)
  --evaluations  trials per cell (default: 200)
  --seeds        first study seed and seed count (default: 20260725,20)
  --population   NSGA-II/NSGA-III population size (default: 16)
  --jobs         worker threads over (problem, arm, seed) cells
                 (default: available parallelism)
  --out          write the JSON report to PATH";

// ======================================================================= the CLI

/// The parsed command line.
#[derive(Debug, Clone)]
struct Config {
    /// The problems, built.
    problems: Vec<MoProblem>,
    /// The arms, in the requested order.
    arms: Vec<MoSearcher>,
    /// Trials per cell.
    evaluations: u64,
    /// The first study seed.
    seed_start: u64,
    /// How many consecutive seeds.
    seed_count: u64,
    /// The NSGA population size.
    population: usize,
    /// Worker threads.
    jobs: usize,
    /// Where to write the JSON report, if anywhere.
    out: Option<String>,
}

/// The canonical decision-space dimension of a named problem: the papers'
/// values, the ones [`MoProblem::suite`] uses.
fn canonical_dim(name: &str) -> Option<usize> {
    Some(match name {
        "zdt1" | "zdt2" | "zdt3" => 30,
        "zdt4" | "zdt6" => 10,
        "dtlz1" => 7,
        "dtlz2" | "dtlz3" | "dtlz4" | "dtlz5" | "dtlz6" => 12,
        "dtlz7" => 22,
        _ => return None,
    })
}

/// Builds the problem `spec` names: `NAME` at its canonical dimension or
/// `NAME:DIM`.
fn problem(spec: &str) -> Result<MoProblem, String> {
    let (name, dim) = match spec.split_once(':') {
        Some((name, dim)) => (
            name,
            dim.parse::<usize>()
                .map_err(|err| format!("problem `{spec}`: bad dimension: {err}"))?,
        ),
        None => (
            spec,
            canonical_dim(spec).ok_or_else(|| format!("unknown problem `{spec}`\n{USAGE}"))?,
        ),
    };
    let built = match name {
        "zdt1" => MoProblem::zdt1(dim),
        "zdt2" => MoProblem::zdt2(dim),
        "zdt3" => MoProblem::zdt3(dim),
        "zdt4" => MoProblem::zdt4(dim),
        "zdt6" => MoProblem::zdt6(dim),
        "dtlz1" => MoProblem::dtlz1(dim),
        "dtlz2" => MoProblem::dtlz2(dim),
        "dtlz3" => MoProblem::dtlz3(dim),
        "dtlz4" => MoProblem::dtlz4(dim),
        "dtlz5" => MoProblem::dtlz5(dim),
        "dtlz6" => MoProblem::dtlz6(dim),
        "dtlz7" => MoProblem::dtlz7(dim),
        _ => return Err(format!("unknown problem `{name}`\n{USAGE}")),
    };
    built.map_err(|err| format!("problem `{spec}`: {err}"))
}

/// Splits a comma-separated list, rejecting empty entries.
fn list(raw: &str, flag: &str) -> Result<Vec<String>, String> {
    let items: Vec<String> = raw.split(',').map(|item| item.trim().to_owned()).collect();
    if items.iter().any(String::is_empty) {
        return Err(format!("{flag}: empty entry in `{raw}`\n{USAGE}"));
    }
    Ok(items)
}

/// Parses a strictly positive integer flag value.
fn positive<T>(raw: &str, flag: &str) -> Result<T, String>
where
    T: core::str::FromStr + PartialEq + From<u8>,
    T::Err: core::fmt::Display,
{
    match raw.parse::<T>() {
        Ok(value) if value == T::from(0) => Err(format!("{flag} must be at least 1\n{USAGE}")),
        Ok(value) => Ok(value),
        Err(err) => Err(format!("{flag} `{raw}`: {err}\n{USAGE}")),
    }
}

/// Parses the command line (without the program name).
fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Config>, String> {
    let mut problems = DEFAULT_PROBLEMS.to_owned();
    let mut arms = DEFAULT_ARMS.to_owned();
    let mut evaluations = DEFAULT_EVALUATIONS;
    let (mut seed_start, mut seed_count) = (DEFAULT_SEED_START, DEFAULT_SEED_COUNT);
    let mut population = POPULATION;
    let mut jobs = std::thread::available_parallelism().map_or(1, usize::from);
    let mut out = None;

    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--problems" => problems = value,
            "--arms" => arms = value,
            "--evaluations" => evaluations = positive(&value, &flag)?,
            "--seeds" => {
                let (start, count) = value
                    .split_once(',')
                    .ok_or_else(|| format!("--seeds expects START,COUNT, got `{value}`"))?;
                seed_start = start
                    .trim()
                    .parse()
                    .map_err(|err| format!("--seeds start `{start}`: {err}"))?;
                seed_count = positive(count.trim(), "--seeds count")?;
            }
            "--population" => population = positive(&value, &flag)?,
            "--jobs" => jobs = positive(&value, &flag)?,
            "--out" => out = Some(value),
            _ => return Err(format!("unknown flag `{flag}`\n{USAGE}")),
        }
    }

    let problems = list(&problems, "--problems")?
        .iter()
        .map(|spec| problem(spec))
        .collect::<Result<Vec<_>, _>>()?;
    let mut parsed_arms = Vec::new();
    for label in list(&arms, "--arms")? {
        let arm = MoSearcher::from_label(&label)
            .ok_or_else(|| format!("unknown arm `{label}`\n{USAGE}"))?;
        if parsed_arms.contains(&arm) {
            return Err(format!("arm `{label}` listed twice"));
        }
        parsed_arms.push(arm);
    }
    seed_start
        .checked_add(seed_count)
        .ok_or_else(|| "--seeds: START + COUNT overflows u64".to_owned())?;
    Ok(Some(Config {
        problems,
        arms: parsed_arms,
        evaluations,
        seed_start,
        seed_count,
        population,
        jobs,
        out,
    }))
}

// ===================================================================== the cells

/// One (problem, arm, seed) run's measurements.
#[derive(Debug, Clone)]
struct Cell {
    /// Index into [`Config::problems`].
    problem: usize,
    /// The arm.
    arm: MoSearcher,
    /// The study seed.
    seed: u64,
    /// Hypervolume under [`MoProblem::reference`].
    hypervolume: f64,
    /// Hypervolume under [`MoProblem::wide_reference`].
    hypervolume_wide: f64,
    /// Generational distance of the reported front to the true front.
    convergence: f64,
    /// Inverted generational distance.
    igd: f64,
    /// Reported front size.
    front_size: usize,
    /// Completed trials.
    evaluations: usize,
    /// Wall time of the run and its metrics, seconds.
    seconds: f64,
}

impl Cell {
    /// The cell as a JSON object.
    fn to_json(&self, config: &Config) -> Value {
        json!({
            "problem": config.problems.get(self.problem).map(MoProblem::name),
            "arm": self.arm.label(),
            "seed": self.seed,
            "hypervolume": self.hypervolume,
            "hypervolume_wide": self.hypervolume_wide,
            "convergence": self.convergence,
            "igd": self.igd,
            "front_size": self.front_size,
            "evaluations": self.evaluations,
            "seconds": self.seconds,
        })
    }
}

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
    let report = run_with_population(arm, problem, config.evaluations, seed, config.population)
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
fn run_all(config: &Config) -> Result<Vec<Cell>, String> {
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

    std::thread::scope(|scope| {
        for _ in 0..config.jobs.min(total.max(1)) {
            scope.spawn(|| {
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
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(slot) = slots.get_mut(index) {
                        *slot = Some(result);
                    }
                }
            });
        }
    });

    results
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .into_iter()
        .map(|slot| slot.unwrap_or_else(|| Err("a cell never ran".to_owned())))
        .collect()
}

// ================================================================== the statistics

/// How a Wilcoxon p-value was computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Method {
    /// The exact null distribution of `W⁺`.
    Exact,
    /// The normal approximation with continuity and tie correction.
    Normal,
    /// No non-zero difference: nothing to test, `p = 1`.
    NoDifferences,
}

impl Method {
    /// The label written to the report.
    const fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Normal => "normal",
            Self::NoDifferences => "none",
        }
    }
}

/// A two-sided Wilcoxon signed-rank test result.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Wilcoxon {
    /// Non-zero differences ranked.
    n: usize,
    /// Rank sum of the positive differences.
    w_plus: f64,
    /// Rank sum of the negative differences.
    w_minus: f64,
    /// The two-sided p-value.
    p_value: f64,
    /// How [`p_value`](Wilcoxon::p_value) was computed.
    method: Method,
}

/// A count as an `f64` without a lossy cast (every count here is tiny).
fn real(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// The standard normal upper tail `P(Z > z)` for `z ≥ 0`, via `erfc`.
fn normal_sf(z: f64) -> f64 {
    let x = z / std::f64::consts::SQRT_2;
    0.5 * erfcx(x) * (-x * x).exp()
}

/// The two-sided exact p-value of `W⁺ = w_plus` for `n` untied non-zero
/// differences: `min(1, 2·min(P(W⁺ ≤ w), P(W⁺ ≥ w)))` under the null that
/// every sign pattern is equally likely.
fn exact_p(n: usize, w_plus: usize) -> f64 {
    let max = n * (n + 1) / 2;
    // counts[s] = how many subsets of {1..n} sum to s; exact in f64 for n ≤ 25
    // (at most 2²⁵ < 2⁵³).
    let mut counts = vec![0.0_f64; max + 1];
    if let Some(first) = counts.first_mut() {
        *first = 1.0;
    }
    for rank in 1..=n {
        for sum in (rank..=max).rev() {
            let add = counts.get(sum - rank).copied().unwrap_or(0.0);
            if let Some(slot) = counts.get_mut(sum) {
                *slot += add;
            }
        }
    }
    let total: f64 = counts.iter().sum();
    let lower: f64 = counts.iter().take(w_plus + 1).sum();
    let upper: f64 = counts.iter().skip(w_plus).sum();
    (2.0 * lower.min(upper) / total).min(1.0)
}

/// The two-sided Wilcoxon signed-rank test on paired differences `diffs`.
///
/// Zero (and non-finite) differences are dropped first, scipy's
/// `zero_method="wilcox"`.
fn wilcoxon(diffs: &[f64]) -> Wilcoxon {
    let mut kept: Vec<f64> = diffs
        .iter()
        .copied()
        .filter(|d| d.is_finite() && *d != 0.0)
        .collect();
    kept.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let n = kept.len();
    if n == 0 {
        return Wilcoxon {
            n,
            w_plus: 0.0,
            w_minus: 0.0,
            p_value: 1.0,
            method: Method::NoDifferences,
        };
    }

    // Average ranks over runs of equal |d|.
    let (mut w_plus, mut w_minus, mut tie_term) = (0.0, 0.0, 0.0);
    let mut tied = false;
    let mut start = 0;
    while start < n {
        let magnitude = kept.get(start).map_or(0.0, |d| d.abs());
        let mut end = start + 1;
        // Exact equality, as scipy's `rankdata` ties them.
        while kept
            .get(end)
            .is_some_and(|d| d.abs().total_cmp(&magnitude).is_eq())
        {
            end += 1;
        }
        let run = end - start;
        if run > 1 {
            tied = true;
            let t = real(run);
            tie_term += t * t * t - t;
        }
        let rank = (real(start + 1) + real(end)) / 2.0;
        for d in kept.get(start..end).unwrap_or(&[]) {
            if *d > 0.0 {
                w_plus += rank;
            } else {
                w_minus += rank;
            }
        }
        start = end;
    }

    if n <= EXACT_MAX_N && !tied {
        // Untied ranks are 1..=n, so W⁺ is an integer: recount it exactly.
        let w_plus_int: usize = kept
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > 0.0)
            .map(|(index, _)| index + 1)
            .sum();
        return Wilcoxon {
            n,
            w_plus,
            w_minus,
            p_value: exact_p(n, w_plus_int),
            method: Method::Exact,
        };
    }

    let nf = real(n);
    let mean = nf * (nf + 1.0) / 4.0;
    let variance = nf * (nf + 1.0) * 2.0f64.mul_add(nf, 1.0) / 24.0 - tie_term / 48.0;
    let p_value = if variance <= 0.0 {
        1.0
    } else {
        let deviation = w_plus - mean;
        let corrected = deviation - 0.5 * deviation.signum();
        (2.0 * normal_sf((corrected / variance.sqrt()).abs())).min(1.0)
    };
    Wilcoxon {
        n,
        w_plus,
        w_minus,
        p_value,
        method: Method::Normal,
    }
}

/// The median of `values` (the mean of the middle two for an even count);
/// `NaN` for none.
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let high = sorted.get(n / 2).copied().unwrap_or(f64::NAN);
    if n % 2 == 1 {
        high
    } else {
        let low = sorted.get(n / 2 - 1).copied().unwrap_or(f64::NAN);
        (low + high) / 2.0
    }
}

/// A paired comparison of `arm` against `baseline` on one metric: `a[i]` and
/// `b[i]` share seed `i`, larger is better.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Paired {
    /// Seeds compared.
    seeds: usize,
    /// Seeds on which `arm` was strictly better.
    wins: usize,
    /// Seeds on which `arm` was strictly worse.
    losses: usize,
    /// Seeds with equal values.
    ties: usize,
    /// `(wins + ties/2) / seeds`.
    win_rate: f64,
    /// Median of `a[i] − b[i]`.
    median_difference: f64,
    /// The signed-rank test on `a[i] − b[i]`.
    test: Wilcoxon,
}

/// Compares `a` against `b`, paired by index.
fn paired(a: &[f64], b: &[f64]) -> Paired {
    let diffs: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let wins = diffs.iter().filter(|d| **d > 0.0).count();
    let losses = diffs.iter().filter(|d| **d < 0.0).count();
    let seeds = diffs.len();
    let ties = seeds - wins - losses;
    Paired {
        seeds,
        wins,
        losses,
        ties,
        win_rate: if seeds == 0 {
            f64::NAN
        } else {
            (real(wins) + 0.5 * real(ties)) / real(seeds)
        },
        median_difference: median(&diffs),
        test: wilcoxon(&diffs),
    }
}

impl Paired {
    /// The comparison as a JSON object.
    fn to_json(self) -> Value {
        json!({
            "seeds": self.seeds,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "win_rate": self.win_rate,
            "median_difference": self.median_difference,
            "wilcoxon": {
                "n_nonzero": self.test.n,
                "w_plus": self.test.w_plus,
                "w_minus": self.test.w_minus,
                "p_value": self.test.p_value,
                "method": self.test.method.label(),
            },
        })
    }

    /// One printed cell: `wins/seeds p=…`.
    fn brief(&self) -> String {
        format!(
            "win {:>5.1}/{:<3} p={:.4} ({})",
            real(self.wins) + 0.5 * real(self.ties),
            self.seeds,
            self.test.p_value,
            self.test.method.label()
        )
    }
}

/// The (arm, baseline) pairs compared: every arm against `random`, each TPE
/// configuration and NSGA-III against NSGA-II, and MOTPE against default TPE,
/// for whichever of those arms were run.
fn comparisons(arms: &[MoSearcher]) -> Vec<(MoSearcher, MoSearcher)> {
    let mut pairs = Vec::new();
    let mut push = |arm: MoSearcher, baseline: MoSearcher| {
        if arm != baseline
            && arms.contains(&arm)
            && arms.contains(&baseline)
            && !pairs.contains(&(arm, baseline))
        {
            pairs.push((arm, baseline));
        }
    };
    for &arm in arms {
        push(arm, MoSearcher::Random);
    }
    push(MoSearcher::Tpe, MoSearcher::Nsga2);
    push(MoSearcher::TpeHssp, MoSearcher::Nsga2);
    push(MoSearcher::Nsga3, MoSearcher::Nsga2);
    push(MoSearcher::TpeHssp, MoSearcher::Tpe);
    pairs
}

// ===================================================================== the report

/// The per-seed values of `metric` for `arm` on problem `problem`, in seed
/// order.
fn series(cells: &[Cell], problem: usize, arm: MoSearcher, metric: fn(&Cell) -> f64) -> Vec<f64> {
    let mut picked: Vec<&Cell> = cells
        .iter()
        .filter(|cell| cell.problem == problem && cell.arm == arm)
        .collect();
    picked.sort_by_key(|cell| cell.seed);
    picked.into_iter().map(metric).collect()
}

/// Summarizes one problem: prints it and returns its JSON block.
fn summarize(config: &Config, cells: &[Cell], index: usize, problem: &MoProblem) -> Value {
    println!(
        "\n{}  ({} objectives, tight ref {:?}, wide ref {:?})",
        problem.name(),
        problem.n_objectives(),
        problem.reference(),
        problem.wide_reference()
    );
    println!(
        "  {:<18} {:>12} {:>12} {:>12} {:>12}",
        "arm", "median hv", "median hv_w", "median gd", "median igd"
    );
    let mut arms = serde_json::Map::new();
    for &arm in &config.arms {
        let hv = median(&series(cells, index, arm, |c| c.hypervolume));
        let hv_wide = median(&series(cells, index, arm, |c| c.hypervolume_wide));
        let gd = median(&series(cells, index, arm, |c| c.convergence));
        let igd = median(&series(cells, index, arm, |c| c.igd));
        println!(
            "  {:<18} {hv:>12.6} {hv_wide:>12.6} {gd:>12.4e} {igd:>12.4e}",
            arm.label()
        );
        arms.insert(
            arm.label().to_owned(),
            json!({
                "median_hypervolume": hv,
                "median_hypervolume_wide": hv_wide,
                "median_convergence": gd,
                "median_igd": igd,
            }),
        );
    }

    let mut rows = Vec::new();
    for (arm, baseline) in comparisons(&config.arms) {
        let tight = paired(
            &series(cells, index, arm, |c| c.hypervolume),
            &series(cells, index, baseline, |c| c.hypervolume),
        );
        let wide = paired(
            &series(cells, index, arm, |c| c.hypervolume_wide),
            &series(cells, index, baseline, |c| c.hypervolume_wide),
        );
        println!(
            "  {:<28} tight {}   wide {}",
            format!("{} vs {}", arm.label(), baseline.label()),
            tight.brief(),
            wide.brief()
        );
        rows.push(json!({
            "arm": arm.label(),
            "baseline": baseline.label(),
            "tight": tight.to_json(),
            "wide": wide.to_json(),
        }));
    }

    json!({
        "name": problem.name(),
        "n_objectives": problem.n_objectives(),
        "dim": problem.schema().len(),
        "reference": problem.reference(),
        "wide_reference": problem.wide_reference(),
        "arms": arms,
        "comparisons": rows,
    })
}

/// Parses, runs, prints, and writes the report.
fn run() -> Result<(), String> {
    let Some(config) = parse(std::env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    let labels: Vec<&str> = config.arms.iter().map(|arm| arm.label()).collect();
    let names: Vec<&str> = config.problems.iter().map(MoProblem::name).collect();
    println!(
        "atune multi-objective suite: {} problems x {} arms x {} seeds ({}..{}), {} evaluations, population {}, {} jobs",
        names.len(),
        labels.len(),
        config.seed_count,
        config.seed_start,
        config.seed_start + config.seed_count - 1,
        config.evaluations,
        config.population,
        config.jobs
    );

    let started = Instant::now();
    let cells = run_all(&config)?;
    let elapsed = started.elapsed().as_secs_f64();

    let summaries: Vec<Value> = config
        .problems
        .iter()
        .enumerate()
        .map(|(index, problem)| summarize(&config, &cells, index, problem))
        .collect();
    println!("\nwall time {elapsed:.1}s");

    if let Some(path) = &config.out {
        let mut totals: BTreeMap<&str, f64> = BTreeMap::new();
        for cell in &cells {
            *totals.entry(cell.arm.label()).or_default() += cell.seconds;
        }
        let report = json!({
            "schema": SCHEMA,
            "config": {
                "problems": names,
                "arms": labels,
                "evaluations": config.evaluations,
                "seed_start": config.seed_start,
                "seed_count": config.seed_count,
                "population": config.population,
                "jobs": config.jobs,
            },
            "references": {
                "tight": "MoProblem::reference: true-front nadir + 10% (the oracle's headline reference)",
                "wide": "MoProblem::wide_reference: analytic per-objective upper bound over the box",
            },
            "wilcoxon": "two-sided signed-rank, zeros dropped; exact for n<=25 untied, else normal with continuity and tie correction",
            "wall_seconds": elapsed,
            "cell_seconds_by_arm": totals,
            "problems": summaries,
            "cells": cells.iter().map(|cell| cell.to_json(&config)).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&report).map_err(|err| err.to_string())?;
        std::fs::write(path, text + "\n").map_err(|err| format!("writing {path}: {err}"))?;
        println!("wrote {path}");
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("atune-mo-suite: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "tests may panic and compare exact constants"
)]
mod tests {
    use super::{Method, comparisons, exact_p, median, paired, parse, wilcoxon};
    use atune_bench::nsga2_bench::MoSearcher;

    /// Relative-or-absolute closeness for p-values.
    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() <= 1e-9_f64.max(1e-7 * expected.abs())
    }

    /// One reference case: differences, expected method, scipy's statistic
    /// `min(W⁺, W⁻)`, scipy's p-value.
    ///
    /// Expected values from scipy 1.15.3:
    /// `scipy.stats.wilcoxon(d, zero_method="wilcox", correction=True,
    /// method=M, alternative="two-sided")`, `M = "exact"` for the exact cases
    /// and `"approx"` for the normal ones.
    fn check(diffs: &[f64], method: Method, statistic: f64, p_value: f64) {
        let test = wilcoxon(diffs);
        assert_eq!(test.method, method, "{diffs:?}");
        assert_eq!(test.w_plus.min(test.w_minus), statistic, "{diffs:?}");
        assert!(
            close(test.p_value, p_value),
            "p {} != scipy {p_value} for {diffs:?}",
            test.p_value
        );
    }

    #[test]
    fn exact_p_values_match_scipy() {
        check(
            &[0.12, -0.35, 0.61, 0.97, -0.08, 0.44, 0.73, -0.21, 0.55, 0.3],
            Method::Exact,
            9.0,
            0.064_453_125,
        );
        check(
            &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            Method::Exact,
            0.0,
            0.031_25,
        );
        check(
            &[
                0.051_000_000_000_000_004,
                -0.098,
                -0.147,
                -0.196,
                0.255,
                0.306,
                0.357,
                -0.392,
                -0.441,
                -0.49,
                0.561,
                0.612,
                0.663,
                -0.685_999_999_999_999_9,
                -0.735,
                -0.784,
                0.867,
                0.918,
                0.969,
                -0.98,
            ],
            Method::Exact,
            101.0,
            0.898_317_337_036_132_8,
        );
        check(&ladder(25), Method::Exact, 108.0, 0.148_479_580_879_211_43);
    }

    #[test]
    fn normal_p_values_match_scipy() {
        // n = 26 untied: past the exact cutoff.
        check(&ladder(26), Method::Normal, 108.0, 0.088_818_283_271_724_04);
        // Ties within the exact size: the tie-corrected normal path.
        check(
            &[
                0.5, 0.5, -0.5, 1.0, 1.0, 1.5, -0.25, 2.0, 2.0, 2.0, 0.75, -1.0,
            ],
            Method::Normal,
            11.0,
            0.030_211_710_881_074_064,
        );
        // Zeros dropped, ties present, n = 28 after dropping.
        check(
            &[
                0.0, 0.0, 0.3, -0.3, 0.6, 0.6, 0.9, -0.9, 1.2, 1.2, 0.1, 0.2, 0.3, -0.4, 0.5, 0.6,
                0.7, -0.8, 0.9, 1.0, 1.1, -1.2, 1.3, 1.4, 1.5, -1.6, 1.7, 1.8, 1.9, -2.0,
            ],
            Method::Normal,
            107.0,
            0.029_570_258_990_651_865,
        );
    }

    /// `±0.037·k` for `k = 1..=n`, negative when `k` is a multiple of 3 — the
    /// generator of the `exact25` / `approx26` scipy cases.
    fn ladder(n: usize) -> Vec<f64> {
        let literal = [
            0.037, 0.074, -0.111, 0.148, 0.185, -0.222, 0.259, 0.296, -0.333, 0.37, 0.407, -0.444,
            0.481, 0.518, -0.555, 0.592, 0.629, -0.666, 0.703, 0.74, -0.777, 0.814, 0.851, -0.888,
            0.925, 0.962,
        ];
        literal[..n].to_vec()
    }

    #[test]
    fn degenerate_inputs_have_defined_answers() {
        let none = wilcoxon(&[0.0, 0.0, 0.0]);
        assert_eq!(none.method, Method::NoDifferences);
        assert_eq!(none.p_value, 1.0);
        assert_eq!(wilcoxon(&[]).p_value, 1.0);
        // One positive difference: P = 2·(1/2) = 1.
        assert_eq!(wilcoxon(&[0.4]).p_value, 1.0);
        // The exact distribution sums to one and is symmetric.
        assert_eq!(exact_p(10, 27), 1.0);
        assert!(close(exact_p(10, 0), 2.0 / 1024.0));
        assert!(close(exact_p(10, 55), 2.0 / 1024.0));
    }

    #[test]
    fn paired_counts_ties_as_half_wins() {
        let result = paired(&[1.0, 2.0, 3.0, 4.0], &[0.0, 2.0, 5.0, 1.0]);
        assert_eq!((result.wins, result.losses, result.ties), (2, 1, 1));
        assert_eq!(result.win_rate, 0.625);
        // Differences 1, 0, −2, 3: the middle two are 0 and 1.
        assert_eq!(result.median_difference, 0.5);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert!(median(&[]).is_nan());
    }

    #[test]
    fn the_default_comparisons_cover_the_plan_questions() {
        let pairs = comparisons(&MoSearcher::MEASURED);
        let labels: Vec<(&str, &str)> = pairs
            .iter()
            .map(|(arm, baseline)| (arm.label(), baseline.label()))
            .collect();
        assert_eq!(
            labels,
            [
                ("tpe", "random"),
                ("tpe-hssp", "random"),
                ("nsga2", "random"),
                ("nsga3", "random"),
                ("tpe", "nsga2"),
                ("tpe-hssp", "nsga2"),
                ("nsga3", "nsga2"),
                ("tpe-hssp", "tpe"),
            ]
        );
    }

    #[test]
    fn the_command_line_parses_defaults_and_rejects_nonsense() {
        let config = parse(Vec::<String>::new()).unwrap().unwrap();
        assert_eq!(config.problems.len(), 12);
        assert_eq!(config.arms, MoSearcher::MEASURED);
        assert_eq!((config.seed_start, config.seed_count), (20_260_725, 20));
        assert_eq!(config.evaluations, 200);

        let args = |line: &str| line.split(' ').map(str::to_owned).collect::<Vec<_>>();
        let config = parse(args(
            "--problems zdt1:6,dtlz2 --arms nsga2,random --seeds 1,3",
        ))
        .unwrap()
        .unwrap();
        assert_eq!(config.problems[0].name(), "zdt1-6d");
        assert_eq!(config.problems[1].name(), "dtlz2-12d");
        assert_eq!(config.arms, [MoSearcher::Nsga2, MoSearcher::Random]);
        assert_eq!((config.seed_start, config.seed_count), (1, 3));

        for bad in [
            "--problems zdt5",
            "--arms motpe",
            "--arms random,random",
            "--seeds 3",
            "--seeds 1,0",
            "--evaluations 0",
            "--jobs",
            "--bogus 1",
        ] {
            assert!(parse(args(bad)).is_err(), "`{bad}` must be rejected");
        }
        assert!(parse(args("--help")).unwrap().is_none());
    }
}
