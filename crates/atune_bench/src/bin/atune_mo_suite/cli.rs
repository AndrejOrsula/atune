//! Command-line configuration for the multi-objective measurement suite.

use atune_bench::nsga2_bench::{MoProblem, MoSearcher, POPULATION};
use core::fmt::Display;
use core::str::FromStr;
use std::thread;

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

/// The JSON report's schema tag.
pub(super) const SCHEMA: &str = "atune-mo-suite-v1";

/// The usage text, printed with any argument complaint.
pub(super) const USAGE: &str =
    "usage: atune-mo-suite [--problems LIST] [--arms LIST] [--evaluations N]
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
pub(super) struct Config {
    /// The problems, built.
    pub(super) problems: Vec<MoProblem>,
    /// The arms, in the requested order.
    pub(super) arms: Vec<MoSearcher>,
    /// Trials per cell.
    pub(super) evaluations: u64,
    /// The first study seed.
    pub(super) seed_start: u64,
    /// How many consecutive seeds.
    pub(super) seed_count: u64,
    /// The NSGA population size.
    pub(super) population: usize,
    /// Worker threads.
    pub(super) jobs: usize,
    /// Where to write the JSON report, if anywhere.
    pub(super) out: Option<String>,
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
            MoProblem::canonical_dim(spec)
                .ok_or_else(|| format!("unknown problem `{spec}`\n{USAGE}"))?,
        ),
    };
    let built =
        MoProblem::named(name, dim).ok_or_else(|| format!("unknown problem `{name}`\n{USAGE}"))?;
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
    T: FromStr + PartialEq + From<u8>,
    T::Err: Display,
{
    match raw.parse::<T>() {
        Ok(value) if value == T::from(0) => Err(format!("{flag} must be at least 1\n{USAGE}")),
        Ok(value) => Ok(value),
        Err(err) => Err(format!("{flag} `{raw}`: {err}\n{USAGE}")),
    }
}

/// Parses the command line (without the program name).
pub(super) fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Config>, String> {
    let mut problems = DEFAULT_PROBLEMS.to_owned();
    let mut arms = DEFAULT_ARMS.to_owned();
    let mut evaluations = DEFAULT_EVALUATIONS;
    let (mut seed_start, mut seed_count) = (DEFAULT_SEED_START, DEFAULT_SEED_COUNT);
    let mut population = POPULATION;
    let mut jobs = thread::available_parallelism().map_or(1, usize::from);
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

    let problems: Vec<_> = list(&problems, "--problems")?
        .iter()
        .map(|spec| problem(spec))
        .collect::<Result<_, _>>()?;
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
