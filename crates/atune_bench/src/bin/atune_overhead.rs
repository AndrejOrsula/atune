//! Sequential ask/suggest/tell overhead; full runs require owner authorization.
//!
//! Two arms share one harness. `--sampler random` (the default) is the storage
//! arm: `Random`, a constant zero objective, protocol
//! `random-ask-suggest-tell-zero-v1`. `--sampler tpe` is the TPE per-ask scale
//! arm: univariate `Tpe` (the earlier default, every promoted setting off, as
//! the protocol was recorded), objective `x²`, protocol
//! `tpe-ask-suggest-tell-square-v1`; the timed window is the last
//! trials of each count, so a row reads as the per-ask cost of TPE once that
//! many trials are in the history.

use atune::objective::Outcome;
use atune::sampler::{Random, Sampler, Tpe};
use atune::space::{ParamValue, Scale};
use atune::sqlite::SqliteStorage;
use atune::storage::{Cursor, JournalOptions, JournalStorage, MemStorage, Storage};
use atune::study::{Budget, Study, StudyConfig};
use atune::trial::{TrialDelta, TrialState};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::env::consts;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;
use std::{env, fs, hint, result};

type Result<T> = result::Result<T, Box<dyn Error>>;
const HELP: &str = "atune-overhead --trials N[,N...] [--backends mem,journal,sqlite] \
                    [--sampler random|tpe] [--seed U32] [--repeats N] --out PATH\n\
                    Full measurements require owner authorization. No implicit run.";

/// The sampler an overhead run drives, which also fixes its objective and
/// protocol name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    /// The storage arm: `Random` and a constant zero objective.
    Random,
    /// The TPE per-ask scale arm: univariate `Tpe` (the earlier default, every
    /// promoted setting off, which protocol v1 was recorded with) and the
    /// objective `x²`.
    Tpe,
}

impl FromStr for Arm {
    type Err = String;

    fn from_str(value: &str) -> result::Result<Self, String> {
        match value {
            "random" => Ok(Self::Random),
            "tpe" => Ok(Self::Tpe),
            _ => Err(format!("sampler must be random or tpe, got {value}")),
        }
    }
}

impl Arm {
    fn sampler(self) -> Arc<dyn Sampler> {
        match self {
            Self::Random => Arc::new(Random),
            Self::Tpe => Arc::new(
                Tpe::new()
                    .with_multivariate(false)
                    .with_discrete_kernels(false)
                    .with_log_scoring(false)
                    .with_linear_split(false)
                    .with_optuna_bandwidth(false)
                    .with_sharpening(false),
            ),
        }
    }

    /// The objective told for a suggested `x`.
    fn objective(self, x: f64) -> f64 {
        match self {
            Self::Random => 0.0,
            Self::Tpe => x * x,
        }
    }

    const fn protocol(self) -> &'static str {
        match self {
            Self::Random => "random-ask-suggest-tell-zero-v1",
            Self::Tpe => "tpe-ask-suggest-tell-square-v1",
        }
    }
}

#[derive(Debug)]
struct Options {
    trials: Vec<usize>,
    backends: Vec<String>,
    arm: Arm,
    seed: u32,
    repeats: u32,
    out: PathBuf,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Option<Self>> {
        let mut args = args.peekable();
        if args
            .peek()
            .is_some_and(|arg| arg == "--help" || arg == "-h")
        {
            println!("{HELP}");
            return Ok(None);
        }
        let mut options = Self {
            trials: Vec::new(),
            backends: vec!["mem".into(), "journal".into(), "sqlite".into()],
            arm: Arm::Random,
            seed: 20_261_010,
            repeats: 1,
            out: PathBuf::new(),
        };
        parse_option_flags(&mut args, &mut options)?;
        validate_options(&options)?;
        Ok(Some(options))
    }
}

fn parse_option_flags(
    args: &mut impl Iterator<Item = String>,
    options: &mut Options,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    while let Some(flag) = args.next() {
        if !seen.insert(flag.clone()) {
            return Err(format!("duplicate flag: {flag}").into());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value: {flag}"))?;
        apply_option_flag(&flag, value, options)?;
    }
    Ok(())
}

fn apply_option_flag(flag: &str, value: String, options: &mut Options) -> Result<()> {
    match flag {
        "--trials" => {
            options.trials = value
                .split(',')
                .map(str::parse)
                .collect::<result::Result<_, _>>()?;
        }
        "--backends" => options.backends = value.split(',').map(str::to_owned).collect(),
        "--sampler" => options.arm = value.parse()?,
        "--seed" => options.seed = value.parse()?,
        "--repeats" => options.repeats = value.parse()?,
        "--out" => options.out = value.into(),
        _ => return Err(format!("unknown flag: {flag}").into()),
    }
    Ok(())
}

fn validate_options(options: &Options) -> Result<()> {
    validate_required_options(options)?;
    validate_backends(options)?;
    validate_unique_options(options)?;
    options
        .seed
        .checked_add(options.repeats - 1)
        .ok_or("repeat seeds overflow U32")?;
    Ok(())
}

fn validate_required_options(options: &Options) -> Result<()> {
    if options.trials.is_empty()
        || options.trials.contains(&0)
        || options.out.as_os_str().is_empty()
        || options.repeats == 0
    {
        return Err(
            format!("positive --trials, positive --repeats, and --out required\n{HELP}").into(),
        );
    }
    Ok(())
}

fn validate_backends(options: &Options) -> Result<()> {
    if options.backends.is_empty()
        || options
            .backends
            .iter()
            .any(|backend| !matches!(backend.as_str(), "mem" | "journal" | "sqlite"))
    {
        return Err("backends must be mem,journal,sqlite".into());
    }
    Ok(())
}

fn validate_unique_options(options: &Options) -> Result<()> {
    if options.trials.iter().collect::<BTreeSet<_>>().len() != options.trials.len()
        || options.backends.iter().collect::<BTreeSet<_>>().len() != options.backends.len()
    {
        return Err("duplicate trial count or backend".into());
    }
    Ok(())
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Identity {
    host: Option<String>,
    os: String,
    arch: String,
    toolchain: Option<String>,
    commit: Option<String>,
    dirty: Option<bool>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Row {
    arm: String,
    tool_version: String,
    backend: String,
    trials: usize,
    repeat: u32,
    seed: u32,
    window: usize,
    stored_trials: usize,
    completed_trials: usize,
    median_ns: f64,
    q1_ns: f64,
    q3_ns: f64,
    iqr_ns: f64,
    total_wall_ns: u128,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Report {
    schema: String,
    version: u32,
    protocol: String,
    identity: Identity,
    cleanup_completed: bool,
    rows: Vec<Row>,
}

fn probe(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

// Linear interpolation at (len - 1) * p, identical to overhead.py.
#[expect(
    clippy::cast_precision_loss,
    reason = "nanosecond statistics are reported as floating point"
)]
fn quartile(sorted: &[u128], numerator: usize) -> f64 {
    let index = (sorted.len() - 1) * numerator;
    let low = index / 4;
    let fraction = (index % 4) as f64 / 4.0;
    sorted[low] as f64 + (sorted[index.div_ceil(4)] - sorted[low]) as f64 * fraction
}

fn run_row(
    root: &Path,
    arm: Arm,
    backend: &str,
    trials: usize,
    repeat: u32,
    seed: u32,
) -> Result<Row> {
    let path = root.join(format!("{backend}-{trials}-{repeat}"));
    let storage = run_storage(backend, &path)?;
    let study = Study::builder()
        .storage(Arc::clone(&storage))
        .sampler(arm.sampler())
        .budget(Budget::new_with_trials(u64::try_from(trials)?))
        .create(StudyConfig::new("overhead").with_seed(u64::from(seed)))?;
    let window = trials.min(100.max(trials / 100));
    let (mut samples, total_wall_ns) = measure_ask_tell(&study, arm, trials, window)?;
    // Read storage itself, outside timing; an exit-0 no-op cannot pass.
    let stored = storage.sync(study.id(), Cursor::BEGIN)?.deltas;
    let stored_trials = stored.len();
    let completed_trials = stored
        .iter()
        .filter(|delta| delta.trial.state == TrialState::Complete)
        .count();
    validate_stored_trials(&stored, arm, trials, stored_trials, completed_trials)?;
    samples.sort_unstable();
    let q1_ns = quartile(&samples, 1);
    let q3_ns = quartile(&samples, 3);
    Ok(Row {
        arm: "atune".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        backend: backend.into(),
        trials,
        repeat,
        seed,
        window,
        stored_trials,
        completed_trials,
        median_ns: quartile(&samples, 2),
        q1_ns,
        q3_ns,
        iqr_ns: q3_ns - q1_ns,
        total_wall_ns,
    })
}

fn run_storage(backend: &str, path: &Path) -> Result<Arc<dyn Storage>> {
    Ok(match backend {
        "mem" => Arc::new(MemStorage::new()),
        // The 100,000-trial lifecycle trace exceeds the default 128 MiB
        // admission cap and the default snapshot collection-entry cap. Opt in
        // explicitly for this authorized scale workload;
        // keep production defaults and the timed ask/suggest/tell path intact.
        "journal" => Arc::new(JournalStorage::try_new_with_options(
            path.with_extension("atj"),
            JournalOptions::new()
                .max_journal_bytes(512 * 1024 * 1024)
                .max_records(8 * 1024 * 1024),
        )?),
        "sqlite" => Arc::new(SqliteStorage::try_new(path.with_extension("db"))?),
        _ => return Err(format!("unsupported backend: {backend}").into()),
    })
}

fn measure_ask_tell(
    study: &Study,
    arm: Arm,
    trials: usize,
    window: usize,
) -> Result<(Vec<u128>, u128)> {
    let mut samples = Vec::with_capacity(window);
    let wall = Instant::now();
    for number in 0..trials {
        let start = Instant::now();
        let mut trial = study.ask()?.ok_or("ask stopped before requested count")?;
        let x = hint::black_box(trial.suggest_f64("x", -1.0..=1.0, Scale::Linear)?);
        study.tell(trial, Outcome::from(arm.objective(x)))?;
        let elapsed = start.elapsed().as_nanos();
        if number >= trials - window {
            samples.push(elapsed);
        }
    }
    let total_wall_ns = wall.elapsed().as_nanos();
    Ok((samples, total_wall_ns))
}

fn validate_stored_trials(
    stored: &[TrialDelta],
    arm: Arm,
    trials: usize,
    stored_trials: usize,
    completed_trials: usize,
) -> Result<()> {
    // Each stored value must be the arm's objective of the stored `x`.
    if stored_trials != trials
        || completed_trials != trials
        || !stored.iter().all(|delta| {
            delta
                .trial
                .params
                .get("x")
                .and_then(ParamValue::as_f64)
                .is_some_and(|x| delta.trial.values.as_deref() == Some(&[arm.objective(x)]))
        })
    {
        return Err("storage did not contain the requested completed trials and objectives".into());
    }
    Ok(())
}

fn run(options: &Options) -> Result<Report> {
    let identity = Identity {
        host: probe("hostname", &[]).filter(|s| !s.is_empty()),
        os: consts::OS.into(),
        arch: consts::ARCH.into(),
        toolchain: probe("rustc", &["--version"]),
        commit: probe("git", &["rev-parse", "HEAD"]),
        dirty: probe("git", &["status", "--porcelain"]).map(|s| !s.is_empty()),
    };
    let scratch = tempfile::Builder::new()
        .prefix("atune-overhead-")
        .tempdir()?;
    let mut rows = Vec::new();
    for &trials in &options.trials {
        for backend in &options.backends {
            for repeat in 0..options.repeats {
                rows.push(run_row(
                    scratch.path(),
                    options.arm,
                    backend,
                    trials,
                    repeat,
                    options.seed + repeat,
                )?);
            }
        }
    }
    // All Study/storage handles have dropped. Explicit close reports cleanup errors.
    scratch.close()?;
    Ok(Report {
        schema: "atune.overhead".into(),
        version: 1,
        protocol: options.arm.protocol().into(),
        identity,
        cleanup_completed: true,
        rows,
    })
}

fn main() -> Result<()> {
    let Some(options) = Options::parse(env::args().skip(1))? else {
        return Ok(());
    };
    let report = run(&options)?;
    fs::write(&options.out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("arm backend trials repeat seed window median_ns iqr_ns total_wall_ns");
    for row in report.rows {
        println!(
            "{} {} {} {} {} {} {:.1} {:.1} {}",
            row.arm,
            row.backend,
            row.trials,
            row.repeat,
            row.seed,
            row.window,
            row.median_ns,
            row.iqr_ns,
            row.total_wall_ns
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::trial::{FrozenTrial, TrialDelta};

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the expected quartiles are exactly representable"
    )]
    fn quartiles_interpolate_and_handle_single_sample() {
        assert_eq!(quartile(&[7], 2), 7.0);
        assert_eq!(quartile(&[0, 10, 20, 30], 1), 7.5);
        assert_eq!(quartile(&[0, 10, 20, 30], 2), 15.0);
        assert_eq!(quartile(&[0, 10, 20, 30], 3), 22.5);
        // Q1 is 7.5 by interpolation between 0 and 10, distinct from min 0.
    }

    #[test]
    fn schema_round_trip() -> Result<()> {
        let report = run(&Options {
            trials: vec![120],
            backends: vec!["mem".into()],
            arm: Arm::Random,
            seed: 7,
            repeats: 1,
            out: "unused.json".into(),
        })?;
        let restored: Report = serde_json::from_str(&serde_json::to_string(&report)?)?;
        assert_eq!(restored, report);
        assert_eq!(report.rows[0].window, 100);
        assert_eq!(report.rows[0].stored_trials, 120);
        Ok(())
    }

    #[test]
    fn tpe_arm_tells_the_square_and_names_its_protocol() -> Result<()> {
        let report = run(&Options {
            trials: vec![40],
            backends: vec!["mem".into()],
            arm: Arm::Tpe,
            seed: 7,
            repeats: 1,
            out: "unused.json".into(),
        })?;
        assert_eq!(report.protocol, "tpe-ask-suggest-tell-square-v1");
        assert_eq!(report.rows[0].completed_trials, 40);
        "cmaes"
            .parse::<Arm>()
            .expect_err("CMA-ES has no overhead arm");
        Ok(())
    }

    #[test]
    fn options_reject_each_missing_or_zero_required_value() {
        for args in [
            vec!["--out", "unused.json"],
            vec!["--trials", "0", "--out", "unused.json"],
            vec!["--trials", "1", "--out", ""],
            vec!["--trials", "1", "--repeats", "0", "--out", "unused.json"],
        ] {
            let parsed = Options::parse(args.iter().map(|arg| (*arg).to_owned()));
            assert!(parsed.is_err(), "accepted invalid options: {args:?}");
        }
    }

    #[test]
    fn options_reject_empty_or_unsupported_backend_lists() {
        for backends in ["", "missing"] {
            let parsed = Options::parse(
                [
                    "--trials",
                    "1",
                    "--backends",
                    backends,
                    "--out",
                    "unused.json",
                ]
                .into_iter()
                .map(str::to_owned),
            );
            assert!(parsed.is_err(), "accepted backends {backends:?}");
        }
    }

    #[test]
    fn repeat_seed_range_accepts_exact_u32_boundary() {
        for (seed, repeats) in [(u32::MAX, 1), (u32::MAX - 1, 1)] {
            let parsed = Options::parse(
                [
                    "--trials".to_owned(),
                    "1".to_owned(),
                    "--seed".to_owned(),
                    seed.to_string(),
                    "--repeats".to_owned(),
                    repeats.to_string(),
                    "--out".to_owned(),
                    "unused.json".to_owned(),
                ]
                .into_iter(),
            );
            let options = match parsed {
                Ok(Some(options)) => options,
                other => panic!("rejected valid seed range {seed}/{repeats}: {other:?}"),
            };
            assert_eq!(options.seed, seed);
            assert_eq!(options.repeats, repeats);
        }
    }

    #[test]
    fn option_parser_accepts_supported_flags_and_rejects_unknown_flags() {
        let valid = Options::parse(
            [
                "--trials".to_owned(),
                "3,9".to_owned(),
                "--backends".to_owned(),
                "mem".to_owned(),
                "--sampler".to_owned(),
                "tpe".to_owned(),
                "--seed".to_owned(),
                "23".to_owned(),
                "--repeats".to_owned(),
                "2".to_owned(),
                "--out".to_owned(),
                "report.json".to_owned(),
            ]
            .into_iter(),
        );
        let options = match valid {
            Ok(Some(options)) => options,
            other => panic!("rejected supported flags: {other:?}"),
        };
        assert_eq!(options.trials, [3, 9]);
        assert_eq!(options.backends, ["mem"]);
        assert_eq!(options.arm, Arm::Tpe);
        assert_eq!(options.seed, 23);
        assert_eq!(options.repeats, 2);
        assert_eq!(options.out, PathBuf::from("report.json"));

        let invalid = Options::parse(
            [
                "--trials".to_owned(),
                "1".to_owned(),
                "--unknown".to_owned(),
                "value".to_owned(),
                "--out".to_owned(),
                "report.json".to_owned(),
            ]
            .into_iter(),
        );
        let error = invalid.err().map(|error| error.to_string());
        assert_eq!(error.as_deref(), Some("unknown flag: --unknown"));
    }

    #[test]
    fn stored_trial_validation_rejects_a_mismatched_objective() {
        let mut trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0);
        trial.state = TrialState::Complete;
        trial.params.insert("x", ParamValue::F64(0.5));
        trial.values = Some(vec![0.0]);
        let deltas = [TrialDelta::new(1, trial)];

        let validation = validate_stored_trials(&deltas, Arm::Tpe, 1, 1, 1);
        assert!(
            validation.is_err(),
            "accepted an objective inconsistent with x"
        );
    }
}
