//! `atune run` — the headline one-shot subprocess tuner.
//!
//! It builds a [`Study`] over the journal file, wires the requested sampler
//! (TPE by default), and drives the [`Subprocess`] executor: for each of `N`
//! trials it samples the `--param` distributions, substitutes them into the
//! child's argument vector and environment, spawns the child, and maps its
//! stdout/exit-status to the trial's outcome. All of that lives in
//! `atune_core`; this module only assembles it from the command line.

use atune::exec::{CommandTemplate, DEFAULT_PARAM_PREFIX, Subprocess};
use atune::space::SpaceSchema;
use atune::storage::Storage;
use atune::study::{Budget, RetryPolicy, Study, StudyConfig};
use std::time::Duration;

use crate::cli::RunArgs;
use crate::common::{
    CliError, CliResult, STUDY_ID, build_sampler, direction, open_journal, parse_params,
    study_exists, study_name,
};
use crate::report;

/// Runs `atune run`.
///
/// # Errors
///
/// [`CliError::Usage`] for a malformed timeout, prune code, or command;
/// [`CliError::Atune`] for a bad DSL spec, a storage fault, or a sampler fault.
/// A *failing child* is not an error here — it is recorded as a failed trial
/// and the run continues, exactly as it does through the library.
pub(crate) fn run(args: &RunArgs) -> CliResult<()> {
    let parsed = parse_params(&args.param)?;
    let template = build_template(&args.command)?;
    let timeout = validate_timeout(args.timeout)?;
    let prune_code = validate_prune_code(args.prune_exit_code)?;

    let storage = open_journal(&args.study)?;
    let resuming = study_exists(&storage)?;

    // Resolve the config to create (fresh study) or the space to sample against
    // (resumed study, whose declared space is authoritative).
    let (config, exec_schema) = if resuming {
        let cfg = storage.study_config(STUDY_ID)?;
        let space = cfg.space().cloned().unwrap_or_else(|| parsed.clone());
        (None, space)
    } else {
        let cfg = StudyConfig::new(study_name(&args.study, args.name.as_deref()))
            .with_seed(args.seed)
            .with_directions([direction(args.maximize)])?
            .with_space(parsed.clone());
        (Some(cfg), parsed)
    };

    let sampler = build_sampler(args.sampler, Some(&exec_schema))?;
    let builder = Study::builder()
        .storage(storage.clone())
        .sampler(sampler)
        .parallelism(args.parallel)
        .budget(Budget::trials(args.trials))
        .retry_policy(RetryPolicy::times(args.retry));
    let study = match config {
        Some(cfg) => builder.create(cfg)?,
        None => builder.load(STUDY_ID)?,
    };

    let executor = build_executor(exec_schema, template, timeout, prune_code, args)?;

    println!(
        "atune run: study `{}` ({}), {} trials on {} worker(s), sampler {}{}",
        study.config().name(),
        if resuming { "resumed" } else { "new" },
        args.trials,
        args.parallel,
        args.sampler,
        if args.retry > 0 {
            format!(", retry x{}", args.retry)
        } else {
            String::new()
        },
    );

    executor.run(&study)?;
    report::print_run_summary(&study)
}

/// Assembles the [`Subprocess`] executor from the parsed arguments.
fn build_executor(
    schema: SpaceSchema,
    template: CommandTemplate,
    timeout: Option<Duration>,
    prune_code: Option<i32>,
    args: &RunArgs,
) -> CliResult<Subprocess> {
    let mut executor = Subprocess::new(schema, template)?;
    if let Some(timeout) = timeout {
        executor = executor.timeout(timeout);
    }
    if let Some(code) = prune_code {
        executor = executor.prune_exit_code(code);
    }
    if args.export_params {
        executor = executor.export_params(DEFAULT_PARAM_PREFIX);
    }
    // Let a child locate the journal, so a subprocess trial may itself use
    // `atune ask` to sample extra parameters (it joins the trial named by the
    // executor's `ATUNE_TRIAL`). The canonical path survives the child's own
    // working directory; if it cannot be canonicalized, the given path is still
    // usable from the parent's directory.
    let journal = std::fs::canonicalize(&args.study).unwrap_or_else(|_| args.study.clone());
    executor = executor.env("ATUNE_JOURNAL", journal);
    Ok(executor)
}

/// Splits the post-`--` command into a program and its argument templates.
///
/// # Errors
///
/// [`CliError::Usage`] if the command is empty; [`CliError::Atune`] if an
/// argument template has an unbalanced or empty brace.
fn build_template(command: &[String]) -> CliResult<CommandTemplate> {
    let (program, args) = command
        .split_first()
        .ok_or_else(|| CliError::usage("no program to run after `--`"))?;
    Ok(CommandTemplate::new(program, args)?)
}

/// Validates a `--timeout` in seconds into a [`Duration`].
///
/// # Errors
///
/// [`CliError::Usage`] for a non-positive, non-finite, or overflowing value.
fn validate_timeout(timeout: Option<f64>) -> CliResult<Option<Duration>> {
    let Some(seconds) = timeout else {
        return Ok(None);
    };
    if !(seconds.is_finite() && seconds > 0.0) {
        return Err(CliError::usage(format!(
            "--timeout must be a positive number of seconds, got {seconds}"
        )));
    }
    Duration::try_from_secs_f64(seconds)
        .map(Some)
        .map_err(|_| CliError::usage(format!("--timeout {seconds} is out of range")))
}

/// Validates a `--prune-exit-code`.
///
/// Only the low 8 bits of an exit code survive on Unix, so a prune code must
/// lie in `1..=255` and differ from a successful `0`.
///
/// # Errors
///
/// [`CliError::Usage`] for a code outside `1..=255`.
fn validate_prune_code(code: Option<i32>) -> CliResult<Option<i32>> {
    match code {
        None => Ok(None),
        Some(code) if (1..=255).contains(&code) => Ok(Some(code)),
        Some(code) => Err(CliError::usage(format!(
            "--prune-exit-code must be in 1..=255 (0 means success), got {code}"
        ))),
    }
}
