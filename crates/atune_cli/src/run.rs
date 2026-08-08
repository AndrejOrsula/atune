//! `atune run` — the headline one-shot subprocess tuner.
//!
//! It builds a [`Study`] over the journal file, wires the requested sampler
//! (TPE by default), and drives the [`Subprocess`] executor: for each of `N`
//! trials it samples the `--param` distributions, substitutes them into the
//! child's argument vector and environment, spawns the child, and maps its
//! stdout/exit-status to the trial's outcome. All of that lives in
//! `atune_core`; this module only assembles it from the command line.

use atune::atune_core::scheduler::ScriptedSchedulerCapability;
use atune::exec::{CommandTemplate, DEFAULT_PARAM_PREFIX, Subprocess};
use atune::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune::space::SpaceSchema;
use atune::storage::Storage;
use atune::study::{
    Budget, FinalReport, RetryPolicy, Study, StudyConfig, StudyCreateOutcome, StudyLocator,
};
use std::time::Duration;

use crate::cli::{AggregateKind, PairingKind, RunArgs};
use crate::common::{
    CliError, CliResult, ENV_SAMPLER, build_sampler, direction, locate_study, open_journal,
    parse_params, study_name,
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
    let template = build_template(&args.command)?;
    let timeout = validate_timeout(args.timeout)?;
    let prune_code = validate_prune_code(args.prune_exit_code)?;
    // Validate supplied DSL before opening the journal. Besides avoiding a
    // duplicate parse on resume, this keeps an invalid invocation from leaving
    // behind an empty-but-real storage file that read commands could mistake
    // for an initialized study.
    let supplied_space = if args.param.is_empty() {
        None
    } else {
        Some(parse_params(&args.param)?)
    };

    let storage = open_journal(&args.study)?;
    let existing_id = locate_study(&storage)?;
    let resuming = existing_id.is_some();

    // Resolve, together: the config to create (fresh study) or the space to
    // sample against (resumed study, whose declared space is authoritative), and
    // the seed protocol. The protocol is a *persisted property of the study*: on
    // the create path it is built from the flags and stored in the config; on the
    // resume path it is read back from the study and any flag that contradicts it
    // is a usage error — so a fanned study stays fanned across a plain resume
    // instead of silently mixing aggregate and raw objectives.
    let (config, exec_schema, protocol) = if let Some(id) = existing_id {
        let cfg = storage.study_config(id)?;
        let stored = cfg.seed_protocol();
        check_resumed_protocol_flags(args, stored)?;
        let space = cfg.space().cloned().ok_or_else(|| {
            CliError::usage(
                "the stored study has no declared search space; it cannot be resumed with `atune run`",
            )
        })?;
        if let Some(declared) = &supplied_space
            && *declared != space
        {
            return Err(CliError::usage(format!(
                "the supplied --param declarations conflict with the study's stored search space. \
                 Resume without --param to reuse the stored space; supplied {declared:?}, stored {space:?}"
            )));
        }
        (None, space, stored)
    } else {
        let parsed = supplied_space.ok_or_else(|| {
            CliError::usage("no parameters to tune: pass at least one --param name=spec")
        })?;
        let protocol = build_protocol(args)?;
        let cfg = StudyConfig::new(study_name(&args.study, args.name.as_deref()))
            .with_seed(args.seed)
            .with_directions([direction(args.maximize)])?
            .with_space(parsed.clone())
            .with_seed_protocol(protocol)
            .with_scheduler_capability(ScriptedSchedulerCapability::Nop);
        (Some(cfg), parsed, protocol)
    };

    let sampler = build_sampler(args.sampler, Some(&exec_schema))?;
    // No `.seed_protocol(..)` on the builder: the protocol now rides inside the
    // config on `create`, and on `load` comes from the stored config.
    let builder = Study::builder()
        .storage(storage.clone())
        .sampler(sampler)
        .parallelism(args.parallel)
        .budget(Budget::trials(args.trials))
        .retry_policy(RetryPolicy::times(args.retry));
    let study = match config {
        Some(cfg) => match StudyLocator::new(&*storage).create_if_empty(cfg)? {
            StudyCreateOutcome::Created(id) => builder.load(id)?,
            StudyCreateOutcome::Occupied => {
                return Err(CliError::usage(
                    "another process created the study while this run was starting; rerun to resume its persisted configuration",
                ));
            }
        },
        None => builder.load(existing_id.ok_or_else(|| {
            CliError::usage("the study disappeared while preparing its resume")
        })?)?,
    };

    let executor = build_executor(exec_schema, template, timeout, prune_code, args)?;

    println!(
        "atune run: study `{}` ({}), {} trials on {} worker(s), sampler {}{}{}",
        study.config().name(),
        if resuming { "resumed" } else { "new" },
        args.trials,
        args.parallel,
        args.sampler,
        if protocol.fans() {
            format!(
                ", {} seeds ({} {})",
                protocol.effective_tune_seeds(),
                pairing_label(protocol.pairing()),
                aggregate_label(protocol.aggregate())
            )
        } else {
            String::new()
        },
        if args.retry > 0 {
            format!(", retry x{}", args.retry)
        } else {
            String::new()
        },
    );

    executor.run(&study)?;
    report::print_run_summary(&study)?;

    // The final held-out-seed stage: re-rank the top configurations on the
    // disjoint test seeds and report the tune-vs-test gap.
    if protocol.has_test_stage() {
        let report = study.reevaluate_with(&executor, args.test_top_k)?;
        print_test_report(&study, &report)?;
    }
    Ok(())
}

/// The fan width when `--seeds` is absent (single-seed, no fan).
const DEFAULT_SEEDS: u32 = 1;
/// The number of held-out test seeds when `--test-seeds` is absent (stage off).
const DEFAULT_TEST_SEEDS: u32 = 0;
/// The dispersion weight when `--std-lambda` is absent.
const DEFAULT_STD_LAMBDA: f64 = 1.0;

/// Builds the multi-seed protocol from the `--seeds`/`--test-seeds`/… flags,
/// filling every unset flag with its default. Used on the **create** path.
///
/// # Errors
///
/// [`CliError::Usage`] for a non-finite `--std-lambda`.
fn build_protocol(args: &RunArgs) -> CliResult<SeedProtocol> {
    Ok(SeedProtocol::new()
        .with_tune_seeds(args.seeds.unwrap_or(DEFAULT_SEEDS))
        .with_test_seeds(args.test_seeds.unwrap_or(DEFAULT_TEST_SEEDS))
        .with_pairing(to_core_pairing(args.pairing.unwrap_or(PairingKind::Paired)))
        .with_aggregate(resolve_aggregate(
            args.aggregate.unwrap_or(AggregateKind::Iqm),
            args.std_lambda,
        )?))
}

/// Maps the CLI pairing enum to the core [`Pairing`].
const fn to_core_pairing(kind: PairingKind) -> Pairing {
    match kind {
        PairingKind::Paired => Pairing::Paired,
        PairingKind::Independent => Pairing::Independent,
    }
}

/// Maps the CLI aggregate enum — and, for `mean-minus-std`, its dispersion
/// weight — to the core [`Aggregate`].
///
/// # Errors
///
/// [`CliError::Usage`] for a non-finite `--std-lambda`.
fn resolve_aggregate(kind: AggregateKind, std_lambda: Option<f64>) -> CliResult<Aggregate> {
    Ok(match kind {
        AggregateKind::Mean => Aggregate::Mean,
        AggregateKind::Median => Aggregate::Median,
        AggregateKind::Iqm => Aggregate::Iqm,
        AggregateKind::MeanMinusStd => {
            let lambda = std_lambda.unwrap_or(DEFAULT_STD_LAMBDA);
            if !lambda.is_finite() {
                return Err(CliError::usage(format!(
                    "--std-lambda must be a finite number, got {lambda}"
                )));
            }
            Aggregate::MeanMinusStd(lambda)
        }
    })
}

/// Rejects seed-protocol flags that contradict a resumed study's **stored**
/// protocol.
///
/// The protocol is fixed at creation and persisted with the study, so a resume
/// that passes a protocol flag disagreeing with the stored value is a user error
/// rather than a silent switch to a second, incompatible objective semantics
/// (an aggregate over `k` replicates vs a single raw draw). A resume that passes
/// no protocol flag — or one that agrees — uses the stored protocol. Each flag
/// is checked only when it is actually given, so re-passing some-but-not-all of
/// the original flags never trips a false conflict on the ones left unset.
///
/// # Errors
///
/// [`CliError::Usage`] listing every flag that disagrees.
fn check_resumed_protocol_flags(args: &RunArgs, stored: SeedProtocol) -> CliResult<()> {
    let mut conflicts = Vec::new();
    if let Some(seeds) = args.seeds
        && seeds != stored.tune_seeds()
    {
        conflicts.push(format!(
            "--seeds {seeds} (the study was created with {})",
            stored.tune_seeds()
        ));
    }
    if let Some(test_seeds) = args.test_seeds
        && test_seeds != stored.test_seeds()
    {
        conflicts.push(format!(
            "--test-seeds {test_seeds} (the study was created with {})",
            stored.test_seeds()
        ));
    }
    if let Some(kind) = args.pairing {
        let pairing = to_core_pairing(kind);
        if pairing != stored.pairing() {
            conflicts.push(format!(
                "--pairing {} (the study was created with {})",
                pairing_label(pairing),
                pairing_label(stored.pairing())
            ));
        }
    }
    match args.aggregate {
        // The aggregate and its dispersion weight are one setting.
        Some(kind) => {
            let aggregate = resolve_aggregate(kind, args.std_lambda)?;
            if aggregate != stored.aggregate() {
                conflicts.push(format!(
                    "--aggregate {} (the study was created with {})",
                    aggregate_label(aggregate),
                    aggregate_label(stored.aggregate())
                ));
            }
        }
        // A lone --std-lambda matters only when the stored aggregate uses it;
        // otherwise it is ignored, matching its "ignored otherwise" documentation.
        // The comparison routes through `Aggregate`'s equality, never a bare
        // float compare.
        None => {
            if let Some(lambda) = args.std_lambda
                && matches!(stored.aggregate(), Aggregate::MeanMinusStd(_))
                && Aggregate::MeanMinusStd(lambda) != stored.aggregate()
            {
                conflicts.push(format!(
                    "--std-lambda {lambda} (the study was created with {})",
                    aggregate_label(stored.aggregate())
                ));
            }
        }
    }
    if conflicts.is_empty() {
        return Ok(());
    }
    Err(CliError::usage(format!(
        "these flags contradict the study's stored seed protocol: {}. Resume without them to \
         reuse the stored protocol, or start a new study to change it.",
        conflicts.join("; ")
    )))
}

/// A short label for a [`Pairing`], matching the `--pairing` value it parses from.
const fn pairing_label(pairing: Pairing) -> &'static str {
    match pairing {
        Pairing::Paired => "paired",
        Pairing::Independent => "independent",
    }
}

/// A short label for an [`Aggregate`], matching the `--aggregate` value it parses
/// from (the dispersion weight is shown for `mean-minus-std`).
fn aggregate_label(aggregate: Aggregate) -> String {
    match aggregate {
        Aggregate::Mean => "mean".to_owned(),
        Aggregate::Median => "median".to_owned(),
        Aggregate::Iqm => "iqm".to_owned(),
        Aggregate::MeanMinusStd(lambda) => format!("mean-minus-std(lambda={lambda})"),
    }
}

/// Prints the held-out-seed re-evaluation summary.
///
/// # Errors
///
/// [`CliError::Atune`] on a sync fault while resolving the test-ranked best.
fn print_test_report(study: &Study, report: &FinalReport) -> CliResult<()> {
    println!(
        "atune run: test-seed re-evaluation of {} config(s):",
        report.entries.len()
    );
    for entry in &report.entries {
        println!(
            "  #{:<4} tune {:>12.6}  test {:>12.6}  overfit gap {:>+12.6}",
            entry.number.get(),
            entry.tune_value,
            entry.test_value,
            entry.overfit_gap,
        );
    }
    match report.best {
        Some(number) => {
            let changed = if report.best_changed_under_test() {
                " (differs from the tune-ranked best — tuning overfit its seeds)"
            } else {
                ""
            };
            println!(
                "atune run: test-seed best is trial #{}{changed}",
                number.get()
            );
            // Show the winner's configuration, read straight from the study.
            if let Some(trial) = study
                .view()?
                .all()
                .find(|trial| trial.number == number)
                .cloned()
            {
                print!("{}", report::config_block(&trial));
            }
        }
        None => println!("atune run: no configuration survived its test seeds"),
    }
    Ok(())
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
    executor = executor.env(ENV_SAMPLER, args.sampler.to_string());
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
