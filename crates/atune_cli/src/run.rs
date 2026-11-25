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
use atune::id::StudyId;
use atune::sampler::Sampler;
use atune::seed_protocol::{Aggregate, Pairing, SeedProtocol};
use atune::space::{Open, SpacePolicy, SpaceSchema};
use atune::storage::{JournalStorage, Storage};
use atune::study::{
    Budget, FinalReport, RetryPolicy, Study, StudyBuilder, StudyConfig, StudyCreateOutcome,
    StudyLocator,
};
use std::sync::Arc;
use std::time::Duration;

use crate::cli::{AggregateKind, PairingKind, RunArgs};
use crate::common::{CliError, CliResult, ENV_SAMPLER};
use crate::{common, report};
use atune::space::{GrowthReason, Side};
use atune::study::{StudyEvent, StudyObserver};
use std::fs;

/// Runs `atune run`.
///
/// # Errors
///
/// [`CliError::Usage`] for a malformed timeout, prune code, or command;
/// [`CliError::Atune`] for a bad DSL spec, a storage fault, or a sampler fault.
/// A *failing child* is not an error here — it is recorded as a failed trial
/// and the run continues, exactly as it does through the library.
pub(crate) fn run(args: &RunArgs) -> CliResult<()> {
    let execution = prepare_run(args)?;
    run_trials(args, &execution)?;
    report_test_stage(args, &execution)
}

struct RunExecution {
    study: Study,
    executor: Subprocess,
    resuming: bool,
    protocol: SeedProtocol,
}

fn prepare_run(args: &RunArgs) -> CliResult<RunExecution> {
    let inputs = parse_run_inputs(args)?;
    let storage = common::open_journal(&args.study, &args.journal)?;
    let existing_id = common::locate_study(storage.as_ref())?;
    let plan = resolve_run_plan(args, storage.as_ref(), existing_id, inputs.schema)?;
    let sampler = common::build_sampler(args.sampler, Some(&plan.exec_schema))?;
    let study = load_run_study(
        args,
        &storage,
        existing_id,
        &plan,
        inputs.supplied_policy,
        sampler,
    )?;
    let executor = build_executor(
        plan.exec_schema,
        inputs.template,
        inputs.timeout,
        inputs.prune_code,
        args,
    )?;
    Ok(RunExecution {
        study,
        executor,
        resuming: plan.resuming,
        protocol: plan.protocol,
    })
}

fn run_trials(args: &RunArgs, execution: &RunExecution) -> CliResult<()> {
    print_run_banner(
        args,
        &execution.study,
        execution.resuming,
        execution.protocol,
    )?;
    execution.executor.run(&execution.study)?;
    report::print_run_summary(&execution.study)
}

fn report_test_stage(args: &RunArgs, execution: &RunExecution) -> CliResult<()> {
    // The final held-out-seed stage: re-rank the top configurations on the
    // disjoint test seeds and report the tune-vs-test gap.
    if execution.protocol.has_test_stage() {
        let report = execution
            .study
            .reevaluate_with(&execution.executor, args.test_top_k)?;
        print_test_report(&execution.study, &report)?;
    }
    Ok(())
}

struct RunInputs {
    template: CommandTemplate,
    timeout: Option<Duration>,
    prune_code: Option<i32>,
    schema: Option<SpaceSchema>,
    supplied_policy: Option<SpacePolicy>,
}

struct RunPlan {
    resuming: bool,
    config: Option<StudyConfig>,
    exec_schema: SpaceSchema,
    protocol: SeedProtocol,
}

fn parse_run_inputs(args: &RunArgs) -> CliResult<RunInputs> {
    let template = build_template(&args.command)?;
    let timeout = validate_timeout(args.timeout)?;
    let prune_code = validate_prune_code(args.prune_exit_code)?;
    validate_target_value(args.target_value)?;
    // Validate supplied DSL before opening the journal. Besides avoiding a
    // duplicate parse on resume, this keeps an invalid invocation from leaving
    // behind an empty-but-real storage file that read commands could mistake
    // for an initialized study.
    let (schema, supplied_policy) = parse_supplied_space(&args.param)?;
    Ok(RunInputs {
        template,
        timeout,
        prune_code,
        schema,
        supplied_policy,
    })
}

fn validate_target_value(target: Option<f64>) -> CliResult<()> {
    // The core refuses a non-finite target only when the handle is built,
    // after a first run has created the study; refuse it before that.
    if let Some(target) = target
        && !target.is_finite()
    {
        return Err(CliError::usage(format!(
            "--target-value must be finite, got {target}"
        )));
    }
    Ok(())
}

fn parse_supplied_space(
    params: &[String],
) -> CliResult<(Option<SpaceSchema>, Option<SpacePolicy>)> {
    if params.is_empty() {
        return Ok((None, None));
    }
    let parsed = common::parse_params(params)?;
    Ok((Some(parsed.schema), Some(parsed.policy)))
}

fn resolve_run_plan(
    args: &RunArgs,
    storage: &dyn Storage,
    existing_id: Option<StudyId>,
    supplied_schema: Option<SpaceSchema>,
) -> CliResult<RunPlan> {
    let resuming = existing_id.is_some();
    // Resolve, together: the config to create (fresh study) or the space to
    // sample against (resumed study, whose declared space is authoritative), and
    // the seed protocol. The protocol is a *persisted property of the study*: on
    // the create path it is built from the flags and stored in the config; on the
    // resume path it is read back from the study and any flag that contradicts it
    // is a usage error — so a fanned study stays fanned across a plain resume
    // instead of silently mixing aggregate and raw objectives.
    let (config, exec_schema, protocol) = match existing_id {
        Some(id) => resolve_resumed_plan(args, storage, id, supplied_schema.as_ref())?,
        None => resolve_fresh_plan(args, supplied_schema)?,
    };
    Ok(RunPlan {
        resuming,
        config,
        exec_schema,
        protocol,
    })
}

fn resolve_resumed_plan(
    args: &RunArgs,
    storage: &dyn Storage,
    id: StudyId,
    supplied_schema: Option<&SpaceSchema>,
) -> CliResult<(Option<StudyConfig>, SpaceSchema, SeedProtocol)> {
    let cfg = storage.study_config(id)?;
    let stored = cfg.seed_protocol();
    check_resumed_protocol_flags(args, stored)?;
    let space = cfg.space().cloned().ok_or_else(|| {
        CliError::usage(
            "the stored study has no declared search space; it cannot be resumed with `atune run`"
                .to_owned(),
        )
    })?;
    if let Some(declared) = supplied_schema
        && declared != &space
    {
        return Err(CliError::usage(format!(
            "the supplied --param declarations conflict with the study's stored search space. \
                 Resume without --param to reuse the stored space; supplied {declared:?}, stored {space:?}"
        )));
    }
    Ok((None, space, stored))
}

fn resolve_fresh_plan(
    args: &RunArgs,
    supplied_schema: Option<SpaceSchema>,
) -> CliResult<(Option<StudyConfig>, SpaceSchema, SeedProtocol)> {
    let schema = supplied_schema.ok_or_else(|| {
        CliError::usage("no parameters to tune: pass at least one --param name=spec".to_owned())
    })?;
    let protocol = build_protocol(args)?;
    let cfg = StudyConfig::new(common::study_name(&args.study, args.name.as_deref()))
        .with_seed(args.seed)
        .with_directions([common::direction(args.maximize)])?
        .with_space(schema.clone())
        .with_seed_protocol(protocol)
        .with_scheduler_capability(ScriptedSchedulerCapability::Nop);
    Ok((Some(cfg), schema, protocol))
}

fn load_run_study(
    args: &RunArgs,
    storage: &Arc<JournalStorage>,
    existing_id: Option<StudyId>,
    plan: &RunPlan,
    supplied_policy: Option<SpacePolicy>,
    sampler: Arc<dyn Sampler>,
) -> CliResult<Study> {
    // A person watching this terminal must see a range move (and,
    // more importantly, hear a brake — a brake moves no bound and is silent
    // by construction). The event deliberately carries no bounds,
    // so the line names the parameter, side and reason; the trial record and
    // `atune doctor` carry the ranges.
    // No `.seed_protocol(..)` on the builder: the protocol now rides inside the
    // config on `create`, and on `load` comes from the stored config.
    let mut builder = Study::builder()
        .storage(Arc::<JournalStorage>::clone(storage))
        .observer(growth_printer(&plan.exec_schema, supplied_policy.as_ref()))
        .sampler(sampler)
        .parallelism(args.parallel)
        .budget(Budget::new_with_trials(args.trials))
        .retry_policy(RetryPolicy::new_with_max_retries(args.retry));
    if let Some(target) = args.target_value {
        builder = builder.target_value(target);
    }
    let study = match plan.config.clone() {
        Some(config) => create_run_study(builder, storage, config)?,
        None => load_resumed_study(builder, existing_id)?,
    };

    reconcile_policy(&study, plan.resuming, supplied_policy, &plan.exec_schema)?;
    Ok(study)
}

fn create_run_study(
    builder: StudyBuilder,
    storage: &Arc<JournalStorage>,
    config: StudyConfig,
) -> CliResult<Study> {
    match StudyLocator::new(&**storage).create_if_empty(config)? {
        StudyCreateOutcome::Created(id) => Ok(builder.load(id)?),
        StudyCreateOutcome::Occupied => Err(CliError::Runtime(
            "another process created the study while this run was starting; rerun to resume its persisted configuration".to_owned(),
        )),
    }
}

fn load_resumed_study(builder: StudyBuilder, existing_id: Option<StudyId>) -> CliResult<Study> {
    let id = existing_id.ok_or_else(|| {
        CliError::usage("the study disappeared while preparing its resume".to_owned())
    })?;
    Ok(builder.load(id)?)
}

/// The one-line study banner `atune run` opens with.
fn print_run_banner(
    args: &RunArgs,
    study: &Study,
    resuming: bool,
    protocol: SeedProtocol,
) -> CliResult<()> {
    common::write_stdout(&format!(
        "atune run: study `{}` ({}), {} trials on {} worker(s), sampler {}{}{}\n",
        common::escape_plain_text(study.config().name()),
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
    ))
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
    append_seed_conflicts(args, stored, &mut conflicts);
    append_pairing_conflict(args, stored, &mut conflicts);
    append_aggregate_conflict(args, stored, &mut conflicts)?;
    if conflicts.is_empty() {
        return Ok(());
    }
    Err(CliError::usage(format!(
        "these flags contradict the study's stored seed protocol: {}. Resume without them to \
         reuse the stored protocol, or start a new study to change it.",
        conflicts.join("; ")
    )))
}

fn append_seed_conflicts(args: &RunArgs, stored: SeedProtocol, conflicts: &mut Vec<String>) {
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
}

fn append_pairing_conflict(args: &RunArgs, stored: SeedProtocol, conflicts: &mut Vec<String>) {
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
}

fn append_aggregate_conflict(
    args: &RunArgs,
    stored: SeedProtocol,
    conflicts: &mut Vec<String>,
) -> CliResult<()> {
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
    Ok(())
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
    common::write_stdout(&format!(
        "atune run: test-seed re-evaluation of {} config(s):\n",
        report.entries.len()
    ))?;
    print_test_entries(report)?;
    print_test_best(study, report)
}

fn print_test_entries(report: &FinalReport) -> CliResult<()> {
    for entry in &report.entries {
        common::write_stdout(&format!(
            "  #{:<4} tune {:>12.6}  test {:>12.6}  overfit gap {:>+12.6}\n",
            entry.number.get(),
            entry.tune_value,
            entry.test_value,
            entry.overfit_gap,
        ))?;
    }
    Ok(())
}

fn print_test_best(study: &Study, report: &FinalReport) -> CliResult<()> {
    match report.best {
        Some(number) => {
            let changed = if report.best_changed_under_test() {
                " (differs from the tune-ranked best — tuning overfit its seeds)"
            } else {
                ""
            };
            common::write_stdout(&format!(
                "atune run: test-seed best is trial #{}{changed}\n",
                number.get()
            ))?;
            // Show the winner's configuration, read straight from the study.
            let view = study.view()?;
            if let Some(trial) = view.all().find(|trial| trial.number == number) {
                common::write_stdout(&report::config_block(trial))?;
            }
        }
        None => common::write_stdout("atune run: no configuration survived its test seeds\n")?,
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
    let mut executor = Subprocess::try_new(schema, template)?;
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
    let journal = fs::canonicalize(&args.study).unwrap_or_else(|_| args.study.clone());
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
        .ok_or_else(|| CliError::usage("no program to run after `--`".to_owned()))?;
    Ok(CommandTemplate::try_new(program, args)?)
}

/// Validates a `--timeout` in seconds into a [`Duration`].
///
/// # Errors
///
/// [`CliError::Usage`] for a non-positive, non-finite, or overflowing value,
/// and for one that rounds to a zero duration, which the executor would read
/// as no bound.
fn validate_timeout(timeout: Option<f64>) -> CliResult<Option<Duration>> {
    let Some(seconds) = timeout else {
        return Ok(None);
    };
    if !(seconds.is_finite() && seconds > 0.0) {
        return Err(CliError::usage(format!(
            "--timeout must be a positive number of seconds, got {seconds}"
        )));
    }
    let duration = Duration::try_from_secs_f64(seconds)
        .map_err(|_| CliError::usage(format!("--timeout {seconds} is out of range")))?;
    if duration.is_zero() {
        return Err(CliError::usage(format!(
            "--timeout {seconds} rounds to a zero duration; omit --timeout for no bound"
        )));
    }
    Ok(Some(duration))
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

/// The run-line printer as a study observer: a person watching this
/// terminal must see a range move (and, more importantly, hear a brake — a
/// brake moves no bound and is silent by construction). The event
/// deliberately carries no bounds, so the line names the parameter,
/// side and reason; the trial record and `atune doctor` carry the ranges.
///
/// The parameter index is resolved against the name-sorted union of the
/// declared schema and the supplied policy — the same order the event was
/// emitted under.
fn growth_printer(
    exec_schema: &SpaceSchema,
    policy: Option<&SpacePolicy>,
) -> Arc<dyn StudyObserver> {
    let names = growth_parameter_names(exec_schema, policy);
    Arc::new(move |event: &StudyEvent| print_growth_event(&names, event))
}

fn growth_parameter_names(exec_schema: &SpaceSchema, policy: Option<&SpacePolicy>) -> Vec<String> {
    let mut names: Vec<String> = exec_schema.names().map(str::to_owned).collect();
    if let Some(policy) = policy {
        for (name, _) in policy.iter() {
            if !names.iter().any(|known| known == name) {
                names.push(name.to_owned());
            }
        }
    }
    names.sort_unstable();
    names
}

fn print_growth_event(names: &[String], event: &StudyEvent) {
    if let Some(line) = growth_line(names, event) {
        let _ = common::write_stdout(&line);
    }
}

fn growth_line(names: &[String], event: &StudyEvent) -> Option<String> {
    if let StudyEvent::SpaceGrowthDecided {
        param,
        side,
        reason,
        ..
    } = event
    {
        let name = names
            .get(*param as usize)
            .map_or("<unknown>", String::as_str);
        let side = match side {
            Side::Low => "lower",
            Side::High => "upper",
        };
        let verdict = growth_verdict(*reason);
        return Some(format!(
            "atune run: `{}` {side} bound — {verdict}\n",
            common::escape_plain_text(name)
        ));
    }
    None
}

fn growth_verdict(reason: GrowthReason) -> &'static str {
    match reason {
        GrowthReason::Crowding => "range grew (crowding)",
        GrowthReason::VetoRolledBack => "range rolled back — the added region only ever failed",
        GrowthReason::VetoFrozen => "growth stopped — most trials in the added region failed",
        GrowthReason::LimitReached => "growth stopped at the declared limit",
        GrowthReason::CapReached => "growth stopped (expansion cap)",
        GrowthReason::SignBarrier => "growth stopped at zero (sign barrier)",
        GrowthReason::NotRepresentable => {
            "growth stopped (the next range would not be representable)"
        }
        _ => "growth decision (unknown reason)",
    }
}

/// `open=up` and `open=down` lower to the same `Distribution`.
///
/// On create the parsed policy is registered into its per-parameter slots; on
/// a resume that passed `--param`, the parsed policy must equal the stored
/// slots exactly — the schema comparison in `run` is structurally blind to it.
fn reconcile_policy(
    study: &Study,
    resuming: bool,
    supplied_policy: Option<SpacePolicy>,
    exec_schema: &SpaceSchema,
) -> CliResult<()> {
    if resuming {
        if let Some(policy) = supplied_policy {
            verify_resumed_policy(study, &policy, exec_schema)?;
        }
    } else {
        register_new_policy(study, supplied_policy)?;
    }
    Ok(())
}

fn register_new_policy(study: &Study, supplied_policy: Option<SpacePolicy>) -> CliResult<()> {
    let policy = supplied_policy.unwrap_or_default();
    study.register_policy(&policy)?;
    let open_count = policy.len();
    if open_count > 0 {
        let _ = common::write_stdout(&format!(
            "atune run: {open_count} open parameter(s) recorded — bounds may grow \
             while the study runs; every decision is printed here and journaled\n"
        ));
    }
    Ok(())
}

fn verify_resumed_policy(
    study: &Study,
    policy: &SpacePolicy,
    exec_schema: &SpaceSchema,
) -> CliResult<()> {
    for spec in exec_schema {
        let name = spec.name();
        let stored = study.policy_for(name)?;
        let parsed = policy.get(name);
        if !policies_agree(stored.as_ref(), parsed) {
            return Err(policy_conflict(name, stored.as_ref(), parsed));
        }
    }
    Ok(())
}

fn policies_agree(stored: Option<&Open>, parsed: Option<&Open>) -> bool {
    match (stored, parsed) {
        (None, None) => true,
        (Some(stored), Some(parsed)) => stored == parsed,
        _ => false,
    }
}

fn policy_conflict(name: &str, stored: Option<&Open>, parsed: Option<&Open>) -> CliError {
    let stored_text = stored.map_or_else(
        || "no open declaration".to_owned(),
        |open| format!("seeds {}", open.seed()),
    );
    let parsed_text = parsed.map_or_else(
        || "no open declaration".to_owned(),
        |open| format!("{}", open.seed()),
    );
    CliError::usage(format!(
        "the stored space policy for `{name}` {stored_text}; this run passes \
         {parsed_text}. A policy is fixed when it is first declared. Pass no \
         --param to reuse it, or start a new study"
    ))
}

#[cfg(test)]
mod tests {
    use atune::atune_core::id::{StudyId, WorkerId};
    use atune::atune_core::seed_protocol::{Aggregate, SeedProtocol};
    use atune::atune_core::space::{GrowthReason, Side};
    use atune::atune_core::study::StudyEvent;
    use atune::atune_core::telemetry::OperationId;
    use atune::space::Open;
    use clap::Parser;

    use crate::cli::{Cli, Command, RunArgs};

    fn run_args(flags: &[&str]) -> RunArgs {
        let mut arguments = vec!["atune", "run", "--study", "study.atj", "--trials", "1"];
        arguments.extend_from_slice(flags);
        arguments.extend_from_slice(&["--", "true"]);
        let command = match Cli::try_parse_from(arguments)
            .expect("valid run arguments")
            .command
        {
            Command::Run(args) => Some(args),
            _ => None,
        };
        command.expect("run arguments parse as the run command")
    }

    #[test]
    fn aggregate_conflicts_report_only_changed_stored_settings() {
        let args = run_args(&["--aggregate", "median"]);
        let stored = SeedProtocol::new().with_aggregate(Aggregate::Mean);
        let mut conflicts = Vec::new();
        super::append_aggregate_conflict(&args, stored, &mut conflicts)
            .expect("finite aggregate setting");
        assert_eq!(
            conflicts,
            ["--aggregate median (the study was created with mean)"]
        );

        let args = run_args(&["--aggregate", "mean"]);
        conflicts.clear();
        super::append_aggregate_conflict(&args, stored, &mut conflicts)
            .expect("matching aggregate");
        assert_eq!(conflicts, Vec::<String>::new());

        let args = run_args(&["--std-lambda", "2"]);
        conflicts.clear();
        super::append_aggregate_conflict(&args, stored, &mut conflicts)
            .expect("lambda ignored by mean aggregate");
        assert_eq!(conflicts, Vec::<String>::new());

        let stored = SeedProtocol::new().with_aggregate(Aggregate::MeanMinusStd(1.0));
        super::append_aggregate_conflict(&args, stored, &mut conflicts).expect("finite lambda");
        assert_eq!(
            conflicts,
            ["--std-lambda 2 (the study was created with mean-minus-std(lambda=1))"]
        );

        let args = run_args(&["--std-lambda", "1"]);
        conflicts.clear();
        super::append_aggregate_conflict(&args, stored, &mut conflicts)
            .expect("matching stored lambda");
        assert_eq!(conflicts, Vec::<String>::new());

        let args = run_args(&[]);
        super::append_aggregate_conflict(&args, stored, &mut conflicts)
            .expect("omitted aggregate setting");
        assert_eq!(conflicts, Vec::<String>::new());

        let args = run_args(&["--aggregate", "mean-minus-std", "--std-lambda", "NaN"]);
        assert_eq!(
            super::append_aggregate_conflict(&args, stored, &mut conflicts)
                .expect_err("non-finite lambda is rejected")
                .to_string(),
            "--std-lambda must be a finite number, got NaN"
        );
    }

    #[test]
    fn growth_verdicts_keep_each_user_facing_reason_distinct() {
        let cases = [
            (GrowthReason::Crowding, "range grew (crowding)"),
            (
                GrowthReason::VetoRolledBack,
                "range rolled back — the added region only ever failed",
            ),
            (
                GrowthReason::VetoFrozen,
                "growth stopped — most trials in the added region failed",
            ),
            (
                GrowthReason::LimitReached,
                "growth stopped at the declared limit",
            ),
            (GrowthReason::CapReached, "growth stopped (expansion cap)"),
            (
                GrowthReason::SignBarrier,
                "growth stopped at zero (sign barrier)",
            ),
            (
                GrowthReason::NotRepresentable,
                "growth stopped (the next range would not be representable)",
            ),
        ];
        for (reason, expected) in cases {
            assert_eq!(super::growth_verdict(reason), expected);
        }
    }

    #[test]
    fn policies_agree_rejects_an_open_declaration_on_only_one_side() {
        let open = Open::new_with_linear(0.0..=1.0);

        assert!(!super::policies_agree(Some(&open), None));
        assert!(!super::policies_agree(None, Some(&open)));
    }

    #[test]
    fn growth_lines_resolve_names_sides_and_ignore_other_events() {
        let event = StudyEvent::SpaceGrowthDecided {
            study: StudyId::new(2),
            param: 1,
            side: Side::High,
            reason: GrowthReason::LimitReached,
            operation: OperationId::new(4),
        };
        assert_eq!(
            super::growth_line(&["a".to_owned(), "b".to_owned()], &event),
            Some("atune run: `b` upper bound — growth stopped at the declared limit\n".to_owned())
        );

        let unknown = StudyEvent::SpaceGrowthDecided {
            study: StudyId::new(2),
            param: 9,
            side: Side::Low,
            reason: GrowthReason::Crowding,
            operation: OperationId::new(4),
        };
        assert_eq!(
            super::growth_line(&[], &unknown),
            Some("atune run: `<unknown>` lower bound — range grew (crowding)\n".to_owned())
        );

        let other = StudyEvent::StudyCreated {
            study: StudyId::new(2),
            worker: WorkerId::new(3),
            operation: OperationId::NONE,
        };
        assert_eq!(super::growth_line(&[], &other), None);
    }
}
