//! `atune ask` and `atune tell` — the scripted handshake half.
//!
//! No daemon and no RPC: the journal file *is* the coordination point
//! between calls. `ask` samples one parameter for a
//! trial and prints its value on stdout, so a shell can capture it
//! (`lr=$(atune ask lr 'loguniform(1e-4,1e-1)')`); `tell` records that trial's
//! objective.
//!
//! # How `tell` finds its trial
//!
//! The trial is resolved in this order:
//!
//! 1. the `ATUNE_TRIAL` environment variable, the documented handshake — set by
//!    `atune run` on every child, or exported by a script itself;
//! 2. otherwise a **session pointer** a prior `ask` left next to the journal
//!    (`study.jsonl.session`), so the bare two-line flow above works with no
//!    environment plumbing.
//!
//! `ATUNE_TRIAL` always wins, so a `run` child (or an explicit export) overrides
//! the pointer. A single shared pointer per study file is a single-worker
//! convenience; concurrent scripted workers should each set a distinct
//! `ATUNE_TRIAL` (or use `atune run`), exactly as the journal asks distinct
//! workers to carry distinct ids.
//!
//! # Why this is not `Study::tell`
//!
//! [`Study::ask`](atune::study::Study::ask)/[`tell`](atune::study::Study::tell)
//! exchange an in-process `TrialCtx`, which cannot cross the boundary between
//! two separate CLI invocations. `ask`'s *create* path therefore still goes
//! through `Study::ask` (which owns trial creation, the seed, and the
//! `Waiting -> Running` transition), and only the two operations that genuinely
//! need a live context are done against the [`Storage`] trait directly: sampling
//! one extra parameter for an already-running trial (`sample_independent` +
//! `write_params`) and completing a trial (`set_values` + `try_transition`).
//! This does not run a sampler's `after_trial` or a scheduler's `on_trial_end`
//! callback — inert for the stateless TPE and the no-op scheduler, and noted
//! here rather than hidden.

use atune::id::TrialId;
use atune::space::{Distribution, dsl};
use atune::storage::{JournalStorage, Storage};
use atune::study::{Study, StudyConfig};
use atune::trial::TrialState;
use std::sync::Arc;

use crate::cli::{AskArgs, TellArgs};
use crate::common::{
    self, CliError, CliResult, STUDY_ID, build_sampler, direction, open_journal, read_session,
    resolve_study_path, study_exists, study_name,
};

/// Runs `atune ask`: sample one parameter and print its value.
///
/// # Errors
///
/// [`CliError::Usage`] if no study is given or a joined trial is not running;
/// [`CliError::Atune`] for a bad DSL spec, a storage fault, or a sampler fault.
pub(crate) fn ask(args: &AskArgs) -> CliResult<()> {
    let path = resolve_study_path(args.study.clone())?;
    let dist = dsl::parse(&args.spec)?;

    let storage = open_journal(&path)?;
    let sampler = build_sampler(args.sampler, None)?;

    let study = if study_exists(&storage)? {
        Study::builder()
            .storage(storage.clone())
            .sampler(Arc::clone(&sampler))
            .load(STUDY_ID)?
    } else {
        let cfg = StudyConfig::new(study_name(&path, args.study_name.as_deref()))
            .with_seed(args.seed)
            .with_directions([direction(args.maximize)])?;
        Study::builder()
            .storage(storage.clone())
            .sampler(Arc::clone(&sampler))
            .create(cfg)?
    };

    let value_text = match resolve_ask_target(&path, &storage) {
        Some(trial) => join_and_sample(&storage, &sampler, &study, trial, &args.name, &dist)?,
        None => create_and_sample(&study, &path, &args.name, &dist)?,
    };

    // Only the value on stdout — a shell captures exactly this and nothing else.
    println!("{value_text}");
    Ok(())
}

/// The trial an `ask` should join, or `None` to create a fresh one.
///
/// `ATUNE_TRIAL` names a trial explicitly; failing that, a still-running trial
/// left by a prior `ask` is joined so a multi-parameter scripted trial samples
/// each parameter onto one trial. A stale pointer (finished or missing trial) is
/// ignored, and a new trial is created instead.
fn resolve_ask_target(path: &std::path::Path, storage: &JournalStorage) -> Option<TrialId> {
    if let Some(trial) = env_trial() {
        return Some(trial);
    }
    let pointed = read_session(path)?;
    match storage.get_trial(pointed) {
        Ok(trial) if trial.state == TrialState::Running => Some(pointed),
        _ => None,
    }
}

/// Samples `name` onto an existing running trial and returns its rendered value.
///
/// A parameter already recorded on the trial is replayed (not resampled), which
/// is the same rule `Study::ask`'s suggest chain follows.
fn join_and_sample(
    storage: &JournalStorage,
    sampler: &Arc<dyn atune::sampler::Sampler>,
    study: &Study,
    trial: TrialId,
    name: &str,
    dist: &Distribution,
) -> CliResult<String> {
    let frozen = storage.get_trial(trial)?;
    if frozen.state != TrialState::Running {
        return Err(CliError::usage(format!(
            "trial#{} is {:?}, not running; nothing to sample a parameter for",
            trial.get(),
            frozen.state
        )));
    }

    if let Some(existing) = frozen.params.get(name) {
        // Replay: the value already recorded, rendered with its distribution.
        return Ok(common::render_value(
            frozen.distributions.get(name),
            existing,
        ));
    }

    let view = study.view()?;
    let meta = frozen.meta(study.config().seed());
    let value = sampler.sample_independent(&view, &meta, name, dist)?;
    storage.write_params(trial, &[(name.to_owned(), dist.clone(), value)])?;
    Ok(common::render_value(Some(dist), &value))
}

/// Creates a fresh trial through `Study::ask`, samples `name`, and points the
/// session pointer at the trial so the matching `tell` finds it.
fn create_and_sample(
    study: &Study,
    path: &std::path::Path,
    name: &str,
    dist: &Distribution,
) -> CliResult<String> {
    let mut ctx = study
        .ask()?
        .ok_or_else(|| CliError::usage("could not create a trial for this study"))?;
    let value = ctx.suggest(name, dist)?;
    let trial = ctx.meta().id;
    // Dropping the context leaves the trial `Running` in storage; the next
    // `ask` or `tell` for this session picks it up through the pointer.
    drop(ctx);
    common::write_session(path, trial)?;
    Ok(common::render_value(Some(dist), &value))
}

/// Runs `atune tell`: complete the current trial with its objective value(s).
///
/// # Errors
///
/// [`CliError::Usage`] if no study or current trial is resolvable, or the value
/// count does not match the study's directions; [`CliError::Atune`] on a storage
/// fault or if the trial is not running.
pub(crate) fn tell(args: &TellArgs) -> CliResult<()> {
    let path = resolve_study_path(args.study.clone())?;
    let storage = open_journal(&path)?;

    let trial = env_trial().or_else(|| read_session(&path)).ok_or_else(|| {
        CliError::usage(
            "no current trial: run `atune ask` first, or set ATUNE_TRIAL to a running trial",
        )
    })?;

    let frozen = storage.get_trial(trial)?;
    if frozen.state != TrialState::Running {
        return Err(CliError::usage(format!(
            "trial#{} is {:?}, not running; there is nothing to tell",
            trial.get(),
            frozen.state
        )));
    }

    let expected = storage.study_config(STUDY_ID)?.directions().len();
    if args.values.len() != expected {
        return Err(CliError::usage(format!(
            "this study has {expected} objective(s); `tell` got {} value(s)",
            args.values.len()
        )));
    }

    // Values first, then the transition: a finished trial is immutable, so the
    // value has to be durable before the state changes (the order `Study::tell`
    // uses). A lost transition means another worker finished this trial.
    storage.set_values(trial, &args.values)?;
    if !storage.try_transition(trial, TrialState::Running, TrialState::Complete)? {
        return Err(CliError::usage(format!(
            "trial#{} is no longer running; another worker finished it",
            trial.get()
        )));
    }

    common::clear_session(&path);
    let rendered: Vec<String> = args.values.iter().map(ToString::to_string).collect();
    eprintln!(
        "atune tell: trial#{} = {}",
        trial.get(),
        rendered.join(", ")
    );
    Ok(())
}

/// The trial named by `ATUNE_TRIAL`, if it is set and numeric.
fn env_trial() -> Option<TrialId> {
    std::env::var("ATUNE_TRIAL")
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(TrialId::new)
}
