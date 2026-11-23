//! Child environment construction and executor environment contract.

use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::objective::TrialCtx;
use crate::scheduler::RestartMode;
use std::collections::BTreeMap;
use std::env;
use std::ffi::{OsStr, OsString};
use std::process::Command;

/// The exit code a child uses to say "prune this trial", by default.
///
/// A child that exits with this code is recorded [`Pruned`](crate::trial::TrialState::Pruned)
/// rather than failed. Override it with [`crate::exec::Subprocess::prune_exit_code`] if `42`
/// collides with a meaningful code of the program being tuned. Only the low 8
/// bits of an exit code survive on Unix, so a prune code must lie in `1..=255`
/// and differ from `0`.
pub const PRUNE_EXIT_CODE: i32 = 42;

/// Validates the exit-status namespace reserved for pruning.
pub(super) fn validate_prune_exit_code(code: i32) -> Result<()> {
    if (1..=255).contains(&code) {
        Ok(())
    } else {
        Err(Error::InvalidSpace(format!(
            "prune exit code must be in 1..=255, got {code}"
        )))
    }
}

/// Validates a retained-output bound; `what` names it in the error.
///
/// Zero is rejected rather than silently reinterpreted. The reader treats a cap
/// of `0` as "retain everything" ([`crate::exec::run_capped`] documents that sentinel for a
/// caller that genuinely wants unbounded capture), so accepting it here would
/// remove the only memory bound a runaway child faces while
/// [`capture_limit`](crate::exec::Subprocess::capture_limit) or
/// [`stderr_limit`](crate::exec::Subprocess::stderr_limit) still promised one — a
/// silent clamp in the dangerous direction.
pub(super) fn validate_capture_limit(what: &str, bytes: usize) -> Result<()> {
    let max = super::MAX_OUTPUT_CAPTURE_LIMIT;
    if (1..=max).contains(&bytes) {
        Ok(())
    } else {
        Err(Error::InvalidSpace(format!(
            "the {what} must be in 1..={max} bytes, got {bytes}"
        )))
    }
}

/// Whether `key` belongs to the reserved exported-parameter namespace.
///
/// Environment keys are byte strings on Unix and UTF-16 strings on Windows.
/// Lossy conversion is sufficient for this ASCII prefix: invalid suffix bytes
/// do not hide a key whose prefix is reserved, while keys that are not in the
/// namespace remain untouched. Windows compares environment names without
/// regard to ASCII case.
fn is_reserved_param_env_key(key: &OsString) -> bool {
    let key = key.to_string_lossy();
    #[cfg(windows)]
    {
        key.get(..DEFAULT_PARAM_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(DEFAULT_PARAM_PREFIX))
    }
    #[cfg(not(windows))]
    {
        key.starts_with(DEFAULT_PARAM_PREFIX)
    }
}

/// Validates the environment keys an executor would export.
///
/// Search-space names intentionally have a smaller contract than operating
/// system environment keys. Keep that distinction here: only an enabled
/// export path rejects an invalid resulting key, rather than making every
/// parameter name globally invalid.
pub(super) fn validate_param_exports(names: &[String], prefix: Option<&str>) -> Result<()> {
    let Some(prefix) = prefix else {
        return Ok(());
    };
    validate_param_prefix(prefix)?;

    #[cfg(windows)]
    let mut seen = BTreeMap::<String, String>::new();
    for name in names {
        #[cfg(windows)]
        validate_windows_key_collision(&mut seen, &exported_param_key(name, prefix)?)?;
        #[cfg(not(windows))]
        exported_param_key(name, prefix)?;
    }
    Ok(())
}

fn validate_param_prefix(prefix: &str) -> Result<()> {
    if prefix.is_empty() {
        return Err(Error::InvalidSpace(
            "the exported parameter prefix cannot be empty".to_owned(),
        ));
    }
    if prefix.contains('=') || prefix.contains('\0') {
        return Err(Error::InvalidSpace(format!(
            "the exported parameter prefix `{prefix}` contains `=` or NUL"
        )));
    }
    Ok(())
}

fn exported_param_key(name: &str, prefix: &str) -> Result<String> {
    if name.is_empty() {
        return Err(Error::InvalidSpace(
            "an exported parameter name cannot be empty".to_owned(),
        ));
    }
    let key = format!("{prefix}{name}");
    if key.is_empty() || key.contains('=') || key.contains('\0') {
        return Err(Error::InvalidSpace(format!(
            "the exported parameter key `{key}` contains `=` or NUL"
        )));
    }
    if let Some(reserved) = framework_env_key(&key) {
        return Err(Error::InvalidSpace(format!(
            "exported parameter key `{key}` conflicts with reserved framework environment key `{reserved}`"
        )));
    }
    Ok(key)
}

#[cfg(windows)]
fn validate_windows_key_collision(seen: &mut BTreeMap<String, String>, key: &str) -> Result<()> {
    let folded = key.to_lowercase();
    if let Some(previous) = seen.insert(folded, key.to_owned()) {
        return Err(Error::InvalidSpace(format!(
            "exported parameter keys `{previous}` and `{key}` collide on Windows"
        )));
    }
    Ok(())
}

/// Refuses a deadline variable that would replace the framework's identity or
/// operation context in the child environment.
pub(super) fn validate_deadline_env(
    key: &OsStr,
    names: &[String],
    prefix: Option<&str>,
) -> Result<()> {
    let key = key.to_string_lossy();
    if key.is_empty() || key.contains('=') || key.contains('\0') {
        return Err(Error::InvalidSpace(format!(
            "the deadline environment key `{key}` is empty or contains `=` or NUL"
        )));
    }
    if let Some(reserved) = framework_env_key(&key) {
        return Err(Error::InvalidSpace(format!(
            "deadline environment key `{key}` conflicts with reserved framework environment key `{reserved}`"
        )));
    }
    if let Some(prefix) = prefix {
        for name in names {
            let exported_key = format!("{prefix}{name}");
            if environment_keys_equal(&key, &exported_key) {
                return Err(Error::InvalidSpace(format!(
                    "deadline environment key `{key}` conflicts with exported parameter key `{exported_key}`"
                )));
            }
        }
    }
    Ok(())
}

/// Every environment key the framework sets or clears for a child. Keep
/// collision validation and environment construction on this same list.
fn framework_env_keys() -> impl Iterator<Item = &'static str> {
    [
        ENV_STUDY,
        ENV_TRIAL,
        ENV_TRIAL_WORKER,
        ENV_TRIAL_EPOCH,
        ENV_TRIAL_NUMBER,
        ENV_SEED,
        ENV_CHECKPOINT,
    ]
    .into_iter()
    .chain(RESTART_ENV_KEYS)
    .chain(ESTIMATE_ENV_KEYS)
}

fn framework_env_key(key: &str) -> Option<&'static str> {
    framework_env_keys().find(|reserved| environment_keys_equal(key, reserved))
}

fn environment_keys_equal(left: &str, right: &str) -> bool {
    #[cfg(windows)]
    {
        left.eq_ignore_ascii_case(right)
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

/// The environment variable naming the child's study.
pub const ENV_STUDY: &str = "ATUNE_STUDY";

/// The environment variable naming the child's trial (its storage-global id).
pub const ENV_TRIAL: &str = "ATUNE_TRIAL";

/// The environment variable carrying the child's lifecycle owner id.
///
/// Together with [`ENV_TRIAL_EPOCH`], this lets a child continue only the
/// exact operation handed to it. Storage revalidates both values on every
/// mutation; a trial id alone is not an ownership capability.
pub const ENV_TRIAL_WORKER: &str = "ATUNE_TRIAL_WORKER";

/// The environment variable carrying the child's lifecycle ownership epoch.
///
/// A reclaim advances this value, so a delayed child cannot report or finish
/// work after a successor has taken ownership.
pub const ENV_TRIAL_EPOCH: &str = "ATUNE_TRIAL_EPOCH";

/// The environment variable naming the child's per-study trial number.
pub const ENV_TRIAL_NUMBER: &str = "ATUNE_TRIAL_NUMBER";

/// The environment variable carrying the child's per-trial objective seed.
pub const ENV_SEED: &str = "ATUNE_SEED";

/// The environment variable carrying a **checkpoint reference** for the child
/// to resume from.
///
/// Set only for a forked or resumed trial ([population-based
/// training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)): it is
/// the parent's — or, on a resume, the trial's own — latest checkpoint
/// reference, a run-directory path or artifact id the child restores from (e.g.
/// oniro's `run_training_resume`). atune never reads what it points at; it is a
/// reference hand-off. Absent for an ordinary trial, so a program that never
/// forks or resumes never sees it.
pub const ENV_CHECKPOINT: &str = "ATUNE_CHECKPOINT";

/// The environment variable naming a restart child's restart mode: `fresh` or
/// `shrink_perturb`.
///
/// Set only for the first run of a
/// [restart](https://andrejorsula.github.io/atune/latest/howto/population-based-training/)
/// child, beside [`ENV_RESTART_SEED`]. A `fresh` child has no
/// [`ENV_CHECKPOINT`] and re-initializes from scratch; a `shrink_perturb` child
/// loads [`ENV_CHECKPOINT`], then shrinks the weights by
/// [`ENV_RESTART_SHRINK`] and adds noise of scale [`ENV_RESTART_NOISE`]. Absent
/// for every other trial, plain forks and resumes included.
pub const ENV_RESTART_MODE: &str = "ATUNE_RESTART_MODE";

/// The environment variable carrying a restart child's restart seed, for its
/// re-initialization or perturbation noise.
///
/// Set with [`ENV_RESTART_MODE`]; derived from the study seed and the child's
/// trial number, so it is reproducible.
pub const ENV_RESTART_SEED: &str = "ATUNE_RESTART_SEED";

/// The environment variable carrying a shrink-and-perturb child's shrink
/// factor, in `(0, 1]`.
///
/// Set only when [`ENV_RESTART_MODE`] is `shrink_perturb`.
pub const ENV_RESTART_SHRINK: &str = "ATUNE_RESTART_SHRINK";

/// The environment variable carrying a shrink-and-perturb child's noise scale,
/// finite and non-negative.
///
/// Set only when [`ENV_RESTART_MODE`] is `shrink_perturb`.
pub const ENV_RESTART_NOISE: &str = "ATUNE_RESTART_NOISE";

/// Every restart variable, so a child never inherits a stale one.
const RESTART_ENV_KEYS: [&str; 4] = [
    ENV_RESTART_MODE,
    ENV_RESTART_SEED,
    ENV_RESTART_SHRINK,
    ENV_RESTART_NOISE,
];

/// The restart variables this trial's child should see, if it is a restart
/// child.
fn restart_env(ctx: &TrialCtx<'_>) -> Vec<(&'static str, String)> {
    let Some(restart) = ctx.restart() else {
        return Vec::new();
    };
    let mut vars = vec![
        (ENV_RESTART_MODE, restart.mode.name().to_owned()),
        (ENV_RESTART_SEED, restart.seed.to_string()),
    ];
    if let RestartMode::ShrinkPerturb { shrink, noise } = restart.mode {
        vars.push((ENV_RESTART_SHRINK, shrink.to_string()));
        vars.push((ENV_RESTART_NOISE, noise.to_string()));
    }
    vars
}

/// The environment variable naming the final-stage estimand a held-out
/// evaluation computes: `checkpoint` or `recipe`.
///
/// Set only during
/// [`Study::evaluate_checkpoints`](crate::study::Study::evaluate_checkpoints),
/// where the child loads [`ENV_CHECKPOINT`] (the trial's latest checkpoint)
/// and evaluates it without training, and
/// [`Study::replay_recipes`](crate::study::Study::replay_recipes), where it
/// trains afresh following [`ENV_RECIPE`]. Absent for live trials and for a
/// [`reevaluate`](crate::study::Study::reevaluate) replay.
pub const ENV_EVALUATE: &str = "ATUNE_EVALUATE";

/// The environment variable carrying the recipe a recipe-replay evaluation
/// follows, as single-line `atune.recipe` version-1 JSON.
///
/// Set only when [`ENV_EVALUATE`] is `recipe`; the bytes are those the
/// estimate record stores as its source.
pub const ENV_RECIPE: &str = "ATUNE_RECIPE";

/// Every final-stage estimand variable, so a child never inherits a stale one.
const ESTIMATE_ENV_KEYS: [&str; 2] = [ENV_EVALUATE, ENV_RECIPE];

/// The estimand variables this evaluation's child should see, if it computes
/// a final-stage estimand. The checkpoint itself travels in
/// [`ENV_CHECKPOINT`], like any inherited checkpoint.
fn estimate_env(ctx: &TrialCtx<'_>) -> Result<Vec<(&'static str, String)>> {
    let Some(evaluation) = ctx.evaluation() else {
        return Ok(Vec::new());
    };
    let mut vars = vec![(ENV_EVALUATE, evaluation.name().to_owned())];
    if let Some(recipe) = ctx.recipe() {
        vars.push((ENV_RECIPE, recipe.to_compact_json()?));
    }
    Ok(vars)
}

/// Names the `spacedeck` executable [`crate::exec::SpacedeckExecutor`] invokes, when the
/// default — `spacedeck` on `PATH` — is not the one to use. Read once, when the
/// executor is built; [`crate::exec::SpacedeckExecutor::cli_path`] overrides it.
pub const ENV_SPACEDECK_CLI: &str = "SPACEDECK_CLI";

/// Builds a trial child's environment on `command`: the inherited and fixed
/// variables, the framework's handshake, and the exported parameters.
///
/// The one builder behind [`crate::exec::Subprocess`] (whose `fixed` and `param_prefix` are
/// its configured [`env`](crate::exec::Subprocess::env) entries and
/// [`export_params`](crate::exec::Subprocess::export_params) prefix) and
/// [`crate::exec::SpacedeckExecutor`] (no fixed variables, every parameter exported under
/// [`DEFAULT_PARAM_PREFIX`]). Returns the names of the variables set after the
/// fixed ones — the handshake, then the exported parameters — for an executor
/// that must forward each one explicitly, as spacedeck's `--env` does.
pub(super) fn set_child_env(
    command: &mut Command,
    study: StudyId,
    ctx: &TrialCtx<'_>,
    fixed: &[(OsString, OsString)],
    param_prefix: Option<&str>,
    params: &BTreeMap<String, String>,
) -> Result<Vec<String>> {
    apply_fixed_env(command, fixed);
    let mut keys: Vec<String> = set_trial_identity(command, study, ctx)?
        .into_iter()
        .map(str::to_owned)
        .collect();
    if let Some(prefix) = param_prefix {
        for (name, value) in params {
            let key = format!("{prefix}{name}");
            command.env(&key, value);
            keys.push(key);
        }
    }
    Ok(keys)
}

/// Clears the inherited exported-parameter namespace and applies the fixed
/// variables, dropping — with a warning naming it — any fixed key inside that
/// namespace.
///
/// The exported-parameter namespace belongs to this invocation, not to the
/// ambient process: every inherited reserved key is removed first, which also
/// makes export-disabled children independent of stale names. A fixed key in
/// the namespace would otherwise impersonate a sampled parameter the search
/// never chose, so it is not applied either.
pub(super) fn apply_fixed_env(command: &mut Command, fixed: &[(OsString, OsString)]) {
    for (key, _) in env::vars_os() {
        if is_reserved_param_env_key(&key) {
            command.env_remove(key);
        }
    }
    for (key, value) in fixed {
        if is_reserved_param_env_key(key) {
            tracing::warn!(
                target: "atune_core::exec",
                key = %key.to_string_lossy(),
                event = "reserved_env_dropped",
                "dropped a fixed environment variable in the reserved exported-parameter \
                 namespace; export sampled parameters with `export_params` instead"
            );
        } else {
            command.env(key, value);
        }
    }
}

/// Sets the framework's handshake variables on `command` and returns their
/// names, in the order set.
///
/// Never inherits an ambient operation identity: every handshake variable is
/// removed first. A live context then writes a complete fresh handoff; a
/// held-out replay intentionally leaves mutation authority
/// ([`ENV_TRIAL`], [`ENV_TRIAL_WORKER`], [`ENV_TRIAL_EPOCH`]) absent.
fn set_trial_identity(
    command: &mut Command,
    study: StudyId,
    ctx: &TrialCtx<'_>,
) -> Result<Vec<&'static str>> {
    for key in framework_env_keys() {
        command.env_remove(key);
    }
    command.env(ENV_STUDY, study.get().to_string());
    let mut keys = vec![ENV_STUDY];
    if let Some(token) = ctx.owner_token_if_live()? {
        command
            .env(ENV_TRIAL, token.trial_id().get().to_string())
            .env(ENV_TRIAL_WORKER, token.worker().get().to_string())
            .env(ENV_TRIAL_EPOCH, token.epoch().to_string());
        keys.extend([ENV_TRIAL, ENV_TRIAL_WORKER, ENV_TRIAL_EPOCH]);
    }
    command.env(ENV_TRIAL_NUMBER, ctx.meta().number.get().to_string());
    // The child's seed is the *replicate* seed: under a multi-seed protocol it
    // is replicate `j`'s common-random-numbers seed (so trial i and trial i+1
    // evaluate replicate j identically), and outside a fan it is exactly
    // `seed(Stream::Objective)` — so a single-seed study is byte-for-byte
    // unchanged.
    command.env(ENV_SEED, ctx.replicate_seed().to_string());
    keys.extend([ENV_TRIAL_NUMBER, ENV_SEED]);
    // A forked or resumed trial hands the child its checkpoint reference to
    // restore from (`docs/extending/objective-and-executor.md`) — a reference,
    // never bytes. Ordinary trials have none, so the variable is simply absent
    // for them.
    if let Some(reference) = ctx.parent_checkpoint() {
        command.env(ENV_CHECKPOINT, reference);
        keys.push(ENV_CHECKPOINT);
    }
    // A restart child also learns how to restart (a fresh one has no
    // checkpoint above), and a held-out estimand evaluation learns which
    // estimand it computes (and, for a recipe replay, the recipe); every other
    // child sees none of these.
    let restart_and_estimate_env = restart_env(ctx).into_iter().chain(estimate_env(ctx)?);
    for (key, value) in restart_and_estimate_env {
        command.env(key, value);
        keys.push(key);
    }
    Ok(keys)
}

/// The default prefix for exported parameter environment variables.
///
/// With [`crate::exec::Subprocess::export_params`] a parameter `lr` is set as
/// `ATUNE_PARAM_lr`. The prefix is non-empty by default so a parameter cannot
/// silently clobber an inherited variable such as `PATH`.
pub const DEFAULT_PARAM_PREFIX: &str = "ATUNE_PARAM_";
