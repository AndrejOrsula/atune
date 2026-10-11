//! The subprocess executor: run any program, in any language, as a trial.
//!
//! An [`InProcess` objective](crate::objective) is a Rust closure the study
//! loop calls on a thread. A [`Subprocess`] objective is a **child process**
//! the study loop launches, feeds a trial's sampled parameters, and reads a
//! result back from ([tune any
//! program](https://andrejorsula.github.io/atune/latest/howto/tune-any-program/)). It is the any-language path
//! — the program can be a shell script, a Python trainer, a compiled binary —
//! and it is the path oniro drives today, because a process-global RNG cannot
//! share an address space with other trials.
//!
//! The executor sits *above* [ask/tell](crate::study::Study): for each trial it
//! asks the study for a context, suggests the declared parameters through it
//! (so trial *n* still gets the sampler's decision for *n*, and nothing else),
//! spawns the program with those values, reads the objective from the child's
//! output, and tells the result back. Because that is all it does, it is an
//! ordinary [`Objective`] and rides the existing loop — parallelism, retries,
//! budgets, panic isolation and resume are inherited unchanged, not
//! reimplemented (see *Determinism and resume* below).
//!
//! This whole module lives behind the `system` feature: spawning a child is
//! operating-system code, absent on `wasm32-unknown-unknown`. It is a reusable
//! `atune_core` piece rather than a CLI-private helper, because oniro drives
//! the same executor.
//!
//! [`SpacedeckExecutor`] is the placement variant: it invokes spacedeck's
//! machine-readable `run` command for one selected target, passes trial
//! parameters and identity through spacedeck's explicit `--env` passthrough,
//! and maps the single host result's payload exit code and stdout back to the
//! ordinary objective result protocol. It never treats spacedeck's aggregate
//! process exit code as the trainer's exit code. [`ENV_SPACEDECK_CLI`] may
//! name the spacedeck executable; the default is `spacedeck` on `PATH`.
//!
//! ```no_run
//! use atune_core::exec::{CommandTemplate, Subprocess};
//! use atune_core::space::dsl;
//! use atune_core::study::{Budget, Study, StudyConfig};
//! use std::time::Duration;
//!
//! // A search space, written in the string DSL.
//! let schema = dsl::parse_schema([
//!     ("lr", "loguniform(1e-4, 1e-1)"),
//!     ("opt", "choice(adam, sgd)"),
//! ])?;
//!
//! // `./train.sh --lr={lr} --opt {opt}` — argv-level substitution, no shell.
//! let template = CommandTemplate::new("./train.sh", ["--lr={lr}", "--opt", "{opt}"])?;
//! let executor = Subprocess::new(schema.clone(), template)?.timeout(Duration::from_secs(600));
//!
//! let study = Study::builder()
//!     .parallelism(8) // eight concurrent child processes
//!     .budget(Budget::trials(200))
//!     .create(StudyConfig::new("shell-tune").with_seed(1).with_space(schema))?;
//! executor.run(&study)?;
//! # Ok::<(), atune_core::Error>(())
//! ```
//!
//! # The command template and the environment handshake
//!
//! Both channels are supported and may be used together ([tune any
//! program](https://andrejorsula.github.io/atune/latest/howto/tune-any-program/)).
//!
//! - **Template.** [`CommandTemplate`] holds a program and argument templates
//!   in which `{name}` is replaced by the rendered value of the parameter
//!   `name` — `--lr={lr}` or a bare `{lr}`. Substitution is **argv-level**: the
//!   value becomes one element of the child's argument vector, or part of one,
//!   and is never re-parsed. See the *trust model* below.
//! - **Environment handshake.** Every live-trial child is given [`ENV_TRIAL`]
//!   (the trial id), [`ENV_TRIAL_WORKER`] and [`ENV_TRIAL_EPOCH`] (the exact
//!   fenced owner operation), [`ENV_TRIAL_NUMBER`] (the per-study number), and
//!   [`ENV_SEED`] (a per-trial objective seed), plus [`ENV_STUDY`]. The complete
//!   identity is the handshake a scripted worker
//!   carries into a nested `atune ask`/`tell`; a numeric `ATUNE_TRIAL` alone is
//!   insufficient. Held-out reevaluation is deliberately read-only and omits
//!   the three mutation-authority variables while retaining number and seed.
//!   With
//!   [`export_params`](Subprocess::export_params) each sampled parameter is
//!   *also* exported as `<prefix><name>` (default prefix [`DEFAULT_PARAM_PREFIX`]),
//!   so a program that prefers to read its configuration from the environment
//!   can, without an `atune ask` round trip. A **forked or resumed** trial is
//!   additionally given [`ENV_CHECKPOINT`], the checkpoint *reference* to restore
//!   from (e.g. oniro's `run_training_resume` run-dir) — a reference hand-off,
//!   never bytes.
//!
//! # The result protocol
//!
//! The child reports its objective two ways at once, and both are total —
//! neither can make the executor panic:
//!
//! 1. **stdout** carries the value on its **last non-empty line**, as a bare
//!    number (`0.37`) or a JSON object with a `value` or `values` field
//!    (`{"values": [0.37, 12.0]}` for a multi-objective study).
//! 2. **exit status** decides the trial's fate:
//!
//!    | Exit code | Trial state |
//!    |---|---|
//!    | `0` | `Complete`, with the value parsed from stdout |
//!    | [`PRUNE_EXIT_CODE`] (`42` by default, [configurable](Subprocess::prune_exit_code)) | `Pruned` |
//!    | any other non-zero, or a fatal signal | `Failed`, with stderr kept in the record |
//!
//!    A `0` exit whose stdout does **not** carry a readable objective is a
//!    clean `Failed` — a program that succeeded but printed garbage is a bug in
//!    the program, recorded as a failed trial, never a crash in the tuner.
//!
//! A completed child may also carry a **checkpoint reference** on that same JSON
//! line — `{"value": 0.37, "checkpoint": "runs/ppo/3", "step": 30000}` — which
//! atune records (a reference, never bytes, `docs/extending/objective-and-executor.md`) so a later
//! [`Fork`](crate::scheduler::Decision::Fork) or resume can hand it back through
//! [`ENV_CHECKPOINT`].
//!
//! A [`timeout`](Subprocess::timeout) kills a child that overruns its deadline
//! and records the trial `Failed`.
//!
//! # Trust and security model
//!
//! The executor spawns a user-chosen program and substitutes sampled values
//! into its argument vector and environment. It does this **without a shell**:
//! [`std::process::Command`] receives an explicit `argv`, so there is no
//! `/bin/sh -c`, no word-splitting, no glob expansion, and **no
//! shell-metacharacter injection surface**. A sampled value of `; rm -rf /`
//! is one literal argument string, not a command.
//!
//! The trust boundary is therefore the same one the user already accepted when
//! they wrote the search space and named the program: the values substituted
//! are draws from the user's *own* declared distributions — a float, an
//! integer, a categorical label, a boolean — not attacker-controlled input from
//! a network. The executor does **not** sandbox the child; a subprocess trial
//! runs with the same privileges, environment and filesystem access as the
//! process that launched it. Environment variables are set on top of the
//! inherited environment; parameter exports use a non-empty prefix by default
//! precisely so that a parameter named, say, `PATH` cannot clobber a meaningful
//! variable.
//!
//! # Determinism and resume
//!
//! The executor adds **no** randomness. The parameters a child receives for
//! trial number *n* are exactly what the sampler decided for *n*, obtained by
//! suggesting each declared parameter through the trial's context — the same
//! [priority chain](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)
//! every objective walks. The
//! child's own randomness comes from [`ENV_SEED`], which is the trial's
//! [`replicate_seed`](crate::objective::TrialCtx::replicate_seed) — outside a
//! multi-seed fan that is `seed_for(study_seed, number, Stream::Objective)`, a
//! pure function of the trial *number*, so a trial reproduces regardless of
//! which worker ran it; under a [`SeedProtocol`](crate::seed_protocol) fan it is
//! replicate *j*'s seed, so the child of replicate *j* gets the
//! common-random-numbers seed.
//!
//! Because a subprocess run is just [`Study::optimize_with`] over a
//! [`Subprocess`] objective, a study run this way is **resumable exactly like
//! any other**: point a fresh executor at a study
//! [loaded](crate::study::StudyBuilder::load) from a journal and it continues
//! the numbering, re-derives the same seeds, and re-runs only what is left to
//! run.

mod result;
mod spacedeck;
mod template;

pub use spacedeck::SpacedeckExecutor;
pub use template::CommandTemplate;

use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::scheduler::RestartMode;
use crate::space::{ParamValue, SpaceSchema};
use crate::study::Study;
use crate::telemetry::{Metric, OperationId, Outcome as Measured, record};
use std::collections::BTreeMap;
use std::ffi::OsString;
#[cfg(unix)]
use std::io::Write;
use std::io::{self, Read};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// The exit code a child uses to say "prune this trial", by default.
///
/// A child that exits with this code is recorded [`Pruned`](crate::trial::TrialState::Pruned)
/// rather than failed. Override it with [`Subprocess::prune_exit_code`] if `42`
/// collides with a meaningful code of the program being tuned. Only the low 8
/// bits of an exit code survive on Unix, so a prune code must lie in `1..=255`
/// and differ from `0`.
pub const PRUNE_EXIT_CODE: i32 = 42;

/// Validates the exit-status namespace reserved for pruning.
fn validate_prune_exit_code(code: i32) -> Result<()> {
    if (1..=255).contains(&code) {
        Ok(())
    } else {
        Err(Error::InvalidSpace(format!(
            "prune exit code must be in 1..=255, got {code}"
        )))
    }
}

/// Validates the retained-output bound.
///
/// Zero is rejected rather than silently reinterpreted. The reader treats a cap
/// of `0` as "retain everything" ([`run_capped`] documents that sentinel for a
/// caller that genuinely wants unbounded capture), so accepting it here would
/// remove the only memory bound a runaway child faces while
/// [`capture_limit`](Subprocess::capture_limit) still promised one — a silent
/// clamp in the dangerous direction.
fn validate_capture_limit(bytes: usize) -> Result<()> {
    if (1..=MAX_OUTPUT_CAPTURE_LIMIT).contains(&bytes) {
        Ok(())
    } else {
        Err(Error::InvalidSpace(format!(
            "the capture limit must be in 1..={MAX_OUTPUT_CAPTURE_LIMIT} bytes, got {bytes}"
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
fn validate_param_exports(names: &[String], prefix: Option<&str>) -> Result<()> {
    let Some(prefix) = prefix else {
        return Ok(());
    };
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

    #[cfg(windows)]
    let mut seen = BTreeMap::<String, String>::new();
    for name in names {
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
        #[cfg(windows)]
        {
            let folded = key.to_lowercase();
            if let Some(previous) = seen.insert(folded, key.clone()) {
                return Err(Error::InvalidSpace(format!(
                    "exported parameter keys `{previous}` and `{key}` collide on Windows"
                )));
            }
        }
    }
    Ok(())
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

/// Names the `spacedeck` executable [`SpacedeckExecutor`] invokes, when the
/// default — `spacedeck` on `PATH` — is not the one to use. Read once, when the
/// executor is built; [`SpacedeckExecutor::cli_path`] overrides it.
pub const ENV_SPACEDECK_CLI: &str = "SPACEDECK_CLI";

fn set_spacedeck_child_identity(
    command: &mut Command,
    ctx: &TrialCtx<'_>,
) -> Result<Vec<&'static str>> {
    for key in [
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
    {
        command.env_remove(key);
    }
    command.env(ENV_STUDY, ctx.study_id().get().to_string());
    let mut keys = vec![ENV_STUDY];
    if let Some(token) = ctx.owner_token_if_live()? {
        command
            .env(ENV_TRIAL, token.trial_id().get().to_string())
            .env(ENV_TRIAL_WORKER, token.worker().get().to_string())
            .env(ENV_TRIAL_EPOCH, token.epoch().to_string());
        keys.extend([ENV_TRIAL, ENV_TRIAL_WORKER, ENV_TRIAL_EPOCH]);
    }
    command
        .env(ENV_TRIAL_NUMBER, ctx.meta().number.get().to_string())
        .env(ENV_SEED, ctx.replicate_seed().to_string());
    keys.extend([ENV_TRIAL_NUMBER, ENV_SEED]);
    if let Some(reference) = ctx.parent_checkpoint() {
        command.env(ENV_CHECKPOINT, reference);
        keys.push(ENV_CHECKPOINT);
    }
    for (key, value) in restart_env(ctx).into_iter().chain(estimate_env(ctx)?) {
        command.env(key, value);
        keys.push(key);
    }
    Ok(keys)
}

/// The default prefix for exported parameter environment variables.
///
/// With [`Subprocess::export_params`] a parameter `lr` is set as
/// `ATUNE_PARAM_lr`. The prefix is non-empty by default so a parameter cannot
/// silently clobber an inherited variable such as `PATH`.
pub const DEFAULT_PARAM_PREFIX: &str = "ATUNE_PARAM_";

/// How many bytes of a child's stdout/stderr are retained (the most recent).
///
/// A bound on memory for a runaway child; the objective sits on the last line
/// of stdout, so keeping the tail preserves it.
const OUTPUT_CAPTURE_LIMIT: usize = 64 * 1024;

/// The largest [`capture_limit`](Subprocess::capture_limit) an executor accepts.
///
/// The capture buffer is resident for a child's whole life and there is one per
/// stream, so a study evaluating `p` trials at once holds up to
/// `2 * p * capture_limit` bytes of child output. 64 MiB is 1024x the 64-KiB
/// default — which is itself already far past the single
/// last line the [result protocol](self#the-result-protocol) reads — and matches
/// the ceiling the facade's remote protocol puts on one frame, so the two
/// per-connection and per-child bounds cannot be configured out of proportion
/// with each other. A request for more is a configuration mistake, not a
/// workload.
pub const MAX_OUTPUT_CAPTURE_LIMIT: usize = 64 * 1024 * 1024;

/// How many characters of stderr are embedded in a failed trial's record.
const STDERR_IN_MESSAGE_LIMIT: usize = 2_048;

/// How often a timed wait polls the child for exit.
const POLL_INTERVAL_MS: u64 = 5;

/// How long the post-exit/post-kill pipe drain may wait before cancellation.
///
/// Once the child this executor waited on has exited (or been killed), its own
/// output is already in the pipe buffer and copies out in microseconds. If
/// end-of-file still does not arrive within this grace, a **surviving
/// descendant** is holding the pipe's write-end open — the cancellable reader is
/// woken and joined, so a run can never hang past a bounded margin of its
/// child's exit. On Unix the process-group kill (see [`kill_group`]) normally
/// closes those descendants too, making this a safety net rather than the common
/// path; it is deliberately far shorter than any realistic training run yet far
/// longer than draining a full [`OUTPUT_CAPTURE_LIMIT`] buffer.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(2);

/// The error recorded for a trial whose child process failed.
///
/// Wrapped in [`Error::Objective`] so it flows through the study loop like any
/// other objective failure; the message names the exit status and keeps a tail
/// of the child's stderr. A caller can recover it by downcasting the boxed
/// source of an [`Error::Objective`].
#[derive(Debug)]
pub struct SubprocessError {
    /// The human-readable failure description.
    message: String,
}

impl SubprocessError {
    /// Wraps a failure message.
    fn new(message: String) -> Self {
        Self { message }
    }

    /// The failure description.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl core::fmt::Display for SubprocessError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.message)
    }
}

impl core::error::Error for SubprocessError {}

/// Runs each trial as a child process, feeding it sampled parameters.
///
/// A `Subprocess` is a plain [`Objective`]: build one from a search space and a
/// [`CommandTemplate`], set the policies you need (a
/// [`timeout`](Self::timeout), a [`prune_exit_code`](Self::prune_exit_code),
/// [`export_params`](Self::export_params), a [`working_dir`](Self::working_dir)),
/// and drive it with [`run`](Self::run) (the ergonomic path, which also sets
/// [`ENV_STUDY`]) or with [`Study::optimize_with`] directly. Parallelism,
/// retries and budgets come from the [`Study`]; the executor contributes the
/// process, the substitution, and the result protocol.
///
/// See the [module documentation](self) for the template/environment channels,
/// the result protocol, the trust model, and how determinism and resume are
/// preserved.
#[derive(Debug, Clone)]
pub struct Subprocess {
    /// The parameter names to sample and pass to each child, in the schema's
    /// declaration order.
    ///
    /// Only the names are kept: [`suggest_declared`](TrialCtx::suggest_declared)
    /// reads each one's distribution from the trial itself (its ask-time
    /// space for a live ask, its own recorded value for a resumed or
    /// held-out trial), so the executor no longer needs a permanent copy of
    /// the schema to drive the sample loop.
    names: Vec<String>,
    /// The program and its argument templates.
    template: CommandTemplate,
    /// A per-trial wall-clock deadline; `None` waits indefinitely.
    timeout: Option<Duration>,
    /// The exit code a child uses to signal a prune.
    prune_exit_code: i32,
    /// When `Some`, each parameter is exported as `<prefix><name>`.
    param_prefix: Option<String>,
    /// Fixed environment variables set on every child, before the framework's.
    extra_env: Vec<(OsString, OsString)>,
    /// Optional environment key receiving the remaining outer timeout budget.
    deadline_env: Option<OsString>,
    /// The child's working directory; `None` inherits the parent's.
    working_dir: Option<PathBuf>,
    /// How many bytes of stdout/stderr to retain.
    capture_limit: usize,
}

impl Subprocess {
    /// Builds an executor for `schema`, launching `template` per trial.
    ///
    /// Every `{name}` the template references must be a parameter the schema
    /// declares; this is checked once, here, so a typo is caught before the
    /// first trial rather than failing all of them.
    ///
    /// The defaults are: no timeout, [`PRUNE_EXIT_CODE`], parameters *not*
    /// exported to the environment, and the parent's working directory.
    ///
    /// # The study must declare the same space
    ///
    /// Each trial resolves its parameters through
    /// [`TrialCtx::suggest_declared`](crate::objective::TrialCtx::suggest_declared),
    /// which reads the range from the *study's* ask-time space, not from
    /// `schema` — `schema` here only validates `template` and lists which
    /// names to ask for. This constructor cannot check that the eventual
    /// study declares the same parameters: no [`Study`] exists yet.
    /// [`run`](Self::run) does check, before the first trial, and returns
    /// [`Error::InvalidSpace`] naming whichever parameter is missing, rather
    /// than every trial separately failing with [`Error::UnknownParam`].
    /// Build the study with `.with_space(schema.clone())`, as the
    /// [module example](self) does, to satisfy it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the template references a parameter the
    /// schema does not declare.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "kept by value to match the sibling FidelityObjective::new/SegmentedObjective::new \
                  constructors and every existing caller's `schema.clone()` pattern; only `names` is \
                  retained, but changing the parameter to a reference would ripple the signature \
                  change into every caller across atune_core, another crate and atune_cli, which is \
                  to avoid changing the constructor API"
    )]
    pub fn new(schema: SpaceSchema, template: CommandTemplate) -> Result<Self> {
        for name in template.placeholder_names() {
            if !schema.contains(&name) {
                return Err(Error::InvalidSpace(format!(
                    "the command references `{{{name}}}`, but the search space does not declare a \
                     parameter called `{name}`"
                )));
            }
        }
        Ok(Self {
            names: schema.names().map(str::to_owned).collect(),
            template,
            timeout: None,
            prune_exit_code: PRUNE_EXIT_CODE,
            param_prefix: None,
            extra_env: Vec::new(),
            deadline_env: None,
            working_dir: None,
            capture_limit: OUTPUT_CAPTURE_LIMIT,
        })
    }

    /// Kills a child that has not finished within `timeout` and fails the trial.
    #[must_use]
    pub const fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Sets the exit code that means "prune this trial" (default [`PRUNE_EXIT_CODE`]).
    #[must_use]
    pub const fn prune_exit_code(mut self, code: i32) -> Self {
        self.prune_exit_code = code;
        self
    }

    /// Also exports each sampled parameter as an environment variable.
    ///
    /// A parameter `lr` becomes `<prefix>lr`. Pass [`DEFAULT_PARAM_PREFIX`] for
    /// the conventional `ATUNE_PARAM_` prefix. The prefix must be non-empty and
    /// cannot contain `=` or NUL (see the [trust model](self#trust-and-security-model));
    /// invalid exported keys are rejected when the executor runs.
    #[must_use]
    pub fn export_params(mut self, prefix: impl Into<String>) -> Self {
        self.param_prefix = Some(prefix.into());
        self
    }

    /// Sets a fixed environment variable on every child.
    ///
    /// For configuration the program needs but the search does not tune —
    /// `CUDA_VISIBLE_DEVICES`, `PYTHONPATH`, a dataset path. These are applied
    /// on top of the inherited environment and *before* the framework's
    /// `ATUNE_*` variables and any [exported parameters](Self::export_params),
    /// so a fixed variable never shadows the handshake.
    #[must_use]
    pub fn env(mut self, key: impl Into<OsString>, value: impl Into<OsString>) -> Self {
        self.extra_env.push((key.into(), value.into()));
        self
    }

    /// Passes the remaining outer timeout to each child through `key`.
    ///
    /// The value is computed immediately before spawn, after sampling and
    /// command rendering, so a nested worker cannot restart the full timeout
    /// budget.  The key is intentionally generic; integrations can define
    /// their own wire name without coupling `atune_core` to a sibling crate.
    #[must_use]
    pub fn deadline_env(mut self, key: impl Into<OsString>) -> Self {
        self.deadline_env = Some(key.into());
        self
    }

    /// Sets several fixed environment variables on every child.
    ///
    /// As [`env`](Self::env), for a batch.
    #[must_use]
    pub fn envs<I, K, V>(mut self, vars: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<OsString>,
        V: Into<OsString>,
    {
        self.extra_env
            .extend(vars.into_iter().map(|(k, v)| (k.into(), v.into())));
        self
    }

    /// Runs each child in `dir` instead of inheriting the parent's directory.
    #[must_use]
    pub fn working_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.working_dir = Some(dir.into());
        self
    }

    /// Retains at most `bytes` of each stream (default 64 KiB).
    ///
    /// `bytes` must lie in `1..=`[`MAX_OUTPUT_CAPTURE_LIMIT`]. Like
    /// [`prune_exit_code`](Self::prune_exit_code) the value is checked when the
    /// executor is used rather than here, so the builder stays infallible and
    /// `const`; [`run`](Self::run) and [`evaluate`](Objective::evaluate) return
    /// [`Error::InvalidSpace`] for an out-of-range bound instead of quietly
    /// capturing without a limit.
    #[must_use]
    pub const fn capture_limit(mut self, bytes: usize) -> Self {
        self.capture_limit = bytes;
        self
    }

    /// Optimizes `study` by running each trial as a child process.
    ///
    /// A thin wrapper over [`Study::optimize_with`]: it sets [`ENV_STUDY`] on
    /// every child (the one identifier only the study knows) and otherwise
    /// leans entirely on the study loop, so parallelism, the
    /// [`RetryPolicy`](crate::study::RetryPolicy), budgets and resume behave
    /// exactly as for an in-process objective.
    ///
    /// Before the first trial, checks that `study`'s own declared space
    /// carries every parameter this executor's schema names — the
    /// precondition [`new`](Self::new) documents (see its "The study must
    /// declare the same space" section) but cannot itself check, since no
    /// [`Study`] exists yet. This is the same reasoning `new`'s own template
    /// check already gives for validating early: "a typo is caught before
    /// the first trial rather than failing all of them".
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `study`'s declared space is missing a
    /// parameter this executor names; otherwise whatever
    /// [`Study::optimize_with`] returns: the first fatal storage/sampler
    /// fault, or [`Error::Conflict`] if the study asked for
    /// `parallelism > 1` without the `system` feature. A *failing child* is
    /// not an error here — it is recorded as a failed trial and the run
    /// continues.
    pub fn run(&self, study: &Study) -> Result<()> {
        validate_prune_exit_code(self.prune_exit_code)?;
        validate_capture_limit(self.capture_limit)?;
        validate_param_exports(&self.names, self.param_prefix.as_deref())?;
        let view = study.view()?;
        let space = view.space();
        for name in &self.names {
            if !space.is_some_and(|space| space.contains(name)) {
                return Err(Error::InvalidSpace(format!(
                    "this executor's schema names a parameter called `{name}`, but the \
                     study's declared space does not — every trial would otherwise fail \
                     with an unknown-parameter error instead of running"
                )));
            }
        }
        let study_id = study.id();
        let objective = move |ctx: &mut TrialCtx<'_>| self.evaluate_trial(Some(study_id), ctx);
        study.optimize_with(&objective)
    }

    /// Samples one trial, runs the child, and maps its result to an [`Outcome`].
    ///
    /// The single code path behind both [`run`](Self::run) (which supplies the
    /// study id) and the [`Objective`] impl (which does not). Returns
    /// [`Error::TrialPruned`] for a prune-coded exit and an [`Error::Objective`]
    /// wrapping a [`SubprocessError`] for a failure, both of which the study
    /// loop routes to the correct terminal state.
    ///
    /// Every attempt emits exactly one
    /// [`SubprocessOutcome`](Metric::SubprocessOutcome) measurement whose value
    /// is the child's wall clock in milliseconds and whose outcome distinguishes
    /// the ways a child ends: [`Ok`](Measured::Ok) for a clean exit (a
    /// prune included — the child honoured the protocol),
    /// [`Unsupported`](Measured::Unsupported) for a zero exit that printed no
    /// readable objective, [`Failed`](Measured::Failed) for a non-zero exit, a
    /// fatal signal, a spawn fault or an i/o fault, and
    /// [`Lost`](Measured::Lost) for a child killed at its deadline. There is no
    /// correlation id on this path, so the operation is
    /// [`NONE`](OperationId::NONE) rather than a freshly minted id that would
    /// claim a correlation nothing shares.
    fn evaluate_trial(&self, study_id: Option<StudyId>, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        validate_prune_exit_code(self.prune_exit_code)?;
        validate_capture_limit(self.capture_limit)?;
        validate_param_exports(&self.names, self.param_prefix.as_deref())?;
        let started = Instant::now();
        let meta = *ctx.meta();
        let raw_program = self.template.program();
        let program = Path::new(raw_program)
            .file_name()
            .unwrap_or(raw_program)
            .to_string_lossy()
            .into_owned();
        let span = tracing::info_span!(
            target: "atune_core::exec",
            "subprocess_trial",
            study_id = ?study_id.map(StudyId::get),
            trial_id = meta.id.get(),
            trial_number = meta.number.get(),
            program = %program,
        );
        let _entered = span.enter();
        let rendered = self.sample(ctx)?;
        let mut command = self.build_command(study_id, ctx, &rendered)?;
        if let (Some(timeout), Some(key)) = (self.timeout, self.deadline_env.as_ref()) {
            let remaining = timeout.saturating_sub(started.elapsed());
            command.env(key, remaining.as_millis().to_string());
        }

        tracing::debug!(
            target: "atune_core::exec",
            parameter_count = rendered.len(),
            timeout_configured = self.timeout.is_some(),
            timeout_ms = self.timeout.map_or(0, |duration| duration.as_millis()),
            working_directory_configured = self.working_dir.is_some(),
            event = "child_spawning",
            "spawning objective child"
        );

        // Exactly one `SubprocessOutcome` measurement per attempted child, on
        // every path out of `run_child` — the branch that decides the outcome
        // cannot also forget to emit it, because it must return one.
        let (measured, result) = self.run_child(&mut command, ctx, started);
        record(
            Metric::SubprocessOutcome,
            measured,
            elapsed_millis(started),
            OperationId::NONE,
        );
        result
    }

    /// Spawns the child, waits for it, and classifies what happened.
    ///
    /// Returns the [measurement](Measured) alongside the trial's result so the
    /// caller has a single emit site. The two are independent answers: the
    /// measurement describes the *subprocess*, the result the *trial*. A child
    /// that ran perfectly and then failed a checkpoint write is a measured
    /// [`Ok`](Measured::Ok) and a failed trial.
    fn run_child(
        &self,
        command: &mut Command,
        ctx: &mut TrialCtx<'_>,
        started: Instant,
    ) -> (Measured, Result<Outcome>) {
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(err) => {
                tracing::error!(
                    target: "atune_core::exec",
                    error = %err,
                    duration_ms = started.elapsed().as_millis(),
                    event = "child_spawn_failed",
                    "objective child spawn failed"
                );
                return (
                    Measured::Failed,
                    Err(Error::objective(SubprocessError::new(format!(
                        "could not spawn `{}`: {err}",
                        self.template.program().to_string_lossy()
                    )))),
                );
            }
        };

        // The outer deadline starts before sampling and command rendering, so
        // a worker cannot receive the full timeout after that setup already
        // consumed part of it.  Pass only the remaining budget to the capped
        // wait; the same remainder is sent through `deadline_env` above.
        let remaining_timeout = self
            .timeout
            .map(|timeout| timeout.saturating_sub(started.elapsed()));
        let waited = match wait_capped(&mut child, remaining_timeout, self.capture_limit, true) {
            Ok(waited) => waited,
            Err(err) => {
                return (
                    Measured::Failed,
                    Err(Error::objective(SubprocessError::new(format!(
                        "child i/o: {err}"
                    )))),
                );
            }
        };

        match waited {
            Wait::TimedOut { stderr, .. } => {
                tracing::warn!(
                    target: "atune_core::exec",
                    timeout_ms = self.timeout.map_or(0, |duration| duration.as_millis()),
                    stderr_bytes = stderr.len(),
                    duration_ms = started.elapsed().as_millis(),
                    event = "child_timed_out",
                    "objective child timed out"
                );
                // The deadline won the race and the executor gave the work up by
                // killing the group: `Lost`, which is what separates a killed
                // child from one that ran to a non-zero exit of its own.
                (
                    Measured::Lost,
                    Err(Error::objective(SubprocessError::new(format!(
                        "the child was killed after exceeding its {:?} timeout; stderr: {}",
                        self.timeout.unwrap_or_default(),
                        tail_message(&stderr, STDERR_IN_MESSAGE_LIMIT)
                    )))),
                )
            }
            Wait::Exited {
                status,
                stdout,
                stderr,
            } => {
                let interpreted = self.interpret(status, &stdout, &stderr);
                let result_category = match &interpreted {
                    Ok(_) => "complete",
                    Err(err) if err.is_pruned() => "pruned",
                    Err(_) => "failed",
                };
                tracing::debug!(
                    target: "atune_core::exec",
                    exit_code = ?status.code(),
                    result_category,
                    stdout_bytes = stdout.len(),
                    stderr_bytes = stderr.len(),
                    duration_ms = started.elapsed().as_millis(),
                    event = "child_exited",
                    "objective child exited"
                );
                let measured = match (&interpreted, status.code()) {
                    (Ok(_), _) => Measured::Ok,
                    // A prune is the protocol working, not the subprocess
                    // failing: the child ran, honoured the contract, and asked
                    // to stop. Which trials pruned is a `StudyEvent` question.
                    (Err(err), _) if err.is_pruned() => Measured::Ok,
                    // A clean exit whose stdout carried no readable objective is
                    // a program that does not implement the result protocol.
                    (Err(_), Some(0)) => Measured::Unsupported,
                    (Err(_), _) => Measured::Failed,
                };
                (measured, finish_exited(interpreted, ctx, &stdout))
            }
        }
    }

    /// Suggests every declared parameter through the context and renders it.
    ///
    /// Uses the trial's context for each name in turn, so the values are
    /// exactly the sampler's decision for this trial number (the priority
    /// chain on [`TrialCtx`]) — the executor injects nothing. Reading the
    /// distribution back after
    /// [`suggest_declared`](TrialCtx::suggest_declared) rather than keeping a
    /// permanent copy of it is what lets this executor carry names instead
    /// of distributions.
    ///
    /// # A resumed trial or a held-out replay
    ///
    /// [`suggest_declared`](TrialCtx::suggest_declared) resolves such a
    /// trial's parameters from its own recorded values, and
    /// [`distribution`](TrialCtx::distribution) answers from the trial's own
    /// recorded audit trail — so a categorical resolves its label against
    /// the exact choices its recorded index points into. The refusal below
    /// is a defensive guard for a record that somehow carries a categorical
    /// value with no recorded distribution: a loud
    /// [`Error::Incompatible`] rather than a guess.
    fn sample(&self, ctx: &mut TrialCtx<'_>) -> Result<BTreeMap<String, String>> {
        let mut rendered = BTreeMap::new();
        for name in &self.names {
            let value = ctx.suggest_declared(name)?;
            let text = if let ParamValue::Cat(_) = value {
                let dist = ctx.distribution(name).ok_or_else(|| Error::Incompatible {
                    param: name.clone(),
                    reason: "a resumed trial or a held-out replay carries no declared \
                             distribution to resolve this categorical parameter's label from"
                        .to_owned(),
                })?;
                template::render_value(name, dist, value)?
            } else {
                value.to_string()
            };
            rendered.insert(name.clone(), text);
        }
        Ok(rendered)
    }

    /// Assembles the [`Command`]: program, substituted argv, and environment.
    fn build_command(
        &self,
        study_id: Option<StudyId>,
        ctx: &TrialCtx<'_>,
        rendered: &BTreeMap<String, String>,
    ) -> Result<Command> {
        validate_param_exports(&self.names, self.param_prefix.as_deref())?;
        let argv = self.template.substitute(rendered)?;
        let mut command = Command::new(self.template.program());
        command
            .args(&argv)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // Put each child in its own process group (it becomes the group leader,
        // so its pgid equals its pid). Cleanup then kills the whole group —
        // reaching a grandchild the child spawned, e.g. `train.sh -> python` —
        // instead of only the direct child, which would otherwise survive and
        // keep the inherited stdout pipe open (see `wait_capped`/`kill_group`).
        // `process_group` is a SAFE, stable `std` API (it is NOT `pre_exec`), so
        // `#![forbid(unsafe_code)]` is upheld. Process groups differ off Unix,
        // where the child alone is killed, matching the previous behaviour.
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            command.process_group(0);
        }

        // The exported-parameter namespace belongs to this invocation, not to
        // the ambient process. Remove every inherited reserved key first; an
        // extra environment entry in the same namespace is discarded below.
        // This also makes export-disabled children independent of stale names.
        for (key, _) in std::env::vars_os() {
            if is_reserved_param_env_key(&key) {
                command.env_remove(key);
            }
        }
        // Fixed environment first, so the framework's handshake below wins on
        // the (namespaced, unlikely) chance of a collision.
        for (key, value) in &self.extra_env {
            if !is_reserved_param_env_key(key) {
                command.env(key, value);
            }
        }
        // Never inherit an ambient operation identity. A live context writes a
        // complete fresh handoff below; a held-out replay intentionally leaves
        // mutation authority absent.
        for key in [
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
        {
            command.env_remove(key);
        }
        let study = study_id.unwrap_or_else(|| ctx.study_id());
        command.env(ENV_STUDY, study.get().to_string());
        if let Some(token) = ctx.owner_token_if_live()? {
            command.env(ENV_TRIAL, token.trial_id().get().to_string());
            command.env(ENV_TRIAL_WORKER, token.worker().get().to_string());
            command.env(ENV_TRIAL_EPOCH, token.epoch().to_string());
        }
        command.env(ENV_TRIAL_NUMBER, ctx.meta().number.get().to_string());
        // The child's seed is the *replicate* seed: under a multi-seed protocol
        // it is replicate `j`'s common-random-numbers seed (so trial i and
        // trial i+1 evaluate replicate j identically), and outside a fan it is
        // exactly `seed(Stream::Objective)` — so a single-seed study is
        // byte-for-byte unchanged.
        command.env(ENV_SEED, ctx.replicate_seed().to_string());
        // A forked or resumed trial hands the child its checkpoint reference to
        // restore from (`docs/extending/objective-and-executor.md`) — a reference, never bytes. Ordinary trials have
        // none, so the variable is simply absent for them.
        if let Some(reference) = ctx.parent_checkpoint() {
            command.env(ENV_CHECKPOINT, reference);
        }
        // A restart child also learns how to restart (a fresh one has no
        // checkpoint above); every other child sees none of these.
        for (key, value) in restart_env(ctx) {
            command.env(key, value);
        }
        // A held-out estimand evaluation learns which estimand it computes
        // (and, for a recipe replay, the recipe); every other child sees none
        // of these.
        for (key, value) in estimate_env(ctx)? {
            command.env(key, value);
        }

        if let Some(prefix) = &self.param_prefix {
            for (name, value) in rendered {
                command.env(format!("{prefix}{name}"), value);
            }
        }
        if let Some(dir) = &self.working_dir {
            command.current_dir(dir);
        }
        Ok(command)
    }

    /// Maps an exited child's status and output to an outcome or terminal error.
    fn interpret(&self, status: ExitStatus, stdout: &[u8], stderr: &[u8]) -> Result<Outcome> {
        validate_prune_exit_code(self.prune_exit_code)?;
        match status.code() {
            Some(code) if code == self.prune_exit_code => Err(Error::TrialPruned),
            Some(0) => match result::parse_objective(stdout) {
                Ok(values) => Ok(Outcome::new(values)),
                Err(reason) => Err(Error::objective(SubprocessError::new(format!(
                    "the child exited successfully but its objective could not be read: {reason}"
                )))),
            },
            Some(code) => Err(Error::objective(SubprocessError::new(format!(
                "the child exited with code {code}; stderr: {}",
                tail_message(stderr, STDERR_IN_MESSAGE_LIMIT)
            )))),
            None => Err(Error::objective(SubprocessError::new(format!(
                "the child was terminated by a signal; stderr: {}",
                tail_message(stderr, STDERR_IN_MESSAGE_LIMIT)
            )))),
        }
    }
}

impl Objective for Subprocess {
    /// Runs one trial as a child process.
    ///
    /// [`ENV_STUDY`] is not set on this path — use [`Subprocess::run`] for that;
    /// the trial id in [`ENV_TRIAL`] already identifies the trial in storage.
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        self.evaluate_trial(None, ctx)
    }
}

/// Records an exited child's checkpoint reference, if it reported one.
///
/// Split out of [`Subprocess::run_child`] so the measurement can be classified
/// from how the *process* ended, before this fallible storage write, which is a
/// different question and must not be able to change the answer.
fn finish_exited(
    interpreted: Result<Outcome>,
    ctx: &mut TrialCtx<'_>,
    stdout: &[u8],
) -> Result<Outcome> {
    let outcome = interpreted?;
    // A child that reported a checkpoint reference has it recorded so a later
    // fork or resume of this trial can hand it back (`docs/extending/objective-and-executor.md`). Only a completed
    // trial reaches here (a prune or failure returns above), and the reference
    // is stored, never read.
    if let Some((step, reference)) = result::parse_checkpoint(stdout) {
        ctx.record_checkpoint(step, reference)?;
    }
    Ok(outcome)
}

/// One child's wall clock in milliseconds, saturating rather than wrapping.
///
/// The [`SubprocessOutcome`](Metric::SubprocessOutcome) measurement is a
/// duration and nothing else: no argument, environment value or path may reach
/// the metric stream (see the privacy paragraph on [`record`]).
fn elapsed_millis(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// The captured result of [`run_capped`]: the child exited, or it overran its
/// deadline and was killed.
///
/// The same shape [`Subprocess`] uses internally, exposed so another crate that
/// spawns its own child processes — `another crate`, which chains `specialized workloads`
/// invocations directly rather than through the executor — can reuse the
/// bounded-wait + process-group-kill machinery instead of reimplementing it and
/// risking a wedged child hanging the whole study.
#[derive(Debug)]
pub enum CappedRun {
    /// The child exited on its own; its status and captured output (each the last
    /// `cap` bytes).
    Exited {
        /// The exit status.
        status: ExitStatus,
        /// Captured stdout.
        stdout: Vec<u8>,
        /// Captured stderr.
        stderr: Vec<u8>,
    },
    /// The child overran the `timeout`; owning mode kills its whole process
    /// group, while explicit parent-group mode kills only the direct child.
    /// Captured stderr is retained up to the kill.
    TimedOut {
        /// Captured stderr up to the kill.
        stderr: Vec<u8>,
    },
}

/// Runs `command` to completion under an optional wall-clock `timeout`, capturing
/// stdout and stderr, and never hanging past a bounded margin of the child's exit
/// no matter what it spawned.
///
/// This is the [`Subprocess`] executor's own `wait_capped` machinery made
/// public for a caller that spawns its *own* child processes rather than going
/// through the executor: it normally puts the child in its own process group
/// (Unix), drains both pipes on their own threads into `cap`-bounded buffers, and — if `timeout`
/// elapses — kills the whole group (reaching a grandchild the child spawned) with
/// the same bounded drain, so a wedged process becomes a `TimedOut` result rather
/// than an unbounded block.
///
/// The child's stdio is overridden to captured pipes and, on Unix, its process
/// group is set to itself regardless of ambient environment variables or how
/// `command` was configured; everything else about `command` (program, args,
/// env, working dir) is used as given. Pass
/// `cap = 0` to keep *all* output, or a byte bound (e.g. 64 KiB) to retain only
/// the most recent bytes of each stream.
///
/// # Errors
///
/// [`std::io::Error`] only for a genuine spawn or wait failure; a non-zero exit or
/// a fatal signal is reported through [`CappedRun::Exited`]'s status, not as an
/// error, and a timeout is [`CappedRun::TimedOut`], not an error.
pub fn run_capped(
    command: Command,
    timeout: Option<Duration>,
    cap: usize,
) -> io::Result<CappedRun> {
    run_capped_inner(command, timeout, cap, true)
}

/// Runs `command` under an already trusted caller-owned Unix process group.
///
/// This is the explicit nesting seam for a caller that is itself running
/// inside an owning launcher. Unlike [`run_capped`], it never creates or kills
/// a process group; timeout cleanup kills only the direct child. The caller is
/// responsible for the surrounding group's lifetime and for deciding whether
/// descendants should be retained or terminated.
///
/// The child's stdio is still replaced with bounded captured pipes and all
/// other command settings are preserved. Pass `cap = 0` to retain all output,
/// or a positive bound to retain only the most recent bytes of each stream.
///
/// # Errors
///
/// The same errors and result classification as [`run_capped`] apply.
pub fn run_capped_in_parent_group(
    command: Command,
    timeout: Option<Duration>,
    cap: usize,
) -> io::Result<CappedRun> {
    run_capped_inner(command, timeout, cap, false)
}

fn run_capped_inner(
    mut command: Command,
    timeout: Option<Duration>,
    cap: usize,
    own_process_group: bool,
) -> io::Result<CappedRun> {
    let raw_program = command.get_program();
    let program = Path::new(raw_program)
        .file_name()
        .unwrap_or(raw_program)
        .to_string_lossy()
        .into_owned();
    let span = tracing::debug_span!(
        target: "atune_core::exec",
        "capped_process",
        program = %program,
        timeout_configured = timeout.is_some(),
        timeout_ms = timeout.map_or(0, |duration| duration.as_millis()),
        capture_limit_bytes = cap,
    );
    let _entered = span.enter();
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Ordinary invocations own a fresh process group so a timeout kills the
    // whole tree. The explicit parent-group entry point passes `false` here;
    // that path is reserved for a caller whose owning launcher controls the
    // surrounding group.
    if own_process_group {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            command.process_group(0);
        }
    }
    let mut child = command.spawn()?;
    match wait_capped(&mut child, timeout, cap, own_process_group)? {
        Wait::Exited {
            status,
            stdout,
            stderr,
        } => Ok(CappedRun::Exited {
            status,
            stdout,
            stderr,
        }),
        Wait::TimedOut { stderr } => Ok(CappedRun::TimedOut { stderr }),
    }
}

/// The result of waiting for a child: it exited, or it was killed on timeout.
enum Wait {
    /// The child exited on its own; its status and captured output.
    Exited {
        /// The exit status.
        status: ExitStatus,
        /// Captured stdout (the last [`OUTPUT_CAPTURE_LIMIT`] bytes).
        stdout: Vec<u8>,
        /// Captured stderr (the last [`OUTPUT_CAPTURE_LIMIT`] bytes).
        stderr: Vec<u8>,
    },
    /// The child overran its deadline and was killed; its captured stderr.
    TimedOut {
        /// Captured stderr up to the kill.
        stderr: Vec<u8>,
    },
}

/// Waits for `child`, capturing its output and enforcing an optional deadline.
///
/// stdout and stderr are drained on their own threads so a full pipe can never
/// deadlock the wait, and each is capped at `cap` bytes (keeping the tail). A
/// `timeout` that elapses kills the child's whole process group in ordinary
/// owning mode, or only the direct child in explicit parent-group mode, then
/// reaps it.
///
/// Crucially, the reader threads are given a bounded
/// [`READER_DRAIN_GRACE`]. If a reader has not reached end-of-file, its Unix
/// cancellation socket wakes it and the thread is joined before the result is
/// returned; no blocked reader or descriptor is detached into the background.
/// A timed-out trial therefore becomes `Failed` within a bounded margin of its
/// deadline no matter what the child spawned.
fn wait_capped(
    child: &mut Child,
    timeout: Option<Duration>,
    cap: usize,
    own_process_group: bool,
) -> io::Result<Wait> {
    let mut cleanup = ChildCleanup::new(child, own_process_group);
    let out_reader = required_reader(cleanup.child().stdout.take(), cap, "stdout")?;
    let err_reader = required_reader(cleanup.child().stderr.take(), cap, "stderr")?;

    let timed_out = match timeout {
        None => {
            // Waits for exit *without reaping*, so the child stays a zombie and
            // its pid — which is also its process-group id — cannot be recycled
            // before the group kill below. See `await_exit`.
            await_exit(cleanup.child())?;
            // Normal exit still ends ownership of the whole process group.
            // A shell can return while a background descendant retains the
            // inherited pipes; kill the group before joining the readers.
            kill_group(cleanup.child(), own_process_group);
            false
        }
        Some(dur) => {
            if wait_deadline(cleanup.child(), dur)? {
                // The direct child exited before the deadline but has not been
                // reaped, so its pid still names its group. Its process group
                // remains owned until the readers have observed EOF.
                kill_group(cleanup.child(), own_process_group);
                false
            } else {
                tracing::warn!(
                    target: "atune_core::exec",
                    process_id = cleanup.child().id(),
                    timeout_ms = dur.as_millis(),
                    event = "process_timed_out",
                    "child process timed out"
                );
                // The deadline passed. Kill the whole process group — a bare
                // `child.kill()` would leave a grandchild running and holding
                // the pipe open — then reap the direct child. A kill error means
                // the child already exited, which is fine.
                kill_group(cleanup.child(), own_process_group);
                cleanup.child().wait()?;
                true
            }
        }
    };

    // Drain within a bounded grace so a descendant that inherited a pipe can
    // never stall the run (see `READER_DRAIN_GRACE`). One shared deadline for
    // both streams bounds the total wait, not twice it.
    let drain_deadline = Instant::now()
        .checked_add(READER_DRAIN_GRACE)
        .unwrap_or_else(Instant::now);
    let stdout = join_reader_bounded(out_reader, drain_deadline)?;
    let stderr = join_reader_bounded(err_reader, drain_deadline)?;

    if timed_out {
        // `stdout` is drained but not reported: a killed child's partial stdout
        // is not a valid objective.
        drop(stdout);
        let result = Wait::TimedOut { stderr };
        cleanup.disarm();
        Ok(result)
    } else {
        // This is the reap. The waits above deliberately leave the child a
        // zombie so the group kill cannot land on a recycled pid, so the status
        // is collected here, once the group is gone; the child has already
        // exited, so it does not block.
        let status = cleanup.child().wait()?;
        let result = Wait::Exited {
            status,
            stdout,
            stderr,
        };
        cleanup.disarm();
        Ok(result)
    }
}

/// Owns cleanup while [`wait_capped`] performs fallible setup, waiting, and
/// output joining.  Any error path kills the owned process/group and reaps the
/// direct child before the error escapes.
struct ChildCleanup<'a> {
    child: &'a mut Child,
    own_process_group: bool,
    armed: bool,
}

impl<'a> ChildCleanup<'a> {
    fn new(child: &'a mut Child, own_process_group: bool) -> Self {
        Self {
            child,
            own_process_group,
            armed: true,
        }
    }

    fn child(&mut self) -> &mut Child {
        self.child
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ChildCleanup<'_> {
    fn drop(&mut self) {
        if self.armed {
            kill_group(self.child, self.own_process_group);
            let _ = self.child.wait();
        }
    }
}

#[cfg(unix)]
fn required_reader<R>(pipe: Option<R>, cap: usize, stream: &str) -> io::Result<Reader>
where
    R: Read + Send + 'static + rustix::fd::AsFd,
{
    spawn_reader(pipe, cap)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("wait_capped requires a piped child {stream} stream"),
        )
    })
}

#[cfg(not(unix))]
fn required_reader<R>(pipe: Option<R>, cap: usize, stream: &str) -> io::Result<Reader>
where
    R: Read + Send + 'static,
{
    spawn_reader(pipe, cap)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("wait_capped requires a piped child {stream} stream"),
        )
    })
}

/// Ends ownership of a child and, in owning mode, every process in its group.
///
/// On Unix the child is its own process-group leader in owning mode (set in
/// `build_command` for [`Subprocess`] and in [`run_capped_inner`] for the public
/// runner), so signalling its process group with `SIGKILL` reaches a grandchild
/// that inherited the pipes — the documented
/// `train.sh -> python` case — which a one-pid [`Child::kill`] would leave
/// running. In explicit parent-group mode, only the direct child is killed and
/// the trusted caller retains ownership of descendants. This cleanup runs after
/// normal direct-child exit as well as after a timeout in owning mode: a
/// background descendant is not part of the caller's surviving process tree.
/// `rustix::process::kill_process_group` is a **safe** wrapper, so no `unsafe` is
/// needed. The direct child is killed too, as a fallback for the (unreachable)
/// case where the group id cannot be formed.
///
/// Off Unix, process groups work differently and only the child is killed —
/// the behaviour this path always had.
fn kill_group(child: &mut Child, own_process_group: bool) {
    #[cfg(not(unix))]
    let _ = own_process_group;

    #[cfg(unix)]
    if own_process_group {
        // The pgid equals the leader's pid; `Pid::from_raw` only rejects a
        // non-positive value, which a live child's pid never is. Best effort:
        // an `ESRCH` merely means the group is already gone.
        if let Ok(raw) = i32::try_from(child.id())
            && let Some(pid) = rustix::process::Pid::from_raw(raw)
            && let Err(err) =
                rustix::process::kill_process_group(pid, rustix::process::Signal::KILL)
        {
            tracing::debug!(
                target: "atune_core::exec",
                error = %err,
                process_id = child.id(),
                event = "process_group_kill_failed",
                "process group kill failed or process already exited"
            );
        }
    }
    // A kill error means the child already exited, which is fine.
    if let Err(err) = child.kill() {
        tracing::debug!(
            target: "atune_core::exec",
            error = %err,
            process_id = child.id(),
            event = "process_kill_failed",
            "child kill failed or process already exited"
        );
    }
}

/// Polls `child` until it exits or `dur` elapses.
///
/// `Ok(Some(status))` if it exited in time, `Ok(None)` if the deadline passed.
/// Polling (rather than a blocking timed wait, which `std` does not offer) with
/// a small interval keeps the CPU idle while remaining responsive for the short
/// timeouts tests use.
fn wait_deadline(child: &mut Child, dur: Duration) -> io::Result<bool> {
    let deadline = Instant::now().checked_add(dur);
    let interval = Duration::from_millis(POLL_INTERVAL_MS);
    loop {
        if has_exited(child)? {
            return Ok(true);
        }
        let nap = match deadline {
            // Sleep no longer than what remains, so a short timeout still fires
            // promptly; a `None` deadline (an overflowing `dur`) just polls.
            Some(at) => {
                let now = Instant::now();
                if now >= at {
                    return Ok(false);
                }
                (at - now).min(interval)
            }
            None => interval,
        };
        thread::sleep(nap);
    }
}

/// Whether `child` has exited, **without reaping it**.
///
/// # Why not `Child::try_wait`
///
/// `try_wait` reaps. The moment it reports an exit, the kernel is free to hand
/// that pid to somebody else — and the pid of a child spawned by this module is
/// also its **process-group id**, because `build_command` makes it a group
/// leader. [`kill_group`] then signals whatever now owns that number.
///
/// The window is short, and on a machine that never recycles a pid it is empty.
/// But an HPO sweep is precisely the workload that recycles them: thousands of
/// short-lived subprocess trials, on hosts whose `pid_max` is often the 32768
/// default. And the process that would inherit the number is most likely
/// *another trial of the same sweep*, which calls `setpgid` and so really does
/// become the leader of a group with that id. The failure is then a `SIGKILL`
/// delivered to a healthy trial's whole process tree, reported as that trial
/// failing for no visible reason.
///
/// `waitid` with `WNOWAIT` reports the exit and leaves the zombie in place, so
/// the pid stays reserved until the explicit reap after the group is gone. It
/// is a safe `rustix` wrapper; no `unsafe` is involved.
#[cfg(unix)]
fn has_exited(child: &mut Child) -> io::Result<bool> {
    use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};

    let Ok(raw) = i32::try_from(child.id()) else {
        // Unreachable for a live child's pid; fall back to the reaping poll
        // rather than claim the child is still running forever.
        return Ok(child.try_wait()?.is_some());
    };
    let Some(pid) = Pid::from_raw(raw) else {
        return Ok(child.try_wait()?.is_some());
    };
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
    Ok(waitid(WaitId::Pid(pid), options)?.is_some())
}

/// The non-Unix poll. There is no process group to protect here — [`kill_group`]
/// signals only the child, and `std` refuses that on an already-reaped one — so
/// the ordinary reaping poll is correct.
#[cfg(not(unix))]
fn has_exited(child: &mut Child) -> io::Result<bool> {
    Ok(child.try_wait()?.is_some())
}

/// Blocks until `child` exits, **without reaping it**. See [`has_exited`].
#[cfg(unix)]
fn await_exit(child: &mut Child) -> io::Result<()> {
    use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};

    let Ok(raw) = i32::try_from(child.id()) else {
        child.wait()?;
        return Ok(());
    };
    let Some(pid) = Pid::from_raw(raw) else {
        child.wait()?;
        return Ok(());
    };
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT;
    waitid(WaitId::Pid(pid), options)?;
    Ok(())
}

/// The non-Unix blocking wait. See [`has_exited`] for why this one may reap.
#[cfg(not(unix))]
fn await_exit(child: &mut Child) -> io::Result<()> {
    child.wait()?;
    Ok(())
}

/// A reader thread draining one child pipe into a **shared**, capped buffer.
///
/// The buffer is shared so that if cancellation is requested while a drain is
/// in progress, the bytes captured so far are still available to the caller.
/// On Unix the reader polls both the child pipe and a private cancellation
/// socket, so it can always be joined; it is never detached while blocked on a
/// descendant-owned pipe.
struct Reader {
    /// The bytes captured so far; the thread appends, the caller reads.
    buffer: Arc<Mutex<Vec<u8>>>,
    /// Fires (sends `()`, or disconnects) exactly when the thread reaches EOF.
    done: mpsc::Receiver<()>,
    /// The first pipe error observed by the reader thread, if any.
    error: Arc<Mutex<Option<io::ErrorKind>>>,
    /// Unix endpoint used to wake a reader that outlives its drain grace.
    #[cfg(unix)]
    cancel: UnixStream,
    /// The thread handle; always joined before the process result is returned.
    handle: Option<JoinHandle<()>>,
}

impl Drop for Reader {
    fn drop(&mut self) {
        #[cfg(unix)]
        let _ = (&self.cancel).write_all(&[1]);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Spawns a thread that drains `pipe` into a shared capped buffer.
#[cfg(unix)]
fn spawn_reader<R>(pipe: Option<R>, cap: usize) -> io::Result<Option<Reader>>
where
    R: Read + Send + 'static + rustix::fd::AsFd,
{
    let Some(mut reader) = pipe else {
        return Ok(None);
    };
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let thread_buffer = Arc::clone(&buffer);
    let (cancel, mut signal) = UnixStream::pair()?;
    let (tx, done) = mpsc::channel();
    let thread_error: Arc<Mutex<Option<io::ErrorKind>>> = Arc::new(Mutex::new(None));
    let error = Arc::clone(&thread_error);
    let handle = thread::Builder::new().spawn(move || {
        if let Err(error_kind) =
            read_capped_cancellable(&mut reader, &mut signal, cap, &thread_buffer)
        {
            *error.lock().unwrap_or_else(PoisonError::into_inner) = Some(error_kind);
        }
        // Signal end-of-file. The receiver may already be gone because the
        // drain grace elapsed and cancellation was requested; that is fine.
        let _ = tx.send(());
    })?;
    Ok(Some(Reader {
        buffer,
        done,
        error: thread_error,
        cancel,
        handle: Some(handle),
    }))
}

/// Spawns a reader on platforms without a pollable Unix file descriptor.
///
/// Those platforms do not have the process-group ownership primitive used by
/// the normal cleanup path either. The direct child is still reaped and the
/// reader is always joined; Unix is the supported bounded-descendant path.
#[cfg(not(unix))]
fn spawn_reader<R>(pipe: Option<R>, cap: usize) -> io::Result<Option<Reader>>
where
    R: Read + Send + 'static,
{
    let Some(mut reader) = pipe else {
        return Ok(None);
    };
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let thread_buffer = Arc::clone(&buffer);
    let (tx, done) = mpsc::channel();
    let thread_error: Arc<Mutex<Option<io::ErrorKind>>> = Arc::new(Mutex::new(None));
    let error = Arc::clone(&thread_error);
    let handle = thread::Builder::new().spawn(move || {
        if let Err(error_kind) = read_capped_into(&mut reader, cap, &thread_buffer) {
            *error.lock().unwrap_or_else(PoisonError::into_inner) = Some(error_kind);
        }
        let _ = tx.send(());
    })?;
    Ok(Some(Reader {
        buffer,
        done,
        error: thread_error,
        handle: Some(handle),
    }))
}

/// Joins a reader within `deadline`, cancelling it if necessary.
///
/// If the thread reaches end-of-file in time it is joined cleanly; if the grace
/// elapses (a surviving descendant is holding the pipe open), Unix wakes it
/// through its private cancellation socket and then joins it. The bytes
/// captured so far are returned, so a killed or exited child's output is never
/// discarded merely because a descendant outlived it.
fn join_reader_bounded(mut reader: Reader, deadline: Instant) -> io::Result<Vec<u8>> {
    let wait = deadline.saturating_duration_since(Instant::now());
    if reader.done.recv_timeout(wait).is_err() {
        // Wake a reader that is still waiting on a descendant-held pipe. The
        // cancellation path is poll-based on Unix, so joining cannot leave a
        // blocked thread or its file descriptor behind.
        #[cfg(unix)]
        let _ = (&reader.cancel).write_all(&[1]);
    }
    if let Some(handle) = reader.handle.take() {
        let _ = handle.join();
    }
    if let Some(error) = *reader.error.lock().unwrap_or_else(PoisonError::into_inner) {
        return Err(io::Error::from(error));
    }
    let guard = reader.buffer.lock().unwrap_or_else(PoisonError::into_inner);
    Ok(guard.clone())
}

/// Reads a child pipe while also waiting for a cancellation signal.
#[cfg(unix)]
fn read_capped_cancellable<R>(
    reader: &mut R,
    cancel: &mut UnixStream,
    cap: usize,
    buffer: &Mutex<Vec<u8>>,
) -> std::result::Result<(), io::ErrorKind>
where
    R: Read + rustix::fd::AsFd,
{
    use rustix::event::{PollFd, PollFlags, poll};

    let events = PollFlags::IN | PollFlags::HUP | PollFlags::ERR;
    let mut chunk = [0_u8; 8_192];
    loop {
        let mut fds = [PollFd::new(&*reader, events), PollFd::new(cancel, events)];
        if poll(&mut fds, None).is_err() {
            return Err(io::ErrorKind::Other);
        }

        if fds[1].revents().intersects(events) {
            break;
        }
        if !fds[0].revents().intersects(events) {
            continue;
        }

        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let mut guard = buffer.lock().unwrap_or_else(PoisonError::into_inner);
                guard.extend_from_slice(&chunk[..n]);
                if cap > 0 && guard.len() > cap {
                    let excess = guard.len() - cap;
                    guard.drain(..excess);
                }
            }
            Err(ref err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(ref err) if err.kind() == io::ErrorKind::WouldBlock => {}
            // Propagate a read error so the owning wait can kill and reap the
            // process before returning the failure.
            Err(error) => return Err(error.kind()),
        }
    }
    Ok(())
}

/// Reads `reader` to end into `buffer`, retaining at most the last `cap` bytes.
///
/// Appends each chunk under the buffer's lock so the caller can read a coherent
/// snapshot at any moment.
#[cfg(not(unix))]
fn read_capped_into(
    reader: &mut dyn Read,
    cap: usize,
    buffer: &Mutex<Vec<u8>>,
) -> std::result::Result<(), io::ErrorKind> {
    let mut chunk = [0_u8; 8_192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let mut guard = buffer.lock().unwrap_or_else(PoisonError::into_inner);
                guard.extend_from_slice(&chunk[..n]);
                if cap > 0 && guard.len() > cap {
                    let excess = guard.len() - cap;
                    guard.drain(..excess);
                }
            }
            Err(ref err) if err.kind() == io::ErrorKind::Interrupted => {}
            // Propagate a read error so the owning wait can kill and reap the
            // process before returning the failure.
            Err(error) => return Err(error.kind()),
        }
    }
    Ok(())
}

/// A trimmed tail of `bytes` as a string, at most `limit` characters.
fn tail_message(bytes: &[u8], limit: usize) -> String {
    let text = String::from_utf8_lossy(bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return "(none)".to_owned();
    }
    let count = trimmed.chars().count();
    if count <= limit {
        return trimmed.to_owned();
    }
    let tail: String = trimmed.chars().skip(count - limit).collect();
    format!("…{tail}")
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{Subprocess, tail_message};
    #[cfg(unix)]
    use super::{run_capped, run_capped_in_parent_group};
    use crate::error::Error;
    use crate::space::{Distribution, ParamSpec, SpaceSchema};

    #[cfg(unix)]
    #[test]
    fn wait_capped_setup_error_kills_and_reaps_child() {
        use std::process::Command;
        use std::time::Duration;

        let mut child = Command::new("sh")
            .args(["-c", "sleep 30"])
            .spawn()
            .expect("spawn test child");

        let Err(error) = super::wait_capped(&mut child, Some(Duration::ZERO), 16, true) else {
            panic!("missing captured pipes must be a setup error");
        };
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert!(
            child
                .try_wait()
                .expect("query child after setup failure")
                .is_some(),
            "setup failure must leave no live child behind"
        );
    }

    fn schema() -> SpaceSchema {
        SpaceSchema::new([ParamSpec::new("lr", Distribution::float(0.0, 1.0).unwrap()).unwrap()])
            .unwrap()
    }

    #[cfg(unix)]
    fn fresh_process_group_test_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir();
        for _ in 0..1024 {
            let n = COUNTER.fetch_add(1, Ordering::SeqCst);
            let dir = root.join(format!("atune-exec-{tag}-{}-{n}", std::process::id()));
            match std::fs::create_dir(&dir) {
                Ok(()) => return dir,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("create test directory {}: {error}", dir.display()),
            }
        }
        panic!("could not create an exclusive test directory for {tag}");
    }

    #[cfg(unix)]
    struct TestProcessGroup {
        child: Option<std::process::Child>,
    }

    #[cfg(unix)]
    impl TestProcessGroup {
        fn new(child: std::process::Child) -> Self {
            Self { child: Some(child) }
        }

        fn kill_group_id(group_id: u32) {
            if let Ok(raw) = i32::try_from(group_id)
                && let Some(pid) = rustix::process::Pid::from_raw(raw)
            {
                let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
            }
        }

        fn kill_group(&mut self) {
            let Some(child) = self.child.as_mut() else {
                return;
            };
            Self::kill_group_id(child.id());
            let _ = child.kill();
        }

        fn wait_without_reaping(child: &mut std::process::Child) -> std::io::Result<()> {
            use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};

            let Ok(raw) = i32::try_from(child.id()) else {
                child.wait()?;
                return Ok(());
            };
            let Some(pid) = Pid::from_raw(raw) else {
                child.wait()?;
                return Ok(());
            };
            let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
            loop {
                if waitid(WaitId::Pid(pid), options)?.is_some() {
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }

        fn wait_and_cleanup(&mut self) -> std::io::Result<std::process::ExitStatus> {
            let child = self
                .child
                .as_mut()
                .expect("test process group was already reaped");
            let group_id = child.id();
            Self::wait_without_reaping(child)?;
            Self::kill_group_id(group_id);
            self.child
                .take()
                .expect("test process group was already reaped")
                .wait()
        }
    }

    #[cfg(unix)]
    impl Drop for TestProcessGroup {
        fn drop(&mut self) {
            self.kill_group();
            if let Some(mut child) = self.child.take() {
                let _ = child.wait();
            }
        }
    }

    /// The waits that precede a process-group kill must leave the child
    /// **unreaped**, so its pid — which is also its group id — cannot be handed
    /// to another process before the signal is sent.
    ///
    /// Asserted through the kernel rather than through this module's own
    /// bookkeeping: a child that exited and was not reaped is a zombie, and
    /// Linux says so in `/proc/<pid>/stat`. A `has_exited` that reaped would
    /// leave nothing there to find, and the later `wait` would have no child to
    /// collect.
    #[cfg(unix)]
    #[test]
    fn the_waits_before_a_group_kill_leave_the_child_unreaped() {
        use std::process::{Command, Stdio};

        let mut child = Command::new("true")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("`true` is on every Unix");
        let pid = child.id();

        super::await_exit(&mut child).expect("the child exits promptly");
        assert!(
            super::has_exited(&mut child).expect("a second look is cheap"),
            "an exited child must still report as exited"
        );

        // Linux only; other Unixes have no `/proc` of this shape, and the
        // `wait` below is the portable half of the same assertion.
        let stat = std::path::PathBuf::from(format!("/proc/{pid}/stat"));
        if let Ok(text) = std::fs::read_to_string(&stat) {
            // `... ) <state> ...` — split after the comm field, which may itself
            // contain spaces and parentheses.
            let state = text
                .rsplit_once(") ")
                .and_then(|(_, rest)| rest.split_whitespace().next())
                .expect("a stat line has a state field");
            assert_eq!(
                state, "Z",
                "the pid must still be held by a zombie, not free for reuse"
            );
        }

        // The portable half: the reap still finds a child to collect. Had the
        // waits above reaped it, this would fail with `ECHILD`.
        let status = child.wait().expect("the explicit reap collects the status");
        assert!(status.success(), "`true` exits zero");
    }

    #[test]
    fn a_template_naming_an_undeclared_parameter_is_rejected() {
        let template = super::CommandTemplate::new("prog", ["--x={undeclared}"]).unwrap();
        assert!(Subprocess::new(schema(), template).is_err());
    }

    #[test]
    fn a_template_using_only_declared_parameters_is_accepted() {
        let template = super::CommandTemplate::new("prog", ["--lr={lr}"]).unwrap();
        assert!(Subprocess::new(schema(), template).is_ok());
    }

    /// `new` cannot check the eventual study's declared space (none exists
    /// yet); `run` must, before the first trial, or a study with no matching
    /// space silently "succeeds" with every trial failed.
    #[test]
    fn run_refuses_a_study_whose_space_does_not_declare_the_schemas_parameter() {
        use crate::clock::ManualClock;
        use crate::study::{Study, StudyConfig};
        use std::sync::Arc;

        let template = super::CommandTemplate::new("prog", ["--lr={lr}"]).unwrap();
        let executor = Subprocess::new(schema(), template).unwrap();
        // No `.with_space(...)`: the study declares nothing at all.
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .create(StudyConfig::new("run-guard-no-space").with_seed(0))
            .unwrap();
        assert!(
            matches!(executor.run(&study), Err(Error::InvalidSpace(detail)) if detail.contains("lr")),
            "must name the missing parameter rather than let every trial fail silently"
        );
    }

    /// The `Incompatible` branch `sample` takes for a categorical value with
    /// no declared distribution must actually fire on a held-out replay, not
    /// merely exist: an untested branch is exactly how the fabricated-index
    /// defect went undetected.
    #[test]
    fn sample_renders_a_held_out_categorical_replay_from_the_recorded_distribution() {
        use crate::clock::ManualClock;
        use crate::seed_protocol::SeedProtocol;
        use crate::study::{Study, StudyConfig};
        use std::sync::Arc;

        let schema = SpaceSchema::new([ParamSpec::new(
            "opt",
            Distribution::cat_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let template = super::CommandTemplate::new("prog", ["--opt={opt}"]).unwrap();
        let executor = Subprocess::new(schema.clone(), template).unwrap();
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .seed_protocol(SeedProtocol::new().with_tune_seeds(1).with_test_seeds(1))
            .create(
                StudyConfig::new("sample-cat-replay")
                    .with_seed(3)
                    .with_space(schema),
            )
            .unwrap();

        // Live: `sample` never spawns anything, so calling it directly here
        // (rather than the full trial pipeline) is exactly as faithful and
        // needs no real child program.
        let mut ctx = study.ask().unwrap().unwrap();
        executor.sample(&mut ctx).unwrap();
        study.tell(ctx, 0.0.into()).unwrap();

        let report = study
            .reevaluate(
                move |ctx: &mut super::TrialCtx<'_>| -> super::Result<super::Outcome> {
                    // The replay context is seeded with the trial's own
                    // recorded distributions, so the categorical renders its
                    // real label — the exact path that turned a 4/4-green
                    // live suite red when the executors migrated to
                    // `suggest_declared` and the replay had nothing to
                    // resolve a `Cat(u32)` against.
                    let rendered = executor.sample(ctx)?;
                    let label = rendered.get("opt").cloned().unwrap_or_default();
                    Ok(f64::from(u8::from(label == "adam" || label == "sgd")).into())
                },
                1,
            )
            .unwrap();
        assert_eq!(
            report.entries.first().map(|entry| entry.test_value),
            Some(1.0),
            "a categorical replay must render its recorded label, resolved through the \
             trial's own recorded distribution — never a bare index, never a guess"
        );
    }

    #[test]
    fn prune_exit_code_must_fit_the_unix_status_byte() {
        for code in [i32::MIN, -1, 0, 256, i32::MAX] {
            assert!(
                super::validate_prune_exit_code(code).is_err(),
                "code {code} must be rejected"
            );
        }
        for code in [1, 42, 255] {
            assert!(super::validate_prune_exit_code(code).is_ok());
        }
    }

    #[cfg(unix)]
    #[test]
    fn an_invalid_zero_prune_code_cannot_reclassify_success() {
        let template = super::CommandTemplate::new("prog", ["--lr={lr}"]).unwrap();
        let executor = Subprocess::new(schema(), template)
            .unwrap()
            .prune_exit_code(0);
        let status = std::process::Command::new("true").status().unwrap();
        assert!(matches!(
            executor.interpret(status, b"0.5\n", b""),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn a_capture_limit_of_zero_is_rejected_instead_of_meaning_unbounded() {
        // Zero is the reader's "retain everything" sentinel. Accepting it would
        // leave a runaway child's output unbounded while the builder's own
        // documentation promised a limit.
        assert!(super::validate_capture_limit(0).is_err());
        assert!(super::validate_capture_limit(super::MAX_OUTPUT_CAPTURE_LIMIT + 1).is_err());
        for bytes in [
            1,
            super::OUTPUT_CAPTURE_LIMIT,
            super::MAX_OUTPUT_CAPTURE_LIMIT,
        ] {
            assert!(
                super::validate_capture_limit(bytes).is_ok(),
                "{bytes} must be accepted"
            );
        }
    }

    #[test]
    fn invalid_export_keys_are_rejected_only_when_exports_are_enabled() {
        assert!(
            super::validate_param_exports(
                &["good".to_owned(), "bad=key".to_owned()],
                Some("ATUNE_PARAM_")
            )
            .is_err()
        );
        assert!(
            super::validate_param_exports(&["bad\0key".to_owned()], Some("ATUNE_PARAM_")).is_err()
        );
        assert!(super::validate_param_exports(&[String::new()], Some("ATUNE_PARAM_")).is_err());
        assert!(super::validate_param_exports(&["good".to_owned()], Some("")).is_err());
        assert!(super::validate_param_exports(&["bad=key".to_owned()], None).is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn case_colliding_export_keys_are_rejected_on_windows() {
        assert!(
            super::validate_param_exports(&["x".to_owned(), "X".to_owned()], Some("ATUNE_PARAM_"))
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn ordinary_capped_runs_ignore_a_stale_parent_group_marker() {
        use std::os::unix::process::CommandExt as _;
        use std::process::Command;
        use std::time::Duration;

        const TEST_NAME: &str =
            "exec::tests::ordinary_capped_runs_ignore_a_stale_parent_group_marker";
        if std::env::var_os("ATUNE_EXEC_STALE_PARENT_GROUP_PROBE").is_none() {
            let mut probe = Command::new(std::env::current_exe().unwrap());
            probe
                .args(["--exact", TEST_NAME, "--nocapture"])
                .env("ATUNE_EXEC_STALE_PARENT_GROUP_PROBE", "1")
                .env("ATUNE_EXEC_PARENT_GROUP", "1");
            probe.process_group(0);
            let mut probe = TestProcessGroup::new(probe.spawn().unwrap());
            let status = probe.wait_and_cleanup().unwrap();
            assert!(
                status.success(),
                "isolated stale-marker probe failed: {status}"
            );
            return;
        }

        assert_eq!(
            std::env::var("ATUNE_EXEC_PARENT_GROUP").ok().as_deref(),
            Some("1")
        );
        let dir = fresh_process_group_test_dir("stale-parent-group");
        let marker = dir.join("descendant-survived");
        let mut command = Command::new("/bin/sh");
        command
            .args([
                "-c",
                r#"(sleep 1; : > "$1") & sleep 30"#,
                "atune-stale-parent-group",
            ])
            .arg(&marker);

        let result = run_capped(command, Some(Duration::from_millis(100)), 16).unwrap();
        assert!(matches!(result, super::CappedRun::TimedOut { .. }));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !marker.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !marker.exists(),
            "stale marker must not disable group cleanup"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn explicit_parent_group_mode_leaves_group_cleanup_to_its_owner() {
        use std::os::unix::process::CommandExt as _;
        use std::process::Command;
        use std::time::Duration;

        let mut args = std::env::args();
        while let Some(arg) = args.next() {
            if arg == "atune-parent-group-owner" {
                let dir = std::path::PathBuf::from(args.next().unwrap());
                parent_group_owner_child(&dir);
                return;
            }
        }

        let dir = fresh_process_group_test_dir("parent-group-mode");
        let marker = dir.join("descendant-finished");
        let late_marker = dir.join("descendant-survived-owner-cleanup");
        let ready = dir.join("owner-ready");
        let release = dir.join("owner-release");

        let mut owner = Command::new(std::env::current_exe().unwrap());
        owner
            .args([
                "explicit_parent_group_mode_leaves_group_cleanup_to_its_owner",
                "--nocapture",
                "--",
                "atune-parent-group-owner",
            ])
            .arg(&dir);
        owner.process_group(0);
        let mut owner = TestProcessGroup::new(owner.spawn().unwrap());

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !ready.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let owner_observed_descendant = marker.exists();

        // The owner is still live and its pid is still reserved by the unreaped
        // child handle, so this group id cannot be recycled before cleanup.
        owner.kill_group();
        let _ = std::fs::write(&release, b"");
        let _ = owner.wait_and_cleanup();
        std::thread::sleep(Duration::from_secs(5));
        let descendant_was_cleaned = !late_marker.exists();
        let owner_ready = ready.exists();
        let _ = std::fs::remove_dir_all(dir);

        assert!(owner_ready, "the nested timeout owner never became ready");
        assert!(
            owner_observed_descendant,
            "the parent-group path must retain its descendant until the owner cleans up"
        );
        assert!(
            descendant_was_cleaned,
            "the trusted owner must clean up the surviving descendant group"
        );
    }

    #[cfg(unix)]
    fn parent_group_owner_child(dir: &std::path::Path) {
        use std::process::Command;
        use std::time::Duration;

        let marker = dir.join("descendant-finished");
        let late_marker = dir.join("descendant-survived-owner-cleanup");
        let mut command = Command::new("/bin/sh");
        command
            .args([
                "-c",
                r#"(sleep 1; : > "$1") & (sleep 5; : > "$2") & sleep 30"#,
                "atune-parent-group-descendants",
            ])
            .arg(&marker)
            .arg(&late_marker);

        let result =
            run_capped_in_parent_group(command, Some(Duration::from_millis(100)), 16).unwrap();
        assert!(matches!(result, super::CappedRun::TimedOut { .. }));

        let deadline = std::time::Instant::now() + Duration::from_secs(4);
        while !marker.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            marker.exists(),
            "the nested descendant did not outlive its shell"
        );
        std::fs::write(dir.join("owner-ready"), b"").unwrap();
        while !dir.join("owner-release").exists() {
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn tail_message_keeps_the_end_and_reports_emptiness() {
        assert_eq!(tail_message(b"", 10), "(none)");
        assert_eq!(tail_message(b"  \n ", 10), "(none)");
        assert_eq!(tail_message(b"short", 10), "short");
        assert_eq!(tail_message(b"abcdefghij", 3), "…hij");
    }
}
