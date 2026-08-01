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
//! - **Environment handshake.** Every child is given
//!   [`ENV_TRIAL`] (the trial id), [`ENV_TRIAL_NUMBER`] (the per-study number),
//!   and [`ENV_SEED`] (a per-trial objective seed); [`Subprocess::run`] also
//!   sets [`ENV_STUDY`]. This is the handshake a scripted worker reads
//!   (`ATUNE_TRIAL=$…`; then `atune tell "$score"`). With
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
//! atune records so a later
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
mod template;

pub use template::CommandTemplate;

use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::space::SpaceSchema;
use crate::study::Study;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{self, Read};
use std::path::PathBuf;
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

/// The environment variable naming the child's study (set by [`Subprocess::run`]).
pub const ENV_STUDY: &str = "ATUNE_STUDY";

/// The environment variable naming the child's trial (its storage-global id).
pub const ENV_TRIAL: &str = "ATUNE_TRIAL";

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

/// How many characters of stderr are embedded in a failed trial's record.
const STDERR_IN_MESSAGE_LIMIT: usize = 2_048;

/// How often a timed wait polls the child for exit.
const POLL_INTERVAL_MS: u64 = 5;

/// How long the post-exit/post-kill pipe drain may block before it is abandoned.
///
/// Once the child this executor waited on has exited (or been killed), its own
/// output is already in the pipe buffer and copies out in microseconds. If
/// end-of-file still does not arrive within this grace, a **surviving
/// descendant** is holding the pipe's write-end open — the reader is then
/// detached and the trial proceeds with whatever was captured, so a run can
/// never hang past a bounded margin of its child's exit regardless of what that
/// child spawned. On Unix the process-group kill (see [`kill_group`]) normally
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
    /// The parameters to sample and pass to each child.
    schema: SpaceSchema,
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
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the template references a parameter the
    /// schema does not declare.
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
            schema,
            template,
            timeout: None,
            prune_exit_code: PRUNE_EXIT_CODE,
            param_prefix: None,
            extra_env: Vec::new(),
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
    /// the conventional `ATUNE_PARAM_` prefix. The prefix should be non-empty
    /// (see the [trust model](self#trust-and-security-model)).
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
    /// # Errors
    ///
    /// Whatever [`Study::optimize_with`] returns: the first fatal
    /// storage/sampler fault, or [`Error::Conflict`] if the study asked for
    /// `parallelism > 1` without the `system` feature. A *failing child* is not
    /// an error here — it is recorded as a failed trial and the run continues.
    pub fn run(&self, study: &Study) -> Result<()> {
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
    fn evaluate_trial(&self, study_id: Option<StudyId>, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        let rendered = self.sample(ctx)?;
        let mut command = self.build_command(study_id, ctx, &rendered)?;

        let mut child = command.spawn().map_err(|err| {
            Error::objective(SubprocessError::new(format!(
                "could not spawn `{}`: {err}",
                self.template.program().to_string_lossy()
            )))
        })?;

        let waited = wait_capped(&mut child, self.timeout, self.capture_limit)
            .map_err(|err| Error::objective(SubprocessError::new(format!("child i/o: {err}"))))?;

        match waited {
            Wait::TimedOut { stderr, .. } => Err(Error::objective(SubprocessError::new(format!(
                "the child was killed after exceeding its {:?} timeout; stderr: {}",
                self.timeout.unwrap_or_default(),
                tail_message(&stderr, STDERR_IN_MESSAGE_LIMIT)
            )))),
            Wait::Exited {
                status,
                stdout,
                stderr,
            } => {
                let outcome = self.interpret(status, &stdout, &stderr)?;
                // A child that reported a checkpoint reference has it recorded so
                // a later fork or resume of this trial can hand it back.
                // Only a completed trial reaches here (a prune or failure returns
                // above), and the reference is stored, never read.
                if let Some((step, reference)) = result::parse_checkpoint(&stdout) {
                    ctx.record_checkpoint(step, reference)?;
                }
                Ok(outcome)
            }
        }
    }

    /// Suggests every declared parameter through the context and renders it.
    ///
    /// Iterates the schema in declaration order and uses the trial's context,
    /// so the values are exactly the sampler's decision for this trial number
    /// (the priority chain on [`TrialCtx`]) — the executor injects nothing.
    fn sample(&self, ctx: &mut TrialCtx<'_>) -> Result<BTreeMap<String, String>> {
        let mut rendered = BTreeMap::new();
        for spec in &self.schema {
            let value = ctx.suggest(spec.name(), spec.distribution())?;
            let text = template::render_value(spec.name(), spec.distribution(), value)?;
            rendered.insert(spec.name().to_owned(), text);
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
        let argv = self.template.substitute(rendered)?;
        let mut command = Command::new(self.template.program());
        command
            .args(&argv)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // Put each child in its own process group (it becomes the group leader,
        // so its pgid equals its pid). A `--timeout` then kills the whole group
        // — reaching a grandchild the child spawned, e.g. `train.sh -> python`
        // — instead of only the direct child, which would otherwise survive and
        // keep the inherited stdout pipe open (see `wait_capped`/`kill_group`).
        // `process_group` is a SAFE, stable `std` API (it is NOT `pre_exec`), so
        // `#![forbid(unsafe_code)]` is upheld. Process groups differ off Unix,
        // where the child alone is killed, matching the previous behaviour.
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            command.process_group(0);
        }

        // Fixed environment first, so the framework's handshake below wins on
        // the (namespaced, unlikely) chance of a collision.
        for (key, value) in &self.extra_env {
            command.env(key, value);
        }
        if let Some(study) = study_id {
            command.env(ENV_STUDY, study.get().to_string());
        }
        command.env(ENV_TRIAL, ctx.meta().id.get().to_string());
        command.env(ENV_TRIAL_NUMBER, ctx.meta().number.get().to_string());
        // The child's seed is the *replicate* seed: under a multi-seed protocol
        // it is replicate `j`'s common-random-numbers seed (so trial i and
        // trial i+1 evaluate replicate j identically), and outside a fan it is
        // exactly `seed(Stream::Objective)` — so a single-seed study is
        // byte-for-byte unchanged.
        command.env(ENV_SEED, ctx.replicate_seed().to_string());
        // A forked or resumed trial hands the child its checkpoint reference to
        // restore from — a reference, never bytes. Ordinary trials have
        // none, so the variable is simply absent for them.
        if let Some(reference) = ctx.parent_checkpoint() {
            command.env(ENV_CHECKPOINT, reference);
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
    /// The child overran the `timeout` and its whole process group was killed;
    /// its captured stderr up to the kill.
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
/// through the executor: it puts the child in its own process group (Unix), drains
/// both pipes on their own threads into `cap`-bounded buffers, and — if `timeout`
/// elapses — kills the whole group (reaching a grandchild the child spawned) with
/// the same bounded drain, so a wedged process becomes a `TimedOut` result rather
/// than an unbounded block.
///
/// The child's stdio is overridden to captured pipes and, on Unix, its process
/// group is set to itself, regardless of how `command` was configured; everything
/// else about `command` (program, args, env, working dir) is used as given. Pass
/// `cap = 0` to keep *all* output, or a byte bound (e.g. 64 KiB) to retain only
/// the most recent bytes of each stream.
///
/// # Errors
///
/// [`std::io::Error`] only for a genuine spawn or wait failure; a non-zero exit or
/// a fatal signal is reported through [`CappedRun::Exited`]'s status, not as an
/// error, and a timeout is [`CappedRun::TimedOut`], not an error.
pub fn run_capped(
    mut command: Command,
    timeout: Option<Duration>,
    cap: usize,
) -> io::Result<CappedRun> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Own process group so a timeout kills the whole tree (see `build_command`).
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        command.process_group(0);
    }
    let mut child = command.spawn()?;
    match wait_capped(&mut child, timeout, cap)? {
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
/// `timeout` that elapses kills the child's whole process group (so a
/// descendant it spawned dies too), then reaps it.
///
/// Crucially, the reader threads are joined with a bounded
/// [`READER_DRAIN_GRACE`], **not** unconditionally: once the waited-on child has
/// exited or been killed, a reader that has not reached end-of-file is blocked
/// on a pipe write-end still held open by a surviving descendant. Rather than
/// hang the run on it, the reader is detached and whatever it captured so far is
/// used. A timed-out trial therefore becomes `Failed` within a bounded margin of
/// its deadline no matter what the child spawned.
fn wait_capped(child: &mut Child, timeout: Option<Duration>, cap: usize) -> io::Result<Wait> {
    let out_reader = spawn_reader(child.stdout.take(), cap);
    let err_reader = spawn_reader(child.stderr.take(), cap);

    let timed_out = match timeout {
        None => {
            child.wait()?;
            false
        }
        Some(dur) => {
            if wait_deadline(child, dur)?.is_none() {
                // The deadline passed. Kill the whole process group — a bare
                // `child.kill()` would leave a grandchild running and holding
                // the pipe open — then reap the direct child. A kill error means
                // the child already exited, which is fine.
                kill_group(child);
                child.wait()?;
                true
            } else {
                false
            }
        }
    };

    // Drain within a bounded grace so a descendant that inherited a pipe can
    // never stall the run (see `READER_DRAIN_GRACE`). One shared deadline for
    // both streams bounds the total wait, not twice it.
    let drain_deadline = Instant::now()
        .checked_add(READER_DRAIN_GRACE)
        .unwrap_or_else(Instant::now);
    let stdout = join_reader_bounded(out_reader, drain_deadline);
    let stderr = join_reader_bounded(err_reader, drain_deadline);

    if timed_out {
        // `stdout` is drained but not reported: a killed child's partial stdout
        // is not a valid objective.
        drop(stdout);
        Ok(Wait::TimedOut { stderr })
    } else {
        // Re-read the status: `wait`/`wait_deadline` above already reaped it, so
        // a second `wait` returns the cached status without blocking.
        let status = child.wait()?;
        Ok(Wait::Exited {
            status,
            stdout,
            stderr,
        })
    }
}

/// Kills a doomed child and every process it spawned.
///
/// On Unix the child is its own process-group leader (set in `build_command`),
/// so signalling its process group with `SIGKILL` reaches a grandchild that
/// inherited the pipes — the documented
/// `train.sh -> python` case — which a one-pid [`Child::kill`] would leave
/// running. `rustix::process::kill_process_group` is a **safe** wrapper, so no
/// `unsafe` is needed. The direct child is killed too, as a fallback for the
/// (unreachable) case where the group id cannot be formed.
///
/// Off Unix, process groups work differently and only the child is killed —
/// the behaviour this path always had.
fn kill_group(child: &mut Child) {
    #[cfg(unix)]
    {
        // The pgid equals the leader's pid; `Pid::from_raw` only rejects a
        // non-positive value, which a live child's pid never is. Best effort:
        // an `ESRCH` merely means the group is already gone.
        if let Ok(raw) = i32::try_from(child.id())
            && let Some(pid) = rustix::process::Pid::from_raw(raw)
        {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
    }
    // A kill error means the child already exited, which is fine.
    let _ = child.kill();
}

/// Polls `child` until it exits or `dur` elapses.
///
/// `Ok(Some(status))` if it exited in time, `Ok(None)` if the deadline passed.
/// Polling (rather than a blocking timed wait, which `std` does not offer) with
/// a small interval keeps the CPU idle while remaining responsive for the short
/// timeouts tests use.
fn wait_deadline(child: &mut Child, dur: Duration) -> io::Result<Option<ExitStatus>> {
    let deadline = Instant::now().checked_add(dur);
    let interval = Duration::from_millis(POLL_INTERVAL_MS);
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        let nap = match deadline {
            // Sleep no longer than what remains, so a short timeout still fires
            // promptly; a `None` deadline (an overflowing `dur`) just polls.
            Some(at) => {
                let now = Instant::now();
                if now >= at {
                    return Ok(None);
                }
                (at - now).min(interval)
            }
            None => interval,
        };
        thread::sleep(nap);
    }
}

/// A reader thread draining one child pipe into a **shared**, capped buffer.
///
/// The buffer is shared (rather than returned only at end-of-file) so that if
/// the drain has to be abandoned — a surviving descendant is still holding the
/// pipe's write-end open past [`READER_DRAIN_GRACE`] — the bytes captured *so
/// far* are still available to the caller instead of being lost with the
/// detached thread. This is what lets a child that prints its objective and then
/// exits, while leaking a backgrounded process onto the pipe, still complete on
/// the value it printed.
struct Reader {
    /// The bytes captured so far; the thread appends, the caller reads.
    buffer: Arc<Mutex<Vec<u8>>>,
    /// Fires (sends `()`, or disconnects) exactly when the thread reaches EOF.
    done: mpsc::Receiver<()>,
    /// The thread handle: joined on a clean finish, dropped (detached) on a
    /// grace timeout so the run does not wait on the leaked descendant.
    handle: JoinHandle<()>,
}

/// Spawns a thread that drains `pipe` into a shared capped buffer.
fn spawn_reader<R>(pipe: Option<R>, cap: usize) -> Option<Reader>
where
    R: Read + Send + 'static,
{
    pipe.map(|mut reader| {
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let thread_buffer = Arc::clone(&buffer);
        let (tx, done) = mpsc::channel();
        let handle = thread::spawn(move || {
            read_capped_into(&mut reader, cap, &thread_buffer);
            // Signal end-of-file. The receiver may already be gone (the drain
            // grace elapsed and detached us); that is fine, the send just fails.
            let _ = tx.send(());
        });
        Reader {
            buffer,
            done,
            handle,
        }
    })
}

/// Joins a reader within `deadline`, else detaches it, returning what it captured.
///
/// If the thread reaches end-of-file in time it is joined cleanly; if the grace
/// elapses (a surviving descendant is holding the pipe open) the thread is
/// detached to finish — or block harmlessly — in the background. Either way the
/// bytes captured so far are returned, so a killed or exited child's output is
/// never discarded merely because a descendant outlived it.
fn join_reader_bounded(reader: Option<Reader>, deadline: Instant) -> Vec<u8> {
    let Some(reader) = reader else {
        return Vec::new();
    };
    let wait = deadline.saturating_duration_since(Instant::now());
    if reader.done.recv_timeout(wait).is_ok() {
        // Finished: join the now-terminated thread rather than leave it unjoined.
        let _ = reader.handle.join();
    } else {
        // Detach: let the still-blocked thread finish in the background.
        drop(reader.handle);
    }
    let guard = reader.buffer.lock().unwrap_or_else(PoisonError::into_inner);
    guard.clone()
}

/// Reads `reader` to end into `buffer`, retaining at most the last `cap` bytes.
///
/// Appends each chunk under the buffer's lock so the caller can read a coherent
/// snapshot at any moment — including after the reader has been detached.
fn read_capped_into(reader: &mut dyn Read, cap: usize, buffer: &Mutex<Vec<u8>>) {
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
            // A read error (the pipe closed under us) ends the capture with
            // whatever was gathered; it must never fault the whole trial.
            Err(_) => break,
        }
    }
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
    use crate::space::{Distribution, ParamSpec, SpaceSchema};

    fn schema() -> SpaceSchema {
        SpaceSchema::new([ParamSpec::new("lr", Distribution::float(0.0, 1.0).unwrap()).unwrap()])
            .unwrap()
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

    #[test]
    fn tail_message_keeps_the_end_and_reports_emptiness() {
        assert_eq!(tail_message(b"", 10), "(none)");
        assert_eq!(tail_message(b"  \n ", 10), "(none)");
        assert_eq!(tail_message(b"short", 10), "short");
        assert_eq!(tail_message(b"abcdefghij", 3), "…hij");
    }
}
