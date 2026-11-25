//! The subprocess objective executor.

use super::process::{self, Wait};
use super::template::{self, CommandTemplate};
use super::{PRUNE_EXIT_CODE, capped, environment, result};
use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::space::{ParamValue, SpaceSchema};
use crate::study::Study;
use crate::telemetry::{self, Metric, OperationId, Outcome as Measured};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// How many bytes of each of a child's streams are retained by default (the
/// most recent).
///
/// A bound on memory for a runaway child; the objective sits on the last line
/// of stdout, so keeping the tail preserves it.
pub(super) const OUTPUT_CAPTURE_LIMIT: usize = 64 * 1024;

/// The largest [`capture_limit`](Subprocess::capture_limit) or
/// [`stderr_limit`](Subprocess::stderr_limit) an executor accepts.
///
/// The capture buffers are resident for a child's whole life and there is one
/// per stream, so a study evaluating `p` trials at once holds up to
/// `p * (capture_limit + stderr_limit)` bytes of child output. 64 MiB is 1024x the 64-KiB
/// default — which is itself already far past the single
/// last line the [result protocol](crate::exec#the-result-protocol) reads — and matches
/// the ceiling the facade's remote protocol puts on one frame, so the two
/// per-connection and per-child bounds cannot be configured out of proportion
/// with each other. A request for more is a configuration mistake, not a
/// workload.
pub const MAX_OUTPUT_CAPTURE_LIMIT: usize = 64 * 1024 * 1024;

/// How many characters of stderr are embedded in a failed trial's record.
pub(super) const STDERR_IN_MESSAGE_LIMIT: usize = 2_048;

/// The error recorded for a trial whose child process failed.
///
/// Wrapped in [`Error::Objective`] so it flows through the study loop like any
/// other objective failure; the message names the exit status and keeps a tail
/// of the child's stderr. A caller can recover it by downcasting the boxed
/// source of an [`Error::Objective`].
#[derive(Debug, thiserror::Error)]
#[must_use]
#[error("{message}")]
pub struct SubprocessError {
    /// The human-readable failure description.
    message: String,
}

impl SubprocessError {
    /// Wraps a failure message.
    pub(super) fn new(message: String) -> Self {
        Self { message }
    }

    /// The failure description.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Runs each trial as a child process, feeding it sampled parameters.
///
/// A `Subprocess` is a plain [`Objective`]: build one from a search space and a
/// [`CommandTemplate`], set the policies you need (a
/// [`timeout`](Self::timeout), a [`prune_exit_code`](Self::prune_exit_code),
/// [`export_params`](Self::export_params), a [`working_dir`](Self::working_dir)),
/// and drive it with [`run`](Self::run) (the ergonomic path, which also sets
/// [`crate::exec::ENV_STUDY`]) or with [`Study::optimize_with`] directly. Parallelism,
/// retries and budgets come from the [`Study`]; the executor contributes the
/// process, the substitution, and the result protocol.
///
/// See the [module documentation](crate::exec) for the template/environment channels,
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
    /// How many bytes of stdout to retain.
    capture_limit: usize,
    /// How many bytes of stderr to retain.
    stderr_limit: usize,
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
    /// [module example](crate::exec) does, to satisfy it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the template references a parameter the
    /// schema does not declare.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "kept by value to match the sibling FidelityObjective::new/SegmentedObjective::new \
                  constructors and every existing caller's `schema.clone()` pattern; only `names` is \
                  retained, but changing the parameter to a reference would ripple the signature \
                  change into every caller across atune_core and atune_cli, which is \
                  outside this migration's three sites"
    )]
    pub fn try_new(schema: SpaceSchema, template: CommandTemplate) -> Result<Self> {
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
            stderr_limit: OUTPUT_CAPTURE_LIMIT,
        })
    }

    /// Kills a child that has not finished within `timeout` and fails the trial.
    ///
    /// Without a timeout, or with a zero one, a child runs as long as it takes
    /// a zero timeout is no bound, as it is for the spacedeck
    /// executor. A child that hangs then holds its worker slot while its lease
    /// keeps renewing, so set a timeout whenever a trial can hang.
    #[must_use]
    pub const fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = if timeout.is_zero() {
            None
        } else {
            Some(timeout)
        };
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
    /// A parameter `lr` becomes `<prefix>lr`. Pass [`crate::exec::DEFAULT_PARAM_PREFIX`] for
    /// the conventional `ATUNE_PARAM_` prefix. The prefix must be non-empty and
    /// cannot contain `=` or NUL (see the [trust model](crate::exec#trust-and-security-model));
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
    /// so a fixed variable never shadows the handshake. A key in the reserved
    /// exported-parameter namespace ([`crate::exec::DEFAULT_PARAM_PREFIX`]) is not applied:
    /// it would pass for a sampled parameter the search never chose, so each
    /// child drops it and logs a warning naming it.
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

    /// Retains at most the last `bytes` of the child's stdout (default 64 KiB).
    ///
    /// Bounds stdout only; stderr has its own bound,
    /// [`stderr_limit`](Self::stderr_limit), so raising this one to read a
    /// long objective line does not also raise the stderr retained per child.
    ///
    /// `bytes` must lie in <code>1..=[MAX_OUTPUT_CAPTURE_LIMIT]</code>. Like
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

    /// Retains at most the last `bytes` of the child's stderr (default 64 KiB).
    ///
    /// The retained stderr is what a failed or timed-out trial's message
    /// quotes the tail of; it is held in memory for the child's whole life,
    /// independently of [`capture_limit`](Self::capture_limit)'s stdout bound.
    ///
    /// `bytes` must lie in <code>1..=[MAX_OUTPUT_CAPTURE_LIMIT]</code>. Like
    /// [`capture_limit`](Self::capture_limit) the value is checked when the
    /// executor is used rather than here, so the builder stays infallible and
    /// `const`; [`run`](Self::run) and [`evaluate`](Objective::evaluate) return
    /// [`Error::InvalidSpace`] for an out-of-range bound instead of quietly
    /// capturing without a limit.
    #[must_use]
    pub const fn stderr_limit(mut self, bytes: usize) -> Self {
        self.stderr_limit = bytes;
        self
    }

    /// Optimizes `study` by running each trial as a child process.
    ///
    /// A thin wrapper over [`Study::optimize_with`]: it sets [`crate::exec::ENV_STUDY`] on
    /// every child (the one identifier only the study knows) and otherwise
    /// leans entirely on the study loop, so parallelism, the
    /// [`RetryPolicy`](crate::study::RetryPolicy), budgets and resume behave
    /// exactly as for an in-process objective.
    ///
    /// Before the first trial, checks that `study`'s own declared space
    /// carries every parameter this executor's schema names — the
    /// precondition [`try_new`](Self::try_new) documents (see its "The study must
    /// declare the same space" section) but cannot itself check, since no
    /// [`Study`] exists yet. This is the same reasoning `try_new`'s own template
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
        self.validate_settings()?;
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

    /// Checks the builder settings that are validated at use rather than when
    /// set: the prune code, both output bounds, the parameter exports and the
    /// deadline variable.
    fn validate_settings(&self) -> Result<()> {
        environment::validate_prune_exit_code(self.prune_exit_code)?;
        environment::validate_capture_limit("capture limit", self.capture_limit)?;
        environment::validate_capture_limit("stderr limit", self.stderr_limit)?;
        environment::validate_param_exports(&self.names, self.param_prefix.as_deref())?;
        if self.timeout.is_some()
            && let Some(key) = self.deadline_env.as_deref()
        {
            environment::validate_deadline_env(key, &self.names, self.param_prefix.as_deref())?;
        }
        Ok(())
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
        self.validate_settings()?;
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
        telemetry::record(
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
        let waited = match process::wait_capped(
            &mut child,
            remaining_timeout,
            self.capture_limit,
            self.stderr_limit,
            true,
        ) {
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
            Wait::TimedOut { stderr, .. } => self.classify_timeout(&stderr, started),
            Wait::Exited {
                status,
                stdout,
                stderr,
            } => self.classify_exit(status, &stdout, &stderr, ctx, started),
        }
    }

    fn classify_timeout(&self, stderr: &[u8], started: Instant) -> (Measured, Result<Outcome>) {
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
                capped::tail_message(stderr, STDERR_IN_MESSAGE_LIMIT)
            )))),
        )
    }

    fn classify_exit(
        &self,
        status: ExitStatus,
        stdout: &[u8],
        stderr: &[u8],
        ctx: &mut TrialCtx<'_>,
        started: Instant,
    ) -> (Measured, Result<Outcome>) {
        let interpreted = self.interpret(status, stdout, stderr);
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
        let measured = measure_exited(&interpreted, status.code());
        (measured, finish_exited(interpreted, ctx, stdout))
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
        environment::validate_param_exports(&self.names, self.param_prefix.as_deref())?;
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
        process::isolate_process_group(&mut command);

        // Fixed environment first, so the framework's handshake and exports
        // win on the (namespaced, unlikely) chance of a collision; a fixed key
        // inside the reserved parameter namespace is dropped with a warning.
        let study = study_id.unwrap_or_else(|| ctx.study_id());
        environment::set_child_env(
            &mut command,
            study,
            ctx,
            &self.extra_env,
            self.param_prefix.as_deref(),
            rendered,
        )?;
        if let Some(dir) = &self.working_dir {
            command.current_dir(dir);
        }
        Ok(command)
    }

    /// Maps an exited child's status and output to an outcome or terminal error.
    fn interpret(&self, status: ExitStatus, stdout: &[u8], stderr: &[u8]) -> Result<Outcome> {
        environment::validate_prune_exit_code(self.prune_exit_code)?;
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
                capped::tail_message(stderr, STDERR_IN_MESSAGE_LIMIT)
            )))),
            None => Err(Error::objective(SubprocessError::new(format!(
                "the child was terminated by a signal; stderr: {}",
                capped::tail_message(stderr, STDERR_IN_MESSAGE_LIMIT)
            )))),
        }
    }
}

impl Objective for Subprocess {
    /// Runs one trial as a child process.
    ///
    /// [`crate::exec::ENV_STUDY`] is not set on this path — use [`Subprocess::run`] for that;
    /// the trial id in [`ENV_TRIAL`](crate::exec::ENV_TRIAL) already identifies the trial in storage.
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        self.evaluate_trial(None, ctx)
    }
}

/// How a child that exited is measured, shared with the spacedeck executor
/// so both name the same end the same way.
///
/// `interpreted` is the trial's result as the result protocol read it, before
/// any checkpoint is recorded, and `code` the child's exit code (`None` for a
/// fatal signal, or a spacedeck row without one).
pub(super) fn measure_exited(interpreted: &Result<Outcome>, code: Option<i32>) -> Measured {
    match (interpreted, code) {
        (Ok(_), _) => Measured::Ok,
        // A prune is the protocol working, not the subprocess failing: the
        // child ran, honoured the contract, and asked to stop. Which trials
        // pruned is a `StudyEvent` question.
        (Err(err), _) if err.is_pruned() => Measured::Ok,
        // A clean exit whose stdout carried no readable objective is a program
        // that does not implement the result protocol.
        (Err(_), Some(0)) => Measured::Unsupported,
        (Err(_), _) => Measured::Failed,
    }
}

/// Records an exited child's checkpoint reference, if it reported one.
///
/// Split out of [`Subprocess::run_child`] so the measurement can be classified
/// from how the *process* ended, before this fallible storage write, which is a
/// different question and must not be able to change the answer.
pub(super) fn finish_exited(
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
pub(super) fn elapsed_millis(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::Subprocess;
    use crate::error::Error;
    use crate::space::{Distribution, ParamSpec, SpaceSchema};
    use crate::telemetry::tests;
    #[cfg(unix)]
    use crate::test_support::TempDir;
    #[cfg(unix)]
    use rustix::process::Signal;
    #[cfg(unix)]
    use rustix::process::{self, Pid};
    #[cfg(unix)]
    use std::env;

    use std::fmt::Debug;
    #[cfg(unix)]
    use std::fs;
    #[cfg(unix)]
    use std::io;
    #[cfg(unix)]
    use std::path::Path;
    #[cfg(unix)]
    use std::path::PathBuf;
    #[cfg(unix)]
    use std::process::Child;
    use std::process::Command;
    #[cfg(unix)]
    use std::process::ExitStatus;
    use std::sync::{Arc, Mutex};
    #[cfg(unix)]
    use std::thread;
    use std::time;
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Record};
    use tracing::{Subscriber, span, subscriber};
    fn schema() -> SpaceSchema {
        SpaceSchema::try_new([ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap()
    }

    #[cfg(unix)]
    struct TestProcessGroup {
        child: Option<Child>,
    }

    #[cfg(unix)]
    impl TestProcessGroup {
        fn new(child: Child) -> Self {
            Self { child: Some(child) }
        }

        fn kill_group_id(group_id: u32) {
            if let Ok(raw) = i32::try_from(group_id)
                && let Some(pid) = Pid::from_raw(raw)
            {
                let _ = process::kill_process_group(pid, Signal::KILL);
            }
        }

        fn kill_group(&mut self) {
            let Some(child) = self.child.as_mut() else {
                return;
            };
            Self::kill_group_id(child.id());
            let _ = child.kill();
        }

        fn wait_without_reaping(child: &mut Child) -> io::Result<()> {
            use rustix::process::{Pid, WaitId, WaitIdOptions};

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
                if process::waitid(WaitId::Pid(pid), options)?.is_some() {
                    return Ok(());
                }
                thread::sleep(time::Duration::from_millis(5));
            }
        }

        fn wait_and_cleanup(&mut self) -> io::Result<ExitStatus> {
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
    #[test]
    fn a_template_naming_an_undeclared_parameter_is_rejected() {
        let template = super::CommandTemplate::try_new("prog", ["--x={undeclared}"]).unwrap();
        let _ = Subprocess::try_new(schema(), template)
            .expect_err("undeclared parameter must be rejected");
    }

    #[test]
    fn a_template_using_only_declared_parameters_is_accepted() {
        let template = super::CommandTemplate::try_new("prog", ["--lr={lr}"]).unwrap();
        Subprocess::try_new(schema(), template).expect("declared parameter must be accepted");
    }

    /// `try_new` cannot check the eventual study's declared space (none exists
    /// yet); `run` must, before the first trial, or a study with no matching
    /// space silently "succeeds" with every trial failed.
    #[test]
    fn run_refuses_a_study_whose_space_does_not_declare_the_schemas_parameter() {
        use crate::clock::ManualClock;
        use crate::study::{Study, StudyConfig};
        use std::sync::Arc;

        let template = super::CommandTemplate::try_new("prog", ["--lr={lr}"]).unwrap();
        let executor = Subprocess::try_new(schema(), template).unwrap();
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

        let schema = SpaceSchema::try_new([ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let template = super::CommandTemplate::try_new("prog", ["--opt={opt}"]).unwrap();
        let executor = Subprocess::try_new(schema.clone(), template).unwrap();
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
            let _ = super::environment::validate_prune_exit_code(code)
                .expect_err(&format!("code {code} must be rejected"));
        }
        for code in [1, 42, 255] {
            super::environment::validate_prune_exit_code(code)
                .expect("valid prune exit code must be accepted");
        }
    }

    #[cfg(unix)]
    #[test]
    fn an_invalid_zero_prune_code_cannot_reclassify_success() {
        let template = super::CommandTemplate::try_new("prog", ["--lr={lr}"]).unwrap();
        let executor = Subprocess::try_new(schema(), template)
            .unwrap()
            .prune_exit_code(0);
        let status = Command::new("true").status().unwrap();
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
        let _ = super::environment::validate_capture_limit("capture limit", 0)
            .expect_err("zero capture limit must be rejected");
        let _ = super::environment::validate_capture_limit(
            "capture limit",
            super::MAX_OUTPUT_CAPTURE_LIMIT + 1,
        )
        .expect_err("capture limit above maximum must be rejected");
        for bytes in [
            1,
            super::OUTPUT_CAPTURE_LIMIT,
            super::MAX_OUTPUT_CAPTURE_LIMIT,
        ] {
            super::environment::validate_capture_limit("capture limit", bytes).unwrap_or_else(
                |error| {
                    panic!("{bytes} must be accepted: {error}");
                },
            );
        }
    }

    #[test]
    fn invalid_export_keys_are_rejected_only_when_exports_are_enabled() {
        let _ = super::environment::validate_param_exports(
            &["good".to_owned(), "bad=key".to_owned()],
            Some("ATUNE_PARAM_"),
        )
        .expect_err("equals in export key must be rejected");
        let _ = super::environment::validate_param_exports(
            &["bad\0key".to_owned()],
            Some("ATUNE_PARAM_"),
        )
        .expect_err("NUL in export key must be rejected");
        let _ = super::environment::validate_param_exports(&[String::new()], Some("ATUNE_PARAM_"))
            .expect_err("empty export key must be rejected");
        let _ = super::environment::validate_param_exports(&["good".to_owned()], Some(""))
            .expect_err("empty export prefix must be rejected");
        super::environment::validate_param_exports(&["bad=key".to_owned()], None)
            .expect("export key is ignored without a prefix");
    }

    #[cfg(windows)]
    #[test]
    fn case_colliding_export_keys_are_rejected_on_windows() {
        let _ = super::environment::validate_param_exports(
            &["x".to_owned(), "X".to_owned()],
            Some("ATUNE_PARAM_"),
        )
        .expect_err("case-insensitive duplicate export keys must be rejected");
    }

    #[cfg(windows)]
    #[test]
    fn framework_export_key_collisions_are_rejected_case_insensitively_on_windows() {
        let error =
            super::environment::validate_param_exports(&["trial".to_owned()], Some("atune_"))
                .expect_err("case-insensitive framework key collisions must be rejected");
        assert!(error.to_string().contains("ATUNE_TRIAL"));
    }

    #[cfg(unix)]
    #[test]
    fn ordinary_capped_runs_ignore_a_stale_parent_group_marker() {
        use std::os::unix::process::CommandExt as _;
        use std::process::Command;
        use std::time::Duration;

        const TEST_NAME: &str =
            "exec::subprocess::tests::ordinary_capped_runs_ignore_a_stale_parent_group_marker";
        if env::var_os("ATUNE_EXEC_STALE_PARENT_GROUP_PROBE").is_none() {
            let mut probe = Command::new(env::current_exe().unwrap());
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
            env::var("ATUNE_EXEC_PARENT_GROUP").ok().as_deref(),
            Some("1")
        );
        let dir = TempDir::new("exec-stale-parent-group");
        let started = dir.join("descendant-started");
        let marker = dir.join("descendant-survived");
        let mut command = Command::new("/bin/sh");
        command
            .args([
                "-c",
                r#"(: > "$1"; sleep 2; : > "$2") & sleep 30"#,
                "atune-stale-parent-group",
            ])
            .arg(&started)
            .arg(&marker);

        // The descendant gets the whole timeout to start, and must have
        // started: a cleanup that kills it before it ran proves nothing.
        let result = super::capped::run_capped(command, Some(Duration::from_secs(1)), 16).unwrap();
        assert!(matches!(result, super::capped::CappedRun::TimedOut { .. }));
        assert!(
            started.exists(),
            "the descendant never started, so its absence below would be vacuous"
        );
        // A surviving descendant writes its marker two seconds after it
        // started, a second after the timeout, so cleanup at the timeout
        // cannot race it; three seconds leave headroom for a loaded host.
        let deadline = time::Instant::now() + Duration::from_secs(3);
        while !marker.exists() && time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !marker.exists(),
            "stale marker must not disable group cleanup"
        );
    }

    #[cfg(unix)]
    #[test]
    fn explicit_parent_group_mode_leaves_group_cleanup_to_its_owner() {
        use std::os::unix::process::CommandExt as _;
        use std::process::Command;
        use std::time::Duration;

        let mut args = env::args();
        while let Some(arg) = args.next() {
            if arg == "atune-parent-group-owner" {
                let dir = PathBuf::from(args.next().unwrap());
                parent_group_owner_child(&dir);
                return;
            }
        }

        let dir = TempDir::new("exec-parent-group-mode");
        let marker = dir.join("descendant-finished");
        let late_marker = dir.join("descendant-survived-owner-cleanup");
        let ready = dir.join("owner-ready");
        let release = dir.join("owner-release");

        let mut owner = Command::new(env::current_exe().unwrap());
        owner
            .args([
                "explicit_parent_group_mode_leaves_group_cleanup_to_its_owner",
                "--nocapture",
                "--",
                "atune-parent-group-owner",
            ])
            .arg(dir.path());
        owner.process_group(0);
        let mut owner = TestProcessGroup::new(owner.spawn().unwrap());

        let deadline = time::Instant::now() + Duration::from_secs(5);
        while !ready.exists() && time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        let owner_observed_descendant = marker.exists();

        // The owner is still live and its pid is still reserved by the unreaped
        // child handle, so this group id cannot be recycled before cleanup.
        owner.kill_group();
        let _ = fs::write(&release, b"");
        let _ = owner.wait_and_cleanup();
        thread::sleep(Duration::from_secs(5));
        let descendant_was_cleaned = !late_marker.exists();
        let owner_ready = ready.exists();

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
    fn parent_group_owner_child(dir: &Path) {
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

        let result = super::capped::run_capped_in_parent_group(
            command,
            Some(Duration::from_millis(100)),
            16,
        )
        .unwrap();
        assert!(matches!(result, super::capped::CappedRun::TimedOut { .. }));

        let deadline = time::Instant::now() + Duration::from_secs(4);
        while !marker.exists() && time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(
            marker.exists(),
            "the nested descendant did not outlive its shell"
        );
        fs::write(dir.join("owner-ready"), b"").unwrap();
        // Bounded: a parent that failed before releasing this owner
        // must not leave it waiting forever; the parent kills the group
        // first in the normal case.
        let deadline = time::Instant::now() + Duration::from_mins(1);
        while !dir.join("owner-release").exists() && time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// Fields of one captured `atune_core::exec` event.
    #[derive(Debug, Default)]
    struct ExecEventFields {
        key: String,
        event: String,
        timeout_ms: Option<String>,
    }

    impl Visit for ExecEventFields {
        fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
            if field.name() == "key" {
                self.key = format!("{value:?}");
            }
            if field.name() == "timeout_ms" {
                self.timeout_ms = Some(format!("{value:?}"));
            }
        }

        fn record_u64(&mut self, field: &Field, value: u64) {
            if field.name() == "timeout_ms" {
                self.timeout_ms = Some(value.to_string());
            }
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            if field.name() == "event" {
                value.clone_into(&mut self.event);
            }
        }
    }

    /// A scoped subscriber recording every `atune_core::exec` event's level,
    /// `key`, and `event` fields.
    struct ExecEvents {
        events: Arc<Mutex<Vec<RecordedExecEvent>>>,
    }

    type RecordedExecEvent = (tracing::Level, String, String, Option<String>);

    impl Subscriber for ExecEvents {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == "atune_core::exec"
        }

        fn new_span(&self, _span: &Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut fields = ExecEventFields::default();
            event.record(&mut fields);
            self.events
                .lock()
                .expect("test event mutex poisoned")
                .push((
                    *event.metadata().level(),
                    fields.key,
                    fields.event,
                    fields.timeout_ms,
                ));
        }

        fn enter(&self, _span: &span::Id) {}

        fn exit(&self, _span: &span::Id) {}
    }

    /// A fixed variable inside the reserved parameter namespace is
    /// dropped with a warning naming it, not silently; every other fixed
    /// variable is applied, without a warning.
    #[test]
    fn a_reserved_fixed_variable_is_dropped_with_a_warning_naming_it() {
        use std::ffi::{OsStr, OsString};
        use std::sync::{Arc, Mutex};

        tests::open_global_gates();
        let events = Arc::new(Mutex::new(Vec::new()));
        let fixed = [
            (OsString::from("ATUNE_PARAM_lr"), OsString::from("0.9")),
            (OsString::from("KEEP_ME"), OsString::from("1")),
        ];
        let mut command = Command::new("never-spawned");
        subscriber::with_default(
            ExecEvents {
                events: Arc::clone(&events),
            },
            || super::environment::apply_fixed_env(&mut command, &fixed),
        );

        let set = |key: &str| {
            command
                .get_envs()
                .find(|(name, _)| *name == OsStr::new(key))
                .and_then(|(_, value)| value.map(OsStr::to_owned))
        };
        assert_eq!(set("KEEP_ME"), Some(OsString::from("1")));
        assert_eq!(
            set("ATUNE_PARAM_lr"),
            None,
            "the reserved key must not be set"
        );
        assert_eq!(
            events.lock().expect("test event mutex poisoned").as_slice(),
            [(
                tracing::Level::WARN,
                "ATUNE_PARAM_lr".to_owned(),
                "reserved_env_dropped".to_owned(),
                None,
            )],
            "exactly one warning, naming the dropped key"
        );
    }

    #[test]
    fn timeout_without_a_configured_deadline_logs_a_zero_timeout() {
        let template = super::CommandTemplate::try_new("prog", ["--lr={lr}"]).unwrap();
        let executor = Subprocess::try_new(schema(), template).unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));

        tests::open_global_gates();
        let (measured, result) = subscriber::with_default(
            ExecEvents {
                events: Arc::clone(&events),
            },
            || executor.classify_timeout(b"", time::Instant::now()),
        );

        assert_eq!(measured, super::Measured::Lost);
        assert!(matches!(result, Err(Error::Objective(_))));
        assert_eq!(
            events.lock().expect("test event mutex poisoned").as_slice(),
            [(
                tracing::Level::WARN,
                String::new(),
                "child_timed_out".to_owned(),
                Some("0".to_owned()),
            )],
            "an absent deadline must log a zero timeout"
        );
    }

    #[test]
    fn tail_message_keeps_the_end_and_reports_emptiness() {
        assert_eq!(super::capped::tail_message(b"", 10), "(none)");
        assert_eq!(super::capped::tail_message(b"  \n ", 10), "(none)");
        assert_eq!(super::capped::tail_message(b"short", 10), "short");
        assert_eq!(super::capped::tail_message(b"abcdefghij", 3), "…hij");
    }
}
