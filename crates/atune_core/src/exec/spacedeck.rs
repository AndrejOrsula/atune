//! Execute one objective trial through spacedeck's machine-readable `run` CLI.
//!
//! The adapter relies on the stable argv, environment passthrough, per-host
//! exit, and captured output fields of spacedeck's CLI. It does not parse the
//! spacedeck process exit as the payload exit: spacedeck has its own aggregate
//! exit-code namespace.
//!
//! The CLI runs under the same capped runner as a [`Subprocess`](super::Subprocess)
//! child: its own process group, killed when it exits or overruns; a local
//! deadline behind spacedeck's own `--timeout`; and a bound on the envelope it
//! may print.

use super::capped;
use super::environment::{self, DEFAULT_PARAM_PREFIX, ENV_SPACEDECK_CLI};
use super::process::{self, Wait};
use super::result;
use super::subprocess::{STDERR_IN_MESSAGE_LIMIT, SubprocessError};
use super::template::CommandTemplate;
use crate::error::{Error, Result};
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::space::SpaceSchema;
use crate::study::Study;
use crate::telemetry::{Metric, OperationId, Outcome as Measured};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const DEFAULT_SPACEDECK_CLI: &str = "spacedeck";

/// The only `--json` envelope schema this adapter reads.
const SPACEDECK_SCHEMA: &str = "spacedeck/v1";

/// The most `--json` stdout the adapter reads from spacedeck: one host's
/// `spacedeck/v1` envelope.
///
/// spacedeck retains up to 8 MiB of each of a host's stdout and stderr and
/// marks anything beyond with `output_truncated`; the envelope carries both as
/// JSON-escaped strings, and JSON spells a control byte in six (`\u0000`). One
/// host's 16 MiB of retained output can therefore take 96 MiB of envelope, and
/// one more MiB covers the rest of it. The bound still caps what a misbehaving
/// CLI can make this process hold, and the buffer grows only with what
/// arrives. A longer answer has been cut to its tail and fails the trial.
const SPACEDECK_ENVELOPE_LIMIT: usize = 6 * 2 * (8 << 20) + (1 << 20);

/// The retained tail of the spacedeck CLI's own stderr. Its diagnostics
/// are short; only stdout carries the envelope, so stderr does not get the
/// envelope's bound.
const SPACEDECK_STDERR_CAPTURE_LIMIT: usize = 64 * 1024;

/// How much longer than its `--timeout` spacedeck may take before the adapter
/// kills it.
///
/// spacedeck's own timeout should fire first, so the trial is reported in its
/// envelope; this local deadline only bounds a CLI that hangs. The margin
/// covers a cold connection's dial and key exchange, which spacedeck bounds at
/// 25 s by default and twice that through a `ProxyJump`, plus its kill grace.
const SPACEDECK_DEADLINE_GRACE: Duration = Duration::from_mins(1);

/// A `run` envelope, or the error envelope spacedeck prints when it refuses
/// the command before any host runs (an unknown host, a missing plan): that
/// one carries `code` and `error` and no `results`.
#[derive(Debug, Deserialize)]
struct RunEnvelope {
    schema: String,
    #[serde(default)]
    results: Vec<RunResult>,
    #[serde(default)]
    output_truncated: bool,
    code: Option<String>,
    error: Option<String>,
}

impl RunEnvelope {
    /// The one host result a trial's answer must hold, or why it holds none.
    fn into_single_result(self) -> Result<RunResult> {
        if self.schema != SPACEDECK_SCHEMA {
            return Err(Error::objective(SubprocessError::new(format!(
                "spacedeck answered with schema `{}`; this adapter reads `{SPACEDECK_SCHEMA}`",
                self.schema
            ))));
        }
        if self.results.is_empty()
            && let Some(error) = self.error
        {
            return Err(Error::objective(SubprocessError::new(format!(
                "spacedeck refused the run ({}): {error}",
                self.code.as_deref().unwrap_or("no code")
            ))));
        }
        // A shortened result can end mid-output, so its last line is not the
        // objective line the payload printed.
        if self.output_truncated {
            return Err(Error::objective(SubprocessError::new(
                "spacedeck truncated the trial's output; the objective line is unreliable"
                    .to_owned(),
            )));
        }
        if self.results.len() != 1 {
            return Err(Error::objective(SubprocessError::new(format!(
                "spacedeck returned {} host results; exactly one is required",
                self.results.len()
            ))));
        }
        self.results.into_iter().next().ok_or_else(|| {
            Error::objective(SubprocessError::new(
                "spacedeck returned no host result".to_owned(),
            ))
        })
    }
}

#[derive(Debug, Deserialize)]
struct RunResult {
    status: String,
    exit: Option<i32>,
    #[serde(default)]
    stdout: String,
    #[serde(default)]
    stderr: String,
    error: Option<String>,
}

/// Which of equally free hosts a [`SpacedeckPick`] takes: spacedeck's
/// `run --prefer`.
///
/// It only breaks a tie. Among the hosts a pick admits, spacedeck first keeps
/// those with the fewest free slots; the preference chooses among them, and
/// the host name breaks any tie left.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpacedeckPrefer {
    /// The host with the most available disk space.
    MostDisk,
    /// The host with the lowest one-minute load average.
    LeastLoaded,
    /// The host whose hottest GPU is coolest; [`LeastLoaded`](Self::LeastLoaded)
    /// where no GPU reports a temperature.
    Coolest,
    /// The host running the fewest jobs, by leased slots.
    FewestJobs,
}

impl SpacedeckPrefer {
    /// The `--prefer` value spacedeck parses.
    const fn as_flag(self) -> &'static str {
        match self {
            Self::MostDisk => "most-disk",
            Self::LeastLoaded => "least-loaded",
            Self::Coolest => "coolest",
            Self::FewestJobs => "fewest-jobs",
        }
    }
}

/// Placement for [`SpacedeckExecutor::pick`]: spacedeck's `run --pick`
/// flag, which runs each trial on one host it chooses from the
/// executor's target set instead of on every host the target names.
///
/// Every option is optional and maps to the `run` flag of the same name;
/// spacedeck validates the values and documents how it ranks the hosts it
/// admits. A pick that admits no host runs nothing, and the trial fails with
/// spacedeck's `no_eligible_host` refusal.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpacedeckPick {
    window: Option<String>,
    min_disk_avail: Option<String>,
    unattended_idle_hours: Option<u32>,
    prefer: Option<SpacedeckPrefer>,
}

impl SpacedeckPick {
    /// A pick with no constraints beyond spacedeck's own (reservations,
    /// pinned identities and a free slot).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The daily window the pick must fall in, as spacedeck's `--window`
    /// spells it: `TZ,HH:MM,HH:MM`, such as `Europe/Luxembourg,22:00,06:00`.
    /// Outside it every host is excluded.
    #[must_use]
    pub fn window(mut self, window: &str) -> Self {
        self.window = Some(window.to_owned());
        self
    }

    /// The free disk space a host needs where the command runs, as
    /// spacedeck's `--min-disk-avail` spells it: `200G` or `512M`.
    #[must_use]
    pub fn min_disk_avail(mut self, size: &str) -> Self {
        self.min_disk_avail = Some(size.to_owned());
        self
    }

    /// Excludes a host where another account's interactive session has been
    /// idle for less than `hours` (spacedeck's `--unattended-idle-hours`);
    /// `0` excludes a host with any such session.
    #[must_use]
    pub const fn unattended_idle_hours(mut self, hours: u32) -> Self {
        self.unattended_idle_hours = Some(hours);
        self
    }

    /// Which of equally free hosts to take (spacedeck's `--prefer`); see
    /// [`SpacedeckPrefer`] for where it applies.
    #[must_use]
    pub const fn prefer(mut self, prefer: SpacedeckPrefer) -> Self {
        self.prefer = Some(prefer);
        self
    }

    /// The `run` arguments this pick adds after `--on <target>`. Each value
    /// is joined to its flag with `=`, so none can be read as a flag.
    fn args(&self) -> Vec<String> {
        let mut args = vec!["--pick".to_owned()];
        if let Some(window) = &self.window {
            args.push(format!("--window={window}"));
        }
        if let Some(size) = &self.min_disk_avail {
            args.push(format!("--min-disk-avail={size}"));
        }
        if let Some(hours) = self.unattended_idle_hours {
            args.push(format!("--unattended-idle-hours={hours}"));
        }
        if let Some(prefer) = self.prefer {
            args.push(format!("--prefer={}", prefer.as_flag()));
        }
        args
    }
}

/// Runs each trial as a spacedeck-placed command.
///
/// [`ENV_SPACEDECK_CLI`] names the spacedeck executable when the default
/// `spacedeck` is not on `PATH`. The constructor also accepts an explicit executable path,
/// which is useful for controlled deployments and mock executables.
#[derive(Debug, Clone)]
pub struct SpacedeckExecutor {
    names: Vec<String>,
    template: CommandTemplate,
    target: String,
    cli: String,
    timeout: Option<Duration>,
    pick: Option<SpacedeckPick>,
    /// [`SPACEDECK_ENVELOPE_LIMIT`]; a field so tests can use a small bound.
    envelope_limit: usize,
    /// [`SPACEDECK_DEADLINE_GRACE`]; a field so tests need not wait it out.
    deadline_grace: Duration,
}

impl SpacedeckExecutor {
    /// Creates an executor for a declared space, spacedeck host selector, and
    /// argv template. The target command itself is passed as argv; no shell is
    /// introduced by this adapter.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSpace`] when the target is empty, a parameter's
    /// exported key `ATUNE_PARAM_<name>` is not an environment name spacedeck
    /// accepts (`[A-Za-z_][A-Za-z0-9_]*`), or a command placeholder is absent
    /// from `schema`.
    pub fn try_new(schema: &SpaceSchema, target: &str, template: CommandTemplate) -> Result<Self> {
        let target = target.to_owned();
        if target.trim().is_empty() || target.contains('\0') {
            return Err(Error::InvalidSpace(
                "spacedeck target selector must be non-empty and contain no NUL".to_owned(),
            ));
        }
        environment::validate_param_exports(
            &schema.names().map(str::to_owned).collect::<Vec<_>>(),
            Some(DEFAULT_PARAM_PREFIX),
        )?;
        refuse_unexportable_names(schema)?;
        for name in template.placeholder_names() {
            if !schema.contains(&name) {
                return Err(Error::InvalidSpace(format!(
                    "the command references `{{{name}}}`, but the search space does not declare it"
                )));
            }
        }
        Ok(Self {
            names: schema.names().map(str::to_owned).collect(),
            template,
            target,
            cli: std::env::var(ENV_SPACEDECK_CLI).unwrap_or_else(|_| DEFAULT_SPACEDECK_CLI.into()),
            timeout: None,
            pick: None,
            envelope_limit: SPACEDECK_ENVELOPE_LIMIT,
            deadline_grace: SPACEDECK_DEADLINE_GRACE,
        })
    }

    /// Overrides the spacedeck executable path.
    #[must_use]
    pub fn cli_path(mut self, path: &str) -> Self {
        path.clone_into(&mut self.cli);
        self
    }

    /// Applies a remote per-host timeout through spacedeck's `--timeout`, in
    /// whole milliseconds rounded up (spacedeck parses integer durations only),
    /// so a nonzero timeout never reaches spacedeck as its "no bound" `0ms`.
    ///
    /// The spacedeck CLI itself is killed, failing the trial, if it has not
    /// answered within this timeout plus a grace of one minute. Without a
    /// timeout, or with a zero one (spacedeck's "no bound"), it is waited for
    /// indefinitely, so a trial that hangs holds its worker slot
    /// while its lease keeps renewing; set a timeout whenever one can hang.
    #[must_use]
    pub const fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Runs each trial on one host spacedeck picks from the target set, as
    /// `pick` constrains it, instead of on every host the target names.
    ///
    /// The target stays the candidate set (`--on`), so a pick from `@all`
    /// considers every inventory host. spacedeck holds no slot for a `run`,
    /// so two trials picked at once can land on the same host.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidSpace`] when a window or size is empty or
    /// contains a NUL. spacedeck checks their syntax when a trial runs.
    pub fn pick(mut self, pick: SpacedeckPick) -> Result<Self> {
        for (flag, value) in [
            ("--window", pick.window.as_deref()),
            ("--min-disk-avail", pick.min_disk_avail.as_deref()),
        ] {
            if value.is_some_and(|value| value.trim().is_empty() || value.contains('\0')) {
                return Err(Error::InvalidSpace(format!(
                    "spacedeck {flag} must be non-empty and contain no NUL"
                )));
            }
        }
        self.pick = Some(pick);
        Ok(self)
    }

    /// Runs the executor through the study's ordinary optimize loop.
    ///
    /// # Errors
    ///
    /// Returns a study/storage error, or [`Error::InvalidSpace`] when the
    /// study's declared space does not contain every executor parameter.
    pub fn run(&self, study: &Study) -> Result<()> {
        let view = study.view()?;
        let space = view.space();
        for name in &self.names {
            if !space.is_some_and(|space| space.contains(name)) {
                return Err(Error::InvalidSpace(format!(
                    "this executor names `{name}`, but the study's declared space does not"
                )));
            }
        }
        study.optimize_with(self)
    }

    /// Runs one trial and emits its one
    /// [`SubprocessOutcome`](Metric::SubprocessOutcome) measurement.
    fn evaluate_trial(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        let started = Instant::now();
        let (measured, result) = match self.command(ctx) {
            Ok(command) => self.answer(command, ctx),
            Err(err) => (Measured::Failed, Err(err)),
        };
        crate::telemetry::record(
            Metric::SubprocessOutcome,
            measured,
            super::subprocess::elapsed_millis(started),
            OperationId::NONE,
        );
        result
    }

    /// The spacedeck invocation that runs this trial's payload.
    fn command(&self, ctx: &mut TrialCtx<'_>) -> Result<Command> {
        let mut values = BTreeMap::new();
        for name in &self.names {
            let value = ctx.suggest_declared(name)?;
            let distribution = ctx
                .distribution(name)
                .ok_or_else(|| Error::UnknownParam(name.clone()))?;
            values.insert(
                name.clone(),
                super::template::render_value(name, distribution, value)?,
            );
        }
        let mut command = Command::new(&self.cli);
        command
            .arg("--json")
            .arg("run")
            .arg("--on")
            .arg(&self.target);
        if let Some(pick) = &self.pick {
            command.args(pick.args());
        }
        if let Some(timeout) = self.timeout {
            command
                .arg("--timeout")
                .arg(format!("{}ms", remote_timeout_millis(timeout)));
        }
        // spacedeck forwards only the variables its `--env` names, so each one
        // the shared builder sets (the handshake, then every parameter) is
        // named.
        let forwarded = environment::set_child_env(
            &mut command,
            ctx.study_id(),
            ctx,
            &[],
            Some(DEFAULT_PARAM_PREFIX),
            &values,
        )?;
        for key in forwarded {
            command.arg("--env").arg(key);
        }
        let args = self.template.substitute(&values)?;
        command.arg("--").arg(self.template.program()).args(args);
        Ok(command)
    }

    /// Runs `command` and classifies how the trial ended.
    ///
    /// Returns the [measurement](Measured) beside the trial's result, as
    /// [`Subprocess`](super::Subprocess) does for a child: a spacedeck
    /// killed at the local deadline is [`Lost`](Measured::Lost), a row with
    /// the payload's exit is measured by
    /// [`measure_exited`](super::subprocess::measure_exited) before its
    /// checkpoint is recorded, and anything else that left no exit to read is
    /// [`Failed`](Measured::Failed). A remote timeout is among the last:
    /// spacedeck reports it as an `unreachable` row without an exit, which the
    /// envelope does not tell apart from a host it never reached.
    fn answer(&self, command: Command, ctx: &mut TrialCtx<'_>) -> (Measured, Result<Outcome>) {
        let row = match self.run_cli(command).and_then(|(stdout, stderr)| {
            read_row(&stdout, &stderr).map_err(|err| (Measured::Failed, err))
        }) {
            Ok(row) => row,
            Err((measured, err)) => return (measured, Err(err)),
        };
        let interpreted = interpret(&row);
        let measured = super::subprocess::measure_exited(&interpreted, row.exit);
        (
            measured,
            super::subprocess::finish_exited(interpreted, ctx, row.stdout.as_bytes()),
        )
    }

    /// How long the spacedeck CLI may run before it is killed: the remote
    /// timeout as spacedeck receives it, rounded up to whole milliseconds, plus
    /// the grace, or no bound when there is no remote one. A zero timeout is
    /// spacedeck's "no bound" too, not an instant deadline.
    fn local_deadline(&self) -> Option<Duration> {
        self.timeout
            .filter(|timeout| !timeout.is_zero())
            .map(|timeout| whole_millis_up(timeout).saturating_add(self.deadline_grace))
    }

    /// Runs the spacedeck CLI under the executor's capped runner and returns
    /// its stdout and stderr.
    ///
    /// On Unix spacedeck leads its own process group, which is killed once it
    /// exits or overruns, so nothing it started outlives the trial; elsewhere
    /// only the spacedeck process itself is killed. The local deadline
    /// is the remote `--timeout` plus the grace (see
    /// [`SPACEDECK_DEADLINE_GRACE`]). Its aggregate exit code is deliberately
    /// ignored: the payload's own exit travels in the envelope.
    ///
    /// # Errors
    ///
    /// The trial's error, measured [`Lost`](Measured::Lost) when the local
    /// deadline killed spacedeck and [`Failed`](Measured::Failed) otherwise.
    fn run_cli(
        &self,
        mut command: Command,
    ) -> std::result::Result<(Vec<u8>, Vec<u8>), (Measured, Error)> {
        let failed = |err| (Measured::Failed, err);
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        process::isolate_process_group(&mut command);
        let mut child = command.spawn().map_err(|err| {
            failed(Error::objective(SubprocessError::new(format!(
                "could not spawn `{}`: {err}",
                self.cli
            ))))
        })?;
        let deadline = self.local_deadline();
        // One byte past the bound is what tells a cut envelope from one that
        // fills it exactly.
        let cap = self.envelope_limit.saturating_add(1);
        let waited = process::wait_capped(
            &mut child,
            deadline,
            cap,
            SPACEDECK_STDERR_CAPTURE_LIMIT,
            true,
        )
        .map_err(|err| {
            failed(Error::objective(SubprocessError::new(format!(
                "spacedeck i/o: {err}"
            ))))
        })?;
        match waited {
            Wait::TimedOut { stderr } => Err((
                Measured::Lost,
                Error::objective(SubprocessError::new(format!(
                    "spacedeck did not answer within {:?} (its timeout plus a {:?} grace) and \
                     was killed; stderr: {}",
                    deadline.unwrap_or_default(),
                    self.deadline_grace,
                    capped::tail_message(&stderr, STDERR_IN_MESSAGE_LIMIT)
                ))),
            )),
            Wait::Exited { stdout, .. } if stdout.len() > self.envelope_limit => {
                Err(failed(Error::objective(SubprocessError::new(format!(
                    "spacedeck's answer is longer than the {}-byte envelope bound, so only its \
                     tail was kept and it cannot be read",
                    self.envelope_limit
                )))))
            }
            Wait::Exited { stdout, stderr, .. } => Ok((stdout, stderr)),
        }
    }
}

/// The one host row that answers a trial, read from spacedeck's `--json`
/// answer.
///
/// # Errors
///
/// A trial failure when the answer is not spacedeck's JSON, holds no single
/// host row, or reports a host where the payload never ran.
fn read_row(stdout: &[u8], stderr: &[u8]) -> Result<RunResult> {
    let envelope: RunEnvelope = serde_json::from_slice(stdout).map_err(|err| {
        Error::objective(SubprocessError::new(format!(
            "spacedeck returned invalid JSON: {err}; stderr: {}",
            capped::tail_message(stderr, STDERR_IN_MESSAGE_LIMIT)
        )))
    })?;
    let row = envelope.into_single_result()?;
    if row.status != "ok" && row.exit.is_none() {
        return Err(Error::objective(SubprocessError::new(format!(
            "spacedeck could not run the trial: {}",
            capped::tail_message(
                row.error.as_deref().unwrap_or(&row.status).as_bytes(),
                STDERR_IN_MESSAGE_LIMIT
            )
        ))));
    }
    Ok(row)
}

/// The trial's result as the payload's exit and output give it, before any
/// checkpoint is recorded.
///
/// # Errors
///
/// [`Error::TrialPruned`] for the prune exit code, and a trial failure for a
/// zero exit without a readable objective, any other exit, or a row without
/// one.
fn interpret(row: &RunResult) -> Result<Outcome> {
    match row.exit {
        Some(0) => {
            let objective = result::parse_objective(row.stdout.as_bytes()).map_err(|err| {
                Error::objective(SubprocessError::new(format!(
                    "remote objective output was invalid: {err}; stderr: {}",
                    capped::tail_message(row.stderr.as_bytes(), STDERR_IN_MESSAGE_LIMIT)
                )))
            })?;
            Ok(Outcome::new(objective))
        }
        Some(code) if code == super::PRUNE_EXIT_CODE => Err(Error::TrialPruned),
        Some(code) => Err(Error::objective(SubprocessError::new(format!(
            "remote objective exited with {code}: {}",
            capped::tail_message(row.stderr.as_bytes(), STDERR_IN_MESSAGE_LIMIT)
        )))),
        None => Err(Error::objective(SubprocessError::new(format!(
            "spacedeck result omitted payload exit status: {}",
            capped::tail_message(
                row.error.as_deref().unwrap_or(&row.status).as_bytes(),
                STDERR_IN_MESSAGE_LIMIT
            )
        )))),
    }
}

impl Objective for SpacedeckExecutor {
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        self.evaluate_trial(ctx)
    }
}

/// `timeout` in whole milliseconds, rounded up: spacedeck parses integer
/// durations only and reads `0ms` as no bound, so only a zero timeout may
/// become zero.
fn remote_timeout_millis(timeout: Duration) -> u128 {
    timeout.as_nanos().div_ceil(1_000_000)
}

/// spacedeck refuses an `--env` name it could not `export`, which would
/// fail every trial; the process executor keeps its wider names.
fn refuse_unexportable_names(schema: &SpaceSchema) -> Result<()> {
    for name in schema.names() {
        let key = format!("{DEFAULT_PARAM_PREFIX}{name}");
        if !is_portable_env_name(&key) {
            return Err(Error::InvalidSpace(format!(
                "parameter `{name}` cannot be exported through spacedeck: `{key}` is not \
                 an environment name spacedeck accepts (`[A-Za-z_][A-Za-z0-9_]*`)"
            )));
        }
    }
    Ok(())
}

/// Whether spacedeck accepts `name` for `--env`: what POSIX calls a name, an
/// initial ASCII letter or underscore followed by ASCII letters, digits and
/// underscores.
fn is_portable_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// `timeout` rounded up to whole milliseconds, the bound spacedeck enforces
/// for it (see [`remote_timeout_millis`]); saturates at [`Duration::MAX`].
fn whole_millis_up(timeout: Duration) -> Duration {
    match timeout.subsec_nanos() % 1_000_000 {
        0 => timeout,
        part => timeout.saturating_add(Duration::from_nanos(u64::from(1_000_000 - part))),
    }
}

/// Unix only: the fake `spacedeck` is a `/bin/sh` script made executable
/// through `std::os::unix` permissions.
#[cfg(all(test, unix))]
#[expect(clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{SpacedeckExecutor, SpacedeckPick, SpacedeckPrefer};
    use crate::error::Error;
    use crate::exec::CommandTemplate;
    use crate::space::{Distribution, ParamSpec, SpaceSchema};
    use crate::study::{Budget, Study, StudyConfig};
    use crate::trial::{FrozenTrial, TrialState};
    use std::time::Duration;

    fn schema() -> SpaceSchema {
        SpaceSchema::try_new([ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_float(0.01, 0.1).unwrap(),
        )
        .unwrap()])
        .unwrap()
    }

    /// Runs one trial against a fake `spacedeck` whose shell `body` checks its
    /// argv and environment, then prints `envelope` as its `--json` answer
    /// and exits with spacedeck's aggregate `exit`, which the adapter ignores.
    fn run_one(name: &str, body: &str, envelope: &str, exit: i32) -> FrozenTrial {
        run_one_with(name, body, envelope, exit, |executor| executor)
    }

    /// [`run_one`], with `configure` applied to the executor first.
    fn run_one_with(
        name: &str,
        body: &str,
        envelope: &str,
        exit: i32,
        configure: impl FnOnce(SpacedeckExecutor) -> SpacedeckExecutor,
    ) -> FrozenTrial {
        let root = crate::test_support::TempDir::new(&format!("spacedeck-executor-{name}"));
        let answer = root.join("envelope.json");
        std::fs::write(&answer, envelope).unwrap();
        let cli = root.join("spacedeck");
        // A child writes the script, not this process: a writable descriptor
        // held here is inherited by any child another test spawns meanwhile,
        // and executing the script while that child lives fails with
        // ETXTBSY ("Text file busy").
        let written = std::process::Command::new("/bin/sh")
            .args([
                "-c",
                "printf '%s' \"$2\" > \"$1\" && chmod 755 \"$1\"",
                "sh",
            ])
            .arg(&cli)
            .arg(format!(
                "#!/bin/sh\n{body}\ncat '{}'\nexit {exit}\n",
                answer.to_str().unwrap()
            ))
            .status()
            .unwrap();
        assert!(written.success(), "writing the fake spacedeck: {written}");

        let schema = schema();
        let executor = configure(
            SpacedeckExecutor::try_new(
                &schema,
                "@test",
                CommandTemplate::try_new("trainer", ["--lr={lr}"]).unwrap(),
            )
            .unwrap()
            .cli_path(cli.to_str().unwrap())
            .timeout(Duration::from_millis(1500)),
        );
        let study = Study::builder()
            .budget(Budget::new_with_trials(1))
            .create(
                StudyConfig::new(format!("spacedeck-objective-{name}"))
                    .with_seed(7)
                    .with_space(schema),
            )
            .unwrap();
        executor.run(&study).unwrap();
        study.view().unwrap().all().next().unwrap().clone()
    }

    fn ok_row(rest: &str) -> String {
        format!(
            r#"{{"schema":"spacedeck/v1","results":[{{"host":"a","status":{rest},"duration_ms":1}}]}}"#
        )
    }

    #[test]
    fn fake_spacedeck_run_maps_remote_stdout_to_the_trial_value() {
        let checks = "[ \"$1\" = --json ] || exit 8\n\
            [ \"$2\" = run ] || exit 9\n\
            [ -n \"$ATUNE_PARAM_lr\" ] || exit 10\n\
            [ -n \"$ATUNE_SEED\" ] || exit 11\n\
            [ -n \"$ATUNE_TRIAL\" ] || exit 12\n\
            [ -n \"$ATUNE_TRIAL_WORKER\" ] || exit 13\n\
            [ -n \"$ATUNE_TRIAL_EPOCH\" ] || exit 14\n\
            [ -n \"$ATUNE_STUDY\" ] || exit 15\n\
            case \" $* \" in *\" --on @test \"*) ;; *) exit 16 ;; esac\n\
            case \" $* \" in *\" -- trainer --lr=\"*) ;; *) exit 17 ;; esac\n\
            case \" $* \" in *\" --timeout 1500ms \"*) ;; *) exit 18 ;; esac\n\
            case \" $* \" in *\" --env ATUNE_PARAM_lr \"*) ;; *) exit 19 ;; esac\n\
            case \" $* \" in *\" --pick \"*) exit 20 ;; *) ;; esac";
        let trial = run_one(
            "ok",
            checks,
            &ok_row(r#""ok","exit":0,"stdout":"loss 9\n1.25\n""#),
            0,
        );
        assert_eq!(trial.state, TrialState::Complete);
        assert_eq!(trial.values.as_deref(), Some(&[1.25][..]));
    }

    /// a pick passes spacedeck's `run --pick` flags after the unchanged
    /// `--on` set, each value joined to its flag, before the timeout and the
    /// forwarded environment.
    #[test]
    fn a_pick_runs_the_trial_on_one_host_spacedeck_chooses() {
        let checks = "case \" $* \" in *\" --on @test --pick \
            --window=Europe/Luxembourg,22:00,06:00 --min-disk-avail=500G \
            --unattended-idle-hours=2 --prefer=most-disk --timeout 1500ms \"*) ;; \
            *) exit 21 ;; esac\n\
            case \" $* \" in *\" -- trainer --lr=\"*) ;; *) exit 22 ;; esac";
        let envelope = r#"{"schema":"spacedeck/v1","placement":{"chosen":"b","excluded":[{"host":"a","reason":"free disk 1G is below 500G"}]},"results":[{"host":"b","status":"ok","exit":0,"stdout":"0.75\n","duration_ms":1}]}"#;
        let trial = run_one_with("pick", checks, envelope, 0, |executor| {
            executor
                .pick(
                    SpacedeckPick::new()
                        .window("Europe/Luxembourg,22:00,06:00")
                        .min_disk_avail("500G")
                        .unattended_idle_hours(2)
                        .prefer(SpacedeckPrefer::MostDisk),
                )
                .unwrap()
        });
        assert_eq!(trial.state, TrialState::Complete, "{:?}", trial.error);
        assert_eq!(trial.values.as_deref(), Some(&[0.75][..]));

        let bare =
            "case \" $* \" in *\" --on @test --pick --timeout 1500ms \"*) ;; *) exit 23 ;; esac";
        let trial = run_one_with(
            "pick-bare",
            bare,
            &ok_row(r#""ok","exit":0,"stdout":"1\n""#),
            0,
            |executor| executor.pick(SpacedeckPick::new()).unwrap(),
        );
        assert_eq!(trial.state, TrialState::Complete, "{:?}", trial.error);
    }

    /// A pick that admits no host is spacedeck's `no_eligible_host` refusal,
    /// which fails the trial with the reason.
    #[test]
    fn a_pick_that_admits_no_host_fails_the_trial() {
        let refusal = r#"{"schema":"spacedeck/v1","ok":false,"code":"no_eligible_host","error":"no host in the set is eligible","excluded":[{"host":"a","reason":"outside the placement window: closed"}]}"#;
        let trial = run_one_with("pick-refused", "", refusal, 2, |executor| {
            executor
                .pick(SpacedeckPick::new().window("UTC,02:00,03:00"))
                .unwrap()
        });
        assert_eq!(trial.state, TrialState::Failed);
        let error = trial.error.as_deref().unwrap_or_default();
        assert!(
            error.contains("refused the run (no_eligible_host): no host in the set is eligible"),
            "{error}"
        );
    }

    #[test]
    fn a_pick_refuses_an_empty_or_nul_value() {
        let executor = || {
            SpacedeckExecutor::try_new(
                &schema(),
                "@test",
                CommandTemplate::try_new("trainer", ["--lr={lr}"]).unwrap(),
            )
            .unwrap()
        };
        for pick in [
            SpacedeckPick::new().window(" "),
            SpacedeckPick::new().window("UTC,22:00\0,06:00"),
            SpacedeckPick::new().min_disk_avail(""),
        ] {
            assert!(
                matches!(executor().pick(pick.clone()), Err(Error::InvalidSpace(_))),
                "{pick:?}"
            );
        }
    }

    /// spacedeck refuses an `--env` name that is not
    /// `^[A-Za-z_][A-Za-z0-9_]*$`, and the name it checks is the exported
    /// key `ATUNE_PARAM_<name>`, so the constructor refuses what would fail
    /// every trial and accepts what spacedeck exports (`1lr` included).
    #[test]
    fn a_parameter_spacedeck_cannot_export_is_refused_at_construction() {
        let try_new = |name: &str| {
            let schema = SpaceSchema::try_new([ParamSpec::try_new(
                name,
                Distribution::try_new_with_float(0.01, 0.1).unwrap(),
            )
            .unwrap()])
            .unwrap();
            SpacedeckExecutor::try_new(
                &schema,
                "@test",
                CommandTemplate::try_new("trainer", [format!("--x={{{name}}}")]).unwrap(),
            )
        };
        for name in ["opt.lr", "lr-max", "lr max", "lr\u{e9}"] {
            match try_new(name) {
                Err(Error::InvalidSpace(message)) => assert!(
                    message.contains(&format!("`{name}`")),
                    "{name}: the error names the parameter: {message}"
                ),
                other => panic!("{name}: expected InvalidSpace, got {other:?}"),
            }
        }
        for name in ["lr", "lr_max", "_lr", "1lr", "LR2"] {
            try_new(name).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }

    #[test]
    fn a_blank_target_or_an_undeclared_placeholder_is_refused_at_construction() {
        let schema = SpaceSchema::try_new([ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_float(0.01, 0.1).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let template = |arg: &str| CommandTemplate::try_new("trainer", [arg]).unwrap();
        for target in ["", "  ", "@a\0b"] {
            assert!(
                matches!(
                    SpacedeckExecutor::try_new(&schema, target, template("--x={lr}")),
                    Err(Error::InvalidSpace(message)) if message.contains("target selector")
                ),
                "{target:?}"
            );
        }
        assert!(matches!(
            SpacedeckExecutor::try_new(&schema, "@test", template("--x={momentum}")),
            Err(Error::InvalidSpace(message)) if message.contains("`{momentum}`")
        ));
        SpacedeckExecutor::try_new(&schema, "@test", template("--x={lr}")).unwrap();
    }

    #[test]
    fn the_payload_prune_exit_prunes_the_trial() {
        let trial = run_one("prune", "", &ok_row(r#""failed","exit":42"#), 3);
        assert_eq!(trial.state, TrialState::Pruned);
    }

    #[test]
    fn every_unusable_answer_fails_the_trial() {
        for (name, envelope) in [
            ("exit", ok_row(r#""failed","exit":3,"stderr":"boom""#)),
            ("unreachable", ok_row(r#""unreachable","error":"no route""#)),
            (
                "truncated",
                r#"{"schema":"spacedeck/v1","output_truncated":true,"results":[{"host":"a","status":"ok","exit":0,"stdout":"1.0\n","duration_ms":1}]}"#.to_owned(),
            ),
            (
                "two-hosts",
                r#"{"schema":"spacedeck/v1","results":[{"host":"a","status":"ok","exit":0,"stdout":"1\n","duration_ms":1},{"host":"b","status":"ok","exit":0,"stdout":"2\n","duration_ms":1}]}"#.to_owned(),
            ),
            (
                "schema",
                r#"{"schema":"spacedeck/v2","results":[{"host":"a","status":"ok","exit":0,"stdout":"1\n","duration_ms":1}]}"#.to_owned(),
            ),
            ("not-json", "spacedeck: usage".to_owned()),
        ] {
            let trial = run_one(name, "", &envelope, 3);
            assert_eq!(trial.state, TrialState::Failed, "{name}");
        }
    }

    /// a failing payload's stderr and spacedeck's per-host error text
    /// reach the trial's error as their tail, within the same bound as the
    /// CLI's own stderr, never whole (spacedeck keeps up to 8 MiB per stream).
    #[test]
    fn remote_failure_text_is_cut_to_its_tail() {
        let text = format!("HEAD{}TAIL", "x".repeat(64 * 1024));
        for (name, status) in [
            (
                "stderr-exit",
                format!(r#""failed","exit":3,"stderr":"{text}""#),
            ),
            (
                "stderr-invalid",
                format!(r#""ok","exit":0,"stdout":"no number","stderr":"{text}""#),
            ),
            (
                "error-unreachable",
                format!(r#""unreachable","error":"{text}""#),
            ),
            ("error-no-exit", format!(r#""ok","error":"{text}""#)),
        ] {
            let trial = run_one(name, "", &ok_row(&status), 3);
            assert_eq!(trial.state, TrialState::Failed, "{name}");
            let error = trial.error.as_deref().unwrap_or_default();
            assert!(error.ends_with("TAIL"), "{name}: {error}");
            assert!(!error.contains("HEAD"), "{name}");
            assert!(
                error.chars().count() < super::STDERR_IN_MESSAGE_LIMIT + 200,
                "{name}: {} chars",
                error.chars().count()
            );
        }
    }

    /// An answer longer than the envelope bound has been cut to its tail,
    /// so it fails the trial with that reason; one that fills the bound
    /// exactly is read.
    #[test]
    fn an_answer_longer_than_the_envelope_bound_fails_the_trial() {
        let envelope = ok_row(r#""ok","exit":0,"stdout":"1.25\n""#);
        let bound = envelope.len();
        let fits = run_one_with("bound-fits", "", &envelope, 0, |mut executor| {
            executor.envelope_limit = bound;
            executor
        });
        assert_eq!(fits.state, TrialState::Complete);
        assert_eq!(fits.values.as_deref(), Some(&[1.25][..]));

        let cut = run_one_with("bound-cut", "", &envelope, 0, |mut executor| {
            executor.envelope_limit = bound - 1;
            executor
        });
        assert_eq!(cut.state, TrialState::Failed);
        let error = cut.error.as_deref().unwrap_or_default();
        assert!(error.contains("envelope bound"), "{error}");
    }

    /// A spacedeck that never answers is killed at the local deadline,
    /// its timeout plus the grace (zero here, so the test does not wait out
    /// the real one), instead of hanging the trial. Had it not been killed,
    /// it would have printed a valid answer after 30 s and completed.
    #[test]
    fn a_hung_spacedeck_is_killed_at_the_local_deadline() {
        let trial = run_one_with(
            "hung",
            "sleep 30",
            &ok_row(r#""ok","exit":0,"stdout":"1.25\n""#),
            0,
            |mut executor| {
                executor.deadline_grace = Duration::ZERO;
                executor
            },
        );
        assert_eq!(trial.state, TrialState::Failed);
        let error = trial.error.as_deref().unwrap_or_default();
        assert!(error.contains("did not answer within"), "{error}");
    }

    /// A scoped subscriber keeping the outcome of every `subprocess_outcome`
    /// measurement.
    struct Outcomes(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl tracing::Subscriber for Outcomes {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == crate::telemetry::METRICS_TARGET
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut fields = MetricFields::default();
            event.record(&mut fields);
            if fields.metric == "subprocess_outcome" {
                self.0.lock().unwrap().push(fields.outcome);
            }
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// The two label fields of one measurement.
    #[derive(Default)]
    struct MetricFields {
        metric: String,
        outcome: String,
    }

    impl tracing::field::Visit for MetricFields {
        fn record_debug(&mut self, _field: &tracing::field::Field, _value: &dyn std::fmt::Debug) {}

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            match field.name() {
                "metric" => value.clone_into(&mut self.metric),
                "outcome" => value.clone_into(&mut self.outcome),
                _ => {}
            }
        }
    }

    /// Raises the process-global `tracing` gates once so a scoped subscriber
    /// is consulted at all; see `study::handle`'s `open_the_global_gates`
    /// for the measured reason.
    fn open_the_global_gates() {
        struct Permissive;
        impl tracing::Subscriber for Permissive {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, _event: &tracing::Event<'_>) {}
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            // Err means another test set one first, which is just as good.
            let _ = tracing::subscriber::set_global_default(Permissive);
        });
    }

    /// [`run_one_with`], also returning the outcome of each
    /// `subprocess_outcome` measurement the trial emitted. The study runs
    /// sequentially, so its objective runs on this thread, inside the scope.
    fn measured(
        name: &str,
        body: &str,
        envelope: &str,
        configure: impl FnOnce(SpacedeckExecutor) -> SpacedeckExecutor,
    ) -> (FrozenTrial, Vec<String>) {
        open_the_global_gates();
        let outcomes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let trial =
            tracing::subscriber::with_default(Outcomes(std::sync::Arc::clone(&outcomes)), || {
                run_one_with(name, body, envelope, 0, configure)
            });
        let outcomes = outcomes.lock().unwrap().clone();
        (trial, outcomes)
    }

    /// each way a trial can end is measured as the process executor
    /// measures the same end of a child (`tests/exec_subprocess.rs`,
    /// `every_way_a_child_can_end_is_one_honest_subprocess_measurement`): a
    /// prune is the protocol working, a zero exit without a readable
    /// objective is a program that does not implement it, and a spacedeck
    /// killed at the local deadline is work given up. A remote timeout
    /// arrives as an `unreachable` row without an exit, which the envelope
    /// cannot tell apart from a host that was never reached, so it stays
    /// `failed`.
    #[test]
    fn every_way_a_trial_can_end_is_measured_as_the_process_executor_measures_it() {
        let pruned = format!(r#""failed","exit":{}"#, crate::exec::PRUNE_EXIT_CODE);
        for (name, status, state, outcome) in [
            (
                "clean",
                r#""ok","exit":0,"stdout":"0.5\n""#,
                TrialState::Complete,
                "ok",
            ),
            (
                "failed",
                r#""failed","exit":3"#,
                TrialState::Failed,
                "failed",
            ),
            ("pruned", pruned.as_str(), TrialState::Pruned, "ok"),
            (
                "unreadable",
                r#""ok","exit":0,"stdout":"hello\n""#,
                TrialState::Failed,
                "unsupported",
            ),
            (
                "unreachable",
                r#""unreachable","error":"timed out""#,
                TrialState::Failed,
                "failed",
            ),
        ] {
            let (trial, outcomes) =
                measured(&format!("metric-{name}"), "", &ok_row(status), |executor| {
                    executor
                });
            assert_eq!(trial.state, state, "{name}");
            assert_eq!(outcomes, [outcome], "{name}: one measurement");
        }

        let (trial, outcomes) = measured(
            "metric-hung",
            "sleep 30",
            &ok_row(r#""ok","exit":0,"stdout":"1.25\n""#),
            |mut executor| {
                executor.deadline_grace = Duration::ZERO;
                executor.timeout(Duration::from_millis(50))
            },
        );
        assert_eq!(trial.state, TrialState::Failed);
        assert_eq!(outcomes, ["lost"], "hung: one measurement");
    }

    /// A timeout reaches spacedeck in whole milliseconds rounded up, so only a
    /// zero one is spacedeck's "no bound".
    #[test]
    fn the_remote_timeout_rounds_up_to_whole_milliseconds() {
        assert_eq!(super::remote_timeout_millis(Duration::ZERO), 0);
        assert_eq!(super::remote_timeout_millis(Duration::from_nanos(1)), 1);
        assert_eq!(super::remote_timeout_millis(Duration::from_micros(500)), 1);
        assert_eq!(
            super::remote_timeout_millis(Duration::from_millis(1500)),
            1500
        );
        assert_eq!(
            super::remote_timeout_millis(Duration::from_micros(1_500_001)),
            1501
        );
    }

    /// The local deadline starts from the timeout spacedeck enforces, rounded
    /// up to whole milliseconds, so even without a grace the CLI is never
    /// killed before spacedeck's own timeout.
    #[test]
    fn the_local_deadline_uses_the_rounded_remote_timeout() {
        let mut executor = SpacedeckExecutor::try_new(
            &schema(),
            "@test",
            CommandTemplate::try_new("trainer", ["--lr={lr}"]).unwrap(),
        )
        .unwrap()
        .timeout(Duration::from_micros(1500));
        executor.deadline_grace = Duration::ZERO;
        assert_eq!(executor.local_deadline(), Some(Duration::from_millis(2)));
        let max = executor.timeout(Duration::MAX);
        assert_eq!(max.local_deadline(), Some(Duration::MAX));
        assert_eq!(
            super::whole_millis_up(Duration::from_nanos(1)),
            Duration::from_millis(1)
        );
        assert_eq!(
            super::whole_millis_up(Duration::from_millis(3)),
            Duration::from_millis(3)
        );
    }

    /// The local deadline follows spacedeck's own timeout semantics: none
    /// without a timeout, none for a zero one (spacedeck's "no bound"), and the
    /// timeout plus the grace otherwise.
    #[test]
    fn the_local_deadline_follows_the_remote_timeout() {
        let executor = SpacedeckExecutor::try_new(
            &schema(),
            "@test",
            CommandTemplate::try_new("trainer", ["--lr={lr}"]).unwrap(),
        )
        .unwrap();
        assert_eq!(executor.local_deadline(), None);
        let unbounded = executor.clone().timeout(Duration::ZERO);
        assert_eq!(unbounded.local_deadline(), None);
        let bounded = executor.timeout(Duration::from_millis(1500));
        assert_eq!(
            bounded.local_deadline(),
            Some(Duration::from_millis(1500) + super::SPACEDECK_DEADLINE_GRACE)
        );
    }

    /// The run envelope against spacedeck itself, not a hand-written answer: each
    /// case in the fixture is real `spacedeck --json run` stdout, recorded with
    /// the spacedeck commit and host the fixture names, and maps to the trial
    /// state recorded beside it. A spacedeck release that changes the
    /// envelope is re-recorded there (one fixture per schema version).
    #[test]
    fn recorded_spacedeck_envelopes_map_to_their_trial_states() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/spacedeck-run-v1.json"))
                .unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 5);
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let exit = i32::try_from(case["exit"].as_i64().unwrap()).unwrap();
            let stdout = case["stdout"].as_str().unwrap();
            let trial = run_one(&format!("recorded-{name}"), "", stdout, exit);
            assert_eq!(
                format!("{:?}", trial.state),
                case["trial"].as_str().unwrap(),
                "{name}"
            );
            let error = trial.error.as_deref().unwrap_or_default();
            match name {
                "ok" => assert_eq!(trial.values.as_deref(), Some(&[0.5][..])),
                "failed" => assert!(error.contains("exited with 3: boom"), "{error}"),
                "timeout" => assert!(error.contains("exceeded its 500 ms timeout"), "{error}"),
                "unknown-host" => {
                    assert!(error.contains("refused the run (unknown_host)"), "{error}");
                }
                _ => {}
            }
        }
    }

    /// The run envelope against spacedeck's own fixtures: `spacedeck-run-envelope-v1.json`
    /// and `spacedeck-run-envelope-v1-truncated.json` are byte copies of
    /// `crates/spacedeck_core/tests/fixtures/run_envelope_v1.json` and
    /// `run_envelope_v1_truncated.json` at spacedeck commit
    /// `b427516a978d0db8733e74cabd4753b7994b3c51`, pinned here by SHA-256.
    /// Under this adapter's single-result contract the producer's multi-host
    /// answer and its truncated answer are refused, and each of the
    /// multi-host answer's results, alone in an otherwise unchanged envelope,
    /// is accepted with its fields intact. This does not establish handling of
    /// envelopes the producer does not emit.
    #[test]
    fn spacedeck_producer_envelopes_meet_the_single_result_contract() {
        use sha2::{Digest, Sha256};

        const LOSSLESS: &[u8] =
            include_bytes!("../../tests/fixtures/spacedeck-run-envelope-v1.json");
        const TRUNCATED: &[u8] =
            include_bytes!("../../tests/fixtures/spacedeck-run-envelope-v1-truncated.json");
        let sha256 = |bytes: &[u8]| {
            Sha256::digest(bytes)
                .iter()
                .fold(String::new(), |mut hex, byte| {
                    use std::fmt::Write as _;
                    let _ = write!(hex, "{byte:02x}");
                    hex
                })
        };
        assert_eq!(
            sha256(LOSSLESS),
            "6c7004fcc6c3bce96f31b1ad2f191520d74764596002a897102e61b4312bd26c"
        );
        assert_eq!(
            sha256(TRUNCATED),
            "00ce3314611daefa767e338c06fcccd7f072e04ca6d0976cc652ad04ca0222f1"
        );

        let lossless: super::RunEnvelope = serde_json::from_slice(LOSSLESS).unwrap();
        let error = lossless.into_single_result().unwrap_err().to_string();
        assert!(
            error.contains("spacedeck returned 3 host results; exactly one is required"),
            "{error}"
        );
        let truncated: super::RunEnvelope = serde_json::from_slice(TRUNCATED).unwrap();
        let error = truncated.into_single_result().unwrap_err().to_string();
        assert!(
            error.contains("spacedeck truncated the trial's output"),
            "{error}"
        );

        let mut envelope: serde_json::Value = serde_json::from_slice(LOSSLESS).unwrap();
        let results = envelope["results"].as_array().unwrap().clone();
        assert_eq!(results.len(), 3);
        for expected in results {
            let host = expected["host"].as_str().unwrap().to_owned();
            envelope["results"] = serde_json::Value::Array(vec![expected.clone()]);
            let single: super::RunEnvelope = serde_json::from_value(envelope.clone()).unwrap();
            let result = single
                .into_single_result()
                .unwrap_or_else(|error| panic!("{host}: {error}"));
            assert_eq!(
                result.status,
                expected["status"].as_str().unwrap(),
                "{host}"
            );
            assert_eq!(
                result.exit,
                expected["exit"]
                    .as_i64()
                    .map(|exit| i32::try_from(exit).unwrap()),
                "{host}"
            );
            assert_eq!(
                result.stdout,
                expected["stdout"].as_str().unwrap_or_default(),
                "{host}"
            );
            assert_eq!(
                result.stderr,
                expected["stderr"].as_str().unwrap_or_default(),
                "{host}"
            );
            assert_eq!(
                result.error.as_deref(),
                expected["error"].as_str(),
                "{host}"
            );
        }
    }
}
