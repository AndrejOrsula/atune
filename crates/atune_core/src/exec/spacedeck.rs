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

use super::process::{self, Wait};
use super::result::{parse_checkpoint, parse_objective};
use super::template::render_value;
use super::{
    CommandTemplate, DEFAULT_PARAM_PREFIX, ENV_SPACEDECK_CLI, STDERR_IN_MESSAGE_LIMIT,
    SubprocessError, set_child_env, tail_message,
};
use crate::error::{Error, Result};
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::space::SpaceSchema;
use crate::study::Study;
use crate::telemetry::{Metric, OperationId, Outcome as Measured, record};
use serde::Deserialize;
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

/// How much longer than its `--timeout` spacedeck may take before the adapter
/// kills it.
///
/// spacedeck's own timeout should fire first, so the trial is reported in its
/// envelope; this local deadline only bounds a CLI that hangs. The margin
/// covers a cold connection's dial and key exchange, which spacedeck bounds at
/// 25 s by default and twice that through a `ProxyJump`, plus its kill grace.
const SPACEDECK_DEADLINE_GRACE: Duration = Duration::from_secs(60);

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
    /// Returns [`Error::InvalidSpace`] when the target is empty or a command
    /// placeholder is absent from `schema`.
    pub fn new(schema: &SpaceSchema, target: &str, template: CommandTemplate) -> Result<Self> {
        let target = target.to_owned();
        if target.trim().is_empty() || target.contains('\0') {
            return Err(Error::InvalidSpace(
                "spacedeck target selector must be non-empty and contain no NUL".to_owned(),
            ));
        }
        super::validate_param_exports(
            &schema.names().map(str::to_owned).collect::<Vec<_>>(),
            Some(DEFAULT_PARAM_PREFIX),
        )?;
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
    /// indefinitely.
    #[must_use]
    pub const fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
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

    fn evaluate_trial(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        let started = Instant::now();
        let result = self.dispatch(ctx);
        let measured = if result.is_ok() {
            Measured::Ok
        } else {
            Measured::Failed
        };
        record(
            Metric::SubprocessOutcome,
            measured,
            super::elapsed_millis(started),
            OperationId::NONE,
        );
        result
    }

    fn dispatch(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        let mut values = std::collections::BTreeMap::new();
        for name in &self.names {
            let value = ctx.suggest_declared(name)?;
            let distribution = ctx
                .distribution(name)
                .ok_or_else(|| Error::UnknownParam(name.clone()))?;
            values.insert(name.clone(), render_value(name, distribution, value)?);
        }
        let mut command = Command::new(&self.cli);
        command
            .arg("--json")
            .arg("run")
            .arg("--on")
            .arg(&self.target);
        if let Some(timeout) = self.timeout {
            command
                .arg("--timeout")
                .arg(format!("{}ms", remote_timeout_millis(timeout)));
        }
        // spacedeck forwards only the variables its `--env` names, so each one
        // the shared builder sets (the handshake, then every parameter) is
        // named.
        let forwarded = set_child_env(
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
        let (stdout, stderr) = self.run_cli(command)?;
        let envelope: RunEnvelope = serde_json::from_slice(&stdout).map_err(|err| {
            Error::objective(SubprocessError::new(format!(
                "spacedeck returned invalid JSON: {err}; stderr: {}",
                tail_message(&stderr, STDERR_IN_MESSAGE_LIMIT)
            )))
        })?;
        let result = envelope.into_single_result()?;
        if result.status != "ok" && result.exit.is_none() {
            return Err(Error::objective(SubprocessError::new(format!(
                "spacedeck could not run the trial: {}",
                result.error.unwrap_or(result.status)
            ))));
        }
        match result.exit {
            Some(0) => {
                let objective = parse_objective(result.stdout.as_bytes()).map_err(|err| {
                    Error::objective(SubprocessError::new(format!(
                        "remote objective output was invalid: {err}; stderr: {}",
                        result.stderr
                    )))
                })?;
                if let Some((step, reference)) = parse_checkpoint(result.stdout.as_bytes()) {
                    ctx.record_checkpoint(step, reference)?;
                }
                Ok(Outcome::new(objective))
            }
            Some(code) if code == super::PRUNE_EXIT_CODE => Err(Error::TrialPruned),
            Some(code) => Err(Error::objective(SubprocessError::new(format!(
                "remote objective exited with {code}: {}",
                result.stderr
            )))),
            None => Err(Error::objective(SubprocessError::new(format!(
                "spacedeck result omitted payload exit status: {}",
                result.error.unwrap_or(result.status)
            )))),
        }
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
    fn run_cli(&self, mut command: Command) -> Result<(Vec<u8>, Vec<u8>)> {
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        process::isolate_process_group(&mut command);
        let mut child = command.spawn().map_err(|err| {
            Error::objective(SubprocessError::new(format!(
                "could not spawn `{}`: {err}",
                self.cli
            )))
        })?;
        let deadline = self.local_deadline();
        // One byte past the bound is what tells a cut envelope from one that
        // fills it exactly.
        let cap = self.envelope_limit.saturating_add(1);
        let waited = process::wait_capped(&mut child, deadline, cap, true).map_err(|err| {
            Error::objective(SubprocessError::new(format!("spacedeck i/o: {err}")))
        })?;
        match waited {
            Wait::TimedOut { stderr } => Err(Error::objective(SubprocessError::new(format!(
                "spacedeck did not answer within {:?} (its timeout plus a {:?} grace) and \
                 was killed; stderr: {}",
                deadline.unwrap_or_default(),
                self.deadline_grace,
                tail_message(&stderr, STDERR_IN_MESSAGE_LIMIT)
            )))),
            Wait::Exited { stdout, .. } if stdout.len() > self.envelope_limit => {
                Err(Error::objective(SubprocessError::new(format!(
                    "spacedeck's answer is longer than the {}-byte envelope bound, so only its \
                     tail was kept and it cannot be read",
                    self.envelope_limit
                ))))
            }
            Wait::Exited { stdout, stderr, .. } => Ok((stdout, stderr)),
        }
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
    use super::SpacedeckExecutor;
    use crate::exec::CommandTemplate;
    use crate::space::{Distribution, ParamSpec, SpaceSchema};
    use crate::study::{Budget, Study, StudyConfig};
    use crate::trial::{FrozenTrial, TrialState};
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    fn schema() -> SpaceSchema {
        SpaceSchema::new([ParamSpec::new("lr", Distribution::float(0.01, 0.1).unwrap()).unwrap()])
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
        std::fs::write(
            &cli,
            format!(
                "#!/bin/sh\n{body}\ncat '{}'\nexit {exit}\n",
                answer.to_str().unwrap()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();

        let schema = schema();
        let executor = configure(
            SpacedeckExecutor::new(
                &schema,
                "@test",
                CommandTemplate::new("trainer", ["--lr={lr}"]).unwrap(),
            )
            .unwrap()
            .cli_path(cli.to_str().unwrap())
            .timeout(Duration::from_millis(1500)),
        );
        let study = Study::builder()
            .budget(Budget::trials(1))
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
            case \" $* \" in *\" --env ATUNE_PARAM_lr \"*) ;; *) exit 19 ;; esac";
        let trial = run_one(
            "ok",
            checks,
            &ok_row(r#""ok","exit":0,"stdout":"loss 9\n1.25\n""#),
            0,
        );
        assert_eq!(trial.state, TrialState::Complete);
        assert_eq!(trial.values.as_deref(), Some(&[1.25][..]));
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
        let mut executor = SpacedeckExecutor::new(
            &schema(),
            "@test",
            CommandTemplate::new("trainer", ["--lr={lr}"]).unwrap(),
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
        let executor = SpacedeckExecutor::new(
            &schema(),
            "@test",
            CommandTemplate::new("trainer", ["--lr={lr}"]).unwrap(),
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
}
