//! Execute one objective trial through spacedeck's machine-readable `run` CLI.
//!
//! The adapter relies on the stable argv, environment passthrough, per-host
//! exit, and captured output fields of spacedeck's CLI. It does not parse the
//! spacedeck process exit as the payload exit: spacedeck has its own aggregate
//! exit-code namespace.

use super::result::{parse_checkpoint, parse_objective};
use super::template::render_value;
use super::{CommandTemplate, ENV_SPACEDECK_CLI, SubprocessError, set_spacedeck_child_identity};
use crate::error::{Error, Result};
use crate::objective::{Objective, Outcome, TrialCtx};
use crate::space::SpaceSchema;
use crate::study::Study;
use crate::telemetry::{Metric, OperationId, Outcome as Measured, record};
use serde::Deserialize;
use std::process::Command;
use std::time::{Duration, Instant};

const DEFAULT_SPACEDECK_CLI: &str = "spacedeck";

/// The only `--json` envelope schema this adapter reads.
const SPACEDECK_SCHEMA: &str = "spacedeck/v1";

#[derive(Debug, Deserialize)]
struct RunEnvelope {
    schema: String,
    results: Vec<RunResult>,
    #[serde(default)]
    output_truncated: bool,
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
            Some("ATUNE_PARAM_"),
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
        })
    }

    /// Overrides the spacedeck executable path.
    #[must_use]
    pub fn cli_path(mut self, path: &str) -> Self {
        path.clone_into(&mut self.cli);
        self
    }

    /// Applies a remote per-host timeout through spacedeck's `--timeout`, in
    /// whole milliseconds (spacedeck parses integer durations only).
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
                .arg(format!("{}ms", timeout.as_millis()));
        }
        let identity = set_spacedeck_child_identity(&mut command, ctx)?;
        for key in identity {
            command.arg("--env").arg(key);
        }
        for (name, value) in &values {
            let key = format!("ATUNE_PARAM_{name}");
            command.env(&key, value).arg("--env").arg(key);
        }
        let args = self.template.substitute(&values)?;
        command.arg("--").arg(self.template.program()).args(args);
        let output = command.output().map_err(|err| {
            Error::objective(SubprocessError::new(format!(
                "could not spawn `{}`: {err}",
                self.cli
            )))
        })?;
        let envelope: RunEnvelope = serde_json::from_slice(&output.stdout).map_err(|err| {
            Error::objective(SubprocessError::new(format!(
                "spacedeck returned invalid JSON: {err}; stderr: {}",
                String::from_utf8_lossy(&output.stderr)
            )))
        })?;
        if envelope.schema != SPACEDECK_SCHEMA {
            return Err(Error::objective(SubprocessError::new(format!(
                "spacedeck answered with schema `{}`; this adapter reads `{SPACEDECK_SCHEMA}`",
                envelope.schema
            ))));
        }
        // A shortened result can end mid-output, so its last line is not the
        // objective line the payload printed.
        if envelope.output_truncated {
            return Err(Error::objective(SubprocessError::new(
                "spacedeck truncated the trial's output; the objective line is unreliable"
                    .to_owned(),
            )));
        }
        if envelope.results.len() != 1 {
            return Err(Error::objective(SubprocessError::new(format!(
                "spacedeck returned {} host results; exactly one is required",
                envelope.results.len()
            ))));
        }
        let Some(result) = envelope.results.into_iter().next() else {
            return Err(Error::objective(SubprocessError::new(
                "spacedeck returned no host result".to_owned(),
            )));
        };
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
}

impl Objective for SpacedeckExecutor {
    fn evaluate(&self, ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
        self.evaluate_trial(ctx)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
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
    /// argv and environment, then prints `envelope` as its `--json` answer.
    fn run_one(name: &str, body: &str, envelope: &str) -> FrozenTrial {
        let root = std::env::temp_dir().join(format!(
            "atune-spacedeck-executor-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let cli = root.join("spacedeck");
        std::fs::write(
            &cli,
            format!("#!/bin/sh\n{body}\nprintf '%s\\n' '{envelope}'\n"),
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();

        let schema = schema();
        let executor = SpacedeckExecutor::new(
            &schema,
            "@test",
            CommandTemplate::new("trainer", ["--lr={lr}"]).unwrap(),
        )
        .unwrap()
        .cli_path(cli.to_str().unwrap())
        .timeout(Duration::from_millis(1500));
        let study = Study::builder()
            .budget(Budget::trials(1))
            .create(
                StudyConfig::new(format!("spacedeck-objective-{name}"))
                    .with_seed(7)
                    .with_space(schema),
            )
            .unwrap();
        executor.run(&study).unwrap();
        let trial = study.view().unwrap().all().next().unwrap().clone();
        std::fs::remove_dir_all(root).unwrap();
        trial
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
        );
        assert_eq!(trial.state, TrialState::Complete);
        assert_eq!(trial.values.as_deref(), Some(&[1.25][..]));
    }

    #[test]
    fn the_payload_prune_exit_prunes_the_trial() {
        let trial = run_one("prune", "", &ok_row(r#""failed","exit":42"#));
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
            let trial = run_one(name, "", &envelope);
            assert_eq!(trial.state, TrialState::Failed, "{name}");
        }
    }
}
