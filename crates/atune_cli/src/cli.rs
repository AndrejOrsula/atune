//! The command-line surface, as `clap` derive types.
//!
//! The five subcommands: `run` (the
//! headline one-shot tuner), the scripted `ask`/`tell` handshake, and the
//! `best`/`trials` porcelain. `export`/`import`/`serve`/`top`/`report` are
//! deliberately absent — they come in later releases and are not stubbed here.

use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

/// `atune` — tune any program through its flags, its environment, or a scripted
/// ask/tell loop. The study lives in one journal file; there is no daemon.
#[derive(Debug, Parser)]
#[command(name = "atune", version, about, long_about = None)]
pub(crate) struct Cli {
    /// The subcommand to run.
    #[command(subcommand)]
    pub(crate) command: Command,
}

/// The subcommands.
#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Tune a program: run N subprocess trials, substituting sampled parameters.
    Run(RunArgs),
    /// Sample one parameter and print its value (the scripted-handshake half).
    Ask(AskArgs),
    /// Record the objective for the current trial (`ATUNE_TRIAL` or a prior ask).
    Tell(TellArgs),
    /// Print the best trial of a study.
    Best(StudyQuery),
    /// List a study's trials.
    Trials(StudyQuery),
}

/// `atune run` — the one-shot subprocess tuner.
#[derive(Debug, clap::Args)]
pub(crate) struct RunArgs {
    /// The journal file the study lives in (created if it does not exist).
    #[arg(long, value_name = "PATH")]
    pub(crate) study: PathBuf,

    /// How many trials to run in total (counts the trials already in the study).
    #[arg(long, value_name = "N")]
    pub(crate) trials: u64,

    /// How many child processes to run at once.
    #[arg(long, default_value_t = 1, value_name = "K")]
    pub(crate) parallel: usize,

    /// A parameter to tune, written `name=<dsl-spec>` (repeatable).
    #[arg(long = "param", value_name = "NAME=SPEC")]
    pub(crate) param: Vec<String>,

    /// The study seed — only used when the study is first created.
    #[arg(long, default_value_t = 0)]
    pub(crate) seed: u64,

    /// Maximize the objective instead of minimizing it (first-create only).
    #[arg(long)]
    pub(crate) maximize: bool,

    /// Which sampler chooses the parameters.
    #[arg(long, default_value_t = SamplerKind::Tpe)]
    pub(crate) sampler: SamplerKind,

    /// Re-run a failed configuration up to this many extra times.
    #[arg(long, default_value_t = 0, value_name = "N")]
    pub(crate) retry: u32,

    /// Kill and fail a child that runs longer than this many seconds.
    #[arg(long, value_name = "SECONDS")]
    pub(crate) timeout: Option<f64>,

    /// The child exit code that means "prune this trial" (1..=255; default 42).
    #[arg(long, value_name = "CODE")]
    pub(crate) prune_exit_code: Option<i32>,

    /// Also export each sampled parameter to the child as `ATUNE_PARAM_<name>`.
    #[arg(long)]
    pub(crate) export_params: bool,

    /// A name for the study — only used when the study is first created.
    #[arg(long, value_name = "NAME")]
    pub(crate) name: Option<String>,

    /// The program and its argument templates, given after `--`.
    ///
    /// The first element is the program; the rest are its arguments, in which
    /// `{param}` is replaced by that parameter's sampled value.
    #[arg(last = true, required = true, value_name = "PROGRAM [ARG]...")]
    pub(crate) command: Vec<String>,
}

/// `atune ask` — sample one parameter for the current (or a fresh) trial.
#[derive(Debug, clap::Args)]
pub(crate) struct AskArgs {
    /// The journal file (defaults to `$ATUNE_JOURNAL`).
    #[arg(long, value_name = "PATH")]
    pub(crate) study: Option<PathBuf>,

    /// The parameter name.
    pub(crate) name: String,

    /// The distribution, as a DSL spec — e.g. `loguniform(1e-4,1e-1)`.
    pub(crate) spec: String,

    /// The study seed — only used when the study is first created.
    #[arg(long, default_value_t = 0)]
    pub(crate) seed: u64,

    /// Maximize (first-create only; matters for `best`, not for sampling).
    #[arg(long)]
    pub(crate) maximize: bool,

    /// Which sampler chooses the value.
    #[arg(long, default_value_t = SamplerKind::Random)]
    pub(crate) sampler: SamplerKind,

    /// A name for the study — only used when the study is first created.
    #[arg(long = "study-name", value_name = "NAME")]
    pub(crate) study_name: Option<String>,
}

/// `atune tell` — complete the current trial with its objective value(s).
#[derive(Debug, clap::Args)]
#[command(allow_negative_numbers = true)]
pub(crate) struct TellArgs {
    /// The journal file (defaults to `$ATUNE_JOURNAL`).
    #[arg(long, value_name = "PATH")]
    pub(crate) study: Option<PathBuf>,

    /// The objective value(s) — one per study direction.
    #[arg(required = true, num_args = 1.., value_name = "VALUE")]
    pub(crate) values: Vec<f64>,
}

/// `atune best` / `atune trials` — read a study back.
#[derive(Debug, clap::Args)]
pub(crate) struct StudyQuery {
    /// The journal file the study lives in.
    #[arg(long, value_name = "PATH")]
    pub(crate) study: PathBuf,

    /// How to render the output.
    #[arg(long, default_value_t = OutputFormat::Text)]
    pub(crate) format: OutputFormat,
}

/// Which sampler a subcommand uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum SamplerKind {
    /// Uniform independent draws, deterministic per trial number.
    Random,
    /// Tree-structured Parzen estimator — the headline sampler.
    Tpe,
    /// Low-discrepancy Sobol coverage.
    Qmc,
    /// Every point of a finite space, once each (needs a declared space).
    Grid,
}

impl core::fmt::Display for SamplerKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Random => "random",
            Self::Tpe => "tpe",
            Self::Qmc => "qmc",
            Self::Grid => "grid",
        })
    }
}

/// How to render a read command's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OutputFormat {
    /// A compact human-readable table.
    Text,
    /// Machine-readable JSON.
    Json,
}

impl core::fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Text => "text",
            Self::Json => "json",
        })
    }
}
