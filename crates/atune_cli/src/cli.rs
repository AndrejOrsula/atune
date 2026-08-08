//! The command-line surface, as `clap` derive types.
//!
//! The subcommands ([CLI reference](https://andrejorsula.github.io/atune/latest/reference/cli/)):
//! `run` (the headline
//! one-shot tuner), the scripted `ask`/`tell` handshake, the `best`/`trials`
//! porcelain, `export` (the Optuna-journal writer — the
//! optuna-dashboard on-ramp), `import` (its reverse — an Optuna-journal
//! reader), the viewers `top` (a live terminal view) and `report` (a
//! self-contained static HTML report), and `serve` (expose a study over
//! TCP so remote workers can share it through `RemoteStorage`).

use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

/// `atune` — tune any program through its flags, its environment, or a scripted
/// ask/tell loop. The study lives in one journal file; there is no daemon.
#[derive(Debug, Parser)]
#[command(name = "atune", version, about, long_about = None)]
pub struct Cli {
    /// The subcommand to run.
    #[command(subcommand)]
    pub command: Command,
}

/// The subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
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
    /// Export a study to an Optuna journal file (for optuna-dashboard).
    Export(ExportArgs),
    /// Import an Optuna journal file into an atune storage.
    Import(ImportArgs),
    /// Watch a study live in the terminal (a read-only viewer, no server).
    Top(TopArgs),
    /// Write a study as a self-contained static HTML report.
    Report(ReportArgs),
    /// Rank a study's parameters by PED-ANOVA importance.
    Importance(ImportanceArgs),
    /// Serve a study over TCP so remote workers can share it (`RemoteStorage`).
    Serve(ServeArgs),
}

/// `atune run` — the one-shot subprocess tuner.
#[derive(Debug, clap::Args)]
pub struct RunArgs {
    /// The journal file the study lives in (created if it does not exist).
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// How many trials to run in total (counts the trials already in the study).
    #[arg(long, value_name = "N")]
    pub trials: u64,

    /// How many child processes to run at once.
    #[arg(long, default_value_t = 1, value_name = "K")]
    pub parallel: usize,

    /// A parameter to tune, written `name=<dsl-spec>` (repeatable).
    #[arg(long = "param", value_name = "NAME=SPEC")]
    pub param: Vec<String>,

    /// The study seed — only used when the study is first created.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Maximize the objective instead of minimizing it (first-create only).
    #[arg(long)]
    pub maximize: bool,

    /// Which sampler chooses the parameters.
    #[arg(long, default_value_t = SamplerKind::Tpe)]
    pub sampler: SamplerKind,

    /// Re-run a failed configuration up to this many extra times.
    #[arg(long, default_value_t = 0, value_name = "N")]
    pub retry: u32,

    /// Evaluate each trial under this many tune seeds (a multi-seed fan).
    ///
    /// `1` (the default) is single-seed: no fan, one evaluation per trial. `>=2`
    /// turns a trial into `K` replicates of the same configuration, aggregated
    /// (see `--aggregate`) into the objective the sampler ranks.
    ///
    /// The seed protocol — `--seeds`, `--test-seeds`, `--aggregate`, `--pairing`
    /// and `--std-lambda` — is **fixed when the study is created** and persisted
    /// with it. On resume it is read back from the study: pass none of these
    /// flags to reuse the stored protocol, and note that passing one that
    /// *disagrees* with the stored protocol is a usage error (the study would
    /// otherwise mix aggregate and raw objectives). Start a new study to change
    /// the protocol.
    #[arg(long, value_name = "K")]
    pub seeds: Option<u32>,

    /// After tuning, re-evaluate the top configurations on this many disjoint
    /// held-out test seeds and report the tune-vs-test gap.
    ///
    /// `0` (the default) disables the final re-evaluation stage. Part of the
    /// persisted seed protocol — see `--seeds` for the create-vs-resume rules.
    #[arg(long, value_name = "M")]
    pub test_seeds: Option<u32>,

    /// How many top configurations the `--test-seeds` stage re-evaluates.
    #[arg(long, default_value_t = 3, value_name = "N")]
    pub test_top_k: usize,

    /// How the per-seed values of a fan collapse into the sampler's objective.
    ///
    /// Defaults to `iqm`. Part of the persisted seed protocol — see `--seeds`
    /// for the create-vs-resume rules.
    #[arg(long)]
    pub aggregate: Option<AggregateKind>,

    /// How a replicate's seed depends on the trial (paired = common random
    /// numbers).
    ///
    /// Defaults to `paired`. Part of the persisted seed protocol — see `--seeds`
    /// for the create-vs-resume rules.
    #[arg(long)]
    pub pairing: Option<PairingKind>,

    /// The dispersion weight for `--aggregate mean-minus-std` (ignored otherwise).
    ///
    /// Defaults to `1.0`. Part of the persisted seed protocol — see `--seeds`
    /// for the create-vs-resume rules.
    #[arg(long, value_name = "LAMBDA")]
    pub std_lambda: Option<f64>,

    /// Kill and fail a child that runs longer than this many seconds.
    #[arg(long, value_name = "SECONDS")]
    pub timeout: Option<f64>,

    /// The child exit code that means "prune this trial" (1..=255; default 42).
    #[arg(long, value_name = "CODE")]
    pub prune_exit_code: Option<i32>,

    /// Also export each sampled parameter to the child as `ATUNE_PARAM_<name>`.
    #[arg(long)]
    pub export_params: bool,

    /// A name for the study — only used when the study is first created.
    #[arg(long, value_name = "NAME")]
    pub name: Option<String>,

    /// The program and its argument templates, given after `--`.
    ///
    /// The first element is the program; the rest are its arguments, in which
    /// `{param}` is replaced by that parameter's sampled value.
    #[arg(last = true, required = true, value_name = "PROGRAM [ARG]...")]
    pub command: Vec<String>,
}

/// `atune ask` — sample one parameter for the current (or a fresh) trial.
#[derive(Debug, clap::Args)]
pub struct AskArgs {
    /// The journal file (defaults to `$ATUNE_JOURNAL`).
    #[arg(long, value_name = "PATH")]
    pub study: Option<PathBuf>,

    /// The parameter name.
    pub name: String,

    /// The distribution, as a DSL spec — e.g. `loguniform(1e-4,1e-1)`.
    pub spec: String,

    /// The study seed — only used when the study is first created.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Maximize (first-create only; matters for `best`, not for sampling).
    #[arg(long)]
    pub maximize: bool,

    /// Which sampler chooses the value.
    #[arg(long, default_value_t = SamplerKind::Random)]
    pub sampler: SamplerKind,

    /// A name for the study — only used when the study is first created.
    #[arg(long = "study-name", value_name = "NAME")]
    pub study_name: Option<String>,
}

/// `atune tell` — complete the current trial with its objective value(s).
#[derive(Debug, clap::Args)]
#[command(allow_negative_numbers = true)]
pub struct TellArgs {
    /// The journal file (defaults to `$ATUNE_JOURNAL`).
    #[arg(long, value_name = "PATH")]
    pub study: Option<PathBuf>,

    /// The objective value(s) — one per study direction.
    #[arg(required = true, num_args = 1.., value_name = "VALUE")]
    pub values: Vec<f64>,
}

/// `atune export --optuna` — write a study as an Optuna journal file.
///
/// The dashboard entry point, with zero GUI code: the exported file is an Optuna
/// journal-file op log, so `optuna-dashboard <out.log>` — or
/// `optuna.load_study(storage=JournalStorage(JournalFileBackend("<out.log>")))`
/// — opens the atune study directly. See
/// [interoperating with Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/).
#[derive(Debug, clap::Args)]
pub struct ExportArgs {
    /// The atune journal file to read.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Write the Optuna journal to this path (omit, or `-`, for stdout).
    ///
    /// `--optuna PATH` selects Optuna's journal-file format and names the output.
    /// With neither `--optuna` nor `--optuna-rdb`, the journal goes to stdout; if
    /// only `--optuna-rdb` is given, nothing goes to stdout.
    #[arg(long, value_name = "PATH")]
    pub optuna: Option<PathBuf>,

    /// Also write an Optuna **RDB-sqlite** database to this path.
    ///
    /// Optuna's relational on-disk form: `optuna-dashboard sqlite:///<PATH>` or
    /// `optuna.load_study(storage="sqlite:///<PATH>")` opens it. An existing file
    /// at `PATH` is replaced. May be combined with `--optuna` (each names its own
    /// output). Unlike `--optuna`, it has no stdout form — a database needs a path.
    #[arg(long, value_name = "PATH")]
    pub optuna_rdb: Option<PathBuf>,
}

/// `atune import` — read an Optuna journal file into an atune storage.
///
/// The reverse of `export`: replay an Optuna journal-file op log (whatever
/// `optuna.optimize` or `study.add_trial` wrote) into an atune storage named by
/// a spec string, so an Optuna study can be read, resumed and tuned by atune
/// (see [interoperating with Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)).
/// Lossy or foreign entries
/// (sampler system attrs, arbitrary user attrs) are skipped and reported, never
/// fatal.
#[derive(Debug, clap::Args)]
pub struct ImportArgs {
    /// The Optuna journal file to read.
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// The destination storage, as a spec: `:memory:`, a `*.atj` journal, or a
    /// `*.db`/`*.sqlite` database.
    #[arg(long, value_name = "SPEC")]
    pub storage: String,
}

/// `atune top` — a live terminal view of a study, read from its journal.
///
/// A read-only viewer: it opens the journal without creating or locking it, and
/// refreshes on a timer, so it can watch a study another process is writing. It
/// is not an editor — `q` (or `Esc`, or `Ctrl-C`) quits.
#[derive(Debug, clap::Args)]
pub struct TopArgs {
    /// The journal file the study lives in.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// How often to re-read the study, in milliseconds (floored at 100).
    #[arg(long, default_value_t = 1000, value_name = "MS")]
    pub interval: u64,
}

/// `atune report` — write a study as a self-contained static HTML report.
///
/// The pre-GUI visualization (see
/// [inspecting a study](https://andrejorsula.github.io/atune/latest/howto/inspect-a-study/)): one HTML file
/// with the study summary, the best trial, a trials table, an optimization-history
/// chart and a per-parameter view — all inline (no external assets), so it opens
/// straight in a browser. The output is deterministic for a given study.
#[derive(Debug, clap::Args)]
pub struct ReportArgs {
    /// The journal file the study lives in.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Write the HTML report to this path (omit for standard output).
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,
}

/// `atune importance` — rank a study's parameters by hyperparameter importance.
///
/// The in-house **PED-ANOVA** evaluator:
/// a closed-form, fully deterministic score over the study's completed trials
/// answering "which hyperparameters mattered for reaching the good trials?".
/// It reads the journal **read-only** (no create, no lock, exactly as
/// `best`/`trials`/`report` do). The default output is the sum-to-one normalized
/// importances (as Optuna's `get_param_importances`); `--raw` prints the
/// un-normalized PED-ANOVA values instead.
#[derive(Debug, clap::Args)]
pub struct ImportanceArgs {
    /// The journal file the study lives in.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Which objective to assess, for a multi-objective study (`0` = the first).
    #[arg(long, default_value_t = 0)]
    pub objective: usize,

    /// Print the raw (un-normalized) PED-ANOVA values instead of the sum-to-one
    /// normalized importances.
    #[arg(long)]
    pub raw: bool,
}

/// `atune serve` — expose a study over TCP for remote workers.
///
/// Wraps any storage (`:memory:`, a `*.atj` journal, a `*.db` database) and
/// answers the `RemoteStorage` wire protocol, so workers on other machines share
/// one study without a shared filesystem. See
/// [resuming and scaling a study](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/).
/// There is no authentication and no encryption — identity is the network's job
/// (tailscale / VPN / trusted LAN) — which is why the bind defaults to loopback.
#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    /// The backing storage to serve, as a spec: `:memory:`, a `*.atj` journal,
    /// or a `*.db`/`*.sqlite` database. Created if it does not exist.
    #[arg(long, value_name = "SPEC")]
    pub storage: String,

    /// The address to bind. Defaults to `127.0.0.1:7878` (loopback only).
    ///
    /// A non-loopback address (`0.0.0.0:PORT`, a tailscale/LAN IP) EXPOSES the
    /// store with NO authentication and NO encryption: anyone who can reach the
    /// address can read and modify every study in it. Only bind non-loopback on
    /// a network that supplies the transport identity atune deliberately does
    /// not — tailscale, a VPN, or a private LAN. See
    /// [resuming and scaling a study](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/).
    #[arg(long, value_name = "ADDR")]
    pub bind: Option<String>,

    /// How many workers may be connected at the same time.
    ///
    /// Each connection costs one thread on the server, so this is the bound on
    /// what a crowd of workers — or a stuck one that never disconnects — can
    /// make the process hold. A worker that arrives when the limit is already
    /// reached is refused immediately with an error naming the limit, rather
    /// than queued or left waiting, and may retry once another disconnects.
    #[arg(long, value_name = "N", default_value_t = atune::remote::DEFAULT_MAX_CONNECTIONS)]
    pub max_connections: usize,
}

/// `atune best` / `atune trials` — read a study back.
#[derive(Debug, clap::Args)]
pub struct StudyQuery {
    /// The journal file the study lives in.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// How to render the output.
    #[arg(long, default_value_t = OutputFormat::Text)]
    pub format: OutputFormat,
}

/// Which sampler a subcommand uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SamplerKind {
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

/// How the per-seed values of a multi-seed fan collapse into one objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum AggregateKind {
    /// The arithmetic mean.
    Mean,
    /// The median.
    Median,
    /// The interquartile mean (robust to a lucky or unlucky seed).
    Iqm,
    /// `mean - lambda * std` (risk-averse); `lambda` is `--std-lambda`.
    MeanMinusStd,
}

impl core::fmt::Display for AggregateKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Mean => "mean",
            Self::Median => "median",
            Self::Iqm => "iqm",
            Self::MeanMinusStd => "mean-minus-std",
        })
    }
}

/// How a replicate's seed depends on the trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PairingKind {
    /// Common random numbers: replicate j shares its seed across all trials.
    Paired,
    /// The trial number is folded in, so every replicate is a fresh draw.
    Independent,
}

impl core::fmt::Display for PairingKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Paired => "paired",
            Self::Independent => "independent",
        })
    }
}

/// How to render a read command's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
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
