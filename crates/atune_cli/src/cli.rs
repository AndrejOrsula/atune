//! CLI commands and options, defined with `clap` derive. See [the CLI
//! reference](https://andrejorsula.github.io/atune/latest/reference/cli/).
//!
//! `run` tunes a program with subprocess trials. `ask` and `tell` support
//! scripted workers.
//! `best` and `trials` inspect a study. `top` watches a study, and `report`
//! writes an HTML report. `importance` ranks parameters, and `doctor` checks
//! study settings. `export` and `import` exchange Optuna journals. `recipe`
//! exports a trial schedule. `serve` shares a study with remote workers over
//! TCP.

use atune::storage::JournalOptions;
use clap::builder::RangedU64ValueParser;
use clap::{Parser, Subcommand, ValueEnum};
use core::fmt;
use core::fmt::{Display, Formatter};
use std::num::NonZeroUsize;
use std::path::PathBuf;

/// Tune programs with flags, environment variables, or an ask/tell loop.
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
    /// Tune a program by running subprocess trials with sampled parameters.
    Run(RunArgs),
    /// Sample one parameter for the current trial and print its value.
    Ask(AskArgs),
    /// Record objective values for the current trial (`ATUNE_TRIAL` or a prior ask).
    Tell(TellArgs),
    /// Print a study's best trial and its parameters.
    Best(StudyQuery),
    /// List the trials in a study.
    Trials(StudyQuery),
    /// Export a study to an Optuna journal or database.
    Export(ExportArgs),
    /// Import an Optuna journal file into atune storage.
    Import(ImportArgs),
    /// Write one trial's population-training schedule as JSON.
    Recipe(RecipeArgs),
    /// Watch a study update in the terminal.
    Top(TopArgs),
    /// Write a self-contained HTML report for a study.
    Report(ReportArgs),
    /// Rank a study's parameters by PED-ANOVA importance.
    Importance(ImportanceArgs),
    /// Serve a study over TCP so remote workers can share it (`RemoteStorage`).
    Serve(ServeArgs),
    /// Find settings that may waste budget in a study.
    Doctor(DoctorArgs),
}

/// `atune run` — the one-shot subprocess tuner.
#[derive(Debug, clap::Args)]
pub struct RunArgs {
    /// The journal file the study lives in (created if it does not exist).
    ///
    /// Journal files are plaintext. Require restrictive file permissions, an
    /// encrypted volume, and protected backups (encrypted when transferred).
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// How many trials to run in total (counts the trials already in the study).
    #[arg(long, value_name = "N")]
    pub trials: u64,

    /// How many child processes to run at once.
    #[arg(long, default_value_t = 1, value_name = "K", value_parser = positive_usize())]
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

    /// Start no further trials once the study's best value is at least this
    /// good (single-objective studies only).
    ///
    /// A best trial that declares constraints must also be feasible. Running
    /// children finish. The target is not stored with the study: pass it again
    /// on resume, where a study that already meets it starts no trial.
    #[arg(long, value_name = "VALUE")]
    pub target_value: Option<f64>,

    /// Evaluate each trial with this many tune seeds.
    ///
    /// `1` (default) evaluates once. `K >= 2` repeats the same configuration
    /// and aggregates its values (see `--aggregate`) for sampler ranking.
    ///
    /// The seed protocol (`--seeds`, `--test-seeds`, `--aggregate`, `--pairing`,
    /// `--std-lambda`) is fixed and stored when the study is created. On resume,
    /// omit these flags to reuse it; a supplied value that disagrees with the
    /// stored protocol is an error. Start a new study to change the protocol.
    #[arg(long, value_name = "K", value_parser = clap::value_parser!(u32).range(1..))]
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
    ///
    /// Without it a child runs as long as it takes: there is no default
    /// deadline, so a child that hangs holds its slot until it is killed.
    ///
    /// On Unix, cleanup kills the child's process group and bounds pipe
    /// draining. Elsewhere, only the direct child is killed; a descendant that
    /// keeps stdout or stderr open can leave the run waiting indefinitely.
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
    ///
    /// `atune run` executes the program directly; it is not a sandbox. Treat
    /// an untrusted objective/program as untrusted code and provide an
    /// OS/container sandbox with least privilege; atune does not enforce this.
    #[arg(last = true, required = true, value_name = "PROGRAM [ARG]...")]
    pub command: Vec<String>,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// `atune ask` — sample one parameter for the current (or a fresh) trial.
#[derive(Debug, clap::Args)]
pub struct AskArgs {
    /// The journal file (defaults to `$ATUNE_JOURNAL`).
    ///
    /// Journal files are plaintext. Require restrictive file permissions, an
    /// encrypted volume, and protected backups (encrypted when transferred).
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

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// `atune tell` — complete the current trial with its objective value(s).
#[derive(Debug, clap::Args)]
#[command(allow_negative_numbers = true)]
pub struct TellArgs {
    /// The journal file (defaults to `$ATUNE_JOURNAL`).
    ///
    /// Journal files are plaintext. Require restrictive file permissions, an
    /// encrypted volume, and protected backups (encrypted when transferred).
    #[arg(long, value_name = "PATH")]
    pub study: Option<PathBuf>,

    /// The objective value(s) — one per study direction.
    #[arg(required = true, num_args = 1.., value_name = "VALUE")]
    pub values: Vec<f64>,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// `atune export --optuna` writes a study as an Optuna journal file.
///
/// Open the exported journal in `optuna-dashboard <out.log>` or load it with
/// `optuna.load_study(storage=JournalStorage(JournalFileBackend("<out.log>")))`.
/// See
/// [interoperating with Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/).
#[derive(Debug, clap::Args)]
pub struct ExportArgs {
    /// Study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or remote
    /// `atune://host:port` endpoint to read.
    ///
    /// Remote TCP has no authentication and no TLS. Use loopback or a private
    /// VPN with host firewall and cloud/network ACLs. Use an mTLS proxy when
    /// client identity is required. A private LAN is not an identity boundary.
    ///
    /// Local Journal and `SQLite` files are plaintext. Use restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Write the Optuna journal to this path (omit, or `-`, for stdout).
    ///
    /// `--optuna PATH` selects Optuna's journal-file format and names the output.
    /// With neither `--optuna` nor `--optuna-rdb`, the journal goes to stdout; if
    /// only `--optuna-rdb` is given, nothing goes to stdout.
    ///
    /// Export output is plaintext study data. Require restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub optuna: Option<PathBuf>,

    /// Also write an Optuna **RDB-sqlite** database to this path.
    ///
    /// Optuna's relational on-disk form: `optuna-dashboard sqlite:///<PATH>` or
    /// `optuna.load_study(storage="sqlite:///<PATH>")` opens it. An existing file
    /// at `PATH` is replaced. May be combined with `--optuna` (each names its own
    /// output). Unlike `--optuna`, it has no stdout form — a database needs a path.
    /// The `SQLite` output is plaintext study data; require restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub optuna_rdb: Option<PathBuf>,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// The recipe is the trial's root-to-leaf schedule: one segment per ancestor,
/// each with its parameters, its step range, and the fork or restart event that
/// started it (`atune.recipe` schema, version 1). It is written as pretty JSON.
#[derive(Debug, clap::Args)]
pub struct RecipeArgs {
    /// Study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or remote
    /// `atune://host:port` endpoint to read.
    ///
    /// Remote TCP has no authentication and no TLS. Use loopback or a private
    /// VPN with host firewall and cloud/network ACLs. Use an mTLS proxy when
    /// client identity is required. A private LAN is not an identity boundary.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// The leaf trial's number.
    #[arg(long, value_name = "N")]
    pub trial: u64,

    /// Write the recipe to this path instead of standard output (`-` is
    /// standard output).
    ///
    /// The recipe carries trial parameters. Require restrictive file
    /// permissions when they are sensitive.
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// Replay an Optuna journal written by `optuna.optimize` or `study.add_trial`
/// into the atune storage named by `--storage`. You can then inspect, resume,
/// and tune the imported study with atune (see
/// [interoperating with Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/)).
/// Unsupported entries such as sampler system attrs and arbitrary user attrs
/// are skipped and reported; they do not stop the import.
#[derive(Debug, clap::Args)]
pub struct ImportArgs {
    /// The Optuna journal file to read.
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// The destination storage, as a spec: `:memory:`, a `*.atj` journal, or a
    /// `*.db`/`*.sqlite`/`*.sqlite3` database.
    ///
    /// Local Journal and `SQLite` files are plaintext. Use restrictive file
    /// permissions, an encrypted volume, and protected backups (encrypted when
    /// transferred).
    #[arg(long, value_name = "SPEC")]
    pub storage: String,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// Opens the journal without creating or locking it, then refreshes on a timer
/// so you can watch another process update the study. Press `q`, `Esc`, or
/// `Ctrl-C` to quit.
#[derive(Debug, clap::Args)]
pub struct TopArgs {
    /// Study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or remote
    /// `atune://host:port` endpoint to read.
    ///
    /// Remote TCP has no authentication and no TLS. Use loopback or a private
    /// VPN with host firewall and cloud/network ACLs. Use an mTLS proxy when
    /// client identity is required. A private LAN is not an identity boundary.
    ///
    /// Local Journal and `SQLite` files are plaintext. Use restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// How often to re-read the study, in milliseconds (floored at 100).
    #[arg(long, default_value_t = 1000, value_name = "MS")]
    pub interval: u64,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// Creates one HTML file with the study summary, best trial, trial table,
/// optimization-history chart, and parameter views. All assets are inline, so
/// the report opens in a browser without network access. The output is
/// deterministic for a given study. See
/// [inspecting a study](https://andrejorsula.github.io/atune/latest/howto/inspect-a-study/).
#[derive(Debug, clap::Args)]
pub struct ReportArgs {
    /// Study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or remote
    /// `atune://host:port` endpoint to read.
    ///
    /// Remote TCP has no authentication and no TLS. Use loopback or a private
    /// VPN with host firewall and cloud/network ACLs. Use an mTLS proxy when
    /// client identity is required. A private LAN is not an identity boundary.
    ///
    /// Local Journal and `SQLite` files are plaintext. Use restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Write the HTML report to this path (omit for standard output).
    ///
    /// Report output is plaintext study data. Require restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// **PED-ANOVA** ranks parameters by their effect on completed trials. The
/// calculation is deterministic and closed-form, and reads the journal without
/// modifying it. By default, importances sum to one; `--raw` prints raw values.
#[derive(Debug, clap::Args)]
pub struct ImportanceArgs {
    /// Study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or remote
    /// `atune://host:port` endpoint to read.
    ///
    /// Remote TCP has no authentication and no TLS. Use loopback or a private
    /// VPN with host firewall and cloud/network ACLs. Use an mTLS proxy when
    /// client identity is required. A private LAN is not an identity boundary.
    ///
    /// Local Journal and `SQLite` files are plaintext. Use restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Which objective to assess, for a multi-objective study (`0` = the first).
    #[arg(long, default_value_t = 0)]
    pub objective: usize,

    /// Print the raw (un-normalized) PED-ANOVA values instead of the sum-to-one
    /// normalized importances.
    #[arg(long)]
    pub raw: bool,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// Serves `:memory:`, a `*.atj` journal, or a `*.db` database over the
/// `RemoteStorage` wire protocol. Workers on other machines can then share the
/// study without a shared filesystem. See
/// [resuming and scaling a study](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/).
/// There is no authentication and no TLS. Bind to loopback, or put the server
/// behind a private VPN with host firewall and cloud/network ACL controls. Use
/// an mTLS proxy where client identity is required; a private LAN alone is not
/// an identity boundary. The bind defaults to loopback for this reason.
#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    /// The backing storage to serve, as a spec: `:memory:`, a `*.atj` journal,
    /// or a `*.db`/`*.sqlite`/`*.sqlite3` database. Created if it does not exist.
    ///
    /// Local Journal and `SQLite` files are plaintext. Use restrictive file
    /// permissions, an encrypted volume, and protected backups (encrypted when
    /// transferred).
    #[arg(long, value_name = "SPEC")]
    pub storage: String,

    /// The address to bind. Defaults to `127.0.0.1:7878` (loopback only).
    ///
    /// A non-loopback address (`0.0.0.0:PORT`, a VPN IP) exposes the store with
    /// no authentication and no TLS: anyone who can reach the address can read
    /// and modify every study in it. Use loopback, or a private VPN with host
    /// firewall and cloud/network ACL controls; put an mTLS proxy in front when
    /// client identity is required. A private LAN alone is not an identity
    /// boundary. See
    /// [resuming and scaling a study](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/).
    #[arg(long, value_name = "ADDR")]
    pub bind: Option<String>,

    /// How many workers may be connected at the same time.
    ///
    /// Each connection uses one server thread. Workers beyond the limit are
    /// refused immediately with an error naming the limit; they may retry after
    /// another worker disconnects.
    #[arg(
        long,
        value_name = "N",
        default_value_t = atune::remote::DEFAULT_MAX_CONNECTIONS,
        value_parser = positive_usize()
    )]
    pub max_connections: usize,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// Find study settings that may waste budget.
///
/// It checks completed trials for crowded bounds, unused parameters, poor
/// scales, sampler mismatch, and stopped open-growth ranges. It avoids
/// repeating boundary advice. The command reads studies without modifying them
/// and supports define-by-run studies, studies without a declared space, and
/// studies imported from Optuna. At least 8 completed trials are needed for
/// findings. It exits 0 when there are no findings and 3 when it reports any,
/// so scripts can check the result. See [reading a boundary
/// finding](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/#reading-a-boundary-finding).
#[derive(Debug, clap::Args)]
pub struct DoctorArgs {
    /// Study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or remote
    /// `atune://host:port` endpoint to read.
    ///
    /// Remote TCP has no authentication and no TLS. Use loopback or a private
    /// VPN with host firewall and cloud/network ACLs. Use an mTLS proxy when
    /// client identity is required. A private LAN is not an identity boundary.
    ///
    /// Local Journal and `SQLite` files are plaintext. Use restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Output as a table or JSON.
    #[arg(long, default_value_t = OutputFormat::Text)]
    pub format: OutputFormat,

    /// The sampler the study is actually configured with, if known.
    ///
    /// The journal does not record its sampler, so this cannot be inferred from
    /// `--study`. Set it to enable sampler-fit and minimum-trial findings. Both
    /// are skipped if omitted or if the study uses an unnamed sampler such as
    /// `Dehb`, `Carbs`, or a third-party sampler.
    #[arg(long)]
    pub sampler: Option<SamplerChoiceKind>,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// The journal caps every subcommand that opens a study takes.
///
/// They bound a `*.atj` journal since its last compaction: a writer compacts
/// before a record would pass one, and a reader refuses a journal past one.
/// The journal does not record them, so every command that opens a journal
/// grown past the defaults needs the same values.
#[derive(Debug, Clone, Copy, Default, clap::Args)]
pub struct JournalArgs {
    /// Maximum records a `*.atj` journal holds between compactions [default:
    /// 1048576].
    #[arg(long, value_name = "N")]
    pub journal_max_records: Option<NonZeroUsize>,

    /// Maximum bytes a `*.atj` journal holds between compactions [default:
    /// 134217728, 128 MiB].
    #[arg(long, value_name = "BYTES")]
    pub journal_max_bytes: Option<NonZeroUsize>,
}

impl JournalArgs {
    /// The journal options these flags set, or `None` when neither is given.
    #[must_use]
    pub fn options(&self) -> Option<JournalOptions> {
        if self.journal_max_records.is_none() && self.journal_max_bytes.is_none() {
            return None;
        }
        let mut options = JournalOptions::new();
        if let Some(records) = self.journal_max_records {
            options = options.max_records(records.get());
        }
        if let Some(bytes) = self.journal_max_bytes {
            options = options.max_journal_bytes(bytes.get());
        }
        Some(options)
    }
}

/// `atune best` / `atune trials` — read a study back.
#[derive(Debug, clap::Args)]
pub struct StudyQuery {
    /// Study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or remote
    /// `atune://host:port` endpoint to read.
    ///
    /// Remote TCP has no authentication and no TLS. Use loopback or a private
    /// VPN with host firewall and cloud/network ACLs. Use an mTLS proxy when
    /// client identity is required. A private LAN is not an identity boundary.
    ///
    /// Local Journal and `SQLite` files are plaintext. Use restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Output as a table or JSON.
    #[arg(long, default_value_t = OutputFormat::Text)]
    pub format: OutputFormat,

    /// Journal size limits for opening a `*.atj` study.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// Samplers available to subcommands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SamplerKind {
    /// Uniform independent draws, deterministic per trial number.
    Random,
    /// Tree-structured Parzen estimator (TPE).
    Tpe,
    /// Low-discrepancy Sobol coverage.
    Qmc,
    /// Every point of a finite space, once each (needs a declared space).
    Grid,
    /// Gaussian-process expected improvement (logEI), refitted on the
    /// finished trials at every decision.
    Gp,
    /// CMA-ES over the continuous parameters. It keeps state between trials,
    /// so a standalone `atune ask` refuses it; a child of `atune run` can
    /// still ask for extra parameters.
    Cmaes,
}

impl Display for SamplerKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Random => "random",
            Self::Tpe => "tpe",
            Self::Qmc => "qmc",
            Self::Grid => "grid",
            Self::Gp => "gp",
            Self::Cmaes => "cmaes",
        })
    }
}

/// Which sampler `atune doctor --sampler` names, for comparison against what
/// the study should be using.
///
/// Deliberately not [`SamplerKind`]: `run`/`ask` limit `--sampler` to what
/// they can construct today, but a study `atune doctor` reads may have been
/// created elsewhere (the Rust or Python API) with a sampler this CLI never
/// offers as a construction target — `Nsga2` for a multi-objective study in
/// particular. Mirrors `atune::auto_sampler::SamplerChoice` one for one,
/// including the `gp` (`GpEi`) and `cmaes` (`Cmaes`) variants this binary
/// compiles in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SamplerChoiceKind {
    /// Uniform independent draws.
    Random,
    /// Tree-structured Parzen estimator.
    Tpe,
    /// Low-discrepancy Sobol coverage.
    Qmc,
    /// Every point of a finite space, once each.
    Grid,
    /// Multi-objective NSGA-II.
    #[value(name = "nsga2")]
    Nsga2,
    /// Gaussian-process expected improvement (GP-EI).
    Gp,
    /// CMA-ES.
    Cmaes,
}

impl Display for SamplerChoiceKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Random => "random",
            Self::Tpe => "tpe",
            Self::Qmc => "qmc",
            Self::Grid => "grid",
            Self::Nsga2 => "nsga2",
            Self::Gp => "gp",
            Self::Cmaes => "cmaes",
        })
    }
}

/// How to combine a trial's per-seed values into one objective.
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

impl Display for AggregateKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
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

impl Display for PairingKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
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

impl Display for OutputFormat {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Text => "text",
            Self::Json => "json",
        })
    }
}

/// Parses a count that must be at least one, so `0` is a usage error naming the
/// flag rather than a run with no workers or a limit silently raised to one;
/// clap's `value_parser!(usize)` has no `range`, hence the explicit
/// ranged parser.
fn positive_usize() -> RangedU64ValueParser<usize> {
    RangedU64ValueParser::new().range(1..)
}

#[cfg(test)]
mod tests {
    use super::{SamplerChoiceKind, SamplerKind};
    use clap::ValueEnum;

    use core::fmt::Display;

    /// Every sampler name the CLI prints (the `run` banner, `ATUNE_SAMPLER`,
    /// the session pointer) is the spelling its `--sampler` flag parses.
    #[test]
    fn sampler_names_print_as_their_flag_spelling() {
        fn names<T: ValueEnum + Display>() -> Vec<(String, String)> {
            T::value_variants()
                .iter()
                .map(|kind| {
                    let flag = kind
                        .to_possible_value()
                        .map(|value| value.get_name().to_owned());
                    (kind.to_string(), flag.unwrap_or_default())
                })
                .collect()
        }
        let sampler_names = names::<SamplerKind>()
            .into_iter()
            .chain(names::<SamplerChoiceKind>());
        for (printed, flag) in sampler_names {
            assert_eq!(printed, flag);
        }
        let printed: Vec<String> = SamplerChoiceKind::value_variants()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            printed,
            ["random", "tpe", "qmc", "grid", "nsga2", "gp", "cmaes"]
        );
    }
}
