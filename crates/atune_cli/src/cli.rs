//! The command-line surface, as `clap` derive types.
//!
//! The subcommands ([CLI reference](https://andrejorsula.github.io/atune/latest/reference/cli/)):
//! `run` (the headline one-shot tuner), the scripted `ask`/`tell` handshake, the
//! `best`/`trials` porcelain, `export` (the Optuna-journal writer — the
//! optuna-dashboard on-ramp), `import` (its reverse — an Optuna-journal reader),
//! `recipe` (a trial's root-to-leaf population-training schedule as JSON),
//! the viewers `top` (a live terminal view) and `report` (a self-contained
//! static HTML report), `importance` (PED-ANOVA parameter ranking), `doctor`
//! (budget diagnostics), and `serve` (expose a study over TCP so remote workers
//! can share it through `RemoteStorage`).

use atune::storage::JournalOptions;
use clap::{Parser, Subcommand, ValueEnum};
use std::num::NonZeroUsize;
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
    /// Export one trial's population-training recipe as JSON.
    Recipe(RecipeArgs),
    /// Watch a study live in the terminal (a read-only viewer, no server).
    Top(TopArgs),
    /// Write a study as a self-contained static HTML report.
    Report(ReportArgs),
    /// Rank a study's parameters by PED-ANOVA importance.
    Importance(ImportanceArgs),
    /// Serve a study over TCP so remote workers can share it (`RemoteStorage`).
    Serve(ServeArgs),
    /// Read a study and report findings that likely cost you budget.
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
    /// On Unix, timeout cleanup kills the child's process group and bounds pipe
    /// draining. On other platforms, it kills only the direct child; a surviving
    /// descendant holding stdout or stderr open can keep the run waiting
    /// indefinitely while its pipe reader is joined.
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

    /// The journal caps to open a `*.atj` study with.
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

    /// The journal caps to open a `*.atj` study with.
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

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// `atune export --optuna` — write a study as an Optuna journal file.
///
/// A GUI with zero GUI code: the exported file is an Optuna
/// journal-file op log, so `optuna-dashboard <out.log>` — or
/// `optuna.load_study(storage=JournalStorage(JournalFileBackend("<out.log>")))`
/// — opens the atune study directly. See
/// [interoperating with Optuna](https://andrejorsula.github.io/atune/latest/howto/optuna-interop/).
#[derive(Debug, clap::Args)]
pub struct ExportArgs {
    /// The local study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or
    /// `atune://host:port` remote observer endpoint to read.
    ///
    /// Remote observer traffic is plaintext TCP: atune provides no
    /// authentication and no TLS. Use loopback, or a private VPN with host
    /// firewall and cloud/network ACLs; use an mTLS proxy where client identity
    /// is required. A private LAN alone is not an identity boundary.
    ///
    /// Local Journal (`*.atj`) and `SQLite` (`*.db`, `*.sqlite`, `*.sqlite3`)
    /// data are plaintext. Require restrictive file permissions, an encrypted
    /// volume, and protected backups.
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

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// `atune recipe` — export one trial's population-training recipe.
///
/// The recipe is the trial's root-to-leaf schedule: one segment per ancestor,
/// each with its parameters, its step range, and the fork or restart event that
/// started it (`atune.recipe` schema, version 1). It is written as pretty JSON.
#[derive(Debug, clap::Args)]
pub struct RecipeArgs {
    /// The local study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or
    /// `atune://host:port` remote observer endpoint to read.
    ///
    /// Remote observer traffic is plaintext TCP: atune provides no
    /// authentication and no TLS. Use loopback, or a private VPN with host
    /// firewall and cloud/network ACLs; use an mTLS proxy where client identity
    /// is required. A private LAN alone is not an identity boundary.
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

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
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
    /// `*.db`/`*.sqlite`/`*.sqlite3` database.
    ///
    /// Local Journal (`*.atj`) and `SQLite` (`*.db`, `*.sqlite`, `*.sqlite3`)
    /// files are plaintext. Require restrictive file permissions, an encrypted
    /// volume, and protected backups (encrypted when transferred).
    #[arg(long, value_name = "SPEC")]
    pub storage: String,

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// `atune top` — a live terminal view of a study, read from its journal.
///
/// A read-only viewer: it opens the journal without creating or locking it, and
/// refreshes on a timer, so it can watch a study another process is writing. It
/// is not an editor — `q` (or `Esc`, or `Ctrl-C`) quits.
#[derive(Debug, clap::Args)]
pub struct TopArgs {
    /// The local study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or
    /// `atune://host:port` remote observer endpoint to read.
    ///
    /// Remote observer traffic is plaintext TCP: atune provides no
    /// authentication and no TLS. Use loopback, or a private VPN with host
    /// firewall and cloud/network ACLs; use an mTLS proxy where client identity
    /// is required. A private LAN alone is not an identity boundary.
    ///
    /// Local Journal (`*.atj`) and `SQLite` (`*.db`, `*.sqlite`, `*.sqlite3`)
    /// data are plaintext. Require restrictive file permissions, an encrypted
    /// volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// How often to re-read the study, in milliseconds (floored at 100).
    #[arg(long, default_value_t = 1000, value_name = "MS")]
    pub interval: u64,

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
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
    /// The local study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or
    /// `atune://host:port` remote observer endpoint to read.
    ///
    /// Remote observer traffic is plaintext TCP: atune provides no
    /// authentication and no TLS. Use loopback, or a private VPN with host
    /// firewall and cloud/network ACLs; use an mTLS proxy where client identity
    /// is required. A private LAN alone is not an identity boundary.
    ///
    /// Local Journal (`*.atj`) and `SQLite` (`*.db`, `*.sqlite`, `*.sqlite3`)
    /// data are plaintext. Require restrictive file permissions, an encrypted
    /// volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Write the HTML report to this path (omit for standard output).
    ///
    /// Report output is plaintext study data. Require restrictive file
    /// permissions, an encrypted volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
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
    /// The local study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or
    /// `atune://host:port` remote observer endpoint to read.
    ///
    /// Remote observer traffic is plaintext TCP: atune provides no
    /// authentication and no TLS. Use loopback, or a private VPN with host
    /// firewall and cloud/network ACLs; use an mTLS proxy where client identity
    /// is required. A private LAN alone is not an identity boundary.
    ///
    /// Local Journal (`*.atj`) and `SQLite` (`*.db`, `*.sqlite`, `*.sqlite3`)
    /// data are plaintext. Require restrictive file permissions, an encrypted
    /// volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// Which objective to assess, for a multi-objective study (`0` = the first).
    #[arg(long, default_value_t = 0)]
    pub objective: usize,

    /// Print the raw (un-normalized) PED-ANOVA values instead of the sum-to-one
    /// normalized importances.
    #[arg(long)]
    pub raw: bool,

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// `atune serve` — expose a study over TCP for remote workers.
///
/// Wraps any storage (`:memory:`, a `*.atj` journal, a `*.db` database) and
/// answers the `RemoteStorage` wire protocol, so workers on other machines share
/// one study without a shared filesystem. See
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
    /// Local Journal (`*.atj`) and `SQLite` (`*.db`, `*.sqlite`, `*.sqlite3`)
    /// files are plaintext. Require restrictive file permissions, an encrypted
    /// volume, and protected backups (encrypted when transferred).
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
    /// Each connection costs one thread on the server, so this is the bound on
    /// what a crowd of workers — or a stuck one that never disconnects — can
    /// make the process hold. A worker that arrives when the limit is already
    /// reached is refused immediately with an error naming the limit, rather
    /// than queued or left waiting, and may retry once another disconnects.
    #[arg(
        long,
        value_name = "N",
        default_value_t = atune::remote::DEFAULT_MAX_CONNECTIONS,
        value_parser = positive_usize()
    )]
    pub max_connections: usize,

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
}

/// `atune doctor` — read a study and report findings that likely cost you
/// budget.
///
/// A read-only advisor over a study's completed trials: which bound is
/// crowded, which parameter never mattered, whether the scale is wrong,
/// whether the configured sampler still fits the study's realised shape and
/// budget. For a study with an open growth policy it also reports a stopped
/// side and the brake that stopped it, while suppressing duplicate boundary
/// advice for that side. It reads the journal **read-only** (no create, no
/// lock), exactly as `best`/`trials`/`report`/`importance` do, and works
/// unchanged on a define-by-run study or one with no declared space at all —
/// including a study imported from an Optuna journal. Below 8 completed trials it
/// reports that there are too few trials to say anything, rather than guessing
/// from noise. Exits 0 when there is nothing to report and 3 when at least one
/// finding is reported, so a nightly sweep can fail on a finding without
/// parsing the output. See [reading a boundary
/// finding](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/#reading-a-boundary-finding).
#[derive(Debug, clap::Args)]
pub struct DoctorArgs {
    /// The local study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or
    /// `atune://host:port` remote observer endpoint to read.
    ///
    /// Remote observer traffic is plaintext TCP: atune provides no
    /// authentication and no TLS. Use loopback, or a private VPN with host
    /// firewall and cloud/network ACLs; use an mTLS proxy where client identity
    /// is required. A private LAN alone is not an identity boundary.
    ///
    /// Local Journal (`*.atj`) and `SQLite` (`*.db`, `*.sqlite`, `*.sqlite3`)
    /// data are plaintext. Require restrictive file permissions, an encrypted
    /// volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// How to render the output.
    #[arg(long, default_value_t = OutputFormat::Text)]
    pub format: OutputFormat,

    /// The sampler the study is actually configured with, if known.
    ///
    /// A study's journal never records which sampler produced it — a sampler
    /// is a runtime object a caller injects, not study-recorded data — so
    /// this cannot be inferred from `--study` alone. Passing it enables the
    /// two findings that compare against it (a sampler that no longer fits
    /// the study, and too few trials for the configured sampler's model);
    /// without it — or for a study created with a sampler this flag cannot
    /// name (`Dehb`, `Carbs`, or a third-party one) — those two findings are
    /// silently skipped rather than guessed.
    #[arg(long)]
    pub sampler: Option<SamplerChoiceKind>,

    /// The journal caps to open a `*.atj` study with.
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
    /// The most records a `*.atj` journal holds between compactions, which also
    /// bounds the collection entries of the state it compacts to [default:
    /// 1048576].
    #[arg(long, value_name = "N")]
    pub journal_max_records: Option<NonZeroUsize>,

    /// The most bytes a `*.atj` journal holds between compactions [default:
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
    /// The local study file (`*.atj`, `*.db`, `*.sqlite`, `*.sqlite3`) or
    /// `atune://host:port` remote observer endpoint to read.
    ///
    /// Remote observer traffic is plaintext TCP: atune provides no
    /// authentication and no TLS. Use loopback, or a private VPN with host
    /// firewall and cloud/network ACLs; use an mTLS proxy where client identity
    /// is required. A private LAN alone is not an identity boundary.
    ///
    /// Local Journal (`*.atj`) and `SQLite` (`*.db`, `*.sqlite`, `*.sqlite3`)
    /// data are plaintext. Require restrictive file permissions, an encrypted
    /// volume, and protected backups.
    #[arg(long, value_name = "PATH")]
    pub study: PathBuf,

    /// How to render the output.
    #[arg(long, default_value_t = OutputFormat::Text)]
    pub format: OutputFormat,

    /// The journal caps to open a `*.atj` study with.
    #[command(flatten)]
    pub journal: JournalArgs,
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
    /// Gaussian-process expected improvement (logEI), refitted on the
    /// finished trials at every decision.
    Gp,
    /// CMA-ES over the continuous parameters. It keeps state between trials,
    /// so a standalone `atune ask` refuses it; a child of `atune run` can
    /// still ask for extra parameters.
    Cmaes,
}

impl core::fmt::Display for SamplerKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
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

impl core::fmt::Display for SamplerChoiceKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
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

/// Parses a count that must be at least one, so `0` is a usage error naming the
/// flag rather than a run with no workers or a limit silently raised to one
/// instead. clap's `value_parser!(usize)` has no `range`, hence the explicit
/// ranged parser.
fn positive_usize() -> clap::builder::RangedU64ValueParser<usize> {
    clap::builder::RangedU64ValueParser::new().range(1..)
}

#[cfg(test)]
mod tests {
    use super::{SamplerChoiceKind, SamplerKind};
    use clap::ValueEnum;

    /// Every sampler name the CLI prints (the `run` banner, `ATUNE_SAMPLER`,
    /// the session pointer) is the spelling its `--sampler` flag parses.
    #[test]
    fn sampler_names_print_as_their_flag_spelling() {
        fn names<T: ValueEnum + core::fmt::Display>() -> Vec<(String, String)> {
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
        for (printed, flag) in names::<SamplerKind>()
            .into_iter()
            .chain(names::<SamplerChoiceKind>())
        {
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
