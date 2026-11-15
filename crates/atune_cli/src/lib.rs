#![forbid(unsafe_code)]
//! `atune` — the command-line interface to the atune tuner.
//!
//! `hone`'s interaction model, modernized: no daemon and no RPC stack, because
//! the journal file *is* the coordination point ([tune any
//! program](https://andrejorsula.github.io/atune/latest/howto/tune-any-program/)). Thirteen subcommands:
//!
//! - `run` — the headline one-shot tuner: sample the `--param` distributions,
//!   substitute them into a child process's argument vector and environment, run
//!   `N` trials (up to `K` at once), and map each child's stdout/exit-status to
//!   a trial outcome;
//! - `ask` / `tell` — the scripted handshake, for tuning a program in any
//!   language from a shell loop;
//! - `best` / `trials` — read a study back, as text or JSON;
//! - `export` — write a study as an Optuna journal file (`--optuna`), so it
//!   opens in optuna-dashboard with zero atune GUI code;
//! - `import` — read an Optuna journal file into an atune storage (the
//!   reverse of `export`);
//! - `recipe` — export one trial's root-to-leaf population-training schedule
//!   as JSON;
//! - `top` — a live terminal view of a study (ratatui), read-only, no server;
//! - `report` — a self-contained static HTML report of a study;
//! - `importance` — rank a study's parameters by in-house PED-ANOVA importance;
//! - `doctor` — read a study and report findings that likely cost you budget:
//!   a crowded bound, an inert parameter, a scale that hides the optimum, a
//!   sampler that no longer fits;
//! - `serve` — expose a study over TCP so remote workers share it through
//!   `RemoteStorage`; the one subcommand that *is* a server, and the only
//!   one whose default (loopback) and non-loopback-opt-in warning are a security
//!   posture ([add workers](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/)).
//!
//! Every fallible path returns a value: a bad argument or a failed child is a
//! `CliError` and a non-zero exit, never a panic. Argument parsing itself is
//! `clap`'s, which exits with its own message on a malformed invocation.
//!
//! # Why this is a library
//!
//! The binary (`src/main.rs`) is a shim over [`run`]. The command-line surface
//! itself lives in [`cli`], public, so that it can be read from outside the
//! crate: the documentation generator walks [`Cli`] through
//! `clap::CommandFactory` to produce the CLI reference page, which is only
//! possible if the clap types are reachable. It also makes the surface
//! unit-testable without spawning a process.

pub mod cli;

mod common;
mod doctor;
mod export;
mod handshake;
mod import;
mod importance;
mod recipe;
mod report;
mod report_html;
mod run;
mod serve;
mod summary;
mod top;

use clap::Parser;

pub use crate::cli::{Cli, Command};

use crate::common::CliResult;
use std::{io, process};

/// Parses the command line, dispatches, and exits non-zero on failure.
///
/// This is the whole body of the `atune` binary. On the error path it prints
/// `atune: <error>` to standard error and exits the process with the error's
/// own code — `2` for a usage mistake, `1` for anything else — so it does not
/// return. Argument parsing is `clap`'s, which exits with its own message and
/// its own code on a malformed invocation.
pub fn run() {
    init_tracing();
    let cli = Cli::parse();
    if let Err(err) = dispatch(&cli) {
        common::write_stderr_line(&format!(
            "atune: {}",
            common::escape_plain_text(&err.to_string())
        ));
        process::exit(err.exit_code());
    }
}

/// The diagnostics filter of the `atune` binary, in `tracing-subscriber`'s
/// `EnvFilter` directive syntax (for example `RUST_LOG=atune=debug`).
///
/// Unset or unparsable, the CLI emits no diagnostics. Set, it writes structured
/// diagnostics to stderr only, so stdout protocols — the value `atune ask`
/// prints, `--format json` — stay unchanged.
const ENV_LOG_FILTER: &str = "RUST_LOG";

/// Installs stderr-only structured diagnostics when [`ENV_LOG_FILTER`] opts in.
///
/// The default filter is `off`, preserving every existing CLI stdout/stderr
/// protocol. A host that already installed a global subscriber keeps it.
fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_env(ENV_LOG_FILTER)
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("off"));
    drop(
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(io::stderr)
            .try_init(),
    );
}

/// Runs the requested subcommand.
///
/// # Errors
///
/// Whatever the subcommand reports — a usage mistake, a storage or sampler
/// fault, or a bad DSL spec.
fn dispatch(cli: &Cli) -> CliResult<()> {
    match &cli.command {
        Command::Run(args) => run::run(args),
        Command::Ask(args) => handshake::ask(args),
        Command::Tell(args) => handshake::tell(args),
        Command::Best(query) => report::best(query),
        Command::Trials(query) => report::trials(query),
        Command::Export(args) => export::export(args),
        Command::Import(args) => import::import(args),
        Command::Recipe(args) => recipe::recipe(args),
        Command::Top(args) => top::top(args),
        Command::Report(args) => report_html::report(args),
        Command::Importance(args) => importance::importance(args),
        Command::Serve(args) => serve::serve(args),
        Command::Doctor(args) => doctor::doctor(args),
    }
}
