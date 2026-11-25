#![forbid(unsafe_code)]
//! `atune` — the command-line interface to atune.
//!
//! The journal is the coordination point; no daemon or RPC stack is needed.
//! Thirteen subcommands cover subprocess tuning (`run`), scripted sampling
//! (`ask`/`tell`), study queries (`best`/`trials`), Optuna exchange
//! (`export`/`import`), recipe export, terminal and HTML views (`top`/`report`),
//! parameter importance, budget diagnostics, and remote workers (`serve`).
//! `serve` binds to loopback by default and provides no authentication or TLS.
//! See [tune any program](
//! https://andrejorsula.github.io/atune/latest/howto/tune-any-program/).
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
use tracing_subscriber::EnvFilter;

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
    let filter = EnvFilter::try_from_env(ENV_LOG_FILTER).unwrap_or_else(|_| EnvFilter::new("off"));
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
