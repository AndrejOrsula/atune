#![forbid(unsafe_code)]
//! `atune` — the command-line interface to the atune tuner.
//!
//! `hone`'s interaction model, modernized: no daemon and no RPC stack, because
//! the journal file *is* the coordination point
//! between calls. Five subcommands:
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
//! - `import` — read an Optuna journal file into an atune storage
//!   reverse of `export`);
//! - `top` — a live terminal view of a study (ratatui), read-only, no server;
//! - `report` — a self-contained static HTML report of a study;
//! - `importance` — rank a study's parameters by in-house PED-ANOVA importance;
//! - `serve` — expose a study over TCP so remote workers share it through
//!  `RemoteStorage`; the one subcommand that *is* a server, and the only
//!   one whose default (loopback) and non-loopback-opt-in warning are a security
//!  posture.
//!
//! Every fallible path returns a value: a bad argument or a failed child is a
//! [`CliError`](common::CliError) and a non-zero exit, never a panic. Argument
//! parsing itself is `clap`'s, which exits with its own message on a malformed
//! invocation.

mod cli;
mod common;
mod export;
mod handshake;
mod import;
mod importance;
mod report;
mod report_html;
mod run;
mod serve;
mod summary;
mod top;

use clap::Parser;

use crate::cli::{Cli, Command};
use crate::common::CliResult;

/// Parses the command line and dispatches, mapping an error to a non-zero exit.
fn main() {
    let cli = Cli::parse();
    if let Err(err) = dispatch(&cli) {
        eprintln!("atune: {err}");
        std::process::exit(err.exit_code());
    }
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
        Command::Top(args) => top::top(args),
        Command::Report(args) => report_html::report(args),
        Command::Importance(args) => importance::importance(args),
        Command::Serve(args) => serve::serve(args),
    }
}
