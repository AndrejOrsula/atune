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
//! - `best` / `trials` — read a study back, as text or JSON.
//!
//! `export`/`import`/`serve`/`top`/`report` are planned releases and are
//! deliberately not present.
//!
//! Every fallible path returns a value: a bad argument or a failed child is a
//! [`CliError`](common::CliError) and a non-zero exit, never a panic. Argument
//! parsing itself is `clap`'s, which exits with its own message on a malformed
//! invocation.

mod cli;
mod common;
mod handshake;
mod report;
mod run;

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
    }
}
