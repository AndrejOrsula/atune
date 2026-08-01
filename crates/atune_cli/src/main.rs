#![forbid(unsafe_code)]
//! The `atune` binary — a shim over the `atune_cli` library.
//!
//! Everything the command does lives in the library so that the command-line
//! surface (`atune_cli::Cli`) is reachable from other crates: the documentation
//! generator walks it through `clap::CommandFactory` to write the CLI reference
//! page. Keeping the binary to one call is what makes that possible without a
//! second definition of the CLI to keep in sync.

fn main() {
    atune_cli::run();
}
