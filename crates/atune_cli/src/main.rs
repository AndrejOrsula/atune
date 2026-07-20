#![forbid(unsafe_code)]
//! Stub entry point for the `atune` command-line interface.
//!
//! This is a stub binary with no subcommands yet. Planned
//! subcommands include `run`, `ask`, `tell`, `report`, `serve`, and `top`.
//! It makes the binary name available to workspace builds.

fn main() {
    println!("atune: no subcommands are available yet.");
}
