#![forbid(unsafe_code)]
//! Stub entry point for the `atune` command-line interface.
//!
//! There are no subcommands yet, and this binary deliberately does not pretend
//! otherwise: it prints what the library can already do and lists the planned
//! subcommands, then exits
//! successfully. It exists today so that the workspace layout, the binary name
//! and the release gate are real.

/// The version of the crate this binary was built from.
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Prints an honest description of what exists and what does not.
fn main() {
    println!("atune {VERSION} — the command-line interface is not implemented yet.");
    println!();
    println!("What works today, as a library (`cargo add atune`):");
    println!("  studies with ask/tell and a thread-parallel `optimize` loop");
    println!("  the Random and Grid samplers, in-memory storage");
    println!("  runs that reproduce exactly from a fixed seed");
    println!("  a worked example: cargo run -p atune --example rastrigin");
    println!();
    println!("Planned subcommands (not available yet):");
    println!("  run      tune any program through its flags or config file");
    println!("  ask      print the next trial's parameters, for shell workers");
    println!("  tell     report a trial's result back to storage");
    println!("  best     print the best trial of a study");
    println!("  trials   list a study's trials");
    println!("  top      watch a running study in a terminal UI");
    println!("  report   render a static HTML report");
    println!("  serve    expose a study to remote workers over the network");
    println!();
    println!("Project documentation:");
    println!("  https://github.com/AndrejOrsula/atune");
}
