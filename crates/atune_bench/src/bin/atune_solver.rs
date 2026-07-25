#![forbid(unsafe_code)]
//! `atune-solver` — the kurobako solver adapter.
//!
//! Speaks kurobako's newline-delimited JSON solver protocol on stdin/stdout so
//! that Optuna's `kurobako` harness can drive atune as a solver:
//!
//! ```text
//! kurobako solver --name atune-tpe command -- atune-solver --sampler tpe
//! ```
//!
//! generates the solver recipe (the `--` is required, or kurobako swallows the
//! program's own flags); kurobako then spawns this program and exchanges one
//! JSON message per line. The whole protocol lives in
//! [`atune_bench::kurobako`]; this binary is just the stdio pump around it.
//!
//! # Flags
//!
//! - `--sampler <random|sobol|qmc|tpe|gp|cmaes|auto>` (default `tpe`) — which
//!   sampler every session runs. `qmc` is an alias of `sobol`; `gp` is the
//!   GP-EI sampler, `cmaes` the CMA-ES one, and `auto` the rule-based
//!   picker (which can resolve to an exhaustive `Grid` — see
//!   [`atune_bench::kurobako`] for what the adapter does when a grid runs out).
//! - `--budget <trials>` (default [`DEFAULT_BUDGET_TRIALS`]) — the trial budget
//!   the recipe will actually run. **kurobako never transmits its budget to a
//!   solver**, so it cannot be discovered; only `--sampler auto` reads it (its
//!   rule ladder is budget-dependent), and for every other sampler it is inert.
//!   A recipe that runs `kurobako studies --budget 200` should pass
//!   `--budget 200` here too, or `auto` decides for the wrong study.
//!
//! All translation, sampling and history live in the library, so this file stays
//! a thin, untestable-by-nature I/O shell while the logic is unit-tested next to
//! the protocol (and the binary itself is driven end to end by
//! `tests/solver_cli.rs` and `tests/kurobako_wire.rs`).

use atune_bench::SamplerKind;
use atune_bench::kurobako::{Adapter, DEFAULT_BUDGET_TRIALS, SolverMessage};
use atune_core::study::Budget;
use std::io::{BufRead, Write};
use std::process::ExitCode;

/// The one-line usage string, also printed for `--help`.
///
/// Lists every label [`SamplerKind::parse`] accepts, `qmc` included: a flag the
/// parser takes but the help hides is a flag nobody can discover, and the README
/// documents it.
const USAGE: &str = "usage: atune-solver \
    [--sampler random|sobol|qmc|tpe|gp|cmaes|auto] [--budget <trials>]";

/// Everything the command line can say.
#[derive(Debug, Clone, Copy)]
struct Options {
    /// The sampler every session runs.
    kind: SamplerKind,
    /// The declared trial budget, read only by `--sampler auto`.
    budget: u64,
}

/// Reads the flags, defaulting to TPE and [`DEFAULT_BUDGET_TRIALS`].
///
/// Hand-rolled rather than `clap`: two flags do not justify a dependency on the
/// benchmark path, and the error strings are the whole user interface here.
fn parse_options() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let mut options = Options {
        kind: SamplerKind::Tpe,
        budget: DEFAULT_BUDGET_TRIALS,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--sampler" | "-s" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--sampler needs a value".to_owned())?;
                options.kind = SamplerKind::parse(&value).map_err(|bad| {
                    format!("unknown sampler `{bad}` (want random|sobol|qmc|tpe|gp|cmaes|auto)")
                })?;
            }
            "--budget" | "-b" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--budget needs a value".to_owned())?;
                let trials: u64 = value
                    .parse()
                    .map_err(|_| format!("invalid budget `{value}` (want a trial count)"))?;
                // A zero budget describes a study that runs no trials, which no
                // recipe means; rejecting it keeps `auto`'s rule ladder from
                // being handed a shape that cannot occur.
                if trials == 0 {
                    return Err("--budget must be at least 1".to_owned());
                }
                options.budget = trials;
            }
            "--help" | "-h" => return Err(USAGE.to_owned()),
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }
    Ok(options)
}

/// The stdio message loop.
fn run() -> Result<(), String> {
    let options = parse_options()?;
    let mut adapter = Adapter::new(options.kind).with_budget(Budget::trials(options.budget));

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    // Announce the solver spec first — kurobako reads exactly one spec message
    // before anything else.
    send(&mut out, &adapter.spec_message())?;

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("stdin read failed: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let message: SolverMessage = serde_json::from_str(&line)
            .map_err(|e| format!("could not decode a message: {e}: {line}"))?;
        if let Some(reply) = adapter.handle(message) {
            send(&mut out, &reply)?;
        }
    }
    Ok(())
}

/// Writes one message as a single JSON line and flushes it, matching kurobako's
/// framing (one message per line, flushed so the harness is never blocked).
fn send(out: &mut impl Write, message: &SolverMessage) -> Result<(), String> {
    let json = serde_json::to_string(message).map_err(|e| format!("could not encode: {e}"))?;
    out.write_all(json.as_bytes())
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush())
        .map_err(|e| format!("stdout write failed: {e}"))
}

/// Runs the loop, reporting any error on stderr with a non-zero exit code.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("atune-solver: {err}");
            ExitCode::FAILURE
        }
    }
}
