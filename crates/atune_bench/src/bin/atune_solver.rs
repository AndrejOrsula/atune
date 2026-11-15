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
//!   GP-EI sampler, `cmaes` the CMA-ES one, and `auto` the rule-based picker
//!   (which can resolve to an exhaustive `Grid` — see [`atune_bench::kurobako`]
//!   for what the adapter does when a grid runs out).
//! - `--budget <trials>` (default `DEFAULT_BUDGET_TRIALS`, 100) — the trial budget
//!   the recipe will actually run. **kurobako never transmits its budget to a
//!   solver**, so it cannot be discovered; only `--sampler auto` reads it (its
//!   rule ladder is budget-dependent), and for every other sampler it is inert.
//!   A recipe that runs `kurobako studies --budget 200` should pass
//!   `--budget 200` here too, or `auto` decides for the wrong study.
//! - `--opt-in <setting>` (repeatable; none by default) — switches on one of
//!   the sampler's off-by-default settings: `scramble`, `halton` (sobol);
//!   `ard`, `mixed-space` (gp); `active`, `separable`, `margin` (cmaes);
//!   `gp-cost-budget` (auto). An on-by-default setting is accepted as a no-op.
//!   A setting of another sampler is an error, as is `separable` with
//!   `margin`.
//! - `--opt-out <setting>` (repeatable; none by default) — switches off one of
//!   the sampler's on-by-default settings, restoring that part of its earlier
//!   default: `log-scoring`, `multivariate`, `discrete-kernels`,
//!   `linear-split`, `optuna-bandwidth`, `sharpening` (tpe); `schema-order`
//!   (sobol); `optuna-search` (gp); `optuna-init` (cmaes). An off-by-default
//!   setting, or one also given to `--opt-in`, is an error.
//!
//!   Without either flag, seeded output is the samplers' defaults, unchanged.
//! - `--gp-cost-budget <units>` — `gp-cost-budget` with an explicit budget
//!   instead of `DEFAULT_GP_COST_BUDGET` (`--sampler auto` only).
//!
//! Flag parsing ([`atune_bench::kurobako::SolverArgs`]), translation, sampling
//! and history live in the library, so this file stays a thin,
//! untestable-by-nature I/O shell while the logic is unit-tested next to the
//! protocol (and the binary itself is driven end to end by
//! `tests/solver_cli.rs` and `tests/kurobako_wire.rs`).

use atune_bench::kurobako::{SolverArgs, SolverMessage};
use std::io::{BufRead, Write};
use std::process::ExitCode;
use std::{env, io};

/// The stdio message loop.
fn run() -> Result<(), String> {
    let mut adapter = SolverArgs::parse(env::args().skip(1))?.adapter();

    let stdin = io::stdin();
    let stdout = io::stdout();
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
