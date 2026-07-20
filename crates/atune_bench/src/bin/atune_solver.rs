#![forbid(unsafe_code)]
//! `atune-solver` — the kurobako solver adapter.
//!
//! Speaks kurobako's newline-delimited JSON solver protocol on stdin/stdout so
//! that Optuna's `kurobako` harness can drive atune as a solver:
//!
//! ```text
//! kurobako solver command atune-solver --sampler tpe
//! ```
//!
//! generates the solver recipe; kurobako then spawns this program and exchanges
//! one JSON message per line. The whole protocol lives in
//! [`atune_bench::kurobako`]; this binary is just the stdio pump around it.
//!
//! Flags: `--sampler <random|sobol|qmc|tpe>` (default `tpe`). All translation,
//! sampling and history live in the library, so this file stays a thin,
//! untestable-by-nature I/O shell while the logic is unit-tested next to the
//! protocol.

use atune_bench::SamplerKind;
use atune_bench::kurobako::{Adapter, SolverMessage};
use std::io::{BufRead, Write};
use std::process::ExitCode;

/// Reads `--sampler <kind>` from the arguments, defaulting to TPE.
fn parse_sampler() -> Result<SamplerKind, String> {
    let mut args = std::env::args().skip(1);
    let mut kind = SamplerKind::Tpe;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--sampler" | "-s" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--sampler needs a value".to_owned())?;
                kind = SamplerKind::parse(&value)
                    .map_err(|bad| format!("unknown sampler `{bad}` (want random|sobol|tpe)"))?;
            }
            "--help" | "-h" => {
                return Err("usage: atune-solver [--sampler random|sobol|tpe]".to_owned());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }
    Ok(kind)
}

/// The stdio message loop.
fn run() -> Result<(), String> {
    let kind = parse_sampler()?;
    let mut adapter = Adapter::new(kind);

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
