//! Drives the real `atune-solver` binary through a simulated kurobako session.
//!
//! The [`kurobako`](atune_bench::kurobako) unit tests cover the message logic;
//! this covers the *binary* — argument parsing, the startup spec, and the
//! newline-delimited framing on stdin/stdout — end to end, without needing the
//! kurobako binary itself. The sessions here are hand-written, so they can probe
//! shapes a real run happens not to produce (a categorical domain, an
//! unevaluable `tell`); `kurobako_wire.rs` is the complement, replaying the
//! exact bytes kurobako 0.2.10 really sent.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "an integration test may panic and check exact encoded values"
)]

use std::io::Write;
use std::process::{Command, Stdio};

/// Feeds `lines` to `atune-solver --sampler <sampler>` and returns its stdout
/// lines (the startup spec plus one reply per call).
fn run_session(sampler: &str, lines: &[&str]) -> Vec<String> {
    let exe = env!("CARGO_BIN_EXE_atune-solver");
    let mut child = Command::new(exe)
        .args(["--sampler", sampler])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn atune-solver");

    {
        let mut stdin = child.stdin.take().expect("stdin");
        for line in lines {
            writeln!(stdin, "{line}").expect("write line");
        }
        // Dropping stdin closes it, so the solver's read loop reaches EOF and
        // exits after draining the input.
    }

    let output = child.wait_with_output().expect("wait");
    assert!(
        output.status.success(),
        "solver exited with {:?}",
        output.status
    );
    String::from_utf8(output.stdout)
        .expect("utf8")
        .lines()
        .map(str::to_owned)
        .collect()
}

/// A full create -> ask -> tell -> ask -> drop session over the real binary,
/// exercising all three parameter kinds (continuous, discrete, categorical).
#[test]
fn the_binary_speaks_the_protocol_end_to_end() {
    let create = r#"{"type":"CREATE_SOLVER_CAST","solver_id":0,"random_seed":42,"problem":{"name":"p","params_domain":[{"name":"x","range":{"type":"CONTINUOUS","low":-5.0,"high":5.0},"distribution":"UNIFORM"},{"name":"n","range":{"type":"DISCRETE","low":0,"high":4},"distribution":"UNIFORM"},{"name":"opt","range":{"type":"CATEGORICAL","choices":["adam","sgd"]},"distribution":"UNIFORM"}],"values_domain":[{"name":"obj","range":{"type":"CONTINUOUS"},"distribution":"UNIFORM"}],"steps":1}}"#;

    let out = run_session(
        "tpe",
        &[
            create,
            r#"{"type":"ASK_CALL","solver_id":0,"next_trial_id":0}"#,
            r#"{"type":"TELL_CALL","solver_id":0,"trial":{"id":0,"values":[1.5],"current_step":1}}"#,
            r#"{"type":"ASK_CALL","solver_id":0,"next_trial_id":1}"#,
            r#"{"type":"DROP_SOLVER_CAST","solver_id":0}"#,
        ],
    );

    // Line 0: the startup spec.
    assert!(
        out[0].contains(r#""type":"SOLVER_SPEC_CAST""#),
        "{}",
        out[0]
    );
    assert!(out[0].contains(r#""name":"atune-tpe""#), "{}", out[0]);

    // Line 1: the first ask reply — trial id 0, three params, counter to 1.
    let ask0: serde_json::Value = serde_json::from_str(&out[1]).unwrap();
    assert_eq!(ask0["type"], "ASK_REPLY");
    assert_eq!(ask0["trial"]["id"], 0);
    assert_eq!(ask0["next_trial_id"], 1);
    let params = ask0["trial"]["params"].as_array().unwrap();
    assert_eq!(params.len(), 3, "one value per domain variable");
    // x is a continuous float in range; n is one of {0,1,2,3}; opt is {0,1}.
    let x = params[0].as_f64().unwrap();
    assert!((-5.0..=5.0).contains(&x), "x = {x} out of range");
    let n = params[1].as_f64().unwrap();
    assert!((0.0..=3.0).contains(&n) && n.fract() == 0.0, "n = {n}");
    let opt = params[2].as_f64().unwrap();
    assert!(opt == 0.0 || opt == 1.0, "opt index = {opt}");

    // Line 2: tell acknowledged.
    assert!(out[2].contains(r#""type":"TELL_REPLY""#), "{}", out[2]);

    // Line 3: the second ask reply — id 1, counter to 2.
    let ask1: serde_json::Value = serde_json::from_str(&out[3]).unwrap();
    assert_eq!(ask1["trial"]["id"], 1);
    assert_eq!(ask1["next_trial_id"], 2);

    assert_eq!(out.len(), 4, "spec + ask + tell + ask, nothing more");
}

/// A `--sampler random` session over the binary produces in-range points too,
/// and an unevaluable `tell` (empty values) is accepted rather than rejected.
#[test]
fn the_random_sampler_binary_accepts_an_unevaluable_tell() {
    let create = r#"{"type":"CREATE_SOLVER_CAST","solver_id":3,"random_seed":7,"problem":{"name":"p","params_domain":[{"name":"lr","range":{"type":"CONTINUOUS","low":1e-5,"high":1e-1},"distribution":"LOG_UNIFORM"}],"values_domain":[{"name":"obj","range":{"type":"CONTINUOUS"},"distribution":"UNIFORM"}],"steps":1}}"#;
    let out = run_session(
        "random",
        &[
            create,
            r#"{"type":"ASK_CALL","solver_id":3,"next_trial_id":0}"#,
            r#"{"type":"TELL_CALL","solver_id":3,"trial":{"id":0,"values":[],"current_step":1}}"#,
        ],
    );
    assert!(out[0].contains(r#""name":"atune-random""#), "{}", out[0]);
    let ask: serde_json::Value = serde_json::from_str(&out[1]).unwrap();
    let lr = ask["trial"]["params"][0].as_f64().unwrap();
    assert!(
        (1e-5..=1e-1).contains(&lr),
        "log-uniform lr = {lr} out of range"
    );
    assert!(
        out[2].contains(r#""type":"TELL_REPLY""#),
        "unevaluable tell ok"
    );
}
