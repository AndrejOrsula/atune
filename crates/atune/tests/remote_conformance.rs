//! `RemoteStorage` against the shared [`Storage`] conformance suite, over a real
//! loopback TCP connection — the backend's acceptance test.
//!
//! This is the same battery `MemStorage` (the oracle), `JournalStorage` and
//! `SqliteStorage` pass, run **unchanged** through the exported
//! `storage_conformance_tests!` macro, over the wire. Passing it proves the
//! protocol preserves every invariant — including the typed-error cases
//! (`Incompatible { param }`, lost-race `Ok(false)`) and the non-finite float
//! round-trips (checks 26 and 19), which are exactly what a "subtly lossy
//! translation" would break.
//!
//! The conformance factory returns a `Box<dyn Storage>` with nowhere to park a
//! guard, so each `fresh()` is a [`RemoteStorage::serve_embedded`] that owns its
//! server and shuts it down on drop — the suite file stays untouched.

#![cfg(feature = "remote")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "an integration test may panic and compare exact values"
)]

use atune::storage::RemoteStorage;
use atune_core::storage::{MemStorage, Storage};
use std::sync::Arc;

mod conformance {
    //! The storage conformance suite, unchanged, against a fresh embedded
    //! server per check — each wrapping its own `MemStorage`, reached over a
    //! loopback socket, so the wire path is exercised end to end.

    #![allow(clippy::unwrap_used, reason = "the factory may panic in a test")]

    use super::{Arc, MemStorage, RemoteStorage};
    use atune_core::storage::Storage;

    fn fresh() -> Box<dyn Storage> {
        Box::new(
            RemoteStorage::serve_embedded(Arc::new(MemStorage::new()))
                .expect("bind an embedded loopback server"),
        ) as Box<dyn Storage>
    }

    atune_core::storage_conformance_tests!(fresh);
}

/// Guards against the concurrent conformance checks silently degrading to no-ops
/// in the build that is actually gated (mirrors the sqlite suite's guard).
#[test]
fn the_gated_build_really_runs_the_concurrent_checks() {
    assert!(
        atune_core::storage::conformance::runs_concurrent_checks(),
        "this build must exercise the racy invariants over the wire, not skip them"
    );
}

/// Belt-and-braces beyond conformance check 26: the non-finite trio survives
/// `report`/`set_values` → `get_trial` verbatim across the socket.
#[test]
fn non_finite_values_round_trip_over_the_wire() {
    use atune_core::study::StudyConfig;
    use atune_core::trial::TrialState;

    let storage = RemoteStorage::serve_embedded(Arc::new(MemStorage::new())).unwrap();
    let study = storage
        .create_study(StudyConfig::new("wire-floats"))
        .unwrap();
    let trial = storage.create_trial(study, None).unwrap();
    storage
        .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
        .unwrap();

    storage
        .report(trial.id, 0, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY])
        .unwrap();
    storage.set_values(trial.id, &[f64::NAN]).unwrap();

    let frozen = storage.get_trial(trial.id).unwrap();
    let (_step, reported) = &frozen.intermediates[0];
    assert!(reported[0].is_nan(), "NaN must survive: {reported:?}");
    assert_eq!(reported[1], f64::INFINITY);
    assert_eq!(reported[2], f64::NEG_INFINITY);
    assert!(
        frozen.values.as_ref().unwrap()[0].is_nan(),
        "a NaN objective value must survive verbatim"
    );

    // …and through `sync`, which assembles the snapshot by a different payload.
    let (deltas, _) = storage
        .sync(study, atune_core::storage::Cursor::BEGIN)
        .unwrap();
    assert!(deltas[0].trial.values.as_ref().unwrap()[0].is_nan());
}

/// FIX B: a non-finite `MeanMinusStd` risk-aversion λ is rejected *identically*
/// by the in-process `MemStorage` and the `RemoteStorage` proxy — an
/// `InvalidSpace` error, not a wire-level "malformed request" — so the proxy
/// stays faithful and the undeserializable `null` λ never reaches the socket.
#[test]
fn a_non_finite_lambda_is_rejected_on_both_backends() {
    use atune_core::error::Error;
    use atune_core::seed_protocol::{Aggregate, SeedProtocol};
    use atune_core::study::StudyConfig;

    let cfg = StudyConfig::new("risk")
        .with_seed_protocol(SeedProtocol::new().with_aggregate(Aggregate::MeanMinusStd(f64::NAN)));

    let mem = MemStorage::new();
    assert!(
        matches!(mem.create_study(cfg.clone()), Err(Error::InvalidSpace(_))),
        "the in-process backend must reject a non-finite λ"
    );

    let remote = RemoteStorage::serve_embedded(Arc::new(MemStorage::new())).unwrap();
    assert!(
        matches!(remote.create_study(cfg), Err(Error::InvalidSpace(_))),
        "the remote proxy must reject a non-finite λ with the same typed error"
    );
}

/// FIX A: a framing error on a response poisons the connection, so a follow-up
/// call fails fast with a broken-connection error rather than ever returning a
/// *misaligned* read — some other response's body as this call's `Ok`.
///
/// A deliberately broken raw server completes the handshake, then answers the
/// first request with a **torn** frame (bytes, no terminating newline) and
/// closes. The client must (1) surface a clean error for that call and (2) never
/// touch the socket again, returning the same trial's data or a broken-connection
/// error — never a different call's data.
#[test]
fn a_framing_error_poisons_the_connection_and_never_returns_misaligned_data() {
    use atune::id::StudyId;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut writer = stream.try_clone().unwrap();
        let mut reader = BufReader::new(stream);

        // Handshake: read the ClientHello line, accept it.
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        writer
            .write_all(b"{\"atune_wire\":1,\"accepted\":true}\n")
            .unwrap();
        writer.flush().unwrap();

        // First request: read it, then answer with an *unterminated* frame and
        // drop the socket so the client hits EOF mid-frame — a framing error.
        line.clear();
        reader.read_line(&mut line).unwrap();
        writer.write_all(b"{\"Ok\":{\"StudyConfig\":").unwrap();
        writer.flush().unwrap();
    });

    let client = RemoteStorage::connect(addr).expect("handshake with the broken server");

    // The first call meets the torn frame: a clean error, not a hang or panic.
    let first = client.study_config(StudyId::new(1));
    assert!(
        first.is_err(),
        "a torn response must be a clean error: {first:?}"
    );

    // The second call must fail fast as broken — never a misaligned read.
    let err = client
        .study_config(StudyId::new(2))
        .expect_err("a poisoned connection must fail fast, not read a stale frame");
    assert!(
        err.to_string().contains("broken"),
        "the poisoned connection must report itself broken, got: {err}"
    );

    handle.join().unwrap();
}
