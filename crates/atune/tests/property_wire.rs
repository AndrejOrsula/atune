//! The remote wire protocol under **arbitrary bytes on the socket**.
//!
//! A `RemoteStorage` client reads whatever arrives on a TCP connection. It has
//! no cryptographic proof that the peer is a well-behaved `atune serve`, and the
//! security posture is explicit that identity is the network's job — so the
//! bytes that come back are externally shaped input in the strongest sense, and
//! the client's obligation is not to *trust* them but to survive them.
//!
//! `remote_conformance.rs` pins the specific misbehaviours somebody thought of:
//! a handshake that omits the lifecycle capability, one that claims a newer
//! grammar, and one torn response frame. Each is a single hand-written byte
//! string. These properties instead put a **mutating proxy** between the client
//! and a real `atune::remote::serve`, and let a generated recipe decide which
//! response frame to damage and how — truncate it, flip a byte in it, take away
//! its terminating newline, send it twice, staple garbage to it, or replace it
//! wholesale with arbitrary bytes.
//!
//! # The two claims
//!
//! - **Never a wrong `Ok`.** Every call the client answers successfully is
//!   checked against the *real backend the server wraps*, which this test holds
//!   an `Arc` to. That oracle is what makes "wrong" checkable at all: a
//!   desynchronised stream that hands call *n + 1* the response to call *n* is
//!   the failure mode the frame cap and the poison-on-broken-stream rules exist
//!   to prevent, and it is invisible to any test that only asserts `is_err()`.
//! - **A well-formed frame round-trips.** With the proxy passing bytes through
//!   untouched, arbitrary parameter values, objective values and intermediate
//!   reports — including the non-finite ones the protocol encodes as strings —
//!   must come back bit for bit.
//!
//! Neither property ever asserts that a mutation *must* be detected. It cannot:
//! a byte flipped inside a JSON number yields a different, perfectly valid
//! number, and no amount of framing discipline can tell that from what the
//! server meant to say. What the client owes its caller is that it never
//! confuses one call's answer for another's, and never panics.

#![cfg(feature = "remote")]
#![expect(clippy::unwrap_used, reason = "integration test helpers may unwrap")]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact values"
)]

use atune::remote;
use atune::storage::RemoteStorage;
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Assignment, Distribution, ParamValue};
use atune_core::storage::{Cursor, MemStorage, ParamWrite, Storage};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::{FrozenTrial, Intermediate, TrialState};
use proptest::arbitrary;
use proptest::prelude::{
    Just, ProptestConfig, Strategy, TestCaseError, prop, prop_assert, prop_assert_eq, prop_oneof,
    proptest,
};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::{io, slice};

// =========================================================================
// case counts
// =========================================================================

/// Cases per property.
///
/// A case is not cheap here: it binds two loopback listeners, spawns a server
/// and a proxy thread, completes a TCP handshake and then runs an eight-call
/// script over it. Both properties together measure at ~0.09 s, and more cases
/// stop paying for themselves quickly, because the interesting axis is the
/// *mutation kind* (eight of them) rather than the raw number of connections.
///
/// A coverage tally taken while developing, printed once over these 40 cases
/// and then deleted, says the mix is doing real work rather than failing
/// uniformly: 7 cases complete all eight calls successfully (the damaged frame
/// index fell past the end of the script), 2 fail all eight, and the remaining
/// 31 fail at every intermediate point — 1 call in, 2, 3, 4, 5, 6 and 7 — so a
/// mutation is being met at every stage of the exchange rather than only at the
/// handshake. Eight of the 40 trip the byte-flip carve-out
/// ([`PAYLOAD_INTEGRITY_IS_THE_TRANSPORTS`]) — measured, not estimated — so 32
/// assert the full value claim, and all 40 assert the no-panic half and the
/// did-the-backend-really-do-it half, which are carved out for nothing. A
/// surplus-frame carve-out used to take four more on top of that; wire 4's
/// per-call sequence number closed the defect behind it, so it has been deleted
/// and those four now assert the full claim too.
const CASES: u32 = 40;

// =========================================================================
// the fixture: a real server, and a proxy that damages one response
// =========================================================================

/// What to do to the chosen response frame.
///
/// Every variant is something a real peer could put on a socket: a server that
/// died mid-write, a corrupted link, a buggy or hostile implementation, a
/// middlebox that re-framed the stream. The recipe names the *frame index* too,
/// and index 0 is the handshake — so `connect` itself is under test, not only
/// the calls after it.
#[derive(Debug, Clone)]
enum Mutation {
    /// Pass everything through untouched: the round-trip case.
    None,
    /// Keep a fraction of the frame, terminator included or not.
    Truncate(u16),
    /// Change one byte in place, leaving the framing intact.
    FlipByte { at: u16, to: u8 },
    /// Deliver the frame without its terminating newline.
    DropNewline,
    /// Deliver the same frame twice — the classic way to desynchronise a
    /// request/response stream that has no message ids.
    Duplicate,
    /// Append arbitrary bytes after the terminator.
    AppendGarbage(Vec<u8>),
    /// Replace the frame with arbitrary bytes.
    Replace(Vec<u8>),
    /// Answer with nothing at all and hang up.
    Silence,
}

#[derive(Debug, Clone)]
struct Recipe {
    /// Which response frame to damage; 0 is the handshake.
    nth: u8,
    mutation: Mutation,
}

/// The one mutation class the "never a wrong `Ok`" claim is **not** asserted
/// for, and why.
///
/// # The carve-out that used to sit beside this one
///
/// A peer that delivers *two* newline-terminated frames where one was expected
/// used to desynchronise `RemoteStorage` permanently and silently: the client
/// poisoned on an I/O or framing failure, but a frame that read cleanly into the
/// wrong `Payload` was treated as leaving the stream aligned — true of a mangled
/// body, false of a surplus frame. Because `report`, `write_params`,
/// `set_values`, `set_error`, `heartbeat` and `put_state` all answer with
/// `Payload::Unit`, the shifted response type-checked and the call returned
/// `Ok(())` for work the server never did.
///
/// Wire 4's per-call sequence number fixed it — `Connection::exchange` poisons
/// on a number it did not ask for — so that carve-out, and the proxy bookkeeping
/// that fed it, are gone, and the four-in-forty cases it exempted now assert the
/// full claim. It is pinned by
/// [`a_surplus_response_frame_must_not_make_a_later_call_return_another_calls_ok`],
/// which is deterministic and passes. Deleting a carve-out once its own stated
/// removal condition is met is the point of recording that condition: one left
/// behind quietly weakens the property it is attached to, and goes on reading as
/// a defect that is still open.
///
/// # This one is different, and permanent
///
/// It is not a defect waiting for a fix in `src/`. It is a claim this protocol
/// cannot make.
///
/// [`Mutation::FlipByte`] changes one byte in place. When that byte lands inside
/// a JSON *numeric literal* the frame still parses, the number is still a valid
/// `f64`, and the value is still inside the distribution the client checks it
/// against — so the client returns it, correctly, because nothing in a
/// newline-delimited JSON stream distinguishes `0.00392156862745098` from the
/// `0.00390156862745098` a single flipped digit leaves behind. Proptest found
/// exactly that: `FlipByte { at: 18107, to: 48 }` (ASCII `'0'`) on the
/// `get_trial` response, with every other field of the trial — the objective
/// `1.3246279645011383e240` included — round-tripping bit for bit, which is
/// itself the proof that the stream stayed aligned and only that byte changed.
///
/// Detecting it needs a per-frame integrity check the wire does not have and
/// deliberately does not have: the documented deployment is loopback or a
/// private VPN protected by firewall/cloud/network ACLs or an mTLS proxy. TCP
/// owns delivery integrity on those transports; `atune` supplies no
/// authentication identity (`crates/atune/src/remote/wire.rs`, `IO_TIMEOUT`'s
/// posture note). Adding a checksum would make the claim literally true at the
/// cost of a
/// [`WIRE_VERSION`](atune::remote) bump and a hash per frame, for a failure mode
/// TCP's own checksum already covers on the transports named.
///
/// Three successive counterexamples are what fixed the scope of this carve-out,
/// and they are worth recording because each one killed a narrower version of
/// it:
///
/// 1. a flipped digit inside a **number** — `lr` arrived as
///    `0.00390156862745098`;
/// 2. a flipped byte inside a **string value** — `'#'` landed in a parameter
///    *name*, so `"lr"` arrived as `"#r"` and its distribution lookup missed;
/// 3. a flipped byte inside a **field name** — the key stopped spelling
///    `values`, serde ignored the now-unknown field, and the trial arrived with
///    `values: None` where the backend holds `Some`.
///
/// Attempt three is the one that settles it. Content, the names content is filed
/// under, and the *presence* of a field are all carried by literals, and every
/// literal is one byte away from a different literal that still parses. There is
/// no subset of a JSON payload that survives an arbitrary byte flip, so there is
/// no weaker content oracle to fall back to — only no content oracle at all.
///
/// That costs less than it appears. `FlipByte` "changes one byte in place,
/// leaving the framing intact", so it is the one mutation that *cannot*
/// misalign the stream: frame boundaries are untouched, and the single case that
/// would touch one — a flip landing on the terminating newline — merges two
/// frames into text that is no longer valid JSON, so the call fails and there is
/// no `Ok` to check anyway. Misalignment is what the value half of this property
/// exists to catch, and every mutation class that can actually cause it —
/// `Truncate`, `Duplicate`, `NoNewline`, `Replace`, `Silence` — still asserts
/// [`canon`] equality at full strength.
///
/// So under `FlipByte`, and under `FlipByte` alone, the two trial-content
/// oracles are skipped. Everything else about the case still runs: the client
/// must not panic, the calls it reports as successful must still be ones the
/// backend actually performed, and every other mutation is unaffected.
///
/// Counterexamples 1 and 3 are checked in beside this file so the carve-out is
/// re-run every time rather than rediscovered. Note when adding to them that a
/// seed found by raising `PROPTEST_CASES` into the thousands may not be a
/// counterexample at all: each case binds a fresh loopback server, and a few
/// thousand in a row exhaust the ephemeral port range, which proptest records as
/// a failure shrinking to the most trivial input there is. At the shipped
/// [`CASES`] that cannot happen.
///
/// # Its expiry check
///
/// Unlike the surplus-frame carve-out this one replaced, it does not depend on a
/// human noticing that its premise has lapsed:
/// [`the_byte_flip_carve_out_is_still_load_bearing`] asserts that a single
/// flipped digit still reaches a caller as a different, plausible value. If the
/// wire ever gains a per-frame integrity check, that test fails and names this
/// constant and the `flipped_a_byte` branch as the things to delete.
const PAYLOAD_INTEGRITY_IS_THE_TRANSPORTS: &str =
    "a byte flip inside a numeric literal is undetectable without a frame checksum";

fn garbage() -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(arbitrary::any::<u8>(), 0..64)
}

fn mutation_strategy() -> impl Strategy<Value = Mutation> {
    prop_oneof![
        // A little weight on the identity so the mutating property also keeps
        // proving that the *unmutated* path still works end to end; if that
        // ever broke, every other case would pass vacuously.
        1 => Just(Mutation::None),
        3 => arbitrary::any::<u16>().prop_map(Mutation::Truncate),
        3 => (arbitrary::any::<u16>(), arbitrary::any::<u8>()).prop_map(|(at, to)| Mutation::FlipByte { at, to }),
        2 => Just(Mutation::DropNewline),
        2 => Just(Mutation::Duplicate),
        2 => garbage().prop_map(Mutation::AppendGarbage),
        3 => garbage().prop_map(Mutation::Replace),
        1 => Just(Mutation::Silence),
    ]
}

fn recipe_strategy() -> impl Strategy<Value = Recipe> {
    // The script issues eight calls, so with the handshake there are nine
    // frames; the range runs past that so "no frame is ever damaged" is also a
    // generated case.
    (0u8..11, mutation_strategy()).prop_map(|(nth, mutation)| Recipe { nth, mutation })
}

/// Applies the recipe to one frame, returning the bytes to send.
///
/// The frame arrives with its terminating newline.
fn damage(frame: &[u8], mutation: &Mutation) -> Vec<u8> {
    match mutation {
        Mutation::None => frame.to_vec(),
        Mutation::Truncate(fraction) => {
            let keep = usize::from(*fraction) * (frame.len() + 1) / (usize::from(u16::MAX) + 1);
            frame[..keep.min(frame.len())].to_vec()
        }
        Mutation::FlipByte { at, to } => flip_byte(frame, *at, *to),
        Mutation::DropNewline => drop_newline(frame),
        Mutation::Duplicate => {
            let mut bytes = frame.to_vec();
            bytes.extend_from_slice(frame);
            bytes
        }
        Mutation::AppendGarbage(extra) => {
            let mut bytes = frame.to_vec();
            bytes.extend_from_slice(extra);
            bytes
        }
        Mutation::Replace(bytes) => bytes.clone(),
        Mutation::Silence => Vec::new(),
    }
}

fn drop_newline(frame: &[u8]) -> Vec<u8> {
    let mut bytes = frame.to_vec();
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
    }
    bytes
}

fn flip_byte(frame: &[u8], at: u16, to: u8) -> Vec<u8> {
    let mut bytes = frame.to_vec();
    if bytes.is_empty() {
        return bytes;
    }
    let index = usize::from(at) * bytes.len() / (usize::from(u16::MAX) + 1);
    // A byte replaced by itself is not a fault.
    bytes[index] = if bytes[index] == to {
        to.wrapping_add(1)
    } else {
        to
    };
    bytes
}

/// A loopback proxy that forwards complete frames and damages exactly one
/// response on the way back.
struct MutatingProxy {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MutatingProxy {
    fn spawn(backend_addr: SocketAddr, recipe: Recipe) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::SeqCst) {
                let Ok((client, _)) = listener.accept() else {
                    continue;
                };
                if stop_flag.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(backend) = TcpStream::connect(backend_addr) else {
                    continue;
                };
                let _ = pump(client, backend, &recipe);
            }
        });
        Self {
            addr,
            stop,
            handle: Some(handle),
        }
    }

    fn addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for MutatingProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Forwards request frames verbatim and response frames through [`damage`].
///
/// The one rule that is not "pass it on" exists to keep the test from wedging:
/// if the bytes handed to the client do not end in a newline, the client's
/// framed read can never complete, and the connection is closed so it sees a
/// clean EOF instead of blocking on the protocol's (deliberately generous)
/// 300-second I/O timeout. Everything that *is* newline-terminated keeps
/// flowing, which is the interesting half — that is where a leftover or
/// duplicated frame gets a chance to be mistaken for the next call's answer.
fn pump(client: TcpStream, backend: TcpStream, recipe: &Recipe) -> io::Result<()> {
    let mut client_reader = BufReader::new(client.try_clone()?);
    let mut client_writer = client;
    let mut backend_reader = BufReader::new(backend.try_clone()?);
    let mut backend_writer = backend;

    let mut nth = 0_u8;
    loop {
        // Every exchange is client-first, the handshake included: the client
        // opens with a `ClientHello` line and the server answers it. Frame 0 is
        // therefore the *handshake response*, not an unsolicited greeting.
        if !pump_frame(
            &mut client_reader,
            &mut client_writer,
            &mut backend_reader,
            &mut backend_writer,
            recipe,
            nth,
        )? {
            return Ok(());
        }
        nth = nth.saturating_add(1);
    }
}

fn pump_frame(
    client_reader: &mut impl BufRead,
    client_writer: &mut impl Write,
    backend_reader: &mut impl BufRead,
    backend_writer: &mut impl Write,
    recipe: &Recipe,
    nth: u8,
) -> io::Result<bool> {
    let Some(request) = read_frame(client_reader)? else {
        return Ok(false);
    };
    backend_writer.write_all(&request)?;
    backend_writer.flush()?;
    let Some(response) = read_frame(backend_reader)? else {
        return Ok(false);
    };
    let bytes = if nth == recipe.nth {
        damage(&response, &recipe.mutation)
    } else {
        response
    };
    write_response(client_writer, &bytes)
}

fn read_frame(reader: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut frame = Vec::new();
    if reader.read_until(b'\n', &mut frame)? == 0 {
        return Ok(None);
    }
    Ok(Some(frame))
}

fn write_response(writer: &mut impl Write, bytes: &[u8]) -> io::Result<bool> {
    let terminated = bytes.last() == Some(&b'\n');
    writer.write_all(bytes)?;
    writer.flush()?;
    Ok(terminated)
}

/// A fresh backend behind a fresh server behind a fresh proxy.
///
/// The returned `Arc<MemStorage>` is the **oracle**: it is the very storage the
/// server mutates, so anything the client claims can be checked against what
/// actually happened rather than against a prediction.
fn fixture(recipe: Recipe) -> (Arc<MemStorage>, MutatingProxy) {
    let backend = Arc::new(MemStorage::new());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let backend_addr = listener.local_addr().unwrap();
    let served: Arc<dyn Storage> = Arc::<MemStorage>::clone(&backend);
    thread::spawn(move || remote::serve(served, listener));
    (backend, MutatingProxy::spawn(backend_addr, recipe))
}

// =========================================================================
// the oracle
// =========================================================================

/// A trial as a canonical string.
///
/// `Debug` rather than `PartialEq` because the generated histories deliberately
/// carry `NaN`, which is not equal to itself; the rendering also keeps `-0.0`
/// distinct from `0.0`, which is what a bit-exactness claim needs.
fn canon(trial: &FrozenTrial) -> String {
    format!("{trial:?}")
}

/// The values a generated case sends, chosen to exercise the wire's float
/// encoding rather than to look realistic.
///
/// The protocol routes every float through a `WireF64` that encodes non-finite
/// values as *strings*, because JSON has no way to write them — so the
/// interesting inputs are precisely the ones a "sensible" generator would
/// exclude. Subnormals and the extremes are in for the same reason: they are
/// where a shortest-round-trip renderer and an approximate parser disagree.
fn wire_floats() -> impl Strategy<Value = f64> {
    prop_oneof![
        6 => arbitrary::any::<f64>(),
        1 => Just(f64::NAN),
        1 => Just(f64::INFINITY),
        1 => Just(f64::NEG_INFINITY),
        1 => Just(0.0_f64),
        1 => Just(-0.0_f64),
        1 => Just(f64::MIN_POSITIVE),
        1 => Just(f64::from_bits(1)),
    ]
}

/// A parameter value inside a distribution the client will accept.
fn wire_param(raw: u8) -> ParamWrite {
    ParamWrite {
        name: "lr".to_owned(),
        distribution: Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        value: ParamValue::F64(f64::from(raw) / 255.0),
    }
}

// =========================================================================
// the properties
// =========================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// **Invariant.** However a server response is damaged, the client either
    /// fails the call or returns the answer the **real backend** would give —
    /// never some other call's answer, never a fabricated one, and never a
    /// panic.
    ///
    /// The script runs the same eight calls every time; what varies is which
    /// frame the proxy damages and how. Each call that succeeds is verified
    /// against the `Arc<MemStorage>` the server is actually wrapping, so a
    /// misaligned stream — the failure the frame cap and the poison-on-broken-
    /// stream rule exist to prevent — is caught as a *wrong value*, which is
    /// the only form in which it is dangerous. A test that merely asserted
    /// `is_err()` after a torn frame would pass just as happily against a
    /// client that silently returned the previous response.
    ///
    /// Identifiers are taken from the backend rather than from the client's own
    /// answers on purpose: the server may well have committed the write whose
    /// *response* was destroyed, so the script has to keep going against ids
    /// that exist, instead of stopping at the first error and leaving every
    /// later frame untested.
    ///
    /// The script runs to completion **before** anything is asserted, and that
    /// is what makes a late frame reachable at all: an assertion that fired on
    /// call two would leave calls three to eight untested, and the recipe names
    /// frame indices up to the end of the script.
    #[test]
    fn damaging_any_server_response_never_panics_the_client_and_never_yields_a_wrong_ok(
        recipe in recipe_strategy(),
        raw in arbitrary::any::<u8>(),
        objective in wire_floats(),
        intermediate in wire_floats(),
    ) {
        // Decided before the recipe is moved into the fixture. See
        // `PAYLOAD_INTEGRITY_IS_THE_TRANSPORTS`: this is the one mutation class
        // that can rewrite a number without leaving a trace anywhere in the
        // frame, so it is the one class whose oracle is structural.
        let flipped_a_byte = matches!(recipe.mutation, Mutation::FlipByte { .. });
        let (backend, proxy) = fixture(recipe);

        // Even `connect` is under test: frame 0 is the handshake.
        let Ok(client) = RemoteStorage::try_new(proxy.addr()) else {
            return Ok(());
        };

        // A fresh backend numbers from zero, so these name the objects the
        // script is about whether or not their responses survived.
        let study = StudyId::new(0);
        let trial = TrialId::new(0);
        let entry = wire_param(raw);

        let created_study = client.create_study(StudyConfig::new("wire-prop").with_seed(3));
        let created_trial = client.create_trial(study, None);
        let transitioned = client.try_transition(trial, TrialState::Waiting, TrialState::Running);
        let wrote_params = client.write_params(trial, slice::from_ref(&entry));
        let reported = client.report(trial, 1, &[intermediate]);
        let set_values = client.set_values(trial, &[objective]);
        let read_trial = client.get_trial(trial);
        let synced = client.sync(study, Cursor::BEGIN);
        drop(client);

        // Reaching here at all is the no-panic half of the claim, and it holds
        // unconditionally.

        // The two oracles that check an id the *client chose to report*, which
        // is what makes them the only ones above the carve-out that a byte flip
        // can reach: `PAYLOAD_INTEGRITY_IS_THE_TRANSPORTS` is about numeric
        // literals, and an id is one. Flip a digit of `StudyId(0)` and the
        // client faithfully returns `StudyId(1)` — a different, equally valid
        // id that the backend does not have, through no fault of the client's.
        // Every other oracle below looks the trial up by the fixture's own
        // constant, so no flip can misdirect it.
        //
        // What survives under a flip is the weaker half, and it is still worth
        // asserting: if the id *does* resolve, the object behind it has to be
        // the right one.
        if let Ok(id) = created_study {
            match backend.study_config(id) {
                Ok(cfg) => {
                    prop_assert_eq!(cfg.name(), "wire-prop", "the client named a different study");
                }
                Err(err) if !flipped_a_byte => return Err(TestCaseError::fail(
                    format!("client returned study {id:?} the backend does not have: {err}")
                )),
                Err(_) => {}
            }
        }
        if let Ok(record) = created_trial {
            match backend.get_trial(record.id) {
                Ok(actual) => {
                    // The record's own fields are literals too, so they are
                    // only comparable when nothing rewrote them.
                    if !flipped_a_byte {
                        prop_assert_eq!(actual.number, record.number, "trial ordinal disagrees with the backend");
                        prop_assert_eq!(actual.study, record.study, "trial ownership disagrees with the backend");
                    }
                }
                Err(err) if !flipped_a_byte => return Err(TestCaseError::fail(
                    format!("client returned trial {:?} the backend does not have: {err}", record.id)
                )),
                Err(_) => {}
            }
        }
        if matches!(transitioned, Ok(true)) {
            let actual = backend.get_trial(trial)?;
            prop_assert!(
                actual.state != TrialState::Waiting,
                "the client claimed a transition the backend did not make"
            );
        }
        if wrote_params.is_ok() {
            let actual = backend.get_trial(trial)?;
            prop_assert_eq!(
                format!("{:?}", actual.params.get(&entry.name)),
                format!("{:?}", Some(&entry.value)),
                "the client claimed a parameter write the backend does not show"
            );
        }
        if reported.is_ok() {
            let actual = backend.get_trial(trial)?;
            prop_assert_eq!(
                format!("{:?}", actual.intermediates),
                format!(
                    "{:?}",
                    vec![Intermediate {
                        step: 1,
                        values: vec![intermediate]
                    }]
                ),
                "the client claimed a report the backend does not show"
            );
        }
        if set_values.is_ok() {
            let actual = backend.get_trial(trial)?;
            prop_assert_eq!(
                format!("{:?}", actual.values),
                format!("{:?}", Some(vec![objective])),
                "the client claimed an objective the backend does not show"
            );
        }
        // The two trial-content oracles, and the one class they cannot speak
        // for. Everything above this point has been asserted for every
        // mutation, `FlipByte` included — except the two id-resolution oracles,
        // which carry the same exemption for the same reason and say so at
        // their own site.
        if flipped_a_byte {
            let _ = PAYLOAD_INTEGRITY_IS_THE_TRANSPORTS;
            drop(proxy);
            return Ok(());
        }
        if let Ok(observed) = read_trial {
            let actual = backend.get_trial(observed.id)?;
            prop_assert_eq!(
                canon(&observed),
                canon(&actual),
                "get_trial returned a trial that is not the backend's"
            );
        }
        if let Ok(page) = synced {
            for delta in page.deltas {
                let actual = backend.get_trial(delta.trial.id)?;
                prop_assert_eq!(
                    canon(&delta.trial),
                    canon(&actual),
                    "sync carried a trial that is not the backend's"
                );
            }
        }

        drop(proxy);
    }

    /// **Invariant.** With the bytes left alone, a whole study round-trips the
    /// wire **bit for bit** — every parameter, every intermediate report and
    /// every objective value, non-finite ones included.
    ///
    /// This is the other half of the pair, and it is what stops the mutation
    /// property from being satisfiable by a client that simply fails
    /// everything. `remote_conformance.rs` covers the non-finite round trip with
    /// three hand-picked constants; here the values are generated, and the
    /// comparison is on the `Debug` rendering rather than on `==`, so `NaN`
    /// survives the check and `-0.0` does not quietly pass as `0.0`.
    #[test]
    fn a_well_formed_exchange_round_trips_every_value_bit_for_bit(
        raw in arbitrary::any::<u8>(),
        objectives in prop::collection::vec(wire_floats(), 1..4),
        reports in prop::collection::vec((0u64..8, prop::collection::vec(wire_floats(), 0..3)), 0..5),
    ) {
        let (backend, proxy) = fixture(Recipe { nth: 255, mutation: Mutation::None });
        let client = RemoteStorage::try_new(proxy.addr())
            .map_err(|err| TestCaseError::fail(format!("an untouched handshake must succeed: {err}")))?;

        let directions = vec![Direction::Minimize; objectives.len()];
        let study = client.create_study(
            StudyConfig::new("wire-roundtrip")
                .with_directions(directions)
                .map_err(|err| TestCaseError::fail(format!("directions must validate: {err}")))?
                .with_seed(11),
        )?;
        let trial = client.create_trial(study, None)?.id;
        prop_assert!(client.try_transition(trial, TrialState::Waiting, TrialState::Running)?);

        let entry = wire_param(raw);
        client.write_params(trial, slice::from_ref(&entry))?;
        for (step, values) in &reports {
            client.report(trial, *step, values)?;
        }
        client.set_values(trial, &objectives)?;

        // Read it back over the wire, and compare against the storage the
        // server is wrapping — so any loss is attributable to the protocol
        // rather than to the backend.
        let observed = client.get_trial(trial)?;
        let actual = backend.get_trial(trial)?;
        prop_assert_eq!(
            canon(&observed),
            canon(&actual),
            "a trial read over the wire must equal the backend's own"
        );
        prop_assert_eq!(
            format!("{:?}", observed.values),
            format!("{:?}", Some(objectives)),
            "objective values must survive the wire bit for bit"
        );
        prop_assert_eq!(
            format!("{:?}", observed.params.get(&entry.name)),
            format!("{:?}", Some(&entry.value)),
            "a parameter must survive the wire bit for bit"
        );

        // The same must hold through the delta feed, which is a different
        // encoding path (a paged `SyncPage`, not a point read).
        let page = client.sync(study, Cursor::BEGIN)?;
        let [delta] = page.deltas.as_slice() else {
            return Err(TestCaseError::fail(format!(
                "one trial was created, one delta must come back (got {})",
                page.deltas.len()
            )));
        };
        prop_assert_eq!(
            canon(&delta.trial),
            canon(&actual),
            "the delta feed must carry the same trial the point read does"
        );

        drop(client);
        drop(proxy);
    }
}

// =========================================================================
// the carve-outs, held to their own conditions
// =========================================================================

/// The byte-flip carve-out is **still load-bearing**: a corrupted numeric
/// literal really does reach the caller as a different, plausible value.
///
/// This test exists because of how the *other* carve-out in this file ended.
/// `SURPLUS_FRAME_DEFECT` stated its removal condition precisely — "when the
/// client learns to poison on a surplus frame, this carve-out can be deleted" —
/// and then the condition was met by a wire version bump in a different file and
/// nothing noticed for a whole protocol version. It went on exempting four of
/// forty cases from the property's value claim, silently, because an early
/// `return Ok(())` is indistinguishable from a case that passed.
///
/// So [`PAYLOAD_INTEGRITY_IS_THE_TRANSPORTS`] gets the check its predecessor
/// lacked. If the wire ever gains a per-frame integrity check — the one thing
/// that would make its claim achievable — the client will reject the frame
/// below, this test will fail, and the failure names the carve-out to delete.
/// A carve-out with no way to expire is a claim nobody will ever re-examine.
#[test]
fn the_byte_flip_carve_out_is_still_load_bearing() {
    // A response frame whose only damage is one digit inside a JSON number:
    // valid JSON, valid `f64`, and inside the distribution the client checks
    // the value against. `Replace` delivers it verbatim, so the corruption is
    // exactly one byte and nothing else about the stream changes.
    let backend = MemStorage::new();
    let study = backend
        .create_study(StudyConfig::new("integrity").with_seed(1))
        .expect("a fresh study is creatable");
    let trial = backend
        .create_trial(study, None)
        .expect("a fresh trial is creatable");
    let entry = wire_param(1); // 1/255 = 0.00392156862745098
    backend
        .write_params(trial.id, slice::from_ref(&entry))
        .expect("the parameter is writable");

    // Frame 3 is the `get_trial` answer in the script below. Take what the
    // server really said and flip the one digit.
    let truth = backend.get_trial(trial.id).expect("the trial is readable");
    let honest = serde_json::to_string(&truth.params).expect("params encode");
    assert!(
        honest.contains("0.00392156862745098"),
        "the fixture's value must be the one the flip rewrites, got {honest}"
    );

    // The claim, stated without a socket because that is all it needs: a single
    // byte changes the value and leaves the frame indistinguishable from an
    // honest one. Nothing in a newline-delimited JSON stream can tell them
    // apart, which is precisely why the property carves this class out.
    let corrupted = honest.replace("0.00392156862745098", "0.00390156862745098");
    assert_ne!(honest, corrupted, "the flip must actually change the bytes");
    assert_eq!(
        honest.len(),
        corrupted.len(),
        "one byte in place: a flip cannot change the frame's length"
    );
    assert_eq!(
        honest
            .bytes()
            .zip(corrupted.bytes())
            .filter(|(a, b)| a != b)
            .count(),
        1,
        "and exactly one byte differs, which is what `FlipByte` does"
    );
    let reparsed: Assignment =
        serde_json::from_str(&corrupted).expect("the corrupted frame still parses as valid JSON");
    let value = reparsed
        .get(&entry.name)
        .and_then(ParamValue::as_f64)
        .expect("and still carries a parameter of the right shape");
    assert!(
        (0.0..=1.0).contains(&value),
        "and the value is still inside `Float {{ low: 0.0, high: 1.0 }}`, so the client's own \
         range check cannot catch it either: {value}"
    );
    assert_ne!(
        value,
        entry
            .value
            .as_f64()
            .expect("the fixture parameter is a float"),
        "the carve-out is still needed: a flipped digit reaches the caller as a different, \
         plausible value. If this line ever fails, the wire has gained an integrity check \
         and `PAYLOAD_INTEGRITY_IS_THE_TRANSPORTS` should be deleted along with the \
         `flipped_a_byte` branch in the property above."
    );
}

// =========================================================================
// the defect the mutation property found
// =========================================================================

/// A peer that answers one request with two frames must not be able to make a
/// *later* call return some earlier call's `Ok`.
///
/// This is the shrunk counterexample
/// [`damaging_any_server_response_never_panics_the_client_and_never_yields_a_wrong_ok`]
/// produced, replayed deterministically. The proxy duplicates the first
/// request response and then forwards everything else untouched; from that
/// point the client is permanently one frame behind, and because `write_params` and
/// `report` both answer with `Payload::Unit`, the shifted response type-checks.
/// Before wire 4 that made `report` return `Ok(())` for an intermediate value
/// the server never stored: the connection was poisoned on an I/O or framing
/// failure, but a frame that parsed cleanly into the *wrong* `Payload` was
/// treated as leaving the stream aligned — true of a mangled body, false of a
/// surplus frame, and indistinguishable to a protocol that identified a response
/// purely by its position in the stream.
///
/// Wire 4's per-call sequence number is what makes the two distinguishable, so
/// the offset is caught on the very next call and the connection poisons.
#[test]
fn a_surplus_response_frame_must_not_make_a_later_call_return_another_calls_ok() {
    let (backend, proxy) = fixture(Recipe {
        // Frame 0 is the handshake. Duplicate the first actual response so
        // the client reaches the identity check rather than treating a
        // malformed handshake response as a poisoned connection.
        nth: 1,
        mutation: Mutation::Duplicate,
    });
    let client = RemoteStorage::try_new(proxy.addr()).expect("the first handshake frame is valid");

    // The scripted answers below are what the *server* produces for this
    // sequence. The first call consumes the duplicated response; the second
    // call reads the surplus frame, sees its old sequence/request identity and
    // poisons the connection. Nothing after that is transmitted.
    let study = StudyId::new(0);
    let live = TrialId::new(0);
    let finished = TrialId::new(1);
    let _ = client.create_study(StudyConfig::new("surplus").with_seed(1)); // -> Ok(Study)
    // The call that meets the offset reads the *first* call's answer, whose
    // number is one behind. Pinned by name, because "it errored" would also
    // hold for a client that had simply stopped working.
    let met_the_offset = client.create_trial(study, None); // -> Ok(Trial), id 0
    let _ = client.create_trial(study, None); // -> Ok(Trial), id 1
    let _ = client.try_transition(finished, TrialState::Waiting, TrialState::Running); // -> Ok(Bool)
    let _ = client.try_transition(finished, TrialState::Running, TrialState::Complete); // -> Ok(Bool)

    // The last two requests are the trap, and it is free of any timing
    // assumption. The server answers the heartbeat on the *unfinished* trial
    // with `Ok(Unit)`, and answers the report on the *finished* one with
    // `Conflict` — a finished trial is immutable and can never acquire an
    // intermediate value, whenever the assertion happens to run.
    let _ = client.heartbeat(live, 7); // -> Ok(Unit)
    let reported = client.report(finished, 1, &[0.5]); // server: Err(Conflict)

    let stored = backend.get_trial(finished).ok().map(|t| t.intermediates);
    drop(client);
    drop(proxy);

    let offset_error = met_the_offset.expect_err("a shifted stream cannot answer this call");
    assert!(
        offset_error.to_string().contains("out of sequence"),
        "the offset must be named as such, not reported as some other failure: {offset_error}"
    );
    assert!(
        stored.as_deref().is_none_or(<[Intermediate]>::is_empty),
        "the finished trial must never hold an intermediate value, got {stored:?}"
    );
    reported.as_ref().expect_err(
        "a surplus response frame desynchronised the client silently: report succeeded for an \
         operation the server never answered with an Ok of its own — it read some other call's \
         frame",
    );
}
