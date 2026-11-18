//! Scale evidence for remote paging: a legal trial or `sync` feed larger than the
//! 64-MiB frame cap is *retrievable* over a real socket, pagination is stable
//! while another worker writes, a walk survives a reconnect, and a peer on an
//! older wire version fails loudly.
//!
//! Before wire 3 there was no lever: `Request::Sync` had no limit field, the
//! server encoded the whole snapshot before checking the cap, and an over-cap
//! answer became an error frame telling the caller to use a "smaller cursor
//! window" that did not exist. Every test below would have failed on that
//! build — not flakily, but by construction.
//!
//! Everything here drives the **public** surface only (`RemoteStorage` +
//! `Storage`). The wire module's `PageLimit`, `chunk_trial` and `encoded_len`
//! are `pub(crate)` and unreachable from an integration test, which is the
//! point: if the guarantee is real it is observable from outside the crate.

#![cfg(feature = "remote")]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test helpers may unwrap"
)]
#![expect(
    clippy::cast_precision_loss,
    reason = "fixture sizes and report payloads are small, exact integers"
)]

use atune::remote;
use atune::remote::ServeConfig;
use atune::storage::RemoteStorage;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId, WorkerId};
use atune_core::storage::{
    ClaimRequest, ClaimTarget, Cursor, MemStorage, ParamWrite, RenewRequest, ReservationOutcome,
    ReserveAndCreateRequest, Scope, SnapshotConsistency, SnapshotRequest, StateBlob, Storage,
    StorageSnapshot, SyncPage, TrialLifecycleStorage,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{
    FrozenTrial, Intermediate, TrialDelta, TrialRecord, TrialState, TrialTemplate,
};
use std::collections::BTreeMap;
use std::io;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, atomic, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// wire constants, mirrored
//
// The wire module keeps these `pub(crate)`, so they are restated here rather
// than imported. Drift is not silent: the fixtures below assert they are over
// *these* numbers, and a real cap smaller than the mirrored one would turn the
// reads into error frames and fail the tests loudly.
// ---------------------------------------------------------------------------

/// `wire::MAX_FRAME_BYTES` — the largest single frame either side will read.
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// `wire::DEFAULT_PAGE_BYTES` — the working byte budget of one paged response.
const DEFAULT_PAGE_BYTES: usize = 4 * 1024 * 1024;

/// `wire::WIRE_VERSION` — the protocol version this build speaks.
const WIRE_VERSION: u32 = 5;

// ---------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------

/// A `Write` that allocates nothing and only counts, so measuring a 70-MiB
/// fixture does not itself become the memory event under test.
#[derive(Debug, Default)]
struct CountingWriter {
    bytes: usize,
}

impl Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The exact JSON length of `trial`, without allocating it.
///
/// This measures the *public* [`FrozenTrial`], not the wire's private
/// `FrozenTrialRepr`. The two agree on the only unbounded field: a chunk's
/// intermediates are `Vec<(u64, Vec<WireF64>)>`, and a finite `WireF64`
/// serializes through `serialize_f64` exactly as an `f64` does. Only the fixed
/// head (ids, state, params) differs, and it is a few hundred bytes against
/// tens of megabytes — so this is a faithful stand-in for "how big is this
/// trial on the wire".
fn encoded_len(trial: &FrozenTrial) -> usize {
    let mut counter = CountingWriter::default();
    serde_json::to_writer(&mut counter, trial).expect("a FrozenTrial always serializes");
    counter.bytes
}

/// A deterministic `f64` in `[0, 1)` built from 53 fresh mantissa bits
/// (`SplitMix64`).
///
/// Full-entropy mantissas are the point: such a value needs all 17 significant
/// digits to round-trip, so each one costs ~19 JSON bytes. A fixture of "nice"
/// values like `1.0` would need twenty times as many numbers to reach the same
/// byte count, and the test would spend its time in the float formatter rather
/// than in the protocol.
fn next_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    // 53 bits is exactly the `f64` mantissa width, so this cast is lossless.
    (z >> 11) as f64 / 9_007_199_254_740_992.0
}

/// Creates one `Running` trial carrying `reports` intermediates of `width`
/// values each.
///
/// Reports are written **in process**, straight into the backend, so building
/// the fixture is not part of what the socket is measured on. Widening each
/// report rather than multiplying reports is deliberate: `MemStorage::report`
/// scans the existing intermediates linearly to honour its overwrite-in-place
/// contract, so bytes bought through report *count* cost quadratic time while
/// bytes bought through report *width* cost linear time.
fn dense_trial(
    backend: &MemStorage,
    study: StudyId,
    reports: u64,
    width: usize,
    seed: u64,
) -> TrialId {
    let record = backend.create_trial(study, None).unwrap();
    backend
        .try_transition(record.id, TrialState::Waiting, TrialState::Running)
        .unwrap();
    let mut state = seed;
    let mut values = vec![0.0_f64; width];
    for step in 0..reports {
        for slot in &mut values {
            *slot = next_f64(&mut state);
        }
        backend.report(record.id, step, &values).unwrap();
    }
    record.id
}

/// The backend as a trait object.
///
/// `Arc::clone(&x)` infers its argument from the *expected* type, so the
/// unsizing coercion needs a named return type to land on.
fn shared(backend: &Arc<MemStorage>) -> Arc<dyn Storage> {
    Arc::<MemStorage>::clone(backend)
}

/// Serves `backend` on an ephemeral loopback port and returns its address.
///
/// `atune::remote::serve` never returns, so the thread lives for the rest of
/// the process — which is exactly what the reconnect case needs: the address
/// must outlive the client that disconnects from it.
fn serve_backend(backend: Arc<dyn Storage>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || remote::serve(backend, listener));
    addr
}

/// A one-connection forwarding proxy that pauses after the first incomplete
/// `GetTrial` response. The test releases it only after overwriting the same
/// intermediate in the backend, making the between-pages interleaving exact.
fn trial_page_proxy(
    backend_addr: SocketAddr,
) -> (SocketAddr, Receiver<()>, Sender<()>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (seen_tx, seen_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let (client, _) = listener.accept().unwrap();
        let backend = TcpStream::connect(backend_addr).unwrap();
        let mut client_reader = BufReader::new(client.try_clone().unwrap());
        let mut client_writer = client;
        let mut backend_reader = BufReader::new(backend.try_clone().unwrap());
        let mut backend_writer = backend;
        let mut client_line = String::new();
        let mut backend_line = String::new();
        let mut paused = false;
        loop {
            client_line.clear();
            if client_reader.read_line(&mut client_line).unwrap() == 0 {
                break;
            }
            backend_writer.write_all(client_line.as_bytes()).unwrap();
            backend_writer.flush().unwrap();
            backend_line.clear();
            if backend_reader.read_line(&mut backend_line).unwrap() == 0 {
                break;
            }
            if !paused {
                let incomplete_trial = serde_json::from_str::<serde_json::Value>(&backend_line)
                    .ok()
                    .and_then(|frame| frame.get("result").cloned())
                    .and_then(|result| result.get("Ok").cloned())
                    .and_then(|ok| ok.get("Trial").cloned())
                    .is_some_and(|trial| trial.get("session").is_some());
                if incomplete_trial {
                    paused = true;
                    seen_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                }
            }
            client_writer.write_all(backend_line.as_bytes()).unwrap();
            client_writer.flush().unwrap();
        }
    });
    (addr, seen_rx, release_tx, handle)
}

/// The snapshot equivalent of [`trial_page_proxy`]. It pauses the first
/// incomplete snapshot page while a second client creates a filler page
/// session, evicting the original token from a one-entry server cache.
fn snapshot_page_proxy(
    backend_addr: SocketAddr,
) -> (SocketAddr, Receiver<()>, Sender<()>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (seen_tx, seen_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let (client, _) = listener.accept().unwrap();
        let backend = TcpStream::connect(backend_addr).unwrap();
        let mut client_reader = BufReader::new(client.try_clone().unwrap());
        let mut client_writer = client;
        let mut backend_reader = BufReader::new(backend.try_clone().unwrap());
        let mut backend_writer = backend;
        let mut client_line = String::new();
        let mut backend_line = String::new();
        let mut paused = false;
        loop {
            client_line.clear();
            if client_reader.read_line(&mut client_line).unwrap() == 0 {
                break;
            }
            backend_writer.write_all(client_line.as_bytes()).unwrap();
            backend_writer.flush().unwrap();
            backend_line.clear();
            if backend_reader.read_line(&mut backend_line).unwrap() == 0 {
                break;
            }
            if !paused {
                let incomplete_snapshot = serde_json::from_str::<serde_json::Value>(&backend_line)
                    .ok()
                    .and_then(|frame| frame.get("result").cloned())
                    .and_then(|result| result.get("Ok").cloned())
                    .and_then(|ok| ok.get("Snapshot").cloned())
                    .is_some_and(|snapshot| snapshot.get("session").is_some());
                if incomplete_snapshot {
                    paused = true;
                    seen_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                }
            }
            client_writer.write_all(backend_line.as_bytes()).unwrap();
            client_writer.flush().unwrap();
        }
    });
    (addr, seen_rx, release_tx, handle)
}

fn serve_backend_with_config(backend: Arc<dyn Storage>, config: ServeConfig) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || remote::serve_with(backend, listener, config));
    addr
}

/// Folds a delta stream the way a caller does: one latest snapshot per trial.
fn fold(into: &mut BTreeMap<TrialId, (u64, FrozenTrial)>, deltas: Vec<TrialDelta>) {
    for delta in deltas {
        let id = delta.trial.id;
        let entry = (delta.seq, delta.trial);
        match into.get(&id) {
            Some((seq, _)) if *seq > entry.0 => {}
            _ => {
                into.insert(id, entry);
            }
        }
    }
}

/// Asserts one page never carries the same trial twice — the invariant a
/// caller's fold cannot repair, because two snapshots of one trial inside one
/// page tell the caller nothing about which is current.
fn assert_page_has_distinct_trials(page: &SyncPage) {
    let mut seen = BTreeMap::new();
    for delta in &page.deltas {
        assert!(
            seen.insert(delta.trial.id, delta.seq).is_none(),
            "trial {} appears twice inside one page",
            delta.trial.id
        );
    }
}

// ---------------------------------------------------------------------------
// 1. the >64 MiB trial
// ---------------------------------------------------------------------------

/// The headline case: a **legal** trial whose serialized form is larger than
/// the 64-MiB frame cap is reconstructed, whole and exact, by a client that has
/// never seen it before, over a real TCP socket.
///
/// The fixture is checked to exceed `MAX_FRAME_BYTES` before the read, so no
/// single frame could have carried it: a correct reconstruction is proof that
/// the chunk walk ran and that every window landed in order. On the pre-wire-3
/// build this call returned the "response exceeds the 67108864-byte frame
/// limit; retry with a smaller page limit" error frame — advice the caller had
/// no API to follow.
#[test]
fn a_trial_larger_than_the_frame_cap_is_reconstructed_exactly_by_a_fresh_client() {
    // 3600 reports x 1024 values x ~19.5 JSON bytes per value is roughly 74 MiB:
    // comfortably over the 64-MiB cap, while one intermediate (~20 KiB) stays
    // well under the 64-KiB floor a page always grants — so the trial is split
    // by the byte budget, not by one pathological entry.
    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("over-cap-trial"))
        .unwrap();
    let built = Instant::now();
    let trial = dense_trial(&backend, study, 3_600, 1_024, 0x0bad_c0ff_ee00_1234);
    let expected = backend.get_trial(trial).unwrap();
    let fixture_bytes = encoded_len(&expected);
    assert!(
        fixture_bytes > MAX_FRAME_BYTES,
        "the fixture must be over-cap to be evidence: {fixture_bytes} bytes <= {MAX_FRAME_BYTES}"
    );
    let build_secs = built.elapsed().as_secs_f64();

    // A *fresh* client: it learns the trial exists only from the wire.
    let remote = RemoteStorage::try_new_embedded(shared(&backend)).unwrap();
    let read = Instant::now();
    let reconstructed = remote.get_trial(trial).unwrap();
    let read_secs = read.elapsed().as_secs_f64();

    assert_eq!(
        reconstructed.intermediates.len(),
        expected.intermediates.len(),
        "every intermediate must survive the walk"
    );
    let intermediate_pairs = reconstructed
        .intermediates
        .iter()
        .zip(&expected.intermediates);
    for (index, (got, want)) in intermediate_pairs.enumerate() {
        // Order and exact values, not just multiset equality: a walk that
        // reassembled its windows out of order would still pass a set
        // comparison.
        assert_eq!(got.step, want.step, "step mismatch at intermediate {index}");
        assert_eq!(
            got.step, index as u64,
            "intermediates must arrive in report order"
        );
        assert_eq!(
            got.values, want.values,
            "values mismatch at intermediate {index}"
        );
    }
    assert_eq!(
        reconstructed, expected,
        "the whole snapshot, head included, must be identical"
    );

    println!(
        "over-cap trial: {fixture_bytes} bytes ({:.1} MiB, {:.2}x the {MAX_FRAME_BYTES}-byte frame \
         cap); fixture built in {build_secs:.1}s, reconstructed over the socket in {read_secs:.1}s",
        fixture_bytes as f64 / (1024.0 * 1024.0),
        fixture_bytes as f64 / MAX_FRAME_BYTES as f64,
    );
}

// ---------------------------------------------------------------------------
// 2. an over-budget trial inside a sync page
// ---------------------------------------------------------------------------

/// A `sync` page whose first delta is already larger than the whole page byte
/// budget still hands the caller that trial *complete*.
///
/// This is the second half of the chunking contract and a different code path
/// from `get_trial`: the server truncates the trial inside the `Sync` payload,
/// and the client must notice the truncation and finish the trial with
/// follow-up chunk requests before `sync` returns. A caller of the `Storage`
/// trait must never see the window.
#[test]
fn a_sync_page_carrying_an_over_budget_trial_reconstructs_it_completely() {
    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("over-budget-delta"))
        .unwrap();
    // ~12 MiB: three times the 4-MiB page budget, so the delta cannot be carried
    // whole, yet small enough to stay a fast test.
    let big = dense_trial(&backend, study, 600, 1_024, 0x00c0_ffee_0042_0001);
    // A second, small trial so the page really is a page and the big trial is
    // not the only thing the server has to size.
    let small = dense_trial(&backend, study, 4, 8, 0x00c0_ffee_0042_0002);

    let expected_big = backend.get_trial(big).unwrap();
    let expected_small = backend.get_trial(small).unwrap();
    let big_bytes = encoded_len(&expected_big);
    assert!(
        big_bytes > DEFAULT_PAGE_BYTES,
        "the delta must exceed one page's byte budget to be evidence: {big_bytes} bytes"
    );

    let remote = RemoteStorage::try_new_embedded(shared(&backend)).unwrap();
    let page = remote.sync(study, Cursor::BEGIN).unwrap();

    let mut folded = BTreeMap::new();
    fold(&mut folded, page.deltas);
    assert_eq!(folded.len(), 2, "both trials must arrive");
    assert_eq!(
        folded[&big].1, expected_big,
        "the over-budget delta must be completed by the chunk walk, not truncated"
    );
    assert_eq!(folded[&small].1, expected_small);

    // The cursor a caller keeps must cover everything the fold contains, or the
    // next `sync` would replay work that was already handed over.
    let again = remote.sync(study, page.cursor).unwrap();
    assert!(
        again.deltas.is_empty(),
        "nothing changed, so nothing is owed"
    );
    assert_eq!(
        again.cursor, page.cursor,
        "a quiet store must not move the cursor"
    );

    println!(
        "over-budget delta: {big_bytes} bytes ({:.2}x the {DEFAULT_PAGE_BYTES}-byte page budget)",
        big_bytes as f64 / DEFAULT_PAGE_BYTES as f64
    );
}

// ---------------------------------------------------------------------------
// 3. pagination under concurrent writes
// ---------------------------------------------------------------------------

/// A writer thread mutating trials after the first page is materialized must
/// not make a paged reader mix revisions. The writes belong to a later cursor
/// and are observed only by a subsequent read.
///
/// Synchronization is a channel round trip per page, never a sleep: the reader
/// asks the writer to commit exactly one mutation, waits for the ack, and only
/// then requests the next page. The interleaving is therefore identical on
/// every run and on every machine, while the write really does land in another
/// thread between two server-side pages.
#[test]
fn pagination_under_concurrent_writes_keeps_one_pinned_revision() {
    const TRIALS: usize = 24;
    const PAGE: usize = 4;
    const MUTATIONS: usize = 3;

    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("paging-under-writes"))
        .unwrap();
    let trials: Vec<TrialId> = (0..TRIALS)
        .map(|index| dense_trial(&backend, study, 2, 4, 0x1000 + index as u64))
        .collect();

    let (order, wait): (Sender<Option<TrialId>>, Receiver<Option<TrialId>>) = mpsc::channel();
    let (done, acked): (Sender<()>, Receiver<()>) = mpsc::channel();
    let writer_backend = Arc::clone(&backend);
    let writer: JoinHandle<()> = thread::spawn(move || {
        let mut step = 100_u64;
        while let Ok(Some(trial)) = wait.recv() {
            // A `report` bumps the study sequence, so the trial re-enters the
            // feed above any cursor already handed out — the exact shape of one
            // worker writing while another reads.
            writer_backend.report(trial, step, &[step as f64]).unwrap();
            step += 1;
            done.send(()).unwrap();
        }
    });

    let remote = RemoteStorage::try_new_embedded(shared(&backend)).unwrap();
    let initial = backend.sync(study, Cursor::BEGIN).unwrap();
    let initial_cursor = initial.cursor;
    let mut initial_trials = BTreeMap::new();
    fold(&mut initial_trials, initial.deltas);
    let mut folded: BTreeMap<TrialId, (u64, FrozenTrial)> = BTreeMap::new();
    let mut sightings: BTreeMap<TrialId, usize> = BTreeMap::new();
    let mut cursor = Cursor::BEGIN;
    let mut pages = 0_usize;

    loop {
        let page = remote.sync_limited(study, cursor, PAGE).unwrap();
        assert_page_has_distinct_trials(&page);
        assert!(
            page.deltas.len() <= PAGE,
            "the server must honour the requested page bound"
        );
        for delta in &page.deltas {
            *sightings.entry(delta.trial.id).or_default() += 1;
            assert!(
                delta.seq > cursor.get(),
                "a page must only carry deltas the cursor does not already cover"
            );
        }
        cursor = page.cursor;
        let more = page.more;
        fold(&mut folded, page.deltas);
        pages += 1;
        // Mutate only during the first few pages. A writer that never stopped
        // would keep the feed non-empty forever and no walk could terminate —
        // that is a property of any live feed, not a defect under test.
        if pages <= MUTATIONS {
            // Re-touch a trial the walk has already handed over, so it must come
            // back at a higher sequence rather than be silently dropped.
            order.send(Some(trials[pages - 1])).unwrap();
            acked.recv().unwrap();
        }
        if !more {
            break;
        }
    }
    order.send(None).unwrap();
    writer.join().unwrap();

    assert!(pages > 1, "the fixture must actually page: {pages} page(s)");
    assert_eq!(
        folded.len(),
        TRIALS,
        "every trial must be delivered at least once"
    );
    let repeated = sightings.values().filter(|count| **count > 1).count();
    assert_eq!(
        repeated, 0,
        "the public cursor walk must preserve one server-pinned revision"
    );
    assert_eq!(
        cursor, initial_cursor,
        "the pinned walk ends at its materialized cursor"
    );
    assert_eq!(
        folded.len(),
        initial_trials.len(),
        "the pinned walk must cover the materialized trial set"
    );
    for (id, (_, trial)) in &initial_trials {
        assert_eq!(
            &folded[id].1, trial,
            "trial {id} folded from pages differs from the pinned revision"
        );
    }
    let tail = remote.sync(study, cursor).unwrap();
    assert_eq!(
        tail.deltas.len(),
        MUTATIONS,
        "later writes belong to the next cursor"
    );
    assert!(tail.cursor > cursor);
}

/// A trial overwritten after the server's first bounded backend read is
/// returned exactly once, at the state that read served. The overwrite moves
/// it past the walk's read epoch, so the walk never serves it again at
/// the newer state; the next `sync` does.
///
/// `Storage::sync` hides paging from the caller, so the duplicate a concurrent
/// write creates has to be resolved inside `RemoteStorage`. Reaching that
/// window from outside the crate needs a hook exactly where the server produces
/// a page, which is what [`HookedBackend`] is: it delegates every call to a
/// `MemStorage` and, after the first page it serves, hands control to a writer
/// thread and waits for it. No sleep and no race — the mutation is guaranteed
/// to land between page one and page two.
#[test]
fn a_trial_mutated_after_snapshot_is_not_mixed_into_later_pages() {
    // Over the wire's 512-trial default page bound, so the client's internal
    // loop needs a second page even for tiny trials.
    const TRIALS: usize = 600;

    let inner = Arc::new(MemStorage::new());
    let study = inner
        .create_study(StudyConfig::new("client-side-dedup"))
        .unwrap();
    let trials: Vec<TrialId> = (0..TRIALS)
        .map(|index| dense_trial(&inner, study, 1, 2, 0x3000 + index as u64))
        .collect();
    // A trial page one certainly carries.
    let victim = trials[0];
    let expected = inner.get_trial(victim).unwrap();

    let (page_served, on_page): (Sender<()>, Receiver<()>) = mpsc::channel();
    let (resume, resumed): (Sender<()>, Receiver<()>) = mpsc::channel();
    let writer_backend = Arc::clone(&inner);
    let writer: JoinHandle<()> = thread::spawn(move || {
        // Exactly one step overwrite, immediately after exactly the first
        // snapshot. The pinned session must retain the old value.
        if on_page.recv().is_ok() {
            writer_backend.report(victim, 0, &[-1.0]).unwrap();
            resume.send(()).unwrap();
        }
        // The hook signals only once; this returns when it drops its sender.
        while on_page.recv().is_ok() {}
    });

    let hooked = Arc::new(HookedBackend {
        inner: Arc::clone(&inner),
        after_snapshot: Mutex::new(Some((page_served, resumed))),
        block_sync: None,
        block_snapshot: None,
    });
    let remote = RemoteStorage::try_new_embedded(hooked).unwrap();

    let page = remote.sync(study, Cursor::BEGIN).unwrap();
    writer.join().unwrap();

    let mut seen: BTreeMap<TrialId, u64> = BTreeMap::new();
    for delta in &page.deltas {
        assert!(
            seen.insert(delta.trial.id, delta.seq).is_none(),
            "trial {} was returned twice; the client did not de-duplicate",
            delta.trial.id
        );
    }
    assert_eq!(
        seen.len(),
        TRIALS,
        "every trial must be present exactly once after the fold"
    );
    let latest = page
        .deltas
        .iter()
        .find(|delta| delta.trial.id == victim)
        .expect("the victim trial must be in the feed");
    assert_eq!(
        latest.trial, expected,
        "the pinned snapshot must not mix the post-snapshot step overwrite"
    );
    let overwritten = inner.get_trial(victim).unwrap();
    let [intermediate] = overwritten.intermediates.as_slice() else {
        panic!("expected exactly one intermediate");
    };
    assert_eq!(
        *intermediate,
        Intermediate {
            step: 0,
            values: vec![-1.0]
        }
    );
    assert_ne!(
        overwritten, expected,
        "the scheduled writer must commit a later overwritten revision"
    );
}

/// A `GetTrial` continuation must stay on the server's first immutable trial
/// revision. The overwrite is scheduled after page one is fully materialized
/// and before that page reaches the client; a fresh live read for page two
/// would therefore mix the old and new value at the same step.
#[test]
fn get_trial_overwrite_between_pages_never_mixes_revisions() {
    const REPORTS: u64 = 16_385;
    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("get-trial-between-pages"))
        .unwrap();
    let trial = dense_trial(&backend, study, REPORTS, 1, 0x4400);
    let expected = backend.get_trial(trial).unwrap();
    let server = serve_backend(shared(&backend));
    let (proxy, seen_rx, release_tx, proxy_thread) = trial_page_proxy(server);
    let reader = thread::spawn(move || {
        let remote = RemoteStorage::try_new(proxy).unwrap();
        remote.get_trial(trial)
    });

    seen_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the first incomplete GetTrial page must reach the proxy");
    backend.report(trial, 0, &[-99.0]).unwrap();
    release_tx.send(()).unwrap();

    let reconstructed = reader
        .join()
        .expect("the GetTrial reader joined")
        .expect("the pinned walk must complete");
    proxy_thread.join().unwrap();
    assert_eq!(reconstructed, expected);
    assert_eq!(reconstructed.intermediates[0], expected.intermediates[0]);
    assert_eq!(
        backend.get_trial(trial).unwrap().intermediates[0],
        Intermediate {
            step: 0,
            values: vec![-99.0]
        }
    );
}

/// `read_snapshot` owns the original request and may restart a whole walk when
/// its server token is evicted. This exercises that path directly: the first
/// snapshot page is held at a proxy, a filler `sync_limited` page evicts its
/// one-entry session, and the public call must restart from the original
/// cursor rather than append a new revision to the partial result.
#[test]
fn read_snapshot_restarts_after_page_session_eviction() {
    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("snapshot-session-eviction"))
        .unwrap();
    for _ in 0..513 {
        backend.create_trial(study, None).unwrap();
    }
    let config = ServeConfig::new().with_max_page_session_entries(1);
    let server = serve_backend_with_config(shared(&backend), config);
    let (proxy, seen_rx, release_tx, proxy_thread) = snapshot_page_proxy(server);
    let reader = thread::spawn(move || {
        let remote = RemoteStorage::try_new(proxy).unwrap();
        remote.read_snapshot(&SnapshotRequest::new(study))
    });

    seen_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the first snapshot page must reach the proxy");
    let filler = RemoteStorage::try_new(server).unwrap();
    let filler_page = filler
        .sync_limited(study, Cursor::BEGIN, 1)
        .expect("the filler page must create a replacement session");
    assert!(filler_page.more, "the filler must retain a live page token");
    release_tx.send(()).unwrap();

    let snapshot = reader
        .join()
        .expect("the snapshot reader joined")
        .expect("the snapshot must restart within its bounded budget");
    proxy_thread.join().unwrap();
    assert_eq!(snapshot.deltas().len(), 513);
    assert_eq!(snapshot.consistency(), SnapshotConsistency::Atomic);
    assert_eq!(snapshot.outboxes(), []);
}

/// A [`Storage`] that delegates to a `MemStorage` and, once, lets another
/// thread run at the instant the server has produced a `sync` page.
///
/// It exists purely to make "a write landed between two pages" a *scheduled*
/// event rather than a hoped-for one.
#[derive(Debug)]
struct HookedBackend {
    inner: Arc<MemStorage>,
    /// Taken by the first snapshot read; `None` after.
    after_snapshot: Mutex<Option<(Sender<()>, Receiver<()>)>>,
    /// Optional barrier that holds the backend's first sync call open while a
    /// control-plane lifecycle request proves it can still make progress.
    block_sync: Option<Arc<BlockingSync>>,
    /// Optional barrier after the backend materializes one canonical snapshot.
    block_snapshot: Option<Arc<BlockingSnapshot>>,
}

#[derive(Debug)]
struct BlockingSync {
    entered: Mutex<Option<Sender<()>>>,
    release: Mutex<Receiver<()>>,
}

#[derive(Debug)]
struct BlockingSnapshot {
    entered: Mutex<Option<Sender<()>>>,
    release: Mutex<Receiver<()>>,
}

impl Storage for HookedBackend {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }
    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }
    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        self.inner.create_trial(study, template)
    }
    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.inner.try_transition(trial, from, to)
    }
    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        self.inner.write_params(trial, batch)
    }
    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.inner.report(trial, step, values)
    }
    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.inner.set_values(trial, values)
    }
    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.inner.set_error(trial, message)
    }
    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }
    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }
    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }
    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let snapshot = self.inner.read_snapshot(request)?;
        if let Some(block) = &self.block_snapshot {
            let sender = block
                .entered
                .lock()
                .map_err(|_| Error::Storage("snapshot entered mutex poisoned".to_owned()))?
                .take();
            if let Some(sender) = sender {
                sender.send(()).unwrap();
            }
            block
                .release
                .lock()
                .map_err(|_| Error::Storage("snapshot release mutex poisoned".to_owned()))?
                .recv()
                .unwrap();
        }
        Ok(snapshot)
    }
    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        self.inner.trial_lifecycle()
    }
    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        self.inner.sync(study, cursor)
    }
    fn sync_head(&self, study: StudyId) -> Result<Cursor> {
        self.inner.sync_head(study)
    }
    /// The server's bounded page read, where the hooks land: the
    /// barrier holds the first one open, and the writer runs right after it.
    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        if let Some(block) = &self.block_sync {
            let sender = block
                .entered
                .lock()
                .map_err(|_| Error::Storage("sync entered mutex poisoned".to_owned()))?
                .take();
            // Only the first read is held; later reads, such as a tail sync
            // after the release, pass straight through.
            if let Some(sender) = sender {
                sender.send(()).unwrap();
                block
                    .release
                    .lock()
                    .map_err(|_| Error::Storage("sync release mutex poisoned".to_owned()))?
                    .recv()
                    .unwrap();
            }
        }
        let page = self.inner.sync_limited(study, cursor, max_trials)?;
        let hook = self
            .after_snapshot
            .lock()
            .map_err(|_| Error::Storage("after-snapshot mutex poisoned".to_owned()))?
            .take();
        if let Some((served, resumed)) = hook {
            served.send(()).unwrap();
            resumed.recv().unwrap();
        }
        Ok(page)
    }
    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

/// A canonical snapshot keeps its pending-finalization record at the revision
/// materialized before another worker advances that record. The side-state
/// page is deliberately after the trial-page boundary, so the check covers a
/// continuation rather than only the first response.
#[test]
fn a_pinned_snapshot_keeps_pending_outbox_before_a_between_page_refresh() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FinalizationIntent, OutboxAdvanceRequest, OutboxPhase,
        ReservationOutcome, ReserveAndCreateRequest, TerminalOutcome, TerminalRequest,
    };

    let inner = Arc::new(MemStorage::new());
    let study = inner
        .create_study(StudyConfig::new("snapshot-outbox-refresh"))
        .unwrap();
    for _ in 0..513 {
        inner.create_trial(study, None).unwrap();
    }
    let lifecycle = inner.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1_000)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => panic!("the lifecycle budget admits one trial"),
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(73),
            10,
        ))
        .unwrap();
    let outbox = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Failed("pending".to_owned())),
            FinalizationIntent::new(),
        )
        .unwrap();

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let hooked = Arc::new(HookedBackend {
        inner: Arc::clone(&inner),
        after_snapshot: Mutex::new(None),
        block_sync: None,
        block_snapshot: Some(Arc::new(BlockingSnapshot {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        })),
    });
    let remote = Arc::new(RemoteStorage::try_new_embedded(hooked).unwrap());
    let reader_remote = Arc::clone(&remote);
    let reader = thread::spawn(move || {
        reader_remote.read_snapshot(&SnapshotRequest::new(study).with_outbox())
    });

    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("the snapshot must materialize before the refresh");
    assert_eq!(
        lifecycle.get_outbox(outbox).unwrap().unwrap().phase,
        OutboxPhase::Initial
    );
    assert_eq!(
        lifecycle
            .advance_outbox(OutboxAdvanceRequest::new(outbox, OutboxPhase::Initial))
            .unwrap(),
        OutboxPhase::Sampler
    );
    release_tx.send(()).unwrap();

    let snapshot = reader.join().expect("the snapshot reader joined").unwrap();
    let outboxes = snapshot.outboxes();
    let [outbox_record] = outboxes else {
        panic!("expected exactly one outbox");
    };
    assert_eq!(
        outbox_record.phase,
        OutboxPhase::Initial,
        "the pinned snapshot must retain the pre-refresh outbox phase"
    );
    assert_eq!(
        lifecycle.get_outbox(outbox).unwrap().unwrap().phase,
        OutboxPhase::Sampler,
        "the between-page refresh must still commit to the live backend"
    );
}

/// The data connection may spend minutes in a page read, but lease/control
/// traffic uses a lazy second socket and must not wait behind that call.
#[test]
fn a_blocked_data_page_does_not_block_lifecycle_control_traffic() {
    use std::time::Duration;

    let inner = Arc::new(MemStorage::new());
    let study = inner
        .create_study(StudyConfig::new("control-progress"))
        .unwrap();
    let lifecycle = inner.trial_lifecycle().unwrap();
    let reservation = match lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
        .unwrap()
    {
        ReservationOutcome::Created(reservation) => reservation,
        ReservationOutcome::Exhausted => {
            panic!("fresh budget must have capacity")
        }
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            10,
        ))
        .unwrap();
    let trial = reservation.trial_id();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let hooked = Arc::new(HookedBackend {
        inner: Arc::clone(&inner),
        after_snapshot: Mutex::new(None),
        block_sync: Some(Arc::new(BlockingSync {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        })),
        block_snapshot: None,
    });
    let remote = Arc::new(RemoteStorage::try_new_embedded(hooked).unwrap());

    let data_remote = Arc::clone(&remote);
    let data = thread::spawn(move || data_remote.sync(study, Cursor::BEGIN));
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("the data request must reach the blocked backend");

    let control_remote = Arc::clone(&remote);
    let (control_tx, control_rx) = mpsc::channel();
    thread::spawn(move || {
        let result = control_remote
            .trial_lifecycle()
            .expect("the MemStorage lifecycle capability is advertised")
            .renew(RenewRequest::new(token, 20));
        control_tx.send(result).unwrap();
    });
    let observation = control_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("lifecycle control traffic must bypass the blocked data page")
        .expect("the existing lease must be renewable");
    assert_eq!(observation.trial_id(), trial);

    release_tx.send(()).unwrap();
    let page = data.join().expect("data request thread joined").unwrap();
    // The renewal landed after the walk pinned its read epoch, so the
    // trial arrives in the next sync rather than this one.
    let tail = remote.sync(study, page.cursor).unwrap();
    assert_eq!(page.deltas.len() + tail.deltas.len(), 1);
    assert_eq!(
        tail.deltas.len(),
        1,
        "the renewed trial is past the walk's epoch"
    );
}

/// The public cursor-only continuation API cannot identify two equal walks by
/// call-site. A second same-identity walk is rejected while the first is in
/// flight, so neither caller can consume the other's server-pinned token.
#[test]
fn same_cursor_sync_walks_do_not_alias_a_page_session() {
    let inner = Arc::new(MemStorage::new());
    let study = inner
        .create_study(StudyConfig::new("same-cursor-walks"))
        .unwrap();
    for _ in 0..3 {
        inner.create_trial(study, None).unwrap();
    }

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let hooked = Arc::new(HookedBackend {
        inner: Arc::clone(&inner),
        after_snapshot: Mutex::new(None),
        block_sync: Some(Arc::new(BlockingSync {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        })),
        block_snapshot: None,
    });
    let remote = Arc::new(RemoteStorage::try_new_embedded(hooked).unwrap());
    let first_remote = Arc::clone(&remote);
    let first = thread::spawn(move || first_remote.sync_limited(study, Cursor::BEGIN, 1));
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("the first walk must reach the backend barrier");

    let conflict = remote.sync_limited(study, Cursor::BEGIN, 1);
    assert!(matches!(
        conflict,
        Err(Error::Conflict(message)) if message.contains("already in flight")
    ));

    release_tx.send(()).unwrap();
    let first_page = first.join().expect("first walk thread joined").unwrap();
    assert_eq!(first_page.deltas.len(), 1);
    assert!(first_page.more);
}

/// If the server evicts a continuation while a caller is between pages, the
/// cursor-only API cannot safely restart at that middle cursor. It returns a
/// typed restart-required error and never exposes a post-overwrite page that
/// could be appended to the old partial result.
#[test]
fn an_evicted_sync_limited_session_requires_a_whole_walk_restart() {
    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("evicted-sync-limited"))
        .unwrap();
    let victim = dense_trial(&backend, study, 1, 1, 0x5500);
    backend.create_trial(study, None).unwrap();
    backend.create_trial(study, None).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let config = ServeConfig::new().with_max_page_session_entries(1);
    let server_backend: Arc<dyn Storage> = Arc::<MemStorage>::clone(&backend);
    thread::spawn(move || remote::serve_with(server_backend, listener, config));

    let first = RemoteStorage::try_new(addr).unwrap();
    let first_page = first.sync_limited(study, Cursor::BEGIN, 1).unwrap();
    assert!(first_page.more);
    let expected = first_page
        .deltas
        .iter()
        .find(|delta| delta.trial.id == victim)
        .map(|delta| delta.trial.clone());

    // Change the already observed trial, then force a different server-side
    // materialization. Its session occupies the sole cache slot and evicts
    // `first_page`'s token.
    backend.report(victim, 0, &[-7.0]).unwrap();
    let second = RemoteStorage::try_new(addr).unwrap();
    let second_page = second.sync_limited(study, Cursor::BEGIN, 1).unwrap();
    assert!(second_page.more);

    let error = first
        .sync_limited(study, first_page.cursor, 1)
        .expect_err("an evicted continuation must not restart at its middle cursor");
    assert!(matches!(
        error,
        Error::Storage(message)
            if message.contains("sync_limited page session restart required")
                && message.contains("discard partial pages")
    ));
    assert_eq!(expected.map(|trial| trial.intermediates.len()), Some(1));
}

// ---------------------------------------------------------------------------
// 4. reconnect / resume
// ---------------------------------------------------------------------------

/// A client that disconnects mid-walk and dials the server again resumes from
/// the cursor it kept, picks up what changed while it was away, and folds to
/// the same feed a single uninterrupted read produces.
///
/// The cursor is the whole resume protocol — there is no per-connection walk
/// state on the server — so this pins that a reconnect costs a caller nothing
/// but the round trip.
#[test]
fn a_client_that_reconnects_mid_walk_resumes_from_its_cursor_and_folds_to_the_same_feed() {
    const TRIALS: usize = 40;
    const PAGE: usize = 6;

    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("reconnect-resume"))
        .unwrap();
    let trials: Vec<TrialId> = (0..TRIALS)
        .map(|index| dense_trial(&backend, study, 2, 4, 0x2000 + index as u64))
        .collect();
    let addr = serve_backend(shared(&backend));

    let mut folded: BTreeMap<TrialId, (u64, FrozenTrial)> = BTreeMap::new();
    let mut cursor = Cursor::BEGIN;

    let first = RemoteStorage::try_new(addr).unwrap();
    for _ in 0..2 {
        let page = first.sync_limited(study, cursor, PAGE).unwrap();
        assert!(
            page.more,
            "the walk must still be unfinished when it is cut"
        );
        cursor = page.cursor;
        fold(&mut folded, page.deltas);
    }
    let cut_at = cursor;
    // A hard disconnect: the socket and its server handler thread are gone.
    drop(first);
    assert!(
        folded.len() < TRIALS,
        "the walk must be genuinely mid-feed at the cut"
    );

    // Something changes while the client is away; the resumed walk must see it.
    backend.report(trials[0], 9, &[9.0]).unwrap();

    let second = RemoteStorage::try_new(addr).unwrap();
    loop {
        let page = second.sync_limited(study, cursor, PAGE).unwrap();
        assert_page_has_distinct_trials(&page);
        cursor = page.cursor;
        let more = page.more;
        fold(&mut folded, page.deltas);
        if !more {
            break;
        }
    }
    assert!(
        cursor.get() > cut_at.get(),
        "the resumed walk must advance past the cut"
    );

    // A third, entirely fresh client reads the whole feed in one go.
    let third = RemoteStorage::try_new(addr).unwrap();
    let all = third.sync(study, Cursor::BEGIN).unwrap();
    let mut reference = BTreeMap::new();
    fold(&mut reference, all.deltas);

    assert_eq!(
        cursor, all.cursor,
        "resumed and uninterrupted cursors agree"
    );
    assert_eq!(
        folded.len(),
        TRIALS,
        "no trial is lost across the reconnect"
    );
    assert_eq!(reference.len(), TRIALS);
    for (id, (_, trial)) in &reference {
        assert_eq!(
            &folded[id].1, trial,
            "trial {id} differs between the resumed walk and a single read"
        );
    }
    assert_eq!(
        folded[&trials[0]].1.intermediates.len(),
        3,
        "the write made while the client was disconnected must be picked up"
    );
}

// ---------------------------------------------------------------------------
// 5. loud version mismatch
// ---------------------------------------------------------------------------

/// A server announcing wire version 2 is refused by the client with a typed
/// error naming both versions. There is no compatibility mode to fall back to,
/// and the refusal happens before any request is sent.
#[test]
fn a_server_announcing_an_older_wire_version_is_refused_with_a_typed_error() {
    let (addr, handle) = handshake_only_server(b"{\"atune_wire\":2,\"accepted\":false}\n");
    let error = RemoteStorage::try_new(addr).expect_err("an older wire version must fail closed");
    match error {
        Error::Storage(message) => {
            assert!(
                message.contains("wire version mismatch"),
                "the refusal must name the fault: {message}"
            );
            assert!(
                message.contains(&format!("v{WIRE_VERSION}")) && message.contains("v2"),
                "the refusal must name both versions: {message}"
            );
        }
        other => panic!("expected a typed Storage error, got {other:?}"),
    }
    handle.join().unwrap();
}

/// The nastier half: a peer that says "accepted" while announcing version 2.
/// Trusting `accepted` alone would be a silent downgrade to a protocol this
/// build does not speak, so the announced version itself must be checked.
#[test]
fn a_server_that_accepts_at_an_older_wire_version_is_still_refused_without_downgrading() {
    let (addr, handle) = handshake_only_server(b"{\"atune_wire\":2,\"accepted\":true}\n");
    let error =
        RemoteStorage::try_new(addr).expect_err("an accepted-but-older version must fail closed");
    assert!(
        matches!(&error, Error::Storage(message) if message.contains("wire version mismatch")),
        "expected a loud version refusal, got {error:?}"
    );
    handle.join().unwrap();
}

/// The other direction, against the **real** server: a peer that announces wire
/// version 2 is told `accepted: false` at the current version and the connection
/// is closed. The server never serves a request to it, so an old client cannot
/// half-speak the new protocol.
#[test]
fn the_server_refuses_a_peer_announcing_an_older_wire_version_and_closes() {
    let backend = Arc::new(MemStorage::new());
    let addr = serve_backend(shared(&backend));

    let stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut writer = stream;
    writer.write_all(b"{\"atune_wire\":2}\n").unwrap();
    writer.flush().unwrap();

    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let hello: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(
        hello["accepted"],
        serde_json::Value::Bool(false),
        "an older peer must be refused, not tolerated: {line}"
    );
    assert_eq!(
        hello["atune_wire"],
        serde_json::Value::from(WIRE_VERSION),
        "the refusal must state the version actually spoken: {line}"
    );

    // A refused peer gets no service: the handler returns, so the stream ends
    // rather than carrying an answer to the request just written.
    let _ = writer.write_all(b"\"CatalogList\"\n");
    let _ = writer.flush();
    let mut rest = Vec::new();
    // Two endings satisfy that claim, and which one arrives is a race this test
    // cannot win. The request above is written to a socket the server is
    // closing without reading; if it lands in the receive queue *before* the
    // close, POSIX requires the close to send an `RST` rather than a `FIN`, and
    // the read below then fails with `ConnectionReset` instead of reporting
    // end-of-file. Both mean "closed without answering" — the only outcome this
    // test forbids is a *reply* — so both pass, and an `unwrap` here made the
    // faster half of a kernel race a red build.
    match reader.read_to_end(&mut rest) {
        Ok(_) => assert!(
            rest.is_empty(),
            "the server must close on a refused handshake, not answer: {rest:?}"
        ),
        Err(err) if err.kind() == io::ErrorKind::ConnectionReset => {}
        Err(err) => panic!("the stream must end, by EOF or by reset, not by {err}"),
    }
}

/// A raw peer that completes only the handshake, used to put a hostile or
/// out-of-date `ServerHello` in front of the client (the technique
/// `remote_conformance.rs` uses for lifecycle-version refusal).
fn handshake_only_server(response: &'static [u8]) -> (SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let mut writer = stream;
        writer.write_all(response).unwrap();
        writer.flush().unwrap();
    });
    (addr, handle)
}

// ---------------------------------------------------------------------------
// 5. bounded backend reads
// ---------------------------------------------------------------------------

/// Delegates to a `MemStorage` and records how the server reads the sync feed:
/// how many unbounded `sync` calls it made, and the most deltas any one backend
/// read returned. After the first bounded read it runs `after_first_page`
/// once, which is where a concurrent writer lands between page one and two.
struct BoundedReads {
    inner: Arc<MemStorage>,
    unbounded_syncs: AtomicUsize,
    largest_read: AtomicUsize,
    after_first_page: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl BoundedReads {
    fn new(inner: &Arc<MemStorage>) -> Self {
        Self {
            inner: Arc::clone(inner),
            unbounded_syncs: AtomicUsize::new(0),
            largest_read: AtomicUsize::new(0),
            after_first_page: Mutex::new(None),
        }
    }

    fn record(&self, deltas: usize) {
        self.largest_read
            .fetch_max(deltas, atomic::Ordering::SeqCst);
    }
}

impl Storage for BoundedReads {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        self.inner.create_study(cfg)
    }
    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        self.inner.study_config(study)
    }
    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        self.inner.create_trial(study, template)
    }
    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        self.inner.try_transition(trial, from, to)
    }
    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        self.inner.write_params(trial, batch)
    }
    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        self.inner.report(trial, step, values)
    }
    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        self.inner.set_values(trial, values)
    }
    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        self.inner.set_error(trial, message)
    }
    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        self.inner.heartbeat(trial, now_millis)
    }
    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        self.inner.put_state(scope, blob)
    }
    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        self.inner.get_state(scope)
    }
    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        self.inner.trial_lifecycle()
    }
    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        self.unbounded_syncs.fetch_add(1, atomic::Ordering::SeqCst);
        let feed = self.inner.sync(study, cursor)?;
        self.record(feed.deltas.len());
        Ok(feed)
    }
    fn sync_head(&self, study: StudyId) -> Result<Cursor> {
        self.inner.sync_head(study)
    }
    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        if max_trials == 0 {
            self.unbounded_syncs.fetch_add(1, atomic::Ordering::SeqCst);
        }
        let page = self.inner.sync_limited(study, cursor, max_trials)?;
        self.record(page.deltas.len());
        let hook = self.after_first_page.lock().unwrap().take();
        if let Some(hook) = hook {
            hook();
        }
        Ok(page)
    }
    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        self.inner.get_trial(trial)
    }
}

/// Walks `remote` with `sync_limited` pages of `page` trials until the server
/// says it is done, and returns the deltas and the final cursor.
fn walk(remote: &RemoteStorage, study: StudyId, page: usize) -> (Vec<TrialDelta>, Cursor) {
    let mut cursor = Cursor::BEGIN;
    let mut deltas = Vec::new();
    loop {
        let next = remote.sync_limited(study, cursor, page).unwrap();
        assert_page_has_distinct_trials(&next);
        assert!(next.deltas.len() <= page);
        cursor = next.cursor;
        deltas.extend(next.deltas);
        if !next.more {
            return (deltas, cursor);
        }
    }
}

/// a multi-page `sync` walk never asks the backend for the whole feed.
/// Each page is one bounded backend read, so the server's work and memory per
/// page follow the page bound rather than the size of the study.
#[test]
fn a_paged_sync_walk_reads_the_backend_one_bounded_page_at_a_time() {
    const TRIALS: usize = 40;
    const PAGE: usize = 4;

    let inner = Arc::new(MemStorage::new());
    let study = inner
        .create_study(StudyConfig::new("bounded-reads"))
        .unwrap();
    for index in 0..TRIALS {
        dense_trial(&inner, study, 2, 2, 0x7000 + index as u64);
    }
    let full = inner.sync(study, Cursor::BEGIN).unwrap();
    let backend = Arc::new(BoundedReads::new(&inner));
    let remote = RemoteStorage::try_new_embedded(Arc::clone(&backend) as Arc<dyn Storage>).unwrap();

    let (paged, cursor) = walk(&remote, study, PAGE);
    assert_eq!(cursor, full.cursor);
    assert_eq!(paged, full.deltas, "the paged walk folds to one full sync");
    // The client's own `sync` walks the default page shape through the same
    // server path.
    assert_eq!(remote.sync(study, Cursor::BEGIN).unwrap(), full);

    assert_eq!(
        backend.unbounded_syncs.load(atomic::Ordering::SeqCst),
        0,
        "the server must not materialize the whole feed for a paged walk"
    );
    assert!(backend.largest_read.load(atomic::Ordering::SeqCst) <= TRIALS.min(512),);
    // One `sync_limited` walk reads at most a page per backend call.
    let narrow = Arc::new(BoundedReads::new(&inner));
    let remote = RemoteStorage::try_new_embedded(Arc::clone(&narrow) as Arc<dyn Storage>).unwrap();
    let _ = walk(&remote, study, PAGE);
    assert!(
        narrow.largest_read.load(atomic::Ordering::SeqCst) <= PAGE,
        "a backend read returned {} deltas for a {PAGE}-trial page",
        narrow.largest_read.load(atomic::Ordering::SeqCst)
    );
}

/// a walk serves trials whose latest change is at or before its read
/// epoch. A trial the walk had not reached when it was rewritten after page
/// one is left to the next `sync`, at its new state; one it had already served
/// keeps the state it was served at. Walk plus tail folds to a full re-read.
#[test]
fn a_trial_rewritten_after_page_one_moves_to_the_next_sync() {
    const TRIALS: usize = 12;
    const PAGE: usize = 3;

    let inner = Arc::new(MemStorage::new());
    let study = inner.create_study(StudyConfig::new("read-epoch")).unwrap();
    let trials: Vec<TrialId> = (0..TRIALS)
        .map(|index| dense_trial(&inner, study, 1, 1, 0x7100 + index as u64))
        .collect();
    let epoch = inner.sync(study, Cursor::BEGIN).unwrap().cursor;
    let served = trials[0];
    let unreached = trials[TRIALS - 1];
    let backend = Arc::new(BoundedReads::new(&inner));
    let writer = Arc::clone(&inner);
    *backend.after_first_page.lock().unwrap() = Some(Box::new(move || {
        writer.report(served, 9, &[-1.0]).unwrap();
        writer.report(unreached, 9, &[-2.0]).unwrap();
    }));
    let remote = RemoteStorage::try_new_embedded(Arc::clone(&backend) as Arc<dyn Storage>).unwrap();

    let (walked, cursor) = walk(&remote, study, PAGE);
    assert_eq!(cursor, epoch, "the walk ends at its read epoch");
    let ids: Vec<TrialId> = walked.iter().map(|delta| delta.trial.id).collect();
    assert_eq!(
        ids,
        trials[..TRIALS - 1],
        "the unreached rewritten trial is left out"
    );
    assert_eq!(
        walked[0].trial.intermediates.len(),
        1,
        "page one's state is kept"
    );

    let tail = remote.sync(study, cursor).unwrap();
    let tail_ids: Vec<TrialId> = tail.deltas.iter().map(|delta| delta.trial.id).collect();
    assert_eq!(tail_ids, vec![served, unreached]);
    let mut folded = BTreeMap::new();
    fold(&mut folded, walked);
    fold(&mut folded, tail.deltas);
    let mut whole = BTreeMap::new();
    let full = inner.sync(study, Cursor::BEGIN).unwrap();
    fold(&mut whole, full.deltas);
    assert_eq!(tail.cursor, full.cursor);
    assert_eq!(folded, whole, "walk plus tail folds to a full re-read");
}
