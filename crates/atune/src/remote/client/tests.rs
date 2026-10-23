//! Remote client protocol tests.

use super::atomic_import::{import_chunk_request_len, plan_import_chunks};
use super::paging::{MAX_WALK_PAGES, TRIAL_REPORT_BYTES_RESOURCE, admit_reports};
use super::{Connection, RemoteStorage, WalkProgress};
use crate::remote::server::DEFAULT_MAX_PAGE_SESSION_BYTES;
use crate::remote::wire::{
    ATOMIC_IMPORT_UNKNOWN_PREFIX, AtomicImportRequestEnvelope, AtomicImportResponseEnvelope,
    AtomicImportToken, AtomicImportV1Request, AtomicImportV1Response, ClientHello, ClientRole,
    DEFAULT_IMPORT_CHUNK_BYTES, FrozenTrialRepr, LifecycleCapability, MAX_FRAME_BYTES, PageToken,
    Payload, REQUEST_ID_FIRST, Request, RequestEnvelope, ResponseEnvelopeRef, ServerHello,
    SnapshotPageRepr, TrialChunkRepr, TrialDeltaChunkRepr, WIRE_VERSION, WireError, WireF64,
    WireResult, encoded_len, encoded_len_frozen_trial, read_frame, write_frame,
};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::storage::{
    ClaimRequest, ClaimTarget, Cursor, ImportBatch, ImportOutcome, ImportStudy, ImportTrial,
    SnapshotConsistency, SnapshotRequest, Storage, TrialLifecycleStorage,
};
use atune_core::study::StudyConfig;
use atune_core::trial::FrozenTrial;
use std::collections::{BTreeMap, BTreeSet};
use std::io::BufReader;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// How many requests a scripted peer answers before it hangs up. A walk
/// that refuses to spin needs one or two; a walk that spins fails on the
/// closed socket instead of running forever.
const SCRIPTED_ANSWERS: usize = 10_000;

/// Answers every request on one accepted connection with `answer`, until
/// the client hangs up or [`SCRIPTED_ANSWERS`] have been sent, and returns
/// how many requests it answered.
fn scripted_peer(
    answer: impl Fn(&Request) -> WireResult + Send + 'static,
) -> (SocketAddr, thread::JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut answered = 0;
        while answered < SCRIPTED_ANSWERS {
            let Ok(Some(bytes)) = read_frame(&mut reader, MAX_FRAME_BYTES) else {
                break;
            };
            let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
            let result = answer(&request.request);
            if write_frame(
                &mut stream,
                &ResponseEnvelopeRef {
                    seq: request.seq,
                    request_id: request.request_id,
                    result: &result,
                },
            )
            .is_err()
            {
                break;
            }
            answered += 1;
        }
        answered
    });
    (addr, peer)
}

/// A data-connection-only client of the peer at `addr`.
fn scripted_remote(addr: SocketAddr) -> RemoteStorage {
    let stream = TcpStream::connect(addr).unwrap();
    RemoteStorage {
        conn: Mutex::new(Connection {
            reader: BufReader::new(stream),
            addr,
            lifecycle_v1: false,
            outbox_pages: false,
            atomic_import_v1: false,
            finalization_ownership_v1: false,
            server_incarnation: 7,
            poisoned: false,
            next_seq: 1,
            next_request_id: REQUEST_ID_FIRST,
        }),
        control: Mutex::new(None),
        page_sessions: Mutex::new(BTreeMap::new()),
        active_page_walks: Mutex::new(BTreeSet::new()),
        addr,
        role: ClientRole::Writer,
        lifecycle_v1: false,
        outbox_pages: false,
        atomic_import_v1: false,
        finalization_ownership_v1: false,
        client_namespace: 1,
        next_operation: AtomicU64::new(1),
        _server: None,
    }
}

/// Runs `read` against a client of the peer at `addr` on its own thread
/// and fails the test if it is still running at the deadline. The client
/// is dropped before returning, so the peer sees the hang-up.
fn within_deadline<T: Send + 'static>(
    addr: SocketAddr,
    read: impl FnOnce(&RemoteStorage) -> T + Send + 'static,
) -> T {
    let (done, outcome) = mpsc::channel();
    thread::spawn(move || {
        let remote = scripted_remote(addr);
        let result = read(&remote);
        drop(remote);
        let _ = done.send(result);
    });
    outcome
        .recv_timeout(Duration::from_secs(120))
        .expect("the paged read must end in a typed result, not spin")
}

/// One whole trial delta at `seq`, as a sync or snapshot page carries it.
fn whole_delta(seq: u64) -> TrialDeltaChunkRepr {
    TrialDeltaChunkRepr {
        seq,
        chunk: TrialChunkRepr {
            trial: FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(1), 0)
                .into(),
            from: 0,
            total: 0,
            session: None,
        },
    }
}

#[test]
fn sync_refuses_a_server_that_repeats_its_page() {
    // One page repeating its delta at the same cursor, and one carrying
    // nothing at all: neither can ever reach `more: false`.
    for (deltas, cursor, answers) in [
        (vec![whole_delta(1)], Cursor::new(1), 2),
        (Vec::new(), Cursor::BEGIN, 1),
    ] {
        let (addr, peer) = scripted_peer(move |request| {
            assert!(matches!(request, Request::Sync { .. }), "{request:?}");
            WireResult::Ok(Payload::Sync {
                deltas: deltas.clone(),
                cursor,
                more: true,
                session: Some(PageToken::new(7, 1)),
            })
        });
        let result = within_deadline(addr, |remote| remote.sync(StudyId::new(1), Cursor::BEGIN));
        assert!(
            matches!(&result, Err(Error::Storage(message)) if message.contains("walk stalled")),
            "{result:?}"
        );
        assert_eq!(
            peer.join().unwrap(),
            answers,
            "the walk stops at the repeat"
        );
    }
}

#[test]
fn read_snapshot_refuses_a_server_that_repeats_its_page() {
    for (deltas, cursor, answers) in [
        (vec![whole_delta(1)], Cursor::new(1), 2),
        (Vec::new(), Cursor::BEGIN, 1),
    ] {
        let (addr, peer) = scripted_peer(move |request| {
            assert!(matches!(request, Request::Snapshot { .. }), "{request:?}");
            WireResult::Ok(Payload::Snapshot(SnapshotPageRepr {
                deltas: deltas.clone(),
                cursor,
                states: Vec::new(),
                outboxes: Vec::new(),
                consistency: SnapshotConsistency::Atomic.into(),
                more: true,
                session: Some(PageToken::new(7, 1)),
            }))
        });
        let result = within_deadline(addr, |remote| {
            remote
                .read_snapshot(&SnapshotRequest::new(StudyId::new(1)))
                .map(|snapshot| snapshot.deltas().len())
        });
        assert!(
            matches!(&result, Err(Error::Storage(message)) if message.contains("walk stalled")),
            "{result:?}"
        );
        assert_eq!(
            peer.join().unwrap(),
            answers,
            "the walk stops at the repeat"
        );
    }
}

#[test]
fn get_trial_refuses_a_declared_total_past_the_admission_bound() {
    // Every window is well formed and advances by one report, so only the
    // declared total says this trial can never be reassembled in bounds.
    let total = DEFAULT_MAX_PAGE_SESSION_BYTES as u64 + 1;
    let (addr, peer) = scripted_peer(move |request| {
        let Request::GetTrial { from, .. } = request else {
            panic!("only trial windows are requested: {request:?}");
        };
        let mut trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(1), 0);
        trial.intermediates = vec![(*from, vec![1.0])];
        WireResult::Ok(Payload::Trial(TrialChunkRepr {
            trial: FrozenTrialRepr::from(trial),
            from: *from,
            total,
            session: Some(PageToken::new(7, 1)),
        }))
    });
    let result = within_deadline(addr, |remote| {
        remote
            .get_trial(TrialId::new(1))
            .map(|trial| trial.intermediates.len())
    });
    assert!(
        matches!(
            &result,
            Err(Error::ResourceLimit { resource, limit })
                if resource == "remote trial intermediate bytes"
                    && *limit == DEFAULT_MAX_PAGE_SESSION_BYTES
        ),
        "{result:?}"
    );
    assert_eq!(peer.join().unwrap(), 1, "no continuation is requested");
}

#[test]
fn walk_progress_refuses_a_page_that_cannot_advance() {
    let mut progress = WalkProgress::new("snapshot", Cursor::new(3));
    progress.admit(Cursor::new(5), 2, 0).unwrap();
    // Side-state and outbox pages report the walk's starting cursor.
    progress.admit(Cursor::new(3), 0, 4).unwrap();
    progress.admit(Cursor::new(3), 0, 1).unwrap();
    for (cursor, deltas, others) in [(5, 1, 0), (4, 1, 3), (3, 0, 0), (5, 0, 0)] {
        let refused = progress.admit(Cursor::new(cursor), deltas, others);
        assert!(
            matches!(&refused, Err(Error::Storage(message)) if message.contains("walk stalled")),
            "{refused:?}"
        );
    }
    progress.admit(Cursor::new(6), 0, 0).unwrap();
    progress.admit(Cursor::new(9), 1, 0).unwrap();
}

#[test]
fn walk_progress_caps_pages_per_walk() {
    let mut progress = WalkProgress::new("sync", Cursor::BEGIN);
    for page in 1..MAX_WALK_PAGES as u64 {
        progress.admit(Cursor::new(page), 1, 0).unwrap();
    }
    // With the final page, the walk would read one page past the cap.
    let refused = progress.admit(Cursor::new(MAX_WALK_PAGES as u64), 1, 0);
    assert!(
        matches!(
            &refused,
            Err(Error::Storage(message)) if message.contains("did not finish within")
        ),
        "{refused:?}"
    );
}

#[test]
fn admit_reports_charges_what_the_server_charges_and_refuses_past_the_limit() {
    let mut trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(1), 0);
    let head = encoded_len_frozen_trial(&trial).unwrap();
    trial.intermediates = vec![(0, vec![1.0]), (1, vec![2.5, -0.0]), (7, vec![f64::NAN])];
    let charged = encoded_len_frozen_trial(&trial).unwrap() - head;
    let rows: Vec<_> = trial
        .intermediates
        .iter()
        .map(|(step, values)| (*step, WireF64::wrap_all(values)))
        .collect();
    let (first, second) = rows.split_at(2);

    let retained = admit_reports(0, first, charged).unwrap();
    assert_eq!(admit_reports(retained, &[], 0).unwrap(), retained);
    assert_eq!(
        admit_reports(retained, second, charged).unwrap(),
        charged,
        "windows add up to the server's encoded charge for the same reports"
    );
    let refused = admit_reports(retained, second, charged - 1);
    assert!(
        matches!(
            &refused,
            Err(Error::ResourceLimit { resource, limit })
                if resource == TRIAL_REPORT_BYTES_RESOURCE && *limit == charged - 1
        ),
        "{refused:?}"
    );
}

#[test]
fn semantic_commit_mismatch_is_unknown_without_poisoning_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        for result in [
            WireResult::Ok(Payload::Unit),
            WireResult::Ok(Payload::AtomicImport(
                AtomicImportResponseEnvelope::AtomicImportV1(AtomicImportV1Response::Unit),
            )),
        ] {
            let bytes = read_frame(&mut reader, MAX_FRAME_BYTES).unwrap().unwrap();
            let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
            assert!(matches!(
                &request.request,
                Request::AtomicImport {
                    request: AtomicImportRequestEnvelope::AtomicImportV1(
                        AtomicImportV1Request::Commit { .. }
                    )
                }
            ));
            write_frame(
                &mut stream,
                &ResponseEnvelopeRef {
                    seq: request.seq,
                    request_id: request.request_id,
                    result: &result,
                },
            )
            .unwrap();
        }
    });

    let stream = TcpStream::connect(addr).unwrap();
    let remote = RemoteStorage {
        conn: Mutex::new(Connection {
            reader: BufReader::new(stream),
            addr,
            lifecycle_v1: false,
            outbox_pages: false,
            atomic_import_v1: true,
            finalization_ownership_v1: false,
            server_incarnation: 7,
            poisoned: false,
            next_seq: 1,
            next_request_id: REQUEST_ID_FIRST,
        }),
        control: Mutex::new(None),
        page_sessions: Mutex::new(BTreeMap::new()),
        active_page_walks: Mutex::new(BTreeSet::new()),
        addr,
        role: ClientRole::Writer,
        lifecycle_v1: false,
        outbox_pages: false,
        atomic_import_v1: true,
        finalization_ownership_v1: false,
        client_namespace: 1,
        next_operation: AtomicU64::new(1),
        _server: None,
    };

    for sequence in 1..=2 {
        assert!(matches!(
            remote.atomic_import_call(AtomicImportV1Request::Commit {
                session: AtomicImportToken::new(7, sequence),
            }),
            Err(Error::Storage(message))
                if message.starts_with(ATOMIC_IMPORT_UNKNOWN_PREFIX)
        ));
    }
    assert!(!remote.conn.lock().unwrap().poisoned);
    peer.join().unwrap();
}

/// A peer that reads the first request on its first connection and hangs
/// up without answering, as a server does when it stops after its backend
/// may have committed that request. It then answers the client's reconnect
/// handshake as a restarted server, incarnation 8, and returns how many
/// requests reached that new incarnation. Each is refused, so a client that
/// wrongly replays one fails instead of waiting for an answer.
fn restarting_peer() -> (SocketAddr, thread::JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (first, _) = listener.accept().unwrap();
        let mut first = BufReader::new(first);
        let bytes = read_frame(&mut first, MAX_FRAME_BYTES).unwrap().unwrap();
        let _: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
        drop(first);

        let (mut second, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(second.try_clone().unwrap());
        let bytes = read_frame(&mut reader, MAX_FRAME_BYTES).unwrap().unwrap();
        let hello: ClientHello = serde_json::from_slice(&bytes).unwrap();
        write_frame(
            &mut second,
            &ServerHello {
                atune_wire: WIRE_VERSION,
                accepted: true,
                lifecycle: Some(LifecycleCapability::CURRENT),
                outbox_pages: None,
                atomic_import: None,
                finalization_ownership: None,
                error: None,
                server_incarnation: 8,
                role: hello.role,
                page_tokens: true,
            },
        )
        .unwrap();
        let mut reached = 0;
        while let Ok(Some(bytes)) = read_frame(&mut reader, MAX_FRAME_BYTES) {
            reached += 1;
            let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
            let refused = WireResult::Err(WireError::Storage("restarted peer refuses".to_owned()));
            let _ = write_frame(
                &mut second,
                &ResponseEnvelopeRef {
                    seq: request.seq,
                    request_id: request.request_id,
                    result: &refused,
                },
            );
        }
        reached
    });
    (addr, peer)
}

/// A lifecycle writer whose control connection to `control` was negotiated
/// with server incarnation 7, beside an idle data connection to `data`.
fn lifecycle_remote(control: SocketAddr, data: SocketAddr) -> RemoteStorage {
    let connection = |addr: SocketAddr| Connection {
        reader: BufReader::new(TcpStream::connect(addr).unwrap()),
        addr,
        lifecycle_v1: true,
        outbox_pages: false,
        atomic_import_v1: false,
        finalization_ownership_v1: false,
        server_incarnation: 7,
        poisoned: false,
        next_seq: 1,
        next_request_id: REQUEST_ID_FIRST,
    };
    RemoteStorage {
        conn: Mutex::new(connection(data)),
        control: Mutex::new(Some(connection(control))),
        page_sessions: Mutex::new(BTreeMap::new()),
        active_page_walks: Mutex::new(BTreeSet::new()),
        addr: control,
        role: ClientRole::Writer,
        lifecycle_v1: true,
        outbox_pages: false,
        atomic_import_v1: false,
        finalization_ownership_v1: false,
        client_namespace: 1,
        next_operation: AtomicU64::new(1),
        _server: None,
    }
}

/// a lifecycle mutation whose response is lost may have
/// committed before the server restarted. The reconnect reaches a new
/// incarnation, whose replay ledger is gone, so the call is
/// `OutcomeUncertain` rather than `Unsupported`, and nothing is replayed
/// against the new incarnation. A read has no commit outcome and keeps its
/// `Unsupported` answer.
#[test]
fn a_lost_lifecycle_mutation_across_a_server_restart_is_outcome_uncertain() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();

    let (control, peer) = restarting_peer();
    let remote = lifecycle_remote(control, data);
    let claimed = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(
        matches!(
            &claimed,
            Err(Error::OutcomeUncertain(message)) if message.contains("restarted")
        ),
        "{claimed:?}"
    );
    assert!(!claimed.unwrap_err().is_retryable());
    drop(remote);
    assert_eq!(
        peer.join().unwrap(),
        0,
        "a mutation that may have committed must not reach the new incarnation"
    );

    let (control, peer) = restarting_peer();
    let remote = lifecycle_remote(control, data);
    let observed = remote.observe(TrialId::new(1));
    assert!(
        matches!(&observed, Err(Error::Unsupported(_))),
        "{observed:?}"
    );
    drop(remote);
    assert_eq!(peer.join().unwrap(), 0);
    drop(idle);
}

fn packing_batch() -> ImportBatch {
    let study = |name: &str| ImportStudy {
        config: StudyConfig::new(name),
        user_attrs: BTreeMap::new(),
    };
    let trial = |index: u8| ImportTrial {
        study: usize::from(index % 3),
        params: Vec::new(),
        intermediates: vec![(0, vec![f64::from(index)])],
        user_attrs: BTreeMap::from([(
            "payload".to_owned(),
            serde_json::Value::String("x".repeat(64 * (1 + usize::from(index)))),
        )]),
        constraints: None,
        outcome: ImportOutcome::Complete(vec![f64::from(index) / 8.0]),
    };
    ImportBatch {
        studies: vec![study("pack-a"), study("pack-b"), study("pack-c")],
        trials: (0..7).map(trial).collect(),
    }
}

#[test]
fn packed_import_chunks_are_exact_ordered_and_within_budget() {
    let session = AtomicImportToken::new(3, 41);
    let batch = packing_batch();
    let items = batch.studies.len() + batch.trials.len();

    let whole = plan_import_chunks(session, &batch, DEFAULT_IMPORT_CHUNK_BYTES).unwrap();
    assert_eq!(
        whole.len(),
        1,
        "a small batch fits one default-budget chunk"
    );

    let budget = whole[0].bytes / 3;
    let plans = plan_import_chunks(session, &batch, budget).unwrap();
    assert!(
        plans.len() > 1 && plans.len() < items,
        "packing must need several chunks yet fewer than one per item: {}",
        plans.len()
    );
    assert!(
        plans
            .iter()
            .any(|plan| !plan.studies.is_empty() && !plan.trials.is_empty()),
        "a chunk may end the studies and start the trials: {plans:?}"
    );
    let (mut studies, mut trials) = (Vec::new(), Vec::new());
    for (index, plan) in plans.iter().enumerate() {
        let request = plan.request(session, &batch);
        assert_eq!(
            import_chunk_request_len(request.clone()).unwrap(),
            plan.bytes,
            "chunk {index}'s planned size is its exact encoded size"
        );
        assert!(plan.bytes <= budget, "chunk {index} exceeds the budget");
        if let Some(next) = plans.get(index + 1) {
            // Greedy packing: the next chunk's first item did not fit here.
            let (same_lane_open, first_next) = if next.studies.is_empty() {
                (
                    !plan.trials.is_empty(),
                    encoded_len(&batch.trials[next.trials.start]).unwrap(),
                )
            } else {
                (
                    !plan.studies.is_empty(),
                    encoded_len(&batch.studies[next.studies.start]).unwrap(),
                )
            };
            assert!(
                plan.bytes + usize::from(same_lane_open) + first_next > budget,
                "chunk {index} closed while the next item still fit"
            );
        }
        let AtomicImportV1Request::Chunk {
            studies: chunk_studies,
            trials: chunk_trials,
            ..
        } = request
        else {
            panic!("a plan always builds a chunk request");
        };
        assert!(!chunk_studies.is_empty() || !chunk_trials.is_empty());
        studies.extend(chunk_studies);
        trials.extend(chunk_trials);
    }
    assert_eq!(
        ImportBatch { studies, trials },
        batch,
        "the chunks concatenate to the source batch in order"
    );

    assert!(matches!(
        plan_import_chunks(session, &batch, whole[0].bytes / 50),
        Err(Error::ResourceLimit { resource, .. }) if resource == "atomic import chunk bytes"
    ));
    assert_eq!(
        plan_import_chunks(
            session,
            &ImportBatch {
                studies: Vec::new(),
                trials: Vec::new(),
            },
            budget
        )
        .unwrap(),
        Vec::new(),
        "an empty batch stages no chunk"
    );
}
