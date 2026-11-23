//! Remote client protocol tests.

use super::paging::{MAX_WALK_PAGES, PageWalkKey, TRIAL_REPORT_BYTES_RESOURCE, WalkProgress};
use super::{Connection, RemoteStorage, atomic_import};
use crate::remote::server::DEFAULT_MAX_PAGE_SESSION_BYTES;
use crate::remote::wire::{
    self, AtomicImportCapability, AtomicImportRequestEnvelope, AtomicImportResponseEnvelope,
    AtomicImportToken, AtomicImportV1Request, AtomicImportV1Response, ClientHello, ClientRole,
    DEFAULT_IMPORT_CHUNK_BYTES, FrozenTrialRepr, LifecycleAttempt, LifecycleCapability,
    LifecycleRequestEnvelope, MAX_FRAME_BYTES, PageLimit, PageToken, Payload, REQUEST_ID_FIRST,
    Request, RequestEnvelope, RequestEnvelopeRef, ResponseEnvelopeRef, ServerHello,
    SnapshotPageRepr, StorageErrorEscapingCapability, TrialChunkRepr, TrialDeltaChunkRepr,
    WIRE_VERSION, WireError, WireF64, WireResult,
};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::storage::{
    ClaimRequest, ClaimTarget, Cursor, ImportBatch, ImportOutcome, ImportStudy, ImportTrial, Scope,
    SnapshotConsistency, SnapshotRequest, StateBlob, Storage, TrialLifecycleStorage,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, Intermediate};
use std::collections::{BTreeMap, BTreeSet};
use std::io::BufReader;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::AtomicU64;
use std::sync::{Mutex, atomic, mpsc};
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;

/// How many requests a scripted peer answers before it hangs up. A walk
/// that refuses to spin needs one or two; a walk that spins fails on the
/// closed socket instead of running forever.
const SCRIPTED_ANSWERS: usize = 10_000;

fn poison<T: Send>(mutex: &Mutex<T>) {
    thread::scope(|scope| {
        let _ = scope
            .spawn(|| {
                let _guard = mutex.lock().unwrap();
                panic!("poison test mutex");
            })
            .join();
    });
}

/// Answers every request on one accepted connection with `answer`, until
/// the client hangs up or [`SCRIPTED_ANSWERS`] have been sent, and returns
/// how many requests it answered.
fn scripted_peer(
    answer: impl Fn(&Request) -> WireResult + Send + 'static,
) -> (SocketAddr, JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut answered = 0;
        while answered < SCRIPTED_ANSWERS {
            let Ok(Some(bytes)) = wire::read_frame(&mut reader, MAX_FRAME_BYTES) else {
                break;
            };
            let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
            let result = answer(&request.request);
            if wire::write_frame(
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

#[test]
fn new_client_keeps_legacy_error_decoding_when_old_server_omits_capability() {
    use crate::remote::wire::{
        BACKPRESSURE_PREFIX, FinalizationOwnershipCapability, OutboxPagesCapability,
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let hello: ClientHello = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            hello.storage_error_escaping,
            Some(StorageErrorEscapingCapability::CURRENT)
        );
        wire::write_frame(
            &mut stream,
            &ServerHello {
                atune_wire: WIRE_VERSION,
                accepted: true,
                lifecycle: Some(LifecycleCapability::CURRENT),
                outbox_pages: Some(OutboxPagesCapability::CURRENT),
                atomic_import: Some(AtomicImportCapability::V1),
                finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
                storage_error_escaping: None,
                error: None,
                server_incarnation: 1,
                role: hello.role,
                page_tokens: true,
            },
        )
        .unwrap();
        let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
        let response = WireResult::Err(WireError::Storage(format!(
            "{BACKPRESSURE_PREFIX}legacy backend quota"
        )));
        wire::write_frame(
            &mut stream,
            &ResponseEnvelopeRef {
                seq: request.seq,
                request_id: request.request_id,
                result: &response,
            },
        )
        .unwrap();
    });

    let remote = RemoteStorage::try_new(addr).unwrap();
    assert!(matches!(
        remote.create_study(StudyConfig::new("legacy-peer")),
        Err(Error::Backpressure(message)) if message == "legacy backend quota"
    ));
    peer.join().unwrap();
}

#[test]
fn client_rejects_an_unknown_server_storage_error_escaping_version() {
    use crate::remote::wire::{
        AtomicImportCapability, FinalizationOwnershipCapability, OutboxPagesCapability,
        StorageErrorEscapingCapability,
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let hello: ClientHello = serde_json::from_slice(&bytes).unwrap();
        wire::write_frame(
            &mut stream,
            &ServerHello {
                atune_wire: WIRE_VERSION,
                accepted: true,
                lifecycle: Some(LifecycleCapability::CURRENT),
                outbox_pages: Some(OutboxPagesCapability::CURRENT),
                atomic_import: Some(AtomicImportCapability::V1),
                finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
                storage_error_escaping: Some(StorageErrorEscapingCapability { version: u32::MAX }),
                error: None,
                server_incarnation: 1,
                role: hello.role,
                page_tokens: true,
            },
        )
        .unwrap();
    });

    let result = RemoteStorage::try_new(addr);
    assert!(matches!(
        result,
        Err(Error::Incompatible { param, .. }) if param == "remote.storage_error_escaping"
    ));
    peer.join().unwrap();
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
            atomic_import_version: 0,
            finalization_ownership_v1: false,
            storage_error_escaping_v1: false,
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
        atomic_import_version: 0,
        finalization_ownership_v1: false,
        client_namespace: 1,
        next_operation: AtomicU64::new(1),
        _server: None,
    }
}

#[test]
fn poisoned_client_mutexes_fail_closed_with_storage_errors() {
    let (addr, peer) = scripted_peer(|_| WireResult::Ok(Payload::Unit));
    let mut remote = scripted_remote(addr);

    poison(&remote.conn);
    assert!(matches!(
        remote.call(&Request::CatalogList),
        Err(Error::Storage(message)) if message.contains("connection mutex is poisoned")
    ));
    remote.atomic_import_version = 1;
    assert!(matches!(
        remote.atomic_import_call(AtomicImportV1Request::Commit {
            session: AtomicImportToken::new(7, 1),
        }),
        Err(Error::Storage(message)) if message.contains("connection mutex is poisoned")
    ));

    remote.lifecycle_v1 = true;
    poison(&remote.control);
    assert!(matches!(
        remote.claim(ClaimRequest::new(
            ClaimTarget::Paused(TrialId::new(1)),
            WorkerId::new(1),
            10,
        )),
        Err(Error::Storage(message)) if message.contains("lifecycle control mutex is poisoned")
    ));

    poison(&remote.active_page_walks);
    assert!(matches!(
        remote.sync_limited(StudyId::new(1), Cursor::default(), 1),
        Err(Error::Storage(message)) if message.contains("active page walks mutex is poisoned")
    ));

    poison(&remote.page_sessions);
    assert!(matches!(
        remote.page_session_for(PageWalkKey::new(
            StudyId::new(1),
            Cursor::default(),
            PageLimit::default(),
        )),
        Err(Error::Storage(message)) if message.contains("page sessions mutex is poisoned")
    ));

    drop(remote);
    assert_eq!(peer.join().unwrap(), 0, "poisoned calls send no requests");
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
        .recv_timeout(Duration::from_mins(2))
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
fn read_snapshot_refuses_repeated_side_state_at_an_unchanged_cursor() {
    let answered = AtomicU64::new(0);
    let (addr, peer) = scripted_peer(move |request| {
        assert!(matches!(request, Request::Snapshot { .. }), "{request:?}");
        let page = answered.fetch_add(1, atomic::Ordering::Relaxed);
        WireResult::Ok(Payload::Snapshot(SnapshotPageRepr {
            deltas: Vec::new(),
            cursor: Cursor::BEGIN,
            states: if page < 2 {
                vec![(
                    Scope::Study(StudyId::new(1)),
                    StateBlob::encode("test", 1, &()).unwrap(),
                )]
            } else {
                Vec::new()
            },
            outboxes: Vec::new(),
            consistency: SnapshotConsistency::Atomic.into(),
            more: page < 2,
            session: (page < 2).then_some(PageToken::new(7, 1)),
        }))
    });
    let result = within_deadline(addr, |remote| {
        remote
            .read_snapshot(
                &SnapshotRequest::new(StudyId::new(1)).with_scopes([Scope::Study(StudyId::new(1))]),
            )
            .map(|snapshot| snapshot.states().len())
    });
    assert!(
        matches!(&result, Err(Error::Storage(message)) if message.contains("walk stalled")),
        "{result:?}"
    );
    assert_eq!(
        peer.join().unwrap(),
        2,
        "the repeated side state is refused"
    );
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
        trial.intermediates = vec![Intermediate {
            step: *from,
            values: vec![1.0],
        }];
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
fn initial_get_trial_page_restart_is_returned_without_retrying() {
    let (addr, peer) = scripted_peer(|request| {
        assert!(matches!(
            request,
            Request::GetTrial {
                from: 0,
                session: None,
                ..
            }
        ));
        WireResult::Err(WireError::Storage(
            "page session restart required: expired".to_owned(),
        ))
    });
    let remote = scripted_remote(addr);
    let result = remote.get_trial(TrialId::new(1));
    assert!(
        matches!(&result, Err(Error::Storage(message)) if message.contains("page session restart required")),
        "{result:?}"
    );
    drop(remote);
    assert_eq!(peer.join().unwrap(), 1, "the initial RPC is not retried");
}

#[test]
fn walk_progress_refuses_a_page_that_cannot_advance() {
    let mut progress = WalkProgress::new("snapshot", Cursor::new(3));
    progress.admit(Cursor::new(5), 2, 0).unwrap();
    // Side-state and outbox pages report the walk's starting cursor.
    progress.admit(Cursor::new(3), 0, 4).unwrap();
    let repeated_side_state = progress.admit(Cursor::new(3), 0, 0);
    assert!(
        matches!(&repeated_side_state, Err(Error::Storage(message)) if message.contains("walk stalled")),
        "{repeated_side_state:?}"
    );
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
    let head = wire::encoded_len_frozen_trial(&trial).unwrap();
    trial.intermediates = vec![
        Intermediate {
            step: 0,
            values: vec![1.0],
        },
        Intermediate {
            step: 1,
            values: vec![2.5, -0.0],
        },
        Intermediate {
            step: 7,
            values: vec![f64::NAN],
        },
    ];
    let charged = wire::encoded_len_frozen_trial(&trial).unwrap() - head;
    let rows: Vec<_> = trial
        .intermediates
        .iter()
        .map(|report| (report.step, WireF64::wrap_all(&report.values)))
        .collect();
    let (first, second) = rows.split_at(2);

    let retained = super::paging::admit_reports(0, first, charged).unwrap();
    assert_eq!(
        super::paging::admit_reports(retained, &[], 0).unwrap(),
        retained
    );
    assert_eq!(
        super::paging::admit_reports(retained, second, charged).unwrap(),
        charged,
        "windows add up to the server's encoded charge for the same reports"
    );
    let refused = super::paging::admit_reports(retained, second, charged - 1);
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
            let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
                .unwrap()
                .unwrap();
            let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
            assert!(matches!(
                &request.request,
                Request::AtomicImport {
                    request: AtomicImportRequestEnvelope::AtomicImportV1(
                        AtomicImportV1Request::Commit { .. }
                    )
                }
            ));
            wire::write_frame(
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
            atomic_import_version: 1,
            finalization_ownership_v1: false,
            storage_error_escaping_v1: false,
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
        atomic_import_version: 1,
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
            Err(Error::OutcomeUncertain(_))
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
fn restarting_peer() -> (SocketAddr, JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (first, _) = listener.accept().unwrap();
        let mut first = BufReader::new(first);
        let bytes = wire::read_frame(&mut first, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let _: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
        drop(first);

        let (mut second, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(second.try_clone().unwrap());
        let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let hello: ClientHello = serde_json::from_slice(&bytes).unwrap();
        wire::write_frame(
            &mut second,
            &ServerHello {
                atune_wire: WIRE_VERSION,
                accepted: true,
                lifecycle: Some(LifecycleCapability::CURRENT),
                outbox_pages: None,
                atomic_import: None,
                finalization_ownership: None,
                storage_error_escaping: None,
                error: None,
                server_incarnation: 8,
                role: hello.role,
                page_tokens: true,
            },
        )
        .unwrap();
        let mut reached = 0;
        while let Ok(Some(bytes)) = wire::read_frame(&mut reader, MAX_FRAME_BYTES) {
            reached += 1;
            let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
            let refused = WireResult::Err(WireError::Storage("restarted peer refuses".to_owned()));
            let _ = wire::write_frame(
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
        atomic_import_version: 0,
        finalization_ownership_v1: false,
        storage_error_escaping_v1: false,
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
        atomic_import_version: 0,
        finalization_ownership_v1: false,
        client_namespace: 1,
        next_operation: AtomicU64::new(1),
        _server: None,
    }
}

/// A lifecycle mutation whose response is lost may have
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
        intermediates: vec![Intermediate {
            step: 0,
            values: vec![f64::from(index)],
        }],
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

    let whole =
        atomic_import::plan_import_chunks(session, &batch, DEFAULT_IMPORT_CHUNK_BYTES, 1).unwrap();
    assert_eq!(
        whole.len(),
        1,
        "a small batch fits one default-budget chunk"
    );

    let budget = whole[0].bytes / 3;
    let plans = atomic_import::plan_import_chunks(session, &batch, budget, 1).unwrap();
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
            atomic_import::import_chunk_request_len(request.clone(), 1).unwrap(),
            plan.bytes,
            "chunk {index}'s planned size is its exact encoded size"
        );
        assert!(plan.bytes <= budget, "chunk {index} exceeds the budget");
        if let Some(next) = plans.get(index + 1) {
            // Greedy packing: the next chunk's first item did not fit here.
            let (same_lane_open, first_next) = if next.studies.is_empty() {
                (
                    !plan.trials.is_empty(),
                    wire::encoded_len(&batch.trials[next.trials.start]).unwrap(),
                )
            } else {
                (
                    !plan.studies.is_empty(),
                    wire::encoded_len(&batch.studies[next.studies.start]).unwrap(),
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
        atomic_import::plan_import_chunks(session, &batch, whole[0].bytes / 50, 1),
        Err(Error::ResourceLimit { resource, .. }) if resource == "atomic import chunk bytes"
    ));
    assert_eq!(
        atomic_import::plan_import_chunks(
            session,
            &ImportBatch {
                studies: Vec::new(),
                trials: Vec::new(),
            },
            budget,
            1,
        )
        .unwrap(),
        Vec::new(),
        "an empty batch stages no chunk"
    );
}

#[test]
fn packed_v2_pruned_import_chunks_match_actual_frames() {
    let session = AtomicImportToken::new(3, 41);
    let mut batch = packing_batch();
    for trial in &mut batch.trials {
        trial.outcome = ImportOutcome::Pruned(Some(vec![0.7; 16]));
    }
    let budget = 1200;
    let plans = atomic_import::plan_import_chunks(session, &batch, budget, 2).unwrap();
    assert!(plans.len() > 1);
    let mut decoded_trials = Vec::new();
    for plan in plans {
        let request = Request::AtomicImport {
            request: AtomicImportRequestEnvelope::new(plan.request(session, &batch), 2),
        };
        let frame = wire::encode_frame(
            &RequestEnvelopeRef {
                seq: u64::MAX,
                request_id: u64::MAX,
                request: &request,
            },
            MAX_FRAME_BYTES,
        )
        .unwrap()
        .unwrap();
        assert_eq!(frame.len() - 1, plan.bytes);
        assert!(plan.bytes <= budget);
        let decoded: RequestEnvelope = serde_json::from_slice(&frame).unwrap();
        let Request::AtomicImport { request } = decoded.request else {
            panic!("import")
        };
        let AtomicImportV1Request::Chunk { trials, .. } = request.into_request().unwrap() else {
            panic!("chunk")
        };
        decoded_trials.extend(trials);
    }
    assert_eq!(decoded_trials, batch.trials);
}

enum ReplayPeerReply {
    Error(WireError),
    Drop,
    WrongSequence(WireError),
}

fn uncertain_replay_peer(reply: ReplayPeerReply) -> (SocketAddr, JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (first, _) = listener.accept().unwrap();
        let mut first_reader = BufReader::new(first.try_clone().unwrap());
        let bytes = wire::read_frame(&mut first_reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let initial: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
        let Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(initial),
        } = initial.request
        else {
            panic!("expected lifecycle request");
        };
        assert_eq!(initial.attempt, LifecycleAttempt::Initial);
        let operation_id = initial.operation_id;
        drop(first_reader);
        drop(first); // the first operation may have committed before its reply was lost

        let (mut second, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(second.try_clone().unwrap());
        let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let hello: ClientHello = serde_json::from_slice(&bytes).unwrap();
        wire::write_frame(
            &mut second,
            &ServerHello {
                atune_wire: WIRE_VERSION,
                accepted: true,
                lifecycle: Some(LifecycleCapability::CURRENT),
                outbox_pages: None,
                atomic_import: None,
                finalization_ownership: None,
                storage_error_escaping: None,
                error: None,
                server_incarnation: 7,
                role: hello.role,
                page_tokens: true,
            },
        )
        .unwrap();
        let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let retry_request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
        let Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(retried_lifecycle),
        } = retry_request.request
        else {
            panic!("expected lifecycle replay");
        };
        assert_eq!(retried_lifecycle.attempt, LifecycleAttempt::Replay);
        assert_eq!(
            retried_lifecycle.operation_id, operation_id,
            "replay keeps the original operation id"
        );
        match reply {
            ReplayPeerReply::Error(replay_error) => {
                let response = WireResult::Err(replay_error);
                wire::write_frame(
                    &mut second,
                    &ResponseEnvelopeRef {
                        seq: 1,
                        request_id: REQUEST_ID_FIRST,
                        result: &response,
                    },
                )
                .unwrap();
            }
            ReplayPeerReply::Drop => {}
            ReplayPeerReply::WrongSequence(replay_error) => {
                let response = WireResult::Err(replay_error);
                wire::write_frame(
                    &mut second,
                    &ResponseEnvelopeRef {
                        seq: 2,
                        request_id: REQUEST_ID_FIRST,
                        result: &response,
                    },
                )
                .unwrap();
            }
        }
        1
    });
    (addr, peer)
}

fn failed_reconnect_peer() -> (SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (first, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(first.try_clone().unwrap());
        let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let request: RequestEnvelope = serde_json::from_slice(&bytes).unwrap();
        assert!(matches!(request.request, Request::Lifecycle { .. }));
        drop(reader);
        drop(first); // backend may have committed; the listener then disappears too
    });
    (addr, peer)
}

#[test]
fn lost_lifecycle_mutation_with_unavailable_replay_is_outcome_uncertain() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();
    let (control, peer) = uncertain_replay_peer(ReplayPeerReply::Error(
        WireError::ReplayUnavailable("operation result was evicted; outcome is unknown".to_owned()),
    ));
    let remote = lifecycle_remote(control, data);
    let result = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(
        matches!(&result, Err(Error::OutcomeUncertain(_))),
        "{result:?}"
    );
    assert_eq!(peer.join().unwrap(), 1);
    drop(remote);
    drop(idle);
}

#[test]
fn lost_lifecycle_mutation_with_failed_reconnect_is_outcome_uncertain() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();
    let (control, peer) = failed_reconnect_peer();
    let remote = lifecycle_remote(control, data);
    let result = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(
        matches!(&result, Err(Error::OutcomeUncertain(_))),
        "{result:?}"
    );
    peer.join().unwrap();
    drop(remote);
    drop(idle);
}

#[test]
fn replayed_definitive_lifecycle_refusal_keeps_its_typed_error() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();
    let (control, peer) = uncertain_replay_peer(ReplayPeerReply::Error(WireError::Conflict(
        "original lifecycle request was refused".to_owned(),
    )));
    let remote = lifecycle_remote(control, data);
    let result = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(
        matches!(&result, Err(Error::Conflict(message)) if message == "original lifecycle request was refused"),
        "{result:?}"
    );
    assert_eq!(peer.join().unwrap(), 1);
    drop(remote);
    drop(idle);
}

#[test]
fn replayed_backend_unsupported_keeps_its_definitive_typed_error() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();
    let (control, peer) = uncertain_replay_peer(ReplayPeerReply::Error(WireError::Unsupported(
        "backend definitively refuses this lifecycle operation".to_owned(),
    )));
    let remote = lifecycle_remote(control, data);
    let result = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(
        matches!(&result, Err(Error::Unsupported(message)) if message == "backend definitively refuses this lifecycle operation"),
        "{result:?}"
    );
    assert_eq!(peer.join().unwrap(), 1);
    drop(remote);
    drop(idle);
}

#[test]
fn replayed_backend_unsupported_with_replay_marker_keeps_its_typed_error() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();
    let message = "remote: lifecycle replay unavailable: backend policy";
    let (control, peer) = uncertain_replay_peer(ReplayPeerReply::Error(WireError::Unsupported(
        message.to_owned(),
    )));
    let remote = lifecycle_remote(control, data);
    let result = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(
        matches!(&result, Err(Error::Unsupported(returned)) if returned == message),
        "{result:?}"
    );
    assert_eq!(peer.join().unwrap(), 1);
    drop(remote);
    drop(idle);
}

#[test]
fn lost_lifecycle_mutation_with_lost_replay_response_is_outcome_uncertain() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();
    let (control, peer) = uncertain_replay_peer(ReplayPeerReply::Drop);
    let remote = lifecycle_remote(control, data);
    let result = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(
        matches!(&result, Err(Error::OutcomeUncertain(_))),
        "{result:?}"
    );
    assert_eq!(peer.join().unwrap(), 1);
    drop(remote);
    drop(idle);
}

#[test]
fn lost_lifecycle_mutation_with_mismatched_replay_response_is_outcome_uncertain() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();
    let (control, peer) = uncertain_replay_peer(ReplayPeerReply::WrongSequence(
        WireError::Conflict("response belongs to another operation".to_owned()),
    ));
    let remote = lifecycle_remote(control, data);
    let result = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(
        matches!(&result, Err(Error::OutcomeUncertain(_))),
        "{result:?}"
    );
    assert_eq!(peer.join().unwrap(), 1);
    drop(remote);
    drop(idle);
}

#[test]
fn replayed_lease_loss_keeps_its_definitive_typed_error() {
    let idle = TcpListener::bind("127.0.0.1:0").unwrap();
    let data = idle.local_addr().unwrap();
    let (control, peer) = uncertain_replay_peer(ReplayPeerReply::Error(WireError::LeaseLost));
    let remote = lifecycle_remote(control, data);
    let result = remote.claim(ClaimRequest::new(
        ClaimTarget::Paused(TrialId::new(1)),
        WorkerId::new(1),
        10,
    ));
    assert!(matches!(&result, Err(Error::LeaseLost)), "{result:?}");
    assert_eq!(peer.join().unwrap(), 1);
    drop(remote);
    drop(idle);
}

/// A server hello must select exactly one supported atomic-import grammar:
/// version 0, a version above this client's maximum, or a range instead of a
/// selection is refused as incompatible before any request is sent.
#[test]
fn a_server_hello_with_an_unselectable_atomic_import_version_is_refused() {
    use crate::remote::wire::{FinalizationOwnershipCapability, OutboxPagesCapability};

    for capability in [
        AtomicImportCapability {
            version: 0,
            max_version: None,
        },
        AtomicImportCapability {
            version: wire::ATOMIC_IMPORT_VERSION + 1,
            max_version: None,
        },
        AtomicImportCapability {
            version: 1,
            max_version: Some(2),
        },
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
                .unwrap()
                .unwrap();
            let hello: ClientHello = serde_json::from_slice(&bytes).unwrap();
            wire::write_frame(
                &mut stream,
                &ServerHello {
                    atune_wire: WIRE_VERSION,
                    accepted: true,
                    lifecycle: Some(LifecycleCapability::CURRENT),
                    outbox_pages: Some(OutboxPagesCapability::CURRENT),
                    atomic_import: Some(capability),
                    finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
                    storage_error_escaping: None,
                    error: None,
                    server_incarnation: 1,
                    role: hello.role,
                    page_tokens: true,
                },
            )
            .unwrap();
        });
        let refused = RemoteStorage::try_new(addr).unwrap_err();
        assert!(
            matches!(&refused, Error::Incompatible { param, .. } if param == "remote.atomic_import"),
            "{capability:?}: {refused:?}"
        );
        peer.join().unwrap();
    }
}

/// Capability versions are checked before the negotiated role and page-token
/// support: a hello that fails all three is refused for its capability, as
/// the incompatibility the operator must fix first.
#[test]
fn an_unsupported_capability_wins_over_a_role_and_page_token_mismatch() {
    use crate::remote::wire::{FinalizationOwnershipCapability, OutboxPagesCapability};

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let bytes = wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap();
        let hello: ClientHello = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(hello.role, ClientRole::Writer);
        wire::write_frame(
            &mut stream,
            &ServerHello {
                atune_wire: WIRE_VERSION,
                accepted: true,
                lifecycle: Some(LifecycleCapability {
                    version: wire::LIFECYCLE_VERSION + 1,
                }),
                outbox_pages: Some(OutboxPagesCapability::CURRENT),
                atomic_import: Some(AtomicImportCapability::SUPPORTED),
                finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
                storage_error_escaping: None,
                error: None,
                server_incarnation: 1,
                role: ClientRole::Observer,
                page_tokens: false,
            },
        )
        .unwrap();
    });
    let refused = RemoteStorage::try_new(addr).unwrap_err();
    assert!(
        matches!(&refused, Error::Incompatible { param, .. } if param == "remote.lifecycle"),
        "{refused:?}"
    );
    peer.join().unwrap();
}
