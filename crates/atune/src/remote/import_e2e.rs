use super::client::RemoteStorage;
use super::server::{EmbeddedServer, ServeConfig};
use super::wire::{
    AtomicImportV1Request, AtomicImportV1Response, MAX_FRAME_BYTES, Request, RequestEnvelope,
};
#[cfg(feature = "sqlite")]
use crate::sqlite::SqliteStorage;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    Cursor, FinalizationAcquireRequest, ImportBatch, ImportOutcome, ImportStudy, ImportTrial,
    ImportTrialOutcome, MemStorage, OutboxRecord, ParamWrite, Scope, StateBlob, Storage,
    StudySummary, SyncPage,
};
use atune_core::study::{Direction, StudyConfig};
use atune_core::trial::{
    FrozenTrial, Intermediate, TrialDelta, TrialRecord, TrialState, TrialTemplate,
};
use std::collections::BTreeMap;
use std::io::{self, BufReader, ErrorKind, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const PROXY_IO_TIMEOUT: Duration = Duration::from_secs(2);
const PROXY_ACCEPT_TIMEOUT: Duration = Duration::from_secs(2);

fn study(name: &str) -> ImportStudy {
    ImportStudy {
        config: StudyConfig::new(name),
        user_attrs: BTreeMap::new(),
    }
}

fn trial(study: usize, outcome: ImportOutcome) -> ImportTrial {
    ImportTrial {
        study,
        params: vec![ParamWrite {
            name: "x".to_owned(),
            distribution: Distribution::try_new_with_float(-5.0, 5.0).expect("finite float range"),
            value: ParamValue::F64(1.25),
        }],
        intermediates: Vec::new(),
        user_attrs: BTreeMap::new(),
        constraints: None,
        outcome,
    }
}

fn small_multi_study_batch() -> ImportBatch {
    ImportBatch {
        studies: vec![study("remote-import-a"), study("remote-import-b")],
        trials: vec![
            trial(0, ImportOutcome::Complete(vec![0.5])),
            trial(0, ImportOutcome::Complete(vec![0.25])),
            trial(1, ImportOutcome::Complete(vec![0.75])),
        ],
    }
}

/// A multi-study batch whose trials carry 1 MiB attributes, so the 4 MiB
/// chunk budget packs several items per chunk and still needs two chunks.
fn budget_spanning_batch() -> ImportBatch {
    let mut batch = ImportBatch {
        studies: vec![study("packed-a"), study("packed-b"), study("packed-c")],
        trials: Vec::new(),
    };
    for (index, value) in [0.5, 0.25, 0.75, 0.125, 0.875, 0.375]
        .into_iter()
        .enumerate()
    {
        let mut trial = trial(index % 3, ImportOutcome::Complete(vec![value]));
        trial.intermediates = vec![Intermediate {
            step: 0,
            values: vec![value * 2.0],
        }];
        trial.user_attrs.insert(
            "payload".to_owned(),
            serde_json::Value::String(format!("{index}").repeat(1024 * 1024)),
        );
        batch.trials.push(trial);
    }
    batch
}

#[derive(Debug, Clone, Copy)]
enum ImportPeer {
    Current,
    V1,
    Missing,
}

#[derive(Debug)]
struct FrameProxy {
    addr: SocketAddr,
    handle: Option<JoinHandle<ProxyCounts>>,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ProxyCounts {
    atomic_requests: usize,
    chunks: usize,
    commits: usize,
}

impl FrameProxy {
    fn spawn(upstream: SocketAddr, drop_commit_response: bool) -> io::Result<Self> {
        Self::spawn_with_version(upstream, drop_commit_response, ImportPeer::Current)
    }

    fn spawn_with_version(
        upstream: SocketAddr,
        drop_commit_response: bool,
        version: ImportPeer,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let handle =
            thread::spawn(move || run_proxy(&listener, upstream, drop_commit_response, version));
        Ok(Self {
            addr,
            handle: Some(handle),
        })
    }

    fn finish(mut self) -> ProxyCounts {
        self.handle
            .take()
            .expect("proxy handle is present")
            .join()
            .expect("proxy thread joins")
    }
}

fn run_proxy(
    listener: &TcpListener,
    upstream: SocketAddr,
    drop_commit_response: bool,
    version: ImportPeer,
) -> ProxyCounts {
    let client = accept_proxy_client(listener);
    let server = TcpStream::connect_timeout(&upstream, PROXY_IO_TIMEOUT)
        .expect("proxy connects to real server before deadline");
    configure_proxy_timeouts(&client, true);
    configure_proxy_timeouts(&server, false);
    configure_proxy_nodelay(&client, true);
    configure_proxy_nodelay(&server, false);
    let mut client_reader = BufReader::new(client.try_clone().expect("clone client"));
    let mut server_reader = BufReader::new(server.try_clone().expect("clone server"));
    forward_proxy_handshake(
        &client,
        &server,
        &mut client_reader,
        &mut server_reader,
        version,
    );
    relay_proxy_requests(
        &client,
        &server,
        &mut client_reader,
        &mut server_reader,
        drop_commit_response,
    )
}

fn accept_proxy_client(listener: &TcpListener) -> TcpStream {
    let accept_deadline = Instant::now() + PROXY_ACCEPT_TIMEOUT;
    let (client, _) = loop {
        match listener.accept() {
            Ok(accepted) => break accepted,
            Err(error)
                if should_retry_proxy_accept(error.kind(), Instant::now(), accept_deadline) =>
            {
                thread::sleep(Duration::from_millis(1));
            }
            Err(error) => panic!("proxy accepts client before deadline: {error}"),
        }
    };
    // Windows and the BSDs (macOS) hand the accepted socket the listener's
    // nonblocking mode; Linux does not (accept(2)).
    client
        .set_nonblocking(false)
        .expect("accepted client socket uses blocking mode");
    client
}

fn should_retry_proxy_accept(error_kind: ErrorKind, now: Instant, deadline: Instant) -> bool {
    error_kind == ErrorKind::WouldBlock && now < deadline
}

#[test]
fn proxy_accept_retries_only_would_block_before_its_deadline() {
    let now = Instant::now();
    let deadline = now + Duration::from_secs(1);

    assert!(should_retry_proxy_accept(
        ErrorKind::WouldBlock,
        now,
        deadline
    ));
    assert!(!should_retry_proxy_accept(
        ErrorKind::Interrupted,
        now,
        deadline
    ));
    assert!(!should_retry_proxy_accept(
        ErrorKind::WouldBlock,
        deadline,
        deadline
    ));
}

fn configure_proxy_timeouts(stream: &TcpStream, client: bool) {
    let (read_timeout, write_timeout) = if client {
        (
            "client read timeout is configured",
            "client write timeout is configured",
        )
    } else {
        (
            "server read timeout is configured",
            "server write timeout is configured",
        )
    };
    stream
        .set_read_timeout(Some(PROXY_IO_TIMEOUT))
        .expect(read_timeout);
    stream
        .set_write_timeout(Some(PROXY_IO_TIMEOUT))
        .expect(write_timeout);
}

fn configure_proxy_nodelay(stream: &TcpStream, client: bool) {
    let message = if client {
        "client socket uses nodelay"
    } else {
        "server socket uses nodelay"
    };
    stream.set_nodelay(true).expect(message);
}

#[test]
fn proxy_socket_options_apply_to_both_endpoints() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("test listener binds");
    let client = TcpStream::connect(
        listener
            .local_addr()
            .expect("listener address is available"),
    )
    .expect("test client connects");
    let (server, _) = listener.accept().expect("test server accepts client");

    configure_proxy_timeouts(&client, true);
    configure_proxy_timeouts(&server, false);
    configure_proxy_nodelay(&client, true);
    configure_proxy_nodelay(&server, false);

    for stream in [&client, &server] {
        assert_eq!(
            stream.read_timeout().expect("read timeout is available"),
            Some(PROXY_IO_TIMEOUT)
        );
        assert_eq!(
            stream.write_timeout().expect("write timeout is available"),
            Some(PROXY_IO_TIMEOUT)
        );
        assert!(stream.nodelay().expect("nodelay option is available"));
    }
}

fn forward_proxy_handshake(
    client: &TcpStream,
    server: &TcpStream,
    client_reader: &mut BufReader<TcpStream>,
    server_reader: &mut BufReader<TcpStream>,
    version: ImportPeer,
) {
    let hello = super::wire::read_frame(client_reader, MAX_FRAME_BYTES)
        .expect("client hello frame reads")
        .expect("client hello exists");
    let hello = legacy_import_hello(hello, version);
    write_raw_frame(server, &hello).expect("hello forwards upstream");
    let response = super::wire::read_frame(server_reader, MAX_FRAME_BYTES)
        .expect("server hello response reads")
        .expect("server hello response exists");
    write_raw_frame(client, &response).expect("hello response forwards downstream");
}

fn relay_proxy_requests(
    client: &TcpStream,
    server: &TcpStream,
    client_reader: &mut BufReader<TcpStream>,
    server_reader: &mut BufReader<TcpStream>,
    drop_commit_response: bool,
) -> ProxyCounts {
    let mut counts = ProxyCounts::default();
    while let Some(frame) =
        super::wire::read_frame(client_reader, MAX_FRAME_BYTES).expect("client request frame reads")
    {
        let request: RequestEnvelope =
            serde_json::from_slice(&frame).expect("request envelope decodes");
        let method = request.request.method();
        let is_chunk = method == "atomic_import.chunk";
        let is_commit = method == "atomic_import.commit";
        counts.atomic_requests +=
            usize::from(matches!(&request.request, Request::AtomicImport { .. }));
        counts.chunks += usize::from(is_chunk);
        counts.commits += usize::from(is_commit);
        write_raw_frame(server, &frame).expect("request forwards upstream");
        let response = super::wire::read_frame(server_reader, MAX_FRAME_BYTES)
            .expect("server response frame reads")
            .expect("server response exists");
        if drop_commit_response && is_commit {
            break;
        }
        write_raw_frame(client, &response).expect("response forwards downstream");
    }
    counts
}

impl Drop for FrameProxy {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Model a V1-only or pre-import peer by replacing only its capability
/// advertisement. Requests and responses still cross the real TCP server.
fn legacy_import_hello(bytes: Vec<u8>, version: ImportPeer) -> Vec<u8> {
    if matches!(version, ImportPeer::Current) {
        return bytes;
    }
    let mut hello: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        hello["atomic_import"]["version"], 1,
        "new client must overlap V1"
    );
    hello["atomic_import"] = match version {
        ImportPeer::V1 => serde_json::json!({"version":1}),
        ImportPeer::Missing | ImportPeer::Current => serde_json::Value::Null,
    };
    serde_json::to_vec(&hello).unwrap()
}

fn write_raw_frame(stream: &TcpStream, frame: &[u8]) -> io::Result<()> {
    let mut stream = stream;
    stream.write_all(frame)?;
    stream.write_all(b"\n")
}

fn imported_trials(storage: &MemStorage, id: StudyId) -> Vec<FrozenTrial> {
    let page = storage
        .sync(id, Cursor::BEGIN)
        .expect("backend snapshot is readable");
    page.deltas
        .into_iter()
        .map(|delta: TrialDelta| delta.trial)
        .collect()
}

#[test]
fn remote_batch_publishes_packed_chunks_once_in_source_order() {
    let backend = Arc::new(MemStorage::new());
    let server =
        EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).expect("loopback server starts");
    let proxy = FrameProxy::spawn(server.addr(), /* drop_commit_response */ false)
        .expect("frame proxy starts");
    let remote = RemoteStorage::try_new(proxy.addr).expect("remote connects through proxy");
    let batch = small_multi_study_batch();

    let result = remote
        .atomic_import()
        .expect("capability negotiated")
        .import_batch(&batch)
        .expect("whole batch commits");
    drop(remote);
    let counts = proxy.finish();

    assert_eq!(counts.chunks, 1, "the small batch packs into one chunk");
    assert_eq!(counts.commits, 1);
    assert_eq!(result.outcomes, vec![ImportTrialOutcome::Committed; 3]);
    let catalog = backend.study_catalog().expect("memory catalog exists");
    let summaries = catalog.list_studies().expect("study list reads");
    assert_eq!(
        summaries
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>(),
        ["remote-import-a", "remote-import-b"]
    );
    assert_eq!(
        result.study_ids,
        summaries.iter().map(|s| s.id).collect::<Vec<_>>()
    );
    assert_eq!(
        imported_trials(&backend, result.study_ids[0])
            .iter()
            .map(FrozenTrial::single_objective_value)
            .collect::<Vec<_>>(),
        [Some(0.5), Some(0.25)]
    );
    assert_eq!(
        imported_trials(&backend, result.study_ids[1])
            .iter()
            .map(FrozenTrial::single_objective_value)
            .collect::<Vec<_>>(),
        [Some(0.75)]
    );
    drop(server);
}

#[test]
fn packed_chunks_round_trip_a_budget_spanning_batch_like_a_direct_import() {
    let batch = budget_spanning_batch();
    let backend = Arc::new(MemStorage::new());
    let server =
        EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).expect("loopback server starts");
    let proxy = FrameProxy::spawn(server.addr(), /* drop_commit_response */ false)
        .expect("frame proxy starts");
    let remote = RemoteStorage::try_new(proxy.addr).expect("remote connects through proxy");
    let result = remote
        .atomic_import()
        .expect("capability negotiated")
        .import_batch(&batch)
        .expect("whole batch commits");
    drop(remote);
    let counts = proxy.finish();

    // Six 1 MiB trials exceed one 4 MiB chunk: packing needs exactly two
    // chunk requests where the old one-item-per-chunk form sent nine.
    assert_eq!(counts.chunks, 2);
    assert_eq!(counts.commits, 1);

    let direct = MemStorage::new();
    let expected = direct
        .atomic_import()
        .expect("memory import capability")
        .import_batch(&batch)
        .expect("the same batch imports directly");
    assert_eq!(
        result, expected,
        "the remote result matches a direct import"
    );
    let summaries = |storage: &MemStorage| {
        storage
            .study_catalog()
            .expect("memory catalog exists")
            .list_studies()
            .expect("study list reads")
    };
    assert_eq!(summaries(&backend), summaries(&direct));
    for id in &result.study_ids {
        assert_eq!(
            imported_trials(&backend, *id),
            imported_trials(&direct, *id),
            "study {id} holds the same trials as a direct import"
        );
    }
    assert_eq!(
        result
            .study_ids
            .iter()
            .map(|id| imported_trials(&backend, *id).len())
            .sum::<usize>(),
        batch.trials.len()
    );
    drop(server);
}

#[test]
fn remote_late_backend_conflict_rolls_back_every_imported_study() {
    let backend = Arc::new(MemStorage::new());
    let existing = backend
        .create_study(StudyConfig::new("retained"))
        .expect("pre-existing study is created");
    backend
        .set_study_user_attr(existing, "source", serde_json::json!("unchanged"))
        .expect("pre-existing metadata is set");
    let server =
        EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).expect("loopback server starts");
    let remote = RemoteStorage::try_new(server.addr()).expect("remote connects");
    let batch = ImportBatch {
        studies: vec![study("must-roll-back")],
        trials: vec![
            ImportTrial {
                constraints: Some(vec![0.1]),
                ..trial(0, ImportOutcome::Complete(vec![0.5]))
            },
            ImportTrial {
                constraints: Some(vec![0.1, 0.2]),
                ..trial(0, ImportOutcome::Complete(vec![0.25]))
            },
        ],
    };

    let error = remote
        .atomic_import()
        .expect("capability negotiated")
        .import_batch(&batch)
        .expect_err("second trial's constraint-width conflict aborts commit");

    assert!(matches!(error, Error::Conflict(_)), "{error:?}");
    let catalog = backend.study_catalog().expect("memory catalog exists");
    let summaries = catalog.list_studies().expect("study list reads");
    let [summary] = summaries.as_slice() else {
        panic!("expected exactly one study summary");
    };
    assert_eq!(summary.id, existing);
    assert_eq!(summary.name, "retained");
    assert_eq!(
        backend.study_user_attrs(existing).unwrap()["source"],
        "unchanged"
    );
    assert_eq!(imported_trials(&backend, existing), [] as [FrozenTrial; 0]);
    drop(remote);
    drop(server);
}

#[test]
fn remote_batch_preflight_rejects_reserved_attrs_without_publication() {
    let backend = Arc::new(MemStorage::new());
    let server =
        EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).expect("loopback server starts");
    let remote = RemoteStorage::try_new(server.addr()).expect("remote connects");
    let mut invalid = study("preflight-rejected");
    invalid
        .user_attrs
        .insert("atune:reserved".to_owned(), serde_json::json!(true));

    let error = remote
        .atomic_import()
        .expect("capability negotiated")
        .import_batch(&ImportBatch {
            studies: vec![invalid],
            trials: vec![trial(0, ImportOutcome::Complete(vec![1.0]))],
        })
        .expect_err("reserved metadata fails batch validation");

    assert!(matches!(error, Error::Conflict(_)), "{error:?}");
    assert_eq!(
        backend.study_catalog().unwrap().list_studies().unwrap(),
        [] as [StudySummary; 0]
    );
    drop(remote);
    drop(server);
}

#[test]
fn disconnect_after_staging_releases_session_without_backend_writes() {
    let backend = Arc::new(MemStorage::new());
    let config = ServeConfig::new().with_max_import_staging_entries(1);
    let server = EmbeddedServer::spawn_with(Arc::<MemStorage>::clone(&backend), config)
        .expect("loopback server starts with one staging slot");
    let remote = RemoteStorage::try_new(server.addr()).expect("remote connects");
    let AtomicImportV1Response::Session(session) = remote
        .atomic_import_test_call(AtomicImportV1Request::Begin {
            studies: 1,
            trials: 1,
        })
        .expect("session begins")
    else {
        panic!("begin returns a session token");
    };
    remote
        .atomic_import_test_call(AtomicImportV1Request::Chunk {
            session,
            studies: vec![study("never-published")],
            trials: Vec::new(),
        })
        .expect("study chunk is staged");
    drop(remote);

    let next = RemoteStorage::try_new(server.addr()).expect("second connection opens");
    let deadline = Instant::now() + Duration::from_secs(2);
    let replacement = loop {
        match next.atomic_import_test_call(AtomicImportV1Request::Begin {
            studies: 0,
            trials: 0,
        }) {
            Ok(AtomicImportV1Response::Session(session)) => break session,
            Err(Error::Backpressure(_)) if Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(1));
            }
            other => panic!("disconnect releases the sole staging slot: {other:?}"),
        }
    };
    next.atomic_import_test_call(AtomicImportV1Request::Abort {
        session: replacement,
    })
    .expect("replacement session is cleaned up");
    let error = next
        .atomic_import_test_call(AtomicImportV1Request::Commit { session })
        .expect_err("disconnected owner's token cannot commit");
    assert!(
        matches!(error, Error::Conflict(_) | Error::Storage(_)),
        "{error:?}"
    );
    assert_eq!(
        backend.study_catalog().unwrap().list_studies().unwrap(),
        [] as [StudySummary; 0]
    );
    drop(next);
    drop(server);
}

#[test]
fn expired_remote_session_fails_at_dispatch_before_any_write() {
    let backend = Arc::new(MemStorage::new());
    let config = ServeConfig::new()
        .with_page_session_ttl(Duration::ZERO)
        .with_max_import_staging_entries(1);
    let server = EmbeddedServer::spawn_with(Arc::<MemStorage>::clone(&backend), config)
        .expect("loopback server starts with immediate expiry");
    let remote = RemoteStorage::try_new(server.addr()).expect("remote connects");
    let AtomicImportV1Response::Session(session) = remote
        .atomic_import_test_call(AtomicImportV1Request::Begin {
            studies: 1,
            trials: 0,
        })
        .expect("session begins")
    else {
        panic!("begin returns a session token");
    };

    let error = remote
        .atomic_import_test_call(AtomicImportV1Request::Chunk {
            session,
            studies: vec![study("expired")],
            trials: Vec::new(),
        })
        .expect_err("the real request dispatch expires the session");
    assert!(
        matches!(error, Error::Storage(_) | Error::Conflict(_)),
        "{error:?}"
    );
    assert_eq!(
        backend.study_catalog().unwrap().list_studies().unwrap(),
        [] as [StudySummary; 0]
    );
    let AtomicImportV1Response::Session(replacement) = remote
        .atomic_import_test_call(AtomicImportV1Request::Begin {
            studies: 0,
            trials: 0,
        })
        .expect("expired session released the sole staging slot")
    else {
        panic!("begin returns a session token");
    };
    remote
        .atomic_import_test_call(AtomicImportV1Request::Abort {
            session: replacement,
        })
        .expect("replacement session is cleaned up");
    drop(remote);
    drop(server);
}

#[test]
fn wrong_connection_cannot_add_to_another_owners_import_session() {
    let backend = Arc::new(MemStorage::new());
    let server =
        EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).expect("loopback server starts");
    let owner = RemoteStorage::try_new(server.addr()).expect("owner connects");
    let other = RemoteStorage::try_new(server.addr()).expect("other connection opens");
    let AtomicImportV1Response::Session(session) = owner
        .atomic_import_test_call(AtomicImportV1Request::Begin {
            studies: 1,
            trials: 0,
        })
        .expect("session begins")
    else {
        panic!("begin returns a session token");
    };

    let error = other
        .atomic_import_test_call(AtomicImportV1Request::Chunk {
            session,
            studies: vec![study("foreign")],
            trials: Vec::new(),
        })
        .expect_err("another connection cannot mutate the session");
    assert!(matches!(error, Error::Conflict(_)), "{error:?}");
    assert_eq!(
        backend.study_catalog().unwrap().list_studies().unwrap(),
        [] as [StudySummary; 0]
    );

    owner
        .atomic_import_test_call(AtomicImportV1Request::Chunk {
            session,
            studies: vec![study("owner-study")],
            trials: Vec::new(),
        })
        .expect("owner still controls its session");
    assert!(matches!(
        owner.atomic_import_test_call(AtomicImportV1Request::Commit { session }),
        Ok(AtomicImportV1Response::Result(_))
    ));
    let names = backend
        .study_catalog()
        .unwrap()
        .list_studies()
        .unwrap()
        .into_iter()
        .map(|summary| summary.name)
        .collect::<Vec<_>>();
    assert_eq!(names, ["owner-study"]);
    drop(other);
    drop(owner);
    drop(server);
}

#[test]
fn dropped_commit_ack_is_ambiguous_and_client_does_not_resubmit() {
    let backend = Arc::new(MemStorage::new());
    let server =
        EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).expect("loopback server starts");
    let proxy = FrameProxy::spawn(server.addr(), /* drop_commit_response */ true)
        .expect("commit-ack proxy starts");
    let remote = RemoteStorage::try_new(proxy.addr).expect("remote connects through proxy");
    let batch = small_multi_study_batch();

    let error = remote
        .atomic_import()
        .expect("capability negotiated")
        .import_batch(&batch)
        .expect_err("dropped commit acknowledgement is ambiguous");
    assert!(matches!(error, Error::OutcomeUncertain(_)), "{error:?}");
    drop(remote);
    let counts = proxy.finish();

    assert_eq!(counts.chunks, 1, "the small batch packs into one chunk");
    assert_eq!(counts.commits, 1, "ambiguous commit is never retried");
    let catalog = backend.study_catalog().expect("memory catalog exists");
    let summaries = catalog.list_studies().expect("committed catalog reads");
    assert_eq!(
        summaries
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>(),
        ["remote-import-a", "remote-import-b"]
    );
    assert_eq!(imported_trials(&backend, summaries[0].id).len(), 2);
    assert_eq!(imported_trials(&backend, summaries[1].id).len(), 1);
    drop(server);
}

#[derive(Debug, Default)]
struct UnsupportedImportStorage;

fn unsupported<T>() -> Result<T> {
    Err(Error::Unsupported("test storage is read-only".to_owned()))
}

impl Storage for UnsupportedImportStorage {
    fn create_study(&self, _cfg: StudyConfig) -> Result<StudyId> {
        unsupported()
    }
    fn study_config(&self, _study: StudyId) -> Result<StudyConfig> {
        unsupported()
    }
    fn create_trial(
        &self,
        _study: StudyId,
        _template: Option<TrialTemplate>,
    ) -> Result<TrialRecord> {
        unsupported()
    }
    fn try_transition(&self, _trial: TrialId, _from: TrialState, _to: TrialState) -> Result<bool> {
        unsupported()
    }
    fn write_params(&self, _trial: TrialId, _batch: &[ParamWrite]) -> Result<()> {
        unsupported()
    }
    fn report(&self, _trial: TrialId, _step: u64, _values: &[f64]) -> Result<()> {
        unsupported()
    }
    fn set_values(&self, _trial: TrialId, _values: &[f64]) -> Result<()> {
        unsupported()
    }
    fn set_error(&self, _trial: TrialId, _message: &str) -> Result<()> {
        unsupported()
    }
    fn heartbeat(&self, _trial: TrialId, _now_millis: u64) -> Result<()> {
        unsupported()
    }
    fn put_state(&self, _scope: Scope, _blob: StateBlob) -> Result<()> {
        unsupported()
    }
    fn get_state(&self, _scope: &Scope) -> Result<Option<StateBlob>> {
        unsupported()
    }
    fn sync(&self, _study: StudyId, _cursor: Cursor) -> Result<SyncPage> {
        unsupported()
    }
    fn get_trial(&self, _trial: TrialId) -> Result<FrozenTrial> {
        unsupported()
    }
}

#[test]
fn unsupported_remote_backend_rejects_before_any_mutation() {
    let server = EmbeddedServer::spawn(Arc::new(UnsupportedImportStorage))
        .expect("unsupported-backend server starts");
    let proxy = FrameProxy::spawn(server.addr(), /* drop_commit_response */ false)
        .expect("request-counting proxy starts");
    let remote = RemoteStorage::try_new(proxy.addr).expect("remote connects");

    assert!(remote.atomic_import().is_none());
    let error = remote
        .atomic_import_test_call(AtomicImportV1Request::Begin {
            studies: 1,
            trials: 0,
        })
        .expect_err("unnegotiated capability rejects before sending");
    assert!(matches!(error, Error::Unsupported(_)), "{error:?}");
    drop(remote);
    let counts = proxy.finish();
    assert_eq!(counts.atomic_requests, 0);
    drop(server);
}

#[test]
fn pruned_values_round_trip_remote_v2_memory() {
    assert_pruned_values_round_trip(&Arc::new(MemStorage::new()));
}

#[cfg(feature = "sqlite")]
#[test]
fn pruned_values_round_trip_remote_v2_sqlite() {
    assert_pruned_values_round_trip(&Arc::new(SqliteStorage::try_new_in_memory().unwrap()));
}

#[cfg(feature = "system")]
#[test]
fn pruned_values_round_trip_remote_v2_journal() {
    use atune_core::storage::JournalStorage;
    use std::path::PathBuf;
    use std::time::SystemTime;
    use std::{env, fs, process, time};

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    let path = env::temp_dir().join(format!(
        "atune-remote-pruned-{}-{}",
        process::id(),
        SystemTime::now()
            .duration_since(time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&path).unwrap();
    let scratch = Scratch(path);
    let backend = JournalStorage::try_new(scratch.0.join("journal")).unwrap();
    assert_pruned_values_round_trip(&Arc::new(backend));
}

fn assert_pruned_values_round_trip<S: Storage + 'static>(backend: &Arc<S>) {
    let server = EmbeddedServer::spawn(Arc::<S>::clone(backend)).unwrap();
    let remote = RemoteStorage::try_new(server.addr()).unwrap();
    let mut source_study = study("pruned-v2");
    source_study.config = source_study
        .config
        .with_directions([Direction::Minimize, Direction::Maximize])
        .unwrap();
    let plain = trial(0, ImportOutcome::Pruned(Some(vec![0.7, 3.0])));
    let mut reported = plain.clone();
    reported.intermediates = vec![Intermediate {
        step: 2,
        values: vec![0.55, 4.0],
    }];
    let batch = ImportBatch {
        studies: vec![source_study],
        trials: vec![plain, reported],
    };
    let result = remote
        .atomic_import()
        .unwrap()
        .import_batch(&batch)
        .unwrap();
    assert_eq!(result.outcomes, vec![ImportTrialOutcome::Committed; 2]);
    let imported = backend
        .sync(result.study_ids[0], Cursor::BEGIN)
        .unwrap()
        .deltas;
    assert_eq!(imported.len(), 2);
    for (source, delta) in batch.trials.iter().zip(imported) {
        let id = delta.trial.id;
        for actual in [
            backend.get_trial(id).unwrap(),
            remote.get_trial(id).unwrap(),
        ] {
            assert_eq!(actual.state, TrialState::Pruned);
            assert_eq!(actual.values, Some(vec![0.7, 3.0]));
            assert_eq!(actual.intermediates, source.intermediates);
        }
    }
}

#[test]
fn lifecycle_refuses_pruned_values_before_terminal_mutation() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FinalizationIntent, ReservationOutcome, ReserveAndCreateRequest,
        TerminalOutcome, TerminalRequest,
    };
    let backend = Arc::new(MemStorage::new());
    let server = EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).unwrap();
    let remote = RemoteStorage::try_new(server.addr()).unwrap();
    let study = remote
        .create_study(StudyConfig::new("lifecycle-pruned-values"))
        .unwrap();
    let lifecycle = remote.trial_lifecycle().unwrap();
    let ReservationOutcome::Created(reservation) = lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    else {
        panic!("reservation")
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            1,
        ))
        .unwrap();
    let request = || TerminalRequest::new(token, TerminalOutcome::Pruned(Some(vec![0.7])));
    let error = lifecycle
        .terminal(request())
        .expect_err("V4 cannot preserve values");
    assert!(
        matches!(error, Error::Unsupported(ref message) if message.contains("lifecycle") && message.contains("pruned objective values")),
        "{error:?}"
    );
    let error = lifecycle
        .terminal_with_intent(request(), FinalizationIntent::new())
        .expect_err("V4 intent cannot preserve values");
    assert!(matches!(error, Error::Unsupported(_)), "{error:?}");
    let owner = lifecycle
        .acquire_finalization(FinalizationAcquireRequest::new(study))
        .unwrap();
    let error = lifecycle
        .terminal_with_intent_owned(owner, request(), FinalizationIntent::new())
        .unwrap_err();
    assert!(matches!(error, Error::Unsupported(_)), "{error:?}");
    lifecycle.release_finalization(owner).unwrap();
    assert_eq!(
        backend.get_trial(TrialId::new(0)).unwrap().state,
        TrialState::Running
    );
    lifecycle
        .terminal(TerminalRequest::new(token, TerminalOutcome::Pruned(None)))
        .unwrap();
    assert_eq!(
        remote.get_trial(TrialId::new(0)).unwrap().state,
        TrialState::Pruned
    );
}

#[test]
fn value_bearing_pruned_import_refuses_v1_and_missing_capabilities_atomically() {
    use atune_core::storage::AtomicImportStorage;
    for version in [ImportPeer::V1, ImportPeer::Missing] {
        let backend = Arc::new(MemStorage::new());
        let server = EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).unwrap();
        let proxy = FrameProxy::spawn_with_version(
            server.addr(),
            /* drop_commit_response */ false,
            version,
        )
        .unwrap();
        let remote = RemoteStorage::try_new(proxy.addr).unwrap();
        let mut batch = small_multi_study_batch();
        batch
            .trials
            .push(trial(1, ImportOutcome::Pruned(Some(vec![0.7]))));
        let error = remote
            .import_batch(&batch)
            .expect_err("peer cannot keep the vector");
        assert!(
            matches!(error, Error::Unsupported(ref message) if message.contains("atomic-import V2")),
            "{error:?}"
        );
        assert_eq!(
            backend
                .study_catalog()
                .unwrap()
                .list_studies()
                .unwrap()
                .len(),
            0,
            "unsupported import leaves the study catalog empty"
        );
        drop(remote);
        assert_eq!(
            proxy.finish().atomic_requests,
            0,
            "no staging frame may be sent"
        );
    }
}

#[test]
fn v1_only_peer_keeps_all_legacy_import_outcomes() {
    let backend = Arc::new(MemStorage::new());
    let server = EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).unwrap();
    let proxy = FrameProxy::spawn_with_version(
        server.addr(),
        /* drop_commit_response */ false,
        ImportPeer::V1,
    )
    .unwrap();
    let remote = RemoteStorage::try_new(proxy.addr).unwrap();
    let batch = ImportBatch {
        studies: vec![study("legacy-v1")],
        trials: vec![
            trial(0, ImportOutcome::Complete(vec![0.5])),
            trial(0, ImportOutcome::Failed("source failure".to_owned())),
            trial(0, ImportOutcome::Unfinished),
            trial(0, ImportOutcome::Pruned(None)),
        ],
    };
    let result = remote
        .atomic_import()
        .unwrap()
        .import_batch(&batch)
        .unwrap();
    assert_eq!(result.outcomes, vec![ImportTrialOutcome::Committed; 4]);
    for (index, state) in [
        TrialState::Complete,
        TrialState::Failed,
        TrialState::Paused,
        TrialState::Pruned,
    ]
    .into_iter()
    .enumerate()
    {
        for actual in [
            backend.get_trial(TrialId::new(index as u64)).unwrap(),
            remote.get_trial(TrialId::new(index as u64)).unwrap(),
        ] {
            assert_eq!(actual.state, state);
            assert_eq!(actual.values, (index == 0).then_some(vec![0.5]));
        }
    }
    drop(remote);
    let counts = proxy.finish();
    assert_eq!(counts.commits, 1);
    assert_eq!(counts.chunks, 1);
}

#[test]
fn pruned_values_count_toward_remote_staging_budget() {
    let backend = Arc::new(MemStorage::new());
    let config = ServeConfig::new().with_max_import_staging_bytes(6000);
    let server = EmbeddedServer::spawn_with(Arc::<MemStorage>::clone(&backend), config).unwrap();
    let remote = RemoteStorage::try_new(server.addr()).unwrap();
    let mut source = study("staging-vector-budget");
    source.config = source
        .config
        .with_directions(vec![Direction::Minimize; 256])
        .unwrap();
    let batch = ImportBatch {
        studies: vec![source],
        trials: vec![trial(
            0,
            ImportOutcome::Pruned(Some(vec![1.234_567_890_123_456_7; 256])),
        )],
    };
    let error = remote
        .atomic_import()
        .unwrap()
        .import_batch(&batch)
        .expect_err("vector exceeds staging budget");
    assert!(
        matches!(error, Error::ResourceLimit { ref resource, .. } if resource == "atomic import staging bytes"),
        "{error:?}"
    );
    assert_eq!(
        backend
            .study_catalog()
            .unwrap()
            .list_studies()
            .unwrap()
            .len(),
        0,
        "an oversized import leaves the study catalog empty"
    );
}

#[test]
fn v1_connection_refuses_unnegotiated_v2_frames() {
    use super::wire::{
        self, AtomicImportRequestEnvelope, AtomicImportToken, RequestEnvelopeRef, ResponseEnvelope,
        ServerHello, WireError, WireResult,
    };
    let backend = Arc::new(MemStorage::new());
    let server = EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).unwrap();
    let stream = TcpStream::connect(server.addr()).unwrap();
    stream.set_read_timeout(Some(PROXY_IO_TIMEOUT)).unwrap();
    let mut reader = BufReader::new(stream);
    write_raw_frame(
        reader.get_ref(),
        br#"{"atune_wire":5,"atomic_import":{"version":1}}"#,
    )
    .unwrap();
    let hello: ServerHello = serde_json::from_slice(
        &wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(hello.accepted);
    assert_eq!(hello.atomic_import.unwrap().version, 1);
    let request = RequestEnvelope {
        seq: 1,
        request_id: 1,
        request: Request::AtomicImport {
            request: AtomicImportRequestEnvelope::new(
                AtomicImportV1Request::Chunk {
                    session: AtomicImportToken::new(1, 1),
                    studies: vec![study("unnegotiated")],
                    trials: vec![trial(0, ImportOutcome::Pruned(Some(vec![0.7])))],
                },
                2,
            ),
        },
    };
    wire::write_frame(
        reader.get_ref(),
        &RequestEnvelopeRef {
            seq: request.seq,
            request_id: request.request_id,
            request: &request.request,
        },
    )
    .unwrap();
    let response: ResponseEnvelope = serde_json::from_slice(
        &wire::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(
        matches!(response.result, WireResult::Err(WireError::Unsupported(ref message)) if message.contains("atomic-import V2"))
    );
    assert_eq!(
        backend
            .study_catalog()
            .unwrap()
            .list_studies()
            .unwrap()
            .len(),
        0,
        "an unnegotiated v2 frame does not import studies"
    );
}

#[test]
fn remote_outbox_reads_project_value_bearing_pruned_terminals() {
    use atune_core::id::WorkerId;
    use atune_core::storage::{
        ClaimRequest, ClaimTarget, FinalizationIntent, OutboxPageRequest, ReservationOutcome,
        ReserveAndCreateRequest, SnapshotRequest, TerminalOutcome, TerminalRequest,
    };
    let backend = Arc::new(MemStorage::new());
    let study = backend
        .create_study(StudyConfig::new("local-pruned-outbox"))
        .unwrap();
    let lifecycle = backend.trial_lifecycle().unwrap();
    let ReservationOutcome::Created(reservation) = lifecycle
        .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, None))
        .unwrap()
    else {
        panic!("reservation")
    };
    let token = lifecycle
        .claim(ClaimRequest::new(
            ClaimTarget::Reservation(reservation),
            WorkerId::new(1),
            1,
        ))
        .unwrap();
    let key = lifecycle
        .terminal_with_intent(
            TerminalRequest::new(token, TerminalOutcome::Pruned(Some(vec![0.7]))),
            FinalizationIntent::new(),
        )
        .unwrap();
    let remote = RemoteStorage::try_new_embedded(backend).unwrap();
    let lifecycle = remote.trial_lifecycle().unwrap();
    // V4 has no pruned payload: every outbox read still answers, reporting the
    // terminal as plain `Pruned`, so a remote drainer is never wedged.
    let projected =
        |record: Option<OutboxRecord>| record.map(|record| (record.key, record.terminal));
    let expected = Some((key, TerminalOutcome::Pruned(None)));
    assert_eq!(projected(lifecycle.get_outbox(key).unwrap()), expected);
    assert_eq!(
        projected(lifecycle.list_outbox().unwrap().into_iter().next()),
        expected
    );
    let page = lifecycle
        .list_outbox_page(OutboxPageRequest::new_with_defaults(study))
        .unwrap();
    assert_eq!(
        projected(page.items.into_iter().next().map(|item| item.record)),
        expected
    );
    let snapshot = remote
        .read_snapshot(&SnapshotRequest::new(study).with_outbox())
        .unwrap();
    assert_eq!(projected(snapshot.outboxes().first().cloned()), expected);
    // The trial itself keeps the vector.
    assert_eq!(
        remote.get_trial(token.trial_id()).unwrap().values,
        Some(vec![0.7])
    );
}
