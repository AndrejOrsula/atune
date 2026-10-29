use super::client::RemoteStorage;
use super::server::{EmbeddedServer, ServeConfig};
use super::wire::{
    AtomicImportV1Request, AtomicImportV1Response, MAX_FRAME_BYTES, Request, RequestEnvelope,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    Cursor, ImportBatch, ImportOutcome, ImportStudy, ImportTrial, ImportTrialOutcome, MemStorage,
    ParamWrite, Scope, StateBlob, Storage,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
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
        trial.intermediates = vec![(0, vec![value * 2.0])];
        trial.user_attrs.insert(
            "payload".to_owned(),
            serde_json::Value::String(format!("{index}").repeat(1024 * 1024)),
        );
        batch.trials.push(trial);
    }
    batch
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
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let handle = thread::spawn(move || {
            let accept_deadline = Instant::now() + PROXY_ACCEPT_TIMEOUT;
            let (client, _) = loop {
                match listener.accept() {
                    Ok(accepted) => break accepted,
                    Err(error)
                        if error.kind() == ErrorKind::WouldBlock
                            && Instant::now() < accept_deadline =>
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
            let server = TcpStream::connect_timeout(&upstream, PROXY_IO_TIMEOUT)
                .expect("proxy connects to real server before deadline");
            client
                .set_read_timeout(Some(PROXY_IO_TIMEOUT))
                .expect("client read timeout is configured");
            client
                .set_write_timeout(Some(PROXY_IO_TIMEOUT))
                .expect("client write timeout is configured");
            server
                .set_read_timeout(Some(PROXY_IO_TIMEOUT))
                .expect("server read timeout is configured");
            server
                .set_write_timeout(Some(PROXY_IO_TIMEOUT))
                .expect("server write timeout is configured");
            client
                .set_nodelay(true)
                .expect("client socket uses nodelay");
            server
                .set_nodelay(true)
                .expect("server socket uses nodelay");
            let mut client_reader = BufReader::new(client.try_clone().expect("clone client"));
            let mut server_reader = BufReader::new(server.try_clone().expect("clone server"));
            let mut counts = ProxyCounts::default();

            let hello = super::wire::read_frame(&mut client_reader, MAX_FRAME_BYTES)
                .expect("client hello frame reads")
                .expect("client hello exists");
            write_raw_frame(&server, &hello).expect("hello forwards upstream");
            let response = super::wire::read_frame(&mut server_reader, MAX_FRAME_BYTES)
                .expect("server hello response reads")
                .expect("server hello response exists");
            write_raw_frame(&client, &response).expect("hello response forwards downstream");

            while let Some(frame) = super::wire::read_frame(&mut client_reader, MAX_FRAME_BYTES)
                .expect("client request frame reads")
            {
                let request: RequestEnvelope =
                    serde_json::from_slice(&frame).expect("request envelope decodes");
                let is_chunk = matches!(
                    &request.request,
                    Request::AtomicImport {
                        request: super::wire::AtomicImportRequestEnvelope::AtomicImportV1(
                            AtomicImportV1Request::Chunk { .. }
                        )
                    }
                );
                let is_commit = matches!(
                    &request.request,
                    Request::AtomicImport {
                        request: super::wire::AtomicImportRequestEnvelope::AtomicImportV1(
                            AtomicImportV1Request::Commit { .. }
                        )
                    }
                );
                counts.atomic_requests +=
                    usize::from(matches!(&request.request, Request::AtomicImport { .. }));
                counts.chunks += usize::from(is_chunk);
                counts.commits += usize::from(is_commit);
                write_raw_frame(&server, &frame).expect("request forwards upstream");
                let response = super::wire::read_frame(&mut server_reader, MAX_FRAME_BYTES)
                    .expect("server response frame reads")
                    .expect("server response exists");
                if drop_commit_response && is_commit {
                    break;
                }
                write_raw_frame(&client, &response).expect("response forwards downstream");
            }
            counts
        });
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

impl Drop for FrameProxy {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn write_raw_frame(stream: &TcpStream, frame: &[u8]) -> io::Result<()> {
    let mut stream = stream;
    stream.write_all(frame)?;
    stream.write_all(b"\n")
}

fn imported_trials(storage: &MemStorage, id: StudyId) -> Vec<FrozenTrial> {
    let (deltas, _) = storage
        .sync(id, Cursor::BEGIN)
        .expect("backend snapshot is readable");
    deltas
        .into_iter()
        .map(|delta: TrialDelta| delta.trial)
        .collect()
}

#[test]
fn remote_batch_publishes_packed_chunks_once_in_source_order() {
    let backend = Arc::new(MemStorage::new());
    let server =
        EmbeddedServer::spawn(Arc::<MemStorage>::clone(&backend)).expect("loopback server starts");
    let proxy = FrameProxy::spawn(server.addr(), false).expect("frame proxy starts");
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
    let proxy = FrameProxy::spawn(server.addr(), false).expect("frame proxy starts");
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
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].id, existing);
    assert_eq!(summaries[0].name, "retained");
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
        [] as [atune_core::storage::StudySummary; 0]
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
        [] as [atune_core::storage::StudySummary; 0]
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
        [] as [atune_core::storage::StudySummary; 0]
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
        [] as [atune_core::storage::StudySummary; 0]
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
    let proxy = FrameProxy::spawn(server.addr(), true).expect("commit-ack proxy starts");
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
    fn write_params(
        &self,
        _trial: TrialId,
        _batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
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
    fn get_state(&self, _scope: Scope) -> Result<Option<StateBlob>> {
        unsupported()
    }
    fn sync(&self, _study: StudyId, _cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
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
    let proxy = FrameProxy::spawn(server.addr(), false).expect("request-counting proxy starts");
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
