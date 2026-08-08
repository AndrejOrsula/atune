#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    reason = "an integration test may panic, compare exact values, and index with small counts"
)]
//! `atune serve` + `RemoteStorage` over loopback.
//!
//! These drive the *real* `atune serve` binary (a long-running child) and talk
//! to it through the `atune` library's `RemoteStorage` client, plus a couple of
//! raw sockets for the protocol's hostile-input and version-handshake guards:
//!
//! - **two workers, one study**: two independent client connections share a
//!   `:memory:` study through the server; numbering stays contiguous across the
//!   two connections and every trial is visible to a third reader;
//! - **cold start**: N clients race one study on a not-yet-created `.atj` file
//!  the server creates lazily (the lesson at the serve layer);
//! - **version handshake**: a client announcing the wrong wire version is
//!   cleanly refused;
//! - **hostile frame**: a malformed request line gets a clean error response and
//!   the server keeps serving.

use atune::id::StudyId;
use atune::storage::{Cursor, Storage};
use atune::study::StudyConfig;
use atune::trial::TrialState;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Barrier};
use tempfile::TempDir;

/// A spawned `atune serve` child, killed on drop, carrying its bound address.
struct Server {
    child: Child,
    addr: String,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    fn url(&self) -> String {
        format!("atune://{}", self.addr)
    }
}

/// Spawns `atune serve --storage <spec> --bind 127.0.0.1:0` and reads the
/// ephemeral address it printed. The `:0` port makes concurrent test runs safe.
fn spawn_server(storage_spec: &str) -> Server {
    let mut child = Command::new(env!("CARGO_BIN_EXE_atune"))
        .args(["serve", "--storage", storage_spec, "--bind", "127.0.0.1:0"])
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn the `atune serve` child");
    let stdout = child.stdout.take().expect("piped stdout");
    let addr = read_bound_addr(stdout);
    Server { child, addr }
}

/// Parses the `listening on <addr> (…)` banner the server prints once bound.
fn read_bound_addr(stdout: ChildStdout) -> String {
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .expect("read the serve banner line");
    line.split("listening on ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .unwrap_or_else(|| panic!("no address in the serve banner: {line:?}"))
        .to_owned()
}

/// Drives one worker: create `count` trials and run each to completion.
fn run_worker(storage: &dyn Storage, study: StudyId, count: u64) -> Vec<u64> {
    let mut numbers = Vec::new();
    for _ in 0..count {
        let trial = storage.create_trial(study, None).unwrap();
        assert!(
            storage
                .try_transition(trial.id, TrialState::Waiting, TrialState::Running)
                .unwrap()
        );
        storage.set_values(trial.id, &[0.5]).unwrap();
        assert!(
            storage
                .try_transition(trial.id, TrialState::Running, TrialState::Complete)
                .unwrap()
        );
        numbers.push(trial.number.get());
    }
    numbers
}

/// Two client connections sharing one in-memory study: contiguous numbering
/// across the two, and every trial visible through a third connection's `sync`.
#[test]
fn two_workers_share_one_study_over_loopback() {
    const PER_WORKER: u64 = 20;

    let server = spawn_server(":memory:");
    let a = atune::open_storage(&server.url()).expect("client A connects");
    let study = a
        .create_study(StudyConfig::new("shared").with_seed(7))
        .unwrap();

    let b = atune::open_storage(&server.url()).expect("client B connects");
    let a_worker = Arc::clone(&a);
    let handle_a = std::thread::spawn(move || run_worker(a_worker.as_ref(), study, PER_WORKER));
    let handle_b = std::thread::spawn(move || run_worker(b.as_ref(), study, PER_WORKER));

    let mut observed = Vec::new();
    observed.extend(handle_a.join().unwrap());
    observed.extend(handle_b.join().unwrap());
    observed.sort_unstable();
    let expected: Vec<u64> = (0..2 * PER_WORKER).collect();
    assert_eq!(
        observed, expected,
        "numbering must be contiguous across two connections"
    );

    // A third connection reads the whole study back.
    let reader = atune::open_storage(&server.url()).expect("reader connects");
    let (deltas, _) = reader.sync(study, Cursor::BEGIN).unwrap();
    assert_eq!(deltas.len(), (2 * PER_WORKER) as usize);
    assert!(
        deltas
            .iter()
            .all(|delta| delta.trial.state == TrialState::Complete)
    );
    for delta in &deltas {
        assert_eq!(
            reader.get_trial(delta.trial.id).unwrap().state,
            TrialState::Complete
        );
    }
}

/// N clients race one study on a backing journal that did not exist when the
/// server started: the server created it lazily, and every racing connection
/// (a separate server-side thread) gets a contiguous number, no failures.
#[test]
fn cold_start_clients_race_one_study_on_a_fresh_journal() {
    const CLIENTS: usize = 6;
    const PER_CLIENT: u64 = 8;

    let dir = TempDir::new().unwrap();
    let path = dir.path().join("study.atj");
    let spec = path.to_str().unwrap();
    let server = spawn_server(spec);

    // One client creates the shared study; the rest race trials on it.
    let creator = atune::open_storage(&server.url()).expect("creator connects");
    let study = creator
        .create_study(StudyConfig::new("cold").with_seed(1))
        .unwrap();

    let barrier = Arc::new(Barrier::new(CLIENTS));
    let mut handles = Vec::new();
    for _ in 0..CLIENTS {
        let url = server.url();
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let storage = atune::open_storage(&url).expect("racing client connects");
            barrier.wait();
            let mut numbers = Vec::new();
            for _ in 0..PER_CLIENT {
                numbers.push(storage.create_trial(study, None).unwrap().number.get());
            }
            numbers
        }));
    }

    let mut observed = Vec::new();
    for handle in handles {
        observed.extend(handle.join().unwrap());
    }
    observed.sort_unstable();
    let expected: Vec<u64> = (0..CLIENTS as u64 * PER_CLIENT).collect();
    assert_eq!(
        observed, expected,
        "N racing clients get contiguous numbers on a lazily-created journal"
    );
    assert!(path.exists(), "the server created the backing journal");
}

/// A client announcing an unsupported wire version is refused cleanly: the
/// server replies `accepted:false` rather than crashing or hanging.
#[test]
fn a_wrong_wire_version_is_refused() {
    let server = spawn_server(":memory:");
    let stream = TcpStream::connect(&server.addr).unwrap();
    let mut writer = stream.try_clone().unwrap();
    let mut reader = BufReader::new(stream);

    writer.write_all(b"{\"atune_wire\":999}\n").unwrap();
    writer.flush().unwrap();

    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let hello: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(
        hello["accepted"],
        serde_json::Value::Bool(false),
        "the server must reject the wrong version: {line}"
    );
}

/// A malformed request line yields a clean error response, not a crash, and the
/// server keeps serving other clients.
#[test]
fn a_malformed_request_is_a_clean_error_and_the_server_survives() {
    let server = spawn_server(":memory:");
    let stream = TcpStream::connect(&server.addr).unwrap();
    let mut writer = stream.try_clone().unwrap();
    let mut reader = BufReader::new(stream);

    // A correct handshake first.
    writer.write_all(b"{\"atune_wire\":3}\n").unwrap();
    writer.flush().unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"accepted\":true"), "handshake: {line}");

    // Now a line that is a valid frame but not a valid request.
    writer.write_all(b"this is not json\n").unwrap();
    writer.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).unwrap();
    let response: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
    assert!(
        response.get("Err").is_some(),
        "a malformed request must yield a clean Err response: {line}"
    );

    // The server is unharmed: a fresh library client does real work.
    let client = atune::open_storage(&server.url()).expect("a fresh client connects");
    let study = client
        .create_study(StudyConfig::new("after-garbage"))
        .unwrap();
    assert_eq!(client.study_config(study).unwrap().name(), "after-garbage");
}
