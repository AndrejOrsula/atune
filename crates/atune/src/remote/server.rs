//! The serve side: an accept loop, one thread per connection, dispatching each
//! request to the wrapped [`Storage`].
//!
//! There is no shared state between connections beyond the one `Arc<dyn
//! Storage>` they all hold — the backend itself resolves every race
//! (`try_transition`, contiguous numbering), exactly as it does for in-process
//! workers. A connection is a strict read-request → dispatch → write-response
//! loop over newline-delimited JSON, opened by a version handshake.

use crate::remote::wire::{
    ClientHello, MAX_FRAME_BYTES, Payload, Request, ServerHello, WIRE_VERSION, WireError, WireF64,
    WireResult, batch_from_repr, read_frame, set_io_timeouts, write_frame, write_response,
};
use atune_core::error::Result;
use atune_core::storage::Storage;
use std::io::{self, BufReader};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// How long an accept loop sleeps after an `accept()` error before retrying.
///
/// Under fd exhaustion (`EMFILE`) `accept()` fails immediately and repeatedly;
/// without a pause the loop would spin at 100% CPU and flood stderr. A short
/// backoff lets descriptors free and caps the error rate without meaningfully
/// delaying a healthy accept.
const ACCEPT_BACKOFF: Duration = Duration::from_millis(50);

/// Serves `storage` on `listener` forever: accept, spawn a handler, repeat.
///
/// This never returns — it is the body of `atune serve`. Per-accept errors are
/// logged to stderr and the loop continues; a fatal listener state would simply
/// keep erroring, which is the honest behaviour for a daemon with no owner to
/// return an error to.
#[allow(
    clippy::needless_pass_by_value,
    reason = "serve owns the storage and listener for the whole life of the process; it never \
              returns, so by-value is the correct signature"
)]
pub fn serve(storage: Arc<dyn Storage>, listener: TcpListener) -> ! {
    loop {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let backend = Arc::clone(&storage);
                let spawned = thread::Builder::new()
                    .name("atune-serve-conn".to_owned())
                    .spawn(move || handle_connection(stream, backend.as_ref()));
                if let Err(err) = spawned {
                    eprintln!("atune serve: cannot spawn a handler thread: {err}");
                }
            }
            Err(err) => {
                eprintln!("atune serve: accept error: {err}");
                // Back off so a persistent error (fd exhaustion, EMFILE) cannot
                // become a 100%-CPU spin flooding stderr.
                thread::sleep(ACCEPT_BACKOFF);
            }
        }
    }
}

/// Runs one connection to completion: handshake, then a request/response loop
/// until the peer disconnects or the framing is compromised.
fn handle_connection(stream: TcpStream, backend: &dyn Storage) {
    let _ = stream.set_nodelay(true);
    // A partitioned or stalled peer must not pin this handler thread forever: a
    // read that times out returns an error below, the thread returns, and the
    // connection frees itself (FIX C).
    set_io_timeouts(&stream);
    let mut reader = BufReader::new(stream);
    if !handshake(&mut reader) {
        return;
    }
    loop {
        let bytes = match read_frame(&mut reader, MAX_FRAME_BYTES) {
            Ok(Some(bytes)) => bytes,
            // A clean EOF at a frame boundary: the peer is done.
            Ok(None) => break,
            // A torn, oversized, or timed-out frame means the byte stream is no
            // longer trustworthy; report it once (best-effort) and close rather
            // than guess.
            Err(err) => {
                let response =
                    WireResult::Err(WireError::Storage(format!("bad request frame: {err}")));
                let _ = write_frame(reader.get_ref(), &response);
                break;
            }
        };
        // A malformed *body* (valid frame, bad JSON) is a clean error response;
        // the framing is intact, so the connection stays usable.
        let response = match serde_json::from_slice::<Request>(&bytes) {
            Ok(request) => dispatch(backend, request),
            Err(err) => WireResult::Err(WireError::Storage(format!("malformed request: {err}"))),
        };
        // `write_response` caps the write: an over-cap `Sync`/`GetTrial` snapshot
        // is replaced by a small aligned error frame instead of a giant one that
        // would desync the client (FIX A).
        if write_response(reader.get_ref(), &response).is_err() {
            break;
        }
    }
}

/// Exchanges the version handshake. Returns `true` if the client's version was
/// accepted and the request loop should proceed.
fn handshake(reader: &mut BufReader<TcpStream>) -> bool {
    let Ok(Some(bytes)) = read_frame(reader, MAX_FRAME_BYTES) else {
        return false;
    };
    let accepted = serde_json::from_slice::<ClientHello>(&bytes)
        .is_ok_and(|hello| hello.atune_wire == WIRE_VERSION);
    let hello = ServerHello {
        atune_wire: WIRE_VERSION,
        accepted,
    };
    if write_frame(reader.get_ref(), &hello).is_err() {
        return false;
    }
    accepted
}

/// Dispatches one request to the backend and wraps the outcome for the wire.
fn dispatch(backend: &dyn Storage, request: Request) -> WireResult {
    match execute(backend, request) {
        Ok(payload) => WireResult::Ok(payload),
        Err(err) => WireResult::Err(WireError::from_error(&err)),
    }
}

/// Runs one request against the backend, returning its typed payload or error.
fn execute(backend: &dyn Storage, request: Request) -> Result<Payload> {
    Ok(match request {
        Request::CreateStudy { cfg } => Payload::StudyId(backend.create_study(cfg)?),
        Request::StudyConfig { study } => Payload::StudyConfig(backend.study_config(study)?),
        Request::CreateTrial { study, template } => {
            Payload::TrialRecord(backend.create_trial(study, template.map(Into::into))?)
        }
        Request::TryTransition { trial, from, to } => {
            Payload::Bool(backend.try_transition(trial, from, to)?)
        }
        Request::WriteParams { trial, batch } => {
            backend.write_params(trial, &batch_from_repr(batch))?;
            Payload::Unit
        }
        Request::Report {
            trial,
            step,
            values,
        } => {
            backend.report(trial, step, &WireF64::unwrap_all(&values))?;
            Payload::Unit
        }
        Request::SetValues { trial, values } => {
            backend.set_values(trial, &WireF64::unwrap_all(&values))?;
            Payload::Unit
        }
        Request::SetError { trial, message } => {
            backend.set_error(trial, &message)?;
            Payload::Unit
        }
        Request::Heartbeat { trial, now_millis } => {
            backend.heartbeat(trial, now_millis)?;
            Payload::Unit
        }
        Request::PutState { scope, blob } => {
            backend.put_state(scope, blob)?;
            Payload::Unit
        }
        Request::GetState { scope } => Payload::State(backend.get_state(scope)?),
        Request::Sync { study, cursor } => {
            let (deltas, next) = backend.sync(study, cursor)?;
            Payload::Sync {
                deltas: deltas.into_iter().map(Into::into).collect(),
                cursor: next,
            }
        }
        Request::GetTrial { trial } => Payload::Trial(backend.get_trial(trial)?.into()),
    })
}

// =========================================================================
// the embedded server (owns its lifetime — for the conformance factory)
// =========================================================================

/// A server bound to an ephemeral loopback port and owned by a client.
///
/// The conformance factory returns a `Box<dyn Storage>` with nowhere to park a
/// separate guard, so [`RemoteStorage`](crate::remote::RemoteStorage) keeps this
/// alive inside itself and shuts it down on `Drop` — which is what lets the
/// shared conformance suite run over the wire with `conformance.rs` untouched.
#[derive(Debug)]
pub(crate) struct EmbeddedServer {
    shutdown: Arc<AtomicBool>,
    addr: SocketAddr,
    handle: Option<JoinHandle<()>>,
}

impl EmbeddedServer {
    /// Binds `127.0.0.1:0`, spawns the accept loop over `backend`, and returns a
    /// handle carrying the bound address.
    ///
    /// # Errors
    ///
    /// An [`io::Error`] if the loopback socket cannot be bound or the accept
    /// thread cannot be spawned.
    pub(crate) fn spawn(backend: Arc<dyn Storage>) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&shutdown);
        let handle = thread::Builder::new()
            .name("atune-embedded-serve".to_owned())
            .spawn(move || accept_loop(&listener, &backend, &flag))?;
        Ok(Self {
            shutdown,
            addr,
            handle: Some(handle),
        })
    }

    /// The address the server is listening on.
    pub(crate) fn addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for EmbeddedServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Unblock the blocking `accept()` with one throwaway connection, then
        // join the accept thread (which joins its own workers).
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// The embedded accept loop: like [`serve`], but stoppable via `shutdown` and
/// joining its handlers on the way out so no thread outlives the server.
fn accept_loop(listener: &TcpListener, backend: &Arc<dyn Storage>, shutdown: &AtomicBool) {
    let mut workers = Vec::new();
    loop {
        let stream = match listener.accept() {
            Ok((stream, _peer)) => stream,
            Err(_) if shutdown.load(Ordering::SeqCst) => break,
            // Shutdown-flag checked first (above); otherwise back off so an
            // `accept()` error (fd exhaustion) cannot spin the loop at 100% CPU.
            Err(_) => {
                thread::sleep(ACCEPT_BACKOFF);
                continue;
            }
        };
        // The wake-up connection from `Drop`: stop before handling it.
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        let backend = Arc::clone(backend);
        if let Ok(handle) = thread::Builder::new()
            .name("atune-embedded-conn".to_owned())
            .spawn(move || handle_connection(stream, backend.as_ref()))
        {
            workers.push(handle);
        }
    }
    for worker in workers {
        let _ = worker.join();
    }
}
