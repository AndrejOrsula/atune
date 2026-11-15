//! Server entry points, embedded server ownership, and accept loop.

use std::io;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use atune_core::storage::Storage;

use super::admission::{self, Admission};
use super::import_session::ImportSessionCache;
use super::page_session::PageSessionCache;
use super::replay::ReplayCoordinator;
use super::{RefusalDesk, ServeConfig, connection_handlers};

const ACCEPT_BACKOFF: Duration = Duration::from_millis(50);

/// A handler whose socket can be cut before shutdown waits for it to finish.
struct Worker {
    shutdown_stream: Arc<TcpStream>,
    handle: JoinHandle<()>,
}

/// Closes a worker socket as soon as its handler exits, even when it unwinds.
struct WorkerCompletion(Arc<TcpStream>);

impl Drop for WorkerCompletion {
    fn drop(&mut self) {
        let _ = self.0.shutdown(Shutdown::Both);
    }
}

#[derive(Default)]
struct Workers(Vec<Worker>);

impl Workers {
    fn push(&mut self, worker: Worker) {
        self.0.push(worker);
    }

    fn reap_finished(&mut self) {
        let mut index = 0;
        while index < self.0.len() {
            if self.0[index].handle.is_finished() {
                let worker = self.0.remove(index);
                let Worker {
                    shutdown_stream,
                    handle,
                } = worker;
                let _ = handle.join();
                drop(shutdown_stream);
            } else {
                index += 1;
            }
        }
    }

    fn stop_and_join(&mut self) {
        for worker in &self.0 {
            let _ = worker.shutdown_stream.shutdown(Shutdown::Both);
        }
        for worker in self.0.drain(..) {
            let _ = worker.handle.join();
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

struct AcceptState {
    admission: Arc<Admission>,
    desk: Option<RefusalDesk>,
    workers: Workers,
}

struct AcceptResources<'server_resources> {
    max_connections: usize,
    backend: &'server_resources Arc<dyn Storage>,
    replay: &'server_resources Arc<ReplayCoordinator>,
    page_sessions: &'server_resources Arc<PageSessionCache>,
    import_sessions: &'server_resources Arc<ImportSessionCache>,
    incarnation: u64,
}

/// Admits or refuses one accepted connection and transfers admitted sockets
/// to their handler thread.
fn admit_and_spawn(
    stream: TcpStream,
    peer: SocketAddr,
    state: &mut AcceptState,
    resources: &AcceptResources<'_>,
) {
    let Some(slot) = state.admission.try_acquire() else {
        tracing::warn!(
            target: "atune::remote",
            peer = %peer,
            limit = resources.max_connections,
            event = "connection_refused",
            "remote connection refused at the connection limit"
        );
        admission::refuse_off_the_accept_loop(
            &mut state.desk,
            stream,
            format!(
                "server is at its connection limit ({}); retry once a worker disconnects",
                resources.max_connections
            ),
        );
        return;
    };
    let (stream, shutdown_stream, slot) =
        match admission::prepare_worker_stream(stream, slot, TcpStream::try_clone) {
            Ok(worker_streams) => worker_streams,
            Err((stream, err)) => {
                tracing::error!(
                    target: "atune::remote",
                    error = %err,
                    peer = %peer,
                    event = "connection_clone_failed",
                    "cannot clone remote stream for shutdown"
                );
                admission::refuse_off_the_accept_loop(
                    &mut state.desk,
                    stream,
                    "server cannot safely admit this connection; retry shortly".to_owned(),
                );
                return;
            }
        };
    tracing::debug!(
        target: "atune::remote",
        peer = %peer,
        event = "connection_accepted",
        "remote connection accepted"
    );
    let backend = Arc::clone(resources.backend);
    let replay = Arc::clone(resources.replay);
    let page_sessions = Arc::clone(resources.page_sessions);
    let import_sessions = Arc::clone(resources.import_sessions);
    let incarnation = resources.incarnation;
    let shutdown_stream = Arc::new(shutdown_stream);
    let completion = WorkerCompletion(Arc::clone(&shutdown_stream));
    match thread::Builder::new()
        .name("atune-serve-conn".to_owned())
        .spawn(move || {
            let _completion = completion;
            connection_handlers::handle_connection_with_import(
                stream,
                backend.as_ref(),
                replay,
                page_sessions,
                import_sessions,
                incarnation,
                slot,
            );
        }) {
        Ok(handle) => state.workers.push(Worker {
            shutdown_stream,
            handle,
        }),
        // The dropped closure runs the completion guard, and the slot and
        // retained shutdown handle are released here.
        Err(err) => tracing::error!(
            target: "atune::remote",
            error = %err,
            event = "handler_spawn_failed",
            "cannot spawn remote handler thread"
        ),
    }
}

/// Serves `storage` on `listener` forever under the default [`ServeConfig`].
///
/// This never returns — it is the body of `atune serve`. See [`serve_with`] for
/// what the loop does, what it bounds, and what shutdown means for a server
/// that has no owner to hand a stop signal to.
pub fn serve(storage: Arc<dyn Storage>, listener: TcpListener) -> ! {
    serve_with(storage, listener, ServeConfig::default())
}

/// Serves `storage` on `listener` forever under `config`: accept, admit or
/// refuse, spawn a handler, repeat.
///
/// Per-accept errors are emitted through `tracing` and the loop continues; a
/// fatal listener state would simply keep erroring, which is the honest
/// behaviour for a daemon with no owner to return an error to. A connection
/// arriving while [`ServeConfig::max_connections`] are already open is answered
/// with one small typed error frame and closed, so the peer fails a call rather
/// than waiting on a server that will never read it.
///
/// # Shutdown
///
/// There is none to ask for on this path, deliberately: `atune serve` is a
/// daemon whose stop signal is the process exiting, and the OS reclaims the
/// listener, every handler thread and every socket with it. Nothing is lost
/// that was not already in flight — the wrapped [`Storage`] commits each
/// request before its response is written, so a request the peer sees fail may
/// still have been applied, exactly as when a connection drops. The stoppable
/// variant of this loop is the one the embedded server owns, and it guarantees
/// only that no handler is left waiting on the *network*: a call already inside
/// the backend runs to completion rather than being cancelled halfway.
#[expect(
    clippy::needless_pass_by_value,
    reason = "serve owns the storage and listener for the whole life of the process; it never \
              returns, so by-value is the correct signature"
)]
pub fn serve_with(storage: Arc<dyn Storage>, listener: TcpListener, config: ServeConfig) -> ! {
    let replay = Arc::new(ReplayCoordinator::new_with_all_limits(
        config.max_replay_entries,
        config.max_replay_bytes,
        config.max_lifecycle_owners,
        config.max_lifecycle_waiters,
        config.max_connections,
        config.lifecycle_wait_timeout,
    ));
    let incarnation = super::new_server_incarnation();
    let page_sessions = PageSessionCache::new_with_limits(
        incarnation,
        config.max_page_session_entries,
        config.max_page_session_bytes,
        config.page_session_ttl,
    );
    let import_sessions = ImportSessionCache::new_with_limits(
        incarnation,
        config.max_import_staging_entries,
        config.max_import_staging_bytes,
        config.page_session_ttl,
    );
    let shutdown = AtomicBool::new(false);
    // Nothing outside this frame can reach the flag, so the loop below cannot
    // return; this is how that reaches the type system, not a retry.
    loop {
        accept_loop(
            &listener,
            &storage,
            config,
            &shutdown,
            &replay,
            &page_sessions,
            &import_sessions,
            incarnation,
        );
    }
}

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
    /// Binds `127.0.0.1:0`, spawns the accept loop over `backend` under the
    /// default policy, and returns a handle carrying the bound address.
    ///
    /// # Errors
    ///
    /// An [`io::Error`] if the loopback socket cannot be bound or the accept
    /// thread cannot be spawned.
    pub(crate) fn spawn(backend: Arc<dyn Storage>) -> io::Result<Self> {
        Self::spawn_with(backend, ServeConfig::default())
    }

    /// [`spawn`](Self::spawn) under an explicit policy, so a caller can serve a
    /// study — or a test can reach the connection cap — without waiting for
    /// [`DEFAULT_MAX_CONNECTIONS`] peers.
    ///
    /// # Errors
    ///
    /// An [`io::Error`] if the loopback socket cannot be bound or the accept
    /// thread cannot be spawned.
    pub(crate) fn spawn_with(backend: Arc<dyn Storage>, config: ServeConfig) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&shutdown);
        let incarnation = super::new_server_incarnation();
        let replay = Arc::new(ReplayCoordinator::new_with_all_limits(
            config.max_replay_entries,
            config.max_replay_bytes,
            config.max_lifecycle_owners,
            config.max_lifecycle_waiters,
            config.max_connections,
            config.lifecycle_wait_timeout,
        ));
        let page_sessions = PageSessionCache::new_with_limits(
            incarnation,
            config.max_page_session_entries,
            config.max_page_session_bytes,
            config.page_session_ttl,
        );
        let import_sessions = ImportSessionCache::new_with_limits(
            incarnation,
            config.max_import_staging_entries,
            config.max_import_staging_bytes,
            config.page_session_ttl,
        );
        let handle = thread::Builder::new()
            .name("atune-embedded-serve".to_owned())
            .spawn(move || {
                accept_loop(
                    &listener,
                    &backend,
                    config,
                    &flag,
                    &replay,
                    &page_sessions,
                    &import_sessions,
                    incarnation,
                );
            })?;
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
    /// Stops the loop and waits for its handlers.
    ///
    /// What this guarantees: no handler is still *waiting on the network* when
    /// it returns, because the accept loop cuts every admitted socket on the
    /// way out instead of letting a stalled peer hold a thread for the full
    /// 300-second read timeout. What it does not: cancellation. A request
    /// already inside the wrapped [`Storage`] runs to completion — a backend
    /// interrupted mid-write is a corrupt study, which is far worse than a
    /// shutdown that waits for one call.
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Unblock the blocking `accept()` with one throwaway connection, then
        // join the accept thread (which cuts and joins its own workers).
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// The accept loop both entry points share: admit or refuse, spawn a handler,
/// repeat until `shutdown` is set.
///
/// [`serve_with`] holds a flag nothing can set, so for it this is the forever
/// loop it has always been; the embedded server sets the flag and gets a stop
/// that neither leaks a thread nor waits on a peer that stopped answering.
#[expect(
    clippy::too_many_arguments,
    reason = "the accept loop receives independent shared lifetimes and policy controls"
)]
fn accept_loop(
    listener: &TcpListener,
    backend: &Arc<dyn Storage>,
    config: ServeConfig,
    shutdown: &AtomicBool,
    replay: &Arc<ReplayCoordinator>,
    page_sessions: &Arc<PageSessionCache>,
    import_sessions: &Arc<ImportSessionCache>,
    incarnation: u64,
) {
    let resources = AcceptResources {
        max_connections: config.max_connections,
        backend,
        replay,
        page_sessions,
        import_sessions,
        incarnation,
    };
    let mut state = AcceptState {
        admission: Arc::new(Admission::new_with_capacity(config.max_connections)),
        desk: None,
        workers: Workers::default(),
    };
    loop {
        let (stream, peer) = match listener.accept() {
            Ok(accepted) => accepted,
            Err(_) if shutdown.load(Ordering::SeqCst) => break,
            // Shutdown-flag checked first (above); otherwise back off so an
            // `accept()` error (fd exhaustion) cannot spin the loop at 100% CPU.
            Err(err) => {
                tracing::error!(
                    target: "atune::remote",
                    error = %err,
                    event = "accept_failed",
                    "remote accept failed"
                );
                thread::sleep(ACCEPT_BACKOFF);
                continue;
            }
        };
        // The wake-up connection from `Drop`: stop before handling it.
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        // A finished handler's join handle is reaped here rather than kept for
        // the life of the process; live handlers are already bounded by the
        // admission table, but their handles would not be.
        state.workers.reap_finished();
        admit_and_spawn(stream, peer, &mut state, &resources);
    }
    // Cut first, then join: a handler parked on a silent peer would otherwise
    // hold this thread for the full per-connection read timeout.
    let replay_shutdown = replay.shutdown();
    state.workers.stop_and_join();
    drop(state.desk);
    if let Err(err) = replay_shutdown {
        tracing::warn!(
            target: "atune::remote",
            error = ?err,
            event = "replay_shutdown_failed",
            "remote replay shutdown reported an error"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{EmbeddedServer, WorkerCompletion};
    use crate::remote::RemoteStorage;
    use atune_core::storage::MemStorage;
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn shutdown_cuts_and_joins_a_silent_peer() {
        let server =
            EmbeddedServer::spawn(Arc::new(MemStorage::new())).expect("embedded server starts");
        let _silent_peer =
            RemoteStorage::try_new(server.addr()).expect("silent peer completes its handshake");
        thread::sleep(Duration::from_millis(50));

        let started = Instant::now();
        drop(server);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "shutdown waited on the silent peer's network timeout"
        );
    }

    #[test]
    fn worker_completion_closes_the_peer_during_unwind() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("loopback listener binds");
        let mut peer = TcpStream::connect(listener.local_addr().expect("listener address"))
            .expect("peer connects");
        let (stream, _) = listener.accept().expect("worker stream is accepted");
        peer.set_read_timeout(Some(Duration::from_secs(1)))
            .expect("peer read timeout is set");
        let retained = Arc::new(stream);
        let worker_stream = Arc::clone(&retained);

        let outcome = thread::spawn(move || {
            let _completion = WorkerCompletion(worker_stream);
            panic!("simulate a panicking worker handler");
        })
        .join();

        assert!(
            outcome.is_err(),
            "the handler panic reaches its join handle"
        );
        let mut byte = [0_u8; 1];
        assert_eq!(peer.read(&mut byte).expect("completion closes the peer"), 0);
        drop(retained);
    }
}
