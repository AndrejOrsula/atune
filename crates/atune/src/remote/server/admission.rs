//! Connection admission and bounded refusal handling.

use std::io::{self, BufReader};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use atune_core::telemetry::{Metric, OperationId, Outcome};

use crate::remote::wire::{self, HANDSHAKE_TIMEOUT, WireError};

use super::connection_handlers::{self, MAX_HANDSHAKE_FRAME_BYTES};
use atune_core::telemetry;

/// How many refusals may be waiting on the desk at once.
const REFUSAL_QUEUE: usize = 64;

/// The fixed concurrency limit, represented by a single atomic occupancy count.
#[derive(Debug)]
pub(super) struct Admission {
    capacity: usize,
    occupied: AtomicUsize,
}

impl Admission {
    /// Creates a fixed-capacity admission counter.
    pub(super) fn new_with_capacity(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            occupied: AtomicUsize::new(0),
        }
    }

    /// Reserves one slot, or returns `None` when the server is at capacity.
    pub(super) fn try_acquire(self: &Arc<Self>) -> Option<ConnectionSlot> {
        let mut occupied = self.occupied.load(Ordering::Relaxed);
        loop {
            if occupied >= self.capacity {
                telemetry::record(
                    Metric::RemoteConnections,
                    Outcome::Contended,
                    occupied as u64,
                    OperationId::NONE,
                );
                return None;
            }
            match self.occupied.compare_exchange_weak(
                occupied,
                occupied + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    let slot = ConnectionSlot {
                        admission: Arc::clone(self),
                    };
                    telemetry::record(
                        Metric::RemoteConnections,
                        Outcome::Ok,
                        (occupied + 1) as u64,
                        OperationId::NONE,
                    );
                    return Some(slot);
                }
                Err(actual) => occupied = actual,
            }
        }
    }

    #[cfg(test)]
    pub(super) fn in_use(&self) -> usize {
        self.occupied.load(Ordering::Relaxed)
    }
}

/// The right to serve one connection, given back on drop, including unwind.
#[derive(Debug)]
pub(super) struct ConnectionSlot {
    admission: Arc<Admission>,
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.admission.occupied.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Clones the stream used by the worker so shutdown can interrupt its reads.
/// A clone failure drops the reserved slot before the caller queues a refusal.
pub(super) fn prepare_worker_stream<F>(
    stream: TcpStream,
    slot: ConnectionSlot,
    try_clone: F,
) -> Result<(TcpStream, TcpStream, ConnectionSlot), (TcpStream, io::Error)>
where
    F: FnOnce(&TcpStream) -> io::Result<TcpStream>,
{
    match try_clone(&stream) {
        Ok(shutdown_stream) => Ok((stream, shutdown_stream, slot)),
        Err(error) => {
            drop(slot);
            Err((stream, error))
        }
    }
}

/// One refused peer and its typed error response.
#[derive(Debug)]
struct Refusal {
    stream: TcpStream,
    message: String,
}

/// The single bounded thread that answers connections the cap turned away.
#[derive(Debug)]
pub(super) struct RefusalDesk {
    queue: Option<SyncSender<Refusal>>,
    handle: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
}

impl RefusalDesk {
    /// Starts the desk thread.
    pub(super) fn spawn() -> io::Result<Self> {
        let (queue, inbox) = mpsc::sync_channel::<Refusal>(REFUSAL_QUEUE);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("atune-serve-refuse".to_owned())
            .spawn(move || {
                for refusal in inbox {
                    if worker_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    refuse(refusal.stream, &refusal.message);
                }
            })?;
        Ok(Self {
            queue: Some(queue),
            handle: Some(handle),
            stop,
        })
    }

    /// Hands a refused connection over without blocking the accept loop.
    pub(super) fn refuse(&self, stream: TcpStream, message: String) {
        if let Some(queue) = &self.queue {
            // A full desk means the server is being flooded; this peer gets a
            // plain close rather than an unbounded queue or accept-loop stall.
            let _ = queue.try_send(Refusal { stream, message });
        }
    }
}

impl Drop for RefusalDesk {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        drop(self.queue.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Tells one peer, in the frame its handshake is already waiting for, that it
/// cannot be served.
///
/// The exchange runs under the admitted handshake's bounds: the
/// handshake frame cap and one absolute [`HANDSHAKE_TIMEOUT`] deadline that a
/// trickled byte does not refresh. A peer still sending its hello when the
/// deadline passes is dropped unanswered, and the desk moves on.
fn refuse(stream: TcpStream, message: &str) {
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let mut reader = BufReader::new(stream);
    // Drain the hello before answering it. Closing with unread bytes sends an
    // RST and can discard the refusal frame.
    let _ = wire::read_frame_with_deadline(&mut reader, MAX_HANDSHAKE_FRAME_BYTES, deadline);
    let hello = connection_handlers::rejected_hello(
        0,
        Some(WireError::Storage(format!("remote: {message}"))),
    );
    // Past the deadline this fails before writing a byte.
    let _ = wire::write_frame_with_deadline(reader.get_ref(), &hello, deadline);
}

/// Refuses `stream` through the bounded desk, spawning the desk on first use.
pub(super) fn refuse_off_the_accept_loop(
    desk: &mut Option<RefusalDesk>,
    stream: TcpStream,
    message: String,
) {
    if desk.is_none() {
        match RefusalDesk::spawn() {
            Ok(spawned) => *desk = Some(spawned),
            Err(err) => {
                tracing::error!(
                    target: "atune::remote",
                    error = %err,
                    event = "refusal_desk_spawn_failed",
                    "cannot spawn the remote refusal thread"
                );
                return;
            }
        }
    }
    if let Some(desk) = desk.as_ref() {
        desk.refuse(stream, message);
    }
}

#[cfg(test)]
mod tests {
    use super::{Admission, RefusalDesk, prepare_worker_stream};
    use crate::remote::wire::{self, HANDSHAKE_TIMEOUT, ServerHello, WireError};
    use std::io::{self, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::mpsc::RecvTimeoutError;
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    /// How long a dropped peer may take to observe its close.
    const SETTLE_AFTER_DROP: Duration = Duration::from_secs(2);

    fn connected_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind test listener");
        let client = TcpStream::connect(listener.local_addr().expect("listener address"))
            .expect("connect test stream");
        let (server, _) = listener.accept().expect("accept test stream");
        (client, server)
    }

    #[test]
    fn admission_enforces_capacity_and_releases_slots() {
        let admission = Arc::new(Admission::new_with_capacity(1));
        let slot = admission.try_acquire().expect("first slot");
        assert_eq!(admission.in_use(), 1);
        assert!(admission.try_acquire().is_none());
        drop(slot);
        assert_eq!(admission.in_use(), 0);
        assert!(admission.try_acquire().is_some());
    }

    #[test]
    fn clone_failure_releases_slot_before_refusal() {
        let admission = Arc::new(Admission::new_with_capacity(1));
        let slot = admission.try_acquire().expect("reserved slot");
        let (stream, _peer) = connected_pair();
        let result = prepare_worker_stream(stream, slot, |_| {
            Err(io::Error::other("injected clone failure"))
        });
        let Err((_stream, error)) = result else {
            panic!("injected clone failure must reject the stream");
        };
        assert_eq!(error.to_string(), "injected clone failure");
        assert_eq!(admission.in_use(), 0);
        assert!(admission.try_acquire().is_some());
    }

    /// A peer that trickles its hello one byte at a time, each byte inside the
    /// old per-read timeout, never finishing the frame.
    fn trickling_peer(peer: TcpStream) -> (mpsc::Sender<()>, JoinHandle<()>) {
        let (stop, stopped) = mpsc::channel::<()>();
        let writer = thread::spawn(move || {
            let mut peer = peer;
            while stopped.recv_timeout(Duration::from_millis(900)) == Err(RecvTimeoutError::Timeout)
            {
                if peer.write_all(b" ").is_err() {
                    break;
                }
            }
        });
        (stop, writer)
    }

    #[test]
    fn a_trickled_refusal_is_dropped_at_the_handshake_deadline() {
        let desk = RefusalDesk::spawn().expect("the refusal desk spawns");
        let (slow_peer, slow_server) = connected_pair();
        let mut slow_reader = slow_peer.try_clone().expect("clone the slow peer");
        let (slow_peer_stop, slow_writer) = trickling_peer(slow_peer);
        let (mut next_peer, next_server) = connected_pair();
        let started = Instant::now();
        let bound = HANDSHAKE_TIMEOUT + Duration::from_secs(2);

        desk.refuse(slow_server, "first refusal".to_owned());
        desk.refuse(next_server, "second refusal".to_owned());
        next_peer
            .write_all(b"{\"atune_wire\":5}\n")
            .expect("the second peer sends its hello");
        next_peer
            .set_read_timeout(Some(bound))
            .expect("bound the second peer's wait");
        let bytes = wire::read_frame(&mut BufReader::new(&next_peer), 4096)
            .expect("the second peer is answered before the bound")
            .expect("the second peer receives a refusal frame");
        let hello: ServerHello = serde_json::from_slice(&bytes).expect("the refusal decodes");
        assert!(!hello.accepted);
        // Real incarnations start at 1; the desk serves no session to name.
        assert_eq!(hello.server_incarnation, 0);
        assert!(
            matches!(&hello.error, Some(WireError::Storage(message)) if message.contains("second refusal")),
            "the second peer gets its own typed refusal: {:?}",
            hello.error
        );
        assert!(
            started.elapsed() < bound,
            "the trickling peer held the desk past its deadline: {:?}",
            started.elapsed()
        );

        // The trickling peer itself was dropped, not answered.
        slow_reader
            .set_read_timeout(Some(SETTLE_AFTER_DROP))
            .expect("bound the slow peer's wait");
        let mut rest = Vec::new();
        match slow_reader.read_to_end(&mut rest) {
            Ok(_) => assert!(rest.is_empty(), "a dropped peer gets no frame: {rest:?}"),
            Err(err) => assert!(
                matches!(
                    err.kind(),
                    io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted
                ),
                "the slow peer must see its connection closed, got {err:?}"
            ),
        }
        drop(slow_peer_stop);
        slow_writer.join().expect("the trickling writer joins");
    }
}
