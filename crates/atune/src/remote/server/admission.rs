//! Connection admission and bounded refusal handling.

use std::io::{self, BufReader};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use atune_core::telemetry::{Metric, OperationId, Outcome};

use crate::remote::wire::{self, WireError};

use super::connection_handlers;

/// How long the refusal desk will wait on a peer it is turning away.
const REFUSAL_TIMEOUT: Duration = Duration::from_secs(1);

/// The largest hello a refused peer may make the server buffer.
const REFUSAL_FRAME_BYTES: usize = 64 * 1024;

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
                atune_core::telemetry::record(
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
                    atune_core::telemetry::record(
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
                    refuse(&refusal.stream, &refusal.message);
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
fn refuse(stream: &TcpStream, message: &str) {
    let _ = stream.set_read_timeout(Some(REFUSAL_TIMEOUT));
    let _ = stream.set_write_timeout(Some(REFUSAL_TIMEOUT));
    // Drain the hello before answering it. Closing with unread bytes sends an
    // RST and can discard the refusal frame.
    let _ = wire::read_frame(&mut BufReader::new(stream), REFUSAL_FRAME_BYTES);
    let hello = connection_handlers::rejected_hello(
        0,
        Some(WireError::Storage(format!("remote: {message}"))),
    );
    let _ = wire::write_frame(stream, &hello);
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
    use super::{Admission, prepare_worker_stream};
    use std::io;
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;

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
}
