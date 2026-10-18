//! Process primitives for platforms without Unix process groups or pollable
//! pipe descriptors: only the direct child is killed, and readers are joined
//! without cancellation.

use super::Reader;
use std::io::{self, Read};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread;

/// Process groups work differently off Unix; the command is left as given.
pub(super) fn isolate_process_group(_command: &mut Command) {}

/// Readers cannot be woken off Unix; the caller joins them instead.
pub(super) fn cancel_reader(_reader: &Reader) {}

pub(super) fn required_reader<R>(pipe: Option<R>, cap: usize, stream: &str) -> io::Result<Reader>
where
    R: Read + Send + 'static,
{
    spawn_reader(pipe, cap)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("wait_capped requires a piped child {stream} stream"),
        )
    })
}

/// Off Unix only the direct child is killed (by
/// [`kill_group`](super::kill_group)), the behaviour this path always had.
pub(super) fn kill_process_group(_child: &Child, _own_process_group: bool) {}

/// The non-Unix poll. There is no process group to protect here —
/// [`kill_group`](super::kill_group) signals only the child, and `std` refuses
/// that on an already-reaped one — so the ordinary reaping poll is correct.
pub(super) fn has_exited(child: &mut Child) -> io::Result<bool> {
    Ok(child.try_wait()?.is_some())
}

/// The non-Unix blocking wait. See [`has_exited`] for why this one may reap.
pub(super) fn await_exit(child: &mut Child) -> io::Result<()> {
    child.wait()?;
    Ok(())
}

/// Spawns a reader on platforms without a pollable Unix file descriptor.
///
/// Those platforms do not have the process-group ownership primitive used by
/// the normal cleanup path either. The direct child is still reaped and the
/// reader is always joined; Unix is the supported bounded-descendant path.
pub(super) fn spawn_reader<R>(pipe: Option<R>, cap: usize) -> io::Result<Option<Reader>>
where
    R: Read + Send + 'static,
{
    let Some(mut reader) = pipe else {
        return Ok(None);
    };
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let thread_buffer = Arc::clone(&buffer);
    let (tx, done) = mpsc::channel();
    let thread_error: Arc<Mutex<Option<io::ErrorKind>>> = Arc::new(Mutex::new(None));
    let error = Arc::clone(&thread_error);
    let handle = thread::Builder::new().spawn(move || {
        if let Err(error_kind) = read_capped_into(&mut reader, cap, &thread_buffer) {
            *error.lock().unwrap_or_else(PoisonError::into_inner) = Some(error_kind);
        }
        let _ = tx.send(());
    })?;
    Ok(Some(Reader {
        buffer,
        done,
        error: thread_error,
        handle: Some(handle),
    }))
}

/// Reads `reader` to end into `buffer`, retaining at most the last `cap` bytes.
///
/// Appends each chunk under the buffer's lock so the caller can read a coherent
/// snapshot at any moment.
fn read_capped_into(
    reader: &mut dyn Read,
    cap: usize,
    buffer: &Mutex<Vec<u8>>,
) -> Result<(), io::ErrorKind> {
    let mut chunk = [0_u8; 8_192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let mut guard = buffer.lock().unwrap_or_else(PoisonError::into_inner);
                guard.extend_from_slice(&chunk[..n]);
                if cap > 0 && guard.len() > cap {
                    let excess = guard.len() - cap;
                    guard.drain(..excess);
                }
            }
            Err(ref err) if err.kind() == io::ErrorKind::Interrupted => {}
            // Propagate a read error so the owning wait can kill and reap the
            // process before returning the failure.
            Err(error) => return Err(error.kind()),
        }
    }
    Ok(())
}
