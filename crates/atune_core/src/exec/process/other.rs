//! Process primitives for platforms without Unix process groups or pollable
//! pipe descriptors: only the direct child is killed, and readers are joined
//! without cancellation.

use super::wait::Reader;
use std::io::{self, Read};
use std::process::{Child, Command};

/// Process groups work differently off Unix; the command is left as given.
pub(super) fn isolate_process_group(_command: &mut Command) {}

/// Readers cannot be woken off Unix; the caller joins them instead.
pub(super) fn cancel_reader(_reader: &Reader) {}

/// Starts a reader for a captured pipe that must be present.
///
/// Without a pollable descriptor the reader cannot be woken: it is always
/// "ready" and blocks in `read` until end-of-file. Those platforms do not have
/// the process-group ownership primitive used by the normal cleanup path
/// either. The direct child is still reaped and the reader is always joined;
/// Unix is the supported bounded-descendant path.
pub(super) fn required_reader<R>(pipe: Option<R>, cap: usize, stream: &str) -> io::Result<Reader>
where
    R: Read + Send + 'static,
{
    let pipe = super::wait::required_pipe(pipe, stream)?;
    Reader::spawn(pipe, cap, |_: &R| Ok(true))
}

/// Off Unix only the direct child is killed (by
/// [`kill_group`](super::wait::kill_group)), the behaviour this path always had.
pub(super) fn kill_process_group(_child: &Child, _own_process_group: bool) {}

/// The non-Unix poll. There is no process group to protect here —
/// [`kill_group`](super::wait::kill_group) signals only the child, and `std` refuses
/// that on an already-reaped one — so the ordinary reaping poll is correct.
pub(super) fn has_exited(child: &mut Child) -> io::Result<bool> {
    Ok(child.try_wait()?.is_some())
}

/// The non-Unix blocking wait. See [`has_exited`] for why this one may reap.
pub(super) fn await_exit(child: &mut Child) -> io::Result<()> {
    child.wait()?;
    Ok(())
}
