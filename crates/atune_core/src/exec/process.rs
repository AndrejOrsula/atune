//! Waiting for, terminating, and draining a child process.
//!
//! [`wait_capped`] and the helpers in this file are the platform-neutral half:
//! the bounded wait, the cleanup guard, and the bounded reader join. The
//! process-group, non-reaping-wait, and cancellable-reader primitives they rely
//! on differ by platform and live in the `imp` module selected below.

use std::io;
use std::process::{Child, Command, ExitStatus};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(unix)]
#[path = "process/unix.rs"]
mod imp;
#[cfg(not(unix))]
#[path = "process/other.rs"]
mod imp;

/// How often a timed wait polls the child for exit.
const POLL_INTERVAL_MS: u64 = 5;

/// How long the post-exit/post-kill pipe drain may wait before cancellation.
///
/// Once the child this executor waited on has exited (or been killed), its own
/// output is already in the pipe buffer and copies out in microseconds. If
/// end-of-file still does not arrive within this grace, a **surviving
/// descendant** is holding the pipe's write-end open. On Unix the cancellable
/// reader is woken and joined; on other platforms the reader cannot be cancelled
/// and joining it may wait indefinitely. On Unix the process-group kill (see
/// [`kill_group`]) normally closes descendants too, making this a safety net
/// rather than the common path; it is deliberately far shorter than any
/// realistic training run yet far longer than draining a full
/// [`OUTPUT_CAPTURE_LIMIT`](super::OUTPUT_CAPTURE_LIMIT) buffer.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(2);

/// Makes a command's child the leader of its own process group where the
/// platform has one, so [`kill_group`] can reach its descendants.
pub(super) fn isolate_process_group(command: &mut Command) {
    imp::isolate_process_group(command);
}

/// The result of waiting for a child: it exited, or it was killed on timeout.
pub(super) enum Wait {
    /// The child exited on its own; its status and captured output.
    Exited {
        /// The exit status.
        status: ExitStatus,
        /// Captured stdout (the last
        /// [`OUTPUT_CAPTURE_LIMIT`](super::OUTPUT_CAPTURE_LIMIT) bytes).
        stdout: Vec<u8>,
        /// Captured stderr (the last
        /// [`OUTPUT_CAPTURE_LIMIT`](super::OUTPUT_CAPTURE_LIMIT) bytes).
        stderr: Vec<u8>,
    },
    /// The child overran its deadline and was killed; its captured stderr.
    TimedOut {
        /// Captured stderr up to the kill.
        stderr: Vec<u8>,
    },
}

/// Waits for `child`, capturing its output and enforcing an optional deadline.
///
/// stdout and stderr are drained on their own threads so a full pipe can never
/// deadlock the wait, and each is capped at `cap` bytes (keeping the tail). A
/// `timeout` that elapses kills the child's whole process group in ordinary
/// owning mode, or only the direct child in explicit parent-group mode, then
/// reaps it.
///
/// On Unix, the reader threads are given a bounded [`READER_DRAIN_GRACE`]. If a
/// reader has not reached end-of-file, its cancellation socket wakes it and the
/// thread is joined before the result is returned. On other platforms, readers
/// are joined without cancellation; a descendant holding a pipe open can delay
/// return indefinitely, including after timeout.
pub(super) fn wait_capped(
    child: &mut Child,
    timeout: Option<Duration>,
    cap: usize,
    own_process_group: bool,
) -> io::Result<Wait> {
    let mut cleanup = ChildCleanup::new(child, own_process_group);
    let out_reader = imp::required_reader(cleanup.child().stdout.take(), cap, "stdout")?;
    let err_reader = imp::required_reader(cleanup.child().stderr.take(), cap, "stderr")?;

    let timed_out = match timeout {
        None => {
            // Waits for exit *without reaping*, so the child stays a zombie and
            // its pid — which is also its process-group id — cannot be recycled
            // before the group kill below. See `await_exit`.
            imp::await_exit(cleanup.child())?;
            // Normal exit still ends ownership of the whole process group.
            // A shell can return while a background descendant retains the
            // inherited pipes; kill the group before joining the readers.
            kill_group(cleanup.child(), own_process_group);
            false
        }
        Some(dur) => {
            if wait_deadline(cleanup.child(), dur)? {
                // The direct child exited before the deadline but has not been
                // reaped, so its pid still names its group. Its process group
                // remains owned until the readers have observed EOF.
                kill_group(cleanup.child(), own_process_group);
                false
            } else {
                tracing::warn!(
                    target: "atune_core::exec",
                    process_id = cleanup.child().id(),
                    timeout_ms = dur.as_millis(),
                    event = "process_timed_out",
                    "child process timed out"
                );
                // The deadline passed. Kill the whole process group — a bare
                // `child.kill()` would leave a grandchild running and holding
                // the pipe open — then reap the direct child. A kill error means
                // the child already exited, which is fine.
                kill_group(cleanup.child(), own_process_group);
                cleanup.child().wait()?;
                true
            }
        }
    };

    // Drain within a bounded grace so, on Unix, a descendant that inherited a
    // pipe cannot stall the run (see `READER_DRAIN_GRACE`); elsewhere readers
    // cannot be woken and are joined. One shared deadline for both streams
    // bounds the total wait, not twice it.
    let drain_deadline = Instant::now()
        .checked_add(READER_DRAIN_GRACE)
        .unwrap_or_else(Instant::now);
    let stdout = join_reader_bounded(out_reader, drain_deadline)?;
    let stderr = join_reader_bounded(err_reader, drain_deadline)?;

    if timed_out {
        // `stdout` is drained but not reported: a killed child's partial stdout
        // is not a valid objective.
        drop(stdout);
        let result = Wait::TimedOut { stderr };
        cleanup.disarm();
        Ok(result)
    } else {
        // This is the reap. The waits above deliberately leave the child a
        // zombie so the group kill cannot land on a recycled pid, so the status
        // is collected here, once the group is gone; the child has already
        // exited, so it does not block.
        let status = cleanup.child().wait()?;
        let result = Wait::Exited {
            status,
            stdout,
            stderr,
        };
        cleanup.disarm();
        Ok(result)
    }
}

/// Owns cleanup while [`wait_capped`] performs fallible setup, waiting, and
/// output joining.  Any error path kills the owned process/group and reaps the
/// direct child before the error escapes.
struct ChildCleanup<'a> {
    child: &'a mut Child,
    own_process_group: bool,
    armed: bool,
}

impl<'a> ChildCleanup<'a> {
    fn new(child: &'a mut Child, own_process_group: bool) -> Self {
        Self {
            child,
            own_process_group,
            armed: true,
        }
    }

    fn child(&mut self) -> &mut Child {
        self.child
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ChildCleanup<'_> {
    fn drop(&mut self) {
        if self.armed {
            kill_group(self.child, self.own_process_group);
            let _ = self.child.wait();
        }
    }
}

/// Ends ownership of a child and, in owning mode, every process in its group.
///
/// On Unix the child is its own process-group leader in owning mode (set in
/// `build_command` for [`Subprocess`](super::Subprocess) and in
/// [`run_capped_inner`](super::run_capped_inner) for the public
/// runner), so signalling its process group with `SIGKILL` reaches a grandchild
/// that inherited the pipes — the documented
/// `train.sh -> python` case — which a one-pid [`Child::kill`] would leave
/// running. In explicit parent-group mode, only the direct child is killed and
/// the trusted caller retains ownership of descendants. This cleanup runs after
/// normal direct-child exit as well as after a timeout in owning mode: a
/// background descendant is not part of the caller's surviving process tree.
/// `rustix::process::kill_process_group` is a **safe** wrapper, so no `unsafe` is
/// needed. The direct child is killed too, as a fallback for the (unreachable)
/// case where the group id cannot be formed.
///
/// Off Unix, process groups work differently and only the child is killed —
/// the behaviour this path always had.
fn kill_group(child: &mut Child, own_process_group: bool) {
    imp::kill_process_group(child, own_process_group);
    // A kill error means the child already exited, which is fine.
    if let Err(err) = child.kill() {
        tracing::debug!(
            target: "atune_core::exec",
            error = %err,
            process_id = child.id(),
            event = "process_kill_failed",
            "child kill failed or process already exited"
        );
    }
}

/// Polls `child` until it exits or `dur` elapses.
///
/// `Ok(Some(status))` if it exited in time, `Ok(None)` if the deadline passed.
/// Polling (rather than a blocking timed wait, which `std` does not offer) with
/// a small interval keeps the CPU idle while remaining responsive for the short
/// timeouts tests use.
fn wait_deadline(child: &mut Child, dur: Duration) -> io::Result<bool> {
    let deadline = Instant::now().checked_add(dur);
    let interval = Duration::from_millis(POLL_INTERVAL_MS);
    loop {
        if imp::has_exited(child)? {
            return Ok(true);
        }
        let nap = match deadline {
            // Sleep no longer than what remains, so a short timeout still fires
            // promptly; a `None` deadline (an overflowing `dur`) just polls.
            Some(at) => {
                let now = Instant::now();
                if now >= at {
                    return Ok(false);
                }
                (at - now).min(interval)
            }
            None => interval,
        };
        thread::sleep(nap);
    }
}

/// A reader thread draining one child pipe into a **shared**, capped buffer.
///
/// The buffer is shared so that if cancellation is requested while a drain is
/// in progress, the bytes captured so far are still available to the caller.
/// On Unix the reader polls both the child pipe and a private cancellation
/// socket, so it can always be joined; it is never detached while blocked on a
/// descendant-owned pipe.
struct Reader {
    /// The bytes captured so far; the thread appends, the caller reads.
    buffer: Arc<Mutex<Vec<u8>>>,
    /// Fires (sends `()`, or disconnects) exactly when the thread reaches EOF.
    done: mpsc::Receiver<()>,
    /// The first pipe error observed by the reader thread, if any.
    error: Arc<Mutex<Option<io::ErrorKind>>>,
    /// Unix endpoint used to wake a reader that outlives its drain grace.
    #[cfg(unix)]
    cancel: imp::ReaderCancel,
    /// The thread handle; always joined before the process result is returned.
    handle: Option<JoinHandle<()>>,
}

impl Drop for Reader {
    fn drop(&mut self) {
        imp::cancel_reader(self);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Joins a reader within `deadline`, cancelling it if necessary.
///
/// If the thread reaches end-of-file in time it is joined cleanly; if the grace
/// elapses (a surviving descendant is holding the pipe open), Unix wakes it
/// through its private cancellation socket and then joins it. The bytes
/// captured so far are returned, so a killed or exited child's output is never
/// discarded merely because a descendant outlived it.
fn join_reader_bounded(mut reader: Reader, deadline: Instant) -> io::Result<Vec<u8>> {
    let wait = deadline.saturating_duration_since(Instant::now());
    if reader.done.recv_timeout(wait).is_err() {
        // Wake a reader that is still waiting on a descendant-held pipe. The
        // cancellation path is poll-based on Unix, so joining cannot leave a
        // blocked thread or its file descriptor behind.
        imp::cancel_reader(&reader);
    }
    if let Some(handle) = reader.handle.take() {
        let _ = handle.join();
    }
    let error = *reader.error.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(error) = error {
        return Err(io::Error::from(error));
    }
    let guard = reader.buffer.lock().unwrap_or_else(PoisonError::into_inner);
    Ok(guard.clone())
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    #[test]
    fn wait_capped_setup_error_kills_and_reaps_child() {
        use std::process::Command;
        use std::time::Duration;

        let mut child = Command::new("sh")
            .args(["-c", "sleep 30"])
            .spawn()
            .expect("spawn test child");

        let Err(error) = super::wait_capped(&mut child, Some(Duration::ZERO), 16, true) else {
            panic!("missing captured pipes must be a setup error");
        };
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert!(
            child
                .try_wait()
                .expect("query child after setup failure")
                .is_some(),
            "setup failure must leave no live child behind"
        );
    }
}
