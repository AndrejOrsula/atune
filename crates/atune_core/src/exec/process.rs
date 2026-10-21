//! Waiting for, terminating, and draining a child process.
//!
//! [`wait_capped`] and the helpers in this file are the platform-neutral half:
//! the bounded wait, the cleanup guard, the reader thread with its bounded tail
//! buffer, and the bounded reader join. The process-group, non-reaping-wait,
//! and reader-cancellation primitives they rely on differ by platform and live
//! in the `imp` module selected below.

use std::collections::VecDeque;
use std::io::{self, Read};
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

/// How many bytes one reader `read` asks for.
const READ_CHUNK_BYTES: usize = 8_192;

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
                // the child already exited, which is fine. The reap disarms the
                // cleanup at once: from here on the pid, which is also the group
                // id, may name another process, so a failed reader join below
                // must not send the guard's group kill to it.
                kill_group(cleanup.child(), own_process_group);
                cleanup.reap()?;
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
        Ok(Wait::TimedOut { stderr })
    } else {
        // This is the reap. The waits above deliberately leave the child a
        // zombie so the group kill cannot land on a recycled pid, so the status
        // is collected here, once the group is gone; the child has already
        // exited, so it does not block.
        let status = cleanup.reap()?;
        Ok(Wait::Exited {
            status,
            stdout,
            stderr,
        })
    }
}

/// Owns cleanup while [`wait_capped`] performs fallible setup, waiting, and
/// output joining.  Any error path kills the owned process/group and reaps the
/// direct child before the error escapes.
///
/// The guard is disarmed only by [`reap`](Self::reap), the one way
/// [`wait_capped`] collects the child's status: once a child is reaped its pid
/// — and in owning mode its process-group id — is free for the kernel to hand
/// to another process, so a guard still armed after a reap would `SIGKILL`
/// whatever now owns that number.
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

    /// Reaps the direct child and disarms the guard in the same step.
    ///
    /// A failed wait leaves the guard armed: the child's state is then
    /// unknown, and the drop's kill-and-reap is the only remaining cleanup.
    fn reap(&mut self) -> io::Result<ExitStatus> {
        let status = self.child.wait()?;
        self.armed = false;
        Ok(status)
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

/// Calls `op` again for as long as it fails with [`io::ErrorKind::Interrupted`].
///
/// A signal whose handler runs while a thread is blocked in a system call
/// makes that call fail with `EINTR`. That is not a failure of the pipe or the
/// child being waited on, only of the wait, so the wait is simply repeated.
/// `poll` in particular is never restarted by the kernel after a handler,
/// whatever `SA_RESTART` says (signal(7)), so a worker process that handles any
/// signal at all reaches this path. Every other error is returned unchanged.
fn retry_interrupted<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    loop {
        match op() {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            result => return result,
        }
    }
}

/// The last `cap` bytes a stream produced, or every byte when `cap` is `0`.
///
/// A ring buffer, so keeping the tail costs O(chunk) amortized per append:
/// each byte enters and leaves at most once. Trimming the front of a `Vec`
/// instead moves every retained byte on every chunk, O(output x cap) for a
/// chatty child. The ring also never reserves more than `cap` bytes, so a
/// bounded capture stays within its bound in memory as well as in content.
#[derive(Debug)]
struct TailBuffer {
    /// The retained bytes, oldest first.
    bytes: VecDeque<u8>,
    /// The retained-byte bound; `0` retains everything.
    cap: usize,
}

impl TailBuffer {
    /// An empty buffer retaining at most `cap` bytes (`0`: unbounded).
    const fn new(cap: usize) -> Self {
        Self {
            bytes: VecDeque::new(),
            cap,
        }
    }

    /// Appends `chunk`, dropping the oldest bytes beyond the bound.
    fn push(&mut self, chunk: &[u8]) {
        if self.cap == 0 {
            self.bytes.extend(chunk);
            return;
        }
        // Only the chunk's own last `cap` bytes can survive it.
        let chunk = &chunk[chunk.len().saturating_sub(self.cap)..];
        let overflow = self
            .bytes
            .len()
            .saturating_add(chunk.len())
            .saturating_sub(self.cap);
        self.bytes.drain(..overflow);
        let needed = self.bytes.len() + chunk.len();
        if needed > self.bytes.capacity() {
            // Geometric growth keeps appends amortized O(chunk); the clamp
            // keeps the allocation itself within the bound (`needed <= cap`).
            let target = self
                .bytes
                .capacity()
                .saturating_mul(2)
                .min(self.cap)
                .max(needed);
            self.bytes.reserve_exact(target - self.bytes.len());
        }
        self.bytes.extend(chunk);
    }

    /// Moves the retained bytes out, oldest first, leaving the buffer empty.
    fn take(&mut self) -> Vec<u8> {
        Vec::from(std::mem::take(&mut self.bytes))
    }
}

/// Drains `pipe` into `tail` until end-of-file, a stop from `ready`, or an
/// error.
///
/// `ready` blocks until the pipe can be read (`true`) or the reader has been
/// cancelled (`false`); on a platform that cannot cancel a reader it returns
/// `true` at once and the `read` itself blocks. Each chunk is appended under
/// the buffer's lock, so the caller can take a coherent snapshot at any
/// moment.
fn drain_pipe<R: Read>(
    pipe: &mut R,
    tail: &Mutex<TailBuffer>,
    mut ready: impl FnMut(&R) -> io::Result<bool>,
) -> io::Result<()> {
    let mut chunk = [0_u8; READ_CHUNK_BYTES];
    while ready(pipe)? {
        match retry_interrupted(|| pipe.read(&mut chunk)) {
            Ok(0) => break,
            Ok(n) => tail
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(&chunk[..n]),
            // Nothing to read after all; wait for readiness again.
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            // Propagate a read error so the owning wait can kill and reap the
            // process before returning the failure.
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// The pipe a captured stream must have, or the setup error naming it.
fn required_pipe<R>(pipe: Option<R>, stream: &str) -> io::Result<R> {
    pipe.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("wait_capped requires a piped child {stream} stream"),
        )
    })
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
    buffer: Arc<Mutex<TailBuffer>>,
    /// Fires (sends `()`, or disconnects) exactly when the thread reaches EOF.
    done: mpsc::Receiver<()>,
    /// The first pipe error observed by the reader thread, if any.
    error: Arc<Mutex<Option<io::Error>>>,
    /// Unix endpoint used to wake a reader that outlives its drain grace.
    #[cfg(unix)]
    cancel: imp::ReaderCancel,
    /// The thread handle; always joined before the process result is returned.
    handle: Option<JoinHandle<()>>,
}

impl Reader {
    /// Starts a thread draining `pipe` into a buffer retaining its last `cap`
    /// bytes; `ready` is the platform's wait for readability (see
    /// [`drain_pipe`]) and, on Unix, `cancel` the endpoint that wakes it.
    fn spawn<R>(
        mut pipe: R,
        cap: usize,
        ready: impl FnMut(&R) -> io::Result<bool> + Send + 'static,
        #[cfg(unix)] cancel: imp::ReaderCancel,
    ) -> io::Result<Self>
    where
        R: Read + Send + 'static,
    {
        let buffer = Arc::new(Mutex::new(TailBuffer::new(cap)));
        let error = Arc::new(Mutex::new(None));
        let (tx, done) = mpsc::channel();
        let handle = thread::Builder::new().spawn({
            let buffer = Arc::clone(&buffer);
            let error = Arc::clone(&error);
            move || {
                if let Err(failure) = drain_pipe(&mut pipe, &buffer, ready) {
                    *error.lock().unwrap_or_else(PoisonError::into_inner) = Some(failure);
                }
                // Signal end-of-file. The receiver may already be gone because
                // the drain grace elapsed and cancellation was requested; that
                // is fine.
                let _ = tx.send(());
            }
        })?;
        Ok(Self {
            buffer,
            done,
            error,
            #[cfg(unix)]
            cancel,
            handle: Some(handle),
        })
    }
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
    let error = reader
        .error
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    if let Some(error) = error {
        return Err(error);
    }
    // The thread is joined, so nothing appends any more; move the bytes out
    // rather than copying them.
    let tail = reader
        .buffer
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    Ok(tail)
}

#[cfg(test)]
mod tests {
    use super::{TailBuffer, drain_pipe, retry_interrupted};
    use std::collections::VecDeque;
    use std::io::{self, Read};
    use std::sync::Mutex;

    /// A pipe stand-in that hands out one scripted result per `read`, then
    /// end-of-file.
    struct Scripted {
        steps: VecDeque<io::Result<Vec<u8>>>,
    }

    impl Scripted {
        fn new(steps: impl IntoIterator<Item = io::Result<Vec<u8>>>) -> Self {
            Self {
                steps: steps.into_iter().collect(),
            }
        }
    }

    impl Read for Scripted {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match self.steps.pop_front() {
                None => Ok(0),
                Some(Ok(bytes)) => {
                    assert!(bytes.len() <= buf.len(), "script chunks fit one read");
                    buf[..bytes.len()].copy_from_slice(&bytes);
                    Ok(bytes.len())
                }
                Some(Err(error)) => Err(error),
            }
        }
    }

    fn interrupted() -> io::Error {
        io::Error::from(io::ErrorKind::Interrupted)
    }

    /// Bytes with no repeating period short enough to hide an off-by-one in
    /// which tail was kept.
    fn pattern(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| u8::try_from(i % 251).expect("below 251"))
            .collect()
    }

    /// The helper behind every `poll` and `waitid`: an interrupted call is
    /// repeated until it answers, and any other error escapes at once.
    #[test]
    fn retry_interrupted_repeats_only_interrupted_calls() {
        let mut calls = 0_u32;
        let answer = retry_interrupted(|| {
            calls += 1;
            if calls <= 3 {
                Err(interrupted())
            } else {
                Ok(calls)
            }
        })
        .expect("three interruptions, then an answer");
        assert_eq!((answer, calls), (4, 4));

        let mut calls = 0_u32;
        let error = retry_interrupted(|| -> io::Result<()> {
            calls += 1;
            if calls == 1 {
                Err(interrupted())
            } else {
                Err(io::Error::from(io::ErrorKind::BrokenPipe))
            }
        })
        .expect_err("a real failure must propagate");
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(calls, 2, "a real failure is not retried");
    }

    /// Chunked input longer than the cap leaves exactly its last `cap`
    /// bytes, whatever the chunking, including chunks longer than the cap.
    #[test]
    fn the_tail_buffer_keeps_exactly_the_last_cap_bytes() {
        let input = pattern(10_000);
        for cap in [1, 7, 64, 4_096, 9_999, 10_000, 25_000] {
            for chunk_len in [1, 3, 64, 1_000, 8_192, 10_000] {
                let mut tail = TailBuffer::new(cap);
                for chunk in input.chunks(chunk_len) {
                    tail.push(chunk);
                    assert!(tail.bytes.len() <= cap, "cap {cap}, chunk {chunk_len}");
                }
                tail.push(b"");
                assert_eq!(
                    tail.take(),
                    input[input.len().saturating_sub(cap)..],
                    "cap {cap}, chunk {chunk_len}"
                );
                assert!(tail.take().is_empty(), "taking leaves the buffer empty");
            }
        }

        // `0` is the documented "retain everything" sentinel.
        let mut everything = TailBuffer::new(0);
        for chunk in input.chunks(333) {
            everything.push(chunk);
        }
        assert_eq!(everything.take(), input);
    }

    /// The reader loop both platforms share: interruptions and spurious
    /// would-block reads are retried, and the exact tail survives.
    #[test]
    fn the_shared_reader_survives_interruptions_and_keeps_the_tail() {
        let input = pattern(20_000);
        let mut steps = Vec::new();
        for (index, chunk) in input.chunks(777).enumerate() {
            if index % 3 == 0 {
                steps.push(Err(interrupted()));
            }
            if index % 5 == 0 {
                steps.push(Err(io::Error::from(io::ErrorKind::WouldBlock)));
            }
            steps.push(Ok(chunk.to_vec()));
        }
        let cap = 5_000;
        let tail = Mutex::new(TailBuffer::new(cap));
        drain_pipe(&mut Scripted::new(steps), &tail, |_| Ok(true))
            .expect("interruptions are not failures");
        assert_eq!(
            tail.lock().unwrap().take(),
            input[input.len() - cap..],
            "the exact last `cap` bytes"
        );
    }

    /// A cancellation stops the loop with what was captured; a real read or
    /// readiness error is reported rather than swallowed.
    #[test]
    fn the_shared_reader_stops_on_cancel_and_reports_real_errors() {
        let tail = Mutex::new(TailBuffer::new(0));
        let mut readiness = [true, true, false].into_iter();
        drain_pipe(
            &mut Scripted::new([Ok(b"ab".to_vec()), Ok(b"cd".to_vec()), Ok(b"ef".to_vec())]),
            &tail,
            |_| Ok(readiness.next().unwrap_or(false)),
        )
        .expect("a cancellation is not an error");
        assert_eq!(tail.lock().unwrap().take(), b"abcd");

        let error = drain_pipe(
            &mut Scripted::new([
                Ok(b"ab".to_vec()),
                Err(io::Error::from(io::ErrorKind::ConnectionReset)),
            ]),
            &tail,
            |_| Ok(true),
        )
        .expect_err("a read failure must propagate");
        assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);

        let error = drain_pipe(&mut Scripted::new([]), &tail, |_| {
            Err(io::Error::from(io::ErrorKind::InvalidData))
        })
        .expect_err("a readiness failure must propagate");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    /// Collecting the child's status disarms its cleanup in the same
    /// step, so no later failure can send the guard's group kill to a pid the
    /// kernel may already have handed to another process.
    #[cfg(unix)]
    #[test]
    fn reaping_the_child_disarms_its_cleanup() {
        use std::process::{Command, Stdio};

        let mut child = Command::new("true")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("`true` is on every Unix");
        let mut cleanup = super::ChildCleanup::new(&mut child, true);
        assert!(cleanup.armed, "a fresh guard owns the child");
        let status = cleanup.reap().expect("reap the exited child");
        assert!(status.success(), "`true` exits zero");
        assert!(
            !cleanup.armed,
            "a reaped child's pid may name another process; its guard must not signal it"
        );
    }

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
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(
            child
                .try_wait()
                .expect("query child after setup failure")
                .is_some(),
            "setup failure must leave no live child behind"
        );
    }
}
