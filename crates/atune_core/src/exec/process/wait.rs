use std::collections::VecDeque;
use std::io::{self, Read};
use std::process::{Child, Command, ExitStatus};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::imp;
use std::mem;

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
/// [`OUTPUT_CAPTURE_LIMIT`](crate::exec::subprocess::OUTPUT_CAPTURE_LIMIT) buffer.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(2);

/// How long a child sent the group kill may take to exit before its reap is
/// abandoned. A kill is collected within milliseconds unless the child
/// sits in an uninterruptible kernel wait, which an unbounded `wait` would
/// turn into an executor slot held forever.
const KILLED_REAP_GRACE: Duration = Duration::from_secs(2);

/// Makes a command's child the leader of its own process group where the
/// platform has one, so [`kill_group`] can reach its descendants.
pub(in crate::exec) fn isolate_process_group(command: &mut Command) {
    imp::isolate_process_group(command);
}

/// The result of waiting for a child: it exited, or it was killed on timeout.
pub(in crate::exec) enum Wait {
    /// The child exited on its own; its status and captured output.
    Exited {
        /// The exit status.
        status: ExitStatus,
        /// Captured stdout (the last `stdout_cap` bytes).
        stdout: Vec<u8>,
        /// Captured stderr (the last `stderr_cap` bytes).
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
/// deadlock the wait. stdout is capped at `stdout_cap` bytes and stderr at
/// `stderr_cap` (each keeping the tail). A
/// `timeout` that elapses kills the child's whole process group in ordinary
/// owning mode, or only the direct child in explicit parent-group mode, then
/// reaps it.
///
/// On Unix, the reader threads are given a bounded [`READER_DRAIN_GRACE`]. If a
/// reader has not reached end-of-file, its cancellation socket wakes it and the
/// thread is joined before the result is returned. On other platforms, readers
/// are joined without cancellation; a descendant holding a pipe open can delay
/// return indefinitely, including after timeout.
///
/// `stdout_cap` and `stderr_cap` bound each stream's retained tail separately
/// a caller whose stdout carries a large envelope need not buffer as
/// much stderr.
pub(in crate::exec) fn wait_capped(
    child: &mut Child,
    timeout: Option<Duration>,
    stdout_cap: usize,
    stderr_cap: usize,
    own_process_group: bool,
) -> io::Result<Wait> {
    let mut cleanup = ChildCleanup::new(child, own_process_group);
    let (out_reader, err_reader) = setup_output_readers(&mut cleanup, stdout_cap, stderr_cap)?;
    let timed_out = wait_for_child(&mut cleanup, timeout)?;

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

fn setup_output_readers(
    cleanup: &mut ChildCleanup<'_>,
    stdout_cap: usize,
    stderr_cap: usize,
) -> io::Result<(Reader, Reader)> {
    let out_reader = imp::required_reader(cleanup.child().stdout.take(), stdout_cap, "stdout")?;
    setup_second_reader(out_reader, cleanup, |cleanup| {
        imp::required_reader(cleanup.child().stderr.take(), stderr_cap, "stderr")
    })
}

fn wait_for_child(cleanup: &mut ChildCleanup<'_>, timeout: Option<Duration>) -> io::Result<bool> {
    match timeout {
        None => wait_without_deadline(cleanup),
        Some(duration) => wait_with_deadline(cleanup, duration),
    }
}

fn wait_without_deadline(cleanup: &mut ChildCleanup<'_>) -> io::Result<bool> {
    // Waits for exit *without reaping*, so the child stays a zombie and
    // its pid — which is also its process-group id — cannot be recycled
    // before the group kill below. See `await_exit`.
    imp::await_exit(cleanup.child())?;
    // Normal exit still ends ownership of the whole process group.
    // A shell can return while a background descendant retains the
    // inherited pipes; kill the group before joining the readers.
    let own_process_group = cleanup.own_process_group;
    kill_group(cleanup.child(), own_process_group);
    Ok(false)
}

fn wait_with_deadline(cleanup: &mut ChildCleanup<'_>, duration: Duration) -> io::Result<bool> {
    if wait_deadline(cleanup.child(), duration)? {
        // The direct child exited before the deadline but has not been
        // reaped, so its pid still names its group. Its process group
        // remains owned until the readers have observed EOF.
        let own_process_group = cleanup.own_process_group;
        kill_group(cleanup.child(), own_process_group);
        return Ok(false);
    }

    tracing::warn!(
        target: "atune_core::exec",
        process_id = cleanup.child().id(),
        timeout_ms = duration.as_millis(),
        event = "process_timed_out",
        "child process timed out"
    );
    reap_timed_out_child(cleanup)?;
    Ok(true)
}

fn reap_timed_out_child(cleanup: &mut ChildCleanup<'_>) -> io::Result<()> {
    // The deadline passed. Kill the whole process group — a bare
    // `child.kill()` would leave a grandchild running and holding
    // the pipe open — then reap the direct child. A kill error means
    // the child already exited, which is fine. The reap disarms the
    // cleanup at once: from here on the pid, which is also the group
    // id, may name another process, so a failed reader join below
    // must not send the guard's group kill to it. The reap is
    // bounded: a killed child stuck in the kernel (say, in
    // uninterruptible sleep on a hard NFS mount) is abandoned
    // unreaped, a zombie until this process exits, and the run
    // still reports its timeout rather than holding the slot.
    let own_process_group = cleanup.own_process_group;
    kill_group(cleanup.child(), own_process_group);
    match cleanup.reap_killed() {
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::TimedOut => {
            tracing::warn!(
                target: "atune_core::exec",
                process_id = cleanup.child().id(),
                grace_ms = KILLED_REAP_GRACE.as_millis(),
                event = "process_reap_abandoned",
                "killed child did not exit; abandoning it unreaped"
            );
        }
        Err(err) => return Err(err),
    }
    Ok(())
}

/// Owns cleanup while [`wait_capped`] performs fallible setup, waiting, and
/// output joining.  Any error path kills the owned process/group and reaps the
/// direct child before the error escapes.
///
/// The guard is disarmed only by [`reap`](Self::reap) and
/// [`reap_killed`](Self::reap_killed), the ways [`wait_capped`] collects the
/// child's status: once a child is reaped its pid — and in owning mode its
/// process-group id — is free for the kernel to hand to another process, so a
/// guard still armed after a reap would `SIGKILL` whatever now owns that
/// number. `reap_killed` also disarms when its bounded wait gives up on a
/// child already sent the kill.
struct ChildCleanup<'child> {
    child: &'child mut Child,
    own_process_group: bool,
    armed: bool,
}

impl<'child> ChildCleanup<'child> {
    fn new(child: &'child mut Child, own_process_group: bool) -> Self {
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

    /// Reaps a child already sent the kill, waiting at most
    /// [`KILLED_REAP_GRACE`].
    ///
    /// Past the grace the guard is disarmed without a reap and a
    /// [`TimedOut`](io::ErrorKind::TimedOut) error is returned: the kill was
    /// delivered, and the pid, never reaped, cannot name another process, so
    /// nothing is left for the guard to do but stall again.
    fn reap_killed(&mut self) -> io::Result<ExitStatus> {
        let deadline = Instant::now()
            .checked_add(KILLED_REAP_GRACE)
            .unwrap_or_else(Instant::now);
        let interval = Duration::from_millis(POLL_INTERVAL_MS);
        loop {
            if let Some(status) = self.child.try_wait()? {
                self.armed = false;
                return Ok(status);
            }
            let now = Instant::now();
            if now >= deadline {
                self.armed = false;
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "killed child did not exit within {} ms",
                        KILLED_REAP_GRACE.as_millis()
                    ),
                ));
            }
            thread::sleep(interval.min(deadline.saturating_duration_since(now)));
        }
    }
}

impl Drop for ChildCleanup<'_> {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

impl ChildCleanup<'_> {
    /// Best-effort cleanup for an error path that must preserve its original error.
    fn kill_and_reap(&mut self) {
        if self.armed {
            kill_group(self.child, self.own_process_group);
            // Bounded like the timeout path: error cleanup must not stall on
            // a child the kernel cannot finish killing.
            let _ = self.reap_killed();
        }
    }
}

trait ReaderSetupCleanup {
    fn cleanup_on_reader_setup_error(&mut self);
}

impl ReaderSetupCleanup for ChildCleanup<'_> {
    fn cleanup_on_reader_setup_error(&mut self) {
        self.kill_and_reap();
    }
}

/// Starts the stderr reader while keeping stdout's reader alive. On setup
/// failure, cleanup must run before dropping `out_reader`, whose destructor
/// joins its thread and can otherwise wait for the still-live child.
fn setup_second_reader<R, C: ReaderSetupCleanup>(
    out_reader: R,
    cleanup: &mut C,
    setup: impl FnOnce(&mut C) -> io::Result<R>,
) -> io::Result<(R, R)> {
    match setup(cleanup) {
        Ok(err_reader) => Ok((out_reader, err_reader)),
        Err(error) => {
            cleanup.cleanup_on_reader_setup_error();
            drop(out_reader);
            Err(error)
        }
    }
}

/// Ends ownership of a child and, in owning mode, every process in its group.
///
/// On Unix the child is its own process-group leader in owning mode (set in
/// `build_command` for [`Subprocess`](super::super::Subprocess) and in
/// [`run_capped_inner`](super::super::capped::run_capped_inner) for the public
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
pub(super) fn kill_group(child: &mut Child, own_process_group: bool) {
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
pub(super) fn retry_interrupted<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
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
        Vec::from(mem::take(&mut self.bytes))
    }
}

/// Drains `pipe` into `tail` until end-of-file, a stop from `ready`, or an
/// error.
///
/// `ready` blocks until the pipe can be read (`true`) or the reader has been
/// cancelled (`false`); on a platform that cannot cancel a reader it returns
/// `true` at once and the `read` itself blocks. The reader owns its tail buffer,
/// so partial output is returned only after the thread is joined.
fn drain_pipe<R: Read>(
    pipe: &mut R,
    tail: &mut TailBuffer,
    mut ready: impl FnMut(&R) -> io::Result<bool>,
) -> io::Result<()> {
    let mut chunk = [0_u8; READ_CHUNK_BYTES];
    while ready(pipe)? {
        match retry_interrupted(|| pipe.read(&mut chunk)) {
            Ok(0) => break,
            Ok(n) => tail.push(&chunk[..n]),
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
pub(super) fn required_pipe<R>(pipe: Option<R>, stream: &str) -> io::Result<R> {
    pipe.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("wait_capped requires a piped child {stream} stream"),
        )
    })
}

/// A reader thread draining one child pipe into its owned, capped buffer.
/// On Unix the reader polls both the child pipe and a private cancellation
/// socket, so it can always be joined; it is never detached while blocked on a
/// descendant-owned pipe.
pub(super) struct Reader {
    /// Fires (sends `()`, or disconnects) exactly when the thread reaches EOF.
    done: mpsc::Receiver<()>,
    /// Unix endpoint used to wake a reader that outlives its drain grace.
    #[cfg(unix)]
    pub(super) cancel: imp::ReaderCancel,
    /// The thread returns captured output or its exact I/O failure.
    handle: Option<JoinHandle<io::Result<Vec<u8>>>>,
}

impl Reader {
    /// Starts a thread draining `pipe` into a buffer retaining its last `cap`
    /// bytes; `ready` is the platform's wait for readability (see
    /// [`drain_pipe`]) and, on Unix, `cancel` the endpoint that wakes it.
    pub(super) fn spawn<R>(
        mut pipe: R,
        cap: usize,
        ready: impl FnMut(&R) -> io::Result<bool> + Send + 'static,
        #[cfg(unix)] cancel: imp::ReaderCancel,
    ) -> io::Result<Self>
    where
        R: Read + Send + 'static,
    {
        let (tx, done) = mpsc::channel();
        let handle = thread::Builder::new().spawn({
            move || {
                let mut tail = TailBuffer::new(cap);
                let result = drain_pipe(&mut pipe, &mut tail, ready).map(|()| tail.take());
                // Signal end-of-file. The receiver may already be gone because
                // the drain grace elapsed and cancellation was requested; that
                // is fine.
                let _ = tx.send(());
                result
            }
        })?;
        Ok(Self {
            done,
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
        let result = handle
            .join()
            .map_err(|_| io::Error::other("captured output reader panicked"))?;
        return result;
    }
    Err(io::Error::other(
        "captured output reader was already joined",
    ))
}

#[cfg(test)]
mod tests {
    use super::TailBuffer;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::io::{self, Read};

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

    #[test]
    fn second_reader_setup_error_cleans_up_before_joining_stdout() {
        struct Cleanup<'events>(&'events RefCell<Vec<&'static str>>);

        impl super::ReaderSetupCleanup for Cleanup<'_> {
            fn cleanup_on_reader_setup_error(&mut self) {
                self.0.borrow_mut().push("child_cleanup");
            }
        }

        struct JoinOnDrop<'events>(&'events RefCell<Vec<&'static str>>);

        impl Drop for JoinOnDrop<'_> {
            fn drop(&mut self) {
                self.0.borrow_mut().push("stdout_join");
            }
        }

        let events = RefCell::new(Vec::new());
        let mut cleanup = Cleanup(&events);
        let result = super::setup_second_reader(JoinOnDrop(&events), &mut cleanup, |_| {
            Err(io::Error::other("injected stderr spawn failure"))
        });
        let Err(error) = result else {
            panic!("injected stderr reader failure must propagate");
        };

        assert_eq!(error.to_string(), "injected stderr spawn failure");
        assert_eq!(
            *events.borrow(),
            ["child_cleanup", "stdout_join"],
            "kill/reap must finish before stdout reader drop joins its thread"
        );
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
        let answer = super::retry_interrupted(|| {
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
        let error = super::retry_interrupted(|| -> io::Result<()> {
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

    /// chunked input longer than the cap leaves exactly its last `cap`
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
        let mut tail = TailBuffer::new(cap);
        super::drain_pipe(&mut Scripted::new(steps), &mut tail, |_| Ok(true))
            .expect("interruptions are not failures");
        assert_eq!(
            tail.take(),
            input[input.len() - cap..],
            "the exact last `cap` bytes"
        );
    }

    /// A cancellation stops the loop with what was captured; a real read or
    /// readiness error is reported rather than swallowed.
    #[test]
    fn the_shared_reader_stops_on_cancel_and_reports_real_errors() {
        let mut tail = TailBuffer::new(0);
        let mut readiness = [true, true, false].into_iter();
        super::drain_pipe(
            &mut Scripted::new([Ok(b"ab".to_vec()), Ok(b"cd".to_vec()), Ok(b"ef".to_vec())]),
            &mut tail,
            |_| Ok(readiness.next().unwrap_or(false)),
        )
        .expect("a cancellation is not an error");
        assert_eq!(tail.take(), b"abcd");

        let error = super::drain_pipe(
            &mut Scripted::new([
                Ok(b"ab".to_vec()),
                Err(io::Error::from(io::ErrorKind::ConnectionReset)),
            ]),
            &mut tail,
            |_| Ok(true),
        )
        .expect_err("a read failure must propagate");
        assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);

        let error = super::drain_pipe(&mut Scripted::new([]), &mut tail, |_| {
            Err(io::Error::from(io::ErrorKind::InvalidData))
        })
        .expect_err("a readiness failure must propagate");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(unix)]
    #[test]
    fn a_panicked_reader_is_reported_as_an_io_error() {
        use std::os::unix::net::UnixStream;
        use std::time::Instant;

        let (pipe, _pipe_peer) = UnixStream::pair().expect("create test pipe");
        let (cancel, _cancel_peer) = UnixStream::pair().expect("create cancellation pair");
        let reader = super::Reader::spawn(
            pipe,
            16,
            |_: &UnixStream| -> io::Result<bool> {
                panic!("scripted reader panic");
            },
            cancel,
        )
        .expect("spawn reader");

        let error = super::join_reader_bounded(reader, Instant::now())
            .expect_err("reader panic must not fabricate captured output");
        assert_eq!(error.kind(), io::ErrorKind::Other);
        assert_eq!(error.to_string(), "captured output reader panicked");
    }

    /// collecting the child's status disarms its cleanup in the same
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

        let Err(error) = super::wait_capped(&mut child, Some(Duration::ZERO), 16, 16, true) else {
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

    /// stdout and stderr keep independent tails.
    #[cfg(unix)]
    #[test]
    fn wait_capped_uses_independent_stream_limits() {
        use std::process::{Command, Stdio};

        let mut child = Command::new("sh")
            .args([
                "-c",
                "head -c 100000 /dev/zero; head -c 100000 /dev/zero >&2",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn stream-cap probe");
        let super::Wait::Exited { stdout, stderr, .. } =
            super::wait_capped(&mut child, None, 100_000, 64, true).expect("capture both streams")
        else {
            panic!("an unbounded stream-cap probe exits");
        };
        assert_eq!(stdout.len(), 100_000);
        assert_eq!(stderr.len(), 64);
    }

    /// reaping a killed child is bounded and disarms the guard.
    #[cfg(unix)]
    #[test]
    fn reaping_a_killed_child_is_bounded_and_disarms_its_cleanup() {
        use std::process::{Command, Stdio};

        let mut child = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("`sleep` is on every Unix");
        let mut cleanup = super::ChildCleanup::new(&mut child, false);
        super::kill_group(cleanup.child(), false);
        let status = cleanup
            .reap_killed()
            .expect("a killed `sleep` exits at once");
        assert!(!status.success(), "a killed child does not exit zero");
        assert!(!cleanup.armed, "the reap disarms the guard");
    }

    /// a child that does not exit within the grace is given up on
    /// within it, instead of blocking the wait forever.
    #[cfg(unix)]
    #[test]
    fn reaping_a_child_that_never_exits_gives_up_within_the_grace() {
        use std::process::{Command, Stdio};
        use std::time::Instant;

        let mut child = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("`sleep` is on every Unix");
        let started = Instant::now();
        let err = {
            // Never killed, so the reap stands in for a child stuck in the
            // kernel after its kill.
            let mut cleanup = super::ChildCleanup::new(&mut child, false);
            let err = cleanup
                .reap_killed()
                .expect_err("a live `sleep 30` cannot be reaped within the grace");
            assert!(!cleanup.armed, "giving up still disarms the guard");
            err
        };
        let waited = started.elapsed();
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            waited >= super::KILLED_REAP_GRACE && waited < super::KILLED_REAP_GRACE * 3,
            "the reap gives up at its grace, not before or long after: {waited:?}"
        );
    }

    /// A failure other than the bounded-reap timeout must escape the timeout
    /// cleanup path rather than being mistaken for an abandoned child.
    #[cfg(unix)]
    #[test]
    fn timeout_cleanup_propagates_a_non_timeout_reap_error() {
        use rustix::io::Errno;
        use rustix::process::{self, Pid, WaitOptions};
        use std::process::Command;

        let mut child = Command::new("true").spawn().expect("spawn test child");
        let pid = Pid::from_raw(i32::try_from(child.id()).expect("pid fits i32"))
            .expect("child pid is positive");
        process::waitpid(Some(pid), WaitOptions::empty())
            .expect("externally reap the exited child")
            .expect("the child exited");

        let mut cleanup = super::ChildCleanup::new(&mut child, false);
        let error = super::reap_timed_out_child(&mut cleanup)
            .expect_err("ECHILD must not be mistaken for a reap timeout");
        assert_eq!(error.raw_os_error(), Some(Errno::CHILD.raw_os_error()));
    }
}
