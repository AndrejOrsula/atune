//! Unix process primitives: process groups, non-reaping waits, and
//! cancellable pipe readers.

use super::Reader;
use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::process::{Child, Command};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread;

/// The endpoint that wakes a reader blocked on a descendant-held pipe.
pub(super) type ReaderCancel = UnixStream;

/// Puts the child in its own process group; it becomes the group leader, so
/// its pgid equals its pid.
pub(super) fn isolate_process_group(command: &mut Command) {
    use std::os::unix::process::CommandExt as _;
    command.process_group(0);
}

/// Wakes `reader` through its private cancellation socket.
pub(super) fn cancel_reader(reader: &Reader) {
    let _ = (&reader.cancel).write_all(&[1]);
}

pub(super) fn required_reader<R>(pipe: Option<R>, cap: usize, stream: &str) -> io::Result<Reader>
where
    R: Read + Send + 'static + rustix::fd::AsFd,
{
    spawn_reader(pipe, cap)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("wait_capped requires a piped child {stream} stream"),
        )
    })
}

/// `SIGKILL`s the child's process group in owning mode; see
/// [`kill_group`](super::kill_group).
pub(super) fn kill_process_group(child: &Child, own_process_group: bool) {
    if own_process_group {
        // The pgid equals the leader's pid; `Pid::from_raw` only rejects a
        // non-positive value, which a live child's pid never is. Best effort:
        // an `ESRCH` merely means the group is already gone.
        if let Ok(raw) = i32::try_from(child.id())
            && let Some(pid) = rustix::process::Pid::from_raw(raw)
            && let Err(err) =
                rustix::process::kill_process_group(pid, rustix::process::Signal::KILL)
        {
            tracing::debug!(
                target: "atune_core::exec",
                error = %err,
                process_id = child.id(),
                event = "process_group_kill_failed",
                "process group kill failed or process already exited"
            );
        }
    }
}

/// Whether `child` has exited, **without reaping it**.
///
/// # Why not `Child::try_wait`
///
/// `try_wait` reaps. The moment it reports an exit, the kernel is free to hand
/// that pid to somebody else — and the pid of a child spawned by this module is
/// also its **process-group id**, because `build_command` makes it a group
/// leader. [`kill_group`](super::kill_group) then signals whatever now owns
/// that number.
///
/// The window is short, and on a machine that never recycles a pid it is empty.
/// But an HPO sweep is precisely the workload that recycles them: thousands of
/// short-lived subprocess trials, on hosts whose `pid_max` is often the 32768
/// default. And the process that would inherit the number is most likely
/// *another trial of the same sweep*, which calls `setpgid` and so really does
/// become the leader of a group with that id. The failure is then a `SIGKILL`
/// delivered to a healthy trial's whole process tree, reported as that trial
/// failing for no visible reason.
///
/// `waitid` with `WNOWAIT` reports the exit and leaves the zombie in place, so
/// the pid stays reserved until the explicit reap after the group is gone. It
/// is a safe `rustix` wrapper; no `unsafe` is involved.
pub(super) fn has_exited(child: &mut Child) -> io::Result<bool> {
    use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};

    let Ok(raw) = i32::try_from(child.id()) else {
        // Unreachable for a live child's pid; fall back to the reaping poll
        // rather than claim the child is still running forever.
        return Ok(child.try_wait()?.is_some());
    };
    let Some(pid) = Pid::from_raw(raw) else {
        return Ok(child.try_wait()?.is_some());
    };
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
    Ok(waitid(WaitId::Pid(pid), options)?.is_some())
}

/// Blocks until `child` exits, **without reaping it**. See [`has_exited`].
pub(super) fn await_exit(child: &mut Child) -> io::Result<()> {
    use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};

    let Ok(raw) = i32::try_from(child.id()) else {
        child.wait()?;
        return Ok(());
    };
    let Some(pid) = Pid::from_raw(raw) else {
        child.wait()?;
        return Ok(());
    };
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT;
    waitid(WaitId::Pid(pid), options)?;
    Ok(())
}

/// Spawns a thread that drains `pipe` into a shared capped buffer.
pub(super) fn spawn_reader<R>(pipe: Option<R>, cap: usize) -> io::Result<Option<Reader>>
where
    R: Read + Send + 'static + rustix::fd::AsFd,
{
    let Some(mut reader) = pipe else {
        return Ok(None);
    };
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let thread_buffer = Arc::clone(&buffer);
    let (cancel, signal) = UnixStream::pair()?;
    let (tx, done) = mpsc::channel();
    let thread_error: Arc<Mutex<Option<io::ErrorKind>>> = Arc::new(Mutex::new(None));
    let error = Arc::clone(&thread_error);
    let handle = thread::Builder::new().spawn(move || {
        if let Err(error_kind) = read_capped_cancellable(&mut reader, &signal, cap, &thread_buffer)
        {
            *error.lock().unwrap_or_else(PoisonError::into_inner) = Some(error_kind);
        }
        // Signal end-of-file. The receiver may already be gone because the
        // drain grace elapsed and cancellation was requested; that is fine.
        let _ = tx.send(());
    })?;
    Ok(Some(Reader {
        buffer,
        done,
        error: thread_error,
        cancel,
        handle: Some(handle),
    }))
}

/// Reads a child pipe while also waiting for a cancellation signal.
fn read_capped_cancellable<R>(
    reader: &mut R,
    cancel: &UnixStream,
    cap: usize,
    buffer: &Mutex<Vec<u8>>,
) -> Result<(), io::ErrorKind>
where
    R: Read + rustix::fd::AsFd,
{
    use rustix::event::{PollFd, PollFlags, poll};

    let events = PollFlags::IN | PollFlags::HUP | PollFlags::ERR;
    let mut chunk = [0_u8; 8_192];
    loop {
        let mut fds = [PollFd::new(&*reader, events), PollFd::new(cancel, events)];
        if poll(&mut fds, None).is_err() {
            return Err(io::ErrorKind::Other);
        }

        if fds[1].revents().intersects(events) {
            break;
        }
        if !fds[0].revents().intersects(events) {
            continue;
        }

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
            Err(ref err) if err.kind() == io::ErrorKind::WouldBlock => {}
            // Propagate a read error so the owning wait can kill and reap the
            // process before returning the failure.
            Err(error) => return Err(error.kind()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {

    /// The waits that precede a process-group kill must leave the child
    /// **unreaped**, so its pid — which is also its group id — cannot be handed
    /// to another process before the signal is sent.
    ///
    /// Asserted through the kernel rather than through this module's own
    /// bookkeeping: a child that exited and was not reaped is a zombie, and
    /// Linux says so in `/proc/<pid>/stat`. A `has_exited` that reaped would
    /// leave nothing there to find, and the later `wait` would have no child to
    /// collect.
    #[cfg(unix)]
    #[test]
    fn the_waits_before_a_group_kill_leave_the_child_unreaped() {
        use std::process::{Command, Stdio};

        let mut child = Command::new("true")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("`true` is on every Unix");
        let pid = child.id();

        super::await_exit(&mut child).expect("the child exits promptly");
        assert!(
            super::has_exited(&mut child).expect("a second look is cheap"),
            "an exited child must still report as exited"
        );

        // Linux only; other Unixes have no `/proc` of this shape, and the
        // `wait` below is the portable half of the same assertion.
        let stat = std::path::PathBuf::from(format!("/proc/{pid}/stat"));
        if let Ok(text) = std::fs::read_to_string(&stat) {
            // `... ) <state> ...` — split after the comm field, which may itself
            // contain spaces and parentheses.
            let state = text
                .rsplit_once(") ")
                .and_then(|(_, rest)| rest.split_whitespace().next())
                .expect("a stat line has a state field");
            assert_eq!(
                state, "Z",
                "the pid must still be held by a zombie, not free for reuse"
            );
        }

        // The portable half: the reap still finds a child to collect. Had the
        // waits above reaped it, this would fail with `ECHILD`.
        let status = child.wait().expect("the explicit reap collects the status");
        assert!(status.success(), "`true` exits zero");
    }
}
