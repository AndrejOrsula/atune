//! Unix process primitives: process groups, non-reaping waits, and
//! cancellable pipe readers.

use super::wait::Reader;
use rustix::fd::AsFd;
use rustix::process::{self, Pid, Signal};
use std::io::{self, Read};
use std::os::unix::net::UnixStream;
use std::process::{Child, Command};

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
    use std::io::Write as _;
    let _ = (&reader.cancel).write_all(&[1]);
}

/// Starts a cancellable reader for a captured pipe that must be present.
///
/// The reader waits in `poll` on both the pipe and a private socket whose
/// other end [`cancel_reader`] writes to, so it can always be woken and joined.
pub(super) fn required_reader<R>(pipe: Option<R>, cap: usize, stream: &str) -> io::Result<Reader>
where
    R: Read + AsFd + Send + 'static,
{
    let pipe = super::wait::required_pipe(pipe, stream)?;
    let (cancel, signal) = UnixStream::pair()?;
    Reader::spawn(
        pipe,
        cap,
        move |pipe: &R| wait_readable(pipe, &signal),
        cancel,
    )
}

/// Blocks until `pipe` is readable (`true`) or `cancel` has been written to
/// (`false`).
///
/// A cancellation wins over pending pipe data, so a reader asked to stop
/// stops. `poll` is retried on `EINTR`; see
/// [`retry_interrupted`](super::wait::retry_interrupted).
fn wait_readable(pipe: &impl AsFd, cancel: &UnixStream) -> io::Result<bool> {
    use rustix::event::{self, PollFd, PollFlags};

    let events = PollFlags::IN | PollFlags::HUP | PollFlags::ERR;
    loop {
        let mut fds = [PollFd::new(pipe, events), PollFd::new(cancel, events)];
        super::wait::retry_interrupted(|| event::poll(&mut fds, None).map_err(io::Error::from))?;
        if fds[1].revents().intersects(events) {
            return Ok(false);
        }
        if fds[0].revents().intersects(events) {
            return Ok(true);
        }
    }
}

/// `SIGKILL`s the child's process group in owning mode; see
/// [`kill_group`](super::wait::kill_group).
pub(super) fn kill_process_group(child: &Child, own_process_group: bool) {
    if own_process_group {
        // The pgid equals the leader's pid; `Pid::from_raw` only rejects a
        // non-positive value, which a live child's pid never is. Best effort:
        // an `ESRCH` merely means the group is already gone.
        if let Ok(raw) = i32::try_from(child.id())
            && let Some(pid) = Pid::from_raw(raw)
            && let Err(err) = process::kill_process_group(pid, Signal::KILL)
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
/// leader. [`kill_group`](super::wait::kill_group) then signals whatever now owns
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
    use rustix::process::{Pid, WaitId, WaitIdOptions};

    let Ok(raw) = i32::try_from(child.id()) else {
        // Unreachable for a live child's pid; fall back to the reaping poll
        // rather than claim the child is still running forever.
        return Ok(child.try_wait()?.is_some());
    };
    let Some(pid) = Pid::from_raw(raw) else {
        return Ok(child.try_wait()?.is_some());
    };
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
    // A signal handled while the call runs is not an answer; ask again. See
    // `retry_interrupted`.
    let status = super::wait::retry_interrupted(|| {
        process::waitid(WaitId::Pid(pid), options).map_err(io::Error::from)
    })?;
    Ok(status.is_some())
}

/// Blocks until `child` exits, **without reaping it**. See [`has_exited`].
pub(super) fn await_exit(child: &mut Child) -> io::Result<()> {
    use rustix::process::{Pid, WaitId, WaitIdOptions};

    let Ok(raw) = i32::try_from(child.id()) else {
        child.wait()?;
        return Ok(());
    };
    let Some(pid) = Pid::from_raw(raw) else {
        child.wait()?;
        return Ok(());
    };
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT;
    // Restarted by the kernel only under `SA_RESTART`, which a handler need
    // not have set; see `retry_interrupted`.
    super::wait::retry_interrupted(|| {
        process::waitid(WaitId::Pid(pid), options).map_err(io::Error::from)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::fs;
    #[cfg(unix)]
    use std::path::PathBuf;

    /// The `poll` and `waitid` call sites convert rustix's `Errno` before
    /// retrying; `EINTR` must arrive as `Interrupted` for the retry to fire.
    #[test]
    fn an_eintr_from_rustix_is_retried() {
        use rustix::io::Errno;
        use std::io;

        let mut calls = 0_u32;
        let answer = super::super::wait::retry_interrupted(|| {
            calls += 1;
            if calls <= 2 {
                Err(io::Error::from(Errno::INTR))
            } else {
                Ok("answered")
            }
        })
        .expect("EINTR is retried");
        assert_eq!((answer, calls), ("answered", 3));

        let error = super::super::wait::retry_interrupted(|| -> io::Result<()> {
            Err(Errno::CHILD.into())
        })
        .expect_err("ECHILD is a real failure");
        assert_eq!(error.raw_os_error(), Some(Errno::CHILD.raw_os_error()));
    }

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
        let stat = PathBuf::from(format!("/proc/{pid}/stat"));
        if let Ok(text) = fs::read_to_string(&stat) {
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
