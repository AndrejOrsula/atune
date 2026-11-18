//! Public bounded process runner and output helpers.

use super::process::{self, Wait};
use std::io;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::time::Duration;

/// The captured result of [`run_capped`]: the child exited, or it overran its
/// deadline and was killed.
///
/// The same shape [`crate::exec::Subprocess`] uses internally, exposed so callers that
/// spawn their own child processes can reuse the bounded-wait + process-group-
/// kill machinery instead of reimplementing it and risking a wedged child
/// hanging the whole study.
#[derive(Debug)]
#[non_exhaustive]
pub enum CappedRun {
    /// The child exited on its own; its status and captured output (each the last
    /// `cap` bytes).
    Exited {
        /// The exit status.
        status: ExitStatus,
        /// Captured stdout.
        stdout: Vec<u8>,
        /// Captured stderr.
        stderr: Vec<u8>,
    },
    /// The child overran the `timeout`; owning mode kills its whole process
    /// group, while explicit parent-group mode kills only the direct child.
    /// Captured stderr is retained up to the kill.
    TimedOut {
        /// Captured stderr up to the kill.
        stderr: Vec<u8>,
    },
}

/// Runs `command` to completion under an optional wall-clock `timeout`, capturing
/// stdout and stderr.
///
/// This is the [`crate::exec::Subprocess`] executor's own `wait_capped` machinery made
/// public for a caller that spawns its *own* child processes rather than going
/// through the executor. It drains both pipes on their own threads into
/// `cap`-bounded buffers. On Unix it puts the child in its own process group, so
/// if `timeout` elapses it kills the whole group (reaching a grandchild the child
/// spawned), and cancellable readers bound the drain after exit or timeout. On
/// other platforms, timeout cleanup kills only the direct child and joins the
/// pipe readers; a descendant that inherited a pipe can keep that join waiting
/// indefinitely, so timeout does not guarantee bounded return there.
///
/// The child's stdio is overridden to captured pipes and, on Unix, its process
/// group is set to itself regardless of ambient environment variables or how
/// `command` was configured; everything else about `command` (program, args,
/// env, working dir) is used as given. Pass
/// `cap = 0` to keep *all* output, or a byte bound (e.g. 64 KiB) to retain only
/// the most recent bytes of each stream.
///
/// # Errors
///
/// [`std::io::Error`] only for a genuine spawn or wait failure; a non-zero exit or
/// a fatal signal is reported through [`CappedRun::Exited`]'s status, not as an
/// error, and a timeout is [`CappedRun::TimedOut`], not an error.
pub fn run_capped(
    command: Command,
    timeout: Option<Duration>,
    cap: usize,
) -> io::Result<CappedRun> {
    run_capped_inner(command, timeout, cap, true)
}

/// Runs `command` under an already trusted caller-owned Unix process group.
///
/// This is the explicit nesting seam for a caller that is itself running
/// inside an owning launcher. Unlike [`run_capped`], it never creates or kills
/// a process group; timeout cleanup kills only the direct child. The caller is
/// responsible for the surrounding group's lifetime and for deciding whether
/// descendants should be retained or terminated.
///
/// The child's stdio is still replaced with bounded captured pipes and all
/// other command settings are preserved. Pass `cap = 0` to retain all output,
/// or a positive bound to retain only the most recent bytes of each stream.
///
/// # Errors
///
/// The same errors and result classification as [`run_capped`] apply.
pub fn run_capped_in_parent_group(
    command: Command,
    timeout: Option<Duration>,
    cap: usize,
) -> io::Result<CappedRun> {
    run_capped_inner(command, timeout, cap, false)
}

fn run_capped_inner(
    mut command: Command,
    timeout: Option<Duration>,
    cap: usize,
    own_process_group: bool,
) -> io::Result<CappedRun> {
    let raw_program = command.get_program();
    let program = Path::new(raw_program)
        .file_name()
        .unwrap_or(raw_program)
        .to_string_lossy()
        .into_owned();
    let span = tracing::debug_span!(
        target: "atune_core::exec",
        "capped_process",
        program = %program,
        timeout_configured = timeout.is_some(),
        timeout_ms = timeout.map_or(0, |duration| duration.as_millis()),
        capture_limit_bytes = cap,
    );
    let _entered = span.enter();
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Ordinary invocations own a fresh process group so a timeout kills the
    // whole tree. The explicit parent-group entry point passes `false` here;
    // that path is reserved for a caller whose owning launcher controls the
    // surrounding group.
    if own_process_group {
        process::isolate_process_group(&mut command);
    }
    let mut child = command.spawn()?;
    match process::wait_capped(&mut child, timeout, cap, cap, own_process_group)? {
        Wait::Exited {
            status,
            stdout,
            stderr,
        } => Ok(CappedRun::Exited {
            status,
            stdout,
            stderr,
        }),
        Wait::TimedOut { stderr } => Ok(CappedRun::TimedOut { stderr }),
    }
}

/// A trimmed tail of `bytes` as a string, at most `limit` characters.
pub(super) fn tail_message(bytes: &[u8], limit: usize) -> String {
    let text = String::from_utf8_lossy(bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return "(none)".to_owned();
    }
    let count = trimmed.chars().count();
    if count <= limit {
        return trimmed.to_owned();
    }
    let tail: String = trimmed.chars().skip(count - limit).collect();
    format!("…{tail}")
}
