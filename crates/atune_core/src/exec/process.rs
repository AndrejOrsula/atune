//! Platform-neutral process waiting, capture, and cleanup.
//!
//! The selected `imp` child provides the process primitives used by the
//! shared wait implementation in [`wait`].

#[cfg(unix)]
#[path = "process/unix.rs"]
mod imp;
#[cfg(not(unix))]
#[path = "process/other.rs"]
mod imp;

mod wait;

pub(super) use wait::{Wait, isolate_process_group, wait_capped};
