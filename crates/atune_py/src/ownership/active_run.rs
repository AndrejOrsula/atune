//! The per-wrapper slot that serializes Python study mutations.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use pyo3::prelude::*;

use crate::errors::AtuneError;

/// The per-wrapper slot for one active mutation run.
///
/// The slot owns only a run-local stop flag. It never retains the Python
/// wrapper, objective, callback or core handle, so a callback scheduler cannot
/// form a cycle back to its owner.
#[derive(Debug, Default)]
pub(crate) struct ActiveRunSlot {
    active: Mutex<Option<Arc<ActiveRunState>>>,
}

/// State owned by one [`ActiveRunGuard`].
#[derive(Debug)]
struct ActiveRunState {
    stop: Arc<AtomicBool>,
}

/// RAII ownership of one active mutation run.
///
/// Dropping the guard clears the slot on every return path, including Python
/// exceptions, storage errors, timeout and panic unwinding.
#[derive(Debug)]
pub(crate) struct ActiveRunGuard {
    slot: Arc<ActiveRunSlot>,
    state: Arc<ActiveRunState>,
}

impl ActiveRunSlot {
    /// Creates an empty run slot.
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Claims the slot, or refuses a nested/competing mutation.
    pub(crate) fn acquire(self: &Arc<Self>) -> PyResult<ActiveRunGuard> {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if active.is_some() {
            return Err(active_run_error());
        }
        let state = Arc::new(ActiveRunState {
            stop: Arc::new(AtomicBool::new(false)),
        });
        *active = Some(Arc::clone(&state));
        Ok(ActiveRunGuard {
            slot: Arc::clone(self),
            state,
        })
    }

    /// Refuses a mutation while another run owns the slot.
    pub(crate) fn ensure_idle(&self) -> PyResult<()> {
        let active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if active.is_some() {
            Err(active_run_error())
        } else {
            Ok(())
        }
    }

    /// Requests stop for the current run, if one exists.
    pub(crate) fn stop(&self) {
        let active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(state) = active.as_ref() {
            state.stop.store(true, Ordering::SeqCst);
        }
    }
}

impl ActiveRunGuard {
    /// Clones the run-local stop flag for the core clock.
    pub(crate) fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.state.stop)
    }
}

impl Drop for ActiveRunGuard {
    fn drop(&mut self) {
        let mut active = self
            .slot
            .active
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if active
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, &self.state))
        {
            active.take();
        }
    }
}

/// Error returned when a Study mutation is already in progress.
pub(crate) fn active_run_error() -> PyErr {
    AtuneError::new_err(
        "a Study mutation is already running: nested optimize(), ask(), tell(), or reevaluate() is not allowed",
    )
}
