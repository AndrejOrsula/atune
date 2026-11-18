//! The per-wrapper slot that serializes Python study mutations.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use atune_facade::study::StopHandle;
use pyo3::prelude::{PyErr, PyResult};

use crate::errors::AtuneError;

/// The per-wrapper slot for one active mutation run.
///
/// The slot owns only a run-local stop handle. It never retains the Python
/// wrapper, objective, callback or core handle, so a callback scheduler cannot
/// form a cycle back to its owner.
#[derive(Debug, Default)]
pub(crate) struct ActiveRunSlot {
    active: Mutex<Option<Arc<ActiveRunState>>>,
}

/// State owned by one [`ActiveRunGuard`].
#[derive(Debug)]
struct ActiveRunState {
    /// Whether `stop()` was requested during this run, including before the
    /// core handle existed.
    requested: AtomicBool,
    /// The core handle's own cooperative stop, bound once the run has built
    /// that handle; empty for a mutation with no core run (`reevaluate`).
    stop: OnceLock<StopHandle>,
}

impl ActiveRunState {
    /// Records a stop request and applies it to the bound handle, if any.
    fn request_stop(&self) {
        self.requested.store(true, Ordering::SeqCst);
        self.apply_stop();
    }

    /// Applies a requested stop to the bound handle. Both
    /// [`request_stop`](Self::request_stop) and [`ActiveRunGuard::bind_stop`]
    /// call it after their own write, so whichever runs second sees the
    /// other's and the request is never lost.
    fn apply_stop(&self) {
        if self.requested.load(Ordering::SeqCst)
            && let Some(stop) = self.stop.get()
        {
            stop.stop();
        }
    }
}

/// One run's stop request, held by the seams that run hands to core (an
/// objective's or a callback's interrupt stops the run that raised it). It
/// keeps only the run-local state, so holding it past the run is harmless.
#[derive(Debug, Clone)]
pub(crate) struct RunStop(Arc<ActiveRunState>);

impl RunStop {
    /// Requests stop for this run, as [`ActiveRunSlot::stop`] does for the
    /// current one.
    pub(crate) fn request(&self) {
        self.0.request_stop();
    }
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
        let mut active = self
            .active
            .lock()
            .map_err(|_| super::poisoned_ownership_state())?;
        if active.is_some() {
            return Err(active_run_error());
        }
        let state = Arc::new(ActiveRunState {
            requested: AtomicBool::new(false),
            stop: OnceLock::new(),
        });
        *active = Some(Arc::clone(&state));
        Ok(ActiveRunGuard {
            slot: Arc::clone(self),
            state,
        })
    }

    /// Refuses a mutation while another run owns the slot.
    pub(crate) fn ensure_idle(&self) -> PyResult<()> {
        let active = self
            .active
            .lock()
            .map_err(|_| super::poisoned_ownership_state())?;
        if active.is_some() {
            Err(active_run_error())
        } else {
            Ok(())
        }
    }

    /// Requests stop for the current run, if one exists.
    pub(crate) fn stop(&self) -> PyResult<()> {
        let active = self
            .active
            .lock()
            .map_err(|_| super::poisoned_ownership_state())?;
        if let Some(state) = active.as_ref() {
            state.request_stop();
        }
        Ok(())
    }
}

impl ActiveRunGuard {
    /// Binds the core handle's stop, so [`ActiveRunSlot::stop`] reaches that
    /// handle's next `ask` (stopping through the clock corrupted lease
    /// heartbeats). A stop requested earlier in the run applies at once. A run
    /// binds once; the first binding is kept.
    pub(crate) fn bind_stop(&self, stop: StopHandle) {
        self.state.stop.get_or_init(|| stop);
        self.state.apply_stop();
    }

    /// This run's stop request, for the seams the run hands to core.
    pub(crate) fn run_stop(&self) -> RunStop {
        RunStop(Arc::clone(&self.state))
    }
}

impl Drop for ActiveRunGuard {
    fn drop(&mut self) {
        let Ok(mut active) = self.slot.active.lock() else {
            return;
        };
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

#[cfg(test)]
mod tests {
    use super::ActiveRunSlot;
    use std::thread;

    #[test]
    fn poisoned_active_run_is_reported_and_drop_skips_the_slot() {
        let slot = ActiveRunSlot::new();
        let guard = slot.acquire().expect("healthy slot can be claimed");
        thread::scope(|scope| {
            let poisoner = scope.spawn(|| {
                let _active = slot.active.lock().expect("slot starts healthy");
                panic!("inject active-run poison");
            });
            assert!(
                poisoner.join().is_err(),
                "poisoning thread panics under lock"
            );
        });

        assert!(slot.acquire().is_err(), "acquire reports poisoned state");
        assert!(
            slot.ensure_idle().is_err(),
            "idle check reports poisoned state"
        );
        assert!(slot.stop().is_err(), "stop reports poisoned state");
        drop(guard);
    }
}
