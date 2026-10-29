//! A cooperative stop signal for one study handle.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Asks a [`Study`](crate::study::Study) handle to start no more trials.
///
/// [`Study::stop_handle`](crate::study::Study::stop_handle) returns a clone
/// that shares the handle's flag. Once [`stop`](StopHandle::stop) is called,
/// that handle's next [`ask`](crate::study::Study::ask) returns `Ok(None)` —
/// before it creates a trial, resumes a paused one, or claims a replacement —
/// so [`optimize`](crate::study::Study::optimize) ends normally after the
/// trials already running finish. No trial is created and failed to signal the
/// stop, unlike ending a study by returning
/// [`Error::SpaceExhausted`](crate::error::Error::SpaceExhausted) from a
/// sampler.
///
/// The flag belongs to one handle and is not persisted: another handle on the
/// same study, or a later [`load`](crate::study::StudyBuilder::load), starts
/// unstopped. A stop is final for the handle; it cannot be cleared.
///
/// ```
/// use atune_core::clock::ManualClock;
/// use atune_core::space::Scale;
/// use atune_core::study::{Budget, Study, StudyConfig};
/// use std::sync::Arc;
///
/// let study = Study::builder()
///     .clock(Arc::new(ManualClock::new(0)))
///     .budget(Budget::new_with_trials(100))
///     .create(StudyConfig::new("stop-early"))?;
/// let stop = study.stop_handle();
/// study.optimize(move |ctx| {
///     let x = ctx.suggest_f64("x", -1.0..=1.0, Scale::Linear)?;
///     if ctx.meta().number.get() == 4 {
///         stop.stop();
///     }
///     Ok(x.into())
/// })?;
/// assert_eq!(study.trial_count()?, 5);
/// # Ok::<(), atune_core::Error>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct StopHandle(Arc<AtomicBool>);

impl StopHandle {
    /// A fresh, unstopped flag.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stops the handle: its next `ask` starts no work.
    pub fn stop(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    /// Whether [`stop`](StopHandle::stop) has been called.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}
