//! The Python exception hierarchy and the `atune_facade::Error` → `PyErr` map.
//!
//! `atune.Pruned` is the sentinel a pruning scheduler raises through
//! `trial.report` (see [Prune and
//! schedule](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)).
//! `Paused` is its resumable sibling,
//! and both derive from a single base `AtuneError` so a caller can `except
//! atune.AtuneError` and catch everything the framework raises.
//!
//! Two failure modes a caller handles differently also keep their own class
//! under that base: `RetryableError` for the errors the core marks
//! retryable (a lost race, a lost lease), and `OutcomeUncertainError` for a
//! mutation whose commit is unknown, which must not be retried blindly. The
//! split follows `Error::is_retryable`, so `Backpressure` and every other
//! error stay plain `AtuneError`.
//!
//! `atune.TrialPruned` **is** `atune.Pruned` — the same class object, bound
//! under Optuna's name as well. It is an alias rather than a subclass on
//! purpose: `except atune.TrialPruned` has to catch what `report` raises, and
//! `raise atune.TrialPruned()` has to be the sentinel `optimize` records as a
//! prune rather than a failure, and only an identity gives both. The canonical
//! name is atune's `Pruned`; `TrialPruned` is Optuna's spelling, accepted so a
//! migrated objective needs no edit.

use pyo3::PyErr;
use pyo3::create_exception;
use pyo3::exceptions::PyException;

create_exception!(
    atune,
    AtuneError,
    PyException,
    "Base class for every error raised by the atune bindings."
);
create_exception!(
    atune,
    RetryableError,
    AtuneError,
    "Raised when a concurrent worker won a race or the trial's lease was lost. Re-read state and retry: the error is transient, though replaying an arbitrary operation is not guaranteed safe."
);
create_exception!(
    atune,
    OutcomeUncertainError,
    AtuneError,
    "Raised when a mutation was submitted but whether it committed is unknown. Do not retry it blindly, which can apply it twice: read the study's durable state first and resubmit only what is missing."
);
create_exception!(
    atune,
    Pruned,
    AtuneError,
    "Raised when a scheduler prunes the running trial. See [Prune and schedule](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)."
);
create_exception!(
    atune,
    Paused,
    AtuneError,
    "Raised when a scheduler pauses the running trial; the trial is resumable, not finished."
);

/// Maps a core [`atune_facade::Error`](atune_facade::Error) onto the matching
/// Python exception.
///
/// The two `?`-able sentinels keep their identity across the FFI — a pruned
/// trial raises [`Pruned`], a paused one [`Paused`] — as do a retryable error
/// ([`RetryableError`]) and an uncertain commit ([`OutcomeUncertainError`]).
/// Every other error becomes an [`AtuneError`]. Each carries the core message
/// verbatim, so no failure mode is silently flattened (the "subtly lossy
/// translation" failure mode).
#[expect(
    clippy::needless_pass_by_value,
    reason = "used as a `map_err` fn, which passes the error by value"
)]
pub(crate) fn err_to_py(error: atune_facade::Error) -> PyErr {
    if error.is_pruned() {
        Pruned::new_err(error.to_string())
    } else if error.is_paused() {
        Paused::new_err(error.to_string())
    } else if error.is_retryable() {
        RetryableError::new_err(error.to_string())
    } else if matches!(error, atune_facade::Error::OutcomeUncertain(_)) {
        OutcomeUncertainError::new_err(error.to_string())
    } else {
        AtuneError::new_err(error.to_string())
    }
}
