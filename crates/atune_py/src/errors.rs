//! Python exception classes and conversion from `atune_facade::Error` to `PyErr`.
//!
//! `atune.Pruned` is the sentinel a pruning scheduler raises from
//! `trial.report` (see [Prune and
//! schedule](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)).
//! `Paused` is its resumable counterpart. Both inherit from `AtuneError`, so
//! `except atune.AtuneError` catches every framework error.
//!
//! `RetryableError` covers errors the core marks retryable, such as a lost race
//! or expired lease. `OutcomeUncertainError` means a mutation's commit
//! status is unknown; read durable state before deciding whether to retry. The
//! distinction follows `Error::is_retryable`. `Backpressure` and other errors
//! remain plain `AtuneError`.
//!
//! `atune.TrialPruned` and `atune.Pruned` are the same class object. The alias
//! lets `except atune.TrialPruned` catch the exception raised by `report`, and
//! lets `raise atune.TrialPruned()` mark the trial as pruned in `optimize`.
//! `Pruned` is atune's name; `TrialPruned` is accepted for Optuna compatibility.

use pyo3::exceptions::PyException;
use pyo3::{PyErr, create_exception};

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
    "A concurrent worker won a race or the trial's lease expired. Read current state before retrying; replaying an operation may not be safe."
);
create_exception!(
    atune,
    OutcomeUncertainError,
    AtuneError,
    "The mutation was submitted, but atune cannot tell whether it committed. Read durable study state before retrying to avoid applying it twice."
);
create_exception!(
    atune,
    Pruned,
    AtuneError,
    "A scheduler pruned the running trial. See [Prune and schedule](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)."
);
create_exception!(
    atune,
    Paused,
    AtuneError,
    "A scheduler paused the running trial. The trial can resume later."
);

/// Maps a core [`atune_facade::Error`](atune_facade::Error) onto the matching
/// Python exception.
///
/// Pruned and paused errors keep their identity across the FFI as [`Pruned`] and
/// [`Paused`]. Retryable errors and uncertain commits likewise map to
/// [`RetryableError`] and [`OutcomeUncertainError`].
/// Every other error becomes an [`AtuneError`]. Each carries the core message
/// verbatim.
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
