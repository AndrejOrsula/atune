//! Value encoders for the Optuna RDB writer: enum names, the
//! `(value, value_type)` splits for non-finite floats, datetimes and the
//! integer conversions its id and step columns take.

use atune_core::error::{Error, Result};
use atune_core::study::Direction;
use atune_core::trial::{FrozenTrial, TrialState};

use super::super::datetime::millis_to_iso8601;
use super::super::mapping::{direction_code, state_code};

/// Optuna's `StudyDirection` **name** (the RDB stores the name, not the int).
///
/// Derived from [`direction_code`] so the RDB name and the journal integer share
/// one source of truth and cannot drift (`MINIMIZE = 1`, `MAXIMIZE = 2`).
pub(super) fn direction_name(direction: Direction) -> &'static str {
    match direction_code(direction) {
        1 => "MINIMIZE",
        _ => "MAXIMIZE",
    }
}

/// Optuna's `TrialState` **name** for the RDB `state` column.
///
/// Derived from [`state_code`] so the integer identity — including the
/// `Paused → RUNNING` decision atune makes there — is the single source of truth.
pub(super) fn state_name(state: TrialState) -> &'static str {
    match state_code(state) {
        1 => "COMPLETE",
        2 => "PRUNED",
        3 => "FAIL",
        4 => "WAITING",
        _ => "RUNNING",
    }
}

/// Splits one **objective** value into Optuna's `(value, value_type)` RDB pair.
///
/// Optuna cannot store `±inf` in the float column, so it moves the sign into a
/// `value_type` string and writes `NULL`:
///
/// | value | `value` | `value_type` |
/// |---|---|---|
/// | `+inf` | `NULL` | `INF_POS` |
/// | `-inf` | `NULL` | `INF_NEG` |
/// | anything finite | the number | `FINITE` |
///
/// **There is no `NaN` arm, and none is needed.** Optuna's `trial_values` table
/// has no `NaN` variant, and its loader asserts a `FINITE` value is non-`NULL`
/// (`TrialValueModel.stored_repr_to_value`) — a `(NULL, 'FINITE')` row makes the
/// *whole* study unloadable. A `NaN` objective (a diverged atune fan) is
/// therefore never written by this encoder: [`write_trials`](super::write_trials) detects it via
/// [`nan_objective_degrade`] and exports the trial as `FAIL` with **no**
/// `trial_values` row, exactly as Optuna's own `tell` does with a `NaN`
/// objective. This encoder only ever sees finite or `±inf` values.
pub(super) fn value_and_type(value: f64) -> (Option<f64>, &'static str) {
    if value.is_infinite() {
        if value.is_sign_positive() {
            (None, "INF_POS")
        } else {
            (None, "INF_NEG")
        }
    } else {
        (Some(value), "FINITE")
    }
}

/// Splits one **intermediate** value into Optuna's
/// `(value, intermediate_value_type)` RDB pair.
///
/// The intermediate table is richer than the objective table: it has a native
/// `NAN` variant, so a `NaN` intermediate is stored **losslessly** (unlike a
/// `NaN` objective, which has no representation — see [`value_and_type`]):
///
/// | value | `value` | `intermediate_value_type` |
/// |---|---|---|
/// | `NaN` | `NULL` | `NAN` |
/// | `+inf` | `NULL` | `INF_POS` |
/// | `-inf` | `NULL` | `INF_NEG` |
/// | anything finite | the number | `FINITE` |
///
/// Mirrors Optuna 5.0.0's
/// `TrialIntermediateValueModel.intermediate_value_to_stored_repr` (its `NAN`
/// variant is `4`), which maps `math.isnan(v)` → `(None, NAN)` and reads it back
/// as `float('nan')`.
pub(super) fn intermediate_value_and_type(value: f64) -> (Option<f64>, &'static str) {
    if value.is_nan() {
        (None, "NAN")
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            (None, "INF_POS")
        } else {
            (None, "INF_NEG")
        }
    } else {
        (Some(value), "FINITE")
    }
}

/// The real state label of a trial whose objective vector contains a `NaN`, or
/// `None` when the trial exports normally.
///
/// A `NaN` objective cannot be represented in Optuna's `trial_values` table (see
/// [`value_and_type`]); Optuna's own `tell` marks such a trial `FAIL` rather than
/// writing a value. This writer does the same — [`write_trials`](super::write_trials) exports the
/// trial as `FAIL` with no value row and records the degradation in
/// `atune:original_state` / `atune:objective_not_finite`. Only `Complete` and
/// `Pruned` trials have an objective vector, so the label is `"complete"` or
/// `"pruned"`.
pub(super) fn nan_objective_degrade(trial: &FrozenTrial) -> Option<&'static str> {
    let values = trial.objective_value()?;
    values
        .iter()
        .any(|value| value.is_nan())
        .then_some(match trial.state {
            TrialState::Pruned => "pruned",
            _ => "complete",
        })
}

/// Formats epoch millis as Optuna's RDB datetime, or `NULL` for `0`/absent.
///
/// Optuna's RDB uses a **space** separator (`YYYY-MM-DD HH:MM:SS.ffffff`) where
/// the journal uses `T`; the calendar math is reused from
/// [`millis_to_iso8601`] with the separator
/// swapped, so there is one datetime implementation. A `0` millis (absent under a
/// frozen test clock) becomes `NULL`, matching an unset Optuna datetime.
pub(super) fn rdb_datetime(millis: u64) -> Option<String> {
    if millis == 0 {
        None
    } else {
        Some(millis_to_iso8601(millis).replacen('T', " ", 1))
    }
}

/// A finished trial's `datetime_complete`, else `NULL`.
pub(super) fn complete_datetime(trial: &FrozenTrial) -> Option<String> {
    if trial.state.is_finished() {
        rdb_datetime(trial.finished_at_millis.unwrap_or(0))
    } else {
        None
    }
}

/// A `usize` position as the `i64` a 1-based RDB id column takes.
///
/// Positions (objective/direction/trial ordinals) are far below `i64::MAX`;
/// saturating rather than panicking keeps a pathologically large study from
/// aborting the export.
pub(super) fn index_to_i64(index: usize) -> i64 {
    i64::try_from(index).unwrap_or(i64::MAX)
}

/// A trial number as the `i64` sqlite stores. Trial numbering is bounded by
/// the number of trials in a realizable study.
pub(super) fn trial_number_to_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// An intermediate step as the `i64` `SQLite` and Optuna store, refusing values
/// that cannot be represented exactly.
pub(super) fn intermediate_step_to_i64(step: u64) -> Result<i64> {
    i64::try_from(step).map_err(|_| {
        Error::Storage(format!(
            "optuna rdb export: intermediate step {step} exceeds SQLite INTEGER range"
        ))
    })
}
