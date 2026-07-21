//! Column encodings — the exact places SQL's type system and atune's disagree.
//!
//! Three disagreements, each with one answer used everywhere:
//!
//! 1. **`u64` against a signed `INTEGER`.** `SQLite`'s integer is `i64`; atune's
//!    ids, ordinals, millisecond stamps and `step` are `u64`. They are stored
//!    with the **same bit pattern** ([`to_i64`]/[`to_u64`]), so the round trip
//!    is exact for every value including `u64::MAX`, and every value a real
//!    study produces (`< 2^63`) also reads as itself in a SQL prompt. The one
//!    place this matters for *comparison* rather than storage is the sync
//!    cursor, which is why [`seq_bound`] exists.
//! 2. **Floats that a `REAL` column cannot hold.** `SQLite`'s `REAL` is an
//!    IEEE-754 double and round-trips every finite value and both infinities
//!    bit-exactly — but it stores `NaN` as `NULL`, and (through the "store a
//!    whole float as an integer" space optimization) it loses the sign of
//!    `-0.0`. Both are *measured*, not assumed: `sqlite_real_holds_what_we_say`
//!    in the tests asserts exactly which values survive. So a float is written
//!    as a `REAL` **plus** a tag column, and the two values a `REAL` cannot
//!    carry travel as a tag with a `NULL` value ([`split_f64`]/[`join_f64`]).
//!    A `NaN`'s payload and sign are deliberately *not* kept — every `NaN`
//!    reads back as `f64::NAN`, exactly as the journal backend's `"NaN"` string
//!    does — so `NaN` is one tag rather than 2^52 of them.
//! 3. **Rust enums against text.** [`TrialState`] and [`Scope`] become short,
//!    stable, lower-case strings, so `WHERE state = 'complete'` is a query a
//!    person can write.

use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::ParamValue;
use atune_core::storage::Scope;
use atune_core::study::Direction;
use atune_core::trial::TrialState;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// The tag for a `NaN`: `SQLite` stores a bound `NaN` as `NULL`.
pub(super) const TAG_NAN: &str = "NaN";
/// The tag for a negative zero: `SQLite`'s REAL-as-integer space optimization
/// drops the sign bit, so `-0.0` would read back as `0.0`.
pub(super) const TAG_NEG_ZERO: &str = "-0";

/// Reinterprets a `u64` as the `i64` `SQLite` stores.
#[expect(
    clippy::cast_possible_wrap,
    reason = "deliberate: the bit pattern is the encoding, and to_u64 is its exact inverse"
)]
pub(super) const fn to_i64(value: u64) -> i64 {
    value as i64
}

/// Reinterprets a stored `i64` as the `u64` it encodes.
#[expect(
    clippy::cast_sign_loss,
    reason = "deliberate: the bit pattern is the encoding, and to_i64 is its exact inverse"
)]
pub(super) const fn to_u64(value: i64) -> u64 {
    value as u64
}

/// The `seq > ?` bound for a sync cursor.
///
/// Sequence numbers are allocated from zero and stored as ordinary positive
/// integers, so a cursor above `i64::MAX` is strictly beyond every row that
/// could exist. Bit-casting it would wrap to a negative bound and return the
/// **whole study** for a from-the-future cursor — the opposite of the contract
/// — so it saturates instead.
pub(super) fn seq_bound(cursor: u64) -> i64 {
    i64::try_from(cursor).unwrap_or(i64::MAX)
}

/// Splits an `f64` into the `(REAL, tag)` column pair that stores it.
pub(super) const fn split_f64(value: f64) -> (Option<f64>, Option<&'static str>) {
    if value.is_nan() {
        (None, Some(TAG_NAN))
    } else if value == 0.0 && value.is_sign_negative() {
        (None, Some(TAG_NEG_ZERO))
    } else {
        (Some(value), None)
    }
}

/// Rebuilds an `f64` from the `(REAL, tag)` column pair.
pub(super) fn join_f64(what: &str, value: Option<f64>, tag: Option<&str>) -> Result<f64> {
    match (value, tag) {
        (Some(value), None) => Ok(value),
        (None, Some(TAG_NAN)) => Ok(f64::NAN),
        (None, Some(TAG_NEG_ZERO)) => Ok(-0.0),
        (value, tag) => Err(Error::Storage(format!(
            "sqlite: {what} holds neither a value nor a known tag (value {value:?}, tag {tag:?})"
        ))),
    }
}

/// The stable text a [`Direction`] is stored as.
///
/// Spelled out rather than derived from `Debug`: this string lands in a column
/// a person queries, so a change to an unrelated derive must not be able to
/// rewrite it.
pub(super) const fn direction_text(direction: Direction) -> &'static str {
    match direction {
        Direction::Minimize => "minimize",
        Direction::Maximize => "maximize",
    }
}

/// The stable text a [`TrialState`] is stored as.
pub(super) const fn state_text(state: TrialState) -> &'static str {
    match state {
        TrialState::Waiting => "waiting",
        TrialState::Running => "running",
        TrialState::Paused => "paused",
        TrialState::Complete => "complete",
        TrialState::Pruned => "pruned",
        TrialState::Failed => "failed",
    }
}

/// Reads a [`TrialState`] back from its stored text.
pub(super) fn state_from_text(text: &str) -> Result<TrialState> {
    match text {
        "waiting" => Ok(TrialState::Waiting),
        "running" => Ok(TrialState::Running),
        "paused" => Ok(TrialState::Paused),
        "complete" => Ok(TrialState::Complete),
        "pruned" => Ok(TrialState::Pruned),
        "failed" => Ok(TrialState::Failed),
        other => Err(Error::Storage(format!(
            "sqlite: `{other}` is not a trial state this build knows"
        ))),
    }
}

/// The primary-key triple a [`Scope`] is stored under.
///
/// `Scope::Named(study, "")` and `Scope::Study(study)` are distinct keys
/// because the *kind* differs, so an empty name is a name like any other.
pub(super) fn scope_key(scope: &Scope) -> (&'static str, i64, &str) {
    match scope {
        Scope::Study(study) => ("study", to_i64(study.get()), ""),
        Scope::Sampler(study) => ("sampler", to_i64(study.get()), ""),
        Scope::Scheduler(study) => ("scheduler", to_i64(study.get()), ""),
        Scope::Trial(trial) => ("trial", to_i64(trial.get()), ""),
        Scope::Named(study, name) => ("named", to_i64(study.get()), name.as_str()),
    }
}

/// The columns a [`ParamValue`] occupies: `(kind, num, num_tag, int_value)`.
pub(super) const fn param_columns(
    value: &ParamValue,
) -> (&'static str, Option<f64>, Option<&'static str>, Option<i64>) {
    match value {
        ParamValue::F64(raw) => {
            let (num, tag) = split_f64(*raw);
            ("f64", num, tag, None)
        }
        ParamValue::I64(raw) => ("i64", None, None, Some(*raw)),
        ParamValue::Cat(index) => ("cat", None, None, Some(*index as i64)),
        ParamValue::Bool(flag) => ("bool", None, None, Some(*flag as i64)),
    }
}

/// Rebuilds a [`ParamValue`] from its columns.
pub(super) fn param_from_columns(
    name: &str,
    kind: &str,
    num: Option<f64>,
    num_tag: Option<&str>,
    int_value: Option<i64>,
) -> Result<ParamValue> {
    let integer = || {
        int_value.ok_or_else(|| {
            Error::Storage(format!(
                "sqlite: parameter `{name}` is a {kind} but its integer column is NULL"
            ))
        })
    };
    match kind {
        "f64" => Ok(ParamValue::F64(join_f64(
            &format!("parameter `{name}`"),
            num,
            num_tag,
        )?)),
        "i64" => Ok(ParamValue::I64(integer()?)),
        "cat" => {
            let raw = integer()?;
            let index = u32::try_from(raw).map_err(|_| {
                Error::Storage(format!(
                    "sqlite: parameter `{name}` holds {raw} as a categorical index"
                ))
            })?;
            Ok(ParamValue::Cat(index))
        }
        "bool" => Ok(ParamValue::Bool(integer()? != 0)),
        other => Err(Error::Storage(format!(
            "sqlite: parameter `{name}` has unknown kind `{other}`"
        ))),
    }
}

/// Serializes a value into the JSON a text column stores.
///
/// JSON is used for exactly three things — the study configuration, a
/// parameter's `Distribution`, and a `StateBlob`'s payload — all of which are
/// nested `serde` documents with no useful SQL shape. It is bit-exact for
/// floats: `serde_json` writes shortest-round-tripping text and the workspace
/// turns its `float_roundtrip` parser feature on (the journal bug).
pub(super) fn to_json<T: Serialize + ?Sized>(what: &str, value: &T) -> Result<String> {
    serde_json::to_string(value)
        .map_err(|err| Error::Storage(format!("sqlite: serializing {what}: {err}")))
}

/// Deserializes a value from the JSON a text column stores.
pub(super) fn from_json<T: DeserializeOwned>(what: &str, raw: &str) -> Result<T> {
    serde_json::from_str(raw)
        .map_err(|err| Error::Storage(format!("sqlite: deserializing {what}: {err}")))
}

/// Wraps a `rusqlite` failure as the crate's storage error.
pub(super) fn sql(what: &str, err: &rusqlite::Error) -> Error {
    Error::Storage(format!("sqlite: {what}: {err}"))
}

/// "This study does not exist."
pub(super) fn no_study(study: StudyId) -> Error {
    Error::NotFound(format!("{study}"))
}

/// "This trial does not exist."
pub(super) fn no_trial(trial: TrialId) -> Error {
    Error::NotFound(format!("{trial}"))
}

/// "A counter ran out of room."
pub(super) fn overflow(what: &str) -> Error {
    Error::Storage(format!("sqlite: {what} counter overflowed"))
}
