//! Public storage contracts and root-level API types.

use super::finite;
use super::import_batch::AtomicImportStorage;
use super::lifecycle::{ParamWrite, TrialLifecycleStorage};
use super::outbox::OutboxRecord;
use super::snapshot::{SnapshotConsistency, SnapshotRequest, StorageSnapshot};
use crate::attrs::UserAttrs;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
#[cfg(doc)]
use crate::space::Distribution;
use crate::study_data::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use core::fmt;
use core::fmt::{Display, Formatter};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// A position in a study's change log.
///
/// Opaque position passed to [`Storage::sync`] and compared with other cursors.
/// [`Cursor::BEGIN`] means nothing has been seen; a fresh
/// [`StudyView`](crate::study::StudyView) starts there, and syncing from it
/// returns the whole study.
///
/// ```
/// use atune_core::storage::Cursor;
///
/// assert_eq!(Cursor::default(), Cursor::BEGIN);
/// assert!(Cursor::new(1) > Cursor::BEGIN);
/// ```
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Cursor(pub u64);

impl Cursor {
    /// The beginning of time for a study: nothing has been observed yet.
    pub const BEGIN: Self = Self(0);

    /// Wraps a raw position.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// The raw position.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Display for Cursor {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "cursor@{}", self.0)
    }
}

/// One page of [`Storage::sync`] or [`Storage::sync_limited`].
///
/// The `more` flag distinguishes a full page from a truncated page. Deltas and
/// cursor alone do not tell the caller whether more changes remain.
#[derive(Debug, Clone, PartialEq)]
pub struct SyncPage {
    /// The page's deltas, ordered by sequence, one per changed trial.
    pub deltas: Vec<TrialDelta>,
    /// The cursor covering exactly [`deltas`](SyncPage::deltas).
    pub cursor: Cursor,
    /// Whether the bound cut the page short, so more changes are waiting at
    /// [`cursor`](SyncPage::cursor).
    pub more: bool,
}

/// What a [`StateBlob`] belongs to.
///
/// Identifies the owner of a state blob without relying on key prefixes.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Scope {
    /// User-facing state attached to the study.
    Study(StudyId),
    /// The study's sampler state (TPE's history summaries, CMA-ES's
    /// covariance, …).
    Sampler(StudyId),
    /// The study's scheduler state (ASHA rung tables, PBT populations, …).
    Scheduler(StudyId),
    /// State attached to a single trial (checkpoint references, artifacts).
    Trial(TrialId),
    /// A caller-named slot inside a study.
    Named(StudyId, String),
}

/// A typed, versioned piece of state persisted through storage.
///
/// The serializable payload carries a `kind` and `version`, allowing readers
/// to reject incompatible state instead of deserializing it as another schema.
///
/// ```
/// use atune_core::storage::StateBlob;
/// use serde::{Deserialize, Serialize};
///
/// #[derive(Debug, PartialEq, Serialize, Deserialize)]
/// struct RungTable { rungs: Vec<u64> }
///
/// let blob = StateBlob::encode("asha", 1, &RungTable { rungs: vec![1, 3, 9] }).unwrap();
/// assert!(blob.is("asha", 1));
/// assert_eq!(blob.decode::<RungTable>().unwrap().rungs, vec![1, 3, 9]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateBlob {
    /// What produced the blob (`"tpe"`, `"asha"`, …). Namespaces the payload
    /// inside a [`Scope`].
    pub kind: String,
    /// The payload's schema version, owned by whoever wrote it.
    pub version: u32,
    /// The payload.
    pub data: serde_json::Value,
}

impl StateBlob {
    /// Wraps an already-serialized payload.
    #[must_use]
    pub fn new(kind: impl Into<String>, version: u32, data: serde_json::Value) -> Self {
        Self {
            kind: kind.into(),
            version,
            data,
        }
    }

    /// Serializes `value` into a blob.
    ///
    /// Finite values encode exactly as [`serde_json::to_value`] does. Encoding
    /// rejects non-finite floats, which JSON cannot represent: `serde_json`
    /// writes them as `null`, which [`decode`](StateBlob::decode) rejects.
    /// Encode a `NaN` or `±inf` field as a string, as `SafeF64` does for
    /// replicate results.
    ///
    /// ```
    /// use atune_core::error::Error;
    /// use atune_core::storage::StateBlob;
    ///
    /// let refused = StateBlob::encode("curve", 1, &vec![(1_u64, 0.5), (2, f64::NAN)]);
    /// assert!(matches!(
    ///     refused,
    ///     Err(Error::Storage(message)) if message.contains("non-finite float at /1/1")
    /// ));
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the value holds a non-finite float, naming the
    /// first one's location as an RFC 6901 JSON Pointer (`(root)` for the value
    /// itself), or if it cannot otherwise be serialized. The check serializes
    /// `value` before encoding it, so its `Serialize` implementation must emit
    /// the same floats on both calls.
    pub fn encode<T>(kind: impl Into<String>, version: u32, value: &T) -> Result<Self>
    where
        T: Serialize + ?Sized,
    {
        let kind: String = kind.into();
        if let Some(pointer) = finite::first_non_finite(value) {
            let at = if pointer.is_empty() {
                "(root)"
            } else {
                pointer.as_str()
            };
            return Err(Error::Storage(format!(
                "state serialization ({kind}, v{version}): non-finite float at {at}; persist it \
                 through SafeF64"
            )));
        }
        let data = serde_json::to_value(value)
            .map_err(|err| Error::Storage(format!("state serialization: {err}")))?;
        Ok(Self::new(kind, version, data))
    }

    /// Deserializes the payload.
    ///
    /// Check [`is`](StateBlob::is) first; a blob from another producer may fail
    /// to decode.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the payload does
    /// not match `T`.
    pub fn decode<T>(&self) -> Result<T>
    where
        T: DeserializeOwned,
    {
        serde_json::from_value(self.data.clone()).map_err(|err| {
            Error::Storage(format!(
                "state deserialization ({}, v{}): {err}",
                self.kind, self.version
            ))
        })
    }

    /// `true` if the blob was written by `kind` at `version`.
    #[must_use]
    pub fn is(&self, kind: &str, version: u32) -> bool {
        self.kind == kind && self.version == version
    }

    /// Rejects restoring this blob into a reader that expects `kind` at
    /// `version`.
    ///
    /// Fallible form of [`is`](StateBlob::is) for restore paths. Rejects blobs
    /// from another producer or an unsupported schema version.
    /// `what` names the state being restored (`"sampler state"`,
    /// `"scheduler state"`, …) and becomes the error's `param`.
    ///
    /// ```
    /// use atune_core::error::Error;
    /// use atune_core::storage::StateBlob;
    ///
    /// let blob = StateBlob::new("asha", 1, serde_json::json!({}));
    /// blob.ensure_schema("asha", 1, "scheduler state")
    ///     .expect("matching state schema is valid");
    /// assert!(matches!(
    ///     blob.ensure_schema("asha", 2, "scheduler state"),
    ///     Err(Error::Incompatible { param, .. }) if param == "scheduler state"
    /// ));
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] naming
    /// `what` if the blob has another kind or schema version.
    pub fn ensure_schema(&self, kind: &str, version: u32, what: &str) -> Result<()> {
        if self.is(kind, version) {
            return Ok(());
        }
        Err(Error::Incompatible {
            param: what.to_owned(),
            reason: format!(
                "cannot restore `{}` v{} (expected `{kind}` v{version})",
                self.kind, self.version
            ),
        })
    }

    /// Rejects replacing this blob with a different kind or schema version.
    ///
    /// Lifecycle backends call this under their owner or transaction fence.
    /// Typed writers may replace the payload only when its schema is compatible.
    ///
    /// # Errors
    ///
    /// [`Error::Incompatible`] if the
    /// replacement has a different kind or schema version.
    pub fn ensure_schema_compatible(&self, replacement: &Self) -> Result<()> {
        if self.is(&replacement.kind, replacement.version) {
            return Ok(());
        }
        Err(Error::Incompatible {
            param: format!("state `{}`", replacement.kind),
            reason: format!(
                "existing state is `{}` v{}; replacement is `{}` v{}",
                self.kind, self.version, replacement.kind, replacement.version
            ),
        })
    }
}

/// The stable identity data exposed by the optional study catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudySummary {
    /// The storage identity of the study.
    pub id: StudyId,
    /// The caller-supplied study name.
    pub name: String,
}

impl StudySummary {
    /// Creates a summary for a study identity and name.
    #[must_use]
    pub fn new(id: StudyId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
        }
    }

    /// The summarized study's storage identity.
    #[must_use]
    pub const fn study_id(&self) -> StudyId {
        self.id
    }

    /// The summarized study's storage identity.
    #[must_use]
    pub const fn id(&self) -> StudyId {
        self.id
    }

    /// The summarized study's exact name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// The result of an atomic [`StudyCatalog::create_if_empty`] operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudyCreateOutcome {
    /// The caller created the only study in an empty catalog.
    Created(StudyId),
    /// The catalog already contained at least one study and was unchanged.
    Occupied,
}

/// The result of resolving a study name through [`StudyCatalog::find_by_name`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudyLoadOutcome {
    /// Exactly one study had the requested name.
    Loaded(StudyId),
    /// No study had the requested name.
    NotFound,
    /// More than one study had the requested name; no identity was selected.
    Conflict,
}

/// Optional storage capability for stable study identity queries.
///
/// Separate from [`Storage`], this capability is available only when a backend
/// can provide catalog operations as a coherent identity boundary. Obtain it
/// through [`Storage::study_catalog`]; treat `None` as unsupported rather than
/// guessing numeric study IDs.
pub trait StudyCatalog: Send + Sync {
    /// Atomically creates `cfg` only when the catalog has no studies.
    ///
    /// The empty check and insertion are one operation. `Occupied` leaves the
    /// catalog unchanged, including the candidate configuration. Backend
    /// failures remain `Err`; they are never represented as an outcome.
    ///
    /// # Errors
    ///
    /// Returns a backend-specific error if the catalog cannot inspect or
    /// create the study.
    fn create_if_empty(&self, cfg: StudyConfig) -> Result<StudyCreateOutcome>;

    /// Lists study identities in deterministic ascending [`StudyId`] order.
    ///
    /// # Errors
    ///
    /// Returns a backend-specific error if the catalog cannot be read.
    fn list_studies(&self) -> Result<Vec<StudySummary>>;

    /// Resolves an exact name without selecting arbitrarily among duplicates.
    ///
    /// `NotFound` and `Conflict` are normal typed outcomes. Backend failures
    /// remain `Err`.
    ///
    /// # Errors
    ///
    /// Returns a backend-specific error if the catalog cannot be read.
    fn find_by_name(&self, name: &str) -> Result<StudyLoadOutcome>;

    /// Short alias for [`list_studies`](Self::list_studies).
    ///
    /// # Errors
    ///
    /// Returns the error from [`list_studies`](Self::list_studies).
    fn list(&self) -> Result<Vec<StudySummary>> {
        self.list_studies()
    }
}

/// Persistence interface shared by a study and its workers.
///
/// The trait is object-safe and requires `Send + Sync`. Implementations must
/// uphold each method's invariants; the conformance suite checks them.
pub trait Storage: Send + Sync {
    /// Local files that an exporter must never replace, including fixed sidecars.
    ///
    /// `None` means provenance is unknown; callers must not infer that replacing
    /// an existing output is safe. `Some(Vec::new())` explicitly identifies a
    /// backend with no local backing files. Paths must be absolute and captured
    /// at opening, not resolved against a later working directory. This
    /// additive capability performs no filesystem operations in the model layer.
    fn backing_paths(&self) -> Option<Vec<PathBuf>> {
        None
    }

    /// Creates a study and returns its identity.
    ///
    /// # Invariants
    ///
    /// - Every study gets a **distinct** [`StudyId`], regardless of name.
    ///   Names need not be unique; a backend may accept or reject duplicates.
    /// - The configuration is stored verbatim. Its seed, directions, declared
    ///   space, resource unit and metric names come back from
    ///   [`study_config`](Storage::study_config) unchanged, allowing another
    ///   process to reproduce the sampling.
    /// - A study's [`StudyConfig`] is immutable after this call. Readers may
    ///   pair [`study_config`](Storage::study_config) with a later snapshot.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if the backend enforces unique names and one already
    /// exists; [`Error::InvalidSpace`] if [`StudyConfig`] is invalid.
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId>;

    /// Reads a study's configuration back.
    ///
    /// Returns the stored configuration, including its seed. It is immutable
    /// after [`create_study`](Storage::create_study), so a
    /// [`StudyReader`](crate::study::StudyReader) may retain it while refreshing
    /// its observation.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does
    /// not exist.
    fn study_config(&self, study: StudyId) -> Result<StudyConfig>;

    /// Returns all user-owned JSON metadata attached to a study.
    ///
    /// Old studies read as an empty map. Implementations must return a complete
    /// snapshot whose keys are deterministic and must never synthesize entries
    /// in the reserved `atune:` namespace.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] if the study
    /// does not exist, or a backend-specific error if the metadata cannot be
    /// read. The default implementation returns
    /// [`Error::Unsupported`].
    fn study_user_attrs(&self, _study: StudyId) -> Result<UserAttrs> {
        Err(Error::Unsupported(
            "study user attributes are not implemented by this storage".into(),
        ))
    }

    /// Inserts or replaces one study user attribute.
    ///
    /// The entire `atune:` prefix is reserved. Reusing a normal key replaces
    /// its previous JSON value atomically.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] if the study
    /// does not exist, [`Error::Conflict`] for
    /// a reserved key, or a backend-specific error if the value cannot be
    /// stored. The default implementation returns
    /// [`Error::Unsupported`].
    fn set_study_user_attr(
        &self,
        _study: StudyId,
        _key: &str,
        _value: serde_json::Value,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "study user attributes are not implemented by this storage".into(),
        ))
    }

    /// Creates a trial, optionally pre-loaded from a template.
    ///
    /// # Invariants
    ///
    /// - The returned [`TrialNumber`](crate::id::TrialNumber) is **contiguous
    ///   within the study**: the *n*-th successful call returns *n - 1*.
    /// - Numbering is **race-safe**: concurrent callers never receive the same
    ///   number and never leave a gap. This is what makes [seed
    ///   derivation](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
    ///   sound under parallelism.
    /// - Numbering is **per study**: two studies both start at 0 and never
    ///   interleave. [`TrialId`]s, by contrast, are distinct storage-wide.
    /// - The trial starts in [`TrialState::Waiting`].
    /// - Every parameter of [`TrialTemplate::new_with_fixed_params`] appears in
    ///   the created trial's
    ///   [`params`](FrozenTrial::params) with exactly the value written, and
    ///   [`TrialTemplate::parent`] is persisted to
    ///   [`FrozenTrial::parent`]. A template carries no distributions because
    ///   they are unknown until sampling. The `distributions` map stays empty,
    ///   and the
    ///   fixed parameters are checked for compatibility when a
    ///   [`write_params`](Storage::write_params) supplies them.
    /// - `None` and an empty template are equivalent, and neither is an error.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does not exist; a backend-specific
    /// [`Error::Storage`] otherwise. The `parent` reference is recorded as
    /// supplied. Storage does not resolve or validate it.
    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord>;

    /// Atomically moves a trial from `from` to `to`.
    ///
    /// # Invariants
    ///
    /// - Returns `Ok(true)` if the trial was in `from` and is now in `to`.
    /// - Returns `Ok(false)` when the trial is no longer in `from`. This is a
    ///   lost race; use errors for faults.
    /// - Check the current state before validating the transition. A stale
    ///   `from` returns `Ok(false)`, including when `from -> to` is illegal.
    ///   Return `Error::Conflict` only when `from` is current and `to` is
    ///   illegal.
    /// - Rejects transitions out of a finished state: finished trials are
    ///   immutable. A caller racing a worker that has already finished the
    ///   trial therefore sees `Ok(false)`, not an error.
    /// - Legality is exactly [`TrialState::can_transition_to`], including that
    ///   a self-transition is never legal.
    /// - Under concurrency **exactly one** caller wins; the losers get
    ///   `Ok(false)` and the trial ends in the winner's target state.
    /// - A rejected or lost call leaves the trial untouched.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the trial does
    /// not exist; [`Error::Conflict`] if `from`
    /// is the trial's current state but `from -> to` is not a legal transition;
    /// [`Error::Storage`] on a backend fault.
    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool>;

    /// Records sampled parameters together with the distributions they came
    /// from.
    ///
    /// Writes a trial's parameters in one batch, including parameters from a
    /// relative-sampling step.
    ///
    /// # Invariants
    ///
    /// - A batch is **all-or-nothing**. One rejected entry rejects the whole
    ///   batch, including earlier entries. After a failure the
    ///   trial's `params` and `distributions` are exactly what they were.
    /// - An accepted batch writes **every** entry together with the
    ///   distribution it came from, onto that trial.
    /// - Compatibility is **study-wide**: a parameter *name* keeps the
    ///   distribution kind, log flag and categorical choice set it was first
    ///   recorded with, across trials. Writing an incompatible one fails with
    ///   [`Error::Incompatible`] naming the
    ///   offending parameter (see [`Distribution::is_compatible_with`]).
    ///   Numeric bound changes are allowed: a define-by-run space may widen or
    ///   narrow between trials. The distribution used is recorded on
    ///   the trial that used it. The rule applies within each study.
    /// - Writing to a finished trial fails with
    ///   [`Error::Conflict`].
    /// - An **empty batch is accepted**.
    ///
    /// # Errors
    ///
    /// As above, plus [`Error::NotFound`]. The reference backend also returns
    /// [`Error::InvalidSpace`] for a malformed distribution and
    /// [`Error::OutOfRange`] for a value its
    /// own distribution does not [`contain`](Distribution::contains).
    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()>;

    /// Appends an intermediate report.
    ///
    /// `step` uses the study's declared
    /// [`ResourceUnit`](crate::study::ResourceUnit); `values` supports multiple
    /// objectives.
    ///
    /// # Invariants
    ///
    /// - Reports are retained in acceptance order. A new step is appended even
    ///   when its number is lower than a step already recorded.
    /// - Reports are **keyed by step**. Re-reporting a step replaces its values
    ///   in place and leaves its position unchanged. Thus
    ///   [`FrozenTrial::last_intermediate`] returns the last distinct step
    ///   appended, which may not be the highest step number.
    /// - `values` is stored **verbatim**, however many there are and whether or
    ///   not they are finite: a `NaN` report is a real observation about a
    ///   diverging run, not something to reject or round. An empty `values` is
    ///   accepted.
    /// - Reporting to a finished trial fails with
    ///   [`Error::Conflict`].
    ///
    /// # Errors
    ///
    /// As above, plus [`Error::NotFound`].
    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()>;

    /// Records a trial's final objective values.
    ///
    /// # Invariants
    ///
    /// - The number of values must match the study's direction count exactly;
    ///   too few (including none) and too many are both **rejected with an
    ///   error**. The reference backend uses
    ///   [`Error::Conflict`]; the conformance
    ///   suite requires only that it is an error.
    /// - Accepted values are stored **verbatim**, non-finite ones included.
    /// - The recorded values take precedence over the last intermediate when a
    ///   trial is pruned (see [`FrozenTrial::objective_value`]).
    /// - Setting values on a finished trial fails with `Error::Conflict`; the
    ///   caller transitions the state *after* the values are durable, so a
    ///   trial that reaches `Complete` already carries them.
    ///
    /// # Errors
    ///
    /// As above, plus [`Error::NotFound`].
    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()>;

    /// Records why a trial failed.
    ///
    /// Write the message before transitioning to [`TrialState::Failed`], since
    /// finished trials are immutable. Failed trials retain their records,
    /// parameters and error text even though samplers ignore them ([the states a trial
    /// moves through](https://andrejorsula.github.io/atune/latest/concepts/study-and-trial/)).
    ///
    /// # Invariants
    ///
    /// - The message survives **verbatim** into [`FrozenTrial::error`], and is
    ///   visible through both [`get_trial`](Storage::get_trial) and
    ///   [`sync`](Storage::sync).
    /// - A later call **replaces** the message.
    /// - It marks the trial changed for the next [`sync`](Storage::sync).
    /// - Recording an error on a finished trial fails with [`Error::Conflict`].
    ///
    /// # Errors
    ///
    /// As above, plus [`Error::NotFound`].
    fn set_error(&self, trial: TrialId, message: &str) -> Result<()>;

    /// Records that the trial's owner is still alive at `now_millis`.
    ///
    /// Stores the caller-supplied timestamp. This method does not set a timeout
    /// or trigger failover. The shared [`fail_over_stale`](crate::storage::fail_over_stale)
    /// helper uses repeated lease observations measured by the sweeper's local
    /// monotonic clock; it does not compare this timestamp with that clock.
    ///
    /// # Invariants
    ///
    /// - The caller's timestamp is stored verbatim. Any `u64` is a legal stamp,
    ///   including `0` and `u64::MAX`.
    /// - A trial has no heartbeat until one is recorded.
    /// - Legal in every non-terminal state (`Waiting`, `Running`, `Paused`).
    /// - Beating a finished trial fails with
    ///   [`Error::Conflict`]: a heartbeat is a
    ///   write like any other, and finished trials are immutable.
    ///
    /// # Errors
    ///
    /// As above, plus [`Error::NotFound`] if the
    /// trial does not exist.
    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()>;

    /// Inserts or replaces one user-owned JSON attribute on an unfinished
    /// trial and marks that trial changed for [`sync`](Storage::sync).
    ///
    /// Lifecycle-managed trials must use the fenced mutation exposed by
    /// [`TrialLifecycleStorage`]. The `atune:` prefix is reserved.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] if the trial
    /// does not exist, [`Error::Conflict`] for
    /// a reserved key or a finished trial, or a backend-specific error if the
    /// value cannot be stored. The default implementation returns
    /// [`Error::Unsupported`].
    fn set_trial_user_attr(
        &self,
        _trial: TrialId,
        _key: &str,
        _value: serde_json::Value,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "trial user attributes are not implemented by this storage".into(),
        ))
    }

    /// Writes the state blob of `scope`, replacing any previous one.
    ///
    /// # Invariants
    ///
    /// - It **replaces**: it does not append or merge, and the blob's `kind`
    ///   and `version` are part of what is replaced.
    /// - [`Scope`]s are **independent keys**. Writing one must not disturb any
    ///   other, including a sibling scope of the same study and a
    ///   [`Scope::Named`] slot whose name is empty or absurdly long.
    /// - A state write is not a trial change, so it produces **no delta** and
    ///   does not advance the study's [`Cursor`].
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the scope's owner
    /// does not exist; [`Error::Storage`] on a
    /// backend fault.
    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()>;

    /// Reads the state blob of `scope`, if one was ever written.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] on a backend fault. A
    /// missing blob is `Ok(None)`, not an error.
    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>>;

    /// Reads trial deltas, requested side state, and optional finalization
    /// records for one observation.
    ///
    /// The default implementation returns [`SnapshotConsistency::BestEffort`]:
    /// for each pass it makes one
    /// [`sync`](Self::sync) trial-list read, one [`get_state`](Self::get_state)
    /// call per concrete scope, and, when the request includes an outbox and
    /// the lifecycle capability is present, finite
    /// [`TrialLifecycleStorage::list_outbox_page`] pages followed by one
    /// [`get_trial`](Self::get_trial) call per listed record. If the page
    /// capability is unsupported or a record exceeds its finite page budget,
    /// the source-compatible [`TrialLifecycleStorage::list_outbox`] fallback
    /// is used. The full snapshot remains potentially unbounded and retains
    /// [`SnapshotConsistency::BestEffort`]. Concrete scopes are the explicit
    /// scopes plus the per-returned-trial selectors; named prefixes cannot be
    /// enumerated by this fallback. This keeps third-party storage
    /// implementations source-compatible, but concurrent writes can appear
    /// between those calls. Built-in backends override this method and perform
    /// every component under one lock or transaction.
    ///
    /// [`crate::study::StudySnapshot`] may make one second fallback pass when
    /// returned trial parameters reveal policy names absent from the immutable
    /// study configuration. It never repeats policy discovery indefinitely;
    /// both passes retain the [`SnapshotConsistency::BestEffort`] marker. A
    /// state-only write does not advance [`Cursor`], so a second cursor read
    /// cannot upgrade this result into an atomic claim.
    ///
    /// # Errors
    ///
    /// Any trial, state, or outbox read error from the backend.
    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let SyncPage { deltas, cursor, .. } = self.sync(request.study(), request.cursor())?;
        let mut states = BTreeMap::new();
        for scope in request.concrete_scopes(&deltas) {
            if let Some(blob) = self.get_state(&scope)? {
                states.insert(scope, blob);
            }
        }

        let outboxes = read_snapshot_outboxes(self, request)?;

        Ok(StorageSnapshot::new(
            deltas,
            cursor,
            states,
            outboxes,
            SnapshotConsistency::BestEffort,
        ))
    }

    /// Returns the backend's atomic trial-lifecycle capability, if available.
    ///
    /// This default keeps existing storage implementations source-compatible.
    /// A caller requiring ownership-safe lifecycle operations must treat
    /// `None` as [`Error::Unsupported`], not
    /// reconstruct the operations from the raw CRUD methods.
    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        None
    }

    /// Returns the backend's whole-import atomic-publication capability, if
    /// available.
    ///
    /// Import callers must treat `None` as [`Error::Unsupported`], not emulate
    /// atomic publication with ordinary CRUD calls.
    fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
        None
    }

    /// Returns the backend's study-catalog capability, if available.
    ///
    /// Callers must treat `None` as [`Error::Unsupported`], not emulate lookup
    /// by probing guessed [`StudyId`] values.
    fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
        None
    }

    /// Returns everything that happened in `study` after `cursor`.
    ///
    /// # Invariants
    ///
    /// - The returned deltas are **strictly after** `cursor`, in strictly
    ///   increasing sequence order, and the returned cursor **covers** the last
    ///   of them.
    /// - The returned cursor is **monotone**: never smaller than `cursor`, and
    ///   equal to it exactly when there is nothing new. A repeated sync at the
    ///   head is therefore empty and idempotent.
    /// - A cursor **from the future** is tolerated: no deltas, no error, and
    ///   still no backwards cursor.
    /// - Passing [`Cursor::BEGIN`] returns the whole study, and folding the
    ///   increments reproduces that full re-read exactly.
    /// - Every delta belongs to the study that was synced: one study's `sync`
    ///   never leaks another's trials, and the sequence numbers are per study.
    /// - The result contains **one latest complete snapshot per trial changed**
    ///   after `cursor`. Several mutations to one trial before a reader syncs
    ///   are deliberately coalesced; this is a latest-state feed, not mutation
    ///   history. A trial's delta sequence is the position of its latest
    ///   included mutation, so gaps between returned sequence numbers are
    ///   expected.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does
    /// not exist.
    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage>;

    /// The study's current head: exactly the cursor a full
    /// [`sync`](Storage::sync) from [`Cursor::BEGIN`] would return, without
    /// reading any trial.
    ///
    /// The default reads the whole feed. Backends that keep a study head should
    /// override it to avoid reading trials; paged readers can pin this cursor as
    /// their read epoch and call [`sync_limited`](Storage::sync_limited).
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does
    /// not exist.
    fn sync_head(&self, study: StudyId) -> Result<Cursor> {
        self.sync(study, Cursor::BEGIN).map(|page| page.cursor)
    }

    /// [`sync`](Storage::sync), bounded to at most `max_trials` deltas.
    ///
    /// Backends that can stop reading early should override this. The default
    /// reads the full feed, then bounds only the returned page.
    ///
    /// # Invariants
    ///
    /// - Every [`sync`](Storage::sync) invariant still holds for the page: the
    ///   deltas are strictly after `cursor`, in increasing sequence order, one
    ///   latest complete snapshot per included trial, and
    ///   [`SyncPage::cursor`] is monotone.
    /// - `max_trials == 0` means *no bound* and is exactly
    ///   [`sync`](Storage::sync).
    /// - [`SyncPage::more`] is `true` only when the bound truncated the page.
    ///   When it is `false` the page equals a full [`sync`](Storage::sync)
    ///   from the same cursor.
    /// - Paging to exhaustion from [`Cursor::BEGIN`] folds to exactly what one
    ///   unbounded [`sync`](Storage::sync) returns: the cursor of a truncated
    ///   page covers its last delta and no more, so the next page resumes at
    ///   the first delta left out.
    /// - A page never splits deltas with the same sequence number. If a tie
    ///   straddles the bound, the page ends before it; if the tie alone exceeds
    ///   the bound, it is returned whole and the page may exceed `max_trials`.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does
    /// not exist.
    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        let SyncPage {
            mut deltas,
            cursor: next,
            ..
        } = self.sync(study, cursor)?;
        if max_trials == 0 || deltas.len() <= max_trials {
            return Ok(SyncPage {
                deltas,
                cursor: next,
                more: false,
            });
        }
        // Never split a same-sequence tie at the bound: end the page before
        // it, or, when the tie fills the page alone, keep all of it.
        let mut end = max_trials;
        let last = deltas[end - 1].seq;
        if deltas[end].seq == last {
            end = match deltas[..end].iter().rposition(|delta| delta.seq != last) {
                Some(before) => before + 1,
                None => deltas
                    .iter()
                    .position(|delta| delta.seq != last)
                    .unwrap_or(deltas.len()),
            };
        }
        if end == deltas.len() {
            return Ok(SyncPage {
                deltas,
                cursor: next,
                more: false,
            });
        }
        deltas.truncate(end);
        // Cover exactly the deltas handed out: the caller's next page must
        // start at the first one left behind.
        let page = deltas.last().map_or(cursor, |delta| Cursor::new(delta.seq));
        Ok(SyncPage {
            deltas,
            cursor: page,
            more: true,
        })
    }

    /// Reads one trial's snapshot.
    ///
    /// # Invariants
    ///
    /// - The snapshot agrees with the [`TrialRecord`] the trial was created
    ///   with about identity, ordinal and initial state, and reflects every
    ///   write that has been accepted for it since.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the trial does
    /// not exist.
    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial>;
}

fn read_snapshot_outboxes<S: Storage + ?Sized>(
    storage: &S,
    request: &SnapshotRequest,
) -> Result<Vec<OutboxRecord>> {
    let mut outboxes = Vec::new();
    if request.includes_outbox()
        && let Some(lifecycle) = storage.trial_lifecycle()
    {
        match super::snapshot::read_outbox_pages(storage, lifecycle, request.study()) {
            Ok(page_outboxes) => outboxes = page_outboxes,
            Err(Error::Unsupported(_) | Error::ResourceLimit { .. }) => {
                // A full snapshot is an explicitly unbounded public
                // result. Preserve the old source-compatible behavior
                // when a backend has no page capability or one record is
                // larger than the finite page budget.
                for record in lifecycle.list_outbox()? {
                    if storage.get_trial(record.key.trial_id())?.study == request.study() {
                        outboxes.push(record);
                    }
                }
                outboxes.sort_unstable_by_key(|record| record.key);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(outboxes)
}

#[cfg(test)]
mod tests {
    use super::{Cursor, Scope, SnapshotRequest, StateBlob, Storage};
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId, TrialNumber, WorkerId};
    use crate::storage::{
        AbandonRequest, ClaimRequest, FailStaleRequest, FencedMutationRequest, FinalizationIntent,
        LeaseObservation, OutboxKey, OutboxPhase, OutboxRecord, ParamWrite, RenewRequest,
        ReservationOutcome, ReserveAndCreateRequest, TerminalOutcome, TerminalRequest,
        TrialLifecycleStorage, TrialOwnerToken,
    };
    use crate::study_data::StudyConfig;
    use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    /// The trait must stay object-safe: the study holds `Arc<dyn Storage>`.
    #[expect(dead_code, reason = "compile-time assertion only")]
    fn assert_object_safe(storage: &dyn Storage) -> &dyn Storage {
        storage
    }

    fn fixture_unavailable<T>() -> Result<T> {
        Err(Error::Unsupported("outbox snapshot fixture".into()))
    }

    struct OutboxFixture {
        records: Vec<OutboxRecord>,
    }

    impl TrialLifecycleStorage for OutboxFixture {
        fn reserve_and_create_if_budget(
            &self,
            _request: ReserveAndCreateRequest,
        ) -> Result<ReservationOutcome> {
            fixture_unavailable()
        }

        fn abandon(&self, _request: AbandonRequest) -> Result<bool> {
            fixture_unavailable()
        }

        fn observe(&self, _trial: TrialId) -> Result<LeaseObservation> {
            fixture_unavailable()
        }

        fn claim(&self, _request: ClaimRequest) -> Result<TrialOwnerToken> {
            fixture_unavailable()
        }

        fn renew(&self, _request: RenewRequest) -> Result<LeaseObservation> {
            fixture_unavailable()
        }

        fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
            fixture_unavailable()
        }

        fn fenced_mutate(&self, _request: FencedMutationRequest) -> Result<()> {
            fixture_unavailable()
        }

        fn terminal(&self, _request: TerminalRequest) -> Result<()> {
            fixture_unavailable()
        }

        fn list_outbox(&self) -> Result<Vec<OutboxRecord>> {
            Ok(self.records.clone())
        }
    }

    struct SnapshotFixture {
        lifecycle: OutboxFixture,
        trials: BTreeMap<TrialId, FrozenTrial>,
    }

    impl Storage for SnapshotFixture {
        fn create_study(&self, _cfg: StudyConfig) -> Result<StudyId> {
            fixture_unavailable()
        }

        fn study_config(&self, _study: StudyId) -> Result<StudyConfig> {
            fixture_unavailable()
        }

        fn create_trial(
            &self,
            _study: StudyId,
            _template: Option<TrialTemplate>,
        ) -> Result<TrialRecord> {
            fixture_unavailable()
        }

        fn try_transition(
            &self,
            _trial: TrialId,
            _from: TrialState,
            _to: TrialState,
        ) -> Result<bool> {
            fixture_unavailable()
        }

        fn write_params(&self, _trial: TrialId, _batch: &[ParamWrite]) -> Result<()> {
            fixture_unavailable()
        }

        fn report(&self, _trial: TrialId, _step: u64, _values: &[f64]) -> Result<()> {
            fixture_unavailable()
        }

        fn set_values(&self, _trial: TrialId, _values: &[f64]) -> Result<()> {
            fixture_unavailable()
        }

        fn set_error(&self, _trial: TrialId, _message: &str) -> Result<()> {
            fixture_unavailable()
        }

        fn heartbeat(&self, _trial: TrialId, _now_millis: u64) -> Result<()> {
            fixture_unavailable()
        }

        fn put_state(&self, _scope: Scope, _blob: StateBlob) -> Result<()> {
            fixture_unavailable()
        }

        fn get_state(&self, _scope: &Scope) -> Result<Option<StateBlob>> {
            fixture_unavailable()
        }

        fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
            Some(&self.lifecycle)
        }

        fn sync(&self, _study: StudyId, _cursor: Cursor) -> Result<super::SyncPage> {
            fixture_unavailable()
        }

        fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
            self.trials
                .get(&trial)
                .cloned()
                .ok_or_else(|| Error::Storage("fixture trial not found".into()))
        }
    }

    #[test]
    fn unpaged_snapshot_outbox_fallback_filters_foreign_studies() {
        let study = StudyId::new(7);
        let foreign_study = StudyId::new(8);
        let included_trial = TrialId::new(11);
        let excluded_trial = TrialId::new(12);
        let record = |trial| OutboxRecord {
            key: OutboxKey::new(trial, WorkerId::new(13), 1),
            terminal: TerminalOutcome::Complete(vec![1.0]),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::default(),
            completed_effects: Vec::new(),
        };
        let storage = SnapshotFixture {
            lifecycle: OutboxFixture {
                records: vec![record(included_trial), record(excluded_trial)],
            },
            trials: BTreeMap::from([
                (
                    included_trial,
                    FrozenTrial::new(included_trial, TrialNumber::new(0), study, 0),
                ),
                (
                    excluded_trial,
                    FrozenTrial::new(excluded_trial, TrialNumber::new(0), foreign_study, 0),
                ),
            ]),
        };

        let outboxes =
            super::read_snapshot_outboxes(&storage, &SnapshotRequest::new(study).with_outbox())
                .unwrap();

        assert_eq!(outboxes, vec![record(included_trial)]);
    }

    #[test]
    fn cursor_begins_at_zero_and_orders() {
        assert_eq!(Cursor::BEGIN.get(), 0);
        assert_eq!(Cursor::default(), Cursor::BEGIN);
        assert!(Cursor::new(1) > Cursor::BEGIN);
        assert!(Cursor::new(2) > Cursor::new(1));
        assert_eq!(Cursor::new(3).to_string(), "cursor@3");
        let json = serde_json::to_string(&Cursor::new(5)).unwrap();
        assert_eq!(json, "5");
        assert_eq!(
            serde_json::from_str::<Cursor>(&json).unwrap(),
            Cursor::new(5)
        );
    }

    #[test]
    fn scopes_are_distinct_keys() {
        let study = StudyId::new(1);
        assert_ne!(Scope::Study(study), Scope::Sampler(study));
        assert_ne!(Scope::Sampler(study), Scope::Scheduler(study));
        assert_ne!(
            Scope::Named(study, "a".into()),
            Scope::Named(study, "b".into())
        );
        assert_ne!(Scope::Trial(TrialId::new(1)), Scope::Trial(TrialId::new(2)));
    }

    #[test]
    fn snapshot_request_expands_trial_state_scopes_deterministically() {
        let study = StudyId::new(7);
        let trial = TrialId::new(11);
        let request = SnapshotRequest::new(study)
            .with_scope(Scope::Sampler(study))
            .with_trial_state_kind("atune.fan")
            .with_trial_state_kind("atune.constraints")
            .with_trial_scopes();
        let scopes: Vec<Scope> = request
            .concrete_scopes(&[TrialDelta::new(
                1,
                FrozenTrial::new(trial, TrialNumber::new(0), study, 0),
            )])
            .into_iter()
            .collect();

        assert_eq!(
            scopes,
            [
                Scope::Sampler(study),
                Scope::Trial(trial),
                Scope::Named(study, "atune.constraints.11".into()),
                Scope::Named(study, "atune.fan.11".into()),
            ]
        );
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Rungs {
        rungs: Vec<u64>,
    }

    #[test]
    fn state_blobs_are_typed_and_versioned() {
        let value = Rungs {
            rungs: vec![1, 3, 9],
        };
        let blob = StateBlob::encode("asha", 2, &value).unwrap();
        assert!(blob.is("asha", 2));
        assert!(!blob.is("asha", 1), "version is part of the identity");
        assert!(!blob.is("tpe", 2), "so is the producer");
        assert_eq!(blob.decode::<Rungs>().unwrap(), value);

        // Round-tripping the blob itself (this is what storage persists).
        let json = serde_json::to_string(&blob).unwrap();
        let back: StateBlob = serde_json::from_str(&json).unwrap();
        assert_eq!(back, blob);
    }

    #[test]
    fn decoding_a_mismatched_payload_is_an_error_not_a_panic() {
        let blob = StateBlob::new("tpe", 1, serde_json::json!({"unexpected": true}));
        let _ = blob
            .decode::<Rungs>()
            .expect_err("mismatched state payload cannot decode as Rungs");
    }

    /// a non-finite float is refused with its JSON Pointer instead of
    /// being written as a `null` that [`StateBlob::decode`] would reject.
    #[test]
    fn encoding_refuses_a_non_finite_float_naming_its_pointer() {
        #[derive(Debug, Serialize)]
        struct Curves {
            curves: BTreeMap<String, Vec<(u64, f64)>>,
        }
        let curves = Curves {
            curves: BTreeMap::from([
                ("a/b".to_owned(), vec![(1, 0.5)]),
                ("c".to_owned(), vec![(1, 0.5), (2, f64::NEG_INFINITY)]),
            ]),
        };
        let refusal = |result: Result<StateBlob>| match result {
            Err(Error::Storage(message)) => message,
            other => panic!("expected a storage refusal, got {other:?}"),
        };
        assert_eq!(
            refusal(StateBlob::encode("curves", 3, &curves)),
            "state serialization (curves, v3): non-finite float at /curves/c/1/1; persist it \
             through SafeF64"
        );
        assert_eq!(
            refusal(StateBlob::encode("scalar", 1, &f32::NAN)),
            "state serialization (scalar, v1): non-finite float at (root); persist it through \
             SafeF64"
        );
        // Serialization errors other than a non-finite float keep their text.
        let refused_key = BTreeMap::from([(vec![1_u8], 0.0)]);
        assert_eq!(
            refusal(StateBlob::encode("keys", 1, &refused_key)),
            "state serialization: key must be a string"
        );
    }

    /// a finite value encodes exactly as `serde_json::to_value` does, so no
    /// stored blob changes.
    #[test]
    fn encoding_a_finite_value_is_byte_identical_to_serde_json() {
        let value = (
            Rungs {
                rungs: vec![1, 3, 9],
            },
            vec![0.1 + 0.2, -0.0, f64::MAX, f64::MIN_POSITIVE, 1e-300],
            BTreeMap::from([("x~/y".to_owned(), Some(2.5_f32))]),
        );
        let blob = StateBlob::encode("mixed", 1, &value).unwrap();
        assert_eq!(blob.data, serde_json::to_value(&value).unwrap());
        assert_eq!(
            serde_json::to_string(&blob.data).unwrap(),
            r#"[{"rungs":[1,3,9]},[0.30000000000000004,-0.0,1.7976931348623157e+308,2.2250738585072014e-308,1e-300],{"x~/y":2.5}]"#
        );
    }
}
