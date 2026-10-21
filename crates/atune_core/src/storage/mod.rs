//! The storage seam: the only thing workers coordinate through.
//!
//! There is no coordinator process in `atune`. Every worker — a thread, a
//! process running `atune run`, a SLURM array task — talks to one
//! [`Storage`] and to nothing else. Everything that makes that safe is a
//! property of this trait — the guide's [Storage](https://andrejorsula.github.io/atune/latest/concepts/storage/)
//! is the prose version:
//!
//! - trial **numbers are contiguous and race-safe**, so seeds derived from
//!   them are too;
//! - state changes go through [`Storage::try_transition`], which reports a
//!   lost race as `Ok(false)` rather than an error;
//! - **finished trials are immutable** — which is why a failing worker records
//!   its error text with [`Storage::set_error`] *before* it transitions the
//!   trial to [`TrialState::Failed`], and why that text then survives;
//! - reads are **incremental**: [`Storage::sync`] returns only what happened
//!   after a [`Cursor`], which is what keeps the study loop from re-reading
//!   the whole study on every decision;
//! - side-channel state is **typed and versioned** ([`StateBlob`]), not a
//!   pickled-object junk drawer.
//!
//! Every backend passes one shared conformance suite: the `conformance`
//! module, exported by the crate feature of the same name, generates one test
//! per invariant for any backend that hands it a factory. [`MemStorage`] is
//! the reference implementation and the oracle the suite is calibrated
//! against.

#[cfg(any(feature = "conformance", test))]
pub mod conformance;
pub mod failover;
pub mod finalization;
mod finite;
mod history;
mod import_batch;
#[cfg(feature = "system")]
mod journal;
pub mod lifecycle;
#[cfg(any(feature = "conformance", test))]
pub mod lifecycle_conformance;
mod mem;
pub mod outbox;
pub mod outbox_page;
pub(crate) mod trial_state;

pub use failover::{FailedOver, FailoverPolicy, fail_over_stale};
pub use finalization::{FinalizationAcquireRequest, FinalizationObservation, FinalizationToken};
pub use history::append_terminal_trial;
pub use import_batch::{
    AtomicImportStorage, ImportBatch, ImportBatchResult, ImportOutcome, ImportStudy, ImportTrial,
    ImportTrialOutcome, apply_import_batch,
};
#[cfg(feature = "system")]
pub use journal::{Durability, JournalOptions, JournalStorage};
pub use lifecycle::{
    AbandonRequest, ClaimRequest, ClaimTarget, FailStaleRequest, FencedMutation,
    FencedMutationRequest, FinalizedStateRequest, LeaseObservation, ParamWrite, RenewRequest,
    ReservationOutcome, ReserveAndCreateRequest, ReserveOutcome, TerminalOutcome, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken, TrialReservation,
};
pub use mem::MemStorage;
pub use outbox::{
    EffectIntent, FinalizationAdvanceRequest, FinalizationIntent, FinalizationPhase,
    OutboxAdvanceRequest, OutboxEffect, OutboxEffectCompletion, OutboxEffectIntent,
    OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord, REPLACEMENT_BLOB_KIND,
    REPLACEMENT_BLOB_VERSION, ReplacementOutcome, ReplacementRestart, ReplacementSpec,
    replacement_scope,
};
pub use outbox_page::{
    DEFAULT_OUTBOX_PAGE_MAX_BYTES, DEFAULT_OUTBOX_PAGE_MAX_RECORDS, OutboxCursor, OutboxPage,
    OutboxPageItem, OutboxPageRequest,
};

use crate::attrs::UserAttrs;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::space::{Distribution, ParamValue};
use crate::study::StudyConfig;
use crate::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A position in a study's change log.
///
/// Opaque and monotone: the only meaningful operations are "hand it back to
/// [`Storage::sync`]" and "compare it with another one". [`Cursor::BEGIN`] is
/// the zero value and means *nothing has been seen yet*, so a fresh
/// [`StudyView`](crate::study::StudyView) starts there and a first sync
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

impl core::fmt::Display for Cursor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cursor@{}", self.0)
    }
}

/// One bounded page of [`Storage::sync_limited`].
///
/// `more` is the only thing a caller cannot reconstruct from the deltas: an
/// exactly-full page and a truncated one look identical otherwise, and the
/// difference decides whether the caller must come back.
#[derive(Debug, Clone)]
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
/// Scoping is what keeps two samplers, a scheduler and user code from
/// overwriting each other's state without inventing key-prefix conventions.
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
/// This is the replacement for Optuna's `system_attrs` junk drawer: sampler
/// and scheduler state is **data**,
/// not object innards. It is serializable, so it survives a process restart
/// and works across machines; it carries a `kind` and a `version`, so a
/// backend can refuse to hand a v1 blob to code expecting v2 instead of
/// deserializing garbage.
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
    /// A finite value encodes exactly as [`serde_json::to_value`] does. A
    /// non-finite `f32` or `f64` anywhere in `value`'s serialization is
    /// refused: JSON has no spelling for it, `serde_json` would write `null`,
    /// and [`decode`](StateBlob::decode) would then reject the blob. State that
    /// must keep a `NaN` or `±inf` encodes that field as a string itself, as
    /// the crate's `SafeF64` does for replicate results.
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
    /// itself), or if the value cannot otherwise be serialized. The check walks
    /// `value`'s serialization once before the encoding walks it again, so a
    /// `Serialize` implementation must emit the same floats on every call, as
    /// every derived one does.
    pub fn encode<T>(kind: impl Into<String>, version: u32, value: &T) -> Result<Self>
    where
        T: Serialize + ?Sized,
    {
        let kind = kind.into();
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
    /// The caller is expected to have checked [`is`](StateBlob::is) first; a
    /// blob written by a different producer will usually fail here rather than
    /// silently decode.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the payload does
    /// not match `T`.
    pub fn decode<T>(&self) -> Result<T>
    where
        T: serde::de::DeserializeOwned,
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
    /// The fallible form of [`is`](StateBlob::is), for restore paths: a blob
    /// written by another producer or at a schema version the reader does not
    /// migrate is refused as incompatible persisted state rather than decoded.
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
    /// Lifecycle backends call this while holding their owner/transaction
    /// fence.  A typed writer may replace the payload, but it must not replace
    /// an incompatible canonical blob and thereby erase data it cannot read.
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

/// The consistency guarantee attached to a [`StorageSnapshot`].
///
/// Exact built-in backends (`Memory`, `Journal`, and `SQLite`) return
/// [`Atomic`](Self::Atomic): trial deltas, requested state, and outbox records
/// came from one backend read epoch. A remote wrapper preserves that marker
/// only when its wrapped backend does; a remote wrapper around a
/// source-compatible custom backend remains [`BestEffort`](Self::BestEffort).
/// The default [`Storage::read_snapshot`]
/// implementation preserves third-party source compatibility through separate
/// reads and therefore returns [`BestEffort`](Self::BestEffort). Callers must
/// not present that result as an atomic observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotConsistency {
    /// Every returned component came from one backend linearization point.
    Atomic,
    /// Components were read sequentially and can span concurrent writes.
    BestEffort,
}

/// A request for one hydrated storage read.
///
/// Explicit scopes are read verbatim, even when they belong to another study;
/// this raw storage seam spans all studies. Typed
/// [`crate::study::StudySnapshot`] hydration owns one-study isolation. A
/// trial-state kind such as
/// `"atune.constraints"` requests `Scope::Named(study, "<kind>.<trial-id>")`
/// for every trial returned by the snapshot. Named prefixes let an exact
/// backend enumerate study-owned slots such as space policies without adding a
/// general public key-listing operation. The source-compatible default cannot
/// enumerate prefixes; callers using it should also supply every currently
/// known matching scope and retain the [`SnapshotConsistency::BestEffort`]
/// marker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotRequest {
    study: StudyId,
    cursor: Cursor,
    scopes: BTreeSet<Scope>,
    trial_state_kinds: BTreeSet<String>,
    named_prefixes: BTreeSet<String>,
    include_trial_scopes: bool,
    include_outbox: bool,
}

impl SnapshotRequest {
    /// Starts a full-study request at [`Cursor::BEGIN`].
    #[must_use]
    pub fn new(study: StudyId) -> Self {
        Self {
            study,
            cursor: Cursor::BEGIN,
            scopes: BTreeSet::new(),
            trial_state_kinds: BTreeSet::new(),
            named_prefixes: BTreeSet::new(),
            include_trial_scopes: false,
            include_outbox: false,
        }
    }

    /// Reads deltas strictly after `cursor` instead of the whole study.
    #[must_use]
    pub const fn after(mut self, cursor: Cursor) -> Self {
        self.cursor = cursor;
        self
    }

    /// Adds one exact state scope.
    #[must_use]
    pub fn with_scope(mut self, scope: Scope) -> Self {
        self.scopes.insert(scope);
        self
    }

    /// Adds exact state scopes.
    #[must_use]
    pub fn with_scopes(mut self, scopes: impl IntoIterator<Item = Scope>) -> Self {
        self.scopes.extend(scopes);
        self
    }

    /// Adds one per-returned-trial named state kind.
    #[must_use]
    pub fn with_trial_state_kind(mut self, kind: impl Into<String>) -> Self {
        self.trial_state_kinds.insert(kind.into());
        self
    }

    /// Includes each returned trial's historical [`Scope::Trial`] slot.
    #[must_use]
    pub const fn with_trial_scopes(mut self) -> Self {
        self.include_trial_scopes = true;
        self
    }

    /// Requests every [`Scope::Named`] slot in this study whose key begins
    /// with `prefix`.
    #[must_use]
    pub fn with_named_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.named_prefixes.insert(prefix.into());
        self
    }

    /// Includes this study's durable finalization outbox records.
    #[must_use]
    pub const fn with_outbox(mut self) -> Self {
        self.include_outbox = true;
        self
    }

    /// The requested study.
    #[must_use]
    pub const fn study(&self) -> StudyId {
        self.study
    }

    /// The requested trial cursor.
    #[must_use]
    pub const fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// Exact requested state scopes, in deterministic order.
    pub fn scopes(&self) -> impl Iterator<Item = &Scope> {
        self.scopes.iter()
    }

    /// Per-returned-trial named state kinds, in deterministic order.
    pub fn trial_state_kinds(&self) -> impl Iterator<Item = &str> {
        self.trial_state_kinds.iter().map(String::as_str)
    }

    /// Named study-slot prefixes, in deterministic order.
    pub fn named_prefixes(&self) -> impl Iterator<Item = &str> {
        self.named_prefixes.iter().map(String::as_str)
    }

    /// Whether historical [`Scope::Trial`] values were requested.
    #[must_use]
    pub const fn includes_trial_scopes(&self) -> bool {
        self.include_trial_scopes
    }

    /// Whether durable finalization outboxes were requested.
    #[must_use]
    pub const fn includes_outbox(&self) -> bool {
        self.include_outbox
    }

    /// Expands exact and per-returned-trial selectors into concrete scopes.
    ///
    /// Backend implementations use this after reading the trial deltas at
    /// their snapshot epoch. Named-prefix selectors still require backend
    /// enumeration and are intentionally not included here.
    #[must_use]
    pub fn concrete_scopes(&self, deltas: &[TrialDelta]) -> BTreeSet<Scope> {
        let mut scopes = self.scopes.clone();
        for delta in deltas {
            let trial = delta.trial.id;
            for kind in &self.trial_state_kinds {
                scopes.insert(Scope::Named(self.study, format!("{kind}.{}", trial.get())));
            }
            if self.include_trial_scopes {
                scopes.insert(Scope::Trial(trial));
            }
        }
        scopes
    }
}

/// Trial deltas and side state read for one study observation.
///
/// This type is deliberately not serialized as a public persistence format.
/// Remote transport owns a versioned wire representation instead. Because this
/// is the raw storage seam, explicitly requested foreign scopes remain in
/// `states`; [`crate::study::StudySnapshot`] applies typed one-study filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct StorageSnapshot {
    pub(crate) deltas: Vec<TrialDelta>,
    pub(crate) cursor: Cursor,
    pub(crate) states: BTreeMap<Scope, StateBlob>,
    pub(crate) outboxes: Vec<OutboxRecord>,
    pub(crate) consistency: SnapshotConsistency,
}

impl StorageSnapshot {
    /// Constructs a snapshot from backend-owned read results.
    #[must_use]
    pub fn new(
        deltas: Vec<TrialDelta>,
        cursor: Cursor,
        states: BTreeMap<Scope, StateBlob>,
        outboxes: Vec<OutboxRecord>,
        consistency: SnapshotConsistency,
    ) -> Self {
        Self {
            deltas,
            cursor,
            states,
            outboxes,
            consistency,
        }
    }

    /// Whole-trial deltas returned by this read.
    #[must_use]
    pub fn deltas(&self) -> &[TrialDelta] {
        &self.deltas
    }

    /// Cursor covering [`deltas`](Self::deltas).
    #[must_use]
    pub const fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// Present requested state values, in scope order. Missing requested state
    /// is absent from this map.
    #[must_use]
    pub const fn states(&self) -> &BTreeMap<Scope, StateBlob> {
        &self.states
    }

    /// One requested state value, when present.
    #[must_use]
    pub fn state(&self, scope: &Scope) -> Option<&StateBlob> {
        self.states.get(scope)
    }

    /// Durable finalization records belonging to this study, in key order.
    #[must_use]
    pub fn outboxes(&self) -> &[OutboxRecord] {
        &self.outboxes
    }

    /// Whether the backend used one read epoch or the compatible fallback.
    #[must_use]
    pub const fn consistency(&self) -> SnapshotConsistency {
        self.consistency
    }
}

fn read_outbox_pages<S: Storage + ?Sized>(
    storage: &S,
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
) -> Result<Vec<OutboxRecord>> {
    let mut page_request = OutboxPageRequest::defaults(study);
    let mut expected_horizon = None;
    let mut previous = None;
    let mut seen_keys = BTreeSet::new();
    let mut outboxes = Vec::new();

    loop {
        let page = lifecycle.list_outbox_page(page_request.clone())?;
        let page_horizon = page.horizon;
        let page_more = page.more;
        let page_next = page.next;
        let (page_last, page_outboxes) = read_outbox_page_items(
            storage,
            study,
            page_horizon,
            page.items,
            &mut expected_horizon,
            &mut previous,
            &mut seen_keys,
        )?;
        outboxes.extend(page_outboxes);

        match (page_more, page_next, page_last) {
            (false, None, _) => break,
            (false, Some(_), _) => {
                return Err(Error::Conflict(
                    "outbox page supplied a continuation after the final page".into(),
                ));
            }
            (true, None, _) => {
                return Err(Error::Conflict(
                    "outbox page marked more data without a continuation".into(),
                ));
            }
            (true, Some(_), None) => {
                return Err(Error::Conflict(
                    "outbox page marked more data without an item".into(),
                ));
            }
            (true, Some(next), Some(last)) => {
                if next != last || next.study() != study || next.horizon() != page_horizon {
                    return Err(Error::Conflict(
                        "outbox page continuation does not follow its final item".into(),
                    ));
                }
                let next_position = (next.position(), next.key());
                if page_request
                    .after()
                    .is_some_and(|after| next_position <= (after.position(), after.key()))
                {
                    return Err(Error::Conflict(
                        "outbox page continuation did not advance".into(),
                    ));
                }
                page_request = OutboxPageRequest::defaults(study).with_after(next);
            }
        }
    }

    outboxes.sort_unstable_by_key(|record| record.key);
    Ok(outboxes)
}

fn read_outbox_page_items<S: Storage + ?Sized>(
    storage: &S,
    study: StudyId,
    page_horizon: u64,
    items: impl IntoIterator<Item = OutboxPageItem>,
    expected_horizon: &mut Option<u64>,
    previous: &mut Option<(u64, OutboxKey)>,
    seen_keys: &mut BTreeSet<OutboxKey>,
) -> Result<(Option<OutboxCursor>, Vec<OutboxRecord>)> {
    if let Some(horizon) = *expected_horizon {
        if page_horizon != horizon {
            return Err(Error::Conflict(
                "outbox page horizon changed during snapshot traversal".into(),
            ));
        }
    } else {
        *expected_horizon = Some(page_horizon);
    }

    let mut page_last = None;
    let mut outboxes = Vec::new();
    for item in items {
        let cursor = item.cursor;
        if cursor.study() != study {
            return Err(Error::Conflict(
                "outbox page returned a cursor for another study".into(),
            ));
        }
        if cursor.horizon() != page_horizon {
            return Err(Error::Conflict(
                "outbox page item cursor has an incompatible horizon".into(),
            ));
        }
        if cursor.key() != item.record.key {
            return Err(Error::Conflict(
                "outbox page item cursor does not match its record key".into(),
            ));
        }
        if !seen_keys.insert(item.record.key) {
            return Err(Error::Conflict(
                "outbox page traversal returned a duplicate record".into(),
            ));
        }
        let position = (cursor.position(), cursor.key());
        if previous.is_some_and(|previous| position <= previous) {
            return Err(Error::Conflict(
                "outbox page traversal did not advance in terminal order".into(),
            ));
        }
        *previous = Some(position);
        page_last = Some(cursor);
        if storage.get_trial(item.record.key.trial_id())?.study == study {
            outboxes.push(item.record);
        }
    }
    Ok((page_last, outboxes))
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
/// This capability is deliberately separate from [`Storage`]. The base storage
/// seam remains a multi-study CRUD interface and keeps its historical behavior;
/// a backend opts into this trait only when it can provide the catalog
/// operations as one coherent identity boundary. Callers must obtain it through
/// [`Storage::study_catalog`] and treat `None` as unsupported rather than
/// guessing conventional numeric study ids.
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

/// The persistence seam.
///
/// Object-safe and `Send + Sync`: a study holds `Arc<dyn Storage>` and hands
/// it to every worker.
///
/// Implementations must uphold the invariants documented on each method. They
/// are not suggestions — samplers, schedulers and the determinism contract all
/// rest on them, and the conformance suite asserts them.
pub trait Storage: Send + Sync {
    /// Local files that an exporter must never replace, including fixed sidecars.
    ///
    /// `None` means provenance is unknown; callers must not infer that replacing
    /// an existing output is safe. `Some(Vec::new())` explicitly identifies a
    /// backend with no local backing files. Paths must be absolute and captured
    /// at opening, not resolved against a later working directory. This
    /// additive capability performs no filesystem operations in the model layer.
    fn backing_paths(&self) -> Option<Vec<std::path::PathBuf>> {
        None
    }

    /// Creates a study and returns its identity.
    ///
    /// # Invariants
    ///
    /// - Every study gets a **distinct** [`StudyId`], whatever its name. Unique
    ///   *names* are not required: the conformance suite creates two studies
    ///   called the same thing, and a backend may accept or reject that.
    /// - The configuration is stored verbatim — seed, directions, declared
    ///   space, resource unit and metric names all come back from
    ///   [`study_config`](Storage::study_config) unchanged. That is what lets a
    ///   second process reproduce the first one's sampling.
    /// - A study's [`StudyConfig`] is immutable after this call. There is no
    ///   configuration-update operation in this trait; readers may therefore
    ///   pair one [`study_config`](Storage::study_config) result with a later
    ///   snapshot without a torn-config concern.
    ///
    /// # Errors
    ///
    /// [`Error::Conflict`] if a study with the
    /// same name already exists and the backend enforces unique names;
    /// [`Error::InvalidSpace`] if the
    /// configuration does not validate. Note that [`StudyConfig`] validates on
    /// construction *and* on deserialization, so an invalid one cannot be
    /// handed to this method through any public API; a backend that
    /// re-validates is being defensive, not redundant.
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId>;

    /// Reads a study's configuration back.
    ///
    /// The returned configuration equals the stored one, including the seed —
    /// which is what lets a second process reproduce the first one's sampling.
    /// It is immutable after [`create_study`](Storage::create_study), so a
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
    /// - The **template is honoured, not advisory**. Every parameter of
    ///   [`TrialTemplate::fixed`] appears in the created trial's
    ///   [`params`](FrozenTrial::params) with exactly the value written, and
    ///   [`TrialTemplate::parent`] is persisted to
    ///   [`FrozenTrial::parent`]. A template carries no *distributions* — those
    ///   are unknown until sampling — so `distributions` stays empty and the
    ///   fixed parameters do not enter the compatibility gate until a
    ///   [`write_params`](Storage::write_params) supplies them.
    /// - `None` and an empty template are equivalent, and neither is an error.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does
    /// not exist; a backend-specific
    /// [`Error::Storage`] otherwise. A `parent`
    /// naming a trial that does not exist is **not** validated — the
    /// reference is recorded verbatim, since storage never resolves the link.
    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord>;

    /// Atomically moves a trial from `from` to `to`.
    ///
    /// # Invariants
    ///
    /// - Returns `Ok(true)` if the trial was in `from` and is now in `to`.
    /// - Returns **`Ok(false)`, never an error**, when the trial was in some
    ///   other state — that is a lost race, and losing a race is normal.
    ///   Reserve errors for genuine faults.
    /// - **The current-state check comes first.** A stale `from` is `Ok(false)`
    ///   *even when `from -> to` could never be legal*: the caller has already
    ///   lost the race, and what it would have asked for is then irrelevant.
    ///   `Error::Conflict` is reserved for a caller whose `from` is current and
    ///   whose `to` is illegal — a genuine bug, not a race.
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
    /// Batched on purpose: one relative-sampling step writes all of a trial's
    /// parameters in a single round trip, which is what removes Optuna's
    /// per-suggest chattiness.
    ///
    /// # Invariants
    ///
    /// - A batch is **all-or-nothing**. One rejected entry rejects the whole
    ///   batch, including the entries that precede it: after a failure the
    ///   trial's `params` and `distributions` are exactly what they were.
    /// - An accepted batch writes **every** entry together with the
    ///   distribution it came from, onto that trial.
    /// - The compatibility gate is **study-wide**: a parameter *name* keeps the
    ///   distribution kind, log flag and categorical choice set it was first
    ///   recorded with, across trials. Writing an incompatible one fails with
    ///   [`Error::Incompatible`] naming the
    ///   offending parameter (see [`Distribution::is_compatible_with`]).
    ///   Numeric **bound drift is accepted** — a define-by-run space may widen
    ///   or narrow between trials — and the drifted distribution is recorded on
    ///   the trial that used it. The gate does not extend across studies.
    /// - Writing to a finished trial fails with
    ///   [`Error::Conflict`].
    /// - An **empty batch is accepted**.
    ///
    /// # Errors
    ///
    /// As above, plus [`Error::NotFound`] and —
    /// in the reference backend, which validates what it stores —
    /// [`Error::InvalidSpace`] for a
    /// malformed distribution and
    /// [`Error::OutOfRange`] for a value its
    /// own distribution does not [`contain`](Distribution::contains).
    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()>;

    /// Appends an intermediate report.
    ///
    /// `step` is measured in the study's declared
    /// [`ResourceUnit`](crate::study::ResourceUnit), and `values` is a slice
    /// because pruning is multi-objective-aware from day one.
    ///
    /// # Invariants
    ///
    /// - Reports are retained in the order they were **accepted**, not sorted
    ///   by step: a never-seen step is appended even when it is numerically
    ///   earlier than one already recorded.
    /// - Reports are **keyed by step**. Re-reporting a step already present
    ///   overwrites that entry *in place*; it must not append a second one and
    ///   must not move earlier steps behind later ones. This is what keeps
    ///   [`FrozenTrial::last_intermediate`] meaning "the most advanced report
    ///   accepted so far", which the pruned-trial objective rule rests on.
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
    /// The failure path is *write the message, then transition to*
    /// [`TrialState::Failed`] — in that order, because a finished trial is
    /// immutable and the error would otherwise be unrecordable. That the text
    /// survives is an invariant of the model, not a nicety ([the states a trial
    /// moves through](https://andrejorsula.github.io/atune/latest/concepts/study-and-trial/)):
    /// failed trials are invisible to
    /// samplers, but their record, parameters **and error text** survive,
    /// because losing them throws away the most interesting data a tuning run
    /// produces.
    ///
    /// # Invariants
    ///
    /// - The message survives **verbatim** into [`FrozenTrial::error`], and is
    ///   visible through both [`get_trial`](Storage::get_trial) and
    ///   [`sync`](Storage::sync).
    /// - A later call **replaces** the message; it does not append.
    /// - It marks the trial changed for the next [`sync`](Storage::sync).
    /// - Recording an error on a finished trial fails with
    ///   [`Error::Conflict`] — finished trials
    ///   are immutable, and this method is no exception.
    ///
    /// # Errors
    ///
    /// As above, plus [`Error::NotFound`].
    fn set_error(&self, trial: TrialId, message: &str) -> Result<()>;

    /// Records that the trial's owner is still alive at `now_millis`.
    ///
    /// The timestamp is passed in rather than read, because
    /// `atune_core` never touches the system clock directly. Another worker may
    /// fail a trial over
    /// once its heartbeat is stale by the study's grace period.
    ///
    /// # Invariants
    ///
    /// - The **caller's** timestamp is stored verbatim — a backend must never
    ///   substitute a clock reading of its own, or the staleness comparison
    ///   would be made against two different clocks. Any `u64` is a legal
    ///   stamp, `0` and `u64::MAX` included.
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
    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>>;

    /// Reads trial deltas, requested side state, and optional finalization
    /// records for one observation.
    ///
    /// The default implementation is deliberately
    /// [`SnapshotConsistency::BestEffort`]: for each pass it makes one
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
        let (deltas, cursor) = self.sync(request.study, request.cursor)?;
        let mut states = BTreeMap::new();
        for scope in request.concrete_scopes(&deltas) {
            if let Some(blob) = self.get_state(scope.clone())? {
                states.insert(scope, blob);
            }
        }

        let mut outboxes = Vec::new();
        if request.include_outbox
            && let Some(lifecycle) = self.trial_lifecycle()
        {
            match read_outbox_pages(self, lifecycle, request.study) {
                Ok(page_outboxes) => outboxes = page_outboxes,
                Err(Error::Unsupported(_) | Error::ResourceLimit { .. }) => {
                    // A full snapshot is an explicitly unbounded public
                    // result. Preserve the old source-compatible behavior
                    // when a backend has no page capability or one record is
                    // larger than the finite page budget.
                    for record in lifecycle.list_outbox()? {
                        if self.get_trial(record.key.trial_id())?.study == request.study {
                            outboxes.push(record);
                        }
                    }
                    outboxes.sort_unstable_by_key(|record| record.key);
                }
                Err(error) => return Err(error),
            }
        }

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
    /// This additive default keeps existing storage implementations source
    /// compatible. Import callers must treat `None` as
    /// [`Error::Unsupported`], not emulate
    /// atomic publication with a sequence of ordinary CRUD calls.
    fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
        None
    }

    /// Returns the backend's study-catalog capability, if available.
    ///
    /// This default keeps existing storage implementations source-compatible.
    /// A caller requiring catalog identity operations must treat `None` as
    /// [`Error::Unsupported`], not emulate
    /// lookup by probing guessed [`StudyId`] values.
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
    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)>;

    /// [`sync`](Storage::sync), bounded to at most `max_trials` deltas.
    ///
    /// The point is *work*, not convenience: a transport that must put a sync
    /// result in one bounded buffer cannot ask for a whole dense study first
    /// and trim afterwards. A backend that can stop reading early overrides
    /// this; the default below is correct but reads everything, so it bounds
    /// only what the caller then has to hold.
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
    /// - A page never splits deltas that share one sequence number, which only
    ///   a journal restored from an older snapshot holds: a cursor cannot point
    ///   inside such a tie, so splitting it would lose the rest. A tie that
    ///   would straddle the bound ends the page before it, and a tie that
    ///   alone exceeds the bound is returned whole, the one case in which a
    ///   page holds more than `max_trials` deltas.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does
    /// not exist.
    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        let (mut deltas, next) = self.sync(study, cursor)?;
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

#[cfg(test)]
mod tests {
    use super::{Cursor, Scope, SnapshotRequest, StateBlob, Storage};
    use crate::error::{Error, Result};
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::trial::{FrozenTrial, TrialDelta};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    /// The trait must stay object-safe: the study holds `Arc<dyn Storage>`.
    #[expect(dead_code, reason = "compile-time assertion only")]
    fn assert_object_safe(storage: &dyn Storage) -> &dyn Storage {
        storage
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
        blob.decode::<Rungs>()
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
