//! Snapshot request and result types, plus source-compatible fallback reads.

use super::api::{Cursor, Scope, StateBlob, Storage};
use super::lifecycle::TrialLifecycleStorage;
use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::storage::outbox::{OutboxKey, OutboxRecord};
use crate::storage::outbox_page::{OutboxCursor, OutboxPageItem, OutboxPageRequest};
use crate::trial::TrialDelta;
use std::collections::{BTreeMap, BTreeSet};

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

pub(super) fn read_outbox_pages<S: Storage + ?Sized>(
    storage: &S,
    lifecycle: &dyn TrialLifecycleStorage,
    study: StudyId,
) -> Result<Vec<OutboxRecord>> {
    let mut page_request = OutboxPageRequest::new_with_defaults(study);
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
                page_request = OutboxPageRequest::new_with_defaults(study).with_after(next);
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
