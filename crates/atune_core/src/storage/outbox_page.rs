//! Bounded, stateless traversal of durable finalization outboxes.
//!
//! A page is a keyset read, not a retained backend session.  The first read
//! fixes a study-local sequence horizon; a continuation records that horizon
//! together with the last `(terminal sequence, outbox key)` pair.  Backends
//! may therefore read each page from their current state while never silently
//! including a terminal record created after the traversal began.

use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::storage::outbox::{OutboxKey, OutboxRecord};
use core::fmt;
use core::fmt::{Debug, Formatter};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::io::{self, Write};

/// The default maximum number of outbox records in one page.
pub const DEFAULT_OUTBOX_PAGE_MAX_RECORDS: usize = 512;

/// The default encoded-record byte budget for one outbox page.
pub const DEFAULT_OUTBOX_PAGE_MAX_BYTES: usize = 4 * 1024 * 1024;

const OUTBOX_PAGE_RECORDS_RESOURCE: &str = "outbox page records";
const OUTBOX_PAGE_BYTES_RESOURCE: &str = "outbox page bytes";
const OUTBOX_RECORD_BYTES_RESOURCE: &str = "outbox record bytes";

/// A stateless position in one study's terminal-outbox history.
///
/// The cursor is valid only for the study and history horizon it carries. Its
/// position is the immutable sequence assigned when the source trial
/// became terminal; [`OutboxKey`] breaks ties deterministically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OutboxCursor {
    study: StudyId,
    horizon: u64,
    position: u64,
    key: OutboxKey,
}

impl OutboxCursor {
    /// Creates a cursor for `study` at `position` and `key`.
    #[must_use]
    pub const fn new(study: StudyId, horizon: u64, position: u64, key: OutboxKey) -> Self {
        Self {
            study,
            horizon,
            position,
            key,
        }
    }

    /// The study to which this cursor is bound.
    #[must_use]
    pub const fn study(&self) -> StudyId {
        self.study
    }

    /// The fixed upper sequence horizon for this traversal.
    #[must_use]
    pub const fn horizon(&self) -> u64 {
        self.horizon
    }

    /// The immutable terminal sequence of the last returned record.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// The key of the last returned record.
    #[must_use]
    pub const fn key(&self) -> OutboxKey {
        self.key
    }
}

/// Input to one bounded study-scoped outbox-history read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboxPageRequest {
    study: StudyId,
    after: Option<OutboxCursor>,
    max_records: usize,
    max_bytes: usize,
}

impl OutboxPageRequest {
    /// Creates a request with explicit positive record and byte limits.
    ///
    /// Invalid bounds are retained in the value so callers can construct a
    /// request without a fallible builder; [`TrialLifecycleStorage`](crate::storage::TrialLifecycleStorage)
    /// rejects them with [`Error::ResourceLimit`].  [`Self::try_new`] is the
    /// validating constructor.
    #[must_use]
    pub const fn new(study: StudyId, max_records: usize, max_bytes: usize) -> Self {
        Self {
            study,
            after: None,
            max_records,
            max_bytes,
        }
    }

    /// Creates a request using the finite default page bounds.
    #[must_use]
    pub const fn new_with_defaults(study: StudyId) -> Self {
        Self::new(
            study,
            DEFAULT_OUTBOX_PAGE_MAX_RECORDS,
            DEFAULT_OUTBOX_PAGE_MAX_BYTES,
        )
    }

    /// Creates and validates a bounded request.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`] when either bound is zero or uses the
    /// reserved `usize::MAX` sentinel.
    pub fn try_new(study: StudyId, max_records: usize, max_bytes: usize) -> Result<Self> {
        let request = Self::new(study, max_records, max_bytes);
        request.validate()?;
        Ok(request)
    }

    /// Sets the continuation cursor for a later page.
    #[must_use]
    pub const fn with_after(mut self, after: OutboxCursor) -> Self {
        self.after = Some(after);
        self
    }

    /// Replaces both page limits.
    #[must_use]
    pub const fn with_limits(mut self, max_records: usize, max_bytes: usize) -> Self {
        self.max_records = max_records;
        self.max_bytes = max_bytes;
        self
    }

    /// Replaces the maximum number of records.
    #[must_use]
    pub const fn with_max_records(mut self, max_records: usize) -> Self {
        self.max_records = max_records;
        self
    }

    /// Replaces the encoded-byte budget.
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// The requested study.
    #[must_use]
    pub const fn study(&self) -> StudyId {
        self.study
    }

    /// The optional stateless continuation cursor.
    #[must_use]
    pub const fn after(&self) -> Option<OutboxCursor> {
        self.after
    }

    /// The maximum number of records to return.
    #[must_use]
    pub const fn max_records(&self) -> usize {
        self.max_records
    }

    /// The encoded-byte budget for returned records.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Validates the positive local bounds.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`] when either bound is zero or uses the
    /// reserved `usize::MAX` sentinel. Bounds must remain finite so backend
    /// checked arithmetic can account for them.
    pub fn validate(&self) -> Result<()> {
        if self.max_records == 0 || self.max_records == usize::MAX {
            return Err(Error::ResourceLimit {
                resource: OUTBOX_PAGE_RECORDS_RESOURCE.to_owned(),
                limit: self.max_records,
            });
        }
        if self.max_bytes == 0 || self.max_bytes == usize::MAX {
            return Err(Error::ResourceLimit {
                resource: OUTBOX_PAGE_BYTES_RESOURCE.to_owned(),
                limit: self.max_bytes,
            });
        }
        Ok(())
    }
}

/// One record in a bounded outbox page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboxPageItem {
    /// The cursor immediately after this record.
    pub cursor: OutboxCursor,
    /// The current durable outbox payload.
    pub record: OutboxRecord,
}

impl OutboxPageItem {
    /// Creates a page item from its post-record cursor and payload.
    #[must_use]
    pub const fn new(cursor: OutboxCursor, record: OutboxRecord) -> Self {
        Self { cursor, record }
    }
}

/// One bounded outbox page and its optional continuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboxPage {
    /// The records in terminal-sequence/key order, each with its post-record
    /// cursor so a transport can trim a complete page safely.
    pub items: Vec<OutboxPageItem>,
    /// The continuation after the final item when the page is incomplete.
    pub next: Option<OutboxCursor>,
    /// The fixed upper sequence horizon for this traversal.
    pub horizon: u64,
    /// Whether another page is available at [`Self::next`].
    pub more: bool,
}

impl OutboxPage {
    /// Creates a page from items, its fixed horizon and optional continuation.
    #[must_use]
    pub const fn new(
        items: Vec<OutboxPageItem>,
        next: Option<OutboxCursor>,
        horizon: u64,
        more: bool,
    ) -> Self {
        Self {
            items,
            next,
            horizon,
            more,
        }
    }
}

/// A borrowed candidate selected by a backend without cloning its payload.
pub(crate) struct BorrowedOutboxRecord<'record> {
    /// The immutable terminal trial sequence used for ordering.
    pub(crate) terminal_seq: u64,
    /// The durable outbox key used to break sequence ties.
    pub(crate) key: OutboxKey,
    /// The current record payload.
    pub(crate) record: &'record OutboxRecord,
}

impl Debug for BorrowedOutboxRecord<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("BorrowedOutboxRecord")
            .field("terminal_seq", &self.terminal_seq)
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}

/// Builds a page from one pass over a backend's borrowed candidates.
///
/// The helper retains only the first `max_records + 1` candidates in terminal
/// sequence/key order. It then applies byte admission and clones only records
/// that fit in the returned page. The iterator may yield candidates in any
/// order, but must not yield the same terminal sequence/key twice.
pub(crate) fn collect_bounded<'a, I>(
    request: &OutboxPageRequest,
    horizon: u64,
    candidates: I,
) -> Result<OutboxPage>
where
    I: IntoIterator<Item = Result<BorrowedOutboxRecord<'a>>>,
{
    let after = request
        .after()
        .map(|cursor| (cursor.position(), cursor.key()));
    let selected = select_candidates(request, horizon, after, candidates)?;
    materialize_page(request, horizon, after, selected)
}

fn select_candidates<'a, I>(
    request: &OutboxPageRequest,
    horizon: u64,
    after: Option<(u64, OutboxKey)>,
    candidates: I,
) -> Result<BTreeMap<(u64, OutboxKey), &'a OutboxRecord>>
where
    I: IntoIterator<Item = Result<BorrowedOutboxRecord<'a>>>,
{
    request.validate()?;
    let retained_limit =
        request
            .max_records()
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit {
                resource: OUTBOX_PAGE_RECORDS_RESOURCE.to_owned(),
                limit: request.max_records(),
            })?;
    let mut selected = BTreeMap::new();
    for candidate in candidates {
        let candidate = candidate?;
        retain_candidate(&mut selected, &candidate, horizon, after, retained_limit)?;
    }
    Ok(selected)
}

fn retain_candidate<'a>(
    selected: &mut BTreeMap<(u64, OutboxKey), &'a OutboxRecord>,
    candidate: &BorrowedOutboxRecord<'a>,
    horizon: u64,
    after: Option<(u64, OutboxKey)>,
    retained_limit: usize,
) -> Result<()> {
    validate_candidate(candidate.terminal_seq, candidate.key, horizon)?;
    if candidate.record.key != candidate.key {
        return Err(Error::Conflict(format!(
            "outbox map key does not match record key for {}:{}",
            candidate.key.trial_id(),
            candidate.key.epoch()
        )));
    }
    let position = (candidate.terminal_seq, candidate.key);
    if after.is_some_and(|after| position <= after) {
        return Ok(());
    }
    match selected.entry(position) {
        Entry::Occupied(_) => {
            return Err(Error::Conflict(
                "outbox page selector returned a duplicate candidate".into(),
            ));
        }
        Entry::Vacant(entry) => {
            entry.insert(candidate.record);
        }
    }
    if selected.len() > retained_limit {
        let _ = selected.pop_last();
    }
    Ok(())
}

fn materialize_page(
    request: &OutboxPageRequest,
    horizon: u64,
    after: Option<(u64, OutboxKey)>,
    selected: BTreeMap<(u64, OutboxKey), &OutboxRecord>,
) -> Result<OutboxPage> {
    let mut items = Vec::new();
    let mut encoded_bytes = 0_usize;
    let mut last = after;
    let mut candidates = selected.into_iter();
    for _ in 0..request.max_records() {
        let Some((position, record)) = candidates.next() else {
            return Ok(OutboxPage::new(items, None, horizon, /* more */ false));
        };
        let encoded = match encoded_len_limited(record, request.max_bytes())? {
            EncodedLength::Fits(bytes) => bytes,
            EncodedLength::Exceeds => {
                if items.is_empty() {
                    return Err(Error::ResourceLimit {
                        resource: OUTBOX_RECORD_BYTES_RESOURCE.to_owned(),
                        limit: request.max_bytes(),
                    });
                }
                let Some(cursor) = last else {
                    return Err(Error::Storage(
                        "outbox page oversized candidate lost its predecessor".into(),
                    ));
                };
                let next = Some(OutboxCursor::new(
                    request.study(),
                    horizon,
                    cursor.0,
                    cursor.1,
                ));
                return Ok(OutboxPage::new(items, next, horizon, /* more */ true));
            }
        };
        if encoded > request.max_bytes() - encoded_bytes {
            // An individually fitting item cannot fit after the records
            // already admitted. Keep the cursor behind it so the next call
            // can retry the same item with a larger byte budget.
            let Some(cursor) = last else {
                return Err(Error::Storage(
                    "outbox page byte bound stopped before its first record".into(),
                ));
            };
            let next = Some(OutboxCursor::new(
                request.study(),
                horizon,
                cursor.0,
                cursor.1,
            ));
            return Ok(OutboxPage::new(items, next, horizon, /* more */ true));
        }
        encoded_bytes = encoded_bytes
            .checked_add(encoded)
            .ok_or_else(|| Error::ResourceLimit {
                resource: OUTBOX_PAGE_BYTES_RESOURCE.to_owned(),
                limit: request.max_bytes(),
            })?;
        last = Some(position);
        let cursor = OutboxCursor::new(request.study(), horizon, position.0, position.1);
        items.push(OutboxPageItem::new(cursor, record.clone()));
    }

    let Some(last) = last else {
        return Err(Error::Storage(
            "outbox page reached its record bound without a cursor".into(),
        ));
    };
    let next = Some(OutboxCursor::new(request.study(), horizon, last.0, last.1));
    if candidates.next().is_some() {
        Ok(OutboxPage::new(items, next, horizon, /* more */ true))
    } else {
        Ok(OutboxPage::new(items, None, horizon, /* more */ false))
    }
}

fn validate_candidate(terminal_seq: u64, key: OutboxKey, horizon: u64) -> Result<()> {
    if terminal_seq > horizon {
        return Err(Error::Conflict(format!(
            "outbox page candidate {}:{} is beyond history horizon {horizon}",
            key.trial_id(),
            key.epoch()
        )));
    }
    Ok(())
}

enum EncodedLength {
    Fits(usize),
    Exceeds,
}

/// Measures a serializable value without constructing a temporary byte
/// buffer.  The writer stops at the configured bound, so a large payload is
/// rejected before a caller clones it or accumulates a complete encoding.
fn encoded_len_limited<T: Serialize>(value: &T, limit: usize) -> Result<EncodedLength> {
    let mut writer = CountingWriter {
        bytes: 0,
        limit,
        exceeded: false,
    };
    match serde_json::to_writer(&mut writer, value) {
        Ok(()) => Ok(EncodedLength::Fits(writer.bytes)),
        Err(_error) if writer.exceeded => Ok(EncodedLength::Exceeds),
        Err(error) => Err(Error::Storage(format!(
            "outbox page record serialization failed: {error}"
        ))),
    }
}

struct CountingWriter {
    bytes: usize,
    limit: usize,
    exceeded: bool,
}

impl Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let remaining = self.limit.saturating_sub(self.bytes);
        if buf.len() > remaining {
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "encoded outbox record exceeds page byte budget",
            ));
        }
        self.bytes += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BorrowedOutboxRecord, DEFAULT_OUTBOX_PAGE_MAX_BYTES, DEFAULT_OUTBOX_PAGE_MAX_RECORDS,
        OutboxCursor, OutboxPageRequest,
    };
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, WorkerId};
    use crate::storage::{
        FinalizationIntent, OutboxKey, OutboxPhase, OutboxRecord, TerminalOutcome,
    };
    use std::cell::Cell;

    #[test]
    fn request_defaults_and_cursor_round_trip() {
        let study = StudyId::new(4);
        let request = OutboxPageRequest::new_with_defaults(study);
        assert_eq!(request.study(), study);
        assert_eq!(request.max_records(), DEFAULT_OUTBOX_PAGE_MAX_RECORDS);
        assert_eq!(request.max_bytes(), DEFAULT_OUTBOX_PAGE_MAX_BYTES);
        assert!(request.after().is_none());

        let key = OutboxKey::new(TrialId::new(9), WorkerId::new(2), 3);
        let cursor = OutboxCursor::new(study, 17, 8, key);
        let request = request.with_after(cursor);
        assert_eq!(request.after(), Some(cursor));
        assert_eq!(cursor.study(), study);
        assert_eq!(cursor.horizon(), 17);
        assert_eq!(cursor.position(), 8);
        assert_eq!(cursor.key(), key);
    }

    #[test]
    fn zero_limits_are_typed_resource_errors() {
        let study = StudyId::new(1);
        assert!(matches!(
            OutboxPageRequest::new(study, 0, 1).validate(),
            Err(Error::ResourceLimit { resource, limit })
                if resource == "outbox page records" && limit == 0
        ));
        assert!(matches!(
            OutboxPageRequest::new(study, 1, 0).validate(),
            Err(Error::ResourceLimit { resource, limit })
                if resource == "outbox page bytes" && limit == 0
        ));
        assert!(matches!(
            OutboxPageRequest::new(study, usize::MAX, 1).validate(),
            Err(Error::ResourceLimit { resource, limit })
                if resource == "outbox page records" && limit == usize::MAX
        ));
        assert!(matches!(
            OutboxPageRequest::new(study, 1, usize::MAX).validate(),
            Err(Error::ResourceLimit { resource, limit })
                if resource == "outbox page bytes" && limit == usize::MAX
        ));
    }

    #[test]
    fn bounded_selector_visits_each_candidate_once_and_sorts_a_reverse_input() {
        let study = StudyId::new(1);
        let records: Vec<_> = (1..=16_u64)
            .map(|position| {
                let key = OutboxKey::new(TrialId::new(position), WorkerId::new(1), 1);
                OutboxRecord {
                    key,
                    terminal: TerminalOutcome::Complete(vec![1.0]),
                    phase: OutboxPhase::Initial,
                    intent: FinalizationIntent::default(),
                    completed_effects: Vec::new(),
                }
            })
            .collect();
        let visits = Cell::new(0_usize);
        let candidates = records.iter().rev().map(|record| {
            visits.set(visits.get() + 1);
            Ok(BorrowedOutboxRecord {
                terminal_seq: record.key.trial_id().get(),
                key: record.key,
                record,
            })
        });
        let page = super::collect_bounded(
            &OutboxPageRequest::new(study, 3, DEFAULT_OUTBOX_PAGE_MAX_BYTES),
            16,
            candidates,
        )
        .expect("bounded selection");

        assert_eq!(visits.get(), records.len());
        assert!(page.more);
        assert_eq!(page.items.len(), 3);
        assert_eq!(
            page.items
                .iter()
                .map(|item| item.cursor.position())
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn continuation_excludes_the_cursor_and_earlier_records() {
        let study = StudyId::new(1);
        let records: Vec<_> = (1..=3_u64)
            .map(|position| {
                let key = OutboxKey::new(TrialId::new(position), WorkerId::new(1), 1);
                OutboxRecord {
                    key,
                    terminal: TerminalOutcome::Complete(vec![1.0]),
                    phase: OutboxPhase::Initial,
                    intent: FinalizationIntent::default(),
                    completed_effects: Vec::new(),
                }
            })
            .collect();
        let cursor = OutboxCursor::new(study, 3, 2, records[1].key);
        let candidates = records.iter().map(|record| {
            Ok(BorrowedOutboxRecord {
                terminal_seq: record.key.trial_id().get(),
                key: record.key,
                record,
            })
        });

        let page = super::collect_bounded(
            &OutboxPageRequest::new(study, 2, 4096).with_after(cursor),
            3,
            candidates,
        )
        .expect("continuation page");

        assert_eq!(page.items.len(), 1);
        assert_eq!(
            page.items[0].cursor,
            OutboxCursor::new(study, 3, 3, records[2].key)
        );
        assert_eq!(page.items[0].record.key, records[2].key);
        assert!(page.next.is_none());
        assert!(!page.more);
    }
}
