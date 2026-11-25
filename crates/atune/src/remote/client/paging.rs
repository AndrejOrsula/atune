//! Client-side paged reads: the walk identity and progress guards, one-page
//! fetches that reassemble truncated trials, and the bounded continuation
//! tokens kept for `sync_limited`.

use super::RemoteStorage;
use crate::remote::server::DEFAULT_MAX_PAGE_SESSION_BYTES;
use crate::remote::wire::{
    self, FrozenTrialRepr, PageLimit, PageToken, Payload, Request, SnapshotRequestRepr,
    TrialChunkRepr, WireF64,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
#[cfg(doc)]
use atune_core::storage::Storage;
use atune_core::storage::{Cursor, OutboxRecord, Scope, SnapshotConsistency, StateBlob, SyncPage};
use atune_core::telemetry::OperationId;
use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// A handle may have several callers walking different cursors, but retaining
/// unbounded server tokens would simply move the resource leak to the client.
pub(super) const MAX_CLIENT_PAGE_SESSIONS: usize = 256;

/// The most pages one buffered `sync` or `read_snapshot` walk reads before the
/// client refuses it.
///
/// Every page but the last carries at least one item, and a default server
/// retains at most [`DEFAULT_MAX_PAGE_SESSION_BYTES`] of encoded items for one
/// walk, packed up to [`PageLimit`]'s trial and byte budgets per page, so a
/// legitimate walk needs far fewer pages. A server that never answers
/// `more: false` is refused here instead of being buffered without bound.
pub(super) const MAX_WALK_PAGES: usize = 1 << 16;

/// The resource a reassembled trial's intermediate reports are admitted
/// against; see [`admit_reports`].
pub(super) const TRIAL_REPORT_BYTES_RESOURCE: &str = "remote trial intermediate bytes";

type TrialWindow = Vec<(u64, Vec<WireF64>)>;

/// Full identity of one public paged sync walk.
///
/// `sync_limited` exposes only `(study, cursor, max_trials)` to callers, so
/// those request fields are the complete identity available at the client
/// seam. Keeping the limit in the key prevents a caller changing its page
/// shape at a shared cursor from consuming another walk's token. The server
/// token remains the authority for the materialized revision; this key only
/// prevents the client-side convenience map from aliasing walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct PageWalkKey {
    study: StudyId,
    cursor: Cursor,
    limit: PageLimit,
}

impl PageWalkKey {
    pub(super) fn new(study: StudyId, cursor: Cursor, limit: PageLimit) -> Self {
        Self {
            study,
            cursor,
            limit,
        }
    }
}

/// Exclusive ownership of one public cursor walk for the duration of its
/// request. The token itself stays in `page_sessions` between calls; this
/// guard only prevents concurrent calls from consuming that token out of
/// order.
pub(super) struct ActivePageWalk<'active_walks> {
    pub(super) active: &'active_walks Mutex<BTreeSet<PageWalkKey>>,
    pub(super) key: PageWalkKey,
}

impl Drop for ActivePageWalk<'_> {
    fn drop(&mut self) {
        if let Ok(mut active) = self.active.lock() {
            active.remove(&self.key);
        }
    }
}

/// The progress rule the buffered `sync` and `read_snapshot` walks share, so
/// neither can spin the way the outbox walk and
/// [`complete_trial`](RemoteStorage::complete_trial) already refuse to.
///
/// [`Storage::sync`] returns trial deltas in strictly increasing sequence
/// order, and a page that carries deltas reports the last one as its cursor,
/// so such a page must move the cursor past every earlier page. A page with no
/// delta (snapshot side state and outbox records, which report the walk's
/// starting cursor) must carry at least one previously unseen item or advance
/// the cursor. Either way the walk reads at most [`MAX_WALK_PAGES`] pages.
#[derive(Debug)]
pub(super) struct WalkProgress {
    walk: &'static str,
    cursor: Cursor,
    pages: usize,
}

impl WalkProgress {
    /// Starts the guard for a walk that begins at `cursor`.
    pub(super) const fn new(walk: &'static str, cursor: Cursor) -> Self {
        Self {
            walk,
            cursor,
            pages: 0,
        }
    }

    /// Admits one page that announced `more`, positioned at `cursor` and
    /// carrying `deltas` trial deltas plus `others` previously unseen
    /// side-state and outbox items.
    pub(super) fn admit(&mut self, cursor: Cursor, deltas: usize, others: usize) -> Result<()> {
        self.pages = self.pages.saturating_add(1);
        if self.pages >= MAX_WALK_PAGES {
            return Err(Error::Storage(format!(
                "remote: {} walk did not finish within {MAX_WALK_PAGES} pages",
                self.walk
            )));
        }
        if cursor <= self.cursor && (deltas != 0 || others == 0) {
            // Refuse to spin: the next request would resume where this one
            // did, so a server that cannot advance must say so.
            return Err(Error::Storage(format!(
                "remote: {} walk stalled at cursor {cursor}",
                self.walk
            )));
        }
        self.cursor = self.cursor.max(cursor);
        Ok(())
    }
}

/// Keeps only the latest-sequence entry of each trial, in sequence order.
///
/// Pages are read one after another from one immutable server session, so a
/// trial cannot be mixed with a later revision. A backend is still allowed to
/// return duplicate sequence entries; the latest entry wins.
pub(super) fn keep_latest_per_trial(deltas: &mut Vec<TrialDelta>) {
    deltas.sort_unstable_by_key(|delta| delta.seq);
    let mut latest: BTreeMap<TrialId, usize> = BTreeMap::new();
    for (index, delta) in deltas.iter().enumerate() {
        latest.insert(delta.trial.id, index);
    }
    if latest.len() != deltas.len() {
        let mut keep: BTreeSet<usize> = latest.into_values().collect();
        let mut index = 0;
        deltas.retain(|_| {
            let included = keep.remove(&index);
            index += 1;
            included
        });
    }
}

/// Adds one received window of intermediate reports to a reassembled trial's
/// encoded size and returns the new size, refusing it past `limit`.
///
/// The size is the reports' share of what the server charges when it admits
/// the trial to a page session: each row as encoded plus the comma joining it
/// to the previous one. The window's own `[` and `]` are not the trial's. The
/// server charges the encoded head too, so a default server refuses a trial
/// near the limit before this bound is reached; the bound is what holds when
/// the server's own limit was raised.
pub(super) fn admit_reports(
    retained: usize,
    window: &[(u64, Vec<WireF64>)],
    limit: usize,
) -> Result<usize> {
    if window.is_empty() {
        return Ok(retained);
    }
    let bytes = wire::encoded_len(&window)
        .map_err(|error| Error::Storage(format!("remote: trial report sizing failed: {error}")))?;
    let retained = retained
        .saturating_add(bytes.saturating_sub(2))
        .saturating_add(usize::from(retained != 0));
    if retained > limit {
        return Err(Error::ResourceLimit {
            resource: TRIAL_REPORT_BYTES_RESOURCE.to_owned(),
            limit,
        });
    }
    Ok(retained)
}

#[derive(Debug)]
pub(super) struct SnapshotPage {
    pub(super) deltas: Vec<TrialDelta>,
    pub(super) cursor: Cursor,
    pub(super) states: BTreeMap<Scope, StateBlob>,
    pub(super) outboxes: Vec<OutboxRecord>,
    pub(super) consistency: SnapshotConsistency,
    pub(super) more: bool,
    pub(super) session: Option<PageToken>,
}

/// Paged reads, reassembled so the public
/// [`Storage`](atune_core::storage::Storage) surface never leaks the wire's
/// windows.
impl RemoteStorage {
    /// Asks for one `sync` page and completes every trial it truncated. The
    /// returned token is the server-pinned session for the next page, if any.
    pub(super) fn sync_page(
        &self,
        study: StudyId,
        cursor: Cursor,
        limit: PageLimit,
        session: Option<PageToken>,
    ) -> Result<(SyncPage, Option<PageToken>)> {
        let Payload::Sync {
            deltas: chunks,
            cursor,
            more,
            session,
        } = self.call(&Request::Sync {
            study,
            cursor,
            limit,
            session,
        })?
        else {
            return Err(super::unexpected("sync"));
        };

        if more && session.is_none() {
            return Err(Error::Storage(
                "remote: sync page was incomplete without a page token".to_owned(),
            ));
        }
        if !more && session.is_some() {
            return Err(Error::Storage(
                "remote: complete sync page carried an unexpected page token".to_owned(),
            ));
        }

        let mut deltas = Vec::with_capacity(chunks.len());
        for delta in chunks {
            deltas.push(TrialDelta::new(
                delta.seq,
                self.complete_trial(delta.chunk, limit)?,
            ));
        }
        Ok((
            SyncPage {
                deltas,
                cursor,
                more,
            },
            session,
        ))
    }

    /// Walks every `sync` page from `cursor` within one server session and
    /// returns the concatenated deltas and the final cursor. A page-restart
    /// error is counted when the caller may still restart (`may_restart`).
    pub(super) fn walk_sync_pages(
        &self,
        study: StudyId,
        cursor: Cursor,
        may_restart: bool,
    ) -> Result<(Vec<TrialDelta>, Cursor)> {
        let limit = PageLimit::default();
        let mut deltas: Vec<TrialDelta> = Vec::new();
        let mut at = cursor;
        let mut session = None;
        let mut progress = WalkProgress::new("sync", cursor);
        loop {
            let (page, next_session) = match self.sync_page(study, at, limit, session) {
                Ok(next) => next,
                Err(error) => {
                    if may_restart && super::is_page_restart(&error) {
                        super::record_page_restart();
                    }
                    return Err(error);
                }
            };
            if page.more {
                progress.admit(page.cursor, page.deltas.len(), 0)?;
            }
            at = page.cursor;
            session = next_session;
            deltas.extend(page.deltas);
            if !page.more {
                return Ok((deltas, at));
            }
        }
    }

    /// Asks for one canonical storage-snapshot page and completes every trial
    /// chunk it truncated. The page token remains private to this walk.
    pub(super) fn snapshot_page(
        &self,
        request: SnapshotRequestRepr,
        limit: PageLimit,
        session: Option<PageToken>,
    ) -> Result<SnapshotPage> {
        let Payload::Snapshot(page) = self.call(&Request::Snapshot {
            request,
            limit,
            session,
        })?
        else {
            return Err(super::unexpected("read_snapshot"));
        };
        validate_snapshot_session(page.more, page.session)?;
        let mut deltas = Vec::with_capacity(page.deltas.len());
        for delta in page.deltas {
            deltas.push(TrialDelta::new(
                delta.seq,
                self.complete_trial(delta.chunk, limit)?,
            ));
        }
        let outboxes: Vec<_> = page
            .outboxes
            .into_iter()
            .map(TryInto::try_into)
            .collect::<Result<_>>()?;
        Ok(SnapshotPage {
            deltas,
            cursor: page.cursor,
            states: page.states.into_iter().collect(),
            outboxes,
            consistency: page.consistency.into(),
            more: page.more,
            session: page.session,
        })
    }

    /// Fills in a chunk's missing intermediates, one bounded frame at a time.
    ///
    /// The head is pinned from the first frame received, and every continuation
    /// must carry the same immutable metadata and total length. A trial being
    /// written while it is read therefore cannot produce a mixed head or a
    /// mixed intermediate prefix.
    ///
    /// The reports are admitted against the bound a default server applies
    /// before it pages a trial at all, [`DEFAULT_MAX_PAGE_SESSION_BYTES`] of
    /// encoded reports: a declared total that could not fit it even at one byte
    /// per report is refused before any continuation is requested, and every
    /// window received is measured, so the number of frames is bounded too.
    pub(super) fn complete_trial(
        &self,
        chunk: TrialChunkRepr,
        limit: PageLimit,
    ) -> Result<FrozenTrial> {
        if chunk.is_complete() {
            return complete_unpaged_trial(chunk);
        }
        let walk = TrialWalk::start(chunk)?;
        self.continue_trial(walk, limit)
    }

    fn continue_trial(&self, mut walk: TrialWalk, limit: PageLimit) -> Result<FrozenTrial> {
        loop {
            let from = walk.intermediates.len() as u64;
            let Payload::Trial(next) = self.call(&Request::GetTrial {
                trial: walk.trial,
                from,
                limit,
                session: Some(walk.token),
            })?
            else {
                return Err(super::unexpected("get_trial"));
            };
            let (complete, window) = validate_trial_chunk(
                walk.trial,
                &walk.expected_head,
                next,
                from,
                walk.total,
                walk.token,
            )?;
            walk.retained = admit_reports(walk.retained, &window, DEFAULT_MAX_PAGE_SESSION_BYTES)?;
            walk.intermediates.extend(window);
            if complete {
                return Ok(walk.finish());
            }
        }
    }
}

fn complete_unpaged_trial(chunk: TrialChunkRepr) -> Result<FrozenTrial> {
    if chunk.session.is_some() {
        return Err(Error::Storage(
            "remote: complete trial chunk carried an unexpected page token".to_owned(),
        ));
    }
    Ok(chunk.trial.into())
}

struct TrialWalk {
    trial: TrialId,
    token: PageToken,
    total: u64,
    expected_head: FrozenTrialRepr,
    intermediates: Vec<(u64, Vec<WireF64>)>,
    retained: usize,
}

impl TrialWalk {
    fn start(chunk: TrialChunkRepr) -> Result<Self> {
        let trial = chunk.trial_id();
        if chunk.from != 0 {
            return Err(Error::Storage(format!(
                "remote: trial {trial} walk started at intermediate {}",
                chunk.from
            )));
        }
        let token = chunk.session.ok_or_else(|| {
            Error::Storage(format!(
                "remote: trial {trial} chunk was incomplete without a page token"
            ))
        })?;
        let total = chunk.total;
        if total > DEFAULT_MAX_PAGE_SESSION_BYTES as u64 {
            return Err(Error::ResourceLimit {
                resource: TRIAL_REPORT_BYTES_RESOURCE.to_owned(),
                limit: DEFAULT_MAX_PAGE_SESSION_BYTES,
            });
        }
        let (head, intermediates) = chunk.split();
        let retained = admit_reports(0, &intermediates, DEFAULT_MAX_PAGE_SESSION_BYTES)?;
        // `head` has no intermediates after `split`; retain the immutable
        // metadata separately so every follow-up chunk is checked against the
        // same server-materialized revision.
        let expected_head = head;
        Ok(Self {
            trial,
            token,
            total,
            expected_head,
            intermediates,
            retained,
        })
    }

    fn finish(self) -> FrozenTrial {
        let mut whole = FrozenTrial::from(self.expected_head);
        whole.intermediates = self
            .intermediates
            .into_iter()
            .map(|(step, values)| Intermediate {
                step,
                values: WireF64::unwrap_all(&values),
            })
            .collect();
        whole
    }
}

fn validate_trial_chunk(
    trial: TrialId,
    expected_head: &FrozenTrialRepr,
    next: TrialChunkRepr,
    from: u64,
    total: u64,
    token: PageToken,
) -> Result<(bool, TrialWindow)> {
    validate_trial_identity(trial, expected_head, &next, from, total)?;
    let complete = next.is_complete();
    validate_trial_progress(trial, &next, from, token, complete)?;
    let (_head, window) = next.split();
    Ok((complete, window))
}

fn validate_trial_identity(
    trial: TrialId,
    expected_head: &FrozenTrialRepr,
    next: &TrialChunkRepr,
    from: u64,
    total: u64,
) -> Result<()> {
    if next.from != from {
        return Err(Error::Storage(format!(
            "remote: trial {trial} chunk resumed at {} instead of {from}",
            next.from
        )));
    }
    if next.total != total {
        return Err(Error::Storage(format!(
            "remote: trial {trial} immutable length changed from {total} to {}",
            next.total
        )));
    }
    if !next.trial.same_head(expected_head) {
        return Err(Error::Storage(format!(
            "remote: trial {trial} page chunks belong to different revisions"
        )));
    }
    Ok(())
}

fn validate_trial_progress(
    trial: TrialId,
    next: &TrialChunkRepr,
    from: u64,
    token: PageToken,
    complete: bool,
) -> Result<()> {
    if next.is_empty() && !complete {
        // Refuse to spin: a server that cannot advance must say so.
        return Err(Error::Storage(format!(
            "remote: trial {trial} stalled at intermediate {from} of {}",
            next.total
        )));
    }
    if !complete && next.session != Some(token) {
        return Err(Error::Storage(format!(
            "remote: trial {trial} continuation changed page session"
        )));
    }
    if next.next_from() > next.total {
        return Err(Error::Storage(format!(
            "remote: trial {trial} chunk advanced past immutable length"
        )));
    }
    Ok(())
}

fn validate_snapshot_session(more: bool, session: Option<PageToken>) -> Result<()> {
    if more && session.is_none() {
        return Err(Error::Storage(
            "remote: snapshot page was incomplete without a page token".to_owned(),
        ));
    }
    if !more && session.is_some() {
        return Err(Error::Storage(
            "remote: complete snapshot page carried an unexpected page token".to_owned(),
        ));
    }
    Ok(())
}

impl RemoteStorage {
    /// Looks up a continuation only when its complete public walk identity
    /// matches. A token for the same study/cursor but a different page shape
    /// belongs to another walk and is therefore a typed conflict, not a best
    /// effort guess.
    pub(super) fn page_session_for(&self, key: PageWalkKey) -> Result<Option<PageToken>> {
        let sessions = self
            .page_sessions
            .lock()
            .map_err(|_| super::poisoned_lock("page sessions"))?;
        if let Some(token) = sessions.get(&key).copied() {
            return Ok(Some(token));
        }
        if sessions
            .keys()
            .any(|candidate| candidate.study == key.study && candidate.cursor == key.cursor)
        {
            return Err(Error::Conflict(
                "remote sync page cursor is already owned by a walk with a different page limit"
                    .to_owned(),
            ));
        }
        Ok(None)
    }

    /// Retains one continuation token without aliasing a different walk.
    ///
    /// The map is intentionally bounded by refusing a new continuation when
    /// full. Evicting a token would make the next two-argument call
    /// indistinguishable from a fresh walk and could make a caller append a
    /// new revision to already collected pages. Existing tokens remain usable;
    /// the caller that hit the bound can discard its partial result and retry
    /// from its original cursor after one walk finishes.
    pub(super) fn retain_page_session(&self, key: PageWalkKey, token: PageToken) -> Result<()> {
        let mut sessions = self
            .page_sessions
            .lock()
            .map_err(|_| super::poisoned_lock("page sessions"))?;
        if sessions
            .keys()
            .any(|candidate| candidate.study == key.study && candidate.cursor == key.cursor)
        {
            tracing::debug!(
                target: "atune::remote",
                event = "client_page_session_ambiguity",
                operation = OperationId::next().get(),
                "remote page continuation cursor belongs to another walk"
            );
            return Err(Error::Conflict(
                "remote sync page cursor would alias another walk; restart from the original cursor"
                    .to_owned(),
            ));
        }
        if sessions.len() >= MAX_CLIENT_PAGE_SESSIONS {
            tracing::debug!(
                target: "atune::remote",
                event = "client_page_session_bound",
                operation = OperationId::next().get(),
                "remote client page-session bound reached"
            );
            return Err(Error::Storage(
                "remote client page-session bound reached; finish an existing walk before starting another"
                    .to_owned(),
            ));
        }
        sessions.insert(key, token);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta};

    use crate::remote::wire::{FrozenTrialRepr, PageToken, TrialChunkRepr, WireF64};

    fn delta(seq: u64, trial: u64) -> TrialDelta {
        TrialDelta::new(
            seq,
            FrozenTrial::new(
                TrialId::new(trial),
                TrialNumber::new(trial),
                StudyId::new(0),
                seq,
            ),
        )
    }

    fn seq_and_trial(deltas: &[TrialDelta]) -> Vec<(u64, u64)> {
        deltas
            .iter()
            .map(|delta| (delta.seq, delta.trial.id.get()))
            .collect()
    }

    #[test]
    fn keep_latest_per_trial_orders_by_sequence_and_drops_superseded_entries() {
        let mut deltas = vec![
            delta(5, 1),
            delta(2, 2),
            delta(1, 1),
            delta(4, 3),
            delta(3, 2),
        ];
        super::keep_latest_per_trial(&mut deltas);
        assert_eq!(
            seq_and_trial(&deltas),
            vec![(3, 2), (4, 3), (5, 1)],
            "each trial keeps only its highest-sequence entry, in sequence order"
        );
    }

    #[test]
    fn keep_latest_per_trial_keeps_distinct_trials_and_sorts_them() {
        let mut deltas = vec![delta(9, 7), delta(3, 8)];
        super::keep_latest_per_trial(&mut deltas);
        assert_eq!(
            seq_and_trial(&deltas),
            vec![(3, 8), (9, 7)],
            "distinct trials all survive, sorted by sequence"
        );
    }

    #[test]
    fn trial_walk_admits_initial_reports_from_zero_retained_bytes() {
        let mut trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), StudyId::new(0), 0);
        trial.intermediates.push(Intermediate {
            step: 1,
            values: vec![2.5],
        });
        let window = vec![(1, WireF64::wrap_all(&[2.5]))];
        let expected_retained = super::wire::encoded_len(&window).unwrap() - 2;
        let chunk = TrialChunkRepr {
            trial: FrozenTrialRepr::from(trial),
            from: 0,
            total: 1,
            session: Some(PageToken::new(7, 1)),
        };

        let walk = super::TrialWalk::start(chunk).unwrap();

        assert_eq!(
            walk.retained, expected_retained,
            "the first report window is charged without a prior comma"
        );
    }

    #[test]
    fn empty_complete_trial_chunk_is_not_a_stalled_continuation() {
        let trial_id = TrialId::new(1);
        let chunk = TrialChunkRepr {
            trial: FrozenTrialRepr::from(FrozenTrial::new(
                trial_id,
                TrialNumber::new(0),
                StudyId::new(0),
                0,
            )),
            from: 0,
            total: 0,
            session: None,
        };

        let result = super::validate_trial_progress(
            trial_id,
            &chunk,
            0,
            PageToken::new(7, 1),
            chunk.is_complete(),
        );

        result.expect("a complete empty chunk is valid");
    }
}
