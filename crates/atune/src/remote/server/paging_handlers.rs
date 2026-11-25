//! bounded snapshot and sync paging.

use super::page_session::PageSessionBorrow;
use super::{
    ActiveTrialProgress, ChunkWork, Error, PAGE_ITEM_TOO_LARGE_PREFIX, PageSessionCache,
    PageSessionData, PageSessionProgress, PageToken, Payload, Result, Serialize, SnapshotPageRepr,
    SnapshotRequest, SnapshotRequestRepr, Storage, StorageSnapshot, StudyId, TrialId, io,
};
use crate::remote::wire;
use crate::remote::wire::{
    LifecycleOutboxRecordRepr, PageLimit, TrialChunkRepr, TrialDeltaChunkRepr,
};
use atune_core::storage::{Cursor, Scope};
use atune_core::trial::{FrozenTrial, TrialDelta};

/// Keeps an item-size refusal typed all the way to the client. Other sizing
/// failures retain the broader diagnostic context used by the server.
pub(super) fn page_sizing_error(error: &io::Error) -> Error {
    if wire::is_page_item_too_large(error) {
        Error::Storage(error.to_string())
    } else {
        Error::Storage(format!("remote page sizing failed: {error}"))
    }
}

pub(super) fn page_item_error(kind: &str, item_bytes: usize, budget: usize) -> Error {
    Error::Storage(format!(
        "{PAGE_ITEM_TOO_LARGE_PREFIX}: {kind} is {item_bytes} encoded bytes, page budget is {budget}"
    ))
}

/// The storage error for a page session whose encoded size could not be
/// measured.
pub(super) fn session_sizing_error(error: &io::Error) -> Error {
    Error::Storage(format!("remote page session sizing failed: {error}"))
}

/// Measures every component retained by one canonical snapshot session. The
/// backend has already materialized the revision; this second pass controls
/// how much of that revision the server is willing to retain for a paged
/// client, without allocating one encoded monolith just to measure it.
pub(super) fn snapshot_session_bytes(snapshot: &StorageSnapshot) -> Result<usize> {
    let mut bytes =
        wire::encoded_len(&snapshot.cursor()).map_err(|error| session_sizing_error(&error))?;
    for delta in snapshot.deltas() {
        bytes = bytes.saturating_add(
            wire::encoded_len_trial_delta(delta)
                .map_err(|error| session_sizing_error(&error))?
                .saturating_add(1),
        );
    }
    for (scope, blob) in snapshot.states() {
        bytes = bytes.saturating_add(
            wire::encoded_len(&(scope, blob))
                .map_err(|error| session_sizing_error(&error))?
                .saturating_add(1),
        );
    }
    for outbox in snapshot.outboxes() {
        let repr = LifecycleOutboxRecordRepr::from(outbox.clone());
        bytes = bytes.saturating_add(
            wire::encoded_len(&repr)
                .map_err(|error| session_sizing_error(&error))?
                .saturating_add(1),
        );
    }
    Ok(bytes)
}

/// Structural work observed while making one remote page. These are counters,
/// not latency or throughput claims; they make indexed continuation and
/// lock-scope behavior inspectable in tests and diagnostics.
#[derive(Debug, Default)]
pub(super) struct PageWork {
    page_lookups: usize,
    cloned_items: usize,
    encoded_components: usize,
    report_rows_scanned: usize,
    report_rows_emitted: usize,
}

impl PageWork {
    fn merge_chunk(&mut self, work: ChunkWork) {
        self.cloned_items = self
            .cloned_items
            .saturating_add(work.trial_heads_cloned)
            .saturating_add(work.report_rows_cloned);
        self.encoded_components = self
            .encoded_components
            .saturating_add(work.encoded_components);
        self.report_rows_scanned = self
            .report_rows_scanned
            .saturating_add(work.report_rows_scanned);
        self.report_rows_emitted = self
            .report_rows_emitted
            .saturating_add(work.report_rows_cloned);
    }

    fn emit(self, kind: &'static str) {
        tracing::debug!(
            target: "atune::remote",
            event = "page_work",
            page_kind = kind,
            page_lookups = self.page_lookups,
            cloned_items = self.cloned_items,
            encoded_components = self.encoded_components,
            report_rows_scanned = self.report_rows_scanned,
            report_rows_emitted = self.report_rows_emitted,
            "remote page structural work"
        );
    }
}

pub(super) fn encoded_page_len<T: Serialize>(value: &T, work: &mut PageWork) -> io::Result<usize> {
    work.encoded_components = work.encoded_components.saturating_add(1);
    wire::encoded_len(value)
}

/// The byte accounting of the side entries (states, outbox records) one
/// snapshot page takes after its trial deltas.
struct PageFill {
    budget: usize,
    used: usize,
    has_item: bool,
}

impl PageFill {
    /// Whether an entry of `entry_bytes` joins the page. An entry no page can
    /// carry is an error when it would be the page's first item, and otherwise
    /// ends the page so the next one reports it.
    fn admit(&mut self, kind: &str, entry_bytes: usize) -> Result<bool> {
        if entry_bytes > self.budget && !self.has_item {
            return Err(page_item_error(kind, entry_bytes, self.budget));
        }
        if self.used.saturating_add(entry_bytes) > self.budget {
            return Ok(false);
        }
        self.used = self.used.saturating_add(entry_bytes);
        self.has_item = true;
        Ok(true)
    }
}

/// The encoded size one side entry adds to a page.
fn side_entry_bytes<T: Serialize>(entry: &T, work: &mut PageWork) -> Result<usize> {
    Ok(encoded_page_len(entry, work)
        .map_err(|err| Error::Storage(format!("remote page sizing failed: {err}")))?
        .saturating_add(1))
}

/// Advances `next_state` over the state slots that fit the page.
fn take_states(
    snapshot: &StorageSnapshot,
    state_scopes: &[Scope],
    next_state: &mut usize,
    fill: &mut PageFill,
    work: &mut PageWork,
) -> Result<()> {
    while let Some(scope) = state_scopes.get(*next_state) {
        let Some(blob) = snapshot.states().get(scope) else {
            break;
        };
        let entry_bytes = side_entry_bytes(&(scope, blob), work)?;
        if !fill.admit("snapshot state", entry_bytes)? {
            break;
        }
        *next_state += 1;
    }
    Ok(())
}

/// Advances `next_outbox` over the outbox records that fit the page.
fn take_outboxes(
    snapshot: &StorageSnapshot,
    next_outbox: &mut usize,
    fill: &mut PageFill,
    work: &mut PageWork,
) -> Result<()> {
    while let Some(entry) = snapshot.outboxes().get(*next_outbox) {
        let repr = LifecycleOutboxRecordRepr::from(entry.clone());
        let entry_bytes = side_entry_bytes(&repr, work)?;
        if !fill.admit("snapshot outbox", entry_bytes)? {
            break;
        }
        *next_outbox += 1;
    }
    Ok(())
}

/// Whether a page that took `taken` trials is still under its trial bound, so
/// side entries may follow them.
fn trials_left(limit: PageLimit, taken: usize) -> bool {
    limit.trials() == 0 || taken < limit.trials()
}

/// Whether any delta, state slot or outbox record is left past the positions
/// a snapshot page stopped at.
fn snapshot_has_more(
    snapshot: &StorageSnapshot,
    state_scopes: &[Scope],
    next_delta: usize,
    next_state: usize,
    next_outbox: usize,
) -> bool {
    next_delta < snapshot.deltas().len()
        || next_state < state_scopes.len()
        || next_outbox < snapshot.outboxes().len()
}

/// Checks a snapshot continuation: the same request and limit, and no trial
/// left half served.
fn check_snapshot_resume(same_request: bool, trial_incomplete: bool) -> Result<()> {
    if !same_request {
        return Err(Error::Conflict(
            "remote snapshot page token was used with a different request or page limit".to_owned(),
        ));
    }
    if trial_incomplete {
        return Err(Error::Conflict(
            "remote snapshot page has an incomplete trial; finish its chunk first".to_owned(),
        ));
    }
    Ok(())
}

/// Builds a snapshot page while holding only this session's progress mutex.
/// The cache metadata lock is not involved in chunk construction, cloning, or
/// encoding.
pub(super) fn build_snapshot_page(
    data: &PageSessionData,
    progress: &mut PageSessionProgress,
    request_repr: &SnapshotRequestRepr,
    limit: PageLimit,
    token: PageToken,
    work: &mut PageWork,
) -> Result<Payload> {
    let PageSessionData::Snapshot {
        snapshot,
        start_cursor,
        request: session_request,
        limit: session_limit,
        state_scopes,
    } = data
    else {
        return Err(Error::Conflict(
            "remote page token is not for a storage snapshot".to_owned(),
        ));
    };
    let PageSessionProgress::Snapshot {
        next_delta,
        active,
        next_state,
        next_outbox,
    } = progress
    else {
        return Err(Error::Conflict(
            "remote page token is not for a storage snapshot".to_owned(),
        ));
    };
    check_snapshot_resume(
        session_request == request_repr && *session_limit == limit,
        active.is_some(),
    )?;

    let (deltas, used, last_seq) =
        page_trial_deltas(snapshot.deltas(), next_delta, active, limit, token, work)?;

    // Side state is finite in the backend contract, but a study can request
    // many named slots. Include it in the same byte budget and continue it on
    // later pages so one response never grows with the selector set.
    let state_start = *next_state;
    let outbox_start = *next_outbox;
    if active.is_none() && trials_left(limit, deltas.len()) {
        let mut fill = PageFill {
            budget: limit.budget(),
            used,
            has_item: !deltas.is_empty(),
        };
        take_states(snapshot, state_scopes, next_state, &mut fill, work)
            .and_then(|()| take_outboxes(snapshot, next_outbox, &mut fill, work))?;
    }

    let more = active.is_some()
        || snapshot_has_more(
            snapshot,
            state_scopes,
            *next_delta,
            *next_state,
            *next_outbox,
        );
    let response_cursor = if more {
        last_seq.map_or(*start_cursor, Cursor::new)
    } else {
        snapshot.cursor()
    };
    let states: Vec<_> = state_scopes[state_start..*next_state]
        .iter()
        .filter_map(|scope| {
            snapshot
                .states()
                .get(scope)
                .map(|blob| (scope.clone(), blob.clone()))
        })
        .collect();
    work.cloned_items = work.cloned_items.saturating_add(states.len());
    let outboxes: Vec<_> = snapshot.outboxes()[outbox_start..*next_outbox]
        .iter()
        .cloned()
        .map(LifecycleOutboxRecordRepr::from)
        .collect();
    work.cloned_items = work.cloned_items.saturating_add(outboxes.len());
    Ok(Payload::Snapshot(SnapshotPageRepr {
        deltas,
        cursor: response_cursor,
        states,
        outboxes,
        consistency: snapshot.consistency().into(),
        more,
        session: more.then_some(token),
    }))
}

/// Materializes and serves one page of a canonical storage snapshot. All
/// deltas, requested state, and outbox records come from the one backend
/// `read_snapshot` call retained in the page session. A follow-up `GetTrial`
/// uses the same token while a delta's report history is split.
///
/// Reading the whole snapshot before page one is deliberate: the [`Storage`]
/// seam has no retained read epoch, so a page read from the backend later
/// would see writes made after page one and could no longer carry the
/// snapshot's `Atomic` consistency marker.
pub(super) fn page_snapshot(
    backend: &dyn Storage,
    sessions: &PageSessionCache,
    request: &SnapshotRequestRepr,
    limit: PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    let request_repr = request.clone();
    let (token, session, initial) = match token {
        Some(token) => (token, sessions.borrow(token)?, false),
        None => match start_snapshot_session(backend, sessions, request, limit)? {
            SnapshotStart::Empty(page) => return Ok(*page),
            SnapshotStart::Session(token, session) => (token, session, true),
        },
    };
    serve_snapshot_page(sessions, token, &session, initial, &request_repr, limit)
}

/// Builds one page from a snapshot session and ends the session with its
/// last page, or with a first page that failed.
fn serve_snapshot_page(
    sessions: &PageSessionCache,
    token: PageToken,
    session: &PageSessionBorrow,
    initial: bool,
    request_repr: &SnapshotRequestRepr,
    limit: PageLimit,
) -> Result<Payload> {
    let mut work = PageWork {
        page_lookups: usize::from(!initial),
        ..PageWork::default()
    };
    let result = {
        let mut progress = session.lock_progress()?;
        build_snapshot_page(
            &session.data,
            &mut progress,
            request_repr,
            limit,
            token,
            &mut work,
        )
    };
    let finished = match &result {
        Ok(Payload::Snapshot(page)) => !page.more,
        Ok(_) => false,
        Err(_) => initial,
    };
    if finished {
        sessions.remove(token)?;
    }
    work.emit("snapshot");
    result
}

/// What reading a snapshot for page one yields: the whole answer when there
/// is nothing to page, or the session its pages are served from.
enum SnapshotStart {
    Empty(Box<Payload>),
    Session(PageToken, PageSessionBorrow),
}

/// Reads the snapshot once and retains it as a page session.
fn start_snapshot_session(
    backend: &dyn Storage,
    sessions: &PageSessionCache,
    request_repr: &SnapshotRequestRepr,
    limit: PageLimit,
) -> Result<SnapshotStart> {
    let request: SnapshotRequest = request_repr.clone().into();
    let start_cursor = request.cursor();
    let snapshot = backend.read_snapshot(&request)?;
    let state_scopes: Vec<Scope> = snapshot.states().keys().cloned().collect();
    let bytes = snapshot_session_bytes(&snapshot)?;
    if snapshot.deltas().is_empty()
        && snapshot.states().is_empty()
        && snapshot.outboxes().is_empty()
    {
        return Ok(SnapshotStart::Empty(Box::new(Payload::Snapshot(
            SnapshotPageRepr {
                deltas: Vec::new(),
                cursor: snapshot.cursor(),
                states: Vec::new(),
                outboxes: Vec::new(),
                consistency: snapshot.consistency().into(),
                more: false,
                session: None,
            },
        ))));
    }
    let (token, session) = sessions.insert_borrowed(
        PageSessionData::Snapshot {
            snapshot,
            start_cursor,
            request: request_repr.clone(),
            limit,
            state_scopes,
        },
        bytes,
    )?;
    Ok(SnapshotStart::Session(token, session))
}

/// The deltas one sync page reads from the backend: the requested trial bound,
/// or the wire default when the peer asked for no bound, so a page is always
/// one bounded backend read. The byte budget still shapes the page.
fn sync_read_bound(limit: PageLimit) -> usize {
    match limit.trials() {
        0 => wire::DEFAULT_PAGE_TRIALS as usize,
        trials => trials,
    }
}

/// What a sync page continues from: the walk's epoch and the deltas the
/// previous page retained but did not serve.
struct SyncResume {
    epoch: Cursor,
    retained: Vec<TrialDelta>,
}

/// Checks a continuation token against the request and takes what its page
/// retained. The session itself is removed only once the next page is built.
fn resume_sync(
    sessions: &PageSessionCache,
    token: PageToken,
    study: StudyId,
    cursor: Cursor,
    limit: PageLimit,
) -> Result<SyncResume> {
    let session = sessions.borrow(token)?;
    let PageSessionData::Sync {
        study: session_study,
        limit: session_limit,
        epoch,
        resume_cursor,
        deltas,
    } = &*session.data
    else {
        return Err(Error::Conflict(
            "remote page token is for a trial, not a sync feed".to_owned(),
        ));
    };
    let progress = session.lock_progress()?;
    let PageSessionProgress::Sync { next, active } = &*progress else {
        return Err(Error::Conflict(
            "remote page token is for a trial, not a sync feed".to_owned(),
        ));
    };
    if *session_study != study || *session_limit != limit || *resume_cursor != cursor {
        return Err(Error::Conflict(
            "remote sync page token was used with a different cursor, study, or page limit"
                .to_owned(),
        ));
    }
    if active.is_some() {
        return Err(Error::Conflict(
            "remote sync page has an incomplete trial; finish its chunk first".to_owned(),
        ));
    }
    Ok(SyncResume {
        epoch: *epoch,
        retained: deltas.get(*next..).unwrap_or_default().to_vec(),
    })
}

/// The deltas one page may serve: what the previous page retained, then one
/// bounded backend read after `cursor`, cut at the walk's epoch. Returns them
/// with whether anything at or before the epoch is left past them.
fn read_sync_batch(
    backend: &dyn Storage,
    study: StudyId,
    cursor: Cursor,
    limit: PageLimit,
    resume: SyncResume,
) -> Result<(Vec<TrialDelta>, bool)> {
    let bound = sync_read_bound(limit);
    let mut deltas = resume.retained;
    if deltas.len() >= bound {
        return Ok((deltas, true));
    }
    let page = backend.sync_limited(study, cursor, bound - deltas.len())?;
    let (read, before) = (page.deltas.len(), deltas.len());
    deltas.extend(
        page.deltas
            .into_iter()
            .take_while(|delta| delta.seq <= resume.epoch.get()),
    );
    let cut_at_epoch = deltas.len() - before < read;
    Ok((deltas, page.more && !cut_at_epoch))
}

/// What one served sync page leaves for the next: the incomplete trial first,
/// if any, then the unserved deltas sharing the last served sequence, which a
/// cursor cannot point inside. Everything later is read again from the
/// backend. Returns the retained deltas and their starting progress.
fn retain_after_page(
    mut deltas: Vec<TrialDelta>,
    next: usize,
    active: Option<ActiveTrialProgress>,
    last_seq: Option<u64>,
) -> (Vec<TrialDelta>, PageSessionProgress) {
    let ties = last_seq.map_or(0, |seq| {
        deltas[next..]
            .iter()
            .take_while(|delta| delta.seq == seq)
            .count()
    });
    let mut retained: Vec<_> = deltas.drain(next..next + ties).collect();
    let progress = match active {
        Some(active) => {
            retained.insert(0, deltas.swap_remove(active.index));
            PageSessionProgress::Sync {
                next: 1,
                active: Some(ActiveTrialProgress {
                    index: 0,
                    next_from: active.next_from,
                }),
            }
        }
        None => PageSessionProgress::Sync {
            next: 0,
            active: None,
        },
    };
    (retained, progress)
}

/// Where a sync page starts: a continuation's checked session, or a new walk
/// whose epoch is pinned before any trial is read.
fn begin_sync(
    backend: &dyn Storage,
    sessions: &PageSessionCache,
    token: Option<PageToken>,
    study: StudyId,
    cursor: Cursor,
    limit: PageLimit,
) -> Result<SyncResume> {
    match token {
        Some(token) => resume_sync(sessions, token, study, cursor, limit),
        None => Ok(SyncResume {
            epoch: backend.sync_head(study)?,
            retained: Vec::new(),
        }),
    }
}

/// What every page of one sync walk shares.
#[derive(Clone, Copy)]
struct SyncWalk {
    study: StudyId,
    limit: PageLimit,
    epoch: Cursor,
}

/// Parks what a served page retained under a fresh token, with its starting
/// progress, and returns that token.
fn park_sync(
    sessions: &PageSessionCache,
    walk: SyncWalk,
    resume_cursor: Cursor,
    retained: Vec<TrialDelta>,
    progress: PageSessionProgress,
) -> Result<PageToken> {
    let bytes =
        wire::encoded_len_trial_deltas(&retained).map_err(|error| session_sizing_error(&error))?;
    let data = PageSessionData::Sync {
        study: walk.study,
        limit: walk.limit,
        epoch: walk.epoch,
        resume_cursor,
        deltas: retained,
    };
    let (token, session) = sessions.insert_borrowed(data, bytes)?;
    *session.lock_progress()? = progress;
    Ok(token)
}

/// Ends the session a continuation page was served from, once its successor
/// is built. A first page has none.
fn end_served_session(sessions: &PageSessionCache, token: Option<PageToken>) -> Result<()> {
    match token {
        Some(token) => sessions.remove(token).map(drop),
        None => Ok(()),
    }
}

/// Points every chunk that continues in a session at the continuation token.
fn stamp_session(chunks: &mut [TrialDeltaChunkRepr], token: PageToken) {
    for chunk in chunks {
        if chunk.chunk.session.is_some() {
            chunk.chunk.session = Some(token);
        }
    }
}

/// Serves one page of a sync walk at a sequence-bound read epoch.
///
/// Page one pins `epoch = Storage::sync_head`, before any trial is read; each
/// page is then one bounded `sync_limited` read of trials whose latest change
/// is in `(cursor, epoch]`. A trial changed after the epoch is left to the
/// next `sync`, so nothing is lost and a trial already served is never served
/// again at a newer state by the same walk. Between pages the server retains
/// only an incomplete trial and same-sequence tie mates, each under a fresh
/// token, so its memory follows the page bound rather than the study.
pub(super) fn page_sync(
    backend: &dyn Storage,
    sessions: &PageSessionCache,
    study: StudyId,
    cursor: Cursor,
    limit: PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    let resume = begin_sync(backend, sessions, token, study, cursor, limit)?;
    let epoch = resume.epoch;
    let (deltas, backend_more) = read_sync_batch(backend, study, cursor, limit, resume)?;
    let mut work = PageWork {
        page_lookups: usize::from(token.is_some()),
        ..PageWork::default()
    };
    // A placeholder until the continuation, if any, has its own token.
    let pending = PageToken::new(0, 0);
    let (mut next, mut active) = (0, None);
    let (mut chunks, _, last_seq) =
        page_trial_deltas(&deltas, &mut next, &mut active, limit, pending, &mut work)?;
    let unserved = next < deltas.len();
    let (retained, progress) = retain_after_page(deltas, next, active, last_seq);
    let more = active.is_some() || unserved || backend_more;
    end_served_session(sessions, token)?;
    if !more {
        work.emit("sync");
        return Ok(Payload::Sync {
            deltas: chunks,
            cursor: epoch.max(cursor),
            more: false,
            session: None,
        });
    }
    let response_cursor = last_seq.map_or(cursor, Cursor::new);
    let walk = SyncWalk {
        study,
        limit,
        epoch,
    };
    let next_token = park_sync(sessions, walk, response_cursor, retained, progress)?;
    stamp_session(&mut chunks, next_token);
    work.emit("sync");
    Ok(Payload::Sync {
        deltas: chunks,
        cursor: response_cursor,
        more: true,
        session: Some(next_token),
    })
}

/// Materializes and serves one immutable trial page session.
pub(super) fn page_trial(
    backend: &dyn Storage,
    sessions: &PageSessionCache,
    trial: TrialId,
    from: u64,
    limit: PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    match token {
        None => start_trial_page(backend, sessions, trial, from, limit),
        Some(token) => continue_trial_page(sessions, token, trial, from, limit),
    }
}

/// Reads the trial once and serves its first chunk; an incomplete chunk
/// retains the trial as a page session.
fn start_trial_page(
    backend: &dyn Storage,
    sessions: &PageSessionCache,
    trial: TrialId,
    from: u64,
    limit: PageLimit,
) -> Result<Payload> {
    let snapshot = backend.get_trial(trial)?;
    let bytes =
        wire::encoded_len_frozen_trial(&snapshot).map_err(|error| session_sizing_error(&error))?;
    let mut work = PageWork::default();
    let mut chunk = chunk_trial_page(&snapshot, from, limit, &mut work)?;
    if chunk.is_complete() {
        work.emit("trial");
        return Ok(Payload::Trial(chunk));
    }
    let (token, session) = sessions.insert_borrowed(
        PageSessionData::Trial {
            trial: snapshot,
            limit,
        },
        bytes,
    )?;
    advance_trial_chunk(&mut *session.lock_progress()?, chunk.next_from());
    chunk.session = Some(token);
    work.emit("trial");
    Ok(Payload::Trial(chunk))
}

/// One chunk of `trial` starting at report `from`, sized to `limit`.
fn chunk_trial_page(
    trial: &FrozenTrial,
    from: u64,
    limit: PageLimit,
    work: &mut PageWork,
) -> Result<TrialChunkRepr> {
    let mut chunk_work = ChunkWork::default();
    let (chunk, _) =
        wire::chunk_trial_with_work(trial, from, limit, limit.budget(), &mut chunk_work)
            .map_err(|error| page_sizing_error(&error))?;
    work.merge_chunk(chunk_work);
    Ok(chunk)
}

/// Which session payload a chunked trial belongs to, with its delta index.
#[derive(Clone, Copy)]
enum ChunkOwner {
    Trial,
    Sync(usize),
    Snapshot(usize),
}

/// The immutable trial a continuation reads, and where its next chunk starts.
struct TrialResume<'trial> {
    trial: &'trial FrozenTrial,
    owner: ChunkOwner,
    expected_from: u64,
}

/// The delta whose trial a sync or snapshot page left incomplete.
fn active_delta<'trial>(
    kind: &str,
    deltas: &'trial [TrialDelta],
    active: Option<ActiveTrialProgress>,
    limit_matches: bool,
    trial: TrialId,
    owner: fn(usize) -> ChunkOwner,
) -> Result<TrialResume<'trial>> {
    if !limit_matches {
        return Err(Error::Conflict(format!(
            "remote {kind} trial page token was used with a different page limit"
        )));
    }
    let active = active
        .ok_or_else(|| Error::Conflict(format!("remote {kind} page has no active trial chunk")))?;
    let delta = deltas
        .get(active.index)
        .ok_or_else(|| Error::Conflict(format!("remote {kind} page index is invalid")))?;
    if delta.trial.id != trial {
        return Err(Error::Conflict(format!(
            "remote {kind} page token names a different trial"
        )));
    }
    Ok(TrialResume {
        trial: &delta.trial,
        owner: owner(active.index),
        expected_from: active.next_from,
    })
}

/// Checks a trial session's own continuation: same trial, same page limit.
fn check_own_trial(snapshot: &FrozenTrial, trial: TrialId, limit_matches: bool) -> Result<()> {
    if snapshot.id != trial {
        return Err(Error::Conflict(
            "remote trial page token names a different trial".to_owned(),
        ));
    }
    if !limit_matches {
        return Err(Error::Conflict(
            "remote trial page token was used with a different page limit".to_owned(),
        ));
    }
    Ok(())
}

/// Checks that a continuation starts where the previous chunk stopped, inside
/// the immutable trial.
fn check_resume_point(resume: &TrialResume<'_>, from: u64) -> Result<()> {
    if from != resume.expected_from {
        return Err(Error::Conflict(format!(
            "remote trial page continuation expected from {}, got {from}",
            resume.expected_from
        )));
    }
    if from > resume.trial.intermediates.len() as u64 {
        return Err(Error::Conflict(format!(
            "remote trial page resumes past its immutable length at {from}"
        )));
    }
    Ok(())
}

/// Checks a trial continuation against its session and finds the trial.
fn resume_trial<'trial>(
    data: &'trial PageSessionData,
    progress: &PageSessionProgress,
    trial: TrialId,
    limit: PageLimit,
) -> Result<TrialResume<'trial>> {
    match (data, progress) {
        (
            PageSessionData::Trial {
                trial: snapshot,
                limit: session_limit,
            },
            PageSessionProgress::Trial { next_from },
        ) => check_own_trial(snapshot, trial, *session_limit == limit).map(|()| TrialResume {
            trial: snapshot,
            owner: ChunkOwner::Trial,
            expected_from: *next_from,
        }),
        (
            PageSessionData::Sync {
                deltas,
                limit: session_limit,
                ..
            },
            PageSessionProgress::Sync { active, .. },
        ) => active_delta(
            "sync",
            deltas,
            *active,
            *session_limit == limit,
            trial,
            ChunkOwner::Sync,
        ),
        (
            PageSessionData::Snapshot {
                snapshot,
                limit: session_limit,
                ..
            },
            PageSessionProgress::Snapshot { active, .. },
        ) => active_delta(
            "snapshot",
            snapshot.deltas(),
            *active,
            *session_limit == limit,
            trial,
            ChunkOwner::Snapshot,
        ),
        _ => Err(Error::Conflict(
            "remote page token progress does not match its payload".to_owned(),
        )),
    }
}

/// Records where the incomplete trial's next chunk starts.
fn advance_trial_chunk(progress: &mut PageSessionProgress, next_from: u64) {
    match progress {
        PageSessionProgress::Trial { next_from: from } => *from = next_from,
        PageSessionProgress::Sync {
            active: Some(active),
            ..
        }
        | PageSessionProgress::Snapshot {
            active: Some(active),
            ..
        } => active.next_from = next_from,
        _ => {}
    }
}

/// Clears the incomplete-trial marker of a sync or snapshot page once the
/// trial at `owner`'s index is fully served. Returns whether the session ends
/// with the trial, which holds for a trial's own session only.
fn finish_trial_chunk(progress: &mut PageSessionProgress, owner: ChunkOwner) -> bool {
    match (progress, owner) {
        (PageSessionProgress::Sync { active, .. }, ChunkOwner::Sync(index))
        | (PageSessionProgress::Snapshot { active, .. }, ChunkOwner::Snapshot(index))
            if active.is_some_and(|active| active.index == index) =>
        {
            *active = None;
        }
        _ => {}
    }
    matches!(owner, ChunkOwner::Trial)
}

/// Serves the next chunk of a trial retained by a trial, sync or snapshot
/// page session.
fn continue_trial_page(
    sessions: &PageSessionCache,
    token: PageToken,
    trial: TrialId,
    from: u64,
    limit: PageLimit,
) -> Result<Payload> {
    let session = sessions.borrow(token)?;
    let mut work = PageWork {
        page_lookups: 1,
        ..PageWork::default()
    };
    let mut progress = session.lock_progress()?;
    let resume = resume_trial(&session.data, &progress, trial, limit)?;
    check_resume_point(&resume, from)?;
    let mut chunk = chunk_trial_page(resume.trial, from, limit, &mut work)?;
    let session_ends = if chunk.is_complete() {
        finish_trial_chunk(&mut progress, resume.owner)
    } else {
        chunk.session = Some(token);
        advance_trial_chunk(&mut progress, chunk.next_from());
        false
    };
    drop(progress);
    if session_ends {
        sessions.remove(token)?;
    }
    work.emit("trial");
    Ok(Payload::Trial(chunk))
}

/// Chunks one trial for a page. `room` is the budget left on a page that
/// already has items, where a trial that does not fit ends the page (`None`);
/// a page's first trial has no `room` and is chunked instead.
fn chunk_page_item(
    trial: &FrozenTrial,
    limit: PageLimit,
    room: Option<usize>,
    work: &mut PageWork,
) -> Result<Option<(TrialChunkRepr, usize)>> {
    let mut chunk_work = ChunkWork::default();
    let chunked = wire::chunk_trial_with_work(trial, 0, limit, limit.budget(), &mut chunk_work);
    let (chunk, measured) = match chunked {
        Ok(result) => result,
        Err(error) if room.is_some() && wire::is_page_item_too_large(&error) => return Ok(None),
        Err(error) => return Err(page_sizing_error(&error)),
    };
    work.merge_chunk(chunk_work);
    if room.is_some_and(|room| measured > room) {
        return Ok(None);
    }
    Ok(Some((chunk, measured)))
}

/// Takes trial deltas from `deltas[*next..]` into one page, within `limit`'s
/// byte budget and trial count, and returns them with the bytes they use and
/// the last sequence number taken.
///
/// A delta too large for the page's remaining budget ends the page, unless it
/// is the page's first item: that one is chunked, and an incomplete chunk
/// carries `token`, records where it stopped in `active`, and ends the page.
fn page_trial_deltas(
    deltas: &[TrialDelta],
    next: &mut usize,
    active: &mut Option<ActiveTrialProgress>,
    limit: PageLimit,
    token: PageToken,
    work: &mut PageWork,
) -> Result<(Vec<TrialDeltaChunkRepr>, usize, Option<u64>)> {
    let budget = limit.budget();
    let max_trials = limit.trials();
    let mut used = 0_usize;
    let mut chunks = Vec::new();
    let mut last_seq = None;
    while *next < deltas.len() && (max_trials == 0 || chunks.len() < max_trials) {
        if !chunks.is_empty() && used >= budget {
            break;
        }
        let delta = &deltas[*next];
        let room = (!chunks.is_empty()).then(|| budget.saturating_sub(used));
        let Some((mut chunk, measured)) = chunk_page_item(&delta.trial, limit, room, work)? else {
            break;
        };
        let incomplete = !chunk.is_complete();
        if incomplete {
            chunk.session = Some(token);
            *active = Some(ActiveTrialProgress {
                index: *next,
                next_from: chunk.next_from(),
            });
        }
        used = used.saturating_add(measured);
        last_seq = Some(delta.seq);
        chunks.push(TrialDeltaChunkRepr {
            seq: delta.seq,
            chunk,
        });
        *next += 1;
        if incomplete {
            break;
        }
    }
    Ok((chunks, used, last_seq))
}

#[cfg(test)]
mod tests {
    use super::wire::{LifecycleOutboxRecordRepr, PageLimit};
    use super::{
        ActiveTrialProgress, ChunkOwner, PageFill, PageSessionCache, PageSessionProgress,
        PageToken, PageWork, Payload, SnapshotRequest, SnapshotRequestRepr, SyncResume,
        TrialResume, wire,
    };
    use atune_core::error::Error;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::storage::{Cursor, MemStorage, Scope, StateBlob, Storage};
    use atune_core::study::StudyConfig;
    use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta};
    use std::sync::Arc;
    use std::time::Duration;

    /// A store with `trials` trials (sequences `1..=trials`) and its study.
    fn store(trials: usize) -> (MemStorage, StudyId) {
        let backend = MemStorage::new();
        let study = backend.create_study(StudyConfig::new("paging")).unwrap();
        for _ in 0..trials {
            backend.create_trial(study, None).unwrap();
        }
        (backend, study)
    }

    fn trial_limit(max_trials: u32) -> PageLimit {
        PageLimit {
            max_trials,
            ..PageLimit::default()
        }
    }

    #[test]
    fn a_sync_continuation_with_a_changed_page_limit_is_a_conflict() {
        let (backend, study) = store(3);
        let sessions = PageSessionCache::new_with_limits(9, 4, usize::MAX, Duration::from_mins(1));
        let first = super::page_sync(
            &backend,
            &sessions,
            study,
            Cursor::BEGIN,
            trial_limit(1),
            None,
        );
        let Ok(Payload::Sync {
            cursor,
            more: true,
            session: Some(token),
            ..
        }) = first
        else {
            panic!("three trials at one per page must leave a continuation");
        };
        let changed = super::page_sync(
            &backend,
            &sessions,
            study,
            cursor,
            trial_limit(2),
            Some(token),
        );
        assert!(matches!(
            changed,
            Err(Error::Conflict(message)) if message.contains("different cursor, study, or page limit")
        ));
    }

    /// A trial with three reports, first served one report per chunk.
    fn chunked_trial() -> (MemStorage, TrialId, Arc<PageSessionCache>, PageToken) {
        let (backend, study) = store(0);
        let trial = backend.create_trial(study, None).unwrap().id;
        for step in 0..3 {
            backend.report(trial, step, &[1.0]).unwrap();
        }
        let sessions = PageSessionCache::new_with_limits(9, 4, usize::MAX, Duration::from_mins(1));
        let first = super::page_trial(&backend, &sessions, trial, 0, one_report(), None);
        let Ok(Payload::Trial(chunk)) = first else {
            panic!("the first chunk must be served");
        };
        let token = chunk.session.expect("an incomplete chunk carries a token");
        (backend, trial, sessions, token)
    }

    fn one_report() -> PageLimit {
        PageLimit {
            max_intermediates: 1,
            ..PageLimit::default()
        }
    }

    fn conflict(result: &Result<Payload, Error>, needle: &str) {
        assert!(
            matches!(result, Err(Error::Conflict(message)) if message.contains(needle)),
            "expected a conflict containing {needle:?}, got {result:?}"
        );
    }

    #[test]
    fn a_side_entry_joins_a_page_up_to_its_byte_budget() {
        let mut fill = PageFill {
            budget: 10,
            used: 0,
            has_item: false,
        };
        assert!(
            fill.admit("snapshot state", 10).unwrap(),
            "exactly the budget fits"
        );
        assert!(
            !fill.admit("snapshot state", 1).unwrap(),
            "a full page takes no more"
        );
        let mut fill = PageFill {
            budget: 10,
            used: 4,
            has_item: true,
        };
        assert!(
            fill.admit("snapshot state", 6).unwrap(),
            "filling the budget fits"
        );
        assert_eq!(fill.used, 10);
    }

    #[test]
    fn an_entry_no_page_can_carry_is_an_error_only_as_the_first_item() {
        let mut fill = PageFill {
            budget: 10,
            used: 0,
            has_item: false,
        };
        let refused = fill.admit("snapshot state", 11);
        assert!(matches!(
            refused,
            Err(Error::Storage(message))
                if message.starts_with(wire::PAGE_ITEM_TOO_LARGE_PREFIX)
                    && message.contains("snapshot state is 11 encoded bytes")
        ));
        assert!(fill.admit("snapshot state", 3).unwrap());
        // With an item on the page the oversized entry ends the page instead.
        assert!(!fill.admit("snapshot state", 11).unwrap());
    }

    #[test]
    fn side_entries_follow_trials_only_under_the_trial_bound() {
        assert!(
            super::trials_left(trial_limit(0), 99),
            "zero means no trial bound"
        );
        assert!(super::trials_left(trial_limit(2), 1));
        assert!(!super::trials_left(trial_limit(2), 2));
    }

    #[test]
    fn a_trial_continuation_may_start_at_the_end_but_not_past_it() {
        let trial = &deltas(&[1])[0].trial;
        let at = |expected_from| TrialResume {
            trial,
            owner: ChunkOwner::Trial,
            expected_from,
        };
        assert!(
            super::check_resume_point(&at(0), 0).is_ok(),
            "no reports: the end is 0"
        );
        let past = super::check_resume_point(&at(1), 1);
        assert!(matches!(
            past,
            Err(Error::Conflict(message)) if message.contains("past its immutable length at 1")
        ));
    }

    /// A delta whose trial carries one report of `values` numbers.
    fn wide_delta(id: u64, values: usize) -> TrialDelta {
        let mut trial =
            FrozenTrial::new(TrialId::new(id), TrialNumber::new(id), StudyId::new(1), 0);
        trial.intermediates = vec![Intermediate {
            step: 0,
            values: vec![0.123_456_789_012; values],
        }];
        TrialDelta::new(id + 1, trial)
    }

    fn byte_limit(max_bytes: usize) -> PageLimit {
        PageLimit {
            max_bytes: u32::try_from(max_bytes).unwrap(),
            ..PageLimit::default()
        }
    }

    /// How many of `deltas` one page takes under `limit`.
    fn taken(deltas: &[TrialDelta], limit: PageLimit) -> usize {
        let (mut next, mut active) = (0, None);
        let mut work = PageWork::default();
        let token = PageToken::new(9, 1);
        let (chunks, used, _) =
            super::page_trial_deltas(deltas, &mut next, &mut active, limit, token, &mut work)
                .unwrap();
        assert!(active.is_none(), "every trial here fits a page whole");
        assert_eq!(chunks.len(), next);
        assert!(used <= limit.budget());
        next
    }

    #[test]
    fn a_page_takes_whole_trials_up_to_exactly_its_byte_budget() {
        let deltas: Vec<_> = (0..3).map(|id| wide_delta(id, 3_000)).collect();
        let mut work = PageWork::default();
        let sizes: Vec<usize> = deltas
            .iter()
            .map(|delta| {
                super::chunk_page_item(&delta.trial, PageLimit::default(), None, &mut work)
                    .unwrap()
                    .expect("a first item is always taken")
                    .1
            })
            .collect();
        let two = sizes[0] + sizes[1];
        assert!(
            byte_limit(two - 1).budget() == two - 1,
            "the budgets below must be above the server's floor to be evidence: {sizes:?}"
        );
        assert_eq!(
            taken(&deltas, byte_limit(two)),
            2,
            "two trials fill the budget exactly"
        );
        assert_eq!(
            taken(&deltas, byte_limit(two - 1)),
            1,
            "one byte short ends the page"
        );
    }

    #[test]
    fn a_trial_head_over_the_budget_is_refused_first_and_deferred_later() {
        let mut delta = wide_delta(0, 1);
        delta.trial.user_attrs.insert(
            "note".to_owned(),
            serde_json::Value::String("x".repeat(70 * 1024)),
        );
        let limit = byte_limit(1);
        let mut work = PageWork::default();
        let first = super::chunk_page_item(&delta.trial, limit, None, &mut work);
        assert!(matches!(
            first,
            Err(Error::Storage(message)) if message.starts_with(wire::PAGE_ITEM_TOO_LARGE_PREFIX)
        ));
        let later = super::chunk_page_item(&delta.trial, limit, Some(limit.budget()), &mut work);
        assert!(
            matches!(later, Ok(None)),
            "a page with items leaves it for the next page"
        );
    }

    fn snapshot_request(study: StudyId, scopes: Vec<Scope>) -> SnapshotRequestRepr {
        SnapshotRequestRepr {
            study,
            cursor: Cursor::BEGIN,
            scopes,
            trial_state_kinds: Vec::new(),
            named_prefixes: Vec::new(),
            include_trial_scopes: false,
            include_outbox: false,
        }
    }

    #[test]
    fn session_and_page_accounting_charge_one_byte_per_component() {
        let (backend, study) = store(1);
        let blob = StateBlob::new("test", 1, serde_json::json!({"k": 1}));
        backend
            .put_state(Scope::Study(study), blob.clone())
            .unwrap();
        let request: SnapshotRequest = snapshot_request(study, vec![Scope::Study(study)]).into();
        let snapshot = backend.read_snapshot(&request).unwrap();
        let state = (Scope::Study(study), blob);
        let expected = wire::encoded_len(&snapshot.cursor()).unwrap()
            + wire::encoded_len_trial_delta(&snapshot.deltas()[0]).unwrap()
            + 1
            + wire::encoded_len(&(&state.0, &state.1)).unwrap()
            + 1;
        assert_eq!(super::snapshot_session_bytes(&snapshot).unwrap(), expected);

        let mut work = PageWork::default();
        let entry = super::side_entry_bytes(&(&state.0, &state.1), &mut work).unwrap();
        assert_eq!(entry, wire::encoded_len(&(&state.0, &state.1)).unwrap() + 1);
        assert_eq!(work.encoded_components, 1, "one component was measured");
    }

    #[test]
    fn session_accounting_charges_one_byte_per_outbox_record() {
        use atune_core::id::WorkerId;
        use atune_core::storage::{
            ClaimRequest, ClaimTarget, FinalizationIntent, ReservationOutcome,
            ReserveAndCreateRequest, TerminalOutcome, TerminalRequest,
        };
        let backend = MemStorage::new();
        let study = backend
            .create_study(StudyConfig::new("outbox-accounting"))
            .unwrap();
        let lifecycle = backend.trial_lifecycle().unwrap();
        let ReservationOutcome::Created(reservation) = lifecycle
            .reserve_and_create_if_budget(ReserveAndCreateRequest::new(study, Some(1)))
            .unwrap()
        else {
            panic!("the budget admits one trial");
        };
        let token = lifecycle
            .claim(ClaimRequest::new(
                ClaimTarget::Reservation(reservation),
                WorkerId::new(1),
                10,
            ))
            .unwrap();
        lifecycle
            .terminal_with_intent(
                TerminalRequest::new(token, TerminalOutcome::Failed("test".to_owned())),
                FinalizationIntent::new().with_sampler_state(StateBlob::new(
                    "test",
                    1,
                    serde_json::json!({"k": 1}),
                )),
            )
            .unwrap();
        let mut request = snapshot_request(study, Vec::new());
        request.include_outbox = true;
        let request: SnapshotRequest = request.into();
        let snapshot = backend.read_snapshot(&request).unwrap();
        assert!(
            !snapshot.outboxes().is_empty(),
            "the terminal left a record"
        );

        let mut expected = wire::encoded_len(&snapshot.cursor()).unwrap();
        for delta in snapshot.deltas() {
            expected += wire::encoded_len_trial_delta(delta).unwrap() + 1;
        }
        for entry in snapshot.states() {
            expected += wire::encoded_len(&entry).unwrap() + 1;
        }
        for outbox in snapshot.outboxes() {
            let repr = LifecycleOutboxRecordRepr::from(outbox.clone());
            expected += wire::encoded_len(&repr).unwrap() + 1;
        }
        assert_eq!(super::snapshot_session_bytes(&snapshot).unwrap(), expected);
    }

    #[test]
    fn an_empty_snapshot_is_one_final_page_without_a_session() {
        let (backend, study) = store(0);
        let sessions = PageSessionCache::new_with_limits(9, 4, usize::MAX, Duration::from_mins(1));
        let request = snapshot_request(study, Vec::new());
        let page = super::page_snapshot(&backend, &sessions, &request, trial_limit(1), None);
        assert!(matches!(
            page,
            Ok(Payload::Snapshot(page)) if !page.more && page.session.is_none()
        ));
        assert_eq!(sessions.len().unwrap(), 0);
    }

    #[test]
    fn a_refused_snapshot_continuation_keeps_the_walk_usable() {
        let (backend, study) = store(2);
        let sessions = PageSessionCache::new_with_limits(9, 4, usize::MAX, Duration::from_mins(1));
        let request = snapshot_request(study, Vec::new());
        let first = super::page_snapshot(&backend, &sessions, &request, trial_limit(1), None);
        let Ok(Payload::Snapshot(first)) = first else {
            panic!("two trials at one per page must be served");
        };
        let token = first.session.expect("more pages leave a session");
        conflict(
            &super::page_snapshot(&backend, &sessions, &request, trial_limit(2), Some(token)),
            "different request or page limit",
        );
        assert_eq!(
            sessions.len().unwrap(),
            1,
            "a refusal must not end the session"
        );
        let last = super::page_snapshot(&backend, &sessions, &request, trial_limit(1), Some(token));
        assert!(matches!(last, Ok(Payload::Snapshot(page)) if !page.more));
        assert_eq!(sessions.len().unwrap(), 0, "the last page ends the session");
    }

    #[test]
    fn a_first_snapshot_page_that_fails_leaves_no_session() {
        let (backend, study) = store(0);
        backend
            .put_state(
                Scope::Study(study),
                StateBlob::new("test", 1, serde_json::Value::String("x".repeat(70 * 1024))),
            )
            .unwrap();
        let sessions = PageSessionCache::new_with_limits(9, 4, usize::MAX, Duration::from_mins(1));
        let request = snapshot_request(study, vec![Scope::Study(study)]);
        let page = super::page_snapshot(&backend, &sessions, &request, byte_limit(1), None);
        assert!(matches!(
            page,
            Err(Error::Storage(message)) if message.starts_with(wire::PAGE_ITEM_TOO_LARGE_PREFIX)
        ));
        assert_eq!(sessions.len().unwrap(), 0);
    }

    #[test]
    fn a_snapshot_page_with_an_incomplete_trial_defers_side_state() {
        let (backend, study) = store(0);
        let trial = backend.create_trial(study, None).unwrap().id;
        backend.report(trial, 0, &[1.0]).unwrap();
        backend.report(trial, 1, &[2.0]).unwrap();
        backend
            .put_state(
                Scope::Study(study),
                StateBlob::new("test", 1, serde_json::json!(1)),
            )
            .unwrap();
        let sessions = PageSessionCache::new_with_limits(9, 4, usize::MAX, Duration::from_mins(1));
        let request = snapshot_request(study, vec![Scope::Study(study)]);
        let first = super::page_snapshot(&backend, &sessions, &request, one_report(), None);
        let Ok(Payload::Snapshot(first)) = first else {
            panic!("the first page must be served");
        };
        let token = first.session.expect("an incomplete trial leaves a session");
        assert!(
            first.states.is_empty(),
            "side state waits for the trial to finish"
        );
        conflict(
            &super::page_trial(&backend, &sessions, trial, 1, trial_limit(7), Some(token)),
            "remote snapshot trial page token was used with a different page limit",
        );
        let rest = super::page_trial(&backend, &sessions, trial, 1, one_report(), Some(token));
        assert!(matches!(rest, Ok(Payload::Trial(chunk)) if chunk.is_complete()));
        let last = super::page_snapshot(&backend, &sessions, &request, one_report(), Some(token));
        assert!(matches!(
            last,
            Ok(Payload::Snapshot(page)) if !page.more && page.states.len() == 1
        ));
    }

    #[test]
    fn a_trial_continuation_is_checked_against_its_session() {
        let (backend, trial, sessions, token) = chunked_trial();
        let other = TrialId::new(trial.get() + 1);
        conflict(
            &super::page_trial(&backend, &sessions, other, 1, one_report(), Some(token)),
            "names a different trial",
        );
        conflict(
            &super::page_trial(&backend, &sessions, trial, 1, trial_limit(7), Some(token)),
            "different page limit",
        );
        conflict(
            &super::page_trial(&backend, &sessions, trial, 2, one_report(), Some(token)),
            "expected from 1, got 2",
        );
        // The refused requests left the walk where it was.
        let next = super::page_trial(&backend, &sessions, trial, 1, one_report(), Some(token));
        assert!(matches!(next, Ok(Payload::Trial(chunk)) if chunk.session == Some(token)));
    }

    #[test]
    fn a_sync_token_serves_only_its_incomplete_trial() {
        let (backend, study) = store(0);
        let trial = backend.create_trial(study, None).unwrap().id;
        backend.report(trial, 0, &[1.0]).unwrap();
        backend.report(trial, 1, &[2.0]).unwrap();
        let sessions = PageSessionCache::new_with_limits(9, 4, usize::MAX, Duration::from_mins(1));
        let page = super::page_sync(
            &backend,
            &sessions,
            study,
            Cursor::BEGIN,
            one_report(),
            None,
        );
        let Ok(Payload::Sync {
            session: Some(token),
            ..
        }) = page
        else {
            panic!("a chunked trial must leave a sync continuation");
        };
        let other = TrialId::new(trial.get() + 1);
        conflict(
            &super::page_trial(&backend, &sessions, other, 1, one_report(), Some(token)),
            "remote sync page token names a different trial",
        );
        conflict(
            &super::page_trial(&backend, &sessions, trial, 1, trial_limit(7), Some(token)),
            "remote sync trial page token was used with a different page limit",
        );
        let last = super::page_trial(&backend, &sessions, trial, 1, one_report(), Some(token));
        assert!(matches!(last, Ok(Payload::Trial(chunk)) if chunk.is_complete()));
        // The trial is finished, so the token no longer has a chunk to serve.
        conflict(
            &super::page_trial(&backend, &sessions, trial, 2, one_report(), Some(token)),
            "remote sync page has no active trial chunk",
        );
    }

    #[test]
    fn a_lone_trial_split_into_chunks_leaves_a_continuation() {
        let (backend, study) = store(0);
        let trial = backend.create_trial(study, None).unwrap().id;
        backend.report(trial, 0, &[1.0]).unwrap();
        backend.report(trial, 1, &[2.0]).unwrap();
        let sessions = PageSessionCache::new_with_limits(9, 4, usize::MAX, Duration::from_mins(1));
        let limit = PageLimit {
            max_intermediates: 1,
            ..PageLimit::default()
        };
        let page = super::page_sync(&backend, &sessions, study, Cursor::BEGIN, limit, None);
        assert!(matches!(
            page,
            Ok(Payload::Sync {
                more: true,
                session: Some(_),
                ..
            })
        ));
    }

    #[test]
    fn retained_deltas_at_the_trial_bound_are_served_without_a_backend_read() {
        let (backend, study) = store(4);
        let resume = SyncResume {
            epoch: Cursor::new(4),
            retained: deltas(&[1, 1]),
        };
        let (batch, more) =
            super::read_sync_batch(&backend, study, Cursor::new(1), trial_limit(2), resume)
                .unwrap();
        assert_eq!((ids(&batch), more), (vec![0, 1], true));
    }

    #[test]
    fn a_batch_reads_only_the_room_the_retained_deltas_leave() {
        let (backend, study) = store(4);
        let resume = SyncResume {
            epoch: Cursor::new(4),
            retained: deltas(&[1]),
        };
        let (batch, more) =
            super::read_sync_batch(&backend, study, Cursor::new(1), trial_limit(2), resume)
                .unwrap();
        assert_eq!(batch.iter().map(|d| d.seq).collect::<Vec<_>>(), vec![1, 2]);
        assert!(more, "sequences 3 and 4 are still owed");
    }

    #[test]
    fn a_batch_cut_at_the_epoch_owes_nothing_more_beyond_its_retained_deltas() {
        let (backend, study) = store(4);
        let resume = SyncResume {
            epoch: Cursor::new(1),
            retained: deltas(&[1]),
        };
        let (batch, more) =
            super::read_sync_batch(&backend, study, Cursor::new(1), trial_limit(2), resume)
                .unwrap();
        assert_eq!(batch.iter().map(|d| d.seq).collect::<Vec<_>>(), vec![1]);
        assert!(!more, "everything after the epoch belongs to the next sync");
    }

    fn deltas(seqs: &[u64]) -> Vec<TrialDelta> {
        seqs.iter()
            .enumerate()
            .map(|(id, seq)| {
                let id = id as u64;
                TrialDelta::new(
                    *seq,
                    FrozenTrial::new(TrialId::new(id), TrialNumber::new(id), StudyId::new(1), 0),
                )
            })
            .collect()
    }

    fn ids(deltas: &[TrialDelta]) -> Vec<u64> {
        deltas.iter().map(|delta| delta.trial.id.get()).collect()
    }

    #[test]
    fn a_page_ending_inside_a_tie_retains_the_unserved_tie_mates_only() {
        // Served 0 and 1 (seq 5); 2 and 3 share seq 5, 4 is later.
        let (retained, progress) =
            super::retain_after_page(deltas(&[3, 5, 5, 5, 7]), 2, None, Some(5));
        assert_eq!(ids(&retained), vec![2, 3]);
        assert!(matches!(
            progress,
            PageSessionProgress::Sync {
                next: 0,
                active: None
            }
        ));
    }

    #[test]
    fn a_page_ending_between_sequences_retains_nothing() {
        let (retained, _) = super::retain_after_page(deltas(&[3, 5, 7]), 2, None, Some(5));
        assert_eq!(retained.len(), 0, "later deltas are read again");
        let (retained, _) = super::retain_after_page(deltas(&[]), 0, None, None);
        assert_eq!(retained.len(), 0, "an empty page retains no deltas");
    }

    #[test]
    fn an_incomplete_trial_is_retained_first_with_its_tie_mates_after_it() {
        let active = ActiveTrialProgress {
            index: 1,
            next_from: 4,
        };
        let (retained, progress) =
            super::retain_after_page(deltas(&[3, 5, 5, 7]), 2, Some(active), Some(5));
        assert_eq!(ids(&retained), vec![1, 2]);
        assert!(matches!(
            progress,
            PageSessionProgress::Sync {
                next: 1,
                active: Some(ActiveTrialProgress {
                    index: 0,
                    next_from: 4
                })
            }
        ));
    }
}
