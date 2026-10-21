//! bounded snapshot and sync paging.

use super::{
    ActiveTrialProgress, ChunkWork, Error, PAGE_ITEM_TOO_LARGE_PREFIX, PageSessionCache,
    PageSessionData, PageSessionProgress, PageToken, Payload, PoisonError, Result, Serialize,
    SnapshotPageRepr, SnapshotRequest, SnapshotRequestRepr, Storage, StorageSnapshot, StudyId,
    TrialId, chunk_trial_with_work, encoded_len, encoded_len_frozen_trial, encoded_len_trial_delta,
    encoded_len_trial_deltas, io, is_page_item_too_large,
};

/// Keeps an item-size refusal typed all the way to the client. Other sizing
/// failures retain the broader diagnostic context used by the server.
pub(super) fn page_sizing_error(error: &io::Error) -> Error {
    if is_page_item_too_large(error) {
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
        encoded_len(&snapshot.cursor()).map_err(|error| session_sizing_error(&error))?;
    for delta in snapshot.deltas() {
        bytes = bytes.saturating_add(
            encoded_len_trial_delta(delta)
                .map_err(|error| session_sizing_error(&error))?
                .saturating_add(1),
        );
    }
    for (scope, blob) in snapshot.states() {
        bytes = bytes.saturating_add(
            encoded_len(&(scope, blob))
                .map_err(|error| session_sizing_error(&error))?
                .saturating_add(1),
        );
    }
    for outbox in snapshot.outboxes() {
        let repr = crate::remote::wire::LifecycleOutboxRecordRepr::from(outbox.clone());
        bytes = bytes.saturating_add(
            encoded_len(&repr)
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
    encoded_len(value)
}

/// Builds a snapshot page while holding only this session's progress mutex.
/// The cache metadata lock is not involved in chunk construction, cloning, or
/// encoding.
#[expect(
    clippy::too_many_lines,
    reason = "the page builder keeps one deterministic accounting path for all snapshot scopes"
)]
pub(super) fn build_snapshot_page(
    data: &PageSessionData,
    progress: &mut PageSessionProgress,
    request_repr: &SnapshotRequestRepr,
    limit: crate::remote::wire::PageLimit,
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
    if session_request != request_repr || *session_limit != limit {
        return Err(Error::Conflict(
            "remote snapshot page token was used with a different request or page limit".to_owned(),
        ));
    }
    if active.is_some() {
        return Err(Error::Conflict(
            "remote snapshot page has an incomplete trial; finish its chunk first".to_owned(),
        ));
    }

    let budget = limit.budget();
    let max_trials = limit.trials();
    let (deltas, mut used, last_seq) =
        page_trial_deltas(snapshot.deltas(), next_delta, active, limit, token, work)?;

    // Side state is finite in the backend contract, but a study can request
    // many named slots. Include it in the same byte budget and continue it on
    // later pages so one response never grows with the selector set.
    let state_start = *next_state;
    let outbox_start = *next_outbox;
    if active.is_none() && (max_trials == 0 || deltas.len() < max_trials) {
        while *next_state < state_scopes.len() {
            let scope = &state_scopes[*next_state];
            let Some(blob) = snapshot.states().get(scope) else {
                break;
            };
            let entry_bytes = encoded_page_len(&(scope, blob), work)
                .map_err(|err| Error::Storage(format!("remote page sizing failed: {err}")))?
                .saturating_add(1);
            let page_has_item =
                !deltas.is_empty() || *next_state > state_start || *next_outbox > outbox_start;
            if entry_bytes > budget {
                if page_has_item {
                    break;
                }
                return Err(page_item_error("snapshot state", entry_bytes, budget));
            }
            if page_has_item && used.saturating_add(entry_bytes) > budget {
                break;
            }
            used = used.saturating_add(entry_bytes);
            *next_state += 1;
        }
        let outboxes = snapshot.outboxes();
        while *next_outbox < outboxes.len() {
            let entry = &outboxes[*next_outbox];
            let repr = crate::remote::wire::LifecycleOutboxRecordRepr::from(entry.clone());
            let entry_bytes = encoded_page_len(&repr, work)
                .map_err(|err| Error::Storage(format!("remote page sizing failed: {err}")))?
                .saturating_add(1);
            let page_has_item =
                !deltas.is_empty() || *next_state > state_start || *next_outbox > outbox_start;
            if entry_bytes > budget {
                if page_has_item {
                    break;
                }
                return Err(page_item_error("snapshot outbox", entry_bytes, budget));
            }
            if page_has_item && used.saturating_add(entry_bytes) > budget {
                break;
            }
            used = used.saturating_add(entry_bytes);
            *next_outbox += 1;
        }
    }

    let more = active.is_some()
        || *next_delta < snapshot.deltas().len()
        || *next_state < state_scopes.len()
        || *next_outbox < snapshot.outboxes().len();
    let response_cursor = if more {
        last_seq.map_or(*start_cursor, atune_core::storage::Cursor::new)
    } else {
        snapshot.cursor()
    };
    let states = state_scopes[state_start..*next_state]
        .iter()
        .filter_map(|scope| {
            snapshot
                .states()
                .get(scope)
                .map(|blob| (scope.clone(), blob.clone()))
        })
        .collect::<Vec<_>>();
    work.cloned_items = work.cloned_items.saturating_add(states.len());
    let outboxes = snapshot.outboxes()[outbox_start..*next_outbox]
        .iter()
        .cloned()
        .map(crate::remote::wire::LifecycleOutboxRecordRepr::from)
        .collect::<Vec<_>>();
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
    limit: crate::remote::wire::PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    let request_repr = request.clone();
    let (token, session, initial) = if let Some(token) = token {
        let session = sessions.borrow(token)?;
        (token, session, false)
    } else {
        let request: SnapshotRequest = request_repr.clone().into();
        let start_cursor = request.cursor();
        let snapshot = backend.read_snapshot(&request)?;
        let state_scopes = snapshot.states().keys().cloned().collect();
        let bytes = snapshot_session_bytes(&snapshot)?;
        if snapshot.deltas().is_empty()
            && snapshot.states().is_empty()
            && snapshot.outboxes().is_empty()
        {
            return Ok(Payload::Snapshot(SnapshotPageRepr {
                deltas: Vec::new(),
                cursor: snapshot.cursor(),
                states: Vec::new(),
                outboxes: Vec::new(),
                consistency: snapshot.consistency().into(),
                more: false,
                session: None,
            }));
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
        (token, session, true)
    };
    let mut work = PageWork {
        page_lookups: usize::from(!initial),
        ..PageWork::default()
    };
    let result = {
        let mut progress = session
            .progress
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        build_snapshot_page(
            &session.data,
            &mut progress,
            &request_repr,
            limit,
            token,
            &mut work,
        )
    };
    match &result {
        Ok(Payload::Snapshot(page)) if !page.more => {
            sessions.remove(token);
        }
        Err(_) if initial => {
            sessions.remove(token);
        }
        _ => {}
    }
    work.emit("snapshot");
    result
}

/// Builds one immutable sync page while holding only this session's progress
/// mutex. The retained trial reports are indexed directly; no prefix is
/// cloned or rescanned for a continuation.
pub(super) fn build_sync_page(
    data: &PageSessionData,
    progress: &mut PageSessionProgress,
    study: StudyId,
    cursor: atune_core::storage::Cursor,
    limit: crate::remote::wire::PageLimit,
    token: PageToken,
    work: &mut PageWork,
) -> Result<Payload> {
    let PageSessionData::Sync {
        study: session_study,
        start_cursor: _session_start_cursor,
        limit: session_limit,
        deltas,
        cursor: end_cursor,
    } = data
    else {
        return Err(Error::Conflict(
            "remote page token is for a trial, not a sync feed".to_owned(),
        ));
    };
    let PageSessionProgress::Sync {
        resume_cursor,
        next,
        active,
    } = progress
    else {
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

    let (chunks, _, last_seq) = page_trial_deltas(deltas, next, active, limit, token, work)?;

    let more = active.is_some() || *next < deltas.len();
    let response_cursor = if more {
        last_seq.map_or(cursor, atune_core::storage::Cursor::new)
    } else {
        *end_cursor
    };
    if more {
        *resume_cursor = response_cursor;
    }
    Ok(Payload::Sync {
        deltas: chunks,
        cursor: response_cursor,
        more,
        session: more.then_some(token),
    })
}

/// Materializes and serves one immutable sync page session.
///
/// The whole feed is read before page one on purpose. `Storage::sync` and
/// `sync_limited` are latest-state feeds that coalesce a trial's mutations at
/// its newest sequence number, and the seam has no retained read epoch, so a
/// page fetched from the backend later would return newer trial states and
/// could move a rewritten trial past the session's cursor. Only the retained
/// result answers every page as of page one.
pub(super) fn page_sync(
    backend: &dyn Storage,
    sessions: &PageSessionCache,
    study: StudyId,
    cursor: atune_core::storage::Cursor,
    limit: crate::remote::wire::PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    let (token, session, initial) = if let Some(token) = token {
        let session = sessions.borrow(token)?;
        (token, session, false)
    } else {
        let (deltas, end_cursor) = backend.sync(study, cursor)?;
        if deltas.is_empty() {
            return Ok(Payload::Sync {
                deltas: Vec::new(),
                cursor: end_cursor,
                more: false,
                session: None,
            });
        }
        let bytes =
            encoded_len_trial_deltas(&deltas).map_err(|error| session_sizing_error(&error))?;
        let (token, session) = sessions.insert_borrowed(
            PageSessionData::Sync {
                study,
                start_cursor: cursor,
                limit,
                deltas,
                cursor: end_cursor,
            },
            bytes,
        )?;
        (token, session, true)
    };
    let mut work = PageWork {
        page_lookups: usize::from(!initial),
        ..PageWork::default()
    };
    let result = {
        let mut progress = session
            .progress
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        build_sync_page(
            &session.data,
            &mut progress,
            study,
            cursor,
            limit,
            token,
            &mut work,
        )
    };
    match &result {
        Ok(Payload::Sync { more: false, .. }) => {
            sessions.remove(token);
        }
        Err(_) if initial => {
            sessions.remove(token);
        }
        _ => {}
    }
    work.emit("sync");
    result
}

/// Materializes and serves one immutable trial page session.
#[expect(
    clippy::too_many_lines,
    reason = "one linear materialize-then-serve sequence; splitting it would scatter the \
              session's invariants across helpers"
)]
pub(super) fn page_trial(
    backend: &dyn Storage,
    sessions: &PageSessionCache,
    trial: TrialId,
    from: u64,
    limit: crate::remote::wire::PageLimit,
    token: Option<PageToken>,
) -> Result<Payload> {
    if token.is_none() {
        let snapshot = backend.get_trial(trial)?;
        let bytes =
            encoded_len_frozen_trial(&snapshot).map_err(|error| session_sizing_error(&error))?;
        let mut work = PageWork::default();
        let mut chunk_work = ChunkWork::default();
        let (mut chunk, _) =
            chunk_trial_with_work(&snapshot, from, limit, limit.budget(), &mut chunk_work)
                .map_err(|error| page_sizing_error(&error))?;
        work.merge_chunk(chunk_work);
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
        {
            let mut progress = session
                .progress
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let PageSessionProgress::Trial { next_from } = &mut *progress {
                *next_from = chunk.next_from();
            }
        }
        chunk.session = Some(token);
        work.emit("trial");
        return Ok(Payload::Trial(chunk));
    }

    let token = token.ok_or_else(|| {
        Error::Conflict("remote trial page continuation is missing its session token".to_owned())
    })?;
    let session = sessions.borrow(token)?;
    let mut work = PageWork {
        page_lookups: 1,
        ..PageWork::default()
    };
    let mut progress = session
        .progress
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let (snapshot, active_kind, expected_from) = match (&*session.data, &*progress) {
        (
            PageSessionData::Trial {
                trial: snapshot,
                limit: session_limit,
            },
            PageSessionProgress::Trial { next_from },
        ) => {
            if snapshot.id != trial {
                return Err(Error::Conflict(
                    "remote trial page token names a different trial".to_owned(),
                ));
            }
            if *session_limit != limit {
                return Err(Error::Conflict(
                    "remote trial page token was used with a different page limit".to_owned(),
                ));
            }
            (snapshot, None, *next_from)
        }
        (
            PageSessionData::Sync {
                deltas,
                limit: session_limit,
                ..
            },
            PageSessionProgress::Sync { active, .. },
        ) => {
            if *session_limit != limit {
                return Err(Error::Conflict(
                    "remote sync trial page token was used with a different page limit".to_owned(),
                ));
            }
            let active = active.ok_or_else(|| {
                Error::Conflict("remote sync page has no active trial chunk".to_owned())
            })?;
            let delta = deltas
                .get(active.index)
                .ok_or_else(|| Error::Conflict("remote sync page index is invalid".to_owned()))?;
            let snapshot = &delta.trial;
            if snapshot.id != trial {
                return Err(Error::Conflict(
                    "remote sync page token names a different trial".to_owned(),
                ));
            }
            (snapshot, Some((false, active.index)), active.next_from)
        }
        (
            PageSessionData::Snapshot {
                snapshot,
                limit: session_limit,
                ..
            },
            PageSessionProgress::Snapshot { active, .. },
        ) => {
            if *session_limit != limit {
                return Err(Error::Conflict(
                    "remote snapshot trial page token was used with a different page limit"
                        .to_owned(),
                ));
            }
            let active = active.ok_or_else(|| {
                Error::Conflict("remote snapshot page has no active trial chunk".to_owned())
            })?;
            let delta = snapshot.deltas().get(active.index).ok_or_else(|| {
                Error::Conflict("remote snapshot page index is invalid".to_owned())
            })?;
            let snapshot = &delta.trial;
            if snapshot.id != trial {
                return Err(Error::Conflict(
                    "remote snapshot page token names a different trial".to_owned(),
                ));
            }
            (snapshot, Some((true, active.index)), active.next_from)
        }
        _ => {
            return Err(Error::Conflict(
                "remote page token progress does not match its payload".to_owned(),
            ));
        }
    };
    if from != expected_from {
        return Err(Error::Conflict(format!(
            "remote trial page continuation expected from {expected_from}, got {from}"
        )));
    }
    if from > snapshot.intermediates.len() as u64 {
        return Err(Error::Conflict(format!(
            "remote trial page resumes past its immutable length at {from}"
        )));
    }
    let mut chunk_work = ChunkWork::default();
    let (mut chunk, _) =
        chunk_trial_with_work(snapshot, from, limit, limit.budget(), &mut chunk_work)
            .map_err(|error| page_sizing_error(&error))?;
    work.merge_chunk(chunk_work);
    let complete = chunk.is_complete();
    if !complete {
        chunk.session = Some(token);
        match &mut *progress {
            PageSessionProgress::Trial { next_from } => *next_from = chunk.next_from(),
            PageSessionProgress::Sync {
                active: Some(active),
                ..
            }
            | PageSessionProgress::Snapshot {
                active: Some(active),
                ..
            } => {
                active.next_from = chunk.next_from();
            }
            _ => {}
        }
    }
    let remove_session = complete && active_kind.is_none();
    if complete {
        match (&mut *progress, active_kind) {
            (PageSessionProgress::Sync { active, .. }, Some((false, index)))
                if active.is_some_and(|active| active.index == index) =>
            {
                *active = None;
            }
            (PageSessionProgress::Snapshot { active, .. }, Some((true, index)))
                if active.is_some_and(|active| active.index == index) =>
            {
                *active = None;
            }
            _ => {}
        }
    }
    drop(progress);
    if remove_session {
        sessions.remove(token);
    }
    work.emit("trial");
    Ok(Payload::Trial(chunk))
}

/// Takes trial deltas from `deltas[*next..]` into one page, within `limit`'s
/// byte budget and trial count, and returns them with the bytes they use and
/// the last sequence number taken.
///
/// A delta too large for the page's remaining budget ends the page, unless it
/// is the page's first item: that one is chunked, and an incomplete chunk
/// carries `token`, records where it stopped in `active`, and ends the page.
fn page_trial_deltas(
    deltas: &[atune_core::trial::TrialDelta],
    next: &mut usize,
    active: &mut Option<ActiveTrialProgress>,
    limit: crate::remote::wire::PageLimit,
    token: PageToken,
    work: &mut PageWork,
) -> Result<(
    Vec<crate::remote::wire::TrialDeltaChunkRepr>,
    usize,
    Option<u64>,
)> {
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
        let mut chunk_work = ChunkWork::default();
        let (mut chunk, measured) =
            match chunk_trial_with_work(&delta.trial, 0, limit, budget, &mut chunk_work) {
                Ok(result) => result,
                Err(error) if !chunks.is_empty() && is_page_item_too_large(&error) => break,
                Err(error) => return Err(page_sizing_error(&error)),
            };
        work.merge_chunk(chunk_work);
        if !chunks.is_empty() && used.saturating_add(measured) > budget {
            break;
        }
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
        chunks.push(crate::remote::wire::TrialDeltaChunkRepr {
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
