//! Bounded, expiring page sessions: the immutable read snapshots retained while
//! a client walks paged `GetTrial`, `Sync`, and snapshot reads.

use crate::remote::wire::{PageToken, SnapshotRequestRepr};
use atune_core::error::{Error, Result};
use atune_core::id::StudyId;
use atune_core::storage::StorageSnapshot;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

/// One immutable read snapshot retained while a client walks its pages.
#[derive(Debug)]
pub(super) enum PageSessionData {
    /// A trial read, including all intermediate reports.
    Trial {
        trial: atune_core::trial::FrozenTrial,
        limit: crate::remote::wire::PageLimit,
    },
    /// A sync feed materialized at one backend read epoch. `active` identifies
    /// a trial whose intermediate window is currently being completed through
    /// the same token; this avoids duplicating the trial in a second cache
    /// entry.
    Sync {
        study: StudyId,
        start_cursor: atune_core::storage::Cursor,
        limit: crate::remote::wire::PageLimit,
        deltas: Vec<atune_core::trial::TrialDelta>,
        cursor: atune_core::storage::Cursor,
    },
    /// A canonical storage snapshot. `active` identifies a trial delta whose
    /// intermediate reports are being completed through `GetTrial` before the
    /// next snapshot page can advance.
    Snapshot {
        snapshot: StorageSnapshot,
        start_cursor: atune_core::storage::Cursor,
        request: SnapshotRequestRepr,
        limit: crate::remote::wire::PageLimit,
        /// Stable key index for side-state paging. Looking up each key in the
        /// retained B-tree is logarithmic; repeatedly calling `nth` on the
        /// map would make a multi-page walk quadratic in the number of slots.
        state_scopes: Vec<atune_core::storage::Scope>,
    },
}

#[derive(Debug)]
pub(super) enum PageSessionProgress {
    Trial {
        next_from: u64,
    },
    Sync {
        resume_cursor: atune_core::storage::Cursor,
        next: usize,
        active: Option<ActiveTrialProgress>,
    },
    Snapshot {
        next_delta: usize,
        active: Option<ActiveTrialProgress>,
        next_state: usize,
        next_outbox: usize,
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ActiveTrialProgress {
    pub(super) index: usize,
    pub(super) next_from: u64,
}

/// One immutable payload plus independently synchronized continuation state.
///
/// The cache metadata mutex never protects this value's chunk construction or
/// encoding. Borrowers keep the byte charge alive after logical eviction until
/// their final guard is dropped.
#[derive(Debug)]
pub(super) struct PageSession {
    pub(super) data: Arc<PageSessionData>,
    pub(super) progress: Mutex<PageSessionProgress>,
    /// Encoded session bytes counted against the page-session policy;
    /// container and allocator overhead is not represented here.
    bytes: usize,
    borrowers: AtomicUsize,
    removed: AtomicBool,
    accounted: AtomicBool,
    cache: Weak<PageSessionCache>,
}

#[derive(Debug)]
struct PageSessionRecord {
    session: Arc<PageSession>,
    touched: Instant,
}

#[derive(Debug)]
struct PageSessionState {
    sessions: HashMap<PageToken, PageSessionRecord>,
    order: VecDeque<PageToken>,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
    incarnation: u64,
    next_sequence: u64,
}

/// A borrowed page session. Its drop is the release point for retained-byte
/// accounting, even if the session was evicted while this request encoded.
#[derive(Debug)]
pub(super) struct PageSessionBorrow {
    session: Arc<PageSession>,
}

impl std::ops::Deref for PageSessionBorrow {
    type Target = PageSession;

    fn deref(&self) -> &Self::Target {
        &self.session
    }
}

impl Drop for PageSessionBorrow {
    fn drop(&mut self) {
        if self.session.borrowers.fetch_sub(1, Ordering::SeqCst) == 1
            && self.session.removed.load(Ordering::SeqCst)
        {
            self.session.release_accounting();
        }
    }
}

/// Bounded, expiring page-session cache.
#[derive(Debug)]
pub(super) struct PageSessionCache {
    state: Mutex<PageSessionState>,
    self_ref: Weak<Self>,
}

impl PageSessionCache {
    pub(super) fn with_limits(
        incarnation: u64,
        max_entries: usize,
        max_bytes: usize,
        ttl: Duration,
    ) -> Arc<Self> {
        Arc::new_cyclic(|self_ref| Self {
            state: Mutex::new(PageSessionState {
                sessions: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
                max_entries: max_entries.max(1),
                max_bytes: max_bytes.max(1),
                ttl,
                incarnation,
                next_sequence: 1,
            }),
            self_ref: Weak::clone(self_ref),
        })
    }

    #[cfg(test)]
    pub(super) fn insert(&self, data: PageSessionData, bytes: usize) -> Result<PageToken> {
        self.insert_inner(data, bytes).map(|(token, borrow)| {
            drop(borrow);
            token
        })
    }

    pub(super) fn insert_borrowed(
        &self,
        data: PageSessionData,
        bytes: usize,
    ) -> Result<(PageToken, PageSessionBorrow)> {
        self.insert_inner(data, bytes)
    }

    fn insert_inner(
        &self,
        data: PageSessionData,
        bytes: usize,
    ) -> Result<(PageToken, PageSessionBorrow)> {
        let progress = PageSessionProgress::for_data(&data);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if bytes > state.max_bytes {
            return Err(Error::Storage(format!(
                "remote page session exceeds the {}-byte encoded accounting bound",
                state.max_bytes
            )));
        }
        Self::expire_locked(&mut state);
        while state.order.len().saturating_add(1) > state.max_entries
            || state.bytes.saturating_add(bytes) > state.max_bytes
        {
            let Some(evicted) = state.order.iter().copied().find(|token| {
                state
                    .sessions
                    .get(token)
                    .is_some_and(|record| record.session.borrowers.load(Ordering::SeqCst) == 0)
            }) else {
                return Err(Error::Backpressure(
                    "remote page session admission is full; all capacity is borrowed".to_owned(),
                ));
            };
            Self::remove_locked(&mut state, evicted);
        }
        let sequence = state.next_sequence;
        state.next_sequence = sequence.checked_add(1).ok_or_else(|| {
            Error::Storage("remote page session token space is exhausted".to_owned())
        })?;
        let token = PageToken::new(state.incarnation, sequence);
        let session = Arc::new(PageSession {
            data: Arc::new(data),
            progress: Mutex::new(progress),
            bytes,
            borrowers: AtomicUsize::new(1),
            removed: AtomicBool::new(false),
            accounted: AtomicBool::new(true),
            cache: Weak::clone(&self.self_ref),
        });
        state.bytes = state.bytes.saturating_add(bytes);
        state.sessions.insert(
            token,
            PageSessionRecord {
                session: Arc::clone(&session),
                touched: Instant::now(),
            },
        );
        state.order.push_back(token);
        Ok((token, PageSessionBorrow { session }))
    }

    fn expire_locked(state: &mut PageSessionState) {
        let now = Instant::now();
        let ttl = state.ttl;
        let expired: Vec<PageToken> = state
            .sessions
            .iter()
            .filter_map(|(token, session)| {
                (now.saturating_duration_since(session.touched) >= ttl).then_some(*token)
            })
            .collect();
        for token in expired {
            Self::remove_locked(state, token);
        }
    }

    pub(super) fn remove(&self, token: PageToken) -> Option<Arc<PageSession>> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        Self::remove_locked(&mut state, token)
    }

    fn remove_locked(state: &mut PageSessionState, token: PageToken) -> Option<Arc<PageSession>> {
        state.order.retain(|candidate| candidate != &token);
        let session = state.sessions.remove(&token).map(|record| record.session);
        if let Some(session) = &session {
            session.removed.store(true, Ordering::SeqCst);
            if session.borrowers.load(Ordering::SeqCst) == 0 {
                Self::release_accounting_locked(state, session);
            }
        }
        session
    }

    pub(super) fn borrow(&self, token: PageToken) -> Result<PageSessionBorrow> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if token.server_incarnation != state.incarnation {
            return Err(Error::Storage(
                "remote page session belongs to another server incarnation".to_owned(),
            ));
        }
        Self::expire_locked(&mut state);
        let record = state.sessions.get_mut(&token).ok_or_else(|| {
            Error::Storage(
                "remote page session expired or was evicted; restart the read".to_owned(),
            )
        })?;
        record.touched = Instant::now();
        let session = Arc::clone(&record.session);
        // A checked increment, spelled as a compare-exchange loop because
        // `fetch_update` is deprecated and its replacement, `try_update`, is
        // newer than the 1.92 MSRV.
        let mut count = session.borrowers.load(Ordering::SeqCst);
        loop {
            let next = count.checked_add(1).ok_or_else(|| {
                Error::Backpressure("remote page session borrower count is exhausted".to_owned())
            })?;
            match session.borrowers.compare_exchange_weak(
                count,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(actual) => count = actual,
            }
        }
        Ok(PageSessionBorrow { session })
    }

    fn release_accounting_locked(state: &mut PageSessionState, session: &PageSession) {
        if session.accounted.swap(false, Ordering::SeqCst) {
            state.bytes = state.bytes.saturating_sub(session.bytes);
        }
    }

    fn release_accounting(&self, session: &PageSession) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        Self::release_accounting_locked(&mut state, session);
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .sessions
            .len()
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .bytes
    }
}

impl PageSessionProgress {
    fn for_data(data: &PageSessionData) -> Self {
        match data {
            PageSessionData::Trial { .. } => Self::Trial { next_from: 0 },
            PageSessionData::Sync { start_cursor, .. } => Self::Sync {
                resume_cursor: *start_cursor,
                next: 0,
                active: None,
            },
            PageSessionData::Snapshot { .. } => Self::Snapshot {
                next_delta: 0,
                active: None,
                next_state: 0,
                next_outbox: 0,
            },
        }
    }
}

impl PageSession {
    fn release_accounting(&self) {
        if let Some(cache) = self.cache.upgrade() {
            cache.release_accounting(self);
        }
    }
}
