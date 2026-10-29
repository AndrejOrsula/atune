//! Bounded, expiring page sessions: the immutable read snapshots retained while
//! a client walks paged `GetTrial`, `Sync`, and snapshot reads.

use crate::remote::wire::{PageToken, SnapshotRequestRepr};
use atune_core::error::{Error, Result};
use atune_core::id::StudyId;
use atune_core::storage::StorageSnapshot;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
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
    /// Full scans of `order`, which is what makes per-token removal linear.
    #[cfg(test)]
    order_scans: usize,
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
    pub(super) fn new_with_limits(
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
                #[cfg(test)]
                order_scans: 0,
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
        let progress = PageSessionProgress::new(&data);
        let mut state = self.state.lock().map_err(|_| {
            Error::Storage("remote page-session cache state is poisoned".to_owned())
        })?;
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
        Self::expire_at(state, Instant::now());
    }

    /// Removes every session idle for at least the TTL as of `now` with one
    /// pass over the map and one over the admission order, so a burst of
    /// expiries is linear rather than one order scan per expired token. Each
    /// removed session follows the same release rule as [`Self::remove_locked`].
    fn expire_at(state: &mut PageSessionState, now: Instant) {
        let ttl = state.ttl;
        let expired: Vec<Arc<PageSession>> = state
            .sessions
            .extract_if(|_, record| now.saturating_duration_since(record.touched) >= ttl)
            .map(|(_, record)| record.session)
            .collect();
        if expired.is_empty() {
            return;
        }
        let sessions = &state.sessions;
        state.order.retain(|token| sessions.contains_key(token));
        #[cfg(test)]
        {
            state.order_scans += 1;
        }
        for session in &expired {
            Self::mark_removed_locked(state, session);
        }
    }

    pub(super) fn remove(&self, token: PageToken) -> Result<Option<Arc<PageSession>>> {
        let mut state = self.state.lock().map_err(|_| {
            Error::Storage("remote page-session cache state is poisoned".to_owned())
        })?;
        Ok(Self::remove_locked(&mut state, token))
    }

    fn remove_locked(state: &mut PageSessionState, token: PageToken) -> Option<Arc<PageSession>> {
        state.order.retain(|candidate| candidate != &token);
        #[cfg(test)]
        {
            state.order_scans += 1;
        }
        let session = state.sessions.remove(&token).map(|record| record.session);
        if let Some(session) = &session {
            Self::mark_removed_locked(state, session);
        }
        session
    }

    /// Marks a session logically removed. Its byte charge is released now if
    /// nobody borrows it, otherwise by its final borrower's drop.
    fn mark_removed_locked(state: &mut PageSessionState, session: &PageSession) {
        session.removed.store(true, Ordering::SeqCst);
        if session.borrowers.load(Ordering::SeqCst) == 0 {
            Self::release_accounting_locked(state, session);
        }
    }

    pub(super) fn borrow(&self, token: PageToken) -> Result<PageSessionBorrow> {
        let mut state = self.state.lock().map_err(|_| {
            Error::Storage("remote page-session cache state is poisoned".to_owned())
        })?;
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
        // Final-borrow cleanup is best-effort: never inspect poisoned cache
        // state. The accounting remains retained until the cache is dropped.
        if let Ok(mut state) = self.state.lock() {
            Self::release_accounting_locked(&mut state, session);
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> Result<usize> {
        self.state
            .lock()
            .map(|state| state.sessions.len())
            .map_err(|_| Error::Storage("remote page-session cache state is poisoned".to_owned()))
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> Result<usize> {
        self.state
            .lock()
            .map(|state| state.bytes)
            .map_err(|_| Error::Storage("remote page-session cache state is poisoned".to_owned()))
    }
}

impl PageSessionProgress {
    fn new(data: &PageSessionData) -> Self {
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
    pub(super) fn lock_progress(&self) -> Result<MutexGuard<'_, PageSessionProgress>> {
        self.progress
            .lock()
            .map_err(|_| Error::Storage("remote page-session progress is poisoned".to_owned()))
    }

    fn release_accounting(&self) {
        if let Some(cache) = self.cache.upgrade() {
            cache.release_accounting(self);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PageSessionCache, PageSessionData};
    use crate::remote::wire::PageLimit;
    use atune_core::error::Error;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::trial::FrozenTrial;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    fn trial_data(id: u64) -> PageSessionData {
        PageSessionData::Trial {
            trial: FrozenTrial::new(TrialId::new(id), TrialNumber::new(id), StudyId::new(1), 0),
            limit: PageLimit::default(),
        }
    }

    #[test]
    fn mass_expiry_is_one_order_scan_and_keeps_live_sessions_with_exact_bytes() {
        const SESSIONS: u64 = 128;
        let ttl = Duration::from_mins(1);
        let cache = PageSessionCache::new_with_limits(9, 128, usize::MAX, ttl);
        let charge = |id: u64| 16 + usize::try_from(id).expect("small test id");
        let tokens: Vec<_> = (0..SESSIONS)
            .map(|id| {
                cache
                    .insert(trial_data(id), charge(id))
                    .expect("the session fits")
            })
            .collect();
        // An expired session that is mid-encode keeps its charge until its
        // final borrower drops, exactly as a single removal does.
        let lease = cache.borrow(tokens[0]).expect("a fresh session borrows");

        let later = Instant::now()
            .checked_add(ttl * 2)
            .expect("two TTLs from now is a representable instant");
        let mut state = cache.state.lock().expect("healthy page-session state");
        let mut live_bytes = 0_usize;
        let live_sessions = (0..SESSIONS).zip(&tokens).skip(1).step_by(2);
        for (id, token) in live_sessions {
            state
                .sessions
                .get_mut(token)
                .expect("admitted session")
                .touched = later;
            live_bytes += charge(id);
        }
        let scans_before = state.order_scans;
        PageSessionCache::expire_at(&mut state, later);

        assert_eq!(
            state.order_scans - scans_before,
            1,
            "64 expiries must cost one admission-order scan, not one per token"
        );
        assert_eq!(state.sessions.len(), tokens.len() / 2);
        let live_in_order: Vec<_> = tokens.iter().copied().skip(1).step_by(2).collect();
        assert_eq!(
            state.order.iter().copied().collect::<Vec<_>>(),
            live_in_order,
            "the admission order keeps exactly the live tokens, in order"
        );
        assert_eq!(state.bytes, live_bytes + charge(0));
        drop(state);

        drop(lease);
        assert_eq!(
            cache.bytes().expect("healthy cache"),
            live_bytes,
            "the last borrower releases"
        );
        cache
            .borrow(tokens[1])
            .expect("a live session stays borrowable");
        assert!(matches!(
            cache.borrow(tokens[2]),
            Err(Error::Storage(message)) if message.contains("expired or was evicted")
        ));
    }

    #[test]
    fn poisoned_cache_operations_fail_and_borrow_drop_skips_accounting() {
        let cache = PageSessionCache::new_with_limits(9, 2, 1024, Duration::from_mins(1));
        let token = cache.insert(trial_data(1), 32).expect("session fits");
        let lease = cache.borrow(token).expect("session borrows");
        let poisoner = Arc::clone(&cache);
        assert!(
            thread::spawn(move || {
                let _state = poisoner.state.lock().expect("initially healthy");
                panic!("poison cache state");
            })
            .join()
            .is_err()
        );

        assert!(matches!(
            cache.borrow(token),
            Err(Error::Storage(message)) if message.contains("poisoned")
        ));
        assert!(matches!(
            cache.remove(token),
            Err(Error::Storage(message)) if message.contains("poisoned")
        ));
        drop(lease);
    }

    #[test]
    fn poisoned_progress_returns_typed_error() {
        let cache = PageSessionCache::new_with_limits(9, 2, 1024, Duration::from_mins(1));
        let token = cache.insert(trial_data(2), 32).expect("session fits");
        let lease = cache.borrow(token).expect("session borrows");
        let poisoner = Arc::clone(&lease.session);
        assert!(
            thread::spawn(move || {
                let _progress = poisoner.progress.lock().expect("initially healthy");
                panic!("poison page progress");
            })
            .join()
            .is_err()
        );

        assert!(matches!(
            lease.lock_progress(),
            Err(Error::Storage(message)) if message.contains("progress is poisoned")
        ));
    }
}
