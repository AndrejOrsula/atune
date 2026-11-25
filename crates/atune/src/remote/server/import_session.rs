//! Bounded, expiring staging for the optional atomic-import capability.

use crate::remote::wire::{self, AtomicImportToken, ImportTrialV2};
use atune_core::error::{Error, Result};
use atune_core::storage::{ImportBatch, ImportOutcome, ImportStudy, ImportTrial};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The encoded staging portion of one atomic-import session.  It is separate
/// from the page-session cache because an import has no read continuation and
/// must never be evicted into a backend mutation.
#[derive(Debug)]
struct ImportSessionRecord {
    owner: u64,
    batch: ImportBatch,
    expected_studies: usize,
    expected_trials: usize,
    /// Encoded chunk bytes retained for this session. Container and allocator
    /// overhead is deliberately outside this policy account.
    bytes: usize,
    touched: Instant,
}

#[derive(Debug)]
struct ImportSessionState {
    sessions: HashMap<AtomicImportToken, ImportSessionRecord>,
    /// The sum of every live record's `bytes`, kept exact by each removal.
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    ttl: Duration,
    incarnation: u64,
    next_sequence: u64,
}

/// Bounded, expiring staging for the optional whole-import capability.
///
/// A session is only a collection of decoded source values.  `take` removes it
/// before calling the backend, making commit one-shot even if its response is
/// lost and a caller later presents the same opaque token again.
#[derive(Debug)]
pub(super) struct ImportSessionCache {
    state: Mutex<ImportSessionState>,
}

#[derive(Serialize)]
struct ImportChunkRef<'chunk, T> {
    studies: &'chunk [ImportStudy],
    trials: &'chunk [T],
}

/// Charge value-bearing trials with their V2 encoding, preserving V1's
/// existing accounting for batches that do not need the new grammar.
fn import_chunk_bytes(studies: &[ImportStudy], trials: &[ImportTrial]) -> Result<usize> {
    let bytes = if trials
        .iter()
        .any(|trial| matches!(trial.outcome, ImportOutcome::Pruned(Some(_))))
    {
        let trials: Vec<_> = trials.iter().map(ImportTrialV2::from).collect();
        wire::encoded_len(&ImportChunkRef {
            studies,
            trials: &trials,
        })
    } else {
        wire::encoded_len(&ImportChunkRef { studies, trials })
    };
    bytes.map_err(|err| Error::Storage(format!("remote atomic-import chunk sizing failed: {err}")))
}

impl ImportSessionCache {
    pub(super) fn new_with_limits(
        incarnation: u64,
        max_entries: usize,
        max_bytes: usize,
        ttl: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ImportSessionState {
                sessions: HashMap::new(),
                bytes: 0,
                max_entries: max_entries.max(1),
                max_bytes: max_bytes.max(1),
                ttl,
                incarnation,
                next_sequence: 1,
            }),
        })
    }

    pub(super) fn begin_for_owner(
        &self,
        owner: u64,
        expected_studies: u64,
        expected_trials: u64,
    ) -> Result<AtomicImportToken> {
        let expected_studies =
            usize::try_from(expected_studies).map_err(|_| Error::ResourceLimit {
                resource: "atomic import study count".to_owned(),
                limit: usize::MAX,
            })?;
        let expected_trials =
            usize::try_from(expected_trials).map_err(|_| Error::ResourceLimit {
                resource: "atomic import trial count".to_owned(),
                limit: usize::MAX,
            })?;
        let mut state = self.state.lock().map_err(|_| {
            Error::Storage("remote atomic-import staging state is poisoned".to_owned())
        })?;
        Self::expire_locked(&mut state);
        if state.sessions.len() >= state.max_entries {
            return Err(Error::Backpressure(
                "remote atomic-import staging session capacity is full".to_owned(),
            ));
        }
        let sequence = state.next_sequence;
        state.next_sequence = sequence.checked_add(1).ok_or_else(|| {
            Error::Storage("remote atomic-import session token space is exhausted".to_owned())
        })?;
        let token = AtomicImportToken::new(state.incarnation, sequence);
        state.sessions.insert(
            token,
            ImportSessionRecord {
                owner,
                batch: ImportBatch {
                    studies: Vec::new(),
                    trials: Vec::new(),
                },
                expected_studies,
                expected_trials,
                bytes: 0,
                touched: Instant::now(),
            },
        );
        Ok(token)
    }

    pub(super) fn append_for_owner(
        &self,
        owner: u64,
        token: AtomicImportToken,
        studies: Vec<ImportStudy>,
        trials: Vec<ImportTrial>,
    ) -> Result<()> {
        if import_chunk_is_empty(&studies, &trials) {
            return Err(Error::Conflict(
                "remote atomic-import staging chunk is empty".to_owned(),
            ));
        }
        let chunk_bytes = import_chunk_bytes(&studies, &trials)?;
        let mut state = self.state.lock().map_err(|_| {
            Error::Storage("remote atomic-import staging state is poisoned".to_owned())
        })?;
        Self::expire_locked(&mut state);
        Self::check_token(&state, token)?;
        let max_bytes = state.max_bytes;
        let retained_bytes = state.bytes;
        let record = state.sessions.get_mut(&token).ok_or_else(|| {
            Error::Storage(
                "remote atomic-import staging session expired or was abandoned".to_owned(),
            )
        })?;
        if record.owner != owner {
            return Err(Error::Conflict(
                "remote atomic-import staging session belongs to another connection".to_owned(),
            ));
        }
        validate_append(
            record,
            studies.len(),
            trials.len(),
            chunk_bytes,
            max_bytes,
            retained_bytes,
        )?;
        record.batch.studies.extend(studies);
        record.batch.trials.extend(trials);
        record.bytes = record.bytes.saturating_add(chunk_bytes);
        record.touched = Instant::now();
        state.bytes = state.bytes.saturating_add(chunk_bytes);
        Ok(())
    }

    /// Removes one complete session and returns its batch.  The staging byte
    /// account is released before backend work starts.
    pub(super) fn take_for_owner(
        &self,
        owner: u64,
        token: AtomicImportToken,
    ) -> Result<ImportBatch> {
        let mut state = self.state.lock().map_err(|_| {
            Error::Storage("remote atomic-import staging state is poisoned".to_owned())
        })?;
        Self::expire_locked(&mut state);
        Self::check_token(&state, token)?;
        let Some(record) = state.sessions.get(&token) else {
            return Err(Error::Storage(
                "remote atomic-import staging session expired or was abandoned".to_owned(),
            ));
        };
        if record.owner != owner {
            return Err(Error::Conflict(
                "remote atomic-import staging session belongs to another connection".to_owned(),
            ));
        }
        validate_complete_session(record)?;
        let record = state.sessions.remove(&token).ok_or_else(|| {
            Error::Storage(
                "remote atomic-import staging session expired or was abandoned".to_owned(),
            )
        })?;
        state.bytes = state.bytes.saturating_sub(record.bytes);
        Ok(record.batch)
    }

    pub(super) fn abort_for_owner(&self, owner: u64, token: AtomicImportToken) -> Result<()> {
        let mut state = self.state.lock().map_err(|_| {
            Error::Storage("remote atomic-import staging state is poisoned".to_owned())
        })?;
        Self::expire_locked(&mut state);
        Self::check_token(&state, token)?;
        if state
            .sessions
            .get(&token)
            .is_some_and(|record| record.owner != owner)
        {
            return Err(Error::Conflict(
                "remote atomic-import staging session belongs to another connection".to_owned(),
            ));
        }
        if let Some(record) = state.sessions.remove(&token) {
            state.bytes = state.bytes.saturating_sub(record.bytes);
        }
        Ok(())
    }

    pub(super) fn abort_owner(&self, owner: u64) -> Result<()> {
        let mut state = self.state.lock().map_err(|_| {
            Error::Storage("remote atomic-import staging state is poisoned".to_owned())
        })?;
        Self::expire_locked(&mut state);
        Self::remove_where(&mut state, |record| record.owner == owner);
        Ok(())
    }

    fn check_token(state: &ImportSessionState, token: AtomicImportToken) -> Result<()> {
        if token.server_incarnation() != state.incarnation {
            return Err(Error::Conflict(
                "remote atomic-import session belongs to another server incarnation".to_owned(),
            ));
        }
        Ok(())
    }

    fn expire_locked(state: &mut ImportSessionState) {
        Self::expire_at(state, Instant::now());
    }

    /// Removes every session idle for at least the TTL as of `now`.
    fn expire_at(state: &mut ImportSessionState, now: Instant) {
        let ttl = state.ttl;
        Self::remove_where(state, |record| {
            now.saturating_duration_since(record.touched) >= ttl
        });
    }

    /// Removes every matching session in one pass over the map and releases
    /// exactly their retained bytes. A burst of expiries or one owner's many
    /// sessions therefore costs one scan, not one scan per removed token.
    fn remove_where(
        state: &mut ImportSessionState,
        mut remove: impl FnMut(&ImportSessionRecord) -> bool,
    ) {
        let mut released = 0_usize;
        state.sessions.retain(|_, record| {
            let removed = remove(record);
            if removed {
                released = released.saturating_add(record.bytes);
            }
            !removed
        });
        state.bytes = state.bytes.saturating_sub(released);
    }
}

fn validate_complete_session(record: &ImportSessionRecord) -> Result<()> {
    if record.batch.studies.len() != record.expected_studies
        || record.batch.trials.len() != record.expected_trials
    {
        return Err(Error::Conflict(format!(
            "remote atomic-import staging is incomplete ({} of {} studies, {} of {} trials)",
            record.batch.studies.len(),
            record.expected_studies,
            record.batch.trials.len(),
            record.expected_trials
        )));
    }
    Ok(())
}

fn import_chunk_is_empty(studies: &[ImportStudy], trials: &[ImportTrial]) -> bool {
    studies.is_empty() && trials.is_empty()
}

fn validate_append(
    record: &ImportSessionRecord,
    added_studies: usize,
    added_trials: usize,
    chunk_bytes: usize,
    max_bytes: usize,
    retained_bytes: usize,
) -> Result<()> {
    let next_studies = record
        .batch
        .studies
        .len()
        .checked_add(added_studies)
        .ok_or_else(|| Error::ResourceLimit {
            resource: "atomic import study count".to_owned(),
            limit: record.expected_studies,
        })?;
    let next_trials = record
        .batch
        .trials
        .len()
        .checked_add(added_trials)
        .ok_or_else(|| Error::ResourceLimit {
            resource: "atomic import trial count".to_owned(),
            limit: record.expected_trials,
        })?;
    validate_expected_count("studies", next_studies, record.expected_studies)?;
    validate_expected_count("trials", next_trials, record.expected_trials)?;
    if chunk_bytes > max_bytes
        || record.bytes.saturating_add(chunk_bytes) > max_bytes
        || retained_bytes.saturating_add(chunk_bytes) > max_bytes
    {
        return Err(Error::ResourceLimit {
            resource: "atomic import staging bytes".to_owned(),
            limit: max_bytes,
        });
    }
    Ok(())
}

fn validate_expected_count(kind: &str, actual: usize, expected: usize) -> Result<()> {
    if actual > expected {
        return Err(Error::Conflict(format!(
            "remote atomic-import staging received {actual} {kind}, expected {expected}"
        )));
    }
    Ok(())
}

#[derive(Debug)]
pub(super) struct ImportOwnerGuard<'cache> {
    pub(super) cache: &'cache ImportSessionCache,
    pub(super) owner: u64,
}

impl Drop for ImportOwnerGuard<'_> {
    fn drop(&mut self) {
        let _ = self.cache.abort_owner(self.owner);
    }
}

#[cfg(test)]
mod tests {
    use super::ImportSessionCache;
    use atune_core::error::Error;
    use atune_core::storage::{ImportBatch, ImportOutcome, ImportStudy, ImportTrial};
    use atune_core::study::StudyConfig;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    fn study(name: &str) -> ImportStudy {
        ImportStudy {
            config: StudyConfig::new(name),
            user_attrs: BTreeMap::new(),
        }
    }

    fn staged(cache: &ImportSessionCache, owner: u64, name: &str) -> super::AtomicImportToken {
        let token = cache
            .begin_for_owner(owner, 1, 0)
            .expect("the session fits");
        cache
            .append_for_owner(owner, token, vec![study(name)], Vec::new())
            .expect("the chunk fits");
        token
    }

    #[test]
    fn incomplete_session_rejects_each_missing_component() {
        let studies_only = super::ImportSessionRecord {
            owner: 1,
            batch: ImportBatch {
                studies: vec![study("complete-study")],
                trials: Vec::new(),
            },
            expected_studies: 1,
            expected_trials: 1,
            bytes: 0,
            touched: Instant::now(),
        };
        assert!(matches!(
            super::validate_complete_session(&studies_only),
            Err(Error::Conflict(message)) if message.contains("0 of 1 trials")
        ));

        let trials_only = super::ImportSessionRecord {
            owner: 1,
            batch: ImportBatch {
                studies: Vec::new(),
                trials: vec![import_trial()],
            },
            expected_studies: 1,
            expected_trials: 1,
            bytes: 0,
            touched: Instant::now(),
        };
        assert!(matches!(
            super::validate_complete_session(&trials_only),
            Err(Error::Conflict(message)) if message.contains("0 of 1 studies")
        ));
    }

    #[test]
    fn append_byte_limit_accepts_exact_capacity_and_rejects_each_overflow() {
        let limit = 10;
        let mut record = super::ImportSessionRecord {
            owner: 1,
            batch: ImportBatch {
                studies: Vec::new(),
                trials: Vec::new(),
            },
            expected_studies: 0,
            expected_trials: 0,
            bytes: 0,
            touched: Instant::now(),
        };

        super::validate_append(&record, 0, 0, limit, limit, 0)
            .expect("a chunk exactly at the byte limit fits");
        assert!(matches!(
            super::validate_append(&record, 0, 0, limit + 1, limit, 0),
            Err(Error::ResourceLimit { resource, limit: 10 })
                if resource == "atomic import staging bytes"
        ));

        record.bytes = limit - 1;
        super::validate_append(&record, 0, 0, 1, limit, 0)
            .expect("a session exactly at the byte limit fits");
        record.bytes = limit;
        assert!(matches!(
            super::validate_append(&record, 0, 0, 1, limit, 0),
            Err(Error::ResourceLimit { resource, limit: 10 })
                if resource == "atomic import staging bytes"
        ));

        record.bytes = 0;
        super::validate_append(&record, 0, 0, 1, limit, limit - 1)
            .expect("retained bytes exactly at the byte limit fit");
        assert!(matches!(
            super::validate_append(&record, 0, 0, 1, limit, limit),
            Err(Error::ResourceLimit { resource, limit: 10 })
                if resource == "atomic import staging bytes"
        ));
    }

    fn import_trial() -> ImportTrial {
        ImportTrial {
            study: 0,
            params: Vec::new(),
            intermediates: Vec::new(),
            user_attrs: BTreeMap::new(),
            constraints: None,
            outcome: ImportOutcome::Unfinished,
        }
    }

    #[test]
    fn mass_expiry_removes_every_expired_session_and_keeps_exact_bytes() {
        const SESSIONS: usize = 64;
        let ttl = Duration::from_mins(1);
        let cache = ImportSessionCache::new_with_limits(7, SESSIONS, usize::MAX, ttl);
        let tokens: Vec<_> = (0..SESSIONS)
            .map(|index| staged(&cache, 1, &format!("study-{index}")))
            .collect();

        let later = Instant::now()
            .checked_add(ttl * 2)
            .expect("two TTLs from now is a representable instant");
        let mut state = cache.state.lock().expect("healthy staging state");
        // Odd sessions were touched at `later`; at `later` the even half has
        // been idle for two TTLs and expires in the same pass.
        let mut live_bytes = 0_usize;
        for token in tokens.iter().skip(1).step_by(2) {
            let record = state.sessions.get_mut(token).expect("staged session");
            record.touched = later;
            live_bytes += record.bytes;
        }
        assert!(live_bytes > 0 && state.bytes > live_bytes);
        ImportSessionCache::expire_at(&mut state, later);

        assert_eq!(state.sessions.len(), SESSIONS / 2);
        assert_eq!(state.bytes, live_bytes, "only live bytes stay accounted");
        assert_eq!(
            state.bytes,
            state
                .sessions
                .values()
                .map(|record| record.bytes)
                .sum::<usize>()
        );
        for (index, token) in tokens.iter().enumerate() {
            assert_eq!(
                state.sessions.contains_key(token),
                index % 2 == 1,
                "session {index}"
            );
        }
        drop(state);

        let batch = cache
            .take_for_owner(1, tokens[1])
            .expect("a live session still commits");
        assert_eq!(batch.studies, vec![study("study-1")]);
        assert!(matches!(
            cache.take_for_owner(1, tokens[0]),
            Err(Error::Storage(message)) if message.contains("expired")
        ));
    }

    #[test]
    fn owner_abort_removes_all_its_sessions_and_keeps_exact_bytes() {
        let cache = ImportSessionCache::new_with_limits(7, 16, usize::MAX, Duration::from_mins(1));
        for index in 0..6 {
            staged(&cache, 1 + index % 2, &format!("owned-{index}"));
        }
        let kept = {
            let state = cache.state.lock().expect("healthy staging state");
            state
                .sessions
                .values()
                .filter(|record| record.owner == 2)
                .map(|record| record.bytes)
                .sum::<usize>()
        };

        cache.abort_owner(1).expect("healthy staging state");

        let state = cache.state.lock().expect("healthy staging state");
        assert_eq!(state.sessions.len(), 3);
        assert!(state.sessions.values().all(|record| record.owner == 2));
        assert_eq!(state.bytes, kept);
    }

    #[test]
    fn poisoned_staging_cache_returns_error_and_owner_cleanup_skips_it() {
        let cache = ImportSessionCache::new_with_limits(7, 4, usize::MAX, Duration::from_mins(1));
        let poisoner = Arc::clone(&cache);
        assert!(
            thread::spawn(move || {
                let _state = poisoner.state.lock().expect("initially healthy");
                panic!("poison staging state");
            })
            .join()
            .is_err()
        );

        assert!(matches!(
            cache.begin_for_owner(1, 0, 0),
            Err(Error::Storage(message)) if message.contains("poisoned")
        ));
        assert!(matches!(
            cache.abort_owner(1),
            Err(Error::Storage(message)) if message.contains("poisoned")
        ));
        // Connection-guard cleanup remains non-panicking during unwinding.
        let _guard = super::ImportOwnerGuard {
            cache: &cache,
            owner: 1,
        };
    }
}
