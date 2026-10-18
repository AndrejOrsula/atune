//! Bounded, expiring staging for the optional atomic-import capability.

use crate::remote::wire::{AtomicImportToken, encoded_len};
use atune_core::error::{Error, Result};
use atune_core::storage::{ImportBatch, ImportStudy, ImportTrial};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};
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
    order: VecDeque<AtomicImportToken>,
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
struct ImportChunkRef<'a> {
    studies: &'a [ImportStudy],
    trials: &'a [ImportTrial],
}

impl ImportSessionCache {
    pub(super) fn with_limits(
        incarnation: u64,
        max_entries: usize,
        max_bytes: usize,
        ttl: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ImportSessionState {
                sessions: HashMap::new(),
                order: VecDeque::new(),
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
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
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
        state.order.push_back(token);
        Ok(token)
    }

    pub(super) fn append_for_owner(
        &self,
        owner: u64,
        token: AtomicImportToken,
        studies: Vec<ImportStudy>,
        trials: Vec<ImportTrial>,
    ) -> Result<()> {
        if studies.is_empty() && trials.is_empty() {
            return Err(Error::Conflict(
                "remote atomic-import staging chunk is empty".to_owned(),
            ));
        }
        let chunk_bytes = encoded_len(&ImportChunkRef {
            studies: &studies,
            trials: &trials,
        })
        .map_err(|err| {
            Error::Storage(format!("remote atomic-import chunk sizing failed: {err}"))
        })?;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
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
        let next_studies = record
            .batch
            .studies
            .len()
            .checked_add(studies.len())
            .ok_or_else(|| Error::ResourceLimit {
                resource: "atomic import study count".to_owned(),
                limit: record.expected_studies,
            })?;
        let next_trials = record
            .batch
            .trials
            .len()
            .checked_add(trials.len())
            .ok_or_else(|| Error::ResourceLimit {
                resource: "atomic import trial count".to_owned(),
                limit: record.expected_trials,
            })?;
        if next_studies > record.expected_studies {
            return Err(Error::Conflict(format!(
                "remote atomic-import staging received {next_studies} studies, expected {}",
                record.expected_studies
            )));
        }
        if next_trials > record.expected_trials {
            return Err(Error::Conflict(format!(
                "remote atomic-import staging received {next_trials} trials, expected {}",
                record.expected_trials
            )));
        }
        if chunk_bytes > max_bytes
            || record.bytes.saturating_add(chunk_bytes) > max_bytes
            || retained_bytes.saturating_add(chunk_bytes) > max_bytes
        {
            return Err(Error::ResourceLimit {
                resource: "atomic import staging bytes".to_owned(),
                limit: max_bytes,
            });
        }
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
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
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
        let record = state.sessions.remove(&token).ok_or_else(|| {
            Error::Storage(
                "remote atomic-import staging session expired or was abandoned".to_owned(),
            )
        })?;
        state.order.retain(|candidate| candidate != &token);
        state.bytes = state.bytes.saturating_sub(record.bytes);
        Ok(record.batch)
    }

    pub(super) fn abort_for_owner(&self, owner: u64, token: AtomicImportToken) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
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
            state.order.retain(|candidate| candidate != &token);
            state.bytes = state.bytes.saturating_sub(record.bytes);
        }
        Ok(())
    }

    pub(super) fn abort_owner(&self, owner: u64) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        Self::expire_locked(&mut state);
        let owned_tokens: Vec<AtomicImportToken> = state
            .sessions
            .iter()
            .filter_map(|(token, record)| (record.owner == owner).then_some(*token))
            .collect();
        for token in owned_tokens {
            if let Some(record) = state.sessions.remove(&token) {
                state.bytes = state.bytes.saturating_sub(record.bytes);
            }
            state.order.retain(|candidate| candidate != &token);
        }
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
        let now = Instant::now();
        let ttl = state.ttl;
        let expired: Vec<AtomicImportToken> = state
            .sessions
            .iter()
            .filter_map(|(token, record)| {
                (now.saturating_duration_since(record.touched) >= ttl).then_some(*token)
            })
            .collect();
        for token in expired {
            if let Some(record) = state.sessions.remove(&token) {
                state.bytes = state.bytes.saturating_sub(record.bytes);
            }
            state.order.retain(|candidate| candidate != &token);
        }
    }
}

#[derive(Debug)]
pub(super) struct ImportOwnerGuard<'a> {
    pub(super) cache: &'a ImportSessionCache,
    pub(super) owner: u64,
}

impl Drop for ImportOwnerGuard<'_> {
    fn drop(&mut self) {
        self.cache.abort_owner(self.owner);
    }
}
