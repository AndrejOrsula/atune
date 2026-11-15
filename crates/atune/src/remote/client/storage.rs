//! Storage and catalog capability forwarding over the remote connection.

use super::RemoteStorage;
use super::paging::{ActivePageWalk, MAX_CLIENT_PAGE_SESSIONS, PageWalkKey, WalkProgress};
use crate::remote::server::MAX_PAGE_RESTARTS;
use crate::remote::wire::{
    PageLimit, Payload, Request, SnapshotRequestRepr, WireF64, batch_to_repr,
};
use atune_core::attrs::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{
    AtomicImportStorage, Cursor, OutboxKey, Scope, SnapshotConsistency, SnapshotRequest, StateBlob,
    Storage, StorageSnapshot, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary,
    SyncPage, TrialLifecycleStorage,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::{BTreeMap, BTreeSet};

impl Storage for RemoteStorage {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        // Validate locally first. A config the wrapped backend would reject —
        // notably a non-finite risk-aversion λ, which JSON serializes to `null`
        // and cannot deserialize — must fail with the *same* typed error the
        // in-process backends return (a faithful proxy) rather than a wire-level
        // "malformed request", and the undeserializable value must never reach
        // the socket.
        cfg.validate()?;
        match self.call(&Request::CreateStudy { cfg })? {
            Payload::StudyId(id) => Ok(id),
            _ => Err(super::unexpected("create_study")),
        }
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        match self.call(&Request::StudyConfig { study })? {
            Payload::StudyConfig(cfg) => Ok(cfg),
            _ => Err(super::unexpected("study_config")),
        }
    }

    fn study_user_attrs(&self, study: StudyId) -> Result<UserAttrs> {
        match self.call(&Request::StudyUserAttrs { study })? {
            Payload::UserAttrs(attrs) => Ok(attrs),
            _ => Err(super::unexpected("study_user_attrs")),
        }
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        match self.call(&Request::SetStudyUserAttr {
            study,
            key: key.to_owned(),
            value,
        })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("set_study_user_attr")),
        }
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        match self.call(&Request::CreateTrial {
            study,
            template: template.map(Into::into),
        })? {
            Payload::TrialRecord(record) => Ok(record),
            _ => Err(super::unexpected("create_trial")),
        }
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        match self.call(&Request::TryTransition { trial, from, to })? {
            Payload::Bool(won) => Ok(won),
            _ => Err(super::unexpected("try_transition")),
        }
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        match self.call(&Request::WriteParams {
            trial,
            batch: batch_to_repr(batch),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("write_params")),
        }
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        match self.call(&Request::Report {
            trial,
            step,
            values: WireF64::wrap_all(values),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("report")),
        }
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        match self.call(&Request::SetValues {
            trial,
            values: WireF64::wrap_all(values),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("set_values")),
        }
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        match self.call(&Request::SetError {
            trial,
            message: message.to_owned(),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("set_error")),
        }
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        match self.call(&Request::Heartbeat { trial, now_millis })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("heartbeat")),
        }
    }

    fn set_trial_user_attr(
        &self,
        trial: TrialId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        match self.call(&Request::SetTrialUserAttr {
            trial,
            key: key.to_owned(),
            value,
        })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("set_trial_user_attr")),
        }
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        match self.call(&Request::PutState { scope, blob })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("put_state")),
        }
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        match self.call(&Request::GetState { scope })? {
            Payload::State(blob) => Ok(blob),
            _ => Err(super::unexpected("get_state")),
        }
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        self.lifecycle_v1
            .then_some(self as &dyn TrialLifecycleStorage)
    }

    fn atomic_import(&self) -> Option<&dyn AtomicImportStorage> {
        (self.atomic_import_version != 0).then_some(self as &dyn AtomicImportStorage)
    }

    fn study_catalog(&self) -> Option<&dyn StudyCatalog> {
        Some(self)
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        let limit = PageLimit::default();
        for restart in 0..=MAX_PAGE_RESTARTS {
            let mut deltas: Vec<TrialDelta> = Vec::new();
            let mut at = cursor;
            let mut session = None;
            let mut progress = WalkProgress::new("sync", cursor);
            let walk = loop {
                match self.sync_page(study, at, limit, session) {
                    Ok((page, next_session)) => {
                        if page.more
                            && let Err(error) = progress.admit(page.cursor, page.deltas.len(), 0)
                        {
                            break Err(error);
                        }
                        at = page.cursor;
                        session = next_session;
                        deltas.extend(page.deltas);
                        if !page.more {
                            break Ok((deltas, at));
                        }
                    }
                    Err(error) if super::is_page_restart(&error) && restart < MAX_PAGE_RESTARTS => {
                        super::record_page_restart();
                        break Err(error);
                    }
                    Err(error) => break Err(error),
                }
            };
            let (mut deltas, at) = match walk {
                Ok(result) => result,
                Err(error) if super::is_page_restart(&error) && restart < MAX_PAGE_RESTARTS => {
                    continue;
                }
                Err(error) => return Err(error),
            };

            // Pages are read one after another from one immutable server
            // session, so a trial cannot be mixed with a later revision. A
            // backend is still allowed to return duplicate sequence entries;
            // preserve the existing latest-entry-wins behavior for that case.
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
            return Ok((deltas, at));
        }
        Err(Error::Storage(
            "remote: page session restart budget exhausted".to_owned(),
        ))
    }

    fn sync_limited(&self, study: StudyId, cursor: Cursor, max_trials: usize) -> Result<SyncPage> {
        let limit = PageLimit {
            max_trials: u32::try_from(max_trials).unwrap_or(u32::MAX),
            ..PageLimit::default()
        };
        let key = PageWalkKey::new(study, cursor, limit);
        let mut active = self
            .active_page_walks
            .lock()
            .map_err(|_| super::poisoned_lock("active page walks"))?;
        if !active.insert(key) {
            return Err(Error::Conflict(
                "remote sync page walk is already in flight for this study and cursor".to_owned(),
            ));
        }
        if active.len() > MAX_CLIENT_PAGE_SESSIONS {
            active.remove(&key);
            return Err(Error::Storage(
                "remote client page-walk limit reached; finish an existing walk first".to_owned(),
            ));
        }
        drop(active);
        let _active = ActivePageWalk {
            active: &self.active_page_walks,
            key,
        };

        let session = self.page_session_for(key)?;
        match self.sync_page(study, cursor, limit, session) {
            Ok((page, next_session)) => {
                let mut sessions = self
                    .page_sessions
                    .lock()
                    .map_err(|_| super::poisoned_lock("page sessions"))?;
                // The caller has advanced this walk. Drop the old cursor key
                // before retaining the continuation so one walk owns one
                // client-side token even when it spans thousands of pages.
                sessions.remove(&key);
                drop(sessions);
                if page.more
                    && let Some(token) = next_session
                {
                    self.retain_page_session(PageWalkKey::new(study, page.cursor, limit), token)?;
                }
                Ok(page)
            }
            Err(error) if super::is_page_restart(&error) => {
                super::record_page_restart();
                self.page_sessions
                    .lock()
                    .map_err(|_| super::poisoned_lock("page sessions"))?
                    .remove(&key);
                Err(Error::Storage(format!(
                    "remote: sync_limited page session restart required; discard partial pages and restart from the original cursor: {error}"
                )))
            }
            Err(error) => Err(error),
        }
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let limit = PageLimit::default();
        let wire_request = SnapshotRequestRepr::from(request);
        for restart in 0..=MAX_PAGE_RESTARTS {
            let mut session = None;
            let mut deltas = Vec::new();
            let mut states = BTreeMap::new();
            let mut outboxes = Vec::new();
            let mut seen_state_scopes = BTreeSet::<Scope>::new();
            let mut seen_outbox_keys = BTreeSet::<OutboxKey>::new();
            let mut cursor = request.cursor();
            let mut consistency = None;
            let mut progress = WalkProgress::new("snapshot", cursor);
            let result = loop {
                match self.snapshot_page(wire_request.clone(), limit, session) {
                    Ok(page) => {
                        if let Some(expected) = consistency
                            && expected != page.consistency
                        {
                            break Err(Error::Storage(
                                "remote: snapshot consistency changed between pages".to_owned(),
                            ));
                        }
                        let mut new_side_state = 0;
                        for scope in page.states.keys() {
                            if seen_state_scopes.insert(scope.clone()) {
                                new_side_state += 1;
                            }
                        }
                        for record in &page.outboxes {
                            if seen_outbox_keys.insert(record.key) {
                                new_side_state += 1;
                            }
                        }
                        if page.more
                            && let Err(error) =
                                progress.admit(page.cursor, page.deltas.len(), new_side_state)
                        {
                            break Err(error);
                        }
                        consistency = Some(page.consistency);
                        cursor = page.cursor;
                        deltas.extend(page.deltas);
                        states.extend(page.states);
                        outboxes.extend(page.outboxes);
                        session = page.session;
                        if !page.more {
                            break Ok(());
                        }
                    }
                    Err(error) => break Err(error),
                }
            };
            match result {
                Ok(()) => {
                    return Ok(StorageSnapshot::new(
                        deltas,
                        cursor,
                        states,
                        outboxes,
                        consistency.unwrap_or(SnapshotConsistency::Atomic),
                    ));
                }
                Err(error) if super::is_page_restart(&error) && restart < MAX_PAGE_RESTARTS => {
                    super::record_page_restart();
                }
                Err(error) => return Err(error),
            }
        }
        Err(Error::Storage(
            "remote: page session restart budget exhausted".to_owned(),
        ))
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        let limit = PageLimit::default();
        for restart in 0..=MAX_PAGE_RESTARTS {
            let result = match self.call(&Request::GetTrial {
                trial,
                from: 0,
                limit,
                session: None,
            })? {
                Payload::Trial(chunk) => self.complete_trial(chunk, limit),
                _ => Err(super::unexpected("get_trial")),
            };
            match result {
                Ok(trial) => return Ok(trial),
                Err(error) if super::is_page_restart(&error) && restart < MAX_PAGE_RESTARTS => {
                    super::record_page_restart();
                }
                Err(error) => return Err(error),
            }
        }
        Err(Error::Storage(
            "remote: page session restart budget exhausted".to_owned(),
        ))
    }
}

impl StudyCatalog for RemoteStorage {
    fn create_if_empty(&self, cfg: StudyConfig) -> Result<StudyCreateOutcome> {
        cfg.validate()?;
        match self.call(&Request::CatalogCreateIfEmpty { cfg })? {
            Payload::CatalogCreate(outcome) => Ok(outcome.into()),
            _ => Err(super::unexpected("catalog_create_if_empty")),
        }
    }

    fn list_studies(&self) -> Result<Vec<StudySummary>> {
        match self.call(&Request::CatalogList)? {
            Payload::StudySummaries(studies) => Ok(studies),
            _ => Err(super::unexpected("catalog_list")),
        }
    }

    fn find_by_name(&self, name: &str) -> Result<StudyLoadOutcome> {
        match self.call(&Request::CatalogFindByName {
            name: name.to_owned(),
        })? {
            Payload::CatalogLoad(outcome) => Ok(outcome.into()),
            _ => Err(super::unexpected("catalog_find_by_name")),
        }
    }
}
