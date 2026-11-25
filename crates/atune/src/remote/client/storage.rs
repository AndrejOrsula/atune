//! Storage and catalog capability forwarding over the remote connection.

use super::paging::{
    ActivePageWalk, MAX_CLIENT_PAGE_SESSIONS, PageWalkKey, SnapshotPage, WalkProgress,
};
use super::{RemoteStorage, paging};
use crate::remote::server::MAX_PAGE_RESTARTS;
use crate::remote::wire::{
    self, PageLimit, PageToken, Payload, Request, SnapshotRequestRepr, WireF64,
};
use atune_core::attrs::UserAttrs;
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::storage::{
    AtomicImportStorage, Cursor, OutboxKey, OutboxRecord, ParamWrite, Scope, SnapshotConsistency,
    SnapshotRequest, StateBlob, Storage, StorageSnapshot, StudyCatalog, StudyCreateOutcome,
    StudyLoadOutcome, StudySummary, SyncPage, TrialLifecycleStorage,
};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::collections::{BTreeMap, BTreeSet};

/// Unwraps a [`Payload::Unit`] response, reporting any other variant as an
/// unexpected reply to `method`.
fn expect_unit(payload: &Payload, method: &'static str) -> Result<()> {
    match payload {
        Payload::Unit => Ok(()),
        _ => Err(super::unexpected(method)),
    }
}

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
        expect_unit(
            &self.call(&Request::SetStudyUserAttr {
                study,
                key: key.to_owned(),
                value,
            })?,
            "set_study_user_attr",
        )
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

    fn write_params(&self, trial: TrialId, batch: &[ParamWrite]) -> Result<()> {
        match self.call(&Request::WriteParams {
            trial,
            batch: wire::batch_to_repr(batch),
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
        expect_unit(
            &self.call(&Request::SetTrialUserAttr {
                trial,
                key: key.to_owned(),
                value,
            })?,
            "set_trial_user_attr",
        )
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        match self.call(&Request::PutState { scope, blob })? {
            Payload::Unit => Ok(()),
            _ => Err(super::unexpected("put_state")),
        }
    }

    fn get_state(&self, scope: &Scope) -> Result<Option<StateBlob>> {
        match self.call(&Request::GetState {
            scope: scope.clone(),
        })? {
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

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<SyncPage> {
        for restart in 0..=MAX_PAGE_RESTARTS {
            let may_restart = restart < MAX_PAGE_RESTARTS;
            match self.walk_sync_pages(study, cursor, may_restart) {
                Ok((mut deltas, at)) => {
                    paging::keep_latest_per_trial(&mut deltas);
                    return Ok(SyncPage {
                        deltas,
                        cursor: at,
                        more: false,
                    });
                }
                Err(error) if may_restart && super::is_page_restart(&error) => {}
                Err(error) => return Err(error),
            }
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
        let _active = begin_page_walk(self, key)?;
        let session = self.page_session_for(key)?;
        finish_sync_page(
            self,
            study,
            limit,
            key,
            self.sync_page(study, cursor, limit, session),
        )
    }

    fn read_snapshot(&self, request: &SnapshotRequest) -> Result<StorageSnapshot> {
        let limit = PageLimit::default();
        for restart in 0..=MAX_PAGE_RESTARTS {
            match collect_snapshot_pages(self, request, limit) {
                Ok(snapshot) => return Ok(snapshot),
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
            let Payload::Trial(chunk) = self.call(&Request::GetTrial {
                trial,
                from: 0,
                limit,
                session: None,
            })?
            else {
                return Err(super::unexpected("get_trial"));
            };
            let result = self.complete_trial(chunk, limit);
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

fn collect_snapshot_pages(
    storage: &RemoteStorage,
    request: &SnapshotRequest,
    limit: PageLimit,
) -> Result<StorageSnapshot> {
    let wire_request = SnapshotRequestRepr::from(request);
    let mut accumulator = SnapshotAccumulator::new(request.cursor());
    let mut session = None;
    let mut progress = WalkProgress::new("snapshot", request.cursor());
    loop {
        let page = storage.snapshot_page(wire_request.clone(), limit, session)?;
        let more = accumulator.append(page, &mut progress)?;
        session = accumulator.session;
        if !more {
            return Ok(accumulator.finish());
        }
    }
}

fn begin_page_walk(storage: &RemoteStorage, key: PageWalkKey) -> Result<ActivePageWalk<'_>> {
    let mut active = storage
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
    Ok(ActivePageWalk {
        active: &storage.active_page_walks,
        key,
    })
}

struct SnapshotAccumulator {
    cursor: Cursor,
    consistency: Option<SnapshotConsistency>,
    deltas: Vec<TrialDelta>,
    states: BTreeMap<Scope, StateBlob>,
    outboxes: Vec<OutboxRecord>,
    seen_state_scopes: BTreeSet<Scope>,
    seen_outbox_keys: BTreeSet<OutboxKey>,
    session: Option<PageToken>,
}

impl SnapshotAccumulator {
    fn new(cursor: Cursor) -> Self {
        Self {
            cursor,
            consistency: None,
            deltas: Vec::new(),
            states: BTreeMap::new(),
            outboxes: Vec::new(),
            seen_state_scopes: BTreeSet::new(),
            seen_outbox_keys: BTreeSet::new(),
            session: None,
        }
    }

    fn append(&mut self, page: SnapshotPage, progress: &mut WalkProgress) -> Result<bool> {
        if self
            .consistency
            .is_some_and(|expected| expected != page.consistency)
        {
            return Err(Error::Storage(
                "remote: snapshot consistency changed between pages".to_owned(),
            ));
        }
        let mut new_side_state = 0;
        for scope in page.states.keys() {
            if self.seen_state_scopes.insert(scope.clone()) {
                new_side_state += 1;
            }
        }
        for record in &page.outboxes {
            if self.seen_outbox_keys.insert(record.key) {
                new_side_state += 1;
            }
        }
        if page.more {
            progress.admit(page.cursor, page.deltas.len(), new_side_state)?;
        }
        self.consistency = Some(page.consistency);
        self.cursor = page.cursor;
        self.deltas.extend(page.deltas);
        self.states.extend(page.states);
        self.outboxes.extend(page.outboxes);
        self.session = page.session;
        Ok(page.more)
    }

    fn finish(self) -> StorageSnapshot {
        StorageSnapshot::new(
            self.deltas,
            self.cursor,
            self.states,
            self.outboxes,
            self.consistency.unwrap_or(SnapshotConsistency::Atomic),
        )
    }
}

fn finish_sync_page(
    storage: &RemoteStorage,
    study: StudyId,
    limit: PageLimit,
    key: PageWalkKey,
    result: Result<(SyncPage, Option<PageToken>)>,
) -> Result<SyncPage> {
    match result {
        Ok((page, next_session)) => {
            let mut sessions = storage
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
                storage.retain_page_session(PageWalkKey::new(study, page.cursor, limit), token)?;
            }
            Ok(page)
        }
        Err(error) if super::is_page_restart(&error) => {
            super::record_page_restart();
            storage
                .page_sessions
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remote::client::paging::{MAX_CLIENT_PAGE_SESSIONS, SnapshotPage};
    use crate::remote::client::{Connection, RemoteStorage};
    use crate::remote::wire::{ClientRole, REQUEST_ID_FIRST};
    use atune_core::id::WorkerId;
    use atune_core::storage::{FinalizationIntent, OutboxKey, OutboxPhase, TerminalOutcome};
    use std::io::BufReader;
    use std::net::{TcpListener, TcpStream};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

    fn disconnected_remote() -> RemoteStorage {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stream = TcpStream::connect(addr).unwrap();
        let _peer = listener.accept().unwrap();
        RemoteStorage {
            conn: Mutex::new(Connection {
                reader: BufReader::new(stream),
                addr,
                lifecycle_v1: false,
                outbox_pages: false,
                atomic_import_version: 0,
                finalization_ownership_v1: false,
                storage_error_escaping_v1: false,
                server_incarnation: 1,
                poisoned: false,
                next_seq: 1,
                next_request_id: REQUEST_ID_FIRST,
            }),
            control: Mutex::new(None),
            page_sessions: Mutex::new(BTreeMap::new()),
            active_page_walks: Mutex::new(BTreeSet::new()),
            addr,
            role: ClientRole::Writer,
            lifecycle_v1: false,
            outbox_pages: false,
            atomic_import_version: 0,
            finalization_ownership_v1: false,
            client_namespace: 1,
            next_operation: AtomicU64::new(1),
            _server: None,
        }
    }

    #[test]
    fn page_walk_limit_allows_exactly_the_configured_number() {
        let remote = disconnected_remote();
        let mut active = remote.active_page_walks.lock().unwrap();
        for index in 0..MAX_CLIENT_PAGE_SESSIONS - 1 {
            active.insert(PageWalkKey::new(
                StudyId::new(index as u64 + 1),
                Cursor::BEGIN,
                PageLimit::default(),
            ));
        }
        drop(active);

        let key = PageWalkKey::new(
            StudyId::new(MAX_CLIENT_PAGE_SESSIONS as u64),
            Cursor::BEGIN,
            PageLimit::default(),
        );
        let active_walk =
            begin_page_walk(&remote, key).expect("the configured limit must be inclusive");
        assert_eq!(
            remote.active_page_walks.lock().unwrap().len(),
            MAX_CLIENT_PAGE_SESSIONS
        );
        drop(active_walk);
        assert_eq!(
            remote.active_page_walks.lock().unwrap().len(),
            MAX_CLIENT_PAGE_SESSIONS - 1
        );
    }

    #[test]
    fn unseen_outbox_record_counts_as_snapshot_walk_progress() {
        let key = OutboxKey::new(TrialId::new(1), WorkerId::new(2), 3);
        let outbox = OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![1.0]),
            phase: OutboxPhase::Initial,
            intent: FinalizationIntent::new(),
            completed_effects: Vec::new(),
        };
        let page = SnapshotPage {
            deltas: Vec::new(),
            cursor: Cursor::BEGIN,
            states: BTreeMap::new(),
            outboxes: vec![outbox],
            consistency: SnapshotConsistency::Atomic,
            more: true,
            session: None,
        };
        let mut accumulator = SnapshotAccumulator::new(Cursor::BEGIN);
        let mut progress = WalkProgress::new("snapshot", Cursor::BEGIN);

        let appended = accumulator.append(page, &mut progress);
        assert!(matches!(appended, Ok(true)), "{appended:?}");
    }
}
