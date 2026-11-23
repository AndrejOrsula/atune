use atune_core::error::{Error, Result};
use atune_core::id::StudyId;
use atune_core::storage::{
    AbandonRequest, AtomicImportStorage, ClaimRequest, Cursor, FailStaleRequest,
    FencedMutationRequest, FinalizationIntent, ImportBatch, ImportBatchResult, LeaseObservation,
    OutboxAdvanceRequest, OutboxKey, OutboxPhase, ParamWrite, RenewRequest, ReservationOutcome,
    ReserveAndCreateRequest, Scope, StateBlob, Storage, SyncPage, TerminalRequest,
    TrialLifecycleStorage, TrialOwnerToken,
};
use atune_core::trial::{FrozenTrial, TrialRecord, TrialState, TrialTemplate};
use rusqlite::{Connection, Savepoint};
use std::sync::{Mutex, MutexGuard};

use super::{SqliteStorage, StudyConfig, TrialId, capability, encode, lifecycle};
use atune_core::storage;

impl SqliteStorage {
    /// Publishes one fully staged import under one outer `SQLite` transaction.
    ///
    /// The core interpreter intentionally calls a `Storage` object one
    /// operation at a time. `SqliteImportView` turns those calls into
    /// savepoints on this owned outer transaction, so every existing
    /// SQL helper remains reusable without ambient thread-local state.
    ///
    /// An error from the final `COMMIT` is [`Error::OutcomeUncertain`]: `SQLite`
    /// may report one after the transaction became durable, so the batch may
    /// have been published.
    fn import_batch_transaction(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        if self.read_only {
            return Err(self.read_only_write_error());
        }
        let _operation = self.operation_lock()?;
        let mut guard = self.lock()?;
        guard
            .execute_batch("BEGIN IMMEDIATE")
            .map_err(|err| encode::sql("starting an atomic import transaction", &err))?;
        let transaction = Mutex::new(OpenImportTransaction {
            connection: &mut guard,
            open: true,
        });

        let result = {
            let view = SqliteImportView {
                storage: self,
                transaction: &transaction,
            };
            let result = storage::apply_import_batch(&view, batch);
            #[cfg(test)]
            assert!(
                !super::tests::PANIC_INSIDE_IMPORT.with(|armed| armed.replace(false)),
                "injected panic inside an atomic import"
            );
            result
        };
        finish_import_transaction(&transaction, result)
    }
}

fn finish_import_transaction(
    transaction: &Mutex<OpenImportTransaction<'_>>,
    result: Result<ImportBatchResult>,
) -> Result<ImportBatchResult> {
    match result {
        Ok(value) => {
            let commit = lock_import_transaction(transaction)?.commit();
            match commit {
                Ok(()) => Ok(value),
                Err(err) => {
                    // A commit error may be reported after SQLite has made
                    // the transaction durable. Rollback is only cleanup for
                    // the still-open case; the caller receives the typed
                    // uncertainty, never an invitation to blindly retry.
                    let _ = lock_import_transaction(transaction)?.rollback();
                    Err(Error::OutcomeUncertain(format!(
                        "sqlite: atomic import commit failed: {err}"
                    )))
                }
            }
        }
        Err(error) => {
            let rollback_result = lock_import_transaction(transaction)?.rollback();
            if let Err(rollback) = rollback_result {
                return Err(Error::Storage(format!(
                    "sqlite: atomic import failed ({error}); rollback failed ({rollback})"
                )));
            }
            Err(error)
        }
    }
}

fn lock_import_transaction<'a, 'connection>(
    transaction: &'a Mutex<OpenImportTransaction<'connection>>,
) -> Result<MutexGuard<'a, OpenImportTransaction<'connection>>> {
    transaction
        .lock()
        .map_err(|_| Error::Storage("sqlite: atomic import transaction lock poisoned".to_owned()))
}

/// Owns the connection borrow for the full import lifetime. The `Mutex` lets
/// the import view satisfy `Storage: Send + Sync`; its inner value still drops
/// directly, without locking or recovering poison. Its cleanup therefore runs
/// before the connection mutex guard is released, including during unwind.
struct OpenImportTransaction<'connection> {
    connection: &'connection mut Connection,
    open: bool,
}

impl OpenImportTransaction<'_> {
    fn commit(&mut self) -> rusqlite::Result<()> {
        self.connection.execute_batch("COMMIT")?;
        self.open = false;
        Ok(())
    }

    fn rollback(&mut self) -> rusqlite::Result<()> {
        self.connection.execute_batch("ROLLBACK")?;
        self.open = false;
        Ok(())
    }
}

impl Drop for OpenImportTransaction<'_> {
    fn drop(&mut self) {
        if self.open {
            let _ = self.connection.execute_batch("ROLLBACK");
        }
    }
}

/// A view used only while [`SqliteStorage::import_batch_transaction`] owns
/// the outer transaction gate.
///
/// Each call commits a savepoint, not a database transaction. The view is
/// intentionally narrow: the core import interpreter needs only study
/// creation, study attributes, and the lifecycle capability. Unsupported
/// methods cannot accidentally escape the outer atomic publication boundary.
struct SqliteImportView<'storage, 'connection> {
    storage: &'storage SqliteStorage,
    transaction: &'storage Mutex<OpenImportTransaction<'connection>>,
}

impl SqliteImportView<'_, '_> {
    fn with_savepoint<T>(&self, op: impl FnOnce(&Savepoint<'_>) -> Result<T>) -> Result<T> {
        let mut transaction = lock_import_transaction(self.transaction)?;
        let savepoint = Savepoint::new(&mut *transaction.connection)
            .map_err(|err| encode::sql("starting an atomic import savepoint", &err))?;
        let value = op(&savepoint)?;
        savepoint
            .commit()
            .map_err(|err| encode::sql("committing an atomic import savepoint", &err))?;
        Ok(value)
    }
}

fn import_view_unsupported<T>(what: &str) -> Result<T> {
    Err(Error::Unsupported(format!(
        "sqlite atomic import view does not expose {what}"
    )))
}

impl Storage for SqliteImportView<'_, '_> {
    fn create_study(&self, cfg: StudyConfig) -> Result<StudyId> {
        cfg.validate()?;
        self.with_savepoint(|tx| capability::insert_study(tx, &cfg))
    }

    fn study_config(&self, _study: StudyId) -> Result<StudyConfig> {
        import_view_unsupported("study configuration")
    }

    fn create_trial(
        &self,
        _study: StudyId,
        _template: Option<TrialTemplate>,
    ) -> Result<TrialRecord> {
        import_view_unsupported("trial creation")
    }

    fn try_transition(&self, _trial: TrialId, _from: TrialState, _to: TrialState) -> Result<bool> {
        import_view_unsupported("trial transitions")
    }

    fn write_params(&self, _trial: TrialId, _batch: &[ParamWrite]) -> Result<()> {
        import_view_unsupported("raw parameter writes")
    }

    fn report(&self, _trial: TrialId, _step: u64, _values: &[f64]) -> Result<()> {
        import_view_unsupported("raw reports")
    }

    fn set_values(&self, _trial: TrialId, _values: &[f64]) -> Result<()> {
        import_view_unsupported("raw objective writes")
    }

    fn set_error(&self, _trial: TrialId, _message: &str) -> Result<()> {
        import_view_unsupported("raw trial errors")
    }

    fn heartbeat(&self, _trial: TrialId, _now_millis: u64) -> Result<()> {
        import_view_unsupported("raw heartbeats")
    }

    fn put_state(&self, _scope: Scope, _blob: StateBlob) -> Result<()> {
        import_view_unsupported("raw state writes")
    }

    fn get_state(&self, _scope: &Scope) -> Result<Option<StateBlob>> {
        import_view_unsupported("state reads")
    }

    fn trial_lifecycle(&self) -> Option<&dyn TrialLifecycleStorage> {
        Some(self)
    }

    fn sync(&self, _study: StudyId, _cursor: Cursor) -> Result<SyncPage> {
        import_view_unsupported("study synchronization")
    }

    fn get_trial(&self, _trial: TrialId) -> Result<FrozenTrial> {
        import_view_unsupported("trial reads")
    }

    fn set_study_user_attr(
        &self,
        study: StudyId,
        key: &str,
        value: serde_json::Value,
    ) -> Result<()> {
        self.with_savepoint(|tx| capability::set_study_user_attr_tx(tx, study, key, value))
    }
}

impl TrialLifecycleStorage for SqliteImportView<'_, '_> {
    fn reserve_and_create_if_budget(
        &self,
        request: ReserveAndCreateRequest,
    ) -> Result<ReservationOutcome> {
        let now = self.storage.options.clock.now_millis();
        self.with_savepoint(|tx| {
            lifecycle::reserve_lifecycle_trial_tx(
                tx,
                request.study,
                request.max_trials,
                request.template.as_ref(),
                0,
                now,
            )
        })
    }

    fn abandon(&self, request: AbandonRequest) -> Result<bool> {
        let finished_at = self.storage.options.clock.now_millis();
        self.with_savepoint(|tx| lifecycle::abandon_tx(tx, &request, finished_at))
    }

    fn observe(&self, _trial: TrialId) -> Result<LeaseObservation> {
        import_view_unsupported("lease observations")
    }

    fn claim(&self, request: ClaimRequest) -> Result<TrialOwnerToken> {
        self.with_savepoint(|tx| lifecycle::claim_tx(tx, &request))
    }

    fn renew(&self, _request: RenewRequest) -> Result<LeaseObservation> {
        import_view_unsupported("lease renewal")
    }

    fn fail_stale(&self, _request: FailStaleRequest) -> Result<bool> {
        import_view_unsupported("stale-worker failure")
    }

    fn fenced_mutate(&self, request: FencedMutationRequest) -> Result<()> {
        self.with_savepoint(|tx| lifecycle::fenced_mutate_tx(tx, request, None))
    }

    fn terminal(&self, request: TerminalRequest) -> Result<()> {
        let finished_at = self.storage.options.clock.now_millis();
        self.with_savepoint(|tx| {
            lifecycle::terminal_with_intent_tx(
                tx,
                || finished_at,
                request,
                FinalizationIntent::default(),
                None,
            )
            .map(|_| ())
        })
    }

    fn terminal_with_intent(
        &self,
        request: TerminalRequest,
        intent: FinalizationIntent,
    ) -> Result<OutboxKey> {
        let finished_at = self.storage.options.clock.now_millis();
        self.with_savepoint(|tx| {
            lifecycle::terminal_with_intent_tx(tx, || finished_at, request, intent, None)
        })
    }

    fn advance_outbox(&self, request: OutboxAdvanceRequest) -> Result<OutboxPhase> {
        self.with_savepoint(|tx| lifecycle::advance_outbox_tx(tx, &request, None))
    }
}

impl AtomicImportStorage for SqliteStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        self.import_batch_transaction(batch)
    }
}
