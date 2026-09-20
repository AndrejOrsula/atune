//! Non-mutating study observation.
//!
//! [`StudyReader`] is the read-side counterpart to [`StudyBuilder`]. It owns
//! only storage snapshots and pending finalization records: it never restores
//! sampler or scheduler state, runs outbox recovery, or exposes a mutating
//! operation. Writable resume remains the responsibility of
//! [`StudyBuilder::load`](super::StudyBuilder::load).

use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::space::Open;
use crate::storage::{OutboxRecord, SnapshotConsistency, Storage};
use crate::study::{StudyConfig, StudySnapshot, StudyView};
use std::sync::Arc;

/// A read-only snapshot of one study.
///
/// Construction performs only `study_config` and one storage snapshot request.
/// In particular, it does not construct a sampler or scheduler and never
/// invokes finalization recovery. Call
/// [`refresh`](Self::refresh) to replace the in-memory observation with a new
/// read; the backing storage remains untouched.
#[derive(Clone)]
pub struct StudyReader {
    storage: Arc<dyn Storage>,
    id: StudyId,
    config: StudyConfig,
    snapshot: StudySnapshot,
}

impl std::fmt::Debug for StudyReader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StudyReader")
            .field("storage", &"<dyn Storage>")
            .field("id", &self.id)
            .field("config", &self.config)
            .field("snapshot", &self.snapshot)
            .finish()
    }
}

impl StudyReader {
    /// Local source files protected from export replacement.
    ///
    /// See [`Storage::backing_paths`] for the unknown-provenance contract.
    #[must_use]
    pub fn backing_paths(&self) -> Option<Vec<std::path::PathBuf>> {
        self.storage.backing_paths()
    }

    /// Reads `study` from `storage` without opening any writable seam.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if the study does not exist, or a storage/decoding
    /// error from the snapshot read.
    pub fn new(storage: Arc<dyn Storage>, study: StudyId) -> Result<Self> {
        let config = storage.study_config(study)?;
        let snapshot = StudySnapshot::read(storage.as_ref(), study, &config)?;
        Ok(Self {
            storage,
            id: study,
            config,
            snapshot,
        })
    }

    /// Alias emphasizing that this constructor loads an observer snapshot.
    ///
    /// # Errors
    ///
    /// The same errors as [`new`](Self::new).
    pub fn load(storage: Arc<dyn Storage>, study: StudyId) -> Result<Self> {
        Self::new(storage, study)
    }

    /// Reads the only study in `storage` through its catalog capability.
    ///
    /// This convenience keeps one-study adapters from selecting a numeric id
    /// by convention. Ambiguous and empty catalogs remain typed outcomes.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if the storage has no catalog capability;
    /// [`Error::NotFound`] for an empty catalog; and [`Error::Conflict`] for an
    /// ambiguous catalog.
    pub fn from_storage(storage: Arc<dyn Storage>) -> Result<Self> {
        let id = match storage
            .study_catalog()
            .ok_or_else(|| {
                Error::Unsupported("study identity catalog capability is not available".into())
            })?
            .list_studies()?
            .as_slice()
        {
            [] => return Err(Error::NotFound("storage contains no study".into())),
            [summary] => summary.id,
            _ => {
                return Err(Error::Conflict(
                    "storage contains multiple studies; no observer id was selected".into(),
                ));
            }
        };
        Self::new(storage, id)
    }

    /// The observed study's storage identity.
    #[must_use]
    pub const fn id(&self) -> StudyId {
        self.id
    }

    /// Alias for [`id`](Self::id).
    #[must_use]
    pub const fn study_id(&self) -> StudyId {
        self.id
    }

    /// The persisted study configuration.
    #[must_use]
    pub const fn config(&self) -> &StudyConfig {
        &self.config
    }

    /// Reads the study's user-owned metadata without opening a writable handle.
    ///
    /// # Errors
    ///
    /// A backend read error, including [`Error::Unsupported`] when study
    /// attributes are unavailable.
    pub fn user_attrs(&self) -> Result<crate::attrs::UserAttrs> {
        self.storage.study_user_attrs(self.id)
    }

    /// The observed trial snapshot.
    #[must_use]
    pub const fn view(&self) -> &StudyView {
        self.snapshot.view()
    }

    /// The complete hydrated observation, including its consistency marker.
    #[must_use]
    pub const fn snapshot(&self) -> &StudySnapshot {
        &self.snapshot
    }

    /// Reads the persisted replicate fan for one trial, if present.
    ///
    /// # Errors
    ///
    /// Reserved for source compatibility with the former direct storage read;
    /// the immutable snapshot lookup itself is infallible.
    pub fn trial_fan(
        &self,
        trial: crate::id::TrialId,
    ) -> Result<Option<crate::seed_protocol::ReplicateFan>> {
        Ok(self.snapshot.trial_fan(trial).cloned())
    }

    /// Pending terminal finalizations, ordered by the backend's stable outbox
    /// order and excluding fully completed (`Done`) records.
    #[must_use]
    pub fn pending_finalizations(&self) -> &[OutboxRecord] {
        self.snapshot.pending_finalizations()
    }

    /// Alias for [`pending_finalizations`](Self::pending_finalizations).
    #[must_use]
    pub fn pending_outbox(&self) -> &[OutboxRecord] {
        self.pending_finalizations()
    }

    /// Reads the persisted open-search policy for one parameter, if present.
    ///
    /// This is a read-only configuration query used by inspection renderers;
    /// it does not register a policy or otherwise mutate the backend.
    ///
    /// # Errors
    ///
    /// Reserved for source compatibility with the former direct storage read;
    /// the immutable snapshot lookup itself is infallible.
    pub fn policy_for(&self, name: &str) -> Result<Option<Open>> {
        Ok(self.snapshot.policy_for(name).cloned())
    }

    /// Whether the backing backend provided one atomic read epoch.
    #[must_use]
    pub const fn consistency(&self) -> SnapshotConsistency {
        self.snapshot.consistency()
    }

    /// Replaces this observation with a fresh storage read.
    ///
    /// No writable operation is performed. A study's configuration is
    /// immutable after creation, so this reader retains the configuration it
    /// already paired with the observation and refreshes only the snapshot.
    ///
    /// # Errors
    ///
    /// A storage read or side-state decoding error. The existing observation
    /// remains unchanged when refreshing fails.
    pub fn refresh(&mut self) -> Result<()> {
        let snapshot = StudySnapshot::read(self.storage.as_ref(), self.id, &self.config)?;
        self.snapshot = snapshot;
        Ok(())
    }
}
