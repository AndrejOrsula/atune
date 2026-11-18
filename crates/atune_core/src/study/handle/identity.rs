//! Public identity and configuration accessors for a study handle.

use super::{RetryPolicy, Study, StudyBuilder};
use crate::attrs::UserAttrs;
use crate::error::Result;
use crate::id::{StudyId, WorkerId};
use crate::seed_protocol::SeedProtocol;
use crate::study::{Budget, StudyConfig};
use core::fmt;
use core::fmt::{Debug, Formatter};
use std::path::PathBuf;

impl Debug for Study {
    /// The identity and the knobs; the seam handles are opaque by design.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Study")
            .field("id", &self.id)
            .field("name", &self.config.name())
            .field("worker", &self.worker)
            .field("budget", &self.budget)
            .field("parallelism", &self.parallelism)
            .field("retry", &self.retry)
            .field("protocol", &self.protocol)
            .field("target", &self.target)
            .field("fan_sync", &self.fan_sync)
            .finish_non_exhaustive()
    }
}

impl Study {
    /// Local source files protected from export replacement.
    ///
    /// See [`crate::storage::Storage::backing_paths`] for the unknown-provenance contract.
    #[must_use]
    pub fn backing_paths(&self) -> Option<Vec<PathBuf>> {
        self.storage.backing_paths()
    }

    /// Starts building a study.
    ///
    /// Storage is [in-memory by default](StudyBuilder::storage); call
    /// [`storage`](StudyBuilder::storage) for anything durable.
    #[must_use]
    pub fn builder() -> StudyBuilder {
        StudyBuilder::new()
    }

    /// The study's identity in its backend.
    #[must_use]
    pub const fn id(&self) -> StudyId {
        self.id
    }

    /// The configuration the study was created with.
    ///
    /// Read from storage when the study was [loaded](StudyBuilder::load), so a
    /// resumed study reproduces the original seed rather than a new one.
    #[must_use]
    pub const fn config(&self) -> &StudyConfig {
        &self.config
    }

    /// Returns the user-owned JSON metadata attached to this study.
    ///
    /// The backing storage is authoritative, so the result is shared across
    /// handles and survives a reload.
    ///
    /// # Errors
    ///
    /// Returns the backing storage's error if the study does not exist or its
    /// metadata cannot be read.
    pub fn user_attrs(&self) -> Result<UserAttrs> {
        self.storage.study_user_attrs(self.id)
    }

    /// Inserts or replaces one user-owned JSON attribute on this study.
    ///
    /// Reserved-key validation and persistence are delegated to the backing
    /// storage, which keeps this handle a coordination facade.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Conflict`] for a reserved key, or the backing
    /// storage's error if the study does not exist or the value cannot be
    /// stored.
    pub fn set_user_attr(&self, key: impl Into<String>, value: serde_json::Value) -> Result<()> {
        let key: String = key.into();
        self.storage.set_study_user_attr(self.id, &key, value)
    }

    /// What the study is allowed to spend.
    #[must_use]
    pub const fn budget(&self) -> &Budget {
        &self.budget
    }

    /// This handle's worker identity.
    ///
    /// Set by [`StudyBuilder::worker`], and stamped onto
    /// [`FrozenTrial::worker`](crate::trial::FrozenTrial::worker) by every lease
    /// this handle claims.
    #[must_use]
    pub const fn worker(&self) -> WorkerId {
        self.worker
    }

    /// The retry policy failed trials are subject to.
    #[must_use]
    pub const fn retry_policy(&self) -> RetryPolicy {
        self.retry
    }

    /// The multi-seed protocol this study evaluates trials under.
    ///
    /// The default is single-seed ([`SeedProtocol::new`]): no fan, and every
    /// trial is one evaluation.
    #[must_use]
    pub const fn seed_protocol(&self) -> SeedProtocol {
        self.protocol
    }
}
