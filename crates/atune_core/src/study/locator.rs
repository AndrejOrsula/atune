//! Resolve study identities through a storage catalog.
//!
//! [`Storage`] supports CRUD across studies. [`StudyLocator`] provides the
//! catalog operations adapters use to create, list, and find them. Backends
//! opt into these operations through [`StudyCatalog`].

use crate::error::{Error, Result};
use crate::storage::{Storage, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary};
use crate::study::StudyConfig;
use core::fmt;
use core::fmt::{Debug, Formatter};

/// Resolves study identity through a storage backend's optional catalog.
///
/// Use a locator to create, list, or find studies through a storage catalog.
/// If the backend does not implement [`StudyCatalog`], each operation returns
/// [`Error::Unsupported`].
#[derive(Clone, Copy)]
pub struct StudyLocator<'storage> {
    storage: &'storage dyn Storage,
}

impl Debug for StudyLocator<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("StudyLocator").finish_non_exhaustive()
    }
}

impl<'storage> StudyLocator<'storage> {
    /// Binds a locator to one storage backend.
    #[must_use]
    pub const fn new(storage: &'storage dyn Storage) -> Self {
        Self { storage }
    }

    /// Returns the catalog capability.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when the bound storage does not provide
    /// a study catalog.
    pub fn catalog(&self) -> Result<&dyn StudyCatalog> {
        self.storage.study_catalog().ok_or_else(|| {
            Error::Unsupported("study identity catalog capability is not available".into())
        })
    }

    /// Atomically creates a study when the bound catalog is empty.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when the catalog is unavailable, or the
    /// catalog's backend error when creation fails.
    pub fn create_if_empty(&self, cfg: StudyConfig) -> Result<StudyCreateOutcome> {
        self.catalog()?.create_if_empty(cfg)
    }

    /// Lists all study summaries in the catalog's deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when the catalog is unavailable, or the
    /// catalog's backend error when listing fails.
    pub fn list_studies(&self) -> Result<Vec<StudySummary>> {
        self.catalog()?.list_studies()
    }

    /// Short alias for [`list_studies`](Self::list_studies).
    ///
    /// # Errors
    ///
    /// Returns the error from [`list_studies`](Self::list_studies).
    pub fn list(&self) -> Result<Vec<StudySummary>> {
        self.list_studies()
    }

    /// Finds the study when the catalog contains exactly one.
    ///
    /// An empty catalog is [`StudyLoadOutcome::NotFound`], exactly one summary
    /// is [`StudyLoadOutcome::Loaded`], and any multi-study catalog is
    /// [`StudyLoadOutcome::Conflict`]. Adapters can use this method to apply
    /// the same policy without choosing a numeric ID by convention.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when the catalog is unavailable, or the
    /// catalog's backend error when listing fails. An empty or ambiguous
    /// catalog is returned as a typed [`StudyLoadOutcome`].
    pub fn find_only(&self) -> Result<StudyLoadOutcome> {
        let summaries = self.list_studies()?;
        Ok(match summaries.as_slice() {
            [] => StudyLoadOutcome::NotFound,
            [summary] => StudyLoadOutcome::Loaded(summary.id),
            _ => StudyLoadOutcome::Conflict,
        })
    }

    /// Alias for [`find_only`](Self::find_only) used by load-oriented adapters.
    ///
    /// # Errors
    ///
    /// Returns the error from [`find_only`](Self::find_only).
    pub fn load_only(&self) -> Result<StudyLoadOutcome> {
        self.find_only()
    }

    /// Resolves an exact study name without selecting an ambiguous match.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when the catalog is unavailable, or the
    /// catalog's backend error when lookup fails.
    pub fn find_by_name(&self, name: &str) -> Result<StudyLoadOutcome> {
        self.catalog()?.find_by_name(name)
    }

    /// Alias emphasizing that a successful lookup loads an identity.
    ///
    /// # Errors
    ///
    /// Returns the error from [`find_by_name`](Self::find_by_name).
    pub fn load_by_name(&self, name: &str) -> Result<StudyLoadOutcome> {
        self.find_by_name(name)
    }
}
