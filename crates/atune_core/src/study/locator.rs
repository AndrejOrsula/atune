//! One identity boundary for adapters that need to discover a study.
//!
//! [`Storage`] deliberately remains a multi-study CRUD seam. This module is
//! the small policy layer adapters use when they need a stable catalog: it
//! negotiates the optional [`StudyCatalog`] capability and forwards only its
//! typed identity operations. It never guesses a study from a numeric id.

use crate::error::{Error, Result};
use crate::storage::{Storage, StudyCatalog, StudyCreateOutcome, StudyLoadOutcome, StudySummary};
use crate::study::StudyConfig;
use core::fmt;
use core::fmt::{Debug, Formatter};

/// Resolves study identity through a storage backend's optional catalog.
///
/// Construct one locator at an adapter boundary and use it for create, list
/// and name lookup decisions. A backend that does not opt into [`StudyCatalog`]
/// produces [`Error::Unsupported`] from every operation; callers must not fall
/// back to probing conventional [`crate::id::StudyId`] values.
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

    /// Returns the optional catalog capability, or a typed unsupported error.
    ///
    /// This is the single capability check shared by the operation methods.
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

    /// Applies the shared one-study policy to the catalog list.
    ///
    /// An empty catalog is [`StudyLoadOutcome::NotFound`], exactly one summary
    /// is [`StudyLoadOutcome::Loaded`], and any multi-study catalog is
    /// [`StudyLoadOutcome::Conflict`]. The policy is intentionally implemented
    /// here so CLI, Python and GUI adapters do not each count summaries (or
    /// invent a numeric-id fallback).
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
