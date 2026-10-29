//! Whole-import staging and the optional atomic-publication capability.
//!
//! Importers build an [`ImportBatch`] completely before submitting it to a
//! backend.  A backend that implements [`AtomicImportStorage`] owns the final
//! publication boundary; the core interpreter below deliberately only
//! translates the batch into existing lifecycle operations.  Backends must
//! call [`apply_import_batch`] from their transaction or from an isolated
//! shadow state, not use it as a claim that a sequence of ordinary calls is
//! atomic by itself.

mod apply_import_batch;
mod serialization;
#[cfg(test)]
mod tests;
mod types;

pub use apply_import_batch::apply_import_batch;
pub use types::{
    AtomicImportStorage, ImportBatch, ImportBatchResult, ImportOutcome, ImportStudy, ImportTrial,
    ImportTrialOutcome,
};
