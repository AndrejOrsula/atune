//! The reference in-memory [`crate::storage::Storage`] backend — see [`MemStorage`].
mod lifecycle;
mod mem_storage;
mod model;
#[cfg(test)]
mod tests;

pub use mem_storage::MemStorage;
use mem_storage::{
    finalization_blob, no_study, no_trial, overflow, unsupported, validate_finalization_access,
};
#[cfg(test)]
use model::take_outbox_visits;
