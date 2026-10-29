//! The client side: [`RemoteStorage`], a storage implementation that forwards every call
//! to an `atune serve` process over TCP.
//!
//! Data requests use one connection behind a mutex, so requests on the
//! shared handle are serialized onto that socket. Lifecycle/lease requests use
//! a second lazy connection, keeping control traffic independent of a blocked
//! data page. The real race resolution (contiguous numbering, the lost-race
//! boolean) happens server-side in the wrapped backend, not here. Two
//! *workers* that must race each other open two `RemoteStorage`s.

mod atomic_import;
mod connection;
mod lifecycle;
mod paging;
mod remote_storage;
mod setup;
mod storage;

use connection::Connection;
pub use remote_storage::RemoteStorage;
use remote_storage::{
    is_page_restart, micros, new_client_namespace, poisoned_lock, record_page_restart, unexpected,
};

#[cfg(test)]
mod tests;
