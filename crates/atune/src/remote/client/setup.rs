//! Connection setup, handshake, and serialized request dispatch.

use super::connection::CallFailure;
use super::{Connection, RemoteStorage};
use crate::remote::server::EmbeddedServer;
use crate::remote::wire::{
    AtomicImportCapability, CONNECT_TIMEOUT, ClientHello, ClientRole,
    FinalizationOwnershipCapability, HANDSHAKE_TIMEOUT, LifecycleCapability, MAX_FRAME_BYTES,
    OutboxPagesCapability, Payload, REQUEST_ID_FIRST, Request, ServerHello,
    StorageErrorEscapingCapability, WIRE_VERSION, read_frame_with_deadline, set_io_deadline,
    set_io_timeouts, write_frame_with_deadline,
};
use atune_core::error::{Error, Result};
use atune_core::storage::Storage;
use atune_core::telemetry::{Metric, OperationId, Outcome};
use std::collections::{BTreeMap, BTreeSet};
use std::io::BufReader;
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;

impl RemoteStorage {
    /// Connects to an `atune serve` process and performs the version handshake.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the connection cannot be opened, the handshake
    /// fails, or the server speaks a different wire version.
    pub fn try_new(addr: impl ToSocketAddrs) -> Result<Self> {
        Self::try_new_with_role(addr, ClientRole::Writer)
    }

    /// Connects as an observer. The server enforces the role for every
    /// mutating request; this is not merely a client-side convenience.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] when the connection or handshake fails, or
    /// [`Error::Unsupported`] when observer negotiation is unavailable.
    pub fn try_new_with_observer(addr: impl ToSocketAddrs) -> Result<Self> {
        Self::try_new_with_role(addr, ClientRole::Observer)
    }

    fn try_new_with_role(addr: impl ToSocketAddrs, role: ClientRole) -> Result<Self> {
        let connection = Self::dial(addr, role)?;
        let lifecycle_v1 = connection.lifecycle_v1;
        let outbox_pages = connection.outbox_pages;
        let atomic_import_version = connection.atomic_import_version;
        let finalization_ownership_v1 = connection.finalization_ownership_v1;
        let resolved = connection.addr;
        Ok(Self {
            conn: Mutex::new(connection),
            control: Mutex::new(None),
            page_sessions: Mutex::new(BTreeMap::new()),
            active_page_walks: Mutex::new(BTreeSet::new()),
            addr: resolved,
            role,
            lifecycle_v1,
            outbox_pages,
            atomic_import_version,
            finalization_ownership_v1,
            client_namespace: super::new_client_namespace(),
            next_operation: AtomicU64::new(1),
            _server: None,
        })
    }

    /// Spins up an in-process server over `backend` on an ephemeral loopback
    /// port, connects a client to it, and returns a [`RemoteStorage`] that
    /// **owns** the server — shutting it down and joining its threads on drop.
    ///
    /// This is what lets the shared [`Storage`] conformance suite run over the
    /// wire from a plain `Fn() -> Box<dyn Storage>` factory, with the suite
    /// itself untouched.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the loopback server cannot be bound or the client
    /// cannot connect to it.
    pub fn try_new_embedded(backend: Arc<dyn Storage>) -> Result<Self> {
        let server = EmbeddedServer::spawn(backend)
            .map_err(|err| Error::Storage(format!("remote: embedded server failed: {err}")))?;
        let conn = Self::dial(server.addr(), ClientRole::Writer)?;
        let lifecycle_v1 = conn.lifecycle_v1;
        let outbox_pages = conn.outbox_pages;
        let atomic_import_version = conn.atomic_import_version;
        let finalization_ownership_v1 = conn.finalization_ownership_v1;
        let addr = conn.addr;
        Ok(Self {
            conn: Mutex::new(conn),
            control: Mutex::new(None),
            page_sessions: Mutex::new(BTreeMap::new()),
            active_page_walks: Mutex::new(BTreeSet::new()),
            addr,
            role: ClientRole::Writer,
            lifecycle_v1,
            outbox_pages,
            atomic_import_version,
            finalization_ownership_v1,
            client_namespace: super::new_client_namespace(),
            next_operation: AtomicU64::new(1),
            _server: Some(server),
        })
    }

    /// Opens a connection and completes the version handshake.
    fn dial(addr: impl ToSocketAddrs, role: ClientRole) -> Result<Connection> {
        // Start the budget before address resolution. The standard library's
        // `ToSocketAddrs` resolver has no cancellation or timeout hook, so a
        // hostname lookup can still block outside this budget; once it yields,
        // every resolved TCP attempt and the handshake share the remaining
        // connection budget. Callers needing a strict resolver deadline can
        // pass an already-resolved `SocketAddr`.
        let deadline = Instant::now() + CONNECT_TIMEOUT;
        let addresses = addr
            .to_socket_addrs()
            .map_err(|err| Error::Storage(format!("remote: resolve failed: {err}")))?;
        let mut last_error = None;
        for peer in addresses {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match TcpStream::connect_timeout(&peer, remaining) {
                Ok(stream) => return Self::handshake(stream, peer, role),
                Err(err) => last_error = Some((peer, err)),
            }
        }
        match last_error {
            Some((peer, err)) => Err(Error::Storage(format!(
                "remote: connect to {peer} failed: {err}"
            ))),
            None => Err(Error::Storage(
                "remote: address resolved to no endpoints".to_owned(),
            )),
        }
    }

    /// Opens one already-resolved connection and completes the handshake.
    pub(super) fn dial_socket(addr: SocketAddr, role: ClientRole) -> Result<Connection> {
        let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
            .map_err(|err| Error::Storage(format!("remote: connect to {addr} failed: {err}")))?;
        Self::handshake(stream, addr, role)
    }

    /// Completes the handshake on an already-connected stream.
    #[expect(
        clippy::too_many_lines,
        reason = "handshake validation keeps all optional capability checks in one fail-closed path"
    )]
    fn handshake(stream: TcpStream, addr: SocketAddr, role: ClientRole) -> Result<Connection> {
        let _ = stream.set_nodelay(true);
        // A silent partition must fail a call, not wedge the shared handle
        // forever (FIX C). The handshake gets an absolute deadline; ordinary
        // frames switch back to the longer idle timeout after negotiation.
        let mut reader = BufReader::new(stream);
        let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
        set_io_deadline(reader.get_ref(), deadline);

        write_frame_with_deadline(
            reader.get_ref(),
            &ClientHello {
                atune_wire: WIRE_VERSION,
                lifecycle: Some(LifecycleCapability::CURRENT),
                outbox_pages: Some(OutboxPagesCapability::CURRENT),
                atomic_import: Some(AtomicImportCapability::SUPPORTED),
                finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
                storage_error_escaping: Some(StorageErrorEscapingCapability::CURRENT),
                role,
            },
            deadline,
        )
        .map_err(|err| Error::Storage(format!("remote: handshake send failed: {err}")))?;

        set_io_deadline(reader.get_ref(), deadline);
        let bytes = read_frame_with_deadline(&mut reader, MAX_FRAME_BYTES, deadline)
            .map_err(|err| Error::Storage(format!("remote: handshake receive failed: {err}")))?
            .ok_or_else(|| {
                Error::Storage("remote: server closed during the handshake".to_owned())
            })?;
        let hello: ServerHello = serde_json::from_slice(&bytes)
            .map_err(|err| Error::Storage(format!("remote: bad handshake response: {err}")))?;
        set_io_deadline(reader.get_ref(), deadline);
        if let Some(error) = hello.error {
            return Err(error.into_error());
        }
        if !hello.accepted || hello.atune_wire != WIRE_VERSION {
            return Err(Error::Storage(format!(
                "remote: wire version mismatch (client speaks v{WIRE_VERSION}, server v{})",
                hello.atune_wire
            )));
        }

        let lifecycle_v1 = match hello.lifecycle {
            None => false,
            Some(capability) if capability.version == crate::remote::wire::LIFECYCLE_VERSION => {
                true
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.lifecycle".to_owned(),
                    reason: format!(
                        "server advertised unsupported lifecycle version {}",
                        capability.version
                    ),
                });
            }
        };

        let outbox_pages = match hello.outbox_pages {
            None => false,
            Some(capability) if capability.version == crate::remote::wire::OUTBOX_PAGES_VERSION => {
                true
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.outbox_pages".to_owned(),
                    reason: format!(
                        "server advertised unsupported outbox-pages version {}",
                        capability.version
                    ),
                });
            }
        };

        let atomic_import_version = match hello.atomic_import {
            None => 0,
            Some(capability)
                if (1..=crate::remote::wire::ATOMIC_IMPORT_VERSION)
                    .contains(&capability.version)
                    && capability.max_version.is_none() =>
            {
                capability.version
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.atomic_import".to_owned(),
                    reason: format!(
                        "server advertised unsupported atomic-import version {}",
                        capability.version
                    ),
                });
            }
        };

        let finalization_ownership_v1 = match hello.finalization_ownership {
            None => false,
            Some(capability)
                if capability.version == crate::remote::wire::FINALIZATION_OWNERSHIP_VERSION =>
            {
                true
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.finalization_ownership".to_owned(),
                    reason: format!(
                        "server advertised unsupported finalization-ownership version {}",
                        capability.version
                    ),
                });
            }
        };

        let storage_error_escaping_v1 = match hello.storage_error_escaping {
            None => false,
            Some(capability)
                if capability.version == crate::remote::wire::STORAGE_ERROR_ESCAPING_VERSION =>
            {
                true
            }
            Some(capability) => {
                return Err(Error::Incompatible {
                    param: "remote.storage_error_escaping".to_owned(),
                    reason: format!(
                        "server advertised unsupported storage-error escaping version {}",
                        capability.version
                    ),
                });
            }
        };

        if hello.role != role {
            return Err(Error::Storage(
                "remote: server negotiated a different client role".to_owned(),
            ));
        }
        if !hello.page_tokens {
            return Err(Error::Unsupported(
                "remote: server does not support pinned page sessions".to_owned(),
            ));
        }

        // A successful handshake restores the normal per-frame idle deadline.
        set_io_timeouts(reader.get_ref());

        Ok(Connection {
            reader,
            addr,
            lifecycle_v1,
            outbox_pages,
            atomic_import_version,
            finalization_ownership_v1,
            storage_error_escaping_v1,
            server_incarnation: hello.server_incarnation,
            poisoned: false,
            next_seq: 1,
            next_request_id: REQUEST_ID_FIRST,
        })
    }

    /// Locks the connection and runs one call. Poisoned state fails closed.
    ///
    /// The two measurements are separate on purpose. One handle serializes
    /// every call onto one socket, so *waiting for the mutex* and *waiting for
    /// the server* are different problems with different fixes — a second
    /// handle versus a faster backend — and a single "how long did the call
    /// take" number cannot tell an operator which one they have. Both events
    /// carry the same operation id, so they join back into one call.
    pub(super) fn call(&self, request: &Request) -> Result<Payload> {
        self.call_tracked(request).map_err(|failure| failure.error)
    }

    /// Runs one call while retaining the transport's commit certainty for a
    /// non-replayed mutation. Lock failure is known to happen before send.
    pub(super) fn call_tracked(
        &self,
        request: &Request,
    ) -> std::result::Result<Payload, CallFailure> {
        let operation = OperationId::next();
        let queued = Instant::now();
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| CallFailure::definite(super::poisoned_lock("connection")))?;
        atune_core::telemetry::record(
            Metric::RemoteQueueTime,
            Outcome::Ok,
            super::micros(queued.elapsed()),
            operation,
        );

        let started = Instant::now();
        let result = conn.call_tracked(request);
        atune_core::telemetry::record(
            Metric::RemoteRequestLatency,
            if result.is_ok() {
                Outcome::Ok
            } else {
                Outcome::Failed
            },
            super::micros(started.elapsed()),
            operation,
        );
        result
    }
}
