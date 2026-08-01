//! The client side: [`RemoteStorage`], a [`Storage`] that forwards every call
//! to an `atune serve` process over TCP.
//!
//! It holds one connection behind a [`Mutex`], so requests on the shared handle
//! are serialized onto the single socket — which is correct, because the real
//! race resolution (contiguous numbering, the lost-race boolean) happens
//! server-side in the wrapped backend, not here. Two *workers* that must race
//! each other open two `RemoteStorage`s (two connections, two server threads).

use crate::remote::server::EmbeddedServer;
use crate::remote::wire::{
    ClientHello, MAX_FRAME_BYTES, Payload, Request, ServerHello, WIRE_VERSION, WireF64, WireResult,
    batch_to_repr, encode_frame, read_frame, set_io_timeouts, write_bytes, write_frame,
};
use atune_core::error::{Error, Result};
use atune_core::id::{StudyId, TrialId};
use atune_core::space::{Distribution, ParamValue};
use atune_core::storage::{Cursor, Scope, StateBlob, Storage};
use atune_core::study::StudyConfig;
use atune_core::trial::{FrozenTrial, TrialDelta, TrialRecord, TrialState, TrialTemplate};
use std::io::BufReader;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, PoisonError};

/// A network [`Storage`] that talks to an `atune serve` process.
///
/// Open one with [`connect`](RemoteStorage::connect) (or via
/// [`open_storage`](crate::open_storage) with an `atune://host:port` spec). Every
/// [`Storage`] call becomes one request/response round trip; typed errors
/// (`NotFound`, `Conflict`, `Incompatible { param }`) and non-finite floats are
/// preserved across the wire.
///
/// **Threat model** ([add workers](https://andrejorsula.github.io/atune/latest/howto/resume-and-scale/)):
/// the protocol has no
/// authentication and no encryption. Transport identity comes from the network
/// (tailscale, a VPN, a trusted LAN), which is why `atune serve` binds loopback
/// by default and a non-loopback bind is an explicit, warned opt-in.
#[derive(Debug)]
pub struct RemoteStorage {
    // Declared before `_server` so that, on drop, the client disconnects first
    // (letting the server's handler thread see EOF) *then* the embedded server
    // shuts down and joins — no thread is left blocked.
    conn: Mutex<Connection>,
    _server: Option<EmbeddedServer>,
}

/// One buffered TCP connection. Reads and writes share the underlying stream;
/// the enclosing [`Mutex`] serializes access.
#[derive(Debug)]
struct Connection {
    reader: BufReader<TcpStream>,
    /// Set the moment any framing or IO read/write error is seen (a torn frame,
    /// an EOF mid-frame, a socket timeout). A broken byte stream can never be
    /// realigned, so once poisoned every later call fails fast *without touching
    /// the socket* — it can never do a misaligned read that returns another
    /// call's response as this call's `Ok`. A clean per-call cap error does
    /// **not** poison: nothing was transmitted, so the stream is still aligned.
    poisoned: bool,
}

impl Connection {
    /// Sends one request and reads its response off the same socket.
    fn call(&mut self, request: &Request) -> Result<Payload> {
        if self.poisoned {
            return Err(Error::Storage("remote connection is broken".to_owned()));
        }
        // Pre-check the request size. An over-cap request would be rejected
        // mid-stream by the server's capped reader — desyncing the connection —
        // so a single oversized op (a huge `put_state` blob, a giant `report`
        // batch) is a clean per-call error sent nowhere; the connection is
        // untouched and stays usable (FIX D).
        let frame = match encode_frame(request, MAX_FRAME_BYTES) {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                return Err(Error::Storage(format!(
                    "request exceeds the {MAX_FRAME_BYTES}-byte frame limit"
                )));
            }
            // A serialization failure means no byte ever left: not a wire fault,
            // so it does not poison the connection.
            Err(err) => {
                return Err(Error::Storage(format!(
                    "remote: cannot encode request: {err}"
                )));
            }
        };
        self.exchange(&frame)
    }

    /// Writes a pre-encoded, within-cap request frame and reads its response.
    ///
    /// Any framing or IO failure here poisons the connection: a torn or timed-out
    /// stream must never be reused, or a later call could read a stale, offset
    /// frame. A well-formed frame carrying a malformed *body* leaves the stream
    /// aligned, so that stays a clean per-call error.
    fn exchange(&mut self, frame: &[u8]) -> Result<Payload> {
        if let Err(err) = write_bytes(self.reader.get_ref(), frame) {
            self.poisoned = true;
            return Err(Error::Storage(format!("remote: send failed: {err}")));
        }
        let bytes = match read_frame(&mut self.reader, MAX_FRAME_BYTES) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => {
                self.poisoned = true;
                return Err(Error::Storage(
                    "remote: server closed the connection".to_owned(),
                ));
            }
            Err(err) => {
                self.poisoned = true;
                return Err(Error::Storage(format!("remote: receive failed: {err}")));
            }
        };
        let result: WireResult = serde_json::from_slice(&bytes)
            .map_err(|err| Error::Storage(format!("remote: malformed response: {err}")))?;
        match result {
            WireResult::Ok(payload) => Ok(payload),
            WireResult::Err(wire) => Err(wire.into_error()),
        }
    }
}

impl RemoteStorage {
    /// Connects to an `atune serve` process and performs the version handshake.
    ///
    /// # Errors
    ///
    /// [`Error::Storage`] if the connection cannot be opened, the handshake
    /// fails, or the server speaks a different wire version.
    pub fn connect(addr: impl ToSocketAddrs) -> Result<Self> {
        Ok(Self {
            conn: Mutex::new(Self::dial(addr)?),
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
    pub fn serve_embedded(backend: Arc<dyn Storage>) -> Result<Self> {
        let server = EmbeddedServer::spawn(backend)
            .map_err(|err| Error::Storage(format!("remote: embedded server failed: {err}")))?;
        let conn = Self::dial(server.addr())?;
        Ok(Self {
            conn: Mutex::new(conn),
            _server: Some(server),
        })
    }

    /// Opens a connection and completes the version handshake.
    fn dial(addr: impl ToSocketAddrs) -> Result<Connection> {
        let stream = TcpStream::connect(addr)
            .map_err(|err| Error::Storage(format!("remote: connect failed: {err}")))?;
        let _ = stream.set_nodelay(true);
        // A silent partition must fail a call, not wedge the shared handle
        // forever (FIX C).
        set_io_timeouts(&stream);
        let mut reader = BufReader::new(stream);

        write_frame(
            reader.get_ref(),
            &ClientHello {
                atune_wire: WIRE_VERSION,
            },
        )
        .map_err(|err| Error::Storage(format!("remote: handshake send failed: {err}")))?;

        let bytes = read_frame(&mut reader, MAX_FRAME_BYTES)
            .map_err(|err| Error::Storage(format!("remote: handshake receive failed: {err}")))?
            .ok_or_else(|| {
                Error::Storage("remote: server closed during the handshake".to_owned())
            })?;
        let hello: ServerHello = serde_json::from_slice(&bytes)
            .map_err(|err| Error::Storage(format!("remote: bad handshake response: {err}")))?;
        if !hello.accepted || hello.atune_wire != WIRE_VERSION {
            return Err(Error::Storage(format!(
                "remote: wire version mismatch (client speaks v{WIRE_VERSION}, server v{})",
                hello.atune_wire
            )));
        }

        Ok(Connection {
            reader,
            poisoned: false,
        })
    }

    /// Locks the connection and runs one call. A poisoned mutex is recovered
    /// (there are no panics on library paths that could leave it inconsistent).
    fn call(&self, request: &Request) -> Result<Payload> {
        let mut conn = self.conn.lock().unwrap_or_else(PoisonError::into_inner);
        conn.call(request)
    }
}

/// The error for a response whose payload is not the shape the call expected.
fn unexpected(method: &str) -> Error {
    Error::Storage(format!(
        "remote: unexpected response payload for `{method}`"
    ))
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
            _ => Err(unexpected("create_study")),
        }
    }

    fn study_config(&self, study: StudyId) -> Result<StudyConfig> {
        match self.call(&Request::StudyConfig { study })? {
            Payload::StudyConfig(cfg) => Ok(cfg),
            _ => Err(unexpected("study_config")),
        }
    }

    fn create_trial(&self, study: StudyId, template: Option<TrialTemplate>) -> Result<TrialRecord> {
        match self.call(&Request::CreateTrial {
            study,
            template: template.map(Into::into),
        })? {
            Payload::TrialRecord(record) => Ok(record),
            _ => Err(unexpected("create_trial")),
        }
    }

    fn try_transition(&self, trial: TrialId, from: TrialState, to: TrialState) -> Result<bool> {
        match self.call(&Request::TryTransition { trial, from, to })? {
            Payload::Bool(won) => Ok(won),
            _ => Err(unexpected("try_transition")),
        }
    }

    fn write_params(
        &self,
        trial: TrialId,
        batch: &[(String, Distribution, ParamValue)],
    ) -> Result<()> {
        match self.call(&Request::WriteParams {
            trial,
            batch: batch_to_repr(batch),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("write_params")),
        }
    }

    fn report(&self, trial: TrialId, step: u64, values: &[f64]) -> Result<()> {
        match self.call(&Request::Report {
            trial,
            step,
            values: WireF64::wrap_all(values),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("report")),
        }
    }

    fn set_values(&self, trial: TrialId, values: &[f64]) -> Result<()> {
        match self.call(&Request::SetValues {
            trial,
            values: WireF64::wrap_all(values),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("set_values")),
        }
    }

    fn set_error(&self, trial: TrialId, message: &str) -> Result<()> {
        match self.call(&Request::SetError {
            trial,
            message: message.to_owned(),
        })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("set_error")),
        }
    }

    fn heartbeat(&self, trial: TrialId, now_millis: u64) -> Result<()> {
        match self.call(&Request::Heartbeat { trial, now_millis })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("heartbeat")),
        }
    }

    fn put_state(&self, scope: Scope, blob: StateBlob) -> Result<()> {
        match self.call(&Request::PutState { scope, blob })? {
            Payload::Unit => Ok(()),
            _ => Err(unexpected("put_state")),
        }
    }

    fn get_state(&self, scope: Scope) -> Result<Option<StateBlob>> {
        match self.call(&Request::GetState { scope })? {
            Payload::State(blob) => Ok(blob),
            _ => Err(unexpected("get_state")),
        }
    }

    fn sync(&self, study: StudyId, cursor: Cursor) -> Result<(Vec<TrialDelta>, Cursor)> {
        match self.call(&Request::Sync { study, cursor })? {
            Payload::Sync { deltas, cursor } => {
                Ok((deltas.into_iter().map(Into::into).collect(), cursor))
            }
            _ => Err(unexpected("sync")),
        }
    }

    fn get_trial(&self, trial: TrialId) -> Result<FrozenTrial> {
        match self.call(&Request::GetTrial { trial })? {
            Payload::Trial(trial) => Ok(trial.into()),
            _ => Err(unexpected("get_trial")),
        }
    }
}
