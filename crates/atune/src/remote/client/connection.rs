//! Request framing and negotiated connection state.

use crate::remote::wire::{
    self, MAX_FRAME_BYTES, Payload, REQUEST_ID_UNKNOWN, Request, RequestEnvelopeRef,
    ResponseEnvelope, SEQ_UNKNOWN, WireError, WireResult,
};
use atune_core::error::{Error, Result};
use std::io::BufReader;
use std::net::{SocketAddr, TcpStream};
use std::result;
use std::time::Instant;

/// One buffered TCP connection. Reads and writes share the underlying stream;
/// the enclosing [`std::sync::Mutex`] serializes access.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the connection stores independent optional protocol capabilities"
)]
pub(super) struct Connection {
    pub(super) reader: BufReader<TcpStream>,
    pub(super) addr: SocketAddr,
    pub(super) lifecycle_v1: bool,
    pub(super) outbox_pages: bool,
    pub(super) atomic_import_version: u32,
    pub(super) finalization_ownership_v1: bool,
    pub(super) storage_error_escaping_v1: bool,
    pub(super) server_incarnation: u64,
    /// Set the moment any framing or IO read/write error is seen (a torn frame,
    /// an EOF mid-frame, a socket timeout). A broken byte stream can never be
    /// realigned, so once poisoned every later call fails fast *without touching
    /// the socket* — it can never do a misaligned read that returns another
    /// call's response as this call's `Ok`. A clean per-call cap error does
    /// **not** poison: nothing was transmitted, so the stream is still aligned.
    ///
    /// Also set when a response arrives bearing the wrong sequence number. That
    /// stream is not broken in any way a read can report — every frame on it is
    /// well-formed — it is merely *offset*, which is the same unusable.
    pub(super) poisoned: bool,
    /// The number the next request will carry, starting at 1 so it can never be
    /// [`SEQ_UNKNOWN`]. The server echoes it, and a response bearing any other
    /// number means this connection's stream is offset — see
    /// [`crate::remote::wire::RequestEnvelope`].
    pub(super) next_seq: u64,
    /// The second v5 identity echoed by the server. It starts in a range
    /// disjoint from `seq`, so captures cannot mistake one field for the other.
    pub(super) next_request_id: u64,
}

impl Connection {
    /// Sends one request and reads its response off the same socket.
    pub(super) fn call(&mut self, request: &Request) -> Result<Payload> {
        self.call_tracked(request).map_err(|failure| failure.error)
    }

    /// Like `call`, with whether a failed call may have reached the server
    /// without a valid response. Used by non-replayed mutations.
    pub(super) fn call_tracked(
        &mut self,
        request: &Request,
    ) -> result::Result<Payload, CallFailure> {
        let method = request.method();
        if self.poisoned {
            tracing::warn!(
                target: "atune::remote",
                method,
                event = "request_rejected",
                reason = "connection_poisoned",
                "remote request rejected"
            );
            return Err(CallFailure::definite(Error::Storage(
                "remote connection is broken".to_owned(),
            )));
        }
        // The number is claimed before the frame is built and is never reused,
        // so a call that fails at any point below still consumes it: a request
        // the peer may or may not have seen can never be confused with the next
        // one, whatever the socket did. Zero is the exhausted sentinel as well
        // as the wire's unknown-sequence value; it is never sent by a client.
        if self.next_seq == SEQ_UNKNOWN {
            return Err(CallFailure::definite(Error::Storage(
                "remote: request sequence space exhausted".to_owned(),
            )));
        }
        if self.next_request_id == REQUEST_ID_UNKNOWN {
            return Err(CallFailure::definite(Error::Storage(
                "remote: request id space exhausted".to_owned(),
            )));
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.checked_add(1).unwrap_or(SEQ_UNKNOWN);
        let request_id = self.next_request_id;
        self.next_request_id = self
            .next_request_id
            .checked_add(1)
            .unwrap_or(REQUEST_ID_UNKNOWN);
        let envelope = RequestEnvelopeRef {
            seq,
            request_id,
            request,
        };
        // Pre-check the request size. An over-cap request would be rejected
        // mid-stream by the server's capped reader — desyncing the connection —
        // so a single oversized op (a huge `put_state` blob, a giant `report`
        // batch) is a clean per-call error sent nowhere; the connection is
        // untouched and stays usable.
        let frame = match wire::encode_frame(&envelope, MAX_FRAME_BYTES) {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                return Err(CallFailure::definite(Error::Storage(format!(
                    "request exceeds the {MAX_FRAME_BYTES}-byte frame limit"
                ))));
            }
            // A serialization failure means no byte ever left: not a wire fault,
            // so it does not poison the connection.
            Err(err) => {
                return Err(CallFailure::definite(Error::Storage(format!(
                    "remote: cannot encode request: {err}"
                ))));
            }
        };
        let request_bytes = frame.len();
        let started = Instant::now();
        let result = self.exchange_tracked(seq, request_id, &frame);
        tracing::debug!(
            target: "atune::remote",
            method,
            request_bytes,
            duration_ms = started.elapsed().as_millis(),
            succeeded = result.is_ok(),
            connection_poisoned = self.poisoned,
            event = "request_finished",
            "remote request finished"
        );
        result
    }

    /// Writes a pre-encoded, within-cap request frame and reads the response
    /// that carries both `seq` and the v5 `request_id`.
    ///
    /// Any framing or IO failure here poisons the connection: a torn or timed-out
    /// stream must never be reused, or a later call could read a stale, offset
    /// frame. A well-formed frame carrying a malformed *body* leaves the stream
    /// aligned, so that stays a clean per-call error.
    ///
    /// A well-formed frame carrying the *wrong number* is the third case, and it
    /// is the one the framing rules alone cannot catch: the stream is neither
    /// torn nor malformed, only offset by a surplus frame somebody put on it.
    /// That poisons too — an offset stream is exactly as unusable as a broken
    /// one, and every later read on it would be another call's answer.
    pub(super) fn exchange_tracked(
        &mut self,
        seq: u64,
        request_id: u64,
        frame: &[u8],
    ) -> result::Result<Payload, CallFailure> {
        let envelope = self.read_response(frame)?;
        let envelope = self.check_response_sequence(envelope, seq, request_id)?;
        self.check_response_request_id(&envelope, request_id)?;
        self.decode_response(envelope.result)
    }

    fn read_response(&mut self, frame: &[u8]) -> result::Result<ResponseEnvelope, CallFailure> {
        if let Err(err) = wire::write_bytes(self.reader.get_ref(), frame) {
            self.poisoned = true;
            return Err(CallFailure::uncertain(Error::Storage(format!(
                "remote: send failed: {err}"
            ))));
        }
        let bytes = match wire::read_frame(&mut self.reader, MAX_FRAME_BYTES) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => {
                self.poisoned = true;
                return Err(CallFailure::uncertain(Error::Storage(
                    "remote: server closed the connection".to_owned(),
                )));
            }
            Err(err) => {
                self.poisoned = true;
                return Err(CallFailure::uncertain(Error::Storage(format!(
                    "remote: receive failed: {err}"
                ))));
            }
        };
        match serde_json::from_slice(&bytes) {
            Ok(envelope) => Ok(envelope),
            Err(err) => {
                // Without a complete envelope neither transport identity can
                // be checked. The frame boundary alone is not enough: keeping
                // this stream would let a later response be attributed to
                // this call or vice versa.
                self.poisoned = true;
                Err(CallFailure::uncertain(Error::Storage(format!(
                    "remote: malformed response: {err}"
                ))))
            }
        }
    }

    fn check_response_sequence(
        &mut self,
        envelope: ResponseEnvelope,
        seq: u64,
        request_id: u64,
    ) -> result::Result<ResponseEnvelope, CallFailure> {
        if envelope.seq != seq {
            self.poisoned = true;
            tracing::warn!(
                target: "atune::remote",
                expected_seq = seq,
                received_seq = envelope.seq,
                expected_request_id = request_id,
                received_request_id = envelope.request_id,
                event = "response_out_of_sequence",
                "remote response answered a different request"
            );
            // A peer that could not read the request frame *at all* has no
            // number to echo and says so with `SEQ_UNKNOWN`, on a frame that
            // still carries the real reason ("bad request frame: ..."). That
            // reason is the useful one, so it is surfaced instead of a number
            // complaint; the verdict is unchanged either way, because such a
            // peer closes the stream immediately after writing it.
            return Err(match envelope.result {
                WireResult::Err(wire)
                    if envelope.seq == SEQ_UNKNOWN && envelope.request_id == REQUEST_ID_UNKNOWN =>
                {
                    let replay_unavailable = matches!(&wire, WireError::ReplayUnavailable(_));
                    CallFailure {
                        error: wire
                            .into_error_with_storage_escaping(self.storage_error_escaping_v1),
                        outcome_uncertain: true,
                        replay_unavailable,
                    }
                }
                _ => CallFailure::uncertain(Error::Storage(format!(
                    "remote: response is out of sequence (expected {seq}, got {}); request id expected {request_id}, got {}",
                    envelope.seq, envelope.request_id
                ))),
            });
        }
        Ok(envelope)
    }

    fn check_response_request_id(
        &mut self,
        envelope: &ResponseEnvelope,
        request_id: u64,
    ) -> result::Result<(), CallFailure> {
        if envelope.request_id != request_id {
            self.poisoned = true;
            tracing::warn!(
                target: "atune::remote",
                expected = request_id,
                received = envelope.request_id,
                event = "response_request_id_mismatch",
                "remote response carried a different request identity"
            );
            return Err(CallFailure::uncertain(Error::Storage(format!(
                "remote: response identity mismatch (expected request id {request_id}, got {})",
                envelope.request_id
            ))));
        }
        Ok(())
    }

    fn decode_response(&self, result: WireResult) -> result::Result<Payload, CallFailure> {
        match result {
            WireResult::Ok(payload) => Ok(payload),
            WireResult::Err(wire) => {
                let replay_unavailable = matches!(&wire, WireError::ReplayUnavailable(_));
                Err(CallFailure {
                    error: wire.into_error_with_storage_escaping(self.storage_error_escaping_v1),
                    outcome_uncertain: false,
                    replay_unavailable,
                })
            }
        }
    }
}

pub(super) struct CallFailure {
    pub(super) error: Error,
    pub(super) outcome_uncertain: bool,
    pub(super) replay_unavailable: bool,
}

impl CallFailure {
    pub(super) fn definite(error: Error) -> Self {
        Self {
            error,
            outcome_uncertain: false,
            replay_unavailable: false,
        }
    }

    pub(super) fn uncertain(error: Error) -> Self {
        Self {
            error,
            outcome_uncertain: true,
            replay_unavailable: false,
        }
    }
}
