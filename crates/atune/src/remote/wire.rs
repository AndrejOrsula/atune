//! The wire protocol: framing, the version handshake, the request/response
//! grammar, and the non-finite-float encoding the whole thing rests on.
//!
//! # Framing
//!
//! One compact JSON object per line. `serde_json`'s compact output contains no
//! literal newline bytes (a `'\n'` inside a string is escaped as `\n`), so a
//! bare `'\n'` is an unambiguous frame terminator. Every read is
//! **length-capped** at [`MAX_FRAME_BYTES`] before it can grow an allocation —
//! the network is untrusted input, so a peer must never be
//! able to size a buffer.
//!
//! # Why the floats are special
//!
//! This inherits the journal's float lesson wholesale
//! (`storage/journal/record.rs`). `serde_json` is configured workspace-wide with
//! `float_roundtrip`, so a finite `f64` parses back bit-for-bit. But JSON has no
//! `NaN`/`±inf` literal and `serde_json` writes `null` for them, which then
//! fails to deserialize — and the conformance suite *requires*
//! `report(&[NAN, INF, -INF])` to round-trip verbatim. So every `f64` on the
//! wire goes through [`WireF64`], which encodes the three non-finite values as
//! the strings `"NaN"`, `"Infinity"` and `"-Infinity"` and everything else as a
//! plain JSON number. The `*Repr` types in `representation` and `conversions`
//! apply it to every float-bearing payload;
//! [`StateBlob`](atune_core::storage::StateBlob) ships as-is because its `serde_json::Value` already
//! carries non-finite values as strings (its producer encoded them).

mod atomic_import;
mod conversions;
mod error;
mod framing;
mod handshake;
mod lifecycle;
mod protocol;
mod representation;

pub(crate) use atomic_import::{
    AtomicImportRequestEnvelope, AtomicImportResponseEnvelope, AtomicImportToken,
    AtomicImportV1Request, AtomicImportV1Response, ImportTrialV2,
};
pub(crate) use conversions::*;
pub(crate) use error::WireError;
pub(crate) use framing::{
    encode_frame, is_page_item_too_large, read_frame, read_frame_with_deadline,
    trim_outbox_page_response, write_bytes, write_frame, write_frame_with_deadline, write_response,
    write_response_atomic_import_commit,
};
pub use handshake::DEFAULT_BIND;
pub(crate) use handshake::*;
#[cfg(test)]
pub(crate) use lifecycle::{
    LifecycleChoicesRepr, LifecycleOutboxCursorRepr, LifecycleOutboxEffectRepr,
    LifecycleOutboxKeyRepr, LifecycleOutboxPageItemRepr, LifecycleOutboxPageRepr,
    LifecycleOutboxPhaseRepr, LifecycleReservationOutcomeRepr,
};
pub(crate) use lifecycle::{
    LifecycleOperationId, LifecycleOutboxPageRequestRepr, LifecycleOutboxRecordRepr,
    LifecycleRequestEnvelope, LifecycleResponseEnvelope, LifecycleStateWriteRepr,
    LifecycleV1Request, LifecycleV1RequestEnvelope, LifecycleV1Response, lifecycle_batch_from_repr,
};
pub(crate) use protocol::*;
pub(crate) use representation::{
    CatalogCreateOutcomeRepr, CatalogLoadOutcomeRepr, ChunkWork, PageLimit, TrialChunkRepr,
    TrialDeltaChunkRepr, WireF64, chunk_trial_with_work, encoded_len, encoded_len_frozen_trial,
    encoded_len_trial_delta, encoded_len_trial_deltas,
};

#[cfg(test)]
mod tests;
