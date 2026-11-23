use atune_core::error::Error;
use serde::{Deserialize, Serialize};

use super::{BACKPRESSURE_PREFIX, OUTCOME_UNCERTAIN_PREFIX, PAGE_ITEM_TOO_LARGE_PREFIX};

const STORAGE_LITERAL_ESCAPE_PREFIX: &str = "remote storage literal escape v1: ";
const STORAGE_LITERAL_ORIGIN_MARKER: &str = "\0atune-internal-storage-literal-v1\0";

/// A [`Storage`](atune_core::storage::Storage) [`Error`] flattened for the wire.
///
/// [`Error`] is not `Serialize` (it has an `Objective(Box<dyn Error>)` arm), so
/// the variants a Storage method can actually return are carried as a tag plus
/// string fields and rebuilt on the far side. Getting `Incompatible { param }`,
/// `NotFound` and `Conflict` back *as those variants* is required by the
/// conformance suite, which matches them exactly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum WireError {
    /// [`Error::NotFound`].
    NotFound(String),
    /// [`Error::Conflict`].
    Conflict(String),
    /// [`Error::Incompatible`]; `param` is destructured by the suite.
    Incompatible { param: String, reason: String },
    /// [`Error::InvalidSpace`].
    InvalidSpace(String),
    /// [`Error::OutOfRange`].
    OutOfRange { param: String, detail: String },
    /// [`Error::ResourceLimit`].
    ResourceLimit { resource: String, limit: usize },
    /// [`Error::Storage`] — and the catch-all for any variant a Storage method
    /// is not documented to return (its `Display` text is preserved). It also
    /// carries [`Error::Backpressure`] and [`Error::OutcomeUncertain`] behind
    /// stable prefixes, so those typed errors need no new v5 grammar arm.
    Storage(String),
    /// [`Error::Unsupported`].
    Unsupported(String),
    /// [`Error::LeaseLost`].
    LeaseLost,
    /// A pinned page session is no longer available. The caller must restart
    /// the complete read from its original cursor/trial.
    PageRestart(String),
    /// The immutable snapshot cannot fit the configured server bound.
    PageTooLarge(String),
    /// A lifecycle replay could not be proven safe to execute.
    ReplayUnavailable(String),
    /// The handshake negotiated the observer role and this request mutates.
    ObserverReadOnly,
}

impl WireError {
    /// Flattens an [`Error`] for response handling.
    ///
    /// Colliding literal storage messages carry a private origin marker until
    /// the response is encoded for a negotiated connection. That marker is
    /// removed before any response is serialized.
    // KEEP flat table: every Error variant has one direct wire mapping, with
    // storage-prefix cases retained in their existing order.
    pub(crate) fn from_error(err: &Error) -> Self {
        match err {
            Error::NotFound(message) => Self::NotFound(message.clone()),
            Error::Conflict(message) => Self::Conflict(message.clone()),
            Error::Incompatible { param, reason } => Self::Incompatible {
                param: param.clone(),
                reason: reason.clone(),
            },
            Error::InvalidSpace(message) => Self::InvalidSpace(message.clone()),
            Error::OutOfRange { param, detail } => Self::OutOfRange {
                param: param.clone(),
                detail: detail.clone(),
            },
            Error::ResourceLimit { resource, limit } => Self::ResourceLimit {
                resource: resource.clone(),
                limit: *limit,
            },
            Error::Unsupported(message) => Self::Unsupported(message.clone()),
            Error::LeaseLost => Self::LeaseLost,
            Error::Backpressure(message) => {
                Self::Storage(format!("{BACKPRESSURE_PREFIX}{message}"))
            }
            Error::OutcomeUncertain(message) => {
                Self::Storage(format!("{OUTCOME_UNCERTAIN_PREFIX}{message}"))
            }
            Error::Storage(message) if message.starts_with("remote page session expired") => {
                Self::PageRestart(message.clone())
            }
            Error::Storage(message) if message.starts_with("remote page session belongs") => {
                Self::PageRestart(message.clone())
            }
            Error::Storage(message) if message.starts_with("remote page session exceeds") => {
                Self::PageTooLarge(message.clone())
            }
            Error::Storage(message) if message.starts_with(PAGE_ITEM_TOO_LARGE_PREFIX) => {
                Self::PageTooLarge(message.clone())
            }
            Error::Storage(message) => storage_error(message),
            // No Storage method returns any other variant; preserve the message
            // rather than inventing a variant, so debugging text is not lost.
            other => storage_error(&other.to_string()),
        }
    }

    /// Rebuilds the [`Error`] on the client side.
    pub(crate) fn into_error(self) -> Error {
        self.into_error_with_storage_escaping(false)
    }

    /// Converts this response using the negotiated literal-storage encoding.
    // KEEP flat table: every WireError variant has one direct Error mapping;
    // negotiated storage escaping must stay before legacy-prefix decoding.
    pub(crate) fn into_error_with_storage_escaping(self, negotiated: bool) -> Error {
        match self {
            Self::NotFound(message) => Error::NotFound(message),
            Self::Conflict(message) => Error::Conflict(message),
            Self::Incompatible { param, reason } => Error::Incompatible { param, reason },
            Self::InvalidSpace(message) => Error::InvalidSpace(message),
            Self::OutOfRange { param, detail } => Error::OutOfRange { param, detail },
            Self::ResourceLimit { resource, limit } => Error::ResourceLimit { resource, limit },
            Self::Unsupported(message) => Error::Unsupported(message),
            Self::LeaseLost => Error::LeaseLost,
            Self::PageRestart(reason) => {
                Error::Storage(format!("remote: page session restart required: {reason}"))
            }
            Self::PageTooLarge(reason) => {
                Error::Storage(format!("remote: page item is too large: {reason}"))
            }
            Self::ReplayUnavailable(reason) => {
                Error::Unsupported(format!("remote: lifecycle replay unavailable: {reason}"))
            }
            Self::ObserverReadOnly => {
                Error::Unsupported("remote observer role is read-only".to_owned())
            }
            Self::Storage(message)
                if negotiated && message.starts_with(STORAGE_LITERAL_ESCAPE_PREFIX) =>
            {
                Error::Storage(message[STORAGE_LITERAL_ESCAPE_PREFIX.len()..].to_owned())
            }
            Self::Storage(message) if message.starts_with(BACKPRESSURE_PREFIX) => {
                Error::Backpressure(message[BACKPRESSURE_PREFIX.len()..].to_owned())
            }
            Self::Storage(message) if message.starts_with(OUTCOME_UNCERTAIN_PREFIX) => {
                Error::OutcomeUncertain(message[OUTCOME_UNCERTAIN_PREFIX.len()..].to_owned())
            }
            Self::Storage(message) => Error::Storage(message),
        }
    }

    /// Converts an internal literal-origin marker to the selected v5 encoding.
    /// Called only at the per-connection response boundary, after replay lookup.
    pub(crate) fn encode_storage_literal_for_connection(&mut self, negotiated: bool) {
        let Self::Storage(message) = self else {
            return;
        };
        let Some(literal) = message.strip_prefix(STORAGE_LITERAL_ORIGIN_MARKER) else {
            return;
        };
        *message = if negotiated {
            format!("{STORAGE_LITERAL_ESCAPE_PREFIX}{literal}")
        } else {
            literal.to_owned()
        };
    }
}

fn storage_message_needs_escape(message: &str) -> bool {
    message.starts_with(BACKPRESSURE_PREFIX)
        || message.starts_with(OUTCOME_UNCERTAIN_PREFIX)
        || message.starts_with(STORAGE_LITERAL_ESCAPE_PREFIX)
        || message.starts_with(STORAGE_LITERAL_ORIGIN_MARKER)
}

fn storage_error(message: &str) -> WireError {
    if storage_message_needs_escape(message) {
        WireError::Storage(format!("{STORAGE_LITERAL_ORIGIN_MARKER}{message}"))
    } else {
        WireError::Storage(message.to_owned())
    }
}
