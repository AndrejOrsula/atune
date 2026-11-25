use atune_core::attrs::UserAttrs;
use atune_core::id::{StudyId, TrialId};
use atune_core::storage::{Cursor, Scope, StateBlob, StudySummary};
use atune_core::study::StudyConfig;
use atune_core::trial::{TrialRecord, TrialState};
use serde::{Deserialize, Serialize};

use super::{
    AtomicImportRequestEnvelope, AtomicImportResponseEnvelope, CatalogCreateOutcomeRepr,
    CatalogLoadOutcomeRepr, LifecycleAttempt, LifecycleOperationId, LifecycleRequestEnvelope,
    LifecycleResponseEnvelope, PageLimit, PageToken, ParamEntryRepr, SnapshotPageRepr,
    SnapshotRequestRepr, TrialChunkRepr, TrialDeltaChunkRepr, TrialTemplateRepr, WireError,
    WireF64,
};

/// One [`Storage`](atune_core::storage::Storage) call, in flight.
///
/// Exactly one variant per method of the frozen 13-method trait, carrying
/// repr-typed arguments where a raw one would drop non-finite floats.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum Request {
    /// [`create_study`](atune_core::storage::Storage::create_study).
    CreateStudy { cfg: StudyConfig },
    /// [`study_config`](atune_core::storage::Storage::study_config).
    StudyConfig { study: StudyId },
    /// [`study_user_attrs`](atune_core::storage::Storage::study_user_attrs).
    StudyUserAttrs { study: StudyId },
    /// [`set_study_user_attr`](atune_core::storage::Storage::set_study_user_attr).
    SetStudyUserAttr {
        study: StudyId,
        key: String,
        value: serde_json::Value,
    },
    /// [`StudyCatalog::create_if_empty`](atune_core::storage::StudyCatalog::create_if_empty).
    CatalogCreateIfEmpty { cfg: StudyConfig },
    /// [`StudyCatalog::list_studies`](atune_core::storage::StudyCatalog::list_studies).
    CatalogList,
    /// [`StudyCatalog::find_by_name`](atune_core::storage::StudyCatalog::find_by_name).
    CatalogFindByName { name: String },
    /// [`create_trial`](atune_core::storage::Storage::create_trial).
    CreateTrial {
        study: StudyId,
        template: Option<TrialTemplateRepr>,
    },
    /// [`try_transition`](atune_core::storage::Storage::try_transition).
    TryTransition {
        trial: TrialId,
        from: TrialState,
        to: TrialState,
    },
    /// [`write_params`](atune_core::storage::Storage::write_params).
    WriteParams {
        trial: TrialId,
        batch: Vec<ParamEntryRepr>,
    },
    /// [`report`](atune_core::storage::Storage::report).
    Report {
        trial: TrialId,
        step: u64,
        values: Vec<WireF64>,
    },
    /// [`set_values`](atune_core::storage::Storage::set_values).
    SetValues {
        trial: TrialId,
        values: Vec<WireF64>,
    },
    /// [`set_error`](atune_core::storage::Storage::set_error).
    SetError { trial: TrialId, message: String },
    /// [`heartbeat`](atune_core::storage::Storage::heartbeat).
    Heartbeat { trial: TrialId, now_millis: u64 },
    /// [`set_trial_user_attr`](atune_core::storage::Storage::set_trial_user_attr).
    SetTrialUserAttr {
        trial: TrialId,
        key: String,
        value: serde_json::Value,
    },
    /// [`put_state`](atune_core::storage::Storage::put_state).
    PutState { scope: Scope, blob: StateBlob },
    /// [`get_state`](atune_core::storage::Storage::get_state).
    GetState { scope: Scope },
    /// [`sync_limited`](atune_core::storage::Storage::sync_limited), which an
    /// unbounded [`sync`](atune_core::storage::Storage::sync) pages over.
    Sync {
        study: StudyId,
        cursor: Cursor,
        limit: PageLimit,
        /// A token returned by an earlier v5 page, or `None` to start a new
        /// walk at a freshly pinned epoch.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<PageToken>,
    },
    /// [`get_trial`](atune_core::storage::Storage::get_trial), resuming at
    /// `from` intermediates in so a trial of any size is retrievable.
    GetTrial {
        trial: TrialId,
        from: u64,
        limit: PageLimit,
        /// A token returned by an earlier v5 trial chunk.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<PageToken>,
    },
    /// [`Storage::read_snapshot`](atune_core::storage::Storage::read_snapshot)
    /// with a server-pinned page session.
    Snapshot {
        request: SnapshotRequestRepr,
        limit: PageLimit,
        /// A token returned by an earlier v5 snapshot page.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<PageToken>,
    },
    /// The optional staged whole-import capability.
    AtomicImport {
        request: AtomicImportRequestEnvelope,
    },
    /// The versioned atomic trial-lifecycle envelope.
    Lifecycle { envelope: LifecycleRequestEnvelope },
}

impl Request {
    /// Stable operation name for tracing without serializing request payloads.
    ///
    /// Each request variant maps to its stable name, with versioned envelopes
    /// delegating to their own tables.
    pub(crate) const fn method(&self) -> &'static str {
        match self {
            Self::CreateStudy { .. } => "create_study",
            Self::StudyConfig { .. } => "study_config",
            Self::StudyUserAttrs { .. } => "study_user_attrs",
            Self::SetStudyUserAttr { .. } => "set_study_user_attr",
            Self::CatalogCreateIfEmpty { .. } => "catalog_create_if_empty",
            Self::CatalogList => "catalog_list",
            Self::CatalogFindByName { .. } => "catalog_find_by_name",
            Self::CreateTrial { .. } => "create_trial",
            Self::TryTransition { .. } => "try_transition",
            Self::WriteParams { .. } => "write_params",
            Self::Report { .. } => "report",
            Self::SetValues { .. } => "set_values",
            Self::SetError { .. } => "set_error",
            Self::Heartbeat { .. } => "heartbeat",
            Self::SetTrialUserAttr { .. } => "set_trial_user_attr",
            Self::PutState { .. } => "put_state",
            Self::GetState { .. } => "get_state",
            Self::Sync { .. } => "sync",
            Self::GetTrial { .. } => "get_trial",
            Self::Snapshot { .. } => "read_snapshot",
            Self::AtomicImport { request } => request.method(),
            Self::Lifecycle { envelope } => match envelope {
                LifecycleRequestEnvelope::LifecycleV1(envelope) => envelope.request.method(),
            },
        }
    }

    /// Returns the private lifecycle operation identity and whether the
    /// request needs replay protection.
    pub(crate) fn lifecycle_operation(
        &self,
    ) -> Option<(LifecycleOperationId, bool, LifecycleAttempt)> {
        match self {
            Self::Lifecycle {
                envelope: LifecycleRequestEnvelope::LifecycleV1(envelope),
            } => Some((
                envelope.operation_id,
                envelope.request.is_mutation(),
                envelope.attempt,
            )),
            _ => None,
        }
    }

    /// Whether this request changes durable state.
    pub(crate) const fn is_mutation(&self) -> bool {
        match self {
            Self::StudyConfig { .. }
            | Self::StudyUserAttrs { .. }
            | Self::CatalogList
            | Self::CatalogFindByName { .. }
            | Self::GetState { .. }
            | Self::Sync { .. }
            | Self::GetTrial { .. }
            | Self::Snapshot { .. } => false,
            Self::Lifecycle { envelope } => match envelope {
                LifecycleRequestEnvelope::LifecycleV1(envelope) => envelope.request.is_mutation(),
            },
            _ => true,
        }
    }
}

/// The payload of a successful response, one variant per return shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum Payload {
    /// A `()` return.
    Unit,
    /// A created study's id.
    StudyId(StudyId),
    /// A study's configuration.
    StudyConfig(StudyConfig),
    /// A complete study user-attribute map.
    UserAttrs(UserAttrs),
    /// An atomic study-catalog create result.
    CatalogCreate(CatalogCreateOutcomeRepr),
    /// Deterministically ordered study summaries.
    StudySummaries(Vec<StudySummary>),
    /// A typed catalog lookup result.
    CatalogLoad(CatalogLoadOutcomeRepr),
    /// A created trial's record.
    TrialRecord(TrialRecord),
    /// A `try_transition` outcome (`Ok(false)` is a lost race, not an error).
    Bool(bool),
    /// A `get_state` result.
    State(Option<StateBlob>),
    /// One page of a `sync` result.
    Sync {
        deltas: Vec<TrialDeltaChunkRepr>,
        cursor: Cursor,
        more: bool,
        /// A token for the remaining immutable sync feed, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<PageToken>,
    },
    /// A trial snapshot, whole or windowed.
    Trial(TrialChunkRepr),
    /// One page of a canonical storage snapshot.
    Snapshot(SnapshotPageRepr),
    /// A versioned staged whole-import result.
    AtomicImport(AtomicImportResponseEnvelope),
    /// A versioned atomic trial-lifecycle result.
    Lifecycle(LifecycleResponseEnvelope),
}

/// A response: the payload, or a reconstructable error.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[expect(
    clippy::large_enum_variant,
    reason = "a transient wire message; the large arm is the common (success) case, so boxing it \
              would add an allocation on every successful response"
)]
pub(crate) enum WireResult {
    /// The call succeeded.
    Ok(Payload),
    /// The call failed with a typed error.
    Err(WireError),
}

/// The sequence number a peer uses when it has none to echo.
///
/// A server that could not parse the request envelope at all still owes the
/// client a frame, and it has no number to put on it. `0` is that "unknown":
/// the client's counter starts at `1`, so an unknown can never collide with a
/// live request and the client always treats it as a mismatch.
pub(crate) const SEQ_UNKNOWN: u64 = 0;

/// The request identity a peer uses when it could not recover a v5 envelope.
///
/// This is intentionally separate from [`SEQ_UNKNOWN`]. `seq` detects a
/// surplus or offset frame on one connection; `request_id` identifies the
/// logical request envelope and remains a second, independently validated
/// binding on every response.
pub(crate) const REQUEST_ID_UNKNOWN: u64 = 0;

/// The first request id allocated by a connection. Starting in a distinct
/// range makes accidental use of the transport sequence visible in captures
/// while keeping both values compact and JSON-native.
pub(crate) const REQUEST_ID_FIRST: u64 = 1 << 32;

/// A request plus the number that binds it to exactly one response.
///
/// Before wire 4 a response was identified purely by its **position** in the
/// byte stream. That is sound only while the stream is exactly one response per
/// request: a peer that emits one surplus frame — a duplicate, or garbage that
/// happens to parse — shifts every later answer by one, and the client returns
/// call *n*'s `Ok` for call *n + 1* with nothing anywhere able to notice. The
/// framing rules (the frame cap, poison-on-torn-stream) prevent a stream that
/// is *broken*; they cannot detect one that is merely *offset*, because every
/// frame on it is individually well-formed.
///
/// `seq` closes that: it is a per-connection counter the client increments once
/// per call and the server copies verbatim onto the answer, so an offset stream
/// is a number mismatch on the very next call rather than silent wrong data.
/// Wire v5 also carries `request_id`, a distinct client-generated identity that
/// the server echoes and the client validates. It is deliberately not the
/// lifecycle replay/idempotency key: the request id binds one transport
/// envelope, while the replay key survives reconnects. The client still holds
/// the connection mutex across the whole exchange and never has two calls in
/// flight on one socket.
#[derive(Debug, Deserialize)]
pub(crate) struct RequestEnvelope {
    pub(crate) seq: u64,
    pub(crate) request_id: u64,
    pub(crate) request: Request,
}

/// [`RequestEnvelope`] as the sender builds it, borrowing the request it wraps
/// so encoding a call costs no clone of its arguments.
#[derive(Debug, Serialize)]
pub(crate) struct RequestEnvelopeRef<'request> {
    pub(crate) seq: u64,
    pub(crate) request_id: u64,
    pub(crate) request: &'request Request,
}

/// A response and the two request identities it answers.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponseEnvelope {
    pub(crate) seq: u64,
    pub(crate) request_id: u64,
    pub(crate) result: WireResult,
}

/// [`ResponseEnvelope`] as the server builds it, borrowing the result.
#[derive(Debug, Serialize)]
pub(crate) struct ResponseEnvelopeRef<'result> {
    pub(crate) seq: u64,
    pub(crate) request_id: u64,
    pub(crate) result: &'result WireResult,
}

/// The identities of a frame whose body did not parse.
///
/// A request whose *envelope* is intact but whose `request` is not — the schema
/// skew the categorical grammar can produce — is a clean per-call error that
/// must leave the connection usable, and a usable connection needs the answer to
/// carry the right number. This recovers it from the same bytes without
/// re-parsing the part that failed.
#[derive(Debug, Deserialize)]
pub(crate) struct FrameSeq {
    pub(crate) seq: u64,
    #[serde(default)]
    pub(crate) request_id: u64,
}

#[cfg(test)]
mod method_tests {
    use super::{
        LifecycleAttempt, LifecycleOperationId, LifecycleRequestEnvelope, Request, TrialId,
    };
    use crate::remote::wire::{
        AtomicImportRequestEnvelope, AtomicImportV1Request, LifecycleV1Request,
        LifecycleV1RequestEnvelope,
    };
    use atune_core::id::StudyId;
    use atune_core::storage::Scope;
    use atune_core::telemetry::OperationId;

    #[test]
    fn request_method_names_cover_direct_and_versioned_dispatch() {
        assert_eq!(Request::CatalogList.method(), "catalog_list");
        assert_eq!(
            Request::GetState {
                scope: Scope::Study(StudyId::new(1)),
            }
            .method(),
            "get_state"
        );
        assert_eq!(
            Request::SetError {
                trial: TrialId::new(1),
                message: "failure".to_owned(),
            }
            .method(),
            "set_error"
        );

        let import = AtomicImportRequestEnvelope::new(
            AtomicImportV1Request::Begin {
                studies: 0,
                trials: 0,
            },
            1,
        );
        assert_eq!(
            Request::AtomicImport { request: import }.method(),
            "atomic_import.begin"
        );

        let lifecycle_request = LifecycleV1Request::ListOutbox;
        assert_eq!(lifecycle_request.method(), "lifecycle.list_outbox");
        let lifecycle = Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                operation_id: LifecycleOperationId::new(1, 1),
                attempt: LifecycleAttempt::Initial,
                correlation: OperationId::NONE,
                request: lifecycle_request,
            }),
        };
        assert_eq!(lifecycle.method(), "lifecycle.list_outbox");
    }

    #[test]
    fn request_serialization_preserves_direct_storage_ids() {
        // These numeric values are the IDs a server receives in the JSON wire request.
        let study_request = Request::GetState {
            scope: Scope::Study(StudyId::new(41)),
        };
        assert_eq!(
            serde_json::to_value(study_request).expect("study request serializes"),
            serde_json::json!({"GetState": {"scope": {"Study": 41}}})
        );

        let trial_request = Request::SetError {
            trial: TrialId::new(73),
            message: "failure".to_owned(),
        };
        assert_eq!(
            serde_json::to_value(trial_request).expect("trial request serializes"),
            serde_json::json!({"SetError": {"trial": 73, "message": "failure"}})
        );
    }

    #[test]
    fn atomic_import_serialization_preserves_source_counts() {
        // Begin advertises the independently supplied study and trial totals.
        let request = AtomicImportRequestEnvelope::new(
            AtomicImportV1Request::Begin {
                studies: 3,
                trials: 5,
            },
            1,
        );
        assert_eq!(
            serde_json::to_value(Request::AtomicImport { request })
                .expect("atomic import request serializes"),
            serde_json::json!({"AtomicImport": {"request": {"AtomicImportV1": {
                "Begin": {"studies": 3, "trials": 5}
            }}}})
        );
    }

    #[test]
    fn lifecycle_serialization_preserves_replay_identity() {
        let request = Request::Lifecycle {
            envelope: LifecycleRequestEnvelope::LifecycleV1(LifecycleV1RequestEnvelope {
                operation_id: LifecycleOperationId::new(23, 29),
                attempt: LifecycleAttempt::Initial,
                correlation: OperationId::NONE,
                request: LifecycleV1Request::ListOutbox,
            }),
        };
        let serialized = serde_json::to_value(request).expect("lifecycle request serializes");

        // The replay identity contains client namespace 23 and sequence 29.
        assert_eq!(
            serialized["Lifecycle"]["envelope"]["LifecycleV1"]["operation_id"],
            serde_json::json!({"version": 1, "client": 23, "sequence": 29})
        );
    }
}
