//! The optional atomic-import capability: its non-replayed control calls, the
//! `AtomicImportStorage` forwarding, and source-order chunk planning.

use super::{RemoteStorage, unexpected};
use crate::remote::wire::{
    ATOMIC_IMPORT_UNKNOWN_PREFIX, AtomicImportRequestEnvelope, AtomicImportToken,
    AtomicImportV1Request, AtomicImportV1Response, Payload, Request, RequestEnvelopeRef,
    encoded_len,
};
use atune_core::error::{Error, Result};
use atune_core::storage::{AtomicImportStorage, ImportBatch, ImportBatchResult};
use std::sync::PoisonError;

impl RemoteStorage {
    /// Sends one atomic-import control request without replaying it. Begin and
    /// chunk requests only touch server staging; commit consumes its session
    /// before invoking the backend, so a lost commit response is intentionally
    /// returned as ambiguity rather than retried.
    pub(super) fn atomic_import_call(
        &self,
        request: AtomicImportV1Request,
    ) -> Result<AtomicImportV1Response> {
        if !self.atomic_import_v1 {
            return Err(Error::Unsupported(
                "remote atomic-import capability was not negotiated".to_owned(),
            ));
        }
        let method = request.method();
        let commit = matches!(&request, AtomicImportV1Request::Commit { .. });
        let payload = match self.call(&Request::AtomicImport {
            request: AtomicImportRequestEnvelope::AtomicImportV1(request),
        }) {
            Ok(payload) => payload,
            Err(error) if commit => {
                let poisoned = self
                    .conn
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .poisoned;
                let explicit_unknown = matches!(
                    &error,
                    Error::Storage(message)
                        if message.starts_with(ATOMIC_IMPORT_UNKNOWN_PREFIX)
                );
                if poisoned || explicit_unknown {
                    if explicit_unknown {
                        return Err(error);
                    }
                    return Err(Error::Storage(format!(
                        "{ATOMIC_IMPORT_UNKNOWN_PREFIX}{error}"
                    )));
                }
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        match payload {
            Payload::AtomicImport(
                crate::remote::wire::AtomicImportResponseEnvelope::AtomicImportV1(response),
            ) if !commit || matches!(&response, AtomicImportV1Response::Result(_)) => Ok(response),
            _ if commit => Err(unknown_atomic_import_commit(method)),
            _ => Err(unexpected(method)),
        }
    }

    /// Abandons a staged session on deterministic client-side staging failure.
    /// A transport failure may have left the session on the server, but abort
    /// is best effort and expiry still releases its bounded staging budget.
    fn abort_import_session(&self, session: AtomicImportToken) {
        let _ = self.atomic_import_call(AtomicImportV1Request::Abort { session });
    }
}

/// A commit consumes the server's staging session before its response is
/// written. Any well-formed but semantically wrong success payload therefore
/// leaves publication unknown and must never be retried as an ordinary shape
/// error.
fn unknown_atomic_import_commit(method: &str) -> Error {
    Error::Storage(format!(
        "{ATOMIC_IMPORT_UNKNOWN_PREFIX}{}",
        unexpected(method)
    ))
}

impl AtomicImportStorage for RemoteStorage {
    fn import_batch(&self, batch: &ImportBatch) -> Result<ImportBatchResult> {
        let studies = u64::try_from(batch.studies.len()).map_err(|_| Error::ResourceLimit {
            resource: "atomic import study count".to_owned(),
            limit: usize::MAX,
        })?;
        let trials = u64::try_from(batch.trials.len()).map_err(|_| Error::ResourceLimit {
            resource: "atomic import trial count".to_owned(),
            limit: usize::MAX,
        })?;
        let AtomicImportV1Response::Session(session) =
            self.atomic_import_call(AtomicImportV1Request::Begin { studies, trials })?
        else {
            return Err(unexpected("atomic_import.begin"));
        };

        // Plan every chunk before sending one, so a single source item larger
        // than the budget fails before any chunk request is sent.
        let chunks = match plan_import_chunks(
            session,
            batch,
            crate::remote::wire::DEFAULT_IMPORT_CHUNK_BYTES,
        ) {
            Ok(chunks) => chunks,
            Err(error) => {
                self.abort_import_session(session);
                return Err(error);
            }
        };
        for chunk in &chunks {
            if let Err(error) = self.atomic_import_call(chunk.request(session, batch)) {
                self.abort_import_session(session);
                return Err(error);
            }
        }

        match self.atomic_import_call(AtomicImportV1Request::Commit { session })? {
            AtomicImportV1Response::Result(result) => Ok(result),
            _ => Err(unknown_atomic_import_commit("atomic_import.commit")),
        }
    }
}

/// One planned atomic-import staging chunk: a contiguous source-order range of
/// the batch's studies and one of its trials, plus the exact encoded size of
/// the chunk request that carries them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ImportChunkPlan {
    pub(super) studies: std::ops::Range<usize>,
    pub(super) trials: std::ops::Range<usize>,
    pub(super) bytes: usize,
}

impl ImportChunkPlan {
    fn is_empty(&self) -> bool {
        self.studies.is_empty() && self.trials.is_empty()
    }

    /// The wire request for this chunk. The ranges come from
    /// [`plan_import_chunks`] over the same batch, so both slices exist.
    pub(super) fn request(
        &self,
        session: AtomicImportToken,
        batch: &ImportBatch,
    ) -> AtomicImportV1Request {
        AtomicImportV1Request::Chunk {
            session,
            studies: batch
                .studies
                .get(self.studies.clone())
                .unwrap_or_default()
                .to_vec(),
            trials: batch
                .trials
                .get(self.trials.clone())
                .unwrap_or_default()
                .to_vec(),
        }
    }
}

/// Which source-order list of an [`ImportBatch`] an item belongs to.
#[derive(Debug, Clone, Copy)]
enum ImportLane {
    Studies,
    Trials,
}

/// The encoded size of one chunk request, measured as the frame encodes it
/// with the widest sequence and request identities, so a chunk planned to fit
/// still fits whichever identities the connection later stamps on it.
pub(super) fn import_chunk_request_len(request: AtomicImportV1Request) -> Result<usize> {
    let request = Request::AtomicImport {
        request: AtomicImportRequestEnvelope::AtomicImportV1(request),
    };
    encoded_len(&RequestEnvelopeRef {
        seq: u64::MAX,
        request_id: u64::MAX,
        request: &request,
    })
    .map_err(|error| import_chunk_sizing_error(&error))
}

fn import_chunk_sizing_error(error: &std::io::Error) -> Error {
    Error::Storage(format!(
        "remote: atomic-import chunk sizing failed: {error}"
    ))
}

/// Packs a batch's source-order studies, then its trials, into as few chunk
/// requests as a `budget` of encoded bytes allows.
///
/// The working budget is deliberately smaller than the transport frame cap.
/// Each item is encoded once: a compact JSON array grows by the item plus one
/// comma after its first element, so a chunk's size is the empty chunk
/// request plus its items and separators, exactly. A chunk may end with
/// studies and continue with trials; the server appends each list in order,
/// so the staged batch equals the source batch. A single item that cannot fit
/// even alone is a [`Error::ResourceLimit`] before any chunk is sent.
pub(super) fn plan_import_chunks(
    session: AtomicImportToken,
    batch: &ImportBatch,
    budget: usize,
) -> Result<Vec<ImportChunkPlan>> {
    let empty = import_chunk_request_len(AtomicImportV1Request::Chunk {
        session,
        studies: Vec::new(),
        trials: Vec::new(),
    })?;
    let mut plans = Vec::new();
    let mut current = ImportChunkPlan {
        studies: 0..0,
        trials: 0..0,
        bytes: empty,
    };
    let items = batch
        .studies
        .iter()
        .enumerate()
        .map(|(index, study)| (ImportLane::Studies, index, encoded_len(study)))
        .chain(
            batch
                .trials
                .iter()
                .enumerate()
                .map(|(index, trial)| (ImportLane::Trials, index, encoded_len(trial))),
        );
    for (lane, index, item) in items {
        let item = item.map_err(|error| import_chunk_sizing_error(&error))?;
        if let Some(next) = pack_import_item(&mut current, lane, index, item, empty, budget)? {
            plans.push(std::mem::replace(&mut current, next));
        }
    }
    if !current.is_empty() {
        plans.push(current);
    }
    Ok(plans)
}

/// Adds one item to `current` if the chunk stays within `budget`; otherwise
/// returns the chunk the item starts. An empty `current` never needs a new
/// chunk, so no empty chunk is ever planned.
fn pack_import_item(
    current: &mut ImportChunkPlan,
    lane: ImportLane,
    index: usize,
    item: usize,
    empty: usize,
    budget: usize,
) -> Result<Option<ImportChunkPlan>> {
    let range = match lane {
        ImportLane::Studies => &mut current.studies,
        ImportLane::Trials => &mut current.trials,
    };
    let grown = current
        .bytes
        .saturating_add(usize::from(!std::ops::Range::is_empty(range)))
        .saturating_add(item);
    if grown <= budget {
        range.end = index + 1;
        current.bytes = grown;
        return Ok(None);
    }
    let alone = empty.saturating_add(item);
    if alone > budget {
        return Err(Error::ResourceLimit {
            resource: "atomic import chunk bytes".to_owned(),
            limit: budget,
        });
    }
    let (studies, trials) = match lane {
        ImportLane::Studies => (index..index + 1, current.trials.end..current.trials.end),
        ImportLane::Trials => (current.studies.end..current.studies.end, index..index + 1),
    };
    Ok(Some(ImportChunkPlan {
        studies,
        trials,
        bytes: alone,
    }))
}
