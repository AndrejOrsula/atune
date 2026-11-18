//! Persistence for a study's growth policy — one [`Open`] per parameter, in
//! its own [`Scope::Named`] slot.
//!
//! The shape is deliberate, and each half closes a race the obvious
//! alternative has:
//!
//! - **One blob per parameter**, never one per study: [`Storage::put_state`]
//!   *replaces*, so a single study-wide blob is a lost update the moment two
//!   define-by-run workers register *different* parameters concurrently. Per
//!   the trait's own guarantee, [`Scope`]s are independent keys, so the split
//!   removes the race instead of tolerating it. `widen` iterates the space's
//!   names, while observer snapshots use the exact backend's named-prefix
//!   enumeration when they need to hydrate persisted policy slots.
//! - **Read per parameter, on demand**, never once at handle assembly: a
//!   state write is not a trial change, produces no delta and advances no
//!   [`Cursor`](crate::storage::Cursor), so a worker that assembled before
//!   another worker's first `suggest_open_*` can never be *told* the policy
//!   exists — it has to ask. Exact snapshot-capable backends can enumerate
//!   the persisted `Named` slots by [`SPACE_POLICY_SCOPE_PREFIX`], so an
//!   observer can hydrate a policy-only name. The source-compatible
//!   [`Storage::read_snapshot`](crate::storage::Storage::read_snapshot)
//!   fallback is [`SnapshotConsistency::BestEffort`](crate::storage::SnapshotConsistency::BestEffort)
//!   and cannot enumerate a named prefix; it can only read names supplied by
//!   the caller, so policy-only slots may be absent from that observation.
//!
//! The key is `atune.`-prefixed because [`Scope::Named`]'s keyspace is flat
//! and shared with every checkpoint and retry slot; the per-parameter suffix
//! mirrors the per-trial suffix that convention already uses. Parameter names
//! may contain anything, a dot included — harmless, because nothing parses
//! these keys, only constructs and looks them up.

use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::space::Open;
use crate::storage::{Scope, StateBlob, Storage};

/// The blob's `kind` — namespaces the payload inside its scope.
pub(crate) const SPACE_POLICY_KIND: &str = "atune.space_policy";

/// The payload schema version this build writes and reads.
pub(crate) const SPACE_POLICY_VERSION: u32 = 1;

/// Prefix of every per-parameter policy slot in [`Scope::Named`].
pub(crate) const SPACE_POLICY_SCOPE_PREFIX: &str = "atune.space_policy.";

/// The slot `name`'s policy lives in for `study`.
pub(crate) fn scope(study: StudyId, name: &str) -> Scope {
    Scope::Named(study, format!("{SPACE_POLICY_SCOPE_PREFIX}{name}"))
}

/// Persists `open` as `name`'s policy.
///
/// [`Storage::put_state`] replaces, so this is also what makes the
/// same-parameter first-use race benign: two workers writing the *same*
/// seed write the same bytes, and a disagreeing later writer is caught by
/// [`read`] + comparison at its own suggest site, not here.
///
/// # Errors
///
/// Whatever [`Open::validate`] or the backend returns.
pub(crate) fn write(storage: &dyn Storage, study: StudyId, name: &str, open: &Open) -> Result<()> {
    open.validate()?;
    let data = serde_json::to_value(open).map_err(|error| {
        Error::Storage(format!(
            "encoding the space policy for `{name}` failed: {error}"
        ))
    })?;
    storage.put_state(
        scope(study, name),
        StateBlob::new(SPACE_POLICY_KIND, SPACE_POLICY_VERSION, data),
    )
}

/// Reads `name`'s policy, if one was ever declared.
///
/// A blob of the wrong kind or a newer version is a typed refusal rather
/// than a guess — the [`StateBlob`] versioning contract. Decoding runs
/// [`Open::validate`] through `Open`'s own `TryFrom` deserialization, so a
/// hand-edited slot cannot revive a policy that could never have been
/// declared.
///
/// # Errors
///
/// [`Error::Incompatible`] for a foreign kind or a future version;
/// [`Error::Storage`] for an undecodable payload or a backend fault.
pub(crate) fn read(storage: &dyn Storage, study: StudyId, name: &str) -> Result<Option<Open>> {
    let Some(blob) = storage.get_state(&scope(study, name))? else {
        return Ok(None);
    };
    decode(name, blob).map(Some)
}

/// Decodes one already-read policy blob through the canonical compatibility
/// and validation path.
pub(crate) fn decode(name: &str, blob: StateBlob) -> Result<Open> {
    if blob.kind != SPACE_POLICY_KIND {
        return Err(Error::Incompatible {
            param: name.to_owned(),
            reason: format!(
                "the space-policy slot holds a `{}` blob, not `{SPACE_POLICY_KIND}`",
                blob.kind
            ),
        });
    }
    if blob.version > SPACE_POLICY_VERSION {
        return Err(Error::Incompatible {
            param: name.to_owned(),
            reason: format!(
                "the stored space policy is version {}, and this build reads at most \
                 {SPACE_POLICY_VERSION}",
                blob.version
            ),
        });
    }
    serde_json::from_value(blob.data).map_err(|error| {
        Error::Storage(format!(
            "decoding the space policy for `{name}` failed: {error}"
        ))
    })
}
