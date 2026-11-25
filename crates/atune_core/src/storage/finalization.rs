//! Durable, study-wide ownership for terminal finalization.
//!
//! Finalization callbacks restore and mutate the sampler and scheduler seams.
//! A phase cursor alone cannot fence those shared scopes, so built-in storage
//! backends persist one small claim per study.  This module contains only the
//! backend-neutral value types and semantic planners.  Backends must call the
//! planners while holding the same lock or transaction used to read and write
//! the corresponding [`StateBlob`].

use crate::error::{Error, Result};
use crate::id::StudyId;
use crate::storage::{Scope, StateBlob};
use serde::{Deserialize, Serialize};
use std::borrow::Borrow;

/// The kind tag used by the core-owned finalization claim state.
pub const FINALIZATION_BLOB_KIND: &str = "atune.finalization";

/// The schema version used by the core-owned finalization claim state.
pub const FINALIZATION_BLOB_VERSION: u32 = 1;

/// The reserved name of the study-scoped finalization claim slot.
pub const FINALIZATION_SCOPE_NAME: &str = FINALIZATION_BLOB_KIND;

/// Returns the reserved study-scoped state slot for finalization ownership.
///
/// This slot is core-owned.  A raw [`crate::storage::Storage::put_state`]
/// caller must reject it rather than allowing user code to forge or erase a
/// claim.
#[must_use]
pub fn reserved_finalization_scope(study: StudyId) -> Scope {
    Scope::Named(study, FINALIZATION_SCOPE_NAME.to_owned())
}

/// Alias used by backends that name all state-slot helpers with a `scope`
/// suffix.
#[must_use]
pub fn finalization_scope(study: StudyId) -> Scope {
    reserved_finalization_scope(study)
}

/// Returns whether `scope` is the reserved finalization slot for `study`.
#[doc(hidden)]
#[must_use]
pub fn is_reserved_finalization_scope(scope: &Scope, study: StudyId) -> bool {
    scope == &reserved_finalization_scope(study)
}

/// Opaque capability proving ownership of one study's finalization seam.
///
/// The backend still validates the token against the durable claim.  The
/// constructor is exposed only as a hidden backend/testing seam; constructing
/// a value is not itself authorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FinalizationToken {
    study: StudyId,
    fence: u64,
}

impl FinalizationToken {
    /// Constructs a token from its durable identity parts.
    #[doc(hidden)]
    #[must_use]
    pub const fn new(study: StudyId, fence: u64) -> Self {
        Self { study, fence }
    }

    /// The study owned by this token.
    #[must_use]
    pub const fn study(self) -> StudyId {
        self.study
    }

    /// The study owned by this token.
    #[must_use]
    pub const fn study_id(self) -> StudyId {
        self.study()
    }

    /// The monotonically increasing ownership fence.
    #[must_use]
    pub const fn fence(self) -> u64 {
        self.fence
    }
}

/// Whether a study's finalization claim is held, for
/// [`FinalizationObservation::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FinalizationHold {
    /// A finalizer holds the claim.
    Held,
    /// No finalizer holds the claim.
    Vacant,
}

impl FinalizationHold {
    /// [`Held`](Self::Held) when `held`, else [`Vacant`](Self::Vacant).
    #[must_use]
    pub const fn from_held(held: bool) -> Self {
        if held { Self::Held } else { Self::Vacant }
    }
}

/// A read-only snapshot of one study's finalization claim.
///
/// `held == false` is a vacant claim.  A nonzero fence still means the
/// ownership protocol has been activated permanently for the study; releasing
/// a claim never returns it to legacy, unguarded state writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FinalizationObservation {
    study: StudyId,
    fence: u64,
    heartbeat_seq: u64,
    held: bool,
}

impl FinalizationObservation {
    /// Constructs an observation from durable claim fields.
    #[doc(hidden)]
    #[must_use]
    pub const fn new(
        study: StudyId,
        fence: u64,
        heartbeat_seq: u64,
        hold: FinalizationHold,
    ) -> Self {
        Self {
            study,
            fence,
            heartbeat_seq,
            held: matches!(hold, FinalizationHold::Held),
        }
    }

    /// The observed study.
    #[must_use]
    pub const fn study(self) -> StudyId {
        self.study
    }

    /// The observed study.
    #[must_use]
    pub const fn study_id(self) -> StudyId {
        self.study()
    }

    /// The observed ownership fence.
    #[must_use]
    pub const fn fence(self) -> u64 {
        self.fence
    }

    /// The durable heartbeat sequence at this observation.
    #[must_use]
    pub const fn heartbeat_seq(self) -> u64 {
        self.heartbeat_seq
    }

    /// Whether the claim is currently held.
    #[must_use]
    pub const fn held(self) -> bool {
        self.held
    }
}

/// Input to a study-wide finalization claim acquisition.
///
/// A stale observation is valid only when the caller has independently proved
/// that the held observation remained unchanged for the configured local
/// monotonic grace period.  The backend must compare every observation field
/// atomically; this request does not carry a TTL or a wall-clock expiry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalizationAcquireRequest {
    /// The study whose finalization seam is being acquired.
    pub study: StudyId,
    /// An unchanged held observation that authorizes a reclaim, if any.
    #[serde(default)]
    pub stale_observation: Option<FinalizationObservation>,
}

impl FinalizationAcquireRequest {
    /// Creates an acquisition request without a reclaim observation.
    #[must_use]
    pub const fn new(study: StudyId) -> Self {
        Self {
            study,
            stale_observation: None,
        }
    }

    /// Adds the exact observation whose unchanged grace proof matured locally.
    #[must_use]
    pub const fn with_stale_observation(mut self, observed: FinalizationObservation) -> Self {
        self.stale_observation = Some(observed);
        self
    }

    /// The optional locally-certified stale observation.
    #[must_use]
    pub const fn stale_observation(self) -> Option<FinalizationObservation> {
        self.stale_observation
    }
}

/// The lifecycle write boundary being checked by [`validate_guarded_access`].
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FinalizationWriteKind {
    /// Replacement of canonical study sampler/scheduler state.
    CanonicalState,
    /// Replacement of canonical study sampler/scheduler state (explicit
    /// spelling for backend call sites).
    CanonicalStateReplacement,
    /// Alias spelling for replacement of canonical study state.
    CanonicalStateWrite,
    /// Advancement of an outbox through its legacy Initial/Sampler boundary.
    InitialSamplerAdvance,
    /// Alias spelling for an Initial/Sampler advancement.
    InitialSampler,
    /// Alias spelling for an Initial/Sampler advancement.
    InitialAdvance,
    /// Advancement of any owner-guarded outbox phase.
    OutboxAdvance,
    /// An owner-guarded terminal transition.
    Terminal,
    /// An owner-guarded lifecycle mutation.
    Mutation,
    /// A write that is not one of the canonical finalization boundaries.
    Other,
    /// A write that is always required to carry an active owner token.
    Owned,
}

impl FinalizationWriteKind {
    const fn requires_guard(self) -> bool {
        matches!(
            self,
            Self::CanonicalState
                | Self::CanonicalStateReplacement
                | Self::CanonicalStateWrite
                | Self::InitialSamplerAdvance
                | Self::InitialSampler
                | Self::InitialAdvance
                | Self::OutboxAdvance
                | Self::Terminal
                | Self::Mutation
                | Self::Owned
        )
    }
}

/// The durable representation of a finalization claim.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinalizationState {
    /// Monotonic ownership fence.  Zero is the absent/vacant sentinel.
    pub fence: u64,
    /// Monotonic heartbeat counter for the current and prior claims.
    pub heartbeat_seq: u64,
    /// Whether a finalizer currently holds the claim.
    pub held: bool,
}

impl FinalizationState {
    const fn new() -> Self {
        Self {
            fence: 0,
            heartbeat_seq: 0,
            held: false,
        }
    }

    fn validate(self) -> Result<Self> {
        if self.fence == 0 && (self.held || self.heartbeat_seq != 0) {
            return Err(Error::Storage(
                "vacant finalization claim has non-vacant metadata".into(),
            ));
        }
        if self.held && self.fence == 0 {
            return Err(Error::Storage(
                "held finalization claim has a zero fence".into(),
            ));
        }
        Ok(self)
    }

    fn observation(self, study: StudyId) -> FinalizationObservation {
        FinalizationObservation::new(
            study,
            self.fence,
            self.heartbeat_seq,
            FinalizationHold::from_held(self.held),
        )
    }

    fn blob(self) -> StateBlob {
        StateBlob::new(
            FINALIZATION_BLOB_KIND,
            FINALIZATION_BLOB_VERSION,
            serde_json::json!({
                "fence": self.fence,
                "heartbeat_seq": self.heartbeat_seq,
                "held": self.held,
            }),
        )
    }
}

fn decode_state(study: StudyId, blob: Option<&StateBlob>) -> Result<FinalizationState> {
    let Some(blob) = blob else {
        return Ok(FinalizationState::new());
    };
    if !blob.is(FINALIZATION_BLOB_KIND, FINALIZATION_BLOB_VERSION) {
        return Err(Error::Incompatible {
            param: format!("finalization state for {study}"),
            reason: format!(
                "expected `{FINALIZATION_BLOB_KIND}` v{FINALIZATION_BLOB_VERSION}, got `{}` v{}",
                blob.kind, blob.version
            ),
        });
    }
    blob.decode::<FinalizationState>()?.validate()
}

/// Reads a claim observation from an optional reserved [`StateBlob`].
///
/// An absent blob is the unactivated vacant state `(fence=0,
/// heartbeat_seq=0, held=false)`.  Existing blobs must have exactly the core
/// kind/version and a self-consistent payload.
#[doc(hidden)]
pub fn read_finalization_observation(
    study: StudyId,
    blob: Option<&StateBlob>,
) -> Result<FinalizationObservation> {
    Ok(decode_state(study, blob)?.observation(study))
}

/// Explicitly named alias for [`read_finalization_observation`].
#[doc(hidden)]
pub fn read_finalization_observation_from_blob(
    study: StudyId,
    blob: Option<&StateBlob>,
) -> Result<FinalizationObservation> {
    read_finalization_observation(study, blob)
}

/// Reads and validates the durable claim payload, returning its typed fields.
#[doc(hidden)]
pub fn read_finalization_state(
    study: StudyId,
    blob: Option<&StateBlob>,
) -> Result<FinalizationState> {
    decode_state(study, blob)
}

/// Compares a current observation with a caller's stale observation.
///
/// Every field is compared, including `held`, `fence`, and heartbeat sequence.
/// A mismatch is a normal lost-ownership race and returns [`Error::LeaseLost`].
#[doc(hidden)]
pub fn validate_finalization_observation(
    current: FinalizationObservation,
    observed: FinalizationObservation,
) -> Result<()> {
    if current == observed {
        Ok(())
    } else {
        Err(Error::LeaseLost)
    }
}

/// Compares a durable claim blob with a caller's observation atomically at the
/// planner boundary.
#[doc(hidden)]
pub fn validate_observed_finalization(
    study: StudyId,
    current: Option<&StateBlob>,
    observed: FinalizationObservation,
) -> Result<()> {
    let current = read_finalization_observation(study, current)?;
    validate_finalization_observation(current, observed)
}

/// Explicitly named alias for [`validate_observed_finalization`].
#[doc(hidden)]
pub fn validate_finalization_observation_from_blob(
    study: StudyId,
    current: Option<&StateBlob>,
    observed: FinalizationObservation,
) -> Result<()> {
    validate_observed_finalization(study, current, observed)
}

/// Plans acquisition of a study-wide finalization claim.
///
/// Returns the replacement claim blob and the token represented by it.  A held
/// claim requires an exact stale observation; without one this returns typed
/// backpressure.  Every successful acquire increments the fence.  The
/// heartbeat counter is retained across releases/reclaims and starts at zero
/// for the absent sentinel.
#[doc(hidden)]
pub fn plan_finalization_acquire(
    current: Option<&StateBlob>,
    request: impl Borrow<FinalizationAcquireRequest>,
) -> Result<(StateBlob, FinalizationToken)> {
    let request = request.borrow();
    let state = decode_state(request.study, current)?;
    let current_observation = state.observation(request.study);
    if state.held {
        let Some(observed) = request.stale_observation else {
            return Err(Error::Backpressure("finalization ownership is held".into()));
        };
        if observed.study() != request.study {
            return Err(Error::Conflict(format!(
                "stale finalization observation is for {}, not {}",
                observed.study(),
                request.study
            )));
        }
        validate_finalization_observation(current_observation, observed)?;
    } else if let Some(observed) = request.stale_observation {
        if observed.study() != request.study {
            return Err(Error::Conflict(format!(
                "stale finalization observation is for {}, not {}",
                observed.study(),
                request.study
            )));
        }
        // A caller may race a release after reading a vacant observation.  An
        // exact vacant compare is still useful proof that this acquisition did
        // not silently use a different study state.
        validate_finalization_observation(current_observation, observed)?;
    }
    let fence = state
        .fence
        .checked_add(1)
        .ok_or_else(|| Error::Storage("finalization fence counter overflowed".into()))?;
    let next = FinalizationState {
        fence,
        heartbeat_seq: state.heartbeat_seq,
        held: true,
    };
    Ok((next.blob(), FinalizationToken::new(request.study, fence)))
}

/// Plans renewal of an active finalization claim.
///
/// Returns the replacement claim blob and its new observation.  Renewal is
/// fenced by study and fence and increments the heartbeat sequence with
/// checked arithmetic.
#[doc(hidden)]
pub fn plan_finalization_renew(
    current: Option<&StateBlob>,
    token: FinalizationToken,
) -> Result<(StateBlob, FinalizationObservation)> {
    let state = decode_state(token.study(), current)?;
    if !state.held || state.fence != token.fence() {
        return Err(Error::LeaseLost);
    }
    let heartbeat_seq = state
        .heartbeat_seq
        .checked_add(1)
        .ok_or_else(|| Error::Storage("finalization heartbeat counter overflowed".into()))?;
    let next = FinalizationState {
        fence: state.fence,
        heartbeat_seq,
        held: true,
    };
    Ok((next.blob(), next.observation(token.study())))
}

/// Plans release of an active finalization claim.
///
/// Returns the replacement claim blob and unit result.  The fence, heartbeat,
/// and activation marker remain durable, so legacy canonical state writes stay
/// guarded after release.
#[doc(hidden)]
pub fn plan_finalization_release(
    current: Option<&StateBlob>,
    token: FinalizationToken,
) -> Result<(StateBlob, ())> {
    let state = decode_state(token.study(), current)?;
    if !state.held || state.fence != token.fence() {
        return Err(Error::LeaseLost);
    }
    let next = FinalizationState {
        fence: state.fence,
        heartbeat_seq: state.heartbeat_seq,
        held: false,
    };
    Ok((next.blob(), ()))
}

/// Compatibility spelling for callers that put the verb before the subject.
#[doc(hidden)]
pub fn plan_acquire_finalization(
    current: Option<&StateBlob>,
    request: impl Borrow<FinalizationAcquireRequest>,
) -> Result<(StateBlob, FinalizationToken)> {
    plan_finalization_acquire(current, request)
}

/// Compatibility spelling for callers that put the verb before the subject.
#[doc(hidden)]
pub fn plan_renew_finalization(
    current: Option<&StateBlob>,
    token: FinalizationToken,
) -> Result<(StateBlob, FinalizationObservation)> {
    plan_finalization_renew(current, token)
}

/// Compatibility spelling for callers that put the verb before the subject.
#[doc(hidden)]
pub fn plan_release_finalization(
    current: Option<&StateBlob>,
    token: FinalizationToken,
) -> Result<(StateBlob, ())> {
    plan_finalization_release(current, token)
}

/// Validates whether a lifecycle write may use a finalization owner token.
///
/// Before the first acquisition, legacy canonical state replacement and the
/// legacy Initial/Sampler outbox boundary remain source-compatible.  Once a
/// claim has ever been acquired, those unguarded paths fail closed even while
/// the claim is vacant.  A supplied token must always match an active held
/// claim for guarded writes.
#[doc(hidden)]
pub fn validate_guarded_access(
    current: Option<&StateBlob>,
    state_study: StudyId,
    token: Option<FinalizationToken>,
    write_kind: FinalizationWriteKind,
) -> Result<()> {
    let state = decode_state(state_study, current)?;
    if let Some(token) = token {
        return validate_owned_access(&state, state_study, token);
    }
    validate_unguarded_access(&state, write_kind)
}

fn validate_owned_access(
    state: &FinalizationState,
    state_study: StudyId,
    token: FinalizationToken,
) -> Result<()> {
    if token.study() != state_study || !state.held || state.fence != token.fence() {
        return Err(Error::LeaseLost);
    }
    Ok(())
}

fn validate_unguarded_access(
    state: &FinalizationState,
    write_kind: FinalizationWriteKind,
) -> Result<()> {
    let activated = state.fence != 0;
    if write_kind == FinalizationWriteKind::Owned
        || (write_kind.requires_guard() && (activated || state.held))
    {
        return Err(Error::LeaseLost);
    }
    Ok(())
}

/// Alias for backends that name the check after the state transition.
#[doc(hidden)]
pub fn validate_finalization_guard(
    current: Option<&StateBlob>,
    state_study: StudyId,
    token: Option<FinalizationToken>,
    write_kind: FinalizationWriteKind,
) -> Result<()> {
    validate_guarded_access(current, state_study, token, write_kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn study() -> StudyId {
        StudyId::new(7)
    }

    fn state_blob(fence: u64, heartbeat_seq: u64, held: bool, _activated: bool) -> StateBlob {
        StateBlob::new(
            FINALIZATION_BLOB_KIND,
            FINALIZATION_BLOB_VERSION,
            serde_json::json!({
                "fence": fence,
                "heartbeat_seq": heartbeat_seq,
                "held": held,
            }),
        )
    }

    #[test]
    fn observation_serde_keeps_held_as_a_bool() {
        let held = FinalizationObservation::new(study(), 3, 5, FinalizationHold::Held);
        let vacant = FinalizationObservation::new(study(), 3, 4, FinalizationHold::Vacant);
        assert!(held.held(), "a held claim reports held");
        assert!(!vacant.held(), "a vacant claim reports not held");
        let golden = r#"{"study":7,"fence":3,"heartbeat_seq":5,"held":true}"#;
        assert_eq!(serde_json::to_string(&held).unwrap(), golden);
        assert_eq!(
            serde_json::from_str::<FinalizationObservation>(golden).unwrap(),
            held
        );
        assert_eq!(
            serde_json::to_string(&vacant).unwrap(),
            r#"{"study":7,"fence":3,"heartbeat_seq":4,"held":false}"#
        );
    }

    #[test]
    fn absent_state_is_vacant_and_first_acquire_activates() {
        let study = study();
        let vacant = read_finalization_observation(study, None).expect("vacant observation");
        assert_eq!(
            vacant,
            FinalizationObservation::new(study, 0, 0, FinalizationHold::Vacant)
        );
        let (blob, token) = plan_finalization_acquire(None, FinalizationAcquireRequest::new(study))
            .expect("first acquire");
        assert_eq!(token, FinalizationToken::new(study, 1));
        assert!(
            read_finalization_observation(study, Some(&blob))
                .unwrap()
                .held()
        );
        assert!(
            validate_guarded_access(
                Some(&blob),
                study,
                None,
                FinalizationWriteKind::CanonicalState,
            )
            .is_err()
        );
    }

    #[test]
    fn explicitly_owned_write_rejects_missing_owner_before_activation() {
        assert!(matches!(
            validate_guarded_access(None, study(), None, FinalizationWriteKind::Owned),
            Err(Error::LeaseLost)
        ));
        validate_guarded_access(None, study(), None, FinalizationWriteKind::CanonicalState)
            .expect("unguarded canonical-state writes are allowed");
    }

    #[test]
    fn owned_access_rejects_each_invalid_owner_component() {
        let study = study();
        let token = FinalizationToken::new(study, 1);
        let held = state_blob(1, 0, true, true);
        validate_guarded_access(
            Some(&held),
            study,
            Some(token),
            FinalizationWriteKind::CanonicalState,
        )
        .expect("matching active owner is accepted");

        assert!(matches!(
            validate_guarded_access(
                Some(&held),
                study,
                Some(FinalizationToken::new(StudyId::new(8), 1)),
                FinalizationWriteKind::CanonicalState,
            ),
            Err(Error::LeaseLost)
        ));
        assert!(matches!(
            validate_guarded_access(
                Some(&state_blob(1, 0, false, true)),
                study,
                Some(token),
                FinalizationWriteKind::CanonicalState,
            ),
            Err(Error::LeaseLost)
        ));
        assert!(matches!(
            validate_guarded_access(
                Some(&state_blob(2, 0, true, true)),
                study,
                Some(token),
                FinalizationWriteKind::CanonicalState,
            ),
            Err(Error::LeaseLost)
        ));
    }

    #[test]
    fn held_claim_contends_without_stale_observation_and_reclaims_exactly() {
        let study = study();
        let (held, token) =
            plan_finalization_acquire(None, FinalizationAcquireRequest::new(study)).unwrap();
        assert!(matches!(
            plan_finalization_acquire(Some(&held), FinalizationAcquireRequest::new(study)),
            Err(Error::Backpressure(_))
        ));
        let observed = read_finalization_observation(study, Some(&held)).unwrap();
        let (reclaimed, next) = plan_finalization_acquire(
            Some(&held),
            FinalizationAcquireRequest::new(study).with_stale_observation(observed),
        )
        .unwrap();
        assert_eq!(next.fence(), token.fence() + 1);
        assert!(
            read_finalization_observation(study, Some(&reclaimed))
                .unwrap()
                .held()
        );
    }

    #[test]
    fn stale_compare_checks_heartbeat_and_held_fields() {
        let study = study();
        let held = state_blob(3, 4, true, true);
        let current = read_finalization_observation(study, Some(&held)).unwrap();
        validate_finalization_observation(current, current)
            .expect("matching finalization observations are valid");
        assert!(
            validate_finalization_observation(
                current,
                FinalizationObservation::new(study, 3, 5, FinalizationHold::Held)
            )
            .is_err()
        );
        assert!(
            validate_finalization_observation(
                current,
                FinalizationObservation::new(study, 3, 4, FinalizationHold::Vacant)
            )
            .is_err()
        );
    }

    #[test]
    fn renew_increments_heartbeat_and_release_keeps_activation() {
        let study = study();
        let (held, token) =
            plan_finalization_acquire(None, FinalizationAcquireRequest::new(study)).unwrap();
        let (renewed, observation) = plan_finalization_renew(Some(&held), token).unwrap();
        assert_eq!(
            observation,
            FinalizationObservation::new(study, 1, 1, FinalizationHold::Held)
        );
        let (released, ()) = plan_finalization_release(Some(&renewed), token).unwrap();
        assert_eq!(
            read_finalization_observation(study, Some(&released)).unwrap(),
            FinalizationObservation::new(study, 1, 1, FinalizationHold::Vacant)
        );
        assert!(
            validate_guarded_access(
                Some(&released),
                study,
                None,
                FinalizationWriteKind::InitialSamplerAdvance,
            )
            .is_err()
        );
        let _ = plan_finalization_renew(Some(&released), token)
            .expect_err("released finalization cannot be renewed");
    }

    #[test]
    fn malformed_and_incompatible_claims_fail_closed() {
        let study = study();
        let malformed = StateBlob::new(
            FINALIZATION_BLOB_KIND,
            FINALIZATION_BLOB_VERSION,
            serde_json::json!({"held": true}),
        );
        let _ = read_finalization_observation(study, Some(&malformed))
            .expect_err("malformed finalization observation is rejected");
        let incompatible = StateBlob::new("other", 1, serde_json::json!({}));
        assert!(matches!(
            read_finalization_observation(study, Some(&incompatible)),
            Err(Error::Incompatible { .. })
        ));
        let contradiction = state_blob(0, 1, false, false);
        let _ = read_finalization_observation(study, Some(&contradiction))
            .expect_err("contradictory finalization observation is rejected");
    }

    #[test]
    fn counter_overflow_is_checked() {
        let study = study();
        let fence_max = state_blob(u64::MAX, 0, false, true);
        assert!(matches!(
            plan_finalization_acquire(Some(&fence_max), FinalizationAcquireRequest::new(study)),
            Err(Error::Storage(_))
        ));
        let heartbeat_max = state_blob(u64::MAX - 1, u64::MAX, true, true);
        let token = FinalizationToken::new(study, u64::MAX - 1);
        assert!(matches!(
            plan_finalization_renew(Some(&heartbeat_max), token),
            Err(Error::Storage(_))
        ));
    }

    #[test]
    fn claim_blob_round_trips_through_serde() {
        let study = study();
        let (blob, token) =
            plan_finalization_acquire(None, FinalizationAcquireRequest::new(study)).unwrap();
        let encoded = serde_json::to_string(&blob).unwrap();
        let decoded: StateBlob = serde_json::from_str(&encoded).unwrap();
        assert_eq!(blob, decoded);
        let observed = read_finalization_observation(study, Some(&decoded)).unwrap();
        assert_eq!(
            observed,
            FinalizationObservation::new(study, token.fence(), 0, FinalizationHold::Held)
        );
        let request = FinalizationAcquireRequest::new(study).with_stale_observation(observed);
        let round_trip: FinalizationAcquireRequest =
            serde_json::from_str(&serde_json::to_string(&request).unwrap()).unwrap();
        assert_eq!(request, round_trip);
    }
}
