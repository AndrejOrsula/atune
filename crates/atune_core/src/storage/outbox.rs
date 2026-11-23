//! Durable terminal-finalization intent types.
//!
//! The outbox is deliberately a capability value rather than a queue API.
//! A lifecycle backend stores one record for a terminal owner epoch, advances
//! that record through explicit phases, and lets recovery replay every phase
//! until it reaches the done phase.

use crate::id::{StudyId, TrialId, WorkerId};
use crate::storage::trial_state::TrialStateSpec;
use crate::storage::{Scope, StateBlob, TerminalOutcome, TrialOwnerToken, TrialReservation};
use crate::study_data::RestartMode;
use crate::trial::TrialTemplate;
use serde::{Deserialize, Serialize};

/// The kind tag used for core-owned replacement lineage state.
pub const REPLACEMENT_BLOB_KIND: &str = "atune.replacement";

/// The schema version used for core-owned replacement lineage state.
pub const REPLACEMENT_BLOB_VERSION: u32 = 1;

pub(crate) const REPLACEMENT_STATE: TrialStateSpec = TrialStateSpec::new(
    REPLACEMENT_BLOB_KIND,
    REPLACEMENT_BLOB_VERSION,
    /* legacy_shared_scope */ false,
);

/// Returns the typed state scope for a replacement's attempt metadata.
#[must_use]
pub fn replacement_scope(study: StudyId, trial: TrialId) -> Scope {
    REPLACEMENT_STATE.scope(study, trial)
}

/// The durable identity of one terminal finalization.
///
/// The key intentionally contains exactly the trial, owner worker and owner
/// epoch. A later owner of the same trial therefore gets a different outbox
/// record, while replaying the same terminal owner token addresses the same
/// record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OutboxKey {
    trial: TrialId,
    /// Defaults only for pre-worker outbox snapshots; journal replay resolves
    /// that legacy value from the durable trial owner before applying it.
    #[serde(default = "default_worker")]
    worker: WorkerId,
    epoch: u64,
}

impl OutboxKey {
    /// Constructs an outbox key from its durable identity parts.
    #[must_use]
    pub const fn new(trial: TrialId, worker: WorkerId, epoch: u64) -> Self {
        Self {
            trial,
            worker,
            epoch,
        }
    }

    /// Constructs the key belonging to an owner token.
    #[must_use]
    pub const fn from_token(token: TrialOwnerToken) -> Self {
        Self::new(token.trial_id(), token.worker(), token.epoch())
    }

    /// The trial being finalized.
    #[must_use]
    pub const fn trial_id(self) -> TrialId {
        self.trial
    }

    /// The worker that owned the terminal token.
    #[must_use]
    pub const fn worker(self) -> WorkerId {
        self.worker
    }

    /// The owner epoch that created the finalization intent.
    #[must_use]
    pub const fn epoch(self) -> u64 {
        self.epoch
    }
}

impl From<TrialOwnerToken> for OutboxKey {
    fn from(token: TrialOwnerToken) -> Self {
        Self::from_token(token)
    }
}

const fn default_worker() -> WorkerId {
    WorkerId::new(0)
}

/// The ordered callback phases of a terminal finalization.
///
/// Initial is durably created atomically with the terminal outcome. The
/// remaining phases are explicit so a crash between callbacks leaves a
/// recoverable cursor rather than an inferred best effort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OutboxPhase {
    /// Terminal outcome and the initial finalization intent are committed.
    Initial,
    /// The sampler callback boundary.
    Sampler,
    /// The scheduler callback boundary.
    Scheduler,
    /// Resume commands have been discovered and durably recorded.
    Resume,
    /// Other discovered effects are ready to be processed or acknowledged.
    Effects,
    /// Every callback boundary and every effect is complete.
    Done,
}

impl OutboxPhase {
    /// Returns the next phase, if this phase is not terminal.
    #[must_use]
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::Initial => Some(Self::Sampler),
            Self::Sampler => Some(Self::Scheduler),
            Self::Scheduler => Some(Self::Resume),
            Self::Resume => Some(Self::Effects),
            Self::Effects => Some(Self::Done),
            Self::Done => None,
        }
    }

    /// Returns true only for the fully replayed phase.
    #[must_use]
    pub const fn is_done(self) -> bool {
        matches!(self, Self::Done)
    }

    /// Every phase before [`Done`](Self::Done), in order: the advances that
    /// take an outbox with no callbacks or effects to `Done`.
    pub(crate) const BEFORE_DONE: [Self; 5] = [
        Self::Initial,
        Self::Sampler,
        Self::Scheduler,
        Self::Resume,
        Self::Effects,
    ];
}

/// Alias using the finalization terminology used by lifecycle callers.
pub type FinalizationPhase = OutboxPhase;

/// Typed retry/fork metadata attached to a replacement creation effect.
///
/// The template carries fixed parameters and fork parentage. The storage
/// contract owns retry-source metadata, so adapters do not depend
/// on a private Study retry record. A fork normally has
/// a parent in its template and no retry source, with attempt set to zero; a
/// retry has a retry source and a positive attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplacementSpec {
    /// Fixed parameters and optional fork parent for the child trial.
    pub template: TrialTemplate,
    /// The retry attempt number, or zero for a non-retry fork.
    pub attempt: u32,
    /// The failed source trial when this replacement is a retry.
    pub retry_of: Option<TrialId>,
    /// The durable created-record limit to apply to this replacement.
    pub max_trials: Option<u64>,
    /// The restart this replacement starts, or `None` for a plain fork or a
    /// retry. Absent from the serialized effect when `None`, so fork and retry
    /// effects keep their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart: Option<ReplacementRestart>,
}

/// The donor and mode of a restart replacement.
///
/// A fresh restart has no [`TrialTemplate::parent`] (it inherits no
/// checkpoint), so the donor travels here until the child starts and its
/// `atune.lineage` record is written.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReplacementRestart {
    /// The trial whose configuration the child copies.
    pub donor: TrialId,
    /// How the child restarts.
    pub mode: RestartMode,
}

impl ReplacementSpec {
    /// Creates replacement metadata with no additional budget limit.
    #[must_use]
    pub const fn new(template: TrialTemplate, attempt: u32, retry_of: Option<TrialId>) -> Self {
        Self {
            template,
            attempt,
            retry_of,
            max_trials: None,
            restart: None,
        }
    }

    /// Marks this replacement as a restart of `donor` in `mode`.
    #[must_use]
    pub const fn with_restart(mut self, donor: TrialId, mode: RestartMode) -> Self {
        self.restart = Some(ReplacementRestart { donor, mode });
        self
    }

    /// Sets the durable created-record limit used by replacement creation.
    #[must_use]
    pub const fn with_max_trials(mut self, max_trials: Option<u64>) -> Self {
        self.max_trials = max_trials;
        self
    }
}

/// One action discovered while finalizing a terminal trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OutboxEffect {
    /// Queue a paused trial for a later lifecycle claim.
    Resume {
        /// The paused trial to wake.
        trial: TrialId,
    },
    /// Create a retry/fork replacement exactly once.
    CreateReplacement(ReplacementSpec),
}

/// A stable effect id and its durable action.
///
/// The id is supplied by the callback owner and must be stable across a
/// retry. It becomes part of the effect key, so vector position is never
/// used as an idempotency key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboxEffectIntent {
    /// Stable id unique within one outbox record.
    pub id: u32,
    /// The effect to replay.
    pub effect: OutboxEffect,
}

impl OutboxEffectIntent {
    /// Creates one effect intent.
    #[must_use]
    pub const fn new(id: u32, effect: OutboxEffect) -> Self {
        Self { id, effect }
    }

    /// Creates a durable resume-command intent.
    #[must_use]
    pub const fn new_with_resume(id: u32, trial: TrialId) -> Self {
        Self::new(id, OutboxEffect::Resume { trial })
    }

    /// Creates a durable replacement-creation intent.
    #[must_use]
    pub const fn new_with_replacement(id: u32, replacement: ReplacementSpec) -> Self {
        Self::new(id, OutboxEffect::CreateReplacement(replacement))
    }

    /// Returns this effect's stable id.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// Returns the key for this effect under one outbox record.
    #[must_use]
    pub const fn key(&self, outbox: OutboxKey) -> OutboxEffectKey {
        OutboxEffectKey::new(outbox, self.id)
    }
}

/// Alias for callers that refer to effects as intents.
pub type EffectIntent = OutboxEffectIntent;

/// The stable key for one effect in one terminal finalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OutboxEffectKey {
    outbox: OutboxKey,
    effect: u32,
}

impl OutboxEffectKey {
    /// Constructs an effect key from its outbox and stable effect id.
    #[must_use]
    pub const fn new(outbox: OutboxKey, effect: u32) -> Self {
        Self { outbox, effect }
    }

    /// The parent outbox key.
    #[must_use]
    pub const fn outbox(self) -> OutboxKey {
        self.outbox
    }

    /// The stable effect id within the parent outbox.
    #[must_use]
    pub const fn effect_id(self) -> u32 {
        self.effect
    }
}

/// The durable initial intent and pre-terminal seam-state baseline for one
/// finalization.
///
/// The sampler and scheduler may already have changed their state while
/// producing the terminal result. That baseline is committed with the
/// terminal outcome; a current-phase advance request may replace either blob
/// with post-callback state.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FinalizationIntent {
    /// The pre-terminal sampler state, if one exists.
    pub sampler_state: Option<StateBlob>,
    /// The pre-terminal scheduler state, if one exists.
    pub scheduler_state: Option<StateBlob>,
    /// Resume and other effects discovered by finalization callbacks.
    pub effects: Vec<OutboxEffectIntent>,
}

impl FinalizationIntent {
    /// Creates an empty finalization intent.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sampler_state: None,
            scheduler_state: None,
            effects: Vec::new(),
        }
    }

    /// Adds sampler state to the intent.
    #[must_use]
    pub fn with_sampler_state(mut self, state: StateBlob) -> Self {
        self.sampler_state = Some(state);
        self
    }

    /// Adds scheduler state to the intent.
    #[must_use]
    pub fn with_scheduler_state(mut self, state: StateBlob) -> Self {
        self.scheduler_state = Some(state);
        self
    }

    /// Adds one discovered effect.
    #[must_use]
    pub fn with_effect(mut self, effect: OutboxEffectIntent) -> Self {
        self.effects.push(effect);
        self
    }
}

/// One atomic callback-phase advance request.
///
/// State supplied for the current phase replaces the corresponding initial
/// seam baseline before the cursor advances. A replay for an already-passed
/// phase is a no-op, including when its payload differs.
#[derive(Debug, Clone, PartialEq)]
pub struct OutboxAdvanceRequest {
    /// The terminal finalization being replayed.
    pub key: OutboxKey,
    /// The phase the caller is attempting to commit.
    pub phase: OutboxPhase,
    /// Post-callback sampler state to replace the recorded baseline.
    pub sampler_state: Option<StateBlob>,
    /// Post-callback scheduler state to replace the recorded baseline.
    pub scheduler_state: Option<StateBlob>,
    /// New resume/effect intents discovered by this callback.
    pub effects: Vec<OutboxEffectIntent>,
}

impl OutboxAdvanceRequest {
    /// Creates an empty phase-advance request.
    #[must_use]
    pub const fn new(key: OutboxKey, phase: OutboxPhase) -> Self {
        Self {
            key,
            phase,
            sampler_state: None,
            scheduler_state: None,
            effects: Vec::new(),
        }
    }

    /// Adds sampler state to this phase's atomic commit.
    #[must_use]
    pub fn with_sampler_state(mut self, state: StateBlob) -> Self {
        self.sampler_state = Some(state);
        self
    }

    /// Adds scheduler state to this phase's atomic commit.
    #[must_use]
    pub fn with_scheduler_state(mut self, state: StateBlob) -> Self {
        self.scheduler_state = Some(state);
        self
    }

    /// Adds one newly discovered effect to this phase's atomic commit.
    #[must_use]
    pub fn with_effect(mut self, effect: OutboxEffectIntent) -> Self {
        self.effects.push(effect);
        self
    }

    /// Adds several newly discovered effects to this phase's atomic commit.
    #[must_use]
    pub fn with_effects(mut self, effects: impl IntoIterator<Item = OutboxEffectIntent>) -> Self {
        self.effects.extend(effects);
        self
    }
}

/// Alias using the finalization terminology used by lifecycle callers.
pub type FinalizationAdvanceRequest = OutboxAdvanceRequest;

/// A durable snapshot of one outbox record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboxRecord {
    /// The trial/owner-epoch key.
    pub key: OutboxKey,
    /// The terminal outcome that was committed with the intent.
    pub terminal: TerminalOutcome,
    /// The current replay phase.
    pub phase: OutboxPhase,
    /// All callback state and effect intents discovered so far.
    pub intent: FinalizationIntent,
    /// Effects whose observable operation has completed.
    pub completed_effects: Vec<OutboxEffectKey>,
}

impl OutboxRecord {
    /// Appends each effect whose id the intent does not already hold, in
    /// order: an advance replayed after a lost response adds nothing twice.
    ///
    /// A hidden backend seam, shared by the journal and SQLite backends.
    #[doc(hidden)]
    pub fn append_new_effects(&mut self, effects: &[OutboxEffectIntent]) {
        for effect in effects {
            if !self
                .intent
                .effects
                .iter()
                .any(|candidate| candidate.id == effect.id)
            {
                self.intent.effects.push(effect.clone());
            }
        }
    }
}

/// A request to acknowledge one externally executed outbox effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutboxEffectCompletion {
    /// The effect that has been durably executed.
    pub key: OutboxEffectKey,
}

impl OutboxEffectCompletion {
    /// Creates an effect-completion request.
    #[must_use]
    pub const fn new(key: OutboxEffectKey) -> Self {
        Self { key }
    }
}

/// The result of an idempotent replacement creation operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplacementOutcome {
    /// This call created and durably reserved the replacement.
    Created(TrialReservation),
    /// A previous replay already created the same replacement.
    AlreadyCreated(TrialReservation),
    /// The replacement's explicit budget is exhausted; the effect remains
    /// pending and may be retried after the budget changes.
    Exhausted,
}
