//! Checkpoint references let objectives resume training from saved state. atune
//! stores and passes these references without reading checkpoint bytes. A
//! reference can be a run-directory path, artifact id, or another string the
//! objective can use. The objective records it at a resource
//! [`step`](crate::study::ResourceUnit); the study later passes it to a
//! checkpoint-inheriting [`Fork`](crate::scheduler::Decision::Fork) or
//! [`Restart`](crate::scheduler::Decision::Restart), or to
//! [`resume`](crate::scheduler::Command::ResumeTrial). See the guide to
//! [population-based training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/).
//!
//! # Where the reference lives
//!
//! Checkpoint references live in a typed [`StateBlob`](crate::storage::StateBlob)
//! under a [`Scope::Named`] slot keyed by trial id
//! ([`checkpoint_scope`]). Retry, fan, constraint, and checkpoint resources
//! use separate named keys. [`Scope::Trial`] remains readable for historical
//! retry and fan v1 data.
//!
//! Objectives record references through
//! [`TrialCtx::record_checkpoint`](crate::objective::TrialCtx::record_checkpoint)
//! and read them through
//! [`Study::trial_checkpoints`](crate::study::Study::trial_checkpoints) or
//! [`Study::latest_checkpoint`](crate::study::Study::latest_checkpoint). A
//! study with no recorded checkpoints stores no checkpoint state.
//!
//! # Replicates of a multi-seed fan keep their own references
//!
//! Each [`SeedProtocol`](crate::seed_protocol::SeedProtocol) replicate is a
//! separate run. Its references are stored by replicate index in
//! [`TrialCheckpoints::replicates`] and also in the trial-level
//! [`refs`](TrialCheckpoints::refs), which keeps the latest reference at each
//! step. A replicate resumes from its own latest reference when available;
//! otherwise it uses the trial-level latest reference. The replicate field is
//! optional in the version-1 payload. Older payloads decode with no replicate
//! references, and older readers ignore the field while still reading `refs`.

// Design provenance: the checkpoint contract is
// `docs/extending/objective-and-executor.md`.

use crate::id::{StudyId, TrialId};
use crate::storage::Scope;
use crate::storage::trial_state::TrialStateSpec;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The `kind` tag of a trial's checkpoint-reference state blob.
pub const CHECKPOINT_BLOB_KIND: &str = "atune.checkpoint";

/// The schema version of the [`CHECKPOINT_BLOB_KIND`] payload
/// ([`TrialCheckpoints`]).
pub const CHECKPOINT_BLOB_VERSION: u32 = 1;

pub(crate) const CHECKPOINT_STATE: TrialStateSpec = TrialStateSpec::new(
    CHECKPOINT_BLOB_KIND,
    CHECKPOINT_BLOB_VERSION,
    /* legacy_shared_scope */ false,
);

/// The [`Scope`] a trial's checkpoint references are stored under.
///
/// A [`Scope::Named`] slot keyed by the trial id, independent of retry, fan,
/// constraint, and the historical shared [`Scope::Trial`] slot.
#[must_use]
pub fn checkpoint_scope(study: StudyId, trial: TrialId) -> Scope {
    CHECKPOINT_STATE.scope(study, trial)
}

/// The checkpoint references a trial has recorded, keyed by resource step.
///
/// Each entry maps a [`step`](crate::study::ResourceUnit) to an opaque
/// reference string that atune stores but never reads. The map is ordered by
/// step, so
/// [`latest`](TrialCheckpoints::latest) is the most advanced checkpoint — the
/// one a fork or resume starts from.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialCheckpoints {
    /// `step -> reference`, ordered by step.
    pub refs: BTreeMap<u64, String>,
    /// `replicate -> step -> reference` for references recorded inside a
    /// multi-seed fan, ordered by replicate index and then by step. Empty for
    /// a trial that never ran as a fan.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub replicates: BTreeMap<u32, BTreeMap<u64, String>>,
}

/// One recorded checkpoint, borrowed from [`TrialCheckpoints`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointRef<'checkpoints> {
    /// The step the checkpoint was recorded at.
    pub step: u64,
    /// The opaque reference recorded at that step.
    pub reference: &'checkpoints str,
}

impl<'checkpoints> CheckpointRef<'checkpoints> {
    fn from_entry((step, reference): (&u64, &'checkpoints String)) -> Self {
        Self {
            step: *step,
            reference: reference.as_str(),
        }
    }
}

impl TrialCheckpoints {
    /// The most advanced checkpoint recorded.
    ///
    /// `None` when nothing has been recorded. This is the reference a
    /// [`Fork`](crate::scheduler::Decision::Fork) child or a resumed trial
    /// starts from.
    #[must_use]
    pub fn latest(&self) -> Option<CheckpointRef<'_>> {
        self.refs.last_key_value().map(CheckpointRef::from_entry)
    }

    /// The reference recorded at exactly `step`, if any.
    #[must_use]
    pub fn at(&self, step: u64) -> Option<&str> {
        self.refs.get(&step).map(String::as_str)
    }

    /// `true` if no checkpoint has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.refs.is_empty()
    }

    /// Records `reference` at `step`, replacing any reference already at that
    /// step.
    pub fn record(&mut self, step: u64, reference: impl Into<String>) {
        self.refs.insert(step, reference.into());
    }

    /// The most advanced checkpoint `replicate` recorded.
    ///
    /// `None` when that replicate recorded nothing; the trial-level
    /// [`latest`](TrialCheckpoints::latest) is then the fallback a resume uses.
    #[must_use]
    pub fn latest_for(&self, replicate: u32) -> Option<CheckpointRef<'_>> {
        self.replicates
            .get(&replicate)?
            .last_key_value()
            .map(CheckpointRef::from_entry)
    }

    /// Records `reference` at `step` for one fan replicate, and at `step` on
    /// the trial level, replacing any reference already at either.
    pub fn record_replicate(&mut self, replicate: u32, step: u64, reference: impl Into<String>) {
        let reference: String = reference.into();
        self.replicates
            .entry(replicate)
            .or_default()
            .insert(step, reference.clone());
        self.refs.insert(step, reference);
    }
}

#[cfg(test)]
mod tests {
    use super::{CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, CheckpointRef, TrialCheckpoints};
    use crate::id::{StudyId, TrialId};
    use crate::storage::{Scope, StateBlob};

    #[test]
    fn latest_is_the_highest_step() {
        let mut checkpoints = TrialCheckpoints::default();
        assert!(checkpoints.is_empty());
        assert_eq!(checkpoints.latest(), None);

        checkpoints.record(10, "runs/a");
        checkpoints.record(30, "runs/c");
        checkpoints.record(20, "runs/b");
        assert_eq!(
            checkpoints.latest(),
            Some(CheckpointRef {
                step: 30,
                reference: "runs/c"
            })
        );
        assert_eq!(checkpoints.at(20), Some("runs/b"));
        assert_eq!(checkpoints.at(99), None);

        // Re-recording a step replaces it in place.
        checkpoints.record(30, "runs/c2");
        assert_eq!(
            checkpoints.latest(),
            Some(CheckpointRef {
                step: 30,
                reference: "runs/c2"
            })
        );
        assert_eq!(checkpoints.refs.len(), 3);
    }

    #[test]
    fn replicate_references_do_not_replace_each_other() {
        let mut checkpoints = TrialCheckpoints::default();
        checkpoints.record_replicate(0, 100, "runs/r0-100");
        checkpoints.record_replicate(1, 100, "runs/r1-100");
        checkpoints.record_replicate(0, 200, "runs/r0-200");
        assert_eq!(
            checkpoints.latest_for(0),
            Some(CheckpointRef {
                step: 200,
                reference: "runs/r0-200"
            })
        );
        assert_eq!(
            checkpoints.latest_for(1),
            Some(CheckpointRef {
                step: 100,
                reference: "runs/r1-100"
            })
        );
        assert_eq!(checkpoints.latest_for(2), None);
        // The trial level keeps its meaning: the latest reference per step.
        assert_eq!(checkpoints.at(100), Some("runs/r1-100"));
        assert_eq!(
            checkpoints.latest(),
            Some(CheckpointRef {
                step: 200,
                reference: "runs/r0-200"
            })
        );
    }

    #[test]
    fn a_version_one_payload_without_replicates_still_decodes() {
        let blob = StateBlob::new(
            CHECKPOINT_BLOB_KIND,
            CHECKPOINT_BLOB_VERSION,
            serde_json::json!({ "refs": { "10": "runs/a" } }),
        );
        let back: TrialCheckpoints = blob.decode().unwrap();
        assert_eq!(
            back.latest(),
            Some(CheckpointRef {
                step: 10,
                reference: "runs/a"
            })
        );
        assert!(back.replicates.is_empty());
        // A trial that never fanned serializes exactly as before.
        let encoded =
            StateBlob::encode(CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, &back).unwrap();
        assert_eq!(encoded, blob);
    }

    #[test]
    fn scopes_are_distinct_per_trial_and_not_scope_trial() {
        let study = StudyId::new(1);
        let a = super::checkpoint_scope(study, TrialId::new(7));
        let b = super::checkpoint_scope(study, TrialId::new(8));
        assert_ne!(a, b, "each trial gets its own checkpoint slot");
        assert_ne!(
            a,
            Scope::Trial(TrialId::new(7)),
            "checkpoints must not share Scope::Trial with the fan/retry blob"
        );
    }

    #[test]
    fn checkpoints_round_trip_through_a_state_blob() {
        let mut checkpoints = TrialCheckpoints::default();
        checkpoints.record(0, "runs/ppo/trial-3");
        let blob =
            StateBlob::encode(CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, &checkpoints).unwrap();
        assert!(blob.is(CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION));
        let back: TrialCheckpoints = blob.decode().unwrap();
        assert_eq!(back, checkpoints);
    }
}
