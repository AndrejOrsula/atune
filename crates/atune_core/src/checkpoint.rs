//! Checkpoint *references* — atune moves references, never bytes.
//!
//! The checkpoint contract is deliberately narrow: **atune never interprets
//! checkpoint bytes.** The guide shows it in use under [population-based
//! training](https://andrejorsula.github.io/atune/latest/howto/population-based-training/).
//! A trial records a
//! *reference* — a run-directory path, an artifact id, whatever string its
//! objective wrote — at a resource [`step`](crate::study::ResourceUnit), and the
//! framework only ever stores that reference and later hands it back to a
//! [`Fork`](crate::scheduler::Decision::Fork) or a
//! [`resume`](crate::scheduler::Command::ResumeTrial) of the trial. oniro's
//! run-dir checkpoints plug in as references without conversion.
//!
//! # Where the reference lives
//!
//! A trial's checkpoint references ride a typed
//! [`StateBlob`](crate::storage::StateBlob) on a
//! [`Scope::Named`] slot keyed by the trial id
//! ([`checkpoint_scope`]). Retry, fan, constraint, and checkpoint resources all
//! use independent named keys; [`Scope::Trial`] remains only as a read-compatible
//! home for historical retry/fan v1 data.
//!
//! Recording is done through
//! [`TrialCtx::record_checkpoint`](crate::objective::TrialCtx::record_checkpoint)
//! and read back through
//! [`Study::trial_checkpoints`](crate::study::Study::trial_checkpoints) /
//! [`Study::latest_checkpoint`](crate::study::Study::latest_checkpoint). A study
//! that never records a checkpoint writes no checkpoint state.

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

pub(crate) const CHECKPOINT_STATE: TrialStateSpec =
    TrialStateSpec::new(CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, false);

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
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialCheckpoints {
    /// `step -> reference`, ordered by step.
    pub refs: BTreeMap<u64, String>,
}

impl TrialCheckpoints {
    /// The most advanced checkpoint recorded, as `(step, reference)`.
    ///
    /// `None` when nothing has been recorded. This is the reference a
    /// [`Fork`](crate::scheduler::Decision::Fork) child or a resumed trial
    /// starts from.
    #[must_use]
    pub fn latest(&self) -> Option<(u64, &str)> {
        self.refs
            .iter()
            .next_back()
            .map(|(step, reference)| (*step, reference.as_str()))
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
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{
        CHECKPOINT_BLOB_KIND, CHECKPOINT_BLOB_VERSION, TrialCheckpoints, checkpoint_scope,
    };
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
        assert_eq!(checkpoints.latest(), Some((30, "runs/c")));
        assert_eq!(checkpoints.at(20), Some("runs/b"));
        assert_eq!(checkpoints.at(99), None);

        // Re-recording a step replaces it in place.
        checkpoints.record(30, "runs/c2");
        assert_eq!(checkpoints.latest(), Some((30, "runs/c2")));
        assert_eq!(checkpoints.refs.len(), 3);
    }

    #[test]
    fn scopes_are_distinct_per_trial_and_not_scope_trial() {
        let study = StudyId::new(1);
        let a = checkpoint_scope(study, TrialId::new(7));
        let b = checkpoint_scope(study, TrialId::new(8));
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
