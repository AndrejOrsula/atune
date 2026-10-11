//! Final-stage estimands beyond configuration re-evaluation.
//!
//! [`Study::reevaluate`](crate::study::Study::reevaluate) answers "how good is
//! this configuration when trained afresh under held-out seeds". A
//! population-based schedule produces a trained *artifact* and a *schedule*,
//! not one fixed configuration, so two more estimands rank the same top-k
//! trials under the same test seeds:
//!
//! - [`Evaluation::Checkpoint`] evaluates the trial's latest checkpoint
//!   without training ([`Study::evaluate_checkpoints`](crate::study::Study::evaluate_checkpoints));
//! - [`Evaluation::Recipe`] trains afresh following the trial's
//!   [`Recipe`](crate::study::Recipe)
//!   ([`Study::replay_recipes`](crate::study::Study::replay_recipes)).
//!
//! Their replicates persist in one version-1 `atune.estimate` record per trial
//! ([`TrialEstimates`]), one optional [`EstimateRecord`] per estimand, each
//! tagged with the [`EstimateSource`] it evaluated so a stored set is reused
//! only for the same checkpoint or recipe. The trial's values and its fan's
//! test replicates are never touched.

use crate::seed_protocol::ReplicateResult;
use crate::storage::trial_state::TrialStateSpec;
use serde::{Deserialize, Serialize};

/// The kind tag of a trial's final-stage estimate record.
pub const ESTIMATE_BLOB_KIND: &str = "atune.estimate";

/// The schema version of a trial's final-stage estimate record.
pub const ESTIMATE_BLOB_VERSION: u32 = 1;

/// Where a trial's [`TrialEstimates`] live: one named scope per trial.
pub(crate) const ESTIMATE_STATE: TrialStateSpec =
    TrialStateSpec::new(ESTIMATE_BLOB_KIND, ESTIMATE_BLOB_VERSION, false);

/// Which final-stage estimand an evaluation computes.
///
/// Read by the objective through
/// [`TrialCtx::evaluation`](crate::objective::TrialCtx::evaluation); a
/// [`Subprocess`](crate::exec::Subprocess) child reads its name from
/// `ATUNE_EVALUATE`. Configuration re-evaluation
/// ([`Study::reevaluate`](crate::study::Study::reevaluate)) is not one of
/// these: it is an ordinary fresh run, and the context reports `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Evaluation {
    /// Evaluate the trial's latest checkpoint, without training. The context's
    /// [`parent_checkpoint`](crate::objective::TrialCtx::parent_checkpoint) is
    /// that checkpoint.
    Checkpoint,
    /// Train afresh following the trial's recipe, readable through
    /// [`TrialCtx::recipe`](crate::objective::TrialCtx::recipe).
    Recipe,
}

impl Evaluation {
    /// The estimand's stable name: `"checkpoint"` or `"recipe"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Checkpoint => "checkpoint",
            Self::Recipe => "recipe",
        }
    }
}

/// What an [`EstimateRecord`] evaluated: the exact checkpoint or recipe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum EstimateSource {
    /// The checkpoint evaluated: its step and reference.
    Checkpoint {
        /// The step the checkpoint was recorded at.
        step: u64,
        /// The checkpoint reference.
        reference: String,
    },
    /// The recipe replayed, as its exact compact `atune.recipe` JSON.
    Recipe {
        /// The recipe's compact JSON, byte for byte what the objective saw.
        json: String,
    },
}

/// One estimand's stored replicates for one trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EstimateRecord {
    /// The checkpoint or recipe the replicates evaluated.
    pub source: EstimateSource,
    /// One replicate per test seed, in index order.
    pub replicates: Vec<ReplicateResult>,
}

impl EstimateRecord {
    /// A record of `replicates` evaluated against `source`.
    #[must_use]
    pub const fn new(source: EstimateSource, replicates: Vec<ReplicateResult>) -> Self {
        Self { source, replicates }
    }
}

/// A trial's final-stage estimates: the version-1 `atune.estimate` record.
///
/// Each estimand's record is replaced on its own; storing one never changes
/// the other.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TrialEstimates {
    /// The latest-checkpoint estimate, if one was stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<EstimateRecord>,
    /// The recipe-replay estimate, if one was stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<EstimateRecord>,
}

impl TrialEstimates {
    /// The stored record for `evaluation`, if any.
    #[must_use]
    pub const fn get(&self, evaluation: Evaluation) -> Option<&EstimateRecord> {
        match evaluation {
            Evaluation::Checkpoint => self.checkpoint.as_ref(),
            Evaluation::Recipe => self.recipe.as_ref(),
        }
    }

    /// Replaces the record for `evaluation`, leaving the other untouched.
    pub(crate) fn set(&mut self, evaluation: Evaluation, record: EstimateRecord) {
        match evaluation {
            Evaluation::Checkpoint => self.checkpoint = Some(record),
            Evaluation::Recipe => self.recipe = Some(record),
        }
    }

    /// Every stored record with its estimand, checkpoint first.
    pub fn records(&self) -> impl Iterator<Item = (Evaluation, &EstimateRecord)> {
        [Evaluation::Checkpoint, Evaluation::Recipe]
            .into_iter()
            .filter_map(|evaluation| self.get(evaluation).map(|record| (evaluation, record)))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{ESTIMATE_STATE, EstimateRecord, EstimateSource, Evaluation, TrialEstimates};
    use crate::seed_protocol::ReplicateResult;

    /// Setting one estimand leaves the other in place, and the blob
    /// round-trips under its kind and version.
    #[test]
    fn estimand_records_are_independent_and_round_trip() {
        let mut estimates = TrialEstimates::default();
        estimates.set(
            Evaluation::Checkpoint,
            EstimateRecord::new(
                EstimateSource::Checkpoint {
                    step: 8,
                    reference: "ckpt/8".into(),
                },
                vec![ReplicateResult::new(0, 11, vec![1.0])],
            ),
        );
        estimates.set(
            Evaluation::Recipe,
            EstimateRecord::new(
                EstimateSource::Recipe { json: "{}".into() },
                vec![ReplicateResult::new(0, 11, vec![f64::NAN])],
            ),
        );
        estimates.set(
            Evaluation::Checkpoint,
            EstimateRecord::new(
                EstimateSource::Checkpoint {
                    step: 12,
                    reference: "ckpt/12".into(),
                },
                Vec::new(),
            ),
        );
        assert_eq!(
            estimates
                .get(Evaluation::Recipe)
                .map(|record| &record.source),
            Some(&EstimateSource::Recipe { json: "{}".into() })
        );
        let kinds: Vec<_> = estimates.records().map(|(kind, _)| kind.name()).collect();
        assert_eq!(kinds, ["checkpoint", "recipe"]);

        let blob = ESTIMATE_STATE.encode(&estimates).unwrap();
        assert!(blob.is("atune.estimate", 1));
        let back: TrialEstimates = ESTIMATE_STATE.decode(&blob).unwrap();
        assert_eq!(
            back.checkpoint, estimates.checkpoint,
            "the replaced record survives"
        );
        assert!(back.recipe.unwrap().replicates[0].values[0].is_nan());
        assert_eq!(
            serde_json::to_value(TrialEstimates::default()).unwrap(),
            serde_json::json!({}),
            "an empty record stores no keys"
        );
    }
}
