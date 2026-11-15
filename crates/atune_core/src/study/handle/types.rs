//! Public retry policy and reevaluation report types.

use crate::id::{TrialId, TrialNumber};
use crate::study::Direction;
use serde::{Deserialize, Serialize};

/// What a failed trial is allowed to cost before the study gives up on it.
///
/// RL objectives crash: a CUDA OOM, a NaN, a flaky simulator. Re-running the
/// *same parameters* is usually the right answer and is a policy, not a
/// sampler concern.
///
/// A retry is a **new trial**: it gets its own number, its own record and its
/// own slot against [`crate::study::Budget::max_trials`], and its parameters are pinned by a
/// [`crate::trial::TrialTemplate`] taken from the failed trial's record. Anything the
/// objective suggests that the failed run never reached is therefore sampled
/// afresh, under the new trial's seed.
///
/// # Determinism: a retrying study is replayable, not pre-determined
///
/// [Trial-number-indexed
/// determinism](https://andrejorsula.github.io/atune/latest/concepts/determinism/)
/// holds for a stateless sampler **with an empty template queue**. A non-zero
/// retry policy empties that precondition: the failed configuration is pushed
/// onto the queue at the moment the failure is *observed*, and under
/// [`parallelism(n)`](crate::study::StudyBuilder::parallelism) with `n > 1` that moment is
/// thread-scheduling dependent — so the retry template lands on whichever trial
/// number the next [`ask`](crate::study::Study::ask) happens to claim. Two runs of the same
/// seed then agree on the *multiset* of configurations they retry, but not
/// necessarily on which trial number carries which. Sequentially the mapping is
/// fixed and reproducible.
///
/// This is not fixable by locking: the enqueue *time* is itself order-dependent,
/// so a study with retries is **replayable** (its recorded history explains
/// itself completely) rather than **pre-determined** (computable from the seed
/// before it runs). Use `parallelism(1)` when the number-to-configuration map
/// itself has to be reproducible.
///
/// ```
/// use atune_core::study::RetryPolicy;
///
/// assert_eq!(RetryPolicy::default(), RetryPolicy::new());
/// assert_eq!(RetryPolicy::new_with_max_retries(2).max_retries, 2);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// How many *additional* attempts a failed configuration gets. `0`
    /// disables retrying.
    pub max_retries: u32,
}

impl RetryPolicy {
    /// No retries: a failed trial stays failed.
    #[must_use]
    pub const fn new() -> Self {
        Self { max_retries: 0 }
    }

    /// Re-enqueue a failed configuration up to `max_retries` times.
    #[must_use]
    pub const fn new_with_max_retries(max_retries: u32) -> Self {
        Self { max_retries }
    }
}

/// What a retried trial records about its origin.
///
/// [`FrozenTrial::retries`](crate::trial::FrozenTrial::retries) is the natural
/// home for this, but the frozen [`crate::storage::Storage`] seam has no method that writes
/// it, so the loop records the lineage as typed state on
/// an independently keyed named trial-state scope instead. Legacy
/// [`crate::storage::Scope::Trial`] v1 data remains readable.
/// Read it back with
/// [`crate::study::Study::retry_record`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryRecord {
    /// Which attempt this trial is; `1` for the first retry.
    pub attempt: u32,
    /// The trial whose failure caused this one to be enqueued.
    pub retry_of: TrialId,
}

/// Decode shape shared with lifecycle backends' replacement metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ReplacementRecord {
    pub(super) attempt: u32,
    pub(super) retry_of: Option<TrialId>,
}

/// The outcome of the final test-seed re-evaluation stage
/// ([`Study::reevaluate`](crate::study::Study::reevaluate)).
///
/// It carries the study's honest, held-out-seed answer — [`best`](FinalReport::best),
/// the test-seed-ranked best trial — alongside the per-configuration tune-vs-test
/// comparison that exposes overfitting.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FinalReport {
    /// The study's single objective direction (the stage is single-objective).
    pub direction: Direction,
    /// The **test-seed-ranked** best trial, by its per-study number; `None` if
    /// nothing was re-evaluated or every candidate was ineligible. Ranking is
    /// feasibility-first on the componentwise worst of each candidate's
    /// test-replicate constraints (stored on the fan's `test` rows), then by
    /// test value; an exact tie keeps the earlier tune-ranked entry.
    pub best: Option<TrialNumber>,
    /// One entry per re-evaluated configuration, in tune-ranked order.
    pub entries: Vec<ReevalEntry>,
}

impl FinalReport {
    /// The re-evaluation entry for the test-ranked [`best`](FinalReport::best)
    /// trial, if there is one.
    #[must_use]
    pub fn best_entry(&self) -> Option<&ReevalEntry> {
        let best = self.best?;
        self.entries.iter().find(|entry| entry.number == best)
    }

    /// Whether the test-ranked best differs from the tune-ranked best — the
    /// signal that tuning overfit its seeds.
    ///
    /// `true` when re-ranking on held-out seeds moved a *different*
    /// configuration to the top than the one the tune aggregate preferred.
    #[must_use]
    pub fn best_changed_under_test(&self) -> bool {
        // Entries are in tune-ranked order, so `entries[0]` is the tune best.
        match (self.best, self.entries.first()) {
            (Some(best), Some(tune_best)) => best != tune_best.number,
            _ => false,
        }
    }
}

/// One configuration's tune-vs-test comparison in a [`FinalReport`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReevalEntry {
    /// The re-evaluated trial.
    pub trial: TrialId,
    /// Its per-study number.
    pub number: TrialNumber,
    /// Its objective aggregated over the **tune** seeds — what the sampler saw.
    pub tune_value: f64,
    /// Its objective aggregated over the disjoint **test** seeds.
    pub test_value: f64,
    /// The signed [`overfit_gap`](crate::seed_protocol::overfit_gap): positive
    /// when the configuration looked better on tune seeds than it held up on
    /// test seeds.
    pub overfit_gap: f64,
}
