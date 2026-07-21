//! The scheduler seam: how a running trial's fate is decided.
//!
//! A scheduler is a **superset of a pruner**. Conflating the two — as Optuna
//! does — makes pause, resume and fork inexpressible, which rules out the
//! entire PBT/PASHA family. Here a pruner is
//! simply a scheduler that only ever answers [`Decision::Continue`] or
//! [`Decision::Prune`].
//!
//! Two shapes are load-bearing:
//!
//! - [`Scheduler::on_report`] takes a **slice** of values, because pruning is
//!   multi-objective-aware from day one (an acknowledged gap in prior art);
//! - `step` is counted in the study's declared
//!   [`ResourceUnit`](crate::study::ResourceUnit), so multi-fidelity
//!   arithmetic is explicit rather than "whatever `step` meant to the caller".
//!
//! # The built-in schedulers
//!
//! | Scheduler | Kind | Prunes when |
//! |---|---|---|
//! | [`NopScheduler`] | none | never — the default |
//! | [`MedianPruner`] | pruner | worse than the percentile of the completed trials at the same step (variance-aware variant available) |
//! | [`AshaPruner`] | pruner | not in the top `1/η` of the trials that reached a rung |
//! | [`HyperbandPruner`] | pruner | as ASHA, within a `crc32(study, trial)`-assigned bracket |
//! | [`Patient`] | decorator | delays an inner prune until `N` non-improving reports |
//! | [`WilcoxonPruner`] | pruner | significantly worse than the incumbent under a paired signed-rank test |
//!
//! ASHA and Hyperband share a reusable rung core — the [`RungLadder`] of
//! resource levels, the [`is_promotable`] promotion rule, and the storage-free
//! [`bracket_of`] bracket assignment — which the DEHB reuses unchanged.
//!
//! # Determinism honesty
//!
//! Every real scheduler here decides from the ask-time
//! [`StudyView`] — median/percentile against the trials
//! completed by then, ASHA/Hyperband against whichever trials had filled a rung.
//! That set is **completion-order dependent under parallelism**, so a scheduled
//! study is *replayable* (its recorded history explains every prune) rather than
//! *pre-determined* (computable from the seed before it runs) — exactly the
//! standing of a history-dependent sampler.
//! Under a single worker with a fixed seed the completion order is fixed, so the
//! pruning is fully reproducible. Each scheduler restates this in its own docs.
//!
//! # Status
//!
//! The declarations are frozen; [`NopScheduler`] and the real
//! pruners above are available. The pause/fork-capable PBT family comes later.

mod asha;
mod hyperband;
mod median;
mod nop;
mod rung;
mod wrappers;

pub use asha::{AshaPruner, DEFAULT_REDUCTION_FACTOR};
pub use hyperband::HyperbandPruner;
pub use median::{Dispersion, MedianPruner};
pub use nop::NopScheduler;
pub use rung::{
    MIN_REDUCTION_FACTOR, RungLadder, RungOccupancy, RungTable, bracket_of, crc32_ieee,
    is_promotable,
};
pub use wrappers::{
    DEFAULT_ALPHA, DEFAULT_MIN_PAIRS, Patient, WilcoxonPruner, WilcoxonReport,
    wilcoxon_signed_rank, wilcoxon_worse,
};

use crate::error::Result;
use crate::id::TrialId;
use crate::space::Assignment;
use crate::storage::StateBlob;
use crate::study::StudyView;
use crate::trial::{FrozenTrial, TrialMeta};
use serde::{Deserialize, Serialize};

/// Scheduler state as the framework persists it.
///
/// See [`SamplerState`](crate::sampler::SamplerState) — same idea, different
/// [`Scope`](crate::storage::Scope).
pub type SchedulerState = StateBlob;

/// What should happen to a trial that just reported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Decision {
    /// Keep going.
    Continue,
    /// Stop now. The trial's last intermediate value becomes its objective
    /// value ([`FrozenTrial::objective_value`]).
    Prune,
    /// Suspend, keeping the checkpoint. The trial may be resumed later via
    /// [`Command::ResumeTrial`].
    ///
    /// Declared in the public model, produced by schedulers in later releases.
    Pause,
    /// Start a child of `parent` with mutated parameters — PBT's
    /// exploit-and-explore step.
    ///
    /// Declared in the public model, produced by schedulers in later releases. The executor
    /// materializes it as a new trial whose
    /// [`TrialTemplate`](crate::trial::TrialTemplate) carries the parent
    /// reference and the mutation.
    Fork {
        /// The trial to copy the checkpoint from.
        parent: TrialId,
        /// Parameters that differ from the parent's.
        mutation: Assignment,
    },
}

impl Decision {
    /// `true` if the trial should stop making progress right now.
    #[must_use]
    pub const fn stops_the_trial(&self) -> bool {
        matches!(self, Self::Prune | Self::Pause)
    }
}

/// Something a scheduler asks the study loop to do.
///
/// Kept intentionally small: a command must be something the loop could
/// honestly execute or honestly ignore. Population operations grow this enum
/// when there is a scheduler that emits them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Command {
    /// Put a paused trial back into the pool of work.
    ResumeTrial(TrialId),
}

/// Decides the fate of running trials.
///
/// Object-safe and `Send + Sync`: the study holds `Arc<dyn Scheduler>` and
/// calls it from every worker.
pub trait Scheduler: Send + Sync {
    /// Called on every intermediate report.
    ///
    /// `values` is a slice: a multi-objective study reports every objective at
    /// every step, and a scheduler is entitled to look at all of them.
    /// `step` is in the study's declared
    /// [`ResourceUnit`](crate::study::ResourceUnit).
    ///
    /// Implementations must be cheap — this runs inside the objective's inner
    /// loop — and must not block on storage beyond the view they were handed.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`](crate::error::Error::Scheduler) on failure. The
    /// study loop treats an error as "no decision", not as a trial failure.
    fn on_report(
        &self,
        study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        values: &[f64],
    ) -> Result<Decision>;

    /// Called once a trial reaches a terminal state.
    ///
    /// The place where rung tables are updated and where a promotion decides
    /// to wake a paused trial. The default does nothing.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`](crate::error::Error::Scheduler) on failure.
    fn on_trial_end(&self, study: &StudyView, trial: &FrozenTrial) -> Result<Vec<Command>> {
        let _ = (study, trial);
        Ok(Vec::new())
    }

    /// The scheduler's persistable state, if it has any.
    ///
    /// Written to [`Scope::Scheduler`](crate::storage::Scope). ASHA's rung
    /// tables live here as typed data — not as attribute-string hacks.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`](crate::error::Error::Scheduler) if the state
    /// cannot be serialized.
    fn state(&self) -> Result<Option<SchedulerState>> {
        Ok(None)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{Command, Decision, Scheduler};
    use crate::error::Result;
    use crate::id::{StudyId, TrialId};
    use crate::space::Assignment;
    use crate::study::StudyView;
    use crate::trial::TrialMeta;

    /// Proves the seam is implementable with only `on_report`.
    #[derive(Debug)]
    struct AlwaysContinue;

    impl Scheduler for AlwaysContinue {
        fn on_report(
            &self,
            _study: &StudyView,
            _trial: &TrialMeta,
            _step: u64,
            _values: &[f64],
        ) -> Result<Decision> {
            Ok(Decision::Continue)
        }
    }

    #[test]
    fn the_seam_is_object_safe_and_defaults_are_inert() {
        let scheduler: std::sync::Arc<dyn Scheduler> = std::sync::Arc::new(AlwaysContinue);
        let view = StudyView::new(StudyId::new(0), vec![], None);
        let meta = TrialMeta::new(TrialId::new(1), crate::id::TrialNumber::new(0), 0);
        assert_eq!(
            scheduler.on_report(&view, &meta, 1, &[0.5, 0.25]).unwrap(),
            Decision::Continue
        );
        assert!(
            scheduler
                .on_trial_end(
                    &view,
                    &super::FrozenTrial::new(
                        TrialId::new(1),
                        crate::id::TrialNumber::new(0),
                        StudyId::new(0),
                        0
                    )
                )
                .unwrap()
                .is_empty()
        );
        assert!(scheduler.state().unwrap().is_none());
    }

    #[test]
    fn decisions_classify_correctly_and_round_trip() {
        assert!(!Decision::Continue.stops_the_trial());
        assert!(Decision::Prune.stops_the_trial());
        assert!(Decision::Pause.stops_the_trial());

        let fork = Decision::Fork {
            parent: TrialId::new(3),
            mutation: Assignment::new(),
        };
        assert!(!fork.stops_the_trial(), "a fork does not stop the parent");

        for decision in [Decision::Continue, Decision::Prune, Decision::Pause, fork] {
            let json = serde_json::to_string(&decision).unwrap();
            assert_eq!(serde_json::from_str::<Decision>(&json).unwrap(), decision);
        }
        let command = Command::ResumeTrial(TrialId::new(9));
        let json = serde_json::to_string(&command).unwrap();
        assert_eq!(serde_json::from_str::<Command>(&json).unwrap(), command);
    }
}
