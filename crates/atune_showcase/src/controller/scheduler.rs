//! Scheduler choices exposed by the showcase and their constructors.

use std::sync::Arc;

use atune::scheduler::{
    AshaPruner, FreezeThaw, HyperbandPruner, MedianPruner, Patient, Pb2, Pbt, Scheduler,
    WilcoxonPruner,
};

use crate::training::STEPS;

/// How many steps apart PBT, PB2 and freeze-thaw decide.
pub const POPULATION_INTERVAL: u64 = 3;

/// The reduction factor of the ASHA, Hyperband and DEHB ladders (`1, 3, 9`).
pub const REDUCTION_FACTOR: u32 = 3;

/// A scheduler (pruner or population scheduler) the demo can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SchedulerChoice {
    /// No scheduler: every trial is one exact evaluation.
    None,
    /// Median stopping.
    Median,
    /// Asynchronous successive halving over `1, 3, 9`.
    Asha,
    /// Asynchronous Hyperband over `1, 3, 9`.
    Hyperband,
    /// Paired Wilcoxon signed-rank pruning against the incumbent.
    Wilcoxon,
    /// Median, honored only once a trial stops improving.
    Patient,
    /// Population-based training.
    Pbt,
    /// Population-based bandits.
    Pb2,
    /// Freeze-thaw: pause, extrapolate, resume.
    FreezeThaw,
}

impl SchedulerChoice {
    /// Every choice, in display order.
    pub const ALL: [Self; 9] = [
        Self::None,
        Self::Median,
        Self::Asha,
        Self::Hyperband,
        Self::Wilcoxon,
        Self::Patient,
        Self::Pbt,
        Self::Pb2,
        Self::FreezeThaw,
    ];

    /// The stable identifier used in URLs and form values.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Median => "median",
            Self::Asha => "asha",
            Self::Hyperband => "hyperband",
            Self::Wilcoxon => "wilcoxon",
            Self::Patient => "patient",
            Self::Pbt => "pbt",
            Self::Pb2 => "pb2",
            Self::FreezeThaw => "freeze-thaw",
        }
    }

    /// The display name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Median => "Median",
            Self::Asha => "ASHA",
            Self::Hyperband => "Hyperband",
            Self::Wilcoxon => "Wilcoxon",
            Self::Patient => "Patient (Median)",
            Self::Pbt => "PBT",
            Self::Pb2 => "PB2",
            Self::FreezeThaw => "Freeze-thaw",
        }
    }

    /// One factual sentence on what the scheduler decides.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::None => "No scheduler: no trial is stopped early, forked, or paused.",
            Self::Median => {
                "Median prunes a trial whose loss at a step is above the median of the losses that completed trials reported at that step, once 5 trials have completed."
            }
            Self::Asha => {
                "ASHA keeps the best third of the trials that reach step 1 or 3 and prunes the rest (rungs 1, 3 and 9)."
            }
            Self::Hyperband => {
                "Hyperband spreads trials over ASHA brackets that start at different rungs of the same 1, 3, 9 ladder, so some trials are never stopped early."
            }
            Self::Wilcoxon => {
                "Wilcoxon pairs a trial's reports step by step with the best completed trial's and prunes it when a signed-rank test finds it significantly worse."
            }
            Self::Patient => {
                "Patient wraps Median and honors a prune only after a report that did not improve the trial's own best."
            }
            Self::Pbt => {
                "PBT ranks trials every 3 steps; one in the bottom fifth forks a top-fifth trial, scaling its x and y by 0.8 or 1.2, and trains on from that trial's checkpoint."
            }
            Self::Pb2 => {
                "PB2 forks like PBT, but chooses the new x and y with a time-varying Gaussian-process bandit instead of a random scaling."
            }
            Self::FreezeThaw => {
                "Freeze-thaw pauses trials every 3 steps, extrapolates their curves, and resumes the most promising when a slot frees up; trials still paused when the budget runs out stay paused."
            }
        }
    }

    /// Parses a [`Self::slug`].
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|choice| choice.slug() == slug)
    }

    pub(super) fn build(self) -> atune::Result<Option<Arc<dyn Scheduler>>> {
        match self {
            Self::None => Ok(None),
            Self::Median => Ok(Some(Arc::new(MedianPruner::new()))),
            Self::Asha => Ok(Some(Arc::new(AshaPruner::try_new(
                1,
                STEPS,
                REDUCTION_FACTOR,
            )?))),
            Self::Hyperband => Ok(Some(Arc::new(HyperbandPruner::try_new(
                1,
                STEPS,
                REDUCTION_FACTOR,
            )?))),
            Self::Wilcoxon => Ok(Some(Arc::new(WilcoxonPruner::new()))),
            Self::Patient => Ok(Some(Arc::new(Patient::new(
                1,
                Arc::new(MedianPruner::new()),
            )))),
            Self::Pbt => Ok(Some(Arc::new(Pbt::try_new(POPULATION_INTERVAL)?))),
            Self::Pb2 => Ok(Some(Arc::new(Pb2::try_new(POPULATION_INTERVAL)?))),
            Self::FreezeThaw => Ok(Some(Arc::new(FreezeThaw::try_new(POPULATION_INTERVAL)?))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SchedulerChoice;

    #[test]
    fn every_choice_builds_with_only_none_unscheduled() {
        for choice in SchedulerChoice::ALL {
            let scheduler = choice
                .build()
                .unwrap_or_else(|error| panic!("{choice:?} failed to build: {error}"));
            assert_eq!(scheduler.is_none(), choice == SchedulerChoice::None);
        }
    }
}
