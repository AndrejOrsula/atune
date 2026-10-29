use crate::cartpole;

/// How one transaction ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialOutcome {
    /// Told complete with its value.
    Complete,
    /// Pruned by the scheduler after reporting `step`.
    Pruned {
        /// The last step reported.
        step: u64,
    },
    /// Paused by the scheduler after reporting `step`; `ask` may resume it.
    Paused {
        /// The last step reported.
        step: u64,
    },
}

/// Where one transaction's trial came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialOrigin {
    /// A new trial the sampler proposed.
    Fresh,
    /// A PBT or PB2 child of trial `parent`, continuing from its checkpoint.
    Fork {
        /// The parent's trial number.
        parent: u64,
    },
    /// A paused trial woken from its own checkpoint.
    Resume,
}

/// One transaction as the demo shows it: a trial run, or a paused trial's
/// resumed remainder.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialRecord {
    /// The per-study trial number (from 0).
    pub number: u64,
    /// The per-trial sampler seed derived from the study seed and number.
    pub sampler_seed: u64,
    /// Parameter values, in [`crate::problem::Problem::bounds`] order.
    pub params: Vec<f64>,
    /// The objective value: the told value of a completed trial, else its last
    /// report.
    pub value: f64,
    /// CARBS's declared cost, the second objective.
    pub cost: Option<f64>,
    /// The lowest completed value up to and including this transaction.
    pub best_so_far: Option<f64>,
    /// How the transaction ended.
    pub outcome: TrialOutcome,
    /// Where its trial came from.
    pub origin: TrialOrigin,
    /// For cart-pole, the trained policy's weights when the transaction
    /// ended.
    pub policy: Option<[f64; cartpole::WEIGHTS]>,
}

impl TrialRecord {
    /// The outcome as the trial table words it.
    #[must_use]
    pub fn outcome_text(&self) -> String {
        let ended = match self.outcome {
            TrialOutcome::Complete => "complete".to_owned(),
            TrialOutcome::Pruned { step } => format!("pruned at step {step}"),
            TrialOutcome::Paused { step } => format!("paused at step {step}"),
        };
        match self.origin {
            TrialOrigin::Fresh => ended,
            TrialOrigin::Fork { parent } => format!("fork of {parent}, {ended}"),
            TrialOrigin::Resume => format!("resumed, {ended}"),
        }
    }
}
