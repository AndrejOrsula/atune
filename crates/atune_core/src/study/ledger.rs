//! The resource ledger — what each trial of a population trained, inherited,
//! and was evaluated with.
//!
//! [`Study::resource_ledger`](crate::study::Study::resource_ledger) reads one
//! hydrated snapshot and reports per trial, in the study's
//! [`ResourceUnit`]: the fidelity charged to it (the rule the budget gate
//! applies, so the ledger total is exactly what the gate has charged), the
//! resource its lineage represents, and its training age since initialization
//! or the last restart, plus a replicate count for each stored evaluation
//! stage.

use super::estimate::{Evaluation, TrialEstimates};
use super::lineage::ForkOrigin;
use super::{ResourceUnit, StudyView};
use crate::id::{TrialId, TrialNumber};
use crate::scheduler::RestartMode;
use crate::seed_protocol::ReplicateFan;
use crate::trial::{FrozenTrial, Intermediate, TrialState};
use std::collections::BTreeMap;

/// A study's resource ledger ([`Study::resource_ledger`](crate::study::Study::resource_ledger)).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ResourceLedger {
    /// The unit every amount is in.
    pub unit: ResourceUnit,
    /// The study's total charge: the sum of every entry's
    /// [`trained`](LedgerEntry::trained), equal to what the fidelity budget
    /// has consumed.
    pub total: u64,
    /// One entry per trial, in trial-number order.
    pub trials: Vec<LedgerEntry>,
}

/// One trial's line of a [`ResourceLedger`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LedgerEntry {
    /// Storage-global identity.
    pub trial: TrialId,
    /// Per-study number.
    pub number: TrialNumber,
    /// The trial's lifecycle state: pruned, failed, and replaced members are
    /// charged like any other.
    pub state: TrialState,
    /// The resource this trial trained itself and is charged for: its highest
    /// reported step less the step of the checkpoint it started from (`0`
    /// for a root, a fresh restart, a child that started without a
    /// checkpoint, or a trial without an `atune.lineage` record).
    pub trained: u64,
    /// The resource its lineage represents: its highest reported step, which
    /// is where its [`Recipe`](crate::study::Recipe) ends (`0` before it
    /// reports).
    pub lineage: u64,
    /// The resource trained since initialization or the last restart: the
    /// lineage resource less the step of the most recent shrink-and-perturb
    /// restart along its inherited checkpoints, if any.
    pub age: u64,
    /// Each stored evaluation stage with its replicate count, configuration
    /// first.
    pub evaluations: Vec<LedgerEvaluation>,
}

/// The evaluation stage a [`LedgerEvaluation`] counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum EvaluationStage {
    /// The held-out configuration re-evaluation: the fan's test replicates
    /// ([`Study::reevaluate`](crate::study::Study::reevaluate)).
    Configuration,
    /// A final-stage estimand's stored replicates.
    Estimate(Evaluation),
}

impl EvaluationStage {
    /// The stage's stable name: `"configuration"`, `"checkpoint"`, or
    /// `"recipe"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Configuration => "configuration",
            Self::Estimate(evaluation) => evaluation.name(),
        }
    }
}

/// One stored evaluation stage of a [`LedgerEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct LedgerEvaluation {
    /// Which stage.
    pub stage: EvaluationStage,
    /// How many replicates it stored.
    pub replicates: usize,
}

/// A trial's fidelity charge base: the step of the checkpoint it started from,
/// `0` without one or without an `atune.lineage` record.
pub(in crate::study) fn charge_base(origin: Option<&ForkOrigin>) -> u64 {
    origin.and_then(|origin| origin.fork_step).unwrap_or(0)
}

/// The fidelity charged to `trial` over `base`: its highest reported step less
/// the base, saturating, `0` before it reports.
pub(in crate::study) fn trained(trial: &FrozenTrial, base: u64) -> u64 {
    highest_step(trial).map_or(0, |highest| highest.saturating_sub(base))
}

fn highest_step(trial: &FrozenTrial) -> Option<u64> {
    trial
        .intermediates
        .iter()
        .map(|Intermediate { step, .. }| *step)
        .max()
}

/// The step training age counts from: the fork step of the most recent
/// shrink-and-perturb restart along `trial`'s inherited checkpoints, or `0`
/// when the chain reaches its start (a root, a fresh restart, a child that
/// started without a checkpoint, or a trial without a record) first.
fn age_base(trial: TrialId, origins: &BTreeMap<TrialId, ForkOrigin>) -> u64 {
    let mut current = trial;
    // A chain can be no longer than the number of records; a corrupt cycle
    // ends the walk rather than looping.
    for _ in 0..=origins.len() {
        let Some(origin) = origins.get(&current) else {
            return 0;
        };
        let Some(fork_step) = origin.fork_step else {
            return 0;
        };
        if let Some(restart) = origin.restart
            && matches!(restart.mode, RestartMode::ShrinkPerturb { .. })
        {
            return fork_step;
        }
        current = origin.parent;
    }
    0
}

/// Builds the ledger of `view` from its trials' lineage records, fans and
/// estimate records.
pub(in crate::study) fn build_ledger(
    view: &StudyView,
    unit: &ResourceUnit,
    origins: &BTreeMap<TrialId, ForkOrigin>,
    fans: &BTreeMap<TrialId, ReplicateFan>,
    estimates: &BTreeMap<TrialId, TrialEstimates>,
) -> ResourceLedger {
    let trials: Vec<LedgerEntry> =
        view.all()
            .map(|trial| {
                let lineage = highest_step(trial).unwrap_or(0);
                let mut evaluations = Vec::new();
                if let Some(fan) = fans.get(&trial.id)
                    && !fan.test.is_empty()
                {
                    evaluations.push(LedgerEvaluation {
                        stage: EvaluationStage::Configuration,
                        replicates: fan.test.len(),
                    });
                }
                if let Some(stored) = estimates.get(&trial.id) {
                    evaluations.extend(stored.records().map(|(evaluation, record)| {
                        LedgerEvaluation {
                            stage: EvaluationStage::Estimate(evaluation),
                            replicates: record.replicates.len(),
                        }
                    }));
                }
                LedgerEntry {
                    trial: trial.id,
                    number: trial.number,
                    state: trial.state,
                    trained: trained(trial, charge_base(origins.get(&trial.id))),
                    lineage,
                    age: lineage.saturating_sub(age_base(trial.id, origins)),
                    evaluations,
                }
            })
            .collect();
    let total = trials
        .iter()
        .map(|entry| entry.trained)
        .fold(0_u64, u64::saturating_add);
    ResourceLedger {
        unit: unit.clone(),
        total,
        trials,
    }
}

#[cfg(test)]
mod tests {
    use super::{EvaluationStage, LedgerEvaluation};
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::scheduler::RestartMode;
    use crate::seed_protocol::{ReplicateFan, ReplicateResult};
    use crate::study::estimate::{EstimateRecord, EstimateSource, Evaluation, TrialEstimates};
    use crate::study::lineage::{ForkOrigin, Restart};
    use crate::study::{Direction, ResourceUnit, StudyView, handle};
    use crate::trial::{FrozenTrial, Intermediate, TrialState};
    use std::collections::BTreeMap;

    const fn id(number: u64) -> TrialId {
        TrialId::new(number + 1)
    }

    /// A root (0) continued past its fork; a plain fork at 8 (1); a failed
    /// fork at 8 (2); a pruned shrink-and-perturb restart of the fork at 12
    /// (3); a plain fork of that restart at 14 (4); a fresh restart (5); a
    /// running trial that never reported (6).
    fn population() -> (StudyView, BTreeMap<TrialId, ForkOrigin>) {
        let mut view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
        let mut add = |number: u64, state: TrialState, steps: &[u64]| {
            let mut trial =
                FrozenTrial::new(id(number), TrialNumber::new(number), StudyId::new(1), 0);
            trial.state = state;
            trial.intermediates = steps
                .iter()
                .map(|step| Intermediate {
                    step: *step,
                    values: vec![1.0],
                })
                .collect();
            view.upsert(trial);
        };
        add(0, TrialState::Complete, &[4, 8, 16]);
        add(1, TrialState::Complete, &[12]);
        add(2, TrialState::Failed, &[10]);
        add(3, TrialState::Pruned, &[14]);
        add(4, TrialState::Complete, &[20]);
        add(5, TrialState::Complete, &[6]);
        add(6, TrialState::Running, &[]);
        let shrink = RestartMode::try_new_with_shrink_perturb(0.5, 0.1).unwrap();
        let origins = BTreeMap::from([
            (id(1), ForkOrigin::new(id(0), Some(8), None)),
            (id(2), ForkOrigin::new(id(0), Some(8), None)),
            (
                id(3),
                ForkOrigin::new(id(1), Some(12), Some(Restart::new(shrink, 3))),
            ),
            (id(4), ForkOrigin::new(id(3), Some(14), None)),
            (
                id(5),
                ForkOrigin::new(id(0), None, Some(Restart::new(RestartMode::Fresh, 5))),
            ),
        ]);
        (view, origins)
    }

    /// Trained subtracts the fork base, lineage is the highest step, and age
    /// restarts at the most recent shrink-and-perturb restart; the total is
    /// the charge.
    #[test]
    fn the_ledger_charges_inherits_and_ages_each_trial() {
        let (view, origins) = population();
        let ledger = super::build_ledger(
            &view,
            &ResourceUnit::Episodes,
            &origins,
            &BTreeMap::new(),
            &BTreeMap::new(),
        );
        assert_eq!(ledger.unit, ResourceUnit::Episodes);
        let rows: Vec<_> = ledger
            .trials
            .iter()
            .map(|entry| (entry.number.get(), entry.trained, entry.lineage, entry.age))
            .collect();
        assert_eq!(
            rows,
            [
                (0, 16, 16, 16),
                (1, 4, 12, 12),
                (2, 2, 10, 10),
                (3, 2, 14, 2),
                (4, 6, 20, 8),
                (5, 6, 6, 6),
                (6, 0, 0, 0),
            ]
        );
        assert_eq!(ledger.trials[2].state, TrialState::Failed);
        assert_eq!(ledger.trials[3].state, TrialState::Pruned);
        let charged = handle::fidelity_used(&view, |trial| super::charge_base(origins.get(&trial)));
        assert_eq!(ledger.total, charged);
        assert_eq!(ledger.total, 16 + 4 + 2 + 2 + 6 + 6);
    }

    /// The fan's test replicates are the configuration stage and each stored
    /// estimand is its own stage; a trial without any lists none.
    #[test]
    fn the_ledger_counts_each_stored_evaluation_stage() {
        let (view, origins) = population();
        let mut fan = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 1, vec![1.0])]);
        fan.test = vec![
            ReplicateResult::new(0, 2, vec![1.0]),
            ReplicateResult::new(1, 3, vec![1.0]),
        ];
        let tune_only = ReplicateFan::new_with_tune(vec![ReplicateResult::new(0, 1, vec![1.0])]);
        let fans = BTreeMap::from([(id(0), fan), (id(1), tune_only)]);
        let mut estimates = TrialEstimates::default();
        estimates.set(
            Evaluation::Recipe,
            EstimateRecord::new(
                EstimateSource::Recipe { json: "{}".into() },
                vec![ReplicateResult::new(0, 2, vec![1.0])],
            ),
        );
        let estimates = BTreeMap::from([(id(0), estimates)]);
        let ledger = super::build_ledger(&view, &ResourceUnit::Steps, &origins, &fans, &estimates);
        assert_eq!(
            ledger.trials[0].evaluations,
            [
                LedgerEvaluation {
                    stage: EvaluationStage::Configuration,
                    replicates: 2,
                },
                LedgerEvaluation {
                    stage: EvaluationStage::Estimate(Evaluation::Recipe),
                    replicates: 1,
                },
            ]
        );
        assert!(
            ledger.trials[1].evaluations.is_empty(),
            "tune replicates are training, not an evaluation stage"
        );
        assert_eq!(EvaluationStage::Configuration.name(), "configuration");
    }
}
