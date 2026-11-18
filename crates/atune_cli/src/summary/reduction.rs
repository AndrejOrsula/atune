use atune::space::SpacePolicy;
use atune::storage::SnapshotConsistency;
#[cfg(test)]
use atune::study::Direction;
#[cfg(test)]
use atune::study::Study;
use atune::study::{StudyConfig, StudyReader, StudySnapshot, StudyView};
use atune::trial::{FrozenTrial, TrialState};

use crate::common::CliResult;

use super::growth;
use super::study_summary::{StateCounts, StudySummary};
#[cfg(test)]
use atune::id::StudyId;
#[cfg(test)]
use atune::id::TrialId;
#[cfg(test)]
use atune::id::TrialNumber;
use atune::pareto;

impl StateCounts {
    /// Tallies the states of every trial in the view.
    fn tally<'a>(trials: impl Iterator<Item = &'a FrozenTrial>) -> Self {
        let mut counts = Self::default();
        for trial in trials {
            counts.total += 1;
            match trial.state {
                TrialState::Waiting => counts.waiting += 1,
                TrialState::Running => counts.running += 1,
                TrialState::Paused => counts.paused += 1,
                TrialState::Complete => counts.complete += 1,
                TrialState::Pruned => counts.pruned += 1,
                TrialState::Failed => counts.failed += 1,
            }
        }
        counts
    }
}

impl StudySummary {
    /// Test-only compatibility seam: re-syncs a study handle and summarizes it.
    ///
    /// It calls [`Study::view`], which folds in every record appended since the
    /// last look, and hands the rest to the pure
    /// [`new`](StudySummary::new). Production read surfaces use
    /// [`from_reader`](StudySummary::from_reader) and a full hydrated snapshot.
    ///
    /// # Errors
    ///
    /// Whatever [`Study::view`] reports — a backend fault or a poisoned lock.
    #[cfg(test)]
    pub(crate) fn from_study(study: &Study) -> CliResult<Self> {
        let view = study.view()?;
        let mut summary = Self::new(study.config(), &view);
        summary.growth = growth::growth_lines(study, &view, &summary.param_order)?;
        Ok(summary)
    }

    /// Refreshes and summarizes a non-recovering observer, retaining the
    /// snapshot's consistency guarantee and every non-Done finalization.
    pub(crate) fn from_reader(reader: &StudyReader) -> CliResult<Self> {
        let snapshot = reader.snapshot();
        let (best, pareto_front) = canonical_ranking(reader.config(), snapshot);
        let view = snapshot.view();
        let mut summary = Self::new_with_rankings(reader.config(), view, best, pareto_front);
        summary.policy = snapshot.policies().clone();
        summary.param_order =
            growth::param_order_with_policy(reader.config(), &summary.trials, &summary.policy);
        summary.consistency = snapshot.consistency();
        summary.growth = growth::growth_lines_snapshot(snapshot, view, &summary.param_order)?;
        summary.pending_finalizations = snapshot.pending_finalizations().to_vec();
        Ok(summary)
    }

    /// Reduces a view to a summary — pure, no storage, no IO.
    #[cfg(test)]
    pub(crate) fn new(config: &StudyConfig, view: &StudyView) -> Self {
        let best = view.best().cloned();
        let pareto_front: Vec<FrozenTrial> = view.pareto_front().into_iter().cloned().collect();
        Self::new_with_rankings(config, view, best, pareto_front)
    }

    /// Builds the presentation fields from one view and an already-selected
    /// canonical ranking. Keeping this separate lets observers avoid reducing
    /// the raw view's winner and front before assigning the hydrated result.
    fn new_with_rankings(
        config: &StudyConfig,
        view: &StudyView,
        best: Option<FrozenTrial>,
        pareto_front: Vec<FrozenTrial>,
    ) -> Self {
        let mut trials: Vec<FrozenTrial> = view.all().cloned().collect();
        trials.sort_by_key(|trial| trial.number.get());

        let counts = StateCounts::tally(trials.iter());
        let history: Vec<(u64, f64)> = view
            .incumbent_curve()
            .into_iter()
            .map(|point| (point.number.get(), point.best))
            .collect();
        let param_order = growth::param_order(config, &trials);

        Self {
            name: config.name().to_owned(),
            seed: config.seed(),
            directions: config.directions().to_vec(),
            policy: SpacePolicy::new(),
            // A pure view has no backend to report; preserve the historical
            // rendering contract and treat synthetic summaries as atomic.
            consistency: SnapshotConsistency::Atomic,
            metric_names: config.metric_names().map(<[String]>::to_vec),
            resource_unit: config.resource_unit().label().to_owned(),
            trials,
            best,
            pareto_front,
            counts,
            history,
            param_order,
            growth: Vec::new(),
            pending_finalizations: Vec::new(),
        }
    }

    /// `true` if the study has more than one objective.
    pub(crate) fn is_multi_objective(&self) -> bool {
        self.directions.len() > 1
    }

    /// `true` when the canonical front is the least-violating set because the
    /// hydrated population declares constraints but contains no feasible
    /// candidate. An unconstrained population is not described as infeasible.
    pub(crate) fn pareto_front_is_least_violating(&self) -> bool {
        self.trials
            .iter()
            .any(|trial| trial.declared_constraints().is_some())
            && !self.pareto_front.iter().any(|trial| {
                trial
                    .declared_constraints()
                    .is_some_and(pareto::is_feasible)
            })
    }

    /// Whether a trial number belongs to the canonical front. Trial numbers
    /// are unique within a study and the front is already in number order.
    pub(crate) fn is_on_pareto_front(&self, number: u64) -> bool {
        self.pareto_front
            .binary_search_by_key(&number, |trial| trial.number.get())
            .is_ok()
    }

    /// A human label for the study's direction(s), e.g. `maximize` or
    /// `minimize, maximize`.
    pub(crate) fn direction_label(&self) -> String {
        self.directions
            .iter()
            .map(|direction| direction.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The best trial's objective, formatted for display (single-objective).
    ///
    /// `None` when there is no best trial (empty, all-failed, or
    /// multi-objective — a Pareto front has no single best).
    pub(crate) fn best_objective_text(&self) -> Option<String> {
        self.best
            .as_ref()
            .and_then(FrozenTrial::single_objective_value)
            .map(super::format::format_f64)
    }
}

/// Selects the canonical ranking from one hydrated snapshot.
///
/// [`StudySnapshot::pareto_front`] already returns trial-number order. For a
/// single objective, its first member is exactly the same deterministic winner
/// that the raw `StudyView` convenience method would select; for multiple
/// objectives there is deliberately no scalar winner. The front is computed
/// once and reused by every caller, so observers do not perform a raw ranking
/// before replacing it with the hydrated one.
pub(crate) fn canonical_ranking(
    config: &StudyConfig,
    snapshot: &StudySnapshot,
) -> (Option<FrozenTrial>, Vec<FrozenTrial>) {
    let pareto_front: Vec<FrozenTrial> = snapshot.pareto_front().into_iter().cloned().collect();
    let best = (config.directions().len() == 1)
        .then(|| pareto_front.first().cloned())
        .flatten();
    (best, pareto_front)
}

/// A deterministic constrained population shared by the presentation tests.
/// Trial `#0` has the most attractive objective but violates its constraint;
/// trial `#2` is even more attractive while undeclared. The feasible trial
/// `#1` must remain the winner and the incumbent in every later history point.
#[cfg(test)]
pub(crate) fn constrained_fixture() -> StudySummary {
    let config = StudyConfig::new("constrained-fixture")
        .with_seed(17)
        .with_directions([Direction::Minimize])
        .expect("one direction is valid");
    let study = StudyId::new(0);
    let mut view = StudyView::new(study, vec![Direction::Minimize], None);
    for (number, value, constraints) in [
        (0, 0.0, vec![5.0]),
        (1, 10.0, vec![-1.0]),
        (2, -100.0, Vec::new()),
        (3, -50.0, vec![1.0]),
    ] {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), study, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![value]);
        trial.constraints = constraints;
        view.upsert(trial);
    }
    StudySummary::new(&config, &view)
}
