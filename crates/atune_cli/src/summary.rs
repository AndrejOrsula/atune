//! The read-only study snapshot both `atune top` and `atune report` render.
//!
//! Neither viewer touches the study loop: they open the journal through a
//! [`StudyReader`], hydrate a full [`StudySnapshot`], and reduce it to the
//! handful of numbers a human wants to see — the counts, the best trial, the
//! optimization-history curve. Keeping that reduction in one pure place
//! (the shared `from_view_parts` implementation, which needs no storage at
//! all) is what makes the rendering testable without a terminal or a temp
//! file: a test builds a known [`StudyView`], summarizes it, and both viewers
//! render exactly that summary.

use core::fmt::Write as _;

use atune::pareto::is_feasible;
use atune::space::{GrowthReason, GrowthReplay, Side, SpacePolicy};
use atune::storage::{OutboxRecord, SnapshotConsistency};
#[cfg(test)]
use atune::study::Study;
use atune::study::{Direction, StudyConfig, StudyReader, StudySnapshot, StudyView};
use atune::trial::{FrozenTrial, TrialState};

use crate::common::CliResult;

mod format;

pub(crate) use format::{format_f64, norm, objective_cell, param_point, params_inline};

/// How many trials sit in each life-cycle state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StateCounts {
    /// Trials in any state.
    pub(crate) total: usize,
    /// `Waiting` trials (created, not yet picked up).
    pub(crate) waiting: usize,
    /// `Running` trials (a worker is evaluating them).
    pub(crate) running: usize,
    /// `Paused` trials (suspended by a scheduler).
    pub(crate) paused: usize,
    /// `Complete` trials (finished successfully).
    pub(crate) complete: usize,
    /// `Pruned` trials (stopped early by a scheduler).
    pub(crate) pruned: usize,
    /// `Failed` trials (stopped by an error).
    pub(crate) failed: usize,
}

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

/// A reduced, render-ready snapshot of a study.
///
/// Built once for `atune report`, and rebuilt each refresh tick for `atune top`
/// (through [`from_reader`](StudySummary::from_reader), which reads the
/// observer's refreshed [`StudySnapshot`] — so a study being written by a
/// concurrent `atune run` simply shows its latest synced state).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StudySummary {
    /// The study name.
    pub(crate) name: String,
    /// The study seed.
    pub(crate) seed: u64,
    /// The objective directions (one, unless multi-objective).
    pub(crate) directions: Vec<Direction>,
    /// The persisted open-search policy used by policy-aware presentation
    /// findings. Synthetic summaries have an empty policy.
    pub(crate) policy: SpacePolicy,
    /// The storage epoch guarantee for this observer snapshot.
    pub(crate) consistency: SnapshotConsistency,
    /// The declared objective names, if any.
    pub(crate) metric_names: Option<Vec<String>>,
    /// What an intermediate `step` counts (the resource-unit label).
    pub(crate) resource_unit: String,
    /// Every trial, ordered by trial number.
    pub(crate) trials: Vec<FrozenTrial>,
    /// The best trial (single-objective only; `None` otherwise or if empty).
    pub(crate) best: Option<FrozenTrial>,
    /// The canonical constrained Pareto front, in deterministic trial-number
    /// order. Empty when no visible trial has a comparable objective vector.
    pub(crate) pareto_front: Vec<FrozenTrial>,
    /// The per-state trial counts.
    pub(crate) counts: StateCounts,
    /// The best-value-so-far curve, as `(trial number, best value)` in trial
    /// order — the optimization history. It is
    /// [`StudyView::incumbent_curve`](atune::study::StudyView::incumbent_curve),
    /// the one curve `atune report`, `atune top` and the GUI draw: it
    /// walks the visible trials
    /// [`StudyView::best`](atune::study::StudyView::best) ranks, so while every
    /// value is finite its last incumbent is the trial `best` names. `best` can
    /// also name an infinite value (an imported `-inf`, say) that the curve
    /// cannot plot and omits. The curve is empty for a multi-objective study.
    pub(crate) history: Vec<(u64, f64)>,
    /// The parameter names, in declaration order when a space is declared, else
    /// the sorted union of every trial's parameter names.
    pub(crate) param_order: Vec<String>,
    /// One pre-rendered line per growth decision, in decision order — the
    /// bound-movement record. Empty for a study with no
    /// open parameter. The policy map comes from the same hydrated snapshot:
    /// exact backends enumerate all persisted slots in that read, while a
    /// `BestEffort` fallback can include only configured or trial-known names.
    pub(crate) growth: Vec<String>,
    /// Terminal finalizations that have not reached the `Done` phase.
    ///
    /// These are deliberately data in a report, never work for the renderer to
    /// process. A writable study load may recover them; an observer only shows
    /// their current phase and acknowledged effect ids.
    pub(crate) pending_finalizations: Vec<OutboxRecord>,
}

impl StudySummary {
    /// Test-only compatibility seam: re-syncs a study handle and summarizes it.
    ///
    /// It calls [`Study::view`], which folds in every record appended since the
    /// last look, and hands the rest to the pure
    /// [`from_view`](StudySummary::from_view). Production read surfaces use
    /// [`from_reader`](StudySummary::from_reader) and a full hydrated snapshot.
    ///
    /// # Errors
    ///
    /// Whatever [`Study::view`] reports — a backend fault or a poisoned lock.
    #[cfg(test)]
    pub(crate) fn from_study(study: &Study) -> CliResult<Self> {
        let view = study.view()?;
        let mut summary = Self::from_view(study.config(), &view);
        summary.growth = growth_lines(study, &view, &summary.param_order)?;
        Ok(summary)
    }

    /// Refreshes and summarizes a non-recovering observer, retaining the
    /// snapshot's consistency guarantee and every non-Done finalization.
    pub(crate) fn from_reader(reader: &StudyReader) -> CliResult<Self> {
        let snapshot = reader.snapshot();
        let (best, pareto_front) = canonical_ranking(reader.config(), snapshot);
        let view = snapshot.view();
        let mut summary = Self::from_view_parts(reader.config(), view, best, pareto_front);
        summary.policy = snapshot.policies().clone();
        summary.param_order =
            param_order_with_policy(reader.config(), &summary.trials, &summary.policy);
        summary.consistency = snapshot.consistency();
        summary.growth = growth_lines_snapshot(snapshot, view, &summary.param_order)?;
        summary.pending_finalizations = snapshot.pending_finalizations().to_vec();
        Ok(summary)
    }

    /// Reduces a view to a summary — pure, no storage, no IO.
    #[cfg(test)]
    pub(crate) fn from_view(config: &StudyConfig, view: &StudyView) -> Self {
        let best = view.best().cloned();
        let pareto_front = view.pareto_front().into_iter().cloned().collect();
        Self::from_view_parts(config, view, best, pareto_front)
    }

    /// Builds the presentation fields from one view and an already-selected
    /// canonical ranking. Keeping this separate lets observers avoid reducing
    /// the raw view's winner and front before assigning the hydrated result.
    fn from_view_parts(
        config: &StudyConfig,
        view: &StudyView,
        best: Option<FrozenTrial>,
        pareto_front: Vec<FrozenTrial>,
    ) -> Self {
        let mut trials: Vec<FrozenTrial> = view.all().cloned().collect();
        trials.sort_by_key(|trial| trial.number.get());

        let counts = StateCounts::tally(trials.iter());
        let history = view
            .incumbent_curve()
            .into_iter()
            .map(|point| (point.number.get(), point.best))
            .collect();
        let param_order = param_order(config, &trials);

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
            && !self
                .pareto_front
                .iter()
                .any(|trial| trial.declared_constraints().is_some_and(is_feasible))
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
            .map(format_f64)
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
    let study = atune::id::StudyId::new(0);
    let mut view = StudyView::new(study, vec![Direction::Minimize], None);
    for (number, value, constraints) in [
        (0, 0.0, vec![5.0]),
        (1, 10.0, vec![-1.0]),
        (2, -100.0, Vec::new()),
        (3, -50.0, vec![1.0]),
    ] {
        let mut trial = FrozenTrial::new(
            atune::id::TrialId::new(number + 1),
            atune::id::TrialNumber::new(number),
            study,
            0,
        );
        trial.state = TrialState::Complete;
        trial.values = Some(vec![value]);
        trial.constraints = constraints;
        view.upsert(trial);
    }
    StudySummary::from_view(&config, &view)
}

/// Replays the growth rule and renders one line per decision — `atune top`'s
/// movement record. The replay is the same
/// [`GrowthReplay`] the ask path runs, so the viewer can never disagree with
/// the study about what moved. The policy map is already part of the hydrated
/// snapshot: exact backends enumerate every persisted slot, while a
/// `BestEffort` fallback can replay only names known from the configured space
/// or trial records.
#[cfg(test)]
fn growth_lines(study: &Study, view: &StudyView, names: &[String]) -> CliResult<Vec<String>> {
    let mut policy = SpacePolicy::new();
    for name in names {
        if let Some(open) = study.policy_for(name)? {
            policy = policy.insert(name.clone(), open)?;
        }
    }
    if policy.is_empty() {
        return Ok(Vec::new());
    }
    let mut replay = GrowthReplay::new(&policy, study.config().directions());
    replay.advance(view);
    Ok(replay
        .decisions()
        .iter()
        .map(|decision| {
            let side = match decision.side {
                Side::Low => "lower",
                Side::High => "upper",
            };
            let verdict = match decision.reason {
                GrowthReason::Crowding => format!("grew to {}", decision.live),
                GrowthReason::VetoRolledBack => format!("rolled back to {}", decision.live),
                GrowthReason::VetoFrozen => "froze (failures in the added region)".to_owned(),
                GrowthReason::LimitReached => format!("stopped at the limit, {}", decision.live),
                GrowthReason::CapReached => "stopped (expansion cap)".to_owned(),
                GrowthReason::SignBarrier => "stopped at zero".to_owned(),
                GrowthReason::NotRepresentable => "stopped (not representable)".to_owned(),
            };
            format!(
                "after {} trial(s): `{}` {side} bound {verdict}",
                decision.completed, decision.name,
            )
        })
        .collect())
}

/// The observer equivalent of [`growth_lines`]. Policy reads are immutable;
/// the observer still never assembles a sampler/scheduler or runs recovery.
fn growth_lines_snapshot(
    snapshot: &StudySnapshot,
    view: &StudyView,
    names: &[String],
) -> CliResult<Vec<String>> {
    let mut policy = SpacePolicy::new();
    for name in names {
        if let Some(open) = snapshot.policy_for(name) {
            policy = policy.insert(name.clone(), open.clone())?;
        }
    }
    if policy.is_empty() {
        return Ok(Vec::new());
    }
    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(view);
    Ok(replay
        .decisions()
        .iter()
        .map(|decision| {
            let side = match decision.side {
                Side::Low => "lower",
                Side::High => "upper",
            };
            let verdict = match decision.reason {
                GrowthReason::Crowding => format!("grew to {}", decision.live),
                GrowthReason::VetoRolledBack => format!("rolled back to {}", decision.live),
                GrowthReason::VetoFrozen => "froze (failures in the added region)".to_owned(),
                GrowthReason::LimitReached => format!("stopped at the limit, {}", decision.live),
                GrowthReason::CapReached => "stopped (expansion cap)".to_owned(),
                GrowthReason::SignBarrier => "stopped at zero".to_owned(),
                GrowthReason::NotRepresentable => "stopped (not representable)".to_owned(),
            };
            format!(
                "after {} trial(s): `{}` {side} bound {verdict}",
                decision.completed, decision.name,
            )
        })
        .collect())
}

/// Formats one pending outbox record for text/UI renderers. Effect ids are
/// stable acknowledgement keys, not operations to execute.
pub(crate) fn pending_finalization_text(record: &OutboxRecord) -> String {
    let completed = if record.completed_effects.is_empty() {
        "none".to_owned()
    } else {
        record
            .completed_effects
            .iter()
            .map(|key| key.effect_id().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "trial {} · worker {} · epoch {} · phase {:?} · completed effects: {completed}",
        record.key.trial_id().get(),
        record.key.worker().get(),
        record.key.epoch(),
        record.phase,
    )
}

/// Returns the exceptional observer state that a read surface must expose.
/// Atomic observations with no pending finalization are intentionally silent,
/// preserving the established output for the normal path.
pub(crate) fn observer_status_lines(
    consistency: SnapshotConsistency,
    pending: &[OutboxRecord],
) -> Vec<String> {
    let mut lines = Vec::new();
    if consistency == SnapshotConsistency::BestEffort {
        lines.push("snapshot consistency: BestEffort (may span concurrent writes)".to_owned());
    }
    lines.extend(
        pending
            .iter()
            .filter(|record| !record.phase.is_done())
            .map(|record| {
                format!(
                    "pending finalization: {}",
                    pending_finalization_text(record)
                )
            }),
    );
    lines
}

/// Formats exceptional observer state for a human-readable terminal stream.
pub(crate) fn observer_status_text(
    consistency: SnapshotConsistency,
    pending: &[OutboxRecord],
) -> String {
    let mut output = String::new();
    for line in observer_status_lines(consistency, pending) {
        let _ = writeln!(output, "observer: {line}");
    }
    output
}

/// Emits exceptional observer state on stderr, leaving machine-readable
/// stdout and exported files unchanged.
pub(crate) fn emit_observer_status(consistency: SnapshotConsistency, pending: &[OutboxRecord]) {
    for line in observer_status_lines(consistency, pending) {
        eprintln!("atune observer: {line}");
    }
}

/// The parameter names to show, in a stable order: the declared space's
/// declaration order when there is one, else the sorted union of every trial's
/// parameter names (so a define-by-run study still lists them deterministically).
fn param_order(config: &StudyConfig, trials: &[FrozenTrial]) -> Vec<String> {
    if let Some(space) = config.space() {
        return space.names().map(ToOwned::to_owned).collect();
    }
    let mut names: Vec<String> = trials
        .iter()
        .flat_map(|trial| trial.params.iter().map(|(name, _)| name.clone()))
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The observer's parameter names: configured declaration order first, then
/// persisted policy-only names in [`SpacePolicy::iter`] order. Exact snapshot
/// backends enumerate those policy slots; a `BestEffort` fallback can only
/// include names it already knows from the configured space or trial records.
fn param_order_with_policy(
    config: &StudyConfig,
    trials: &[FrozenTrial],
    policy: &SpacePolicy,
) -> Vec<String> {
    let mut names = param_order(config, trials);
    for (name, _) in policy.iter() {
        if !names.iter().any(|known| known == name) {
            names.push(name.to_owned());
        }
    }
    names
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "the normalization maps exact hand-computed constants"
)]
mod tests {
    use super::{StudySummary, norm};
    use atune::id::{StudyId, TrialId, TrialNumber};
    use atune::storage::{
        FinalizationIntent, OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord,
        SnapshotConsistency, TerminalOutcome,
    };
    use atune::study::{Direction, StudyConfig, StudyReader, StudyView};
    use atune::trial::{FrozenTrial, TrialState};

    const STUDY: StudyId = StudyId::new(0);

    fn trial(number: u64, state: TrialState, value: f64) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = state;
        trial.values = Some(vec![value]);
        trial
    }

    /// A minimizing study over the given trials.
    fn summarize(trials: impl IntoIterator<Item = FrozenTrial>) -> StudySummary {
        let config = StudyConfig::new("population")
            .with_seed(1)
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for trial in trials {
            view.upsert(trial);
        }
        StudySummary::from_view(&config, &view)
    }

    #[test]
    fn the_history_curve_is_drawn_over_the_population_the_best_trial_comes_from() {
        // `StudySummary::best` *is* `StudyView::best`, which ranks over
        // `visible` — `Complete` and `Pruned`. The curve has to agree, or a
        // report names one best above a chart that ends at another.
        let summary = summarize([
            trial(0, TrialState::Complete, 5.0),
            trial(1, TrialState::Pruned, 1.0),
        ]);
        let best = summary
            .best
            .as_ref()
            .and_then(FrozenTrial::single_objective_value)
            .expect("a single-objective study has a best trial");
        assert_eq!(best, 1.0, "core ranks a pruned trial into `best`");
        assert_eq!(
            summary.history.last().map(|&(_, value)| value),
            Some(best),
            "the incumbent the curve ends at is the best trial the report names"
        );
    }

    /// `report` and `top` draw the core's one curve: a trial whose value
    /// count differs from the study's adds no point, and a multi-objective
    /// study has no curve even for a one-value trial.
    #[test]
    fn the_history_curve_skips_values_of_the_wrong_arity() {
        let mut wide = trial(1, TrialState::Complete, 0.0);
        wide.values = Some(vec![-10.0, 0.0]);
        let summary = summarize([
            trial(0, TrialState::Complete, 5.0),
            wide,
            trial(2, TrialState::Complete, 4.0),
        ]);
        assert_eq!(summary.history, vec![(0, 5.0), (2, 4.0)]);

        let config = StudyConfig::new("pair")
            .with_directions([Direction::Minimize, Direction::Minimize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Minimize], None);
        view.upsert(trial(0, TrialState::Complete, 1.0));
        assert!(
            StudySummary::from_view(&config, &view).history.is_empty(),
            "a multi-objective study has no history curve"
        );
    }

    /// `best` refuses only `NaN`, so an imported `-inf` can be the best trial;
    /// the curve cannot plot it, so the report names a best its chart omits.
    #[test]
    fn an_infinite_best_is_named_but_not_plotted() {
        let summary = summarize([
            trial(0, TrialState::Complete, 1.0),
            trial(1, TrialState::Complete, f64::NEG_INFINITY),
            trial(2, TrialState::Complete, 0.5),
        ]);
        assert_eq!(
            summary.best.as_ref().map(|trial| trial.number.get()),
            Some(1)
        );
        assert_eq!(summary.history, vec![(0, 1.0), (2, 0.5)]);
    }

    /// The same case from an import: Python's `json` writes `-inf` as the bare
    /// token `-Infinity`, the importer admits it, and the observer path that
    /// `atune report` and `atune top` read ranks it best and leaves it off the
    /// curve.
    #[test]
    fn an_imported_infinite_best_is_named_but_not_plotted() {
        use atune::optuna_compat;
        use atune::storage::{MemStorage, Storage};
        use std::sync::Arc;

        const TRIAL: &str = r#"{"op_code":4,"worker_id":"w","study_id":0,"datetime_start":"2026-10-21T00:00:00.000000","state":1,"value":VALUE,"values":null,"datetime_complete":"2026-10-21T00:00:00.000000","distributions":{},"params":{},"user_attrs":{},"system_attrs":{},"intermediate_values":{}}"#;
        let mut journal = String::from(
            r#"{"op_code":0,"worker_id":"w","study_name":"imported_inf","directions":[1]}"#,
        );
        for value in ["1.0", "-Infinity", "0.5"] {
            journal.push('\n');
            journal.push_str(&TRIAL.replace("VALUE", value));
        }
        journal.push('\n');
        let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
        let report = optuna_compat::import_journal(journal.as_bytes(), storage.as_ref()).unwrap();
        assert_eq!(report.trials, 3);

        let reader = StudyReader::new(storage, STUDY).unwrap();
        let snapshot = reader.snapshot();
        let best = snapshot.view().best().expect("a best trial");
        assert_eq!(best.number.get(), 1);
        assert!(
            best.single_objective_value()
                .is_some_and(|value| value.is_infinite() && value.is_sign_negative()),
            "the imported best is -inf: {:?}",
            best.values
        );
        let summary = StudySummary::from_reader(&reader).unwrap();
        assert_eq!(
            summary.best.as_ref().map(|trial| trial.number.get()),
            Some(1)
        );
        assert_eq!(summary.history, vec![(0, 1.0), (2, 0.5)]);
    }

    #[test]
    fn constrained_fixture_keeps_attractive_infeasible_and_undeclared_trials_out() {
        let summary = super::constrained_fixture();
        assert_eq!(
            summary.best.as_ref().map(|trial| trial.number.get()),
            Some(1)
        );
        assert_eq!(
            summary.history,
            vec![(0, 0.0), (1, 10.0), (2, 10.0), (3, 10.0)]
        );
    }

    #[test]
    fn constrained_multi_objective_front_keeps_least_violating_trials_in_number_order() {
        let config = StudyConfig::new("multi-constrained")
            .with_directions([Direction::Minimize, Direction::Minimize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Minimize], None);
        let cases = [
            (0, vec![0.0, 0.0], vec![5.0]),  // attractive, badly infeasible
            (1, vec![9.0, 1.0], vec![1.0]),  // least violation, front member
            (2, vec![1.0, 9.0], vec![1.0]),  // least violation, front member
            (3, vec![2.0, 2.0], vec![2.0]),  // more violation, dominated
            (4, vec![0.0, 0.0], Vec::new()), // undeclared, dominated
        ];
        for (number, values, constraints) in cases {
            let mut trial = trial(number, TrialState::Complete, 0.0);
            trial.values = Some(values);
            trial.constraints = constraints;
            view.upsert(trial);
        }

        let summary = StudySummary::from_view(&config, &view);
        let front: Vec<_> = summary
            .pareto_front
            .iter()
            .map(|trial| trial.number.get())
            .collect();
        assert_eq!(front, [1, 2]);
        assert!(summary.pareto_front_is_least_violating());
        assert!(summary.is_on_pareto_front(1));
        assert!(summary.is_on_pareto_front(2));
        assert!(!summary.is_on_pareto_front(0));
    }

    #[test]
    fn observer_status_names_best_effort_and_pending_effects() {
        let key = OutboxKey::new(TrialId::new(1), atune::id::WorkerId::new(7), 3);
        let record = OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![1.0]),
            phase: OutboxPhase::Effects,
            intent: FinalizationIntent::default(),
            completed_effects: vec![OutboxEffectKey::new(key, 11)],
        };
        let mut done = record.clone();
        done.phase = OutboxPhase::Done;

        assert_eq!(
            super::observer_status_lines(SnapshotConsistency::BestEffort, &[record.clone(), done]),
            vec![
                "snapshot consistency: BestEffort (may span concurrent writes)".to_owned(),
                "pending finalization: trial 1 · worker 7 · epoch 3 · phase Effects · completed effects: 11"
                    .to_owned(),
            ]
        );
        assert!(
            super::observer_status_lines(SnapshotConsistency::Atomic, &[]).is_empty(),
            "the stable atomic/no-pending path emits no status"
        );
        assert_eq!(
            super::observer_status_lines(SnapshotConsistency::Atomic, &[record]),
            vec![
                "pending finalization: trial 1 · worker 7 · epoch 3 · phase Effects · completed effects: 11"
                    .to_owned(),
            ],
            "pending state remains visible even for an atomic snapshot"
        );
    }

    #[test]
    fn the_curve_leaves_the_population_filter_to_the_core() {
        // A `Failed` trial can be left holding a `values` field — the raw
        // `Storage` path writes the objective before the transition — and the
        // curve must not plot it. Nothing here tests the state, deliberately:
        // `FrozenTrial::objective_value` answers `None` for it, which is where
        // that decision belongs. The test exists so that a future edit adding a
        // hand-rolled state filter has to explain why core's is not enough.
        let summary = summarize([
            trial(0, TrialState::Complete, 5.0),
            trial(1, TrialState::Failed, -100.0),
            trial(2, TrialState::Complete, 4.0),
        ]);
        assert_eq!(
            summary.history,
            vec![(0, 5.0), (2, 4.0)],
            "the failed trial is neither plotted nor allowed to become the incumbent"
        );
    }

    #[test]
    fn a_range_whose_span_overflows_still_yields_a_finite_fraction() {
        // `Distribution::float(-f64::MAX, f64::MAX)` is a legal space: both
        // bounds are finite and nothing bounds their difference. The direct
        // quotient computes `inf / inf` at the upper endpoint and hands the
        // caller a `NaN` to plot with.
        let (lo, hi) = (-f64::MAX, f64::MAX);
        for value in [lo, -1e300, 0.0, 1e300, hi] {
            let mapped = norm(value, lo, hi);
            assert!(
                (0.0..=1.0).contains(&mapped),
                "norm({value}, {lo}, {hi}) must be a plottable fraction, got {mapped}"
            );
        }
        // Finite is not the whole requirement: centring everything would also be
        // finite, and would draw the study on one point. Both ends stay
        // reachable, and the middle stays in the middle.
        assert_eq!(norm(lo, lo, hi), 0.0);
        assert_eq!(norm(hi, lo, hi), 1.0);
        assert!((norm(0.0, lo, hi) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_small_magnitude_series_is_spread_rather_than_flattened() {
        // The degeneracy test is on the span's sign, not on an absolute epsilon
        // — a threshold on the span's *value* rather than on its significance,
        // which collapsed any small-magnitude objective (a loss around `1e-20`,
        // say) to one flat mid-height line however much it actually varied.
        assert_eq!(norm(1e-20, 1e-20, 3e-20), 0.0);
        assert_eq!(norm(3e-20, 1e-20, 3e-20), 1.0);
        // The midpoint is a binary fraction of an inexact ratio, so it lands
        // *at* the middle rather than exactly on it; what matters is that the
        // three are distinct, not that the middle one is a round number.
        assert!((norm(2e-20, 1e-20, 3e-20) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_degenerate_or_non_finite_input_is_centred_rather_than_plotted() {
        assert_eq!(norm(7.0, 7.0, 7.0), 0.5, "a zero-width range centres");
        assert_eq!(norm(7.0, 9.0, 3.0), 0.5, "so does an inverted one");
        // A non-finite `value` is centred too rather than plotted: both viewers
        // filter those upstream, and centring is the honest fallback for one
        // that slips past — a mid-height point, never a `NaN` coordinate.
        assert_eq!(norm(f64::NAN, 0.0, 1.0), 0.5);
        assert_eq!(norm(f64::INFINITY, 0.0, 1.0), 0.5);
        assert_eq!(norm(f64::NEG_INFINITY, 0.0, 1.0), 0.5);
    }

    /// `from_study` wires the movement record end to end: a study whose open
    /// bound actually grows summarizes with `growth` lines (replayed via
    /// `policy_for` + the real `GrowthReplay`), and a closed study stays
    /// empty — the wiring, not the growth rule (core owns that proof).
    #[test]
    fn from_study_replays_growth_lines() {
        use atune::space::{Assignment, Open, ParamSpec, ParamValue, SpacePolicy, SpaceSchema};
        use atune::trial::TrialTemplate;
        use std::sync::Arc;

        let schema = SpaceSchema::new([ParamSpec::new(
            "x",
            atune::space::Distribution::float(0.0, 100.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let study = atune::Study::builder()
            .policy(
                SpacePolicy::new()
                    .insert("x", Open::linear(0.0..=100.0).up())
                    .unwrap(),
            )
            .storage(Arc::new(atune::storage::MemStorage::new()))
            .create(
                StudyConfig::new("top-growth")
                    .with_seed(11)
                    .with_space(schema),
            )
            .unwrap();
        // Press the upper band with enqueued configurations the objective
        // ranks best — uniform draws alone cannot reach 50% pressure (the
        // benchmark's own `Random`-detection finding).
        for i in 0..24_i32 {
            let x = if i < 12 {
                99.0 + f64::from(i) * 0.05
            } else {
                f64::from(i)
            };
            let mut fixed = Assignment::new();
            fixed.insert("x", ParamValue::F64(x));
            study.enqueue(TrialTemplate::fixed(fixed)).unwrap();
        }
        for _ in 0..80 {
            let mut ctx = study.ask().unwrap().unwrap();
            let x = ctx.suggest_declared("x").unwrap().as_f64().unwrap();
            study.tell(ctx, (-x).into()).unwrap();
        }

        let summary = StudySummary::from_study(&study).unwrap();
        assert!(
            !summary.growth.is_empty(),
            "a grown study summarizes its movement record"
        );
        assert!(
            summary.growth[0].contains("`x` upper bound"),
            "a line names the parameter and side: {}",
            summary.growth[0]
        );

        let closed = atune::Study::builder()
            .storage(Arc::new(atune::storage::MemStorage::new()))
            .create(StudyConfig::new("top-closed").with_seed(11))
            .unwrap();
        let summary = StudySummary::from_study(&closed).unwrap();
        assert!(summary.growth.is_empty(), "a closed study records nothing");
    }

    #[test]
    fn from_reader_appends_persisted_policy_only_names_and_replays_growth() {
        use atune::space::{Assignment, Open, ParamSpec, ParamValue, SpacePolicy, SpaceSchema};
        use atune::storage::MemStorage;
        use atune::trial::TrialTemplate;
        use std::sync::Arc;

        let schema = SpaceSchema::new([ParamSpec::new(
            "configured",
            atune::space::Distribution::float(0.0, 100.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let late = Open::linear(0.0..=100.0).up();
        let storage = Arc::new(MemStorage::new());
        let study = atune::Study::builder()
            .policy(
                SpacePolicy::new()
                    .insert("late", late.clone())
                    .unwrap()
                    .insert("alpha", Open::linear(0.0..=100.0).down())
                    .unwrap(),
            )
            .storage(Arc::<MemStorage>::clone(&storage))
            .create(
                StudyConfig::new("policy-only")
                    .with_directions([Direction::Minimize])
                    .unwrap()
                    .with_space(schema),
            )
            .unwrap();

        // The policy name is absent from the configured schema but present in
        // every trial. The first four best trials press its upper band, so the
        // persisted policy must reach the replay rather than disappear at
        // `param_order` construction.
        for value in [99.5, 99.6, 99.7, 99.8]
            .into_iter()
            .chain(std::iter::repeat_n(50.0, 12))
        {
            let mut assignment = Assignment::new();
            assignment.insert("late", ParamValue::F64(value));
            study.enqueue(TrialTemplate::fixed(assignment)).unwrap();
        }
        for objective in 0..16_u64 {
            let mut ctx = study.ask().unwrap().unwrap();
            let _ = ctx.suggest_open_f64("late", late.clone()).unwrap();
            let objective = f64::from(u32::try_from(objective).unwrap());
            study.tell(ctx, objective.into()).unwrap();
        }

        let reader = StudyReader::new(storage, study.id()).unwrap();
        let summary = StudySummary::from_reader(&reader).unwrap();
        assert_eq!(summary.param_order, ["configured", "alpha", "late"]);
        assert!(summary.param_order.contains(&"alpha".to_owned()));
        assert_eq!(summary.policy.get("late"), Some(&late));
        assert!(
            summary
                .growth
                .iter()
                .any(|line| line.contains("`late` upper bound")),
            "growth must replay the persisted policy-only parameter: {:?}",
            summary.growth
        );
    }
}
