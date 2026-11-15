//! The read-only study snapshot both `atune top` and `atune report` render.
//!
//! Neither viewer touches the study loop: they open the journal through a
//! [`atune::study::StudyReader`], hydrate a full
//! [`atune::study::StudySnapshot`], and reduce it to the handful of numbers a
//! human wants to see — the counts, the best trial, the
//! optimization-history curve. Keeping that reduction in one pure place
//! (the shared `new_with_rankings` implementation, which needs no storage at
//! all) is what makes the rendering testable without a terminal or a temp
//! file: a test builds a known [`atune::study::StudyView`], summarizes it, and
//! both viewers render exactly that summary.

mod format;
mod growth;
mod observer;
mod reduction;
mod study_summary;

pub(crate) use format::{
    format_f64, no_best_reason, norm, objective_cell, param_point, params_inline,
};
#[cfg(test)]
pub(crate) use observer::observer_status_lines;
pub(crate) use observer::{emit_observer_status, observer_status_text, pending_finalization_text};
pub(crate) use reduction::canonical_ranking;
#[cfg(test)]
pub(crate) use reduction::constrained_fixture;
pub(crate) use study_summary::StudySummary;

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "the normalization maps exact hand-computed constants"
)]
mod tests {
    use super::StudySummary;
    use atune::id::{StudyId, TrialId, TrialNumber, WorkerId};
    use atune::space::Distribution;
    use atune::storage::{
        FinalizationIntent, MemStorage, OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord,
        SnapshotConsistency, TerminalOutcome,
    };
    use atune::study::{Direction, StudyConfig, StudyReader, StudyView};
    use atune::trial::{FrozenTrial, TrialState};
    use std::iter;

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
        StudySummary::new(&config, &view)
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
            StudySummary::new(&config, &view).history.is_empty(),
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

        let reader = StudyReader::try_new(storage, STUDY).unwrap();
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

        let summary = StudySummary::new(&config, &view);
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
        let key = OutboxKey::new(TrialId::new(1), WorkerId::new(7), 3);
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
        // `Distribution::try_new_with_float(-f64::MAX, f64::MAX)` is a legal space: both
        // bounds are finite and nothing bounds their difference. The direct
        // quotient computes `inf / inf` at the upper endpoint and hands the
        // caller a `NaN` to plot with.
        let (lo, hi) = (-f64::MAX, f64::MAX);
        for value in [lo, -1e300, 0.0, 1e300, hi] {
            let mapped = super::norm(value, lo, hi);
            assert!(
                (0.0..=1.0).contains(&mapped),
                "norm({value}, {lo}, {hi}) must be a plottable fraction, got {mapped}"
            );
        }
        // Finite is not the whole requirement: centring everything would also be
        // finite, and would draw the study on one point. Both ends stay
        // reachable, and the middle stays in the middle.
        assert_eq!(super::norm(lo, lo, hi), 0.0);
        assert_eq!(super::norm(hi, lo, hi), 1.0);
        assert!((super::norm(0.0, lo, hi) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_small_magnitude_series_is_spread_rather_than_flattened() {
        // The degeneracy test is on the span's sign, not on an absolute epsilon
        // — a threshold on the span's *value* rather than on its significance,
        // which collapsed any small-magnitude objective (a loss around `1e-20`,
        // say) to one flat mid-height line however much it actually varied.
        assert_eq!(super::norm(1e-20, 1e-20, 3e-20), 0.0);
        assert_eq!(super::norm(3e-20, 1e-20, 3e-20), 1.0);
        // The midpoint is a binary fraction of an inexact ratio, so it lands
        // *at* the middle rather than exactly on it; what matters is that the
        // three are distinct, not that the middle one is a round number.
        assert!((super::norm(2e-20, 1e-20, 3e-20) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_degenerate_or_non_finite_input_is_centred_rather_than_plotted() {
        assert_eq!(
            super::norm(7.0, 7.0, 7.0),
            0.5,
            "a zero-width range centres"
        );
        assert_eq!(super::norm(7.0, 9.0, 3.0), 0.5, "so does an inverted one");
        // A non-finite `value` is centred too rather than plotted: both viewers
        // filter those upstream, and centring is the honest fallback for one
        // that slips past — a mid-height point, never a `NaN` coordinate.
        assert_eq!(super::norm(f64::NAN, 0.0, 1.0), 0.5);
        assert_eq!(super::norm(f64::INFINITY, 0.0, 1.0), 0.5);
        assert_eq!(super::norm(f64::NEG_INFINITY, 0.0, 1.0), 0.5);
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

        let schema = SpaceSchema::try_new([ParamSpec::try_new(
            "x",
            Distribution::try_new_with_float(0.0, 100.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let study = atune::Study::builder()
            .policy(
                SpacePolicy::new()
                    .insert("x", Open::new_with_linear(0.0..=100.0).up())
                    .unwrap(),
            )
            .storage(Arc::new(MemStorage::new()))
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
            study
                .enqueue(TrialTemplate::new_with_fixed_params(fixed))
                .unwrap();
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
            .storage(Arc::new(MemStorage::new()))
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

        let schema = SpaceSchema::try_new([ParamSpec::try_new(
            "configured",
            Distribution::try_new_with_float(0.0, 100.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let late = Open::new_with_linear(0.0..=100.0).up();
        let storage = Arc::new(MemStorage::new());
        let study = atune::Study::builder()
            .policy(
                SpacePolicy::new()
                    .insert("late", late.clone())
                    .unwrap()
                    .insert("alpha", Open::new_with_linear(0.0..=100.0).down())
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
            .chain(iter::repeat_n(50.0, 12))
        {
            let mut assignment = Assignment::new();
            assignment.insert("late", ParamValue::F64(value));
            study
                .enqueue(TrialTemplate::new_with_fixed_params(assignment))
                .unwrap();
        }
        for objective in 0..16_u64 {
            let mut ctx = study.ask().unwrap().unwrap();
            let _ = ctx.suggest_open_f64("late", late.clone()).unwrap();
            let objective = f64::from(u32::try_from(objective).unwrap());
            study.tell(ctx, objective.into()).unwrap();
        }

        let reader = StudyReader::try_new(storage, study.id()).unwrap();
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
