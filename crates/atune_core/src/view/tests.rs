use super::StudyView;
use crate::direction::Direction;
use crate::error::Error;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::space::{ParamValue, SpaceSchema};
use crate::storage::Cursor;
use crate::trial::{FrozenTrial, Intermediate, TrialDelta, TrialState};
use std::collections::BTreeMap;
use std::ptr;

const STUDY: StudyId = StudyId::new(1);

fn empty_view(directions: Vec<Direction>) -> StudyView {
    StudyView::new(STUDY, directions, None)
}

fn trial(number: u64, state: TrialState, value: Option<f64>) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(1000 + number),
        TrialNumber::new(number),
        STUDY,
        0,
    );
    trial.state = state;
    trial.values = value.map(|v| vec![v]);
    trial
}

fn populated() -> StudyView {
    let mut view = empty_view(vec![Direction::Minimize]);
    // Inserted out of order on purpose: iteration must not follow it.
    view.upsert(trial(3, TrialState::Failed, None));
    view.upsert(trial(1, TrialState::Complete, Some(0.5)));
    view.upsert(trial(0, TrialState::Complete, Some(1.5)));
    view.upsert(trial(2, TrialState::Running, None));
    let mut pruned = trial(4, TrialState::Pruned, None);
    pruned.intermediates.push(Intermediate {
        step: 1,
        values: vec![0.25],
    });
    view.upsert(pruned);
    view.upsert(trial(5, TrialState::Paused, None));
    view
}

#[test]
fn cloned_view_shares_finished_records_and_updates_are_isolated() {
    let mut view = populated();
    let snapshot = view.clone();
    let finished = TrialNumber::new(0);
    assert!(ptr::eq(
        view.get(finished).unwrap(),
        snapshot.get(finished).unwrap()
    ));
    view.upsert(trial(6, TrialState::Running, None));
    view.upsert(trial(2, TrialState::Complete, Some(0.1)));
    assert!(ptr::eq(
        view.get(finished).unwrap(),
        snapshot.get(finished).unwrap()
    ));
    assert!(snapshot.get(TrialNumber::new(6)).is_none());
    assert_eq!(
        snapshot.get(TrialNumber::new(2)).unwrap().state,
        TrialState::Running
    );
}

#[test]
fn persistent_trials_preserve_the_legacy_serde_map() {
    #[derive(serde::Serialize)]
    struct LegacyView<'study_data> {
        study: StudyId,
        directions: &'study_data [Direction],
        space: Option<&'study_data SpaceSchema>,
        trials: BTreeMap<TrialNumber, &'study_data FrozenTrial>,
        cursor: Cursor,
    }
    let mut view = populated();
    view.upsert(trial(u64::MAX - 1000, TrialState::Complete, Some(2.0)));
    let legacy = LegacyView {
        study: view.study(),
        directions: view.directions(),
        space: view.space(),
        trials: view.all().map(|trial| (trial.number, trial)).collect(),
        cursor: view.cursor(),
    };
    let encoded = serde_json::to_string(&view).unwrap();
    assert_eq!(encoded, serde_json::to_string(&legacy).unwrap());
    let decoded: StudyView = serde_json::from_str(&encoded).unwrap();
    assert_eq!(view, decoded);
    assert_eq!(
        view.intersection_space().unwrap(),
        decoded.intersection_space().unwrap()
    );
}

#[test]
fn cached_parameter_names_include_all_states_and_remove_replaced_names() {
    let mut view = populated();
    for (number, state) in [
        (0, TrialState::Complete),
        (1, TrialState::Failed),
        (2, TrialState::Running),
        (3, TrialState::Paused),
        (4, TrialState::Pruned),
    ] {
        let mut record = trial(number, state, None);
        record
            .params
            .insert(format!("p{number}"), ParamValue::Bool(true));
        view.upsert(record);
    }
    let snapshot = view.clone();
    view.upsert(trial(1, TrialState::Failed, None));
    view.upsert(trial(0, TrialState::Running, None));
    assert_eq!(
        view.parameter_names().collect::<Vec<_>>(),
        ["p2", "p3", "p4"]
    );
    assert_eq!(
        snapshot.parameter_names().collect::<Vec<_>>(),
        ["p0", "p1", "p2", "p3", "p4"]
    );
    let decoded: StudyView = serde_json::from_str(&serde_json::to_string(&view).unwrap()).unwrap();
    assert_eq!(
        view.parameter_names().collect::<Vec<_>>(),
        decoded.parameter_names().collect::<Vec<_>>()
    );
}

#[test]
fn iteration_is_by_trial_number_not_insertion_order() {
    let numbers: Vec<u64> = populated().all().map(|t| t.number.get()).collect();
    assert_eq!(numbers, [0, 1, 2, 3, 4, 5]);
}

/// The architecture invariant: failed trials are invisible to samplers,
/// running and paused ones are visible as pending.
#[test]
fn visibility_filters_match_the_contract() {
    let view = populated();

    let visible: Vec<u64> = view.visible().map(|t| t.number.get()).collect();
    assert_eq!(visible, [0, 1, 4], "Complete + Pruned only");
    assert!(
        !visible.contains(&3),
        "failed trials must be invisible to samplers"
    );

    let completed: Vec<u64> = view.completed().map(|t| t.number.get()).collect();
    assert_eq!(completed, [0, 1]);

    let running: Vec<u64> = view.running().map(|t| t.number.get()).collect();
    assert_eq!(running, [2, 5], "Running + Paused are both pending");

    let failed: Vec<u64> = view.failed().map(|t| t.number.get()).collect();
    assert_eq!(failed, [3], "but the record survives");

    assert_eq!(view.len(), 6);
    assert!(!view.is_empty());
    assert!(view.get(TrialNumber::new(3)).is_some());
}

#[test]
fn best_uses_the_direction_and_counts_pruned_trials() {
    let view = populated();
    // Minimize: 1.5, 0.5, and the pruned trial's last intermediate 0.25.
    assert_eq!(view.best().map(|t| t.number.get()), Some(4));

    let mut maximizing = empty_view(vec![Direction::Maximize]);
    maximizing.upsert(trial(0, TrialState::Complete, Some(1.5)));
    maximizing.upsert(trial(1, TrialState::Complete, Some(0.5)));
    assert_eq!(maximizing.best().map(|t| t.number.get()), Some(0));
}

#[test]
fn best_ignores_failures_nans_and_unfinished_trials() {
    let mut view = empty_view(vec![Direction::Minimize]);
    view.upsert(trial(0, TrialState::Failed, Some(-100.0)));
    view.upsert(trial(1, TrialState::Running, Some(-50.0)));
    view.upsert(trial(2, TrialState::Complete, Some(f64::NAN)));
    let mut wrong_arity = trial(3, TrialState::Complete, Some(-75.0));
    wrong_arity.values = Some(vec![-75.0, 1.0]);
    view.upsert(wrong_arity);
    assert_eq!(view.best(), None, "nothing comparable yet");

    view.upsert(trial(4, TrialState::Complete, Some(2.0)));
    assert_eq!(view.best().map(|t| t.number.get()), Some(4));
}

#[test]
fn best_breaks_ties_by_trial_number() {
    let mut view = empty_view(vec![Direction::Minimize]);
    view.upsert(trial(1, TrialState::Complete, Some(1.0)));
    view.upsert(trial(0, TrialState::Complete, Some(1.0)));
    assert_eq!(view.best().map(|t| t.number.get()), Some(0));
}

/// Multi-objective studies have no single best trial, and must say so
/// rather than pretending objective 0 is the answer.
#[test]
fn best_is_none_for_multi_objective_studies() {
    let mut view = empty_view(vec![Direction::Minimize, Direction::Maximize]);
    let mut trial = trial(0, TrialState::Complete, None);
    trial.values = Some(vec![1.0, 2.0]);
    view.upsert(trial);
    assert_eq!(view.best(), None);
}

/// The best-so-far curve walks `visible` in trial-number order, so
/// it ends at the trial `best` names, a pruned one included.
#[test]
fn incumbent_curve_walks_visible_trials_and_ends_at_best() {
    let view = populated();
    let curve: Vec<(u64, f64, f64)> = view
        .incumbent_curve()
        .iter()
        .map(|point| (point.number.get(), point.value, point.best))
        .collect();
    assert_eq!(curve, [(0, 1.5, 1.5), (1, 0.5, 0.5), (4, 0.25, 0.25)]);
    assert_eq!(
        view.best().and_then(FrozenTrial::single_objective_value),
        curve.last().map(|&(_, _, best)| best)
    );

    let mut maximizing = empty_view(vec![Direction::Maximize]);
    for (number, value) in [(0, 1.0), (1, 3.0), (2, 2.0)] {
        maximizing.upsert(trial(number, TrialState::Complete, Some(value)));
    }
    let best: Vec<f64> = maximizing
        .incumbent_curve()
        .iter()
        .map(|point| point.best)
        .collect();
    assert_eq!(best, [1.0, 3.0, 3.0]);
}

/// A value count that differs from the study's, or a value a chart cannot
/// plot, adds no point and cannot become the incumbent.
#[test]
fn incumbent_curve_skips_the_wrong_arity_and_non_finite_values() {
    let mut view = empty_view(vec![Direction::Minimize]);
    view.upsert(trial(0, TrialState::Complete, Some(3.0)));
    let mut wide = trial(1, TrialState::Complete, None);
    wide.values = Some(vec![-10.0, 0.0]);
    view.upsert(wide);
    let mut empty = trial(2, TrialState::Complete, None);
    empty.values = Some(Vec::new());
    view.upsert(empty);
    view.upsert(trial(3, TrialState::Complete, Some(f64::NEG_INFINITY)));
    view.upsert(trial(4, TrialState::Complete, Some(f64::NAN)));
    view.upsert(trial(5, TrialState::Complete, Some(2.0)));
    let curve: Vec<(u64, f64)> = view
        .incumbent_curve()
        .iter()
        .map(|point| (point.number.get(), point.best))
        .collect();
    assert_eq!(curve, [(0, 3.0), (5, 2.0)]);
}

/// The incumbent is feasibility-first: an attractive infeasible or
/// undeclared value cannot displace a feasible one.
#[test]
fn incumbent_curve_ranks_feasibility_first() {
    let mut view = empty_view(vec![Direction::Minimize]);
    let mut infeasible = trial(0, TrialState::Complete, Some(0.0));
    infeasible.constraints = vec![5.0];
    view.upsert(infeasible);
    let mut feasible = trial(1, TrialState::Complete, Some(10.0));
    feasible.constraints = vec![-1.0];
    view.upsert(feasible);
    view.upsert(trial(2, TrialState::Complete, Some(-100.0)));
    let best: Vec<f64> = view
        .incumbent_curve()
        .iter()
        .map(|point| point.best)
        .collect();
    assert_eq!(best, [0.0, 10.0, 10.0]);
}

/// A multi-objective study has no curve, even for a trial that reports a
/// single value.
#[test]
fn incumbent_curve_is_empty_for_multi_objective_studies() {
    let mut view = empty_view(vec![Direction::Minimize, Direction::Maximize]);
    view.upsert(trial(0, TrialState::Complete, Some(1.0)));
    let mut pair = trial(1, TrialState::Complete, None);
    pair.values = Some(vec![1.0, 2.0]);
    view.upsert(pair);
    assert!(
        view.incumbent_curve().is_empty(),
        "no total order, so no single curve"
    );
}

/// The multi-objective answer `best` refuses to give: a front, in
/// trial-number order.
#[test]
fn pareto_front_is_the_non_dominated_set_in_trial_number_order() {
    let mut view = empty_view(vec![Direction::Minimize, Direction::Maximize]);
    let multi = |number: u64, state: TrialState, values: Vec<f64>| {
        let mut trial = trial(number, state, None);
        trial.values = Some(values);
        trial
    };
    // 0 and 2 trade off; 1 is dominated by 0; 3 failed (invisible);
    // 4 carries a NaN and can never reach the front.
    view.upsert(multi(0, TrialState::Complete, vec![1.0, 10.0]));
    view.upsert(multi(1, TrialState::Complete, vec![2.0, 9.0]));
    view.upsert(multi(2, TrialState::Complete, vec![5.0, 20.0]));
    view.upsert(multi(3, TrialState::Failed, vec![0.0, 100.0]));
    view.upsert(multi(4, TrialState::Complete, vec![f64::NAN, 100.0]));

    let front: Vec<u64> = view
        .pareto_front()
        .into_iter()
        .map(|trial| trial.number.get())
        .collect();
    assert_eq!(front, [0, 2]);

    // The nadir is over every comparable trial, worst per direction.
    assert_eq!(view.nadir_point(), Some(vec![5.0, 9.0]));

    // A single-objective study degenerates to the (possibly tied) best.
    let mut single = empty_view(vec![Direction::Minimize]);
    single.upsert(trial(0, TrialState::Complete, Some(1.0)));
    single.upsert(trial(1, TrialState::Complete, Some(1.0)));
    single.upsert(trial(2, TrialState::Complete, Some(2.0)));
    let front: Vec<u64> = single
        .pareto_front()
        .into_iter()
        .map(|trial| trial.number.get())
        .collect();
    assert_eq!(front, [0, 1]);
}

#[test]
fn all_invalid_objectives_produce_no_best_or_front() {
    let mut single = empty_view(vec![Direction::Minimize]);
    single.upsert(trial(0, TrialState::Complete, Some(f64::NAN)));
    let mut wrong_arity = trial(1, TrialState::Complete, Some(0.0));
    wrong_arity.values = Some(vec![0.0, 1.0]);
    single.upsert(wrong_arity);

    assert!(single.best().is_none());
    assert_eq!(single.pareto_front(), [] as [&FrozenTrial; 0]);
    assert!(single.nadir_point().is_none());

    let mut multi = empty_view(vec![Direction::Minimize, Direction::Maximize]);
    let mut nan = trial(0, TrialState::Complete, None);
    nan.values = Some(vec![f64::NAN, 1.0]);
    multi.upsert(nan);
    let mut wrong_arity = trial(1, TrialState::Complete, None);
    wrong_arity.values = Some(vec![0.0]);
    multi.upsert(wrong_arity);

    assert_eq!(multi.pareto_front(), [] as [&FrozenTrial; 0]);
    assert!(multi.nadir_point().is_none());
}

/// A feasible trial outranks an infeasible one whatever its objectives say.
#[test]
fn pareto_front_is_feasibility_first_when_constraints_are_attached() {
    let mut view = empty_view(vec![Direction::Minimize, Direction::Minimize]);
    let with = |number: u64, values: Vec<f64>, constraints: Vec<f64>| {
        let mut trial = trial(number, TrialState::Complete, None);
        trial.values = Some(values);
        trial.constraints = constraints;
        trial
    };
    view.upsert(with(0, vec![0.0, 0.0], vec![2.0])); // unbeatable but violating
    view.upsert(with(1, vec![9.0, 1.0], vec![-1.0]));
    view.upsert(with(2, vec![1.0, 9.0], vec![-1.0]));

    let front: Vec<u64> = view
        .pareto_front()
        .into_iter()
        .map(|trial| trial.number.get())
        .collect();
    assert_eq!(front, [1, 2], "the infeasible best-objective trial sinks");
}

/// The hypervolume of a hand-computed front, read through the view.
#[test]
#[allow(clippy::float_cmp, reason = "exact hand-computed constants")]
fn hypervolume_reads_the_front_and_refuses_high_dimensions() {
    let mut view = empty_view(vec![Direction::Minimize, Direction::Minimize]);
    let point = |number: u64, values: Vec<f64>| {
        let mut trial = trial(number, TrialState::Complete, None);
        trial.values = Some(values);
        trial
    };
    view.upsert(point(0, vec![1.0, 3.0]));
    view.upsert(point(1, vec![2.0, 2.0]));
    view.upsert(point(2, vec![3.0, 1.0]));
    // The expected 2-D value: 3 + 2 + 1.
    assert_eq!(view.hypervolume(&[4.0, 4.0]).unwrap(), 6.0);

    // A study where every trial declares constraints: the violating one has
    // unbeatable objectives but must not be credited with the space it
    // appears to cover.
    let mut constrained = empty_view(vec![Direction::Minimize, Direction::Minimize]);
    for (number, values) in [
        (0, vec![1.0, 3.0]),
        (1, vec![2.0, 2.0]),
        (2, vec![3.0, 1.0]),
    ] {
        let mut trial = point(number, values);
        trial.constraints = vec![-1.0];
        constrained.upsert(trial);
    }
    let mut infeasible = point(3, vec![0.0, 0.0]);
    infeasible.constraints = vec![1.0];
    constrained.upsert(infeasible);
    assert_eq!(
        constrained.hypervolume(&[4.0, 4.0]).unwrap(),
        6.0,
        "the violating point contributes nothing"
    );

    let wide = empty_view(vec![Direction::Minimize; 4]);
    let _ = wide
        .hypervolume(&[1.0; 4])
        .expect_err("four-objective hypervolume is unsupported");
    assert_eq!(empty_view(vec![Direction::Minimize]).nadir_point(), None);
}

#[test]
fn apply_merges_by_trial_number_and_advances_the_cursor() {
    let mut view = empty_view(vec![Direction::Minimize]);
    assert_eq!(view.cursor(), Cursor::BEGIN);

    view.apply(
        vec![
            TrialDelta::new(1, trial(0, TrialState::Running, None)),
            TrialDelta::new(2, trial(1, TrialState::Running, None)),
        ],
        Cursor::new(2),
    )
    .unwrap();
    assert_eq!(view.cursor(), Cursor::new(2));
    assert_eq!(view.len(), 2);
    assert_eq!(view.completed().count(), 0);

    // A later delta for the same trial replaces the snapshot.
    view.apply(
        vec![TrialDelta::new(
            3,
            trial(0, TrialState::Complete, Some(0.1)),
        )],
        Cursor::new(3),
    )
    .unwrap();
    assert_eq!(view.len(), 2, "replace, not append");
    assert_eq!(
        view.get(TrialNumber::new(0)).unwrap().state,
        TrialState::Complete
    );
    assert_eq!(view.best().map(|t| t.number.get()), Some(0));
}

#[test]
fn apply_accepts_an_unchanged_cursor_and_rejects_a_backwards_one() {
    let mut view = empty_view(vec![Direction::Minimize]);
    view.apply(vec![], Cursor::new(5)).unwrap();
    view.apply(vec![], Cursor::new(5)).unwrap();
    assert_eq!(view.cursor(), Cursor::new(5));

    let err = view
        .apply(
            vec![TrialDelta::new(
                1,
                trial(0, TrialState::Complete, Some(1.0)),
            )],
            Cursor::new(4),
        )
        .unwrap_err();
    assert!(matches!(err, Error::Conflict(_)), "got {err:?}");
    assert_eq!(view.cursor(), Cursor::new(5), "and the view is untouched");
    assert!(view.is_empty());
}

#[test]
fn view_round_trips_through_serde() {
    let view = populated();
    let json = serde_json::to_string(&view).unwrap();
    let back: StudyView = serde_json::from_str(&json).unwrap();
    assert_eq!(back, view);
    assert_eq!(back.study(), STUDY);
    assert_eq!(back.directions(), [Direction::Minimize]);
    assert_eq!(back.space(), None);
}
