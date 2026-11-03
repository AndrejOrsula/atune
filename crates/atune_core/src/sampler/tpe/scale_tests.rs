//! Differential coverage of the compact marginal path against the general model.

use super::{Obs, Tpe};
use crate::direction::Direction;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::sampler::Sampler;
use crate::space::{Distribution, ParamValue, SpaceSchema};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use crate::view::StudyView;

#[test]
fn compact_marginal_matches_general_model_for_every_setting_combination() {
    let distributions = [
        Distribution::try_new_with_float(-1.0, 1.0).unwrap(),
        Distribution::try_new_with_log_float(0.01, 100.0).unwrap(),
        Distribution::try_new_with_stepped_float(-1.0, 1.0, 0.1).unwrap(),
        Distribution::try_new_with_int(-10, 10).unwrap(),
        Distribution::try_new_with_log_int(1, 100).unwrap(),
        Distribution::Bool,
        Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap(),
    ];
    for dist in distributions {
        for direction in [Direction::Minimize, Direction::Maximize] {
            let mut view = StudyView::new(StudyId::new(1), vec![direction], None);
            for number in 0..300_u32 {
                let mut trial = FrozenTrial::new(
                    TrialId::new(u64::from(number) + 1),
                    TrialNumber::new(u64::from(number)),
                    view.study(),
                    0,
                );
                trial.state = match number % 11 {
                    0 => TrialState::Running,
                    1 => TrialState::Paused,
                    2 => TrialState::Failed,
                    3 => TrialState::Pruned,
                    _ => TrialState::Complete,
                };
                // Equal objectives exercise stable ties at the good-set boundary.
                trial.values = Some(vec![f64::from(number % 5)]);
                trial.constraints = vec![f64::from(number % 3) - 1.0];
                if number % 7 != 0 {
                    trial
                        .params
                        .insert("x", dist.from_unit(f64::from(number % 13) / 12.0).unwrap());
                    trial.distributions.insert("x".into(), dist.clone());
                }
                view.upsert(trial);
            }
            for flags in 0..128_u32 {
                let tpe = Tpe::new()
                    .with_constant_liar(flags & 1 != 0)
                    .with_constraints(flags & 2 != 0)
                    .with_discrete_kernels(flags & 4 != 0)
                    .with_log_scoring(flags & 8 != 0)
                    .with_hssp(flags & 16 != 0)
                    .with_linear_split(flags & 32 != 0)
                    .with_optuna_bandwidth(flags & 64 != 0);
                for seed in [0, 20_261_010] {
                    let meta = TrialMeta::new_with_study_seed(
                        TrialId::new(301),
                        TrialNumber::new(300),
                        seed,
                    );
                    let params = [("x", &dist)];
                    let observations = tpe
                        .gather(&view, direction, &params)
                        .into_iter()
                        .filter(|obs| obs.coords.contains_key("x"))
                        .collect();
                    let expected = tpe
                        .model_group(&params, observations, &meta)
                        .unwrap()
                        .pop()
                        .unwrap()
                        .1;
                    let actual = tpe.sample_independent(&view, &meta, "x", &dist).unwrap();
                    assert_same_value(&actual, &expected);
                    let space =
                        SpaceSchema::try_new([
                            crate::space::ParamSpec::try_new("x", dist.clone()).unwrap()
                        ])
                        .unwrap();
                    let relative = tpe.sample_relative(&view, &meta, &space).unwrap();
                    assert_same_value(relative.get("x").unwrap(), &expected);
                }
            }
        }
    }
}

fn assert_same_value(actual: &ParamValue, expected: &ParamValue) {
    match (actual, expected) {
        (ParamValue::F64(actual), ParamValue::F64(expected)) => {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        _ => assert_eq!(actual, expected),
    }
}

#[test]
fn compact_marginal_preserves_startup_and_filters_drifted_or_missing_values() {
    let dist = Distribution::try_new_with_float(-1.0, 1.0).unwrap();
    let mut view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
    for number in 0..14_u32 {
        for startup in [0, 1, 10] {
            let tpe = Tpe::new().with_startup_trials(startup);
            let meta = TrialMeta::new_with_study_seed(TrialId::new(100), TrialNumber::new(99), 1);
            let observations: Vec<Obs> = tpe
                .gather(&view, Direction::Minimize, &[("x", &dist)])
                .into_iter()
                .filter(|obs| obs.coords.contains_key("x"))
                .collect();
            let completed = observations.iter().filter(|obs| !obs.pending).count();
            let expected = if completed < startup {
                Tpe::uniform(&meta, "x", &dist).unwrap()
            } else {
                tpe.model_group(&[("x", &dist)], observations, &meta)
                    .unwrap()
                    .pop()
                    .unwrap()
                    .1
            };
            let actual = tpe.sample_independent(&view, &meta, "x", &dist).unwrap();
            assert_same_value(&actual, &expected);
        }
        let mut trial = FrozenTrial::new(
            TrialId::new(u64::from(number) + 1),
            TrialNumber::new(u64::from(number)),
            view.study(),
            0,
        );
        trial.state = TrialState::Complete;
        trial.values = Some(vec![if number == 12 {
            f64::NAN
        } else {
            f64::from(number)
        }]);
        match number % 4 {
            0 => {
                trial.params.insert("x", ParamValue::F64(0.0));
            }
            1 => {
                trial.params.insert("x", ParamValue::F64(2.0));
            }
            2 => {
                trial.params.insert("x", ParamValue::I64(0));
            }
            _ => {
                trial.params.insert("other", ParamValue::Bool(true));
            }
        }
        // Also exercise scalar blocks' multi-parameter fallback.
        trial.params.insert("extra", ParamValue::Bool(false));
        view.upsert(trial);
    }
}

#[test]
fn compact_marginal_preserves_duplicate_numbers_in_deserialized_views() {
    let dist = Distribution::try_new_with_float(-1.0, 1.0).unwrap();
    let mut view = StudyView::new(StudyId::new(1), vec![Direction::Minimize], None);
    for number in 0..50_u32 {
        let mut trial = FrozenTrial::new(
            TrialId::new(u64::from(number) + 1),
            TrialNumber::new(u64::from(number)),
            view.study(),
            0,
        );
        trial.state = TrialState::Complete;
        trial.values = Some(vec![f64::from((number * 37) % 53)]);
        trial
            .params
            .insert("x", ParamValue::F64(f64::from(number) / 25.0 - 1.0));
        view.upsert(trial);
    }
    let mut encoded = serde_json::to_value(&view).unwrap();
    for record in encoded["trials"].as_object_mut().unwrap().values_mut() {
        record["number"] = serde_json::json!(0);
    }
    let view: StudyView = serde_json::from_value(encoded).unwrap();
    let tpe = Tpe::new();
    for seed in 0..32 {
        let meta = TrialMeta::new_with_study_seed(TrialId::new(100), TrialNumber::new(99), seed);
        let observations = tpe.gather(&view, Direction::Minimize, &[("x", &dist)]);
        let expected = tpe
            .model_group(&[("x", &dist)], observations, &meta)
            .unwrap()
            .pop()
            .unwrap()
            .1;
        let actual = tpe.sample_independent(&view, &meta, "x", &dist).unwrap();
        assert_same_value(&actual, &expected);
    }
}
