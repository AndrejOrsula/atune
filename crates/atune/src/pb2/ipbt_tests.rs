//! Protocol, schedule, and independently calculated numerical regressions.
#![expect(clippy::float_cmp, reason = "tests compare exact deterministic state")]

use super::{
    Action, Assignment, Best, Direction, Distribution, Error, Feasibility, Ipbt, ProposalModel,
    Report, Round, Snapshot, SpaceSchema, StateBlob, Stream, TrainingRow,
};
use crate::gp::{Posterior, linalg};
use atune_core::seed;
use atune_core::space::{ParamSpec, ParamValue};
use rand::RngExt;
use std::f64::consts;

fn space() -> SpaceSchema {
    SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap()
}

fn population() -> Ipbt {
    Ipbt::builder(space(), 8, 1000.0, 1.0)
        .seed(7)
        .history(8)
        .build()
        .unwrap()
}

fn drive(p: &mut Ipbt, reward: f64) -> Vec<Action> {
    let round = p.round().unwrap();
    for slot in round.slots {
        if round.evaluate_start {
            p.report_start(slot, 0.0).unwrap();
        }
        p.report(slot, reward, Feasibility::Feasible).unwrap();
    }
    p.decide().unwrap()
}

#[test]
fn builder_validation() {
    let builders = [
        Ipbt::builder(space(), 0, 10.0, 1.0),
        Ipbt::builder(space(), 8, 0.0, 1.0),
        Ipbt::builder(space(), 8, f64::NAN, 1.0),
        Ipbt::builder(space(), 8, f64::INFINITY, 1.0),
        Ipbt::builder(space(), 8, 10.0, 0.0),
        Ipbt::builder(space(), 8, 10.0, f64::NAN),
        Ipbt::builder(space(), 8, 10.0, f64::INFINITY),
        Ipbt::builder(space(), 8, 10.0, 11.0),
        Ipbt::builder(space(), 8, 10.0, 1.0).quantile(0.0),
        Ipbt::builder(space(), 8, 10.0, 1.0).quantile(0.51),
        Ipbt::builder(space(), 8, 10.0, 1.0).quantile(f64::NAN),
        Ipbt::builder(space(), 8, 10.0, 1.0).shrink_perturb((-0.1, 0.1)),
        Ipbt::builder(space(), 8, 10.0, 1.0).shrink_perturb((0.2, 1.1)),
        Ipbt::builder(space(), 8, 10.0, 1.0).shrink_perturb((f64::NAN, 0.1)),
        Ipbt::builder(space(), 8, 10.0, 1.0).oversample(0),
        Ipbt::builder(space(), usize::MAX, 10.0, 1.0),
        Ipbt::builder(space(), 8, 10.0, 1.0).patience(0),
        Ipbt::builder(space(), 8, 10.0, 1.0).slow_window(1),
        Ipbt::builder(space(), 8, 10.0, 1.0).random_params_on_restart(-0.1),
        Ipbt::builder(space(), 8, 10.0, 1.0).random_weights_on_restart(1.1),
        Ipbt::builder(space(), 8, 10.0, 1.0).step_multiplier(f64::INFINITY),
        Ipbt::builder(space(), 8, 10.0, 1.0).step_multiplier(0.0),
        Ipbt::builder(space(), 8, 10.0, 1.0).history(0),
        Ipbt::builder(space(), 8, 10.0, 1.0).candidates(0),
        Ipbt::builder(SpaceSchema::try_new([]).unwrap(), 8, 10.0, 1.0),
        Ipbt::builder(
            SpaceSchema::try_new([ParamSpec::try_new(
                "cat",
                Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap(),
            )
            .unwrap()])
            .unwrap(),
            8,
            10.0,
            1.0,
        ),
    ];
    for builder in builders {
        let error = builder.build().unwrap_err();
        assert!(
            matches!(error, Error::InvalidSpace(ref message) if message.starts_with("ipbt:")),
            "{error}"
        );
    }
}

#[test]
fn initial_survivors_and_exploit_are_exact() {
    let mut p = population();
    assert_eq!(p.members(), 8);
    assert_eq!(p.slots(), 16);
    assert_eq!(
        p.round(),
        Some(Round {
            slots: (0..16).collect(),
            step: 1.0,
            evaluate_start: true
        })
    );
    let params: Vec<Assignment> = (0..16).map(|i| p.params(i).unwrap().clone()).collect();
    for slot in 0..16 {
        p.report_start(slot, -1.0).unwrap();
        p.report(slot, linalg::count_as_f64(slot), Feasibility::Feasible)
            .unwrap();
    }
    let actions = p.decide().unwrap();
    let retired: Vec<usize> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Retire { slot } => Some(*slot),
            _ => None,
        })
        .collect();
    assert_eq!(retired, (0..8).collect::<Vec<_>>());
    assert_eq!(p.clock(), 2.0);
    assert_eq!(p.active(), (8..16).collect::<Vec<_>>());
    let copies: Vec<(usize, usize)> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Copy { recipient, donor } => Some((*recipient, *donor)),
            _ => None,
        })
        .collect();
    assert_eq!(copies.len(), 2);
    assert_eq!(copies.iter().map(|c| c.0).collect::<Vec<_>>(), [8, 9]);
    for &(recipient, donor) in &copies {
        assert!([14, 15].contains(&donor));
        assert_ne!(p.params(recipient).unwrap(), &params[recipient]);
    }
    for (slot, previous) in params.iter().enumerate().skip(10) {
        assert_eq!(p.params(slot).unwrap(), previous);
    }
    assert!(p.state.rows.iter().filter(|r| r.time == 2.0).all(|r| r.bo));
    assert_eq!(p.state.sources.len(), 8);
}

#[test]
fn report_protocol_and_inactive_slots() {
    let mut p = population();
    let pristine = p.snapshot().unwrap();
    let _ = p.decide().unwrap_err();
    assert_eq!(p.snapshot().unwrap(), pristine);
    let _ = p.report(0, 1.0, Feasibility::Feasible).unwrap_err();
    let _ = p.report_start(16, 0.0).unwrap_err();
    p.report_start(0, 0.0).unwrap();
    let _ = p.report_start(0, 0.0).unwrap_err();
    p.report(0, -1.0, Feasibility::Feasible).unwrap();
    let _ = p.report(0, 0.0, Feasibility::Feasible).unwrap_err();
    for slot in 1..16 {
        p.report_start(slot, 0.0).unwrap();
        p.report(slot, linalg::count_as_f64(slot), Feasibility::Feasible)
            .unwrap();
    }
    p.decide().unwrap();
    let _ = p.report(0, 0.0, Feasibility::Feasible).unwrap_err();
    let _ = p.report_start(15, 0.0).unwrap_err();
    let _ = p.decide().unwrap_err();
}

#[test]
fn last_two_steps_and_once_only_floor_split() {
    // 24 = 5 + 5 + 5 + floor(9/2) + 5. Second adjustment
    // consumes the remainder; it must not floor-halve 5 again.
    let mut p = Ipbt::builder(space(), 2, 24.0, 5.0)
        .oversample(1)
        .build()
        .unwrap();
    let mut steps = Vec::new();
    while let Some(round) = p.round() {
        steps.push(round.step);
        drive(&mut p, linalg::count_as_f64(steps.len()));
    }
    assert_eq!(steps, [5.0, 5.0, 5.0, 4.0, 5.0]);
    assert_eq!(p.clock(), 24.0);
    let _ = p.decide().unwrap_err();
    let _ = p.report(0, 1.0, Feasibility::Feasible).unwrap_err();
    let mut p = Ipbt::builder(space(), 2, 23.0, 5.0)
        .oversample(1)
        .build()
        .unwrap();
    let mut steps = Vec::new();
    while let Some(round) = p.round() {
        steps.push(round.step);
        drive(&mut p, linalg::count_as_f64(steps.len()));
    }
    assert_eq!(steps, [5.0, 5.0, 5.0, 4.0, 4.0]);
}

#[test]
fn plateau_restart_archive_copies_reinit_and_double_step() {
    let mut p = population();
    drive(&mut p, 1.0);
    for _ in 0..2 {
        drive(&mut p, 1.0);
        assert_eq!(p.restarts(), 0);
    }
    let old_params: Vec<Assignment> = (0..16).map(|i| p.params(i).unwrap().clone()).collect();
    let actions = drive(&mut p, 1.0);
    assert_eq!(p.restarts(), 1);
    assert_eq!(p.clock(), 5.0);
    assert_eq!(
        p.round(),
        Some(Round {
            slots: (0..16).collect(),
            step: 2.0,
            evaluate_start: true
        })
    );
    assert_eq!(
        actions.first(),
        Some(&Action::Archive {
            slot: 15,
            restart: 0
        })
    );
    let copies: Vec<(usize, usize)> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Copy { recipient, donor } => Some((*recipient, *donor)),
            _ => None,
        })
        .collect();
    assert_eq!(copies.len(), 14);
    assert!(
        copies
            .iter()
            .all(|&(r, d)| r != 14 && r != 15 && [14, 15].contains(&d))
    );
    assert_copies_before_reinit(&actions);
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(
                a,
                Action::Reinit {
                    shrink: 0.0,
                    perturb: 1.0,
                    ..
                }
            ))
            .count(),
        8
    );
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(
                a,
                Action::Reinit {
                    shrink: 0.2,
                    perturb: 0.1,
                    ..
                }
            ))
            .count(),
        8
    );
    assert!(
        old_params
            .iter()
            .enumerate()
            .all(|(i, old)| p.params(i).unwrap() != old)
    );
    assert_eq!(
        p.best(),
        Some(Best::Archived {
            restart: 0,
            fitness: 1.0
        })
    );
    let actions = drive(&mut p, 0.1);
    assert_eq!(p.clock(), 9.0);
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(a, Action::Retire { .. }))
            .count(),
        8
    );
    assert_eq!(
        p.best(),
        Some(Best::Archived {
            restart: 0,
            fitness: 1.0
        })
    );
    assert!(p.state.sources.iter().skip(8).all(|s| s.restart == 1));
}

fn assert_copies_before_reinit(actions: &[Action]) {
    let first_reinit = actions
        .iter()
        .position(|a| matches!(a, Action::Reinit { .. }))
        .unwrap();
    assert!(
        actions[..first_reinit]
            .iter()
            .all(|a| !matches!(a, Action::Reinit { .. }))
    );
    assert!(
        actions[first_reinit..]
            .iter()
            .all(|a| matches!(a, Action::Reinit { .. }))
    );
}

#[test]
fn restart_random_parameter_prefix_and_weight_counts_follow_configuration() {
    let mut p = Ipbt::builder(space(), 4, 1000.0, 1.0)
        .seed(19)
        .patience(1)
        .random_params_on_restart(1.0)
        .random_weights_on_restart(0.0)
        .build()
        .unwrap();
    drive(&mut p, 1.0);
    let mut rng = seed::rng_from_seed(seed::seed_for(19, 2, Stream::Scheduler));
    let rank = p.rank();
    let donors = p.donors(&rank);
    for i in 0..p.slots() {
        if !donors.contains(&i) {
            let _ = rng.random_range(0..donors.len());
        }
    }
    let expected: Vec<Assignment> = (0..p.slots())
        .map(|_| p.uniform(&mut rng).unwrap().0)
        .collect();
    let actions = drive(&mut p, 1.0);
    for (i, params) in expected.iter().enumerate() {
        assert_eq!(p.params(i).unwrap(), params);
    }
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(
                a,
                Action::Reinit {
                    shrink: 0.2,
                    perturb: 0.1,
                    ..
                }
            ))
            .count(),
        8
    );
}

#[test]
fn improving_series_never_restarts_and_trust_region_grows() {
    let mut p = Ipbt::builder(space(), 2, 1000.0, 1.0)
        .oversample(1)
        .build()
        .unwrap();
    let mut lengths = Vec::new();
    for i in 1..=12 {
        drive(&mut p, f64::from(i));
        if i % 3 == 0 {
            lengths.push(p.state.tr_length);
        }
    }
    for (got, want) in lengths.iter().zip([0.6, 0.9, 1.0, 1.0]) {
        assert!((got - want).abs() < 1e-14);
    }
    assert_eq!(p.restarts(), 0);
}

#[test]
fn slow_window_forces_immediate_restart() {
    let mut p = Ipbt::builder(space(), 2, 1000.0, 1.0)
        .oversample(1)
        .patience(100)
        .build()
        .unwrap();
    drive(&mut p, 100.0);
    for i in 1..14 {
        drive(&mut p, f64::from(i));
        assert_eq!(p.restarts(), 0);
    }
    drive(&mut p, 14.0);
    assert_eq!(p.restarts(), 1);
    assert_eq!(p.state.failures, 0);
}

#[test]
fn end_guard_disables_restarts_for_rest_of_campaign() {
    let mut p = Ipbt::builder(space(), 2, 7.0, 1.0)
        .oversample(1)
        .patience(3)
        .build()
        .unwrap();
    while p.round().is_some() {
        drive(&mut p, 1.0);
    }
    assert!(p.state.patience_disabled);
    assert_eq!(p.restarts(), 0);
    assert_eq!(p.clock(), 7.0);
}

#[test]
fn copula_and_sample_standardization_hand_checked() {
    // Upper ranks, including tied 1s: ranks [4,2,2,3]/5.
    let transformed = super::super::proposal::copula_standardize(&[3.0, 1.0, 1.0, 2.0]);
    for (got, want) in transformed.iter().zip([
        0.841_621_233_572_914_3,
        -0.253_347_103_135_799_7,
        -0.253_347_103_135_799_7,
        0.253_347_103_135_799_7,
    ]) {
        assert!((got - want).abs() < 1e-12);
    }
    for (got, expected) in super::sample_standardize(&[1.0, 2.0, 3.0])
        .iter()
        .zip([-1.0, 0.0, 1.0])
    {
        assert!((got - expected).abs() < 1e-14);
    }
    assert_eq!(super::sample_standardize(&[7.0, 7.0]), [0.0, 0.0]);
    let huge = super::sample_standardize(&[-1e308, 0.0, 1e308]);
    assert_eq!(huge, [-1.0, 0.0, 1.0]);
}

#[test]
fn improvement_gp_matches_independent_two_point_likelihood() {
    // Symmetric two-point K has eigenvalues signal+noise +/- covariance.
    // Constant mean is zero for [-a,a]. Compute LML and posterior by the
    // closed-form inverse, independently of the production Cholesky path.
    let a = 0.5_f64.sqrt();
    let mut best = (f64::NEG_INFINITY, 0.0);
    for length in [0.05, 0.1, 0.2, 0.4, 0.8] {
        for signal in [0.5, 1.0, 2.0] {
            for noise in [1e-6, 0.01, 0.1] {
                let distance = 5.0_f64.sqrt() / length;
                let c = signal * (1.0 + distance + distance * distance / 3.0) * (-distance).exp();
                let diagonal = signal + noise;
                let determinant = diagonal * diagonal - c * c;
                let quad = 2.0 * a * a / (diagonal - c);
                let lml = -0.5 * quad - 0.5 * determinant.ln() - (2.0 * consts::PI).ln();
                let posterior_last = a * (signal - c) / (diagonal - c);
                if lml > best.0 {
                    best = (lml, posterior_last);
                }
            }
        }
    }
    let (before, after) = super::improvement_means(&[-a, a]).unwrap();
    assert!((before + best.1).abs() < 1e-12);
    assert!((after - best.1).abs() < 1e-12);
    assert!(after > before);
    assert_eq!(super::improvement_means(&[0.0, 0.0]), Some((0.0, 0.0)));
    let reversed = super::improvement_means(&[a, -a]).unwrap();
    assert!(reversed.1 < reversed.0);
}

#[test]
fn training_rows_use_campaign_time_previous_reward_and_trial_groups() {
    let mut p = population();
    for i in 0..16 {
        p.report_start(i, 1.0).unwrap();
        p.report(i, linalg::count_as_f64(i) + 2.0, Feasibility::Feasible)
            .unwrap();
    }
    p.decide().unwrap();
    let data = p.training_rows();
    assert_eq!(data.len(), 8);
    for (row, slot) in data.iter().zip(8..16) {
        assert_eq!(row.time, 2.0);
        assert_eq!(row.context, -1.0);
        assert_eq!(row.y, -(linalg::count_as_f64(slot) + 1.0) / 2.0);
    }
    let anchor = p.state.members[8].fitness.unwrap();
    for i in p.active() {
        p.report(i, anchor + 1.0, Feasibility::Feasible).unwrap();
    }
    p.decide().unwrap();
    let data = p.training_rows();
    assert_eq!(data.len(), 8);
    assert_eq!(data[0].time, 3.0);
    assert_eq!(data[0].context, -anchor);
    assert_eq!(data[0].y, -1.0);
}

#[test]
fn restart_bo_source_descendants_duration_and_time_shift() {
    let mut p = population();
    drive(&mut p, 1.0);
    for _ in 0..3 {
        drive(&mut p, 1.0);
    }
    let (data, _, context) = p.restart_data();
    assert_eq!(data.len(), 8);
    assert_eq!(context, 0.0);
    assert!(data.iter().all(|r| r.time == 5.0 && r.y == -1.0 / 5.0));
    drive(&mut p, 2.0);
    let (data, _, _) = p.restart_data();
    assert_eq!(data.len(), 8); // configured history cap keeps the latest restart
    assert!(data.iter().all(|r| r.time == 5.0 && r.y == -2.0 / 4.0));
    // A descendant's high reward is charged to the original source, whose
    // parameters and start fitness are retained through exploit.
    let source = p.state.members[p.active()[0]].source.unwrap();
    let theta = p.state.sources[source].theta.clone();
    for i in p.active() {
        p.report(i, 10.0, Feasibility::Feasible).unwrap();
    }
    p.decide().unwrap();
    assert_eq!(p.state.sources[source].best, Some(10.0));
    assert_eq!(p.state.sources[source].theta, theta);
}

#[test]
fn pending_fantasies_keep_mean_and_reduce_latent_variance() {
    let rows = [
        TrainingRow {
            trial: 0,
            time: 1.0,
            theta: vec![0.2],
            context: -1.0,
            y: -0.2,
        },
        TrainingRow {
            trial: 1,
            time: 2.0,
            theta: vec![0.8],
            context: -2.0,
            y: -0.5,
        },
    ];
    let base = ProposalModel::new(&rows, -2.0, 2.0, &[]).unwrap();
    let fantasy = ProposalModel::new(&rows, -2.0, 2.0, &[vec![0.4]]).unwrap();
    let Posterior { mean, variance } = base
        .gp
        .posterior_standardized(base.time, &[0.4, base.context]);
    let Posterior {
        mean: mean2,
        variance: variance2,
    } = fantasy
        .gp
        .posterior_standardized(fantasy.time, &[0.4, fantasy.context]);
    assert!((mean - mean2).abs() < 1e-12);
    assert!(variance2 < variance);
    let expected = -mean2 + 3.0 * (variance2 + fantasy.gp.noise_variance()).sqrt();
    assert_eq!(fantasy.acquisition(&[0.4]), expected);
    assert!(expected > -mean2 + 3.0 * variance2.sqrt());
}

#[test]
fn integer_half_cell_log_and_stepped_decode_stay_in_space() {
    let axes = vec![("i".into(), Distribution::try_new_with_int(1, 4).unwrap())];
    for (value, unit) in [(1, 0.125), (2, 0.375), (3, 0.625), (4, 0.875)] {
        let mut params = Assignment::new();
        params.insert("i", ParamValue::I64(value));
        assert_eq!(super::encode(&axes, &params).unwrap(), [unit]);
        assert_eq!(super::decode(&axes, &[unit], true).unwrap(), params);
    }
    let axes = vec![
        (
            "lr".into(),
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        ),
        ("i".into(), Distribution::try_new_with_int(1, 4).unwrap()),
    ];
    for u in [0.0, 0.1, 0.5, 1.0] {
        let params = super::decode(&axes, &[u, u], true).unwrap();
        for (name, dist) in &axes {
            assert!(dist.contains(params.get(name).unwrap()));
        }
    }
    assert!(
        (super::decode(&axes, &[0.5, 0.5], true)
            .unwrap()
            .get("lr")
            .unwrap()
            .as_f64()
            .unwrap()
            - 1e-3)
            .abs()
            < 1e-15
    );
}

#[test]
fn determinism_report_order_and_direction_sign_invariance() {
    let mut a = population();
    let mut b = a.clone();
    let mut minimize = Ipbt::builder(space(), 8, 1000.0, 1.0)
        .seed(7)
        .history(8)
        .direction(Direction::Minimize)
        .build()
        .unwrap();
    for round in 0..8 {
        let slots = a.active();
        for &slot in &slots {
            if a.state.evaluate_start {
                a.report_start(slot, -1.0).unwrap();
            }
            a.report(
                slot,
                f64::from(round) + linalg::count_as_f64(slot),
                Feasibility::Feasible,
            )
            .unwrap();
        }
        for &slot in slots.iter().rev() {
            if b.state.evaluate_start {
                b.report_start(slot, -1.0).unwrap();
                minimize.report_start(slot, 1.0).unwrap();
            }
            let fitness = f64::from(round) + linalg::count_as_f64(slot);
            b.report(slot, fitness, Feasibility::Feasible).unwrap();
            minimize
                .report(slot, -fitness, Feasibility::Feasible)
                .unwrap();
        }
        let actions = a.decide().unwrap();
        assert_eq!(actions, b.decide().unwrap());
        assert_eq!(actions, minimize.decide().unwrap());
        assert_eq!(a.state, b.state);
        assert_eq!(a.state, minimize.state);
    }
}

#[test]
fn snapshots_reproduce_actions_including_partial_reports_and_restart() {
    let mut a = population();
    for _ in 0..3 {
        drive(&mut a, 1.0);
    }
    let first = a.active()[0];
    a.report(first, 1.0, Feasibility::Feasible).unwrap();
    let blob = a.snapshot().unwrap();
    assert!(blob.is("atune.ipbt", 1));
    let mut b = population();
    b.restore(&blob).unwrap();
    let others = a.active().into_iter().filter(|&i| i != first);
    for slot in others {
        a.report(slot, 1.0, Feasibility::Feasible).unwrap();
        b.report(slot, 1.0, Feasibility::Feasible).unwrap();
    }
    assert_eq!(a.decide().unwrap(), b.decide().unwrap());
    assert_eq!(a.restarts(), 1);
    let first = a.active()[0];
    a.report_start(first, f64::NAN).unwrap();
    b.restore(&a.snapshot().unwrap()).unwrap();
    for slot in a.active() {
        if slot != first {
            a.report_start(slot, 0.0).unwrap();
            b.report_start(slot, 0.0).unwrap();
        }
        a.report(slot, 2.0, Feasibility::Feasible).unwrap();
        b.report(slot, 2.0, Feasibility::Feasible).unwrap();
    }
    assert_eq!(a.decide().unwrap(), b.decide().unwrap());
    for _ in 0..5 {
        assert_eq!(drive(&mut a, 2.0), drive(&mut b, 2.0));
    }
}

#[test]
fn snapshot_rejects_wrong_kind_version_configuration_and_corruption_atomically() {
    let mut p = population();
    drive(&mut p, 1.0);
    let blob = p.snapshot().unwrap();
    let original = blob.clone();
    let mut wrong = blob.clone();
    wrong.kind = "elsewhere".into();
    let _ = p.restore(&wrong).unwrap_err();
    let mut wrong = blob.clone();
    wrong.version = 2;
    let _ = p.restore(&wrong).unwrap_err();
    let mut other = Ipbt::builder(space(), 8, 1000.0, 1.0)
        .seed(8)
        .history(8)
        .build()
        .unwrap();
    let _ = other.restore(&blob).unwrap_err();
    let mut other = Ipbt::builder(space(), 8, 1000.0, 1.0)
        .seed(7)
        .history(9)
        .build()
        .unwrap();
    let _ = other.restore(&blob).unwrap_err();
    let mut decoded: Snapshot = blob.decode().unwrap();
    decoded.state.members[15].source = Some(usize::MAX);

    let _ = p
        .restore(&StateBlob::encode("atune.ipbt", 1, &decoded).unwrap())
        .unwrap_err();
    assert_eq!(p.snapshot().unwrap(), original);
    let mut decoded: Snapshot = blob.decode().unwrap();
    decoded.state.rows[0].source = usize::MAX;

    let _ = p
        .restore(&StateBlob::encode("atune.ipbt", 1, &decoded).unwrap())
        .unwrap_err();
    assert_eq!(p.snapshot().unwrap(), original);
    let mut decoded: Snapshot = blob.decode().unwrap();
    decoded.state.members[15].theta[0] = -1.0;

    let _ = p
        .restore(&StateBlob::encode("atune.ipbt", 1, &decoded).unwrap())
        .unwrap_err();
}

/// a crafted `restart = u32::MAX` snapshot is refused with the typed
/// error, never by an overflowing `restart + 1` (which wraps or panics on a
/// 32-bit `usize`), and the controller stays intact.
#[test]
fn snapshot_with_maximal_restart_is_refused_without_overflow() {
    let mut p = population();
    drive(&mut p, 1.0);
    let blob = p.snapshot().unwrap();
    let original = blob.clone();
    let mut decoded: Snapshot = blob.decode().unwrap();
    decoded.state.restart = u32::MAX;
    // Leave the round check satisfied so only the span count can refuse it.
    decoded.state.round = u64::from(u32::MAX);
    let err = p
        .restore(&StateBlob::encode("atune.ipbt", 1, &decoded).unwrap())
        .unwrap_err();
    assert!(
        matches!(&err, Error::Storage(msg) if msg == "ipbt: malformed snapshot state"),
        "unexpected error: {err:?}"
    );
    assert_eq!(p.snapshot().unwrap(), original);
}

/// The span-count invariant on its own: a snapshot whose last span is split
/// by a zero-length one keeps every span contiguous and ending at the clock,
/// so only `spans.len() != restart + 1` can refuse it, and it is refused
/// intact.
#[test]
fn snapshot_with_a_span_count_off_its_restart_count_is_refused() {
    let mut p = population();
    drive(&mut p, 1.0);
    let blob = p.snapshot().unwrap();
    let original = blob.clone();
    let mut decoded: Snapshot = blob.decode().unwrap();
    assert_eq!(
        decoded.state.spans.len(),
        decoded.state.restart as usize + 1
    );
    let at = decoded.state.spans.len() - 1;
    let start = decoded.state.spans[at].0;
    decoded.state.spans.insert(at, (start, start));
    let err = p
        .restore(&StateBlob::encode("atune.ipbt", 1, &decoded).unwrap())
        .unwrap_err();
    assert!(
        matches!(&err, Error::Storage(msg) if msg == "ipbt: malformed snapshot state"),
        "unexpected error: {err:?}"
    );
    assert_eq!(p.snapshot().unwrap(), original);
}

#[test]
fn snapshot_rejects_each_malformed_state_family_atomically() {
    let mut p = population();
    for _ in 0..4 {
        drive(&mut p, 1.0);
    }
    drive(&mut p, 1.0);
    let blob = p.snapshot().unwrap();
    let original = blob.clone();

    let mutations: [fn(&mut Snapshot); 26] = [
        |s| s.state.clock = s.config.budget + 1.0,
        |s| s.state.step = 0.0,
        |s| s.state.tr_length = 1.1,
        |s| s.state.successes = 3,
        |s| s.state.tr_failures = 10,
        |s| s.state.round = u64::MAX,
        |s| s.state.next_trial = u64::MAX,
        |s| s.state.round = 0,
        |s| {
            s.state.members.pop();
        },
        |s| {
            s.state
                .members
                .iter_mut()
                .find(|member| member.active)
                .unwrap()
                .active = false;
        },
        |s| s.state.members[0].theta[0] = -1.0,
        |s| {
            s.state.members[0].params.insert("x", ParamValue::F64(2.0));
        },
        |s| {
            let source_count = s.state.sources.len();
            let member = s
                .state
                .members
                .iter_mut()
                .find(|member| member.active)
                .unwrap();
            member.source = Some(source_count);
        },
        |s| s.state.spans[0].0 = 1.0,
        |s| {
            let span = &mut s.state.spans[1];
            span.0 = span.1 - 0.25;
        },
        |s| s.state.spans.last_mut().unwrap().1 -= 1.0,
        |s| {
            let span = &mut s.state.spans[1];
            span.1 = span.0 - 1.0;
        },
        |s| s.state.sources[0].restart = s.state.restart + 1,
        |s| s.state.sources[0].theta[0] = 2.0,
        |s| s.state.rows[0].time = 0.0,
        |s| s.state.rows[0].trial = s.state.next_trial,
        |s| s.state.rows[0].source = s.state.sources.len(),
        |s| s.state.archives[0].0 = s.state.restart,
        |s| {
            let member = s
                .state
                .members
                .iter_mut()
                .find(|member| !member.active)
                .unwrap();
            member.final_report = Some(Report::Valid(0.0));
        },
        |s| {
            let next_trial = s.state.next_trial;
            let member = s
                .state
                .members
                .iter_mut()
                .find(|member| member.active)
                .unwrap();
            member.trial = next_trial;
        },
        |s| s.state.spans[0].0 = -1.0,
    ];
    for (index, mutate) in mutations.into_iter().enumerate() {
        let mut decoded: Snapshot = blob.decode().unwrap();
        mutate(&mut decoded);
        let malformed = StateBlob::encode("atune.ipbt", 1, &decoded).unwrap();
        let Err(error) = p.restore(&malformed) else {
            panic!("mutation {index} was accepted");
        };
        assert!(
            matches!(&error, Error::Storage(message) if message == "ipbt: malformed snapshot state"),
            "mutation {index}: unexpected error: {error:?}"
        );
        assert_eq!(p.snapshot().unwrap(), original);
    }
}

#[test]
fn initial_snapshot_is_valid_and_boundary_builder_settings_are_accepted() {
    let initial = population();
    let blob = initial.snapshot().unwrap();
    let mut restored = population();
    drive(&mut restored, 1.0);
    restored.restore(&blob).unwrap();
    assert_eq!(restored.clock(), initial.clock());
    assert_eq!(restored.snapshot().unwrap(), blob);

    assert_eq!(
        Ipbt::builder(space(), 1024, 1000.0, 1.0)
            .oversample(1)
            .build()
            .unwrap()
            .members(),
        1024
    );
    assert_eq!(
        Ipbt::builder(space(), 2, 1000.0, 1.0)
            .step_multiplier(1.0)
            .build()
            .unwrap()
            .members(),
        2
    );
}

#[test]
fn snapshot_rejects_a_start_report_outside_a_start_evaluation() {
    let mut p = population();
    drive(&mut p, 1.0);
    let blob = p.snapshot().unwrap();
    let mut decoded: Snapshot = blob.decode().unwrap();
    decoded.state.members[p.active()[0]].start = Some(Report::Valid(0.0));
    let malformed = StateBlob::encode("atune.ipbt", 1, &decoded).unwrap();
    assert!(p.restore(&malformed).is_err());
    assert_eq!(p.snapshot().unwrap(), blob);
}

#[test]
fn invalid_fitness_never_donates_archives_or_adds_rows() {
    let mut p = population();
    for slot in 0..16 {
        p.report_start(slot, 0.0).unwrap();
        let (fitness, feasible) = match slot {
            15 => (f64::NAN, Feasibility::Feasible),
            14 => (1e6, Feasibility::Infeasible),
            _ => (linalg::count_as_f64(slot), Feasibility::Feasible),
        };
        p.report(slot, fitness, feasible).unwrap();
    }
    let actions = p.decide().unwrap();
    assert!(actions.contains(&Action::Retire { slot: 14 }));
    assert!(actions.contains(&Action::Retire { slot: 15 }));
    assert!(
        actions
            .iter()
            .all(|a| !matches!(a, Action::Copy { donor: 14 | 15, .. }))
    );
    assert_eq!(p.state.rows.len(), 18); // eight survivor start/end pairs plus two explores
    let active = p.active();
    for slot in active {
        p.report(slot, f64::INFINITY, Feasibility::Feasible)
            .unwrap();
    }
    let rows = p.state.rows.len();
    let actions = p.decide().unwrap();
    assert_eq!(actions, []);
    assert_eq!(p.state.rows.len(), rows);
    assert_eq!(p.best(), None);
}

#[test]
fn fractional_and_oversampled_terminal_budgets_terminate_exactly() {
    for (budget, step) in [(1.5, 1.0), (2.5, 1.0), (1.0, 1.0), (0.1, 0.09)] {
        let mut p = Ipbt::builder(space(), 2, budget, step).build().unwrap();
        let mut rounds = 0;
        while let Some(round) = p.round() {
            assert!(round.step > 0.0);
            drive(&mut p, f64::from(rounds));
            rounds += 1;
            assert!(rounds < 10);
        }
        assert_eq!(p.clock(), budget);
    }
}

#[test]
fn end_to_end_synthetic_learners_spend_budget_and_keep_best_checkpoint() {
    assert_synthetic_learners_spend_budget_and_keep_best_checkpoint();
}

fn assert_synthetic_learners_spend_budget_and_keep_best_checkpoint() {
    let mut p = Ipbt::builder(space(), 4, 50.0, 1.0)
        .seed(11)
        .history(12)
        .build()
        .unwrap();
    let mut weights = vec![0.0_f64; p.slots()];
    let mut archived = Vec::new();
    let mut charged = 0.0;
    while let Some(round) = p.round() {
        apply_synthetic_round(&mut p, &round, &mut weights, &mut archived, &mut charged);
    }
    assert_eq!(charged, 50.0);
    assert_eq!(p.clock(), 50.0);
    match p.best().unwrap() {
        Best::Member { slot, fitness } => {
            assert_eq!(weights[slot], fitness);
            assert!(archived.iter().all(|&(_, f)| f <= fitness));
        }
        Best::Archived { restart, fitness } => assert!(archived.contains(&(restart, fitness))),
    }
}

fn apply_synthetic_round(
    p: &mut Ipbt,
    round: &Round,
    weights: &mut [f64],
    archived: &mut Vec<(u32, f64)>,
    charged: &mut f64,
) {
    *charged +=
        round.step * linalg::count_as_f64(round.slots.len()) / linalg::count_as_f64(p.members());
    for &slot in &round.slots {
        update_synthetic_learner(p, round, slot, weights);
    }
    apply_synthetic_actions(p.decide().unwrap(), weights, archived);
}

fn update_synthetic_learner(p: &mut Ipbt, round: &Round, slot: usize, weights: &mut [f64]) {
    if round.evaluate_start {
        p.report_start(slot, weights[slot]).unwrap();
    }
    let x = p.params(slot).unwrap().get("x").unwrap().as_f64().unwrap();
    weights[slot] += round.step * (1.0 - (x - 0.37).powi(2));
    p.report(slot, weights[slot], Feasibility::Feasible)
        .unwrap();
}

fn apply_synthetic_actions(
    actions: Vec<Action>,
    weights: &mut [f64],
    archived: &mut Vec<(u32, f64)>,
) {
    for action in actions {
        match action {
            Action::Copy { recipient, donor } => weights[recipient] = weights[donor],
            Action::Reinit {
                slot,
                shrink,
                perturb,
            } => {
                weights[slot] = shrink * weights[slot] + perturb * 0.01;
            }
            Action::Archive { slot, restart } => archived.push((restart, weights[slot])),
            Action::Retire { .. } => {}
        }
    }
}

#[test]
fn default_restart_has_exact_uniform_prefix_and_bo_box() {
    let mut p = population();
    for _ in 0..3 {
        drive(&mut p, 1.0);
    }
    let (data, centre, context) = p.restart_data();
    assert_eq!(context, 0.0);
    assert_eq!(data.len(), 8);
    let mut rng = seed::rng_from_seed(seed::seed_for(7, 4, Stream::Scheduler));
    let donors = p.donors(&p.rank());
    for i in 0..p.slots() {
        if !donors.contains(&i) {
            let _ = rng.random_range(0..donors.len());
        }
    }
    let expected: Vec<Assignment> = (0..8).map(|_| p.uniform(&mut rng).unwrap().0).collect();
    drive(&mut p, 1.0);
    for (i, params) in expected.iter().enumerate() {
        assert_eq!(p.params(i).unwrap(), params);
    }
    for member in &p.state.members[8..16] {
        assert!((member.theta[0] - centre[0]).abs() <= 0.2);
    }
}

#[test]
fn no_improvement_uses_the_uniform_fallback_and_restores_its_snapshot() {
    let mut p = population();
    for i in 0..16 {
        p.report_start(i, f64::NAN).unwrap();
        p.report(i, linalg::count_as_f64(i), Feasibility::Feasible)
            .unwrap();
    }
    let actions = p.decide().unwrap();
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(a, Action::Copy { .. }))
            .count(),
        2
    );
    let blob = p.snapshot().unwrap();
    let mut restored = population();
    restored.restore(&blob).unwrap();
    assert_eq!(restored.snapshot().unwrap(), blob);
    assert_eq!(drive(&mut p, 1.0), drive(&mut restored, 1.0));
    assert_eq!(p.snapshot().unwrap(), restored.snapshot().unwrap());
}

#[test]
fn small_populations_retain_python_zero_top_slice_and_ties_even() {
    assert_eq!(super::rounded_count(0.25, 2), 0);
    assert_eq!(super::rounded_count(0.25, 6), 2);
    let mut p = Ipbt::builder(space(), 2, 100.0, 1.0)
        .oversample(1)
        .patience(1)
        .build()
        .unwrap();
    drive(&mut p, 1.0);
    assert_eq!(p.donors(&p.rank()).len(), 2);
    let actions = drive(&mut p, 1.0);
    assert_eq!(p.restarts(), 1);
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(a, Action::Copy { .. }))
            .count(),
        0
    );
}

#[test]
fn odd_population_half_quantile_keeps_overlapping_top_and_bottom() {
    let mut p = Ipbt::builder(space(), 3, 100.0, 1.0)
        .oversample(1)
        .quantile(0.5)
        .build()
        .unwrap();
    for slot in 0..3 {
        p.report_start(slot, 0.0).unwrap();
        p.report(slot, linalg::count_as_f64(slot), Feasibility::Feasible)
            .unwrap();
    }
    let actions = p.decide().unwrap();
    let copies: Vec<(usize, usize)> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Copy { recipient, donor } => Some((*recipient, *donor)),
            _ => None,
        })
        .collect();
    assert_eq!(copies.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 1]);
    assert!(copies.iter().all(|c| [1, 2].contains(&c.1)));
}

#[test]
fn signed_zero_fitness_ties_rank_by_slot() {
    let mut p = Ipbt::builder(space(), 4, 100.0, 1.0)
        .oversample(1)
        .build()
        .unwrap();
    for slot in 0..4 {
        p.report_start(slot, 0.0).unwrap();
        p.report(
            slot,
            if slot % 2 == 0 { 0.0 } else { -0.0 },
            Feasibility::Feasible,
        )
        .unwrap();
    }
    let actions = p.decide().unwrap();
    assert_eq!(
        actions,
        [Action::Copy {
            recipient: 0,
            donor: 3
        }]
    );
}

#[test]
fn initial_round_applies_floor_split_before_oversampled_cost() {
    // At time zero: 13 % 8 != 0 and 2*8 > 13, so floor(13/2)=6.
    // Oversampling charges 12. The once-only split leaves a final step of 1.
    let mut p = Ipbt::builder(space(), 2, 13.0, 8.0).build().unwrap();
    assert_eq!(p.round().unwrap().step, 6.0);
    drive(&mut p, 1.0);
    assert_eq!(p.clock(), 12.0);
    assert_eq!(p.round().unwrap().step, 1.0);
    drive(&mut p, 2.0);
    assert_eq!(p.clock(), 13.0);
    assert_eq!(p.round(), None);
}

#[test]
fn from_feasible_maps_the_bool_boundary_onto_the_enum() {
    assert_eq!(
        Feasibility::from_feasible(true),
        Feasibility::Feasible,
        "a feasible bool is a feasible report"
    );
    assert_eq!(
        Feasibility::from_feasible(false),
        Feasibility::Infeasible,
        "an infeasible bool is an infeasible report"
    );
}

/// Pins the snapshot bytes to the encoding of an owned copy of the state, so
/// serializing borrowed fields cannot change the persisted blob.
#[test]
fn snapshot_bytes_match_an_owned_copy_of_the_state() {
    let mut p = population();
    for _ in 0..3 {
        drive(&mut p, 1.0);
    }
    let owned = Snapshot {
        config: p.config.clone(),
        state: p.state.clone(),
    };
    let expected = StateBlob::encode("atune.ipbt", 1, &owned).unwrap();
    assert_eq!(p.snapshot().unwrap(), expected);
}

#[test]
fn no_improvement_rows_use_uniform_fallback_and_random_labels() {
    let mut p = population();
    for i in 0..16 {
        p.report_start(i, f64::NAN).unwrap();
        p.report(i, linalg::count_as_f64(i), Feasibility::Feasible)
            .unwrap();
    }
    let actions = p.decide().unwrap();
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(a, Action::Copy { .. }))
            .count(),
        2
    );
    assert_eq!(p.training_rows().len(), 0);
    assert_eq!(p.state.rows.iter().filter(|r| !r.bo).count(), 2);
    assert_eq!(p.state.rows.iter().filter(|r| r.bo).count(), 8);
    let mut restored = population();
    restored.restore(&p.snapshot().unwrap()).unwrap();
    assert_eq!(p.state, restored.state);
}
