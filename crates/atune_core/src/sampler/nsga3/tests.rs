//! Hand-calculated expected values and behavior tests for the NSGA-III sampler.

#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "tests count in `f64` and round lattice coordinates"
)]
#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::super::niching;
use super::{
    DEFAULT_DIVIDING_PARAMETER, Individual, MAX_REFERENCE_POINTS, Nsga3, Nsga3State, Params,
};
use crate::error::Error;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::sampler::genetic::FitnessCache;
use crate::sampler::nsga2::{DEFAULT_POPULATION_SIZE, MAX_POPULATION_SIZE};
use crate::sampler::{Random, Sampler, nsga2};
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::study::Direction::{self, Maximize, Minimize};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use crate::view::StudyView;
use core::f64::consts;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::{BTreeMap, BTreeSet};

const STUDY: StudyId = StudyId::new(1);

fn unit_space(dim: usize) -> SpaceSchema {
    SpaceSchema::try_new((0..dim).map(|k| {
        ParamSpec::try_new(
            format!("x{k:02}"),
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()
    }))
    .unwrap()
}

fn view(space: &SpaceSchema, directions: Vec<Direction>) -> StudyView {
    StudyView::new(STUDY, directions, Some(space.clone()))
}

fn meta(number: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(100 + number), TrialNumber::new(number), 42)
}

fn completed(number: u64, params: &Assignment, values: Vec<f64>) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(100 + number),
        TrialNumber::new(number),
        STUDY,
        0,
    );
    trial.state = TrialState::Complete;
    trial.params = params.clone();
    trial.values = Some(values);
    trial
}

fn genome(space: &SpaceSchema, assignment: &Assignment) -> Vec<f64> {
    space
        .iter()
        .map(|spec| {
            assignment
                .get(spec.name())
                .and_then(ParamValue::as_f64)
                .unwrap()
        })
        .collect()
}

/// DTLZ2 (Deb, Thiele, Laumanns & Zitzler 2002) with three objectives: the
/// front is the positive octant of the unit sphere, reached when every
/// distance variable `x_2..` is `½` (`g = 0`).
fn dtlz2(genes: &[f64]) -> (Vec<f64>, f64) {
    let half_pi = consts::FRAC_PI_2;
    let distance: f64 = genes.iter().skip(2).map(|gene| (gene - 0.5).powi(2)).sum();
    let radius = 1.0 + distance;
    let (theta, phi) = (genes[0] * half_pi, genes[1] * half_pi);
    (
        vec![
            radius * theta.cos() * phi.cos(),
            radius * theta.cos() * phi.sin(),
            radius * theta.sin(),
        ],
        distance,
    )
}

// =========================================================================
// Reference points
// =========================================================================

#[test]
fn das_dennis_is_the_simplex_lattice() {
    assert_eq!(niching::das_dennis_count(3, 3), Some(10));
    assert_eq!(niching::das_dennis_count(3, 12), Some(91));
    assert_eq!(niching::das_dennis_count(5, 6), Some(210));
    assert_eq!(niching::das_dennis_count(2, 4), Some(5));
    assert_eq!(niching::das_dennis_count(0, 4), Some(0));

    for (m, p) in [(2_usize, 4_usize), (3, 3), (3, 12), (4, 5)] {
        let points = niching::das_dennis(m, p);
        assert_eq!(
            Some(points.len()),
            niching::das_dennis_count(m, p),
            "m {m} p {p}"
        );
        let mut distinct = BTreeSet::new();
        for point in &points {
            assert_eq!(point.len(), m);
            assert!((point.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            for coordinate in point {
                let scaled = coordinate * p as f64;
                assert!(coordinate >= &0.0 && (scaled - scaled.round()).abs() < 1e-9);
            }
            distinct.insert(
                point
                    .iter()
                    .map(|c| (c * p as f64).round() as u64)
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(distinct.len(), points.len(), "no duplicates");
    }
    // The two-objective lattice at four divisions, in its documented order.
    assert_eq!(
        niching::das_dennis(2, 4),
        vec![
            vec![1.0, 0.0],
            vec![0.75, 0.25],
            vec![0.5, 0.5],
            vec![0.25, 0.75],
            vec![0.0, 1.0]
        ]
    );
    assert_eq!(niching::das_dennis(1, 3), vec![vec![1.0]]);
    assert_eq!(niching::das_dennis(3, 0), [] as [Vec<f64>; 0]);
}

#[test]
fn an_oversized_lattice_is_built_with_fewer_divisions() {
    // Ten objectives at twelve divisions would be C(21, 12) = 293 930 points.
    let points = niching::default_reference_points(10, 12, MAX_REFERENCE_POINTS);
    assert!(points.len() <= MAX_REFERENCE_POINTS);
    // C(10 + 5 − 1, 5) = 2002 fits, C(15, 6) = 5005 does not.
    assert_eq!(points.len(), 2002);
    // One division is the floor: the axis directions, even past the cap.
    assert_eq!(niching::default_reference_points(3, 7, 2).len(), 3);
    let nsga3 = Nsga3::new();
    assert_eq!(nsga3.dividing_parameter(), DEFAULT_DIVIDING_PARAMETER);
    assert_eq!(nsga3.reference_points(3).len(), 10);
}

// =========================================================================
// Normalization, association, niching — hand-worked
// =========================================================================

/// Three points on the line `x + y = 2`, shifted by `(1, 1)`. Ideal point
/// `(1, 1)`; extreme points `(3, 1) → (2, 0)` for axis 0 and `(1, 3) → (0, 2)`
/// for axis 1; the line through them has intercepts `2`, so the normalized
/// points are `(0, 1)`, `(1, 0)`, `(½, ½)`.
#[test]
fn normalization_is_the_hand_worked_intercept_rescale() {
    let mut objectives = vec![vec![1.0, 3.0], vec![3.0, 1.0], vec![2.0, 2.0]];
    niching::normalize(&mut objectives);
    let expected = [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]];
    for (row, want) in objectives.iter().zip(expected) {
        for (got, want) in row.iter().zip(want) {
            assert!((got - want).abs() < 1e-12, "{objectives:?}");
        }
    }

    // A degenerate set — the ideal point is itself a member, so it is the
    // extreme point of both axes and the system is singular — takes the
    // per-axis maximum instead: (2, 4) → (1, 1).
    let mut degenerate = vec![vec![0.0, 0.0], vec![1.0, 2.0], vec![2.0, 4.0]];
    niching::normalize(&mut degenerate);
    assert_eq!(
        degenerate,
        vec![vec![0.0, 0.0], vec![0.5, 0.5], vec![1.0, 1.0]]
    );
}

/// The extreme-point hyperplane can have different intercepts from each
/// axis maximum; normalization must use the solved intercepts when they are
/// positive. The extreme rows `(6, 10⁻⁶)` and `(1, 8·10⁻⁶)` give inverse
/// intercepts `(7/47, 5/(47·10⁻⁶))`.
#[test]
fn normalization_uses_the_solved_intercepts_when_they_are_positive() {
    let mut objectives = vec![
        vec![10.0, 0.0],
        vec![6.0, 1.0e-6],
        vec![1.0, 8.0e-6],
        vec![0.0, 2.0e6],
    ];
    niching::normalize(&mut objectives);

    assert!(
        (objectives[1][0] - 42.0 / 47.0).abs() < 1.0e-12,
        "{objectives:?}"
    );
    assert!(
        (objectives[1][1] - 5.0 / 47.0).abs() < 1.0e-12,
        "{objectives:?}"
    );
    assert!(
        (objectives[2][0] - 7.0 / 47.0).abs() < 1.0e-12,
        "{objectives:?}"
    );
    assert!(
        (objectives[2][1] - 40.0 / 47.0).abs() < 1.0e-12,
        "{objectives:?}"
    );
}

/// The extreme rows differ by one ULP and the last pivot is at the solver's
/// `n·ε·scale` singularity threshold, so normalization falls back to maxima.
#[test]
fn normalization_falls_back_for_extremes_at_the_rank_threshold() {
    let delta = f64::EPSILON;
    let mut objectives = vec![
        vec![2.0e6, 0.0],
        vec![1.0, 1.0 + delta],
        vec![1.0 + delta, 1.0],
        vec![0.0, 2.0e6],
    ];
    niching::normalize(&mut objectives);

    assert_eq!(objectives[0], vec![1.0, 0.0]);
    assert_eq!(objectives[3], vec![0.0, 1.0]);
}

/// Finite source objectives spanning the full f64 range normalize to the
/// same hand-computed tradeoff coordinates as their unit-scale counterparts.
#[test]
fn normalization_keeps_full_finite_range_values_finite() {
    let max = f64::MAX;
    assert!(
        (max - (-max)).is_infinite(),
        "the input range must overflow subtraction"
    );
    let mut objectives = vec![vec![-max, max], vec![0.0, 0.0], vec![max, -max]];
    niching::normalize(&mut objectives);

    let expected = [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]];
    for (row, want) in objectives.iter().zip(expected) {
        for (got, want) in row.iter().zip(want) {
            assert!(got.is_finite(), "normalization produced {objectives:?}");
            assert!(
                (got - want).abs() <= 8.0 * f64::EPSILON,
                "expected {want}, got {got}; normalized rows {objectives:?}"
            );
        }
    }

    // A huge axis must not erase an independently scaled but finite axis.
    let mut cross_axis = vec![
        vec![-max, 1.0e-200],
        vec![0.0, 2.0e-200],
        vec![max, 3.0e-200],
    ];
    niching::normalize(&mut cross_axis);
    assert!(cross_axis.iter().flatten().all(|value| value.is_finite()));
    assert!(cross_axis[0][1] < cross_axis[1][1] && cross_axis[1][1] < cross_axis[2][1]);
    for row in &cross_axis {
        assert!((row[1] - row[0]).abs() < 1.0e-8, "{cross_axis:?}");
    }

    // Scaling an overflowing axis must not round adjacent finite values on a
    // normally scaled axis together before per-axis normalization.
    let low: f64 = 1.0e-308;
    let middle: f64 = 2.0e-308;
    let high = f64::from_bits(middle.to_bits() + 1);
    let mut adjacent_axis = vec![vec![-max, low], vec![0.0, middle], vec![max, high]];
    niching::normalize(&mut adjacent_axis);
    let expected_middle = (middle - low) / (high - low);
    assert!(
        adjacent_axis[1][1] < adjacent_axis[2][1],
        "adjacent finite cross-axis values collapsed: {adjacent_axis:?}"
    );
    assert!((adjacent_axis[1][1] - expected_middle).abs() <= 8.0 * f64::EPSILON);
    assert!((adjacent_axis[2][1] - 1.0).abs() <= 8.0 * f64::EPSILON);
}

#[test]
fn normalization_keeps_subnormal_axes_finite_when_the_inverse_overflows() {
    let least = f64::from_bits(1);
    let mut objectives = vec![
        vec![0.0, 0.0],
        vec![0.0, 2.0 * least],
        vec![0.0, 3.0 * least],
    ];
    niching::normalize(&mut objectives);

    assert!(
        objectives.iter().flatten().all(|value| value.is_finite()),
        "subnormal normalization produced {objectives:?}"
    );
    assert_eq!(
        objectives,
        vec![vec![0.0, 0.0], vec![0.0, 2.0 / 3.0], vec![0.0, 1.0]]
    );
}

/// Public seeded callbacks preserve the normal-scale survivors when all
/// finite objective values are uniformly moved near the f64 limit.
#[test]
fn public_survival_is_invariant_to_finite_uniform_objective_scaling() {
    let survivors = |scale: f64| {
        let space = unit_space(1);
        let study = view(&space, vec![Minimize, Minimize]);
        let sampler = Nsga3::try_new_with_population_size(4).unwrap();
        let objective_values = [-1.0, -0.5, 0.0, 0.5, 1.0, -0.75, 0.25, 0.75];
        for (number, x) in objective_values.into_iter().enumerate() {
            let params = sampler
                .sample_relative(&study, &meta(number as u64), &space)
                .unwrap();
            sampler
                .after_trial(
                    &study,
                    &completed(number as u64, &params, vec![x * scale, -x * scale]),
                )
                .unwrap();
        }
        assert_eq!(sampler.generation(), 2);
        sampler.elite_values()
    };

    let normal = survivors(1.0);
    let extreme = survivors(1.0e308);
    let extreme_unscaled: Vec<Vec<f64>> = extreme
        .iter()
        .map(|row| row.iter().map(|value| value / 1.0e308).collect())
        .collect();
    assert_eq!(extreme_unscaled, normal);
}

/// Public sampler callbacks retain scale invariance when one objective is
/// maximized and represented by its negated minimization coordinate.
#[test]
fn public_survival_is_scale_invariant_with_a_maximized_objective() {
    let survivors = |scale: f64| {
        let space = unit_space(1);
        let study = view(&space, vec![Minimize, Maximize]);
        let sampler = Nsga3::try_new_with_population_size(4).unwrap();
        let objective_values = [-1.0, -0.5, 0.0, 0.5, 1.0, -0.75, 0.25, 0.75];
        for (number, x) in objective_values.into_iter().enumerate() {
            let params = sampler
                .sample_relative(&study, &meta(number as u64), &space)
                .unwrap();
            sampler
                .after_trial(
                    &study,
                    &completed(number as u64, &params, vec![x * scale, x * scale]),
                )
                .unwrap();
        }
        assert_eq!(sampler.generation(), 2);
        sampler.elite_values()
    };

    let normal = survivors(1.0);
    let extreme = survivors(1.0e308);
    let extreme_unscaled: Vec<Vec<f64>> = extreme
        .iter()
        .map(|row| row.iter().map(|value| value / 1.0e308).collect())
        .collect();
    assert_eq!(extreme_unscaled, normal);
}

#[test]
fn association_is_the_perpendicular_distance_to_the_ray() {
    let references = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]];
    let association = niching::associate(
        &[
            vec![1.0, 0.0],
            vec![1.0, 1.0],
            vec![0.2, 0.9],
            vec![3.0, 0.0],
        ],
        &references,
    );
    assert_eq!(association[0], (0, 0.0));
    assert_eq!(association[1].0, 2);
    assert!(association[1].1.abs() < 1e-12);
    // (0.2, 0.9) is 0.2 from the y-axis ray; from the diagonal it is
    // |0.2 − 0.9|/√2 ≈ 0.495.
    assert_eq!(association[2].0, 1);
    assert!((association[2].1 - 0.2).abs() < 1e-12);
    // Only direction matters: (3, 0) sits on the x-axis ray.
    assert_eq!(association[3], (0, 0.0));
}

/// The least-crowded reference point is served first, and an empty niche
/// takes its *closest* candidate.
#[test]
fn niching_serves_the_emptiest_reference_point_first() {
    // Rows 0..2 are accepted and both sit on reference 0. The front: two
    // candidates on reference 0, two on reference 1 (distances 0.3 and 0.1).
    let association = vec![(0, 0.0), (0, 0.1), (0, 0.05), (0, 0.2), (1, 0.3), (1, 0.1)];
    for seed in 0..16 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let one = niching::niche_select(&association, 2, 1, &mut rng);
        assert_eq!(one, vec![5], "reference 1 is empty: its closest candidate");

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let two = niching::niche_select(&association, 2, 2, &mut rng);
        assert_eq!(two[0], 5);
        // Reference 1 now holds one, reference 0 two: reference 1 again.
        assert_eq!(two[1], 4);

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let all = niching::niche_select(&association, 2, 4, &mut rng);
        assert_eq!(
            all.iter().copied().collect::<BTreeSet<_>>(),
            BTreeSet::from([2, 3, 4, 5])
        );
    }
}

/// A whole survival worked by hand: eight mutually non-dominated points on
/// `x + y = 1`, four places, the four Das–Dennis rays at three divisions. Each
/// ray keeps its closest point, whatever order the niche draws visit them in.
#[test]
fn survival_keeps_one_member_per_reference_direction() {
    let member = |x: f64, y: f64| Individual {
        genes: vec![0.5],
        values: vec![x, y],
        constraints: vec![],
    };
    let pool = [
        (0.0, 1.0),
        (0.1, 0.9),
        (0.33, 0.67),
        (0.35, 0.65),
        (0.66, 0.34),
        (0.7, 0.3),
        (1.0, 0.0),
        (0.95, 0.05),
    ];
    let references = niching::das_dennis(2, 3);
    for seed in 0..8 {
        let mut state = Nsga3State {
            population_size: 4,
            dim: 1,
            n_objectives: 2,
            survival_seed: Some(seed),
            elite: pool[..4].iter().map(|&(x, y)| member(x, y)).collect(),
            offspring: pool[4..].iter().map(|&(x, y)| member(x, y)).collect(),
            ..Nsga3State::default()
        };
        state.survive(&[Minimize, Minimize], &references);
        let survivors: Vec<Vec<f64>> = state.elite.iter().map(|m| m.values.clone()).collect();
        assert_eq!(
            survivors,
            vec![
                vec![0.0, 1.0],
                vec![0.33, 0.67],
                vec![0.66, 0.34],
                vec![1.0, 0.0]
            ],
            "seed {seed}"
        );
        assert_eq!(state.generation, 1);
        assert_eq!(state.offspring, [] as [Individual; 0]);
    }
}

/// A maximized objective is negated before normalization, so the mirrored
/// problem keeps the mirrored survivors.
#[test]
fn survival_reads_a_maximized_objective_in_its_own_direction() {
    let member = |x: f64, y: f64| Individual {
        genes: vec![0.5],
        values: vec![x, y],
        constraints: vec![],
    };
    let pool = [
        (0.0, -1.0),
        (0.1, -0.9),
        (0.33, -0.67),
        (0.35, -0.65),
        (0.66, -0.34),
        (0.7, -0.3),
        (1.0, 0.0),
        (0.95, -0.05),
    ];
    let mut state = Nsga3State {
        population_size: 4,
        dim: 1,
        n_objectives: 2,
        survival_seed: Some(3),
        elite: pool[..4].iter().map(|&(x, y)| member(x, y)).collect(),
        offspring: pool[4..].iter().map(|&(x, y)| member(x, y)).collect(),
        ..Nsga3State::default()
    };
    state.survive(&[Minimize, Maximize], &niching::das_dennis(2, 3));
    let survivors: Vec<Vec<f64>> = state.elite.iter().map(|m| m.values.clone()).collect();
    assert_eq!(
        survivors,
        vec![
            vec![0.0, -1.0],
            vec![0.33, -0.67],
            vec![0.66, -0.34],
            vec![1.0, 0.0]
        ]
    );
}

/// Feasibility outranks the objectives, exactly as in NSGA-II.
#[test]
fn survival_prefers_feasible_individuals() {
    let member = |f1: f64, f2: f64, constraint: f64| Individual {
        genes: vec![0.5],
        values: vec![f1, f2],
        constraints: vec![constraint],
    };
    let mut state = Nsga3State {
        population_size: 2,
        dim: 1,
        n_objectives: 2,
        elite: vec![member(0.0, 0.0, 5.0), member(0.1, 0.1, 3.0)],
        offspring: vec![member(8.0, 9.0, -1.0), member(9.0, 8.0, -1.0)],
        ..Nsga3State::default()
    };
    state.survive(&[Minimize, Minimize], &niching::das_dennis(2, 3));
    let survivors: Vec<Vec<f64>> = state.elite.iter().map(|m| m.values.clone()).collect();
    assert_eq!(survivors, vec![vec![8.0, 9.0], vec![9.0, 8.0]]);
}

// =========================================================================
// The sampler as a whole
// =========================================================================

#[test]
fn construction_validates_its_settings() {
    assert_eq!(Nsga3::new().population_size(), DEFAULT_POPULATION_SIZE);
    assert_eq!(Nsga3::default().population_size(), DEFAULT_POPULATION_SIZE);
    assert_eq!(Nsga3::new().generation(), 0);
    assert_eq!(Nsga3::new().elite_values(), [] as [Vec<f64>; 0]);
    for bad in [0, 1, MAX_POPULATION_SIZE + 1] {
        assert!(matches!(
            Nsga3::try_new_with_population_size(bad),
            Err(Error::InvalidSpace(_))
        ));
    }
    let _ = Nsga3::new()
        .with_dividing_parameter(0)
        .expect_err("zero divisions refused");
    assert_eq!(
        Nsga3::new()
            .with_dividing_parameter(12)
            .unwrap()
            .reference_points(3)
            .len(),
        91
    );
    for bad in [
        vec![],
        vec![vec![]],
        vec![vec![1.0, 0.0], vec![1.0]],
        vec![vec![f64::NAN, 1.0]],
        vec![vec![0.0, 0.0]],
        vec![vec![1.0]; MAX_REFERENCE_POINTS + 1],
    ] {
        let _ = Nsga3::new()
            .with_reference_points(bad)
            .expect_err("invalid reference points refused");
    }
    let tuned = Nsga3::new()
        .with_crossover_eta(-1.0)
        .with_mutation_eta(5.0)
        .with_swapping_prob(2.0)
        .with_mutation_rate(f64::NAN);
    assert_eq!(tuned.crossover_eta(), nsga2::DEFAULT_CROSSOVER_ETA);
    assert_eq!(tuned.mutation_eta(), 5.0);
    assert_eq!(tuned.swapping_prob(), 1.0);
}

#[test]
fn reference_points_of_the_wrong_width_are_a_typed_error() {
    let space = unit_space(2);
    let study = view(&space, vec![Minimize, Minimize, Minimize]);
    let nsga3 = Nsga3::new()
        .with_reference_points(vec![vec![1.0, 0.0], vec![0.0, 1.0]])
        .unwrap();
    let err = nsga3
        .sample_relative(&study, &meta(0), &space)
        .expect_err("two-coordinate points for three objectives");
    assert!(
        matches!(err, Error::Sampler(ref m) if m.contains("3 objectives")),
        "{err:?}"
    );

    let one_objective_study = view(&space, vec![Minimize]);
    let err = nsga3
        .sample_relative(&one_objective_study, &meta(0), &space)
        .expect_err("two-coordinate points for one objective");
    assert!(
        matches!(err, Error::Sampler(ref m) if m.contains("1 objectives")),
        "{err:?}"
    );
}

#[test]
fn every_sampled_value_is_in_its_support() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("lin", Distribution::try_new_with_float(-2.5, 6.0).unwrap()).unwrap(),
        ParamSpec::try_new(
            "log",
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("int", Distribution::try_new_with_int(-7, 7).unwrap()).unwrap(),
        ParamSpec::try_new(
            "cat",
            Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("flag", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap();
    let study = view(&space, vec![Minimize, Minimize]);
    let nsga3 = Nsga3::try_new_with_population_size(4).unwrap();
    for number in 0..24_u64 {
        let assignment = nsga3
            .sample_relative(&study, &meta(number), &space)
            .unwrap();
        for spec in &space {
            assert!(
                spec.distribution()
                    .contains(assignment.get(spec.name()).unwrap())
            );
        }
        let lin = assignment.get("lin").and_then(ParamValue::as_f64).unwrap();
        let int = assignment.get("int").and_then(ParamValue::as_i64).unwrap() as f64;
        nsga3
            .after_trial(&study, &completed(number, &assignment, vec![lin, -int]))
            .unwrap();
    }
    assert_eq!(nsga3.generation(), 6);
    // A spaceless study routes everything through the uniform fallback.
    let empty = nsga3
        .sample_relative(
            &StudyView::new(STUDY, vec![Minimize], None),
            &meta(99),
            &SpaceSchema::new(),
        )
        .unwrap();
    assert_eq!(empty.len(), 0, "a spaceless study binds nothing relatively");
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    assert_eq!(
        nsga3
            .sample_independent(&study, &meta(3), "z", &dist)
            .unwrap(),
        Random::new()
            .draw(meta(3).sampler_seed, "z", &dist)
            .unwrap()
    );
}

/// Every evaluated DTLZ2 point as `(objectives, g)`.
type Evaluated = Vec<(Vec<f64>, f64)>;

/// Drives `generations` full generations of DTLZ2 and returns every evaluated
/// point, the sampled trace, and the sampler.
fn run_dtlz2(
    population: usize,
    generations: u64,
    dim: usize,
) -> (Evaluated, Vec<Assignment>, Nsga3) {
    let space = unit_space(dim);
    let study = view(&space, vec![Minimize, Minimize, Minimize]);
    let nsga3 = Nsga3::try_new_with_population_size(population)
        .unwrap()
        .with_dividing_parameter(6)
        .unwrap();
    let mut evaluated = Vec::new();
    let mut trace = Vec::new();
    for number in 0..(population as u64 * generations) {
        let assignment = nsga3
            .sample_relative(&study, &meta(number), &space)
            .unwrap();
        let (values, g) = dtlz2(&genome(&space, &assignment));
        nsga3
            .after_trial(&study, &completed(number, &assignment, values.clone()))
            .unwrap();
        evaluated.push((values, g));
        trace.push(assignment);
    }
    (evaluated, trace, nsga3)
}

/// Same seed, same study: every genome, the generation count and the elite
/// agree bit for bit.
#[test]
fn sampling_is_deterministic_for_a_fixed_seed() {
    let (first, trace, sampler) = run_dtlz2(12, 5, 5);
    let (second, trace2, sampler2) = run_dtlz2(12, 5, 5);
    assert_eq!(trace, trace2);
    assert_eq!(
        first.iter().map(|(v, _)| v.clone()).collect::<Vec<_>>(),
        second.iter().map(|(v, _)| v.clone()).collect::<Vec<_>>()
    );
    assert_eq!(sampler.generation(), 5);
    assert_eq!(sampler.generation(), sampler2.generation());
    assert_eq!(sampler.elite_values(), sampler2.elite_values());
    assert_eq!(sampler.elite_values().len(), 12);
}

/// How many of the `references` directions are the closest direction of at
/// least one near-front point (`g ≤ threshold`).
fn covered_directions(
    points: &[(Vec<f64>, f64)],
    references: &[Vec<f64>],
    threshold: f64,
) -> usize {
    let near: Vec<Vec<f64>> = points
        .iter()
        .filter(|(_, g)| *g <= threshold)
        .map(|(values, _)| values.clone())
        .collect();
    niching::associate(&near, references)
        .into_iter()
        .map(|(reference, _)| reference)
        .collect::<BTreeSet<_>>()
        .len()
}

/// THE COVERAGE ORACLE: on three-objective DTLZ2 (seven variables, so five
/// distance variables), over the same 4200-trial budget, NSGA-III's near-front
/// points (`g ≤ 0.05`) reach far more of the 28 Das–Dennis reference directions
/// (`p = 6`) than uniform random sampling's do.
///
/// Measured at seed 42: NSGA-III `27/28`, random `10/28` (at `g ≤ 0.02`: `19`
/// vs `0`). The floors leave room for a different but sound RNG stream while
/// failing an implementation whose survival loses either convergence (random
/// level) or spread (a population collapsed onto a few rays).
#[test]
fn nsga3_covers_more_reference_directions_than_random_on_dtlz2() {
    const POPULATION: usize = 28;
    const GENERATIONS: u64 = 150;
    const DIM: usize = 7;
    const NEAR_FRONT: f64 = 0.05;

    let references = niching::das_dennis(3, 6);
    assert_eq!(references.len(), 28);
    let (evaluated, _, _) = run_dtlz2(POPULATION, GENERATIONS, DIM);
    let nsga3 = covered_directions(&evaluated, &references, NEAR_FRONT);

    let space = unit_space(DIM);
    let random = Random::new();
    let baseline: Vec<(Vec<f64>, f64)> = (0..POPULATION as u64 * GENERATIONS)
        .map(|number| {
            let x: Vec<f64> = space
                .iter()
                .map(|spec| {
                    random
                        .draw(meta(number).sampler_seed, spec.name(), spec.distribution())
                        .unwrap()
                        .as_f64()
                        .unwrap()
                })
                .collect();
            dtlz2(&x)
        })
        .collect();
    let random_cover = covered_directions(&baseline, &references, NEAR_FRONT);

    assert!(
        nsga3 >= 24,
        "NSGA-III should reach most directions, got {nsga3}/28"
    );
    assert!(
        nsga3 >= random_cover + 12,
        "NSGA-III ({nsga3}) must beat random ({random_cover}) by a clear margin"
    );
}

// =========================================================================
// State persistence
// =========================================================================

#[test]
fn a_restored_sampler_continues_identically() {
    let space = unit_space(4);
    let study = view(&space, vec![Minimize, Minimize, Minimize]);
    let evaluate = |assignment: &Assignment| dtlz2(&genome(&space, assignment)).0;
    let fresh = || Nsga3::try_new_with_population_size(6).unwrap();

    let reference = fresh();
    let mut expected = Vec::new();
    for number in 0..30_u64 {
        let assignment = reference
            .sample_relative(&study, &meta(number), &space)
            .unwrap();
        let values = evaluate(&assignment);
        reference
            .after_trial(&study, &completed(number, &assignment, values))
            .unwrap();
        expected.push(assignment);
    }

    let first = fresh();
    let mut actual = Vec::new();
    for number in 0..13_u64 {
        let assignment = first
            .sample_relative(&study, &meta(number), &space)
            .unwrap();
        let values = evaluate(&assignment);
        first
            .after_trial(&study, &completed(number, &assignment, values))
            .unwrap();
        actual.push(assignment);
    }
    let blob = first.state().unwrap().unwrap();
    drop(first);
    let resumed = fresh();
    resumed.restore_state(&blob).unwrap();
    for number in 13..30_u64 {
        let assignment = resumed
            .sample_relative(&study, &meta(number), &space)
            .unwrap();
        let values = evaluate(&assignment);
        resumed
            .after_trial(&study, &completed(number, &assignment, values))
            .unwrap();
        actual.push(assignment);
    }
    assert_eq!(actual, expected);
    assert_eq!(resumed.generation(), reference.generation());
    assert_eq!(resumed.elite_values(), reference.elite_values());
}

#[test]
fn restore_validates_the_blob() {
    let sampler = Nsga3::try_new_with_population_size(4).unwrap();
    let wrong_kind = StateBlob::new("nsga2", 1, serde_json::json!({}));
    assert!(matches!(
        sampler.restore_state(&wrong_kind),
        Err(Error::Incompatible { ref param, .. }) if param == "sampler state"
    ));

    let other = Nsga3::try_new_with_population_size(6).unwrap();
    let blob = other.state().unwrap().unwrap();
    let err = sampler.restore_state(&blob).unwrap_err();
    assert!(
        matches!(err, Error::Sampler(ref m) if m.contains("population")),
        "{err:?}"
    );

    let bad = Nsga3State {
        population_size: 4,
        dim: 1,
        n_objectives: 2,
        elite: vec![Individual {
            genes: vec![1.5],
            values: vec![0.0, 0.0],
            constraints: vec![],
        }],
        ..Nsga3State::default()
    };
    let blob = StateBlob::encode(super::STATE_KIND, super::STATE_VERSION, &bad).unwrap();
    assert!(matches!(
        sampler.restore_state(&blob),
        Err(Error::Sampler(_))
    ));

    let mut pending = BTreeMap::new();
    pending.insert(3, vec![0.5]);
    let good = Nsga3State {
        population_size: 4,
        dim: 1,
        pending,
        survival_seed: Some(9),
        ..Nsga3State::default()
    };
    let blob = StateBlob::encode(super::STATE_KIND, super::STATE_VERSION, &good).unwrap();
    sampler.restore_state(&blob).unwrap();
    assert_eq!(*sampler.state.lock().unwrap(), good);
    sampler.reseed(1);
}

/// NSGA-III's rank-only breeding ranking is cached like NSGA-II's: reused while
/// the elite is unchanged, recomputed once a generation closes, and every child
/// equals what an empty cache breeds, bit for bit.
#[test]
fn the_fitness_cache_reuses_an_unchanged_elite_and_recomputes_a_closed_generation() {
    let member = |gene: f64, x: f64, y: f64| Individual {
        genes: vec![gene],
        values: vec![x, y],
        constraints: vec![],
    };
    let mut state = Nsga3State {
        population_size: 4,
        dim: 1,
        n_objectives: 2,
        survival_seed: Some(5),
        elite: vec![
            member(0.1, 0.0, 1.0),
            member(0.3, 0.4, 0.4),
            member(0.5, 1.0, 0.0),
            member(0.7, 0.8, 0.9),
        ],
        ..Nsga3State::default()
    };
    let space = unit_space(1);
    let params = Params::new();
    let directions = [Minimize, Minimize];
    let cache = FitnessCache::default();
    let mut seed = 0_u64;
    let mut breed_both = |state: &Nsga3State| {
        for _ in 0..3 {
            seed += 1;
            let mut cached_rng = ChaCha8Rng::seed_from_u64(seed);
            let mut fresh_rng = ChaCha8Rng::seed_from_u64(seed);
            let cached = state.breed(&params, &space, &directions, &cache, &mut cached_rng);
            let fresh = state.breed(
                &params,
                &space,
                &directions,
                &FitnessCache::default(),
                &mut fresh_rng,
            );
            let bits = |child: &[f64]| child.iter().map(|gene| gene.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&cached), bits(&fresh), "seed {seed}");
            assert_eq!(cached_rng.random::<u64>(), fresh_rng.random::<u64>());
        }
        cache.computed()
    };

    assert_eq!(breed_both(&state), 1);
    assert_eq!(breed_both(&state), 1);
    state.offspring = vec![
        member(0.2, 0.1, 0.1),
        member(0.4, 0.2, 0.9),
        member(0.6, 0.9, 0.2),
        member(0.8, 0.5, 0.5),
    ];
    state.survive(&directions, &niching::das_dennis(2, 3));
    assert_eq!(state.generation, 1);
    assert_eq!(breed_both(&state), 2);
    assert_eq!(breed_both(&state), 2);
}

/// **An abandoned reservation releases its job.** The study loop fails a
/// reservation whose claim broke after sampling without calling
/// `after_trial`, so the sampler learns of it only from the view: the next ask
/// drops the job of a trial the view reports failed, and only that one; a
/// trial still running keeps its job.
#[test]
fn a_job_the_view_reports_failed_is_released_at_the_next_ask() {
    let space = unit_space(2);
    let empty = view(&space, vec![Minimize, Minimize]);
    let with_trial_0 = |state: TrialState| {
        let mut view = view(&space, vec![Minimize, Minimize]);
        let mut trial = FrozenTrial::new(TrialId::new(100), TrialNumber::new(0), STUDY, 0);
        trial.state = state;
        view.upsert(trial);
        view
    };

    let running = Nsga3::try_new_with_population_size(4).unwrap();
    running.sample_relative(&empty, &meta(0), &space).unwrap();
    running
        .sample_relative(&with_trial_0(TrialState::Running), &meta(1), &space)
        .unwrap();
    assert_eq!(
        pending_jobs(&running),
        [0, 1],
        "a running trial keeps its job"
    );

    let abandoned = Nsga3::try_new_with_population_size(4).unwrap();
    abandoned.sample_relative(&empty, &meta(0), &space).unwrap();
    abandoned
        .sample_relative(&with_trial_0(TrialState::Failed), &meta(1), &space)
        .unwrap();
    assert_eq!(
        pending_jobs(&abandoned),
        [1],
        "the abandoned trial's job is released"
    );
}

/// Abandoned reservations cannot fill the bounded pending-job map: once the
/// view reports them failed, their jobs no longer count against
/// `MAX_PENDING_JOBS`, so the next ask is served instead of refused with
/// backpressure for the rest of the study.
#[test]
fn abandoned_reservations_cannot_exhaust_the_pending_job_map() {
    let space = unit_space(2);
    let sampler = Nsga3::try_new_with_population_size(4).unwrap();
    let cap = u64::try_from(super::MAX_PENDING_JOBS).unwrap();
    let mut failed = view(&space, vec![Minimize, Minimize]);
    {
        let mut state = sampler.state.lock().unwrap();
        state.dim = space.len();
        for number in 0..cap {
            state.record_job(number, vec![0.5; space.len()]).unwrap();
            let mut trial = FrozenTrial::new(
                TrialId::new(100 + number),
                TrialNumber::new(number),
                STUDY,
                0,
            );
            trial.state = TrialState::Failed;
            failed.upsert(trial);
        }
    }
    sampler
        .sample_relative(&failed, &meta(cap), &space)
        .expect("failed trials' jobs no longer hold the cap");
    assert_eq!(pending_jobs(&sampler), [cap]);
}

/// The trial numbers of the jobs `sampler`'s persisted state holds in flight.
fn pending_jobs(sampler: &Nsga3) -> Vec<u64> {
    let state: Nsga3State = sampler.state().unwrap().unwrap().decode().unwrap();
    state.pending.keys().copied().collect()
}
