//! PED-ANOVA goldens.
//!
//! The load-bearing tests are the three exact goldens computed from the
//! documented closed forms, not from the production function:
//!
//! - [`hand_derived_categorical_golden`] — the 8-trial two-categorical study,
//!   derived longhand in the test body (top set of 4, `pdf_top = [0.7, 0.3]`,
//!   `pdf_local = [0.5, 0.5]`, `pearson = 0.16`, `importance = 0.25^2 * 0.16 =
//!   0.04`), so a wrong quantile, kernel, or Pearson form fails it.
//! - [`numeric_path_golden`] — the 10-trial single-float study, whose importance
//!   Optuna computes as `0.13399993908456437`; exercises the whole numeric
//!   pipeline (linspace grid, `searchsorted`, Scott bandwidth, discrete
//!   truncated-normal mixture).
//! - [`realistic_golden`] — a 40-trial three-parameter study (linear float,
//!   log-float, categorical) whose raw and normalized importances match the
//!   values Optuna 4.9.0 produced.
//!
//! [`cross_check_against_live_optuna`] is the strongest evidence the whole
//! reimplementation is faithful: on a freshly generated mixed-kind study it runs
//! both `atune`'s evaluator and Optuna's `PedAnovaImportanceEvaluator` on the
//! *same* trials and asserts agreement. It is skipped (with a notice) when
//! Optuna is not importable, exactly like the Optuna export round-trip.
//!
//! The opt-in conditional evaluator has its own hand-derived golden
//! ([`conditional_hand_derived_golden`]), a hand-derived branch-presence
//! score with absent-trial dilution
//! ([`conditional_branch_presence_hand_derived_score`]), and a golden from
//! Optuna 5.0.0.dev's conditional PED-ANOVA ([`conditional_optuna_golden`]).
// Design provenance: the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

#![expect(
    clippy::unreadable_literal,
    clippy::too_many_lines,
    clippy::map_unwrap_or,
    clippy::items_after_statements,
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "tests embed verbatim Optuna golden data and cast small test quantities"
)]
#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::{ParamImportance, PedAnova};
use atune_core::error;
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::sampler::Grid;
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, Scale, SpaceSchema};
use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, TrialState};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::{env, iter};

const STUDY: StudyId = StudyId::new(1);

// ---------------------------------------------------------------- helpers

/// A completed single-objective trial carrying `params`, `distributions` and
/// `value`.
fn complete(
    number: u64,
    params: Assignment,
    distributions: BTreeMap<String, Distribution>,
    value: f64,
) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(1000 + number),
        TrialNumber::new(number),
        STUDY,
        0,
    );
    trial.state = TrialState::Complete;
    trial.params = params;
    trial.distributions = distributions;
    trial.values = Some(vec![value]);
    trial
}

/// A minimizing single-objective view over the given trials.
fn view_of(trials: Vec<FrozenTrial>) -> StudyView {
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
    for trial in trials {
        view.upsert(trial);
    }
    view
}

/// A two-objective view over the given trials.
fn multi_view_of(trials: Vec<FrozenTrial>) -> StudyView {
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
    for trial in trials {
        view.upsert(trial);
    }
    view
}

/// `normalized` keeps each parameter's name beside its share of the total.
#[test]
fn normalized_splits_an_all_zero_total_evenly() {
    let zero = |name: &str| ParamImportance {
        name: name.into(),
        importance: 0.0,
    };
    let shares: Vec<f64> = super::normalized(&[zero("a"), zero("b"), zero("c"), zero("d")])
        .into_iter()
        .map(|entry| entry.importance)
        .collect();
    assert_eq!(
        shares,
        vec![0.25; 4],
        "no signal gives every parameter an equal share"
    );
    assert_eq!(
        super::normalized(&[zero("only")])[0].importance,
        1.0,
        "a lone parameter holds the whole share"
    );
    assert!(
        super::normalized(&[]).is_empty(),
        "no parameters, no shares"
    );
}

#[test]
fn normalized_keeps_names_beside_their_shares() {
    let raw = vec![
        ParamImportance {
            name: "lr".into(),
            importance: 3.0,
        },
        ParamImportance {
            name: "depth".into(),
            importance: 1.0,
        },
    ];
    let shares = super::normalized(&raw);
    assert_eq!(
        shares,
        vec![
            ParamImportance {
                name: "lr".into(),
                importance: 0.75,
            },
            ParamImportance {
                name: "depth".into(),
                importance: 0.25,
            },
        ],
        "order and names survive; values sum to one"
    );
}

/// Look a parameter's importance up by name.
fn get(importances: &[ParamImportance], name: &str) -> f64 {
    importances
        .iter()
        .find(|entry| entry.name == name)
        .map(|entry| entry.importance)
        .unwrap_or_else(|| panic!("missing importance for `{name}`; got {importances:?}"))
}

/// Importance's target population follows canonical feasibility before the
/// objective value: an attractive infeasible trial cannot enter the top set
/// ahead of a feasible trial.
#[test]
fn constrained_target_population_excludes_infeasible_objective_winner() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let assignment = |value| {
        let mut params = Assignment::new();
        params.insert("x", ParamValue::F64(value));
        params
    };
    let mut infeasible = complete(
        0,
        assignment(0.0),
        BTreeMap::from([(String::from("x"), dist.clone())]),
        0.0,
    );
    infeasible.constraints = vec![1.0];
    let mut feasible_a = complete(
        1,
        assignment(1.0),
        BTreeMap::from([(String::from("x"), dist.clone())]),
        10.0,
    );
    feasible_a.constraints = vec![-1.0];
    let mut feasible_b = complete(
        2,
        assignment(2.0),
        BTreeMap::from([(String::from("x"), dist)]),
        20.0,
    );
    feasible_b.constraints = vec![-1.0];

    let trials = vec![(&infeasible, 0.0), (&feasible_a, 10.0), (&feasible_b, 20.0)];
    let top = super::evaluator::top_quantile(&trials, Direction::Minimize);
    assert_eq!(top, vec![1, 2]);
}

/// Equal violation is ordered only by trial number. An objective must not
/// break an infeasible constraint tie, or target selection becomes sensitive
/// to a dimension that has not reached feasibility.
#[test]
fn equal_constraint_violation_uses_trial_number_only() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let assignment = |value| {
        let mut params = Assignment::new();
        params.insert("x", ParamValue::F64(value));
        params
    };
    let mut first = complete(
        0,
        assignment(0.0),
        BTreeMap::from([(String::from("x"), dist.clone())]),
        10.0,
    );
    first.constraints = vec![1.0];
    let mut second = complete(
        1,
        assignment(1.0),
        BTreeMap::from([(String::from("x"), dist.clone())]),
        0.0,
    );
    second.constraints = vec![1.0];
    let mut third = complete(
        2,
        assignment(2.0),
        BTreeMap::from([(String::from("x"), dist)]),
        5.0,
    );
    third.constraints = vec![1.0];

    let trials = vec![(&first, 10.0), (&second, 0.0), (&third, 5.0)];
    assert_eq!(
        super::evaluator::top_quantile(&trials, Direction::Minimize),
        vec![0, 1]
    );
}

/// The member boundary is trial-number ordered when an equal-violation group
/// crosses the two-trial floor. Reversing the objectives inside that group
/// must not admit a later trial past the boundary.
#[test]
fn equal_constraint_violation_uses_trial_number_at_cutoff() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let mut rows = Vec::new();
    for number in 0..6u64 {
        let mut params = Assignment::new();
        params.insert("x", ParamValue::F64(number as f64));
        let value = if number == 0 {
            50.0
        } else {
            (6 - number) as f64
        };
        let mut trial = complete(
            number,
            params,
            BTreeMap::from([("x".to_owned(), dist.clone())]),
            value,
        );
        trial.constraints = vec![if number == 0 { 0.5 } else { 1.0 }];
        rows.push(trial);
    }
    let trials: Vec<(&FrozenTrial, f64)> = rows
        .iter()
        .map(|trial| (trial, trial.single_objective_value().unwrap()))
        .collect();

    assert_eq!(
        super::evaluator::top_quantile(&trials, Direction::Minimize),
        vec![0, 1]
    );
}

/// Finite constraint vectors remain ranked when their scalar sums overflow.
#[test]
fn overflowing_constraint_sums_keep_importance_quality_order() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let mut worse_params = Assignment::new();
    worse_params.insert("x", ParamValue::F64(0.0));
    let mut worse = complete(
        0,
        worse_params,
        BTreeMap::from([("x".to_owned(), dist.clone())]),
        0.0,
    );
    worse.constraints = vec![1.5e308, 1.0e308];

    let mut better_params = Assignment::new();
    better_params.insert("x", ParamValue::F64(1.0));
    let mut better = complete(
        1,
        better_params,
        BTreeMap::from([("x".to_owned(), dist.clone())]),
        10.0,
    );
    better.constraints = vec![1.0e308, 1.0e308];

    let mut middle_params = Assignment::new();
    middle_params.insert("x", ParamValue::F64(2.0));
    let mut middle = complete(
        2,
        middle_params,
        BTreeMap::from([("x".to_owned(), dist)]),
        20.0,
    );
    middle.constraints = vec![1.2e308, 1.0e308];

    let trials = vec![(&worse, 0.0), (&better, 10.0), (&middle, 20.0)];
    assert_eq!(
        super::evaluator::top_quantile(&trials, Direction::Minimize),
        vec![1, 2]
    );
}

/// The study-facing importance entry point reads one canonical hydrated
/// snapshot; the raw `StudyView` function remains the compatibility seam.
#[test]
fn snapshot_importance_uses_the_hydrated_population() {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_int(0, 2).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let study = Study::builder()
        .sampler(Arc::new(Grid::try_new(space).unwrap()))
        .budget(Budget::new_with_trials(3))
        .create(StudyConfig::new("snapshot-importance"))
        .unwrap();
    study
        .optimize(|ctx| {
            let x = ctx.suggest_int("x", 0..=2, Scale::Linear)?;
            ctx.record_constraints(if x == 0 { &[1.0] } else { &[-1.0] })?;
            Ok(if x == 0 { 0.0 } else { 10.0 * x as f64 }.into())
        })
        .unwrap();

    let snapshot = study.snapshot().unwrap();
    let hydrated_trials: Vec<(&FrozenTrial, f64)> = snapshot
        .view()
        .completed()
        .filter_map(|trial| trial.single_objective_value().map(|value| (trial, value)))
        .collect();
    assert_eq!(
        super::evaluator::top_quantile(&hydrated_trials, Direction::Minimize),
        vec![1, 2]
    );

    let raw_view = study.view().unwrap();
    let raw_trials: Vec<(&FrozenTrial, f64)> = raw_view
        .completed()
        .filter_map(|trial| trial.single_objective_value().map(|value| (trial, value)))
        .collect();
    assert_eq!(
        super::evaluator::top_quantile(&raw_trials, Direction::Minimize),
        vec![0, 1]
    );
    assert_eq!(
        super::param_importances_snapshot(&snapshot, 0).unwrap(),
        super::param_importances(snapshot.view(), 0).unwrap()
    );
}

/// A completed trial with a finite extra objective is malformed for a
/// single-objective study and must not alter its importances.
#[test]
fn single_objective_importance_rejects_extra_values() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let make = |number: u64, x: f64| {
        let mut params = Assignment::new();
        params.insert("x", ParamValue::F64(x));
        complete(
            number,
            params,
            BTreeMap::from([("x".to_owned(), dist.clone())]),
            x,
        )
    };
    let valid: Vec<FrozenTrial> = (0..6).map(|number| make(number, number as f64)).collect();
    let expected = super::param_importances(&view_of(valid.clone()), 0).unwrap();

    let mut malformed = make(6, 10.0);
    malformed.values = Some(vec![-100.0, 123.0]);
    let mut with_malformed = valid;
    with_malformed.push(malformed);

    assert_eq!(
        super::param_importances(&view_of(with_malformed), 0).unwrap(),
        expected
    );
}

/// A completed trial with a finite third objective is malformed for a
/// two-objective study and must not alter either objective's importances.
#[test]
fn multi_objective_importance_rejects_extra_values() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let make = |number: u64, x: f64| {
        let mut params = Assignment::new();
        params.insert("x", ParamValue::F64(x));
        let mut trial = complete(
            number,
            params,
            BTreeMap::from([("x".to_owned(), dist.clone())]),
            x,
        );
        trial.values = Some(vec![x, 5.0 - x]);
        trial
    };
    let valid: Vec<FrozenTrial> = (0..6).map(|number| make(number, number as f64)).collect();
    let expected_minimize = super::param_importances(&multi_view_of(valid.clone()), 0).unwrap();
    let expected_maximize = super::param_importances(&multi_view_of(valid.clone()), 1).unwrap();

    let mut malformed = make(6, 10.0);
    malformed.values = Some(vec![-100.0, 100.0, 999.0]);
    let mut with_malformed = valid;
    with_malformed.push(malformed);
    let malformed_view = multi_view_of(with_malformed);

    assert_eq!(
        super::param_importances(&malformed_view, 0).unwrap(),
        expected_minimize
    );
    assert_eq!(
        super::param_importances(&malformed_view, 1).unwrap(),
        expected_maximize
    );
}

// --------------------------------------------------- 1. categorical golden

/// The hand-derived closed-form golden.
///
/// Eight trials, two two-choice categoricals: `c1 in {a, b}` decides the
/// objective (`a -> 0`, `b -> 1`), `c2 in {x, y}` is irrelevant. Four `a` and
/// four `b`, with `c2` split evenly inside each.
///
/// Longhand derivation for `c1` (minimize):
/// - Losses sorted: `[0,0,0,0,1,1,1,1]`, `n = 8`. `cutoff_index = ceil(0.1*8) -
///   1 = 0`; `cutoff = max(sorted[1], sorted[0]) = 0`. Keep all with `loss <=
///   0`: the four `c1 = a` trials. `quantile = 4 / 8 = 0.5`.
/// - Top-set `c1` counts `[4, 0]`. Aitchison–Aitken: one occupied kernel
///   `[0.75, 0.25]` (`[0.5,0.5] + 1 on choice 0`, normalized) with mixture
///   weight `4/5`, plus the uniform prior `[0.5, 0.5]` with weight `1/5` ->
///   `pdf_top = [0.7, 0.3]`.
/// - Region `c1` counts `[4, 4]` -> `pdf_local = [0.5, 0.5]`.
/// - `pearson = 0.5*(0.7/0.5 - 1)^2 + 0.5*(0.3/0.5 - 1)^2 = 0.5*0.16 + 0.5*0.16
///   = 0.16`. `importance = 0.5^2 * 0.16 = 0.04`.
///
/// `c2`'s top and region distributions are both `[0.5, 0.5]`, so its Pearson
/// divergence is zero.
#[test]
fn hand_derived_categorical_golden() {
    let c1 = Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap();
    let c2 = Distribution::try_new_with_categorical_labels(["x", "y"]).unwrap();
    // (c1 index, c2 index) for the eight enqueued trials.
    let rows = [
        (0, 0),
        (0, 1),
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (1, 0),
        (1, 1),
    ];
    let trials: Vec<FrozenTrial> = rows
        .iter()
        .enumerate()
        .map(|(number, &(a, b))| {
            let mut params = Assignment::new();
            params.insert("c1", ParamValue::Cat(a));
            params.insert("c2", ParamValue::Cat(b));
            let dists =
                BTreeMap::from([("c1".to_owned(), c1.clone()), ("c2".to_owned(), c2.clone())]);
            let value = if a == 0 { 0.0 } else { 1.0 };
            complete(number as u64, params, dists, value)
        })
        .collect();

    let raw = super::param_importances(&view_of(trials), 0).unwrap();

    // 0.04 up to the `+1e-12` density floor (Optuna reports 0.03999999999992).
    assert!(
        (get(&raw, "c1") - 0.04).abs() < 1e-9,
        "c1 = {}",
        get(&raw, "c1")
    );
    assert!(get(&raw, "c2").abs() < 1e-9, "c2 = {}", get(&raw, "c2"));

    // The irrelevant parameter never outranks the decisive one.
    assert_eq!(raw[0].name, "c1");

    // Normalized: c1 takes essentially all the mass.
    let norm = super::normalized(&raw);
    assert!((get(&norm, "c1") - 1.0).abs() < 1e-9);
    assert!(get(&norm, "c2").abs() < 1e-9);
}

// -------------------------------------------------------- 2. numeric golden

/// The single-float numeric-path golden: `x` in `[0, 10]`, objective `== x`
/// (minimize), ten trials. Optuna computes `importance = 0.13399993908456437`.
#[test]
fn numeric_path_golden() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let xs = [0.1, 0.5, 0.9, 1.3, 2.0, 3.5, 5.0, 6.5, 8.0, 9.7];
    let trials: Vec<FrozenTrial> = xs
        .iter()
        .enumerate()
        .map(|(number, &x)| {
            let mut params = Assignment::new();
            params.insert("x", ParamValue::F64(x));
            let dists = BTreeMap::from([("x".to_owned(), dist.clone())]);
            complete(number as u64, params, dists, x)
        })
        .collect();

    let raw = super::param_importances(&view_of(trials), 0).unwrap();
    let expected = 0.133_999_939_084_564_37;
    assert!(
        (get(&raw, "x") - expected).abs() < 1e-9,
        "x = {}, expected {expected}",
        get(&raw, "x")
    );
}

// ------------------------------------------------------ 3. realistic golden

/// The 40-trial three-parameter study (`x1` linear float, `x2` log-float, `c`
/// categorical) dumped from Optuna 4.9.0 with a TPE sampler. Raw and normalized
/// importances must match Optuna's to 1e-6.
#[test]
fn realistic_golden() {
    // (x1, x2, c-label, value) for the 40 completed trials.
    let rows: [(f64, f64, &str, f64); 40] = [
        (-2.50919762305275, 506.1576888752306, "a", 6.334846350772088),
        (
            -6.880109593275947,
            0.002231010801867922,
            "a",
            47.37318270994954,
        ),
        (-9.588310114083951, 659.871107205407, "a", 91.97783748594406),
        (
            -6.331909802931324,
            0.06690421166498801,
            "a",
            40.10039603678773,
        ),
        (
            2.23705789444759,
            0.006870101665590026,
            "c",
            5.031234164131243,
        ),
        (
            5.703519227860273,
            0.01577766363058246,
            "b",
            32.548347111554804,
        ),
        (
            2.1508970380287664,
            0.010547383621352036,
            "c",
            4.649077656500644,
        ),
        (
            6.167946962329221,
            0.06724850206557247,
            "b",
            38.05185627740346,
        ),
        (
            -7.5592353031044235,
            0.9355380606452179,
            "b",
            57.14304280771678,
        ),
        (
            3.2504456870796403,
            0.07417652034871831,
            "b",
            10.573163965968915,
        ),
        (
            9.263338914054566,
            15.821587577190892,
            "c",
            85.81907303023945,
        ),
        (
            0.47631206668593995,
            0.001188394209212073,
            "c",
            0.27423546120170145,
        ),
        (
            -0.9272863194743737,
            0.0011590153236468656,
            "c",
            0.9075600126674288,
        ),
        (
            -2.4079151315955314,
            0.0011253148677829138,
            "c",
            5.846155203853503,
        ),
        (
            -1.2438348461390563,
            0.0014759421610345497,
            "c",
            1.591615428813061,
        ),
        (
            -0.3999346492722655,
            0.6445804700882846,
            "c",
            0.16214058133637638,
        ),
        (
            -3.893378419598051,
            2.0519059010204037,
            "c",
            15.16091214716645,
        ),
        (
            0.5555778606006391,
            46.81880870979291,
            "c",
            0.3254606676269176,
        ),
        (5.438480247601424, 0.700964616369399, "c", 29.57919364012667),
        (
            -4.2989497868668245,
            8.055542977719291,
            "c",
            18.487322169817546,
        ),
        (
            0.9439096042000934,
            0.299457642173075,
            "c",
            0.894419251855927,
        ),
        (
            0.03831335367822597,
            72.02338190884893,
            "c",
            0.021760563501929044,
        ),
        (
            0.053031818434147115,
            124.13973214764198,
            "c",
            0.02805834697234337,
        ),
        (
            4.173891365493222,
            122.36947556764702,
            "c",
            17.446476812151335,
        ),
        (
            -0.3676708167988985,
            124.34003361887704,
            "c",
            0.16044335163136386,
        ),
        (
            -2.8799884113816585,
            141.18057430384704,
            "c",
            8.320836143118674,
        ),
        (
            -5.046854024755942,
            26.26145189818871,
            "c",
            25.483416038901815,
        ),
        (2.374307667888341, 160.1870206416787, "c", 5.665106150012485),
        (
            -1.4775583102022798,
            6.8676918070164925,
            "a",
            2.186891226452483,
        ),
        (7.589166920837887, 546.042898658785, "b", 57.6361785486413),
        (
            -2.925513188572069,
            241.85580712556563,
            "a",
            8.588749311237589,
        ),
        (
            -0.5048636049738738,
            88.26274540367216,
            "c",
            0.27696050998704663,
        ),
        (
            0.9856365555479942,
            48.92224732378741,
            "c",
            0.988613326579913,
        ),
        (
            -0.16502327176977344,
            977.2762018590889,
            "c",
            0.07663272876208832,
        ),
        (
            3.8406172539228534,
            323.78571665794374,
            "a",
            14.78375023823185,
        ),
        (
            -2.206899842954789,
            550.6884316918974,
            "c",
            4.912237773372316,
        ),
        (
            1.3964521419733313,
            647.3923303880914,
            "c",
            1.993977698819666,
        ),
        (
            2.2400294492568005,
            926.6162783194479,
            "a",
            5.064401866032832,
        ),
        (-9.13598300918038, 56.80164025773095, "c", 83.48450363106258),
        (
            -5.916340272792091,
            22.966564097670464,
            "b",
            35.01390442656869,
        ),
    ];

    let x1 = Distribution::try_new_with_float(-10.0, 10.0).unwrap();
    let x2 = Distribution::try_new_with_log_float(1e-3, 1e3).unwrap();
    let c = Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap();
    let choice = |label: &str| match label {
        "a" => 0,
        "b" => 1,
        "c" => 2,
        other => panic!("unexpected choice {other}"),
    };

    let trials: Vec<FrozenTrial> = rows
        .iter()
        .enumerate()
        .map(|(number, &(v1, v2, label, value))| {
            let mut params = Assignment::new();
            params.insert("x1", ParamValue::F64(v1));
            params.insert("x2", ParamValue::F64(v2));
            params.insert("c", ParamValue::Cat(choice(label)));
            let dists = BTreeMap::from([
                ("x1".to_owned(), x1.clone()),
                ("x2".to_owned(), x2.clone()),
                ("c".to_owned(), c.clone()),
            ]);
            complete(number as u64, params, dists, value)
        })
        .collect();

    let raw = super::param_importances(&view_of(trials), 0).unwrap();
    assert!(
        (get(&raw, "x1") - 0.059_625_983_461_711_156).abs() < 1e-6,
        "x1 = {}",
        get(&raw, "x1")
    );
    assert!(
        (get(&raw, "x2") - 0.007_602_130_822_185_499).abs() < 1e-6,
        "x2 = {}",
        get(&raw, "x2")
    );
    assert!(
        (get(&raw, "c") - 6.778_031_120_062_32e-5).abs() < 1e-6,
        "c = {}",
        get(&raw, "c")
    );

    // Descending order: x1 dominates, then x2, then c.
    assert_eq!(
        raw.iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>(),
        ["x1", "x2", "c"]
    );

    let norm = super::normalized(&raw);
    assert!((get(&norm, "x1") - 0.886_027_057_377_956_2).abs() < 1e-6);
    assert!((get(&norm, "x2") - 0.112_965_744_313_611_34).abs() < 1e-6);
    assert!((get(&norm, "c") - 0.001_007_198_308_432_342_5).abs() < 1e-6);
    assert!((norm.iter().map(|entry| entry.importance).sum::<f64>() - 1.0).abs() < 1e-12);
}

/// The `evaluate_on_local = false` variant of the realistic golden — the
/// importance measured against a uniform search-space reference rather than the
/// region density. Optuna reports `x1 = 0.11497558651155407`, `x2 =
/// 0.016798203565856446`, `c = 0.0020480000000000003`.
#[test]
fn realistic_golden_global_reference() {
    // Same 40 trials, condensed: reuse the builder from the local golden by
    // reconstructing the view here.
    let x1 = Distribution::try_new_with_float(-10.0, 10.0).unwrap();
    let x2 = Distribution::try_new_with_log_float(1e-3, 1e3).unwrap();
    let c = Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap();
    let rows: [(f64, f64, u32, f64); 40] = [
        (-2.50919762305275, 506.1576888752306, 0, 6.334846350772088),
        (
            -6.880109593275947,
            0.002231010801867922,
            0,
            47.37318270994954,
        ),
        (-9.588310114083951, 659.871107205407, 0, 91.97783748594406),
        (
            -6.331909802931324,
            0.06690421166498801,
            0,
            40.10039603678773,
        ),
        (2.23705789444759, 0.006870101665590026, 2, 5.031234164131243),
        (
            5.703519227860273,
            0.01577766363058246,
            1,
            32.548347111554804,
        ),
        (
            2.1508970380287664,
            0.010547383621352036,
            2,
            4.649077656500644,
        ),
        (6.167946962329221, 0.06724850206557247, 1, 38.05185627740346),
        (
            -7.5592353031044235,
            0.9355380606452179,
            1,
            57.14304280771678,
        ),
        (
            3.2504456870796403,
            0.07417652034871831,
            1,
            10.573163965968915,
        ),
        (9.263338914054566, 15.821587577190892, 2, 85.81907303023945),
        (
            0.47631206668593995,
            0.001188394209212073,
            2,
            0.27423546120170145,
        ),
        (
            -0.9272863194743737,
            0.0011590153236468656,
            2,
            0.9075600126674288,
        ),
        (
            -2.4079151315955314,
            0.0011253148677829138,
            2,
            5.846155203853503,
        ),
        (
            -1.2438348461390563,
            0.0014759421610345497,
            2,
            1.591615428813061,
        ),
        (
            -0.3999346492722655,
            0.6445804700882846,
            2,
            0.16214058133637638,
        ),
        (-3.893378419598051, 2.0519059010204037, 2, 15.16091214716645),
        (0.5555778606006391, 46.81880870979291, 2, 0.3254606676269176),
        (5.438480247601424, 0.700964616369399, 2, 29.57919364012667),
        (
            -4.2989497868668245,
            8.055542977719291,
            2,
            18.487322169817546,
        ),
        (0.9439096042000934, 0.299457642173075, 2, 0.894419251855927),
        (
            0.03831335367822597,
            72.02338190884893,
            2,
            0.021760563501929044,
        ),
        (
            0.053031818434147115,
            124.13973214764198,
            2,
            0.02805834697234337,
        ),
        (4.173891365493222, 122.36947556764702, 2, 17.446476812151335),
        (
            -0.3676708167988985,
            124.34003361887704,
            2,
            0.16044335163136386,
        ),
        (
            -2.8799884113816585,
            141.18057430384704,
            2,
            8.320836143118674,
        ),
        (-5.046854024755942, 26.26145189818871, 2, 25.483416038901815),
        (2.374307667888341, 160.1870206416787, 2, 5.665106150012485),
        (
            -1.4775583102022798,
            6.8676918070164925,
            0,
            2.186891226452483,
        ),
        (7.589166920837887, 546.042898658785, 1, 57.6361785486413),
        (-2.925513188572069, 241.85580712556563, 0, 8.588749311237589),
        (
            -0.5048636049738738,
            88.26274540367216,
            2,
            0.27696050998704663,
        ),
        (0.9856365555479942, 48.92224732378741, 2, 0.988613326579913),
        (
            -0.16502327176977344,
            977.2762018590889,
            2,
            0.07663272876208832,
        ),
        (3.8406172539228534, 323.78571665794374, 0, 14.78375023823185),
        (-2.206899842954789, 550.6884316918974, 2, 4.912237773372316),
        (1.3964521419733313, 647.3923303880914, 2, 1.993977698819666),
        (2.2400294492568005, 926.6162783194479, 0, 5.064401866032832),
        (-9.13598300918038, 56.80164025773095, 2, 83.48450363106258),
        (-5.916340272792091, 22.966564097670464, 1, 35.01390442656869),
    ];
    let trials: Vec<FrozenTrial> = rows
        .iter()
        .enumerate()
        .map(|(number, &(v1, v2, ci, value))| {
            let mut params = Assignment::new();
            params.insert("x1", ParamValue::F64(v1));
            params.insert("x2", ParamValue::F64(v2));
            params.insert("c", ParamValue::Cat(ci));
            let dists = BTreeMap::from([
                ("x1".to_owned(), x1.clone()),
                ("x2".to_owned(), x2.clone()),
                ("c".to_owned(), c.clone()),
            ]);
            complete(number as u64, params, dists, value)
        })
        .collect();

    let raw = super::evaluator::evaluate(&view_of(trials), 0, false).unwrap();
    assert!(
        (get(&raw, "x1") - 0.114_975_586_511_554_07).abs() < 1e-6,
        "x1 = {}",
        get(&raw, "x1")
    );
    assert!(
        (get(&raw, "x2") - 0.016_798_203_565_856_446).abs() < 1e-6,
        "x2 = {}",
        get(&raw, "x2")
    );
    assert!(
        (get(&raw, "c") - 0.002_048_000_000_000_000_3).abs() < 1e-6,
        "c = {}",
        get(&raw, "c")
    );
}

// -------------------------------------------------------- 5. determinism

/// The same trials evaluated twice produce bit-identical importances.
#[test]
fn is_deterministic() {
    let (trials, _) = mixed_study(64, 20_240_724);
    let view = view_of(trials);
    let first = super::param_importances(&view, 0).unwrap();
    let second = super::param_importances(&view, 0).unwrap();
    assert_eq!(first, second);
}

// ---------------------------------------------------------- 6. edge cases

/// Two or fewer trials cannot carve out a top set: every importance is 0.0.
#[test]
fn few_trials_are_all_zero() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let one = |number: u64, x: f64| {
        let mut params = Assignment::new();
        params.insert("x", ParamValue::F64(x));
        complete(
            number,
            params,
            BTreeMap::from([("x".to_owned(), dist.clone())]),
            x,
        )
    };

    for count in 0..=2u64 {
        let trials: Vec<FrozenTrial> = (0..count).map(|n| one(n, f64::from(n as u32))).collect();
        let raw = super::param_importances(&view_of(trials), 0).unwrap();
        // 0 trials -> no intersection -> empty; 1-2 trials -> the one param at 0.0.
        if count == 0 {
            assert_eq!(raw, [] as [ParamImportance; 0]);
        } else {
            assert_eq!(
                raw,
                vec![ParamImportance {
                    name: "x".to_owned(),
                    importance: 0.0
                }]
            );
        }
    }
}

/// A single-valued parameter contributes exactly 0.0 and never crowds out a
/// real one.
#[test]
fn single_valued_param_is_zero() {
    let x = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let pinned = Distribution::try_new_with_categorical_labels(["only"]).unwrap(); // one choice -> single-valued
    let xs = [0.1, 0.5, 0.9, 1.3, 2.0, 3.5, 5.0, 6.5, 8.0, 9.7];
    let trials: Vec<FrozenTrial> = xs
        .iter()
        .enumerate()
        .map(|(number, &v)| {
            let mut params = Assignment::new();
            params.insert("x", ParamValue::F64(v));
            params.insert("pinned", ParamValue::Cat(0));
            let dists = BTreeMap::from([
                ("x".to_owned(), x.clone()),
                ("pinned".to_owned(), pinned.clone()),
            ]);
            complete(number as u64, params, dists, v)
        })
        .collect();

    let raw = super::param_importances(&view_of(trials), 0).unwrap();
    assert_eq!(get(&raw, "pinned"), 0.0);
    assert!(
        get(&raw, "x") > 0.0,
        "the varying param carries the importance"
    );
}

/// A define-by-run parameter present in only some trials is dropped from the
/// intersection — handled without a panic, never mis-encoded.
#[test]
fn define_by_run_param_is_excluded_without_panic() {
    let x = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let extra = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let xs = [0.1, 0.5, 0.9, 1.3, 2.0, 3.5, 5.0, 6.5, 8.0, 9.7];
    let trials: Vec<FrozenTrial> = xs
        .iter()
        .enumerate()
        .map(|(number, &v)| {
            let mut params = Assignment::new();
            params.insert("x", ParamValue::F64(v));
            let mut dists = BTreeMap::from([("x".to_owned(), x.clone())]);
            // `extra` appears only in the even-numbered trials.
            if number % 2 == 0 {
                params.insert("extra", ParamValue::F64(v / 10.0));
                dists.insert("extra".to_owned(), extra.clone());
            }
            complete(number as u64, params, dists, v)
        })
        .collect();

    let raw = super::param_importances(&view_of(trials), 0).unwrap();
    assert!(
        raw.iter().all(|entry| entry.name == "x"),
        "extra must be excluded: {raw:?}"
    );
    assert!(get(&raw, "x") > 0.0);
}

/// An out-of-range objective index is a typed error, not a panic.
#[test]
fn objective_out_of_range_errors() {
    let dist = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let mut params = Assignment::new();
    params.insert("x", ParamValue::F64(1.0));
    let trial = complete(0, params, BTreeMap::from([("x".to_owned(), dist)]), 1.0);
    let err = super::param_importances(&view_of(vec![trial]), 3).unwrap_err();
    assert!(
        matches!(err, error::Error::OutOfRange { .. }),
        "got {err:?}"
    );
}

// ------------------------------------------ mixed-kind study generator

/// A deterministic mixed-kind study: `x` linear float, `lr` log-float, `depth`
/// integer, `opt` categorical. Returns the trials plus the categorical labels.
///
/// The objective is minimized and dominated by `x`, with the other parameters
/// contributing progressively less, so the importances are non-degenerate.
fn mixed_study(n: u64, seed: u64) -> (Vec<FrozenTrial>, [&'static str; 3]) {
    let x_dist = Distribution::try_new_with_float(-5.0, 5.0).unwrap();
    let lr_dist = Distribution::try_new_with_log_float(1e-4, 1e-1).unwrap();
    let depth_dist = Distribution::try_new_with_int(1, 12).unwrap();
    let opts = ["adam", "sgd", "rmsprop"];
    let opt_dist = Distribution::try_new_with_categorical_labels(opts).unwrap();
    let opt_bonus = [0.0, 0.3, 0.6];

    let mut rng = SplitMix64::new(seed);
    let ln_lo = 1e-4_f64.ln();
    let ln_hi = 1e-1_f64.ln();

    let trials: Vec<FrozenTrial> = (0..n)
        .map(|number| {
            let x = rng.unit().mul_add(10.0, -5.0);
            let lr = rng.unit().mul_add(ln_hi - ln_lo, ln_lo).exp();
            let depth = 1 + (rng.unit() * 12.0).floor() as i64;
            let depth = depth.clamp(1, 12);
            let opt = ((rng.unit() * 3.0).floor() as usize).min(2);

            let value = 0.1_f64.mul_add((lr.ln() + 7.0).powi(2), x.mul_add(x, 0.0))
                + 0.05 * depth as f64
                + opt_bonus[opt];

            let mut params = Assignment::new();
            params.insert("x", ParamValue::F64(x));
            params.insert("lr", ParamValue::F64(lr));
            params.insert("depth", ParamValue::I64(depth));
            params.insert("opt", ParamValue::Cat(opt as u32));
            let dists = BTreeMap::from([
                ("x".to_owned(), x_dist.clone()),
                ("lr".to_owned(), lr_dist.clone()),
                ("depth".to_owned(), depth_dist.clone()),
                ("opt".to_owned(), opt_dist.clone()),
            ]);
            complete(number, params, dists, value)
        })
        .collect();
    (trials, opts)
}

/// A tiny deterministic PRNG (SplitMix64) — the study generator only needs
/// reproducible, well-spread values, not statistical rigor.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A float in `[0, 1)` with 53 bits of resolution.
    #[expect(clippy::cast_precision_loss, reason = "53-bit mantissa fill is exact")]
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ------------------------------------- 3b. a range wider than `f64::MAX`

/// A float range whose *span* overflows `f64` still gets a usable grid.
///
/// `linspace` derived its stride from the raw `b - a`, which is infinite for
/// any range wider than `f64::MAX` — legal for two finite bounds. Every
/// interior grid point became `±∞`, so the grid was no longer sorted and the
/// `searchsorted` in `numeric_counts` folded *every* observed value into one
/// arbitrary cell. The parameter's top and local densities then came out
/// identical whatever the data, and its importance collapsed to zero: the
/// deciding parameter would be reported as the irrelevant one.
///
/// Here `wide` alone decides the objective and `narrow` is noise, so a working
/// grid must rank `wide` strictly above it. `narrow` walks a fixed permutation
/// of the trial order (`7n mod 20`), not `1 − unit`: a reversed copy of the
/// deciding order is a monotone function of `wide`, whose importance ties
/// `wide`'s in exact arithmetic, so the strict comparison would rest on the
/// last-bit rounding of `Φ` (the shared calculation flipped it by 2 ULP).
#[test]
fn a_float_range_wider_than_f64_max_still_resolves_importance() {
    let wide = Distribution::try_new_with_float(f64::MIN, f64::MAX).unwrap();
    let narrow = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let dists: BTreeMap<String, Distribution> = [
        ("wide".to_owned(), wide.clone()),
        ("narrow".to_owned(), narrow),
    ]
    .into_iter()
    .collect();

    // Twenty trials whose objective is a monotone function of `wide` only.
    let trials: Vec<FrozenTrial> = (0..20_u64)
        .map(|n| {
            let unit = f64::from(u32::try_from(n).unwrap()) / 19.0;
            let w = wide.from_unit(unit).unwrap();
            let value = w.as_f64().unwrap() / f64::MAX;
            let mut params = Assignment::new();
            params.insert("wide", w);
            let shuffled = f64::from(u32::try_from(n * 7 % 20).unwrap()) / 19.0;
            params.insert("narrow", ParamValue::F64(shuffled));
            complete(n, params, dists.clone(), value)
        })
        .collect();

    let importances = super::param_importances(&view_of(trials), 0).unwrap();
    let wide_importance = get(&importances, "wide");
    let narrow_importance = get(&importances, "narrow");
    assert!(
        wide_importance.is_finite() && narrow_importance.is_finite(),
        "importances must stay finite, got {importances:?}"
    );
    assert!(
        wide_importance > narrow_importance,
        "the deciding parameter must outrank the noise one, got {importances:?}"
    );
}

/// a stepped range of at least 2^64 cells (`round((high - low) / step)`
/// saturates to `usize::MAX`) must score exactly like the same very wide range
/// without a step, both capped at the 50-point grid. Before the fix the cell
/// count plus one overflowed: a debug build panicked, and a release build
/// built an empty grid and scored the deciding parameter `-0.0`.
#[test]
fn a_stepped_range_of_two_pow_64_cells_scores_like_any_wide_range() {
    let cases = [
        (
            Distribution::try_new_with_int(i64::MIN, i64::MAX).unwrap(),
            Distribution::try_new_with_float(i64::MIN as f64, i64::MAX as f64).unwrap(),
        ),
        (
            Distribution::try_new_with_stepped_float(0.0, 1e20, 1.0).unwrap(),
            Distribution::try_new_with_float(0.0, 1e20).unwrap(),
        ),
    ];
    let noise = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    for (stepped, unstepped) in cases {
        // Twenty trials whose objective is a monotone function of `wide` only;
        // the same values feed both the stepped and the unstepped study.
        let score = |dist: &Distribution, as_float: bool| {
            let dists: BTreeMap<String, Distribution> = [
                ("wide".to_owned(), dist.clone()),
                ("noise".to_owned(), noise.clone()),
            ]
            .into_iter()
            .collect();
            let trials: Vec<FrozenTrial> = (0..20_u64)
                .map(|n| {
                    let unit = f64::from(u32::try_from(n).unwrap()) / 19.0;
                    let w = stepped.from_unit(unit).unwrap();
                    let raw = match w {
                        ParamValue::I64(v) => v as f64,
                        ParamValue::F64(v) => v,
                        ref other => panic!("numeric distribution produced {other:?}"),
                    };
                    let mut params = Assignment::new();
                    params.insert("wide", if as_float { ParamValue::F64(raw) } else { w });
                    params.insert("noise", ParamValue::F64(((n * 7) % 20) as f64 / 19.0));
                    complete(n, params, dists.clone(), unit)
                })
                .collect();
            super::param_importances(&view_of(trials), 0).unwrap()
        };
        let stepped_scores = score(&stepped, false);
        let unstepped_scores = score(&unstepped, true);
        let wide = get(&stepped_scores, "wide");
        assert!(
            wide > 0.0 && wide > get(&stepped_scores, "noise"),
            "{stepped:?}: the deciding parameter must score above the noise one, got {stepped_scores:?}"
        );
        assert_eq!(
            wide,
            get(&unstepped_scores, "wide"),
            "{stepped:?}: must score like the unstepped range {unstepped:?}"
        );
    }
}

// ----------------------------------------- 4. live-Optuna cross-check

/// The strongest proof of faithfulness: on a freshly generated mixed-kind study,
/// `atune`'s `param_importances` and Optuna's `PedAnovaImportanceEvaluator`
/// (fed the *same* trials) must agree to 1e-6.
///
/// Part of the explicit Optuna interop gate, like the Optuna round trips: it
/// runs the interpreter `ATUNE_OPTUNA_PYTHON` names, and a missing Optuna
/// fails it rather than letting it pass without running.
#[test]
#[ignore = "requires Optuna 5.0.0 from .github/release/python-interop-requirements.txt; set ATUNE_OPTUNA_PYTHON"]
fn cross_check_against_live_optuna() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let python = env::var_os("ATUNE_OPTUNA_PYTHON").unwrap_or_else(|| "python3".into());
    let (trials, opts) = mixed_study(64, 0xa71e_5eed);

    // Build the exchange document: parameter specs plus every trial, with the
    // categorical value rendered as its label (Optuna keys categoricals by
    // label; `atune` keys them by index — the same trials, both ways).
    let mut trial_docs = Vec::new();
    for trial in &trials {
        let value = trial.values.as_ref().unwrap()[0];
        let opt_index = trial.params.get("opt").unwrap().as_cat().unwrap() as usize;
        trial_docs.push(serde_json::json!({
            "value": value,
            "params": {
                "x": trial.params.get("x").unwrap().as_f64().unwrap(),
                "lr": trial.params.get("lr").unwrap().as_f64().unwrap(),
                "depth": trial.params.get("depth").unwrap().as_i64().unwrap(),
                "opt": opts[opt_index],
            }
        }));
    }
    let doc = serde_json::json!({
        "directions": ["MINIMIZE"],
        "params": [
            {"name": "x", "kind": "float", "low": -5.0, "high": 5.0, "log": false},
            {"name": "lr", "kind": "float", "low": 1e-4, "high": 1e-1, "log": true},
            {"name": "depth", "kind": "int", "low": 1, "high": 12, "log": false},
            {"name": "opt", "kind": "cat", "choices": opts},
        ],
        "trials": trial_docs,
    });

    const SCRIPT: &str = r#"
import optuna, json, sys
assert optuna.__version__ == "5.0.0", optuna.__version__
optuna.logging.set_verbosity(optuna.logging.CRITICAL)
from optuna.distributions import FloatDistribution, IntDistribution, CategoricalDistribution
from optuna.trial import create_trial
from optuna.importance import PedAnovaImportanceEvaluator

data = json.load(sys.stdin)

def make_dist(spec):
    kind = spec["kind"]
    if kind == "float":
        return FloatDistribution(low=spec["low"], high=spec["high"], log=spec["log"])
    if kind == "int":
        return IntDistribution(low=spec["low"], high=spec["high"], log=spec.get("log", False))
    if kind == "cat":
        return CategoricalDistribution(choices=spec["choices"])
    raise ValueError(kind)

dists = {p["name"]: make_dist(p) for p in data["params"]}
trials = [
    create_trial(value=t["value"], params=t["params"],
                 distributions={n: dists[n] for n in t["params"]})
    for t in data["trials"]
]
study = optuna.create_study(direction=data["directions"][0].lower())
study.add_trials(trials)
imp = PedAnovaImportanceEvaluator().evaluate(study)
print(json.dumps(dict(imp)))
"#;

    let mut child = Command::new(&python)
        .arg("-c")
        .arg(SCRIPT)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn the Optuna interpreter");
    child
        .stdin
        .take()
        .expect("child stdin")
        .write_all(doc.to_string().as_bytes())
        .expect("write study to python");
    let output = child.wait_with_output().expect("wait for python");
    assert!(
        output.status.success(),
        "python failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let optuna_imp: BTreeMap<String, f64> =
        serde_json::from_slice(&output.stdout).expect("optuna emitted JSON");

    let atune_imp = super::param_importances(&view_of(trials), 0).unwrap();
    eprintln!("atune : {atune_imp:?}");
    eprintln!("optuna: {optuna_imp:?}");

    assert_eq!(atune_imp.len(), optuna_imp.len(), "same parameter set");
    for ParamImportance {
        name,
        importance: atune_value,
    } in &atune_imp
    {
        let optuna_value = optuna_imp
            .get(name)
            .unwrap_or_else(|| panic!("optuna missing `{name}`"));
        assert!(
            (atune_value - optuna_value).abs() < 1e-6,
            "`{name}`: atune {atune_value}, optuna {optuna_value}"
        );
    }
}

// ------------------------------------------ conditional PED-ANOVA (opt-in)

/// Conditional PED-ANOVA on a hand-derivable conditional space.
///
/// Eight trials. `kind in {a, b}` is always present; `sub in {p, q}` exists
/// only under `kind = a` (trials 0-3). Objective: `a/p -> 0`, `a/q -> 1`,
/// `b -> 2` (minimize).
///
/// - Top set: `cutoff_index = ceil(0.8) - 1 = 0`, floored at the second best,
///   loss `0`: the two `a/p` trials. `quantile = 2 / 8 = 0.25`.
/// - Two-choice Aitchison–Aitken densities: counts `[2, 0]` give `pdf =
///   (2/3) * [0.75, 0.25] + (1/3) * [0.5, 0.5] = [2/3, 1/3]`; balanced counts
///   give `[0.5, 0.5]`. Their Pearson divergence is `0.5 * (1/3)^2 / 0.25 * 2 =
///   1/9`.
/// - `kind`: one regime of all eight trials (`alpha = beta = 1`), top `[2, 0]`
///   against region `[4, 4]`: `0.25^2 * 1/9 = 1/144`.
/// - `sub`: the active regime holds trials 0-3 (`beta = 4/8`) and both top
///   trials (`alpha = 1`); top `[2, 0]` against region `[2, 2]`, so
///   `0.25^2 * (1^2 / 0.5) * 1/9 = 1/72`. The inactive regime adds nothing.
///
/// The default evaluator drops `sub` (not in every trial) and scores `kind`
/// identically.
#[test]
fn conditional_hand_derived_golden() {
    let kind = Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap();
    let sub = Distribution::try_new_with_categorical_labels(["p", "q"]).unwrap();
    // (kind index, sub index when kind = a, objective).
    let rows = [
        (0, Some(0), 0.0),
        (0, Some(1), 1.0),
        (0, Some(0), 0.0),
        (0, Some(1), 1.0),
        (1, None, 2.0),
        (1, None, 2.0),
        (1, None, 2.0),
        (1, None, 2.0),
    ];
    let trials: Vec<FrozenTrial> = rows
        .iter()
        .enumerate()
        .map(|(number, &(k, branch, value))| {
            let mut params = Assignment::new();
            params.insert("kind", ParamValue::Cat(k));
            let mut dists = BTreeMap::from([("kind".to_owned(), kind.clone())]);
            if let Some(index) = branch {
                params.insert("sub", ParamValue::Cat(index));
                dists.insert("sub".to_owned(), sub.clone());
            }
            complete(number as u64, params, dists, value)
        })
        .collect();
    let view = view_of(trials);

    let conditional = PedAnova::new()
        .with_conditional(true)
        .param_importances(&view, 0)
        .unwrap();
    let [first, _] = conditional.as_slice() else {
        panic!("{conditional:?}");
    };
    assert_eq!(first.name, "sub");
    assert!((get(&conditional, "sub") - 1.0 / 72.0).abs() < 1e-9);
    assert!((get(&conditional, "kind") - 1.0 / 144.0).abs() < 1e-9);

    let default = super::param_importances(&view, 0).unwrap();
    let [_] = default.as_slice() else {
        panic!("{default:?}");
    };
    assert_eq!(get(&default, "kind"), get(&conditional, "kind"));
}

/// The settings type: off by default, and its default evaluator is
/// [`param_importances`] bit for bit.
#[test]
fn ped_anova_defaults_match_free_function() {
    assert_eq!(PedAnova::default(), PedAnova::new());
    assert!(!PedAnova::new().conditional());
    assert!(PedAnova::new().with_conditional(true).conditional());

    let (trials, _) = mixed_study(48, 0x5eed_0001);
    let view = view_of(trials);
    assert_eq!(
        PedAnova::new().param_importances(&view, 0).unwrap(),
        super::param_importances(&view, 0).unwrap()
    );
}

/// On a fixed search space every parameter has one regime holding every trial
/// (`alpha = beta = 1`), so conditional PED-ANOVA reduces to the default
/// formula: same parameters, same order, same bits, for both reference
/// densities.
#[test]
fn conditional_matches_default_on_fixed_space() {
    for (n, seed) in [(64, 0xa71e_5eed), (40, 7), (9, 11)] {
        let (trials, _) = mixed_study(n, seed);
        let view = view_of(trials);
        for local in [true, false] {
            let default = super::evaluator::evaluate(&view, 0, local).unwrap();
            let conditional = super::evaluator::evaluate_conditional(&view, 0, local).unwrap();
            assert_eq!(default.len(), conditional.len());
            for (
                ParamImportance {
                    name: d_name,
                    importance: d_value,
                },
                ParamImportance {
                    name: c_name,
                    importance: c_value,
                },
            ) in default.iter().zip(&conditional)
            {
                assert_eq!(d_name, c_name);
                assert_eq!(
                    d_value.to_bits(),
                    c_value.to_bits(),
                    "{d_name} local={local}"
                );
            }
        }
    }
}

/// Regime handling follows Optuna: a parameter recorded by a single trial forms
/// a regime below the two-trial minimum and scores `0.0`; a parameter whose
/// distribution drifted keeps both regimes instead of being dropped; a
/// single-valued parameter scores `0.0`. Tiny studies score everything `0.0`.
#[test]
fn conditional_regime_edge_cases() {
    let x = Distribution::try_new_with_float(0.0, 10.0).unwrap();
    let narrow = Distribution::try_new_with_float(0.0, 5.0).unwrap();
    let fixed = Distribution::try_new_with_int(3, 3).unwrap();
    let trials: Vec<FrozenTrial> = (0..12_u32)
        .map(|number| {
            let v = f64::from(number);
            let mut params = Assignment::new();
            params.insert("x", ParamValue::F64(v / 2.0));
            params.insert("fixed", ParamValue::I64(3));
            let mut dists = BTreeMap::from([
                (
                    "x".to_owned(),
                    if number < 6 {
                        narrow.clone()
                    } else {
                        x.clone()
                    },
                ),
                ("fixed".to_owned(), fixed.clone()),
            ]);
            if number == 0 {
                params.insert("once", ParamValue::F64(1.0));
                dists.insert("once".to_owned(), x.clone());
            }
            complete(u64::from(number), params, dists, v)
        })
        .collect();
    let view = view_of(trials.clone());
    let conditional = PedAnova::new()
        .with_conditional(true)
        .param_importances(&view, 0)
        .unwrap();
    let names: Vec<&str> = conditional
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(names, ["x", "fixed", "once"]);
    assert!(get(&conditional, "x") > 0.0);
    assert_eq!(get(&conditional, "fixed"), 0.0);
    assert_eq!(get(&conditional, "once"), 0.0);
    // The default intersection drops both `x` (drifted) and `once` (absent).
    let default = super::param_importances(&view, 0).unwrap();
    assert_eq!(
        default,
        vec![ParamImportance {
            name: "fixed".to_owned(),
            importance: 0.0
        }]
    );

    let tiny = PedAnova::new()
        .with_conditional(true)
        .param_importances(&view_of(trials[..2].to_vec()), 0)
        .unwrap();
    assert!(tiny.iter().all(|entry| entry.importance == 0.0), "{tiny:?}");
    assert_eq!(tiny.len(), 3);

    let empty = PedAnova::new()
        .with_conditional(true)
        .param_importances(&view_of(Vec::new()), 0)
        .unwrap();
    assert_eq!(empty, Vec::<ParamImportance>::new());
    let err = PedAnova::new()
        .with_conditional(true)
        .param_importances(&view, 1)
        .unwrap_err();
    assert!(matches!(err, error::Error::OutOfRange { .. }));
}

/// A branch-only parameter whose presence carries the signal: every top trial
/// takes the branch where `y` exists, and the absent trials dilute `y`'s
/// region share `beta`, which the conditional score weights by `1 / beta`.
///
/// `kind in {a, b}` is always present; `y in {0, 1, 2}` exists only under
/// `kind = a`. Six `a` trials take `y = 0, 1, 2, 0, 1, 2` (loss `0` for
/// `y = 0`, else `1`); `n_absent` `b` trials (no `y`) score `0.5`, so they
/// outrank the `y != 0` branch trials but never reach the top set. Minimize.
///
/// For `n_absent = 6` (`n_region = 12`):
///
/// - Top set: `cutoff_index = ceil(0.1 * 12) - 1 = 1`, the second best (loss
///   `0`), equal to the two-trial floor: the two `y = 0` trials, so
///   `quantile = 2 / 12 = 1/6`.
/// - `y`'s regimes: active (the six `a` trials, `beta = 6/12 = 1/2`, both top
///   trials, `alpha = 2/2 = 1`) and absent (adds nothing).
/// - Three-choice Aitchison–Aitken top density, counts `[2, 0, 0]`: two
///   kernels, `base = 1/2`; the occupied row `[1.5, 0.5, 0.5] / 2.5 = [3/5,
///   1/5, 1/5]` has weight `2/3`, the uniform prior row `[1/3; 3]` weight
///   `1/3`, so `pdf_top = [2/5 + 1/9, 2/15 + 1/9, 2/15 + 1/9] = [23, 11, 11] /
///   45`.
/// - Active-regime region density, counts `[2, 2, 2]`: symmetric, so `pdf_local
///   = [1/3; 3] = [15, 15, 15] / 45`.
/// - Pearson `= sum (top - local)^2 / local = 3 * (8^2 + 2 * 4^2) / 45^2 =
///   288 / 2025 = 32/225`.
/// - `y = quantile^2 * (alpha^2 / beta) * pearson = (1/36) * 2 * (32/225) =
///   16/2025`.
/// - `kind`: one regime of all trials, top `[2, 0]` gives `[2/3, 1/3]` against
///   region `[6, 6]` giving `[1/2, 1/2]`, Pearson `1/9`, so `(1/36) * (1/9) =
///   1/324` in both modes.
///
/// With `n_absent = 12` (`n_region = 18`; `ceil(1.8) - 1 = 1` keeps the same
/// top set) only the dilution changes: `quantile^2 / beta = (2/18)^2 / (6/18)
/// = 1/27`, so `y = 32 / (27 * 225) = 32/6075`.
///
/// The `1e-12` density floor shifts each value by well under `1e-12`.
/// The default evaluator drops `y` (absent from the `b` trials) entirely.
#[test]
fn conditional_branch_presence_hand_derived_score() {
    let kind = Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap();
    let y = Distribution::try_new_with_categorical_labels(["0", "1", "2"]).unwrap();
    let view_with = |n_absent: usize| {
        // (y index on the `a` branch, or `None` for a `b` trial; objective).
        let branch =
            [0_u32, 1, 2, 0, 1, 2].map(|index| (Some(index), if index == 0 { 0.0 } else { 1.0 }));
        // Interleave the branch with the first six absent trials.
        let mut rows = Vec::new();
        for (step, &row) in branch.iter().enumerate() {
            rows.push(row);
            if step < n_absent {
                rows.push((None, 0.5));
            }
        }
        rows.extend(iter::repeat_n((None, 0.5), n_absent.saturating_sub(6)));
        let trials: Vec<FrozenTrial> = rows
            .iter()
            .enumerate()
            .map(|(number, &(branch, value))| {
                let mut params = Assignment::new();
                let mut dists = BTreeMap::from([("kind".to_owned(), kind.clone())]);
                params.insert("kind", ParamValue::Cat(u32::from(branch.is_none())));
                if let Some(index) = branch {
                    params.insert("y", ParamValue::Cat(index));
                    dists.insert("y".to_owned(), y.clone());
                }
                complete(number as u64, params, dists, value)
            })
            .collect();
        view_of(trials)
    };
    let evaluator = PedAnova::new().with_conditional(true);

    let view = view_with(6);
    let conditional = evaluator.param_importances(&view, 0).unwrap();
    let names: Vec<&str> = conditional
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(names, ["y", "kind"], "{conditional:?}");
    let y_score = get(&conditional, "y");
    assert!(y_score > 0.0);
    assert!(
        (y_score - 16.0 / 2025.0).abs() < 1e-12,
        "y = {y_score}, expected 16/2025"
    );
    assert!((get(&conditional, "kind") - 1.0 / 324.0).abs() < 1e-12);

    // The plain evaluator assesses only the intersection space: `y` is gone
    // and `kind` is unchanged.
    let default = super::param_importances(&view, 0).unwrap();
    let [first] = default.as_slice() else {
        panic!("{default:?}");
    };
    assert_eq!(first.name, "kind");
    assert_eq!(get(&default, "kind"), get(&conditional, "kind"));
    assert_eq!(super::evaluator::evaluate(&view, 0, true).unwrap(), default);

    // More absent trials dilute `y`'s region share: same branch, same top set,
    // smaller score.
    let diluted = evaluator.param_importances(&view_with(12), 0).unwrap();
    let diluted_y = get(&diluted, "y");
    assert!(
        (diluted_y - 32.0 / 6075.0).abs() < 1e-12,
        "y = {diluted_y}, expected 32/6075"
    );
    assert!(0.0 < diluted_y && diluted_y < y_score);
}

/// A deterministic conditional study: `model in {mlp, tree, linear}` and `x`
/// always present; `lr` (log float) only under `mlp`, `depth` (integer) only
/// under `tree`, `width` (float) under `mlp` and `tree`.
fn conditional_study(n: u64, seed: u64) -> (Vec<FrozenTrial>, [&'static str; 3]) {
    let models = ["mlp", "tree", "linear"];
    let model_dist = Distribution::try_new_with_categorical_labels(models).unwrap();
    let x_dist = Distribution::try_new_with_float(-5.0, 5.0).unwrap();
    let lr_dist = Distribution::try_new_with_log_float(1e-4, 1e-1).unwrap();
    let depth_dist = Distribution::try_new_with_int(1, 12).unwrap();
    let width_dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let base = [0.5, 0.2, 1.0];

    let mut rng = SplitMix64::new(seed);
    let ln_lo = 1e-4_f64.ln();
    let ln_hi = 1e-1_f64.ln();
    let trials: Vec<FrozenTrial> = (0..n)
        .map(|number| {
            let model = ((rng.unit() * 3.0).floor() as usize).min(2);
            let x = rng.unit().mul_add(10.0, -5.0);
            let mut params = Assignment::new();
            let mut dists = BTreeMap::from([
                ("model".to_owned(), model_dist.clone()),
                ("x".to_owned(), x_dist.clone()),
            ]);
            params.insert("model", ParamValue::Cat(model as u32));
            params.insert("x", ParamValue::F64(x));
            let mut value = 0.05f64.mul_add(x * x, base[model]);
            if model == 0 {
                let lr = rng.unit().mul_add(ln_hi - ln_lo, ln_lo).exp();
                params.insert("lr", ParamValue::F64(lr));
                dists.insert("lr".to_owned(), lr_dist.clone());
                value += 0.1 * (lr.ln() + 7.0).powi(2);
            }
            if model == 1 {
                let depth = (1 + (rng.unit() * 12.0).floor() as i64).clamp(1, 12);
                params.insert("depth", ParamValue::I64(depth));
                dists.insert("depth".to_owned(), depth_dist.clone());
                value += 0.05 * (depth - 6).abs() as f64;
            }
            if model < 2 {
                let width = rng.unit();
                params.insert("width", ParamValue::F64(width));
                dists.insert("width".to_owned(), width_dist.clone());
                value += 0.01 * width;
            }
            complete(number, params, dists, value)
        })
        .collect();
    (trials, models)
}

/// Conditional importances are a pure function of the trials: repeated calls
/// and a view filled in reverse order give identical bits, and every
/// parameter, branch-only ones included, is assessed.
#[test]
fn conditional_is_deterministic() {
    let (trials, _) = conditional_study(80, 0xc0de_d00d);
    let evaluator = PedAnova::new().with_conditional(true);
    let first = evaluator
        .param_importances(&view_of(trials.clone()), 0)
        .unwrap();
    let mut reversed = trials;
    reversed.reverse();
    let second = evaluator.param_importances(&view_of(reversed), 0).unwrap();
    assert_eq!(first.len(), 5, "{first:?}");
    assert_eq!(first.len(), second.len());
    for (
        ParamImportance {
            name: a_name,
            importance: a_value,
        },
        ParamImportance {
            name: b_name,
            importance: b_value,
        },
    ) in first.iter().zip(&second)
    {
        assert_eq!(a_name, b_name);
        assert_eq!(a_value.to_bits(), b_value.to_bits(), "{a_name}");
    }
    assert!(
        first
            .iter()
            .all(|entry| entry.importance.is_finite() && entry.importance >= 0.0)
    );
}

/// Conditional importances on <code>[conditional_study](80, 0xC0DE_D00D)</code> match
/// the values Optuna 5.0.0.dev's `PedAnovaImportanceEvaluator().evaluate`
/// (conditional PED-ANOVA) produced on the same trials, to within `1e-17`
/// observed. `lr` scores `0.0` because no `mlp` trial reaches the top set.
#[test]
fn conditional_optuna_golden() {
    let (trials, _) = conditional_study(80, 0xc0de_d00d);
    let raw = PedAnova::new()
        .with_conditional(true)
        .param_importances(&view_of(trials), 0)
        .unwrap();
    let expected = [
        ("x", 0.016204028390758646),
        ("depth", 0.0036760831593654984),
        ("model", 0.001998971792733303),
        ("width", 0.0011215889938751722),
        ("lr", 0.0),
    ];
    assert_eq!(raw.len(), expected.len(), "{raw:?}");
    for (
        ParamImportance {
            name,
            importance: value,
        },
        (expected_name, expected_value),
    ) in raw.iter().zip(expected)
    {
        assert_eq!(name, expected_name);
        assert!(
            (value - expected_value).abs() < 1e-12,
            "`{name}`: atune {value}, optuna {expected_value}"
        );
    }
}
