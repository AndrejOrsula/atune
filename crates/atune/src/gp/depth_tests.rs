//! Tests for GP-EI's opt-in model-depth settings: ARD, constraints, pending
//! points, the mixed-space search and the multi-objective acquisition.
//!
//! Each setting is off by default; the first test pins that turning on a
//! setting that has nothing to act on reproduces the default output bit for
//! bit, so the defaults and existing reference values are unchanged.

#![expect(
    clippy::cast_precision_loss,
    reason = "tests cast small counts to `f64`"
)]
#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::{Gp, GpEi, HyperFit, MAX_PENDING, Posterior};
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::pareto;
use atune_core::sampler::{Qmc, Sampler};
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};

const STUDY: StudyId = StudyId::new(1);

fn meta(seed: u64, number: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), seed)
}

fn float_space(names: &[&str]) -> SpaceSchema {
    SpaceSchema::try_new(names.iter().map(|name| {
        ParamSpec::try_new(*name, Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap()
    }))
    .unwrap()
}

fn f(params: &Assignment, name: &str) -> f64 {
    params.get(name).and_then(ParamValue::as_f64).unwrap()
}

/// A completed trial with the given params, values and constraints.
fn completed(
    number: u64,
    space: &SpaceSchema,
    params: Assignment,
    values: Vec<f64>,
    constraints: Vec<f64>,
) -> FrozenTrial {
    let mut trial = FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
    trial.state = TrialState::Complete;
    for spec in space {
        trial
            .distributions
            .insert(spec.name().to_owned(), spec.distribution().clone());
    }
    trial.params = params;
    trial.values = Some(values);
    trial.constraints = constraints;
    trial
}

/// A view with `n` Qmc-placed completed trials scored by `objective` and
/// `constraints`.
fn populated(
    space: &SpaceSchema,
    directions: Vec<Direction>,
    n: u64,
    objective: impl Fn(&Assignment) -> Vec<f64>,
    constraints: impl Fn(&Assignment) -> Vec<f64>,
) -> StudyView {
    let mut view = StudyView::new(STUDY, directions, Some(space.clone()));
    let qmc = Qmc::new();
    for number in 0..n {
        let params = qmc.sample_relative(&view, &meta(0, number), space).unwrap();
        let values = objective(&params);
        let cons = constraints(&params);
        view.upsert(completed(number, space, params, values, cons));
    }
    view
}

fn sphere(params: &Assignment) -> Vec<f64> {
    let x = f(params, "x") - 0.3;
    let y = f(params, "y") - 0.6;
    vec![x.mul_add(x, y * y)]
}

fn none(_: &Assignment) -> Vec<f64> {
    Vec::new()
}

fn assert_in_support(space: &SpaceSchema, assignment: &Assignment) {
    assert_eq!(assignment.len(), space.len());
    for spec in space {
        assert!(
            spec.distribution()
                .contains(assignment.get(spec.name()).unwrap()),
            "{} out of support",
            spec.name()
        );
    }
}

/// DEFAULTS UNCHANGED: every new setting is off by default, and a setting with
/// nothing to act on (no constraints recorded, nothing running, one objective)
/// routes through the opt-in path yet reproduces the default proposal exactly.
#[test]
fn inert_opt_in_settings_reproduce_the_default_output() {
    let gp = GpEi::new();
    assert!(!gp.ard() && !gp.mixed_space() && !gp.constraints());
    assert!(!gp.pending_points() && !gp.multi_objective());
    assert!(!gp.reads_constraints());

    let space = float_space(&["x", "y"]);
    let view = populated(&space, vec![Direction::Minimize], 20, sphere, none);
    let base = GpEi::new().with_candidates(128);
    let want = base.sample_relative(&view, &meta(42, 20), &space).unwrap();
    for variant in [
        base.clone().with_pending_points(true),
        base.clone().with_constraints(true),
        base.clone().with_multi_objective(true),
        base.clone()
            .with_pending_points(true)
            .with_constraints(true)
            .with_multi_objective(true),
    ] {
        assert!(variant.uses_extended_path());
        let got = variant
            .sample_relative(&view, &meta(42, 20), &space)
            .unwrap();
        assert_eq!(
            got, want,
            "an inert opt-in setting must not move the proposal"
        );
    }
    // The median-heuristic source is honored on the opt-in path too.
    let heuristic = base.with_hyperparameter_fit(HyperFit::MedianHeuristic);
    assert_eq!(
        heuristic
            .clone()
            .with_pending_points(true)
            .sample_relative(&view, &meta(42, 20), &space)
            .unwrap(),
        heuristic
            .sample_relative(&view, &meta(42, 20), &space)
            .unwrap()
    );
}

/// ARD through the sampler: deterministic for a seed, in support, a different
/// proposal from the isotropic sampler on the same history (so the setting is
/// read), and the fitted model gives the irrelevant axis the longer
/// lengthscale.
#[test]
fn ard_sampler_is_deterministic_and_fits_per_axis_lengthscales() {
    let space = float_space(&["x", "y"]);
    let objective = |p: &Assignment| vec![(9.0 * f(p, "x")).sin()];
    let view = populated(&space, vec![Direction::Minimize], 30, objective, none);
    let gp = GpEi::new().with_candidates(128).with_ard(true);
    let a = gp.sample_relative(&view, &meta(5, 30), &space).unwrap();
    let b = gp.sample_relative(&view, &meta(5, 30), &space).unwrap();
    assert_eq!(a, b);
    assert_in_support(&space, &a);
    let isotropic = GpEi::new()
        .with_candidates(128)
        .sample_relative(&view, &meta(5, 30), &space)
        .unwrap();
    assert_ne!(a, isotropic, "ARD must change the proposal");

    let inputs: Vec<Vec<f64>> = view
        .completed()
        .map(|t| vec![f(&t.params, "x"), f(&t.params, "y")])
        .collect();
    let targets: Vec<f64> = view
        .completed()
        .map(|t| t.values.as_ref().unwrap()[0])
        .collect();
    let model = Gp::try_new_with_map(&inputs, &targets, &[], /* ard */ true).unwrap();
    let ls = model.lengthscales();
    assert!(ls[1] > 3.0 * ls[0], "irrelevant y must be longer: {ls:?}");
    assert!((model.lengthscale() - (ls[0] * ls[1]).sqrt()).abs() < 1e-12);
}

/// FEASIBILITY PROBABILITY: `log_prob_below` is `ln Φ((t − μ)/σ)` of the
/// posterior in objective units, near `0` (probability one) deep inside the
/// feasible region and very negative deep inside the infeasible one.
#[test]
fn feasibility_probability_matches_the_posterior() {
    let inputs: Vec<Vec<f64>> = (0..9).map(|i| vec![f64::from(i) / 8.0]).collect();
    // c(x) = x − 0.5: feasible for x ≤ 0.5.
    let values: Vec<f64> = inputs.iter().map(|x| x[0] - 0.5).collect();
    let gp = Gp::try_new(&inputs, &values).unwrap();
    for x in [0.05, 0.3, 0.49, 0.62, 0.95] {
        let Posterior { mean, variance } = gp.posterior(&[x]);
        let sigma = variance.sqrt();
        let p = gp.log_prob_below(&[x], 0.0).exp();
        let z = -mean / sigma;
        let want = super::std_normal_cdf(z);
        // The 1e-12 stabilizer is in standardized units; it cannot move Φ here.
        assert!((p - want).abs() < 1e-6, "x={x}: {p} vs {want}");
    }
    assert!(gp.log_prob_below(&[0.1], 0.0) > -1e-6);
    assert!(gp.log_prob_below(&[0.9], 0.0) < -20.0);
    // A shifted threshold moves the boundary.
    assert!(gp.log_prob_below(&[0.7], 0.3).exp() > 0.99);
}

/// CONSTRAINED ACQUISITION: maximizing `x` under `x ≤ 0.35`, the constrained
/// sampler proposes a near-feasible point while the unconstrained one runs to
/// the infeasible edge; and it reads constraints only when on.
#[test]
fn constrained_acquisition_respects_the_feasible_region() {
    let space = float_space(&["x"]);
    let objective = |p: &Assignment| vec![f(p, "x")];
    let constraint = |p: &Assignment| vec![f(p, "x") - 0.35];
    let view = populated(&space, vec![Direction::Maximize], 16, objective, constraint);

    let plain = GpEi::new().with_candidates(256);
    let constrained = plain.clone().with_constraints(true);
    assert!(constrained.reads_constraints());
    let x_plain = f(
        &plain.sample_relative(&view, &meta(3, 16), &space).unwrap(),
        "x",
    );
    let got = constrained
        .sample_relative(&view, &meta(3, 16), &space)
        .unwrap();
    let x_con = f(&got, "x");
    assert!(x_plain > 0.7, "unconstrained runs to the edge: {x_plain}");
    assert!(
        x_con < 0.45,
        "constrained stays near the feasible region: {x_con}"
    );
    assert_eq!(
        got,
        constrained
            .sample_relative(&view, &meta(3, 16), &space)
            .unwrap(),
        "deterministic"
    );
}

/// With no feasible trial yet the EI term is dropped and the feasibility terms
/// steer the search toward the feasible region.
#[test]
fn all_infeasible_history_searches_for_feasibility() {
    let space = float_space(&["x"]);
    let objective = |p: &Assignment| vec![f(p, "x")];
    // Feasible only for x ≥ 0.97, which the Qmc warmup never hits below.
    let constraint = |p: &Assignment| vec![0.97 - f(p, "x")];
    let view = populated(&space, vec![Direction::Minimize], 12, objective, constraint);
    assert!(
        view.completed()
            .all(|t| !pareto::is_feasible(&t.constraints)),
        "the fixture has no feasible trial"
    );
    let got = GpEi::new()
        .with_candidates(256)
        .with_constraints(true)
        .sample_relative(&view, &meta(9, 12), &space)
        .unwrap();
    assert!(f(&got, "x") > 0.85, "moves toward feasibility: {got:?}");
}

/// THE BELIEVER: conditioning on a pending point leaves the incumbent and the
/// hyperparameters alone, keeps the posterior mean there, collapses its
/// variance, and so lowers the acquisition at that point.
#[test]
fn kriging_believer_lowers_the_acquisition_at_a_pending_point() {
    let inputs: Vec<Vec<f64>> = vec![
        vec![0.1, 0.2],
        vec![0.8, 0.3],
        vec![0.4, 0.9],
        vec![0.6, 0.6],
    ];
    let targets = vec![1.0, 0.4, 0.7, 0.2];
    let gp = Gp::try_new_with_mle(&inputs, &targets, 11).unwrap();
    let pending = vec![vec![0.7, 0.45]];
    let believer = gp.condition_on_pending(&pending).unwrap();
    assert_eq!(believer.n_observed(), 4);
    assert_eq!(believer.n_train(), 5);
    assert_eq!(believer.lengthscale(), gp.lengthscale());
    let Posterior {
        mean: mean_before,
        variance: var_before,
    } = gp.posterior(&pending[0]);
    let Posterior {
        mean: mean_after,
        variance: var_after,
    } = believer.posterior(&pending[0]);
    assert!((mean_after - mean_before).abs() < 1e-3);
    assert!(var_after < 1e-2 * var_before, "{var_after} vs {var_before}");
    let before = gp.log_ei(&pending[0], Direction::Minimize);
    let after = believer.log_ei(&pending[0], Direction::Minimize);
    assert!(
        after < before - 1.0,
        "logEI {after} must drop below {before}"
    );
    // The incumbent is still the best real observation.
    assert_eq!(
        believer.best_target(Direction::Minimize),
        gp.best_target(Direction::Minimize)
    );
    // A malformed pending point is refused.
    let _ = gp.condition_on_pending(&[vec![0.5]]).unwrap_err();
}

/// Pending points through the sampler: a running sibling at the default
/// proposal pushes the next proposal elsewhere, deterministically.
#[test]
fn a_running_sibling_moves_the_proposal() {
    let space = float_space(&["x", "y"]);
    let mut view = populated(&space, vec![Direction::Minimize], 20, sphere, none);
    // The heuristic fit's tiny noise keeps the proposal off the training points,
    // so a sibling there is genuinely new information.
    let base = GpEi::new()
        .with_candidates(256)
        .with_hyperparameter_fit(HyperFit::MedianHeuristic);
    let first = base.sample_relative(&view, &meta(42, 21), &space).unwrap();
    assert!(
        view.completed().all(|t| t.params != first),
        "the fixture proposes an unevaluated point"
    );

    let mut running = FrozenTrial::new(TrialId::new(21), TrialNumber::new(20), STUDY, 0);
    running.state = TrialState::Running;
    running.params = first.clone();
    view.upsert(running);

    let pending = base.clone().with_pending_points(true);
    let second = pending
        .sample_relative(&view, &meta(42, 21), &space)
        .unwrap();
    assert_ne!(
        second, first,
        "the believer must move off the pending point"
    );
    let dx = f(&second, "x") - f(&first, "x");
    let dy = f(&second, "y") - f(&first, "y");
    assert!(dx.hypot(dy) > 1e-3);
    assert_eq!(
        second,
        pending
            .sample_relative(&view, &meta(42, 21), &space)
            .unwrap()
    );
    // Without the setting the running trial is ignored.
    assert_eq!(
        base.sample_relative(&view, &meta(42, 21), &space).unwrap(),
        first
    );
    const { assert!(MAX_PENDING >= 1) };
}

/// The Hamming kernel: a categorical axis contributes `w·1[a ≠ b]`, so every
/// unseen coordinate is equally far from every training category, unlike the
/// unit-encoding distance.
#[test]
fn hamming_kernel_treats_categories_as_equidistant() {
    // Three categories at unit centres 1/6, 1/2, 5/6.
    let inputs = vec![vec![1.0 / 6.0], vec![0.5], vec![5.0 / 6.0]];
    let gp = Gp::try_new_with_map(&inputs, &[0.0, 1.0, 2.0], &[true], /* ard */ false).unwrap();
    let variance = |x: f64| gp.posterior(&[x]).variance;
    assert!(variance(0.5) < variance(0.3));
    assert!((variance(0.3) - variance(0.95)).abs() < 1e-12);
    // The Euclidean kernel would make 0.3 closer to the data than 0.95.
    let euclid =
        Gp::try_new_with_map(&inputs, &[0.0, 1.0, 2.0], &[false], /* ard */ false).unwrap();
    assert!((euclid.posterior(&[0.3]).variance - euclid.posterior(&[0.95]).variance).abs() > 1e-6);
    let _ = Gp::try_new_with_map(
        &inputs,
        &[0.0, 1.0, 2.0],
        &[true, false],
        /* ard */ false,
    )
    .unwrap_err();
}

/// MIXED SPACE through the sampler: categorical and integer proposals are legal,
/// deterministic, differ from the default sampler's on the same history (so the
/// setting is read), and the categorical-aware search finds the good category.
#[test]
fn mixed_space_search_finds_the_good_category() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop", "lion"])
                .unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("layers", Distribution::try_new_with_int(1, 6).unwrap()).unwrap(),
        ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
    ])
    .unwrap();
    let objective = |p: &Assignment| {
        let cat = match p.get("opt").unwrap() {
            ParamValue::Cat(i) => *i,
            other => panic!("{other:?}"),
        };
        let layers = p.get("layers").and_then(ParamValue::as_i64).unwrap() as f64;
        let x = f(p, "x");
        let penalty = if cat == 2 { 0.0 } else { 3.0 };
        vec![penalty + (layers - 4.0).abs() * 0.3 + (x - 0.5).powi(2)]
    };
    let view = populated(&space, vec![Direction::Minimize], 24, objective, none);
    // The candidate count is read only by the earlier random-candidate search.
    let gp = GpEi::new()
        .with_optuna_search(false)
        .with_candidates(256)
        .with_mixed_space(true);
    assert!(gp.mixed_space());
    let got = gp.sample_relative(&view, &meta(17, 24), &space).unwrap();
    assert_in_support(&space, &got);
    assert_eq!(got.get("opt"), Some(&ParamValue::Cat(2)), "{got:?}");
    assert_eq!(
        got,
        gp.sample_relative(&view, &meta(17, 24), &space).unwrap()
    );
    let default = GpEi::new()
        .with_optuna_search(false)
        .with_candidates(256)
        .sample_relative(&view, &meta(17, 24), &space)
        .unwrap();
    assert_ne!(
        got, default,
        "the mixed-space search must change the proposal"
    );
    // ARD and the mixed search compose.
    let both = gp
        .with_ard(true)
        .sample_relative(&view, &meta(17, 24), &space)
        .unwrap();
    assert_in_support(&space, &both);
}

fn two_objectives(p: &Assignment) -> Vec<f64> {
    let x = f(p, "x");
    let y = f(p, "y");
    vec![
        x.mul_add(x, y * y),
        (x - 1.0).mul_add(x - 1.0, (y - 1.0) * (y - 1.0)),
    ]
}

/// MULTI-OBJECTIVE: with the setting on, a two-objective study is modeled
/// (log EHVI) instead of falling back to Qmc; deterministic and in support, and
/// it composes with constraints and pending points.
#[test]
fn multi_objective_log_ehvi_drives_the_proposal() {
    let space = float_space(&["x", "y"]);
    let directions = vec![Direction::Minimize, Direction::Minimize];
    let view = populated(&space, directions.clone(), 20, two_objectives, none);
    let qmc = Qmc::new()
        .sample_relative(&view, &meta(4, 20), &space)
        .unwrap();
    assert_eq!(
        GpEi::new()
            .sample_relative(&view, &meta(4, 20), &space)
            .unwrap(),
        qmc,
        "off by default: the space-filling fallback"
    );
    let mo = GpEi::new().with_candidates(128).with_multi_objective(true);
    let got = mo.sample_relative(&view, &meta(4, 20), &space).unwrap();
    assert_ne!(got, qmc);
    assert_in_support(&space, &got);
    assert_eq!(
        got,
        mo.sample_relative(&view, &meta(4, 20), &space).unwrap()
    );
    // The Pareto set of this problem is the diagonal x = y; EHVI proposes near it.
    assert!((f(&got, "x") - f(&got, "y")).abs() < 0.35, "{got:?}");

    let constraint = |p: &Assignment| vec![f(p, "x") - 0.6];
    let mut constrained_view = populated(&space, directions, 20, two_objectives, constraint);
    let composed = mo.with_constraints(true).with_pending_points(true);
    let got = composed
        .sample_relative(&constrained_view, &meta(4, 20), &space)
        .unwrap();
    assert_in_support(&space, &got);
    assert!(f(&got, "x") < 0.7, "the constraint is honored: {got:?}");
    // A running trial 20 at the next ask's proposal moves that ask (trial 21),
    // so pending points compose with EHVI and constraints too.
    let next = composed
        .sample_relative(&constrained_view, &meta(4, 21), &space)
        .unwrap();
    let mut running = FrozenTrial::new(TrialId::new(21), TrialNumber::new(20), STUDY, 0);
    running.state = TrialState::Running;
    running.params = next.clone();
    constrained_view.upsert(running);
    let moved = composed
        .sample_relative(&constrained_view, &meta(4, 21), &space)
        .unwrap();
    assert_ne!(moved, next, "the believer must move off the pending point");
    assert!(
        f(&moved, "x") < 0.7,
        "the constraint is still honored: {moved:?}"
    );
}

/// Under the default MAP fit the believed value at a running trial's point
/// already beats the incumbent, so EI there rests on that improvement rather
/// than on variance. The believer must still move the next ask: the fantasy
/// becomes the incumbent, as in the classic kriging believer, or the proposal
/// would duplicate the running trial.
#[test]
fn pending_points_move_the_proposal_under_the_default_fit() {
    let space = float_space(&["x", "y"]);
    let mut view = populated(&space, vec![Direction::Minimize], 20, sphere, none);
    let pending = GpEi::new().with_candidates(256).with_pending_points(true);
    let first = pending
        .sample_relative(&view, &meta(42, 21), &space)
        .unwrap();
    let mut running = FrozenTrial::new(TrialId::new(21), TrialNumber::new(20), STUDY, 0);
    running.state = TrialState::Running;
    running.params = first.clone();
    view.upsert(running);
    let second = pending
        .sample_relative(&view, &meta(42, 21), &space)
        .unwrap();
    assert_ne!(
        second, first,
        "the believer must move off the pending point"
    );
    assert_in_support(&space, &second);
}
