//! Unit tests for the CARBS sampler: the cost convention validation, the
//! deterministic acquisition, the driven/categorical split, the warmup fallback,
//! and a compact set of exact goldens (the full oracle lives in
//! `atune_bench/tests/carbs_oracle.rs`).

#![expect(
    clippy::excessive_precision,
    reason = "tests pin full-precision reference constants"
)]
#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::{Carbs, subsample_frontier_origins};
use crate::gp;
use crate::gp::{Gp, Posterior};
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::sampler::{Qmc, Sampler};
use atune_core::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
use std::f64::consts;

const STUDY: StudyId = StudyId::new(0);
const SEED: u64 = 12_345;

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol + tol * want.abs(),
        "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e}",
        (got - want).abs()
    );
}

/// A two-float space over `x0 ∈ [-5, 5]` and `r ∈ [0, 1]`.
fn two_float_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x0", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("r", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
    ])
    .unwrap()
}

/// A completed two-objective trial with float params `x0`, `r` and values
/// `[perf, cost]`.
fn trial(number: u64, x0: f64, r: f64, perf: f64, cost: f64) -> FrozenTrial {
    let mut params = Assignment::new();
    params.insert("x0", ParamValue::F64(x0));
    params.insert("r", ParamValue::F64(r));
    let mut t = FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
    t.state = TrialState::Complete;
    t.params = params;
    t.values = Some(vec![perf, cost]);
    t
}

/// A view with `n` completed two-objective trials on a deterministic lattice:
/// performance is a bowl in `x0` sweetened by the resource `r`, and cost grows
/// with `r` — the structure CARBS is built for.
fn view_with_history(space: &SpaceSchema, directions: Vec<Direction>, n: u64) -> StudyView {
    let mut view = StudyView::new(STUDY, directions, Some(space.clone()));
    for i in 0..n {
        let x0 = -4.0
            + 8.0 * (f64::from(u32::try_from(i).unwrap()) / f64::from(u32::try_from(n).unwrap()));
        let r = f64::from(u32::try_from(i % 5).unwrap()) / 5.0;
        let perf = x0 * x0 - 5.0 * r; // minimize: lower is better
        let cost = (3.0 * r).exp(); // minimize: cheaper is better
        view.upsert(trial(i, x0, r, perf, cost));
    }
    view
}

fn meta(number: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), SEED)
}

// =========================================================== exact goldens

/// THE ANALYTIC EI GOLDEN: `σ·(φ(z) + z·Φ(z))` against a 60-dps `mpmath`
/// reference, with and without an exploration bias. A wrong `z` or a dropped
/// `σφ(z)` term reddens it.
#[test]
fn expected_improvement_matches_the_reference() {
    // (μ, σ, best, bias, EI) from mpmath at 60 dps.
    // z = 1.0.
    close(
        super::super::expected_improvement(1.5, 0.5, 1.0, 0.0),
        0.541_657_735_293_843_149_19,
        1e-12,
        "EI(z=1)",
    );
    // z = (2 - 1 - 0.25)/0.8 = 0.9375, the bias term is not optional.
    close(
        super::super::expected_improvement(2.0, 0.8, 1.0, 0.25),
        0.824_971_091_966_981_002_37,
        1e-12,
        "EI(bias)",
    );
    // A point the model knows exactly (σ = 0) has no expected improvement.
    assert_eq!(super::super::expected_improvement(2.0, 0.0, 1.0, 0.0), 0.0);
    assert_eq!(
        super::super::expected_improvement(2.0, f64::NAN, 1.0, 0.0),
        0.0
    );
}

/// The analytic EI agrees with `exp(logEI)` in the safe regime, so the argmax
/// (which uses the numerically-stable [`log_ei`]) optimizes the same quantity the
/// golden pins.
#[test]
fn analytic_ei_agrees_with_stable_logei() {
    for &(mu, sigma, best) in &[(1.5, 0.5, 1.0), (0.7, 1.2, 0.3), (2.0, 0.4, 1.9)] {
        let direct = super::super::expected_improvement(mu, sigma, best, 0.0);
        let stable = gp::log_ei(mu, sigma, best, Direction::Maximize).exp();
        close(stable, direct, 1e-9, "EI vs exp(logEI)");
    }
}

/// THE LOG-COST TRANSFORM GOLDEN: the exact transform CARBS models cost in,
/// guarding the non-positive costs that have no place on a log axis.
#[test]
fn log_cost_transform_is_exact_and_guarded() {
    close(super::log_cost(1.0).unwrap(), 0.0, 1e-15, "ln 1");
    close(super::log_cost(consts::E).unwrap(), 1.0, 1e-15, "ln e");
    close(
        super::log_cost(20.0).unwrap(),
        2.995_732_273_553_990_993_4,
        1e-12,
        "ln 20",
    );
    assert_eq!(super::log_cost(0.0), None, "zero cost is dropped");
    assert_eq!(super::log_cost(-3.0), None, "negative cost is dropped");
    assert_eq!(
        super::log_cost(f64::INFINITY),
        None,
        "non-finite cost is dropped"
    );
}

/// THE BASELINE-GP POSTERIOR GOLDEN: the per-cost baseline surrogate — a
/// 1-D GP mapping `log-cost → oriented performance` — at a query between training
/// points, against a 60-dps `mpmath` evaluation of `μ = k*ᵀK⁻¹y`,
/// `σ² = k(x*,x*) − k*ᵀK⁻¹k*`. This is the surrogate whose value becomes
/// `best_mu` in the acquisition.
#[test]
fn baseline_gp_posterior_matches_the_reference() {
    // log-cost inputs [0, 1, 2], oriented perf on the frontier [0.5, 1.2, 1.5];
    // ℓ = 0.7, σ_f² = 1, σ_n² = 1e-6.
    let baseline = Gp::try_new_with_hyperparameters(
        &[vec![0.0], vec![1.0], vec![2.0]],
        &[0.5, 1.2, 1.5],
        0.7,
        1.0,
        1e-6,
    )
    .unwrap();
    let Posterior {
        mean,
        variance: var,
    } = baseline.posterior(&[1.5]);
    close(mean, 1.420_641_066_775_470_835, 1e-9, "baseline μ@1.5");
    close(var, 0.251_029_608_320_456_187_07, 1e-9, "baseline σ²@1.5");
}

/// THE BASELINE→EI GOLDEN: the second half of the acquisition chain —
/// `best_mu = baseline(a given log-cost)`, then `EI(perf μ, perf σ, best_mu)` —
/// against the independent reference. The FIRST half (the cost GP predicting a
/// candidate's log-cost that then indexes the baseline) is pinned separately by
/// [`super::acquisition`]'s own `best_mu` golden, so this test hard-codes the
/// log-cost rather than running the cost GP.
#[test]
fn baseline_lookup_feeding_ei_matches_the_reference() {
    let baseline = Gp::try_new_with_hyperparameters(
        &[vec![0.0], vec![1.0], vec![2.0]],
        &[0.5, 1.2, 1.5],
        0.7,
        1.0,
        1e-6,
    )
    .unwrap();
    // A candidate predicted to cost log-cost 1.5 → best_mu = baseline μ@1.5.
    let best_mu = baseline.posterior(&[1.5]).mean;
    // Its performance posterior is N(1.8, 0.4²).
    let ei = super::super::expected_improvement(1.8, 0.4, best_mu, 0.0);
    close(ei, 0.416_091_016_792_769_173_35, 1e-9, "chained EI");
}

// ==================================================== convention validation

/// The two-objective cost convention is validated in `infer_relative_space`: a
/// study that is not `[<performance>, Minimize(cost)]` is refused, not silently
/// mis-optimized.
#[test]
fn the_cost_convention_is_validated() {
    let space = two_float_space();
    let carbs = Carbs::new();

    // A single-objective study is refused.
    let single = StudyView::new(STUDY, vec![Direction::Minimize], Some(space.clone()));

    let _ = carbs
        .infer_relative_space(&single)
        .expect_err("a 1-objective study must be refused");

    // Three objectives are refused.
    let triple = StudyView::new(
        STUDY,
        vec![
            Direction::Minimize,
            Direction::Minimize,
            Direction::Minimize,
        ],
        Some(space.clone()),
    );

    let _ = carbs
        .infer_relative_space(&triple)
        .expect_err("3 objectives refused");

    // A cost objective declared Maximize is refused (cost is spent, not maximized).
    let cost_max = StudyView::new(
        STUDY,
        vec![Direction::Minimize, Direction::Maximize],
        Some(space.clone()),
    );

    let _ = carbs
        .infer_relative_space(&cost_max)
        .expect_err("a Maximize cost objective must be refused");

    // The canonical [Minimize perf, Minimize cost] is accepted, and returns the
    // declared space verbatim.
    let ok = StudyView::new(
        STUDY,
        vec![Direction::Minimize, Direction::Minimize],
        Some(space.clone()),
    );
    assert_eq!(
        carbs.infer_relative_space(&ok).unwrap().len(),
        space.len(),
        "the canonical study is accepted"
    );

    // A Maximize performance objective (with Minimize cost) is fine.
    let perf_max = StudyView::new(
        STUDY,
        vec![Direction::Maximize, Direction::Minimize],
        Some(space),
    );

    carbs
        .infer_relative_space(&perf_max)
        .expect("Maximize perf is fine");
}

/// `with_cost_objective(0)` swaps the convention: cost is index 0, performance
/// index 1.
#[test]
fn the_cost_index_is_configurable() {
    let space = two_float_space();
    let carbs = Carbs::new().with_cost_objective(0);
    assert_eq!(carbs.cost_objective(), 0);

    // cost at index 0 must be Minimize; performance at index 1.
    let ok = StudyView::new(
        STUDY,
        vec![Direction::Minimize, Direction::Maximize],
        Some(space.clone()),
    );
    carbs.infer_relative_space(&ok).unwrap();

    // If index 0 (the cost) is Maximize, it is refused.
    let bad = StudyView::new(
        STUDY,
        vec![Direction::Maximize, Direction::Minimize],
        Some(space),
    );
    let _ = carbs.infer_relative_space(&bad).unwrap_err();
}

// ============================================================ behaviour

/// Frontier iteration is in trial order, so the origin cap must rank by cost
/// before taking empirical quantiles.
#[test]
fn frontier_origins_are_subsampled_by_cost_quantiles() {
    let frontier = [0, 1, 2, 3, 4, 5];
    let log_cost = [100.0, 0.0, 50.0, 1.0, 99.0, 2.0];
    let inputs: Vec<Vec<f64>> = (0..6).map(|i| vec![f64::from(i)]).collect();

    let got = subsample_frontier_origins(&frontier, &log_cost, &inputs, 3);

    // Sorted costs are 0(i=1), 1(i=3), 2(i=5), 50(i=2), 99(i=4),
    // 100(i=0): the three empirical quantiles are ranks 0, 2 and 5.
    assert_eq!(got, vec![vec![1.0], vec![5.0], vec![0.0]]);
}

/// The trained path: above the warmup floor the suggestion comes from the
/// model, not the space-filling fallback, and it searches where the history's
/// cost-performance frontier lies; the same seed and the same completed history
/// then produce a bit-identical suggested assignment, and a fresh sampler
/// instance reproduces it (stateless-by-recomputation).
#[test]
fn same_seed_and_history_reproduce_the_assignment() {
    let space = two_float_space();
    let directions = vec![Direction::Minimize, Direction::Minimize];
    let view = view_with_history(&space, directions, 12);

    let first = Carbs::new()
        .sample_relative(&view, &meta(12), &space)
        .unwrap();
    let second = Carbs::new()
        .sample_relative(&view, &meta(12), &space)
        .unwrap();

    // Behaviour: twelve trials clear the max(5, 2·2) floor, so the GP
    // acquisition answers, not the QMC draw a degenerate fit falls back to.
    let qmc = Qmc::new()
        .with_schema_order(false)
        .sample_relative(&view, &meta(12), &space)
        .unwrap();
    assert_ne!(first, qmc, "the trained path must not be the fallback draw");
    // The frontier of the bowl `x0² − 5r` against `exp(3r)` is the four trials
    // nearest its floor (`x0 ∈ {−4/3, −2/3, 0, 2/3}`); the Gaussian-ball search
    // fans out from them, not from the steep walls at `|x0| ≥ 2`.
    let Some(ParamValue::F64(x0)) = first.get("x0") else {
        panic!("x0 is not bound to a float");
    };
    assert!(
        x0.abs() < 2.0,
        "the trained suggestion x0 = {x0} left the frontier for the bowl's walls"
    );

    // Compare the chosen params' exact f64 bits.
    for name in ["x0", "r"] {
        let (Some(ParamValue::F64(a)), Some(ParamValue::F64(b))) =
            (first.get(name), second.get(name))
        else {
            panic!("missing {name}");
        };
        assert_eq!(a.to_bits(), b.to_bits(), "{name} is not bit-reproducible");
    }
}

/// The cost-blind ablation scores against the global incumbent and reads no
/// cost model, so it fits none: a failed fit of the unused cost GP can no
/// longer force the fallback draw. The cost-aware search still fits both.
#[test]
fn a_cost_blind_search_never_fits_the_cost_model() {
    let space = two_float_space();
    let view = view_with_history(&space, vec![Direction::Minimize, Direction::Minimize], 12);
    let driven = Carbs::driven_axes(&space).unwrap();
    for cost_aware in [true, false] {
        let carbs = Carbs::new().with_cost_aware(cost_aware);
        let layout = carbs.layout(&view).unwrap();
        let training = super::collect_training(&view, &driven, &layout);
        let fitted = carbs.fit_models(&training, &layout, SEED).unwrap();
        assert_eq!(
            fitted.cost_model.is_some(),
            cost_aware,
            "cost_aware = {cost_aware}: the cost model is fitted exactly when it is read"
        );
    }
}

/// THE MAXIMIZE-PERFORMANCE GUARD. A `[Maximize(perf), Minimize(cost)]`
/// study on performance `v` and a `[Minimize(perf), Minimize(cost)]` study on `−v`
/// (same params, same cost) describe the SAME optimization: [`orient`](super::orient)
/// folds both into one higher-is-better frame, and the `[perf_dir, Minimize]`
/// direction fed to `pareto_front_indices` flips consistently, so the frontier,
/// the three GPs and the whole acquisition are frame-invariant and CARBS must
/// suggest a **bit-identical** assignment. Every other CARBS test drives a
/// Minimize-perf study, so without this a flipped `orient(_, Maximize)` (which
/// would invert the search on every maximize study) would ship green.
#[test]
fn the_maximize_perf_frame_mirrors_minimize_to_the_bit() {
    let space = two_float_space();
    // Same lineage both ways; the Minimize-perf frame negates the performance value
    // (cost is Minimize and unchanged in both). `n = 12` is above the warmup floor,
    // so the GP acquisition — and `orient` — actually runs.
    let build = |perf_dir: Direction| -> StudyView {
        let mut view = StudyView::new(
            STUDY,
            vec![perf_dir, Direction::Minimize],
            Some(space.clone()),
        );
        for i in 0..12u64 {
            let x0 = -4.0 + 8.0 * (f64::from(u32::try_from(i).unwrap()) / 12.0);
            let r = f64::from(u32::try_from(i % 5).unwrap()) / 5.0;
            let raw = x0.mul_add(x0, -5.0 * r); // the natural minimize-is-better perf
            let cost = (3.0 * r).exp();
            let perf = match perf_dir {
                Direction::Maximize => raw,
                Direction::Minimize => -raw,
            };
            view.upsert(trial(i, x0, r, perf, cost));
        }
        view
    };
    let maximize = Carbs::new()
        .sample_relative(&build(Direction::Maximize), &meta(12), &space)
        .unwrap();
    let minimize = Carbs::new()
        .sample_relative(&build(Direction::Minimize), &meta(12), &space)
        .unwrap();
    for name in ["x0", "r"] {
        let (Some(ParamValue::F64(a)), Some(ParamValue::F64(b))) =
            (maximize.get(name), minimize.get(name))
        else {
            panic!("missing {name}");
        };
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{name}: a Maximize study on v and a Minimize study on −v must suggest \
             identically; a flipped Maximize orientation would diverge them"
        );
    }
}

/// Below the warmup floor CARBS draws the space-filling [`Qmc`] sequence exactly,
/// so an early trial's suggestion equals a standalone `Qmc` draw.
#[test]
fn below_warmup_carbs_equals_qmc() {
    let space = two_float_space();
    let directions = vec![Direction::Minimize, Direction::Minimize];
    // Only two completed trials: below the max(5, 2·2) = 5 floor.
    let view = view_with_history(&space, directions, 2);

    let carbs = Carbs::new()
        .sample_relative(&view, &meta(2), &space)
        .unwrap();
    // CARBS keeps the established sorted-axis QMC warmup.
    let qmc = Qmc::new()
        .with_schema_order(false)
        .sample_relative(&view, &meta(2), &space)
        .unwrap();
    assert_eq!(
        carbs, qmc,
        "below the warmup floor CARBS must be the Qmc draw"
    );
}

/// A finite but unrepresentable objective spread makes the GP fit refuse the
/// model; CARBS must take its existing deterministic QMC fallback.
#[test]
fn extreme_objective_spread_falls_back_to_qmc() {
    let space = two_float_space();
    let mut view = StudyView::new(
        STUDY,
        vec![Direction::Maximize, Direction::Minimize],
        Some(space.clone()),
    );
    for i in 0..12_u64 {
        let x0 = -4.0 + 8.0 * (f64::from(u32::try_from(i).unwrap()) / 12.0);
        let r = f64::from(u32::try_from(i % 5).unwrap()) / 5.0;
        let perf = if i % 2 == 0 { -1e308 } else { 1e308 };
        view.upsert(trial(i, x0, r, perf, (3.0 * r).exp()));
    }

    let got = Carbs::new()
        .sample_relative(&view, &meta(12), &space)
        .unwrap();
    let qmc = Qmc::new()
        .with_schema_order(false)
        .sample_relative(&view, &meta(12), &space)
        .unwrap();
    assert_eq!(got, qmc, "a refused finite-target model falls back to QMC");
}

/// The suggestion binds every declared parameter and each value lies in its
/// declared support.
#[test]
fn a_suggestion_binds_every_parameter_in_support() {
    let space = two_float_space();
    let directions = vec![Direction::Minimize, Direction::Minimize];
    let view = view_with_history(&space, directions, 16);
    let assignment = Carbs::new()
        .sample_relative(&view, &meta(16), &space)
        .unwrap();

    for spec in &space {
        let value = assignment.get(spec.name()).expect("bound");
        assert!(
            spec.distribution().contains(value),
            "{} out of support: {value:?}",
            spec.name()
        );
    }
}

/// A mixed space drives the numeric axes with the model and draws a categorical
/// independently — a coarse-but-honest v1 stance. The categorical is bound and
/// valid, and the whole suggestion is still deterministic.
#[test]
fn a_categorical_axis_is_drawn_independently() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("x0", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("r", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new(
            "kind",
            Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let directions = vec![Direction::Minimize, Direction::Minimize];

    let mut view = StudyView::new(STUDY, directions, Some(space.clone()));
    for i in 0..16u64 {
        let mut params = Assignment::new();
        let x0 = -4.0 + 0.5 * f64::from(u32::try_from(i).unwrap());
        params.insert("x0", ParamValue::F64(x0));
        params.insert(
            "r",
            ParamValue::F64(f64::from(u32::try_from(i % 5).unwrap()) / 5.0),
        );
        params.insert("kind", ParamValue::Cat(u32::try_from(i % 3).unwrap()));
        let mut t = FrozenTrial::new(TrialId::new(i + 1), TrialNumber::new(i), STUDY, 0);
        t.state = TrialState::Complete;
        t.params = params;
        t.values = Some(vec![x0 * x0, f64::from(u32::try_from(i % 5 + 1).unwrap())]);
        view.upsert(t);
    }

    let a = Carbs::new()
        .sample_relative(&view, &meta(16), &space)
        .unwrap();
    let kind = a.get("kind").expect("categorical bound");
    assert!(
        Distribution::try_new_with_categorical_labels(["a", "b", "c"])
            .unwrap()
            .contains(kind),
        "categorical out of support"
    );
    let b = Carbs::new()
        .sample_relative(&view, &meta(16), &space)
        .unwrap();
    assert_eq!(a, b, "the mixed-space suggestion must be reproducible");
}

/// A purely categorical space has nothing for CARBS to model, and is refused with
/// a clear error rather than degenerating into random search under CARBS's name.
#[test]
fn a_purely_categorical_space_is_refused() {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "kind",
        Distribution::try_new_with_categorical_labels(["a", "b"]).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let directions = vec![Direction::Minimize, Direction::Minimize];
    let view = StudyView::new(STUDY, directions, Some(space.clone()));

    let _ = Carbs::new()
        .sample_relative(&view, &meta(0), &space)
        .expect_err("a categorical-only space must be refused");
}

/// A define-by-run study (no declared space) yields an empty relative space and an
/// empty assignment — every parameter routes through `sample_independent`.
#[test]
fn a_define_by_run_study_yields_an_empty_relative_space() {
    let directions = vec![Direction::Minimize, Direction::Minimize];
    let view = StudyView::new(STUDY, directions, None);
    let carbs = Carbs::new();
    let space = carbs.infer_relative_space(&view).unwrap();
    assert!(space.is_empty());
    assert!(
        carbs
            .sample_relative(&view, &meta(0), &space)
            .unwrap()
            .is_empty()
    );
}

/// State is `None` (stateless-by-recomputation) and `reseed` is inert.
#[test]
fn carbs_is_stateless() {
    let carbs = Carbs::new();
    assert!(carbs.state().unwrap().is_none());
    carbs.reseed(1);
}
