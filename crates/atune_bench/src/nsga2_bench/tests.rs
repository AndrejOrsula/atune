#![allow(clippy::float_cmp, reason = "tests compare exact constants")]
use super::MoProblem;
use super::MoReport;
use super::MoSearcher;
use atune_core::space::Assignment;
use atune_core::space::ParamValue;
use atune_core::study::Direction;

/// The assignment at problem coordinates `coords`.
fn point(coords: &[f64]) -> Assignment {
    let mut a = Assignment::new();
    for (index, value) in coords.iter().enumerate() {
        a.insert(format!("x{index}"), ParamValue::F64(*value));
    }
    a
}

/// A report holding exactly `front` as its front.
fn report_of(front: Vec<Vec<f64>>, n_objectives: usize) -> MoReport {
    MoReport {
        label: "test".to_owned(),
        directions: vec![Direction::Minimize; n_objectives],
        values: front.clone(),
        constraints: Vec::new(),
        front,
        front_constraints: Vec::new(),
    }
}

#[test]
fn a_true_pareto_point_is_at_distance_zero_and_an_interior_point_is_not() {
    // ZDT1's front is g = 1, i.e. x₁.. = 0. f = (x₀, 1 − √x₀).
    let zdt1 = MoProblem::try_new_with_zdt1(6).unwrap();
    let on_front = zdt1.eval(&point(&[0.36, 0.0, 0.0, 0.0, 0.0, 0.0]));
    assert!((on_front[1] - 0.4).abs() < 1e-12, "f₂ = 1 − √0.36 = 0.4");
    assert!(
        zdt1.distance_to_front(&on_front) < 1e-3,
        "a true front point must measure as converged, got {}",
        zdt1.distance_to_front(&on_front)
    );
    let off_front = zdt1.eval(&point(&[0.36, 1.0, 1.0, 1.0, 1.0, 1.0]));
    assert!(
        zdt1.distance_to_front(&off_front) > 1.0,
        "a point with g = 10 must measure as far away"
    );

    // ZDT2's front is the concave f₂ = 1 − f₁².
    let zdt2 = MoProblem::try_new_with_zdt2(6).unwrap();
    let on_front = zdt2.eval(&point(&[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]));
    assert!((on_front[1] - 0.75).abs() < 1e-12, "f₂ = 1 − 0.25");
    assert!(zdt2.distance_to_front(&on_front) < 1e-3);

    // DTLZ2's front is the unit sphere octant, so ‖f‖ = 1 exactly.
    let dtlz2 = MoProblem::try_new_with_dtlz2(5).unwrap();
    let on_front = dtlz2.eval(&point(&[0.3, 0.7, 0.5, 0.5, 0.5]));
    let norm = on_front.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-12,
        "‖f‖ = 1 on the front, got {norm}"
    );
    assert!(dtlz2.distance_to_front(&on_front) < 1e-12);
}

#[test]
fn constr_ex_makes_the_unconstrained_optimum_illegal() {
    let problem = MoProblem::try_new_with_constr_ex().unwrap();
    assert!(problem.is_constrained());

    // (0.2, 0) is the unconstrained shape: small f₁, small f₂ — and illegal.
    let tempting = point(&[0.2, 0.0]);
    let values = problem.eval(&tempting);
    assert_eq!(values, vec![0.2, 5.0]);
    let constraints = problem.constraints(&tempting);
    assert!(
        constraints.iter().any(|value| *value > 0.0),
        "the tempting point must violate a constraint, got {constraints:?}"
    );

    // …and it really does dominate part of the legal front.
    let dominated = problem
        .true_front()
        .iter()
        .filter(|member| member[0] >= 0.2 && member[1] >= 5.0)
        .count();
    assert!(dominated > 0, "the trap must actually bite");

    // A point on the g₁ boundary is feasible and on the front.
    let legal = point(&[0.5, 1.5]);
    assert!(problem.constraints(&legal).iter().all(|v| *v <= 1e-12));
    assert!(problem.distance_to_front(&problem.eval(&legal)) < 1e-3);
}

#[test]
fn spread_is_zero_for_a_cloned_front_and_one_for_a_full_one() {
    let problem = MoProblem::try_new_with_zdt1(6).unwrap();
    let cloned = report_of(vec![vec![0.5, 0.5]; 8], 2);
    assert_eq!(cloned.spread(&problem), 0.0, "a clone farm has no spread");
    // …and the metric spacing games: a cloned front scores a *perfect* 0.
    assert_eq!(cloned.spacing(), 0.0);

    let full = report_of(
        (0..9)
            .map(|i| {
                let u = f64::from(i) / 8.0;
                vec![u, 1.0 - u.sqrt()]
            })
            .collect(),
        2,
    );
    assert!(
        full.spread(&problem) > 0.99,
        "a front reaching both extremes spans the range, got {}",
        full.spread(&problem)
    );
    assert!(full.convergence(&problem) < 1e-3);
}

#[test]
fn the_hypervolume_of_the_true_front_is_the_analytic_area() {
    // ZDT1 against (1.1, 1.1): ∫₀¹ (1.1 − (1 − √u)) du + 0.1·1.1
    //                        = 0.1 + 2/3 + 0.11 = 0.87667.
    let problem = MoProblem::try_new_with_zdt1(6).unwrap();
    let report = report_of(problem.true_front().to_vec(), 2);
    let hv = report.hypervolume(problem.reference()).unwrap();
    assert!(
        (hv - 0.876_67).abs() < 1e-3,
        "the true front's hypervolume must match the integral, got {hv}"
    );
}

#[test]
fn a_run_is_a_pure_function_of_its_inputs() {
    let problem = MoProblem::try_new_with_zdt1(6).unwrap();
    for searcher in MoSearcher::ALL {
        let a = super::run::run(searcher, &problem, 48, 3).unwrap();
        let b = super::run::run(searcher, &problem, 48, 3).unwrap();
        assert_eq!(a, b, "{} is not reproducible", searcher.label());
    }
}

#[test]
fn the_measured_arms_are_reproducible_and_labelled_uniquely() {
    let problem = MoProblem::try_new_with_zdt1(6).unwrap();
    for searcher in [MoSearcher::TpeHssp, MoSearcher::Nsga3] {
        let a = super::run::run(searcher, &problem, 48, 3).unwrap();
        let b = super::run::run(searcher, &problem, 48, 3).unwrap();
        assert_eq!(a, b, "{} is not reproducible", searcher.label());
        assert_eq!(a.evaluations(), 48);
    }
    for searcher in MoSearcher::EVERY {
        assert_eq!(MoSearcher::from_label(searcher.label()), Some(searcher));
    }
    assert_eq!(MoSearcher::from_label("motpe"), None);
}

/// Default TPE has no multi-objective model: on a multi-objective study it
/// draws exactly what uniform random search draws, and only the opt-in HSSP
/// split departs from it. The measurement harness depends on knowing which
/// arm is MOTPE.
#[test]
fn default_tpe_is_random_on_a_multi_objective_study_and_hssp_is_not() {
    let problem = MoProblem::try_new_with_zdt1(6).unwrap();
    let random = super::run::run(MoSearcher::Random, &problem, 48, 5).unwrap();
    let tpe = super::run::run(MoSearcher::Tpe, &problem, 48, 5).unwrap();
    let motpe = super::run::run(MoSearcher::TpeHssp, &problem, 48, 5).unwrap();
    assert_eq!(tpe.values, random.values);
    assert_ne!(motpe.values, random.values);
}

/// The feasibility **rates** count what actually happened, including nothing.
///
/// Regression test. Both rates used to build their numerator with the
/// division guard `count`, whose `.max(1)` is meaningless for a numerator: a
/// run in which *every* trial violated reported `1/8` feasible instead of
/// `0`, and the last-quarter rate — whose tail is two trials at this size —
/// reported `0.5`. That is a feasibility claim the run did not earn, in the
/// two numbers the constrained oracle reads.
#[test]
fn feasibility_rates_report_zero_when_nothing_is_feasible() {
    let with_constraints = |constraints: Vec<Vec<f64>>| MoReport {
        label: "test".to_owned(),
        directions: vec![Direction::Minimize; 2],
        values: vec![vec![0.0, 0.0]; constraints.len()],
        constraints,
        front: Vec::new(),
        front_constraints: Vec::new(),
    };

    let none = with_constraints(vec![vec![1.0]; 8]);
    assert_eq!(none.feasible_rate(), 0.0, "no trial satisfied anything");
    assert_eq!(none.tail_feasible_rate(4), 0.0);

    let all = with_constraints(vec![vec![-1.0]; 8]);
    assert_eq!(all.feasible_rate(), 1.0);
    assert_eq!(all.tail_feasible_rate(4), 1.0);

    // A genuine mix, so the fix is not just "always zero": 2 of 8 feasible
    // overall, and the last quarter (2 trials) half feasible.
    let mixed = with_constraints(vec![
        vec![-1.0],
        vec![1.0],
        vec![1.0],
        vec![1.0],
        vec![1.0],
        vec![1.0],
        vec![-1.0],
        vec![1.0],
    ]);
    assert_eq!(mixed.feasible_rate(), 0.25);
    assert_eq!(mixed.tail_feasible_rate(4), 0.5);

    // An unconstrained run declared nothing, which is not infeasibility.
    let plain = with_constraints(Vec::new());
    assert_eq!(plain.feasible_rate(), 1.0);
    assert_eq!(plain.tail_feasible_rate(4), 1.0);
}

#[test]
fn a_constrained_run_records_and_reads_back_its_constraints() {
    let problem = MoProblem::try_new_with_constr_ex().unwrap();
    let report = super::run::run(MoSearcher::Nsga2, &problem, 48, 1).unwrap();
    assert_eq!(report.evaluations(), 48);
    assert_eq!(report.constraints.len(), 48);
    assert!(
        report.constraints.iter().all(|values| values.len() == 2),
        "every trial must record both constraint values"
    );
    assert!(report.front_size() > 0);
}
