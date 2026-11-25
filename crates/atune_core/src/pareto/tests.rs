//! Exact goldens for the multi-objective comparison layer.
//!
//! Every number below is derived **in the test body** from the published
//! definitions — never by calling the function under test, which would prove
//! nothing. The suite was checked to *bite*
//! by injecting one genuine equation error at a time into the production code
//! and confirming each is caught; the injections and the tests that caught them
//! are listed on the individual tests.
// Design provenance:
// the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::{MAX_EXACT_HYPERVOLUME_DIM, Point};
use crate::error::Error;
use crate::study::Direction::{Maximize, Minimize};
use core::cmp;
use std::iter;

// =========================================================================
// Dominance
// =========================================================================

/// The definition, exhaustively: `a` dominates `b` iff it is no worse in every
/// objective **and** strictly better in at least one.
///
/// Every case is spelled out from the definition rather than generated, so the
/// test is readable as the specification.
///
/// **Injected-error check** — this test fails when the dominance comparison is
/// flipped (`x > y` ⇄ `x < y` in the `Minimize` arm) and when the
/// strictly-better requirement is dropped (`strictly_better` initialised to
/// `true`, so equal vectors dominate each other).
#[test]
fn dominance_is_no_worse_everywhere_and_better_somewhere() {
    let dirs = [Minimize, Minimize];

    // Strictly better in both.
    assert!(super::dominates(&[1.0, 1.0], &[2.0, 2.0], &dirs));
    assert!(!super::dominates(&[2.0, 2.0], &[1.0, 1.0], &dirs));

    // Equal in one, better in the other: still domination.
    assert!(super::dominates(&[1.0, 2.0], &[2.0, 2.0], &dirs));
    assert!(!super::dominates(&[2.0, 2.0], &[1.0, 2.0], &dirs));

    // Equal vectors: nothing is strictly better, so neither dominates. This is
    // the case a missing `strictly_better` check gets wrong.
    assert!(!super::dominates(&[1.0, 2.0], &[1.0, 2.0], &dirs));

    // A genuine trade-off: better in one, worse in the other.
    assert!(!super::dominates(&[1.0, 3.0], &[2.0, 2.0], &dirs));
    assert!(!super::dominates(&[2.0, 2.0], &[1.0, 3.0], &dirs));
}

/// Each objective is compared through **its own** direction.
#[test]
fn dominance_is_direction_aware_per_objective() {
    let mixed = [Minimize, Maximize];
    // Lower loss and higher return: dominates.
    assert!(super::dominates(&[0.1, 500.0], &[0.2, 400.0], &mixed));
    assert!(!super::dominates(&[0.2, 400.0], &[0.1, 500.0], &mixed));
    // Lower loss but also lower return: a trade-off.
    assert!(!super::dominates(&[0.1, 300.0], &[0.2, 400.0], &mixed));

    // The same numbers under all-minimize give the opposite answer on
    // objective 1, which is what proves the direction is really consulted.
    assert!(!super::dominates(
        &[0.1, 500.0],
        &[0.2, 400.0],
        &[Minimize, Minimize]
    ));
}

/// A tie on a maximized objective still allows domination through another
/// objective that is strictly better.
#[test]
fn sorting_keeps_a_tied_maximized_objective_comparable() {
    let values = [[1.0, 5.0], [2.0, 5.0]];
    let points: Vec<Point<'_>> = values
        .iter()
        .map(|values| Point::new_with_unconstrained(values))
        .collect();
    let directions = [Minimize, Maximize];

    // Point 0 is better on the minimized objective (1 < 2) and equal on the
    // maximized objective (5 = 5), so it dominates point 1. The Pareto front
    // is therefore [0], with point 1 on the next front.
    assert_eq!(super::pareto_front_indices(&points, &directions), vec![0]);
    assert_eq!(
        super::fast_non_dominated_sort(&points, &directions),
        vec![vec![0], vec![1]]
    );
}

/// One objective degenerates to ordinary ranking.
#[test]
fn a_single_objective_degenerates_to_ranking() {
    assert!(super::dominates(&[1.0], &[2.0], &[Minimize]));
    assert!(!super::dominates(&[2.0], &[1.0], &[Minimize]));
    assert!(!super::dominates(&[1.0], &[1.0], &[Minimize]));
    assert!(super::dominates(&[2.0], &[1.0], &[Maximize]));
}

/// A `NaN` objective must never dominate, and must never survive into the
/// front.
#[test]
fn nan_never_dominates_and_is_always_dominated() {
    let dirs = [Minimize, Minimize];
    let nan = [f64::NAN, 0.0];
    let clean = [10.0, 10.0];

    assert!(
        !super::dominates(&nan, &clean, &dirs),
        "a NaN vector must not dominate, however good its other objective looks"
    );
    assert!(
        super::dominates(&clean, &nan, &dirs),
        "and a well-formed vector must dominate it"
    );
    assert!(
        !super::dominates(&nan, &nan, &dirs),
        "two NaNs tie at the back"
    );

    // ±inf is an ordinary float and compares normally — only NaN is special.
    assert!(super::dominates(&[0.0, 0.0], &[f64::INFINITY, 0.0], &dirs));
    assert!(super::dominates(
        &[f64::NEG_INFINITY, 0.0],
        &[0.0, 0.0],
        &dirs
    ));

    // The wrong arity is the same kind of rubbish as a NaN.
    assert!(!super::dominates(&[1.0], &clean, &dirs));
    assert!(super::dominates(&clean, &[1.0], &dirs));
    // …and with no directions there is nothing to compare.
    assert!(!super::dominates(&[1.0], &[2.0], &[]));
}

/// A hand-worked non-dominated sort on a population with a **known** front
/// structure.
///
/// Nine points on a minimise/minimise grid, laid out so the fronts are visible
/// staircases. The expected partition is derived below by hand, one point at a
/// time; the production sort is only called at the end.
///
/// ```text
///  f2
///   5 |  h        i
///   4 |     e     f
///   3 |  c              g
///   2 |     b
///   1 |  a     d
///     +------------------ f1
///        1  2  3  4  5
/// ```
///
/// Labels: `a(1,1) b(2,2) c(1,3) d(3,1) e(2,4) f(4,4) g(5,3) h(1,5) i(4,5)`.
///
/// **Front 0.** `a(1,1)` is dominated by nobody — no point has both coordinates
/// `≤ (1,1)`. Every other point is dominated by `a`, since `a` is `≤` in both
/// coordinates and strictly smaller in at least one (`c(1,3)`: `1 ≤ 1`,
/// `1 < 3`; `d(3,1)`: `1 < 3`, `1 ≤ 1`; the rest are strictly worse in both).
/// So front 0 = `{a}`.
///
/// **Front 1.** With `a` removed, `b(2,2)`, `c(1,3)` and `d(3,1)` are pairwise
/// trade-offs and nothing else beats them, while `e(2,4)`, `f(4,4)` and
/// `i(4,5)` fall to `b`, `g(5,3)` falls to `b` and `c`, and `h(1,5)` falls to
/// `c`. Front 1 = `{b, c, d}`.
///
/// **Front 2.** Left with `e(2,4)`, `f(4,4)`, `g(5,3)`, `h(1,5)`, `i(4,5)`:
/// `e`, `g` and `h` are pairwise trade-offs; `f` falls to `e` (`2 ≤ 4`,
/// `4 ≤ 4`, strict in the first) and `i` falls to `e` too. Front 2 =
/// `{e, g, h}`.
///
/// **Fronts 3 and 4.** `f(4,4)` dominates `i(4,5)`, so front 3 = `{f}` and
/// front 4 = `{i}`.
///
/// **Injected-error check** — fails on a flipped dominance comparison, on
/// dropping the strictly-better requirement, and on removing the front-peeling
/// decrement.
#[test]
fn non_dominated_sort_matches_the_hand_worked_fronts() {
    // Index:      0       1       2       3       4       5       6       7       8
    // Label:      a       b       c       d       e       f       g       h       i
    let values = [
        [1.0, 1.0],
        [2.0, 2.0],
        [1.0, 3.0],
        [3.0, 1.0],
        [2.0, 4.0],
        [4.0, 4.0],
        [5.0, 3.0],
        [1.0, 5.0],
        [4.0, 5.0],
    ];
    let points: Vec<Point<'_>> = values
        .iter()
        .map(|v| Point::new_with_unconstrained(v))
        .collect();
    let dirs = [Minimize, Minimize];

    // The reference fronts, re-derived here by peeling the population with an
    // *independent* O(n³) implementation of the definition — never the function
    // under test.
    let reference = {
        let dominated_by = |a: usize, b: usize| {
            // b dominates a?
            let (x, y) = (values[b], values[a]);
            x[0] <= y[0] && x[1] <= y[1] && (x[0] < y[0] || x[1] < y[1])
        };
        let mut remaining: Vec<usize> = (0..values.len()).collect();
        let mut fronts: Vec<Vec<usize>> = Vec::new();
        while !remaining.is_empty() {
            let front: Vec<usize> = remaining
                .iter()
                .copied()
                .filter(|&a| !remaining.iter().any(|&b| b != a && dominated_by(a, b)))
                .collect();
            remaining.retain(|index| !front.contains(index));
            fronts.push(front);
        }
        fronts
    };
    assert_eq!(
        reference,
        vec![vec![0], vec![1, 2, 3], vec![4, 6, 7], vec![5], vec![8]],
        "the hand-worked front structure the doc comment derives"
    );

    assert_eq!(super::fast_non_dominated_sort(&points, &dirs), reference);
    assert_eq!(
        super::non_domination_ranks(&points, &dirs),
        vec![0, 1, 1, 1, 2, 3, 2, 2, 4]
    );
    assert_eq!(super::pareto_front_indices(&points, &dirs), vec![0]);
}

/// Equal vectors share a front instead of dominating each other, and `NaN`
/// points sink to the last one.
#[test]
fn sorting_handles_ties_nans_and_the_empty_population() {
    let dirs = [Minimize, Minimize];
    let tie_a = [1.0, 1.0];
    let tie_b = [1.0, 1.0];
    let worse = [2.0, 2.0];
    let broken = [f64::NAN, 0.0];
    let points = [
        Point::new_with_unconstrained(&tie_a),
        Point::new_with_unconstrained(&tie_b),
        Point::new_with_unconstrained(&worse),
        Point::new_with_unconstrained(&broken),
    ];
    assert_eq!(
        super::fast_non_dominated_sort(&points, &dirs),
        vec![vec![0, 1], vec![2], vec![3]],
        "equal vectors tie on front 0; the NaN point is last"
    );

    assert_eq!(
        super::fast_non_dominated_sort(&[], &dirs),
        [] as [Vec<usize>; 0]
    );
    assert_eq!(super::pareto_front_indices(&[], &dirs), [] as [usize; 0]);
    assert_eq!(super::non_domination_ranks(&[], &dirs), [] as [usize; 0]);
}

/// A single-objective population sorts into value-ordered fronts — the
/// degenerate case, working as ordinary ranking.
#[test]
fn single_objective_sorting_is_plain_ranking() {
    let v = [[3.0], [1.0], [2.0], [1.0]];
    let points: Vec<Point<'_>> = v.iter().map(|x| Point::new_with_unconstrained(x)).collect();
    assert_eq!(
        super::fast_non_dominated_sort(&points, &[Minimize]),
        vec![vec![1, 3], vec![2], vec![0]]
    );
}

// =========================================================================
// Constraints
// =========================================================================

/// The sign convention and the two aggregate helpers, from their definitions.
#[test]
fn feasibility_and_violation_follow_the_documented_convention() {
    assert!(super::is_feasible(iter::empty::<f64>()));
    assert!(super::is_feasible([-1.0, 0.0, -1e-9]));
    assert!(!super::is_feasible([-1.0, 1e-9]));
    assert!(
        !super::is_feasible([f64::NAN]),
        "unevaluated is not satisfied"
    );
    assert!(super::is_feasible([f64::NEG_INFINITY]), "deeply satisfied");

    assert_eq!(super::total_violation(iter::empty::<f64>()), 0.0);
    assert_eq!(
        super::total_violation([-5.0, -1.0]),
        0.0,
        "slack is not rewarded"
    );
    // 2.0 + 0.5, the satisfied -1.0 contributing nothing.
    assert_eq!(super::total_violation([2.0, -1.0, 0.5]), 2.5);
    assert_eq!(
        super::total_violation([f64::NAN, -1.0]),
        f64::INFINITY,
        "a NaN constraint is maximally violated, not silently zero"
    );
}

#[test]
fn finite_overflow_violations_keep_their_order_in_pareto_and_quality_ranking() {
    let directions = [Minimize];
    let lower = [1.0e308, 1.0e308];
    let higher = [1.1e308, 1.1e308];
    assert!(super::total_violation(lower).is_infinite());
    assert!(super::total_violation(higher).is_infinite());

    let worse_objective = [100.0];
    let better_objective = [0.0];
    assert!(super::constrained_dominates(
        Point::new(&better_objective, &lower),
        Point::new(&worse_objective, &higher),
        &directions,
    ));
    assert_eq!(
        super::quality_cmp(
            Point::new(&worse_objective, &higher),
            0,
            Point::new(&better_objective, &lower),
            1,
            &directions,
        ),
        cmp::Ordering::Greater,
    );
}

/// Across declared widths the wider declaration ranks first, before
/// feasibility, objective and trial number, as any declaration ranks before
/// none; one width keeps its own order.
#[test]
fn quality_ranks_a_wider_constraint_declaration_first() {
    use core::cmp::Ordering::{Greater, Less};
    let directions = [Minimize];
    let (good, bad) = ([0.0], [9.0]);
    let narrow_feasible = Point::new(&good, &[-1.0]);
    let wide_infeasible = Point::new(&bad, &[1.0, 1.0]);
    assert_eq!(
        super::quality_cmp(wide_infeasible, 1, narrow_feasible, 0, &directions),
        Less
    );
    assert_eq!(
        super::quality_cmp(narrow_feasible, 0, wide_infeasible, 1, &directions),
        Greater
    );
    assert_eq!(
        super::quality_cmp(
            Point::new_with_unconstrained(&good),
            0,
            Point::new(&bad, &[1.0]),
            1,
            &directions
        ),
        Greater,
        "any declaration before none"
    );
    assert_eq!(
        super::quality_cmp(
            Point::new(&good, &[-1.0]),
            1,
            narrow_feasible,
            0,
            &directions
        ),
        Greater,
        "one width: objective, then trial number"
    );
}

#[test]
fn violation_comparison_is_transitive_exact_on_overflow_and_preserves_normal_ties() {
    let low = [1.0e308, 1.0e308];
    let middle = [1.05e308, 1.05e308];
    let high = [1.1e308, 1.1e308];
    assert_eq!(
        super::compare_violations(&low, &middle),
        cmp::Ordering::Less
    );
    assert_eq!(
        super::compare_violations(&middle, &high),
        cmp::Ordering::Less
    );
    assert_eq!(super::compare_violations(&low, &high), cmp::Ordering::Less);

    // Equal exact sums with different decompositions compare equal, including
    // carries across the high words of the fixed-limb accumulator.
    let max = [f64::MAX, f64::MAX];
    let split_max = [f64::MAX, f64::MAX / 2.0, f64::MAX / 2.0];
    assert_eq!(
        super::compare_violations(&max, &split_max),
        cmp::Ordering::Equal
    );

    // Keep the existing naive-f64 rounding for healthy totals.
    let rounded_tie = [1.0, 2.0f64.powi(-53)];
    assert_eq!(super::total_violation(rounded_tie), 1.0);
    assert_eq!(
        super::compare_violations(&[1.0], &rounded_tie),
        cmp::Ordering::Equal
    );
    assert_eq!(
        super::compare_violations(&[f64::NEG_INFINITY, 2.0], &[2.0]),
        cmp::Ordering::Equal,
    );

    // Every positive subnormal is one exact unit in the accumulator.
    let subnormal = f64::from_bits(1);
    assert_eq!(
        super::compare_violations(&[subnormal, subnormal], &[subnormal]),
        cmp::Ordering::Greater,
    );
}

#[test]
fn violation_comparison_places_non_finite_sentinels_above_finite_overflow() {
    let finite_overflow = [f64::MAX, f64::MAX];
    assert_eq!(
        super::compare_violations(&[f64::MAX], &finite_overflow),
        cmp::Ordering::Less,
    );
    assert_eq!(
        super::compare_violations(&finite_overflow, &[f64::INFINITY]),
        cmp::Ordering::Less,
    );
    assert_eq!(
        super::compare_violations(&finite_overflow, &[f64::NAN]),
        cmp::Ordering::Less,
    );
    assert_eq!(
        super::compare_violations(&[f64::NAN], &[f64::INFINITY]),
        cmp::Ordering::Equal,
    );
}

/// The **fan aggregate**: componentwise worst, so feasibility means feasible on
/// every seed.
///
/// The rule a multi-seed trial's one constraint vector is built with. The
/// alternatives it rules out are each a real bug: keeping the **last** replicate
/// makes feasibility depend on replicate order (a configuration violating on two
/// of three seeds reads as feasible — the fan-constraint interaction defect), and
/// **averaging** lets two comfortable replicates pay for one violation.
#[test]
fn a_fans_constraints_aggregate_to_the_worst_replicate() {
    // Three replicates of one configuration. Each component is violated by
    // exactly one of them, and the *last* replicate satisfies both — so the
    // trial is infeasible, and the two rules this replaces both say otherwise.
    let fan = [vec![2.0, -1.0], vec![-3.0, 0.5], vec![-1.0, -2.0]];
    assert_eq!(super::worst_constraints(&fan), vec![2.0, 0.5]);
    assert!(!super::is_feasible(super::worst_constraints(&fan)));
    assert!(
        super::is_feasible(fan.last().unwrap()),
        "the last replicate alone reads as feasible, which is the bug"
    );
    assert!(
        super::is_feasible([(2.0 - 3.0 - 1.0) / 3.0, (-1.0 + 0.5 - 2.0) / 3.0]),
        "and so does the componentwise mean"
    );

    // Feasible everywhere stays feasible, at the tightest margin observed.
    assert_eq!(
        super::worst_constraints(&[vec![-1.0], vec![-0.5], vec![-9.0]]),
        vec![-0.5]
    );

    // A NaN is maximally violated and must win the maximum whichever side it is
    // on — the plain `>` would answer `false` both ways and keep the finite one.
    assert!(super::worst_constraints(&[vec![f64::NAN], vec![-1.0]])[0].is_nan());
    assert!(super::worst_constraints(&[vec![-1.0], vec![f64::NAN]])[0].is_nan());
    assert_eq!(
        super::total_violation(super::worst_constraints(&[vec![f64::NAN], vec![-1.0]])),
        f64::INFINITY
    );

    // It accepts borrowed rows too, which is how the study loop calls it.
    let rows: Vec<&[f64]> = fan.iter().map(Vec::as_slice).collect();
    assert_eq!(super::worst_constraints(&rows), vec![2.0, 0.5]);
}

/// Constraint shape is part of the aggregate's validity, not a padding rule.
/// An empty fan remains unconstrained; once a width is declared, every
/// replicate must provide that exact width or the aggregate becomes an
/// unmistakable non-finite sink.
#[test]
fn fan_constraint_shape_matrix_is_fail_closed_and_deterministic() {
    let assert_not_rankable = |label: &str, values: &[f64]| {
        assert!(!values.is_empty(), "{label}: invalid aggregate was empty");
        assert!(
            !super::is_feasible(values),
            "{label}: invalid aggregate was feasible"
        );
        assert_eq!(
            super::total_violation(values),
            f64::INFINITY,
            "{label}: invalid aggregate did not have infinite violation"
        );
    };
    let assert_shape_invalid = |label: &str, replicates: &[Vec<f64>], expected_width: usize| {
        let aggregate = super::worst_constraints(replicates);
        assert_eq!(
            aggregate.len(),
            expected_width,
            "{label}: invalid marker width changed"
        );
        assert!(
            aggregate.iter().all(|value| value.is_nan()),
            "{label}: invalid aggregate must be all NaN, got {aggregate:?}"
        );
        assert_not_rankable(label, &aggregate);
        aggregate
    };

    // No fan and an all-empty fan both mean that no constraint schema was
    // declared, so they remain the unconstrained empty aggregate.
    assert_eq!(super::worst_constraints::<Vec<f64>>(&[]), [] as [f64; 0]);
    let all_empty = vec![Vec::<f64>::new(), Vec::new(), Vec::new()];
    assert_eq!(super::worst_constraints(&all_empty), [] as [f64; 0]);

    // Once width two is declared, an empty replicate is missing the whole
    // declaration and cannot be treated as contributing no violations.
    let missing = vec![vec![-2.0, -1.0], Vec::new(), vec![-3.0, 0.0]];
    let missing_reversed = vec![vec![-3.0, 0.0], Vec::new(), vec![-2.0, -1.0]];
    let missing_aggregate = assert_shape_invalid("missing", &missing, 2);
    let missing_reversed_aggregate = assert_shape_invalid("missing/reversed", &missing_reversed, 2);
    assert_eq!(
        missing_aggregate.len(),
        missing_reversed_aggregate.len(),
        "missing-row marker shape depends on permutation"
    );

    // Both directions of raggedness fail closed. The marker uses the largest
    // declared width, which is stable even when the longer row moves.
    let shorter = vec![vec![-2.0, -1.0], vec![-3.0]];
    let longer = vec![vec![-2.0, -1.0], vec![-3.0, 0.0, 1.0]];
    assert_shape_invalid("shorter", &shorter, 2);
    assert_shape_invalid("longer", &longer, 3);

    // A NaN remains maximally violated in its component and cannot be made
    // feasible by permutation or by a finite peer.
    let nan_rows = vec![vec![f64::NAN, -2.0], vec![-1.0, 0.5]];
    let nan_rows_reversed = vec![vec![-1.0, 0.5], vec![f64::NAN, -2.0]];
    for (label, replicates) in [("NaN", nan_rows), ("NaN/reversed", nan_rows_reversed)] {
        let aggregate = super::worst_constraints(&replicates);
        assert!(aggregate[0].is_nan(), "{label}: NaN was averaged away");
        assert_eq!(aggregate[1], 0.5, "{label}: finite maximum changed");
        assert_not_rankable(label, &aggregate);
    }

    // Equal-width finite rows retain the componentwise maximum, independent
    // of replicate order.
    let equal_width = vec![vec![-1.0, 2.0], vec![3.0, -4.0], vec![0.0, 1.0]];
    let expected = vec![3.0, 2.0];
    assert_eq!(super::worst_constraints(&equal_width), expected);
    for replicates in [
        vec![
            equal_width[2].clone(),
            equal_width[0].clone(),
            equal_width[1].clone(),
        ],
        vec![
            equal_width[1].clone(),
            equal_width[2].clone(),
            equal_width[0].clone(),
        ],
    ] {
        assert_eq!(
            super::worst_constraints(&replicates),
            expected,
            "equal-width maximum depends on replicate order"
        );
    }
}

/// A hand-worked constrained-dominance comparison over every branch of the
/// feasibility-first rule.
///
/// The four solutions are chosen so that the *objective* order and the
/// *feasibility* order disagree completely: the best objective is the most
/// infeasible one. Under plain Pareto dominance `p_best` would win everything;
/// under feasibility-first it loses to every feasible solution and beats only
/// the solution that violates more than it does.
///
/// **Injected-error check** — fails when the feasible/infeasible branches are
/// swapped, when two infeasible solutions are compared by objective instead of
/// by violation, and when the violation comparison direction is flipped.
#[test]
fn constrained_dominance_is_feasibility_first() {
    let dirs = [Minimize];

    let best_objective = [0.0];
    let good_objective = [1.0];
    let ok_objective = [5.0];
    let bad_objective = [9.0];

    // Violations: 3.0, 1.0, 0.0 (feasible), 0.0 (feasible).
    let heavy = [3.0];
    let light = [1.0];
    let met = [-0.5];
    let met_too = [0.0];

    let p_best = Point::new(&best_objective, &heavy); // objective 0.0, violation 3.0
    let p_good = Point::new(&good_objective, &light); // objective 1.0, violation 1.0
    let p_ok = Point::new(&ok_objective, &met); // objective 5.0, feasible
    let p_bad = Point::new(&bad_objective, &met_too); // objective 9.0, feasible

    // 1. Feasible beats infeasible, whatever the objectives say.
    assert!(super::constrained_dominates(p_ok, p_best, &dirs));
    assert!(!super::constrained_dominates(p_best, p_ok, &dirs));
    assert!(super::constrained_dominates(p_bad, p_best, &dirs));
    assert!(!super::constrained_dominates(p_best, p_bad, &dirs));

    // 2. Two infeasible: the smaller total violation wins (1.0 < 3.0), even
    //    though `p_best` has the better objective.
    assert!(super::constrained_dominates(p_good, p_best, &dirs));
    assert!(!super::constrained_dominates(p_best, p_good, &dirs));

    // 3. Two feasible: ordinary Pareto dominance on the objectives (5.0 < 9.0).
    assert!(super::constrained_dominates(p_ok, p_bad, &dirs));
    assert!(!super::constrained_dominates(p_bad, p_ok, &dirs));

    // 4. A solution that declared nothing is dominated by everything that did.
    let silent = Point::new_with_unconstrained(&best_objective);
    assert!(super::constrained_dominates(p_best, silent, &dirs));
    assert!(!super::constrained_dominates(silent, p_best, &dirs));
    // …but two silent solutions compare by plain dominance.
    let silent_worse = Point::new_with_unconstrained(&bad_objective);
    assert!(super::constrained_dominates(silent, silent_worse, &dirs));

    // Equal violations do not dominate either way.
    let same_a = Point::new(&best_objective, &heavy);
    let same_b = Point::new(&bad_objective, &heavy);
    assert!(!super::constrained_dominates(same_a, same_b, &dirs));
    assert!(!super::constrained_dominates(same_b, same_a, &dirs));
}

/// Objective validity is a gate, not another feasibility branch.
#[test]
fn constrained_dominance_rejects_invalid_objectives_before_constraints() {
    let dirs = [Minimize, Maximize];
    let valid = [100.0, -100.0];
    let nan = [f64::NAN, -100.0];
    let wrong_arity = [100.0];
    let invalid: [&[f64]; 2] = [&nan, &wrong_arity];
    let no_constraints: &[f64] = &[];
    let feasible_constraints = [-1.0];
    let infeasible_constraints = [1.0];
    let constraint_statuses: [&[f64]; 3] = [
        no_constraints,
        &feasible_constraints,
        &infeasible_constraints,
    ];

    // Exercise unconstrained, feasible and infeasible declarations on both
    // sides. An invalid candidate must never win, including against an
    // infeasible point whose objectives it would otherwise beat.
    for bad_values in invalid {
        for left_constraints in constraint_statuses {
            for right_constraints in constraint_statuses {
                assert!(
                    !super::constrained_dominates(
                        Point::new(bad_values, left_constraints),
                        Point::new(&valid, right_constraints),
                        &dirs,
                    ),
                    "invalid left objective won: values={bad_values:?}, left={left_constraints:?}, right={right_constraints:?}"
                );
                assert!(
                    super::constrained_dominates(
                        Point::new(&valid, left_constraints),
                        Point::new(bad_values, right_constraints),
                        &dirs,
                    ),
                    "valid right objective lost: left={left_constraints:?}, right={right_constraints:?}"
                );
            }
        }
    }

    // Two invalid objectives are both sinks, even when their constraints are
    // feasible and their shapes would otherwise choose a winner.
    let nan_point = Point::new(invalid[0], &[-1.0]);
    let wrong_point = Point::new(invalid[1], &[-1.0]);
    assert!(!super::constrained_dominates(nan_point, wrong_point, &dirs));
    assert!(!super::constrained_dominates(wrong_point, nan_point, &dirs));
}

/// A pure relation cannot infer a shared schema for ragged constraint vectors.
#[test]
fn constrained_dominance_does_not_compare_ragged_constraints() {
    let dirs = [Minimize];
    let feasible_one = Point::new(&[0.0], &[-1.0]);
    let infeasible_two = Point::new(&[100.0], &[1.0, -100.0]);

    assert!(!super::constrained_dominates(
        feasible_one,
        infeasible_two,
        &dirs
    ));
    assert!(!super::constrained_dominates(
        infeasible_two,
        feasible_one,
        &dirs
    ));
}

/// A constrained population's fronts are the feasibility-first ones: the front
/// is entirely feasible whenever anything feasible exists.
#[test]
fn constrained_sorting_puts_the_feasible_solutions_first() {
    let dirs = [Minimize, Minimize];
    // Index 0 has the unbeatable objectives but violates; 1 and 2 are feasible
    // and mutually non-dominated; 3 is feasible but dominated by both.
    let v0 = [0.0, 0.0];
    let v1 = [1.0, 5.0];
    let v2 = [5.0, 1.0];
    let v3 = [6.0, 6.0];
    let c0 = [2.0];
    let ok = [-1.0];
    let points = [
        Point::new(&v0, &c0),
        Point::new(&v1, &ok),
        Point::new(&v2, &ok),
        Point::new(&v3, &ok),
    ];
    assert_eq!(
        super::fast_non_dominated_sort(&points, &dirs),
        vec![vec![1, 2], vec![3], vec![0]],
        "the infeasible best-objective point sinks below every feasible one"
    );
    assert_eq!(super::pareto_front_indices(&points, &dirs), vec![1, 2]);
}

// =========================================================================
// Crowding distance
// =========================================================================

/// Hand-computed crowding distances on a five-point, two-objective front.
///
/// The front (already non-dominated, minimise/minimise):
///
/// | i | f1 | f2 |
/// |---|---|---|
/// | 0 | 0 | 10 |
/// | 1 | 1 | 8 |
/// | 2 | 3 | 5 |
/// | 3 | 6 | 2 |
/// | 4 | 10 | 0 |
///
/// Objective 1 range = 10 − 0 = 10; objective 2 range = 10 − 0 = 10. Points 0
/// and 4 are the extremes of **both** objectives, so both get `∞`. The interior:
///
/// ```text
/// d(1) = (f1(2) − f1(0))/10 + (f2(0) − f2(2))/10 = (3−0)/10 + (10−5)/10 = 0.3 + 0.5 = 0.8
/// d(2) = (f1(3) − f1(1))/10 + (f2(1) − f2(3))/10 = (6−1)/10 + (8−2)/10  = 0.5 + 0.6 = 1.1
/// d(3) = (f1(4) − f1(2))/10 + (f2(2) − f2(4))/10 = (10−3)/10 + (5−0)/10 = 0.7 + 0.5 = 1.2
/// ```
///
/// (For objective 2 the sort is descending in `f1`, so a point's *neighbours* in
/// that objective are the same two points; the numerator is written
/// largest-minus-smallest because `f2` decreases as the index grows.)
///
/// **Injected-error check** — fails when the per-objective normalisation is
/// dropped (`/ range` removed: the interior distances become 8.0/11.0/12.0), and
/// when the infinite boundary values are omitted (points 0 and 4 become finite
/// and, being the sparsest, would then be truncated away first — the exact
/// failure mode that collapses a front onto its middle).
#[test]
fn crowding_distance_is_the_hand_computed_normalised_gap() {
    let f = [[0.0, 10.0], [1.0, 8.0], [3.0, 5.0], [6.0, 2.0], [10.0, 0.0]];
    let points: Vec<Point<'_>> = f.iter().map(|v| Point::new_with_unconstrained(v)).collect();
    let front = [0, 1, 2, 3, 4];

    // Re-derived in the test body from the definition, not from the function.
    let range_1 = 10.0 - 0.0;
    let range_2 = 10.0 - 0.0;
    let expected = [
        f64::INFINITY,
        (3.0 - 0.0) / range_1 + (10.0 - 5.0) / range_2,
        (6.0 - 1.0) / range_1 + (8.0 - 2.0) / range_2,
        (10.0 - 3.0) / range_1 + (5.0 - 0.0) / range_2,
        f64::INFINITY,
    ];
    assert_eq!(expected[1], 0.8);
    assert_eq!(expected[2], 1.1);
    assert_eq!(expected[3], 1.2);

    let actual = super::crowding_distance(&points, &front, 2);
    for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-12 || (got.is_infinite() && want.is_infinite()),
            "crowding[{index}]: {got} != {want}"
        );
    }
}

/// A three-point front has exactly one interior rank; its distance is the
/// gap between the two objective extremes, normalized by their range. Results
/// stay aligned with `front` even when the objective order differs from input.
#[test]
fn crowding_distance_scores_the_single_interior_rank() {
    let values = [[4.0], [0.0], [2.0]];
    let points: Vec<Point<'_>> = values
        .iter()
        .map(|value| Point::new_with_unconstrained(value))
        .collect();
    let front = [2, 0, 1];

    // Values in front order are [2, 4, 0]. The extremes (0 and 4) are
    // boundaries; the point at 2 has neighbour gap (4 - 0) / (4 - 0) = 1.
    assert_eq!(
        super::crowding_distance(&points, &front, 1),
        vec![1.0, f64::INFINITY, f64::INFINITY]
    );
}

/// Normalisation really is per objective: scaling one objective by a million
/// must not change any crowding distance.
///
/// This is the property the `/ range` division exists for, and the sharpest
/// possible check that it is present.
#[test]
fn crowding_distance_is_invariant_under_rescaling_one_objective() {
    let plain = [[0.0, 10.0], [1.0, 8.0], [3.0, 5.0], [6.0, 2.0], [10.0, 0.0]];
    let scaled: Vec<[f64; 2]> = plain.iter().map(|v| [v[0] * 1e6, v[1]]).collect();

    let a: Vec<Point<'_>> = plain
        .iter()
        .map(|v| Point::new_with_unconstrained(v))
        .collect();
    let b: Vec<Point<'_>> = scaled
        .iter()
        .map(|v| Point::new_with_unconstrained(v))
        .collect();
    let front = [0, 1, 2, 3, 4];

    let da = super::crowding_distance(&a, &front, 2);
    let db = super::crowding_distance(&b, &front, 2);
    for (x, y) in da.iter().zip(&db) {
        assert!(
            (x - y).abs() < 1e-9 || (x.is_infinite() && y.is_infinite()),
            "{x} != {y}: crowding must not depend on an objective's units"
        );
    }
}

/// The documented degenerate cases.
#[test]
fn crowding_distance_degenerate_cases_are_documented_behaviour() {
    let one = [1.0, 1.0];
    let two = [2.0, 2.0];
    let three = [3.0, 3.0];
    let points = [
        Point::new_with_unconstrained(&one),
        Point::new_with_unconstrained(&two),
        Point::new_with_unconstrained(&three),
    ];

    assert!(
        super::crowding_distance(&points, &[], 2).is_empty(),
        "empty front"
    );
    assert_eq!(
        super::crowding_distance(&points, &[0], 2),
        vec![f64::INFINITY],
        "a front of one is all boundary"
    );
    assert_eq!(
        super::crowding_distance(&points, &[0, 1], 2),
        vec![f64::INFINITY; 2],
        "a front of two is all boundary"
    );

    // An objective with zero range across the front contributes nothing rather
    // than dividing by zero: here objective 1 is constant, so the answer is the
    // one objective 0 alone would give.
    let flat = [[0.0, 7.0], [1.0, 7.0], [4.0, 7.0]];
    let flat_points: Vec<Point<'_>> = flat
        .iter()
        .map(|v| Point::new_with_unconstrained(v))
        .collect();
    let distance = super::crowding_distance(&flat_points, &[0, 1, 2], 2);
    assert_eq!(distance[0], f64::INFINITY);
    assert_eq!(distance[2], f64::INFINITY);
    assert_eq!(distance[1], (4.0 - 0.0) / (4.0 - 0.0), "objective 0 only");
    assert!(distance[1].is_finite(), "no NaN from a zero-range divide");
}

// =========================================================================
// Hypervolume
// =========================================================================

/// A hand-computed 2-D hypervolume, checked against the union-of-boxes area
/// worked out longhand.
///
/// Front `{(1,3), (2,2), (3,1)}` against reference `(4,4)`, all minimised. The
/// dominated region is the union of three axis-aligned boxes:
///
/// ```text
/// [1,4]×[3,4] = 3×1 = 3
/// [2,4]×[2,4] = 2×2 = 4, of which [2,4]×[3,4] = 2×1 = 2 is already counted → +2
/// [3,4]×[1,4] = 1×3 = 3, of which [3,4]×[2,4] = 1×2 = 2 is already counted → +1
/// total = 3 + 2 + 1 = 6
/// ```
///
/// **Injected-error check** — fails when the 2-D sweep's rectangle width uses
/// the wrong corner (`x − ref_x` instead of `ref_x − x`), and when the running
/// ceiling is not updated (every point then measures against the reference and
/// the area over-counts to 3+4+3 = 10).
#[test]
fn hypervolume_2d_matches_the_hand_computed_area() {
    let front = vec![vec![1.0, 3.0], vec![2.0, 2.0], vec![3.0, 1.0]];
    let expected = 3.0 + 2.0 + 1.0;
    assert_eq!(
        super::hypervolume(&front, &[4.0, 4.0], &[Minimize, Minimize]).unwrap(),
        expected
    );

    // Dominated points inside the front's staircase add nothing.
    let with_dominated = vec![
        vec![1.0, 3.0],
        vec![2.0, 2.0],
        vec![3.0, 1.0],
        vec![3.0, 3.0],
    ];
    assert_eq!(
        super::hypervolume(&with_dominated, &[4.0, 4.0], &[Minimize, Minimize]).unwrap(),
        expected
    );

    // Order must not matter.
    let shuffled = vec![vec![3.0, 1.0], vec![1.0, 3.0], vec![2.0, 2.0]];
    assert_eq!(
        super::hypervolume(&shuffled, &[4.0, 4.0], &[Minimize, Minimize]).unwrap(),
        expected
    );

    // A deliberately **asymmetric** front, so that an implementation which
    // confuses the two rectangle corners (or sorts the staircase the wrong way)
    // cannot coincide with the right answer the way a symmetric one lets it:
    //
    //   (0.5, 3.0) against (4, 4): [0.5,4]×[3,4] = 3.5×1   = 3.5
    //   (2.0, 1.0):                [2,4]×[1,3]   = 2×2     = 4.0  (above 3.0 is taken)
    //   total = 7.5
    let asymmetric = vec![vec![0.5, 3.0], vec![2.0, 1.0]];
    assert_eq!(
        super::hypervolume(&asymmetric, &[4.0, 4.0], &[Minimize, Minimize]).unwrap(),
        3.5 + 4.0
    );
}

/// Maximised objectives are handled by the direction, not by the caller.
///
/// Negating both objectives and both reference coordinates of the 2-D golden
/// turns a minimisation problem into the identical maximisation one, so the
/// hypervolume must be the same 6.0.
#[test]
fn hypervolume_respects_directions() {
    let front = vec![vec![-1.0, -3.0], vec![-2.0, -2.0], vec![-3.0, -1.0]];
    assert_eq!(
        super::hypervolume(&front, &[-4.0, -4.0], &[Maximize, Maximize]).unwrap(),
        6.0
    );

    // A mixed study: minimise the first, maximise the second.
    let mixed = vec![vec![1.0, -3.0], vec![2.0, -2.0], vec![3.0, -1.0]];
    assert_eq!(
        super::hypervolume(&mixed, &[4.0, -4.0], &[Minimize, Maximize]).unwrap(),
        6.0
    );
}

/// A hand-computed 3-D hypervolume.
///
/// Three points against reference `(2,2,2)`, all minimised:
/// `A=(0,1,1)`, `B=(1,0,1)`, `C=(1,1,0)`. Each box has volume
/// `2×1×1 = 2`, `1×2×1 = 2`, `1×1×2 = 2`.
///
/// Inclusion–exclusion on the union:
/// `A∩B = [1,2]×[1,2]×[1,2] = 1`, `A∩C = [1,2]×[1,2]×[1,2] = 1`,
/// `B∩C = [1,2]×[1,2]×[1,2] = 1`, `A∩B∩C = [1,2]³ = 1`.
///
/// ```text
/// |A∪B∪C| = 2+2+2 − (1+1+1) + 1 = 4
/// ```
///
/// The slab sweep must agree: sorted by the third coordinate the levels are
/// `z = 0` (C), `z = 1` (A), `z = 1` (B), and the reference `z = 2`.
/// Slab `[0,1)`: only C is present, area of `[1,2]×[1,2] = 1`, thickness 1 → 1.
/// The duplicate `z = 1` level has thickness 0 and is skipped; slab `[1,2)` has
/// all three points, area = union of `[0,2]×[1,2]`, `[1,2]×[0,2]`, `[1,2]×[1,2]`
/// = 1 + 2 = 3, thickness 1 → 3. Total 4.
///
/// **Injected-error check** — fails when the slab area is computed from the
/// *whole* point set instead of the prefix `z ≤ z_k` (giving 3+3 = 6), and when
/// the last slab's upper bound is taken from the points instead of the reference
/// (giving 1).
#[test]
fn hypervolume_3d_matches_the_hand_computed_volume() {
    let front = vec![
        vec![0.0, 1.0, 1.0],
        vec![1.0, 0.0, 1.0],
        vec![1.0, 1.0, 0.0],
    ];
    let dirs = [Minimize, Minimize, Minimize];
    assert_eq!(
        super::hypervolume(&front, &[2.0, 2.0, 2.0], &dirs).unwrap(),
        4.0
    );

    // A single box, the simplest possible check of the sweep's bookkeeping.
    let one = vec![vec![0.5, 0.5, 0.5]];
    assert_eq!(
        super::hypervolume(&one, &[1.0, 1.0, 1.0], &dirs).unwrap(),
        0.5 * 0.5 * 0.5
    );

    // Two disjoint slabs: (0,0,0) and (0.5,0.5,0.5) against (1,1,1). The second
    // point is dominated by the first, so it adds nothing: volume 1.
    let nested = vec![vec![0.0, 0.0, 0.0], vec![0.5, 0.5, 0.5]];
    assert_eq!(
        super::hypervolume(&nested, &[1.0, 1.0, 1.0], &dirs).unwrap(),
        1.0
    );
}

/// A span of `1e-200 × 1e-200 × 2e308` has finite volume `2e-92`, even though
/// subtracting the third coordinate directly overflows. A ratio avoids an
/// absolute tolerance that would accept zero for this value.
#[test]
fn hypervolume_3d_preserves_a_finite_volume_with_an_overflowed_span() {
    let dirs = [Minimize; 3];
    let front = vec![vec![1e-200, 1e-200, -1e308]];
    let reference = [2e-200, 2e-200, 1e308];
    let expected = 2e-92;
    let actual = super::hypervolume(&front, &reference, &dirs).unwrap();
    assert!(
        (actual / expected - 1.0).abs() < 1e-12,
        "span product is 1e-200 × 1e-200 × 2e308 = 2e-92: {actual}"
    );
}

/// The product `1e-200 × 1e-200` underflows before multiplication by `1e308`,
/// although the mathematical box volume is `1e-92`.
#[test]
fn hypervolume_3d_preserves_a_finite_volume_after_product_underflow() {
    let front = vec![vec![0.0, 0.0, 0.0]];
    let reference = [1e-200, 1e-200, 1e308];
    let expected = 1e-92;
    let actual = super::hypervolume(&front, &reference, &[Minimize; 3]).unwrap();
    assert!(
        (actual / expected - 1.0).abs() < 1e-12,
        "span product is 1e-200 × 1e-200 × 1e308 = 1e-92: {actual}"
    );
}

/// Genuine mathematical overflow remains positive infinity.
#[test]
fn hypervolume_3d_reports_true_overflow_as_infinity() {
    let dirs = [Minimize; 3];
    let actual = super::hypervolume(&[vec![-1e200; 3]], &[0.0; 3], &dirs).unwrap();
    assert_eq!(actual, f64::INFINITY);
}

/// One objective, the trivial exact case.
#[test]
fn hypervolume_1d_is_the_span_to_the_reference() {
    let front = vec![vec![2.0], vec![5.0]];
    assert_eq!(
        super::hypervolume(&front, &[10.0], &[Minimize]).unwrap(),
        8.0
    );
    assert_eq!(
        super::hypervolume(&front, &[10.0], &[Maximize]).unwrap(),
        0.0
    );
    let maximised = vec![vec![7.0]];
    assert_eq!(
        super::hypervolume(&maximised, &[1.0], &[Maximize]).unwrap(),
        6.0
    );
}

/// The documented refusals and the silent skips.
///
/// The **asymmetric** cases at the end are the ones with teeth. The
/// reference-point guard ("skip anything that does not strictly beat the
/// reference in *every* objective") is load-bearing for the 2-D staircase, which
/// adds `(ref_x − x) · (ceiling − y)` with no sign check of its own: a point that
/// is *worse* in objective 0 and *better* in objective 1 makes the first factor
/// negative while the second stays positive, so without the guard the sweep
/// returns a **negative** volume. The symmetric fixtures above cannot see it —
/// a point worse in both objectives, or tying the reference, gives a zero-width
/// rectangle either way — so deleting the guard used to leave the whole suite
/// green.
///
/// **Injected-error check** — verified: deleting the `value >= bound` filter in
/// `hypervolume` makes the 2-D asymmetric case return `−1` and the 3-D one `−1`,
/// and this is the only test in the crate that notices.
#[test]
fn hypervolume_refuses_what_it_cannot_answer_exactly() {
    let four = vec![vec![1.0, 1.0, 1.0, 1.0]];
    let dirs4 = [Minimize; 4];
    let err = super::hypervolume(&four, &[2.0; 4], &dirs4).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidSpace(message) if message.contains("exponential")),
        "got {err:?}"
    );
    assert_eq!(MAX_EXACT_HYPERVOLUME_DIM, 3);

    // No directions, a mismatched reference, a non-finite reference.
    let _ = super::hypervolume(&[], &[], &[]).unwrap_err();
    let _ = super::hypervolume(&[], &[1.0], &[Minimize, Minimize]).unwrap_err();
    let _ = super::hypervolume(&[], &[f64::INFINITY], &[Minimize]).unwrap_err();

    // A malformed or hopeless *point* is skipped, not fatal.
    let mixed = vec![
        vec![1.0, 1.0],
        vec![1.0],           // wrong arity
        vec![f64::NAN, 0.0], // not comparable
        vec![9.0, 9.0],      // worse than the reference in both
        vec![2.0, 0.0],      // ties the reference in objective 0
    ];
    assert_eq!(
        super::hypervolume(&mixed, &[2.0, 2.0], &[Minimize, Minimize]).unwrap(),
        1.0,
        "only (1,1) encloses volume"
    );
    assert_eq!(
        super::hypervolume(&[], &[2.0, 2.0], &[Minimize, Minimize]).unwrap(),
        0.0
    );

    // The asymmetric cases: better in one objective, worse in the other. Each
    // must contribute **exactly** zero, not a negative rectangle.
    let dirs2 = [Minimize, Minimize];
    assert_eq!(
        super::hypervolume(&[vec![3.0, 1.0]], &[2.0, 2.0], &dirs2).unwrap(),
        0.0,
        "worse in objective 0, better in objective 1: outside the box, volume 0"
    );
    assert_eq!(
        super::hypervolume(&[vec![1.0, 3.0]], &[2.0, 2.0], &dirs2).unwrap(),
        0.0,
        "…and the mirror case"
    );
    // …and it must not steal volume from a point that *is* inside the box.
    assert_eq!(
        super::hypervolume(&[vec![1.0, 1.0], vec![3.0, 0.5]], &[2.0, 2.0], &dirs2).unwrap(),
        1.0,
        "the outside point contributes nothing, the inside one its full rectangle"
    );
    // The same shape in three objectives, which reaches the guard through the
    // dimension sweep's per-slab 2-D call.
    let dirs3 = [Minimize; 3];
    assert_eq!(
        super::hypervolume(&[vec![3.0, 1.0, 1.0]], &[2.0, 2.0, 2.0], &dirs3).unwrap(),
        0.0,
        "worse in one of three objectives: still outside the box"
    );
    // A maximised objective is negated on the way in, so the guard has to hold
    // in that orientation too: `9` is *better* than the reference `2` there.
    assert_eq!(
        super::hypervolume(&[vec![9.0, 3.0]], &[2.0, 2.0], &[Maximize, Minimize]).unwrap(),
        0.0,
        "better in the maximised objective, worse in the minimised one"
    );
}

/// The nadir point is the componentwise worst, in the study's own orientation.
#[test]
fn nadir_point_is_the_componentwise_worst() {
    let points = vec![vec![1.0, 9.0], vec![4.0, 2.0], vec![3.0, 5.0]];
    assert_eq!(
        super::nadir_point(&points, &[Minimize, Minimize]),
        Some(vec![4.0, 9.0])
    );
    assert_eq!(
        super::nadir_point(&points, &[Maximize, Maximize]),
        Some(vec![1.0, 2.0])
    );
    assert_eq!(
        super::nadir_point(&points, &[Minimize, Maximize]),
        Some(vec![4.0, 2.0])
    );

    // Malformed points are skipped; nothing usable yields `None`.
    let dirty = vec![vec![1.0], vec![f64::NAN, 1.0], vec![2.0, 2.0]];
    assert_eq!(
        super::nadir_point(&dirty, &[Minimize, Minimize]),
        Some(vec![2.0, 2.0])
    );
    assert_eq!(super::nadir_point(&[], &[Minimize]), None);
    assert_eq!(super::nadir_point(&points, &[]), None);

    // Using the nadir as the reference makes the worst point contribute zero —
    // the documented reason a hypervolume *history* needs a fixed reference.
    let front = vec![vec![1.0, 3.0], vec![3.0, 1.0]];
    let nadir = super::nadir_point(&front, &[Minimize, Minimize]).unwrap();
    assert_eq!(nadir, vec![3.0, 3.0]);
    assert_eq!(
        super::hypervolume(&front, &nadir, &[Minimize, Minimize]).unwrap(),
        0.0,
        "both points sit on the nadir box's boundary"
    );
}

/// `Point`'s empty-constraints normalisation, which the whole "declared
/// nothing" branch of [`constrained_dominates`] rests on.
#[test]
fn an_empty_constraint_list_is_not_a_declaration() {
    let values = [1.0];
    assert_eq!(Point::new(&values, &[]).constraints, None);
    assert_eq!(Point::new_with_unconstrained(&values).constraints, None);
    assert_eq!(Point::new(&values, &[-1.0]).constraints, Some(&[-1.0][..]));

    assert!(Point::new_with_unconstrained(&values).is_feasible());
    assert_eq!(Point::new_with_unconstrained(&values).violation(), 0.0);
    assert!(!Point::new(&values, &[1.0]).is_feasible());
    assert_eq!(Point::new(&values, &[1.0]).violation(), 1.0);
}

/// The linear constraint-preferred selection is front `0` of the canonical
/// pairwise sort under a neutral objective, the implementation it replaced
/// for undeclared, satisfied, violated, ragged, `NaN`, infinite and
/// overflowing constraint vectors alike.
mod constraint_front_property {
    use crate::pareto::{self, Point};
    use crate::study::Direction::Minimize;
    use proptest::prelude::{prop, prop_assert_eq, proptest};

    /// Values that reach every branch of the constraint layer: satisfied,
    /// on the boundary, violated, finite sums that overflow `f64`, and the
    /// sentinels.
    const VALUES: [f64; 11] = [
        -1.0,
        -0.0,
        0.0,
        0.5,
        1.0,
        2.0,
        1e308,
        f64::MAX,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    /// The replaced implementation: front `0` of the pairwise sort.
    fn pairwise_front(constraints: &[&[f64]]) -> Vec<usize> {
        let neutral_objective = [0.0];
        let points: Vec<Point<'_>> = constraints
            .iter()
            .map(|values| Point::new(&neutral_objective, values))
            .collect();
        pareto::pareto_front_indices(&points, &[Minimize])
    }

    proptest! {
        #[test]
        fn the_linear_selection_is_the_pairwise_front(
            rows in prop::collection::vec(
                prop::collection::vec(prop::sample::select(VALUES.to_vec()), 0..=2),
                0..24,
            ),
        ) {
            let constraints: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            prop_assert_eq!(
                pareto::constraint_front_indices(&constraints),
                pairwise_front(&constraints)
            );
        }
    }
}

/// [`quality_cmp`] is a total order over every candidate a raw view can
/// hold, ragged constraint widths included: reflexive in its equal
/// answer, antisymmetric, and transitive in both its strict and its equal
/// answers, which is what a sort needs.
mod quality_order_property {
    use crate::pareto::{self, Point};
    use crate::study::Direction;
    use core::cmp::Ordering;
    use core::slice;
    use proptest::arbitrary;
    use proptest::prelude::{Strategy, prop, prop_assert_eq, proptest};

    /// Objectives with ties, signed zeros, infinities and `NaN`.
    const OBJECTIVES: [f64; 7] = [
        -1.0,
        -0.0,
        0.0,
        1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    /// Constraint values reaching every branch of the constraint layer.
    const CONSTRAINTS: [f64; 8] = [
        -1.0,
        -0.0,
        0.5,
        1.0,
        1e308,
        f64::MAX,
        f64::NAN,
        f64::INFINITY,
    ];

    /// One candidate: objective, constraint row of width 0 to 3, trial number.
    fn candidates() -> impl Strategy<Value = Vec<(f64, Vec<f64>, u64)>> {
        prop::collection::vec(
            (
                prop::sample::select(OBJECTIVES.to_vec()),
                prop::collection::vec(prop::sample::select(CONSTRAINTS.to_vec()), 0..=3),
                0_u64..6,
            ),
            1..10,
        )
    }

    proptest! {
        #[test]
        fn quality_cmp_is_a_total_order_across_ragged_widths(
            candidates in candidates(),
            maximize in arbitrary::any::<bool>(),
        ) {
            let directions = [if maximize { Direction::Maximize } else { Direction::Minimize }];
            let cmp = |i: usize, j: usize| {
                let ((a, a_row, a_trial), (b, b_row, b_trial)) = (&candidates[i], &candidates[j]);
                pareto::quality_cmp(
                    Point::new(slice::from_ref(a), a_row),
                    *a_trial,
                    Point::new(slice::from_ref(b), b_row),
                    *b_trial,
                    &directions,
                )
            };
            let n = candidates.len();
            for i in 0..n {
                prop_assert_eq!(cmp(i, i), Ordering::Equal);
                for j in 0..n {
                    prop_assert_eq!(cmp(i, j), cmp(j, i).reverse(), "antisymmetric");
                    for k in 0..n {
                        let (ij, jk, ik) = (cmp(i, j), cmp(j, k), cmp(i, k));
                        if ij == jk {
                            prop_assert_eq!(ik, ij, "transitive");
                        } else if ij == Ordering::Equal {
                            prop_assert_eq!(ik, jk, "equal members rank alike");
                        } else if jk == Ordering::Equal {
                            prop_assert_eq!(ik, ij, "equal members rank alike");
                        }
                    }
                }
            }
        }
    }
}
