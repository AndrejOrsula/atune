//! Pareto dominance and Deb's fast non-dominated sort.

use crate::pareto::Point;
use crate::pareto::constraint::{is_feasible, total_violation};
use crate::study::Direction;

/// Whether `values` can take part in a comparison at all.
///
/// A vector of the wrong arity, or one carrying a `NaN`, is rubbish: there is no
/// honest answer to "is it better", so the dominance relation treats it as a
/// sink (see [`dominates`]).
fn is_comparable(values: &[f64], directions: &[Direction]) -> bool {
    values.len() == directions.len() && values.iter().all(|value| !value.is_nan())
}

/// Direction-aware Pareto dominance: `a` dominates `b` iff it is **no worse in
/// every objective and strictly better in at least one**.
///
/// Each objective is compared through its own [`Direction`], so a study that
/// minimises loss while maximising return needs no sign flipping at the call
/// site.
///
/// # Degenerate and hostile inputs
///
/// | Case | Answer |
/// |---|---|
/// | equal vectors | `false` both ways — nothing is strictly better |
/// | a single objective | ordinary ranking: `a` dominates `b` iff it is strictly better |
/// | `a` carries a `NaN`, or has the wrong arity | `false` — **a `NaN` never dominates** |
/// | `b` carries a `NaN` (and `a` does not) | `true` — well-formed beats rubbish |
/// | both carry a `NaN` | `false` both ways — they tie at the back |
/// | `directions` is empty | `false` — there is nothing to compare |
///
/// `±∞` is an ordinary float and compares normally; only `NaN` is special. The
/// relation is irreflexive, antisymmetric and transitive on every input,
/// including the `NaN` cases — which is what makes
/// [`fast_non_dominated_sort`] terminate.
///
/// ```
/// use atune_core::pareto::dominates;
/// use atune_core::study::Direction::{Maximize, Minimize};
///
/// let dirs = [Minimize, Maximize];
/// assert!(dominates(&[1.0, 5.0], &[2.0, 5.0], &dirs)); // better in objective 0
/// assert!(!dominates(&[1.0, 5.0], &[1.0, 5.0], &dirs)); // equal: no strict gain
/// assert!(!dominates(&[1.0, 4.0], &[2.0, 5.0], &dirs)); // a trade-off: neither wins
/// assert!(!dominates(&[f64::NAN, 9.0], &[2.0, 5.0], &dirs), "NaN never dominates");
/// assert!(dominates(&[2.0, 5.0], &[f64::NAN, 9.0], &dirs), "…and is dominated");
/// ```
#[must_use]
pub fn dominates(a: &[f64], b: &[f64], directions: &[Direction]) -> bool {
    if directions.is_empty() {
        return false;
    }
    if !is_comparable(a, directions) {
        return false;
    }
    if !is_comparable(b, directions) {
        return true;
    }
    let mut strictly_better = false;
    for ((x, y), direction) in a.iter().zip(b).zip(directions) {
        match direction {
            Direction::Minimize => {
                if x > y {
                    return false;
                }
                if x < y {
                    strictly_better = true;
                }
            }
            Direction::Maximize => {
                if x < y {
                    return false;
                }
                if x > y {
                    strictly_better = true;
                }
            }
        }
    }
    strictly_better
}

/// **Feasibility-first** dominance (Deb 2000), the relation a constrained
/// multi-objective study ranks by.
///
/// `a` constrained-dominates `b` iff any of:
///
/// 1. `a` is feasible and `b` is not;
/// 2. both are infeasible and `a`'s **total violation** is strictly smaller;
/// 3. both are feasible and `a` [`dominates`] `b`.
///
/// A constraint value is satisfied at `≤ 0` and violated above it
/// ([`is_feasible`], [`total_violation`]); a `NaN` constraint counts as
/// infinitely violated, so it can never look satisfied.
///
/// Objective comparability is checked before any constraint branch. A `NaN` or
/// wrong-arity objective therefore never wins by being feasible or by having a
/// smaller violation. If both points declare constraint vectors with different
/// widths, neither direction is comparable: this pure relation has no study
/// schema from which to infer what a missing dimension means.
///
/// # A solution that declared no constraints
///
/// In a study where constraints are in play, a solution that recorded **none**
/// is dominated by every solution that recorded some — even an infeasible one —
/// and dominates nothing. This is Optuna's rule, and it is the safe one: a trial
/// that never reported its constraints has not been shown to satisfy them, and
/// treating silence as feasibility would let an unchecked configuration win the
/// front. When *neither* side declared constraints (the ordinary unconstrained
/// study) the relation is exactly [`dominates`], so nothing changes for a study
/// that never uses the feature.
///
/// ```
/// use atune_core::pareto::{Point, constrained_dominates};
/// use atune_core::study::Direction::Minimize;
///
/// let dirs = [Minimize];
/// let feasible = Point::new(&[10.0], &[-1.0]);    // bad objective, satisfied
/// let infeasible = Point::new(&[0.0], &[3.0]);    // great objective, violated
/// assert!(constrained_dominates(feasible, infeasible, &dirs));
/// assert!(!constrained_dominates(infeasible, feasible, &dirs));
///
/// // Two infeasible solutions compare by how badly they violate.
/// let less_bad = Point::new(&[9.0], &[1.0]);
/// assert!(constrained_dominates(less_bad, infeasible, &dirs));
/// ```
#[must_use]
pub fn constrained_dominates(a: Point<'_>, b: Point<'_>, directions: &[Direction]) -> bool {
    // Keep the constrained relation's objective gate identical to the plain
    // relation. In particular, do this before feasibility or violation: a
    // malformed objective must never win one of those branches.
    if directions.is_empty() {
        return false;
    }
    if !is_comparable(a.values, directions) {
        return false;
    }
    if !is_comparable(b.values, directions) {
        return true;
    }

    // A pure relation cannot safely align or sum vectors of different widths.
    // The persisted study schema will own that invariant in a later slice.
    if let (Some(ca), Some(cb)) = (a.constraints, b.constraints)
        && ca.len() != cb.len()
    {
        return false;
    }

    match (a.constraints, b.constraints) {
        (None, None) => dominates(a.values, b.values, directions),
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (Some(ca), Some(cb)) => match (is_feasible(ca), is_feasible(cb)) {
            (true, true) => dominates(a.values, b.values, directions),
            (true, false) => true,
            (false, true) => false,
            (false, false) => total_violation(ca) < total_violation(cb),
        },
    }
}

/// Deb's **fast non-dominated sort**: partitions `points` into fronts, front `0`
/// being the non-dominated (Pareto) set.
///
/// Returns one `Vec<usize>` per front, each holding indices into `points` in
/// **ascending index order**, and the fronts themselves in rank order. Both
/// orders are deterministic and independent of the input order beyond the
/// indices themselves, so two workers folding the same population reach the same
/// ranking.
///
/// Comparison is [`constrained_dominates`], which degenerates to plain
/// [`dominates`] when no point declares constraints — so an unconstrained study
/// pays nothing for the feature.
///
/// # Complexity
///
/// `O(M·N²)` comparisons for `N` points and `M` objectives, plus `O(N²)` memory
/// for the domination lists — the classical bound (Deb et al. 2002). `N` here is
/// a population size (tens to a few hundred), never the whole study.
///
/// # Degenerate cases
///
/// An empty input yields no fronts. A single objective degenerates to ordinary
/// ranking: front `0` is every point tied at the best value, front `1` the next
/// value, and so on. Points that carry a `NaN` (or the wrong arity) are
/// dominated by everything and dominate nothing, so they all land together in
/// the **last** front.
///
/// ```
/// use atune_core::pareto::{Point, fast_non_dominated_sort};
/// use atune_core::study::Direction::Minimize;
///
/// // Two objectives, minimised. (1,1) beats both (2,2) and (3,3).
/// let a = [1.0, 1.0];
/// let b = [1.0, 3.0];
/// let c = [2.0, 2.0];
/// let points = [
///     Point::unconstrained(&a),
///     Point::unconstrained(&b),
///     Point::unconstrained(&c),
/// ];
/// let fronts = fast_non_dominated_sort(&points, &[Minimize, Minimize]);
/// assert_eq!(fronts, vec![vec![0], vec![1, 2]]);
/// ```
#[must_use]
pub fn fast_non_dominated_sort(points: &[Point<'_>], directions: &[Direction]) -> Vec<Vec<usize>> {
    let n = points.len();
    // Who each point dominates, and how many dominate it. Both are `O(N²)` in
    // the worst case, but `N` is a population size the caller chose.
    let mut dominated: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut dominated_by: Vec<usize> = vec![0; n];

    for p in 0..n {
        for q in (p + 1)..n {
            let (Some(&left), Some(&right)) = (points.get(p), points.get(q)) else {
                continue;
            };
            if constrained_dominates(left, right, directions) {
                if let Some(list) = dominated.get_mut(p) {
                    list.push(q);
                }
                if let Some(count) = dominated_by.get_mut(q) {
                    *count += 1;
                }
            } else if constrained_dominates(right, left, directions) {
                if let Some(list) = dominated.get_mut(q) {
                    list.push(p);
                }
                if let Some(count) = dominated_by.get_mut(p) {
                    *count += 1;
                }
            }
        }
    }

    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = (0..n)
        .filter(|i| dominated_by.get(*i).is_some_and(|count| *count == 0))
        .collect();
    while !current.is_empty() {
        let mut next: Vec<usize> = Vec::new();
        for &p in &current {
            let Some(list) = dominated.get(p) else {
                continue;
            };
            for &q in list {
                let Some(count) = dominated_by.get_mut(q) else {
                    continue;
                };
                *count = count.saturating_sub(1);
                if *count == 0 {
                    next.push(q);
                }
            }
        }
        next.sort_unstable();
        fronts.push(current);
        current = next;
    }
    fronts
}

/// The non-domination **rank** of every point: `0` for the Pareto front, `1` for
/// what is left once it is removed, and so on.
///
/// A flattened [`fast_non_dominated_sort`], indexed like `points`. A point that
/// somehow reaches no front (impossible for the relation defined here, since it
/// is a strict partial order) keeps `usize::MAX`, which sorts last.
#[must_use]
pub fn non_domination_ranks(points: &[Point<'_>], directions: &[Direction]) -> Vec<usize> {
    let mut ranks = vec![usize::MAX; points.len()];
    for (rank, front) in fast_non_dominated_sort(points, directions)
        .into_iter()
        .enumerate()
    {
        for index in front {
            if let Some(slot) = ranks.get_mut(index) {
                *slot = rank;
            }
        }
    }
    ranks
}

/// The indices of the non-dominated (Pareto) set — front `0` of
/// [`fast_non_dominated_sort`], ascending.
///
/// The multi-objective analogue of "the best trial": a set, because a Pareto
/// front has no total order ([read the front, not the
/// best](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)).
#[must_use]
pub fn pareto_front_indices(points: &[Point<'_>], directions: &[Direction]) -> Vec<usize> {
    fast_non_dominated_sort(points, directions)
        .into_iter()
        .next()
        .unwrap_or_default()
}
