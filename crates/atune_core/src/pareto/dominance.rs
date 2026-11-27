//! Pareto dominance and Deb's fast non-dominated sort.

use crate::direction::Direction;
use crate::pareto::{Point, ViolationRank, constraint};
use core::cmp::Ordering;
use std::collections::BTreeMap;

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
    objective_pairs_dominate(a, b, directions)
}

fn objective_pairs_dominate(a: &[f64], b: &[f64], directions: &[Direction]) -> bool {
    let mut strictly_better = false;
    for ((x, y), direction) in a.iter().zip(b).zip(directions) {
        let (worse, better) = match direction {
            Direction::Minimize => (x > y, x < y),
            Direction::Maximize => (x < y, x > y),
        };
        if worse {
            return false;
        }
        strictly_better |= better;
    }
    strictly_better
}

/// **Feasibility-first** dominance (Deb 2000), the relation a constrained
/// multi-objective study ranks by.
///
/// `a` constrained-dominates `b` iff any of:
///
/// 1. `a` is feasible and `b` is not;
/// 2. both are infeasible and `a`'s positive-sum violation rank is strictly
///    smaller ([`compare_violations`](crate::pareto::compare_violations));
/// 3. both are feasible and `a` [`dominates`] `b`.
///
/// A constraint value is satisfied at `≤ 0` and violated above it
/// ([`is_feasible`](crate::pareto::is_feasible),
/// [`total_violation`](crate::pareto::total_violation)); a `NaN` constraint
/// counts as infinitely violated, so it can never look satisfied. The scalar
/// total may overflow for finite inputs; the comparison keeps those finite
/// sums ordered.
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
    // Keep the constrained relation's objective validity check identical to the plain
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
    // The persisted study schema owns that invariant: storage enforces one
    // exact constraint arity per study.
    if let (Some(ca), Some(cb)) = (a.constraints, b.constraints)
        && ca.len() != cb.len()
    {
        return false;
    }

    match (a.constraints, b.constraints) {
        (None, None) => dominates(a.values, b.values, directions),
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (Some(ca), Some(cb)) => match (constraint::is_feasible(ca), constraint::is_feasible(cb)) {
            (true, true) => dominates(a.values, b.values, directions),
            (true, false) => true,
            (false, true) => false,
            (false, false) => {
                ViolationRank::from_constraints(ca) < ViolationRank::from_constraints(cb)
            }
        },
    }
}

/// Compares two single-objective candidates by the canonical study quality.
///
/// `Ordering::Less` means that `a` is preferred. The comparison is the total
/// order used by hydrated observers and growth replay:
///
/// 1. a declared constraint vector outranks an undeclared candidate, and a
///    wider declared vector outranks a narrower one;
/// 2. feasible declared candidates outrank infeasible ones;
/// 3. two infeasible declared candidates compare by positive-sum violation
///    rank, preserving the order of finite sums if their scalar totals overflow;
/// 4. objective direction compares candidates that are otherwise tied; and
/// 5. trial number is the deterministic final tie-break.
///
/// The objective is intentionally *not* consulted when two infeasible
/// candidates have equal violation. Such candidates tie under the canonical
/// feasibility relation, so trial number must break that tie before objective
/// order can make the result depend on an unrelated value.
///
/// Only a raw view with ragged constraint rows compares two declared widths
/// (hydrated snapshots reject them). It treats a constraint the candidate
/// did not report as one it has not been shown to satisfy, as it treats a
/// candidate that reported none, and keeps the order total: ordering
/// across widths by trial number alone made cycles with each width's own
/// order, on which a sort panics.
pub(crate) fn quality_cmp(
    a: Point<'_>,
    a_trial: u64,
    b: Point<'_>,
    b_trial: u64,
    directions: &[Direction],
) -> Ordering {
    let a_valid = is_comparable(a.values, directions);
    let b_valid = is_comparable(b.values, directions);
    match (a_valid, b_valid) {
        (false, false) => return a_trial.cmp(&b_trial),
        (false, true) => return Ordering::Greater,
        (true, false) => return Ordering::Less,
        (true, true) => {}
    }

    match (a.constraints, b.constraints) {
        (None, None) => objective_cmp(a.values, b.values, directions).then(a_trial.cmp(&b_trial)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        // Hydrated snapshots reject ragged canonical rows before reaching
        // this comparator. A raw view can still be assembled by callers: the
        // wider declaration ranks first, preserving a total order.
        (Some(a_constraints), Some(b_constraints)) => b_constraints
            .len()
            .cmp(&a_constraints.len())
            .then_with(|| {
                declared_cmp(a.values, a_constraints, b.values, b_constraints, directions)
            })
            .then(a_trial.cmp(&b_trial)),
    }
}

/// [`quality_cmp`]'s rules 2 to 4 for two candidates that declared
/// constraint vectors of one width; `Equal` leaves the trial number to
/// decide.
fn declared_cmp(
    a_values: &[f64],
    a_constraints: &[f64],
    b_values: &[f64],
    b_constraints: &[f64],
    directions: &[Direction],
) -> Ordering {
    match (
        constraint::is_feasible(a_constraints),
        constraint::is_feasible(b_constraints),
    ) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => ViolationRank::from_constraints(a_constraints)
            .cmp(&ViolationRank::from_constraints(b_constraints)),
        (true, true) => objective_cmp(a_values, b_values, directions),
    }
}

/// Compares objective vectors when a total order is meaningful. Growth and
/// study-best callers provide exactly one direction; a multi-objective caller
/// gets the deterministic trial-number fallback rather than an invented
/// objective priority.
fn objective_cmp(a: &[f64], b: &[f64], directions: &[Direction]) -> Ordering {
    let [direction] = directions else {
        return Ordering::Equal;
    };
    match direction {
        // `StudyView` historically used ordinary `<`/`>` comparisons. Keep
        // their signed-zero equality and finite/infinite ordering while the
        // comparability check above excludes the only value for which
        // `partial_cmp` can return `None`.
        Direction::Minimize => a[0].partial_cmp(&b[0]).unwrap_or(Ordering::Equal),
        Direction::Maximize => b[0].partial_cmp(&a[0]).unwrap_or(Ordering::Equal),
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
///     Point::new_with_unconstrained(&a),
///     Point::new_with_unconstrained(&b),
///     Point::new_with_unconstrained(&c),
/// ];
/// let fronts = fast_non_dominated_sort(&points, &[Minimize, Minimize]);
/// assert_eq!(fronts, vec![vec![0], vec![1, 2]]);
/// ```
#[must_use]
pub fn fast_non_dominated_sort(points: &[Point<'_>], directions: &[Direction]) -> Vec<Vec<usize>> {
    let (dominated, dominated_by) = domination_graph(points, directions);
    build_fronts(&dominated, dominated_by)
}

fn domination_graph(
    points: &[Point<'_>],
    directions: &[Direction],
) -> (Vec<Vec<usize>>, Vec<usize>) {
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
    (dominated, dominated_by)
}

fn build_fronts(dominated: &[Vec<usize>], mut dominated_by: Vec<usize>) -> Vec<Vec<usize>> {
    let n = dominated.len();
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

/// Selects the constraint-preferred population without considering objectives.
///
/// This is the constraint layer of [`constrained_dominates`]: declared results
/// outrank undeclared ones, feasible results outrank infeasible ones, and when
/// feasibility is absent the least positive-sum violation rank survives
/// ([`compare_violations`](crate::pareto::compare_violations)). Equal-status
/// candidates remain together so their real objectives can rank them later.
/// Different declared widths remain incomparable, exactly as in the canonical
/// relation.
///
/// The result is front `0` of [`fast_non_dominated_sort`] under a neutral
/// objective, ascending, computed in one pass that finds each declared
/// width's best standing and one that keeps the candidates reaching it:
/// linear in the candidates where the pairwise sort is quadratic. A
/// property test holds the two equal.
pub(crate) fn constraint_front_indices(constraints: &[&[f64]]) -> Vec<usize> {
    let standings: Vec<Standing> = constraints
        .iter()
        .map(|values| Standing::new(values))
        .collect();

    // Each declared width's best standing: `None` once a member is feasible,
    // else the least violation rank among its members.
    let mut best: BTreeMap<usize, Option<&ViolationRank>> = BTreeMap::new();
    for standing in &standings {
        match standing {
            Standing::Undeclared => {}
            Standing::Feasible(width) => {
                best.insert(*width, None);
            }
            Standing::Infeasible(width, rank) => {
                let slot = best.entry(*width).or_insert(Some(rank));
                if let Some(least) = slot.as_mut()
                    && rank < *least
                {
                    *least = rank;
                }
            }
        }
    }

    standings
        .iter()
        .enumerate()
        .filter(|(_, standing)| match standing {
            // Any declared result dominates an undeclared one.
            Standing::Undeclared => best.is_empty(),
            // Nothing of the same width dominates a feasible result.
            Standing::Feasible(_) => true,
            // A feasible member of the same width, or a lesser violation,
            // dominates an infeasible one.
            Standing::Infeasible(width, rank) => {
                matches!(best.get(width), Some(Some(least)) if *least == rank)
            }
        })
        .map(|(index, _)| index)
        .collect()
}

/// A candidate's standing in the constraint layer of [`constrained_dominates`].
pub(crate) enum Standing {
    /// No constraint vector declared.
    Undeclared,
    /// A declared vector of this width with every value satisfied.
    Feasible(usize),
    /// A declared vector of this width with this violation rank.
    Infeasible(usize, ViolationRank),
}

impl Standing {
    /// The standing of one constraint vector; an empty one declared nothing
    /// ([`Point::new`]).
    pub(crate) fn new(constraints: &[f64]) -> Self {
        match Point::new(&[], constraints).constraints {
            None => Self::Undeclared,
            Some(declared) if constraint::is_feasible(declared) => Self::Feasible(declared.len()),
            Some(declared) => {
                Self::Infeasible(declared.len(), ViolationRank::from_constraints(declared))
            }
        }
    }
}
