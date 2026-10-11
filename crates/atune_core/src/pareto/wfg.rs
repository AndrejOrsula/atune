//! Exact hypervolume in any number of objectives: the WFG algorithm.
//!
//! While, Bradstreet and Barone, *A Fast Way of Calculating Exact
//! Hypervolumes*, IEEE Transactions on Evolutionary Computation 16(1), 2012
//! (<https://doi.org/10.1109/TEVC.2010.2077298>), as implemented by Optuna in
//! `optuna/_hypervolume/wfg.py`.

use core::cmp::Ordering;

use super::hypervolume::{MAX_EXACT_HYPERVOLUME_DIM, hv_1d, hv_2d, hv_3d, hypervolume, minimise};
use crate::error::{Error, Result};
use crate::study::Direction;

/// The **hypervolume indicator** for any number of objectives, computed
/// exactly by the WFG algorithm.
///
/// The same quantity, reference-point contract and point-skipping rules as
/// [`hypervolume`]: a point that is malformed, non-finite, or that does not
/// strictly beat `reference` in every objective encloses no volume and is
/// skipped; duplicates and dominated points add nothing. The difference is the
/// dimension: up to [`MAX_EXACT_HYPERVOLUME_DIM`] objectives this **delegates**
/// to [`hypervolume`] and returns exactly its result, and above that it runs
/// WFG instead of refusing.
///
/// # Algorithm and cost
///
/// WFG (While, Bradstreet, Barone 2012; Optuna `optuna/_hypervolume/wfg.py`)
/// sorts the non-dominated points by the first objective and sums **exclusive**
/// contributions: the hypervolume of `p₁ … pₙ` is the box of `pₙ` plus, for
/// every earlier `pᵢ`, the box of `pᵢ` minus the hypervolume of the later points
/// each *limited* to `pᵢ` (componentwise `max`). Limiting makes most of those
/// later points dominated, so they are filtered out before the recursion — the
/// pruning that makes WFG fast in practice.
///
/// Exact hypervolume is `#P`-hard in the number of objectives, and WFG's worst
/// case is exponential in it. It is practical for the population sizes a
/// sampler works with (tens to a few hundred points in 4–6 objectives); it is
/// not a tool for scoring ten thousand points in ten objectives. That is why
/// this is a separate entry point rather than a change to [`hypervolume`].
///
/// A result that overflows `f64` is reported as `+∞`, as Optuna does.
///
/// # Errors
///
/// [`Error::InvalidSpace`] if `directions` is empty, if `reference` does not
/// have one entry per direction, or if `reference` carries a non-finite value.
///
/// ```
/// use atune_core::pareto::hypervolume_wfg;
/// use atune_core::study::Direction::Minimize;
///
/// // Four 4-D points, each one unit better than (2, 2, 2, 2) in one objective,
/// // against the reference (3, 3, 3, 3): the union of their boxes is the shared
/// // unit cube plus one unit cube per point.
/// let front = vec![
///     vec![1.0, 2.0, 2.0, 2.0],
///     vec![2.0, 1.0, 2.0, 2.0],
///     vec![2.0, 2.0, 1.0, 2.0],
///     vec![2.0, 2.0, 2.0, 1.0],
/// ];
/// let hv = hypervolume_wfg(&front, &[3.0; 4], &[Minimize; 4])?;
/// assert_eq!(hv, 5.0);
/// # Ok::<(), atune_core::Error>(())
/// ```
pub fn hypervolume_wfg(
    points: &[Vec<f64>],
    reference: &[f64],
    directions: &[Direction],
) -> Result<f64> {
    let dim = directions.len();
    if dim <= MAX_EXACT_HYPERVOLUME_DIM {
        // Includes `dim == 0`, which `hypervolume` rejects.
        return hypervolume(points, reference, directions);
    }
    if reference.len() != dim {
        return Err(Error::InvalidSpace(format!(
            "hypervolume reference point has {} coordinates for {dim} objectives",
            reference.len()
        )));
    }
    if reference.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidSpace(
            "hypervolume reference point must be finite".into(),
        ));
    }
    let (reference, minimised) = minimise(points, reference, directions);
    Ok(wfg(minimised, &reference))
}

/// The hypervolume of minimised `rows` that all strictly beat `reference`,
/// dispatched by dimension: the exact sweeps of [`hypervolume`] up to three
/// objectives, WFG above.
///
/// The shared kernel of [`hypervolume_wfg`] and the subset selection, which
/// both work on rows already in minimisation form.
pub(super) fn hv_minimised(rows: &[Vec<f64>], reference: &[f64]) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    match reference.len() {
        0 => 0.0,
        1 => hv_1d(rows, reference),
        2 => hv_2d(rows, reference),
        3 => hv_3d(rows, reference),
        _ => wfg(rows.to_vec(), reference),
    }
}

/// WFG on minimised rows that strictly beat `reference`, any dimension ≥ 2.
///
/// Mirrors Optuna's `compute_hypervolume(..., assume_pareto=False)`: unique,
/// lexicographically sorted rows, reduced to their Pareto front, then the
/// exclusive-contribution recursion.
pub(super) fn wfg(mut rows: Vec<Vec<f64>>, reference: &[f64]) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    rows.sort_by(|a, b| lex_cmp(a, b));
    // Finite rows, so `==` is exact equality (and `-0.0 == 0.0`, as in NumPy's
    // `unique`).
    rows.dedup();
    let front = quasi_lexsorted_front(rows);
    let hv = compute_hv(&front, reference);
    if hv.is_finite() { hv } else { f64::INFINITY }
}

/// Lexicographic order on finite rows; `-0.0` and `0.0` compare equal.
pub(super) fn lex_cmp(a: &[f64], b: &[f64]) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        match x.partial_cmp(y) {
            Some(Ordering::Equal) | None => {}
            Some(order) => return order,
        }
    }
    a.len().cmp(&b.len())
}

/// The box a single row dominates: `∏ (reference − row)`.
pub(super) fn inclusive_hv(row: &[f64], reference: &[f64]) -> f64 {
    row.iter()
        .zip(reference)
        .fold(1.0, |volume, (value, bound)| volume * (bound - value))
}

/// Componentwise `max` of two rows: the corner of their boxes' intersection.
pub(super) fn limit(row: &[f64], by: &[f64]) -> Vec<f64> {
    row.iter().zip(by).map(|(a, b)| a.max(*b)).collect()
}

/// Optuna's `_is_pareto_front_nd` on rows sorted by the first objective: keep
/// the first remaining row, drop every later row it weakly dominates, repeat.
///
/// Because the rows are sorted by objective 0, a later row can only be weakly
/// dominated by an earlier one, so objective 0 is never compared. On unique,
/// lexicographically sorted rows the result is exactly the Pareto front; on
/// merely *quasi*-sorted rows (sorted by objective 0 only, possibly with
/// duplicates) every dropped row is genuinely weakly dominated, though a
/// dominated row may survive — which costs time, never correctness, since a
/// dominated row adds no volume. Duplicates keep only their first occurrence.
fn quasi_lexsorted_front(rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut remaining = rows;
    let mut front = Vec::new();
    while !remaining.is_empty() {
        let head = remaining.remove(0);
        remaining.retain(|row| {
            row.iter()
                .zip(&head)
                .skip(1)
                .any(|(value, best)| value < best)
        });
        front.push(head);
    }
    front
}

/// The WFG recursion on rows sorted by the first objective (Optuna's
/// `_compute_hv`; Eqs. 6–7 of While, Bradstreet, Barone 2012).
fn compute_hv(sorted: &[Vec<f64>], reference: &[f64]) -> f64 {
    match sorted {
        [] => 0.0,
        [only] => inclusive_hv(only, reference),
        [first, second] => {
            // S(A ∪ B) = S(A) + S(B) − S(A ∩ B).
            inclusive_hv(first, reference) + inclusive_hv(second, reference)
                - inclusive_hv(&limit(first, second), reference)
        }
        [earlier @ .., last] => {
            let exclusive: f64 = earlier
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    let limited: Vec<Vec<f64>> = sorted
                        .get(index + 1..)
                        .unwrap_or_default()
                        .iter()
                        .map(|later| limit(later, row))
                        .collect();
                    exclusive_hv(limited, inclusive_hv(row, reference), reference)
                })
                .sum();
            inclusive_hv(last, reference) + exclusive
        }
    }
}

/// The exclusive contribution of a row whose box is `inclusive`, given the
/// later rows already limited to it (Optuna's `_compute_exclusive_hv`).
///
/// Limiting preserves the order by objective 0, so the limited rows are
/// quasi-lexsorted and [`quasi_lexsorted_front`] may prune them; for three or
/// fewer rows the pruning costs more than it saves and is skipped.
fn exclusive_hv(limited: Vec<Vec<f64>>, inclusive: f64, reference: &[f64]) -> f64 {
    if limited.len() <= 3 {
        return inclusive - compute_hv(&limited, reference);
    }
    let front = quasi_lexsorted_front(limited);
    inclusive - compute_hv(&front, reference)
}
