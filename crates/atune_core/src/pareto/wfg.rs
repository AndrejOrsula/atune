//! Exact hypervolume in any number of objectives: the WFG algorithm.
//!
//! While, Bradstreet and Barone, *A Fast Way of Calculating Exact
//! Hypervolumes*, IEEE Transactions on Evolutionary Computation 16(1), 2012
//! (<https://doi.org/10.1109/TEVC.2010.2077298>), as implemented by Optuna in
//! `optuna/_hypervolume/wfg.py`.

use core::cmp::Ordering;
use std::collections::VecDeque;

use super::arithmetic::Volume;
use super::hypervolume::{self, MAX_EXACT_HYPERVOLUME_DIM};
use crate::direction::Direction;
use crate::error::{Error, Result};

/// The **hypervolume indicator** for any number of objectives, computed
/// exactly by the WFG algorithm.
///
/// The same quantity, reference-point contract and point-skipping rules as
/// [`hypervolume`](fn@crate::pareto::hypervolume): a point that is malformed,
/// non-finite, or that does not
/// strictly beat `reference` in every objective encloses no volume and is
/// skipped; duplicates and dominated points add nothing. The difference is the
/// dimension: up to [`MAX_EXACT_HYPERVOLUME_DIM`] objectives this **delegates**
/// to [`hypervolume`](fn@crate::pareto::hypervolume) and returns exactly its result, and above that it runs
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
/// case is exponential in it. Its recursive slicing also makes runtime grow
/// with the number of points; pruning often reduces the rows passed to later
/// recursive calls, but does not make point count irrelevant. It is practical
/// for the population sizes a sampler works with (tens to a few hundred points
/// in 4–6 objectives); it is not a tool for scoring ten thousand points in ten
/// objectives. That is why this is a separate entry point rather than a change
/// to [`hypervolume`](fn@crate::pareto::hypervolume).
///
/// Near the exponent limits, volume arithmetic uses scaled exponents with
/// `f64` precision. A final result that overflows `f64` is reported as `+∞`;
/// intermediate overflow alone does not force an infinite result.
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
        return hypervolume::hypervolume(points, reference, directions);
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
    let (reference, minimised) = hypervolume::minimise(points, reference, directions);
    let rows = minimised.iter().map(Vec::as_slice);
    if super::arithmetic::needs_scaling(&rows, &reference) {
        Ok(wfg_scaled(minimised, &reference).to_f64())
    } else {
        Ok(wfg(minimised, &reference))
    }
}

/// The hypervolume of minimised `rows` that all strictly beat `reference`,
/// dispatched by dimension: the exact sweeps of [`hypervolume`] up to three
/// objectives, WFG above.
///
/// The shared kernel of [`hypervolume_wfg`] and the subset selection, which
/// both work on rows already in minimisation form.
pub(super) fn hv_minimised<V: Volume>(rows: &[Vec<f64>], reference: &[f64]) -> V {
    if rows.is_empty() {
        return V::zero();
    }
    match reference.len() {
        0 => V::zero(),
        1 => hypervolume::hv_1d::<V>(rows, reference),
        2 => hypervolume::hv_2d::<V>(rows, reference),
        3 => hypervolume::hv_3d::<V>(rows, reference),
        _ => {
            let volume = wfg_with::<V>(rows.to_vec(), reference);
            if volume.is_finite() {
                volume
            } else {
                V::infinity()
            }
        }
    }
}

/// WFG on minimised rows that strictly beat `reference`, any dimension ≥ 2.
///
/// Mirrors Optuna's `compute_hypervolume(..., assume_pareto=False)`: unique,
/// lexicographically sorted rows, reduced to their Pareto front, then the
/// exclusive-contribution recursion.
pub(super) fn wfg(rows: Vec<Vec<f64>>, reference: &[f64]) -> f64 {
    let hv = wfg_with::<f64>(rows, reference);
    if hv.is_finite() { hv } else { f64::INFINITY }
}

pub(super) fn wfg_scaled(rows: Vec<Vec<f64>>, reference: &[f64]) -> super::arithmetic::Scaled {
    wfg_with::<super::arithmetic::Scaled>(rows, reference)
}

fn wfg_with<V: Volume>(mut rows: Vec<Vec<f64>>, reference: &[f64]) -> V {
    if rows.is_empty() {
        return V::zero();
    }
    rows.sort_by(|a, b| lex_cmp(a, b));
    // Finite rows, so `==` is exact equality (and `-0.0 == 0.0`, as in NumPy's
    // `unique`).
    rows.dedup();
    let front = quasi_lexsorted_front(rows);
    compute_hv::<V>(&front, reference)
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
pub(super) fn inclusive_hv<V: Volume>(row: &[f64], reference: &[f64]) -> V {
    row.iter()
        .zip(reference)
        .fold(V::one(), |volume, (value, bound)| {
            volume * V::span(*bound, *value)
        })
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
    let mut remaining = VecDeque::from(rows);
    let mut front = Vec::new();
    while let Some(head) = remaining.pop_front() {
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
fn compute_hv<V: Volume>(sorted: &[Vec<f64>], reference: &[f64]) -> V {
    match sorted {
        [] => V::zero(),
        [only] => inclusive_hv::<V>(only, reference),
        [first, second] => {
            // S(A ∪ B) = S(A) + S(B) − S(A ∩ B).
            inclusive_hv::<V>(first, reference) + inclusive_hv::<V>(second, reference)
                - inclusive_hv::<V>(&limit(first, second), reference)
        }
        [earlier @ .., last] => {
            let exclusive = earlier
                .iter()
                .enumerate()
                .fold(V::zero(), |sum, (index, row)| {
                    let limited: Vec<Vec<f64>> = sorted
                        .get(index + 1..)
                        .unwrap_or_default()
                        .iter()
                        .map(|later| limit(later, row))
                        .collect();
                    sum + exclusive_hv::<V>(limited, inclusive_hv::<V>(row, reference), reference)
                });
            inclusive_hv::<V>(last, reference) + exclusive
        }
    }
}

/// The exclusive contribution of a row whose box is `inclusive`, given the
/// later rows already limited to it (Optuna's `_compute_exclusive_hv`).
///
/// Limiting preserves the order by objective 0, so the limited rows are
/// quasi-lexsorted and [`quasi_lexsorted_front`] may prune them; for three or
/// fewer rows the pruning costs more than it saves and is skipped.
fn exclusive_hv<V: Volume>(limited: Vec<Vec<f64>>, inclusive: V, reference: &[f64]) -> V {
    if limited.len() <= 3 {
        return inclusive - compute_hv::<V>(&limited, reference);
    }
    let front = quasi_lexsorted_front(limited);
    inclusive - compute_hv::<V>(&front, reference)
}
