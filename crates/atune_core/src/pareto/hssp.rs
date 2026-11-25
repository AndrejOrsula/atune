//! Hypervolume subset selection: the greedy `1 − 1/e` approximation.
//!
//! Guerreiro, Fonseca and Paquete, *Greedy Hypervolume Subset Selection in Low
//! Dimensions*, Evolutionary Computation 24(3), 2016
//! (<https://doi.org/10.1162/EVCO_a_00188>), as implemented by Optuna in
//! `optuna/_hypervolume/hssp.py`.

use core::cmp::Ordering;

use super::arithmetic::{Scaled, Volume};
use super::{hypervolume, wfg};
use crate::direction::Direction;
use crate::error::{Error, Result};

/// **Hypervolume subset selection**: pick `subset_size` of `points` whose
/// joint hypervolume against `reference` is as large as possible, greedily.
///
/// The exact problem is NP-hard; the greedy answer — repeatedly add the point
/// with the largest hypervolume contribution to those already chosen — is a
/// `1 − 1/e` approximation because hypervolume is monotone submodular
/// (Guerreiro, Fonseca, Paquete 2016). Its selection and tie rules follow
/// Optuna's `_solve_hssp` (`optuna/_hypervolume/hssp.py`), the tie-breaker
/// MOTPE uses to split the last non-domination rank that does not fit into its
/// "below" set. Near the exponent limits, scaled volumes retain contribution
/// ordering beyond `f64`'s range while keeping `f64` precision.
///
/// Returns indices into `points`, **sorted ascending**.
///
/// # What is selected, in order
///
/// 1. If `subset_size == points.len()`, every index.
/// 2. Only *contributing* points take part in the greedy step: those with one
///    coordinate per direction, finite, that strictly beat `reference` in every
///    objective (the [`hypervolume`](super::hypervolume) skipping rules).
///    Exact duplicates among them are collapsed onto their **first**
///    occurrence, as Optuna does with `np.unique(..., return_index=True)`.
/// 3. If there are at least `subset_size` unique contributing points, the
///    greedy selection runs on them. Otherwise all of them are taken and the
///    rest is filled — each group in ascending index order — first with the
///    duplicates collapsed in step 2 (Optuna's unique-loss handling), then with
///    the non-contributing points, which add no volume whichever are chosen.
///
/// # Greedy details
///
/// - **Two objectives, mutually non-dominated points** (the MOTPE case: one
///   non-domination rank): Optuna's exact `O(k·N)` 2-D update, which tracks
///   each candidate's contribution as one rectangle.
/// - **Otherwise**: Optuna's lazy greedy. A candidate's previous contribution
///   and its inclusion–exclusion bound against the latest selected point are
///   both upper bounds on its new contribution (submodularity), so candidates
///   are re-evaluated from the largest bound down and skipped once the bound
///   falls below the best exact contribution found. Re-evaluation adds the
///   candidate to the selected set and differences the hypervolume (up to three
///   objectives), or subtracts the hypervolume of the selected set limited to
///   the candidate from the candidate's box (above three, with
///   [`hypervolume_wfg`](super::hypervolume_wfg)'s WFG).
///
/// # Determinism
///
/// No randomness, and ties are broken stably: among equal contributions the
/// **lexicographically smallest** minimised vector wins (Optuna's `argmax`
/// over its `np.unique`-sorted array), and equal vectors resolve to the lowest
/// index. The input order affects the result only through those index ties.
///
/// # Errors
///
/// [`Error::InvalidSpace`] if `directions` is empty, if `reference` does not
/// have one entry per direction, if `reference` carries a non-finite value, or
/// if `subset_size` exceeds `points.len()`.
///
/// ```
/// use atune_core::pareto::hssp;
/// use atune_core::study::Direction::Minimize;
///
/// let front = vec![vec![1.0, 3.0], vec![2.0, 2.0], vec![3.0, 1.0]];
/// // (2, 2) covers 4 of the 6 units of area on its own; after it, the two
/// // corners add one unit each, and the tie goes to the lexicographically
/// // smaller (1, 3).
/// assert_eq!(hssp(&front, 1, &[4.0, 4.0], &[Minimize, Minimize])?, vec![1]);
/// assert_eq!(hssp(&front, 2, &[4.0, 4.0], &[Minimize, Minimize])?, vec![0, 1]);
/// # Ok::<(), atune_core::Error>(())
/// ```
pub fn hssp(
    points: &[Vec<f64>],
    subset_size: usize,
    reference: &[f64],
    directions: &[Direction],
) -> Result<Vec<usize>> {
    validate_selection(points, subset_size, reference, directions)?;
    if subset_size == points.len() {
        return Ok((0..points.len()).collect());
    }

    let (reference, mut contributing) =
        hypervolume::minimise_indexed(points, reference, directions);
    let rows = contributing.iter().map(|(_, row)| row.as_slice());
    let scaled_arithmetic = super::arithmetic::needs_scaling(&rows, &reference);
    let is_contributing = contributing_flags(points.len(), &contributing);

    // Unique rows, lexicographically sorted, each carrying its first index.
    contributing.sort_by(|(ia, a), (ib, b)| wfg::lex_cmp(a, b).then(ia.cmp(ib)));
    let (unique, mut duplicates) = unique_contributors(contributing);

    let mut selected: Vec<usize> = if unique.len() <= subset_size {
        duplicates.sort_unstable();
        let non_contributing = is_contributing
            .iter()
            .enumerate()
            .filter(|(_, flag)| !**flag)
            .map(|(index, _)| index);
        let fill = subset_size - unique.len();
        unique
            .iter()
            .map(|(index, _)| *index)
            .chain(duplicates.into_iter().chain(non_contributing).take(fill))
            .collect()
    } else {
        let (indices, rows): (Vec<usize>, Vec<Vec<f64>>) = unique.into_iter().unzip();
        let picked = if scaled_arithmetic {
            if is_2d_staircase(&rows) {
                greedy_2d_with::<Scaled>(&rows, subset_size, &reference)
            } else {
                greedy_lazy_with::<Scaled>(rows, subset_size, &reference)
            }
        } else if is_2d_staircase(&rows) {
            greedy_2d(&rows, subset_size, &reference)
        } else {
            greedy_lazy(rows, subset_size, &reference)
        };
        picked
            .into_iter()
            .filter_map(|position| indices.get(position).copied())
            .collect()
    };
    selected.sort_unstable();
    Ok(selected)
}

fn validate_selection(
    points: &[Vec<f64>],
    subset_size: usize,
    reference: &[f64],
    directions: &[Direction],
) -> Result<()> {
    let dim = directions.len();
    if dim == 0 {
        return Err(Error::InvalidSpace(
            "hypervolume subset selection needs at least one objective direction".into(),
        ));
    }
    hypervolume::validate_reference(reference, directions, "hypervolume subset selection")?;
    if subset_size > points.len() {
        return Err(Error::InvalidSpace(format!(
            "hypervolume subset selection cannot pick {subset_size} of {} points",
            points.len()
        )));
    }
    Ok(())
}

fn contributing_flags(point_count: usize, contributing: &[(usize, Vec<f64>)]) -> Vec<bool> {
    let mut flags = vec![false; point_count];
    for (index, _) in contributing {
        if let Some(flag) = flags.get_mut(*index) {
            *flag = true;
        }
    }
    flags
}

fn unique_contributors(
    contributing: Vec<(usize, Vec<f64>)>,
) -> (Vec<(usize, Vec<f64>)>, Vec<usize>) {
    let mut unique: Vec<(usize, Vec<f64>)> = Vec::with_capacity(contributing.len());
    let mut duplicates = Vec::new();
    for (index, row) in contributing {
        match unique.last() {
            Some((_, previous)) if *previous == row => duplicates.push(index),
            _ => unique.push((index, row)),
        }
    }
    (unique, duplicates)
}

/// `true` if `rows` (unique, lexicographically sorted) are two-dimensional and
/// mutually non-dominated: the second objective strictly decreases.
fn is_2d_staircase(rows: &[Vec<f64>]) -> bool {
    rows.iter().all(|row| row.len() == 2)
        && rows
            .windows(2)
            .all(|pair| matches!(pair, [a, b] if b.get(1) < a.get(1)))
}

/// The first index of the largest value (`np.argmax`): later equal values
/// never displace an earlier one.
fn first_argmax<V: Volume>(values: &[V]) -> Option<usize> {
    let mut best: Option<(usize, V)> = None;
    for (index, &value) in values.iter().enumerate() {
        match best {
            Some((_, top)) if value.compare(top) != Ordering::Greater => {}
            _ => best = Some((index, value)),
        }
    }
    best.map(|(index, _)| index)
}

/// Optuna's `_solve_hssp_2d` on a 2-D staircase sorted by the first objective;
/// returns positions into `rows` in selection order.
///
/// Each candidate's exclusive region is one rectangle from the candidate to a
/// diagonal corner. Choosing a point clips the corner's first coordinate for
/// every candidate before it in the staircase and the second coordinate for
/// every candidate after it. `O(k·N)`.
pub(super) fn greedy_2d(rows: &[Vec<f64>], subset_size: usize, reference: &[f64]) -> Vec<usize> {
    greedy_2d_with::<f64>(rows, subset_size, reference)
}

fn greedy_2d_with<V: Volume>(
    rows: &[Vec<f64>],
    subset_size: usize,
    reference: &[f64],
) -> Vec<usize> {
    let (Some(&ref_x), Some(&ref_y)) = (reference.first(), reference.get(1)) else {
        return Vec::new();
    };
    // (position in `rows`, x, y, corner x, corner y)
    let mut alive: Vec<(usize, f64, f64, f64, f64)> = rows
        .iter()
        .enumerate()
        .filter_map(|(position, row)| Some((position, *row.first()?, *row.get(1)?, ref_x, ref_y)))
        .collect();
    let mut picked = Vec::with_capacity(subset_size);
    for _ in 0..subset_size {
        let contributions: Vec<V> = alive
            .iter()
            .map(|&(_, x, y, corner_x, corner_y)| V::span(corner_x, x) * V::span(corner_y, y))
            .collect();
        let Some(best) = first_argmax(&contributions) else {
            break;
        };
        let (position, chosen_x, chosen_y, _, _) = alive.remove(best);
        picked.push(position);
        for (offset, candidate) in alive.iter_mut().enumerate() {
            if offset < best {
                candidate.3 = candidate.3.min(chosen_x);
            } else {
                candidate.4 = candidate.4.min(chosen_y);
            }
        }
    }
    picked
}

/// Optuna's `_solve_hssp_on_unique_loss_vals` general path with
/// `_lazy_contribs_update`; returns positions into `rows` in selection order.
///
/// Correct for any finite rows that strictly beat `reference` — dominated rows
/// included — because every contribution it trusts is an exact hypervolume
/// difference.
pub(super) fn greedy_lazy(
    rows: Vec<Vec<f64>>,
    subset_size: usize,
    reference: &[f64],
) -> Vec<usize> {
    greedy_lazy_with::<f64>(rows, subset_size, reference)
}

fn greedy_lazy_with<V: Volume>(
    rows: Vec<Vec<f64>>,
    subset_size: usize,
    reference: &[f64],
) -> Vec<usize> {
    let mut contributions: Vec<V> = rows
        .iter()
        .map(|row| wfg::inclusive_hv::<V>(row, reference))
        .collect();
    let mut positions: Vec<usize> = (0..rows.len()).collect();
    let mut remaining = rows;
    let mut selected_rows: Vec<Vec<f64>> = Vec::with_capacity(subset_size);
    let mut picked = Vec::with_capacity(subset_size);
    let mut hv_selected = V::zero();
    for step in 0..subset_size {
        let Some(best) = first_argmax(&contributions) else {
            break;
        };
        hv_selected = hv_selected + contributions.remove(best);
        picked.push(positions.remove(best));
        selected_rows.push(remaining.remove(best));
        if step + 1 == subset_size {
            // The last pick needs no further contributions.
            break;
        }
        lazy_update(
            &mut contributions,
            &remaining,
            &selected_rows,
            reference,
            hv_selected,
        );
    }
    picked
}

/// Optuna's `_lazy_contribs_update`: tighten every candidate's upper bound,
/// then recompute exact contributions only where the bound can still win.
///
/// With `S` the selected set before the latest pick `t` and `T = S ∪ {t}`,
/// both the previous contribution `H(S ∪ {j}) − H(S)` and the pairwise
/// `H({t, j}) − H({t})` bound `H(T ∪ {j}) − H(T)` from above. A candidate
/// whose bound is already below an exact contribution cannot be the next
/// argmax and keeps its (stale) bound.
fn lazy_update<V: Volume>(
    contributions: &mut [V],
    candidates: &[Vec<f64>],
    selected: &[Vec<f64>],
    reference: &[f64],
    hv_selected: V,
) {
    if hv_selected.is_infinite() {
        contributions.fill(V::infinity());
        return;
    }
    let Some(latest) = selected.last() else {
        return;
    };
    let inclusive: Vec<V> = candidates
        .iter()
        .map(|row| wfg::inclusive_hv::<V>(row, reference))
        .collect();
    tighten_contribution_bounds(contributions, candidates, &inclusive, latest, reference);

    // Largest bound first; ties by position so the visiting order is stable.
    let mut order: Vec<usize> = (0..contributions.len()).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (contributions.get(a), contributions.get(b));
        match (x, y) {
            (Some(x), Some(y)) => y.compare(*x).then(a.cmp(&b)),
            _ => a.cmp(&b),
        }
    });
    let incremental = reference.len() <= 3;
    let mut max_contribution = V::zero();
    let mut with_candidate: Vec<Vec<f64>> = selected.to_vec();
    for index in order {
        let (Some(slot), Some(row), Some(&boxed)) = (
            contributions.get_mut(index),
            candidates.get(index),
            inclusive.get(index),
        ) else {
            continue;
        };
        if boxed.is_infinite() {
            *slot = V::infinity();
            max_contribution = V::infinity();
            continue;
        }
        if (*slot).compare(max_contribution) == Ordering::Less {
            continue;
        }
        *slot = candidate_contribution(
            incremental,
            row,
            boxed,
            &mut with_candidate,
            selected,
            reference,
            hv_selected,
        );
        if (*slot).compare(max_contribution) == Ordering::Greater {
            max_contribution = *slot;
        }
    }
}

/// Tightens each cached bound using its intersection with the most recent selection.
fn tighten_contribution_bounds<V: Volume>(
    contributions: &mut [V],
    candidates: &[Vec<f64>],
    inclusive: &[V],
    latest: &[f64],
    reference: &[f64],
) {
    let contribution_bounds = contributions.iter_mut().zip(candidates).zip(inclusive);
    for ((bound, row), boxed) in contribution_bounds {
        let pairwise = *boxed - wfg::inclusive_hv::<V>(&wfg::limit(row, latest), reference);
        if (*bound).compare(pairwise) == Ordering::Greater {
            *bound = pairwise;
        }
    }
}

/// Computes the exact contribution with the selected set's current volume.
fn candidate_contribution<V: Volume>(
    incremental: bool,
    row: &[f64],
    boxed: V,
    with_candidate: &mut Vec<Vec<f64>>,
    selected: &[Vec<f64>],
    reference: &[f64],
    hv_selected: V,
) -> V {
    if incremental {
        // H(T ∪ {j}) − H(T): cheap when the hypervolume is a sweep.
        with_candidate.push(row.to_vec());
        let hv_plus = wfg::hv_minimised::<V>(with_candidate, reference);
        with_candidate.pop();
        hv_plus - hv_selected
    } else {
        // H({j}) − H(T ∩ {j}): the intersection is T limited to j.
        let limited: Vec<Vec<f64>> = selected
            .iter()
            .map(|selected_row| wfg::limit(row, selected_row))
            .collect();
        boxed - wfg::hv_minimised::<V>(&limited, reference)
    }
}

#[cfg(test)]
mod tests {
    use super::tighten_contribution_bounds;

    #[test]
    fn tightens_a_cached_bound_by_subtracting_the_pairwise_overlap() {
        let candidates = [vec![2.0, 2.0]];
        let inclusive = [9.0];
        let mut contributions = [8.0];

        tighten_contribution_bounds(
            &mut contributions,
            &candidates,
            &inclusive,
            &[3.0, 3.0],
            &[5.0, 5.0],
        );

        assert_eq!(contributions[0].to_bits(), 5.0_f64.to_bits());
    }

    #[test]
    fn does_not_increase_a_cached_bound_below_the_pairwise_bound() {
        let candidates = [vec![2.0, 2.0]];
        let inclusive = [9.0];
        // An earlier cached contribution can be tighter than this independent
        // pairwise bound; tightening must never widen it.
        let mut contributions = [4.0];

        tighten_contribution_bounds(
            &mut contributions,
            &candidates,
            &inclusive,
            &[3.0, 3.0],
            &[5.0, 5.0],
        );

        assert_eq!(contributions[0].to_bits(), 4.0_f64.to_bits());
    }
}
