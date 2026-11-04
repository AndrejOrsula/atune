//! The MOTPE good/bad split: nondomination ranks over the feasible completed
//! observations, with HSSP choosing the boundary front's survivors. Only the
//! fronts the split needs are ranked.

use super::model::Obs;
use crate::direction::Direction;
use crate::error::Result;
use crate::pareto::Point;
use std::borrow::Borrow;

/// Splits a multi-objective observation set by nondomination rank, with HSSP
/// selecting the required observations from the boundary front.
pub(super) fn split_multi_objective<T: Borrow<Obs>>(
    observations: Vec<T>,
    n_good: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    let completed_indices: Vec<usize> = observations
        .iter()
        .enumerate()
        .filter(|(_, obs)| !Borrow::<Obs>::borrow(*obs).pending)
        .map(|(index, _)| index)
        .collect();
    if n_good == 0 {
        return Ok((Vec::new(), observations));
    }
    if n_good >= completed_indices.len() {
        let (good, bad): (Vec<_>, Vec<_>) = observations
            .into_iter()
            .partition(|obs| !obs.borrow().pending);
        return Ok((good, bad));
    }

    let feasible_indices: Vec<usize> = completed_indices
        .iter()
        .copied()
        .filter(|&index| {
            observations[index].borrow().violation == crate::pareto::ViolationRank::ZERO
        })
        .collect();
    let mut infeasible_indices: Vec<usize> = completed_indices
        .iter()
        .copied()
        .filter(|&index| {
            observations[index].borrow().violation > crate::pareto::ViolationRank::ZERO
        })
        .collect();
    infeasible_indices.sort_by(|&a, &b| {
        observations[a]
            .borrow()
            .violation
            .cmp(&observations[b].borrow().violation)
            .then(
                observations[a]
                    .borrow()
                    .number
                    .cmp(&observations[b].borrow().number),
            )
    });
    let n_feasible_good = n_good.min(feasible_indices.len());

    let dims = observations
        .first()
        .map_or(0, |obs| obs.borrow().losses.len());
    let mut selected = select_feasible(&observations, &feasible_indices, n_feasible_good, dims)?;

    let infeasible_to_take = n_good.saturating_sub(n_feasible_good);
    for index in infeasible_indices.into_iter().take(infeasible_to_take) {
        selected[index] = true;
    }

    let mut good = Vec::with_capacity(n_good);
    let mut bad = Vec::with_capacity(observations.len().saturating_sub(n_good));
    for (index, observation) in observations.into_iter().enumerate() {
        if selected.get(index).copied().unwrap_or(false) {
            good.push(observation);
        } else {
            bad.push(observation);
        }
    }
    Ok((good, bad))
}

/// Selects feasible observations by nondomination rank, resolving a partial
/// boundary front with HSSP in the same stable index order.
fn select_feasible<T: Borrow<Obs>>(
    observations: &[T],
    feasible_indices: &[usize],
    n_feasible_good: usize,
    dims: usize,
) -> Result<Vec<bool>> {
    let directions = vec![Direction::Minimize; dims];
    let points: Vec<Point<'_>> = feasible_indices
        .iter()
        .filter_map(|&index| observations.get(index))
        .map(|obs| Point::new_with_unconstrained(&obs.borrow().losses))
        .collect();
    let ranks = leading_ranks(&points, &directions, n_feasible_good);

    // Stable index order makes equal rank/front choices independent of how
    // the backing storage delivered completion updates.
    let mut indices: Vec<usize> = (0..feasible_indices.len()).collect();
    indices.sort_by_key(|&local_index| {
        let index = feasible_indices[local_index];
        (
            ranks.get(local_index).copied().unwrap_or(usize::MAX),
            observations[index].borrow().number,
        )
    });
    let mut selected = vec![false; observations.len()];
    let mut count = 0;
    let mut cursor = 0;
    while cursor < indices.len() && count < n_feasible_good {
        let rank = ranks[indices[cursor]];
        let end = indices[cursor..]
            .iter()
            .position(|&index| ranks[index] != rank)
            .map_or(indices.len(), |offset| cursor + offset);
        let front = &indices[cursor..end];
        let take = (n_feasible_good - count).min(front.len());
        if take == front.len() {
            for &local_index in front {
                selected[feasible_indices[local_index]] = true;
            }
            count += take;
        } else {
            let rows = front_losses(observations, feasible_indices, front);
            let reference = motpe_reference(&rows, dims);
            for index in crate::pareto::hssp(&rows, take, &reference, &directions)? {
                if let Some(&local_index) = front.get(index) {
                    selected[feasible_indices[local_index]] = true;
                }
            }
            count = n_feasible_good;
        }
        cursor = end;
    }
    Ok(selected)
}

/// Nondomination ranks of the leading fronts, peeled until they hold at least
/// `needed` points; every later point keeps `usize::MAX`, which the selection
/// never reaches.
///
/// Each covered point gets exactly its rank from
/// [`non_domination_ranks`](crate::pareto::non_domination_ranks), because
/// dominance is a strict partial order: a front is the minimal set of the
/// points still unranked, found by one pass that keeps a candidate front,
/// rejects a point some candidate dominates, and drops the candidates the
/// point dominates. A pass costs `O(M·R·F)` for `R` unranked points and a
/// candidate front of `F`, so a split that needs only the first few fronts no
/// longer pays the full `O(M·N²)` sort.
pub(super) fn leading_ranks(
    points: &[Point<'_>],
    directions: &[Direction],
    needed: usize,
) -> Vec<usize> {
    let mut ranks = vec![usize::MAX; points.len()];
    let mut remaining: Vec<usize> = (0..points.len()).collect();
    let mut ranked = 0;
    let mut rank = 0;
    while ranked < needed && !remaining.is_empty() {
        let mut front: Vec<usize> = Vec::new();
        for &candidate in &remaining {
            let dominates = |a: usize, b: usize| {
                crate::pareto::constrained_dominates(points[a], points[b], directions)
            };
            if front.iter().any(|&member| dominates(member, candidate)) {
                continue;
            }
            front.retain(|&member| !dominates(candidate, member));
            front.push(candidate);
        }
        for &index in &front {
            ranks[index] = rank;
        }
        remaining.retain(|&index| ranks[index] == usize::MAX);
        ranked += front.len();
        rank += 1;
    }
    ranks
}

/// Objective rows of a partial front in the same stable selection order.
fn front_losses<T: Borrow<Obs>>(
    observations: &[T],
    feasible_indices: &[usize],
    front: &[usize],
) -> Vec<Vec<f64>> {
    front
        .iter()
        .map(|&local_index| {
            observations[feasible_indices[local_index]]
                .borrow()
                .losses
                .clone()
        })
        .collect()
}

/// Optuna 5's reference point for a loss front: ten percent worse than its
/// componentwise worst value, with the original `EPS` handling at zero.
///
/// Losses are finite (`observe.rs` skips non-finite values), but a worst value
/// above `f64::MAX / 1.1` would scale to `inf`, which HSSP refuses, so
/// the scaled value is clamped to `f64::MAX`; every value whose margin does not
/// overflow keeps its exact earlier reference.
pub(super) fn motpe_reference(rows: &[Vec<f64>], dims: usize) -> Vec<f64> {
    let mut worst = vec![f64::NEG_INFINITY; dims];
    for row in rows {
        for (value, maximum) in row.iter().zip(&mut worst) {
            *maximum = maximum.max(*value);
        }
    }
    worst
        .into_iter()
        .map(|value| {
            if value == 0.0 {
                1e-12
            } else {
                (1.1 * value).max(0.9 * value).min(f64::MAX)
            }
        })
        .collect()
}
