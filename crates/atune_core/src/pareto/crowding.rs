//! Crowding distance — NSGA-II's diversity term.

use crate::pareto::Point;

/// The **crowding distance** of every member of one front (Deb et al. 2002).
///
/// The diversity half of NSGA-II's crowded-comparison operator: within a front
/// nothing dominates anything, so the tie is broken by *isolation* — a solution
/// in a sparsely populated region of objective space is preferred, which is what
/// stops the population collapsing onto one part of the front.
///
/// For each objective the front is sorted by that objective; the two extreme
/// solutions are given an **infinite** distance so the front's boundaries are
/// never truncated away, and every interior solution accumulates the gap between
/// its two neighbours, **normalised by that objective's range across the
/// front**:
///
/// ```text
/// d(i) += (f_m(i+1) − f_m(i−1)) / (f_m(max) − f_m(min))
/// ```
///
/// The normalisation is not cosmetic: without it an objective measured in
/// millions (an env-step count) would drown one measured in units (a normalised
/// return), and the "diversity" term would only ever see the large one.
///
/// # Arguments
///
/// `front` holds indices into `points`; the returned distances are aligned with
/// `front`, not with `points`. `n_objectives` is passed explicitly rather than
/// inferred, so a caller stays in control when a point is malformed.
///
/// # Degenerate cases, all deliberate
///
/// | Case | Answer |
/// |---|---|
/// | an empty front | an empty vector |
/// | a front of **1 or 2** | every member is a boundary in every objective → all `∞` |
/// | an objective with **zero range** across the front | contributes `0` to everyone (there is no spread to measure, and dividing by zero would poison every distance with `NaN`/`∞`) |
/// | a non-finite range (an `±∞` objective) | the same: that objective is skipped |
/// | a missing objective column on some point | treated as `NaN`, which makes the range non-finite, so that objective is skipped |
///
/// Note that a front of two returns `[∞, ∞]` rather than something ordered:
/// with only two points there is no interior, and NSGA-II's truncation step
/// falls back to the deterministic index tie-break. Crowding distance is
/// **direction-agnostic** — it measures spread, not quality — so no
/// [`Direction`](crate::study::Direction) is needed.
///
/// ```
/// use atune_core::pareto::{Point, crowding_distance};
///
/// // Three points on a line in one objective: the middle one is interior.
/// let a = [0.0];
/// let b = [1.0];
/// let c = [4.0];
/// let points = [
///     Point::new_with_unconstrained(&a),
///     Point::new_with_unconstrained(&b),
///     Point::new_with_unconstrained(&c),
/// ];
/// let d = crowding_distance(&points, &[0, 1, 2], 1);
/// assert_eq!(d[0], f64::INFINITY);
/// assert_eq!(d[2], f64::INFINITY);
/// assert_eq!(d[1], (4.0 - 0.0) / (4.0 - 0.0)); // neighbours 0 and 4, range 4
/// ```
#[must_use]
pub fn crowding_distance(points: &[Point<'_>], front: &[usize], n_objectives: usize) -> Vec<f64> {
    let size = front.len();
    if size == 0 {
        return Vec::new();
    }
    // A front of one or two is all boundary: every member is both the minimum
    // and the maximum (or the two extremes) of every objective.
    if size <= 2 {
        return vec![f64::INFINITY; size];
    }

    // `position` indexes `front`; `value(position, objective)` reads through it.
    let value = |position: usize, objective: usize| -> f64 {
        front
            .get(position)
            .and_then(|index| points.get(*index))
            .and_then(|point| point.values.get(objective))
            .copied()
            .unwrap_or(f64::NAN)
    };

    let mut distance = vec![0.0_f64; size];
    for objective in 0..n_objectives {
        add_objective_crowding(&mut distance, size, objective, &value, front);
    }
    distance
}

fn add_objective_crowding(
    distance: &mut [f64],
    size: usize,
    objective: usize,
    value: &impl Fn(usize, usize) -> f64,
    front: &[usize],
) {
    // Order the front by this objective. `total_cmp` is a total order (so a
    // `NaN` sorts predictably, last) and the index tie-break keeps equal
    // values in a stable, input-independent order.
    let mut order: Vec<usize> = (0..size).collect();
    order.sort_by(|a, b| {
        value(*a, objective)
            .total_cmp(&value(*b, objective))
            .then_with(|| front.get(*a).cmp(&front.get(*b)))
    });
    let (Some(&first), Some(&last)) = (order.first(), order.last()) else {
        return;
    };
    let range = value(last, objective) - value(first, objective);
    if !range.is_finite() || range <= 0.0 {
        // Nothing to normalise by: this objective is constant across the
        // front (or malformed), so it carries no diversity information.
        return;
    }
    if let Some(slot) = distance.get_mut(first) {
        *slot = f64::INFINITY;
    }
    if let Some(slot) = distance.get_mut(last) {
        *slot = f64::INFINITY;
    }
    for rank in 1..size.saturating_sub(1) {
        let (Some(&here), Some(&before), Some(&after)) = (
            order.get(rank),
            order.get(rank.saturating_sub(1)),
            order.get(rank + 1),
        ) else {
            continue;
        };
        let gap = (value(after, objective) - value(before, objective)) / range;
        if gap.is_finite()
            && let Some(slot) = distance.get_mut(here)
        {
            *slot += gap;
        }
    }
}
