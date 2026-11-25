//! Exact hypervolume for low-dimensional fronts.

use crate::direction::Direction;
use crate::error::{Error, Result};
use core::cmp;

/// The highest objective count [`hypervolume`] computes **exactly**.
///
/// Above this the function refuses rather than silently running an algorithm
/// whose cost explodes: exact hypervolume is `#P`-hard in the number of
/// objectives, and every general algorithm (HSO, WFG, FPRAS) is either
/// exponential in the dimension or approximate. Refusing is the honest answer
/// for a function whose contract says *exact*; the general-dimension WFG
/// algorithm is the separate entry point
/// [`hypervolume_wfg`](super::hypervolume_wfg), which a caller opts into
/// knowing its cost, rather than a silent change of this one's.
pub const MAX_EXACT_HYPERVOLUME_DIM: usize = 3;

/// The **hypervolume indicator**: the volume of objective space that `points`
/// dominate, bounded by `reference`.
///
/// The standard scalar quality measure for a Pareto front — it rewards a front
/// for being both close to the true front (convergence) and spread along it
/// (diversity), which no single-objective summary of a multi-objective study
/// can do. Larger is always better, whatever the directions are.
///
/// Arithmetic near the exponent limits uses scaled volumes with `f64`
/// precision, so intermediate overflow or underflow need not destroy a
/// representable result. The final result is `+∞` if it exceeds `f64`'s range,
/// or zero if it is too small to represent.
///
/// # The reference point
///
/// The hypervolume is only defined relative to a point that every solution is
/// better than in **every** objective; it is the far corner of the box being
/// measured. A solution that ties or loses to the reference in any objective
/// contributes **zero** and is silently skipped — it is outside the measured
/// box, not an error.
///
/// [`nadir_point`] computes the usual choice (the componentwise worst observed
/// value). Note what that implies: the worst solution in each objective sits
/// *on* the reference and therefore contributes nothing, and a reference
/// recomputed as the study grows makes the numbers from different moments
/// incomparable. **A hypervolume history must be computed against one fixed
/// reference**, chosen once — for instance the nadir of the final population,
/// or a domain-knowledge bound such as "0 return, 1 second". That choice is the
/// caller's, which is why this function does not make it.
///
/// # Complexity, and the dimension limit
///
/// | Objectives | Algorithm | Cost |
/// |---|---|---|
/// | 1 | the single best value | `O(N)` |
/// | 2 | staircase sweep after a sort | `O(N log N)` |
/// | 3 | dimension sweep: slice along objective 3, 2-D sweep per slab | `O(N² log N)` |
/// | ≥ 4 | **refused** ([`MAX_EXACT_HYPERVOLUME_DIM`]) | — |
///
/// # Errors
///
/// [`Error::InvalidSpace`] if `directions` is empty, if it holds more than
/// [`MAX_EXACT_HYPERVOLUME_DIM`] objectives, if `reference` does not have one
/// entry per direction, or if `reference` carries a non-finite value (there is
/// no finite volume to report against an infinite corner). A **point** that is
/// malformed or non-finite is skipped rather than fatal, so one diverged trial
/// cannot make a whole report unanswerable.
///
/// ```
/// use atune_core::pareto::hypervolume;
/// use atune_core::study::Direction::Minimize;
///
/// // Three points of a minimisation front against the reference (4, 4).
/// let front = vec![vec![1.0, 3.0], vec![2.0, 2.0], vec![3.0, 1.0]];
/// let hv = hypervolume(&front, &[4.0, 4.0], &[Minimize, Minimize])?;
/// assert_eq!(hv, 6.0);
/// # Ok::<(), atune_core::Error>(())
/// ```
pub fn hypervolume(
    points: &[Vec<f64>],
    reference: &[f64],
    directions: &[Direction],
) -> Result<f64> {
    validate_hypervolume_input(reference, directions)?;
    let dim = directions.len();

    let (reference, minimised) = minimise(points, reference, directions);
    if minimised.is_empty() {
        return Ok(0.0);
    }

    Ok(compute_volume(&minimised, &reference, dim))
}

fn compute_volume(minimised: &[Vec<f64>], reference: &[f64], dim: usize) -> f64 {
    let ordinary: f64 = match dim {
        1 => hv_1d::<f64>(minimised, reference),
        2 => hv_2d::<f64>(minimised, reference),
        _ => hv_3d::<f64>(minimised, reference),
    };
    let rows = minimised.iter().map(Vec::as_slice);
    if !ordinary.is_finite() || super::arithmetic::needs_scaling(&rows, reference) {
        let scaled = match dim {
            1 => hv_1d::<super::arithmetic::Scaled>(minimised, reference),
            2 => hv_2d::<super::arithmetic::Scaled>(minimised, reference),
            _ => hv_3d::<super::arithmetic::Scaled>(minimised, reference),
        };
        super::arithmetic::Volume::to_f64(scaled)
    } else {
        ordinary
    }
}

fn validate_hypervolume_input(reference: &[f64], directions: &[Direction]) -> Result<()> {
    let dim = directions.len();
    if dim == 0 {
        return Err(Error::InvalidSpace(
            "hypervolume needs at least one objective direction".into(),
        ));
    }
    if dim > MAX_EXACT_HYPERVOLUME_DIM {
        return Err(Error::InvalidSpace(format!(
            "exact hypervolume is implemented for at most {MAX_EXACT_HYPERVOLUME_DIM} objectives, \
             not {dim}: beyond that every exact algorithm is exponential in the objective count, \
             so this refuses rather than quietly taking exponential time"
        )));
    }
    validate_reference(reference, directions, "hypervolume")
}

pub(super) fn validate_reference(
    reference: &[f64],
    directions: &[Direction],
    operation: &str,
) -> Result<()> {
    let dim = directions.len();
    if reference.len() != dim {
        return Err(Error::InvalidSpace(format!(
            "{operation} reference point has {} coordinates for {dim} objectives",
            reference.len()
        )));
    }
    if reference.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidSpace(format!(
            "{operation} reference point must be finite"
        )));
    }
    Ok(())
}

/// The **nadir point** of a set of objective vectors: the componentwise worst
/// value observed, in the study's own orientation.
///
/// The conventional default reference for [`hypervolume`]. Every well-formed
/// point then lies on or inside the box it spans — which is exactly why the
/// worst point in each objective contributes zero volume, and why a *moving*
/// nadir makes a hypervolume history incomparable across time. Use it to pick a
/// reference **once**, not per measurement.
///
/// Returns `None` when no point is well-formed (wrong arity, or a non-finite
/// coordinate — both are skipped) or `directions` is empty.
///
/// ```
/// use atune_core::pareto::nadir_point;
/// use atune_core::study::Direction::{Maximize, Minimize};
///
/// let points = vec![vec![1.0, 9.0], vec![4.0, 2.0]];
/// // Worst = largest for a minimised objective, smallest for a maximised one.
/// assert_eq!(nadir_point(&points, &[Minimize, Maximize]), Some(vec![4.0, 2.0]));
/// ```
#[must_use]
pub fn nadir_point(points: &[Vec<f64>], directions: &[Direction]) -> Option<Vec<f64>> {
    let dim = directions.len();
    if dim == 0 {
        return None;
    }
    let mut nadir: Option<Vec<f64>> = None;
    for point in points {
        if point.len() != dim || point.iter().any(|value| !value.is_finite()) {
            continue;
        }
        match nadir.as_mut() {
            None => nadir = Some(point.clone()),
            Some(worst) => {
                update_nadir(worst, point, directions);
            }
        }
    }
    nadir
}

fn update_nadir(nadir: &mut [f64], point: &[f64], directions: &[Direction]) {
    for ((slot, value), direction) in nadir.iter_mut().zip(point).zip(directions) {
        let is_worse = match direction {
            Direction::Minimize => *value > *slot,
            Direction::Maximize => *value < *slot,
        };
        if is_worse {
            *slot = *value;
        }
    }
}

/// Maps `reference` and every point that encloses volume into minimisation
/// form, so one implementation covers any mix of directions: a maximised
/// objective is negated on the way in.
///
/// Returns the minimised reference and, in input order, the minimised rows of
/// the points that have one coordinate per direction, are finite, and
/// **strictly** beat the reference in every objective — everything else
/// encloses no volume and is dropped. The second element pairs each kept row
/// with its index in `points`. The caller has already validated `reference`.
pub(super) fn minimise_indexed(
    points: &[Vec<f64>],
    reference: &[f64],
    directions: &[Direction],
) -> (Vec<f64>, Vec<(usize, Vec<f64>)>) {
    let dim = directions.len();
    let reference: Vec<f64> = reference
        .iter()
        .zip(directions)
        .map(|(value, direction)| to_min(*value, *direction))
        .collect();
    let mut minimised: Vec<(usize, Vec<f64>)> = Vec::new();
    for (index, point) in points.iter().enumerate() {
        if point.len() != dim {
            continue;
        }
        let row: Vec<f64> = point
            .iter()
            .zip(directions)
            .map(|(value, direction)| to_min(*value, *direction))
            .collect();
        // Non-finite objectives, and anything that does not strictly beat the
        // reference in every objective, enclose no volume.
        if row.iter().any(|value| !value.is_finite()) {
            continue;
        }
        if row
            .iter()
            .zip(&reference)
            .any(|(value, bound)| value >= bound)
        {
            continue;
        }
        minimised.push((index, row));
    }
    (reference, minimised)
}

/// [`minimise_indexed`] without the indices.
pub(super) fn minimise(
    points: &[Vec<f64>],
    reference: &[f64],
    directions: &[Direction],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let (reference, rows) = minimise_indexed(points, reference, directions);
    (reference, rows.into_iter().map(|(_, row)| row).collect())
}

/// Maps one objective value into minimisation form.
fn to_min(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Minimize => value,
        Direction::Maximize => -value,
    }
}

/// One objective: the span from the best value to the reference.
pub(super) fn hv_1d<V: super::arithmetic::Volume>(points: &[Vec<f64>], reference: &[f64]) -> V {
    let Some(&bound) = reference.first() else {
        return V::zero();
    };
    let best = points
        .iter()
        .filter_map(|point| point.first().copied())
        .fold(f64::INFINITY, f64::min);
    if best >= bound {
        return V::zero();
    }
    V::span(bound, best)
}

/// Two objectives: sort by the first, then walk the staircase, adding one
/// rectangle per point that improves on the running best second coordinate.
///
/// `O(N log N)`. Dominated points never improve the running best and so add
/// nothing, which is why no separate filtering pass is needed.
pub(super) fn hv_2d<V: super::arithmetic::Volume>(points: &[Vec<f64>], reference: &[f64]) -> V {
    let (Some(&ref_x), Some(&ref_y)) = (reference.first(), reference.get(1)) else {
        return V::zero();
    };
    let mut sorted: Vec<(f64, f64)> = points
        .iter()
        .filter_map(|point| Some((*point.first()?, *point.get(1)?)))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut area = V::zero();
    let mut ceiling = ref_y;
    for (x, y) in sorted {
        if y < ceiling {
            area = area + V::span(ref_x, x) * V::span(ceiling, y);
            ceiling = y;
        }
    }
    area
}

/// Three objectives: the classical dimension sweep.
///
/// Sort by the third objective; between consecutive levels `z_k` and `z_{k+1}`
/// the dominated region is a prism whose cross-section is the 2-D hypervolume of
/// every point with `z ≤ z_k`. Summing `area × thickness` over the slabs is
/// exact. `O(N² log N)` — one 2-D sweep per slab.
pub(super) fn hv_3d<V: super::arithmetic::Volume>(points: &[Vec<f64>], reference: &[f64]) -> V {
    let Some(&ref_z) = reference.get(2) else {
        return V::zero();
    };
    let mut sorted: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
    sorted.sort_by(|a, b| match (a.get(2), b.get(2)) {
        (Some(x), Some(y)) => x.total_cmp(y),
        _ => cmp::Ordering::Equal,
    });

    let mut total = V::zero();
    for (index, point) in sorted.iter().enumerate() {
        let Some(&z) = point.get(2) else {
            continue;
        };
        let z_next = sorted
            .get(index + 1)
            .and_then(|next| next.get(2).copied())
            .unwrap_or(ref_z);
        if z_next <= z {
            continue;
        }
        let slab: Vec<Vec<f64>> = sorted
            .get(..=index)
            .unwrap_or_default()
            .iter()
            .filter_map(|p| Some(vec![*p.first()?, *p.get(1)?]))
            .collect();
        total = total + hv_2d::<V>(&slab, reference) * V::span(z_next, z);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::{hypervolume, nadir_point};
    use crate::study::Direction::{Maximize, Minimize};

    #[test]
    fn hypervolume_scaled_one_objective_preserves_the_smallest_subnormal() {
        let reference = f64::from_bits(1);
        assert_eq!(
            hypervolume(&[vec![0.0]], &[reference], &[Minimize])
                .unwrap()
                .to_bits(),
            reference.to_bits()
        );
    }

    #[test]
    fn hypervolume_scaled_three_objectives_preserves_a_representable_product() {
        let points = [vec![0.0, 0.0, 0.0]];
        let reference = [1.0e-200, 1.0e-200, 1.0e308];
        let expected = 1.0e-92;
        let actual = hypervolume(&points, &reference, &[Minimize; 3]).unwrap();
        assert!(
            (actual / expected - 1.0).abs() < 1.0e-12,
            "scaled box volume should remain 1e-92, got {actual}"
        );
    }

    #[test]
    fn hypervolume_nadir_tracks_the_worst_value_for_each_direction() {
        let points = [vec![1.0, 9.0], vec![4.0, 2.0], vec![3.0, 5.0]];
        assert_eq!(
            nadir_point(&points, &[Minimize, Minimize]),
            Some(vec![4.0, 9.0])
        );
        assert_eq!(
            nadir_point(&points, &[Maximize, Maximize]),
            Some(vec![1.0, 2.0])
        );
    }

    #[test]
    fn hypervolume_nadir_keeps_the_first_signed_zero_on_a_tie() {
        let minimize = [vec![-0.0], vec![0.0]];
        let maximize = [vec![0.0], vec![-0.0]];

        assert_eq!(
            nadir_point(&minimize, &[Minimize]).unwrap()[0].to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            nadir_point(&maximize, &[Maximize]).unwrap()[0].to_bits(),
            0.0_f64.to_bits()
        );
    }
}
