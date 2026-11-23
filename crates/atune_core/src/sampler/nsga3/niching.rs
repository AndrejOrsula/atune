//! The pure NSGA-III survival arithmetic: reference points, normalization,
//! association and niche-preserving selection.
//!
//! Kept free of any sampler or study state, like
//! [`variation`](crate::sampler::nsga2::variation) is for NSGA-II, so each step
//! can be pinned by a hand-worked example. The steps follow Deb & Jain (2014),
//! "An Evolutionary Many-Objective Optimization Algorithm Using Reference-Point-
//! Based Nondominated Sorting Approach, Part I", §IV, in the form Optuna's
//! `optuna/samplers/_nsgaiii/_elite_population_selection_strategy.py`
//! implements them; the one deliberate divergence is in [`normalize`].
//!
//! Every objective vector here is in **minimization form**: the caller negates
//! a maximized objective before handing it over, so "smaller is better" holds
//! on every axis (Optuna normalizes the raw values, which is only right for an
//! all-minimize study).

use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;

/// The off-axis weight of the achievement scalarizing function that picks the
/// extreme points — the `10^6` of Deb & Jain's preprint and Optuna's
/// `weights[weights == 0] = 1e6`.
const ASF_OFF_AXIS_WEIGHT: f64 = 1e6;

/// How many Das–Dennis points `divisions` splits of an `n_objectives`-simplex
/// produce: `C(n_objectives + divisions − 1, divisions)`.
///
/// `None` on overflow (an absurd configuration), which the caller treats as
/// "too many".
#[must_use]
pub(super) fn das_dennis_count(n_objectives: usize, divisions: usize) -> Option<usize> {
    if n_objectives == 0 {
        return Some(0);
    }
    // C(n + p − 1, p) built up as a running product, each step an exact
    // division: after step i the value is C(n − 1 + i, i).
    let mut count: usize = 1;
    for i in 1..=divisions {
        count = count.checked_mul(n_objectives - 1 + i)? / i;
    }
    Some(count)
}

/// The **Das–Dennis** structured reference points (Das & Dennis 1998): every
/// point of the unit simplex whose coordinates are multiples of
/// `1 / divisions`.
///
/// Ordered lexicographically by decreasing first coordinate, then second, and
/// so on — a fixed order, which matters only as the association tie-break.
/// Empty for zero objectives; a single point `[1.0]` for one objective;
/// `divisions == 0` (refused by the builder) yields no points.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "division counts are tiny integers, exactly representable"
)]
pub(super) fn das_dennis(n_objectives: usize, divisions: usize) -> Vec<Vec<f64>> {
    let mut points = Vec::with_capacity(das_dennis_count(n_objectives, divisions).unwrap_or(0));
    if n_objectives == 0 || divisions == 0 {
        return points;
    }
    let scale = divisions as f64;
    let mut counts = vec![0_usize; n_objectives];
    compositions(&mut counts, 0, divisions, &mut |parts| {
        points.push(parts.iter().map(|part| *part as f64 / scale).collect());
    });
    points
}

/// Visits every way of writing `remaining` as an ordered sum of
/// `parts.len() − position` non-negative integers, largest leading part first.
fn compositions(
    parts: &mut [usize],
    position: usize,
    remaining: usize,
    visit: &mut dyn FnMut(&[usize]),
) {
    let last = parts.len().saturating_sub(1);
    if position >= last {
        if let Some(slot) = parts.get_mut(last) {
            *slot = remaining;
        }
        visit(parts);
        return;
    }
    for part in (0..=remaining).rev() {
        if let Some(slot) = parts.get_mut(position) {
            *slot = part;
        }
        compositions(parts, position + 1, remaining - part, visit);
    }
}

/// The default reference points for `n_objectives`: Das–Dennis with
/// `divisions`, reduced one division at a time while the set would exceed
/// `cap` points (never below one division, which is the `n_objectives` axis
/// directions).
#[must_use]
pub(super) fn default_reference_points(
    n_objectives: usize,
    divisions: usize,
    cap: usize,
) -> Vec<Vec<f64>> {
    let mut divisions = divisions.max(1);
    while divisions > 1 && das_dennis_count(n_objectives, divisions).is_none_or(|n| n > cap) {
        divisions -= 1;
    }
    das_dennis(n_objectives, divisions)
}

/// Normalizes objective vectors in place (Deb & Jain 2014, §IV-C).
///
/// 1. Translate by the **ideal point** (the per-axis minimum), so every axis
///    starts at `0`.
/// 2. Find each axis's **extreme point**: the member minimizing the achievement
///    scalarizing function `max_m x_m·w_m` with `w` = `1` on that axis and
///    [`10^6`](ASF_OFF_AXIS_WEIGHT) elsewhere (first member on a tie, as
///    `numpy.argmin`).
/// 3. Solve for the hyperplane through the extreme points; its axis
///    **intercepts** `a_m` rescale axis `m` by `1/a_m`.
///
/// When the extreme points do not span a hyperplane (singular, which the paper
/// leaves open), Optuna falls back to the per-axis **maximum** as the intercept,
/// and so does this. The divergence: a hyperplane whose intercepts are not all
/// **positive** also takes that fallback — Optuna would rescale by a negative
/// intercept and flip an axis, which turns "close to the reference line" into
/// nonsense; the fallback is what later NSGA-III implementations (pymoo) adopt.
/// An axis whose maximum is `0` (every member tied) is left unscaled.
pub(super) fn normalize(objectives: &mut [Vec<f64>]) {
    let Some(first) = objectives.first() else {
        return;
    };
    let m = first.len();
    let axis_scales = overflow_axis_scales(objectives, m);
    let shared_scale = axis_scales.iter().copied().fold(1.0_f64, f64::min);
    scale_overflowing_axes(objectives, &axis_scales, shared_scale);
    translate_to_ideal(objectives, m);

    let extremes = extreme_points(objectives, &axis_scales, shared_scale, m);
    let (inverse, fallback_maxima) = inverse_intercepts(objectives, extremes, m);
    rescale_by_intercepts(objectives, &inverse, fallback_maxima.as_deref());
}

fn overflow_axis_scales(objectives: &[Vec<f64>], m: usize) -> Vec<f64> {
    // Preserve the existing arithmetic and its seeded outcomes for ordinary
    // objective ranges. A finite `value - ideal` can overflow only when a
    // negative ideal and a positive value span more than `f64::MAX`; in that
    // case scale only those axes. Adjusting the ASF weights by the same axis
    // scales preserves its original comparisons without shrinking unrelated
    // axes, and the scale leaves headroom for the off-axis multiplier.
    (0..m)
        .map(|axis| {
            let ideal = objectives
                .iter()
                .filter_map(|row| row.get(axis).copied())
                .fold(f64::INFINITY, f64::min);
            let range_overflows = ideal.is_finite()
                && ideal < 0.0
                && objectives
                    .iter()
                    .filter_map(|row| row.get(axis).copied())
                    .any(|value| value.is_finite() && value > 0.0 && !(value - ideal).is_finite());
            if range_overflows {
                0.25 / ASF_OFF_AXIS_WEIGHT
            } else {
                1.0
            }
        })
        .collect()
}

fn scale_overflowing_axes(objectives: &mut [Vec<f64>], axis_scales: &[f64], shared_scale: f64) {
    if shared_scale < 1.0 {
        for row in objectives.iter_mut() {
            for (axis, value) in row.iter_mut().enumerate() {
                if let Some(scale) = axis_scales.get(axis) {
                    *value *= scale;
                }
            }
        }
    }
}

fn translate_to_ideal(objectives: &mut [Vec<f64>], m: usize) {
    for axis in 0..m {
        let ideal = objectives
            .iter()
            .filter_map(|row| row.get(axis).copied())
            .fold(f64::INFINITY, f64::min);
        for row in objectives.iter_mut() {
            if let Some(value) = row.get_mut(axis) {
                *value -= ideal;
            }
        }
    }
}

fn extreme_points(
    objectives: &[Vec<f64>],
    axis_scales: &[f64],
    shared_scale: f64,
    m: usize,
) -> Vec<Vec<f64>> {
    (0..m)
        .map(|axis| {
            let asf = |row: &[f64]| -> f64 {
                row.iter()
                    .enumerate()
                    .map(|(k, value)| {
                        let axis_scale = axis_scales.get(k).copied().unwrap_or(1.0);
                        let original_weight = if k == axis { 1.0 } else { ASF_OFF_AXIS_WEIGHT };
                        let adjusted_weight = shared_scale / axis_scale * original_weight;
                        value * adjusted_weight
                    })
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            let mut best: Option<(f64, &[f64])> = None;
            let objective_rows = objectives.iter().map(Vec::as_slice);
            for row in objective_rows {
                let value = asf(row);
                if best.is_none_or(|(incumbent, _)| value < incumbent) {
                    best = Some((value, row));
                }
            }
            best.map_or_else(|| vec![0.0; m], |(_, row)| row.to_vec())
        })
        .collect()
}

fn inverse_intercepts(
    objectives: &[Vec<f64>],
    extremes: Vec<Vec<f64>>,
    m: usize,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let mut fallback_maxima = None;
    let inverse = solve(extremes, vec![1.0; m])
        .filter(|inverse| {
            inverse
                .iter()
                .all(|value| value.is_finite() && *value > 0.0)
        })
        .unwrap_or_else(|| {
            let maxima: Vec<f64> = (0..m)
                .map(|axis| {
                    objectives
                        .iter()
                        .filter_map(|row| row.get(axis).copied())
                        .fold(0.0_f64, f64::max)
                })
                .collect();
            let inverse: Vec<f64> = maxima
                .iter()
                .map(|max| if *max > 0.0 { 1.0 / max } else { 1.0 })
                .collect();
            fallback_maxima = Some(maxima);
            inverse
        });
    (inverse, fallback_maxima)
}

fn rescale_by_intercepts(
    objectives: &mut [Vec<f64>],
    inverse: &[f64],
    fallback_maxima: Option<&[f64]>,
) {
    for row in objectives.iter_mut() {
        let scaled_axes = row.iter_mut().zip(inverse).enumerate();
        for (axis, (value, scale)) in scaled_axes {
            if scale.is_finite() {
                *value *= scale;
            } else if let Some(max) = fallback_maxima
                .and_then(|maxima| maxima.get(axis))
                .filter(|max| **max > 0.0)
            {
                *value /= max;
            }
        }
    }
}

/// Solves the square system `a·x = b` by Gaussian elimination with partial
/// pivoting.
///
/// `None` when the matrix is (numerically) singular — a pivot no larger than
/// `n·ε` times the largest entry, the scale `numpy.linalg.matrix_rank` uses —
/// or any input or result is non-finite.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return None;
    }
    if !eliminate(&mut a, &mut b) {
        return None;
    }
    back_substitute(&a, &b)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "the objective count is far below 2^53"
)]
fn eliminate(a: &mut [Vec<f64>], b: &mut [f64]) -> bool {
    let n = b.len();
    let scale = a
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale == 0.0 {
        return false;
    }
    let tolerance = scale * n as f64 * f64::EPSILON;
    for col in 0..n {
        let pivot_row = (col..n).max_by(|&i, &j| {
            let left = a
                .get(i)
                .and_then(|row| row.get(col))
                .map_or(0.0, |v| v.abs());
            let right = a
                .get(j)
                .and_then(|row| row.get(col))
                .map_or(0.0, |v| v.abs());
            left.total_cmp(&right)
        });
        let Some(pivot_row) = pivot_row else {
            return false;
        };
        a.swap(col, pivot_row);
        b.swap(col, pivot_row);
        let Some(pivot_values) = a.get(col).cloned() else {
            return false;
        };
        let Some(&pivot) = pivot_values.get(col) else {
            return false;
        };
        if pivot.abs() <= tolerance {
            return false;
        }
        let Some(&pivot_rhs) = b.get(col) else {
            return false;
        };
        for row in (col + 1)..n {
            let Some(factor) = a
                .get(row)
                .and_then(|values| values.get(col))
                .map(|v| v / pivot)
            else {
                return false;
            };
            if let Some(target) = a.get_mut(row) {
                let pivot_row_updates = target.iter_mut().zip(&pivot_values).skip(col);
                for (value, above) in pivot_row_updates {
                    *value -= factor * above;
                }
            }
            if let Some(rhs) = b.get_mut(row) {
                *rhs -= factor * pivot_rhs;
            }
        }
    }
    true
}

fn back_substitute(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let coefficients = a.get(row)?;
        let tail: f64 = ((row + 1)..n)
            .map(|k| coefficients.get(k).copied().unwrap_or(0.0) * x.get(k).copied().unwrap_or(0.0))
            .sum();
        let value = (b.get(row)? - tail) / coefficients.get(row)?;
        *x.get_mut(row)? = value;
    }
    x.iter().all(|value| value.is_finite()).then_some(x)
}

/// Associates each (normalized) objective vector with its closest **reference
/// line** — the ray from the origin through a reference point — by
/// perpendicular Euclidean distance (Deb & Jain 2014, §IV-D).
///
/// Returns `(reference index, distance)` per row; a tie goes to the lower
/// reference index (as `numpy.argmin`). Every reference point must have a
/// non-zero norm, which the builder and [`das_dennis`] guarantee; an empty
/// reference set associates nothing (`usize::MAX`, `∞`).
#[must_use]
pub(super) fn associate(objectives: &[Vec<f64>], references: &[Vec<f64>]) -> Vec<(usize, f64)> {
    let norms: Vec<f64> = references
        .iter()
        .map(|reference| reference.iter().map(|w| w * w).sum())
        .collect();
    objectives
        .iter()
        .map(|row| {
            let mut best = (usize::MAX, f64::INFINITY);
            let reference_norms = references.iter().zip(&norms).enumerate();
            for (index, (reference, norm)) in reference_norms {
                let projection = row.iter().zip(reference).map(|(s, w)| s * w).sum::<f64>() / norm;
                let distance = row
                    .iter()
                    .zip(reference)
                    .map(|(s, w)| {
                        let residual = s - projection * w;
                        residual * residual
                    })
                    .sum::<f64>()
                    .sqrt();
                if distance < best.1 {
                    best = (index, distance);
                }
            }
            best
        })
        .collect()
}

/// **Niche-preserving selection** (Deb & Jain 2014, Algorithm 4): picks `room`
/// members of the splitting front.
///
/// `association` holds one `(reference, distance)` per row; rows `0..n_elite`
/// are the already-accepted members (`P_{t+1}` before the splitting front) and
/// rows `n_elite..` the splitting front. The niche count `ρ_j` of a reference
/// point starts as the number of accepted members associated with it. Then,
/// until `room` members are chosen:
///
/// 1. among the reference points that still have an associated front member,
///    take those with the smallest `ρ_j` and pick one uniformly at random;
/// 2. if `ρ_j = 0` add its front member **closest** to the reference line
///    (lower row on a tie), otherwise a uniformly random one of its members;
/// 3. increment `ρ_j`, and drop the reference point once it has no members.
///
/// Returns the chosen **row indices** (each `≥ n_elite`), in selection order.
/// The RNG stream is two-fold per pick: one `random_range` over the tied
/// reference points, and — only when `ρ_j > 0` — one over that point's members.
/// Candidate reference points are visited in ascending index (a `BTreeMap`), so
/// the stream is a pure function of the association.
#[must_use]
pub(super) fn niche_select(
    association: &[(usize, f64)],
    n_elite: usize,
    room: usize,
    rng: &mut ChaCha8Rng,
) -> Vec<usize> {
    let mut niche_count: BTreeMap<usize, usize> = BTreeMap::new();
    for (reference, _) in association.iter().take(n_elite) {
        *niche_count.entry(*reference).or_insert(0) += 1;
    }
    let mut candidates: BTreeMap<usize, Vec<(f64, usize)>> = BTreeMap::new();
    let non_elite_associations = association.iter().enumerate().skip(n_elite);
    for (row, (reference, distance)) in non_elite_associations {
        candidates
            .entry(*reference)
            .or_default()
            .push((*distance, row));
    }

    let mut chosen = Vec::with_capacity(room);
    while chosen.len() < room {
        let count_of = |reference: &usize| niche_count.get(reference).copied().unwrap_or(0);
        let Some(least) = candidates.keys().map(count_of).min() else {
            break;
        };
        let tied: Vec<usize> = candidates
            .keys()
            .copied()
            .filter(|reference| count_of(reference) == least)
            .collect();
        let Some(&reference) = tied.get(rng.random_range(0..tied.len())) else {
            break;
        };
        let Some(members) = candidates.get_mut(&reference) else {
            break;
        };
        let position = if least == 0 {
            members
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
                .map_or(0, |(position, _)| position)
        } else {
            rng.random_range(0..members.len())
        };
        if position < members.len() {
            let (_, row) = members.remove(position);
            chosen.push(row);
        }
        if members.is_empty() {
            candidates.remove(&reference);
        }
        *niche_count.entry(reference).or_insert(0) += 1;
    }
    chosen
}
