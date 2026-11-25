//! Log expected hypervolume improvement — the opt-in multi-objective
//! acquisition.
//!
//! Follows Optuna's `LogEHVI` (`optuna/_gp/acqf.py`), which computes Eq. (1) of
//! Daulton et al. 2020, *Differentiable Expected Hypervolume Improvement for
//! Parallel Multi-Objective Bayesian Optimization*, in log space:
//!
//! 1. Everything is in a **maximization** frame of standardized objectives (a
//!    minimized objective is negated).
//! 2. The **reference point** is Optuna's `_get_reference_point`: with
//!    `loss = −Y`, `ref_loss = nextafter(max(1.1·worst, 0.9·worst), +∞)` per
//!    objective, so the reference sits just beyond the worst observed value.
//! 3. The region the reference bounds that no observed point dominates is
//!    partitioned into axis-aligned **boxes** `[l_k, u_k]`
//!    ([`NonDominatedBoxes`]). The hypervolume improvement of a point `y` is then
//!    `Σ_k Π_m clamp(y_m − l_km, 0, u_km − l_km)`.
//! 4. EHVI is a Monte-Carlo mean over `S` **fixed** posterior samples
//!    `y_s = μ + σ·ξ_s` (common random numbers across candidates, so the
//!    acquisition is a deterministic function of `x`), and `log EHVI` is a
//!    `logsumexp` over samples and boxes of `Σ_m ln clamp(·, ε, u − l)`, with
//!    Optuna's `ε = 1e-12` floor that keeps the logarithm finite.
//!
//! Two deviations from Optuna, both documented here: the box partition is a grid
//! decomposition merged along the first objective (one box per cell of the other
//! objectives — exact, but with `O(|P|^(M−1))` boxes rather than Lacour et al.'s
//! minimal set), and the base samples `ξ` are seeded pseudo-random normals
//! (`ChaCha8` and Box–Muller) rather than scrambled Sobol.
// Design provenance: the determinism contract — `docs/concepts/determinism.md`.

use super::linalg;
use atune_core::seed;
use rand::RngExt;
use std::f64::consts;
use std::{cmp, iter};

/// Optuna's `_EPS` floor on each box side, which keeps `ln` finite.
const EPS: f64 = 1e-12;

/// The number of Monte-Carlo base samples, Optuna's `_n_qmc_samples_ehvi`.
pub(crate) const EHVI_SAMPLES: usize = 128;

/// The largest box partition the acquisition evaluates; a larger front makes the
/// sampler fall back to the space-filling draw.
pub(crate) const MAX_BOXES: usize = 2048;

/// The named stream the base samples are drawn on.
const EHVI_STREAM: &str = "gp-ei-ehvi-base-samples";

/// A partition of the non-dominated region above a reference point into boxes,
/// in the maximization frame.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NonDominatedBoxes {
    /// The lower corner of each box.
    lower: Vec<Vec<f64>>,
    /// The side lengths `u − l` of each box (possibly `+∞`).
    intervals: Vec<Vec<f64>>,
}

/// Whether `a` weakly dominates `b` in the maximization frame and differs.
fn dominates_max(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(x, y)| x >= y) && a.iter().zip(b).any(|(x, y)| x > y)
}

impl NonDominatedBoxes {
    /// Partitions `{z ≥ reference} \ ⋃_p {z ≤ p}` for the observed `points`.
    ///
    /// Points not strictly above the reference in every objective contribute no
    /// volume and are dropped, as Optuna does. `None` when the partition would
    /// exceed [`MAX_BOXES`], or the shapes disagree.
    pub(crate) fn new(points: &[Vec<f64>], reference: &[f64]) -> Option<Self> {
        let m = reference.len();
        if m < 2 {
            return None;
        }
        let front = non_dominated_front(points, reference, m);
        let coords = coordinates(&front, reference, m);
        let count = box_count(&coords)?;
        if count > MAX_BOXES {
            return None;
        }
        let (lower, intervals) = boxes(&front, &coords, reference, m, count);
        Some(Self { lower, intervals })
    }

    /// The number of boxes.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lower.len()
    }

    /// The exact hypervolume improvement of one point `y`.
    #[cfg(test)]
    pub(crate) fn improvement(&self, y: &[f64]) -> f64 {
        self.lower
            .iter()
            .zip(&self.intervals)
            .map(|(l, w)| {
                y.iter()
                    .zip(l)
                    .zip(w)
                    .map(|((yi, li), wi)| (yi - li).clamp(0.0, *wi))
                    .product::<f64>()
            })
            .sum()
    }

    /// `ln((1/S)·Σ_s HVI_ε(y_s))` over the posterior samples `samples` (one row
    /// per sample), with each box side floored at [`EPS`] as Optuna's `logehvi`.
    pub(crate) fn log_ehvi(&self, samples: &[Vec<f64>]) -> f64 {
        let mut terms: Vec<f64> = Vec::with_capacity(samples.len() * self.lower.len());
        for y in samples {
            for (l, w) in self.lower.iter().zip(&self.intervals) {
                let log_volume: f64 = y
                    .iter()
                    .zip(l)
                    .zip(w)
                    .map(|((yi, li), wi)| (yi - li).clamp(EPS, wi.max(EPS)).ln())
                    .sum();
                terms.push(log_volume);
            }
        }
        let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max.is_finite() {
            return max;
        }
        let sum: f64 = terms.iter().map(|t| (t - max).exp()).sum();
        let count = linalg::count_as_f64(samples.len().max(1));
        max + sum.ln() - count.ln()
    }
}

fn non_dominated_front(points: &[Vec<f64>], reference: &[f64], m: usize) -> Vec<Vec<f64>> {
    let mut front: Vec<Vec<f64>> = points
        .iter()
        .filter(|p| p.len() == m && p.iter().zip(reference).all(|(v, r)| v > r))
        .cloned()
        .collect();
    front.sort_by(|a, b| {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| x.total_cmp(y))
            .find(|o| o.is_ne())
            .unwrap_or(cmp::Ordering::Equal)
    });
    front.dedup();
    front
        .iter()
        .filter(|p| !front.iter().any(|q| dominates_max(q, p)))
        .cloned()
        .collect()
}

fn coordinates(front: &[Vec<f64>], reference: &[f64], m: usize) -> Vec<Vec<f64>> {
    // Grid coordinates per objective: the reference and every front value.
    (0..m)
        .map(|obj| {
            let mut axis: Vec<f64> = iter::once(reference.get(obj).copied().unwrap_or(0.0))
                .chain(front.iter().filter_map(|p| p.get(obj).copied()))
                .collect();
            axis.sort_by(f64::total_cmp);
            axis.dedup();
            axis
        })
        .collect()
}

fn box_count(coords: &[Vec<f64>]) -> Option<usize> {
    coords
        .iter()
        .skip(1)
        .try_fold(1usize, |count, axis| count.checked_mul(axis.len()))
}

fn boxes(
    front: &[Vec<f64>],
    coords: &[Vec<f64>],
    reference: &[f64],
    m: usize,
    count: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut lower = Vec::with_capacity(count);
    let mut intervals = Vec::with_capacity(count);
    let mut index = vec![0usize; m];
    for _ in 0..count {
        // The cell of objectives 1..m: [coords[k], coords[k + 1]] (or +∞).
        let mut lo = vec![0.0; m];
        let mut hi = vec![f64::INFINITY; m];
        for obj in 1..m {
            let axis = coords.get(obj).map_or(&[][..], Vec::as_slice);
            let k = index.get(obj).copied().unwrap_or(0);
            if let Some(slot) = lo.get_mut(obj) {
                *slot = axis.get(k).copied().unwrap_or(f64::INFINITY);
            }
            if let Some(slot) = hi.get_mut(obj) {
                *slot = axis.get(k + 1).copied().unwrap_or(f64::INFINITY);
            }
        }
        // Along objective 0 the non-dominated cells of this column are
        // upward closed: they start above the best objective-0 value of the
        // points dominating the column's upper corner.
        let threshold = front
            .iter()
            .filter(|p| (1..m).all(|obj| p.get(obj) >= hi.get(obj)))
            .filter_map(|p| p.first().copied())
            .fold(f64::NEG_INFINITY, f64::max);
        if let Some(slot) = lo.first_mut() {
            *slot = threshold.max(reference.first().copied().unwrap_or(0.0));
        }
        intervals.push(hi.iter().zip(&lo).map(|(h, l)| h - l).collect());
        lower.push(lo);
        // Advance the mixed-radix counter over objectives 1..m.
        for obj in 1..m {
            let radix = coords.get(obj).map_or(1, Vec::len);
            if let Some(k) = index.get_mut(obj) {
                *k += 1;
                if *k < radix {
                    break;
                }
                *k = 0;
            }
        }
    }
    (lower, intervals)
}

/// Optuna's reference point in the maximization frame: with `loss = −Y`,
/// `ref_loss = nextafter(max(1.1·worst, 0.9·worst), +∞)`, returned as `−ref_loss`.
pub(crate) fn reference_point(points: &[Vec<f64>], n_objectives: usize) -> Vec<f64> {
    (0..n_objectives)
        .map(|obj| {
            let worst_loss = points
                .iter()
                .filter_map(|p| p.get(obj))
                .map(|v| -v)
                .fold(f64::NEG_INFINITY, f64::max);
            let worst_loss = if worst_loss.is_finite() {
                worst_loss
            } else {
                0.0
            };
            -(1.1 * worst_loss).max(0.9 * worst_loss).next_up()
        })
        .collect()
}

/// `S × M` fixed standard-normal base samples, seeded on the trial seed.
pub(crate) fn base_samples(seed: u64, n_objectives: usize) -> Vec<Vec<f64>> {
    let mut rng = seed::rng_from_seed(seed::seed_for_name(seed, EHVI_STREAM));
    (0..EHVI_SAMPLES)
        .map(|_| {
            (0..n_objectives)
                .map(|_| {
                    // Box–Muller; `1 − u` keeps the logarithm's argument in (0, 1].
                    let u1 = 1.0 - rng.random::<f64>();
                    let u2 = rng.random::<f64>();
                    (-2.0 * u1.ln()).sqrt() * (consts::TAU * u2).cos()
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::NonDominatedBoxes;
    use atune_core::pareto;
    use atune_core::study::Direction;

    /// The 2-D staircase worked by hand: front `(1,3), (2,2), (3,1)` above the
    /// origin has `|P| + 1 = 4` boxes, and `y = (2.5, 2.5)` improves the
    /// hypervolume by exactly `1.25`.
    #[test]
    fn two_objective_boxes_match_the_hand_computed_improvement() {
        let front = vec![vec![1.0, 3.0], vec![2.0, 2.0], vec![3.0, 1.0]];
        let boxes = NonDominatedBoxes::new(&front, &[0.0, 0.0]).unwrap();
        assert_eq!(boxes.len(), 4);
        assert!((boxes.improvement(&[2.5, 2.5]) - 1.25).abs() < 1e-15);
        assert_eq!(boxes.improvement(&[1.5, 1.5]), 0.0, "dominated point");
    }

    /// A single 3-D front point removes a 1 × 2 × 3 corner from a 2 × 3 × 4
    /// probe's volume, leaving exact improvement 24 − 6 = 18.
    #[test]
    fn three_objective_box_partition_matches_hand_computed_improvement() {
        let boxes = NonDominatedBoxes::new(&[vec![1.0, 2.0, 3.0]], &[0.0, 0.0, 0.0]).unwrap();

        assert_eq!(boxes.len(), 4);
        assert_eq!(boxes.improvement(&[2.0, 3.0, 4.0]), 18.0);
    }

    /// The mixed-radix grid visits every cell once, advancing the second
    /// objective before the third and retaining each cell's lower corner.
    #[test]
    fn three_objective_boxes_cover_the_mixed_radix_grid() {
        let boxes = NonDominatedBoxes::new(&[vec![1.0, 2.0, 3.0]], &[0.0, 0.0, 0.0]).unwrap();

        assert_eq!(
            boxes.lower,
            vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 2.0, 0.0],
                vec![0.0, 0.0, 3.0],
                vec![0.0, 2.0, 3.0],
            ]
        );
        assert_eq!(
            boxes.intervals,
            vec![
                vec![f64::INFINITY, 2.0, 3.0],
                vec![f64::INFINITY, f64::INFINITY, 3.0],
                vec![f64::INFINITY, 2.0, f64::INFINITY],
                vec![f64::INFINITY, f64::INFINITY, f64::INFINITY],
            ]
        );
    }

    /// A malformed point is ignored while a valid point still contributes to log EHVI.
    #[test]
    fn malformed_points_do_not_change_the_log_score() {
        let valid_front = [vec![2.0, 0.5]];
        let malformed_and_valid_front = [vec![1.0, 2.0, 3.0], vec![2.0, 0.5]];
        let sample = [vec![1.5, 2.5]];
        let valid_score = NonDominatedBoxes::new(&valid_front, &[0.0, 0.0])
            .unwrap()
            .log_ehvi(&sample);
        let mixed_score = NonDominatedBoxes::new(&malformed_and_valid_front, &[0.0, 0.0])
            .unwrap()
            .log_ehvi(&sample);

        // Only the box above y = 0.5 contributes 3.0; the other is EPS-floored.
        assert!((valid_score - 3.0_f64.ln()).abs() < 1e-12);
        assert_eq!(mixed_score, valid_score);
    }

    /// A reference-touching point leaves the log score unchanged; an interior point changes it.
    #[test]
    fn reference_boundary_points_do_not_change_the_log_score() {
        let boundary_sample = [vec![1.0, 0.0]];
        let empty_score = NonDominatedBoxes::new(&[], &[0.0, 0.0])
            .unwrap()
            .log_ehvi(&boundary_sample);
        let boundary_score = NonDominatedBoxes::new(&[vec![0.0, 2.0]], &[0.0, 0.0])
            .unwrap()
            .log_ehvi(&boundary_sample);
        let interior_front = NonDominatedBoxes::new(&[vec![0.5, 1.0]], &[0.0, 0.0]).unwrap();
        let interior_score = interior_front.log_ehvi(&[vec![1.0, 2.0]]);

        assert!((empty_score - 1e-12_f64.ln()).abs() < 1e-12);
        assert_eq!(boundary_score, empty_score);
        assert!((interior_score - 1.5_f64.ln()).abs() < 1e-12);
    }

    /// The staircase front produces its hand-computed log EHVI score.
    #[test]
    fn staircase_front_matches_the_log_score_golden() {
        let front = [vec![1.0, 3.0], vec![2.0, 2.0], vec![3.0, 1.0]];
        let boxes = NonDominatedBoxes::new(&front, &[0.0, 0.0]).unwrap();

        // The staircase contributes 1 + 2 + 1.5 = 4.5; the remaining box is EPS-floored.
        let score = boxes.log_ehvi(&[vec![4.0, 2.5]]);
        assert!((score - 4.5_f64.ln()).abs() < 1e-12);
    }

    /// The box partition's improvement equals `HV(P ∪ {y}) − HV(P)` from the
    /// exact `atune_core::pareto::hypervolume` (read-only) for 2 and 3
    /// objectives, on a deterministic set of probe points.
    #[test]
    fn improvement_matches_exact_hypervolume_difference() {
        let fronts: [(Vec<Vec<f64>>, Vec<f64>); 2] = [
            (
                vec![
                    vec![0.2, 0.9],
                    vec![0.5, 0.6],
                    vec![0.7, 0.4],
                    vec![0.9, 0.1],
                    vec![0.4, 0.5],
                ],
                vec![-0.1, -0.2],
            ),
            (
                vec![
                    vec![0.9, 0.2, 0.3],
                    vec![0.3, 0.8, 0.4],
                    vec![0.5, 0.5, 0.6],
                    vec![0.2, 0.3, 0.9],
                    vec![0.6, 0.6, 0.1],
                ],
                vec![0.0, 0.0, 0.0],
            ),
        ];
        for (front, reference) in fronts {
            let m = reference.len();
            let directions = vec![Direction::Maximize; m];
            let boxes = NonDominatedBoxes::new(&front, &reference).unwrap();
            let base = pareto::hypervolume(&front, &reference, &directions).unwrap();
            for probe in 0..40u32 {
                let t = f64::from(probe);
                let y: Vec<f64> = (0..m)
                    .map(|k| {
                        let phi = [0.754_877_666, 0.569_840_291, 0.438_289_098][k];
                        (0.3 + t * phi).fract() * 1.1
                    })
                    .collect();
                let mut extended = front.clone();
                extended.push(y.clone());
                let want = pareto::hypervolume(&extended, &reference, &directions).unwrap() - base;
                let got = boxes.improvement(&y);
                assert!(
                    (got - want).abs() < 1e-12,
                    "m={m} y={y:?}: boxes {got} vs exact {want}"
                );
            }
        }
    }

    /// With a single sample the log EHVI is the log of that sample's
    /// improvement (where it is not floored), and more improvement scores higher.
    #[test]
    fn log_ehvi_is_the_log_improvement_and_monotone() {
        let front = vec![vec![1.0, 3.0], vec![2.0, 2.0], vec![3.0, 1.0]];
        let boxes = NonDominatedBoxes::new(&front, &[0.0, 0.0]).unwrap();
        let lehvi = boxes.log_ehvi(&[vec![2.5, 2.5]]);
        // Two boxes contribute 0.5 and 0.75; the other two are floored at ε-scale.
        assert!((lehvi - 1.25_f64.ln()).abs() < 1e-9, "{lehvi}");
        assert!(boxes.log_ehvi(&[vec![3.0, 3.0]]) > lehvi);
        assert!(boxes.log_ehvi(&[vec![1.0, 1.0]]).is_finite());
    }

    /// The reference point is Optuna's, and the base samples are seeded.
    #[test]
    fn reference_and_base_samples_are_deterministic() {
        let points = vec![vec![1.0, -2.0], vec![-1.0, 0.5]];
        let reference = super::reference_point(&points, 2);
        // worst losses: 1.0 and 2.0 → max(1.1·w, 0.9·w) = 1.1·w, then nudged up.
        assert_eq!(reference[0], -(1.1_f64.next_up()));
        assert_eq!(reference[1], -(2.2_f64.next_up()));
        assert_eq!(super::base_samples(7, 2), super::base_samples(7, 2));
        assert_ne!(super::base_samples(7, 2), super::base_samples(8, 2));
        // Points on the other side: a negative worst loss uses 0.9·w.
        let reference = super::reference_point(&[vec![2.0, 3.0]], 2);
        assert_eq!(reference[0], -((0.9 * -2.0_f64).next_up()));
    }
}
