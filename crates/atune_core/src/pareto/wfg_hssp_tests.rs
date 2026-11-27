//! Fixed expected values and brute-force cross-checks for [`hypervolume_wfg`] and [`hssp`].
//!
//! The references are independent of the code under test: hand-computed
//! volumes, voxel counts on integer grids, the inclusion–exclusion formula
//! `H(S) = Σ_{∅≠T⊆S} (−1)^{|T|+1} ∏ (r − max T)` over every subset, a naive
//! greedy that scores each candidate with that formula, and the optimal subset
//! found by enumerating every combination. Random fronts come from a fixed
//! `SplitMix64` stream, so every case is reproducible.

#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "tests convert small counters"
)]
#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::{MAX_EXACT_HYPERVOLUME_DIM, hssp, wfg};
use crate::error::Error;
use crate::study::Direction::{self, Maximize, Minimize};
use core::cmp;

// =========================================================================
// Deterministic generation and brute-force references
// =========================================================================

/// `SplitMix64` (Steele, Lea, Flood 2014): a fixed, dependency-free stream.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform on `[0, 1)` with 53 random bits.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }
}

/// `n` points uniform in `[0, 1)^dim`: dominated points included.
fn random_cloud(rng: &mut SplitMix64, n: usize, dim: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|_| (0..dim).map(|_| rng.unit()).collect())
        .collect()
}

/// `n` mutually non-dominated points on the simplex `Σ x = 1`, every
/// coordinate in `(0, 1)`.
fn random_front(rng: &mut SplitMix64, n: usize, dim: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|_| {
            let raw: Vec<f64> = (0..dim).map(|_| 0.05 + rng.unit()).collect();
            let total: f64 = raw.iter().sum();
            raw.iter().map(|value| value / total).collect()
        })
        .collect()
}

/// Inclusion–exclusion over every non-empty subset of the points that strictly
/// beat `reference` (minimisation).
fn brute_hv(points: &[Vec<f64>], reference: &[f64]) -> f64 {
    let inside: Vec<&Vec<f64>> = points
        .iter()
        .filter(|p| p.iter().zip(reference).all(|(v, r)| v < r))
        .collect();
    assert!(inside.len() < 16, "brute force is exponential");
    let mut total = 0.0;
    for mask in 1_u32..(1 << inside.len()) {
        let mut corner = vec![f64::NEG_INFINITY; reference.len()];
        for (bit, point) in inside.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                for (c, v) in corner.iter_mut().zip(point.iter()) {
                    *c = c.max(*v);
                }
            }
        }
        let volume: f64 = corner.iter().zip(reference).map(|(c, r)| r - c).product();
        if mask.count_ones() % 2 == 1 {
            total += volume;
        } else {
            total -= volume;
        }
    }
    total
}

/// Number of unit cells `[c, c + 1)^dim` with integer `c < reference` that some
/// integer point weakly dominates: the hypervolume, by counting.
fn voxel_count(points: &[Vec<f64>], reference: usize, dim: usize) -> f64 {
    let cells = reference.pow(dim as u32);
    let mut count = 0_usize;
    for flat in 0..cells {
        let mut rest = flat;
        let cell: Vec<f64> = (0..dim)
            .map(|_| {
                let c = rest % reference;
                rest /= reference;
                c as f64
            })
            .collect();
        if points
            .iter()
            .any(|p| p.iter().zip(&cell).all(|(v, c)| v <= c))
        {
            count += 1;
        }
    }
    count as f64
}

fn assert_close(actual: f64, expected: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{context}: {actual} vs {expected}"
    );
}

/// Lexicographic order on finite rows, for the brute-force tie-break.
fn lex(a: &[f64], b: &[f64]) -> cmp::Ordering {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.partial_cmp(y).unwrap())
        .find(|order| order.is_ne())
        .unwrap_or(cmp::Ordering::Equal)
}

/// The naive greedy on unique, contributing minimisation points: each step
/// scores every candidate by brute-force inclusion–exclusion and takes the
/// largest gain, ties to the lexicographically smallest point. Returns the
/// sorted selection and whether every step's winner beat the runner-up by a
/// margin no rounding difference could close.
fn brute_greedy(points: &[Vec<f64>], k: usize, reference: &[f64]) -> (Vec<usize>, bool) {
    let mut candidates: Vec<usize> = (0..points.len()).collect();
    candidates.sort_by(|&a, &b| lex(&points[a], &points[b]).then(a.cmp(&b)));
    let mut chosen: Vec<usize> = Vec::new();
    let mut clear = true;
    for _ in 0..k {
        let base: Vec<Vec<f64>> = chosen.iter().map(|&i| points[i].clone()).collect();
        let base_hv = brute_hv(&base, reference);
        let mut gains: Vec<(usize, f64)> = Vec::new();
        for &candidate in &candidates {
            if chosen.contains(&candidate) {
                continue;
            }
            let mut with = base.clone();
            with.push(points[candidate].clone());
            gains.push((candidate, brute_hv(&with, reference) - base_hv));
        }
        let mut best = 0;
        for (slot, gain) in gains.iter().enumerate() {
            if gain.1 > gains[best].1 {
                best = slot;
            }
        }
        let top = gains[best].1;
        if gains
            .iter()
            .enumerate()
            .any(|(slot, gain)| slot != best && (top - gain.1).abs() < 1e-9)
        {
            clear = false;
        }
        chosen.push(gains[best].0);
    }
    chosen.sort_unstable();
    (chosen, clear)
}

/// The best hypervolume over every `k`-subset.
fn optimal_hv(points: &[Vec<f64>], k: usize, reference: &[f64]) -> f64 {
    let n = points.len();
    let mut best = 0.0_f64;
    for mask in 0_u32..(1 << n) {
        if mask.count_ones() as usize != k {
            continue;
        }
        let subset: Vec<Vec<f64>> = (0..n)
            .filter(|bit| mask & (1 << bit) != 0)
            .map(|i| points[i].clone())
            .collect();
        best = best.max(brute_hv(&subset, reference));
    }
    best
}

fn pick(points: &[Vec<f64>], indices: &[usize]) -> Vec<Vec<f64>> {
    indices.iter().map(|&i| points[i].clone()).collect()
}

// =========================================================================
// WFG hypervolume
// =========================================================================

/// Hand-computed volumes above three objectives.
///
/// The 4-D cross: four boxes `2 × 1 × 1 × 1` whose pairwise, triple and
/// quadruple intersections are all the unit cube at `(2, 2, 2, 2)`, so
/// inclusion–exclusion gives `4·2 − 6·1 + 4·1 − 1 = 5`.
#[test]
fn wfg_matches_hand_computed_volumes() {
    let dirs4 = [Minimize; 4];
    let cross = vec![
        vec![1.0, 2.0, 2.0, 2.0],
        vec![2.0, 1.0, 2.0, 2.0],
        vec![2.0, 2.0, 1.0, 2.0],
        vec![2.0, 2.0, 2.0, 1.0],
    ];
    assert_eq!(
        super::hypervolume_wfg(&cross, &[3.0; 4], &dirs4).unwrap(),
        5.0
    );

    // One point: its box, (4−1)(4−2)(4−3)(4−0.5) = 21.
    let one = vec![vec![1.0, 2.0, 3.0, 0.5]];
    assert_eq!(
        super::hypervolume_wfg(&one, &[4.0; 4], &dirs4).unwrap(),
        21.0
    );

    // Two points: 2·1·1·1 + 1·2·1·1 − 1·1·1·1 = 3, in five objectives.
    let two = vec![vec![1.0, 2.0, 2.0, 2.0, 2.0], vec![2.0, 1.0, 2.0, 2.0, 2.0]];
    assert_eq!(
        super::hypervolume_wfg(&two, &[3.0; 5], &[Minimize; 5]).unwrap(),
        3.0
    );

    // The cross plus its centre (1.5, 1.5, 1.5, 1.5), which no arm dominates:
    // the centre's box is 1.5⁴ = 5.0625, and each arm adds its disjoint sliver
    // outside it, (1.5 − 1) × 1 × 1 × 1 = 0.5, for 5.0625 + 4 × 0.5 = 7.0625.
    let mut with_centre = cross;
    with_centre.push(vec![1.5; 4]);
    assert_eq!(
        super::hypervolume_wfg(&with_centre, &[3.0; 4], &dirs4).unwrap(),
        7.0625
    );
}

/// The two 4-D boxes have volumes `4e-92` and `8e-92`; their intersection is
/// `2e-92`, so inclusion–exclusion gives `1e-91`. This independently derived
/// result catches both an overflowing `2e308` span and tiny intermediate
/// products.
#[test]
fn wfg_preserves_a_finite_extreme_exponent_union() {
    let points = vec![
        vec![1e-200, 2e-200, -1e308, 1.0],
        vec![2e-200, 1e-200, -1e308, 0.0],
    ];
    let reference = [3e-200, 3e-200, 1e308, 2.0];
    let expected = 1e-91;
    let actual = super::hypervolume_wfg(&points, &reference, &[Minimize; 4]).unwrap();
    assert!(
        (actual / expected - 1.0).abs() < 1e-12,
        "inclusion–exclusion gives 4e-92 + 8e-92 − 2e-92 = 1e-91: {actual}"
    );
}

/// Up to three objectives the new entry point *is* the existing function:
/// bit-for-bit equal on random clouds, and the same errors.
#[test]
fn wfg_delegates_bit_for_bit_up_to_three_objectives() {
    let mut rng = SplitMix64(11);
    for dim in 1..=MAX_EXACT_HYPERVOLUME_DIM {
        let dirs = vec![Minimize; dim];
        for n in 0..12 {
            let points = random_cloud(&mut rng, n, dim);
            let reference = vec![0.9; dim];
            assert_eq!(
                super::hypervolume_wfg(&points, &reference, &dirs).unwrap(),
                super::hypervolume(&points, &reference, &dirs).unwrap(),
                "dim {dim}, n {n}"
            );
        }
    }
    assert!(matches!(
        super::hypervolume_wfg(&[], &[], &[]),
        Err(Error::InvalidSpace(_))
    ));
}

/// The WFG kernel against inclusion–exclusion on seeded clouds (dominated
/// points included) and fronts, in 2–5 objectives — including 2 and 3, where
/// the public function delegates, so the kernel itself is checked there too.
#[test]
fn wfg_matches_inclusion_exclusion_in_two_to_five_objectives() {
    let mut rng = SplitMix64(2012);
    for dim in 2..=5 {
        let dirs = vec![Minimize; dim];
        for case in 0..40 {
            let n = 1 + (case % 10);
            let points = if case % 2 == 0 {
                random_cloud(&mut rng, n, dim)
            } else {
                random_front(&mut rng, n, dim)
            };
            let reference = vec![1.0; dim];
            let expected = brute_hv(&points, &reference);
            assert_close(
                wfg::wfg(points.clone(), &reference),
                expected,
                &format!("kernel dim {dim} case {case}"),
            );
            assert_close(
                super::hypervolume_wfg(&points, &reference, &dirs).unwrap(),
                expected,
                &format!("public dim {dim} case {case}"),
            );
        }
    }
}

/// Integer points against an integer reference: every partial volume is an
/// exactly representable integer, so WFG must equal the voxel count exactly.
#[test]
fn wfg_counts_grid_voxels_exactly_in_four_and_five_objectives() {
    let mut rng = SplitMix64(7);
    for dim in 4..=5 {
        let dirs = vec![Minimize; dim];
        for n in 1..=12 {
            let points: Vec<Vec<f64>> = (0..n)
                .map(|_| (0..dim).map(|_| rng.below(5) as f64).collect())
                .collect();
            assert_eq!(
                super::hypervolume_wfg(&points, &vec![5.0; dim], &dirs).unwrap(),
                voxel_count(&points, 5, dim),
                "dim {dim}, n {n}: {points:?}"
            );
        }
    }
}

/// A maximised objective is negated: maximising `−x` measures what minimising
/// `x` does, against the negated reference.
#[test]
fn wfg_respects_directions() {
    let mut rng = SplitMix64(99);
    let points = random_cloud(&mut rng, 8, 4);
    let min = super::hypervolume_wfg(&points, &[1.0; 4], &[Minimize; 4]).unwrap();
    let flipped: Vec<Vec<f64>> = points
        .iter()
        .map(|p| vec![p[0], -p[1], p[2], -p[3]])
        .collect();
    let mixed = super::hypervolume_wfg(
        &flipped,
        &[1.0, -1.0, 1.0, -1.0],
        &[Minimize, Maximize, Minimize, Maximize],
    )
    .unwrap();
    assert_eq!(min, mixed);
}

/// Empty input, duplicates, points that do not beat the reference, malformed
/// points, input order, and the reference errors.
#[test]
fn wfg_edge_cases_are_documented_behaviour() {
    let dirs = [Minimize; 4];
    let reference = [3.0; 4];
    assert_eq!(super::hypervolume_wfg(&[], &reference, &dirs).unwrap(), 0.0);

    let cross = vec![
        vec![1.0, 2.0, 2.0, 2.0],
        vec![2.0, 1.0, 2.0, 2.0],
        vec![2.0, 2.0, 1.0, 2.0],
        vec![2.0, 2.0, 2.0, 1.0],
    ];
    // Duplicates (including a signed zero twin) and a dominated point add
    // nothing.
    let mut noisy = cross.clone();
    noisy.extend(cross.iter().cloned());
    noisy.push(vec![2.5; 4]);
    assert_eq!(
        super::hypervolume_wfg(&noisy, &reference, &dirs).unwrap(),
        5.0
    );
    let zeros = vec![vec![0.0, 2.0, 2.0, 2.0], vec![-0.0, 2.0, 2.0, 2.0]];
    assert_eq!(
        super::hypervolume_wfg(&zeros, &reference, &dirs).unwrap(),
        3.0
    );

    // A tie with the reference, a loss to it, a NaN, an infinity and the wrong
    // arity are all skipped.
    let mut rubbish = cross.clone();
    rubbish.push(vec![0.0, 0.0, 0.0, 3.0]);
    rubbish.push(vec![0.0, 0.0, 0.0, 4.0]);
    rubbish.push(vec![f64::NAN, 0.0, 0.0, 0.0]);
    rubbish.push(vec![f64::NEG_INFINITY, 0.0, 0.0, 0.0]);
    rubbish.push(vec![0.0, 0.0, 0.0]);
    assert_eq!(
        super::hypervolume_wfg(&rubbish, &reference, &dirs).unwrap(),
        5.0
    );
    assert_eq!(
        super::hypervolume_wfg(&[vec![4.0; 4]], &reference, &dirs).unwrap(),
        0.0
    );

    // Order does not matter.
    let mut rng = SplitMix64(5);
    let cloud = random_cloud(&mut rng, 10, 5);
    let mut reversed = cloud.clone();
    reversed.reverse();
    assert_eq!(
        super::hypervolume_wfg(&cloud, &[1.0; 5], &[Minimize; 5]).unwrap(),
        super::hypervolume_wfg(&reversed, &[1.0; 5], &[Minimize; 5]).unwrap()
    );

    assert!(matches!(
        super::hypervolume_wfg(&cross, &[3.0; 3], &dirs),
        Err(Error::InvalidSpace(_))
    ));
    assert!(matches!(
        super::hypervolume_wfg(&cross, &[3.0, 3.0, 3.0, f64::INFINITY], &dirs),
        Err(Error::InvalidSpace(_))
    ));
    assert!(matches!(
        super::hypervolume_wfg(&cross, &[3.0, 3.0, f64::NAN, 3.0], &dirs),
        Err(Error::InvalidSpace(_))
    ));
}

// =========================================================================
// Hypervolume subset selection
// =========================================================================

/// The 2-D staircase worked by hand: contributions 3, 4, 3 pick (2, 2); then
/// both corners add one unit and the tie goes to the lexicographically smaller
/// (1, 3).
#[test]
fn hssp_matches_the_hand_worked_staircase() {
    let dirs = [Minimize, Minimize];
    let front = vec![vec![3.0, 1.0], vec![2.0, 2.0], vec![1.0, 3.0]];
    let reference = [4.0, 4.0];
    assert_eq!(
        hssp(&front, 0, &reference, &dirs).unwrap(),
        Vec::<usize>::new()
    );
    assert_eq!(hssp(&front, 1, &reference, &dirs).unwrap(), vec![1]);
    assert_eq!(hssp(&front, 2, &reference, &dirs).unwrap(), vec![1, 2]);
    assert_eq!(hssp(&front, 3, &reference, &dirs).unwrap(), vec![0, 1, 2]);
}

/// The cross plus its centre in 3, 4 and 5 objectives (the incremental path at
/// 3, the decremental WFG path above). The centre's box `1.5^d` beats every
/// arm's `2`; each arm then adds `2 − 1.5 = 0.5`, before and after another arm
/// joins, so ties fall to the lexicographically smallest arm each time.
#[test]
fn hssp_matches_the_hand_worked_cross_with_centre() {
    for dim in 3..=5 {
        let dirs = vec![Minimize; dim];
        // Arm `j` is one unit better than 2 in objective `j`; listed from the
        // lexicographically largest arm to the smallest, centre in the middle.
        let mut points: Vec<Vec<f64>> = (0..dim)
            .rev()
            .map(|j| (0..dim).map(|i| if i == j { 1.0 } else { 2.0 }).collect())
            .collect();
        let centre = dim / 2;
        points.insert(centre, vec![1.5; dim]);
        let last = points.len() - 1; // arm 0, lexicographically smallest
        let reference = vec![3.0; dim];
        assert_eq!(hssp(&points, 1, &reference, &dirs).unwrap(), vec![centre]);
        let mut two = vec![centre, last];
        two.sort_unstable();
        assert_eq!(
            hssp(&points, 2, &reference, &dirs).unwrap(),
            two,
            "dim {dim}"
        );
        let mut three = vec![centre, last, last - 1];
        three.sort_unstable();
        assert_eq!(
            hssp(&points, 3, &reference, &dirs).unwrap(),
            three,
            "dim {dim}"
        );
    }
}

/// Against the naive brute-force greedy on seeded clouds and fronts in 2–5
/// objectives, for every subset size: the selected hypervolume always matches,
/// and the indices match whenever no step is a near-tie.
#[test]
fn hssp_matches_brute_force_greedy_in_two_to_five_objectives() {
    let mut rng = SplitMix64(188);
    let mut index_checks = 0;
    for dim in 2..=5 {
        let dirs = vec![Minimize; dim];
        for case in 0..16 {
            let n = 3 + (case % 6);
            let points = if case % 2 == 0 {
                random_cloud(&mut rng, n, dim)
            } else {
                random_front(&mut rng, n, dim)
            };
            let reference = vec![1.0; dim];
            for k in 1..n {
                let got = hssp(&points, k, &reference, &dirs).unwrap();
                let (expected, clear) = brute_greedy(&points, k, &reference);
                assert_close(
                    brute_hv(&pick(&points, &got), &reference),
                    brute_hv(&pick(&points, &expected), &reference),
                    &format!("dim {dim} case {case} k {k}"),
                );
                if clear {
                    assert_eq!(got, expected, "dim {dim} case {case} k {k}");
                    index_checks += 1;
                }
            }
        }
    }
    assert!(
        index_checks > 150,
        "too few unambiguous cases: {index_checks}"
    );
}

/// The greedy guarantee: never below `1 − 1/e` of the best subset, which is
/// found by enumerating every combination.
#[test]
fn hssp_is_within_one_minus_one_over_e_of_optimal() {
    let mut rng = SplitMix64(1729);
    let ratio = 1.0 - (-1.0_f64).exp();
    for dim in 2..=5 {
        let dirs = vec![Minimize; dim];
        for case in 0..6 {
            let points = random_front(&mut rng, 8, dim);
            let reference = vec![1.0; dim];
            for k in 1..8 {
                let got = hssp(&points, k, &reference, &dirs).unwrap();
                let greedy = brute_hv(&pick(&points, &got), &reference);
                let optimal = optimal_hv(&points, k, &reference);
                assert!(
                    greedy >= ratio * optimal - 1e-12,
                    "dim {dim} case {case} k {k}: {greedy} < (1 − 1/e)·{optimal}"
                );
            }
        }
    }
}

/// On a 2-D staircase the exact rectangle update and the general lazy greedy
/// pick the same points in the same order.
#[test]
fn hssp_2d_rectangle_update_agrees_with_the_lazy_greedy() {
    let mut rng = SplitMix64(42);
    for case in 0..30 {
        let mut rows = random_front(&mut rng, 3 + case % 10, 2);
        rows.sort_by(|a, b| lex(a, b));
        let reference = [1.0, 1.0];
        for k in 1..=rows.len() {
            assert_eq!(
                hssp::greedy_2d(&rows, k, &reference),
                hssp::greedy_lazy(rows.clone(), k, &reference),
                "case {case} k {k}"
            );
        }
    }
}

/// Optuna's unique-loss handling: duplicates collapse onto their first index
/// for the greedy step, and when fewer unique points than requested exist the
/// remaining slots go to duplicates in index order.
#[test]
fn hssp_collapses_duplicates_onto_their_first_occurrence() {
    let dirs = [Minimize, Minimize];
    let reference = [4.0, 4.0];
    let points = vec![
        vec![2.0, 2.0],
        vec![1.0, 3.0],
        vec![2.0, 2.0],
        vec![1.0, 3.0],
        vec![2.0, 2.0],
    ];
    // Two unique points: the greedy never wastes a slot on a twin.
    assert_eq!(hssp(&points, 1, &reference, &dirs).unwrap(), vec![0]);
    assert_eq!(hssp(&points, 2, &reference, &dirs).unwrap(), vec![0, 1]);
    // More slots than unique points: the first duplicates by index fill them.
    assert_eq!(hssp(&points, 3, &reference, &dirs).unwrap(), vec![0, 1, 2]);
    assert_eq!(
        hssp(&points, 4, &reference, &dirs).unwrap(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(
        hssp(&points, 5, &reference, &dirs).unwrap(),
        vec![0, 1, 2, 3, 4]
    );
}

/// Points that enclose no volume — outside the reference box, on its boundary,
/// non-finite, or malformed — are chosen only after every contributing point
/// and its duplicates, in index order.
#[test]
fn hssp_fills_with_non_contributing_points_last() {
    let dirs = [Minimize, Minimize];
    let reference = [4.0, 4.0];
    let points = vec![
        vec![5.0, 0.0],      // 0: beyond the reference in x
        vec![2.0, 2.0],      // 1
        vec![f64::NAN, 1.0], // 2
        vec![2.0, 2.0],      // 3: duplicate of 1
        vec![0.0, 4.0],      // 4: ties the reference in y
        vec![1.0],           // 5: wrong arity
    ];
    assert_eq!(hssp(&points, 1, &reference, &dirs).unwrap(), vec![1]);
    assert_eq!(hssp(&points, 2, &reference, &dirs).unwrap(), vec![1, 3]);
    assert_eq!(hssp(&points, 3, &reference, &dirs).unwrap(), vec![0, 1, 3]);
    assert_eq!(
        hssp(&points, 4, &reference, &dirs).unwrap(),
        vec![0, 1, 2, 3]
    );

    // Nothing contributes at all: pure index order.
    let outside = vec![vec![9.0, 9.0], vec![5.0, 5.0], vec![4.0, 0.0]];
    assert_eq!(hssp(&outside, 2, &reference, &dirs).unwrap(), vec![0, 1]);
}

/// Equal contributions go to the lexicographically smallest minimised vector,
/// wherever it sits in the input, so reordering distinct points never changes
/// which points (by value) are selected.
#[test]
fn hssp_breaks_ties_lexicographically_and_stably() {
    let dirs = [Minimize; 3];
    let reference = [4.0; 3];
    // Every permutation of (1, 2, 3) has the box 3·2·1 = 6.
    let permutations = [
        [3.0, 2.0, 1.0],
        [2.0, 3.0, 1.0],
        [3.0, 1.0, 2.0],
        [1.0, 3.0, 2.0],
        [2.0, 1.0, 3.0],
        [1.0, 2.0, 3.0],
    ];
    let n = permutations.len();
    // The selected points by value, sorted, so differing indices compare equal.
    let selected_values = |points: &[Vec<f64>], k: usize| -> Vec<Vec<f64>> {
        let mut values: Vec<Vec<f64>> = hssp(points, k, &reference, &dirs)
            .unwrap()
            .into_iter()
            .map(|i| points[i].clone())
            .collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        values
    };
    let canonical: Vec<Vec<f64>> = permutations.iter().map(|p| p.to_vec()).collect();
    let expected: Vec<Vec<Vec<f64>>> = (0..=n).map(|k| selected_values(&canonical, k)).collect();

    // Pinned by hand. After (1, 2, 3), the overlap 3·2·1 − ∏(4 − max) leaves
    // (1, 3, 2) adding 3, (2, 1, 3) adding 2, and the other three adding 4
    // each, so the three-way tie goes to the lexicographically smallest of
    // those, (2, 3, 1), not to any input position.
    assert_eq!(expected[1], vec![vec![1.0, 2.0, 3.0]]);
    assert_eq!(expected[2], vec![vec![1.0, 2.0, 3.0], vec![2.0, 3.0, 1.0]]);

    // Every rotation, forwards and reversed: twelve input orders that move each
    // tied point through several positions. A tie-break by input position would
    // pick (3, 1, 2) or (3, 2, 1) instead of (2, 3, 1) for some of these orders.
    for rotation in 0..n {
        for reversed in [false, true] {
            let mut points: Vec<Vec<f64>> = (0..n)
                .map(|i| permutations[(i + rotation) % n].to_vec())
                .collect();
            if reversed {
                points.reverse();
            }
            let smallest = points.iter().position(|p| p == &[1.0, 2.0, 3.0]).unwrap();
            assert_eq!(
                hssp(&points, 1, &reference, &dirs).unwrap(),
                vec![smallest],
                "rotation {rotation} reversed {reversed}"
            );
            for (k, want) in expected.iter().enumerate() {
                assert_eq!(
                    &selected_values(&points, k),
                    want,
                    "rotation {rotation} reversed {reversed} k {k}"
                );
            }
        }
    }
}

/// A maximised objective selects the same indices as its negated minimised
/// twin.
#[test]
fn hssp_respects_directions() {
    let mut rng = SplitMix64(3);
    for dim in 2..=4 {
        let points = random_front(&mut rng, 9, dim);
        let flipped: Vec<Vec<f64>> = points
            .iter()
            .map(|p| p.iter().map(|v| -v).collect())
            .collect();
        for k in 1..9 {
            assert_eq!(
                hssp(&points, k, &vec![1.0; dim], &vec![Minimize; dim]).unwrap(),
                hssp(&flipped, k, &vec![-1.0; dim], &vec![Maximize; dim]).unwrap(),
                "dim {dim} k {k}"
            );
        }
    }
}

/// Check both orientations for one extreme one-point comparison. Point 0 is
/// larger but lexicographically later, so a product tie cannot accidentally
/// pass.
fn assert_extreme_hssp_winner(points: &[Vec<f64>], context: &str) {
    let reference = [0.0; 3];
    let minimize = [Minimize; 3];
    assert_eq!(
        hssp(points, 1, &reference, &minimize).unwrap(),
        vec![0],
        "the larger one-point box must win with {context}"
    );

    let maximized: Vec<Vec<f64>> = points
        .iter()
        .map(|point| point.iter().map(|value| -*value).collect())
        .collect();
    assert_eq!(
        hssp(&maximized, 1, &[0.0; 3], &[Maximize; 3]).unwrap(),
        vec![0],
        "negated maximize form must preserve the winner with {context}"
    );
}

/// Both direct `f64` products overflow, though point 0's one-point volume is
/// five times larger. Its lexicographic position is later, so ties cannot pass.
#[test]
fn hssp_orders_one_point_volumes_when_products_overflow() {
    assert_extreme_hssp_winner(
        &[
            vec![-5e199, -1e200, -1e-200], // volume 5e199; direct product = +∞
            vec![-1e200, -1e199, -1e-200], // volume 1e199; direct product = +∞
        ],
        "overflowing products",
    );
}

/// Both direct `f64` products underflow to zero, though point 0's one-point
/// volume is twice as large. Its lexicographic position is later, so ties
/// cannot pass.
#[test]
fn hssp_orders_one_point_volumes_when_products_underflow() {
    assert_extreme_hssp_winner(
        &[
            vec![-2e-200, -5e-200, -1e-100], // volume 1e-499; direct product = 0
            vec![-5e-200, -1e-200, -1e-100], // volume 5e-500; direct product = 0
        ],
        "underflowing products",
    );
}

/// Empty input and the documented errors.
#[test]
fn hssp_refuses_malformed_requests() {
    let dirs: [Direction; 2] = [Minimize, Minimize];
    assert_eq!(
        hssp(&[], 0, &[1.0, 1.0], &dirs).unwrap(),
        Vec::<usize>::new()
    );
    let points = vec![vec![0.5, 0.5]];
    for (subset, reference, directions) in [
        (2, vec![1.0, 1.0], &dirs[..]),
        (1, vec![1.0, 1.0], &[][..]),
        (1, vec![1.0], &dirs[..]),
        (1, vec![1.0, f64::INFINITY], &dirs[..]),
        (1, vec![f64::NAN, 1.0], &dirs[..]),
    ] {
        assert!(matches!(
            hssp(&points, subset, &reference, directions),
            Err(Error::InvalidSpace(_))
        ));
    }
    assert!(matches!(
        hssp(&[], 1, &[1.0, 1.0], &dirs),
        Err(Error::InvalidSpace(_))
    ));
}

/// Empty direction lists are rejected for that reason before the reference
/// point is checked, even when the reference is empty too.
#[test]
fn hssp_reports_empty_directions_before_reference_mismatch() {
    assert!(matches!(
        hssp(&[], 0, &[], &[]),
        Err(Error::InvalidSpace(message))
            if message == "hypervolume subset selection needs at least one objective direction"
    ));
}
