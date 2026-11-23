//! The pure differential-evolution operators, in the unit hypercube `[0, 1]^d`.
//!
//! These are the arithmetic core of [`Dehb`](super::Dehb), kept free of any
//! sampler or study state so they can be unit-tested on hand-computed
//! vectors. Every operator works on the
//! transform-layer **unit** representation of a configuration — a coordinate per
//! dimension in `[0, 1]` — so a single implementation covers every
//! [`Distribution`](crate::space::Distribution) kind (log, stepped, categorical,
//! boolean): the mapping back to the declared support is
//! [`Distribution::from_unit`](crate::space::Distribution::from_unit)'s job, done
//! once when the config is finally assigned.
//!
//! The DE strategy is the classic **rand/1/bin** (Storn & Price 1997): a mutant
//! is `x_r1 + F·(x_r2 − x_r3)` for three distinct random members, and binomial
//! crossover mixes that mutant with a target at rate `CR`, always taking at least
//! one mutant coordinate. A mutant coordinate can leave `[0, 1]`; a
//! [`BoundaryFix`] pulls it back so the result is always a valid unit vector.

use crate::sampler::genetic;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// How a mutant coordinate that has left `[0, 1]` is pulled back in.
///
/// Both keep the offspring inside the unit hypercube; they differ in *how* they
/// treat an overshoot, which changes the exploration behaviour at the edges of
/// the space.
/// This enum may gain variants; downstream matches must handle unknown variants.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BoundaryFix {
    /// Clamp to the nearer bound (`< 0 → 0`, `> 1 → 1`). The default: cheap,
    /// deterministic, and it never draws randomness, but it piles probability
    /// mass on the bounds.
    #[default]
    Clamp,
    /// Reflect across the violated bound (`−0.2 → 0.2`, `1.2 → 0.8`), folding
    /// across the bounds as often as the overshoot needs (`3.3 → 0.7`). Keeps
    /// the interior density smoother than [`Clamp`](BoundaryFix::Clamp) at the
    /// edges.
    Reflect,
}

impl BoundaryFix {
    /// Pulls a single coordinate back into `[0, 1]`.
    #[must_use]
    pub fn apply_one(self, x: f64) -> f64 {
        if (0.0..=1.0).contains(&x) {
            return x;
        }
        match self {
            Self::Clamp => x.clamp(0.0, 1.0),
            Self::Reflect => reflect_into_unit(x),
        }
    }

    /// Pulls every coordinate of `vector` back into `[0, 1]` in place.
    pub fn apply(self, vector: &mut [f64]) {
        for x in vector.iter_mut() {
            *x = self.apply_one(*x);
        }
    }
}

/// Reflects `x` into `[0, 1]` by folding across whichever bound it crossed, as
/// many times as the overshoot needs.
///
/// The reflect map on `[0, 1]` is even and periodic with period `2` (a triangle
/// wave), so an out-of-range input is folded in closed form rather than by
/// iteration: `|x| % 2` lands in `[0, 2)` and the upper half is reflected down
/// once. Every step is exact in binary floating point — `abs` only clears the
/// sign, `%` is the exact IEEE remainder (`fmod`), and `2 − r` for `r` in
/// `(1, 2)` is exact by Sterbenz's lemma — so the result is the exact
/// reflection of the input for every finite magnitude, and it is bit-identical
/// to the old pass-by-pass fold wherever that fold converged.
///
/// An in-range input is returned unchanged (including `-0.0`). A non-finite
/// input has nothing to reflect and maps to the midpoint — it can only arise
/// from a caller feeding a `NaN`/`inf` coordinate, which the DE arithmetic here
/// never produces from finite unit vectors.
fn reflect_into_unit(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.5;
    }
    if (0.0..=1.0).contains(&x) {
        return x;
    }
    let r = x.abs() % 2.0;
    if r > 1.0 { 2.0 - r } else { r }
}

/// The rand/1 mutation: `x_r1 + F·(x_r2 − x_r3)`, coordinate by coordinate.
///
/// The three donors must be distinct members of the population (the caller draws
/// them with [`sample_distinct`]); `f` is the scale factor `F` (around `0.5`).
/// The result may leave `[0, 1]` — a [`BoundaryFix`] repairs it afterwards.
///
/// Never panics: the three slices are the same length by construction (they come
/// from one fixed-dimension population), and the implementation zips rather than
/// indexes, so a mismatched call would yield the shortest common prefix instead
/// of aborting.
#[must_use]
pub fn mutation_rand1(r1: &[f64], r2: &[f64], r3: &[f64], f: f64) -> Vec<f64> {
    r1.iter()
        .zip(r2)
        .zip(r3)
        .map(|((&a, &b), &c)| f.mul_add(b - c, a))
        .collect()
}

/// Binomial crossover: mix `mutant` into `target` at rate `cr`, always keeping
/// at least one mutant coordinate.
///
/// For each dimension the offspring takes the mutant coordinate with probability
/// `cr`, else the target's. One dimension `j_rand`, chosen uniformly, is forced
/// to come from the mutant so crossover can never reproduce the target verbatim
/// (the standard rand/1/**bin** guarantee).
///
/// The RNG draw order is fixed and documented so a resumed study reproduces it:
/// first `j_rand` (`random_range(0..d)`), then **exactly one** `f64` in `[0, 1)`
/// per dimension for the per-coordinate coin flips — `d + 1` draws for a
/// `d`-dimensional target, whatever `cr` is and wherever `j_rand` falls.
///
/// The coin is therefore drawn even for the forced `j_rand` coordinate, where its
/// value cannot change the outcome. That costs one draw and buys the property the
/// paragraph above claims: the stream is a function of `d` alone, so it does not
/// depend on which coordinate `j_rand` picked. (Short-circuiting the coin — the
/// natural `k == j_rand || rng.random::<f64>() < cr` — consumed `d` draws
/// instead, contradicting this contract; the code was changed to match the
/// documented order rather than the other way round, which moved the generated
/// sequence.)
///
/// A `mutant` shorter than `target` keeps the target's coordinate there rather
/// than panicking: the two are the same length by construction (one
/// fixed-dimension population), but this is a public function on a library path
/// and a caller's mismatch must not abort the process.
#[must_use]
pub fn crossover_bin(target: &[f64], mutant: &[f64], cr: f64, rng: &mut ChaCha8Rng) -> Vec<f64> {
    let d = target.len();
    if d == 0 {
        return Vec::new();
    }
    let j_rand = rng.random_range(0..d);
    target
        .iter()
        .enumerate()
        .map(|(k, &here)| {
            let coin = rng.random::<f64>();
            let take_mutant = k == j_rand || coin < cr;
            match mutant.get(k) {
                Some(&there) if take_mutant => there,
                _ => here,
            }
        })
        .collect()
}

/// Draws `k` **distinct** indices from `0..n`, uniformly without replacement.
///
/// A partial Fisher–Yates shuffle: the first `k` positions of a `0..n` identity
/// are settled by swapping each with a uniformly chosen later position, so the
/// result is an unbiased `k`-subset in draw order. Returns as many as it can
/// when `k > n` (all `n` indices) rather than looping forever — the caller
/// guarantees `n ≥ k` for a real DE draw, so that path is only a degenerate
/// safety net.
#[must_use]
pub fn sample_distinct(rng: &mut ChaCha8Rng, n: usize, k: usize) -> Vec<usize> {
    let k = k.min(n);
    let mut index: Vec<usize> = (0..n).collect();
    for i in 0..k {
        // `i + range` lands in `i..n`, so every pick is a not-yet-settled slot.
        let j = i + rng.random_range(0..(n - i));
        index.swap(i, j);
    }
    index.truncate(k);
    index
}

/// A fresh uniform-random unit vector in `[0, 1]^d` — the low-discrepancy-free
/// fallback for the initial population and for filling an under-sized donor pool.
#[must_use]
pub fn random_unit_vector(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
    genetic::random_unit_vector(rng, dim)
}

#[cfg(test)]
#[expect(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::BoundaryFix;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn rand1_mutation_is_the_hand_computed_vector() {
        // v = r1 + F·(r2 − r3), F = 0.5, componentwise.
        let r1 = [0.2, 0.5, 0.9];
        let r2 = [0.4, 0.1, 0.3];
        let r3 = [0.1, 0.2, 0.8];
        // `mul_add` is *fused* (one rounding), so the results are compared to the
        // hand-computed values within a tight tolerance rather than bit-exactly
        // against a separately-rounded `a + f * (b - c)`.
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-15, "{a} != {b}");

        let v = super::mutation_rand1(&r1, &r2, &r3, 0.5);
        close(v[0], 0.35); // 0.2 + 0.5·(0.4 − 0.1)
        close(v[1], 0.45); // 0.5 + 0.5·(0.1 − 0.2)
        close(v[2], 0.65); // 0.9 + 0.5·(0.3 − 0.8)

        // A different scale factor scales the difference vector, not the base.
        close(super::mutation_rand1(&r1, &r2, &r3, 1.0)[0], 0.5);
        // F = 0 collapses the mutant onto the first donor exactly.
        assert_eq!(super::mutation_rand1(&r1, &r2, &r3, 0.0), r1.to_vec());

        // And a mutant is genuinely allowed to leave the unit cube — which is
        // precisely why a boundary fix exists.
        let escaped = super::mutation_rand1(&[0.9], &[0.9], &[0.1], 0.5);
        close(escaped[0], 1.3);
        assert!(
            escaped[0] > 1.0,
            "a mutant coordinate may leave the unit cube"
        );
        let below = super::mutation_rand1(&[0.1], &[0.1], &[0.9], 0.5);
        assert!(below[0] < 0.0, "…and below it");
    }

    #[test]
    fn the_default_boundary_fix_clamps() {
        assert_eq!(BoundaryFix::default(), BoundaryFix::Clamp);
    }

    #[test]
    fn clamp_and_reflect_return_valid_unit_coordinates() {
        // Clamp pins to the nearer bound.
        assert_eq!(BoundaryFix::Clamp.apply_one(-0.3), 0.0);
        assert_eq!(BoundaryFix::Clamp.apply_one(1.4), 1.0);
        assert_eq!(BoundaryFix::Clamp.apply_one(0.5), 0.5);
        // Reflect folds across the crossed bound.
        assert!((BoundaryFix::Reflect.apply_one(-0.2) - 0.2).abs() < 1e-12);
        assert!((BoundaryFix::Reflect.apply_one(1.2) - 0.8).abs() < 1e-12);
        // A far overshoot still lands in range (repeated folding).
        let folded = BoundaryFix::Reflect.apply_one(3.4);
        assert!(
            (0.0..=1.0).contains(&folded),
            "reflect stays in range: {folded}"
        );
        // In-range values are untouched by both.
        assert_eq!(BoundaryFix::Reflect.apply_one(0.37), 0.37);
    }

    /// The reflection as it was before the closed form, verbatim: up to 64
    /// single folds, then a clamp. `None` when the clamp decided (the 64 folds
    /// did not reach `[0, 1]`); a value the 64th fold brought into range passed
    /// the clamp unchanged, so it converged too.
    fn reflect_by_passes(mut x: f64) -> Option<f64> {
        if !x.is_finite() {
            return Some(0.5);
        }
        for _ in 0..64 {
            if x < 0.0 {
                x = -x;
            } else if x > 1.0 {
                x = 2.0 - x;
            } else {
                return Some(x);
            }
        }
        (0.0..=1.0).contains(&x).then_some(x)
    }

    /// The closed-form fold reproduces the pass-by-pass fold **bit for bit**
    /// wherever the latter converged — every `k/64` in `[-65, 65]`, both
    /// neighbours of `0`, `1`, `2` and each odd integer up to `63` (either
    /// sign), and the non-finite inputs — so no seeded run that ever reflected
    /// can change.
    #[test]
    fn closed_form_reflection_is_bit_identical_where_the_fold_converged() {
        let mut inputs: Vec<f64> = (-4160_i32..=4160).map(|k| f64::from(k) / 64.0).collect();
        let anchors = [0.0_f64, 1.0, 2.0]
            .into_iter()
            .chain((1_i32..=63).step_by(2).map(f64::from));
        for anchor in anchors {
            for x in [anchor, -anchor] {
                inputs.extend([x.next_down(), x, x.next_up()]);
            }
        }
        inputs.extend([f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);

        let mut compared = 0_usize;
        for &x in &inputs {
            let Some(old) = reflect_by_passes(x) else {
                continue;
            };
            let new = super::reflect_into_unit(x);
            assert_eq!(
                new.to_bits(),
                old.to_bits(),
                "x = {x:e}: closed form {new:e}, pass-by-pass {old:e}"
            );
            compared += 1;
        }
        // Everything with |x| <= 62 converges, and so do the overshoots the
        // 64th fold brings into range (64.25 lands on 0.25), so almost the
        // whole sweep is compared; a vacuous run would compare nothing.
        assert_eq!(reflect_by_passes(64.25), Some(0.25));
        assert!(compared > 8_000, "only {compared} inputs were compared");
    }

    /// An overshoot beyond the old 64-pass reach is reflected, not clamped,
    /// and a multi-period overshoot lands exactly where the triangle wave puts
    /// it.
    #[test]
    fn reflection_folds_overshoots_of_any_size() {
        // The old fold ran out of passes here and clamped to 1.0.
        assert!(reflect_by_passes(65.25).is_none());
        assert_eq!(super::reflect_into_unit(65.25), 0.75);
        assert_eq!(super::reflect_into_unit(-65.25), 0.75);
        // Half a million periods away, exactly.
        assert_eq!(super::reflect_into_unit(1e6 + 0.25), 0.25);
        assert_eq!(super::reflect_into_unit(-(1e6 + 0.25)), 0.25);
        assert_eq!(super::reflect_into_unit(1e6 + 1.25), 0.75);
        // An odd integer reflects onto the upper bound, an even one onto zero.
        assert_eq!(super::reflect_into_unit(1_000_001.0), 1.0);
        assert_eq!(super::reflect_into_unit(1_000_000.0), 0.0);
        // Magnitudes beyond 2^53 are even integers: they fold onto zero.
        assert_eq!(super::reflect_into_unit(1e300), 0.0);
        assert_eq!(super::reflect_into_unit(f64::MAX), 0.0);
        assert_eq!(super::reflect_into_unit(f64::MIN), 0.0);
        // The boundary fix routes through the same fold.
        assert_eq!(BoundaryFix::Reflect.apply_one(1e6 + 0.25), 0.25);
        assert_eq!(BoundaryFix::Reflect.apply_one(f64::NAN), 0.5);
        // In range is untouched, including the sign of zero.
        assert_eq!(
            super::reflect_into_unit(-0.0).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(super::reflect_into_unit(1.0), 1.0);
    }

    #[test]
    fn crossover_takes_mutant_where_the_mask_says_and_always_at_least_one() {
        let target = [0.0, 0.0, 0.0, 0.0];
        let mutant = [1.0, 1.0, 1.0, 1.0];
        // With CR = 1 every coordinate is the mutant's.
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let all = super::crossover_bin(&target, &mutant, 1.0, &mut rng);
        assert_eq!(all, [1.0, 1.0, 1.0, 1.0]);

        // With CR = 0 only the forced j_rand coordinate is the mutant's; every
        // other stays the target's. So exactly one coordinate is 1.0.
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let one = super::crossover_bin(&target, &mutant, 0.0, &mut rng);
        let from_mutant = one.iter().filter(|&&x| x == 1.0).count();
        assert_eq!(
            from_mutant, 1,
            "j_rand forces exactly one mutant coordinate"
        );

        // A mismatched mutant cannot happen inside `Dehb` (one fixed-dimension
        // population), but this is a public function: a short mutant keeps the
        // target's coordinate rather than panicking.
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let short = super::crossover_bin(&target, &[1.0], 1.0, &mut rng);
        assert_eq!(short.len(), target.len(), "the result matches the target");
        assert_eq!(
            short[1..],
            target[1..],
            "…and keeps it where the mutant ends"
        );
    }

    /// The documented RNG draw order **is** the real one: `j_rand`, then exactly
    /// one `f64` per dimension — including for the forced coordinate.
    ///
    /// This is the reproducibility contract a resumed study rests on, so it is
    /// pinned against a hand-rolled reference stream rather than described. It
    /// also fails against the short-circuiting form (which draws `d − 1` coins),
    /// which is what makes it a regression test and not a tautology.
    #[test]
    fn crossover_consumes_exactly_one_coin_per_dimension() {
        for cr in [0.0, 0.5, 1.0] {
            for d in 1..6_usize {
                let target = vec![0.0; d];
                let mutant = vec![1.0; d];

                let mut actual = ChaCha8Rng::seed_from_u64(99);
                let _ = super::crossover_bin(&target, &mutant, cr, &mut actual);

                // The documented stream: one `random_range(0..d)`, then `d` f64s.
                let mut expected = ChaCha8Rng::seed_from_u64(99);
                let _ = expected.random_range(0..d);
                for _ in 0..d {
                    let _ = expected.random::<f64>();
                }

                assert_eq!(
                    actual.random::<u64>(),
                    expected.random::<u64>(),
                    "cr {cr}, d {d}: crossover must consume j_rand + one f64 per dimension"
                );
            }
        }
    }

    #[test]
    fn distinct_indices_are_distinct_and_in_range() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        for _ in 0..100 {
            let picked = super::sample_distinct(&mut rng, 5, 3);
            assert_eq!(picked.len(), 3);
            assert!(picked.iter().all(|&i| i < 5));
            // All distinct.
            let mut sorted = picked.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), 3, "indices must be distinct: {picked:?}");
        }
    }

    #[test]
    fn distinct_indices_are_clean_when_the_pool_is_too_small() {
        // Degenerate: fewer members than requested. No panic, no loop; returns
        // what it can (the whole pool), still distinct.
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let picked = super::sample_distinct(&mut rng, 2, 3);
        let [first, second] = picked.as_slice() else {
            panic!("expected two distinct indices");
        };
        assert_ne!(first, second);
        assert_eq!(super::sample_distinct(&mut rng, 0, 3), [] as [usize; 0]);
    }

    #[test]
    fn a_random_unit_vector_is_in_the_cube_and_reproducible() {
        let mut a = ChaCha8Rng::seed_from_u64(11);
        let mut b = ChaCha8Rng::seed_from_u64(11);
        let va = super::random_unit_vector(&mut a, 4);
        let vb = super::random_unit_vector(&mut b, 4);
        assert_eq!(va, vb, "same seed, same vector");
        assert_eq!(va.len(), 4);
        assert!(va.iter().all(|&x| (0.0..1.0).contains(&x)));
    }
}
