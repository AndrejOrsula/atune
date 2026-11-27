//! The pure NSGA-II variation operators, in the transform-layer unit hypercube.
//!
//! The arithmetic core of [`Nsga2`](super::Nsga2), kept free of any sampler or
//! study state so every operator can be checked against an exact expected value computed by
//! hand from the published formulas.
//!
//! Everything works on the **unit** representation of a configuration — one
//! coordinate in `[0, 1]` per declared parameter — so a single implementation
//! covers every [`Distribution`](crate::space::Distribution) kind; mapping back
//! to the declared support is
//! [`Distribution::from_unit`](crate::space::Distribution::from_unit)'s job,
//! done once when the child is finally assigned.
//!
//! # A categorical is not an interval, and this module says so
//!
//! Simulated binary crossover and polynomial mutation are **real-parameter**
//! operators: they assume that the numbers between two parents are meaningful
//! intermediates. That is true for a [`Float`](crate::space::Distribution::Float)
//! and (after rounding) for an [`Int`](crate::space::Distribution::Int) — the
//! unit coordinate of a log-scaled or stepped numeric is still a position on a
//! monotone axis. It is **false** for a
//! [`Cat`](crate::space::Distribution::Cat) or a
//! [`Bool`](crate::space::Distribution::Bool): "halfway between `adam` and
//! `rmsprop`" is not a thing, and blending their unit coordinates would invent
//! an ordering that the study never declared.
//!
//! So the two kinds get different operators, and the split is
//! [`GeneKind`]-driven rather than hidden:
//!
//! | Gene | Crossover | Mutation |
//! |---|---|---|
//! | [`Numeric`](GeneKind::Numeric) | [SBX](sbx_child), `η_c` | [polynomial](polynomial_delta), `η_m` |
//! | [`Categorical`](GeneKind::Categorical) | uniform: take one parent's value whole | uniform re-choice over the support |
//!
//! # The RNG stream is a function of the dimension alone
//!
//! Both operators draw a **fixed** number of `f64`s per dimension, whatever the
//! rates are and whichever branch a coin takes:
//! [`crossover`] draws exactly one per dimension, [`mutate`] exactly two (a rate
//! coin *and* a magnitude, even when the coin does not fire). That costs a few
//! wasted draws and buys the property a resumed study rests on — the stream
//! position after an operator depends only on `d`. Short-circuiting either loop
//! would make the sequence depend on the coins, which is precisely the defect
//! [`crossover_bin`](crate::sampler::dehb::de::crossover_bin) documents having
//! been fixed.

use crate::sampler::genetic;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

/// Which family of operators a declared parameter belongs to.
///
/// See the [module documentation](self) for why the split exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneKind {
    /// A [`Float`](crate::space::Distribution::Float) or
    /// [`Int`](crate::space::Distribution::Int): its unit coordinate is a
    /// position on a monotone axis, so real-parameter operators are meaningful.
    Numeric,
    /// A [`Cat`](crate::space::Distribution::Cat) or
    /// [`Bool`](crate::space::Distribution::Bool): its unit coordinate is a
    /// *label*, so only whole-value copy and uniform re-choice are meaningful.
    Categorical,
}

/// One child coordinate of **simulated binary crossover** (Deb & Agrawal 1995).
///
/// SBX imitates the behaviour of single-point binary crossover on real numbers:
/// with a *spread factor* `β` drawn from the distribution
///
/// ```text
/// β = (2u)^(1/(η_c+1))              for u ≤ 0.5
/// β = (1 / (2(1−u)))^(1/(η_c+1))    for u > 0.5
/// ```
///
/// the two children are placed symmetrically about the parents' midpoint:
///
/// ```text
/// c₁ = ½·((1+β)·x₁ + (1−β)·x₂)
/// c₂ = ½·((1−β)·x₁ + (1+β)·x₂)
/// ```
///
/// This returns `c₁`, clamped into `[0, 1]`. `u ≤ 0.5` gives `β ≤ 1` — a
/// *contracting* child, between the parents — and `u > 0.5` gives `β ≥ 1`, an
/// *expanding* child outside them; the two branches are what make SBX explore
/// rather than merely interpolate, and swapping them turns the operator into a
/// slow blender that never leaves the parents' convex hull.
///
/// The distribution index `η_c` controls the spread: large `η_c` concentrates
/// children near the parents, small `η_c` spreads them out. The customary value
/// is `20` ([`DEFAULT_CROSSOVER_ETA`](super::DEFAULT_CROSSOVER_ETA)).
///
/// Identical parents give back that parent for every `u`, which is correct: SBX
/// has no diversity to work with there, and it is the mutation operator's job to
/// supply some.
///
/// A `u` at or beyond `1` would send `β` to infinity and the child to `NaN`; the
/// result is checked and falls back to `x₁` rather than propagating one. The
/// callers here draw `u` from `[0, 1)`, so that path is a guard, not a
/// behaviour.
#[must_use]
pub fn sbx_child(x1: f64, x2: f64, u: f64, eta: f64) -> f64 {
    let exponent = 1.0 / (eta + 1.0);
    let beta = if u <= 0.5 {
        (2.0 * u).powf(exponent)
    } else {
        (1.0 / (2.0 * (1.0 - u))).powf(exponent)
    };
    let child = 0.5 * ((1.0 + beta) * x1 + (1.0 - beta) * x2);
    if child.is_finite() {
        child.clamp(0.0, 1.0)
    } else {
        x1.clamp(0.0, 1.0)
    }
}

/// The perturbation of **polynomial mutation** (Deb & Goyal 1996).
///
/// ```text
/// δ = (2u)^(1/(η_m+1)) − 1            for u < 0.5
/// δ = 1 − (2(1−u))^(1/(η_m+1))        for u ≥ 0.5
/// ```
///
/// `δ` lies in `[−1, 1]` and is applied as `x + δ·(upper − lower)`; in the unit
/// hypercube `upper − lower = 1`, so the perturbation *is* `δ`. The distribution
/// is symmetric about zero and sharply peaked there: most draws nudge, a few
/// jump. `η_m` is the sharpness — the customary value is `20`
/// ([`DEFAULT_MUTATION_ETA`](super::DEFAULT_MUTATION_ETA)).
#[must_use]
pub fn polynomial_delta(u: f64, eta: f64) -> f64 {
    let exponent = 1.0 / (eta + 1.0);
    if u < 0.5 {
        (2.0 * u).powf(exponent) - 1.0
    } else {
        1.0 - (2.0 * (1.0 - u)).powf(exponent)
    }
}

/// Breeds one child from two parents, gene by gene.
///
/// Numeric genes get [SBX](sbx_child); categorical genes get **uniform
/// crossover** — the child takes parent `b`'s value with probability
/// `swapping_prob` and parent `a`'s otherwise, whole, never blended.
///
/// Draws **exactly one `f64` per dimension**, in gene order (see the [module
/// documentation](self)). A gene beyond either parent's length keeps whatever
/// `a` had (or `0.5` if `a` is short too) rather than panicking: the two are the
/// same length by construction, but this is a library path.
#[must_use]
pub fn crossover(
    a: &[f64],
    b: &[f64],
    kinds: &[GeneKind],
    eta: f64,
    swapping_prob: f64,
    rng: &mut ChaCha8Rng,
) -> Vec<f64> {
    kinds
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let u = rng.random::<f64>();
            let x1 = a.get(index).copied().unwrap_or(0.5);
            let x2 = b.get(index).copied().unwrap_or(x1);
            match kind {
                GeneKind::Numeric => sbx_child(x1, x2, u, eta),
                GeneKind::Categorical => {
                    if u < swapping_prob {
                        x2
                    } else {
                        x1
                    }
                }
            }
        })
        .collect()
}

/// Mutates a child in place, gene by gene, at per-gene probability `rate`.
///
/// A numeric gene is perturbed by [`polynomial_delta`] and clamped back into
/// `[0, 1]`; a categorical gene is **re-drawn uniformly** over its support (a
/// fresh unit coordinate, which
/// [`from_unit`](crate::space::Distribution::from_unit) floors into one of the
/// equal-width choice cells — so every label, including the current one, is
/// equally likely). The customary `rate` is `1/d`, so a child is expected to
/// change in exactly one gene.
///
/// Draws **exactly two `f64` per dimension** — a rate coin and a magnitude —
/// whether or not the coin fires, so the stream position depends only on the
/// dimension (see the [module documentation](self)).
pub fn mutate(child: &mut [f64], kinds: &[GeneKind], eta: f64, rate: f64, rng: &mut ChaCha8Rng) {
    for (index, kind) in kinds.iter().enumerate() {
        let coin = rng.random::<f64>();
        let u = rng.random::<f64>();
        if coin >= rate {
            continue;
        }
        let Some(gene) = child.get_mut(index) else {
            continue;
        };
        *gene = match kind {
            GeneKind::Numeric => (*gene + polynomial_delta(u, eta)).clamp(0.0, 1.0),
            GeneKind::Categorical => u,
        };
    }
}

/// NSGA-II's **binary tournament** on the crowded-comparison operator.
///
/// Two candidates are drawn uniformly (with replacement, as in the reference)
/// and the *crowded-better* one wins: a lower non-domination
/// [rank](crate::pareto::non_domination_ranks) beats a higher one, and within
/// the same rank a larger [crowding
/// distance](crate::pareto::crowding_distance) beats a smaller one — quality
/// first, diversity as the tie-break.
///
/// **A complete tie goes to the second draw.** The crowded-comparison operator
/// is asked "is the first candidate *better*", and a tie answers no, so the
/// second wins. This is not a corner case: crowding distance is `∞` at every
/// front boundary and a front of one or two is *all* boundary, so equal-rank
/// equal-distance pairs are routine. Either convention is a pure function of the
/// RNG stream (which is what the operator's determinism actually rests on) and
/// NSGA-II's definition leaves the tie arbitrary; this one is the code's, it is
/// pinned by a test, and it is stated here so a reader can rely on it.
///
/// Draws exactly two `random_range(0..n)` values. Returns `None` for an empty
/// population (there is nobody to select), rather than panicking on an empty
/// range.
///
/// This is deliberately stronger than Optuna's NSGA-II parent selection, which
/// compares by dominance alone and leaves crowding distance as a `TODO`: without
/// the diversity tie-break the tournament has no preference at all inside the
/// first front, which is where a converged run spends most of its time.
#[must_use]
pub fn binary_tournament(rank: &[usize], crowding: &[f64], rng: &mut ChaCha8Rng) -> Option<usize> {
    let n = rank.len();
    if n == 0 {
        return None;
    }
    let first = rng.random_range(0..n);
    let second = rng.random_range(0..n);
    Some(if crowded_better(first, second, rank, crowding) {
        first
    } else {
        second
    })
}

/// The crowded-comparison operator: is `a` **strictly** preferred to `b`?
///
/// Strict on purpose: a complete tie answers `false`, which is what makes
/// [`binary_tournament`] return its second draw there (see its documentation).
fn crowded_better(a: usize, b: usize, rank: &[usize], crowding: &[f64]) -> bool {
    let rank_a = rank.get(a).copied().unwrap_or(usize::MAX);
    let rank_b = rank.get(b).copied().unwrap_or(usize::MAX);
    if rank_a != rank_b {
        return rank_a < rank_b;
    }
    let crowd_a = crowding.get(a).copied().unwrap_or(0.0);
    let crowd_b = crowding.get(b).copied().unwrap_or(0.0);
    crowd_a > crowd_b
}

/// A fresh uniform-random unit vector in `[0, 1]^d` — the initial population's
/// generator, drawing exactly one `f64` per dimension.
#[must_use]
pub fn random_unit_vector(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
    genetic::random_unit_vector(rng, dim)
}
