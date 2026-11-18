//! CartPole-v1 and the Augmented Random Search learner behind the `cartpole`
//! problem.
//!
//! The environment follows Gymnasium's `CartPole-v1`: gravity 9.8, a cart of
//! mass 1.0, a pole of mass 0.1 and half-length 0.5, a push of 10 newtons to
//! either side, and Euler integration at `tau = 0.02` seconds. An episode
//! terminates when the cart leaves `|x| ≤ 2.4` or the pole leaves `|θ| ≤ 12°`,
//! and is truncated at 500 steps; its return is its length.
//!
//! The learner is basic Augmented Random Search (Mania, Guy and Recht 2018,
//! V1) on a linear deterministic policy `w ∈ R⁵`: it pushes right iff
//! `w · (x, ẋ, θ, θ̇, 1) > 0`. Each iteration draws [`DIRECTIONS`] Rademacher
//! directions `δ ∈ {−1, +1}⁵`, runs one episode at `w + νδ` and one at
//! `w − νδ` from a shared start state, and moves
//! `w ← w + α / (N σ_R) · Σ (r₊ − r₋) δ`, with `σ_R` the standard deviation of
//! the `2N` returns (no update when it is 0). An epoch is [`ITERATIONS`]
//! iterations followed by [`EVAL_EPISODES`] evaluation episodes from fixed
//! start states; the epoch's shortfall is 500 minus their mean length.
//!
//! A run reports, after epoch `k`, the mean shortfall over its epochs `1..=k`:
//! the area above its learning curve so far, which rewards learning fast as
//! well as learning well. After [`crate::training::STEPS`] epochs that mean is the objective,
//! so a scheduler's rung at epoch `k` compares runs over the same epochs. 0 is
//! a lower bound: it would mean balancing the pole for all 500 steps of every
//! evaluation episode from the first epoch on. A checkpoint carries the
//! shortfall sum with the weights, so a paused run resumes its own mean, and a
//! PBT or PB2 fork inherits its parent's: the child's report at epoch `k`
//! averages the parent's epochs up to the fork and its own after it.
//!
//! A linear policy only reads the sign of `w · s`, so plain ARS from `w = 0`
//! is scale-equivariant: scaling `α` and `ν` together scales every iterate,
//! and the landscape would depend on `ν / α` alone. Training therefore starts
//! from the fixed weights [`INITIAL_WEIGHTS`], which sets a scale: a step size
//! far below it barely moves the policy in [`crate::training::STEPS`] epochs, and a noise far
//! below it rarely changes an action.
//!
//! Everything is integer hashing (the `SplitMix64` finalizer of
//! [`crate::training::unit_noise`]) and basic float arithmetic: sine and
//! cosine are fixed polynomials ([`sin`], [`cos`]), `10^x` is [`pow10`], and
//! the only other operations are `+ − × ÷`, `sqrt` and `floor`, which IEEE 754
//! rounds exactly. The host and the browser therefore train bit for bit the
//! same policies.

mod environment;
mod training;

pub use environment::{
    DIRECTIONS, EVAL_EPISODES, EVAL_SEED, FORCE, GRAVITY, HALF_LENGTH, Hyper, INITIAL_WEIGHTS,
    ITERATIONS, MASS_CART, MASS_POLE, MAX_STEPS, START_SPREAD, State, TAU, THETA_LIMIT, TRAIN_SEED,
    WEIGHTS, X_LIMIT, act, advance, cos, episode, eval_start, evaluate, pow10, replay, sin,
    terminated,
};
pub use training::{Learner, objective, train};

#[cfg(test)]
mod tests;
