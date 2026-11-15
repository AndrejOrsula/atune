//! Shared CMA-ES sampling and coordinate helpers.

use super::MAX_DIMENSION;
use crate::normal;
use atune_core::space::Distribution;
use atune_core::study::Direction;
use rand_chacha::ChaCha8Rng;

/// The two standard normal deviates the Box–Muller transform produces from a
/// pair of uniforms.
///
/// `u1` must lie in `(0, 1]` (a zero would make `ln u1` infinite) and `u2` in
/// `[0, 1)`. Both outputs are finite for every admissible input, which is what
/// keeps `NaN` out of the offspring — and therefore out of the covariance and
/// out of the state blob.
///
/// ```
/// use atune::cmaes::box_muller;
///
/// // u1 = 1 gives a zero radius: both deviates are exactly zero.
/// assert_eq!(box_muller(1.0, 0.37), (0.0, 0.0));
/// // r = sqrt(-2 ln u1) = 1 at u1 = e^(-1/2); u2 = 0 puts it on the cosine axis.
/// let (z0, z1) = box_muller((-0.5f64).exp(), 0.0);
/// assert!((z0 - 1.0).abs() < 1e-12 && z1.abs() < 1e-12);
/// ```
#[must_use]
pub fn box_muller(u1: f64, u2: f64) -> (f64, f64) {
    normal::box_muller(u1, u2)
}

/// Draws `dim` independent standard normal deviates from `rng`.
///
/// Exactly two uniforms are consumed per **pair** of deviates, in
/// `(u1, u2)` order, and an odd `dim` discards the second deviate of the last
/// pair — so the stream a given `(seed, dim)` consumes is fixed and a change to
/// it is a visible change to every CMA-ES trajectory.
pub(super) fn standard_normals(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f64> {
    normal::standard_normals(rng, dim, MAX_DIMENSION)
}

/// Maps an objective value to a loss where **smaller is better**, per direction
/// — identical to [`Tpe`](crate::Tpe)'s and [`Dehb`](crate::Dehb)'s.
pub(super) fn normalize_loss(value: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Minimize => value,
        Direction::Maximize => -value,
    }
}

/// Whether CMA-ES drives this distribution, i.e. whether its unit coordinate is
/// a genuinely continuous handle on the support.
///
/// See the [module documentation](super) for the reasoning; the short version is
/// that a step function gives the ranking nothing to adapt a covariance from.
///
/// The **span** must be finite too, not merely both bounds. A linear
/// `Float { low: -1e308, high: 1e308 }` validates and has finite bounds, but
/// `high - low` overflows to `+∞`, and
/// [`from_unit`](atune_core::space::Distribution::from_unit) computes
/// `u·(high − low) + low`: every `u > 0` maps to `+∞` (clamped back to `high`)
/// and `u = 0` maps to `0·∞ = NaN`. The map is a constant with one hole in it,
/// not a continuous handle — the same reason a stepped float is excluded, in a
/// harsher form. Driving such an axis also *aborts the study*: `draw_offspring`
/// clamps an out-of-box coordinate to exactly `0.0`, so a `NaN` reaches the
/// assignment and the loop refuses it (`Error::Sampler`, "sampled F64(NaN)"),
/// which would contradict this module's promise that `contains` holds for every
/// kind. Excluded here, the axis is drawn independently like any other
/// non-continuous one, and a space made only of such axes is the same clean
/// "no continuous dimension" refusal an all-discrete space gets. A **log** float
/// can never trip this: both bounds are finite and strictly positive, so
/// `high − low < high` is finite by construction.
pub(crate) fn is_continuous(dist: &Distribution) -> bool {
    match dist {
        Distribution::Float {
            low,
            high,
            step: None,
            ..
        } => low.is_finite() && high.is_finite() && high > low && (high - low).is_finite(),
        // Written out rather than with a wildcard so that a new `Distribution`
        // variant is a compile error here, not a silent "not continuous".
        Distribution::Float { .. }
        | Distribution::Int { .. }
        | Distribution::Cat { .. }
        | Distribution::Bool => false,
    }
}
