//! Seeded standard-normal deviates via the Box–Muller transform.
//!
//! CMA-ES (the `cmaes` feature) samples its offspring and CARBS (`carbs`) its
//! Gaussian-ball candidates through the same pinned transform and uniform-draw
//! order, so both live here once. The public
//! `atune::cmaes::box_muller` delegates to [`box_muller`]; changing either
//! function changes every seeded CMA-ES and CARBS trajectory.

use rand_chacha::ChaCha8Rng;
use std::f64::consts;

/// The two standard normal deviates the Box–Muller transform produces from a
/// pair of uniforms.
///
/// `u1` must lie in `(0, 1]` (a zero would make `ln u1` infinite) and `u2` in
/// `[0, 1)`. Both outputs are finite for every admissible input.
#[must_use]
pub(crate) fn box_muller(u1: f64, u2: f64) -> (f64, f64) {
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = consts::TAU * u2;
    let (sin, cos) = angle.sin_cos();
    (radius * cos, radius * sin)
}

/// Draws `dim` independent standard normal deviates from `rng`.
///
/// Exactly two uniforms are consumed per **pair** of deviates, in `(u1, u2)`
/// order, and an odd `dim` discards the second deviate of the last pair — so
/// the stream a given `(seed, dim)` consumes is fixed. `capacity_limit` only
/// bounds the up-front allocation; it never changes the deviates.
pub(crate) fn standard_normals(
    rng: &mut ChaCha8Rng,
    dim: usize,
    capacity_limit: usize,
) -> Vec<f64> {
    use rand::RngExt as _;
    let mut out = Vec::with_capacity(dim.min(capacity_limit));
    while out.len() < dim {
        // `random::<f64>()` yields `[0, 1)`; `1 − u` moves it to `(0, 1]` so the
        // logarithm is always finite.
        let u1 = 1.0 - rng.random::<f64>();
        let u2 = rng.random::<f64>();
        let (z0, z1) = box_muller(u1, u2);
        out.push(z0);
        if out.len() < dim {
            out.push(z1);
        }
    }
    out
}
