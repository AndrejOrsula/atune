//! The dense linear algebra GP-EI needs, on [`faer`].
//!
//! This is the module that earns `faer` its place in the `gp` feature's
//! dependency graph (in-house algorithms, `faer` as the **linalg floor** —
//! pure Rust, no BLAS, no system libraries, no GPU). A Gaussian process needs
//! exactly one non-trivial factorization: the **Cholesky** `K = L·Lᵀ` of the
//! symmetric positive-definite covariance `K = k(X, X) + σ_n²·I`, which gives
//! both the weight vector `α = K⁻¹y` and the predictive variance
//! `σ²(x*) = k(x*, x*) − vᵀv` with `v = L⁻¹·k(x*, X)`. Everything faer touches is
//! isolated here; the rest of the `gp` module
//! never names the word.
//!
//! # Representation
//!
//! A `dim × dim` matrix is a `Vec<f64>` in **row-major** order — entry `(i, j)`
//! at `i·dim + j` — the same convention [`cmaes::linalg`](crate::cmaes) uses.
//! Every access goes through [`slice::get`], so a length that disagrees with
//! `dim` yields a wrong number, never an out-of-bounds panic.
//!
//! # Jitter and the non-PD fallback
//!
//! `K` is positive definite in exact arithmetic, but two near-duplicate training
//! inputs make it numerically singular, and then the Cholesky fails. The
//! standard GP robustness step — a small **jitter** `η` added to the diagonal,
//! escalated by `×10` on each failure until the factorization succeeds — is
//! [`Cholesky::factor`]'s contract. The jitter actually used is recorded
//! ([`Cholesky::jitter`]) so it is observable rather than silent.
//!
//! # Determinism
//!
//! `faer` is pulled with `default-features = false`, which drops `rayon`, so the
//! factorization and the triangular solves run sequentially and their rounding
//! cannot depend on how many threads happen to be available. Bit-identical
//! results are promised for a given machine and build — the scope every
//! recompute-from-history sampler already lives in.
// Design provenance: the determinism contract — `docs/concepts/determinism.md`.

use faer::linalg::solvers::Llt;
use faer::{Mat, Side};

/// The largest number of jitter escalations [`Cholesky::factor`] tries before
/// giving up.
///
/// Each step multiplies the jitter by `10`, so eight steps span eight orders of
/// magnitude above the seed jitter — far past the point where any covariance a
/// GP builds over the unit hypercube becomes positive definite. Beyond it the
/// matrix is pathological and the caller falls back to a model-free draw rather
/// than trusting a wildly-regularized posterior.
const MAX_JITTER_TRIES: u32 = 8;

/// The jitter seeded on the first escalation, relative to the mean diagonal.
///
/// `K`'s diagonal is `σ_f² + σ_n²`, so `1e-10·mean_diag` is a floor many orders
/// below the signal — enough to break a numerical tie between two near-identical
/// rows without perturbing the posterior anywhere it matters.
const SEED_JITTER_FRACTION: f64 = 1e-10;

/// Entry `(i, j)` of a row-major `dim × dim` matrix, or `0.0` if the slice is
/// shorter than `dim²` (unreachable — see the [module docs](self)).
fn at(m: &[f64], dim: usize, i: usize, j: usize) -> f64 {
    m.get(i * dim + j).copied().unwrap_or(0.0)
}

/// A count as an `f64`, without a lossy `as` cast: the GP and PB2 callers
/// bound every count (training rows, dimensions, population) well within
/// `u32`, so the saturating fallback is unreachable.
pub(crate) fn count_as_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// The dot product of two equal-length vectors, summed left to right (the
/// shorter length if they differ, which the callers never let happen).
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The Cholesky factorization `K = L·Lᵀ` of a symmetric positive-definite
/// covariance, with the triangular solves a GP posterior needs.
#[derive(Debug)]
pub(crate) struct Cholesky {
    /// The faer `L·Lᵀ` decomposition (`L` lower-triangular).
    llt: Llt<f64>,
    /// The matrix dimension.
    dim: usize,
    /// The diagonal jitter that made `K` factorize (`0.0` if none was needed).
    jitter: f64,
}

impl Cholesky {
    /// Factorizes `K + η·I` for the smallest escalated jitter `η ≥ initial_jitter`
    /// that yields a positive-definite matrix.
    ///
    /// `matrix` is the row-major `dim × dim` covariance (with the noise `σ_n²`
    /// already on its diagonal). Returns `None` when `dim` is zero, the slice is
    /// not `dim × dim`, or the factorization still fails after
    /// [`MAX_JITTER_TRIES`] escalations — the caller's cue to fall back to a
    /// model-free draw rather than panic.
    pub(crate) fn factor(matrix: &[f64], dim: usize, initial_jitter: f64) -> Option<Self> {
        if dim == 0 || matrix.len() != dim.checked_mul(dim)? {
            return None;
        }
        let trace: f64 = (0..dim).map(|i| at(matrix, dim, i, i)).sum();
        let seed = SEED_JITTER_FRACTION * (trace / count_as_f64(dim)).max(f64::MIN_POSITIVE);
        let mut jitter = initial_jitter.max(0.0);

        for _ in 0..MAX_JITTER_TRIES {
            // `Mat::from_fn` sizes the matrix from `dim`, so it is square by
            // construction, which is what `llt`'s own square assertion wants.
            let matrix = Mat::from_fn(dim, dim, |i, j| {
                let base = at(matrix, dim, i, j);
                if i == j { base + jitter } else { base }
            });
            if let Ok(llt) = matrix.llt(Side::Lower) {
                return Some(Self { llt, dim, jitter });
            }
            jitter = if jitter <= 0.0 { seed } else { jitter * 10.0 };
        }
        None
    }

    /// The jitter added to the diagonal to make `K` factorize.
    pub(crate) fn jitter(&self) -> f64 {
        self.jitter
    }

    /// Solves `K·x = rhs`, i.e. `x = K⁻¹·rhs`, via the two triangular solves
    /// `L·t = rhs` then `Lᵀ·x = t`.
    ///
    /// Used for the GP weight vector `α = K⁻¹·y`. A `rhs` whose length is not
    /// `dim` is padded/truncated to `dim` (unreachable — the caller sizes it).
    pub(crate) fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let mut column = self.column(rhs);
        self.llt
            .L()
            .solve_lower_triangular_in_place(column.as_mut());
        self.llt
            .L()
            .transpose()
            .solve_upper_triangular_in_place(column.as_mut());
        self.read(&column)
    }

    /// Solves `L·v = rhs`, i.e. `v = L⁻¹·rhs`, the lower-triangular half.
    ///
    /// Used for the predictive variance: `σ²(x*) = k(x*, x*) − vᵀv` with
    /// `v = L⁻¹·k(x*, X)`, which is `≥ 0` up to rounding because it is a squared
    /// norm.
    pub(crate) fn solve_lower(&self, rhs: &[f64]) -> Vec<f64> {
        let mut column = self.column(rhs);
        self.llt
            .L()
            .solve_lower_triangular_in_place(column.as_mut());
        self.read(&column)
    }

    /// `ln|K| = 2·Σ_i ln L_ii`, the log-determinant of the factored matrix.
    ///
    /// The marginal-likelihood term: for `K = L·Lᵀ`,
    /// `ln|K| = ln(∏ L_ii²) = 2·Σ ln L_ii`, read straight off the Cholesky
    /// diagonal (every `L_ii > 0` for a positive-definite `K`, so each `ln` is
    /// finite). This includes whatever jitter [`factor`](Self::factor) added, so
    /// the determinant is of the matrix actually factored.
    pub(crate) fn log_det(&self) -> f64 {
        let l = self.llt.L();
        let mut sum = 0.0;
        for i in 0..self.dim {
            let lii = *l.get(i, i);
            sum += lii.ln();
        }
        2.0 * sum
    }

    /// The full inverse `K⁻¹` as a row-major `dim × dim` matrix.
    ///
    /// Solves `K·X = I` for `X = K⁻¹` in a **single** batched pair of triangular
    /// solves (`L·Y = I`, then `Lᵀ·X = Y`) over the `dim × dim` identity, rather
    /// than `dim` separate column solves — the same `O(dim³)` work with one
    /// allocation instead of `dim`, which matters because the marginal-likelihood
    /// **gradient** forms this inverse on every optimizer step. `K⁻¹` is
    /// symmetric, so row- and column-major agree. `dim` is capped at the
    /// training-set bound, so the dense inverse is bounded work.
    pub(crate) fn inverse(&self) -> Vec<f64> {
        let n = self.dim;
        let mut rhs = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 });
        self.llt.L().solve_lower_triangular_in_place(rhs.as_mut());
        self.llt
            .L()
            .transpose()
            .solve_upper_triangular_in_place(rhs.as_mut());
        let mut inv = vec![0.0; n.saturating_mul(n)];
        for i in 0..n {
            for j in 0..n {
                if let Some(slot) = inv.get_mut(i * n + j) {
                    *slot = rhs[(i, j)];
                }
            }
        }
        inv
    }

    /// Builds a `dim × 1` faer column from `rhs`, reading through `get` so a
    /// short `rhs` cannot panic.
    fn column(&self, rhs: &[f64]) -> Mat<f64> {
        Mat::from_fn(self.dim, 1, |i, _| rhs.get(i).copied().unwrap_or(0.0))
    }

    /// Reads a `dim × 1` faer column back into a `Vec<f64>`.
    fn read(&self, column: &Mat<f64>) -> Vec<f64> {
        (0..self.dim).map(|i| column[(i, 0)]).collect()
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::Cholesky;

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol + tol * want.abs(),
            "{what}: got {got:.18e}, want {want:.18e}"
        );
    }

    /// A 2×2 solve against a hand-computed inverse pins the Cholesky path.
    ///
    /// `K = [[2, 1], [1, 2]]`, `K⁻¹ = (1/3)[[2, -1], [-1, 2]]`. For `rhs = [1, 0]`,
    /// `K⁻¹·rhs = [2/3, -1/3]`.
    #[test]
    fn solve_matches_the_hand_computed_inverse() {
        let k = [2.0, 1.0, 1.0, 2.0];
        let chol = Cholesky::factor(&k, 2, 0.0).unwrap();
        assert_eq!(chol.jitter(), 0.0, "a well-conditioned K needs no jitter");
        let x = chol.solve(&[1.0, 0.0]);
        close(x[0], 2.0 / 3.0, 1e-14, "x0");
        close(x[1], -1.0 / 3.0, 1e-14, "x1");

        // The lower-triangular solve: L·v = rhs. L = [[√2, 0], [1/√2, √(3/2)]].
        // v = L⁻¹·[√2, 0] = [1, -1/√3].
        let v = chol.solve_lower(&[2.0_f64.sqrt(), 0.0]);
        close(v[0], 1.0, 1e-14, "v0");
        close(v[1], -1.0 / 3.0_f64.sqrt(), 1e-14, "v1");
    }

    /// `log_det` and `inverse` against the same hand-computed 2×2.
    ///
    /// `K = [[2, 1], [1, 2]]`: `det K = 3` so `ln|K| = ln 3`; `K⁻¹ =
    /// (1/3)[[2, -1], [-1, 2]]`. These are the two extra quantities the
    /// marginal likelihood and its gradient need.
    #[test]
    fn log_det_and_inverse_match_the_hand_computed_values() {
        let k = [2.0, 1.0, 1.0, 2.0];
        let chol = Cholesky::factor(&k, 2, 0.0).unwrap();
        close(chol.log_det(), 3.0_f64.ln(), 1e-14, "ln|K|");
        let inv = chol.inverse();
        close(inv[0], 2.0 / 3.0, 1e-14, "inv00");
        close(inv[1], -1.0 / 3.0, 1e-14, "inv01");
        close(inv[2], -1.0 / 3.0, 1e-14, "inv10");
        close(inv[3], 2.0 / 3.0, 1e-14, "inv11");
        // K·K⁻¹ = I (a second, independent check of the inverse).
        let prod = |r: usize, c: usize| (0..2).map(|t| k[r * 2 + t] * inv[t * 2 + c]).sum::<f64>();
        close(prod(0, 0), 1.0, 1e-14, "(KKinv)00");
        close(prod(0, 1), 0.0, 1e-14, "(KKinv)01");
        close(prod(1, 1), 1.0, 1e-14, "(KKinv)11");
    }

    /// A near-singular matrix is rescued by escalating jitter, not by a panic.
    #[test]
    fn jitter_rescues_a_near_singular_matrix() {
        // Two identical rows → singular; only the diagonal jitter makes it PD.
        let k = [1.0, 1.0, 1.0, 1.0];
        let chol = Cholesky::factor(&k, 2, 0.0).unwrap();
        assert!(chol.jitter() > 0.0, "a singular K must have taken jitter");
        // The solve is finite and sane.
        let x = chol.solve(&[1.0, 1.0]);
        assert!(x.iter().all(|v| v.is_finite()));
    }

    /// Degenerate shapes are refused, never a panic.
    #[test]
    fn bad_shapes_return_none() {
        assert!(Cholesky::factor(&[], 0, 0.0).is_none());
        assert!(
            Cholesky::factor(&[1.0, 2.0, 3.0], 2, 0.0).is_none(),
            "not 2x2"
        );
    }
}
