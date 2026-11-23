//! The **time-varying** covariance kernel PB2's Gaussian-process bandit uses
//! (adapted from PB2's `kernel.py` `TV_SquaredExp`).
//!
//! PB2 models a hyperparameter's payoff as a function of **both** the training
//! time `t` **and** the hyperparameter vector `θ`, because on the non-stationary
//! problems PBT targets the best `θ` *drifts with `t`* (a high learning rate is
//! best early, a low one late). A stationary kernel — the one
//! [`GpEi`](crate::gp::GpEi) uses — cannot express that drift: it would treat an
//! observation from time `0` as exactly as relevant to a query at time `100` as a
//! fresh one. The fix (Bogunovic et al. 2016's TV-GP-UCB, which PB2 adopts) is a
//! product kernel
//!
//! ```text
//! k((t, θ), (t', θ')) = temporal(|t − t'|, ε) · spatial(‖θ − θ'‖, ℓ, σ_f²)
//! ```
//!
//! whose **temporal** factor is a geometric forgetting term
//! `temporal(Δt, ε) = (1 − ε)^(|Δt| / 2)` — two observations `Δt` apart in time
//! are down-weighted by `(1 − ε)^(|Δt|/2)`, so the model *forgets* the past at a
//! rate set by `ε ∈ [0, 1)` (`ε = 0` recovers a purely stationary GP; larger `ε`
//! forgets faster). PB2's own reference caps `ε` at `0.5`.
//!
//! # The one deviation from the reference
//!
//! PB2's `TV_SquaredExp` uses a **squared-exponential** spatial kernel; here the
//! spatial factor is the in-house **Matérn-5/2** ([`crate::gp::matern52`]),
//! the same kernel [`GpEi`](crate::gp::GpEi)
//! uses and the default in modern Bayesian-optimization stacks (it does not assume
//! the analytic smoothness a squared-exponential does). Everything else — the
//! product structure, the `(1 − ε)^(|Δt|/2)` forgetting factor, `θ` in the
//! `[0, 1]^d` unit hypercube — follows the reference.
// Design provenance: the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

use crate::gp;

/// The largest forgetting factor PB2 admits — its `kernel.py` clamps `ε` here so
/// the temporal term stays a genuine (not collapsing) decay.
pub const MAX_EPSILON: f64 = 0.5;

/// The **temporal** forgetting factor `(1 − ε)^(|Δt| / 2)` between two
/// observations `Δt` apart in (normalized) training time.
///
/// `ε` is the per-unit-time forgetting rate; `ε = 0` is no forgetting (a
/// stationary kernel), and a larger `ε` down-weights the past faster. `ε` is used
/// verbatim here (the caller — [`TvKernel::new`] — is responsible for clamping it
/// into <code>[0, [MAX_EPSILON]]</code>); `|Δt|` makes the factor symmetric, exactly as
/// PB2's `pairwise_distances(..., 'cityblock')` on the single time column does.
///
/// ```
/// use atune::pb2::temporal_factor;
///
/// // No forgetting at Δt = 0, and (1-ε)^(|Δt|/2) elsewhere.
/// assert!((temporal_factor(0.0, 0.3) - 1.0).abs() < 1e-15);
/// assert!((temporal_factor(2.0, 0.1) - 0.9_f64).abs() < 1e-15); // (0.9)^(2/2) = 0.9
/// // Symmetric in the sign of Δt.
/// assert!((temporal_factor(-2.0, 0.1) - temporal_factor(2.0, 0.1)).abs() < 1e-15);
/// ```
#[must_use]
pub fn temporal_factor(dt: f64, epsilon: f64) -> f64 {
    (1.0 - epsilon).powf(dt.abs() / 2.0)
}

/// The time-varying product kernel: a temporal forgetting factor over the time
/// axis times a Matérn-5/2 spatial kernel over the hyperparameters.
///
/// The augmented input is `(t, θ)` with `t` a scalar (normalized) training time
/// and `θ` a point of the `[0, 1]^d` unit hypercube; see the
/// [module documentation](self) for the closed form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TvKernel {
    /// The temporal forgetting rate <code>ε ∈ [0, [MAX_EPSILON]]</code>.
    epsilon: f64,
    /// The spatial (Matérn-5/2) lengthscale `ℓ`, in unit-hypercube coordinates.
    lengthscale: f64,
    /// The spatial signal variance `σ_f²` (`k((t, θ), (t, θ)) = σ_f²`).
    signal_variance: f64,
}

impl TvKernel {
    /// A kernel with forgetting rate `epsilon` (clamped to
    /// <code>[0, [MAX_EPSILON]]</code>), spatial lengthscale `lengthscale` and signal
    /// variance `signal_variance`.
    #[must_use]
    pub fn new(epsilon: f64, lengthscale: f64, signal_variance: f64) -> Self {
        Self {
            epsilon: epsilon.clamp(0.0, MAX_EPSILON),
            lengthscale,
            signal_variance,
        }
    }

    /// The forgetting rate `ε` (already clamped).
    #[must_use]
    pub const fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// The spatial lengthscale `ℓ`.
    #[must_use]
    pub const fn lengthscale(&self) -> f64 {
        self.lengthscale
    }

    /// The spatial signal variance `σ_f²`.
    #[must_use]
    pub const fn signal_variance(&self) -> f64 {
        self.signal_variance
    }

    /// The covariance between augmented points `(t, theta)` and `(t2, theta2)`.
    ///
    /// `temporal(|t − t2|, ε) · gp::matern52(‖theta − theta2‖, ℓ, σ_f²)`.
    ///
    /// **Precondition:** `theta` and `theta2` have the same length. The
    /// distance is only defined between equal-width points, so this stays
    /// infallible and leaves the check to its callers — [`TvGp`](super::TvGp)'s
    /// constructors refuse ragged training rows before any kernel work. The
    /// precondition is asserted in debug builds; a release build that is handed
    /// a mismatch compares the shorter common prefix
    /// ([`gp::euclidean_distance`]'s behaviour), which is wrong but never a panic.
    #[must_use]
    pub fn eval(&self, t: f64, theta: &[f64], t2: f64, theta2: &[f64]) -> f64 {
        debug_assert_eq!(
            theta.len(),
            theta2.len(),
            "the TV kernel compares points of equal width"
        );
        let spatial = gp::matern52(
            gp::euclidean_distance(theta, theta2),
            self.lengthscale,
            self.signal_variance,
        );
        temporal_factor(t - t2, self.epsilon) * spatial
    }
}

#[cfg(test)]
#[expect(
    clippy::excessive_precision,
    reason = "tests pin full-precision reference constants"
)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{MAX_EPSILON, TvKernel};
    use crate::gp;

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol + tol * want.abs(),
            "{what}: got {got:.18e}, want {want:.18e}"
        );
    }

    /// THE TV-kernel GOLDEN: the product
    /// `temporal · matern52` at a fixed `((t, θ), (t', θ'), ε, ℓ, σ_f²)`, against
    /// an INDEPENDENT 60-dps `mpmath` reference. A sign or exponent slip in the
    /// temporal factor reddens this.
    #[test]
    fn tv_kernel_matches_the_independent_oracle() {
        // Golden (a): t=0, θ=[0.2], t'=1, θ'=[0.5], ε=0.1, ℓ=0.3, σ_f²=1.5.
        // mpmath: 0.7456566889884167272 (temporal 0.94868329805051379667 ×
        // matern52 0.78599116324773046589).
        let k = TvKernel::new(0.1, 0.3, 1.5);
        close(
            k.eval(0.0, &[0.2], 1.0, &[0.5]),
            0.745_656_688_988_416_727_2,
            1e-9,
            "tv kernel (a)",
        );
        // Its two factors, pinned separately so a break names which half slipped.
        close(
            super::temporal_factor(1.0, 0.1),
            0.948_683_298_050_513_796_67,
            1e-12,
            "temporal(1, 0.1)",
        );
        close(
            gp::matern52(0.3, 0.3, 1.5),
            0.785_991_163_247_730_465_89,
            1e-12,
            "gp::matern52(0.3, 0.3, 1.5)",
        );

        // Golden (a2): a 2-D θ, so the spatial Euclidean distance is exercised.
        // t=0.5, θ=[0.1,0.7], t'=2, θ'=[0.4,0.3], ε=0.15, ℓ=0.5, σ_f²=2.
        // ‖θ−θ'‖ = 0.5; mpmath: 0.92772785029475022972.
        let k2 = TvKernel::new(0.15, 0.5, 2.0);
        close(
            k2.eval(0.5, &[0.1, 0.7], 2.0, &[0.4, 0.3]),
            0.927_727_850_294_750_229_72,
            1e-9,
            "tv kernel (a2, 2-D θ)",
        );
    }

    /// The temporal factor is `1` at `Δt = 0`, decays in `|Δt|`, is symmetric,
    /// and `ε = 0` disables forgetting entirely (a stationary kernel).
    #[test]
    fn temporal_factor_forgets_symmetrically() {
        assert_eq!(super::temporal_factor(0.0, 0.3), 1.0);
        assert_eq!(super::temporal_factor(5.0, 0.0), 1.0, "ε=0 never forgets");
        assert_eq!(
            super::temporal_factor(-3.0, 0.2),
            super::temporal_factor(3.0, 0.2)
        );
        assert!(super::temporal_factor(1.0, 0.2) > super::temporal_factor(2.0, 0.2));
        assert!(super::temporal_factor(2.0, 0.2) > super::temporal_factor(3.0, 0.2));
    }

    /// `ε` is clamped to `[0, MAX_EPSILON]`, and the diagonal equals the signal
    /// variance `σ_f²` (the temporal and spatial factors are both `1` at zero
    /// separation).
    #[test]
    fn epsilon_is_clamped_and_the_diagonal_is_signal_variance() {
        assert_eq!(TvKernel::new(0.9, 1.0, 1.0).epsilon(), MAX_EPSILON);
        assert_eq!(TvKernel::new(-1.0, 1.0, 1.0).epsilon(), 0.0);
        let k = TvKernel::new(0.3, 0.7, 2.5);
        close(
            k.eval(1.0, &[0.4], 1.0, &[0.4]),
            2.5,
            1e-15,
            "k(x, x) = σ_f²",
        );
    }
}
