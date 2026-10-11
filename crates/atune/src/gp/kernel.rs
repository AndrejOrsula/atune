//! The Matérn-5/2 covariance kernel over the unit hypercube.
//!
//! GP-EI models the objective as a Gaussian process with the **Matérn-5/2**
//! kernel, the default in most modern Bayesian-optimization stacks: it makes the
//! prior twice mean-square differentiable — smooth enough to extrapolate, rough
//! enough not to assume the analyticity a squared-exponential kernel does, which
//! on real hyperparameter surfaces is over-confident.
//!
//! For inputs at Euclidean distance `r` in the `[0, 1]^d` unit hypercube,
//!
//! ```text
//! k(r) = σ_f²·(1 + √5·r/ℓ + 5r²/(3ℓ²))·exp(−√5·r/ℓ)
//! ```
//!
//! with a single shared lengthscale `ℓ` (isotropic, the default).
//! `σ_f²` is the signal variance and `k(0) = σ_f²`. [`ArdMatern52`] is the
//! opt-in variant with one lengthscale per dimension and a Hamming distance on
//! categorical dimensions (Optuna's `GPRegressor` kernel). Everything lives in unit
//! space, mapped there through
//! [`Distribution::to_unit`](atune_core::space::Distribution::to_unit), so one
//! kernel covers every distribution kind.
// Design provenance: the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

/// `√5`, the Matérn-5/2 shape constant.
pub const SQRT5: f64 = 2.236_067_977_499_79;

/// The Matérn-5/2 covariance at Euclidean distance `r`, lengthscale
/// `lengthscale` and signal variance `signal_variance`.
///
/// `r` and `lengthscale` are in unit-hypercube coordinates; a non-positive
/// `lengthscale` is treated as an interpolating limit and returns `0` for any
/// `r > 0` and `signal_variance` at `r = 0`.
///
/// ```
/// use atune::gp::matern52;
///
/// // k(0) = σ_f².
/// assert!((matern52(0.0, 1.0, 1.0) - 1.0).abs() < 1e-15);
/// // k(0.5, ℓ=1, σ_f²=1) ≈ 0.8286491.
/// assert!((matern52(0.5, 1.0, 1.0) - 0.828_649_142_418_125_3).abs() < 1e-12);
/// ```
#[must_use]
pub fn matern52(r: f64, lengthscale: f64, signal_variance: f64) -> f64 {
    if r <= 0.0 {
        // r = 0 (or a spurious negative): k(0) = σ_f².
        return signal_variance;
    }
    if lengthscale <= 0.0 {
        // Degenerate lengthscale: no correlation away from the point itself.
        return 0.0;
    }
    let scaled = SQRT5 * r / lengthscale;
    let polynomial = 5.0_f64.mul_add(r * r / (3.0 * lengthscale * lengthscale), 1.0 + scaled);
    signal_variance * polynomial * (-scaled).exp()
}

/// The partial derivative `∂k/∂ℓ` of the Matérn-5/2 covariance with respect to
/// the lengthscale, at Euclidean distance `r`, lengthscale `lengthscale` and
/// signal variance `signal_variance`.
///
/// Writing `a = √5·r/ℓ`, `k = σ_f²·(1 + a + a²/3)·e^{−a}` and a short calculation
/// (chain rule through `∂a/∂ℓ = −a/ℓ`) collapses to the clean closed form
///
/// ```text
/// ∂k/∂ℓ = σ_f²·(a²/(3ℓ))·(1 + a)·e^{−a} = σ_f²·(5r²/(3ℓ³))·(1 + √5·r/ℓ)·e^{−√5·r/ℓ}
/// ```
///
/// which is `0` at `r = 0` (`k(0) = σ_f²` is independent of `ℓ`) and positive for
/// `r > 0` (a longer lengthscale raises every off-diagonal covariance). This is
/// the one kernel partial the marginal-likelihood gradient needs; the
/// `σ_f²` and `σ_n²` partials are `K_f/σ_f²` and `I`, which need no helper.
///
/// A non-positive `lengthscale` returns `0` (the degenerate interpolating limit,
/// matching [`matern52`]).
///
/// ```
/// use atune::gp::{matern52, matern52_dlengthscale};
///
/// // Finite-difference check at r = 0.5, ℓ = 1, σ_f² = 1.
/// let h = 1e-6;
/// let fd = (matern52(0.5, 1.0 + h, 1.0) - matern52(0.5, 1.0 - h, 1.0)) / (2.0 * h);
/// assert!((matern52_dlengthscale(0.5, 1.0, 1.0) - fd).abs() < 1e-7);
/// ```
#[must_use]
pub fn matern52_dlengthscale(r: f64, lengthscale: f64, signal_variance: f64) -> f64 {
    if r <= 0.0 || lengthscale <= 0.0 {
        return 0.0;
    }
    let a = SQRT5 * r / lengthscale;
    signal_variance * (a * a / (3.0 * lengthscale)) * (1.0 + a) * (-a).exp()
}

/// A Matérn-5/2 kernel with a fixed lengthscale and signal variance.
///
/// The kernel GP-EI evaluates between unit-space points; see the
/// [module documentation](crate::gp) for the closed form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matern52 {
    /// The shared (isotropic) lengthscale `ℓ`, in unit-hypercube coordinates.
    lengthscale: f64,
    /// The signal variance `σ_f²`.
    signal_variance: f64,
}

impl Matern52 {
    /// A kernel with the given lengthscale and signal variance.
    #[must_use]
    pub const fn new(lengthscale: f64, signal_variance: f64) -> Self {
        Self {
            lengthscale,
            signal_variance,
        }
    }

    /// The lengthscale `ℓ`.
    #[must_use]
    pub const fn lengthscale(&self) -> f64 {
        self.lengthscale
    }

    /// The signal variance `σ_f²`.
    #[must_use]
    pub const fn signal_variance(&self) -> f64 {
        self.signal_variance
    }

    /// The covariance at Euclidean distance `r`.
    #[must_use]
    pub fn covariance(&self, r: f64) -> f64 {
        matern52(r, self.lengthscale, self.signal_variance)
    }

    /// The covariance between two unit-space points `a` and `b`.
    ///
    /// Uses the Euclidean distance over the shared coordinates; extra
    /// coordinates on the longer vector (which the well-formed caller never
    /// passes) are ignored.
    #[must_use]
    pub fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        self.covariance(euclidean_distance(a, b))
    }
}

/// The tolerance below which two categorical unit coordinates are the same
/// category.
///
/// Categorical cells sit at their centres `(i + 0.5)/n`
/// ([`Distribution::to_unit`](atune_core::space::Distribution::to_unit)), so two
/// distinct categories differ by at least `1/n`; equal categories map to the
/// bit-identical coordinate. Any tolerance far below `1/n` separates the two.
const HAMMING_TOL: f64 = 1e-9;

/// The Matérn-5/2 **correlation** of a squared scaled distance
/// `s = Σ_d w_d·δ_d²` (with `w_d = 1/ℓ_d²`):
/// `m(s) = (1 + √(5s) + 5s/3)·exp(−√(5s))`.
///
/// This is the parametrization Optuna's `Matern52Kernel` uses
/// (`optuna/_gp/gp.py`): the ARD kernel multiplies it by `σ_f²`. With
/// `s = r²/ℓ²` it equals [`matern52`]`(r, ℓ, 1)`. A non-positive `s` returns `1`.
///
/// ```
/// use atune::gp::{matern52, matern52_squared};
///
/// let (r, l) = (0.5_f64, 0.7_f64);
/// assert!((matern52_squared(r * r / (l * l)) - matern52(r, l, 1.0)).abs() < 1e-15);
/// assert_eq!(matern52_squared(0.0), 1.0);
/// ```
#[must_use]
pub fn matern52_squared(s: f64) -> f64 {
    if s <= 0.0 {
        return 1.0;
    }
    let root = (5.0 * s).sqrt();
    (5.0_f64 / 3.0).mul_add(s, root + 1.0) * (-root).exp()
}

/// The derivative `dm/ds = −(5/6)·(1 + √(5s))·exp(−√(5s))` of
/// [`matern52_squared`] with respect to the squared scaled distance — the
/// closed form Optuna saves in `Matern52Kernel.forward` because autograd is
/// unstable at `s = 0`. Finite (`−5/6`) at `s = 0`.
pub(crate) fn matern52_squared_derivative(s: f64) -> f64 {
    let root = (5.0 * s.max(0.0)).sqrt();
    (-5.0 / 6.0) * (1.0 + root) * (-root).exp()
}

/// The per-dimension squared difference the ARD kernel sums: `(a − b)²` on a
/// continuous axis, and the **Hamming** indicator `1[a ≠ b]` on a categorical
/// one (Optuna's `GPRegressor.kernel`).
pub(crate) fn axis_squared_difference(a: f64, b: f64, categorical: bool) -> f64 {
    let d = a - b;
    if categorical {
        if d.abs() > HAMMING_TOL { 1.0 } else { 0.0 }
    } else {
        d * d
    }
}

/// A Matérn-5/2 kernel with **one lengthscale per dimension** (automatic
/// relevance determination) and an optional **Hamming distance** on
/// categorical dimensions.
///
/// `k(x, x') = σ_f²·m(Σ_d w_d·δ_d(x, x'))`, where `w_d = 1/ℓ_d²` is the inverse
/// squared lengthscale, `δ_d = (x_d − x'_d)²` on a continuous axis and
/// `1[x_d ≠ x'_d]` on a categorical one, and `m` is [`matern52_squared`]. This is
/// the kernel of Optuna's `GPRegressor` (`optuna/_gp/gp.py`,
/// `inverse_squared_lengthscales`); `GpEi`'s opt-in ARD and mixed-space
/// settings fit it by maximizing the marginal likelihood plus Optuna's prior
/// (`optuna/_gp/prior.py`).
///
/// ```
/// use atune::gp::{ArdMatern52, matern52};
///
/// // ℓ = (0.5, 2.0): the first axis is the relevant one.
/// let k = ArdMatern52::new(vec![4.0, 0.25], 1.0, vec![false, false]);
/// let along_short = k.eval(&[0.0, 0.0], &[0.3, 0.0]);
/// let along_long = k.eval(&[0.0, 0.0], &[0.0, 0.3]);
/// assert!(along_short < along_long);
/// assert!((along_short - matern52(0.3, 0.5, 1.0)).abs() < 1e-12);
///
/// // A categorical axis counts any change as distance 1.
/// let c = ArdMatern52::new(vec![1.0], 1.0, vec![true]);
/// assert_eq!(c.eval(&[0.25], &[0.75]), c.eval(&[0.25], &[0.26]));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ArdMatern52 {
    /// The inverse squared lengthscale `w_d = 1/ℓ_d²` of each dimension.
    inverse_squared_lengthscales: Vec<f64>,
    /// Whether each dimension uses the Hamming distance (empty means none).
    categorical: Vec<bool>,
    /// The signal variance `σ_f²`.
    signal_variance: f64,
    /// The geometric mean of the per-dimension lengthscales, the scalar summary
    /// [`Gp::lengthscale`](crate::gp::Gp::lengthscale) reports.
    mean_lengthscale: f64,
}

impl ArdMatern52 {
    /// A kernel with the given inverse squared lengthscales, signal variance and
    /// categorical mask.
    ///
    /// `categorical` may be empty (every axis continuous); otherwise entry `d`
    /// selects the Hamming distance on dimension `d`, and a missing entry reads as
    /// continuous.
    #[must_use]
    pub fn new(
        inverse_squared_lengthscales: Vec<f64>,
        signal_variance: f64,
        categorical: Vec<bool>,
    ) -> Self {
        let count = inverse_squared_lengthscales.len().max(1);
        let log_sum: f64 = inverse_squared_lengthscales
            .iter()
            .map(|w| -0.5 * w.ln())
            .sum();
        let mean_lengthscale =
            (log_sum / f64::from(u32::try_from(count).unwrap_or(u32::MAX))).exp();
        Self {
            inverse_squared_lengthscales,
            categorical,
            signal_variance,
            mean_lengthscale,
        }
    }

    /// The inverse squared lengthscales `w_d = 1/ℓ_d²`.
    #[must_use]
    pub fn inverse_squared_lengthscales(&self) -> &[f64] {
        &self.inverse_squared_lengthscales
    }

    /// The per-dimension lengthscales `ℓ_d = 1/√w_d`.
    #[must_use]
    pub fn lengthscales(&self) -> Vec<f64> {
        self.inverse_squared_lengthscales
            .iter()
            .map(|w| 1.0 / w.sqrt())
            .collect()
    }

    /// The categorical mask (empty when every axis is continuous).
    #[must_use]
    pub fn categorical(&self) -> &[bool] {
        &self.categorical
    }

    /// The signal variance `σ_f²`.
    #[must_use]
    pub const fn signal_variance(&self) -> f64 {
        self.signal_variance
    }

    /// The geometric mean of the per-dimension lengthscales.
    #[must_use]
    pub const fn mean_lengthscale(&self) -> f64 {
        self.mean_lengthscale
    }

    /// Whether dimension `d` uses the Hamming distance.
    fn is_categorical(&self, d: usize) -> bool {
        self.categorical.get(d).copied().unwrap_or(false)
    }

    /// The squared scaled distance `Σ_d w_d·δ_d(a, b)` over the shared prefix.
    #[must_use]
    pub fn squared_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .zip(self.inverse_squared_lengthscales.iter())
            .enumerate()
            .map(|(d, ((x, y), w))| w * axis_squared_difference(*x, *y, self.is_categorical(d)))
            .sum()
    }

    /// The covariance between two unit-space points `a` and `b`.
    #[must_use]
    pub fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        self.signal_variance * matern52_squared(self.squared_distance(a, b))
    }
}

/// The Euclidean distance between two vectors over their shared prefix.
///
/// Never panics on a length mismatch: it walks the shorter length. Callers in
/// this crate always pass equal-length vectors.
#[must_use]
pub fn euclidean_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::excessive_precision,
    clippy::float_cmp,
    reason = "tests may compare exact constants and unwrap"
)]
mod tests {
    use super::{Matern52, euclidean_distance, matern52};

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol + tol * want.abs(),
            "{what}: got {got:.18e}, want {want:.18e}"
        );
    }

    /// THE kernel GOLDEN: closed-form
    /// Matérn-5/2 values from a 50-dps `mpmath` evaluation.
    #[test]
    fn matern52_matches_the_closed_form() {
        // (r, ℓ, σ_f², k)
        let cases: &[(f64, f64, f64, f64)] = &[
            (0.0, 1.0, 1.0, 1.0),
            (0.5, 1.0, 1.0, 0.828_649_142_418_125_3),
            (1.0, 1.0, 1.0, 0.523_994_108_831_820_3),
            (2.0, 0.5, 1.0, 0.004_777_084_546_698_494),
            // Signal variance scales linearly.
            (0.5, 1.0, 2.0, 2.0 * 0.828_649_142_418_125_3),
        ];
        for &(r, l, sf2, want) in cases {
            close(
                matern52(r, l, sf2),
                want,
                1e-12,
                &format!("k({r},{l},{sf2})"),
            );
        }
    }

    /// The struct agrees with the free function, and `eval` uses the Euclidean
    /// distance.
    #[test]
    fn struct_matches_the_free_function_and_uses_euclidean_distance() {
        let k = Matern52::new(0.7, 1.5);
        close(
            k.covariance(0.3),
            matern52(0.3, 0.7, 1.5),
            1e-15,
            "covariance",
        );
        // A 2-D pair at distance √(0.3² + 0.4²) = 0.5.
        let d = euclidean_distance(&[0.0, 0.0], &[0.3, 0.4]);
        close(d, 0.5, 1e-15, "distance");
        close(
            k.eval(&[0.0, 0.0], &[0.3, 0.4]),
            k.covariance(0.5),
            1e-15,
            "eval",
        );
    }

    /// Monotone decreasing in `r`, and the degenerate lengthscale is safe.
    #[test]
    fn covariance_decays_and_degenerate_lengthscale_is_safe() {
        let k = Matern52::new(1.0, 1.0);
        assert!(k.covariance(0.0) > k.covariance(0.5));
        assert!(k.covariance(0.5) > k.covariance(1.0));
        assert!(k.covariance(1.0) > k.covariance(2.0));
        // ℓ ≤ 0: k(0) = σ_f², k(r>0) = 0, no NaN/panic.
        assert_eq!(matern52(0.0, 0.0, 3.0), 3.0);
        assert_eq!(matern52(0.5, 0.0, 3.0), 0.0);
    }
}
