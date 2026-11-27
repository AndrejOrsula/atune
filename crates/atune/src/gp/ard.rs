//! Maximum-a-posteriori hyperparameter fitting for the ARD Matérn-5/2 kernel.
//!
//! The opt-in ARD and mixed-space settings of [`GpEi`](super::GpEi) model the
//! objective with [`ArdMatern52`](super::ArdMatern52): one inverse squared
//! lengthscale `w_d = 1/ℓ_d²` per dimension (or one shared `w` when ARD is off but
//! the categorical Hamming distance is on), a signal variance `σ_f²` and a noise
//! variance `σ_n²`. This module fits them as Optuna's `GPSampler` does
//! (`optuna/_gp/gp.py`, `GPRegressor._fit_kernel_params`, with the prior of
//! `optuna/_gp/prior.py`):
//!
//! ```text
//! loss(θ) = −[−Σ_i ln L_ii − ½·yᵀK⁻¹y] − log_prior
//! log_prior = −Σ_d (0.1/w_d + 0.1·w_d) + (ln σ_f² − σ_f²) + (0.1·ln σ_n² − 30·σ_n²)
//! ```
//!
//! over standardized targets, in the raw parameters
//! `θ = [ln w_1 … ln w_D, ln σ_f², ln(σ_n² − 1e-6)]` (the noise is floored at
//! Optuna's `DEFAULT_MINIMUM_NOISE_VAR`). The two Gamma priors are Optuna's
//! `Gamma(2, 1)` on `σ_f²` and `Gamma(1.1, 30)` on `σ_n²` with their constants
//! dropped; the lengthscale prior is Optuna's hand-crafted
//! `−(0.1/w + 0.1·w)`, which peaks at `w = 1` and penalizes both extremes.
//!
//! # Gradient
//!
//! `∂(MLL)/∂θ_j = ½·tr((ααᵀ − K⁻¹)·∂K/∂θ_j)`, with
//! `∂K_ij/∂ln w_d = σ_f²·m'(s_ij)·w_d·δ_d(x_i, x_j)` (`m'` is the closed-form
//! Matérn derivative in the squared scaled distance `s`), `∂K/∂ln σ_f² = K_f`
//! and `∂K/∂θ_noise = (σ_n² − 1e-6)·I`. The per-dimension differences are
//! recomputed pair by pair, so no `n²·D` tensor is stored.
//!
//! # Optimizer (deterministic)
//!
//! Optuna starts `scipy`'s L-BFGS-B from all-ones (`w = 1`, `σ_f² = 1`,
//! `σ_n² = 1`) and caches the previous fit as the next start. This fitter is
//! stateless: it always starts from Optuna's all-ones point and runs an in-house
//! L-BFGS (history 10, Armijo backtracking, Optuna's `gtol = 1e-2` on the
//! projected gradient, `scipy`'s default `ftol`), projected onto a wide box that
//! only guards `exp` from overflow. There is no randomness: the fit is a pure
//! function of the data. A start the Cholesky cannot factor returns Optuna's
//! all-ones default, exactly as Optuna falls back to its default kernel
//! parameters.
// Design provenance: the determinism contract — `docs/concepts/determinism.md`.

use std::cmp::Ordering;

use super::linalg::Cholesky;
use super::{kernel, linalg};

/// The noise-variance floor, Optuna's `prior.DEFAULT_MINIMUM_NOISE_VAR`.
pub(crate) const MINIMUM_NOISE: f64 = 1e-6;

/// The largest number of L-BFGS iterations.
const MAX_ITERS: usize = 200;

/// The number of `(s, y)` curvature pairs L-BFGS keeps (`scipy`'s `maxcor`).
const HISTORY: usize = 10;

/// The projected-gradient tolerance, Optuna's `gtol = 1e-2`.
const GTOL: f64 = 1e-2;

/// The relative loss-decrease tolerance, `scipy`'s default
/// `ftol = factr·ε = 1e7·2.22e-16`.
const FTOL: f64 = 2.220_446_049_250_313e-9;

/// The largest number of step halvings per line search.
const MAX_BACKTRACK: usize = 40;

/// The Armijo sufficient-decrease constant.
const ARMIJO: f64 = 1e-4;

/// The raw-parameter box: `exp(±30)` cannot overflow, and the prior keeps the
/// optimum many units inside it.
const RAW_MIN: f64 = -30.0;
/// The upper edge of the raw-parameter box.
const RAW_MAX: f64 = 30.0;

/// The smallest `sᵀy` curvature accepted into the L-BFGS history.
const CURVATURE_FLOOR: f64 = 1e-10;

/// A fitted ARD hyperparameter set in natural units.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MapFit {
    /// The inverse squared lengthscale of each dimension.
    pub(crate) inverse_squared_lengthscales: Vec<f64>,
    /// The signal variance `σ_f²`.
    pub(crate) signal_variance: f64,
    /// The noise variance `σ_n²` (at least [`MINIMUM_NOISE`]).
    pub(crate) noise_variance: f64,
}

impl MapFit {
    /// Optuna's all-ones default: `w = 1`, `σ_f² = 1`, `σ_n² = 1`.
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            inverse_squared_lengthscales: vec![1.0; dim],
            signal_variance: 1.0,
            noise_variance: 1.0,
        }
    }
}

/// The data and kernel shape one fit runs over.
struct Problem<'training_data> {
    /// The unit-space training inputs.
    inputs: &'training_data [Vec<f64>],
    /// The standardized targets.
    targets: &'training_data [f64],
    /// The categorical mask (empty means every axis continuous).
    categorical: &'training_data [bool],
    /// The input dimension.
    dim: usize,
    /// The number of training points.
    n: usize,
    /// One shared inverse squared lengthscale instead of one per dimension.
    shared: bool,
}

/// The unpacked hyperparameters of one raw point.
struct Params {
    /// One inverse squared lengthscale per dimension (repeated when shared).
    weights: Vec<f64>,
    /// The signal variance.
    signal: f64,
    /// The noise variance.
    noise: f64,
}

impl Problem<'_> {
    /// The number of free lengthscale parameters.
    fn n_lengthscale_params(&self) -> usize {
        if self.shared { 1 } else { self.dim }
    }

    /// Whether dimension `d` uses the Hamming distance.
    fn is_categorical(&self, d: usize) -> bool {
        self.categorical.get(d).copied().unwrap_or(false)
    }

    /// Maps a raw point to natural units.
    fn unpack(&self, raw: &[f64]) -> Params {
        let k = self.n_lengthscale_params();
        let weights = if self.shared {
            vec![raw.first().copied().unwrap_or(0.0).exp(); self.dim]
        } else {
            (0..self.dim)
                .map(|d| raw.get(d).copied().unwrap_or(0.0).exp())
                .collect()
        };
        let signal = raw.get(k).copied().unwrap_or(0.0).exp();
        let noise = raw.get(k + 1).copied().unwrap_or(0.0).exp() + MINIMUM_NOISE;
        Params {
            weights,
            signal,
            noise,
        }
    }

    /// The squared scaled distance between training points `i` and `j`.
    fn scaled_distance(&self, weights: &[f64], i: usize, j: usize) -> f64 {
        let (Some(a), Some(b)) = (self.inputs.get(i), self.inputs.get(j)) else {
            return 0.0;
        };
        a.iter()
            .zip(b.iter())
            .zip(weights.iter())
            .enumerate()
            .map(|(d, ((x, y), w))| {
                w * kernel::axis_squared_difference(*x, *y, self.is_categorical(d))
            })
            .sum()
    }

    /// The noisy covariance `K_f + σ_n²·I` (row-major) and the matrix of squared
    /// scaled distances it was built from.
    fn covariance(&self, params: &Params) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        let mut s = vec![0.0; n.saturating_mul(n)];
        let mut k = vec![0.0; n.saturating_mul(n)];
        for i in 0..n {
            for j in i..n {
                let sij = if i == j {
                    0.0
                } else {
                    self.scaled_distance(&params.weights, i, j)
                };
                let kij = params.signal * kernel::matern52_squared(sij);
                for (a, b) in [(i, j), (j, i)] {
                    if let Some(slot) = s.get_mut(a * n + b) {
                        *slot = sij;
                    }
                    if let Some(slot) = k.get_mut(a * n + b) {
                        *slot = kij;
                    }
                }
            }
            if let Some(slot) = k.get_mut(i * n + i) {
                *slot += params.noise;
            }
        }
        (k, s)
    }

    /// Optuna's log prior and its gradient in raw parameters.
    fn log_prior(&self, params: &Params) -> (f64, Vec<f64>) {
        let k = self.n_lengthscale_params();
        let mut grad = vec![0.0; k + 2];
        let mut value = 0.0;
        for (d, &w) in params.weights.iter().enumerate() {
            value -= 0.1f64.mul_add(w, 0.1 / w);
            let slot = if self.shared { 0 } else { d };
            if let Some(g) = grad.get_mut(slot) {
                *g += 0.1f64.mul_add(-w, 0.1 / w);
            }
        }
        // Gamma(2, 1) on σ_f²: (2 − 1)·ln x − x.
        value += params.signal.ln() - params.signal;
        if let Some(g) = grad.get_mut(k) {
            *g = 1.0 - params.signal;
        }
        // Gamma(1.1, 30) on σ_n²: 0.1·ln x − 30·x, chained through the floor.
        value += 0.1f64.mul_add(params.noise.ln(), -30.0 * params.noise);
        if let Some(g) = grad.get_mut(k + 1) {
            *g = (0.1 / params.noise - 30.0) * (params.noise - MINIMUM_NOISE);
        }
        (value, grad)
    }

    /// The loss (negative log marginal likelihood minus log prior) at `raw`, or
    /// `None` when `K` cannot be factored.
    fn loss(&self, raw: &[f64]) -> Option<f64> {
        let params = self.unpack(raw);
        let (k, _) = self.covariance(&params);
        let chol = Cholesky::factor(&k, self.n, 0.0)?;
        let alpha = chol.solve(self.targets);
        let quad: f64 = self.targets.iter().zip(&alpha).map(|(y, a)| y * a).sum();
        let mll = 0.5f64.mul_add(-quad, -0.5 * chol.log_det());
        let (prior, _) = self.log_prior(&params);
        let loss = -mll - prior;
        loss.is_finite().then_some(loss)
    }

    /// The loss and its raw-parameter gradient at `raw`.
    fn loss_and_gradient(&self, raw: &[f64]) -> Option<(f64, Vec<f64>)> {
        let n = self.n;
        let params = self.unpack(raw);
        let (k, s) = self.covariance(&params);
        let chol = Cholesky::factor(&k, n, 0.0)?;
        let alpha = chol.solve(self.targets);
        let kinv = chol.inverse();
        let quad: f64 = self.targets.iter().zip(&alpha).map(|(y, a)| y * a).sum();
        let mll = 0.5f64.mul_add(-quad, -0.5 * chol.log_det());
        let (prior, prior_grad) = self.log_prior(&params);

        let n_ls = self.n_lengthscale_params();
        let (per_dim, signal_term, noise_term) =
            self.likelihood_gradient_terms(&params, &s, &alpha, &kinv);
        // The objective is `loss = −(MLL + prior)`, so its gradient is the
        // negated sum of the likelihood and prior gradients.
        let grad = assemble_gradient(
            &per_dim,
            &params,
            n_ls,
            self.shared,
            signal_term,
            noise_term,
            &prior_grad,
        );
        let loss = -mll - prior;
        (loss.is_finite() && grad.iter().all(|g| g.is_finite())).then_some((loss, grad))
    }

    fn likelihood_gradient_terms(
        &self,
        params: &Params,
        distances: &[f64],
        alpha: &[f64],
        inverse: &[f64],
    ) -> (Vec<f64>, f64, f64) {
        let n = self.n;
        let mut per_dim = vec![0.0; self.dim];
        let mut signal_term = 0.0;
        let mut noise_term = 0.0;
        for i in 0..n {
            let ai = alpha.get(i).copied().unwrap_or(0.0);
            let kii_inv = inverse.get(i * n + i).copied().unwrap_or(0.0);
            // Diagonal: K_f,ii = σ_f², and δ = 0 contributes no lengthscale term.
            let cii = ai.mul_add(ai, -kii_inv);
            signal_term += 0.5 * cii * params.signal;
            noise_term += 0.5 * cii;
            for j in (i + 1)..n {
                let aj = alpha.get(j).copied().unwrap_or(0.0);
                let cij = ai.mul_add(aj, -inverse.get(i * n + j).copied().unwrap_or(0.0));
                let sij = distances.get(i * n + j).copied().unwrap_or(0.0);
                // The symmetric (i, j) and (j, i) halves: ½·2 = 1.
                signal_term += cij * params.signal * kernel::matern52_squared(sij);
                let coefficient = cij * params.signal * kernel::matern52_squared_derivative(sij);
                if let (Some(a), Some(b)) = (self.inputs.get(i), self.inputs.get(j)) {
                    let dimensions_with_inputs_and_gradient =
                        a.iter().zip(b.iter()).zip(per_dim.iter_mut()).enumerate();
                    for (d, ((x, y), slot)) in dimensions_with_inputs_and_gradient {
                        *slot += coefficient
                            * kernel::axis_squared_difference(*x, *y, self.is_categorical(d));
                    }
                }
            }
        }
        (per_dim, signal_term, noise_term)
    }
}

fn assemble_gradient(
    per_dim: &[f64],
    params: &Params,
    n_ls: usize,
    shared: bool,
    signal_term: f64,
    noise_term: f64,
    prior_grad: &[f64],
) -> Vec<f64> {
    let mut grad = vec![0.0; n_ls + 2];
    for (d, (term, weight)) in per_dim.iter().zip(&params.weights).enumerate() {
        let slot = if shared { 0 } else { d };
        if let Some(g) = grad.get_mut(slot) {
            *g += term * weight;
        }
    }
    if let Some(g) = grad.get_mut(n_ls) {
        *g = signal_term;
    }
    if let Some(g) = grad.get_mut(n_ls + 1) {
        *g = noise_term * (params.noise - MINIMUM_NOISE);
    }
    // loss = −(MLL + prior), so its gradient is the negated sum.
    for (g, prior) in grad.iter_mut().zip(prior_grad) {
        *g = -(*g + prior);
    }
    grad
}

/// Clamps a raw point into the guard box.
fn project(raw: &mut [f64]) {
    for value in raw {
        *value = value.clamp(RAW_MIN, RAW_MAX);
    }
}

/// The `∞`-norm of the projected gradient `P(x − g) − x`.
fn projected_gradient_norm(x: &[f64], g: &[f64]) -> f64 {
    x.iter()
        .zip(g)
        .map(|(xi, gi)| ((xi - gi).clamp(RAW_MIN, RAW_MAX) - xi).abs())
        .fold(0.0, f64::max)
}

/// The L-BFGS two-loop recursion: `−H·g` from the stored curvature pairs.
fn lbfgs_direction(g: &[f64], history: &[(Vec<f64>, Vec<f64>)]) -> Vec<f64> {
    let mut q = g.to_vec();
    let mut alphas = Vec::with_capacity(history.len());
    for (s, y) in history.iter().rev() {
        let rho = 1.0 / linalg::dot(y, s);
        let a = rho * linalg::dot(s, &q);
        for (qi, yi) in q.iter_mut().zip(y) {
            *qi -= a * yi;
        }
        alphas.push((rho, a));
    }
    if let Some((s, y)) = history.last() {
        let gamma = linalg::dot(s, y) / linalg::dot(y, y);
        for qi in &mut q {
            *qi *= gamma;
        }
    }
    let history_with_reverse_alphas = history.iter().zip(alphas.iter().rev());
    for ((s, y), (rho, a)) in history_with_reverse_alphas {
        let b = rho * linalg::dot(y, &q);
        for (qi, si) in q.iter_mut().zip(s) {
            *qi += (a - b) * si;
        }
    }
    q.iter().map(|v| -v).collect()
}

/// Minimizes the loss from `x0` with projected L-BFGS; `None` when the start
/// itself cannot be evaluated.
fn minimize(problem: &Problem<'_>, x0: Vec<f64>) -> Option<Vec<f64>> {
    let mut x = x0;
    project(&mut x);
    let (f, g) = problem.loss_and_gradient(&x)?;
    let mut state = MapState {
        x,
        f,
        g,
        history: Vec::with_capacity(HISTORY),
    };
    for _ in 0..MAX_ITERS {
        if !minimize_iteration(problem, &mut state) {
            break;
        }
    }
    Some(state.x)
}

struct MapState {
    x: Vec<f64>,
    f: f64,
    g: Vec<f64>,
    history: Vec<(Vec<f64>, Vec<f64>)>,
}

fn minimize_iteration(problem: &Problem<'_>, state: &mut MapState) -> bool {
    let gnorm = projected_gradient_norm(&state.x, &state.g);
    if gnorm < GTOL {
        return false;
    }
    let direction = minimizer_direction(&state.g, &mut state.history);
    // The first step of a fresh history is scaled like scipy's, so a large
    // gradient does not throw the iterate across the box.
    let mut step = if state.history.is_empty() {
        (1.0 / gnorm).min(1.0)
    } else {
        1.0
    };
    let Some((candidate, _)) =
        backtrack_candidate(problem, &state.x, state.f, &state.g, &direction, &mut step)
    else {
        return false;
    };
    update_map_state(problem, state, candidate)
}

fn minimizer_direction(g: &[f64], history: &mut Vec<(Vec<f64>, Vec<f64>)>) -> Vec<f64> {
    let mut direction = lbfgs_direction(g, history);
    let slope = linalg::dot(g, &direction);
    if slope.is_nan() || slope >= 0.0 {
        // Not a descent direction (stale curvature): restart from −g.
        history.clear();
        direction = g.iter().map(|v| -v).collect();
    }
    direction
}

fn backtrack_candidate(
    problem: &Problem<'_>,
    x: &[f64],
    f: f64,
    g: &[f64],
    direction: &[f64],
    step: &mut f64,
) -> Option<(Vec<f64>, f64)> {
    for _ in 0..MAX_BACKTRACK {
        let mut candidate: Vec<f64> = x
            .iter()
            .zip(direction)
            .map(|(xi, di)| step.mul_add(*di, *xi))
            .collect();
        project(&mut candidate);
        let moved: Vec<f64> = candidate.iter().zip(x).map(|(c, xi)| c - xi).collect();
        if let Some(fc) = problem.loss(&candidate)
            && fc <= ARMIJO.mul_add(linalg::dot(g, &moved), f)
        {
            return Some((candidate, fc));
        }
        *step *= 0.5;
    }
    None
}

fn update_map_state(problem: &Problem<'_>, state: &mut MapState, candidate: Vec<f64>) -> bool {
    let Some((fc, gc)) = problem.loss_and_gradient(&candidate) else {
        return false;
    };
    let s: Vec<f64> = candidate
        .iter()
        .zip(&state.x)
        .map(|(c, xi)| c - xi)
        .collect();
    let y: Vec<f64> = gc.iter().zip(&state.g).map(|(a, b)| a - b).collect();
    if linalg::dot(&s, &y) > CURVATURE_FLOOR {
        if state.history.len() == HISTORY {
            state.history.remove(0);
        }
        state.history.push((s, y));
    }
    let relative = (state.f - fc) / state.f.abs().max(fc.abs()).max(1.0);
    state.x = candidate;
    state.f = fc;
    state.g = gc;
    // The original `relative <= FTOL` stop test is false for NaN, so continue.
    relative.partial_cmp(&FTOL).is_none_or(Ordering::is_gt)
}

/// Fits the ARD kernel's hyperparameters by MAP over standardized `targets`.
///
/// `shared` ties every dimension to one inverse squared lengthscale (the
/// mixed-space kernel without ARD). Deterministic in its inputs; on a start the
/// Cholesky cannot factor it returns [`MapFit::new`].
pub(crate) fn fit_map(
    inputs: &[Vec<f64>],
    targets: &[f64],
    categorical: &[bool],
    shared: bool,
) -> MapFit {
    let dim = inputs.first().map_or(0, Vec::len);
    let n = targets.len();
    if n == 0 || inputs.len() != n || dim == 0 {
        return MapFit::new(dim);
    }
    let problem = Problem {
        inputs,
        targets,
        categorical,
        dim,
        n,
        shared,
    };
    let n_ls = problem.n_lengthscale_params();
    // Optuna's all-ones start; the noise raw value is ln(1 − 0.99·floor) so the
    // effective start noise is 1 + 0.01·floor, exactly as `_fit_kernel_params`.
    let mut x0 = vec![0.0; n_ls + 2];
    if let Some(slot) = x0.get_mut(n_ls + 1) {
        *slot = 0.99f64.mul_add(-MINIMUM_NOISE, 1.0).ln();
    }
    let Some(raw) = minimize(&problem, x0) else {
        return MapFit::new(dim);
    };
    let params = problem.unpack(&raw);
    MapFit {
        inverse_squared_lengthscales: params.weights,
        signal_variance: params.signal,
        noise_variance: params.noise,
    }
}

#[cfg(test)]
impl<'training_data> Problem<'training_data> {
    /// A problem with one lengthscale per dimension over `inputs`, as the
    /// finite-difference tests evaluate it.
    fn per_dimension(
        inputs: &'training_data [Vec<f64>],
        targets: &'training_data [f64],
        categorical: &'training_data [bool],
    ) -> Self {
        Self {
            inputs,
            targets,
            categorical,
            dim: inputs.first().map_or(0, Vec::len),
            n: targets.len(),
            shared: false,
        }
    }
}

/// The MAP loss and its raw gradient at natural-unit hyperparameters — the
/// finite-difference test's entry point.
#[cfg(test)]
pub(crate) fn loss_and_gradient_at(
    inputs: &[Vec<f64>],
    targets: &[f64],
    categorical: &[bool],
    raw: &[f64],
) -> Option<(f64, Vec<f64>)> {
    Problem::per_dimension(inputs, targets, categorical).loss_and_gradient(raw)
}

/// The MAP loss alone at a raw point, used as the finite-difference reference.
#[cfg(test)]
pub(crate) fn loss_at(
    inputs: &[Vec<f64>],
    targets: &[f64],
    categorical: &[bool],
    raw: &[f64],
) -> Option<f64> {
    Problem::per_dimension(inputs, targets, categorical).loss(raw)
}

#[cfg(test)]
mod tests {
    use super::MapFit;
    use std::f64::consts;

    /// A seeded 2-D design: the first axis drives a fast oscillation, the second
    /// is irrelevant.
    fn anisotropic_dataset() -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        // A deterministic low-discrepancy (golden-ratio) design.
        let phi1 = 0.754_877_666_246_692_7_f64;
        let phi2 = 0.569_840_290_998_053_2_f64;
        for i in 0..40u32 {
            let t = f64::from(i);
            let x0 = (0.5 + t * phi1).fract();
            let x1 = (0.5 + t * phi2).fract();
            inputs.push(vec![x0, x1]);
            targets.push((2.0 * consts::TAU * x0).sin());
        }
        // Standardize as the GP does.
        let mean = targets.iter().sum::<f64>() / 40.0;
        let std = (targets.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / 40.0).sqrt();
        let targets: Vec<f64> = targets.iter().map(|t| (t - mean) / std).collect();
        (inputs, targets)
    }

    /// The analytic gradient agrees with a central finite difference of the loss
    /// on every raw parameter, including a categorical axis.
    #[test]
    fn gradient_matches_finite_difference() {
        let inputs = vec![
            vec![0.1, 0.25, 0.3],
            vec![0.7, 0.75, 0.9],
            vec![0.4, 0.25, 0.5],
            vec![0.95, 0.75, 0.05],
            vec![0.55, 0.25, 0.65],
        ];
        let targets = vec![0.8, -1.1, 0.4, -0.6, 0.5];
        let categorical = vec![false, true, false];
        let raw = [0.3, -0.4, 1.1, 0.2, -2.0];
        let Some((loss, grad)) = super::loss_and_gradient_at(&inputs, &targets, &categorical, &raw)
        else {
            panic!("MAP loss and gradient must be finite");
        };
        assert_eq!(grad.len(), raw.len());
        assert!(
            loss.abs() > f64::EPSILON,
            "MAP loss must not collapse to zero"
        );
        assert!(
            grad.iter().any(|value| value.abs() > 1e-8),
            "MAP gradient must contain a nonzero component"
        );
        let h = 1e-6;
        for k in 0..raw.len() {
            let mut up = raw;
            let mut down = raw;
            up[k] += h;
            down[k] -= h;
            let numeric = (super::loss_at(&inputs, &targets, &categorical, &up).unwrap()
                - super::loss_at(&inputs, &targets, &categorical, &down).unwrap())
                / (2.0 * h);
            assert!(
                (grad[k] - numeric).abs() <= 1e-6 * (1.0 + numeric.abs()),
                "raw[{k}]: analytic {} vs numeric {numeric}",
                grad[k]
            );
        }
    }

    /// Shared axes accumulate into the single raw lengthscale parameter.
    /// The centered difference independently evaluates the loss on both sides.
    #[test]
    fn shared_gradient_matches_finite_difference() {
        let inputs = vec![vec![0.1, 0.25], vec![0.7, 0.75], vec![0.4, 0.5]];
        let targets = vec![0.8, -1.1, 0.4];
        let problem = super::Problem {
            inputs: &inputs,
            targets: &targets,
            categorical: &[],
            dim: 2,
            n: targets.len(),
            shared: true,
        };
        let raw = [0.3, 0.2, -2.0];
        let Some((_, gradient)) = problem.loss_and_gradient(&raw) else {
            panic!("shared MAP loss and gradient must be finite");
        };
        let h = 1e-6;
        for k in 0..raw.len() {
            let mut up = raw;
            let mut down = raw;
            up[k] += h;
            down[k] -= h;
            let numeric = (problem.loss(&up).unwrap() - problem.loss(&down).unwrap()) / (2.0 * h);
            assert!(
                (gradient[k] - numeric).abs() <= 1e-6 * (1.0 + numeric.abs()),
                "raw[{k}]: analytic {} vs numeric {numeric}",
                gradient[k]
            );
        }
    }

    /// A projected gradient exactly at the tolerance still takes one optimizer
    /// step; a strictly smaller one stops. The equality is constructed directly.
    #[test]
    fn projected_gradient_tolerance_is_strict() {
        let inputs = vec![vec![0.0], vec![1.0]];
        let targets = vec![-1.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let mut at_tolerance = super::MapState {
            x: vec![0.0; 3],
            f: 1e100,
            g: vec![super::GTOL, 0.0, 0.0],
            history: Vec::new(),
        };
        assert!(super::minimize_iteration(&problem, &mut at_tolerance));

        let mut below_tolerance = super::MapState {
            x: vec![0.0; 3],
            f: problem.loss(&[0.0, 0.0, 0.0]).unwrap(),
            g: vec![super::GTOL / 2.0, 0.0, 0.0],
            history: Vec::new(),
        };
        assert!(!super::minimize_iteration(&problem, &mut below_tolerance));
    }

    /// A fresh L-BFGS history scales a large gradient to unit infinity norm
    /// before evaluating the candidate.
    #[test]
    fn first_step_scales_a_large_gradient() {
        let inputs = vec![vec![0.0], vec![1.0]];
        let targets = vec![-1.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let mut state = super::MapState {
            x: vec![0.0; 3],
            f: 1e100,
            g: vec![3.0, 4.0, 0.0],
            history: Vec::new(),
        };

        assert!(super::minimize_iteration(&problem, &mut state));
        assert!((state.x[0] + 0.75).abs() < 1e-12);
        assert!((state.x[1] + 1.0).abs() < 1e-12);
    }

    /// A non-descent or undefined L-BFGS slope falls back to the negative
    /// gradient, as derived from the steepest-descent direction.
    #[test]
    fn minimizer_restarts_for_non_descent_and_nan_slopes() {
        let mut zero_curvature = vec![(vec![1.0], vec![-1.0])];
        assert_eq!(
            super::minimizer_direction(&[1.0], &mut zero_curvature),
            vec![-1.0]
        );

        let mut nan_curvature = vec![(vec![f64::NAN], vec![1.0])];
        assert_eq!(
            super::minimizer_direction(&[1.0], &mut nan_curvature),
            vec![-1.0]
        );
    }

    /// A zero slope is not a descent direction; the stale curvature is cleared
    /// even though the fallback direction is also zero.
    #[test]
    fn minimizer_restarts_at_zero_slope() {
        let mut history = vec![(vec![1.0], vec![1.0])];
        assert_eq!(super::minimizer_direction(&[0.0], &mut history), vec![0.0]);
        assert_eq!(history.len(), 0, "stale curvature must be cleared");
    }

    /// Armijo accepts a stationary candidate at equality and returns the
    /// first candidate without changing its coordinates.
    #[test]
    fn backtracking_accepts_armijo_equality_on_first_attempt() {
        let inputs = vec![vec![0.0], vec![1.0]];
        let targets = vec![-1.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let x = [0.0, 0.0, 0.0];
        let f = problem.loss(&x).unwrap();
        let mut step = 1.0;
        let candidate = super::backtrack_candidate(&problem, &x, f, &[], &[0.0; 3], &mut step);
        let Some((candidate, candidate_loss)) = candidate else {
            panic!("the stationary candidate must satisfy Armijo at equality");
        };
        assert!(
            candidate
                .iter()
                .zip(x)
                .all(
                    |(candidate_value, start_value)| (candidate_value - start_value).abs()
                        < f64::EPSILON
                )
        );
        assert!((candidate_loss - f).abs() < f64::EPSILON * f.abs().max(1.0));
        assert!((step - 1.0).abs() < f64::EPSILON);
    }

    /// Forty attempts halve the step from 1 to 2^-39. The chosen direction
    /// makes the final candidate exactly -1; the preceding candidate -2 has a
    /// larger MAP loss, so only the final attempt satisfies Armijo.
    #[test]
    fn backtracking_checks_the_fortieth_candidate() {
        let inputs = vec![vec![0.5], vec![0.5]];
        let targets = vec![0.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let loss_at_minus_one = problem.loss(&[-1.0, 0.0, 0.0]).unwrap();
        let loss_at_minus_two = problem.loss(&[-2.0, 0.0, 0.0]).unwrap();
        assert!(loss_at_minus_two > loss_at_minus_one);
        let armijo_gain = (loss_at_minus_two - loss_at_minus_one) / 4.0;
        let f = loss_at_minus_one - armijo_gain;
        let g = [-armijo_gain / super::ARMIJO, 0.0, 0.0];
        let direction = [-(2.0_f64).powi(39), 0.0, 0.0];
        let mut step = 1.0;
        let Some((candidate, candidate_loss)) =
            super::backtrack_candidate(&problem, &[0.0; 3], f, &g, &direction, &mut step)
        else {
            panic!("the final backtracking candidate must satisfy Armijo");
        };
        assert!((candidate[0] + 1.0).abs() < f64::EPSILON);
        assert!((candidate_loss - loss_at_minus_one).abs() < f64::EPSILON);
    }

    /// Armijo compares the actual displacement from the starting point. A
    /// descent step therefore returns a strictly lower loss.
    #[test]
    fn backtracking_uses_candidate_minus_origin_for_armijo() {
        let inputs = vec![vec![0.0], vec![1.0]];
        let targets = vec![-1.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let x = [0.2, 0.0, 0.0];
        let Some((f, gradient)) = problem.loss_and_gradient(&x) else {
            panic!("the chosen MAP point must be finite");
        };
        let direction: Vec<f64> = gradient.iter().map(|value| -value).collect();
        let mut step = 1.0;
        let Some((candidate, candidate_loss)) =
            super::backtrack_candidate(&problem, &x, f, &gradient, &direction, &mut step)
        else {
            panic!("a descent step must satisfy Armijo after backtracking");
        };
        assert!(
            candidate
                .iter()
                .zip(x)
                .any(
                    |(candidate_value, start_value)| (candidate_value - start_value).abs() > 1e-12
                )
        );
        assert!(candidate_loss < f, "{candidate_loss} is not below {f}");
    }

    /// A projected candidate at the box edge has zero displacement and cannot
    /// satisfy Armijo when the supplied loss is above the candidate loss.
    #[test]
    fn backtracking_uses_zero_projected_displacement() {
        let inputs = vec![vec![0.0], vec![1.0]];
        let targets = vec![-1.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let x = [super::RAW_MAX, 0.0, 0.0];
        let candidate_loss = problem.loss(&x).unwrap();
        let f = candidate_loss - 1e-3;
        let mut step = 1.0;

        assert!(
            super::backtrack_candidate(
                &problem,
                &x,
                f,
                &[1.0, 0.0, 0.0],
                &[1.0, 0.0, 0.0],
                &mut step,
            )
            .is_none()
        );
    }

    /// A failed line search reports no optimizer progress.
    #[test]
    fn minimize_iteration_reports_failed_backtracking() {
        let inputs = vec![vec![0.0], vec![1.0]];
        let targets = vec![-1.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let mut state = super::MapState {
            x: vec![0.0; 3],
            f: -1e100,
            g: vec![1.0, 0.0, 0.0],
            history: Vec::new(),
        };
        assert!(!super::minimize_iteration(&problem, &mut state));
    }

    /// The relative decrease is zero for equal losses and remains below the
    /// stopping tolerance for a tiny decrease against a large loss scale.
    #[test]
    fn map_update_uses_relative_loss_decrease() {
        let inputs = vec![vec![0.0], vec![1.0]];
        let targets = vec![-1_000.0, 1_000.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let candidate = vec![0.0; 3];
        let loss = problem.loss(&candidate).unwrap();
        let mut equal_state = super::MapState {
            x: candidate.clone(),
            f: loss,
            g: vec![0.0; 3],
            history: Vec::new(),
        };
        assert!(!super::update_map_state(
            &problem,
            &mut equal_state,
            candidate.clone()
        ));

        let mut small_decrease_state = super::MapState {
            x: candidate.clone(),
            f: loss + 1e-3,
            g: vec![0.0; 3],
            history: Vec::new(),
        };
        assert!(!super::update_map_state(
            &problem,
            &mut small_decrease_state,
            candidate
        ));
    }

    /// Runs an accepted update, then observes its effect through the returned
    /// L-BFGS direction rather than inspecting the optimizer's stored history.
    fn direction_after_update(
        problem: &super::Problem<'_>,
        x: Vec<f64>,
        g: Vec<f64>,
        history: Vec<(Vec<f64>, Vec<f64>)>,
        candidate: Vec<f64>,
    ) -> Vec<f64> {
        let mut state = super::MapState {
            f: problem.loss(&candidate).unwrap(),
            x,
            g,
            history,
        };
        super::update_map_state(problem, &mut state, candidate);
        super::minimizer_direction(&state.g, &mut state.history)
    }

    fn assert_direction_near(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual_value, expected_value)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual_value - expected_value).abs() <= 1e-8 * (1.0 + expected_value.abs()),
                "direction[{index}]: {actual_value} vs {expected_value}"
            );
        }
    }

    /// The accepted curvature pair uses displacement and gradient change with
    /// matching signs. For this pair, the hand-computed initial inverse-Hessian
    /// scale is (s·y)/(y·y) = 1/2.
    #[test]
    fn map_update_direction_uses_displacement_and_gradient_change() {
        let inputs = vec![vec![0.5], vec![0.5]];
        let targets = vec![-1.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let candidate = vec![0.0; 3];
        let Some((_, gradient)) = problem.loss_and_gradient(&candidate) else {
            panic!("the chosen MAP point must have a finite gradient");
        };
        assert!(gradient[1].abs() + gradient[2].abs() > 1e-8);
        let mut old_gradient = gradient.clone();
        old_gradient[0] -= 2.0;
        let direction = direction_after_update(
            &problem,
            vec![-1.0, 0.0, 0.0],
            old_gradient,
            Vec::new(),
            candidate,
        );
        let expected: Vec<f64> = gradient.iter().map(|value| -0.5 * value).collect();
        assert_direction_near(&direction, &expected);
    }

    /// At exact curvature-floor equality the strict admission test keeps the
    /// steepest-descent direction. The lengthscale gradient is zero for
    /// duplicate inputs, making s·y exactly 1e-10 by construction.
    #[test]
    fn map_update_does_not_admit_curvature_at_the_floor() {
        let inputs = vec![vec![0.5], vec![0.5]];
        let targets = vec![-1.0, 1.0];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let candidate = vec![0.0; 3];
        let Some((_, gradient)) = problem.loss_and_gradient(&candidate) else {
            panic!("the chosen MAP point must have a finite gradient");
        };
        assert!(gradient[0].abs() < f64::EPSILON);
        let mut old_gradient = gradient.clone();
        old_gradient[0] -= super::CURVATURE_FLOOR;
        let direction = direction_after_update(
            &problem,
            vec![-1.0, 0.0, 0.0],
            old_gradient,
            Vec::new(),
            candidate,
        );
        let expected: Vec<f64> = gradient.iter().map(|value| -value).collect();
        assert_direction_near(&direction, &expected);
    }

    /// When the ten-pair history is full, eviction removes its oldest pair.
    /// The remaining coordinate-axis pairs are identity updates; retaining the
    /// oldest (whose inverse-Hessian scale is 1/2) would halve direction[0].
    #[test]
    fn map_update_evicts_the_oldest_curvature_pair() {
        let inputs = vec![vec![0.0], vec![1.0], vec![0.25]];
        let targets = vec![-1.0, 1.0, 0.2];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let candidate = vec![0.0; 3];
        let Some((_, gradient)) = problem.loss_and_gradient(&candidate) else {
            panic!("the chosen MAP point must have a finite gradient");
        };
        assert!(gradient[0].abs() > 1e-8);
        let mut history = vec![(vec![1.0, 0.0, 0.0], vec![2.0, 0.0, 0.0])];
        history.extend((0..9).map(|_| (vec![0.0, 1.0, 0.0], vec![0.0, 1.0, 0.0])));
        let mut old_gradient = gradient.clone();
        old_gradient[2] -= 1.0;
        let direction = direction_after_update(
            &problem,
            vec![0.0, 0.0, -1.0],
            old_gradient,
            history,
            candidate,
        );
        let expected: Vec<f64> = gradient.iter().map(|value| -value).collect();
        assert_direction_near(&direction, &expected);
    }

    /// A candidate with an unfactorable parameter point cannot update the MAP
    /// state and reports failure.
    #[test]
    fn map_update_rejects_nonfinite_gradient() {
        let inputs = vec![vec![0.0], vec![1.0]];
        let targets = vec![1e150, -1e150];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let mut state = super::MapState {
            x: vec![0.0; 3],
            f: 0.0,
            g: vec![0.0; 3],
            history: Vec::new(),
        };
        assert!(!super::update_map_state(
            &problem,
            &mut state,
            vec![0.0, 0.0, -30.0]
        ));
    }

    /// A finite loss with an overflowing gradient cannot update the MAP state
    /// and reports failure.
    #[test]
    fn map_update_rejects_nonfinite_gradient_after_finite_loss() {
        let inputs = vec![vec![0.5], vec![0.5]];
        let targets = vec![1e150, -1e150];
        let problem = super::Problem::per_dimension(&inputs, &targets, &[]);
        let candidate = vec![0.0, 0.0, -30.0];
        assert!(problem.loss(&candidate).is_some());
        assert!(problem.loss_and_gradient(&candidate).is_none());
        let mut state = super::MapState {
            x: vec![0.0; 3],
            f: 0.0,
            g: vec![0.0; 3],
            history: Vec::new(),
        };
        assert!(!super::update_map_state(&problem, &mut state, candidate));
    }

    /// Shared fitting ties all axes and improves the MAP objective from its
    /// all-ones start through the fitting entry point.
    #[test]
    fn shared_fit_ties_axes_and_lowers_the_map_loss() {
        let (inputs, targets) = anisotropic_dataset();
        let fit = super::fit_map(&inputs, &targets, &[], true);
        assert_eq!(fit.inverse_squared_lengthscales.len(), 2);
        assert!(fit.inverse_squared_lengthscales[0].is_finite());
        assert!(fit.inverse_squared_lengthscales[0] > 0.0);
        assert_eq!(
            fit.inverse_squared_lengthscales[0].to_bits(),
            fit.inverse_squared_lengthscales[1].to_bits()
        );
        assert_ne!(fit, MapFit::new(2));

        // Equal fitted weights make the per-axis loss entry point an independent
        // observer of the shared fit's objective. The fixed final coordinate is
        // ln(0.99999901), Optuna's noise start before the variance floor.
        let fitted = [
            fit.inverse_squared_lengthscales[0].ln(),
            fit.signal_variance.ln(),
            (fit.noise_variance - super::MINIMUM_NOISE).ln(),
        ];
        let start = [0.0, 0.0, -9.900_004_900_288_314e-7];
        let Some(start_loss) = super::loss_at(&inputs, &targets, &[], &start) else {
            panic!("all-ones shared start must have a finite loss");
        };
        let Some(fitted_loss) = super::loss_at(&inputs, &targets, &[], &fitted) else {
            panic!("fitted shared parameters must have a finite loss");
        };
        assert!(
            fitted_loss < start_loss,
            "{fitted_loss} is not below {start_loss}"
        );
    }

    /// A finite MAP loss still rejects a gradient whose quadratic terms
    /// overflow, rather than accepting either condition independently.
    #[test]
    fn loss_and_gradient_requires_both_finite_results() {
        let inputs = vec![vec![0.5], vec![0.5]];
        let targets = vec![1e150, -1e150];
        let raw = [0.0, 0.0, -30.0];
        assert!(super::loss_at(&inputs, &targets, &[], &raw).is_some());
        assert!(super::loss_and_gradient_at(&inputs, &targets, &[], &raw).is_none());
    }

    /// THE ARD NUMERICAL CHECK: on a surface that oscillates along `x0` and is
    /// flat along `x1`, the fit recovers a short lengthscale on `x0` and a long
    /// one on `x1`, and lowers the loss below Optuna's all-ones start.
    #[test]
    fn ard_recovers_a_short_and_a_long_lengthscale() {
        let (inputs, targets) = anisotropic_dataset();
        let fit = super::fit_map(&inputs, &targets, &[], false);
        let ls: Vec<f64> = fit
            .inverse_squared_lengthscales
            .iter()
            .map(|w| 1.0 / w.sqrt())
            .collect();
        assert!(ls[0] < 0.5, "relevant axis should be short: {ls:?}");
        assert!(
            ls[1] > 4.0 * ls[0],
            "irrelevant axis should be much longer: {ls:?}"
        );
        let start = [0.0, 0.0, 0.0, 0.99f64.mul_add(-1e-6, 1.0).ln()];
        let fitted = [
            fit.inverse_squared_lengthscales[0].ln(),
            fit.inverse_squared_lengthscales[1].ln(),
            fit.signal_variance.ln(),
            (fit.noise_variance - 1e-6).ln(),
        ];
        let l0 = super::loss_at(&inputs, &targets, &[], &start).unwrap();
        let l1 = super::loss_at(&inputs, &targets, &[], &fitted).unwrap();
        assert!(l1 < l0, "fit must lower the loss: {l1} vs start {l0}");
        assert!(fit.noise_variance >= 1e-6);
    }

    /// The fit is a pure function of the data (bit-identical on a repeat), and
    /// the shared mode ties every lengthscale.
    #[test]
    fn fit_is_deterministic_and_shared_mode_ties_lengthscales() {
        let (inputs, targets) = anisotropic_dataset();
        let a = super::fit_map(&inputs, &targets, &[], false);
        let b = super::fit_map(&inputs, &targets, &[], false);
        assert_eq!(a, b);
        assert_ne!(a, MapFit::new(2));
        let shared = super::fit_map(&inputs, &targets, &[], true);
        assert_ne!(shared, MapFit::new(2));
        assert_eq!(
            shared.inverse_squared_lengthscales[0].to_bits(),
            shared.inverse_squared_lengthscales[1].to_bits()
        );
    }

    /// Degenerate input returns Optuna's all-ones default rather than panicking.
    #[test]
    fn degenerate_input_returns_the_default() {
        assert_eq!(super::fit_map(&[], &[], &[], false), MapFit::new(0));
        let fit = super::fit_map(&[vec![0.5, 0.5]], &[0.0, 1.0], &[], false);
        assert_eq!(fit, MapFit::new(2));
    }
}
