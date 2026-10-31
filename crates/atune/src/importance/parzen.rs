//! The two one-dimensional density estimators PED-ANOVA fits on the integer
//! grid — one for numeric parameters, one for categoricals — and the shared
//! grid encoding they read.
//!
//! Both are the estimators Optuna's `PedAnovaImportanceEvaluator` uses (its
//! `_ScottParzenEstimator` and the base categorical Aitchison–Aitken kernel),
//! reproduced so that `atune`'s importances match Optuna's to floating-point
//! precision. Everything here is a pure,
//! deterministic function of the input counts — there is no RNG anywhere in
//! PED-ANOVA, and there is none here.
//!
//! # The pipeline
//!
//! 1. Each parameter's per-trial values are folded onto an integer grid
//!    `[0, n_steps - 1]` ([`build_density`]): numerics through a linearly (or
//!    logarithmically) spaced grid, categoricals by choice index.
//! 2. A density is fitted to those `counts`: a Scott-rule mixture of discrete
//!    truncated-normal kernels for numerics ([`NumericDensity`]), an
//!    Aitchison–Aitken mixture for categoricals ([`CategoricalDensity`]). Both
//!    add one prior kernel for regularization.
//! 3. The evaluator reads `pdf(x)` at every grid point `x` and forms the
//!    Pearson divergence between the top-set and region densities.
// Design provenance: the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

use atune_core::space::{Distribution, ParamValue};

/// The numeric grid resolution, `n_steps` in the paper. Overridden downwards
/// for a stepped or small-log-integer range (see [`numeric_grid`]).
const N_STEPS: usize = 50;

/// The prior kernel weight (`prior_weight` in Optuna; the paper's
/// regularization term). One prior "pseudo-observation" is mixed into every
/// density.
const PRIOR_WEIGHT: f64 = 1.0;

/// The Scott-rule bandwidth floor, `0.5 / 1.64`. Optuna's comment: `1.64 sigma`
/// (90 % of the mass) then fits inside the target grid, avoiding a degenerate
/// kernel when a parameter took a single grid value.
const SIGMA_MIN: f64 = 0.5 / 1.64;

/// A fitted one-dimensional density over an integer grid.
///
/// The evaluator only ever asks for [`n_steps`](Density::n_steps) and
/// [`pdf`](Density::pdf) at each grid point.
#[derive(Debug)]
pub(super) enum Density {
    /// A Scott-rule mixture of discrete truncated normals (numeric params).
    Numeric(NumericDensity),
    /// An Aitchison–Aitken categorical mixture (categorical / boolean params).
    Categorical(CategoricalDensity),
}

impl Density {
    /// The number of grid points this density is defined over.
    pub(super) fn n_steps(&self) -> usize {
        match self {
            Self::Numeric(d) => d.n_steps,
            Self::Categorical(d) => d.rows.first().map_or(0, Vec::len),
        }
    }

    /// The density mass at integer grid point `x`.
    pub(super) fn pdf(&self, x: usize) -> f64 {
        match self {
            Self::Numeric(d) => d.pdf(x),
            Self::Categorical(d) => d.pdf(x),
        }
    }
}

/// Fit the density for one parameter from the values it took across a set of
/// trials.
///
/// The set is either the top-target trials or the whole region; the routine is
/// identical for both, which is exactly why the Pearson divergence between them
/// is meaningful.
pub(super) fn build_density(dist: &Distribution, values: &[ParamValue]) -> Density {
    match dist {
        Distribution::Float { .. } | Distribution::Int { .. } => {
            let grid = numeric_grid(dist);
            let counts = numeric_counts(&grid, values);
            Density::Numeric(numeric_density(&counts, grid.n_steps))
        }
        Distribution::Cat { choices } => {
            let counts = categorical_counts(values, usize_from_u32(choices.count()));
            Density::Categorical(categorical_density(&counts))
        }
        Distribution::Bool => {
            let counts = categorical_counts(values, 2);
            Density::Categorical(categorical_density(&counts))
        }
    }
}

// --------------------------------------------------------------- numeric grid

/// The materialized integer grid a numeric parameter is encoded onto.
#[derive(Debug)]
struct NumGrid {
    /// The `n_steps` grid points, `linspace(scaler(low), scaler(high))`, with
    /// the last point pinned to `scaler(high)` exactly (numpy's `linspace`
    /// endpoint rule — reproduced so `searchsorted` lands identically).
    grids: Vec<f64>,
    /// `grids[1] - grids[0]`, the value Optuna subtracts as `step / 2`.
    step_size: f64,
    /// Whether values are compared in log space.
    log: bool,
    /// `grids.len()`.
    n_steps: usize,
}

/// Derive the grid for a numeric distribution, mirroring Optuna's
/// `_get_grids_and_grid_indices_of_trials` `n_steps` overrides exactly:
/// a log-integer range collapses to `ceil(log2(high - low + 1)) + 1`, a stepped
/// range to `round((high - low) / step) + 1`, both capped at [`N_STEPS`].
fn numeric_grid(dist: &Distribution) -> NumGrid {
    let (low, high, log, n_steps) = match dist {
        Distribution::Float {
            low,
            high,
            log,
            step,
        } => {
            let n = match step {
                Some(step) => cap_steps(((high - low) / step).round()),
                None => N_STEPS,
            };
            (*low, *high, *log, n)
        }
        Distribution::Int {
            low,
            high,
            log,
            step,
        } => {
            let (low, high) = (int_to_f64(*low), int_to_f64(*high));
            let n = if *log {
                // `min(ceil(log2(high - low + 1)) + 1, N_STEPS)`.
                let domain = high - low + 1.0;
                let log2 = (domain.ln() / core::f64::consts::LN_2).ceil();
                (f64_to_usize(log2) + 1).min(N_STEPS)
            } else {
                cap_steps(((high - low) / int_to_f64(*step)).round())
            };
            (low, high, *log, n)
        }
        // `build_density` never routes a categorical here.
        Distribution::Cat { .. } | Distribution::Bool => (0.0, 0.0, false, N_STEPS),
    };
    let (a, b) = if log {
        (low.ln(), high.ln())
    } else {
        (low, high)
    };
    let grids = linspace(a, b, n_steps);
    let step_size = if grids.len() >= 2 {
        grids[1] - grids[0]
    } else {
        0.0
    };
    NumGrid {
        grids,
        step_size,
        log,
        n_steps,
    }
}

/// `min(round((high - low) / step) + 1, N_STEPS)`, guarding the cast and the
/// `+ 1`: a range of at least 2^64 cells saturates to `usize::MAX` and is capped
/// like any very wide range.
fn cap_steps(rounded_cells: f64) -> usize {
    f64_to_usize(rounded_cells).saturating_add(1).min(N_STEPS)
}

/// numpy's `linspace(a, b, n)`: `grids[i] = i * step + a`, with the final point
/// pinned to `b` exactly so the endpoint never drifts by a rounding bit.
///
/// `b - a` overflows to infinity for a range wider than `f64::MAX` — legal for
/// any two finite bounds — which would make every interior point `±∞` and leave
/// the grid unsorted, so the [`slice::partition_point`] in [`numeric_counts`]
/// would fold every value into one arbitrary cell. Halving both ends before
/// subtracting keeps the difference inside `f64` (the true span is at most
/// `2·f64::MAX`) and doubling the quotient restores the stride, exactly as
/// `atune_core`'s transform layer does for the same reason.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![a];
    }
    let span = b - a;
    let step = if span.is_finite() {
        span / usize_to_f64(n - 1)
    } else {
        (b.mul_add(0.5, -(a * 0.5)) / usize_to_f64(n - 1)) * 2.0
    };
    let mut grids: Vec<f64> = (0..n).map(|i| usize_to_f64(i).mul_add(step, a)).collect();
    grids[n - 1] = b;
    grids
}

/// Fold each value onto the grid: `index = searchsorted(grids, scaler(v) -
/// step/2)`, clamped into `[0, n_steps - 1]`. `searchsorted` with the default
/// left side is exactly [`slice::partition_point`] on `g < target`.
fn numeric_counts(grid: &NumGrid, values: &[ParamValue]) -> Vec<f64> {
    let mut counts = vec![0.0; grid.n_steps];
    if grid.n_steps == 0 {
        return counts;
    }
    let half_step = grid.step_size / 2.0;
    for value in values {
        let raw = match value {
            ParamValue::F64(v) => *v,
            ParamValue::I64(v) => int_to_f64(*v),
            // A value whose kind does not match a numeric distribution is
            // corrupt input; drop it rather than panic.
            ParamValue::Cat(_) | ParamValue::Bool(_) => continue,
        };
        let scaled = if grid.log { raw.ln() } else { raw };
        let target = scaled - half_step;
        let index = grid
            .grids
            .partition_point(|&g| g < target)
            .min(grid.n_steps - 1);
        counts[index] += 1.0;
    }
    counts
}

// ---------------------------------------------------------- numeric estimator

/// A Scott-rule mixture of discrete truncated-normal kernels on `[0, n_steps -
/// 1]`: one kernel per occupied grid cell (all sharing the single Scott
/// bandwidth) plus one wide prior kernel.
#[derive(Debug)]
pub(super) struct NumericDensity {
    n_steps: usize,
    /// Kernel means: the occupied grid indices, then the prior mean.
    mus: Vec<f64>,
    /// Kernel bandwidths: the shared Scott sigma repeated, then the prior sigma.
    sigmas: Vec<f64>,
    /// Mixture weights, normalized to sum to one.
    weights: Vec<f64>,
}

impl NumericDensity {
    fn pdf(&self, x: usize) -> f64 {
        let x = usize_to_f64(x);
        let n = usize_to_f64(self.n_steps);
        self.mus
            .iter()
            .zip(&self.sigmas)
            .zip(&self.weights)
            .map(|((&mu, &sigma), &weight)| weight * discrete_truncnorm(x, mu, sigma, n))
            .sum()
    }
}

/// Build the Scott-rule numeric density from grid `counts`.
fn numeric_density(counts: &[f64], n_steps: usize) -> NumericDensity {
    let n_total: f64 = counts.iter().sum();
    let occupied: Vec<(usize, f64)> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0.0)
        .map(|(i, &c)| (i, c))
        .collect();

    let mut mus: Vec<f64> = occupied.iter().map(|&(i, _)| usize_to_f64(i)).collect();
    let counts_nz: Vec<f64> = occupied.iter().map(|&(_, c)| c).collect();
    let sigma = scott_sigma(&mus, &counts_nz, n_total);

    let mut sigmas = vec![sigma; mus.len()];
    let mut weights = counts_nz;

    // The prior kernel: centred on the grid, as wide as the whole grid
    // (`high - low + 1 == n_steps`).
    mus.push(0.5 * usize_to_f64(n_steps.saturating_sub(1)));
    sigmas.push(usize_to_f64(n_steps));
    weights.push(PRIOR_WEIGHT);

    let weight_sum: f64 = weights.iter().sum(); // n_total + PRIOR_WEIGHT
    if weight_sum > 0.0 {
        for weight in &mut weights {
            *weight /= weight_sum;
        }
    }
    NumericDensity {
        n_steps,
        mus,
        sigmas,
        weights,
    }
}

/// Scott's rule bandwidth (Scott, D.W. 1992), matching Optuna's
/// `_calculate_numerical_distributions` in the Scott estimator:
/// `1.059 * min(IQR / 1.34, std) * N^-0.2`, floored at [`SIGMA_MIN`].
fn scott_sigma(mus: &[f64], counts_nz: &[f64], n_total: f64) -> f64 {
    if mus.is_empty() || n_total <= 0.0 {
        return SIGMA_MIN;
    }
    let mean: f64 = mus
        .iter()
        .zip(counts_nz)
        .map(|(&mu, &c)| mu * c)
        .sum::<f64>()
        / n_total;
    let variance: f64 = mus
        .iter()
        .zip(counts_nz)
        .map(|(&mu, &c)| (mu - mean).powi(2) * c)
        .sum::<f64>()
        / (n_total - 1.0).max(1.0);
    let std = variance.sqrt();

    // Interquartile range over the cumulative counts.
    let mut cumulative = Vec::with_capacity(counts_nz.len());
    let mut running = 0.0;
    for &c in counts_nz {
        running += c;
        cumulative.push(running);
    }
    let n = f64_to_u64(n_total);
    let last = mus.len() - 1;
    let idx_q25 = cumulative
        .partition_point(|&c| c < u64_to_f64(n / 4))
        .min(last);
    let idx_q75 = cumulative
        .partition_point(|&c| c <= u64_to_f64(n * 3 / 4))
        .min(last);
    let iqr = mus[idx_q75] - mus[idx_q25];

    let sigma = 1.059 * (iqr / 1.34).min(std) * n_total.powf(-0.2);
    sigma.max(SIGMA_MIN)
}

/// One discrete truncated-normal kernel evaluated at integer `x`, on the grid
/// `[0, n_steps - 1]` with unit step:
///
/// ```text
/// [Phi((x + 0.5 - mu)/s) - Phi((x - 0.5 - mu)/s)]
/// / [Phi((n_steps - 0.5 - mu)/s) - Phi((-0.5 - mu)/s)]
/// ```
fn discrete_truncnorm(x: f64, mu: f64, sigma: f64, n_steps: f64) -> f64 {
    let numerator = phi((x + 0.5 - mu) / sigma) - phi((x - 0.5 - mu) / sigma);
    let denominator = phi((n_steps - 0.5 - mu) / sigma) - phi((-0.5 - mu) / sigma);
    numerator / denominator
}

/// The standard-normal CDF, `Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))`.
///
/// `erf` is [`libm::erf`], a Rust port of the same FreeBSD/SunPro `s_erf.c`
/// FDLIBM routine that C's `math.erf` — and therefore, for the sub-2000-element
/// arrays PED-ANOVA evaluates, Optuna's own `erf` — reduces to. It is accurate
/// to well under one ULP, which is what lets the numeric goldens match Optuna
/// to floating-point precision.
fn phi(z: f64) -> f64 {
    0.5 * (1.0 + libm::erf(z / core::f64::consts::SQRT_2))
}

// ------------------------------------------------------ categorical estimator

/// An Aitchison–Aitken categorical mixture: one kernel per occupied choice (a
/// row that is uniform `prior_weight / n_kernels` everywhere, `+1` on its own
/// choice, then row-normalized) plus one uniform prior row.
#[derive(Debug)]
pub(super) struct CategoricalDensity {
    /// One probability row of length `n_choices` per kernel.
    rows: Vec<Vec<f64>>,
    /// Mixture weights, aligned with `rows`, normalized to sum to one.
    weights: Vec<f64>,
}

impl CategoricalDensity {
    fn pdf(&self, x: usize) -> f64 {
        self.rows
            .iter()
            .zip(&self.weights)
            .map(|(row, &weight)| weight * row.get(x).copied().unwrap_or(0.0))
            .sum()
    }
}

/// Count each value by choice index (a boolean is a two-choice categorical).
fn categorical_counts(values: &[ParamValue], n_choices: usize) -> Vec<f64> {
    let mut counts = vec![0.0; n_choices];
    for value in values {
        let index = match value {
            ParamValue::Cat(index) => usize_from_u32(*index),
            ParamValue::Bool(b) => usize::from(*b),
            // Wrong kind for a categorical distribution: drop, do not panic.
            ParamValue::F64(_) | ParamValue::I64(_) => continue,
        };
        if index < n_choices {
            counts[index] += 1.0;
        }
    }
    counts
}

/// Build the Aitchison–Aitken categorical density from choice `counts`.
fn categorical_density(counts: &[f64]) -> CategoricalDensity {
    let n_choices = counts.len();
    let occupied: Vec<(usize, f64)> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0.0)
        .map(|(i, &c)| (i, c))
        .collect();
    let n_kernels = occupied.len() + 1;
    let base = PRIOR_WEIGHT / usize_to_f64(n_kernels);

    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n_kernels);
    let mut weights: Vec<f64> = Vec::with_capacity(n_kernels);
    for &(index, count) in &occupied {
        let mut row = vec![base; n_choices];
        row[index] += 1.0;
        row_normalize(&mut row);
        rows.push(row);
        weights.push(count);
    }
    // The uniform prior row (normalizes to `1 / n_choices`).
    let mut prior = vec![base; n_choices];
    row_normalize(&mut prior);
    rows.push(prior);
    weights.push(PRIOR_WEIGHT);

    let weight_sum: f64 = weights.iter().sum(); // n_total + PRIOR_WEIGHT
    if weight_sum > 0.0 {
        for weight in &mut weights {
            *weight /= weight_sum;
        }
    }
    CategoricalDensity { rows, weights }
}

/// Divide a row by its sum in place (a no-op on an all-zero row, which cannot
/// arise here since `base > 0`).
fn row_normalize(row: &mut [f64]) {
    let sum: f64 = row.iter().sum();
    if sum > 0.0 {
        for value in row {
            *value /= sum;
        }
    }
}

// -------------------------------------------------------------- numeric casts
//
// Every cast below is between a small count/index and `f64`, or a non-negative
// integer-valued `f64` back to an integer. They are exact for the magnitudes
// PED-ANOVA works with (grids <= 50, trial counts well under 2^53) and saturate
// rather than wrap otherwise, so none can panic.

#[expect(
    clippy::cast_precision_loss,
    reason = "grid index / count to f64; values are far below 2^53"
)]
fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "integer bound to f64; ranges beyond 2^53 lose resolution by design, matching the transform layer"
)]
fn int_to_f64(value: i64) -> f64 {
    value as f64
}

#[expect(
    clippy::cast_precision_loss,
    reason = "trial count to f64; counts are far below 2^53"
)]
fn u64_to_f64(value: u64) -> f64 {
    value as f64
}

fn usize_from_u32(value: u32) -> usize {
    // `u32` always fits `usize` on every target `atune` supports (>= 32-bit).
    usize::try_from(value).unwrap_or(usize::MAX)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "non-negative, integer-valued input; `as` saturates and maps NaN to 0"
)]
fn f64_to_usize(value: f64) -> usize {
    if value <= 0.0 {
        0
    } else if value >= usize_to_f64(usize::MAX) {
        usize::MAX
    } else {
        value as usize
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "non-negative, integer-valued input; `as` saturates and maps NaN to 0"
)]
fn f64_to_u64(value: f64) -> u64 {
    if value <= 0.0 {
        0
    } else if value >= u64_to_f64(u64::MAX) {
        u64::MAX
    } else {
        value as u64
    }
}
