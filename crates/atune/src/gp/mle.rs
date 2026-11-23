//! Marginal-likelihood hyperparameter fitting for the GP.
//!
//! `Gp::try_new` uses **heuristic** hyperparameters — a median-pairwise
//! lengthscale, `σ_f² = 1`, a fixed `σ_n² = 1e-6` — which are cheap and
//! deterministic but data-*ignorant*: the same lengthscale is used whether the
//! objective surface is smooth or jagged. This fit replaces them with the values
//! that **maximize the log marginal likelihood** (LML) of the observed data, the
//! standard type-II-maximum-likelihood ("empirical Bayes") fit, while keeping the
//! whole procedure deterministic.
//!
//! # The objective
//!
//! Over standardized targets `y` and unit-space inputs `X`, with
//! `K = K_f(ℓ, σ_f²) + σ_n²·I = L·Lᵀ`,
//!
//! ```text
//! LML(θ) = −½·yᵀK⁻¹y − Σ_i ln L_ii − (n/2)·ln(2π)
//! ```
//!
//! (the middle term is `½ ln|K|`). It is computed through the same
//! [`Cholesky`](super::linalg::Cholesky) the posterior uses: `α = K⁻¹y` by the
//! triangular solves, `yᵀα` for the quadratic term, and
//! [`log_det`](super::linalg::Cholesky::log_det) for `ln|K|`.
//!
//! # The gradient (analytic, in log-hyperparameters)
//!
//! The optimizer works in `θ = [ln ℓ, ln σ_f², ln σ_n²]`, so the box is all of
//! `ℝ³` and positivity is automatic. The exact gradient is
//!
//! ```text
//! ∂LML/∂θ_j = ½·tr((ααᵀ − K⁻¹)·∂K/∂θ_j),   then  ∂/∂ln x = x·∂/∂x
//! ```
//!
//! with the three partials `∂K/∂σ_n² = I`, `∂K/∂σ_f² = K_f/σ_f²`, and `∂K/∂ℓ`
//! from [`matern52_dlengthscale`]. Each `tr((ααᵀ − K⁻¹)·M)` collapses to the
//! element sum `Σ_ij (α_iα_j − K⁻¹_ij)·M_ij` (both matrices symmetric), so no
//! dense matrix product is ever formed — only [`Cholesky::inverse`] for `K⁻¹` and
//! two `O(n²)` sweeps.
//!
//! # The optimizer (deterministic multi-start)
//!
//! A **seeded** multi-start over a bounded log-hyperparameter box, each start
//! locally refined by projected gradient ascent with a backtracking line search
//! (fixed max-iters, so reproducible). The starts come from a
//! [`ChaCha8Rng`](rand_chacha::ChaCha8Rng) keyed on the trial seed through
//! [`seed_for_name`] — the same discipline the acquisition search uses, never
//! ambient entropy. **The
//! median-heuristic point is always one of the starts**, and its LML is taken as
//! the floor of the search, so the fit can never return a *worse* LML than the
//! heuristic — an exact monotonic guarantee, tested.
// Design provenance: the determinism contract — `docs/concepts/determinism.md`;
// the exact-golden discipline — `docs/project/contributing.md#numerical-validation`.

use super::linalg::Cholesky;
use super::logei::HALF_LN_2PI;
use super::{kernel, linalg};
use atune_core::seed;
use rand::RngExt;
use serde::{Deserialize, Serialize};

/// The named RNG stream the MLE multi-start is derived on — disjoint from the
/// acquisition stream so the two never draw correlated numbers.
const MLE_STREAM: &str = "gp-ei-mle-multistart";

/// The number of multi-starts, including the median-heuristic point.
const NUM_STARTS: usize = 4;

/// The largest number of gradient-ascent iterations per start.
const MAX_LOCAL_ITERS: usize = 30;

/// The largest number of line-search step trials (halvings **or** doublings) per
/// iteration.
const MAX_LINE_SEARCH: usize = 10;

/// The initial line-search step, in log-hyperparameter units. The line search
/// both doubles it (while the ray keeps improving) and halves it (to find any
/// improvement), so the ascent takes large strides far out and small ones near
/// the optimum.
const INITIAL_STEP: f64 = 0.25;

/// The gradient-norm (`∞`) below which a local refine is judged converged.
const GRAD_TOL: f64 = 1e-6;

/// The lower bound on `ln ℓ` — `ln(1e-3)`. A lengthscale far below any unit-space
/// distance makes the GP interpolate noise.
const LN_LENGTHSCALE_MIN: f64 = -6.907_755_278_982_137;
/// The upper bound on `ln ℓ` — `ln(1e2)`. `√d ≤ 10` for any sane `d`, so this
/// spans "correlated across the whole cube" and then some.
const LN_LENGTHSCALE_MAX: f64 = 4.605_170_185_988_092;
/// The lower bound on `ln σ_f²` — `ln(1e-3)`.
const LN_SIGNAL_MIN: f64 = -6.907_755_278_982_137;
/// The upper bound on `ln σ_f²` — `ln(1e3)` (targets are standardized, so `σ_f²`
/// sits near `1`; this is generous headroom).
const LN_SIGNAL_MAX: f64 = 6.907_755_278_982_137;
/// The lower bound on `ln σ_n²` — `ln(1e-8)`, the positive-definiteness floor.
const LN_NOISE_MIN: f64 = -18.420_680_743_952_367;
/// The upper bound on `ln σ_n²` — `ln(1) = 0` (noise as large as the whole
/// standardized signal).
const LN_NOISE_MAX: f64 = 0.0;

/// Which source the [`GpEi`](super::GpEi) sampler draws its GP hyperparameters
/// from.
///
/// The default is [`Mle`](HyperFit::Mle); [`MedianHeuristic`](HyperFit::MedianHeuristic)
/// keeps the exact heuristic behavior for an A/B comparison and as the fallback when a
/// fit degenerates.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum HyperFit {
    /// Fit `(ℓ, σ_f², σ_n²)` by maximizing the log marginal likelihood.
    #[default]
    Mle,
    /// Use the closed-form heuristics (median-pairwise `ℓ`, `σ_f² = 1`,
    /// `σ_n² = 1e-6`) — no optimizer.
    MedianHeuristic,
}

/// A fitted hyperparameter triple in the GP's natural (non-log) units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Hyperparameters {
    /// The Matérn-5/2 lengthscale `ℓ`.
    pub(crate) lengthscale: f64,
    /// The signal variance `σ_f²`.
    pub(crate) signal_variance: f64,
    /// The observation noise `σ_n²`.
    pub(crate) noise_variance: f64,
}

/// A linear interpolation `a + (b − a)·t` for `t ∈ [0, 1]`.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    (b - a).mul_add(t, a)
}

/// The row-major `n × n` pairwise Euclidean distance matrix of `inputs`.
fn pairwise_distances(inputs: &[Vec<f64>], n: usize) -> Vec<f64> {
    let mut dists = vec![0.0; n.saturating_mul(n)];
    for (i, xi) in inputs.iter().enumerate() {
        for (j, xj) in inputs.iter().enumerate() {
            if let Some(slot) = dists.get_mut(i * n + j) {
                *slot = kernel::euclidean_distance(xi, xj);
            }
        }
    }
    dists
}

/// `entry` applied to each distance of the symmetric row-major `n × n` matrix
/// `dists`, evaluated once per unordered pair and mirrored.
///
/// [`pairwise_distances`] gives `dists[i·n + j]` and `dists[j·n + i]` the same
/// bits (`(a − b)²` and `(b − a)²` round alike, summed in the same order), so
/// this equals mapping every entry, bit for bit, at half the kernel
/// evaluations.
fn symmetric_map(dists: &[f64], n: usize, entry: impl Fn(f64) -> f64) -> Vec<f64> {
    let mut out = vec![0.0; dists.len()];
    for i in 0..n {
        for j in i..n {
            if let Some(&r) = dists.get(i * n + j) {
                let value = entry(r);
                if let Some(slot) = out.get_mut(i * n + j) {
                    *slot = value;
                }
                if let Some(slot) = out.get_mut(j * n + i) {
                    *slot = value;
                }
            }
        }
    }
    out
}

/// The noise-free kernel matrix `K_f(ℓ, σ_f²)` (row-major) from precomputed
/// distances.
fn kernel_matrix(dists: &[f64], n: usize, l: f64, sf2: f64) -> Vec<f64> {
    symmetric_map(dists, n, |r| kernel::matern52(r, l, sf2))
}

/// The element-wise `∂K/∂ℓ` matrix (row-major) from precomputed distances.
fn dkernel_dl_matrix(dists: &[f64], n: usize, l: f64, sf2: f64) -> Vec<f64> {
    symmetric_map(dists, n, |r| kernel::matern52_dlengthscale(r, l, sf2))
}

/// Adds the observation noise `σ_n²` to the diagonal of a row-major `n × n`
/// matrix in place.
fn add_noise_diag(matrix: &mut [f64], n: usize, sn2: f64) {
    for i in 0..n {
        if let Some(slot) = matrix.get_mut(i * n + i) {
            *slot += sn2;
        }
    }
}

/// `Σ_ij (α_iα_j − K⁻¹_ij)·M_ij` — the trace `tr((ααᵀ − K⁻¹)·M)` for a symmetric
/// `M`, without forming any dense product.
fn trace_term(alpha: &[f64], kinv: &[f64], m: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    let matrix_rows_with_indices = kinv.chunks_exact(n).zip(m.chunks_exact(n)).enumerate();
    for (i, (krow, mrow)) in matrix_rows_with_indices {
        let ai = alpha.get(i).copied().unwrap_or(0.0);
        let row_entries_with_indices = krow.iter().zip(mrow.iter()).enumerate();
        for (j, (&kij, &mij)) in row_entries_with_indices {
            let aj = alpha.get(j).copied().unwrap_or(0.0);
            sum += ai.mul_add(aj, -kij) * mij;
        }
    }
    sum
}

/// `Σ_i (α_i² − K⁻¹_ii)` — the trace `tr((ααᵀ − K⁻¹)·I)` for the `σ_n²` partial.
fn trace_identity(alpha: &[f64], kinv: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for (i, krow) in kinv.chunks_exact(n).enumerate() {
        let ai = alpha.get(i).copied().unwrap_or(0.0);
        let kii = krow.get(i).copied().unwrap_or(0.0);
        sum += ai.mul_add(ai, -kii);
    }
    sum
}

/// One factored LML evaluation at `(ℓ, σ_f², σ_n²)`: the value and what its
/// gradient reuses, so the point a line search accepts is factored once, not
/// twice.
struct Evaluation {
    /// The log marginal likelihood.
    lml: f64,
    /// `K = K_f + σ_n²·I` (row-major), the matrix `chol` factors.
    k: Vec<f64>,
    /// The Cholesky factor of `k`.
    chol: Cholesky,
    /// `α = K⁻¹y`.
    alpha: Vec<f64>,
    /// The hyperparameters `(ℓ, σ_f², σ_n²)` evaluated.
    theta: [f64; 3],
}

/// The log marginal likelihood at `(ℓ, σ_f², σ_n²)` from precomputed distances,
/// with the factorization its gradient needs.
///
/// `None` when `K` cannot be factored even after the jitter escalation.
fn evaluate(
    dists: &[f64],
    targets: &[f64],
    n: usize,
    l: f64,
    sf2: f64,
    sn2: f64,
) -> Option<Evaluation> {
    let mut k = kernel_matrix(dists, n, l, sf2);
    add_noise_diag(&mut k, n, sn2);
    let chol = Cholesky::factor(&k, n, 0.0)?;
    let alpha = chol.solve(targets);
    let quad = linalg::dot(targets, &alpha);
    let logdet = chol.log_det();
    let lml = 0.5f64.mul_add(-quad, -0.5 * logdet) - linalg::count_as_f64(n) * HALF_LN_2PI;
    Some(Evaluation {
        lml,
        k,
        chol,
        alpha,
        theta: [l, sf2, sn2],
    })
}

/// The log marginal likelihood at `(ℓ, σ_f², σ_n²)` from precomputed distances.
///
/// `None` when `K` cannot be factored even after the jitter escalation.
fn lml_value_dists(
    dists: &[f64],
    targets: &[f64],
    n: usize,
    l: f64,
    sf2: f64,
    sn2: f64,
) -> Option<f64> {
    evaluate(dists, targets, n, l, sf2, sn2).map(|evaluation| evaluation.lml)
}

/// The LML gradient in log-hyperparameters at an evaluated point.
#[expect(
    clippy::similar_names,
    reason = "sf2/sn2 mirror the standard GP hyperparameter names σ_f² and σ_n²"
)]
fn gradient(evaluation: Evaluation, dists: &[f64], n: usize) -> [f64; 3] {
    let Evaluation {
        k: mut kf,
        chol,
        alpha,
        theta: [l, sf2, sn2],
        ..
    } = evaluation;
    // `K` differs from `K_f` only on the diagonal: recompute those entries
    // rather than subtract `σ_n²`, which would not round back exactly.
    for i in 0..n {
        if let (Some(slot), Some(&r)) = (kf.get_mut(i * n + i), dists.get(i * n + i)) {
            *slot = kernel::matern52(r, l, sf2);
        }
    }
    let kinv = chol.inverse();
    let dkl = dkernel_dl_matrix(dists, n, l, sf2);
    let t_l = trace_term(&alpha, &kinv, &dkl, n);
    let t_sf2 = trace_term(&alpha, &kinv, &kf, n) / sf2;
    let t_sn2 = trace_identity(&alpha, &kinv, n);
    // ½·tr(...) then chain-rule to the log-parameter (∂/∂ln x = x·∂/∂x).
    [l * 0.5 * t_l, sf2 * 0.5 * t_sf2, sn2 * 0.5 * t_sn2]
}

/// The log marginal likelihood of `targets` under a GP with the given
/// hyperparameters over `inputs` (both in the standardized/unit frame).
///
/// The exact golden and the monotonic-improvement check drive this directly.
/// `None` on a shape mismatch or a non-factorable `K`.
#[cfg(test)]
pub(crate) fn log_marginal_likelihood(
    inputs: &[Vec<f64>],
    targets: &[f64],
    l: f64,
    sf2: f64,
    sn2: f64,
) -> Option<f64> {
    let n = targets.len();
    if n == 0 || inputs.len() != n {
        return None;
    }
    let dists = pairwise_distances(inputs, n);
    lml_value_dists(&dists, targets, n, l, sf2, sn2)
}

/// The log marginal likelihood and its log-hyperparameter gradient (the exact
/// gradient golden's entry point). `None` as `log_marginal_likelihood`.
#[cfg(test)]
pub(crate) fn lml_and_gradient(
    inputs: &[Vec<f64>],
    targets: &[f64],
    l: f64,
    sf2: f64,
    sn2: f64,
) -> Option<(f64, [f64; 3])> {
    let n = targets.len();
    if n == 0 || inputs.len() != n {
        return None;
    }
    let dists = pairwise_distances(inputs, n);
    let evaluation = evaluate(&dists, targets, n, l, sf2, sn2)?;
    let lml = evaluation.lml;
    Some((lml, gradient(evaluation, &dists, n)))
}

/// Clamps a log-hyperparameter point into the search box.
fn clamp_to_box(t: [f64; 3]) -> [f64; 3] {
    [
        t[0].clamp(LN_LENGTHSCALE_MIN, LN_LENGTHSCALE_MAX),
        t[1].clamp(LN_SIGNAL_MIN, LN_SIGNAL_MAX),
        t[2].clamp(LN_NOISE_MIN, LN_NOISE_MAX),
    ]
}

/// The factored LML evaluation at a log-hyperparameter point.
fn evaluate_log(dists: &[f64], targets: &[f64], n: usize, t: [f64; 3]) -> Option<Evaluation> {
    evaluate(dists, targets, n, t[0].exp(), t[1].exp(), t[2].exp())
}

/// Projected gradient ascent with a backtracking line search from one start.
///
/// Returns the refined log-hyperparameter point and its LML. It never decreases
/// the LML: the line search only accepts a strict increase, so the returned LML
/// is `≥` the start's — the property the monotonic guarantee rests on.
fn refine(dists: &[f64], targets: &[f64], n: usize, start: [f64; 3]) -> ([f64; 3], f64) {
    let mut x = clamp_to_box(start);
    let Some(evaluation) = evaluate_log(dists, targets, n, x) else {
        return (x, f64::NEG_INFINITY);
    };
    let mut f = evaluation.lml;
    let mut g = gradient(evaluation, dists, n);
    for _ in 0..MAX_LOCAL_ITERS {
        let gnorm = g.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        if gnorm < GRAD_TOL {
            break;
        }
        let Some((candidate, evaluation)) = line_search(dists, targets, n, x, g, f) else {
            break;
        };
        // The accepted point's factorization serves its gradient too.
        x = candidate;
        f = evaluation.lml;
        g = gradient(evaluation, dists, n);
    }
    (x, f)
}

/// The projected line search along `+g` from `x` (current value `f`): the best
/// strictly-improving step found by first **doubling** the stride while the ray
/// keeps rising, then **halving** if the initial stride overshot. Returns the new
/// point and its evaluation, or `None` if no step improves (a converged/boundary
/// iterate).
fn line_search(
    dists: &[f64],
    targets: &[f64],
    n: usize,
    x: [f64; 3],
    g: [f64; 3],
    f: f64,
) -> Option<([f64; 3], Evaluation)> {
    let point = |step: f64| {
        clamp_to_box([
            step.mul_add(g[0], x[0]),
            step.mul_add(g[1], x[1]),
            step.mul_add(g[2], x[2]),
        ])
    };
    // The evaluation is a pure function of the point, so a stride that clamps
    // to the point just evaluated would score it again: `fresh` skips that
    // factoring (4–9% of a 2-D fit's evaluations, all on the box
    // boundary) and reports it as no improvement, which it is.
    let fresh = |candidate: [f64; 3], last: [f64; 3]| {
        if candidate.map(f64::to_bits) == last.map(f64::to_bits) {
            None
        } else {
            evaluate_log(dists, targets, n, candidate)
        }
    };

    let mut step = INITIAL_STEP;
    let mut previous = point(step);
    // Phase 1: does the initial stride improve? If so, keep doubling while it
    // keeps improving (bracket the ridge); if not, halve until something does.
    if let Some(evaluation) = evaluate_log(dists, targets, n, previous)
        && evaluation.lml > f
    {
        let mut best = (previous, evaluation);
        for _ in 0..MAX_LINE_SEARCH {
            step *= 2.0;
            let candidate = point(step);
            match fresh(candidate, best.0) {
                Some(evaluation) if evaluation.lml > best.1.lml => best = (candidate, evaluation),
                _ => break,
            }
        }
        return Some(best);
    }
    for _ in 0..MAX_LINE_SEARCH {
        step *= 0.5;
        let candidate = point(step);
        if let Some(evaluation) = fresh(candidate, previous)
            && evaluation.lml > f
        {
            return Some((candidate, evaluation));
        }
        previous = candidate;
    }
    None
}

/// Fits `(ℓ, σ_f², σ_n²)` by maximizing the log marginal likelihood over the
/// standardized `targets` and unit-space `inputs`.
///
/// `median_l` is the median-heuristic lengthscale; `(median_l, σ_f² = 1,
/// σ_n² = 1e-6)` is used both as the guaranteed LML floor and as one of the
/// multi-starts, so the returned hyperparameters never score below the heuristic.
/// When no start strictly beats that floor the triple is returned **verbatim**
/// (in linear space, not through a `exp(ln(x))` round-trip) — bit-identical to
/// [`Gp::try_new`](super::Gp::try_new)'s hyperparameters, so the floor guarantee is exact
/// rather than exact-up-to-a-ULP. `seed` is the trial's sampler seed; the fit is a
/// pure function of `(inputs, targets, median_l, seed)`.
pub(crate) fn fit_hyperparameters(
    inputs: &[Vec<f64>],
    targets: &[f64],
    median_l: f64,
    seed: u64,
) -> Hyperparameters {
    let n = targets.len();
    let dists = pairwise_distances(inputs, n);

    // The exact heuristic point — the guaranteed floor for "MLE ≥ heuristic".
    // `best` is held in LINEAR (not log) space, seeded with the heuristic triple
    // VERBATIM, so if no start strictly beats the floor the fit returns exactly
    // `(median_l, 1, 1e-6)` — bit-identical to `Gp::try_new`'s hyperparameters, not a
    // `exp(ln(x))` round-trip that drifts ~1 ULP and would break the "never scores
    // below the heuristic" guarantee at its own floor.
    let heuristic_signal = super::SIGNAL_VARIANCE;
    let heuristic_noise = super::NOISE_FRACTION * super::SIGNAL_VARIANCE;
    let heuristic_log = [median_l.ln(), heuristic_signal.ln(), heuristic_noise.ln()];
    let mut best = [median_l, heuristic_signal, heuristic_noise];
    let mut best_lml = lml_value_dists(
        &dists,
        targets,
        n,
        median_l,
        heuristic_signal,
        heuristic_noise,
    )
    .unwrap_or(f64::NEG_INFINITY);

    // Seeded multi-start: the heuristic point (clamped) plus space-filling draws.
    let mut rng = seed::rng_from_seed(seed::seed_for_name(seed, MLE_STREAM));
    let mut starts: Vec<[f64; 3]> = Vec::with_capacity(NUM_STARTS);
    starts.push(clamp_to_box(heuristic_log));
    for _ in 1..NUM_STARTS {
        starts.push([
            lerp(LN_LENGTHSCALE_MIN, LN_LENGTHSCALE_MAX, rng.random::<f64>()),
            lerp(LN_SIGNAL_MIN, LN_SIGNAL_MAX, rng.random::<f64>()),
            lerp(LN_NOISE_MIN, LN_NOISE_MAX, rng.random::<f64>()),
        ]);
    }

    for start in &starts {
        let (x, f) = refine(&dists, targets, n, *start);
        // A refined start is accepted only when it STRICTLY beats the floor, so the
        // returned point's LML is `f > best_lml`; `exp` maps the log-space optimum
        // back to the hyperparameters `f` was evaluated at.
        if f > best_lml {
            best_lml = f;
            best = [x[0].exp(), x[1].exp(), x[2].exp()];
        }
    }

    Hyperparameters {
        lengthscale: best[0],
        signal_variance: best[1],
        noise_variance: best[2],
    }
}

#[cfg(test)]
#[expect(
    clippy::excessive_precision,
    reason = "tests pin full-precision reference constants"
)]
mod tests {
    use super::HyperFit;

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol + tol * want.abs(),
            "{what}: got {got:.18e}, want {want:.18e}, |diff| {:.3e}",
            (got - want).abs()
        );
    }

    /// The three fixed inputs / targets / hyperparameters of the LML golden.
    fn golden_case() -> (Vec<Vec<f64>>, Vec<f64>, f64, f64, f64) {
        (
            vec![vec![0.2, 0.8], vec![0.6, 0.1], vec![0.9, 0.5]],
            vec![1.2, -0.7, -0.5],
            0.7,
            1.3,
            0.05,
        )
    }

    /// THE LML GOLDEN.
    ///
    /// A fixed 3-point, 2-D case with fixed hyperparameters, asserted against a
    /// 60-dps `mpmath` evaluation of `LML = −½·yᵀK⁻¹y − Σ ln L_ii − (n/2)·ln(2π)`
    /// computed *independently* in the reference (Cholesky-free: `mpmath`'s own
    /// `lu_solve` and `det`). A sign error in the quadratic term, a wrong
    /// `ln|K|`, or a dropped `(n/2)·ln(2π)` reddens it.
    ///
    /// mpmath (dps = 60):
    /// `X = [[0.2,0.8],[0.6,0.1],[0.9,0.5]]`, `y = [1.2,-0.7,-0.5]`,
    /// `ℓ = 0.7, σ_f² = 1.3, σ_n² = 0.05` ⇒ `LML = -4.0519194033253331299`.
    #[test]
    fn lml_matches_the_mpmath_reference() {
        let (x, y, l, sf2, sn2) = golden_case();
        let lml = super::log_marginal_likelihood(&x, &y, l, sf2, sn2).unwrap();
        close(lml, -4.051_919_403_325_333_1, 1e-9, "LML");
    }

    /// THE GRADIENT GOLDEN (exact) plus a finite-difference cross-check.
    ///
    /// The analytic log-hyperparameter gradient at the golden point against the
    /// same 60-dps `mpmath` reference (which forms `∂K/∂θ` and the trace
    /// `½·tr((ααᵀ − K⁻¹)·∂K/∂θ)` symbolically), to `1e-9`. A **second,
    /// independent** detector — a central finite difference of the LML in log
    /// space — agrees with the analytic gradient to `1e-6`, so a bug in the
    /// closed form fails at least one of the two even if a constant were mis-typed
    /// in the mpmath transcription.
    ///
    /// mpmath gradient `[∂/∂ln ℓ, ∂/∂ln σ_f², ∂/∂ln σ_n²]`:
    /// `[-0.35521894613760481306, -0.20140750438646568858, -0.01993766837362224591]`.
    #[test]
    fn gradient_matches_the_reference_and_finite_difference() {
        let (x, y, l, sf2, sn2) = golden_case();
        let (lml, grad) = super::lml_and_gradient(&x, &y, l, sf2, sn2).unwrap();
        // The value is the same as the LML golden.
        close(lml, -4.051_919_403_325_333_1, 1e-9, "LML(grad)");

        let reference = [
            -0.355_218_946_137_604_81,
            -0.201_407_504_386_465_69,
            -0.019_937_668_373_622_246,
        ];
        for (k, (&g, &r)) in grad.iter().zip(reference.iter()).enumerate() {
            close(g, r, 1e-9, &format!("grad[{k}] vs mpmath"));
        }

        // Central finite difference in log space: an independent gradient oracle.
        let base = [l.ln(), sf2.ln(), sn2.ln()];
        let h = 1e-6;
        for k in 0..3 {
            let mut up = base;
            let mut down = base;
            up[k] += h;
            down[k] -= h;
            let fu = super::log_marginal_likelihood(&x, &y, up[0].exp(), up[1].exp(), up[2].exp())
                .unwrap();
            let fd =
                super::log_marginal_likelihood(&x, &y, down[0].exp(), down[1].exp(), down[2].exp())
                    .unwrap();
            let numeric = (fu - fd) / (2.0 * h);
            close(grad[k], numeric, 1e-6, &format!("grad[{k}] vs finite-diff"));
        }
    }

    /// `∂K/∂θ` in a form the golden can't sneak past: a wrong sign on the
    /// lengthscale partial (a classic transcription error) flips `grad[0]`, so its
    /// finite-difference cross-check would fail — asserted here directly so the
    /// bite is explicit.
    #[test]
    fn a_flipped_lengthscale_gradient_would_disagree_with_finite_difference() {
        let (x, y, l, sf2, sn2) = golden_case();
        let (_, grad) = super::lml_and_gradient(&x, &y, l, sf2, sn2).unwrap();
        let base = [l.ln(), sf2.ln(), sn2.ln()];
        let h = 1e-6;
        let mut up = base;
        let mut down = base;
        up[0] += h;
        down[0] -= h;
        let fu =
            super::log_marginal_likelihood(&x, &y, up[0].exp(), up[1].exp(), up[2].exp()).unwrap();
        let fd =
            super::log_marginal_likelihood(&x, &y, down[0].exp(), down[1].exp(), down[2].exp())
                .unwrap();
        let numeric = (fu - fd) / (2.0 * h);
        // The correct gradient matches; the flipped one is far off.
        assert!((grad[0] - numeric).abs() < 1e-6);
        assert!((-grad[0] - numeric).abs() > 1e-3);
    }

    /// The 14-point fixed dataset of the fitted-θ golden. Its LML has a **clear,
    /// dominant** optimum (a `scipy` L-BFGS-B multi-start finds it from 94% of
    /// random starts), and the median heuristic is genuinely bad on it: with
    /// `ℓ = 0.434` the covariance is near-singular, so the heuristic LML is a
    /// catastrophic `-179.17`, while the fitted `ℓ ≈ 0.024` de-correlates the
    /// points and lifts it to `-7.13` — a textbook case for fitting over the
    /// heuristic.
    fn fit_dataset() -> (Vec<Vec<f64>>, Vec<f64>) {
        let x = vec![
            vec![0.3848, 0.8597],
            vec![0.9442, 0.7028],
            vec![0.6336, 0.606],
            vec![0.2001, 0.3874],
            vec![0.259, 0.0746],
            vec![0.281, 0.4384],
            vec![0.4832, 0.8685],
            vec![0.5296, 0.5623],
            vec![0.4711, 0.6888],
            vec![0.5048, 0.8232],
            vec![0.9604, 0.8581],
            vec![0.3092, 0.5497],
            vec![0.6547, 0.9509],
            vec![0.9748, 0.4485],
        ];
        let y = vec![
            -0.1946, 0.1666, 0.0397, 0.099, -0.8509, -0.2785, 0.5612, -0.3275, 0.8258, 0.0553,
            0.2255, -0.0713, 0.1929, -0.443,
        ];
        (x, y)
    }

    /// MLE ≥ HEURISTIC (the monotonic guarantee) plus the near-optimality of the
    /// fit against an independent `scipy` reference.
    ///
    /// The multi-start includes the exact median-heuristic point and the ascent
    /// only accepts strict increases, so `LML(fitted) ≥ LML(heuristic)` holds *by
    /// construction* — asserted here as a hard `≥`. The fit is also shown to reach
    /// the LML optimum: a `scipy` L-BFGS-B multi-start over the same box maxes out
    /// at `-7.1335677825` (mpmath-confirmed), and the in-house fit lands within
    /// `0.1` of it, an enormous lift over the heuristic's `-179.1665239039`.
    #[test]
    fn fit_beats_the_heuristic_and_reaches_the_optimum() {
        let (x, y) = fit_dataset();
        // The heuristic lengthscale, computed by the exact shared helper.
        let median_l = super::super::heuristic_lengthscale(&x);
        close(
            median_l,
            0.433_898_755_471_826_63,
            1e-12,
            "median lengthscale",
        );

        let heuristic_lml = super::log_marginal_likelihood(&x, &y, median_l, 1.0, 1e-6).unwrap();
        close(heuristic_lml, -179.166_523_903_886_8, 1e-6, "heuristic LML");

        let fit = super::fit_hyperparameters(&x, &y, median_l, 12345);
        let fitted_lml = super::log_marginal_likelihood(
            &x,
            &y,
            fit.lengthscale,
            fit.signal_variance,
            fit.noise_variance,
        )
        .unwrap();

        // Monotonic: the fit never scores below the heuristic (here by ~172 nats).
        assert!(
            fitted_lml >= heuristic_lml,
            "MLE LML {fitted_lml} must be ≥ heuristic {heuristic_lml}"
        );
        // And it reaches the scipy/mpmath box optimum.
        let reference_max = -7.133_567_782_457_154;
        assert!(
            fitted_lml >= reference_max - 0.1,
            "MLE LML {fitted_lml} should reach the reference optimum {reference_max}"
        );
        assert!(
            fitted_lml <= reference_max + 1e-6,
            "MLE LML {fitted_lml} cannot exceed the box optimum {reference_max}"
        );
    }

    /// DETERMINISM: the fit is a pure function of `(data, seed)` — bit-identical
    /// hyperparameters on a repeat, and a different seed is free to move them.
    #[test]
    fn the_fit_is_bit_reproducible() {
        let (x, y) = fit_dataset();
        let median_l = super::super::heuristic_lengthscale(&x);
        let a = super::fit_hyperparameters(&x, &y, median_l, 777);
        let b = super::fit_hyperparameters(&x, &y, median_l, 777);
        assert_eq!(a.lengthscale.to_bits(), b.lengthscale.to_bits());
        assert_eq!(a.signal_variance.to_bits(), b.signal_variance.to_bits());
        assert_eq!(a.noise_variance.to_bits(), b.noise_variance.to_bits());
    }

    /// THE FIT PIN: the exact fitted bits on deterministic data, so a
    /// refactor of the optimizer's plumbing cannot move seeded GP-EI
    /// output unnoticed. The cases cover 1-, 2- and 5-dimensional inputs and
    /// starts that clamp to the box. The bits are `x86_64` Linux libm results,
    /// like the other digest pins.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn the_fit_is_pinned_bit_for_bit() {
        let cases: [(usize, usize, u64, [u64; 3]); 4] = [
            (
                24,
                1,
                3,
                [
                    0x4002_13a5_a9e9_8b7a,
                    0x3fe7_d727_77a5_9f4b,
                    0x3e45_798e_e230_8c2f,
                ],
            ),
            (
                40,
                2,
                7,
                [
                    0x400e_7730_224e_3cf1,
                    0x4004_6267_4187_5d14,
                    0x3e62_3554_bc10_07ae,
                ],
            ),
            (
                40,
                2,
                11,
                [
                    0x401f_0e50_9089_7240,
                    0x4042_e1f1_d4df_710d,
                    0x3e45_798e_e230_8c2f,
                ],
            ),
            (
                32,
                5,
                5,
                [
                    0x4028_45b8_d112_0c2d,
                    0x4069_19e3_c7b3_88b3,
                    0x3ea7_305c_9420_f400,
                ],
            ),
        ];
        for (n, d, seed, want) in cases {
            // A golden-ratio lattice with a shifted sphere: closed form, no RNG.
            let x: Vec<Vec<f64>> = (1..=n)
                .map(|i| {
                    (1..=d)
                        .map(|j| {
                            (f64::from(u32::try_from(i * j).unwrap()) * 0.618_033_988_749_895)
                                .fract()
                        })
                        .collect()
                })
                .collect();
            let raw: Vec<f64> = x
                .iter()
                .map(|row| row.iter().map(|v| (v - 0.3) * (v - 0.3)).sum())
                .collect();
            let mean = raw.iter().sum::<f64>() / f64::from(u32::try_from(n).unwrap());
            let y: Vec<f64> = raw.iter().map(|v| v - mean).collect();
            let median_l = super::super::heuristic_lengthscale(&x);
            let fit = super::fit_hyperparameters(&x, &y, median_l, seed);
            let got = [
                fit.lengthscale.to_bits(),
                fit.signal_variance.to_bits(),
                fit.noise_variance.to_bits(),
            ];
            assert_eq!(got, want, "n={n} d={d} seed={seed}: got {got:#018x?}");
        }
    }

    /// `HyperFit` defaults to `Mle`.
    #[test]
    fn hyperfit_defaults_to_mle() {
        assert_eq!(HyperFit::default(), HyperFit::Mle);
    }

    /// THE FALLBACK IDENTITY: when no start strictly beats the
    /// floor, `fit_hyperparameters` returns the heuristic triple **verbatim**, not
    /// a `exp(ln(x))` round-trip.
    ///
    /// The floor `best_lml` is measured at the RAW `(median_l, 1, 1e-6)`; the
    /// returned params must reproduce it bit-exactly, otherwise the fit could build
    /// a GP whose LML sits ~1 ULP *below* its own floor — breaking the "never
    /// scores below the heuristic" guarantee at the one point it is supposed to
    /// pin. `exp(ln(1e-6)) != 1e-6` (2 ULP), so the earlier log-space `best`
    /// carried exactly that drift; this pins it out. (The branch itself is
    /// practically unreachable — the optimizer improves `σ_f²`/`σ_n²` on any real
    /// data — which is why the drift was invisible and microscopic; the guard is on
    /// the hazard, not a synthesised trigger.)
    #[test]
    fn the_log_space_round_trip_the_fallback_avoids_is_lossy() {
        // The fallback returns the heuristic triple in LINEAR space verbatim, not
        // through `exp(ln(x))`, because that round-trip is lossy: were `best` still
        // held in log space, the fallback would build the GP at `exp(ln(1e-6))`,
        // ~2 ULP off `1e-6` and NOT bit-identical to `Gp::try_new`, so its LML would not
        // sit exactly on the floor the "never below the heuristic" guarantee is
        // stated against. This pins the round-trip hazard the fix removes. (The
        // branch is practically unreachable — the optimizer improves σ_f²/σ_n² on
        // any real data — so the drift stayed invisible and microscopic; the guard
        // is on the round-trip itself, not a synthesised trigger.)
        let noise = super::super::NOISE_FRACTION * super::super::SIGNAL_VARIANCE;
        assert_ne!(
            noise.ln().exp().to_bits(),
            noise.to_bits(),
            "exp(ln(1e-6)) must differ from 1e-6 — the drift the verbatim fallback avoids"
        );
    }

    /// The monotonic guarantee holds as a HARD `≥` across a spread of seeds, not
    /// just the one in the fitted-θ golden — the fit never scores below the raw
    /// heuristic floor regardless of which start wins.
    #[test]
    fn the_fit_never_scores_below_the_heuristic_floor() {
        let (x, y) = fit_dataset();
        let median_l = super::super::heuristic_lengthscale(&x);
        let floor = super::log_marginal_likelihood(&x, &y, median_l, 1.0, 1e-6).unwrap();
        for seed in 0..48u64 {
            let f = super::fit_hyperparameters(&x, &y, median_l, seed);
            let lml = super::log_marginal_likelihood(
                &x,
                &y,
                f.lengthscale,
                f.signal_variance,
                f.noise_variance,
            )
            .unwrap();
            assert!(
                lml >= floor,
                "seed {seed}: fitted LML {lml} fell below the heuristic floor {floor}"
            );
        }
    }
}
