//! The dense linear algebra CMA-ES needs, on [`faer`].
//!
//! This is the module that earns `faer` its place in the dependency graph (
//! in-house algorithms, `faer` as the **linalg floor** — pure Rust, no BLAS, no
//! system libraries, and no GPU, ever). CMA-ES needs one non-trivial
//! decomposition and only one: the **symmetric eigendecomposition** `C = B D² Bᵀ`
//! of the covariance matrix, which gives both the sampling transform `B·D` and
//! the step-size path's `C^(−1/2)`. Everything else here — symmetrization,
//! matrix–vector products, the `C^(−1/2)` assembly — is a handful of loops
//! written out locally, because writing them out is shorter and more obviously
//! deterministic than adapting a general-purpose matrix type.
//!
//! # Representation
//!
//! A `dim × dim` matrix is a `Vec<f64>` in **row-major** order: entry `(i, j)`
//! lives at `i * dim + j`. Every function here takes the dimension explicitly
//! and reads through [`slice::get`], so a slice whose length disagrees with
//! `dim` produces a wrong number, never an out-of-bounds panic. The callers
//! construct every matrix at `dim * dim`, and the state validator re-checks
//! that on restore, so the disagreement is unreachable — this is the belt, not the braces.
//!
//! # Determinism
//!
//! `faer` is pulled with `default-features = false`, which drops `rayon`: the
//! decomposition runs on [`faer::Par::Seq`], so its rounding cannot depend on
//! how many threads happen to be available. It remains a floating-point
//! computation whose SIMD kernel `pulp` selects at run time from the host CPU's
//! feature set, so bit-identical results are promised **for a given machine and
//! build**, which is exactly the scope of the CMA-ES reopen guarantee (a study
//! torn down and resumed continues bit for bit). Cross-architecture bit
//! equality is not promised by `faer` and is not promised here.

use faer::{Mat, Side};

/// The largest condition number `κ = λ_max / λ_min` the covariance may carry.
///
/// Beyond this the smallest axes are numerical noise: `C^(−1/2)` amplifies them
/// without bound, the sampling transform degenerates, and the next update can
/// produce infinities. Flooring the spectrum at `λ_max / MAX_CONDITION` is the
/// standard remedy (it is what Hansen's reference implementation does when its
/// `TolConditionCov` guard fires) and it is what keeps every number CMA-ES
/// persists finite.
pub(super) const MAX_CONDITION: f64 = 1e14;

/// A repaired symmetric eigendecomposition `C = B D² Bᵀ`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Decomposition {
    /// The orthonormal eigenvector basis `B`, row-major `dim × dim`.
    ///
    /// **Column** `j` is the eigenvector belonging to `scales[j]²`, so the
    /// sampling transform `B·D·z` is
    /// [`transform`](Decomposition::transform).
    pub basis: Vec<f64>,
    /// The axis scales `D` — the square roots of the eigenvalues, ascending.
    ///
    /// Every entry is strictly positive: the spectrum is floored at
    /// <code>λ_max / [MAX_CONDITION]</code> before the square root is taken.
    pub scales: Vec<f64>,
    /// The covariance rebuilt as `B D² Bᵀ`, present **only** when flooring
    /// actually changed the spectrum.
    ///
    /// The caller adopts it so that `C` and its decomposition never disagree:
    /// a repaired `D` describing an unrepaired `C` would reintroduce the
    /// near-singular direction on the next update.
    pub repaired: Option<Vec<f64>>,
}

impl Decomposition {
    /// The sampling transform `B·D` applied to `z`, i.e. `B·(D ∘ z)`.
    ///
    /// This is the whole reason the decomposition is kept: an offspring is
    /// `m + σ·B·D·z` for `z ~ N(0, I)`, which is a draw from `N(m, σ²C)`.
    pub(super) fn transform(&self, dim: usize, z: &[f64]) -> Vec<f64> {
        let scaled: Vec<f64> = (0..dim)
            .map(|j| self.scales.get(j).copied().unwrap_or(1.0) * z.get(j).copied().unwrap_or(0.0))
            .collect();
        mat_vec(&self.basis, dim, &scaled)
    }
}

/// The identity matrix of size `dim`, row-major.
pub(super) fn identity(dim: usize) -> Vec<f64> {
    let mut m = vec![0.0; dim.saturating_mul(dim)];
    for i in 0..dim {
        if let Some(slot) = m.get_mut(i * dim + i) {
            *slot = 1.0;
        }
    }
    m
}

/// Entry `(i, j)` of a row-major `dim × dim` matrix, or `0.0` if the slice is
/// shorter than `dim²` (unreachable — see the [module docs](self)).
pub(super) fn at(m: &[f64], dim: usize, i: usize, j: usize) -> f64 {
    m.get(i * dim + j).copied().unwrap_or(0.0)
}

/// Forces exact symmetry, in place: `m ← (m + mᵀ) / 2`.
///
/// The rank-one and rank-mu updates are symmetric in exact arithmetic but drift
/// by an ULP or two in floating point, and an asymmetric matrix handed to a
/// *self-adjoint* eigensolver is a silent lie — the solver reads one triangle
/// and the other triangle's information is discarded. Symmetrizing first makes
/// "the solver reads the lower triangle" harmless.
pub(super) fn symmetrize(m: &mut [f64], dim: usize) {
    for i in 0..dim {
        for j in (i + 1)..dim {
            let a = m.get(i * dim + j).copied().unwrap_or(0.0);
            let b = m.get(j * dim + i).copied().unwrap_or(0.0);
            let avg = f64::midpoint(a, b);
            if let Some(slot) = m.get_mut(i * dim + j) {
                *slot = avg;
            }
            if let Some(slot) = m.get_mut(j * dim + i) {
                *slot = avg;
            }
        }
    }
}

/// The matrix–vector product `m · v` for a row-major `dim × dim` matrix.
pub(super) fn mat_vec(m: &[f64], dim: usize, v: &[f64]) -> Vec<f64> {
    (0..dim)
        .map(|i| {
            (0..dim)
                .map(|j| at(m, dim, i, j) * v.get(j).copied().unwrap_or(0.0))
                .sum()
        })
        .collect()
}

/// The inverse square root `C^(−1/2) = B · diag(1/D) · Bᵀ`.
///
/// Recomputed rather than persisted: it is an exact function of `B` and `D`
/// through plain multiply-add loops in this crate, so a restored sampler
/// reproduces it bit for bit without re-running the eigensolver — which keeps
/// the state blob at `2·dim² + dim` floats instead of `3·dim²`.
pub(super) fn inv_sqrt(basis: &[f64], scales: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim.saturating_mul(dim)];
    for i in 0..dim {
        for j in 0..dim {
            let mut acc = 0.0;
            for k in 0..dim {
                let scale = scales.get(k).copied().unwrap_or(1.0);
                if scale > 0.0 {
                    acc += at(basis, dim, i, k) * at(basis, dim, j, k) / scale;
                }
            }
            if let Some(slot) = out.get_mut(i * dim + j) {
                *slot = acc;
            }
        }
    }
    out
}

/// `true` when every entry is finite — the invariant that keeps non-finite
/// floats out of the JSON state blob (a non-finite `f64` serializes as `null`
/// and restores as garbage).
pub(super) fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// The symmetric eigendecomposition `C = B D² Bᵀ`, with the spectrum floored so
/// the result is always positive definite.
///
/// Returns `None` when the decomposition cannot be trusted at all:
///
/// - `dim` is zero or the slice is not `dim × dim`;
/// - any entry of `cov` is non-finite;
/// - `faer`'s eigensolver fails to converge;
/// - any eigenvalue comes back non-finite, or the **largest** one is not
///   strictly positive (a covariance that has collapsed to zero carries no
///   direction to sample along, and no flooring can invent one).
///
/// Everything short of that is *repaired* rather than refused: eigenvalues
/// below <code>λ_max / [MAX_CONDITION]</code> are raised to that floor and the caller is
/// handed a rebuilt `C` in [`Decomposition::repaired`]. `None` is the caller's
/// cue to reset the covariance to the identity — never to panic and never to
/// keep a `NaN`.
pub(super) fn decompose(cov: &[f64], dim: usize) -> Option<Decomposition> {
    if dim == 0 || cov.len() != dim.checked_mul(dim)? || !all_finite(cov) {
        return None;
    }

    // `Mat::from_fn` sizes the matrix from `dim` itself, so it is square by
    // construction — which is what `self_adjoint_eigen`'s own square assertion
    // wants, and why that assertion is not a reachable panic here.
    let matrix = Mat::from_fn(dim, dim, |i, j| at(cov, dim, i, j));
    let eigen = matrix.self_adjoint_eigen(Side::Lower).ok()?;
    let spectrum = eigen.S();
    let vectors = eigen.U();

    let mut eigenvalues: Vec<f64> = (0..dim).map(|i| spectrum[i]).collect();
    let repaired = repair_eigenvalues(&mut eigenvalues)?;
    let vector_values = eigenvector_values(dim, |i, j| vectors[(i, j)]);
    if !all_finite(&vector_values) {
        return None;
    }
    let basis = vector_values;
    let scales = axis_scales(&eigenvalues)?;

    // Rebuild `C` from the floored spectrum only when flooring actually moved
    // it: an untouched spectrum must leave `C` bit-identical, or a decomposition
    // would silently perturb a study that had nothing wrong with it.
    let rebuilt = repaired.then(|| rebuild_covariance(&basis, &eigenvalues, dim));

    Some(Decomposition {
        basis,
        scales,
        repaired: rebuilt,
    })
}

fn eigenvector_values(dim: usize, mut value_at: impl FnMut(usize, usize) -> f64) -> Vec<f64> {
    let mut values = Vec::with_capacity(dim * dim);
    for i in 0..dim {
        for j in 0..dim {
            values.push(value_at(i, j));
        }
    }
    values
}

fn repair_eigenvalues(eigenvalues: &mut [f64]) -> Option<bool> {
    if !all_finite(eigenvalues) {
        return None;
    }
    // `faer` returns the eigenvalues in nondecreasing order; take the maximum
    // by scan anyway so the guard does not rest on that ordering.
    let largest = eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !largest.is_finite() || largest <= 0.0 {
        return None;
    }
    let floor = largest / MAX_CONDITION;
    let mut repaired = false;
    for value in eigenvalues {
        if *value < floor {
            *value = floor;
            repaired = true;
        }
    }
    Some(repaired)
}

fn axis_scales(eigenvalues: &[f64]) -> Option<Vec<f64>> {
    let scales: Vec<f64> = eigenvalues.iter().map(|v| v.sqrt()).collect();
    if !all_finite(&scales) || scales.iter().any(|s| *s <= 0.0) {
        None
    } else {
        Some(scales)
    }
}

fn rebuild_covariance(basis: &[f64], eigenvalues: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut acc = 0.0;
            for k in 0..dim {
                acc += at(basis, dim, i, k)
                    * at(basis, dim, j, k)
                    * eigenvalues.get(k).copied().unwrap_or(0.0);
            }
            if let Some(slot) = out.get_mut(i * dim + j) {
                *slot = acc;
            }
        }
    }
    symmetrize(&mut out, dim);
    out
}

#[cfg(test)]
mod tests {
    use super::{eigenvector_values, rebuild_covariance};

    #[test]
    fn eigenvector_values_handles_zero_dimension_without_sampling() {
        let mut sampled = false;
        let values = eigenvector_values(0, |_, _| {
            sampled = true;
            0.0
        });

        assert_eq!(values, Vec::<f64>::new());
        assert!(!sampled);
    }

    #[test]
    fn rebuilding_diagonal_covariance_does_not_add_an_offset() {
        let basis = [1.0, 0.0, 0.0, 1.0];
        let covariance = rebuild_covariance(&basis, &[2.0, 3.0], 2);

        assert_eq!(covariance, [2.0, 0.0, 0.0, 3.0]);
    }
}
