//! The extended ZDT/DTLZ suite: ZDT3, ZDT4, ZDT6 and DTLZ1, DTLZ3–DTLZ7.
//!
//! Each problem is a [`MoProblem`] like the four oracle fixtures — a boxed
//! continuous domain, an analytic true front, a fixed hypervolume reference —
//! so [`run`](super::run) and every [`MoReport`](super::MoReport) metric work on
//! it unchanged. What this module adds is the per-problem knowledge:
//!
//! | Problem | Objectives | True front | What it adds |
//! |---|---|---|---|
//! | [`MoProblem::try_new_with_zdt3`] | 2 | five **disconnected** arcs of `f₂ = 1 − √f₁ − f₁·sin(10πf₁)` | a front with gaps: a diversity mechanism must keep every arc alive |
//! | [`MoProblem::try_new_with_zdt4`] | 2 | convex, `f₂ = 1 − √f₁` | `21ⁿ⁻¹` local fronts (`21⁹` at `n = 10`; a Rastrigin `g`): the multimodality test |
//! | [`MoProblem::try_new_with_zdt6`] | 2 | concave, `f₂ = 1 − f₁²`, `f₁ ≥ 0.2808` | a biased, non-uniform mapping from the decision space to the front |
//! | [`MoProblem::try_new_with_dtlz1`] | 3 | the simplex `Σ fᵢ = ½` | a linear front behind `11ᵏ − 1` local fronts |
//! | [`MoProblem::try_new_with_dtlz3`] | 3 | the unit sphere octant | DTLZ2's front behind DTLZ1's multimodal `g` |
//! | [`MoProblem::try_new_with_dtlz4`] | 3 | the unit sphere octant | `xᵢ¹⁰⁰` crowds the decision space onto the front's edges: a density bias |
//! | [`MoProblem::try_new_with_dtlz5`] | 3 | a **degenerate** quarter circle on the sphere | a one-dimensional front embedded in three objectives |
//! | [`MoProblem::try_new_with_dtlz6`] | 3 | the same quarter circle | DTLZ5 with the hard `g = Σ xᵢ^0.1` |
//! | [`MoProblem::try_new_with_dtlz7`] | 3 | four **disconnected** patches | a disconnected surface front |
//!
//! The formulae are in-house from the original papers: E. Zitzler,
//! K. Deb and L. Thiele, "Comparison of Multiobjective Evolutionary
//! Algorithms: Empirical Results", *Evolutionary Computation* 8(2), 2000 (ZDT);
//! and K. Deb, L. Thiele, M. Laumanns and E. Zitzler, "Scalable Test Problems
//! for Evolutionary Multiobjective Optimization", in *Evolutionary
//! Multiobjective Optimization*, Springer, 2005 (DTLZ). Every DTLZ problem is
//! built with `m = 3` objectives, matching [`MoProblem::try_new_with_dtlz2`].
//!
//! The front constants (the ZDT3 and DTLZ7 segment ends, ZDT6's smallest
//! `f₁`) are numerical roots, not closed forms; the tests re-derive each one by
//! scanning the front's defining function, so a typo cannot survive.

use super::mo_problem::{FrontSurface, Kind, MoProblem, TrueFront};
use atune_core::{Error, Result};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// The `f₁` intervals of ZDT3's true front: where `1 − √f₁ − f₁·sin(10πf₁)`
/// reaches a new running minimum. Each interval ends at a local minimum of that
/// function and starts where it falls back to the previous interval's minimum.
const ZDT3_SEGMENTS: [(f64, f64); 5] = [
    (0.0, 0.083_001_536_6),
    (0.182_228_728_0, 0.257_762_363_7),
    (0.409_313_674_8, 0.453_882_104_6),
    (0.618_396_794_4, 0.652_511_703_2),
    (0.823_331_798_3, 0.851_832_865_8),
];

/// ZDT6's smallest attainable `f₁ = 1 − exp(−4x₀)·sin⁶(6πx₀)`, at
/// `x₀ ≈ 0.0815`: the left end of its true front.
const ZDT6_F1_MIN: f64 = 0.280_775_318_8;

/// The per-objective intervals of DTLZ7's true front: where
/// `q(f) = f·(1 + sin(3πf))` reaches a new running maximum. The front is the
/// product of these intervals in `(f₁, f₂)`, because `f₃ = 6 − q(f₁) − q(f₂)` on
/// it is separable.
const DTLZ7_SEGMENTS: [(f64, f64); 2] =
    [(0.0, 0.251_411_836_9), (0.631_626_530_7, 0.859_400_857_1)];

/// A suite problem's constructor, taking its decision-space dimension.
type Build = fn(usize) -> Result<MoProblem>;

/// The whole ZDT/DTLZ family in [`MoProblem::suite`] order: each problem's
/// name, its canonical decision-space dimension, and its constructor. The one
/// source of those dimensions, for the suite and for name lookups alike.
const SUITE: [(&str, usize, Build); 12] = [
    ("zdt1", 30, MoProblem::try_new_with_zdt1),
    ("zdt2", 30, MoProblem::try_new_with_zdt2),
    ("zdt3", 30, MoProblem::try_new_with_zdt3),
    ("zdt4", 10, MoProblem::try_new_with_zdt4),
    ("zdt6", 10, MoProblem::try_new_with_zdt6),
    ("dtlz1", 7, MoProblem::try_new_with_dtlz1),
    ("dtlz2", 12, MoProblem::try_new_with_dtlz2),
    ("dtlz3", 12, MoProblem::try_new_with_dtlz3),
    ("dtlz4", 12, MoProblem::try_new_with_dtlz4),
    ("dtlz5", 12, MoProblem::try_new_with_dtlz5),
    ("dtlz6", 12, MoProblem::try_new_with_dtlz6),
    ("dtlz7", 22, MoProblem::try_new_with_dtlz7),
];

/// DTLZ4's meta-variable exponent `α`, the papers' value.
const DTLZ4_ALPHA: f64 = 100.0;

/// The side of the `(u, v)` lattice a surface front is sampled on — `64²`
/// samples, the density [`octant_lattice`] uses for DTLZ2.
const SURFACE_STEPS: usize = 64;

/// The side of the `(u, v)` lattice a surface front's IGD target set is taken
/// on: `12² = 144`, about [`REFERENCE_SET_SIZE`](super::mo_problem::REFERENCE_SET_SIZE).
const SURFACE_REFERENCE_STEPS: usize = 12;

/// The divisions of the simplex lattice DTLZ1's front is sampled on:
/// `(63 + 1)(63 + 2)/2 = 2080` points.
const SIMPLEX_DIVISIONS: usize = 63;

/// The simplex lattice divisions for DTLZ1's IGD target set:
/// `(15 + 1)(15 + 2)/2 = 136` points, about [`REFERENCE_SET_SIZE`](super::mo_problem::REFERENCE_SET_SIZE).
const SIMPLEX_REFERENCE_DIVISIONS: usize = 15;

/// How many damped Gauss–Newton steps refine the nearest surface point.
///
/// Near the front the residual is small and Gauss–Newton converges
/// quadratically, so a handful of steps reach rounding level; the cap only
/// bounds the work on a far-off point, where every accepted step still
/// shrinks the distance.
const SURFACE_REFINEMENTS: usize = 40;

/// How many times a rejected Gauss–Newton step is halved before the
/// refinement stops: `2⁻³⁰` is below the parametrization's resolution.
const STEP_HALVINGS: usize = 30;

/// The finite-difference width for the surface Jacobian, in parameter units.
const JACOBIAN_STEP: f64 = 1e-7;

/// Which extended problem a [`MoProblem`] evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SuiteKind {
    /// ZDT3: ZDT1's `g`, `f₂ = g·(1 − √(f₁/g) − (f₁/g)·sin(10πf₁))`.
    Zdt3,
    /// ZDT4: `f₂ = g·(1 − √(f₁/g))` with a Rastrigin `g`.
    Zdt4,
    /// ZDT6: a biased `f₁`, `g = 1 + 9·mean(x₁..)^¼`, `f₂ = g·(1 − (f₁/g)²)`.
    Zdt6,
    /// DTLZ1: a linear front, a multimodal `g`.
    Dtlz1,
    /// DTLZ3: DTLZ2's spherical front, DTLZ1's multimodal `g`.
    Dtlz3,
    /// DTLZ4: DTLZ2 with `xᵢ ↦ xᵢ^α` on the position variables.
    Dtlz4,
    /// DTLZ5: a degenerate (curve) front on the sphere.
    Dtlz5,
    /// DTLZ6: DTLZ5 with `g = Σ xᵢ^0.1`.
    Dtlz6,
    /// DTLZ7: a disconnected surface front.
    Dtlz7,
}

impl SuiteKind {
    /// The objective vector at decision vector `x`.
    ///
    /// Short vectors read missing coordinates as `NaN`, so a malformed point
    /// evaluates to `NaN` objectives rather than panicking.
    pub(super) fn evaluate(self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::Zdt3 => evaluate_zdt3(x),
            Self::Zdt4 => evaluate_zdt4(x),
            Self::Zdt6 => evaluate_zdt6(x),
            Self::Dtlz1 => evaluate_dtlz1(x),
            Self::Dtlz3 => evaluate_dtlz3(x),
            Self::Dtlz4 => evaluate_dtlz4(x),
            Self::Dtlz5 => evaluate_dtlz5(x),
            Self::Dtlz6 => evaluate_dtlz6(x),
            Self::Dtlz7 => evaluate_dtlz7(x),
        }
    }

    /// The distance to the true front where it is closed-form: DTLZ1's simplex
    /// (a Euclidean projection) and the DTLZ3/DTLZ4 sphere (`|‖f‖ − 1|`).
    /// `None` for the fronts measured by scanning.
    ///
    /// `values` is already checked finite and of the right arity.
    pub(super) fn closed_form_distance(self, values: &[f64]) -> Option<f64> {
        match self {
            Self::Dtlz1 => Some(super::mo_problem::euclid(
                values,
                &project_onto_simplex(values, 0.5),
            )),
            Self::Dtlz3 | Self::Dtlz4 => {
                let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
                Some((norm - 1.0).abs())
            }
            Self::Zdt3 | Self::Zdt4 | Self::Zdt6 | Self::Dtlz5 | Self::Dtlz6 | Self::Dtlz7 => None,
        }
    }

    /// A generous hypervolume reference: each objective's **analytic upper
    /// bound** over the box (ZDT's `f₁` and DTLZ7's position objectives get the
    /// conventional `1.1`), so every evaluated point encloses volume.
    ///
    /// The bounds come straight from the formulae: ZDT4's `g ≤ 1 + 45(n − 1)`,
    /// DTLZ1/DTLZ3's `g ≤ 225k` (each term `(x − ½)² − cos(…) ≤ 1.25`),
    /// DTLZ4/DTLZ5's `g ≤ k/4`, DTLZ6's `g ≤ k`, DTLZ7's `(1 + g)·h ≤ 11·3`.
    pub(super) fn wide_reference(self, dim: usize) -> Vec<f64> {
        let k = super::mo_problem::exact_count(dim.saturating_sub(2));
        let tail = super::mo_problem::exact_count(dim.saturating_sub(1));
        match self {
            Self::Zdt3 => vec![1.1, 11.0],
            Self::Zdt4 => vec![1.1, 45.0f64.mul_add(tail, 1.0)],
            Self::Zdt6 => vec![1.1, 10.0],
            Self::Dtlz1 => vec![0.5 * 225.0f64.mul_add(k, 1.0); 3],
            Self::Dtlz3 => vec![225.0f64.mul_add(k, 1.0); 3],
            Self::Dtlz4 | Self::Dtlz5 => vec![0.25f64.mul_add(k, 1.0); 3],
            Self::Dtlz6 => vec![1.0 + k; 3],
            Self::Dtlz7 => vec![1.1, 1.1, 33.0],
        }
    }
}

fn evaluate_zdt3(x: &[f64]) -> Vec<f64> {
    let f1 = at(x, 0);
    let g = super::mo_problem::zdt_g(x);
    let ratio = f1 / g;
    let h = ratio.mul_add(-(10.0 * PI * f1).sin(), 1.0 - ratio.sqrt());
    vec![f1, g * h]
}

fn evaluate_zdt4(x: &[f64]) -> Vec<f64> {
    let f1 = at(x, 0);
    let rest = tail(x, 1);
    if rest.is_empty() {
        return vec![f1, f64::NAN];
    }
    let g = 1.0
        + rest
            .iter()
            .map(|v| v.mul_add(*v, 10.0 - 10.0 * (4.0 * PI * v).cos()))
            .sum::<f64>();
    vec![f1, g * (1.0 - (f1 / g).sqrt())]
}

fn evaluate_zdt6(x: &[f64]) -> Vec<f64> {
    let x0 = at(x, 0);
    let rest = tail(x, 1);
    if rest.is_empty() {
        return vec![f64::NAN, f64::NAN];
    }
    let f1 = 1.0 - (-4.0 * x0).exp() * (6.0 * PI * x0).sin().powi(6);
    let mean = rest.iter().sum::<f64>() / super::mo_problem::count(rest.len());
    let g = 9.0f64.mul_add(mean.powf(0.25), 1.0);
    let ratio = f1 / g;
    vec![f1, g * ratio.mul_add(-ratio, 1.0)]
}

fn evaluate_dtlz1(x: &[f64]) -> Vec<f64> {
    let (x0, x1) = (at(x, 0), at(x, 1));
    let half = 0.5 * (1.0 + multimodal_g(tail(x, 2)));
    vec![half * x0 * x1, half * x0 * (1.0 - x1), half * (1.0 - x0)]
}

fn evaluate_dtlz3(x: &[f64]) -> Vec<f64> {
    sphere(
        at(x, 0) * FRAC_PI_2,
        at(x, 1) * FRAC_PI_2,
        1.0 + multimodal_g(tail(x, 2)),
    )
}

fn evaluate_dtlz4(x: &[f64]) -> Vec<f64> {
    sphere(
        at(x, 0).powf(DTLZ4_ALPHA) * FRAC_PI_2,
        at(x, 1).powf(DTLZ4_ALPHA) * FRAC_PI_2,
        1.0 + squared_g(tail(x, 2)),
    )
}

fn evaluate_dtlz5(x: &[f64]) -> Vec<f64> {
    evaluate_degenerate_dtlz(x, squared_g(tail(x, 2)))
}

fn evaluate_dtlz6(x: &[f64]) -> Vec<f64> {
    evaluate_degenerate_dtlz(x, tail(x, 2).iter().map(|v| v.powf(0.1)).sum())
}

fn evaluate_degenerate_dtlz(x: &[f64], g: f64) -> Vec<f64> {
    // θ₁ = π/(4(1 + g))·(1 + 2g·x₁): exactly π/4 on the front (g = 0).
    let theta1 = FRAC_PI_4 / (1.0 + g) * (2.0 * g).mul_add(at(x, 1), 1.0);
    sphere(at(x, 0) * FRAC_PI_2, theta1, 1.0 + g)
}

fn evaluate_dtlz7(x: &[f64]) -> Vec<f64> {
    let (f1, f2) = (at(x, 0), at(x, 1));
    let rest = tail(x, 2);
    if rest.is_empty() {
        return vec![f1, f2, f64::NAN];
    }
    let g = 9.0f64.mul_add(
        rest.iter().sum::<f64>() / super::mo_problem::count(rest.len()),
        1.0,
    );
    let h = 3.0 - (dtlz7_q(f1) + dtlz7_q(f2)) / (1.0 + g);
    vec![f1, f2, (1.0 + g) * h]
}

fn at(x: &[f64], index: usize) -> f64 {
    x.get(index).copied().unwrap_or(f64::NAN)
}

fn tail(x: &[f64], from: usize) -> &[f64] {
    x.get(from..).unwrap_or(&[])
}

/// DTLZ1/DTLZ3's multimodal distance function,
/// `g = 100·(k + Σ ((xᵢ − ½)² − cos(20π(xᵢ − ½))))`: zero exactly at `xᵢ = ½`.
fn multimodal_g(distance: &[f64]) -> f64 {
    let sum: f64 = distance
        .iter()
        .map(|v| {
            let centred = v - 0.5;
            centred.mul_add(centred, -(20.0 * PI * centred).cos())
        })
        .sum();
    100.0 * (super::mo_problem::exact_count(distance.len()) + sum)
}

/// DTLZ2/DTLZ4/DTLZ5's distance function, `g = Σ (xᵢ − ½)²`.
fn squared_g(distance: &[f64]) -> f64 {
    distance.iter().map(|v| (v - 0.5) * (v - 0.5)).sum()
}

/// The three-objective spherical map at angles `(θ₀, θ₁)` and radius `r`:
/// `(r·cos θ₀·cos θ₁, r·cos θ₀·sin θ₁, r·sin θ₀)`.
fn sphere(theta0: f64, theta1: f64, radius: f64) -> Vec<f64> {
    vec![
        radius * theta0.cos() * theta1.cos(),
        radius * theta0.cos() * theta1.sin(),
        radius * theta0.sin(),
    ]
}

/// DTLZ7's per-objective term `q(f) = f·(1 + sin(3πf))`.
fn dtlz7_q(f: f64) -> f64 {
    f * (1.0 + (3.0 * PI * f).sin())
}

/// Maps `u ∈ [0, 1]` onto a union of disjoint intervals in proportion to their
/// lengths — the parametrization of a disconnected front.
fn onto_segments(u: f64, segments: &[(f64, f64)]) -> f64 {
    let total: f64 = segments.iter().map(|(low, high)| high - low).sum();
    let mut along = u.clamp(0.0, 1.0) * total;
    for (low, high) in segments {
        let length = high - low;
        if along <= length {
            return low + along;
        }
        along -= length;
    }
    segments.last().map_or(f64::NAN, |(_, high)| *high)
}

/// The Euclidean projection of `values` onto the simplex
/// `{y ≥ 0, Σ yᵢ = total}` — the sort-and-threshold algorithm of W. Wang and
/// M. Á. Carreira-Perpiñán, "Projection onto the probability simplex: An
/// efficient algorithm with a simple proof, and an application",
/// arXiv:1309.1541, 2013.
fn project_onto_simplex(values: &[f64], total: f64) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let mut running = 0.0;
    let mut threshold = 0.0;
    for (index, value) in sorted.iter().enumerate() {
        running += value;
        let candidate = (running - total) / super::mo_problem::count(index + 1);
        if value - candidate > 0.0 {
            threshold = candidate;
        }
    }
    values.iter().map(|v| (v - threshold).max(0.0)).collect()
}

/// A surface front sampled on a row-major `steps × steps` `(u, v)` lattice.
fn surface_lattice(surface: FrontSurface, steps: usize) -> Vec<Vec<f64>> {
    let last = steps.saturating_sub(1);
    let mut points = Vec::with_capacity(steps * steps);
    for i in 0..steps {
        for j in 0..steps {
            points.push(surface(
                super::mo_problem::fraction(i, last),
                super::mo_problem::fraction(j, last),
            ));
        }
    }
    points
}

/// The three-objective simplex `{f ≥ 0, Σ fᵢ = ½}` on an even lattice with
/// `divisions` steps per edge (the Das–Dennis construction): every point is
/// `(i, j, divisions − i − j)/(2·divisions)`.
fn simplex_lattice(divisions: usize) -> Vec<Vec<f64>> {
    let mut points = Vec::with_capacity((divisions + 1) * (divisions + 2) / 2);
    for i in 0..=divisions {
        for j in 0..=divisions - i {
            points.push(vec![
                0.5 * super::mo_problem::fraction(i, divisions),
                0.5 * super::mo_problem::fraction(j, divisions),
                0.5 * super::mo_problem::fraction(divisions - i - j, divisions),
            ]);
        }
    }
    points
}

/// Refines a scanned nearest point on a surface front by damped Gauss–Newton
/// on the surface's own `(u, v)` parametrization, starting from lattice node
/// `nearest` (whose distance is `best`) of the row-major `steps × steps`
/// lattice. Returns the smallest distance found, never more than `best`.
///
/// Gauss–Newton rather than a coordinate or pattern search because a surface
/// front like DTLZ7's is steep in one objective, so the distance has a narrow
/// diagonal valley in `(u, v)` that axis-aligned moves cross only by
/// zig-zagging. The Jacobian is a central difference (one-sided at the box
/// edge); a step that does not reduce the distance is halved, and the
/// iterate is clamped to `[0, 1]²`.
pub(super) fn refine_on_surface(
    values: &[f64],
    surface: FrontSurface,
    steps: usize,
    nearest: usize,
    mut best: f64,
) -> f64 {
    let side = steps.max(1);
    let last = side - 1;
    let (mut u, mut v) = (
        super::mo_problem::fraction(nearest / side, last),
        super::mo_problem::fraction(nearest % side, last),
    );
    for _ in 0..SURFACE_REFINEMENTS {
        let residual: Vec<f64> = surface(u, v)
            .iter()
            .zip(values)
            .map(|(on, target)| on - target)
            .collect();
        let d_u = partial(|t| surface(t, v), u);
        let d_v = partial(|t| surface(u, t), v);
        let (uu, uv, vv) = (dot(&d_u, &d_u), dot(&d_u, &d_v), dot(&d_v, &d_v));
        let (g_u, g_v) = (dot(&d_u, &residual), dot(&d_v, &residual));
        let det = uu.mul_add(vv, -uv * uv);
        if !(det.is_finite() && det > f64::EPSILON * uu.max(vv) * uu.max(vv)) {
            break;
        }
        let step_u = -vv.mul_add(g_u, -uv * g_v) / det;
        let step_v = -uu.mul_add(g_v, -uv * g_u) / det;
        let mut scale = 1.0_f64;
        let mut accepted = false;
        for _ in 0..STEP_HALVINGS {
            let (cu, cv) = (
                scale.mul_add(step_u, u).clamp(0.0, 1.0),
                scale.mul_add(step_v, v).clamp(0.0, 1.0),
            );
            let distance = super::mo_problem::euclid(values, &surface(cu, cv));
            if distance < best {
                best = distance;
                (u, v) = (cu, cv);
                accepted = true;
                break;
            }
            scale *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    best
}

/// The derivative of a vector function of one parameter at `t ∈ [0, 1]`: a
/// central difference, or a one-sided one where the stencil would leave the
/// interval.
fn partial(along: impl Fn(f64) -> Vec<f64>, t: f64) -> Vec<f64> {
    let low = (t - JACOBIAN_STEP).max(0.0);
    let high = (t + JACOBIAN_STEP).min(1.0);
    let width = high - low;
    along(high)
        .iter()
        .zip(along(low))
        .map(|(up, down)| (up - down) / width)
        .collect()
}

/// The dot product of two equal-length vectors.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The nadir of a sampled front plus 10 % of its span in each objective — the
/// literature's reference convention, which reproduces the fixtures'
/// hand-written `1.1` wherever the front spans `[0, 1]`.
fn padded_nadir(samples: &[Vec<f64>], n_objectives: usize) -> Vec<f64> {
    (0..n_objectives)
        .map(|objective| {
            let (low, high) = samples
                .iter()
                .filter_map(|point| point.get(objective))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| {
                    (low.min(*v), high.max(*v))
                });
            0.1f64.mul_add(high - low, high)
        })
        .collect()
}

/// The `InvalidSpace` error for a dimension below a problem's minimum.
fn too_few_dimensions(problem: &str, dim: usize, minimum: usize) -> Error {
    Error::InvalidSpace(format!(
        "{problem} needs at least {minimum} decision variables, got {dim}"
    ))
}

impl MoProblem {
    /// Builds an extended-suite problem: checks `dim`, and derives the
    /// hypervolume reference from the front.
    fn try_new_with_suite_definition(
        which: SuiteKind,
        label: &str,
        ranges: &[(f64, f64)],
        minimum_dim: usize,
        n_objectives: usize,
        front: TrueFront,
    ) -> Result<Self> {
        if ranges.len() < minimum_dim {
            return Err(too_few_dimensions(label, ranges.len(), minimum_dim));
        }
        let reference = padded_nadir(&front.samples, n_objectives);
        Self::try_new_with_definition(
            Kind::Suite(which),
            &format!("{label}-{}d", ranges.len()),
            ranges,
            n_objectives,
            front,
            reference,
        )
    }

    /// The front of a surface parametrization, sampled at both densities.
    fn surface_front(surface: FrontSurface) -> TrueFront {
        TrueFront {
            samples: surface_lattice(surface, SURFACE_STEPS),
            curve: None,
            surface: Some((surface, SURFACE_STEPS)),
            reference_set: surface_lattice(surface, SURFACE_REFERENCE_STEPS),
        }
    }

    /// The spherical octant front DTLZ3 and DTLZ4 share with
    /// [`dtlz2`](MoProblem::try_new_with_dtlz2); the distance to it is closed-form.
    fn octant_front() -> TrueFront {
        TrueFront {
            samples: super::mo_problem::octant_lattice(SURFACE_STEPS),
            curve: None,
            surface: None,
            reference_set: super::mo_problem::octant_lattice(SURFACE_REFERENCE_STEPS),
        }
    }

    /// The whole continuous ZDT/DTLZ family at the canonical dimensions of the
    /// original papers: ZDT1–ZDT3 at `n = 30`, ZDT4 and ZDT6 at `n = 10`, and,
    /// with `m = 3` objectives (`n = m + k − 1`), DTLZ1 at `k = 5`, DTLZ2–DTLZ6
    /// at `k = 10` and DTLZ7 at `k = 20`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a schema is malformed — never, for these fixed
    /// dimensions.
    pub fn suite() -> Result<Vec<Self>> {
        SUITE.iter().map(|&(_, dim, build)| build(dim)).collect()
    }

    /// The canonical decision-space dimension of the suite problem `name`
    /// (`"zdt1"` … `"dtlz7"`), the one [`suite`](Self::suite) builds it at;
    /// `None` for a name outside the suite.
    #[must_use]
    pub fn canonical_dim(name: &str) -> Option<usize> {
        SUITE
            .iter()
            .find(|&&(known, _, _)| known == name)
            .map(|&(_, dim, _)| dim)
    }

    /// Builds the suite problem `name` (`"zdt1"` … `"dtlz7"`) in `dim`
    /// dimensions; `None` for a name outside the suite.
    ///
    /// # Errors
    ///
    /// The inner [`Error::InvalidSpace`] if `dim` is too small for the problem.
    pub fn named(name: &str, dim: usize) -> Option<Result<Self>> {
        SUITE
            .iter()
            .find(|&&(known, _, _)| known == name)
            .map(|&(_, _, build)| build(dim))
    }

    /// **ZDT3** in `dim` dimensions over `[0, 1]^dim` (Zitzler, Deb and Thiele
    /// 2000).
    ///
    /// `f₁ = x₀`, ZDT1's `g = 1 + 9·mean(x₁..)`, and
    /// `f₂ = g·(1 − √(f₁/g) − (f₁/g)·sin(10πf₁))`. On the Pareto set (`g = 1`)
    /// the curve `f₂ = 1 − √f₁ − f₁·sin(10πf₁)` oscillates, and only the five
    /// arcs where it reaches a new minimum are non-dominated: the front is
    /// **disconnected**, `f₁ ∈ [0, 0.0830] ∪ [0.1822, 0.2578] ∪ [0.4093, 0.4539]
    /// ∪ [0.6184, 0.6525] ∪ [0.8233, 0.8518]`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 2`.
    pub fn try_new_with_zdt3(dim: usize) -> Result<Self> {
        /// The five arcs, parametrized in proportion to their `f₁` lengths.
        fn curve(u: f64) -> Vec<f64> {
            let f1 = onto_segments(u, &ZDT3_SEGMENTS);
            vec![f1, f1.mul_add(-(10.0 * PI * f1).sin(), 1.0 - f1.sqrt())]
        }
        Self::try_new_with_suite_definition(
            SuiteKind::Zdt3,
            "zdt3",
            &vec![(0.0, 1.0); dim],
            2,
            2,
            TrueFront::new(curve),
        )
    }

    /// **ZDT4** in `dim` dimensions (Zitzler, Deb and Thiele 2000): `x₀ ∈ [0, 1]`,
    /// `x₁.. ∈ [−5, 5]`.
    ///
    /// `f₁ = x₀`, `g = 1 + 10(n − 1) + Σ_{i≥1} (xᵢ² − 10·cos(4πxᵢ))`,
    /// `f₂ = g·(1 − √(f₁/g))`. The Rastrigin `g` puts `21^(n−1)` local fronts in
    /// front of the global one; that global front (`x₁.. = 0`, `g = 1`) is
    /// ZDT1's `f₂ = 1 − √f₁`, `f₁ ∈ [0, 1]`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 2`.
    pub fn try_new_with_zdt4(dim: usize) -> Result<Self> {
        /// The convex front `f₂ = 1 − √f₁`.
        fn curve(u: f64) -> Vec<f64> {
            vec![u, 1.0 - u.sqrt()]
        }
        let mut ranges = vec![(-5.0, 5.0); dim];
        if let Some(first) = ranges.first_mut() {
            *first = (0.0, 1.0);
        }
        Self::try_new_with_suite_definition(
            SuiteKind::Zdt4,
            "zdt4",
            &ranges,
            2,
            2,
            TrueFront::new(curve),
        )
    }

    /// **ZDT6** in `dim` dimensions over `[0, 1]^dim` (Zitzler, Deb and Thiele
    /// 2000).
    ///
    /// `f₁ = 1 − exp(−4x₀)·sin⁶(6πx₀)`, `g = 1 + 9·(mean(x₁..))^¼`,
    /// `f₂ = g·(1 − (f₁/g)²)`. The Pareto set is `x₁.. = 0`, and the front is
    /// the concave `f₂ = 1 − f₁²` for `f₁ ∈ [0.2808, 1]` — reached through a
    /// map that crowds solutions towards `f₁ = 1`, so uniform sampling of the
    /// decision space is non-uniform on the front.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 2`.
    pub fn try_new_with_zdt6(dim: usize) -> Result<Self> {
        /// The concave front `f₂ = 1 − f₁²` over `f₁ ∈ [ZDT6_F1_MIN, 1]`.
        fn curve(u: f64) -> Vec<f64> {
            let f1 = (1.0 - ZDT6_F1_MIN).mul_add(u, ZDT6_F1_MIN);
            vec![f1, f1.mul_add(-f1, 1.0)]
        }
        Self::try_new_with_suite_definition(
            SuiteKind::Zdt6,
            "zdt6",
            &vec![(0.0, 1.0); dim],
            2,
            2,
            TrueFront::new(curve),
        )
    }

    /// **DTLZ1** with three objectives in `dim` dimensions over `[0, 1]^dim`
    /// (Deb, Thiele, Laumanns and Zitzler 2005), `k = dim − 2` distance
    /// variables.
    ///
    /// `g = 100·(k + Σ_{i≥2} ((xᵢ − ½)² − cos(20π(xᵢ − ½))))` and
    ///
    /// ```text
    /// f₁ = ½·x₀·x₁·(1 + g)
    /// f₂ = ½·x₀·(1 − x₁)·(1 + g)
    /// f₃ = ½·(1 − x₀)·(1 + g)
    /// ```
    ///
    /// The front (`xᵢ = ½`, `g = 0`) is the linear simplex `Σ fᵢ = ½`,
    /// `fᵢ ≥ 0`, behind `11ᵏ − 1` local fronts; the distance to it is the exact
    /// Euclidean projection onto that simplex.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 3`.
    pub fn try_new_with_dtlz1(dim: usize) -> Result<Self> {
        Self::try_new_with_suite_definition(
            SuiteKind::Dtlz1,
            "dtlz1",
            &vec![(0.0, 1.0); dim],
            3,
            3,
            TrueFront {
                samples: simplex_lattice(SIMPLEX_DIVISIONS),
                curve: None,
                surface: None,
                reference_set: simplex_lattice(SIMPLEX_REFERENCE_DIVISIONS),
            },
        )
    }

    /// **DTLZ3** with three objectives in `dim` dimensions over `[0, 1]^dim`
    /// (Deb et al. 2005).
    ///
    /// [`dtlz2`](MoProblem::try_new_with_dtlz2)'s spherical map with DTLZ1's multimodal `g`:
    /// the front is the unit sphere octant `Σ fᵢ² = 1` (`xᵢ = ½` for `i ≥ 2`),
    /// behind `3ᵏ − 1` local fronts.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 3`.
    pub fn try_new_with_dtlz3(dim: usize) -> Result<Self> {
        Self::try_new_with_suite_definition(
            SuiteKind::Dtlz3,
            "dtlz3",
            &vec![(0.0, 1.0); dim],
            3,
            3,
            Self::octant_front(),
        )
    }

    /// **DTLZ4** with three objectives in `dim` dimensions over `[0, 1]^dim`
    /// (Deb et al. 2005).
    ///
    /// [`dtlz2`](MoProblem::try_new_with_dtlz2) with the position variables raised to
    /// `α = 100` before the spherical map (`θᵢ = xᵢ^α·π/2`). The front is still
    /// the unit sphere octant, but uniform decision vectors crowd onto its
    /// `θ = 0` edges: a test of whether a searcher keeps diversity against a
    /// density bias.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 3`.
    pub fn try_new_with_dtlz4(dim: usize) -> Result<Self> {
        Self::try_new_with_suite_definition(
            SuiteKind::Dtlz4,
            "dtlz4",
            &vec![(0.0, 1.0); dim],
            3,
            3,
            Self::octant_front(),
        )
    }

    /// **DTLZ5** with three objectives in `dim` dimensions over `[0, 1]^dim`
    /// (Deb et al. 2005).
    ///
    /// DTLZ2's `g` and spherical map, with the second angle
    /// `θ₁ = π/(4(1 + g))·(1 + 2g·x₁)`. On the front (`g = 0`) `θ₁ = π/4`, so
    /// the front is the **degenerate** quarter circle
    /// `(cos θ₀/√2, cos θ₀/√2, sin θ₀)`, `θ₀ ∈ [0, π/2]` — a curve, not a
    /// surface, inside the unit sphere octant.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 3`.
    pub fn try_new_with_dtlz5(dim: usize) -> Result<Self> {
        Self::try_new_with_suite_definition(
            SuiteKind::Dtlz5,
            "dtlz5",
            &vec![(0.0, 1.0); dim],
            3,
            3,
            TrueFront::new(degenerate_arc),
        )
    }

    /// **DTLZ6** with three objectives in `dim` dimensions over `[0, 1]^dim`
    /// (Deb et al. 2005).
    ///
    /// [`dtlz5`](MoProblem::try_new_with_dtlz5) with `g = Σ_{i≥2} xᵢ^0.1`, whose steep
    /// approach to `xᵢ = 0` makes the same degenerate front much harder to
    /// reach.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 3`.
    pub fn try_new_with_dtlz6(dim: usize) -> Result<Self> {
        Self::try_new_with_suite_definition(
            SuiteKind::Dtlz6,
            "dtlz6",
            &vec![(0.0, 1.0); dim],
            3,
            3,
            TrueFront::new(degenerate_arc),
        )
    }

    /// **DTLZ7** with three objectives in `dim` dimensions over `[0, 1]^dim`
    /// (Deb et al. 2005), `k = dim − 2` distance variables.
    ///
    /// `f₁ = x₀`, `f₂ = x₁`, `g = 1 + 9·mean(x₂..)`,
    /// `h = 3 − Σ_{j<2} fⱼ/(1 + g)·(1 + sin(3πfⱼ))` and `f₃ = (1 + g)·h`. On
    /// the Pareto set (`x₂.. = 0`, `g = 1`) `f₃ = 6 − Σ fⱼ·(1 + sin(3πfⱼ))`,
    /// non-dominated only where each `fⱼ ∈ [0, 0.2514] ∪ [0.6316, 0.8594]`: four
    /// **disconnected** patches. The distance to them is a lattice scan refined
    /// by pattern search on the patches' parametrization.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] for `dim < 3`.
    pub fn try_new_with_dtlz7(dim: usize) -> Result<Self> {
        /// The four patches, each axis parametrized across both intervals.
        fn surface(u: f64, v: f64) -> Vec<f64> {
            let (f1, f2) = (
                onto_segments(u, &DTLZ7_SEGMENTS),
                onto_segments(v, &DTLZ7_SEGMENTS),
            );
            vec![f1, f2, 6.0 - dtlz7_q(f1) - dtlz7_q(f2)]
        }
        Self::try_new_with_suite_definition(
            SuiteKind::Dtlz7,
            "dtlz7",
            &vec![(0.0, 1.0); dim],
            3,
            3,
            Self::surface_front(surface),
        )
    }
}

/// DTLZ5/DTLZ6's degenerate front: the quarter circle at `θ₁ = π/4` on the unit
/// sphere, `θ₀ = u·π/2`.
fn degenerate_arc(u: f64) -> Vec<f64> {
    sphere(u * FRAC_PI_2, FRAC_PI_4, 1.0)
}

#[cfg(test)]
#[expect(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{DTLZ7_SEGMENTS, MoProblem, SUITE, SuiteKind, ZDT3_SEGMENTS, ZDT6_F1_MIN};
    use crate::nsga2_bench;
    use crate::nsga2_bench::MoSearcher;
    use atune_core::space::{Assignment, Distribution, ParamValue};
    use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

    /// The assignment at problem coordinates `coords`.
    fn point(coords: &[f64]) -> Assignment {
        let mut a = Assignment::new();
        for (index, value) in coords.iter().enumerate() {
            a.insert(format!("x{index}"), ParamValue::F64(*value));
        }
        a
    }

    /// `head` followed by `fill` up to `dim` coordinates.
    fn padded(head: &[f64], fill: f64, dim: usize) -> Vec<f64> {
        let mut coords = head.to_vec();
        coords.resize(dim, fill);
        coords
    }

    /// The `f` values (on an even grid of `steps + 1` points over `[0, 1]`)
    /// where `better(value, record)` sets a new running record — the
    /// non-dominated set of a one-dimensional front — as `(start, end)` runs.
    fn record_runs(
        steps: usize,
        value: impl Fn(f64) -> f64,
        better: impl Fn(f64, f64) -> bool,
    ) -> Vec<(f64, f64)> {
        let mut runs: Vec<(f64, f64)> = Vec::new();
        let mut record = f64::NAN;
        let mut open = false;
        for index in 0..=steps {
            let f = super::super::mo_problem::fraction(index, steps);
            let v = value(f);
            if record.is_nan() || better(v, record) {
                record = v;
                if open {
                    if let Some(run) = runs.last_mut() {
                        run.1 = f;
                    }
                } else {
                    runs.push((f, f));
                    open = true;
                }
            } else {
                open = false;
            }
        }
        runs
    }

    #[test]
    fn the_front_constants_match_a_scan_of_their_defining_functions() {
        // `fraction` is u16-based, so scan in 60000 steps (resolution 1.7e-5).
        let steps = 60_000;
        let tolerance = 3e-5;

        let zdt3 = record_runs(
            steps,
            |f| f.mul_add(-(10.0 * PI * f).sin(), 1.0 - f.sqrt()),
            |v, record| v < record,
        );
        assert_eq!(zdt3.len(), ZDT3_SEGMENTS.len(), "{zdt3:?}");
        for ((low, high), (scan_low, scan_high)) in ZDT3_SEGMENTS.iter().zip(&zdt3) {
            assert!((low - scan_low).abs() < tolerance, "{low} vs {scan_low}");
            assert!(
                (high - scan_high).abs() < tolerance,
                "{high} vs {scan_high}"
            );
        }

        let dtlz7 = record_runs(steps, super::dtlz7_q, |v, record| v > record);
        assert_eq!(dtlz7.len(), DTLZ7_SEGMENTS.len(), "{dtlz7:?}");
        for ((low, high), (scan_low, scan_high)) in DTLZ7_SEGMENTS.iter().zip(&dtlz7) {
            assert!((low - scan_low).abs() < tolerance, "{low} vs {scan_low}");
            assert!(
                (high - scan_high).abs() < tolerance,
                "{high} vs {scan_high}"
            );
        }

        let zdt6_min = (0..=steps)
            .map(|index| {
                let x = super::super::mo_problem::fraction(index, steps);
                1.0 - (-4.0 * x).exp() * (6.0 * PI * x).sin().powi(6)
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            zdt6_min >= ZDT6_F1_MIN - 1e-9 && zdt6_min - ZDT6_F1_MIN < 1e-6,
            "{zdt6_min}"
        );
    }

    #[test]
    fn zdt_pareto_points_evaluate_to_the_analytic_front() {
        let dim = 10;
        // ZDT3: inside each arc, f₂ = 1 − √f₁ − f₁·sin(10πf₁) at distance 0.
        let zdt3 = MoProblem::try_new_with_zdt3(dim).unwrap();
        for (low, high) in ZDT3_SEGMENTS {
            let f1 = 0.5 * (low + high);
            let f = zdt3.eval(&point(&padded(&[f1], 0.0, dim)));
            let analytic = 1.0 - f1.sqrt() - f1 * (10.0 * PI * f1).sin();
            assert!(
                (f[0] - f1).abs() < 1e-15 && (f[1] - analytic).abs() < 1e-12,
                "{f:?}"
            );
            assert!(zdt3.distance_to_front(&f) < 1e-9, "{f:?}");
        }
        // A g = 1 point in a gap is dominated by an arc, so it is off the front.
        let gap = zdt3.eval(&point(&padded(&[0.13], 0.0, dim)));
        assert!(zdt3.distance_to_front(&gap) > 1e-2, "{gap:?}");

        // ZDT4: the global front is ZDT1's; a local front (xᵢ = 1) is not.
        let zdt4 = MoProblem::try_new_with_zdt4(dim).unwrap();
        for f1 in [0.0, 0.25, 0.64, 1.0] {
            let f = zdt4.eval(&point(&padded(&[f1], 0.0, dim)));
            assert!((f[1] - (1.0 - f1.sqrt())).abs() < 1e-12, "{f:?}");
            assert!(zdt4.distance_to_front(&f) < 1e-9);
        }
        let local = zdt4.eval(&point(&padded(&[0.25], 1.0, dim)));
        assert!(zdt4.distance_to_front(&local) > 1.0, "{local:?}");

        // ZDT6: f₂ = 1 − f₁², with f₁ never below the front's left end.
        let zdt6 = MoProblem::try_new_with_zdt6(dim).unwrap();
        for x0 in [0.0, 0.0815, 0.3, 0.5, 0.9] {
            let f = zdt6.eval(&point(&padded(&[x0], 0.0, dim)));
            assert!(f[0] >= ZDT6_F1_MIN - 1e-9, "{f:?}");
            assert!((f[1] - (1.0 - f[0] * f[0])).abs() < 1e-12, "{f:?}");
            assert!(zdt6.distance_to_front(&f) < 1e-9, "{f:?}");
        }
        let off = zdt6.eval(&point(&padded(&[0.5], 0.5, dim)));
        assert!(zdt6.distance_to_front(&off) > 1.0, "{off:?}");
    }

    #[test]
    fn dtlz_pareto_points_evaluate_to_the_analytic_front() {
        let positions = [[0.0, 0.0], [0.2, 0.9], [0.5, 0.5], [0.73, 0.11], [1.0, 1.0]];

        // DTLZ1: Σ f = ½ on the front, ½(1 + g) off it.
        let dtlz1 = MoProblem::try_new_with_dtlz1(7).unwrap();
        for position in positions {
            let f = dtlz1.eval(&point(&padded(&position, 0.5, 7)));
            assert!((f.iter().sum::<f64>() - 0.5).abs() < 1e-12, "{f:?}");
            assert!(dtlz1.distance_to_front(&f) < 1e-12, "{f:?}");
        }
        let off = dtlz1.eval(&point(&padded(&[0.3, 0.6], 0.0, 7)));
        // xᵢ = 0: each term is ¼ − cos(10π) = −¾, so g = 100·5·¼ = 125.
        assert!(
            (off.iter().sum::<f64>() - 0.5 * 126.0).abs() < 1e-9,
            "{off:?}"
        );

        // DTLZ3 and DTLZ4: Σ f² = 1 on the front.
        for problem in [
            MoProblem::try_new_with_dtlz3(12).unwrap(),
            MoProblem::try_new_with_dtlz4(12).unwrap(),
        ] {
            for position in positions {
                let f = problem.eval(&point(&padded(&position, 0.5, 12)));
                let norm_sq: f64 = f.iter().map(|v| v * v).sum();
                assert!((norm_sq - 1.0).abs() < 1e-12, "{}: {f:?}", problem.name());
                assert!(problem.distance_to_front(&f) < 1e-12);
            }
        }
        // DTLZ4's bias: x₀ = x₁ = ½ maps to (almost exactly) the f₁ corner.
        let biased = MoProblem::try_new_with_dtlz4(12)
            .unwrap()
            .eval(&point(&padded(&[0.5, 0.5], 0.5, 12)));
        assert!((biased[0] - 1.0).abs() < 1e-12, "{biased:?}");

        // DTLZ5 and DTLZ6: the degenerate arc, f₁ = f₂ and Σ f² = 1.
        for (problem, fill) in [
            (MoProblem::try_new_with_dtlz5(12).unwrap(), 0.5),
            (MoProblem::try_new_with_dtlz6(12).unwrap(), 0.0),
        ] {
            for position in positions {
                let f = problem.eval(&point(&padded(&position, fill, 12)));
                let norm_sq: f64 = f.iter().map(|v| v * v).sum();
                assert!((f[0] - f[1]).abs() < 1e-12, "{}: {f:?}", problem.name());
                assert!((norm_sq - 1.0).abs() < 1e-12, "{}: {f:?}", problem.name());
                assert!(
                    problem.distance_to_front(&f) < 1e-9,
                    "{}: {f:?}",
                    problem.name()
                );
            }
            // On the sphere but off the arc (only reachable with g > 0, so
            // checked directly): distance is the angle gap, not zero.
            let off_arc = super::sphere(0.3, 0.1, 1.0);
            assert!(problem.distance_to_front(&off_arc) > 0.3);
        }

        // DTLZ7: f₃ = 6 − Σ fⱼ(1 + sin 3πfⱼ) on the front.
        let dtlz7 = MoProblem::try_new_with_dtlz7(22).unwrap();
        for (f1, f2) in [
            (0.0, 0.0),
            (0.1, 0.7),
            (0.25, 0.85),
            (0.64, 0.2),
            (0.8, 0.8),
        ] {
            let f = dtlz7.eval(&point(&padded(&[f1, f2], 0.0, 22)));
            assert!(
                (f[2] - (6.0 - super::dtlz7_q(f1) - super::dtlz7_q(f2))).abs() < 1e-12,
                "{f:?}"
            );
            assert!(
                dtlz7.distance_to_front(&f) < 1e-6,
                "{f:?}: {}",
                dtlz7.distance_to_front(&f)
            );
        }
        // A g = 1 point between the patches is dominated, so it is off the front.
        let between = dtlz7.eval(&point(&padded(&[0.45, 0.1], 0.0, 22)));
        assert!(dtlz7.distance_to_front(&between) > 1e-2, "{between:?}");
    }

    #[test]
    fn zdt3_evaluation_uses_the_scaled_decision_ratio() {
        // The standard ZDT3 equations give g = 5.5 and f₂ = 4.462556307448839
        // for x = (0.35, 0.2, 0.8); these constants were evaluated separately.
        let expected = [0.35, 4.462_556_307_448_839];
        let problem = MoProblem::try_new_with_zdt3(3).expect("valid zdt3 dimension");
        let actual = problem.eval(&point(&[0.35, 0.2, 0.8]));
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        }
    }

    #[test]
    fn zdt4_evaluation_uses_each_rastrigin_term_and_sums_them() {
        // At x₁ = ±½ each cosine is cos(2π) = 1, so each Rastrigin
        // contribution is ¼. Thus g = 3/2 and x₀/g = ¼, giving f₂ = ¾.
        let expected = [0.375, 0.75];
        let problem = MoProblem::try_new_with_zdt4(3).expect("valid zdt4 dimension");
        let actual = problem.eval(&point(&[0.375, 0.5, -0.5]));
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14, "{actual} vs {expected}");
        }
    }

    #[test]
    fn zdt6_evaluation_uses_the_mean_and_quarter_power() {
        // x₀ = ¼ makes sin(6πx₀) = −1, hence f₁ = 1 − e⁻¹. The
        // distance variables 0 and ⅛ have mean 1/16 and fourth root 1/2,
        // hence g = 5.5; the standard equations give the pinned vector below.
        let expected = [0.632_120_558_828_557_7, 5.427_349_745_292_05];
        let problem = MoProblem::try_new_with_zdt6(3).expect("valid zdt6 dimension");
        let actual = problem.eval(&point(&[0.25, 0.0, 0.125]));
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14, "{actual} vs {expected}");
        }
    }

    #[test]
    fn dtlz1_evaluation_uses_both_position_coordinates() {
        // With one distance variable x₂ = 0.4, its multimodal term is
        // (−0.1)² − cos(−2π) + 1 = 0.01, so g = 1 and the radius is 1.
        // The two position coordinates then give this simplex point.
        let expected = [0.125, 0.125, 0.75];
        let problem = MoProblem::try_new_with_dtlz1(3).expect("valid dtlz1 dimension");
        let actual = problem.eval(&point(&[0.25, 0.5, 0.4]));
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14, "{actual} vs {expected}");
        }
    }

    #[test]
    fn dtlz3_evaluation_uses_the_spherical_angles_and_radius() {
        // As in the DTLZ1 witness, x₂ = 0.4 gives g = 1 and radius 2.
        // Both position coordinates are ½, so each 45° spherical component
        // evaluates to 1, 1, and √2 respectively.
        let expected = [1.0, 1.0, SQRT_2];
        let problem = MoProblem::try_new_with_dtlz3(3).expect("valid dtlz3 dimension");
        let actual = problem.eval(&point(&[0.5, 0.5, 0.4]));
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14, "{actual} vs {expected}");
        }
    }

    #[test]
    fn dtlz4_evaluation_applies_the_bias_before_the_spherical_map() {
        // Independent evaluation of the DTLZ4 equations at (0.99, 0.97, 0.2)
        // gives g = 0.09, angles π·0.99¹⁰⁰/2 and π·0.97¹⁰⁰/2, and this vector.
        let expected = [
            0.912_191_317_970_898,
            0.068_263_411_793_123_88,
            0.592_745_397_307_207,
        ];
        let problem = MoProblem::try_new_with_dtlz4(3).expect("valid dtlz4 dimension");
        let actual = problem.eval(&point(&[0.99, 0.97, 0.2]));
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14, "{actual} vs {expected}");
        }
    }

    #[test]
    fn dtlz5_and_dtlz6_evaluations_use_their_degenerate_angle() {
        // DTLZ5 uses (x₀, x₁, x₂) = (½, ½, ½), so g = 0 and
        // the 45° angles produce (½, ½, 1/√2). For DTLZ6, x₂ = 1/1024
        // gives g = (2⁻¹⁰)^(1/10) = ½; x₁ = ½ keeps θ₁ = π/4, scaling
        // that vector by the radius 3/2.
        for (name, input, expected) in [
            ("dtlz5", [0.5, 0.5, 0.5], [0.5, 0.5, FRAC_1_SQRT_2]),
            (
                "dtlz6",
                [0.5, 0.5, 1.0 / 1024.0],
                [0.75, 0.75, 1.5 * FRAC_1_SQRT_2],
            ),
        ] {
            let problem = MoProblem::named(name, 3)
                .expect("known DTLZ problem")
                .expect("valid DTLZ dimension");
            let actual = problem.eval(&point(&input));
            assert_eq!(actual.len(), expected.len(), "{name}");
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-14,
                    "{name}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn asymmetric_zdt4_and_dtlz_evaluations_keep_each_coordinate() {
        // For ZDT4, x₁ = ¼ contributes 20 + 1/16 and x₂ = −⅛ contributes
        // 10 + 1/64, so g = 31.078125 and the standard f₂ is pinned below.
        let zdt4 = MoProblem::try_new_with_zdt4(3).expect("valid zdt4 dimension");
        let actual = zdt4.eval(&point(&[0.7, 0.25, -0.125]));
        let expected = [0.7, 26.413_932_947_779_166];
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        }

        // x₂ = 0.4 gives DTLZ3 radius 2. Unequal position coordinates set
        // θ₀ = π/6 and θ₁ = π/12, yielding three distinct components.
        let dtlz3 = MoProblem::try_new_with_dtlz3(3).expect("valid dtlz3 dimension");
        let actual = dtlz3.eval(&point(&[1.0 / 3.0, 1.0 / 6.0, 0.4]));
        let expected = [1.673_032_607_475_615_9, 0.448_287_736_084_026_8, 1.0];
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        }

        // DTLZ5 has g = (1 − ½)² = ¼; its coordinates set θ₀ = π/6 and
        // θ₁ = 9π/40, with radius 5/4.
        let dtlz5 = MoProblem::try_new_with_dtlz5(3).expect("valid dtlz5 dimension");
        let actual = dtlz5.eval(&point(&[1.0 / 3.0, 0.25, 1.0]));
        let expected = [0.823_163_604_248_578_5, 0.703_048_135_365_203_7, 0.625];
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        }

        // DTLZ6's x₂ = 2⁻¹⁰ gives g = ½; x₁ = ¾ sets θ₁ = 7π/24
        // and x₀ = ⅕ sets θ₀ = π/10, with radius 3/2.
        let dtlz6 = MoProblem::try_new_with_dtlz6(3).expect("valid dtlz6 dimension");
        let actual = dtlz6.eval(&point(&[0.2, 0.75, 1.0 / 1024.0]));
        let expected = [
            0.868_449_785_891_839_9,
            1.131_785_796_012_758_4,
            0.463_525_491_562_421_07,
        ];
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        }
    }

    #[test]
    fn dtlz7_evaluation_averages_the_distance_variables() {
        // The distance variables ¼ and ¾ average to ½, so g = 5.5.
        // At f₁ = ⅙, q(f₁) = ⅓; at f₂ = ½, q(f₂) = 0. Thus
        // f₃ = 3(1 + g) − ⅓ = 115/6.
        let expected = [1.0 / 6.0, 0.5, 115.0 / 6.0];
        let problem = MoProblem::try_new_with_dtlz7(4).expect("valid dtlz7 dimension");
        let actual = problem.eval(&point(&[1.0 / 6.0, 0.5, 0.25, 0.75]));
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-14, "{actual} vs {expected}");
        }
    }

    #[test]
    fn the_simplex_projection_is_exact() {
        // Inside the positive orthant: the plane projection, (1/6, 1/6, 1/6).
        let projected = super::project_onto_simplex(&[0.5, 0.5, 0.5], 0.5);
        assert!(projected.iter().all(|v| (v - 1.0 / 6.0).abs() < 1e-15));
        // A point whose plane projection leaves the orthant clips to an edge.
        assert_eq!(
            super::project_onto_simplex(&[2.0, 0.0, 0.0], 0.5),
            vec![0.5, 0.0, 0.0]
        );
        let dtlz1 = MoProblem::try_new_with_dtlz1(3).unwrap();
        assert!((dtlz1.distance_to_front(&[0.5, 0.5, 0.5]) - 1.0 / 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn every_suite_problem_has_its_declared_dimensions_bounds_and_front() {
        let suite = MoProblem::suite().unwrap();
        let expected = [
            ("zdt1-30d", 30, 2),
            ("zdt2-30d", 30, 2),
            ("zdt3-30d", 30, 2),
            ("zdt4-10d", 10, 2),
            ("zdt6-10d", 10, 2),
            ("dtlz1-7d", 7, 3),
            ("dtlz2-12d", 12, 3),
            ("dtlz3-12d", 12, 3),
            ("dtlz4-12d", 12, 3),
            ("dtlz5-12d", 12, 3),
            ("dtlz6-12d", 12, 3),
            ("dtlz7-22d", 22, 3),
        ];
        assert_eq!(suite.len(), expected.len());
        for (problem, (name, dim, m)) in suite.iter().zip(expected) {
            assert_eq!(problem.name(), name);
            assert_eq!(problem.n_objectives(), m, "{name}");
            assert_eq!(problem.reference().len(), m, "{name}");
            assert_eq!(problem.wide_reference().len(), m, "{name}");
            assert_eq!(problem.schema().len(), dim, "{name}");
            let bounds = problem.bounds();
            assert_eq!(bounds.len(), dim, "{name}");
            for (index, (spec, (low, high))) in problem.schema().iter().zip(&bounds).enumerate() {
                assert_eq!(spec.name(), format!("x{index}"));
                let expected_bounds = if name.starts_with("zdt4") && index > 0 {
                    (-5.0, 5.0)
                } else {
                    (0.0, 1.0)
                };
                assert_eq!((*low, *high), expected_bounds, "{name} x{index}");
                assert!(
                    matches!(
                        spec.distribution(),
                        Distribution::Float { low: l, high: h, log: false, step: None }
                            if *l == expected_bounds.0 && *h == expected_bounds.1
                    ),
                    "{name} x{index}"
                );
            }
            // Every true-front point is on the front, inside both references,
            // and — up to the root tolerance of the segment ends — no front
            // point materially dominates another.
            for target in problem.reference_set() {
                assert!(
                    problem.distance_to_front(target) < 1e-6,
                    "{name}: {target:?} at {}",
                    problem.distance_to_front(target)
                );
            }
            for sample in problem.true_front() {
                let bounds = sample
                    .iter()
                    .zip(problem.reference())
                    .zip(problem.wide_reference());
                for ((v, tight), wide) in bounds {
                    assert!(v < tight && *tight <= wide, "{name}: {sample:?}");
                }
            }
            let set = problem.reference_set();
            for a in set {
                for b in set {
                    let materially = a.iter().zip(b).all(|(x, y)| *x <= y + 1e-9)
                        && a.iter().zip(b).any(|(x, y)| *x < y - 1e-6);
                    assert!(!materially, "{name}: {a:?} dominates {b:?}");
                }
            }
        }
    }

    #[test]
    fn too_few_dimensions_is_an_error_not_a_nan_problem() {
        let _ = MoProblem::try_new_with_zdt3(1).expect_err("zdt3 requires at least two dimensions");
        let _ = MoProblem::try_new_with_zdt4(1).expect_err("zdt4 requires at least two dimensions");
        let _ = MoProblem::try_new_with_zdt6(0).expect_err("zdt6 requires at least two dimensions");
        for build in [
            MoProblem::try_new_with_dtlz1,
            MoProblem::try_new_with_dtlz3,
            MoProblem::try_new_with_dtlz4,
            MoProblem::try_new_with_dtlz5,
            MoProblem::try_new_with_dtlz6,
            MoProblem::try_new_with_dtlz7,
        ] {
            let _ = build(2).expect_err("DTLZ requires at least three dimensions");
            build(3).expect("three dimensions are accepted");
        }
        // A malformed vector evaluates to NaN objectives instead of panicking.
        let short = SuiteKind::Dtlz7.evaluate(&[0.1]);
        assert!(short[0] == 0.1 && short[1].is_nan() && short[2].is_nan());
    }

    #[test]
    fn name_lookups_agree_with_the_suite() {
        let suite = MoProblem::suite().unwrap();
        assert_eq!(suite.len(), SUITE.len());
        for (problem, &(name, dim, _)) in suite.iter().zip(&SUITE) {
            assert_eq!(MoProblem::canonical_dim(name), Some(dim));
            let built = MoProblem::named(name, dim).unwrap().unwrap();
            assert_eq!(built.name(), problem.name());
            assert_eq!(built.bounds(), problem.bounds());
        }
        // A non-canonical dimension still builds; an unknown name does not.
        assert_eq!(
            MoProblem::named("zdt1", 5).unwrap().unwrap().bounds().len(),
            5
        );
        let _ = MoProblem::named("zdt3", 1)
            .unwrap()
            .expect_err("zdt3 requires at least two dimensions");
        assert_eq!(MoProblem::canonical_dim("zdt5"), None);
        assert!(MoProblem::named("zdt5", 10).is_none());
        assert_eq!(MoProblem::canonical_dim(""), None);
    }

    #[test]
    fn nsga2_runs_end_to_end_on_the_extended_suite() {
        for problem in [
            MoProblem::try_new_with_zdt3(4).unwrap(),
            MoProblem::try_new_with_dtlz7(4).unwrap(),
        ] {
            let report =
                nsga2_bench::run_with_population(MoSearcher::Nsga2, &problem, 64, 3, 8).unwrap();
            assert_eq!(report.evaluations(), 64, "{}", problem.name());
            assert!(report.front_size() > 0, "{}", problem.name());
            assert!(
                report.convergence(&problem).is_finite(),
                "{}",
                problem.name()
            );
            assert!(report.hypervolume(&problem.wide_reference()).unwrap() > 0.0);
        }
    }
}
