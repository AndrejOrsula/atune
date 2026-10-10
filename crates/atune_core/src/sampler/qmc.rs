//! Quasi-random low-discrepancy sampling via the Sobol sequence.
//!
//! Where [`Random`](crate::sampler::Random) draws each point independently —
//! and so leaves clumps and gaps that only wash out asymptotically — a
//! low-discrepancy sequence fills the unit hypercube *evenly at every prefix*.
//! For the first N evaluations of a search that is what you want: broad,
//! non-redundant coverage of the space before any model has data to learn from.
//!
//! [`Qmc`] generates the **Sobol sequence**, in-house, **unscrambled**.
//! The reference clones informed the direction-number construction; none of
//! their code is used.
//!
//! # Which point a trial gets
//!
//! Trial number `n` gets the `n`-th Sobol point (0-indexed), mapped through the
//! transform layer per parameter. The mapping is a **pure function of
//! `(n, space)`** — no seed, no history, no state — so, exactly like
//! [`Grid`](crate::sampler::Grid), `Qmc` keeps the strongest determinism the
//! framework offers: trial `n`'s
//! point is identical on every machine, in every thread, at every worker count.
//!
//! Dimensions are assigned to parameters in **sorted name order**: the
//! alphabetically-first parameter takes Sobol dimension 0, and so on. The joint
//! low-discrepancy property is a property of that assignment, which is why it is
//! fixed and independent of declaration order.
//!
//! # Scope and the fallbacks
//!
//! - The even-coverage guarantee is **joint over the relative space**. A
//!   parameter sampled through
//!   [`sample_independent`](Sampler::sample_independent) — one the relative
//!   space did not cover — falls back to the uniform
//!   [`Random`](crate::sampler::Random) draw, matching Optuna's `QMCSampler`.
//! - Sobol direction numbers are embedded for the first [`SOBOL_DIMENSIONS`]
//!   dimensions. A space wider than that models its extra dimensions with the
//!   uniform draw as well; it never fails or panics.
//! - Like [`Grid`](crate::sampler::Grid), `Qmc` treats the **trial number as
//!   the sequence index**, so it assumes dense, zero-based numbering. Enqueued
//!   or retried trials that make numbering sparse would repeat or skip points —
//!   the same documented caveat the grid carries.
//!
//! Every produced value goes through [`Distribution::from_unit`], so it is
//! always in its declared support, for every kind including log-scaled and
//! stepped.
// Design provenance:
// the determinism contract — `docs/concepts/determinism.md`.

use crate::error::{Error, Result};
use crate::sampler::Random;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::study::StudyView;
use crate::trial::TrialMeta;
use std::collections::BTreeMap;

/// Bits of resolution in a Sobol coordinate (`u32` direction numbers).
const BITS: usize = 32;

/// `2^32`, the denominator turning a 32-bit Sobol integer into `[0, 1)`.
const SCALE: f64 = 4_294_967_296.0;

/// How many distinct points the sequence has: `2^BITS`.
///
/// The Gray-code evaluation only consults the low 32 bits of the index, so point
/// `2^32` *is* point `0`. That is a property of the construction, not a bug to
/// fix by widening — but handing it out as a fresh low-discrepancy point would
/// be, so the sampler stops at the budget instead.
pub const SOBOL_POINTS: u64 = 1 << BITS;

/// A primitive polynomial and its initial direction integers, for one Sobol
/// dimension beyond the first.
///
/// `degree` is the polynomial degree `s`; `coeffs` packs the interior
/// coefficients `a_1..a_{s-1}` (Joe–Kuo convention); `m` holds the `s` initial
/// direction integers `m_1..m_s`.
struct Poly {
    /// Polynomial degree `s`.
    degree: usize,
    /// Packed interior coefficients `a_1..a_{s-1}`.
    coeffs: u32,
    /// Initial direction integers `m_1..m_s`.
    m: &'static [u32],
}

/// Direction-number seeds for Sobol dimensions 2, 3, … (dimension 1 is the
/// van der Corput sequence and needs no polynomial).
///
/// These are the standard Joe–Kuo values — mathematical constants, embedded as
/// data, from which [`direction_numbers`] derives each dimension's full table
/// with the Sobol recurrence.
const POLYS: &[Poly] = &[
    Poly {
        degree: 1,
        coeffs: 0,
        m: &[1],
    },
    Poly {
        degree: 2,
        coeffs: 1,
        m: &[1, 3],
    },
    Poly {
        degree: 3,
        coeffs: 1,
        m: &[1, 3, 1],
    },
    Poly {
        degree: 3,
        coeffs: 2,
        m: &[1, 1, 1],
    },
    Poly {
        degree: 4,
        coeffs: 1,
        m: &[1, 1, 3, 3],
    },
    Poly {
        degree: 4,
        coeffs: 4,
        m: &[1, 3, 5, 13],
    },
    Poly {
        degree: 5,
        coeffs: 2,
        m: &[1, 1, 5, 5, 17],
    },
    Poly {
        degree: 5,
        coeffs: 4,
        m: &[1, 1, 5, 5, 5],
    },
    Poly {
        degree: 5,
        coeffs: 7,
        m: &[1, 1, 7, 11, 19],
    },
    Poly {
        degree: 5,
        coeffs: 11,
        m: &[1, 1, 5, 1, 1],
    },
    Poly {
        degree: 5,
        coeffs: 13,
        m: &[1, 1, 1, 3, 11],
    },
    Poly {
        degree: 5,
        coeffs: 14,
        m: &[1, 3, 5, 5, 31],
    },
];

/// The number of Sobol dimensions this implementation covers directly.
///
/// The van der Corput first dimension plus one per embedded polynomial. Beyond
/// it, parameters fall back to the uniform draw (see the module-level
/// documentation).
pub const SOBOL_DIMENSIONS: usize = 1 + POLYS.len();

/// A quasi-random Sobol sampler.
///
/// Stateless and configuration-free: construct with [`Qmc::new`] and hand it to
/// a study through
/// [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler). See the
/// module-level documentation for the sequence and its guarantees.
///
/// ```
/// use atune_core::sampler::{Qmc, Sampler};
/// use atune_core::id::{StudyId, TrialId, TrialNumber};
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
/// use atune_core::study::StudyView;
/// use atune_core::trial::TrialMeta;
///
/// let space = SpaceSchema::new([
///     ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
///     ParamSpec::new("y", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
/// ])
/// .unwrap();
///
/// let qmc = Qmc::new();
/// let view = StudyView::new(StudyId::new(0), vec![], Some(space.clone()));
/// let meta = TrialMeta::derive(TrialId::new(1), TrialNumber::new(0), 42);
///
/// // The very first Sobol point is the origin of the cube.
/// let first = qmc.sample_relative(&view, &meta, &space).unwrap();
/// assert_eq!(first.get("x"), Some(&atune_core::space::ParamValue::F64(0.0)));
/// ```
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Qmc;

impl Qmc {
    /// Creates the sampler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// The value of `dist` at Sobol dimension `dim` of point `index`, or the
    /// uniform [`Random`](crate::sampler::Random) draw when the dimension is
    /// beyond [`SOBOL_DIMENSIONS`].
    fn value(
        meta: &TrialMeta,
        index: u64,
        dim: usize,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        match sobol_coordinate(index, dim) {
            Some(coordinate) => dist.from_unit(coordinate),
            None => Random::new().draw(meta.sampler_seed, name, dist),
        }
    }
}

impl super::Sampler for Qmc {
    /// The study's declared space, or the intersection of the visible trials'
    /// parameters for a define-by-run study — the same shape every built-in
    /// sampler infers.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a recorded
    /// parameter name is empty, which no writer of this crate produces.
    fn infer_relative_space(&self, study: &StudyView) -> Result<SpaceSchema> {
        match study.space() {
            Some(declared) => Ok(declared.clone()),
            None => intersection_space(study),
        }
    }

    /// The Sobol point of this trial's number, dimension-assigned by sorted
    /// name.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a declared
    /// distribution is malformed;
    /// [`Error::Sampler`](crate::error::Error::Sampler) once the trial number
    /// leaves the sequence's [`SOBOL_POINTS`] budget.
    fn sample_relative(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        // Sorted name order fixes the dimension assignment (see the module docs).
        let mut sorted: Vec<(&str, &Distribution)> = space
            .iter()
            .map(|spec| (spec.name(), spec.distribution()))
            .collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));

        let index = trial.number.get();
        if index >= SOBOL_POINTS {
            // The direction numbers are 32 bits wide, so index 2^32 is point 0
            // again. Silently restarting the sequence would hand a "low
            // discrepancy" guarantee to a set of duplicated points.
            return Err(Error::Sampler(format!(
                "qmc: trial number {index} is past the {SOBOL_POINTS}-point Sobol budget; the \
                 sequence would repeat rather than fill"
            )));
        }
        let mut params = Assignment::new();
        for (dim, (name, dist)) in sorted.into_iter().enumerate() {
            params.insert(name, Self::value(trial, index, dim, name, dist)?);
        }
        Ok(params)
    }

    /// The uniform [`Random`](crate::sampler::Random) draw.
    ///
    /// A parameter outside the relative space has no assigned Sobol dimension,
    /// so it cannot take part in the joint low-discrepancy fill; it gets the
    /// deterministic per-name uniform draw instead, exactly as Optuna's QMC
    /// sampler does.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if `dist` is
    /// malformed.
    fn sample_independent(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        Random::new().draw(trial.sampler_seed, name, dist)
    }

    /// A no-op: the Sobol point is a pure function of the trial number, so a
    /// reseed cannot move it without breaking the low-discrepancy guarantee.
    /// See [`Random::reseed`](crate::sampler::Random) for the full argument.
    fn reseed(&self, _seed: u64) {}
}

/// The `dim`-th Sobol coordinate of point `index`, in `[0, 1)`.
///
/// `None` when `dim` is beyond [`SOBOL_DIMENSIONS`]. Uses the Gray-code direct
/// evaluation: coordinate = XOR of the direction numbers selected by the set
/// bits of `gray(index)`.
fn sobol_coordinate(index: u64, dim: usize) -> Option<f64> {
    let v = direction_numbers(dim)?;
    let gray = index ^ (index >> 1);
    let mut acc: u32 = 0;
    for (bit, &direction) in v.iter().enumerate() {
        if (gray >> bit) & 1 == 1 {
            acc ^= direction;
        }
    }
    Some(f64::from(acc) / SCALE)
}

/// The 32 direction numbers of Sobol dimension `dim` (0-indexed).
///
/// Dimension 0 is the van der Corput sequence; each later dimension is built
/// from its polynomial via the Sobol recurrence. `None` beyond
/// [`SOBOL_DIMENSIONS`].
fn direction_numbers(dim: usize) -> Option<[u32; BITS]> {
    let mut v = [0_u32; BITS];
    if dim == 0 {
        for (i, slot) in v.iter_mut().enumerate() {
            // `1 << (31 - i)`, i in 0..32, never overflows.
            *slot = 1_u32 << (BITS - 1 - i);
        }
        return Some(v);
    }

    let poly = POLYS.get(dim - 1)?;
    let s = poly.degree;
    // The first `s` direction numbers come straight from the seeds.
    for i in 1..=s {
        // `m_i < 2^i` and `i <= s <= 5`, so `m_i << (32 - i)` fits in `u32`.
        let shift = u32::try_from(BITS - i).unwrap_or(0);
        v[i - 1] = poly.m[i - 1] << shift;
    }
    // The rest follow the recurrence keyed by the polynomial's coefficients.
    for i in (s + 1)..=BITS {
        let shift = u32::try_from(s).unwrap_or(0);
        let mut val = v[i - s - 1] ^ (v[i - s - 1] >> shift);
        for k in 1..s {
            if (poly.coeffs >> (s - 1 - k)) & 1 == 1 {
                val ^= v[i - k - 1];
            }
        }
        v[i - 1] = val;
    }
    Some(v)
}

/// The intersection of the visible trials' parameter sets — the inferred
/// relative space for a define-by-run study, matching the other samplers.
fn intersection_space(study: &StudyView) -> Result<SpaceSchema> {
    let mut visible = study.visible();
    let Some(first) = visible.next() else {
        return Ok(SpaceSchema::empty());
    };

    let mut common: BTreeMap<&str, &Distribution> = first
        .distributions
        .iter()
        .map(|(name, dist)| (name.as_str(), dist))
        .collect();

    for trial in visible {
        if common.is_empty() {
            break;
        }
        common.retain(|name, dist| {
            trial
                .distributions
                .get(*name)
                .is_some_and(|other| dist.is_compatible_with(other))
        });
    }

    let mut schema = SpaceSchema::empty();
    for (name, dist) in common {
        schema.declare(name, dist.clone())?;
    }
    Ok(schema)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "tests may panic, compare exact constants, and bin coordinates into grid cells"
)]
mod tests {
    use super::{Qmc, SOBOL_DIMENSIONS, sobol_coordinate};
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::sampler::{Random, Sampler};
    use crate::space::{Distribution, ParamSpec, SpaceSchema};
    use crate::study::StudyView;
    use crate::trial::TrialMeta;

    const STUDY: StudyId = StudyId::new(1);

    fn view(space: Option<SpaceSchema>) -> StudyView {
        StudyView::new(STUDY, vec![crate::study::Direction::Minimize], space)
    }

    fn meta(number: u64) -> TrialMeta {
        TrialMeta::derive(TrialId::new(number + 1), TrialNumber::new(number), 42)
    }

    /// Point `2^32` is point `0` again, so handing it out would present a
    /// duplicate as a fresh low-discrepancy draw. The budget is a loud stop.
    #[test]
    fn a_trial_past_the_sobol_budget_is_a_typed_error_not_a_repeated_point() {
        let space = unit_square();
        let study = view(Some(space.clone()));
        let qmc = Qmc::new();

        let last = super::SOBOL_POINTS - 1;
        qmc.sample_relative(&study, &meta(last), &space)
            .expect("the last point of the sequence is still legal");

        let err = qmc
            .sample_relative(&study, &meta(super::SOBOL_POINTS), &space)
            .expect_err("the sequence has no 2^32-th point");
        assert!(
            matches!(err, Error::Sampler(ref message) if message.contains("Sobol budget")),
            "{err:?}"
        );
    }

    fn unit_square() -> SpaceSchema {
        SpaceSchema::new([
            ParamSpec::new("x", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::new("y", Distribution::float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap()
    }

    /// Every Sobol coordinate is in `[0, 1)`, and the first point is the origin.
    #[test]
    fn coordinates_are_in_the_unit_interval() {
        for dim in 0..SOBOL_DIMENSIONS {
            assert_eq!(sobol_coordinate(0, dim), Some(0.0), "point 0 is the origin");
            for index in 0..256 {
                let c = sobol_coordinate(index, dim).unwrap();
                assert!((0.0..1.0).contains(&c), "dim {dim} index {index}: {c}");
            }
        }
        assert_eq!(
            sobol_coordinate(0, SOBOL_DIMENSIONS),
            None,
            "beyond the table"
        );
    }

    /// A pure function of `(n, space)`: no seed, no thread, no order.
    #[test]
    fn points_are_a_pure_function_of_trial_number() {
        let space = unit_square();
        let qmc = Qmc::new();
        let view = view(Some(space.clone()));
        for number in 0..64 {
            let a = qmc.sample_relative(&view, &meta(number), &space).unwrap();
            // A different seed must not move it (unscrambled), and repeated
            // calls agree.
            let other_seed = TrialMeta::derive(TrialId::new(1), TrialNumber::new(number), 999);
            let b = qmc.sample_relative(&view, &other_seed, &space).unwrap();
            assert_eq!(a, b, "the Sobol point ignores the seed");
        }
    }

    /// THE LOW-DISCREPANCY ORACLE: at n = 64, Sobol covers the unit square far
    /// more evenly than uniform random.
    ///
    /// The 8×8 dyadic grid has 64 cells; a Sobol `(0, 6, 2)`-net places one
    /// point in each, so it should cover essentially all of them, while an
    /// independent random sample leaves roughly `64/e ≈ 24` empty.
    #[test]
    fn sobol_fills_the_square_more_evenly_than_random() {
        const N: u64 = 64;
        const CELLS: usize = 8;

        let cell = |c: f64| -> usize { ((c * CELLS as f64) as usize).min(CELLS - 1) };

        let mut sobol_hits = [[false; CELLS]; CELLS];
        for index in 0..N {
            let x = sobol_coordinate(index, 0).unwrap();
            let y = sobol_coordinate(index, 1).unwrap();
            sobol_hits[cell(x)][cell(y)] = true;
        }
        let sobol_cells = sobol_hits.iter().flatten().filter(|hit| **hit).count();

        // The same count for the framework's uniform sampler over the same n.
        let random = Random::new();
        let dist = Distribution::float(0.0, 1.0).unwrap();
        let mut random_hits = [[false; CELLS]; CELLS];
        for number in 0..N {
            let seed = meta(number).sampler_seed;
            let x = random.draw(seed, "x", &dist).unwrap().as_f64().unwrap();
            let y = random.draw(seed, "y", &dist).unwrap().as_f64().unwrap();
            random_hits[cell(x)][cell(y)] = true;
        }
        let random_cells = random_hits.iter().flatten().filter(|hit| **hit).count();

        assert!(
            sobol_cells >= 60,
            "Sobol should cover almost every cell, got {sobol_cells}/64"
        );
        assert!(
            sobol_cells > random_cells + 8,
            "Sobol ({sobol_cells}) must beat Random ({random_cells}) by a clear margin"
        );
    }

    /// Every kind — including log and stepped — lands in support.
    #[test]
    fn every_value_is_in_support_for_every_kind() {
        let space = SpaceSchema::new([
            ParamSpec::new("lin", Distribution::float(-2.5, 6.0).unwrap()).unwrap(),
            ParamSpec::new("log", Distribution::float_log(1e-5, 1e-1).unwrap()).unwrap(),
            ParamSpec::new("step", Distribution::float_step(0.0, 11.0, 3.0).unwrap()).unwrap(),
            ParamSpec::new("int", Distribution::int(-7, 7).unwrap()).unwrap(),
            ParamSpec::new("intlog", Distribution::int_log(1, 1024).unwrap()).unwrap(),
            ParamSpec::new("cat", Distribution::cat_labels(["a", "b", "c"]).unwrap()).unwrap(),
            ParamSpec::new("flag", Distribution::boolean()).unwrap(),
        ])
        .unwrap();
        let qmc = Qmc::new();
        let view = view(Some(space.clone()));
        for number in 0..256 {
            let params = qmc.sample_relative(&view, &meta(number), &space).unwrap();
            assert_eq!(params.len(), space.len());
            for spec in &space {
                let value = params.get(spec.name()).unwrap();
                assert!(
                    spec.distribution().contains(value),
                    "trial {number}: {} = {value:?} outside {:?}",
                    spec.name(),
                    spec.distribution()
                );
            }
        }
    }

    /// A wide space still binds every parameter: dimensions past the table fall
    /// back to the uniform draw rather than failing.
    #[test]
    fn dimensions_beyond_the_table_fall_back_to_random() {
        let specs: Vec<ParamSpec> = (0..SOBOL_DIMENSIONS + 5)
            .map(|k| {
                ParamSpec::new(format!("p{k:03}"), Distribution::float(0.0, 1.0).unwrap()).unwrap()
            })
            .collect();
        let space = SpaceSchema::new(specs).unwrap();
        let qmc = Qmc::new();
        let view = view(Some(space.clone()));
        let params = qmc.sample_relative(&view, &meta(3), &space).unwrap();
        assert_eq!(params.len(), space.len(), "every parameter is bound");
        for spec in &space {
            assert!(
                spec.distribution()
                    .contains(params.get(spec.name()).unwrap())
            );
        }
    }

    /// The independent fallback is Random's draw, bit for bit.
    #[test]
    fn independent_sampling_is_the_uniform_draw() {
        let qmc = Qmc::new();
        let dist = Distribution::float_log(1e-5, 1e-1).unwrap();
        for number in 0..32 {
            let trial = meta(number);
            let value = qmc
                .sample_independent(&view(None), &trial, "lr", &dist)
                .unwrap();
            assert_eq!(
                value,
                Random::new().draw(trial.sampler_seed, "lr", &dist).unwrap()
            );
        }
    }

    #[test]
    fn reseed_moves_nothing_and_state_is_absent() {
        let space = unit_square();
        let qmc = Qmc::new();
        let before = qmc.sample_relative(&view(None), &meta(5), &space).unwrap();
        qmc.reseed(12345);
        let after = qmc.sample_relative(&view(None), &meta(5), &space).unwrap();
        assert_eq!(before, after);
        assert!(qmc.state().unwrap().is_none());

        let boxed: std::sync::Arc<dyn Sampler> = std::sync::Arc::new(qmc);
        assert_eq!(
            boxed
                .infer_relative_space(&view(Some(space.clone())))
                .unwrap(),
            space
        );
    }

    #[test]
    fn a_declared_space_is_returned_verbatim() {
        let space = unit_square();
        assert_eq!(
            Qmc::new()
                .infer_relative_space(&view(Some(space.clone())))
                .unwrap(),
            space
        );
    }

    /// One point per column of the dyadic grid: the 1-D van der Corput
    /// projection of Sobol is a perfect stratified fill at n = 2^k.
    #[test]
    fn first_dimension_is_a_balanced_van_der_corput() {
        let mut seen = std::collections::BTreeSet::new();
        for index in 0..8 {
            let c = sobol_coordinate(index, 0).unwrap();
            // Eighths: 0, 1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8 — all distinct.
            seen.insert((c * 8.0) as u64);
        }
        assert_eq!(seen.len(), 8, "the first 8 points hit all eight columns");
    }
}
