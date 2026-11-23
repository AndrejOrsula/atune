//! Quasi-random low-discrepancy sampling via the Sobol and Halton sequences.
//!
//! Where [`Random`](crate::sampler::Random) draws each point independently —
//! and so leaves clumps and gaps that only wash out asymptotically — a
//! low-discrepancy sequence fills the unit hypercube *evenly at every prefix*.
//! For the first N evaluations of a search that is what you want: broad,
//! non-redundant coverage of the space before any model has data to learn from.
//!
//! [`Qmc`] generates the **Sobol sequence** by default, in-house,
//! **unscrambled**. The reference clones informed the direction-number
//! construction; none of their code is used. Two opt-in settings, both off by
//! default:
//!
//! - [`Qmc::new_with_halton`] (or [`Qmc::with_sequence`]) selects the **Halton
//!   sequence** instead: dimension `k` is the radical inverse of the index in
//!   the `k`-th prime base, as in `SciPy`'s `qmc.Halton` and Optuna's
//!   `QMCSampler(qmc_type="halton")`.
//! - [`Qmc::with_scramble`] randomizes the sequence from a caller-chosen seed,
//!   matching `QMCSampler(scramble=True, seed=…)`. Sobol gets Matoušek's
//!   **linear matrix scramble plus a digital shift** (`SciPy`'s `scramble=True`
//!   Sobol, Owen 2003 / Matoušek 1998); Halton gets **random digit
//!   permutations** (`SciPy`'s scrambled Halton, Owen 2017 Algorithm 1). Both
//!   keep the stratification of the unscrambled sequence — the first `2^k`
//!   scrambled Sobol points still put exactly one point in each of `2^k` equal
//!   bins of every coordinate — while removing its artefacts (the origin as
//!   the first point, the strong diagonal structure of low prime bases).
//!
//! # Which point a trial gets
//!
//! Trial number `n` gets the `n`-th point of the sequence (0-indexed), mapped
//! through the transform layer per parameter. The mapping is a **pure function
//! of `(n, space)`** — plus the scramble seed when scrambling is on, which is
//! fixed at construction — with no per-trial seed, no history and no state, so,
//! exactly like [`Grid`](crate::sampler::Grid), `Qmc` keeps the strongest
//! determinism the framework offers: trial `n`'s point is identical on every
//! machine, in every thread, at every worker count.
//!
//! The scramble is drawn from [`ChaCha8Rng`](rand_chacha::ChaCha8Rng) streams
//! derived per dimension from the scramble seed with
//! [`seed_for_name`] (names `"qmc/sobol/<dim>"` and `"qmc/halton/<dim>"`), so a
//! dimension's scramble does not depend on how many other dimensions the space
//! has. Pass the same seed to every worker of a distributed study — the study
//! seed is the natural choice — exactly as Optuna asks of its `seed` argument.
//!
//! By default, dimensions are assigned in the schema's **declaration order**:
//! the first declared parameter takes dimension 0, and so on, matching the
//! order-sensitive mapping used by `SciPy` and Optuna; unscrambled Halton on
//! this path also uses `SciPy`'s floating-point accumulation order. Every
//! constructor ([`Qmc::new`], [`Qmc::new_with_halton`], [`Default`]) starts there.
//! [`Qmc::with_schema_order(false)`](Qmc::with_schema_order) restores the
//! earlier default, **sorted name order** (the alphabetically-first parameter
//! takes dimension 0), which is independent of declaration order and
//! reproduces that default's points bit for bit. Inferred schemas keep their
//! sorted-name inference, so on them the two orders agree; declare a schema
//! when parameter-definition order matters.
//!
//! # Scope and the fallbacks
//!
//! - The even-coverage guarantee is **joint over the relative space**. A
//!   parameter sampled through
//!   [`sample_independent`](Sampler::sample_independent) — one the relative
//!   space did not cover — falls back to the uniform
//!   [`Random`](crate::sampler::Random) draw, matching Optuna's `QMCSampler`.
//! - Sobol direction numbers are embedded for the first [`SOBOL_DIMENSIONS`]
//!   dimensions, and Halton bases for the first [`HALTON_DIMENSIONS`]. A space
//!   wider than that models its extra dimensions with the uniform draw as well;
//!   it never fails or panics.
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
use crate::sampler::{Random, random};
use crate::seed;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::trial::TrialMeta;
use crate::view::StudyView;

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

/// The number of Halton dimensions this implementation covers directly — one
/// prime base per dimension, the first `256` primes (`2 ..= 1619`).
///
/// The cap bounds the per-trial cost of a scrambled draw (one digit
/// permutation of length `base` per digit position per dimension) and sits far
/// beyond the dimension at which Halton's high-base correlations make it a poor
/// design anyway. Beyond it, parameters fall back to the uniform draw, exactly
/// as past [`SOBOL_DIMENSIONS`] for Sobol.
pub const HALTON_DIMENSIONS: usize = 256;

/// `2^52`: the largest power of a Halton base used as a digit-expansion
/// denominator stays at or below it, so every radical inverse is an exact
/// integer ratio below `2^53` and the division is a single correctly rounded
/// operation that can never round up to `1.0`.
const HALTON_DENOMINATOR_CAP: u64 = 1 << 52;

/// Which low-discrepancy sequence a [`Qmc`] sampler draws.
/// This enum may gain variants; downstream matches must handle unknown variants.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QmcSequence {
    /// The Sobol sequence (Joe–Kuo direction numbers, Gray-code order) — the
    /// default, and the sequence `Qmc` has always produced.
    #[default]
    Sobol,
    /// The Halton sequence: dimension `k` is the radical inverse of the index
    /// in the `k`-th prime base (Halton 1960; `SciPy` `qmc.Halton`).
    Halton,
}

/// A quasi-random Sobol or Halton sampler.
///
/// Stateless: construct with [`Qmc::new`] (unscrambled Sobol, the default) or
/// [`Qmc::new_with_halton`], optionally randomize it with [`Qmc::with_scramble`], and
/// hand it to a study through
/// [`StudyBuilder::sampler`](crate::study::StudyBuilder::sampler). See the
/// module-level documentation for the sequences and their guarantees.
///
/// ```
/// use atune_core::sampler::{Qmc, Sampler};
/// use atune_core::id::{StudyId, TrialId, TrialNumber};
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
/// use atune_core::study::StudyView;
/// use atune_core::trial::TrialMeta;
///
/// let space = SpaceSchema::try_new([
///     ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
///     ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
/// ])
/// .unwrap();
///
/// let qmc = Qmc::new();
/// let view = StudyView::new(StudyId::new(0), vec![], Some(space.clone()));
/// let meta = TrialMeta::new_with_study_seed(TrialId::new(1), TrialNumber::new(0), 42);
///
/// // The very first Sobol point is the origin of the cube.
/// let first = qmc.sample_relative(&view, &meta, &space).unwrap();
/// assert_eq!(first.get("x"), Some(&atune_core::space::ParamValue::F64(0.0)));
///
/// // A scrambled sequence moves it off the origin, reproducibly per seed.
/// let scrambled = Qmc::new().with_scramble(7);
/// let a = scrambled.sample_relative(&view, &meta, &space).unwrap();
/// let b = scrambled.sample_relative(&view, &meta, &space).unwrap();
/// assert_eq!(a, b);
/// assert_ne!(a, first);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qmc {
    /// Which sequence to draw.
    sequence: QmcSequence,
    /// The scramble seed, or `None` for the unscrambled sequence.
    scramble: Option<u64>,
    /// Whether dimensions follow the schema's declaration order.
    schema_order: bool,
}

impl Default for Qmc {
    /// [`Qmc::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Qmc {
    /// Creates the default sampler: the **unscrambled Sobol** sequence with
    /// dimensions in schema declaration order.
    ///
    /// Add [`with_schema_order(false)`](Qmc::with_schema_order) for the earlier
    /// default, sorted parameter-name order.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sequence: QmcSequence::Sobol,
            scramble: None,
            schema_order: true,
        }
    }

    /// Creates an unscrambled **Halton** sampler, dimensions in schema
    /// declaration order like [`Qmc::new`].
    ///
    /// ```
    /// use atune_core::sampler::{Qmc, QmcSequence};
    ///
    /// assert_eq!(Qmc::new_with_halton().sequence(), QmcSequence::Halton);
    /// assert_eq!(Qmc::new_with_halton().scramble_seed(), None);
    /// assert!(Qmc::new_with_halton().schema_order());
    /// ```
    #[must_use]
    pub const fn new_with_halton() -> Self {
        Self {
            sequence: QmcSequence::Halton,
            scramble: None,
            schema_order: true,
        }
    }

    /// Selects the sequence, keeping the scramble setting.
    #[must_use]
    pub const fn with_sequence(mut self, sequence: QmcSequence) -> Self {
        self.sequence = sequence;
        self
    }

    /// Opts into a **seeded scramble** of the sequence (off by default).
    ///
    /// Sobol gets a linear matrix scramble plus a digital shift, Halton random
    /// digit permutations — the randomizations `SciPy`'s `scramble=True` applies
    /// and Optuna's `QMCSampler(scramble=True, seed=seed)` exposes. The points
    /// stay a pure function of `(seed, trial number, space)`; every worker of a
    /// study must use the same seed (the study seed is the natural choice).
    ///
    /// ```
    /// use atune_core::sampler::Qmc;
    ///
    /// let qmc = Qmc::new().with_scramble(42);
    /// assert_eq!(qmc.scramble_seed(), Some(42));
    /// ```
    #[must_use]
    pub const fn with_scramble(mut self, seed: u64) -> Self {
        self.scramble = Some(seed);
        self
    }

    /// Assigns sequence dimensions in the schema's declaration order (`true`,
    /// the default) or in sorted parameter-name order (`false`).
    ///
    /// Declaration order matches `SciPy` and Optuna, where the first declared
    /// parameter receives dimension zero; unscrambled Halton then also follows
    /// `SciPy`'s floating-point accumulation. Sorted name order was the
    /// default before declaration order was promoted, and `false` reproduces
    /// its points bit for bit.
    ///
    /// ```
    /// use atune_core::sampler::Qmc;
    ///
    /// assert!(Qmc::new().schema_order());
    /// assert!(!Qmc::new().with_schema_order(false).schema_order());
    /// ```
    #[must_use]
    pub const fn with_schema_order(mut self, enabled: bool) -> Self {
        self.schema_order = enabled;
        self
    }

    /// The sequence this sampler draws.
    #[must_use]
    pub const fn sequence(&self) -> QmcSequence {
        self.sequence
    }

    /// The scramble seed, or `None` for the unscrambled sequence.
    #[must_use]
    pub const fn scramble_seed(&self) -> Option<u64> {
        self.scramble
    }

    /// Whether sequence dimensions follow the schema's declaration order.
    #[must_use]
    pub const fn schema_order(&self) -> bool {
        self.schema_order
    }

    /// The unit coordinate of point `index` in dimension `dim`, or `None`
    /// beyond the sequence's covered dimensions.
    fn coordinate(&self, index: u64, dim: usize) -> Option<f64> {
        match (self.sequence, self.scramble) {
            (QmcSequence::Sobol, None) => sobol_coordinate(index, dim),
            (QmcSequence::Sobol, Some(seed)) => scrambled_sobol_coordinate(index, dim, seed),
            (QmcSequence::Halton, None) if self.schema_order => scipy_halton_coordinate(index, dim),
            (QmcSequence::Halton, scramble) => halton_coordinate(index, dim, scramble),
        }
    }

    /// The value of `dist` at dimension `dim` of point `index`, or the uniform
    /// [`Random`](crate::sampler::Random) draw when the dimension is beyond the
    /// sequence's covered dimensions.
    fn value(
        &self,
        meta: &TrialMeta,
        index: u64,
        dim: usize,
        name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        match self.coordinate(index, dim) {
            // Discrete supports take the cell the point falls in, so a
            // stratified sequence stays stratified over the support's values
            // `from_unit` alone rounds, halving both endpoints.
            Some(coordinate) => dist.from_unit(random::cell_coordinate(dist, coordinate)),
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
            None => study.intersection_space(),
        }
    }

    /// The Sobol (or Halton) point of this trial's number, dimension-assigned
    /// in declaration order, or by sorted name with schema order off.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`](crate::error::Error::InvalidSpace) if a declared
    /// distribution is malformed;
    /// [`Error::Sampler`](crate::error::Error::Sampler) once the trial number
    /// leaves the sequence's [`SOBOL_POINTS`] budget (Halton shares it, which
    /// keeps every index's digit expansion exact).
    fn sample_relative(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        // Declaration order by default; sorted name order when schema order
        // is off, the earlier default's trajectory.
        let mut sorted: Vec<(&str, &Distribution)> = space
            .iter()
            .map(|spec| (spec.name(), spec.distribution()))
            .collect();
        if !self.schema_order {
            sorted.sort_by(|a, b| a.0.cmp(b.0));
        }

        let index = trial.number.get();
        if index >= SOBOL_POINTS {
            // The direction numbers are 32 bits wide, so index 2^32 is point 0
            // again. Silently restarting the sequence would hand a "low
            // discrepancy" guarantee to a set of duplicated points.
            let sequence = match self.sequence {
                QmcSequence::Sobol => "Sobol",
                QmcSequence::Halton => "Halton",
            };
            return Err(Error::Sampler(format!(
                "qmc: trial number {index} is past the {SOBOL_POINTS}-point {sequence} budget; the \
                 sequence would repeat rather than fill"
            )));
        }
        let mut params = Assignment::new();
        for (dim, (name, dist)) in sorted.into_iter().enumerate() {
            params.insert(name, self.value(trial, index, dim, name, dist)?);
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

    /// A no-op: the point is a pure function of the trial number (and the
    /// construction-time scramble seed), so a reseed cannot move it without
    /// breaking the low-discrepancy guarantee — Optuna's `QMCSampler` likewise
    /// leaves its scramble seed alone on `reseed_rng`.
    /// See [`Random::reseed`](crate::sampler::Random) for the full argument.
    fn reseed(&self, _seed: u64) {}
}

/// Folds the Gray code of `index` over `directions` starting from `initial`,
/// returning the resulting `32`-bit coordinate in `[0, 1)`.
fn gray_xor_coordinate(index: u64, directions: &[u32], initial: u32) -> f64 {
    let gray = index ^ (index >> 1);
    let mut acc = initial;
    for (bit, &direction) in directions.iter().enumerate() {
        if (gray >> bit) & 1 == 1 {
            acc ^= direction;
        }
    }
    f64::from(acc) / SCALE
}

/// The `dim`-th Sobol coordinate of point `index`, in `[0, 1)`.
///
/// `None` when `dim` is beyond [`SOBOL_DIMENSIONS`]. Uses the Gray-code direct
/// evaluation: coordinate = XOR of the direction numbers selected by the set
/// bits of `gray(index)`.
fn sobol_coordinate(index: u64, dim: usize) -> Option<f64> {
    let v = direction_numbers(dim)?;
    Some(gray_xor_coordinate(index, &v, 0))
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

/// The `dim`-th coordinate of point `index` of the **scrambled** Sobol
/// sequence, in `[0, 1)`.
///
/// `None` when `dim` is beyond [`SOBOL_DIMENSIONS`]. The scramble is linear
/// over GF(2), so it is applied once to the direction numbers and the point is
/// still the Gray-code XOR of them — then XOR-ed with the digital shift, which
/// is `SciPy`'s `Sobol(scramble=True)` construction (`_scramble` plus
/// `_cscramble`).
fn scrambled_sobol_coordinate(index: u64, dim: usize, seed: u64) -> Option<f64> {
    let (directions, shift) = scrambled_direction_numbers(dim, seed)?;
    Some(gray_xor_coordinate(index, &directions, shift))
}

/// Dimension `dim`'s direction numbers under a **linear matrix scramble**
/// (Matoušek 1998), and its **digital shift**.
///
/// The scramble is a random lower-triangular binary matrix `L` with a unit
/// diagonal: output digit `k` (`k = 0` the most significant) is the parity of
/// input digit `k` plus a random subset of the *more significant* input digits.
/// A unit-diagonal triangular matrix is invertible and maps the first `k` digits
/// onto the first `k` digits, so every elementary dyadic interval keeps its
/// point count — the `(t, m, s)`-net property, and with it the per-coordinate
/// stratification, survives the scramble. The shift is a uniform `u32` combined
/// by XOR into every point, which does the same.
///
/// The RNG stream is fixed and documented: one
/// [`ChaCha8Rng`](rand_chacha::ChaCha8Rng) per dimension, seeded with
/// `seed_for_name(seed, "qmc/sobol/<dim>")`, draws the `32` matrix rows as one
/// `u32` each (most significant output digit first, masked to the strictly
/// lower triangle), then the shift as one more `u32`.
fn scrambled_direction_numbers(dim: usize, seed: u64) -> Option<([u32; BITS], u32)> {
    use rand::RngExt;

    let directions = direction_numbers(dim)?;
    let mut rng = seed::rng_from_seed(seed::seed_for_name(seed, &format!("qmc/sobol/{dim}")));
    let mut rows = [0_u32; BITS];
    for (k, row) in rows.iter_mut().enumerate() {
        // `1 << (31 - k)`, k in 0..32, never overflows; it is ≥ 1, so the
        // subtraction cannot underflow.
        let diagonal = 1_u32 << (BITS - 1 - k);
        // The bits strictly more significant than the diagonal digit.
        let above = !(diagonal | (diagonal - 1));
        *row = (rng.random::<u32>() & above) | diagonal;
    }
    let shift = rng.random::<u32>();
    let mut scrambled = [0_u32; BITS];
    for (out, &direction) in scrambled.iter_mut().zip(&directions) {
        *out = linear_scramble(&rows, direction);
    }
    Some((scrambled, shift))
}

/// Applies the scramble matrix `rows` to the 32-digit binary fraction `x`:
/// output digit `k` is the parity of `rows[k] & x`.
fn linear_scramble(rows: &[u32; BITS], x: u32) -> u32 {
    rows.iter().enumerate().fold(0_u32, |acc, (k, row)| {
        let digit = (row & x).count_ones() & 1;
        acc | (digit << (BITS - 1 - k))
    })
}

/// The Halton bases: the first [`HALTON_DIMENSIONS`] primes, computed once at
/// compile time.
const HALTON_BASES: [u64; HALTON_DIMENSIONS] = first_primes();

/// The first [`HALTON_DIMENSIONS`] primes, by trial division (a `const fn`, so
/// it runs in the compiler, never at sampling time).
const fn first_primes() -> [u64; HALTON_DIMENSIONS] {
    let mut primes = [0_u64; HALTON_DIMENSIONS];
    let mut count = 0;
    let mut candidate = 2_u64;
    while count < HALTON_DIMENSIONS {
        let mut divisor = 2_u64;
        let mut prime = true;
        while divisor * divisor <= candidate {
            if candidate.is_multiple_of(divisor) {
                prime = false;
                break;
            }
            divisor += 1;
        }
        if prime {
            primes[count] = candidate;
            count += 1;
        }
        candidate += 1;
    }
    primes
}

/// The `dim`-th Halton coordinate of point `index`, in `[0, 1)`: the radical
/// inverse of `index` in the `dim`-th prime base, optionally digit-scrambled.
///
/// `None` when `dim` is beyond [`HALTON_DIMENSIONS`]. The expansion uses the
/// `K` digits for which `base^K ≤ 2^52`, accumulated as an exact integer
/// numerator over the exact denominator `base^K`, so the unscrambled value is
/// the correctly rounded radical inverse (every index below [`SOBOL_POINTS`]
/// has at most `K` digits) and no value can round up to `1`.
///
/// Scrambling replaces digit `j` (least significant first) with
/// `π_j(digit)` for an independent uniform permutation `π_j` of
/// `0..base` — `SciPy`'s scrambled `van_der_corput` (Owen 2017, Algorithm 1),
/// which permutes all `K` digit positions, including the leading zeros of a
/// small index.
#[expect(
    clippy::cast_precision_loss,
    reason = "numerator and denominator are integers below 2^53, so both casts are exact"
)]
fn halton_coordinate(index: u64, dim: usize, scramble: Option<u64>) -> Option<f64> {
    let base = *HALTON_BASES.get(dim)?;
    let mut digits = 0_usize;
    let mut denominator = 1_u64;
    while let Some(next) = denominator
        .checked_mul(base)
        .filter(|next| *next <= HALTON_DENOMINATOR_CAP)
    {
        denominator = next;
        digits += 1;
    }
    let permutations = scramble.map(|seed| digit_permutations(dim, base, digits, seed));

    let mut rest = index;
    let mut weight = denominator;
    let mut numerator = 0_u64;
    for position in 0..digits {
        weight /= base;
        let digit = rest % base;
        rest /= base;
        let digit = permutations
            .as_ref()
            .and_then(|all| all.get(position))
            .zip(usize::try_from(digit).ok())
            .and_then(|(permutation, slot)| permutation.get(slot).copied())
            .unwrap_or(digit);
        // `digit < base` and `weight = base^(K-1-position)`, so the running sum
        // stays below `base^K ≤ 2^52`.
        numerator += digit * weight;
    }
    Some(numerator as f64 / denominator as f64)
}

/// The unscrambled radical inverse using `SciPy`'s low-to-high floating-point
/// accumulation order. Kept on the explicit schema-order path so its values
/// match `SciPy`'s `qmc.Halton` reference while the default stays bit-identical.
#[expect(
    clippy::cast_precision_loss,
    reason = "bases and digits are below 2^53, so the integer-to-float casts are exact"
)]
fn scipy_halton_coordinate(index: u64, dim: usize) -> Option<f64> {
    let base = *HALTON_BASES.get(dim)?;
    let base_float = base as f64;
    let mut rest = index;
    let mut factor = 1.0 / base_float;
    let mut coordinate = 0.0;
    while rest > 0 {
        coordinate += (rest % base) as f64 * factor;
        rest /= base;
        factor /= base_float;
    }
    Some(coordinate)
}

/// One uniform permutation of `0..base` per digit position, for Halton
/// dimension `dim`.
///
/// The RNG stream is fixed and documented: one
/// [`ChaCha8Rng`](rand_chacha::ChaCha8Rng) per dimension, seeded with
/// `seed_for_name(seed, "qmc/halton/<dim>")`, shuffles each position's identity
/// permutation in turn (least significant digit first) by Fisher–Yates from the
/// top, one `random_range(0..=i)` per swap.
fn digit_permutations(dim: usize, base: u64, digits: usize, seed: u64) -> Vec<Vec<u64>> {
    use rand::RngExt;

    let mut rng = seed::rng_from_seed(seed::seed_for_name(seed, &format!("qmc/halton/{dim}")));
    (0..digits)
        .map(|_| {
            let mut permutation: Vec<u64> = (0..base).collect();
            for i in (1..permutation.len()).rev() {
                let j = rng.random_range(0..=i);
                permutation.swap(i, j);
            }
            permutation
        })
        .collect()
}

#[cfg(test)]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "tests bin coordinates into grid cells"
)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{HALTON_DIMENSIONS, Qmc, QmcSequence, SOBOL_DIMENSIONS};
    use crate::error::Error;
    use crate::id::{StudyId, TrialId, TrialNumber};
    use crate::sampler::{Random, Sampler};
    use crate::space::{Distribution, ParamSpec, ParamValue, SpaceSchema};
    use crate::study::Direction;
    use crate::trial::{FrozenTrial, TrialMeta, TrialState};
    use crate::view::StudyView;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    const STUDY: StudyId = StudyId::new(1);

    fn view(space: Option<SpaceSchema>) -> StudyView {
        StudyView::new(STUDY, vec![Direction::Minimize], space)
    }

    fn meta(number: u64) -> TrialMeta {
        TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), 42)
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
        SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap()
    }

    /// A discrete support gets equal shares of a stratified sequence:
    /// over 64 Sobol points, each four-point support (`int`, stepped `int`,
    /// stepped `float`) draws every value 16 times. Rounding the raw
    /// coordinate gave each endpoint 8.
    #[test]
    fn discrete_supports_are_stratified_over_their_values() {
        for dist in [
            Distribution::try_new_with_int(0, 3).unwrap(),
            Distribution::try_new_with_stepped_int(0, 9, 3).unwrap(),
            Distribution::try_new_with_stepped_float(0.0, 1.5, 0.5).unwrap(),
        ] {
            let space =
                SpaceSchema::try_new([ParamSpec::try_new("k", dist.clone()).unwrap()]).unwrap();
            let study = view(Some(space.clone()));
            let qmc = Qmc::new();
            let mut counts = BTreeMap::<String, usize>::new();
            for number in 0..64 {
                let point = qmc.sample_relative(&study, &meta(number), &space).unwrap();
                let value = point.get("k").unwrap();
                assert!(dist.contains(value), "{dist:?}: {value:?}");
                *counts.entry(format!("{value:?}")).or_default() += 1;
            }
            assert_eq!(counts.len(), 4, "{dist:?}: {counts:?}");
            assert!(counts.values().all(|&n| n == 16), "{dist:?}: {counts:?}");
        }
    }

    /// Every Sobol coordinate is in `[0, 1)`, and the first point is the origin.
    #[test]
    fn coordinates_are_in_the_unit_interval() {
        for dim in 0..SOBOL_DIMENSIONS {
            assert_eq!(
                super::sobol_coordinate(0, dim),
                Some(0.0),
                "point 0 is the origin"
            );
            for index in 0..256 {
                let c = super::sobol_coordinate(index, dim).unwrap();
                assert!((0.0..1.0).contains(&c), "dim {dim} index {index}: {c}");
            }
        }
        assert_eq!(
            super::sobol_coordinate(0, SOBOL_DIMENSIONS),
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
            let other_seed =
                TrialMeta::new_with_study_seed(TrialId::new(1), TrialNumber::new(number), 999);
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
            let x = super::sobol_coordinate(index, 0).unwrap();
            let y = super::sobol_coordinate(index, 1).unwrap();
            sobol_hits[cell(x)][cell(y)] = true;
        }
        let sobol_cells = sobol_hits.iter().flatten().filter(|hit| **hit).count();

        // The same count for the framework's uniform sampler over the same n.
        let random = Random::new();
        let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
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
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("lin", Distribution::try_new_with_float(-2.5, 6.0).unwrap())
                .unwrap(),
            ParamSpec::try_new(
                "log",
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new(
                "step",
                Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("int", Distribution::try_new_with_int(-7, 7).unwrap()).unwrap(),
            ParamSpec::try_new(
                "intlog",
                Distribution::try_new_with_log_int(1, 1024).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new(
                "cat",
                Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("flag", Distribution::new_with_boolean()).unwrap(),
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
                ParamSpec::try_new(
                    format!("p{k:03}"),
                    Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                )
                .unwrap()
            })
            .collect();
        let space = SpaceSchema::try_new(specs).unwrap();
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
        let dist = Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap();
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

        let boxed: Arc<dyn Sampler> = Arc::new(qmc);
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

    /// A define-by-run study infers the visible, compatible intersection with
    /// the earliest trial's bounds — the same space [`Random`] infers.
    #[test]
    fn an_inferred_space_is_the_visible_compatible_intersection() {
        let mut study = view(None);
        let record = |number: u64, state: TrialState, params: &[(&str, Distribution)]| {
            let mut trial =
                FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
            trial.state = state;
            for (name, dist) in params {
                trial.distributions.insert((*name).to_owned(), dist.clone());
            }
            trial
        };
        let early = Distribution::try_new_with_float(-1.0, 1.0).unwrap();
        study.upsert(record(
            3,
            TrialState::Complete,
            &[
                ("x", Distribution::try_new_with_float(0.0, 9.0).unwrap()),
                ("kind", Distribution::new_with_boolean()),
            ],
        ));
        study.upsert(record(
            1,
            TrialState::Pruned,
            &[
                ("x", early.clone()),
                ("kind", Distribution::try_new_with_int(0, 3).unwrap()),
            ],
        ));
        study.upsert(record(0, TrialState::Failed, &[("y", early.clone())]));
        study.upsert(record(2, TrialState::Running, &[]));

        let inferred = Qmc::new().infer_relative_space(&study).unwrap();
        assert_eq!(inferred.distribution("x"), Some(&early));
        assert_eq!(inferred.len(), 1);
        assert_eq!(inferred, Random.infer_relative_space(&study).unwrap());
        assert!(
            Qmc::new()
                .infer_relative_space(&view(None))
                .unwrap()
                .is_empty()
        );
    }

    /// One point per column of the dyadic grid: the 1-D van der Corput
    /// projection of Sobol is a perfect stratified fill at n = 2^k.
    #[test]
    fn first_dimension_is_a_balanced_van_der_corput() {
        let mut seen = BTreeSet::new();
        for index in 0..8 {
            let c = super::sobol_coordinate(index, 0).unwrap();
            // Eighths: 0, 1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8 — all distinct.
            seen.insert((c * 8.0) as u64);
        }
        assert_eq!(seen.len(), 8, "the first 8 points hit all eight columns");
    }

    // =====================================================================
    // Opt-in scrambling and the Halton sequence
    // =====================================================================

    /// The default sampler is still the unscrambled Sobol sequence: the classic
    /// 2-D prefix `(0,0), (½,½), (¾,¼), (¼,¾)`, worked out by hand from the
    /// direction numbers, and `Qmc::new()` is `Qmc::default()`.
    #[test]
    fn the_default_is_the_unscrambled_sobol_sequence() {
        assert_eq!(Qmc::new(), Qmc::default());
        assert_eq!(Qmc::new().sequence(), QmcSequence::Sobol);
        assert_eq!(Qmc::new().scramble_seed(), None);

        let space = unit_square();
        let qmc = Qmc::new();
        let study = view(Some(space.clone()));
        let expected = [(0.0, 0.0), (0.5, 0.5), (0.75, 0.25), (0.25, 0.75)];
        for (number, (x, y)) in expected.into_iter().enumerate() {
            let params = qmc
                .sample_relative(&study, &meta(number as u64), &space)
                .unwrap();
            assert_eq!(params.get("x").and_then(ParamValue::as_f64), Some(x));
            assert_eq!(params.get("y").and_then(ParamValue::as_f64), Some(y));
        }
        // Selecting Sobol explicitly is the same sampler.
        assert_eq!(
            Qmc::new_with_halton().with_sequence(QmcSequence::Sobol),
            Qmc::new(),
            "with_sequence(Sobol) on an unscrambled sampler is the default"
        );
    }

    /// Scrambled points are a pure function of `(seed, index)`, lie in
    /// `[0, 1)`, differ between seeds and from the unscrambled sequence.
    #[test]
    fn scrambled_sobol_is_seeded_deterministic_and_in_the_unit_interval() {
        for dim in 0..SOBOL_DIMENSIONS {
            let mut differs_from_plain = false;
            let mut differs_between_seeds = false;
            for index in 0..512 {
                let a = super::scrambled_sobol_coordinate(index, dim, 7).unwrap();
                assert_eq!(Some(a), super::scrambled_sobol_coordinate(index, dim, 7));
                assert!((0.0..1.0).contains(&a), "dim {dim} index {index}: {a}");
                differs_from_plain |= Some(a) != super::sobol_coordinate(index, dim);
                differs_between_seeds |=
                    Some(a) != super::scrambled_sobol_coordinate(index, dim, 8);
            }
            assert!(
                differs_from_plain,
                "dim {dim}: the scramble must move points"
            );
            assert!(differs_between_seeds, "dim {dim}: the seed must matter");
        }
        assert_eq!(
            super::scrambled_sobol_coordinate(0, SOBOL_DIMENSIONS, 7),
            None
        );
    }

    /// THE STRATIFICATION ORACLE: the first `2^k` scrambled Sobol points put
    /// exactly one point in each of `2^k` equal bins of every coordinate, for
    /// every `k ≤ 10`, every embedded dimension and several seeds — the
    /// property the unit-diagonal scramble and the digital shift preserve.
    #[test]
    fn scrambled_sobol_prefixes_are_stratified_in_every_coordinate() {
        for seed in [0_u64, 1, 42, u64::MAX] {
            for dim in 0..SOBOL_DIMENSIONS {
                for k in 0..=10_u32 {
                    let bins = 1_u64 << k;
                    let mut seen = vec![false; bins as usize];
                    for index in 0..bins {
                        let c = super::scrambled_sobol_coordinate(index, dim, seed).unwrap();
                        let bin = (c * bins as f64) as usize;
                        assert!(
                            !seen[bin],
                            "seed {seed} dim {dim} k {k}: bin {bin} hit twice"
                        );
                        seen[bin] = true;
                    }
                }
            }
        }
    }

    /// The scrambled 2-D prefix is still a `(0, m, 2)`-net: the first `2^m`
    /// points of dimensions 0 and 1 put **exactly one** point in every
    /// elementary dyadic interval `[i/2^a, (i+1)/2^a) × [j/2^b, (j+1)/2^b)` with
    /// `a + b = m` — for `m = 6` that is the 8×8 grid and every other shape from
    /// 64×1 to 1×64 — for every `m ≤ 10` and several seeds.
    ///
    /// The unscrambled first two Sobol dimensions form a `(0, m, 2)`-net for
    /// every `m`, and Matoušek's unit-diagonal lower-triangular scramble plus
    /// a digital shift maps each elementary interval bijectively onto another
    /// of the same shape, so the property must survive exactly — no tolerance.
    /// Every coordinate is `k / 2^32`, so scaling by `2^a` and flooring is exact.
    #[test]
    fn scrambled_sobol_still_fills_the_square() {
        for seed in [0_u64, 3, 42, u64::MAX] {
            let mut moved = false;
            for m in 0..=10_u32 {
                let n = 1_u64 << m;
                let points: Vec<(f64, f64)> = (0..n)
                    .map(|index| {
                        let x = super::scrambled_sobol_coordinate(index, 0, seed).unwrap();
                        let y = super::scrambled_sobol_coordinate(index, 1, seed).unwrap();
                        moved |= Some(x) != super::sobol_coordinate(index, 0)
                            || Some(y) != super::sobol_coordinate(index, 1);
                        (x, y)
                    })
                    .collect();
                for a in 0..=m {
                    let b = m - a;
                    let (cols, rows) = (1_u64 << a, 1_u64 << b);
                    let mut hits = vec![0_u32; n as usize];
                    for &(x, y) in &points {
                        let i = (x * cols as f64) as u64;
                        let j = (y * rows as f64) as u64;
                        hits[(i * rows + j) as usize] += 1;
                    }
                    assert!(
                        hits.iter().all(|&count| count == 1),
                        "seed {seed} m {m}: the {cols}×{rows} intervals are not one point \
                         each: {hits:?}"
                    );
                }
            }
            assert!(moved, "seed {seed}: the scramble must move the 2-D prefix");
        }
    }

    /// Through the sampler: a scrambled draw ignores the per-trial seed (it is
    /// keyed on the construction seed only) and every kind lands in support.
    #[test]
    fn a_scrambled_sampler_is_pure_in_trial_number_and_in_support() {
        let space = unit_square();
        let study = view(Some(space.clone()));
        let qmc = Qmc::new().with_scramble(11);
        assert_eq!(qmc.scramble_seed(), Some(11));
        for number in 0..32 {
            let a = qmc.sample_relative(&study, &meta(number), &space).unwrap();
            let other =
                TrialMeta::new_with_study_seed(TrialId::new(9), TrialNumber::new(number), 999);
            assert_eq!(a, qmc.sample_relative(&study, &other, &space).unwrap());
            let x = a.get("x").and_then(ParamValue::as_f64).unwrap();
            assert_eq!(x, super::scrambled_sobol_coordinate(number, 0, 11).unwrap());
        }
        for sampler in [
            Qmc::new().with_scramble(5),
            Qmc::new_with_halton().with_scramble(5),
        ] {
            assert_every_kind_in_support(sampler);
        }
        assert_every_kind_in_support(Qmc::new_with_halton());
    }

    fn assert_every_kind_in_support(qmc: Qmc) {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("lin", Distribution::try_new_with_float(-2.5, 6.0).unwrap())
                .unwrap(),
            ParamSpec::try_new(
                "log",
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new(
                "step",
                Distribution::try_new_with_stepped_float(0.0, 11.0, 3.0).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("int", Distribution::try_new_with_int(-7, 7).unwrap()).unwrap(),
            ParamSpec::try_new(
                "cat",
                Distribution::try_new_with_categorical_labels(["a", "b", "c"]).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("flag", Distribution::new_with_boolean()).unwrap(),
        ])
        .unwrap();
        let study = view(Some(space.clone()));
        for number in 0..128 {
            let params = qmc.sample_relative(&study, &meta(number), &space).unwrap();
            assert_eq!(params.len(), space.len());
            for spec in &space {
                assert!(
                    spec.distribution()
                        .contains(params.get(spec.name()).unwrap()),
                    "{qmc:?} trial {number}: {}",
                    spec.name()
                );
            }
        }
    }

    /// The Halton prefix is the radical inverse, value for value: bases 2, 3
    /// and 5 for the first five indices, each written out by hand.
    #[test]
    fn halton_points_are_the_known_radical_inverses() {
        let base2 = [0.0, 1.0 / 2.0, 1.0 / 4.0, 3.0 / 4.0, 1.0 / 8.0];
        let base3 = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 / 9.0, 4.0 / 9.0];
        let base5 = [0.0, 1.0 / 5.0, 2.0 / 5.0, 3.0 / 5.0, 4.0 / 5.0];
        for index in 0..5_u64 {
            let i = index as usize;
            assert_eq!(super::halton_coordinate(index, 0, None), Some(base2[i]));
            assert_eq!(super::halton_coordinate(index, 1, None), Some(base3[i]));
            assert_eq!(super::halton_coordinate(index, 2, None), Some(base5[i]));
        }
        // Index 5 in base 5 is `10₅`, whose inverse is `0.01₅ = 1/25`; index 7
        // in base 2 is `111₂` → `0.111₂ = 7/8`.
        assert_eq!(super::halton_coordinate(5, 2, None), Some(1.0 / 25.0));
        assert_eq!(super::halton_coordinate(7, 0, None), Some(7.0 / 8.0));
        // The bases really are the primes, in order.
        assert_eq!(&super::HALTON_BASES[..6], &[2, 3, 5, 7, 11, 13]);
        assert_eq!(super::HALTON_BASES[HALTON_DIMENSIONS - 1], 1619);
        assert_eq!(super::halton_coordinate(0, HALTON_DIMENSIONS, None), None);

        // Through the sampler, with sorted-name dimension assignment.
        let space = unit_square();
        let study = view(Some(space.clone()));
        for number in 0..5_u64 {
            let params = Qmc::new_with_halton()
                .sample_relative(&study, &meta(number), &space)
                .unwrap();
            let i = number as usize;
            assert_eq!(params.get("x").and_then(ParamValue::as_f64), Some(base2[i]));
            assert_eq!(params.get("y").and_then(ParamValue::as_f64), Some(base3[i]));
        }
    }

    /// `SciPy` 1.15.3 `qmc.Halton(d=11, scramble=False).random(16)`. The names
    /// intentionally expose lexical ordering (`p10` sorts before `p2`); the
    /// values are hardcoded from `SciPy` to pin declaration-order assignment.
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "the complete independent SciPy matrix is the regression fixture"
    )]
    fn schema_order_assigns_halton_dimensions_in_declaration_order() {
        let specs = (0..11).map(|index| {
            ParamSpec::try_new(
                format!("p{index}"),
                Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            )
            .unwrap()
        });
        let space = SpaceSchema::try_new(specs).unwrap();
        let study = view(Some(space.clone()));
        let expected: [[f64; 11]; 16] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [
                0.5,
                0.333_333_333_333_333_3,
                0.2,
                0.142_857_142_857_142_85,
                0.090_909_090_909_090_91,
                0.076_923_076_923_076_93,
                0.058_823_529_411_764_705,
                0.052_631_578_947_368_42,
                0.043_478_260_869_565_216,
                0.034_482_758_620_689_655,
                0.032_258_064_516_129_03,
            ],
            [
                0.25,
                0.666_666_666_666_666_6,
                0.4,
                0.285_714_285_714_285_7,
                0.181_818_181_818_181_82,
                0.153_846_153_846_153_85,
                0.117_647_058_823_529_41,
                0.105_263_157_894_736_84,
                0.086_956_521_739_130_43,
                0.068_965_517_241_379_31,
                0.064_516_129_032_258_06,
            ],
            [
                0.75,
                0.111_111_111_111_111_1,
                0.600_000_000_000_000_1,
                0.428_571_428_571_428_55,
                0.272_727_272_727_272_7,
                0.230_769_230_769_230_78,
                0.176_470_588_235_294_1,
                0.157_894_736_842_105_25,
                0.130_434_782_608_695_65,
                0.103_448_275_862_068_96,
                0.096_774_193_548_387_1,
            ],
            [
                0.125,
                0.444_444_444_444_444_4,
                0.8,
                0.571_428_571_428_571_4,
                0.363_636_363_636_363_65,
                0.307_692_307_692_307_7,
                0.235_294_117_647_058_82,
                0.210_526_315_789_473_67,
                0.173_913_043_478_260_86,
                0.137_931_034_482_758_62,
                0.129_032_258_064_516_13,
            ],
            [
                0.625,
                0.777_777_777_777_777_7,
                0.04,
                0.714_285_714_285_714_2,
                0.454_545_454_545_454_6,
                0.384_615_384_615_384_64,
                0.294_117_647_058_823_54,
                0.263_157_894_736_842_1,
                0.217_391_304_347_826_08,
                0.172_413_793_103_448_3,
                0.161_290_322_580_645_16,
            ],
            [
                0.375,
                0.222_222_222_222_222_2,
                0.240_000_000_000_000_02,
                0.857_142_857_142_857_1,
                0.545_454_545_454_545_4,
                0.461_538_461_538_461_56,
                0.352_941_176_470_588_2,
                0.315_789_473_684_210_5,
                0.260_869_565_217_391_3,
                0.206_896_551_724_137_93,
                0.193_548_387_096_774_2,
            ],
            [
                0.875,
                0.555_555_555_555_555_6,
                0.44,
                0.020_408_163_265_306_12,
                0.636_363_636_363_636_4,
                0.538_461_538_461_538_5,
                0.411_764_705_882_352_9,
                0.368_421_052_631_578_9,
                0.304_347_826_086_956_54,
                0.241_379_310_344_827_57,
                0.225_806_451_612_903_22,
            ],
            [
                0.0625,
                0.888_888_888_888_888_8,
                0.640_000_000_000_000_1,
                0.163_265_306_122_448_97,
                0.727_272_727_272_727_3,
                0.615_384_615_384_615_4,
                0.470_588_235_294_117_64,
                0.421_052_631_578_947_35,
                0.347_826_086_956_521_73,
                0.275_862_068_965_517_24,
                0.258_064_516_129_032_25,
            ],
            [
                0.5625,
                0.037_037_037_037_037_035,
                0.840_000_000_000_000_1,
                0.306_122_448_979_591_84,
                0.818_181_818_181_818_2,
                0.692_307_692_307_692_3,
                0.529_411_764_705_882_4,
                0.473_684_210_526_315_76,
                0.391_304_347_826_086_9,
                0.310_344_827_586_206_9,
                0.290_322_580_645_161_25,
            ],
            [
                0.3125,
                0.370_370_370_370_370_35,
                0.08,
                0.448_979_591_836_734_7,
                0.909_090_909_090_909_2,
                0.769_230_769_230_769_3,
                0.588_235_294_117_647_1,
                0.526_315_789_473_684_2,
                0.434_782_608_695_652_16,
                0.344_827_586_206_896_6,
                0.322_580_645_161_290_3,
            ],
            [
                0.8125,
                0.703_703_703_703_703_7,
                0.28,
                0.591_836_734_693_877_5,
                0.008_264_462_809_917_356,
                0.846_153_846_153_846_3,
                0.647_058_823_529_411_8,
                0.578_947_368_421_052_7,
                0.478_260_869_565_217_4,
                0.379_310_344_827_586_2,
                0.354_838_709_677_419_4,
            ],
            [
                0.1875,
                0.148_148_148_148_148_14,
                0.480_000_000_000_000_04,
                0.734_693_877_551_020_3,
                0.099_173_553_719_008_27,
                0.923_076_923_076_923_1,
                0.705_882_352_941_176_4,
                0.631_578_947_368_421,
                0.521_739_130_434_782_6,
                0.413_793_103_448_275_86,
                0.387_096_774_193_548_4,
            ],
            [
                0.6875,
                0.481_481_481_481_481_45,
                0.68,
                0.877_551_020_408_163_2,
                0.190_082_644_628_099_18,
                0.005_917_159_763_313_61,
                0.764_705_882_352_941_1,
                0.684_210_526_315_789_4,
                0.565_217_391_304_347_8,
                0.448_275_862_068_965_5,
                0.419_354_838_709_677_4,
            ],
            [
                0.4375,
                0.814_814_814_814_814_7,
                0.88,
                0.040_816_326_530_612_24,
                0.280_991_735_537_190_03,
                0.082_840_236_686_390_54,
                0.823_529_411_764_705_8,
                0.736_842_105_263_157_9,
                0.608_695_652_173_913_1,
                0.482_758_620_689_655_14,
                0.451_612_903_225_806_44,
            ],
            [
                0.9375,
                0.259_259_259_259_259_24,
                0.12,
                0.183_673_469_387_755_08,
                0.371_900_826_446_281,
                0.159_763_313_609_467_47,
                0.882_352_941_176_470_6,
                0.789_473_684_210_526_3,
                0.652_173_913_043_478_3,
                0.517_241_379_310_344_9,
                0.483_870_967_741_935_5,
            ],
        ];
        let qmc = Qmc::new_with_halton().with_schema_order(true);
        for (index, expected_point) in expected.iter().enumerate() {
            let params = qmc
                .sample_relative(&study, &meta(index as u64), &space)
                .unwrap();
            for (dimension, expected_value) in expected_point.iter().enumerate() {
                let name = format!("p{dimension}");
                let actual = params.get(&name).and_then(ParamValue::as_f64).unwrap();
                assert_eq!(actual.to_bits(), expected_value.to_bits(), "{index} {name}");
            }
        }

        // Declaration order is the default.
        assert_eq!(Qmc::new_with_halton(), qmc);
        // Schema order off is the earlier default: sorted-name order and its
        // historical arithmetic, so that output stays reachable.
        let legacy = Qmc::new_with_halton()
            .with_schema_order(false)
            .sample_relative(&study, &meta(1), &space)
            .unwrap();
        assert_eq!(legacy.get("p10").and_then(ParamValue::as_f64), Some(0.2));
        assert_eq!(
            legacy.get("p2").and_then(ParamValue::as_f64),
            Some(1.0 / 7.0)
        );
    }

    #[test]
    fn schema_order_assigns_sobol_dimensions_in_declaration_order() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("z", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
            ParamSpec::try_new("a", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let study = view(Some(space.clone()));
        let schema_order = Qmc::new().with_schema_order(true);
        assert_eq!(Qmc::new(), schema_order, "declaration order is the default");
        let sorted = Qmc::new().with_schema_order(false);
        for index in 0..8 {
            let in_order = schema_order
                .sample_relative(&study, &meta(index), &space)
                .unwrap();
            let by_name = sorted
                .sample_relative(&study, &meta(index), &space)
                .unwrap();
            assert_eq!(
                in_order.get("z"),
                by_name.get("a"),
                "schema dimension 0 must map to z at trial {index}"
            );
            assert_eq!(
                in_order.get("a"),
                by_name.get("z"),
                "schema dimension 1 must map to a at trial {index}"
            );
        }
    }

    /// Scrambled Halton is seeded-deterministic, in `[0, 1)`, and keeps the
    /// base-`b` stratification of its first `b^k` points.
    #[test]
    fn scrambled_halton_is_deterministic_in_range_and_stratified() {
        for dim in [0_usize, 1, 2, 7, HALTON_DIMENSIONS - 1] {
            for index in [0_u64, 1, 2, 1000, u64::from(u32::MAX)] {
                let a = super::halton_coordinate(index, dim, Some(9)).unwrap();
                assert_eq!(Some(a), super::halton_coordinate(index, dim, Some(9)));
                assert!((0.0..1.0).contains(&a), "dim {dim} index {index}: {a}");
            }
            let plain_max = super::halton_coordinate(u64::from(u32::MAX), dim, None).unwrap();
            assert!((0.0..1.0).contains(&plain_max));
        }
        assert_ne!(
            super::halton_coordinate(1, 0, Some(9)),
            super::halton_coordinate(1, 0, Some(10)),
            "the seed must matter"
        );
        for (dim, base, levels) in [(0_usize, 2_u64, 8_u32), (1, 3, 5), (2, 5, 3)] {
            for k in 1..=levels {
                let bins = base.pow(k);
                let mut seen = vec![false; bins as usize];
                for index in 0..bins {
                    let c = super::halton_coordinate(index, dim, Some(4)).unwrap();
                    let bin = ((c * bins as f64) as usize).min(bins as usize - 1);
                    assert!(!seen[bin], "base {base} k {k}: bin {bin} hit twice");
                    seen[bin] = true;
                }
            }
        }
    }

    /// Scrambling Halton really moves its points: through the sampler, for the
    /// same trial numbers, every scrambled coordinate differs from the plain
    /// radical inverse and stays in support; and the first point — the origin
    /// in every base unscrambled — is instead `Σ_j π_j(0)·b^-(j+1)`, the image of
    /// index 0's all-zero digits under the per-position permutations.
    ///
    /// A scrambled coordinate equals the plain one only if every one of its
    /// `K` permuted digits happens to be fixed (probability `≤ 2^-52` in base
    /// 2), so "differs at every point" holds for these fixed seeds.
    #[expect(
        clippy::cast_possible_wrap,
        reason = "Halton digit-position exponents are at most 52"
    )]
    #[test]
    fn scrambled_halton_moves_every_point_off_the_radical_inverse() {
        let space = SpaceSchema::try_new([
            ParamSpec::try_new("a", Distribution::try_new_with_float(-2.5, 6.0).unwrap()).unwrap(),
            ParamSpec::try_new(
                "b",
                Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("c", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ])
        .unwrap();
        let study = view(Some(space.clone()));
        for seed in [0_u64, 1, 42, u64::MAX] {
            let scrambled = Qmc::new_with_halton().with_scramble(seed);
            for number in 0..64 {
                let plain = Qmc::new_with_halton()
                    .sample_relative(&study, &meta(number), &space)
                    .unwrap();
                let mixed = scrambled
                    .sample_relative(&study, &meta(number), &space)
                    .unwrap();
                for spec in &space {
                    let value = mixed.get(spec.name()).unwrap();
                    assert!(
                        spec.distribution().contains(value),
                        "seed {seed} trial {number}: {} = {value:?} outside support",
                        spec.name()
                    );
                    assert_ne!(
                        Some(value),
                        plain.get(spec.name()),
                        "seed {seed} trial {number}: {} was not scrambled",
                        spec.name()
                    );
                }
            }

            for dim in [0_usize, 1, 2, 7, 31, HALTON_DIMENSIONS - 1] {
                let base = super::HALTON_BASES[dim];
                assert_eq!(super::halton_coordinate(0, dim, None), Some(0.0));
                let first = super::halton_coordinate(0, dim, Some(seed)).unwrap();
                assert_ne!(
                    first, 0.0,
                    "seed {seed} dim {dim}: the first point is still the radical inverse"
                );
                // Index 0 has digit 0 in every position, so position j
                // contributes π_j(0) · base^-(j+1).
                let digits = {
                    let mut k = 0_usize;
                    let mut power = 1_u64;
                    while power
                        .checked_mul(base)
                        .is_some_and(|next| next <= super::HALTON_DENOMINATOR_CAP)
                    {
                        power *= base;
                        k += 1;
                    }
                    k
                };
                let permutations = super::digit_permutations(dim, base, digits, seed);
                let expected: f64 = permutations
                    .iter()
                    .enumerate()
                    .map(|(j, permutation)| {
                        permutation[0] as f64 / (base as f64).powi(j as i32 + 1)
                    })
                    .sum();
                assert!(
                    (first - expected).abs() < 1e-12,
                    "seed {seed} dim {dim}: {first} is not the permuted zero digits {expected}"
                );
            }
        }
    }

    /// Halton has its own budget message and its own dimension fallback.
    #[test]
    fn halton_shares_the_budget_and_falls_back_past_its_bases() {
        let space = unit_square();
        let study = view(Some(space.clone()));
        let err = Qmc::new_with_halton()
            .sample_relative(&study, &meta(super::SOBOL_POINTS), &space)
            .expect_err("Halton shares the 2^32 budget");
        assert!(
            matches!(err, Error::Sampler(ref message) if message.contains("Halton budget")),
            "{err:?}"
        );

        let specs: Vec<ParamSpec> = (0..HALTON_DIMENSIONS + 2)
            .map(|k| {
                ParamSpec::try_new(
                    format!("p{k:04}"),
                    Distribution::try_new_with_float(0.0, 1.0).unwrap(),
                )
                .unwrap()
            })
            .collect();
        let wide = SpaceSchema::try_new(specs).unwrap();
        let trial = meta(3);
        let params = Qmc::new_with_halton()
            .sample_relative(&view(Some(wide.clone())), &trial, &wide)
            .unwrap();
        assert_eq!(params.len(), wide.len());
        let last = format!("p{:04}", HALTON_DIMENSIONS + 1);
        let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
        assert_eq!(
            params.get(&last),
            Some(
                &Random::new()
                    .draw(trial.sampler_seed, &last, &dist)
                    .unwrap()
            ),
            "a dimension past the bases is the uniform draw"
        );
    }
}
