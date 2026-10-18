//! The multi-seed protocol: trials as fans of replicates (RL headline #1).
//!
//! The ICML-2023 finding — reinforcement-learning configurations *overfit their
//! tuning seeds*, sometimes catastrophically — is a type here, not a footnote
//! ([use a multi-seed evaluation
//! protocol](https://andrejorsula.github.io/atune/latest/howto/multi-seed-rl-protocol/)).
//! A [`SeedProtocol`] turns one trial into a
//! **fan of replicates**: the same configuration evaluated under *k* seeds. The
//! per-seed values are stored as sub-results and never lost; the sampler sees
//! their [`Aggregate`] as the trial's objective.
//!
//! ```
//! use atune_core::seed_protocol::{Aggregate, Pairing, SeedProtocol};
//!
//! // Three paired (common-random-numbers) tune seeds, aggregated with the
//! // interquartile mean, and five disjoint test seeds for the final stage.
//! let protocol = SeedProtocol::new()
//!     .with_tune_seeds(3)
//!     .with_test_seeds(5)
//!     .with_pairing(Pairing::Paired)
//!     .with_aggregate(Aggregate::Iqm);
//!
//! assert!(protocol.fans());
//! assert_eq!(protocol.effective_tune_seeds(), 3);
//! // The default is single-seed: no fan, nothing changes for a non-RL study.
//! assert!(!SeedProtocol::new().fans());
//! ```
//!
//! # The three moving parts
//!
//! - **The fan width** ([`SeedProtocol::tune_seeds`]) — `k` replicates per
//!   trial. The default is `1` (OFF): a single-seed study behaves exactly as it
//!   did before this protocol existed. `k >= 2` turns on the fan.
//! - **The pairing** ([`Pairing`]) — [`Paired`](Pairing::Paired) is common
//!   random numbers: replicate *j* draws the *same* seed in every trial, so two
//!   configurations are compared under identical randomness (variance
//!   reduction, offered by nobody mainstream). [`Independent`](Pairing::Independent)
//!   folds the trial number in too, so every replicate of every trial is a
//!   fresh draw.
//! - **The aggregate** ([`Aggregate`]) — how the *k* per-seed values collapse
//!   into the one number the sampler ranks: [`Mean`](Aggregate::Mean),
//!   [`Median`](Aggregate::Median), [`Iqm`](Aggregate::Iqm) (the `rliable`
//!   lesson: robust to outlier seeds) or [`MeanMinusStd`](Aggregate::MeanMinusStd)
//!   (risk-averse).
//!
//! # The seed formulas (the load-bearing determinism detail)
//!
//! Every replicate seed is a pure function of the study seed and the pairing,
//! built from the frozen [`seed_for`] mixing function so it inherits the
//! [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/):
//!
//! | Pairing | Tune seed of replicate *j* | Test seed of replicate *j* |
//! |---|---|---|
//! | [`Paired`](Pairing::Paired) | <code>seed_for(study_seed, [PAIRED_TRIAL_SLOT], Replicate(j))</code> | <code>seed_for(study_seed, PAIRED_TRIAL_SLOT, Replicate([TEST_REPLICATE_OFFSET] + j))</code> |
//! | [`Independent`](Pairing::Independent) | `seed_for(study_seed, trial_number, Replicate(j))` | `seed_for(study_seed, trial_number, Replicate(TEST_REPLICATE_OFFSET + j))` |
//!
//! The paired row does **not** contain the trial number — that is the whole
//! point: replicate *j* of trial *i* and of trial *i + 1* draw the *identical*
//! seed, which is common random numbers. The tune and test streams never
//! collide because the test replicate index is shifted by
//! [`TEST_REPLICATE_OFFSET`].

use crate::error::{Error, Result};
use crate::seed::{Stream, seed_for};
use crate::study::Direction;
use serde::{Deserialize, Serialize};

mod json_safe;

/// The fixed trial-number slot paired ([`Pairing::Paired`]) seeds are derived
/// from, in place of the real trial number.
///
/// Using a constant here is exactly what makes a paired replicate seed a pure
/// function of `(study_seed, replicate_index)` — independent of which trial is
/// being evaluated — and therefore identical across every trial. Its value is
/// part of the stability commitment: changing it resamples every paired study.
pub const PAIRED_TRIAL_SLOT: u64 = 0;

/// The offset added to a test replicate's index so the test seed stream is
/// disjoint from the tune stream.
///
/// Tune replicate *j* uses <code>[Stream::Replicate]\(j)</code>; test replicate *j* uses
/// `Stream::Replicate(TEST_REPLICATE_OFFSET + j)`. As long as the tune fan
/// width stays below `2^31` (it always does — it is a handful of seeds) the two
/// streams can never overlap, so a configuration is never tested on a seed it
/// was tuned on. Part of the stability commitment.
pub const TEST_REPLICATE_OFFSET: u32 = 1 << 31;

/// The largest fan width, tune or test, a study configuration may declare.
///
/// Two limits meet here and the tighter one wins. The *correctness* limit is
/// [`TEST_REPLICATE_OFFSET`]: at or above it the tune stream would reach into
/// the test stream's replicate indices and a configuration could be tested on a
/// seed it was tuned on, while `test_seed`'s saturating add would collapse
/// every high replicate onto one stream. The *practical* limit is far lower —
/// every replicate in a fan is a whole evaluation of the objective, held in
/// memory together — so the enforced cap sits where a fan is still a fan rather
/// than an accident, and a study that wants more is asking for something the
/// aggregate was never meant to average.
pub const MAX_FAN_WIDTH: u32 = 4096;

/// The `kind` tag of the per-trial replicate-fan state blob.
///
/// The fan is persisted as a typed [`StateBlob`](crate::storage::StateBlob) on
/// an independently keyed [`Scope::Named`](crate::storage::Scope::Named) slot.
/// Historical v1 data in [`Scope::Trial`](crate::storage::Scope::Trial) remains
/// readable, but new fan and retry writes cannot collide.
pub const FAN_BLOB_KIND: &str = "atune.fan";

/// The schema version of the [`FAN_BLOB_KIND`] payload ([`ReplicateFan`]).
pub const FAN_BLOB_VERSION: u32 = 1;

pub(crate) const FAN_STATE: crate::storage::trial_state::TrialStateSpec =
    crate::storage::trial_state::TrialStateSpec::new(FAN_BLOB_KIND, FAN_BLOB_VERSION, true);

/// The independently keyed state scope for a trial's replicate fan.
///
/// Readers retain compatibility with the historical
/// [`Scope::Trial`](crate::storage::Scope::Trial) slot,
/// but all new fan writes use this key so retry lineage cannot overwrite the
/// fan (or vice versa).
#[must_use]
pub fn fan_scope(study: crate::id::StudyId, trial: crate::id::TrialId) -> crate::storage::Scope {
    FAN_STATE.scope(study, trial)
}

/// How a replicate's seed depends on the trial it belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Pairing {
    /// Common random numbers: replicate *j* uses the **same** seed in every
    /// trial, so two configurations are compared under identical randomness.
    ///
    /// This is the cheap-to-offer variance reduction the RL protocol calls
    /// out. The seed does not depend on the trial number.
    #[default]
    Paired,
    /// Every replicate of every trial draws a fresh seed: the trial number is
    /// folded into the derivation as well.
    Independent,
}

/// How the per-seed values of a fan collapse into one sampler-visible number.
///
/// The aggregate is computed identically whatever the study's
/// [`Direction`] — the direction only decides which aggregate *wins* (via
/// [`Direction::is_better`]), never how it is computed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Aggregate {
    /// The arithmetic mean of the replicates.
    Mean,
    /// The median (the average of the two middle values for an even count).
    Median,
    /// The **interquartile mean**: the mean of the middle 50%, dropping the
    /// bottom and top `floor(k / 4)` replicates each (the `rliable` estimator,
    /// robust to a lucky or unlucky seed).
    ///
    /// The trimming rule for small `k` is documented on
    /// [`Aggregate::apply`]; for `k <= 3` nothing is trimmed and the IQM equals
    /// the plain mean.
    Iqm,
    /// `mean - lambda * std`, with the **population** standard deviation
    /// (divided by `k`, so it is `0` — not undefined — for a single replicate).
    ///
    /// A risk-averse aggregate: it prefers configurations that are both good and
    /// *consistent*. It is computed identically regardless of direction, so for
    /// a [`Minimize`](Direction::Minimize) study — where subtracting the spread
    /// rewards inconsistency — the risk-averse choice is a **negative**
    /// `lambda`.
    MeanMinusStd(f64),
}

impl Aggregate {
    /// Collapses `values` (the per-seed objective values of one objective
    /// dimension) into a single number.
    ///
    /// # Non-finite values
    ///
    /// A `NaN` or `±inf` replicate is a real observation about a diverging run,
    /// so it is neither rejected nor rounded: it propagates into the result
    /// (a mean containing `NaN` is `NaN`), where
    /// [`Direction::is_better`] then ensures it can never silently win a
    /// comparison. Sorting for [`Median`](Aggregate::Median) and
    /// [`Iqm`](Aggregate::Iqm) uses [`f64::total_cmp`], so it is total even in
    /// the presence of `NaN`.
    ///
    /// # The small-`k` trimming rule for [`Iqm`](Aggregate::Iqm)
    ///
    /// With `k` sorted replicates the IQM drops `d = floor(k / 4)` from each end
    /// and averages the remaining `k - 2d` (always at least one, since
    /// `2d < k`). This matches `SciPy`'s `trim_mean(…, 0.25)`:
    ///
    /// | `k` | dropped each side | averaged |
    /// |---|---|---|
    /// | 1 | 0 | all 1 (= the value) |
    /// | 2 | 0 | all 2 (= the mean) |
    /// | 3 | 0 | all 3 (= the mean) |
    /// | 4 | 1 | the 2 middle |
    /// | 8 | 2 | the 4 middle |
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if `values` is empty — an aggregate of no
    /// replicates is undefined, and this is reported as a clean error rather
    /// than a panic or a silent `NaN`.
    pub fn apply(self, values: &[f64]) -> Result<f64> {
        if values.is_empty() {
            return Err(Error::InvalidSpace(
                "cannot aggregate an empty set of replicate values".into(),
            ));
        }
        let legacy = match self {
            Self::Mean => mean(values),
            Self::Median => median(values),
            Self::Iqm => iqm(values),
            Self::MeanMinusStd(lambda) => {
                let m = mean(values);
                m - lambda * population_std(values, m)
            }
        };
        if legacy.is_finite() || values.iter().any(|value| !value.is_finite()) {
            return Ok(legacy);
        }

        // Keep ordinary finite results bit-for-bit identical. Only recover when
        // finite inputs made the legacy sum or squared deviations overflow.
        Ok(match self {
            Self::Mean => exact_finite_mean(values),
            Self::Iqm => {
                let sorted = sorted(values);
                let drop = sorted.len() / 4;
                let middle = &sorted[drop..sorted.len() - drop];
                exact_finite_mean(middle)
            }
            Self::MeanMinusStd(lambda) if lambda.is_finite() => {
                scaled_mean_minus_std(values, max_abs(values), lambda)
            }
            // Median is finite for finite inputs; non-finite coefficients keep
            // their historical IEEE-754 behavior.
            Self::Median | Self::MeanMinusStd(_) => legacy,
        })
    }
}

/// The number of elements, as an `f64`.
///
/// A replicate count is a handful, far below `2^53`, so the conversion is
/// exact; it is written this way to keep the arithmetic panic-free rather than
/// for precision.
#[expect(
    clippy::cast_precision_loss,
    reason = "a replicate count is tiny and well within f64's exact integer range"
)]
fn count(n: usize) -> f64 {
    n as f64
}

/// The arithmetic mean. The caller guarantees a non-empty slice.
fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / count(values.len())
}

/// Largest absolute value in a non-empty, finite slice.
fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

/// Recomputes mean-minus-spread after normalization, then rescales the result.
fn scaled_mean_minus_std(values: &[f64], scale: f64, lambda: f64) -> f64 {
    if scale == 0.0 {
        return 0.0;
    }
    let mean = exact_finite_mean(values);
    if lambda == 0.0 {
        return mean;
    }
    let normalized: Vec<f64> = values.iter().map(|value| value / scale).collect();
    let normalized_mean = normalized.iter().sum::<f64>() / count(normalized.len());
    let normalized_std = population_std(&normalized, normalized_mean);
    let normalized_score = normalized_mean - lambda * normalized_std;

    if normalized_score.is_finite() {
        // Keep the accurately accumulated mean's low-order residual, which can
        // disappear when a tiny input is divided by a much larger scale.
        let normalized_mean_rescaled = scale * normalized_mean;
        return scale * normalized_score + (mean - normalized_mean_rescaled);
    }

    // Scaling the risk term before multiplying by lambda can retain a
    // representable final score when the normalized intermediate is too large.
    let risk = lambda * (scale * normalized_std);
    if risk.is_finite() {
        return mean - risk;
    }
    let scaled_lambda = lambda * scale;
    if scaled_lambda.is_finite() {
        return mean - scaled_lambda * normalized_std;
    }

    scale * normalized_score
}

/// Exact finite-input sum divided by the number of values. A fixed-width
/// superaccumulator avoids overflow and loss of cancellation residuals. Integer
/// division and explicit ties-to-even rounding convert the exact rational mean
/// to `f64`; the legacy arithmetic remains the fast path in `Aggregate::apply`.
fn exact_finite_mean(values: &[f64]) -> f64 {
    // A finite f64 is an integer multiple of 2^-1074. Its largest such integer
    // has 2098 bits. An addressable slice has at most usize::MAX terms, adding
    // at most usize::BITS bits; 36 limbs provide 2304 bits on 64-bit targets
    // (and more than enough on narrower targets).
    const LIMBS: usize = 36;
    let mut positive = [0_u64; LIMBS];
    let mut negative = [0_u64; LIMBS];

    for value in values {
        let bits = value.to_bits();
        let exponent_bits = ((bits >> 52) & 0x7ff) as usize;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (significand, shift) = if exponent_bits == 0 {
            (fraction, 0_usize)
        } else {
            ((1_u64 << 52) | fraction, exponent_bits - 1)
        };
        if significand == 0 {
            continue;
        }
        let accumulator = if bits >> 63 == 0 {
            &mut positive
        } else {
            &mut negative
        };
        add_shifted(accumulator, significand, shift);
    }

    let ordering = positive.iter().rev().cmp(negative.iter().rev());
    if ordering == std::cmp::Ordering::Equal {
        return 0.0;
    }
    let (larger, smaller) = if ordering == std::cmp::Ordering::Greater {
        (&positive, &negative)
    } else {
        (&negative, &positive)
    };
    let mut magnitude = [0_u64; LIMBS];
    subtract_accumulators(&mut magnitude, larger, smaller);

    let mut quotient = [0_u64; LIMBS];
    let remainder = divide_accumulator(&mut quotient, &magnitude, values.len());
    let result = round_quotient_to_f64(&quotient, remainder, values.len());
    if ordering == std::cmp::Ordering::Less {
        -result
    } else {
        result
    }
}

/// Rounds an unsigned integer quotient plus its division remainder to `f64`.
fn round_quotient_to_f64(quotient: &[u64; 36], remainder: usize, denominator: usize) -> f64 {
    let Some(high_word) = quotient.iter().rposition(|word| *word != 0) else {
        // The quotient is below one subnormal unit; compare remainder/count to
        // half a unit. An exact half rounds to zero, the even result.
        return if usize_as_u128(remainder) * 2 > usize_as_u128(denominator) {
            f64::from_bits(1)
        } else {
            0.0
        };
    };
    let mut high_bit = high_word * 64 + (63 - quotient[high_word].leading_zeros() as usize);

    // Below the normal range, the accumulator unit is exactly one subnormal
    // ulp, so round quotient + remainder/count directly to an integer.
    if high_bit < 52 {
        let twice_remainder = usize_as_u128(remainder) * 2;
        let round_bit = twice_remainder.cmp(&usize_as_u128(denominator));
        let significand = quotient[0];
        let round_up = round_bit == std::cmp::Ordering::Greater
            || (round_bit == std::cmp::Ordering::Equal && significand & 1 != 0);
        return f64::from_bits(significand + u64::from(round_up));
    }

    // For normal results, round the 53-bit significand with guard, sticky, and
    // division-remainder bits. This also handles exact halfway cases.
    let shift = high_bit - 52;
    let mut significand = shifted_low_u64(quotient, shift);
    let round_up = if shift == 0 {
        let round = (usize_as_u128(remainder) * 2).cmp(&usize_as_u128(denominator));
        round == std::cmp::Ordering::Greater
            || (round == std::cmp::Ordering::Equal && significand & 1 != 0)
    } else {
        let halfway_bit = accumulator_bit(quotient, shift - 1) != 0;
        let sticky = has_any_bits_below(quotient, shift - 1) || remainder != 0;
        halfway_bit && (sticky || significand & 1 != 0)
    };
    if round_up {
        significand += 1;
        if significand == (1_u64 << 53) {
            significand >>= 1;
            high_bit += 1;
        }
    }
    let exponent = (high_bit as u64) - 51;
    let fraction = significand & ((1_u64 << 52) - 1);
    f64::from_bits((exponent << 52) | fraction)
}

/// Adds a 53-bit significand shifted into the exact `2^-1074` accumulator.
fn add_shifted(accumulator: &mut [u64; 36], significand: u64, shift: usize) {
    let word = shift / 64;
    let offset = shift % 64;
    let shifted = u128::from(significand) << offset;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the low limb intentionally keeps the low 64 bits"
    )]
    let low_word = shifted as u64;
    let high_word = (shifted >> 64) as u64;
    add_word(accumulator, word, low_word);
    add_word(accumulator, word + 1, high_word);
}

fn add_word(accumulator: &mut [u64; 36], mut word: usize, mut value: u64) {
    while value != 0 && word < accumulator.len() {
        let (sum, carry) = accumulator[word].overflowing_add(value);
        accumulator[word] = sum;
        value = u64::from(carry);
        word += 1;
    }
}

fn subtract_accumulators(result: &mut [u64; 36], larger: &[u64; 36], smaller: &[u64; 36]) {
    let mut borrow = false;
    for ((slot, larger), smaller) in result.iter_mut().zip(larger).zip(smaller) {
        let (difference, borrow_first) = larger.overflowing_sub(*smaller);
        let (difference, borrow_second) = difference.overflowing_sub(u64::from(borrow));
        *slot = difference;
        borrow = borrow_first || borrow_second;
    }
}

fn accumulator_bit(accumulator: &[u64; 36], bit: usize) -> u64 {
    (accumulator[bit / 64] >> (bit % 64)) & 1
}

/// Rust's supported targets have pointer widths no greater than 64 bits.
fn usize_as_u128(value: usize) -> u128 {
    value as u128
}

/// Exact unsigned division of a little-endian limb integer by a nonzero usize.
fn divide_accumulator(quotient: &mut [u64; 36], value: &[u64; 36], denominator: usize) -> usize {
    let denominator = usize_as_u128(denominator);
    let mut remainder = 0_u128;
    for index in (0..value.len()).rev() {
        let dividend = (remainder << 64) | u128::from(value[index]);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "long division guarantees each quotient limb is below 2^64"
        )]
        let quotient_limb = (dividend / denominator) as u64;
        quotient[index] = quotient_limb;
        remainder = dividend % denominator;
    }
    remainder as usize
}

/// The low 64 bits of an integer after a right shift.
fn shifted_low_u64(value: &[u64; 36], shift: usize) -> u64 {
    let word = shift / 64;
    let offset = shift % 64;
    let low = value[word] >> offset;
    if offset == 0 || word + 1 == value.len() {
        low
    } else {
        low | (value[word + 1] << (64 - offset))
    }
}

/// Whether any of the low `bits` bits are set.
fn has_any_bits_below(value: &[u64; 36], bits: usize) -> bool {
    let full_words = bits / 64;
    value[..full_words].iter().any(|word| *word != 0)
        || (!bits.is_multiple_of(64) && value[full_words] & ((1_u64 << (bits % 64)) - 1) != 0)
}

/// A copy of `values` sorted by [`f64::total_cmp`] (total, `NaN`-safe).
fn sorted(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted
}

/// The median: the middle value, or the mean of the two middle ones.
fn median(values: &[f64]) -> f64 {
    let sorted = sorted(values);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
    }
}

/// The interquartile mean: the mean of the middle 50% (see [`Aggregate::apply`]).
fn iqm(values: &[f64]) -> f64 {
    let sorted = sorted(values);
    let n = sorted.len();
    let drop = n / 4;
    // `2 * drop < n` for every `n >= 1`, so the slice is never empty.
    mean(&sorted[drop..n - drop])
}

/// The population standard deviation about `mean` (divided by `k`).
fn population_std(values: &[f64], mean: f64) -> f64 {
    let variance = values
        .iter()
        .map(|value| {
            let delta = value - mean;
            delta * delta
        })
        .sum::<f64>()
        / count(values.len());
    variance.sqrt()
}

/// The seed protocol attached to a study: the fan width, the pairing and the
/// aggregate.
///
/// The default is single-seed — `tune_seeds = 1`, no fan — so a study that
/// never touches this type behaves exactly as it did before the protocol
/// existed. See the [module documentation](self) for the seed formulas.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeedProtocol {
    /// The fan width `k`: how many tune seeds each trial is evaluated under.
    tune_seeds: u32,
    /// The number of disjoint seeds the final re-evaluation stage uses. `0`
    /// disables the stage.
    test_seeds: u32,
    /// How a replicate's seed depends on the trial.
    pairing: Pairing,
    /// How the per-seed values collapse into the sampler-visible objective.
    aggregate: Aggregate,
}

impl Default for SeedProtocol {
    /// Single-seed, no fan — see [`SeedProtocol::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl SeedProtocol {
    /// The single-seed default: `tune_seeds = 1`, no test seeds,
    /// [`Paired`](Pairing::Paired), [`Mean`](Aggregate::Mean).
    ///
    /// A study built with this protocol runs one evaluation per trial and takes
    /// the fast, fan-free path — byte-for-byte the behaviour of a study with no
    /// protocol at all.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tune_seeds: 1,
            test_seeds: 0,
            pairing: Pairing::Paired,
            aggregate: Aggregate::Mean,
        }
    }

    /// Sets the fan width `k` (the number of tune seeds per trial).
    ///
    /// `k <= 1` means "no fan": [`fans`](Self::fans) stays `false` and the study
    /// takes the single-evaluation path. `k = 0` is treated as `k = 1` rather
    /// than being an error — a documented total, not a panic.
    #[must_use]
    pub const fn with_tune_seeds(mut self, tune_seeds: u32) -> Self {
        self.tune_seeds = tune_seeds;
        self
    }

    /// Sets the number of disjoint seeds the final re-evaluation stage uses.
    ///
    /// `0` (the default) disables the stage.
    #[must_use]
    pub const fn with_test_seeds(mut self, test_seeds: u32) -> Self {
        self.test_seeds = test_seeds;
        self
    }

    /// Sets the pairing.
    #[must_use]
    pub const fn with_pairing(mut self, pairing: Pairing) -> Self {
        self.pairing = pairing;
        self
    }

    /// Sets the aggregate.
    #[must_use]
    pub const fn with_aggregate(mut self, aggregate: Aggregate) -> Self {
        self.aggregate = aggregate;
        self
    }

    /// The configured fan width, verbatim (`0` is possible).
    #[must_use]
    pub const fn tune_seeds(&self) -> u32 {
        self.tune_seeds
    }

    /// The number of test seeds; `0` when the re-evaluation stage is off.
    #[must_use]
    pub const fn test_seeds(&self) -> u32 {
        self.test_seeds
    }

    /// The pairing.
    #[must_use]
    pub const fn pairing(&self) -> Pairing {
        self.pairing
    }

    /// The aggregate.
    #[must_use]
    pub const fn aggregate(&self) -> Aggregate {
        self.aggregate
    }

    /// The effective fan width: at least `1` (a `tune_seeds` of `0` counts as
    /// one single evaluation).
    #[must_use]
    pub const fn effective_tune_seeds(&self) -> usize {
        if self.tune_seeds < 1 {
            1
        } else {
            self.tune_seeds as usize
        }
    }

    /// `true` if this protocol produces a fan of more than one replicate.
    ///
    /// When this is `false` the study loop takes the fan-free path and produces
    /// exactly the same trace it would with no protocol at all.
    #[must_use]
    pub const fn fans(&self) -> bool {
        self.effective_tune_seeds() > 1
    }

    /// `true` if the final test-seed re-evaluation stage is enabled.
    #[must_use]
    pub const fn has_test_stage(&self) -> bool {
        self.test_seeds > 0
    }

    /// `true` if this is the single-seed default ([`SeedProtocol::new`]).
    ///
    /// A persisted [`StudyConfig`](crate::study::StudyConfig) tests this to keep
    /// the default protocol *out* of its serialized form: a fan-free study is
    /// written byte-for-byte as it was before the protocol became a config field,
    /// so on-disk goldens are unchanged. A non-default protocol is serialized in
    /// full and restored on resume.
    #[must_use]
    pub fn is_single_seed_default(&self) -> bool {
        *self == Self::new()
    }

    /// The **tune** seed of replicate `replicate` in trial `trial_number`.
    ///
    /// See the [module documentation](self) for the exact formula. Under
    /// [`Paired`](Pairing::Paired) the `trial_number` argument is ignored, which
    /// is what makes the seed common across trials.
    #[must_use]
    pub const fn tune_seed(&self, study_seed: u64, trial_number: u64, replicate: u32) -> u64 {
        seed_for(
            study_seed,
            self.slot(trial_number),
            Stream::Replicate(replicate),
        )
    }

    /// The **test** seed of replicate `replicate` in trial `trial_number`.
    ///
    /// Uses the shifted replicate index <code>[TEST_REPLICATE_OFFSET] + replicate</code>,
    /// so the test stream is disjoint from the tune stream (see the [module
    /// documentation](self)).
    #[must_use]
    pub const fn test_seed(&self, study_seed: u64, trial_number: u64, replicate: u32) -> u64 {
        seed_for(
            study_seed,
            self.slot(trial_number),
            Stream::Replicate(TEST_REPLICATE_OFFSET.saturating_add(replicate)),
        )
    }

    /// The trial-number slot the seed is mixed with, per the pairing.
    const fn slot(&self, trial_number: u64) -> u64 {
        match self.pairing {
            Pairing::Paired => PAIRED_TRIAL_SLOT,
            Pairing::Independent => trial_number,
        }
    }
}

/// One replicate's result within a fan.
///
/// A replicate is the evaluation of one configuration under one seed. It carries
/// which replicate it is, the seed it ran under, its objective value(s) (one per
/// study direction) and, optionally, whatever intermediate values it reported.
///
/// Non-finite values survive serialization: they are encoded as the JSON strings
/// `"NaN"`, `"Infinity"` and `"-Infinity"`, exactly as the journal encodes
/// non-finite objective values, so a fan is never silently corrupted by a
/// diverging run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplicateResult {
    /// Which replicate this is, `0`-based.
    pub replicate: u32,
    /// The seed this replicate was evaluated under.
    pub seed: u64,
    /// The objective value(s), one per study direction.
    #[serde(with = "json_safe::f64_vec")]
    pub values: Vec<f64>,
    /// Intermediate reports as `(step, values)`, in report order. Empty unless
    /// the objective reported anything.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "json_safe::steps"
    )]
    pub intermediates: Vec<(u64, Vec<f64>)>,
    /// The constraint values **this replicate** recorded
    /// ([`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)),
    /// empty unless it recorded any.
    ///
    /// Kept per replicate for the same reason [`values`](ReplicateResult::values)
    /// is: aggregation must not lose the per-seed evidence. The trial-level
    /// vector the sampler and the Pareto front rank by is their componentwise
    /// worst ([`worst_constraints`](crate::pareto::worst_constraints)) — a
    /// configuration is feasible only if it is feasible on **every** seed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<f64>,
}

impl ReplicateResult {
    /// A replicate result with no intermediate reports and no constraints.
    #[must_use]
    pub const fn new(replicate: u32, seed: u64, values: Vec<f64>) -> Self {
        Self {
            replicate,
            seed,
            values,
            intermediates: Vec::new(),
            constraints: Vec::new(),
        }
    }

    /// The value of the objective dimension `index`, if the replicate has one.
    #[must_use]
    pub fn value(&self, index: usize) -> Option<f64> {
        self.values.get(index).copied()
    }
}

/// The whole replicate fan of one trial: its tune replicates and, once the
/// re-evaluation stage has run, its test replicates.
///
/// This is the payload of the per-trial state blob
/// ([`FAN_BLOB_KIND`]). The trial-level objective the sampler ranks is the
/// [`Aggregate`] over [`tune`](ReplicateFan::tune); the disjoint
/// [`test`](ReplicateFan::test) replicates exist only to expose the tune-vs-test
/// gap and re-rank the study best on held-out seeds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplicateFan {
    /// The tune-seed replicates: what the sampler's objective aggregates over.
    #[serde(default)]
    pub tune: Vec<ReplicateResult>,
    /// The test-seed replicates, empty until the final re-evaluation stage runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub test: Vec<ReplicateResult>,
}

impl ReplicateFan {
    /// A fan with the given tune replicates and no test replicates.
    #[must_use]
    pub const fn from_tune(tune: Vec<ReplicateResult>) -> Self {
        Self {
            tune,
            test: Vec::new(),
        }
    }

    /// Checks the shape guaranteed by the live tune-fan producer.
    ///
    /// A same-version blob still needs semantic validation after decoding.
    /// Tune rows are the sampler-visible evidence, so when present they must
    /// be non-empty, numbered contiguously, match the study's objective arity,
    /// contain aligned finite intermediate reports, and agree on constraint
    /// shape. A fan-free study may acquire a test-only fan during re-evaluation;
    /// that producer-valid shape has no tune rows and is checked structurally.
    /// Held-out rows intentionally keep wrong-arity and non-finite objective
    /// values as diagnostic evidence; only their replicate numbering is
    /// structural here.
    pub(crate) fn validate_for_study(&self, objective_arity: usize) -> Result<()> {
        if objective_arity == 0 {
            return Err(Error::Conflict(
                "a fan cannot attach to a study with no objectives".into(),
            ));
        }
        if self.tune.is_empty() {
            validate_replicate_numbers("test", &self.test)?;
            if self.test.is_empty() {
                return Err(Error::Conflict(
                    "a replicate fan must contain tune or test rows".into(),
                ));
            }
            return Ok(());
        }
        validate_replicate_numbers("tune", &self.tune)?;
        validate_replicate_numbers("test", &self.test)?;

        for row in &self.tune {
            if row.values.len() != objective_arity {
                return Err(Error::Conflict(format!(
                    "fan tune replicate {} has {} objective values; expected {objective_arity}",
                    row.replicate,
                    row.values.len()
                )));
            }
            if row.intermediates.iter().any(|(_, values)| {
                values.len() != objective_arity || values.iter().any(|value| !value.is_finite())
            }) {
                return Err(Error::Conflict(format!(
                    "fan tune replicate {} has an invalid intermediate shape",
                    row.replicate
                )));
            }
        }

        let expected_steps = sorted_steps(&self.tune[0]);
        if self
            .tune
            .iter()
            .skip(1)
            .any(|row| sorted_steps(row) != expected_steps)
        {
            return Err(Error::Conflict(
                "fan tune replicates must report the same resource steps".into(),
            ));
        }

        let constraint_arity = self.tune[0].constraints.len();
        if self
            .tune
            .iter()
            .any(|row| row.constraints.len() != constraint_arity)
        {
            return Err(Error::Conflict(
                "fan tune replicates must use the same constraint dimensions".into(),
            ));
        }
        if self
            .tune
            .iter()
            .flat_map(|row| row.constraints.iter())
            .any(|value| !value.is_finite())
        {
            return Err(Error::Conflict(
                "fan tune constraints must be finite".into(),
            ));
        }
        Ok(())
    }

    /// The per-replicate values of objective dimension `index`, across the tune
    /// replicates.
    #[must_use]
    pub fn tune_column(&self, index: usize) -> Vec<f64> {
        column(&self.tune, index)
    }

    /// The per-replicate values of objective dimension `index`, across the test
    /// replicates.
    #[must_use]
    pub fn test_column(&self, index: usize) -> Vec<f64> {
        column(&self.test, index)
    }

    /// The aggregate of the tune replicates for a single-objective study.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if there are no tune replicates.
    pub fn tune_aggregate(&self, aggregate: Aggregate) -> Result<f64> {
        aggregate.apply(&self.tune_column(0))
    }

    /// The aggregate of the test replicates for a single-objective study.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if there are no test replicates.
    pub fn test_aggregate(&self, aggregate: Aggregate) -> Result<f64> {
        aggregate.apply(&self.test_column(0))
    }
}

fn validate_replicate_numbers(kind: &str, rows: &[ReplicateResult]) -> Result<()> {
    for (index, row) in rows.iter().enumerate() {
        let expected = u32::try_from(index).unwrap_or(u32::MAX);
        if row.replicate != expected {
            return Err(Error::Conflict(format!(
                "fan {kind} rows must be numbered contiguously: expected {expected}, got {}",
                row.replicate
            )));
        }
    }
    Ok(())
}

fn sorted_steps(row: &ReplicateResult) -> Vec<u64> {
    let mut steps: Vec<u64> = row.intermediates.iter().map(|(step, _)| *step).collect();
    steps.sort_unstable();
    steps
}

/// The `index`-th value of every replicate that has one.
fn column(replicates: &[ReplicateResult], index: usize) -> Vec<f64> {
    replicates
        .iter()
        .filter_map(|replicate| replicate.value(index))
        .collect()
}

/// Aggregates a fan of multi-objective replicate values, one aggregate per
/// objective dimension.
///
/// `rows[r]` is replicate `r`'s value vector (one entry per study direction);
/// the result is one aggregate per direction.
///
/// # Errors
///
/// [`Error::InvalidSpace`] if `rows` is empty, if the rows disagree on length,
/// or if a row is empty.
pub fn aggregate_columns(rows: &[Vec<f64>], aggregate: Aggregate) -> Result<Vec<f64>> {
    let Some(width) = rows.first().map(Vec::len) else {
        return Err(Error::InvalidSpace(
            "cannot aggregate an empty fan of replicates".into(),
        ));
    };
    if width == 0 {
        return Err(Error::InvalidSpace(
            "a replicate produced no objective values".into(),
        ));
    }
    if rows.iter().any(|row| row.len() != width) {
        return Err(Error::InvalidSpace(format!(
            "replicates disagree on the number of objectives (expected {width})"
        )));
    }
    (0..width)
        .map(|index| {
            let column: Vec<f64> = rows.iter().map(|row| row[index]).collect();
            aggregate.apply(&column)
        })
        .collect()
}

/// The signed tune-vs-test gap, positive when a configuration *looked better on
/// tune seeds than it held up on test seeds* — the ICML-2023 overfitting the
/// protocol guards against.
///
/// It is direction-aware so that "positive means overfit" holds for both
/// directions: for a [`Maximize`](Direction::Maximize) study a higher value is
/// better, so overfit is `tune - test`; for
/// [`Minimize`](Direction::Minimize) a lower value is better, so overfit is
/// `test - tune`.
#[must_use]
pub fn overfit_gap(direction: Direction, tune_value: f64, test_value: f64) -> f64 {
    match direction {
        Direction::Maximize => tune_value - test_value,
        Direction::Minimize => test_value - tune_value,
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "tests compare exact constants")]
mod tests {
    use super::{
        Aggregate, Pairing, ReplicateFan, ReplicateResult, SeedProtocol, TEST_REPLICATE_OFFSET,
        aggregate_columns, overfit_gap,
    };
    use crate::seed::{Stream, seed_for};
    use crate::storage::StateBlob;
    use crate::study::Direction;

    // ---- aggregates on hand-computed values --------------------------------

    #[test]
    fn mean_is_the_arithmetic_mean() {
        assert_eq!(Aggregate::Mean.apply(&[1.0, 2.0, 3.0, 4.0]).unwrap(), 2.5);
        assert_eq!(Aggregate::Mean.apply(&[5.0]).unwrap(), 5.0);
    }

    #[test]
    fn median_handles_odd_and_even_counts() {
        // Odd: the middle after sorting (unsorted input on purpose).
        assert_eq!(Aggregate::Median.apply(&[3.0, 1.0, 2.0]).unwrap(), 2.0);
        // Even: the average of the two middle values.
        assert_eq!(Aggregate::Median.apply(&[4.0, 1.0, 3.0, 2.0]).unwrap(), 2.5);
        assert_eq!(Aggregate::Median.apply(&[7.0]).unwrap(), 7.0);
    }

    /// The small-`k` IQM trimming rule, pinned exactly.
    #[test]
    fn iqm_small_k_trimming_rule() {
        // k = 1..=3: nothing trimmed, IQM == mean.
        assert_eq!(Aggregate::Iqm.apply(&[10.0]).unwrap(), 10.0);
        assert_eq!(Aggregate::Iqm.apply(&[10.0, 20.0]).unwrap(), 15.0);
        assert_eq!(Aggregate::Iqm.apply(&[10.0, 20.0, 30.0]).unwrap(), 20.0);
        // k = 4: drop 1 from each end, average the 2 middle (100 and 3 dropped).
        assert_eq!(Aggregate::Iqm.apply(&[100.0, 2.0, 3.0, 1.0]).unwrap(), 2.5);
        // k = 8: drop 2 from each end, average the 4 middle. Sorted:
        // [1,2,3,4,5,6,7,100] -> drop 1,2 and 7,100 -> mean(3,4,5,6) = 4.5.
        assert_eq!(
            Aggregate::Iqm
                .apply(&[100.0, 1.0, 7.0, 3.0, 5.0, 2.0, 6.0, 4.0])
                .unwrap(),
            4.5
        );
    }

    #[test]
    fn mean_minus_std_is_population_std() {
        // values [2, 4]: mean 3, population variance ((1)+(1))/2 = 1, std 1.
        assert_eq!(
            Aggregate::MeanMinusStd(1.0).apply(&[2.0, 4.0]).unwrap(),
            2.0
        );
        // lambda 0.5 -> 3 - 0.5*1 = 2.5.
        assert_eq!(
            Aggregate::MeanMinusStd(0.5).apply(&[2.0, 4.0]).unwrap(),
            2.5
        );
        // A single replicate has zero population std, so the result is the mean.
        assert_eq!(Aggregate::MeanMinusStd(9.0).apply(&[7.0]).unwrap(), 7.0);
    }

    #[test]
    fn finite_aggregate_overflow_regressions() {
        assert_eq!(Aggregate::Mean.apply(&[1.0e308, 1.0e308]).unwrap(), 1.0e308);
        assert_eq!(Aggregate::Iqm.apply(&[1.0e308, 1.0e308]).unwrap(), 1.0e308);
        // k=4 trims the extremes, leaving two large finite middle values.
        assert_eq!(
            Aggregate::Iqm
                .apply(&[-1.0e308, 1.0e308, 1.0e308, 1.0e308])
                .unwrap(),
            1.0e308
        );
    }

    #[test]
    fn mean_minus_std_handles_finite_spread_and_zero_kappa() {
        assert_eq!(
            Aggregate::MeanMinusStd(1.0)
                .apply(&[-1.0e200, 1.0e200])
                .unwrap(),
            -1.0e200
        );
        // A zero coefficient must not turn an otherwise finite mean into NaN.
        assert_eq!(
            Aggregate::MeanMinusStd(0.0)
                .apply(&[1.0e308, 1.0e308])
                .unwrap(),
            1.0e308
        );
    }

    #[test]
    fn finite_mean_fallback_preserves_cancellation_residuals() {
        let large_cancellation = [f64::MAX, f64::MAX, 1.0, -f64::MAX, -f64::MAX];
        assert_eq!(Aggregate::Mean.apply(&large_cancellation).unwrap(), 0.2);
        assert_eq!(
            Aggregate::MeanMinusStd(0.0)
                .apply(&large_cancellation)
                .unwrap(),
            0.2
        );

        // The ordinary sum overflows, so this exercises the fallback; dividing
        // by f64::MAX first underflows the tiny residual to zero.
        let tiny_residual = [f64::MAX, f64::MAX, 1.0e-307, -f64::MAX, -f64::MAX];
        let expected = 1.0e-307 / 5.0;
        assert_eq!(Aggregate::Mean.apply(&tiny_residual).unwrap(), expected);
        assert_eq!(
            Aggregate::MeanMinusStd(0.0).apply(&tiny_residual).unwrap(),
            expected
        );
    }

    #[test]
    fn exact_finite_mean_rounds_subnormal_and_normal_ties_to_even() {
        let min_subnormal = f64::from_bits(1);
        assert_eq!(super::exact_finite_mean(&[min_subnormal, 0.0]), 0.0);
        assert_eq!(
            super::exact_finite_mean(&[min_subnormal, min_subnormal, min_subnormal, 0.0]),
            min_subnormal
        );
        assert_eq!(
            super::exact_finite_mean(&[f64::from_bits(3), 0.0]),
            f64::from_bits(2),
            "1.5 subnormal ulps rounds to the even 2-ulp value"
        );
        assert_eq!(
            super::exact_finite_mean(&[f64::from_bits(5), 0.0]),
            f64::from_bits(2),
            "2.5 subnormal ulps rounds to the even 2-ulp value"
        );

        let one = 1.0_f64.to_bits();
        assert_eq!(
            super::exact_finite_mean(&[1.0, f64::from_bits(one + 1)]),
            1.0,
            "a normal halfway case rounds to the even lower significand"
        );
        assert_eq!(
            super::exact_finite_mean(&[f64::from_bits(one + 1), f64::from_bits(one + 2)]),
            f64::from_bits(one + 2),
            "a normal halfway case rounds to the even upper significand"
        );
        assert_eq!(super::exact_finite_mean(&[f64::MAX, f64::MAX]), f64::MAX);
    }

    #[test]
    fn ordinary_aggregate_arithmetic_keeps_its_existing_bits() {
        let values = [1.25, -2.5, 4.75, 7.0, 3.5];
        let legacy_mean = values.iter().sum::<f64>() / 5.0;
        assert_eq!(
            Aggregate::Mean.apply(&values).unwrap().to_bits(),
            legacy_mean.to_bits()
        );

        let mut sorted = values;
        sorted.sort_by(f64::total_cmp);
        let legacy_iqm = sorted[1..4].iter().sum::<f64>() / 3.0;
        assert_eq!(
            Aggregate::Iqm.apply(&values).unwrap().to_bits(),
            legacy_iqm.to_bits()
        );

        let legacy_variance = values
            .iter()
            .map(|value| {
                let delta = value - legacy_mean;
                delta * delta
            })
            .sum::<f64>()
            / 5.0;
        let legacy_risk = legacy_mean - 0.25 * legacy_variance.sqrt();
        assert_eq!(
            Aggregate::MeanMinusStd(0.25)
                .apply(&values)
                .unwrap()
                .to_bits(),
            legacy_risk.to_bits()
        );
    }

    #[test]
    fn non_finite_inputs_and_unrepresentable_risk_remain_non_finite() {
        assert!(
            Aggregate::Mean
                .apply(&[f64::INFINITY, f64::NEG_INFINITY])
                .unwrap()
                .is_nan()
        );
        assert_eq!(
            Aggregate::Mean.apply(&[f64::INFINITY, 1.0]).unwrap(),
            f64::INFINITY
        );
        assert!(
            Aggregate::MeanMinusStd(0.0)
                .apply(&[f64::INFINITY, 1.0])
                .unwrap()
                .is_nan()
        );

        // The exact risk-adjusted result is below -f64::MAX.
        assert_eq!(
            Aggregate::MeanMinusStd(3.0)
                .apply(&[-1.0e308, 1.0e308, 1.0e308])
                .unwrap(),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn an_empty_aggregate_is_a_clean_error_not_a_panic() {
        for aggregate in [
            Aggregate::Mean,
            Aggregate::Median,
            Aggregate::Iqm,
            Aggregate::MeanMinusStd(1.0),
        ] {
            aggregate.apply(&[]).expect_err(&format!("{aggregate:?}"));
        }
    }

    #[test]
    fn a_nan_replicate_propagates_and_never_panics() {
        // Mean of a set containing NaN is NaN — no panic, and best() ignores it.
        assert!(Aggregate::Mean.apply(&[1.0, f64::NAN]).unwrap().is_nan());
        // Median/IQM sort with total_cmp, so a NaN is ordered, not a panic.
        assert!(Aggregate::Median.apply(&[f64::NAN, 1.0]).unwrap().is_nan());
        assert!(!Aggregate::Median.apply(&[3.0, 1.0, 2.0]).unwrap().is_nan());
    }

    // ---- the CRN paired-vs-independent seed property -----------------------

    /// Paired: replicate *j* draws the identical seed in two different trials;
    /// independent: it does not. This is the whole point of common random
    /// numbers, and the formulas are pinned to `seed_for`.
    #[test]
    fn paired_seeds_are_common_across_trials_independent_ones_are_not() {
        let study_seed = 42;
        let paired = SeedProtocol::new().with_pairing(Pairing::Paired);
        let independent = SeedProtocol::new().with_pairing(Pairing::Independent);

        for replicate in 0..4 {
            // Paired: trial 3 and trial 100 share replicate `j`'s seed.
            assert_eq!(
                paired.tune_seed(study_seed, 3, replicate),
                paired.tune_seed(study_seed, 100, replicate),
                "paired replicate {replicate} must be common across trials"
            );
            // …and it is exactly seed_for(study_seed, PAIRED_TRIAL_SLOT, Replicate(j)).
            assert_eq!(
                paired.tune_seed(study_seed, 3, replicate),
                seed_for(
                    study_seed,
                    super::PAIRED_TRIAL_SLOT,
                    Stream::Replicate(replicate)
                ),
            );

            // Independent: trial 3 and trial 100 differ.
            assert_ne!(
                independent.tune_seed(study_seed, 3, replicate),
                independent.tune_seed(study_seed, 100, replicate),
                "independent replicate {replicate} must differ across trials"
            );
            assert_eq!(
                independent.tune_seed(study_seed, 3, replicate),
                seed_for(study_seed, 3, Stream::Replicate(replicate)),
            );
        }

        // Different replicates never collide within a trial.
        assert_ne!(
            paired.tune_seed(study_seed, 0, 0),
            paired.tune_seed(study_seed, 0, 1)
        );
    }

    /// The test seeds are disjoint from the tune seeds (they use the shifted
    /// replicate stream), and paired test seeds are common across trials too.
    #[test]
    fn seeds_are_disjoint_from_tune_seeds() {
        let study_seed = 7;
        let protocol = SeedProtocol::new()
            .with_tune_seeds(3)
            .with_test_seeds(3)
            .with_pairing(Pairing::Paired);

        let tune: Vec<u64> = (0..3)
            .map(|j| protocol.tune_seed(study_seed, 5, j))
            .collect();
        let test: Vec<u64> = (0..3)
            .map(|j| protocol.test_seed(study_seed, 5, j))
            .collect();
        for seed in &test {
            assert!(!tune.contains(seed), "a test seed reused a tune seed");
        }
        assert_eq!(
            protocol.test_seed(study_seed, 5, 0),
            seed_for(
                study_seed,
                super::PAIRED_TRIAL_SLOT,
                Stream::Replicate(TEST_REPLICATE_OFFSET)
            ),
        );
        // Paired test seeds are common across trials as well.
        assert_eq!(
            protocol.test_seed(study_seed, 5, 1),
            protocol.test_seed(study_seed, 999, 1),
        );
    }

    // ---- configuration -----------------------------------------------------

    #[test]
    fn single_seed_is_the_default_and_does_not_fan() {
        let single = SeedProtocol::new();
        assert!(!single.fans());
        assert_eq!(single.effective_tune_seeds(), 1);
        assert_eq!(single, SeedProtocol::default());
        // k = 0 is treated as a single seed, not an error.
        assert!(!SeedProtocol::new().with_tune_seeds(0).fans());
        assert_eq!(
            SeedProtocol::new()
                .with_tune_seeds(0)
                .effective_tune_seeds(),
            1
        );
        assert!(SeedProtocol::new().with_tune_seeds(2).fans());
    }

    // ---- multi-objective aggregation and the fan ---------------------------

    #[test]
    fn aggregate_columns_is_per_objective() {
        let rows = vec![vec![1.0, 10.0], vec![3.0, 30.0]];
        assert_eq!(
            aggregate_columns(&rows, Aggregate::Mean).unwrap(),
            vec![2.0, 20.0]
        );
        // Ragged rows are a clean error.
        aggregate_columns(&[vec![1.0], vec![1.0, 2.0]], Aggregate::Mean)
            .expect_err("ragged rows must be rejected");
        aggregate_columns(&[], Aggregate::Mean).expect_err("empty columns must be rejected");
    }

    #[test]
    fn a_fan_round_trips_through_a_state_blob_with_non_finite_values() {
        let fan = ReplicateFan::from_tune(vec![
            ReplicateResult::new(0, 111, vec![0.5, f64::NAN]),
            ReplicateResult {
                replicate: 1,
                seed: 222,
                values: vec![f64::INFINITY, f64::NEG_INFINITY],
                intermediates: vec![(1, vec![0.9]), (2, vec![f64::NAN])],
                constraints: vec![-1.5, 0.25],
            },
        ]);
        let blob = StateBlob::encode(super::FAN_BLOB_KIND, super::FAN_BLOB_VERSION, &fan).unwrap();
        let back: ReplicateFan = blob.decode().unwrap();
        assert_eq!(back.tune.len(), 2);
        assert!(back.tune[0].values[1].is_nan(), "NaN survived the blob");
        assert_eq!(back.tune[1].values[0], f64::INFINITY);
        assert_eq!(back.tune[1].values[1], f64::NEG_INFINITY);
        assert!(back.tune[1].intermediates[1].1[0].is_nan());
        // Per-replicate constraints ride the same blob and are omitted entirely
        // when a replicate recorded none.
        assert_eq!(back.tune[0].constraints, [] as [f64; 0]);
        assert_eq!(back.tune[1].constraints, vec![-1.5, 0.25]);
    }

    #[test]
    fn overfit_gap_is_direction_aware() {
        // Maximize: tuning looked better (higher) than test -> positive overfit.
        // (Exactly-representable values so the equality is not a float trap.)
        assert_eq!(overfit_gap(Direction::Maximize, 0.75, 0.5), 0.25);
        // Minimize: tuning looked better (lower) than test -> positive overfit.
        assert_eq!(overfit_gap(Direction::Minimize, 0.5, 0.75), 0.25);
        // A config that held up (or improved) on test seeds has a non-positive gap.
        assert_eq!(overfit_gap(Direction::Maximize, 0.5, 0.75), -0.25);
    }

    #[test]
    fn tune_aggregate_reads_the_first_objective_column() {
        let fan = ReplicateFan::from_tune(vec![
            ReplicateResult::new(0, 1, vec![2.0]),
            ReplicateResult::new(1, 2, vec![4.0]),
        ]);
        assert_eq!(fan.tune_aggregate(Aggregate::Mean).unwrap(), 3.0);
        fan.test_aggregate(Aggregate::Mean)
            .expect_err("no test yet");
    }
}
