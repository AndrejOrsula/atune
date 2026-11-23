use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::cmp;

/// How the per-seed values of a fan collapse into one sampler-visible number.
///
/// The aggregate is computed identically whatever the study's
/// [`crate::study::Direction`] — the direction only decides which aggregate *wins* (via
/// [`crate::study::Direction::is_better`]), never how it is computed.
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
    /// a [`Minimize`](crate::study::Direction::Minimize) study — where subtracting the spread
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
    /// [`crate::study::Direction::is_better`] then ensures it can never silently win a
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
        Ok(recover_overflow(self, values, legacy))
    }
}

fn recover_overflow(aggregate: Aggregate, values: &[f64], legacy: f64) -> f64 {
    match aggregate {
        Aggregate::Mean => exact_finite_mean(values),
        Aggregate::Iqm => {
            let sorted = sorted(values);
            let drop = sorted.len() / 4;
            let middle = &sorted[drop..sorted.len() - drop];
            exact_finite_mean(middle)
        }
        Aggregate::MeanMinusStd(lambda) if lambda.is_finite() => {
            scaled_mean_minus_std(values, max_abs(values), lambda)
        }
        // Median is finite for finite inputs; non-finite coefficients keep
        // their historical IEEE-754 behavior.
        Aggregate::Median | Aggregate::MeanMinusStd(_) => legacy,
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
pub(super) fn exact_finite_mean(values: &[f64]) -> f64 {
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
    if ordering == cmp::Ordering::Equal {
        return 0.0;
    }
    let (larger, smaller) = if ordering == cmp::Ordering::Greater {
        (&positive, &negative)
    } else {
        (&negative, &positive)
    };
    let mut magnitude = [0_u64; LIMBS];
    subtract_accumulators(&mut magnitude, larger, smaller);

    let mut quotient = [0_u64; LIMBS];
    let remainder = divide_accumulator(&mut quotient, &magnitude, values.len());
    let result = round_quotient_to_f64(&quotient, remainder, values.len());
    if ordering == cmp::Ordering::Less {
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
    let high_bit = high_word * 64 + (63 - quotient[high_word].leading_zeros() as usize);

    // Below the normal range, the accumulator unit is exactly one subnormal
    // ulp, so round quotient + remainder/count directly to an integer.
    if high_bit < 52 {
        return round_subnormal_quotient(quotient[0], remainder, denominator);
    }

    round_normal_quotient(quotient, remainder, denominator, high_bit)
}

/// Rounds the quotient directly in subnormal ulps, including ties to even.
fn round_subnormal_quotient(significand: u64, remainder: usize, denominator: usize) -> f64 {
    let twice_remainder = usize_as_u128(remainder) * 2;
    let round_bit = twice_remainder.cmp(&usize_as_u128(denominator));
    let round_up = round_bit == cmp::Ordering::Greater
        || (round_bit == cmp::Ordering::Equal && significand & 1 != 0);
    f64::from_bits(significand + u64::from(round_up))
}

/// Rounds a normal quotient with guard, sticky, and division-remainder bits.
fn round_normal_quotient(
    quotient: &[u64; 36],
    remainder: usize,
    denominator: usize,
    mut high_bit: usize,
) -> f64 {
    // For normal results, round the 53-bit significand with guard, sticky, and
    // division-remainder bits. This also handles exact halfway cases.
    let shift = high_bit - 52;
    let mut significand = shifted_low_u64(quotient, shift);
    let round_up = if shift == 0 {
        let round = (usize_as_u128(remainder) * 2).cmp(&usize_as_u128(denominator));
        round == cmp::Ordering::Greater || (round == cmp::Ordering::Equal && significand & 1 != 0)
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
    let accumulator_words = result.iter_mut().zip(larger).zip(smaller);
    for ((slot, larger), smaller) in accumulator_words {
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
