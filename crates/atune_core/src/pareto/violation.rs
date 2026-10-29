//! Stable ordering for positive constraint sums.

use core::cmp::Ordering;

// A finite f64 is an integer multiple of 2^-1074. The largest finite value
// occupies bits 0..=2097 in those units. Summing at most usize::MAX values needs
// fewer than 2098 + usize::BITS bits. Round that up to whole limbs.
const LIMBS: usize = (2098 + usize::BITS as usize).div_ceil(64);

/// A transitive rank for constraint vectors, including finite sums whose f64
/// representation overflows.
///
/// Ordinary finite sums retain the existing naive-f64 result. Only overflowed
/// finite sums allocate an exact integer key. NaN and positive infinity remain
/// maximal sentinels; negative infinity contributes zero, as in
/// [`super::total_violation`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ViolationRank {
    /// The sortable bits of a finite non-negative f64 sum.
    Finite(u64),
    /// The exact sum in units of the least subnormal f64.
    Overflow(Box<[u64; LIMBS]>),
    /// A NaN or positive-infinity constraint.
    Sentinel,
}

impl ViolationRank {
    /// The rank for a zero violation.
    pub(crate) const ZERO: Self = Self::Finite(0.0f64.to_bits());

    /// Builds a stable rank using the existing f64 sum unless that sum
    /// overflows for finite positive inputs.
    #[must_use]
    pub(crate) fn from_constraints(constraints: &[f64]) -> Self {
        let mut total = 0.0;
        for value in constraints {
            if value.is_nan() {
                return Self::Sentinel;
            }
            if *value > 0.0 {
                if !value.is_finite() {
                    return Self::Sentinel;
                }
                total += *value;
            }
        }
        if total.is_finite() {
            return Self::Finite(total.to_bits());
        }

        let mut limbs = [0u64; LIMBS];
        for value in constraints {
            if *value > 0.0 {
                add_finite_positive(&mut limbs, *value);
            }
        }
        Self::Overflow(Box::new(limbs))
    }
}

impl Ord for ViolationRank {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Finite(a), Self::Finite(b)) => a.cmp(b),
            (Self::Finite(_), Self::Overflow(_) | Self::Sentinel)
            | (Self::Overflow(_), Self::Sentinel) => Ordering::Less,
            (Self::Overflow(_), Self::Finite(_))
            | (Self::Sentinel, Self::Finite(_) | Self::Overflow(_)) => Ordering::Greater,
            (Self::Overflow(a), Self::Overflow(b)) => a.iter().rev().cmp(b.iter().rev()),
            (Self::Sentinel, Self::Sentinel) => Ordering::Equal,
        }
    }
}

impl PartialOrd for ViolationRank {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Compares two constraint vectors by total positive violation.
///
/// Finite sums whose ordinary `f64` total overflows are ordered by their exact
/// mathematical sums, so this comparator remains transitive across vectors.
/// NaN and positive-infinity inputs rank above every finite vector; negative
/// infinity contributes zero. For finite representable totals, the existing
/// floating-point accumulation order is preserved.
#[must_use]
pub fn compare_violations(a: &[f64], b: &[f64]) -> Ordering {
    ViolationRank::from_constraints(a).cmp(&ViolationRank::from_constraints(b))
}

fn add_finite_positive(limbs: &mut [u64; LIMBS], value: f64) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1u64 << 52) - 1);
    let (significand, shift) = if exponent == 0 {
        (fraction, 0)
    } else {
        ((1u64 << 52) | fraction, exponent - 1)
    };

    let word = shift / 64;
    let offset = shift % 64;
    add_word(limbs, word, significand << offset);
    if offset != 0 {
        add_word(limbs, word + 1, significand >> (64 - offset));
    }
}

fn add_word(limbs: &mut [u64; LIMBS], mut index: usize, mut value: u64) {
    while value != 0 {
        let Some(limb) = limbs.get_mut(index) else {
            // The limb bound follows from the maximum finite f64 and maximum
            // slice length. Reaching this branch would mean that proof or this
            // integer addition is wrong.
            debug_assert!(false, "finite violation sum exceeded its limb bound");
            return;
        };
        let (sum, carry) = limb.overflowing_add(value);
        *limb = sum;
        value = u64::from(carry);
        index += 1;
    }
}
