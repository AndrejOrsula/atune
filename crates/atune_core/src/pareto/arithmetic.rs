//! Mantissa/exponent arithmetic for Pareto volumes outside the `f64` range.
//!
//! Coordinates and geometry remain `f64`. Only spans, products, sums, and
//! contribution comparisons use this representation on the exponent-risk path.

use core::cmp::Ordering;
use core::ops::{Add, Mul, Sub};

/// Arithmetic shared by the ordinary and exponent-scaled volume kernels.
pub(super) trait Volume:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + PartialOrd
{
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(value: f64) -> Self;
    fn span(upper: f64, lower: f64) -> Self;
    fn is_infinite(self) -> bool;
    fn is_finite(self) -> bool;
    fn infinity() -> Self;
    fn compare(self, other: Self) -> Ordering;
    fn to_f64(self) -> f64;
}

impl Volume for f64 {
    fn zero() -> Self {
        0.0
    }

    fn one() -> Self {
        1.0
    }

    fn from_f64(value: f64) -> Self {
        value
    }

    fn span(upper: f64, lower: f64) -> Self {
        upper - lower
    }

    fn is_infinite(self) -> bool {
        self.is_infinite()
    }

    fn is_finite(self) -> bool {
        self.is_finite()
    }

    fn infinity() -> Self {
        Self::INFINITY
    }

    fn compare(self, other: Self) -> Ordering {
        self.total_cmp(&other)
    }

    fn to_f64(self) -> f64 {
        self
    }
}

/// Signed normalized mantissa multiplied by a power of two.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Scaled {
    mantissa: f64,
    exponent: i64,
}

impl Scaled {
    fn new(mantissa: f64, exponent: i64) -> Self {
        if mantissa == 0.0 {
            return Self {
                mantissa: 0.0,
                exponent: 0,
            };
        }
        let shift = binary_exponent(mantissa.abs());
        Self {
            mantissa: scale_pow2(mantissa, -shift),
            exponent: exponent + i64::from(shift),
        }
    }

    fn multiply(self, other: Self) -> Self {
        Self::new(
            self.mantissa * other.mantissa,
            self.exponent + other.exponent,
        )
    }

    fn negate(self) -> Self {
        Self {
            mantissa: -self.mantissa,
            exponent: self.exponent,
        }
    }

    fn compare_zero_mantissas(self, other: Self) -> Option<Ordering> {
        if self.mantissa == 0.0 {
            if other.mantissa == 0.0 {
                return Some(Ordering::Equal);
            }
            return Some(if other.mantissa.is_sign_negative() {
                Ordering::Greater
            } else {
                Ordering::Less
            });
        }
        if other.mantissa == 0.0 {
            return Some(if self.mantissa.is_sign_negative() {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }
        None
    }

    fn magnitude_cmp(self, other: Self) -> Ordering {
        match self.exponent.cmp(&other.exponent) {
            Ordering::Equal => self.mantissa.abs().total_cmp(&other.mantissa.abs()),
            order => order,
        }
    }
}

impl Add for Scaled {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        if self.mantissa == 0.0 {
            return rhs;
        }
        if rhs.mantissa == 0.0 {
            return self;
        }
        let (large, small) = if self.exponent >= rhs.exponent {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let distance = large.exponent - small.exponent;
        if distance > 1074 {
            return large;
        }
        let Ok(distance) = i32::try_from(distance) else {
            return large;
        };
        let aligned = scale_pow2(small.mantissa, -distance);
        Self::new(large.mantissa + aligned, large.exponent)
    }
}

impl Sub for Scaled {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Add::add(self, rhs.negate())
    }
}

impl Mul for Scaled {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        self.multiply(rhs)
    }
}

impl PartialOrd for Scaled {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.compare(*other))
    }
}

impl Volume for Scaled {
    fn zero() -> Self {
        Self {
            mantissa: 0.0,
            exponent: 0,
        }
    }

    fn one() -> Self {
        Self::from_f64(1.0)
    }

    fn from_f64(value: f64) -> Self {
        if value == 0.0 {
            Self::zero()
        } else {
            Self::new(value, 0)
        }
    }

    fn span(upper: f64, lower: f64) -> Self {
        Self::from_f64(upper) - Self::from_f64(lower)
    }

    fn is_infinite(self) -> bool {
        false
    }

    fn is_finite(self) -> bool {
        true
    }

    fn infinity() -> Self {
        Self {
            mantissa: 1.0,
            exponent: i64::MAX,
        }
    }

    fn compare(self, other: Self) -> Ordering {
        if let Some(ordering) = self.compare_zero_mantissas(other) {
            return ordering;
        }
        match (
            self.mantissa.is_sign_negative(),
            other.mantissa.is_sign_negative(),
        ) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.magnitude_cmp(other),
            (true, true) => self.magnitude_cmp(other).reverse(),
        }
    }

    fn to_f64(self) -> f64 {
        if self.mantissa == 0.0 {
            0.0
        } else if self.exponent >= 1024 {
            self.mantissa.signum() * f64::INFINITY
        } else if self.exponent < -1075 {
            self.mantissa.signum() * 0.0
        } else {
            let Ok(exponent) = i32::try_from(self.exponent) else {
                return self.mantissa.signum() * f64::INFINITY;
            };
            scale_pow2(self.mantissa, exponent)
        }
    }
}

/// Whether a contributing box span or partial volume product approaches the
/// exponent limits of `f64`. Ordinary lost-low-order addition is not risk.
pub(super) fn needs_scaling<'a>(
    rows: &(impl Iterator<Item = &'a [f64]> + Clone),
    reference: &[f64],
) -> bool {
    let mut minimum_coordinate_ulp_exponent = i64::MAX;
    let mut row_count = 0_i64;
    let mut max_partial_upper_exponent = i64::MIN;
    for row in (*rows).clone() {
        row_count += 1;
        if inspect_scaling_row(
            row,
            reference,
            &mut minimum_coordinate_ulp_exponent,
            &mut max_partial_upper_exponent,
        ) {
            return true;
        }
    }
    if partial_sum_needs_scaling(reference, row_count, max_partial_upper_exponent) {
        return true;
    }
    minimum_coordinate_ulp_exponent != i64::MAX
        && minimum_coordinate_ulp_exponent
            .saturating_mul(i64::try_from(reference.len()).unwrap_or(i64::MAX))
            < -1022
        && possible_underflowing_gap_product(rows, reference)
}

fn inspect_scaling_row(
    row: &[f64],
    reference: &[f64],
    minimum_coordinate_ulp_exponent: &mut i64,
    max_partial_upper_exponent: &mut i64,
) -> bool {
    let mut exponent = 0_i64;
    let mut factors = 0_i64;
    for (&value, &bound) in row.iter().zip(reference) {
        update_minimum_ulp(value, minimum_coordinate_ulp_exponent);
        update_minimum_ulp(bound, minimum_coordinate_ulp_exponent);
        let span = bound - value;
        if !span.is_finite() || span == 0.0 || span.is_subnormal() {
            return true;
        }
        exponent += i64::from(binary_exponent(span));
        factors += 1;
        if factors > 1 && (exponent < -1022 || exponent + factors >= 1024) {
            return true;
        }
        let partial_upper = if factors > 1 {
            exponent + factors
        } else {
            exponent
        };
        *max_partial_upper_exponent = (*max_partial_upper_exponent).max(partial_upper);
    }
    false
}

fn update_minimum_ulp(coordinate: f64, minimum_exponent: &mut i64) {
    if coordinate != 0.0 {
        *minimum_exponent =
            (*minimum_exponent).min(i64::from(binary_exponent(coordinate.abs())) - 52);
    }
}

fn partial_sum_needs_scaling(
    reference: &[f64],
    row_count: i64,
    max_partial_upper_exponent: i64,
) -> bool {
    if reference.len() <= 1 || row_count <= 0 {
        return false;
    }
    // Positive union, intersection, and exclusive-volume sums have at most
    // N source-box terms. This also covers the low-dimensional sweeps'
    // nested slabs and HSSP's candidate sums.
    let ceil_log2_rows = i64::from(64 - (row_count - 1).leading_zeros());
    max_partial_upper_exponent + ceil_log2_rows >= 1024
}

fn possible_underflowing_gap_product<'a>(
    rows: &(impl Iterator<Item = &'a [f64]> + Clone),
    reference: &[f64],
) -> bool {
    let mut coordinates = Vec::new();
    let mut product_exponent = 0_i64;
    for (column, &bound) in reference.iter().enumerate() {
        coordinates.clear();
        coordinates.extend((*rows).clone().filter_map(|row| row.get(column).copied()));
        coordinates.push(bound);
        coordinates.sort_by(f64::total_cmp);
        let mut minimum_gap_exponent = i64::MAX;
        for pair in coordinates.windows(2) {
            if let [lower, upper] = pair {
                let span = upper - lower;
                if !span.is_finite() {
                    return true;
                }
                if span > 0.0 {
                    minimum_gap_exponent =
                        minimum_gap_exponent.min(i64::from(binary_exponent(span)));
                }
            }
        }
        if minimum_gap_exponent == i64::MAX {
            return false;
        }
        product_exponent += minimum_gap_exponent;
        if product_exponent < -1022 {
            return true;
        }
    }
    false
}

fn binary_exponent(value: f64) -> i32 {
    let bits = value.abs().to_bits();
    let encoded = ((bits >> 52) & 0x7ff) as i32;
    if encoded != 0 {
        encoded - 1023
    } else {
        let fraction = bits & ((1_u64 << 52) - 1);
        (63 - fraction.leading_zeros().cast_signed()) - 1074
    }
}

/// Multiply by 2^exponent without constructing an overflowing scale factor.
fn scale_pow2(mut value: f64, mut exponent: i32) -> f64 {
    while exponent > 1023 {
        value *= 2.0_f64.powi(1023);
        exponent -= 1023;
        if !value.is_finite() {
            return value;
        }
    }
    while exponent < -1022 {
        value *= 2.0_f64.powi(-1022);
        exponent += 1022;
        if value == 0.0 {
            return 0.0;
        }
    }
    value * 2.0_f64.powi(exponent)
}

#[cfg(test)]
mod tests {
    use super::{Scaled, Volume};
    use crate::study::Direction;
    use core::cmp;

    #[test]
    fn scaled_spans_preserve_extreme_exponent_differences() {
        let span = Scaled::span(1.0e308, -1.0e308);
        assert!(span.to_f64().is_infinite());
        let product = (span * Scaled::from_f64(1.0e-200)).to_f64();
        assert!((product / 2.0e108 - 1.0).abs() < 1.0e-14);
    }

    #[test]
    fn scaled_comparison_orders_zero_and_small_values() {
        let zero = Scaled::zero();
        let tiny = Scaled::from_f64(1.0e-200);
        let negative_tiny = Scaled::from_f64(-1.0e-200);
        assert_eq!(zero.compare(tiny), cmp::Ordering::Less);
        assert_eq!(tiny.compare(zero), cmp::Ordering::Greater);
        assert_eq!(negative_tiny.compare(zero), cmp::Ordering::Less);
        assert_eq!(zero.compare(negative_tiny), cmp::Ordering::Greater);
        assert_eq!(zero.compare(zero), cmp::Ordering::Equal);
    }

    #[test]
    fn risk_detection_checks_intermediate_product_ranges() {
        let ordinary = [vec![1.0, 2.0]];
        let overflow_product = [vec![-1.0e200, -1.0e200]];
        let underflow_product = [vec![0.0, 0.0, 0.0]];
        let ordinary_small_span = [vec![1.0e-300]];
        assert!(!needs_scaling_for(&ordinary, &[4.0, 5.0]));
        assert!(needs_scaling_for(&overflow_product, &[0.0, 0.0]));
        assert!(needs_scaling_for(&underflow_product, &[1.0e-200; 3]));
        assert!(!needs_scaling_for(&ordinary_small_span, &[2.0e-300]));
        let low = 1.0e-300_f64;
        let next = f64::from_bits(low.to_bits() + 1);
        let internal_gap = [vec![low], vec![next]];
        assert!(needs_scaling_for(&internal_gap, &[2.0e-300]));
    }

    #[test]
    fn risk_detection_covers_non_finite_degenerate_and_subnormal_spans() {
        let overflowing_span = [vec![-1.7e308]];
        let zero_span = [vec![1.0]];
        let subnormal_span = [vec![-(f64::MIN_POSITIVE / 2.0)]];

        assert!(needs_scaling_for(&overflowing_span, &[1.0e308]));
        assert!(needs_scaling_for(&zero_span, &[1.0]));
        assert!(needs_scaling_for(&subnormal_span, &[0.0]));
    }

    #[test]
    fn risk_detection_covers_partial_sum_mantissa_carries() {
        let points = [vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]];
        let reference = [2.0_f64.powi(340), 2.0_f64.powi(340), 2.0_f64.powi(339)];
        let two_points = [vec![0.0; 3], vec![0.0; 3]];
        let one_point = [vec![0.0; 3]];
        let one_axis_points = [vec![0.0], vec![0.0]];
        let near_limit_point = [vec![0.0, 0.0]];
        let near_limit_reference = [f64::MAX, 2.0_f64.powi(-10)];
        let exact_underflow_boundary = [vec![0.0, 0.0]];
        let exact_underflow_reference = [2.0_f64.powi(-511); 2];
        let moderate = [vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]];
        let moderate_reference = [2.0_f64.powi(299); 3];

        assert!(needs_scaling_for(&points, &reference));
        assert!(!needs_scaling_for(&two_points, &reference));
        assert!(!needs_scaling_for(&one_point, &reference));
        assert!(!needs_scaling_for(&one_axis_points, &[f64::MAX]));
        assert!(!needs_scaling_for(&near_limit_point, &near_limit_reference));
        assert!(!needs_scaling_for(
            &exact_underflow_boundary,
            &exact_underflow_reference
        ));
        assert!(!needs_scaling_for(&moderate, &moderate_reference));
    }

    /// A reference whose two axes multiply to exactly 2^1022 sits on the
    /// partial-product boundary, which the risk check treats as needing scaling.
    #[test]
    fn risk_detection_flags_an_exact_partial_product_boundary() {
        let points = [vec![0.0; 2]];
        let reference = [2.0_f64.powi(511); 2];

        assert!(needs_scaling_for(&points, &reference));
        let mut minimum_coordinate_ulp_exponent = i64::MAX;
        let mut max_partial_upper_exponent = i64::MIN;
        assert!(super::inspect_scaling_row(
            &points[0],
            &reference,
            &mut minimum_coordinate_ulp_exponent,
            &mut max_partial_upper_exponent
        ));
    }

    #[test]
    fn risk_detection_covers_summed_prefix_products() {
        let points = [vec![-1.0e200, -1.0e200, -1.0e-200]];
        assert!(needs_scaling_for(&points, &[0.0; 3]));
        let actual =
            super::super::hypervolume::hypervolume(&points, &[0.0; 3], &[Direction::Minimize; 3])
                .unwrap();
        assert!((actual / 1.0e200 - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn risk_detection_covers_products_of_normal_coordinate_gaps() {
        let points = [
            vec![-1.0e-200, 0.0],
            vec![-9.0e-201, -1.0e-200],
            vec![-8.0e-201, -3.0e-200],
        ];
        assert!(needs_scaling_for(&points, &[0.0, 1.0]));
        assert_eq!(
            super::super::hssp::hssp(&points, 2, &[0.0, 1.0], &[Direction::Minimize; 2],).unwrap(),
            vec![0, 2]
        );
    }

    #[test]
    fn large_normal_exponent_range_keeps_ordinary_arithmetic_path() {
        let points = [vec![-16.0; 171], vec![-15.0; 171]];
        assert!(!needs_scaling_for(&points, &[0.0; 171]));
    }

    #[test]
    fn large_coordinate_differences_do_not_erase_tiny_other_axes() {
        let points = [vec![-1.0e308, -1.0e-308], vec![-2.0e-308, -1.7e308]];
        assert!(needs_scaling_for(&points, &[0.0, 0.0]));
        let (reference, rows) =
            super::super::hypervolume::minimise(&points, &[0.0, 0.0], &[Direction::Minimize; 2]);
        let actual = super::super::hypervolume::hv_2d::<Scaled>(&rows, &reference).to_f64();
        assert!((actual / 4.4 - 1.0).abs() < 1.0e-12);
        assert_eq!(
            super::super::hssp::hssp(&points, 1, &[0.0, 0.0], &[Direction::Minimize; 2],).unwrap(),
            vec![1]
        );

        let multi_step_points = [
            vec![-1.0e308, -1.0e-308, -1.0e200, -1.0e200], // volume ≈ 1e400
            vec![-2.0e-308, -1.7e308, -1.0e200, -1.0e200], // volume ≈ 3.4e400
            vec![-2.0e100, -1.0e-100, -1.0e200, -1.0e200], // volume ≈ 2e400
            vec![-1.0e50, -1.0e-200, -1.0e200, -1.0e200],  // dominated
        ];
        assert_eq!(
            super::super::hssp::hssp(&multi_step_points, 2, &[0.0; 4], &[Direction::Minimize; 4],)
                .unwrap(),
            vec![1, 2]
        );
    }

    #[test]
    fn arbitrary_dimension_union_with_mantissa_carries_stays_finite() {
        let mut a = vec![-113.0; 150];
        a[0] = -112.0;
        let mut b = vec![-113.0; 150];
        b[1] = -112.0;
        let actual =
            super::super::wfg::hypervolume_wfg(&[a, b], &[0.0; 150], &[Direction::Minimize; 150])
                .unwrap();
        let expected = (0..148).fold(12_768.0_f64, |volume, _| volume * 113.0);
        assert!(actual.is_finite());
        assert!((actual / expected - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn hssp_compares_arbitrary_dimension_boxes_after_mantissa_carries() {
        let mut a = vec![-127.0; 150];
        a[1] = -64.0;
        let mut b = vec![-127.0; 150];
        b[0] = -126.0;
        assert_eq!(
            super::super::hssp::hssp(&[a, b], 1, &[0.0; 150], &[Direction::Minimize; 150],)
                .unwrap(),
            vec![1]
        );
    }

    fn needs_scaling_for(points: &[Vec<f64>], reference: &[f64]) -> bool {
        let rows = points.iter().map(Vec::as_slice);
        super::needs_scaling(&rows, reference)
    }
}
