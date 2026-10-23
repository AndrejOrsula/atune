//! Shared test support: the small statistics the oracles state their claims on.
//!
//! The CMA-ES, DEHB and NSGA-II oracles summarize their per-seed results with
//! the same mean and median, so the test targets share this one copy instead
//! of each carrying a private one. The casts fall under each target's own
//! `clippy::cast_precision_loss` expectation.

/// The mean of a series (the aggregate the seed-robust claims are stated on).
pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The median of a series: the middle value, or the midpoint of the two
/// middle values when the length is even.
pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n.is_multiple_of(2) {
        f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
    } else {
        sorted[n / 2]
    }
}
