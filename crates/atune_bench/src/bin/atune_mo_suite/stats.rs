//! Statistical summaries and paired comparison calculations for the suite.

use atune::gp;
use atune_bench::nsga2_bench::MoSearcher;
use serde_json::{Value, json};
use std::f64::consts;

/// The largest non-zero-difference count the exact null distribution is used
/// for.
const EXACT_MAX_N: usize = 25;

// ================================================================== the statistics

/// How a Wilcoxon p-value was computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Method {
    /// The exact null distribution of `W⁺`.
    Exact,
    /// The normal approximation with continuity and tie correction.
    Normal,
    /// No non-zero difference: nothing to test, `p = 1`.
    NoDifferences,
}

impl Method {
    /// The label written to the report.
    const fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Normal => "normal",
            Self::NoDifferences => "none",
        }
    }
}

/// A two-sided Wilcoxon signed-rank test result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Wilcoxon {
    /// Non-zero differences ranked.
    pub(super) n: usize,
    /// Rank sum of the positive differences.
    pub(super) w_plus: f64,
    /// Rank sum of the negative differences.
    pub(super) w_minus: f64,
    /// The two-sided p-value.
    pub(super) p_value: f64,
    /// How [`p_value`](Wilcoxon::p_value) was computed.
    pub(super) method: Method,
}

/// A count as an `f64` without a lossy cast (every count here is tiny).
fn real(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// The standard normal upper tail `P(Z > z)` for `z ≥ 0`, via `erfc`.
fn normal_sf(z: f64) -> f64 {
    let x = z / consts::SQRT_2;
    0.5 * gp::erfcx(x) * (-x * x).exp()
}

/// The two-sided exact p-value of `W⁺ = w_plus` for `n` untied non-zero
/// differences: `min(1, 2·min(P(W⁺ ≤ w), P(W⁺ ≥ w)))` under the null that
/// every sign pattern is equally likely.
pub(super) fn exact_p(n: usize, w_plus: usize) -> f64 {
    let max = n * (n + 1) / 2;
    // counts[s] = how many subsets of {1..n} sum to s; exact in f64 for n ≤ 25
    // (at most 2²⁵ < 2⁵³).
    let mut counts = vec![0.0_f64; max + 1];
    if let Some(first) = counts.first_mut() {
        *first = 1.0;
    }
    for rank in 1..=n {
        for sum in (rank..=max).rev() {
            let add = counts.get(sum - rank).copied().unwrap_or(0.0);
            if let Some(slot) = counts.get_mut(sum) {
                *slot += add;
            }
        }
    }
    let total: f64 = counts.iter().sum();
    let lower: f64 = counts.iter().take(w_plus + 1).sum();
    let upper: f64 = counts.iter().skip(w_plus).sum();
    (2.0 * lower.min(upper) / total).min(1.0)
}

/// The two-sided Wilcoxon signed-rank test on paired differences `diffs`.
///
/// Zero (and non-finite) differences are dropped first, scipy's
/// `zero_method="wilcox"`.
pub(super) fn wilcoxon(diffs: &[f64]) -> Wilcoxon {
    let mut kept: Vec<f64> = diffs
        .iter()
        .copied()
        .filter(|d| d.is_finite() && *d != 0.0)
        .collect();
    kept.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let n = kept.len();
    if n == 0 {
        return Wilcoxon {
            n,
            w_plus: 0.0,
            w_minus: 0.0,
            p_value: 1.0,
            method: Method::NoDifferences,
        };
    }

    // Average ranks over runs of equal |d|.
    let (mut w_plus, mut w_minus, mut tie_term) = (0.0, 0.0, 0.0);
    let mut tied = false;
    let mut start = 0;
    while start < n {
        let magnitude = kept.get(start).map_or(0.0, |d| d.abs());
        let mut end = start + 1;
        // Exact equality, as scipy's `rankdata` ties them.
        while kept
            .get(end)
            .is_some_and(|d| d.abs().total_cmp(&magnitude).is_eq())
        {
            end += 1;
        }
        let run = end - start;
        // A run of one adds `1 - 1 = 0` to the tie term.
        tied |= run > 1;
        let t = real(run);
        tie_term += t * t * t - t;
        let rank = (real(start + 1) + real(end)) / 2.0;
        for d in kept.get(start..end).unwrap_or(&[]) {
            if *d > 0.0 {
                w_plus += rank;
            } else {
                w_minus += rank;
            }
        }
        start = end;
    }

    if n <= EXACT_MAX_N && !tied {
        // Untied ranks are 1..=n, so W⁺ is an integer: recount it exactly.
        let w_plus_int: usize = kept
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > 0.0)
            .map(|(index, _)| index + 1)
            .sum();
        return Wilcoxon {
            n,
            w_plus,
            w_minus,
            p_value: exact_p(n, w_plus_int),
            method: Method::Exact,
        };
    }

    Wilcoxon {
        n,
        w_plus,
        w_minus,
        p_value: normal_p(n, w_plus, tie_term),
        method: Method::Normal,
    }
}

/// The two-sided normal-approximation p-value of `w_plus` over `n` ranks with
/// the tie term `Σ(t³ − t)`, continuity-corrected as scipy does.
fn normal_p(n: usize, w_plus: f64, tie_term: f64) -> f64 {
    let nf = real(n);
    let mean = nf * (nf + 1.0) / 4.0;
    // Positive: `n ≥ 1` here, and ties lower the variance at most to
    // `n(n+1)²/16` (a single run of all `n`).
    let variance = nf * (nf + 1.0) * 2.0f64.mul_add(nf, 1.0) / 24.0 - tie_term / 48.0;
    let deviation = w_plus - mean;
    // scipy's `0.5·sign(deviation)` with `sign(0) = 0`; `f64::signum`
    // returns `1.0` for `0.0`, which would give `p < 1` at the mean.
    let correction = if deviation == 0.0 {
        0.0
    } else {
        0.5 * deviation.signum()
    };
    let corrected = deviation - correction;
    (2.0 * normal_sf((corrected / variance.sqrt()).abs())).min(1.0)
}

/// The median of `values` (the mean of the middle two for an even count);
/// `NaN` for none.
pub(super) fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let high = sorted.get(n / 2).copied().unwrap_or(f64::NAN);
    if n % 2 == 1 {
        high
    } else {
        let low = sorted.get(n / 2 - 1).copied().unwrap_or(f64::NAN);
        (low + high) / 2.0
    }
}

/// A paired comparison of `arm` against `baseline` on one metric: `a[i]` and
/// `b[i]` share seed `i`, larger is better.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Paired {
    /// Seeds compared.
    pub(super) seeds: usize,
    /// Seeds on which `arm` was strictly better.
    pub(super) wins: usize,
    /// Seeds on which `arm` was strictly worse.
    pub(super) losses: usize,
    /// Seeds with equal values.
    pub(super) ties: usize,
    /// `(wins + ties/2) / seeds`.
    pub(super) win_rate: f64,
    /// Median of `a[i] − b[i]`.
    pub(super) median_difference: f64,
    /// The signed-rank test on `a[i] − b[i]`.
    pub(super) test: Wilcoxon,
}

/// Compares `a` against `b`, paired by index.
pub(super) fn paired(a: &[f64], b: &[f64]) -> Paired {
    let diffs: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let wins = diffs.iter().filter(|d| **d > 0.0).count();
    let losses = diffs.iter().filter(|d| **d < 0.0).count();
    let seeds = diffs.len();
    let ties = seeds - wins - losses;
    Paired {
        seeds,
        wins,
        losses,
        ties,
        win_rate: if seeds == 0 {
            f64::NAN
        } else {
            (real(wins) + 0.5 * real(ties)) / real(seeds)
        },
        median_difference: median(&diffs),
        test: wilcoxon(&diffs),
    }
}

impl Paired {
    /// The comparison as a JSON object.
    pub(super) fn to_json(self) -> Value {
        json!({
            "seeds": self.seeds,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "win_rate": self.win_rate,
            "median_difference": self.median_difference,
            "wilcoxon": {
                "n_nonzero": self.test.n,
                "w_plus": self.test.w_plus,
                "w_minus": self.test.w_minus,
                "p_value": self.test.p_value,
                "method": self.test.method.label(),
            },
        })
    }

    /// One printed cell: `wins/seeds p=…`.
    pub(super) fn brief(&self) -> String {
        format!(
            "win {:>5.1}/{:<3} p={:.4} ({})",
            real(self.wins) + 0.5 * real(self.ties),
            self.seeds,
            self.test.p_value,
            self.test.method.label()
        )
    }
}

/// The (arm, baseline) pairs compared: every arm against `random`, each TPE
/// configuration and NSGA-III against NSGA-II, and MOTPE against default TPE,
/// for whichever of those arms were run.
pub(super) fn comparisons(arms: &[MoSearcher]) -> Vec<(MoSearcher, MoSearcher)> {
    let mut pairs = Vec::new();
    let mut push = |arm: MoSearcher, baseline: MoSearcher| {
        if arm != baseline
            && arms.contains(&arm)
            && arms.contains(&baseline)
            && !pairs.contains(&(arm, baseline))
        {
            pairs.push((arm, baseline));
        }
    };
    for &arm in arms {
        push(arm, MoSearcher::Random);
    }
    push(MoSearcher::Tpe, MoSearcher::Nsga2);
    push(MoSearcher::TpeHssp, MoSearcher::Nsga2);
    push(MoSearcher::Nsga3, MoSearcher::Nsga2);
    push(MoSearcher::TpeHssp, MoSearcher::Tpe);
    pairs
}
