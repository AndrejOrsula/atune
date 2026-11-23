#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

//! Unit tests for CLI parsing, cell collection, and statistics.

use crate::cell::Cell;
use crate::{cli, run, stats};
use atune_bench::nsga2_bench::MoSearcher;
use std::sync::Mutex;
use std::thread;

#[test]
fn poisoned_cell_collector_returns_an_error() {
    let results = Mutex::new(Vec::<Option<Result<Cell, String>>>::new());
    let joined = thread::scope(|scope| {
        scope
            .spawn(|| {
                let _guard = results.lock().expect("fresh result slots");
                panic!("poison result slots");
            })
            .join()
    });
    assert!(joined.is_err(), "the scoped worker panic is observed");
    assert_eq!(
        run::collect_results(results).expect_err("poison must fail collection"),
        "cell result slots mutex poisoned while collecting results"
    );
}

/// Relative-or-absolute closeness for p-values.
fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= 1e-9_f64.max(1e-7 * expected.abs())
}

/// One reference case: differences, expected method, scipy's statistic
/// `min(W⁺, W⁻)`, scipy's p-value.
///
/// Expected values from scipy 1.15.3:
/// `scipy.stats.wilcoxon(d, zero_method="wilcox", correction=True,
/// method=M, alternative="two-sided")`, `M = "exact"` for the exact cases
/// and `"approx"` for the normal ones.
fn check(diffs: &[f64], method: stats::Method, statistic: f64, p_value: f64) {
    let test = stats::wilcoxon(diffs);
    assert_eq!(test.method, method, "{diffs:?}");
    assert_eq!(test.w_plus.min(test.w_minus), statistic, "{diffs:?}");
    assert!(
        close(test.p_value, p_value),
        "p {} != scipy {p_value} for {diffs:?}",
        test.p_value
    );
}

#[test]
fn exact_p_values_match_scipy() {
    check(
        &[0.12, -0.35, 0.61, 0.97, -0.08, 0.44, 0.73, -0.21, 0.55, 0.3],
        stats::Method::Exact,
        9.0,
        0.064_453_125,
    );
    check(
        &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        stats::Method::Exact,
        0.0,
        0.031_25,
    );
    check(
        &[
            0.051_000_000_000_000_004,
            -0.098,
            -0.147,
            -0.196,
            0.255,
            0.306,
            0.357,
            -0.392,
            -0.441,
            -0.49,
            0.561,
            0.612,
            0.663,
            -0.685_999_999_999_999_9,
            -0.735,
            -0.784,
            0.867,
            0.918,
            0.969,
            -0.98,
        ],
        stats::Method::Exact,
        101.0,
        0.898_317_337_036_132_8,
    );
    check(
        &ladder(25),
        stats::Method::Exact,
        108.0,
        0.148_479_580_879_211_43,
    );
}

#[test]
fn normal_p_values_match_scipy() {
    // n = 26 untied: past the exact cutoff.
    check(
        &ladder(26),
        stats::Method::Normal,
        108.0,
        0.088_818_283_271_724_04,
    );
    // Ties within the exact size: the tie-corrected normal path.
    check(
        &[
            0.5, 0.5, -0.5, 1.0, 1.0, 1.5, -0.25, 2.0, 2.0, 2.0, 0.75, -1.0,
        ],
        stats::Method::Normal,
        11.0,
        0.030_211_710_881_074_064,
    );
    // Zeros dropped, ties present, n = 28 after dropping.
    check(
        &[
            0.0, 0.0, 0.3, -0.3, 0.6, 0.6, 0.9, -0.9, 1.2, 1.2, 0.1, 0.2, 0.3, -0.4, 0.5, 0.6, 0.7,
            -0.8, 0.9, 1.0, 1.1, -1.2, 1.3, 1.4, 1.5, -1.6, 1.7, 1.8, 1.9, -2.0,
        ],
        stats::Method::Normal,
        107.0,
        0.029_570_258_990_651_865,
    );
}

/// `W⁺` exactly at its null mean has zero deviation, so the continuity
/// correction is zero (scipy's `0.5·sign(0) = 0`) and `p = 1`. Rust's
/// `0.0.signum()` is `1.0`, which once shifted `z` to `−0.5/σ` and gave
/// `p < 1`. Expected values from scipy 1.15.3 as in [`check`].
#[test]
fn w_plus_at_its_mean_gives_p_one_like_scipy() {
    // Tied (normal path): W⁺ = W⁻ = 5 = 4·5/4.
    check(&[1.0, 1.0, -1.0, -1.0], stats::Method::Normal, 5.0, 1.0);
    // Untied n = 27 (past the exact cutoff): W⁺ = W⁻ = 189 = 27·28/4.
    check(
        &[
            -0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7,
            1.8, 1.9, -2.0, -2.1, -2.2, -2.3, -2.4, -2.5, -2.6, -2.7,
        ],
        stats::Method::Normal,
        189.0,
        1.0,
    );
}

/// `±0.037·k` for `k = 1..=n`, negative when `k` is a multiple of 3 — the
/// generator of the `exact25` / `approx26` scipy cases.
fn ladder(n: usize) -> Vec<f64> {
    let literal = [
        0.037, 0.074, -0.111, 0.148, 0.185, -0.222, 0.259, 0.296, -0.333, 0.37, 0.407, -0.444,
        0.481, 0.518, -0.555, 0.592, 0.629, -0.666, 0.703, 0.74, -0.777, 0.814, 0.851, -0.888,
        0.925, 0.962,
    ];
    literal[..n].to_vec()
}

#[test]
fn degenerate_inputs_have_defined_answers() {
    let none = stats::wilcoxon(&[0.0, 0.0, 0.0]);
    assert_eq!(none.method, stats::Method::NoDifferences);
    assert_eq!(none.p_value, 1.0);
    assert_eq!(stats::wilcoxon(&[]).p_value, 1.0);
    // One positive difference: P = 2·(1/2) = 1.
    assert_eq!(stats::wilcoxon(&[0.4]).p_value, 1.0);
    // The exact distribution sums to one and is symmetric.
    assert_eq!(stats::exact_p(10, 27), 1.0);
    assert!(close(stats::exact_p(10, 0), 2.0 / 1024.0));
    assert!(close(stats::exact_p(10, 55), 2.0 / 1024.0));
}

#[test]
fn paired_counts_ties_as_half_wins() {
    let result = stats::paired(&[1.0, 2.0, 3.0, 4.0], &[0.0, 2.0, 5.0, 1.0]);
    assert_eq!((result.wins, result.losses, result.ties), (2, 1, 1));
    assert_eq!(result.win_rate, 0.625);
    // Differences 1, 0, −2, 3: the middle two are 0 and 1.
    assert_eq!(result.median_difference, 0.5);
    assert_eq!(stats::median(&[3.0, 1.0, 2.0]), 2.0);
    assert!(stats::median(&[]).is_nan());
}

#[test]
fn default_comparisons_cover_paired_metrics_and_baselines() {
    let pairs = stats::comparisons(&MoSearcher::MEASURED);
    let labels: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(arm, baseline)| (arm.label(), baseline.label()))
        .collect();
    assert_eq!(
        labels,
        [
            ("tpe", "random"),
            ("tpe-hssp", "random"),
            ("nsga2", "random"),
            ("nsga3", "random"),
            ("tpe", "nsga2"),
            ("tpe-hssp", "nsga2"),
            ("nsga3", "nsga2"),
            ("tpe-hssp", "tpe"),
        ]
    );
}

#[test]
fn the_command_line_parses_defaults_and_rejects_nonsense() {
    let config = cli::parse(Vec::<String>::new()).unwrap().unwrap();
    assert_eq!(config.problems.len(), 12);
    assert_eq!(config.arms, MoSearcher::MEASURED);
    assert_eq!((config.seed_start, config.seed_count), (20_260_725, 20));
    assert_eq!(config.evaluations, 200);

    let args = |line: &str| line.split(' ').map(str::to_owned).collect::<Vec<_>>();
    let config = cli::parse(args(
        "--problems zdt1:6,dtlz2 --arms nsga2,random --seeds 1,3",
    ))
    .unwrap()
    .unwrap();
    assert_eq!(config.problems[0].name(), "zdt1-6d");
    assert_eq!(config.problems[1].name(), "dtlz2-12d");
    assert_eq!(config.arms, [MoSearcher::Nsga2, MoSearcher::Random]);
    assert_eq!((config.seed_start, config.seed_count), (1, 3));

    for bad in [
        "--problems zdt5",
        "--arms motpe",
        "--arms random,random",
        "--seeds 3",
        "--seeds 1,0",
        "--evaluations 0",
        "--jobs",
        "--bogus 1",
    ] {
        cli::parse(args(bad)).expect_err(&format!("`{bad}` must be rejected"));
    }
    assert!(cli::parse(args("--help")).unwrap().is_none());
}

#[test]
fn a_seeds_value_without_a_count_is_quoted_in_the_error() {
    let error = cli::parse(["--seeds", "3"].map(str::to_owned)).unwrap_err();
    assert_eq!(error, "--seeds expects START,COUNT, got `3`");
}
