//! The sampler-quality gate — a normal `cargo test`, so it runs in the release
//! gate as well as the nightly benchmark job.
//!
//! Three things are asserted, from most to least robust:
//!
//! 1. **Determinism.** Every sampler's curve is a pure function of
//!    `(seed, budget)`: run it twice, byte-identical. This holds on any single
//!    machine and is the reproducibility the whole gate rests on.
//! 2. **Quality ordering.** At a matched budget, averaged over a fan of seeds,
//!    the learning sampler (TPE) and the quasi-random sampler (Sobol) beat
//!    uniform Random on *smooth* problems, by a documented margin. The claims
//!    are scoped to where they are genuinely true — see [`quality_ordering`].
//! 3. **A pinned TPE baseline.** The TPE best-value curve on the sphere is
//!    stored as a golden, for the default and for the earlier default (every
//!    promoted setting off, keys `tpe-legacy/…`); the test fails if a change
//!    makes either **worse** than its baseline by more than a tolerance. This is
//!    what turns a silent quality regression in the sampler into a red build.
//!
//! # Regenerating the baseline (like the journal golden)
//!
//! The baseline is machine-independent to within the tolerance below, and is
//! regenerated deliberately — never automatically — with:
//!
//! ```text
//! ATUNE_BENCH_BLESS=1 cargo test -p atune_bench --test regression
//! ```
//!
//! which recomputes the curves, writes `tests/goldens/tpe_baseline.json`, and
//! passes. Regenerate only when an intentional change to TPE moves the curve;
//! review the diff, because that file *is* the record of the sampler's quality.

#![expect(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    reason = "an integration test may unwrap and averages a handful of seeds"
)]

use atune_bench::{Problem, SamplerKind};
use atune_core::sampler::{Sampler, Tpe};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

/// The matched budget every comparison uses.
const BUDGET: usize = 120;

/// The seeds the quality ordering averages over (Sobol ignores the seed; the
/// average simply reproduces its single curve).
const SEEDS: u64 = 8;

/// The pinned-baseline tolerance: a computed curve may be at most this much
/// **worse** than the baseline at any checkpoint before the test fails.
///
/// One-directional on purpose — an *improvement* is never a regression — and
/// relative, so it is immune to the last-bit `f64`-transcendental drift that a
/// pure-Rust sampler can show across platforms (`docs/concepts/determinism.md`),
/// while a real regression (whole-percent, or a broken split) sails past it.
const BASELINE_REL: f64 = 0.05;

/// The absolute floor of the same tolerance, for curve points near zero.
const BASELINE_ABS: f64 = 1e-6;

/// The best value reached at the end of `budget` trials, averaged over `seeds`.
fn mean_final(kind: SamplerKind, problem: &Problem, budget: usize, seeds: u64) -> f64 {
    let total: f64 = (0..seeds)
        .map(|seed| {
            atune_bench::optimize(&*kind.build(), problem, seed, budget)
                .unwrap()
                .final_best()
        })
        .sum();
    total / seeds as f64
}

// ------------------------------------------------------------- 1. determinism

#[test]
fn every_sampler_run_is_byte_identical_across_repeats() {
    for kind in SamplerKind::ALL {
        for problem in [Problem::new_with_sphere(3), Problem::new_with_branin()] {
            let a = atune_bench::optimize(&*kind.build(), &problem, 5, 64).unwrap();
            let b = atune_bench::optimize(&*kind.build(), &problem, 5, 64).unwrap();
            assert_eq!(
                a,
                b,
                "{} on {} is not reproducible",
                kind.label(),
                problem.name()
            );
        }
    }
}

// -------------------------------------------------------- 2. quality ordering

/// TPE and Sobol beat Random at a matched budget on smooth problems, by a
/// margin — the standing quality invariant.
///
/// The claims are scoped to where they actually hold, which is the whole point
/// of an *honest* oracle:
///
/// - **TPE beats Random on every smooth problem** (2-D sphere, 2-D shifted
///   sphere, Branin). This is the strong, load-bearing claim: the learning
///   sampler's whole reason to exist.
/// - **Sobol beats Random on the 2-D smooth problems.** Sobol's low-discrepancy
///   advantage is a coverage property; it is decisive in low dimension but
///   *weakens with dimension* and is not guaranteed on every landscape. Measured
///   in 5-D: Sobol loses to Random on the *shifted* sphere (its coverage
///   advantage does not survive the curse of dimensionality for best-point-
///   found), and is only marginal on Branin. On the *centered* 5-D sphere Sobol
///   trivially wins — its index-1 point is the box centre, which for a
///   symmetric-box optimum is the exact minimum — but that is a structural
///   artefact, not the low-discrepancy property, so it is not the thing to
///   assert. Asserting a general 5-D Sobol win would be asserting something
///   false, so the test does not — the margins below are the ones that
///   reproduce.
#[test]
fn quality_ordering() {
    let sphere = Problem::new_with_sphere(2);
    let shifted = Problem::new_with_shifted_sphere(2);
    let branin = Problem::new_with_branin();

    let random = |p: &Problem| mean_final(SamplerKind::Random, p, BUDGET, SEEDS);
    let sobol = |p: &Problem| mean_final(SamplerKind::Sobol, p, BUDGET, SEEDS);
    let tpe = |p: &Problem| mean_final(SamplerKind::Tpe, p, BUDGET, SEEDS);

    // TPE beats Random by a clear margin on every smooth problem. Measured
    // margins are 0.30 / 0.34 / 0.29; the 0.05 threshold is ~6x of headroom.
    for problem in [&sphere, &shifted, &branin] {
        let (r, t) = (random(problem), tpe(problem));
        assert!(
            t + 0.05 < r,
            "TPE must beat Random on {} by >= 0.05: TPE {t:.5}, Random {r:.5}",
            problem.name()
        );
    }

    // Sobol beats Random on the low-dimensional smooth problems. Measured
    // margins 0.30 (centred) and 0.25 (shifted); assert a safe fraction.
    for (problem, margin) in [(&sphere, 0.05), (&shifted, 0.03)] {
        let (r, s) = (random(problem), sobol(problem));
        assert!(
            s + margin < r,
            "Sobol must beat Random on {} by >= {margin}: Sobol {s:.5}, Random {r:.5}",
            problem.name()
        );
    }

    // Where Sobol's exact-centre hit does not apply, the learning sampler is
    // the best of the three — the genuine edge over blind coverage.
    for problem in [&shifted, &branin] {
        let (s, t) = (sobol(problem), tpe(problem));
        assert!(
            t < s,
            "TPE should beat Sobol on {}: TPE {t:.5}, Sobol {s:.5}",
            problem.name()
        );
    }
}

// ------------------------------------------------------- 3. pinned TPE baseline

/// TPE's earlier default: every setting the default turns on, off.
fn legacy_tpe() -> Arc<dyn Sampler> {
    Arc::new(
        Tpe::new()
            .with_multivariate(false)
            .with_discrete_kernels(false)
            .with_log_scoring(false)
            .with_linear_split(false)
            .with_optuna_bandwidth(false)
            .with_sharpening(false),
    )
}

/// Builds the sampler a baseline case runs.
type MakeSampler = fn() -> Arc<dyn Sampler>;

/// The cases the baseline pins: the full best-value curve on the centred and
/// shifted 2-D spheres at a fixed seed, for the default TPE (`tpe/…`) and the
/// earlier default (`tpe-legacy/…`, the curves pinned before the promotion).
fn baseline_cases() -> Vec<(String, Problem, MakeSampler)> {
    let default: MakeSampler = || SamplerKind::Tpe.build();
    let mut cases = Vec::new();
    for (prefix, build) in [("tpe", default), ("tpe-legacy", legacy_tpe)] {
        cases.push((
            format!("{prefix}/sphere2d/seed0"),
            Problem::new_with_sphere(2),
            build,
        ));
        cases.push((
            format!("{prefix}/shifted_sphere2d/seed0"),
            Problem::new_with_shifted_sphere(2),
            build,
        ));
    }
    cases
}

/// The golden path, next to this test.
fn baseline_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/tpe_baseline.json")
}

/// Recomputes every baseline curve (TPE, seed 0, [`BUDGET`] trials).
fn compute_baseline() -> BTreeMap<String, Vec<f64>> {
    baseline_cases()
        .into_iter()
        .map(|(key, problem, build)| {
            let curve = atune_bench::optimize(&*build(), &problem, 0, BUDGET).unwrap();
            (key, curve.values().to_vec())
        })
        .collect()
}

#[test]
fn tpe_curve_is_no_worse_than_the_pinned_baseline() {
    let path = baseline_path();

    if bless_requested() {
        let baseline = compute_baseline();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut json = serde_json::to_string_pretty(&baseline).unwrap();
        json.push('\n');
        std::fs::write(&path, json).unwrap();
        eprintln!("blessed TPE baseline -> {}", path.display());
        return;
    }

    let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "cannot read the TPE baseline at {} ({e}); regenerate with \
             ATUNE_BENCH_BLESS=1 cargo test -p atune_bench --test regression",
            path.display()
        )
    });
    let baseline: BTreeMap<String, Vec<f64>> = serde_json::from_str(&raw).unwrap();

    for (key, problem, build) in baseline_cases() {
        let expected = baseline
            .get(&key)
            .unwrap_or_else(|| panic!("baseline is missing case `{key}`; re-bless"));
        let curve = atune_bench::optimize(&*build(), &problem, 0, BUDGET).unwrap();
        let actual = curve.values();
        assert_eq!(
            actual.len(),
            expected.len(),
            "baseline `{key}` has {} points, computed {}",
            expected.len(),
            actual.len()
        );
        for (trial, (&got, &want)) in actual.iter().zip(expected).enumerate() {
            // No-worse-than-baseline within tolerance. `got` is minimizing, so a
            // regression is `got` rising above `want`.
            let ceiling = want + BASELINE_REL * want.abs() + BASELINE_ABS;
            assert!(
                got <= ceiling,
                "TPE regressed on `{key}` at trial {}: best {got:.6e} > baseline {want:.6e} \
                 (+{:.0}%+{BASELINE_ABS:.0e}); if this is an intentional change, re-bless",
                trial + 1,
                BASELINE_REL * 100.0
            );
        }
    }
}

/// The switch that rewrites this file's golden: set it to `1`.
const BENCH_BLESS: &str = "ATUNE_BENCH_BLESS";

/// Whether [`BENCH_BLESS`] asks this run to rewrite the golden.
///
/// Any value but `1` fails, and so does blessing under CI: a leaked or
/// mistyped variable must not turn a golden gate into a pass that compares
/// nothing.
fn bless_requested() -> bool {
    let Some(value) = std::env::var_os(BENCH_BLESS) else {
        return false;
    };
    assert!(
        value == "1",
        "{BENCH_BLESS} must be unset or 1, not {}",
        value.display()
    );
    assert!(
        std::env::var_os("CI").is_none(),
        "{BENCH_BLESS}=1 rewrites a committed golden; CI compares and never blesses"
    );
    true
}
