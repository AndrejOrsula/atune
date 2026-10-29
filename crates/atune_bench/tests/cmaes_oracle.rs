//! The CMA-ES oracle: prove [`Cmaes`](atune::cmaes::Cmaes) is the
//! continuous specialist it claims to be, and prove it **where the covariance is
//! what does the work**.
//!
//! Beating uniform random search on a smooth bowl is table stakes — TPE already
//! clears that bar, and a CMA-ES that only cleared it would be unfalsifiable.
//! CMA-ES's distinguishing claim is narrower:
//!
//! > it adapts a **full** covariance, so it solves a problem that is
//! > ill-conditioned *and rotated off the coordinate frame* — the case an
//! > axis-aligned searcher (uniform random, Sobol, or a TPE whose densities are
//! > per-dimension) has no representation for.
//!
//! The searchers are the samplers' earlier defaults (univariate TPE, sorted-name
//! Sobol, CMA-ES without Optuna initialization; see
//! [`Searcher`](atune_bench::cmaes_bench::Searcher)): the table below was
//! measured on them, and the default TPE is multivariate, so it is not the
//! per-dimension searcher the rotation argument needs.
//!
//! # The headline, in one line
//!
//! Take one 8-D ellipsoid with condition number `1e4`. Leave it axis-aligned and
//! **TPE beats CMA-ES on 57 of 64 seeds**. Rotate it — same spectrum, same
//! difficulty, same budget, only the frame changes — and **CMA-ES beats TPE on 54
//! of 64**. Nothing about either searcher moved; the rotation did. That flip is
//! the covariance earning its keep, and it is asserted from both sides
//! ([`cmaes_beats_tpe_on_a_rotated_ill_conditioned_ellipsoid`] takes the lower
//! bound on the rotated fixture, [`tpe_wins_when_the_same_ellipsoid_is_axis_aligned`]
//! the upper bound on the aligned one).
//!
//! # How the claims are stated: win-rates, never per-seed universals
//!
//! A stochastic searcher does not beat another on every seed, and an oracle
//! that says it does is a fixture pinned to the seeds it was written against
//! (`docs/project/contributing.md#numerical-validation`). Every quality claim below is a **win-rate**
//! over [`SEEDS`] ([`assert_win_rate`]) or an **aggregate** (mean / median),
//! never a per-seed universal. Structural properties (the condition number, the
//! orthogonality of the rotation, the location of the optimum, determinism)
//! stay hard assertions, because those really are universal.
//!
//! Stating a claim as a rate is necessary but not sufficient: the **threshold**
//! has to be a true statement about the population too. A review found one that
//! was not — [`ABLATION_RATE`] shipped at `0.70` against a population rate of
//! ~`0.71`, so the gate sat *on* the value it tested and a 196-seed
//! sweep turned it red. Thresholds are therefore taken from the worst rate any
//! **prefix** `0..n` of a wide sweep shows (widening [`SEEDS`] is exactly taking
//! a longer prefix), not from the sweep's endpoint. The wide sweeps behind the
//! current numbers are 64 seeds for every row below and **512** for the ablation
//! row; the worst-prefix figures are recorded on the constants and on the tests
//! that use them.
//!
//! # Everything measured, including where CMA-ES loses
//!
//! | Fixture | Claim | seeds `0..32` (the gate) | seeds `0..64` (the sweep) |
//! |---|---|---|---|
//! | sphere 5-D, 200 trials | CMA-ES > random | **32/32** (`1.000`), ≥10× on 32/32 | **64/64**, ≥10× on 64/64; means `0.0331` vs `5.4328` (**164×**) |
//! | | CMA-ES > TPE | 28/32 (`0.875`) | 60/64 (`0.938`); means `0.0331` vs `0.3170` (9.6×) |
//! | Rosenbrock 4-D, 200 trials | CMA-ES > random | **32/32**, ≥10× on 29/32 (`0.906`) | **64/64**, ≥10× on 59/64 (`0.922`); means `3.35` vs `255.2` (**76×**) |
//! | | CMA-ES vs TPE | 18/32 (`0.562`) | 37/64 (`0.578`); means `3.35` vs `13.75` (4.1×). Per-seed a coin flip — the medians nearly tie (`2.98` / `3.35`) and CMA-ES wins the *aggregate* on TPE's bad tail |
//! | Rastrigin 4-D, 200 trials | CMA-ES > random | 31/32 (`0.969`), ≥1.5× on 24/32 | 61/64 (`0.953`), ≥1.5× on 47/64; means `10.03` vs `22.24` (2.2×) |
//! | | **TPE > CMA-ES** | 24/32 (`0.750`) | **45/64** (`0.703`); means `7.08` vs `10.03`. Recorded, not hidden: on a lattice of local minima the density model beats a local-ish ES at the default population size |
//! | **rotated ellipsoid 8-D, cond `1e4`, 300 trials** | CMA-ES > random | **32/32**, ≥1.5× on 32/32 | **64/64**, ≥1.5× on 63/64; means `312` vs `3362` (**10.8×**) |
//! | | CMA-ES > Sobol | 32/32 | 64/64; means `312` vs `4395` (14.1×) |
//! | | **CMA-ES > TPE** | **28/32** (`0.875`) | **54/64** (`0.844`), ≥1.5× on 50/64; means `312` vs `832` (**2.7×**), medians `216` vs `723` (3.3×) |
//! | | CMA-ES > isotropic ablation | 27/32 (`0.844`) | 52/64 (`0.812`); means `312` vs `610` (2.0×). **Also swept to 512**: 365/512 (`0.713`), worst prefix `0.682`, means `357` vs `595` (1.66×) — see [`ABLATION_RATE`] |
//! | | isotropic ablation vs TPE | 15/32 (`0.469`) | 33/64 (`0.516`); mean ratio only `1.36` — **below both headline bars** (512 seeds: `0.617`, worst-case prefix `0.652`; mean ratio `1.46`, worst case `1.53` — still below both) |
//! | **same ellipsoid, axis-aligned** | **TPE > CMA-ES** | **30/32** (`0.938`) | **57/64** (`0.891`); means `91.6` vs `294.2` (3.2×) |
//! | | CMA-ES > random | 32/32 | 64/64; means `294` vs `3618` (12.3×) |
//! | | CMA-ES > isotropic ablation | 21/32 (`0.656`) | 44/64 (`0.688`) |
//! | covariance shape after 30 generations | flat/steep Rayleigh ratio | — | min `1.98`, median `3.10`, max `8.45` over 64 seeds; **0** covariance resets |
//!
//! Read the table as a whole and the honest picture is: **TPE is the better
//! general-purpose sampler on cheap, low-dimensional, separable synthetic
//! surfaces** (it wins Rastrigin outright and the axis-aligned ellipsoid
//! decisively, and ties Rosenbrock per-seed). CMA-ES owns the smooth bowl and —
//! the case it exists for — the **rotated ill-conditioned** case, which is the
//! shape a real continuous hyperparameter landscape has when its dimensions
//! interact.
//!
//! # Determinism
//!
//! Every run is single-worker with a fixed study seed, a `ManualClock` and a pure
//! objective, so a whole run is reproducible
//! ([`the_same_seed_reproduces_the_whole_run`]). CMA-ES is stateful and
//! history-dependent, so that is single-worker determinism plus replayability,
//! never trial-number-indexed determinism (`docs/concepts/determinism.md`). The
//! headline claims are rates and margins, not exact goldens, so a last-ULP wobble
//! cannot flake the gate.
//!
//! # Re-measuring
//!
//! The 64-seed numbers above came from this file's fixtures driven over
//! `0..64`; the committed gates run `0..32` to stay inside the benchmark
//! runtime budget. To reproduce a row, widen [`SEEDS`] and re-run. The
//! 512-seed ablation numbers and every "worst prefix" figure come from the same
//! fixtures driven over `0..512` in `--release` (about four minutes); the
//! worst-prefix statistic is `min over n ≥ 32 of rate(0..n)`, which is what
//! "widening [`SEEDS`] cannot flip this gate" has to mean.

#![expect(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    reason = "an integration test may unwrap and casts tiny counts"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact constants"
)]

use atune_bench::cmaes_bench::{CONDITION, Landscape, RunReport, Searcher};

mod support;

/// The seeds every quality claim is checked over.
///
/// A margin that holds for one seed is not a result, and neither is one that
/// holds for eight (`docs/project/contributing.md#numerical-validation`). Thresholds come from a
/// 64-seed sweep; the gate runs half of it.
const SEEDS: std::ops::Range<u64> = 0..32;

/// The dimension of the ill-conditioned fixtures.
///
/// Eight is enough for the rotation to matter (`d(d−1)/2 = 28` mixed axis pairs)
/// and small enough that CMA-ES's `O(d²)` covariance adapts inside
/// [`ELLIPSOID_BUDGET`] trials — `λ = 10` at this dimension, so the budget buys 30
/// generations.
const DIM: usize = 8;

/// The matched trial budget on the ill-conditioned fixtures.
const ELLIPSOID_BUDGET: u64 = 300;

/// The matched trial budget on the classic smooth/multimodal fixtures.
const SMOOTH_BUDGET: u64 = 200;

/// The floor the headline win-rate against TPE must clear.
///
/// Measured `0.875` over `0..32`, `0.844` over `0..64` and `0.797` over `0..512`,
/// with `0.783` the worst rate any prefix `0..n ≥ 32` of that sweep shows; the
/// gate is `0.72`, so the claim keeps real headroom on all three. It is a named
/// constant because [`the_covariance_free_ablation_fails_the_headline_bar`]
/// asserts the ablation lands **below** it — that is what "the sentinel catches
/// the breakage" means concretely, rather than being a claim about a different
/// test.
const HEADLINE_RATE: f64 = 0.72;

/// The floor the headline mean-ratio against TPE must clear (measured `3.10` /
/// `2.66` / `2.43`, worst prefix `2.40`; the ablation reaches only `1.36` /
/// `1.46`, worst-case prefix `1.53`).
const HEADLINE_MEAN_RATIO: f64 = 1.8;

/// The floor the win-rate against the covariance-free ablation must clear.
///
/// This one was measured **wrong** and shipped at `0.70`, which is where a
/// review caught it: the rate is not the `0.844` of the gate's own 32 seeds but
/// roughly `0.71` in the population, so the floor sat *on* the value it was
/// testing. A wider sweep of the same fixture (`0..512`, the numbers in the
/// table above) reads `0.844` over `0..32`, `0.812` over `0..64`, `0.713` over
/// `0..512`, and — the statistic that actually matters, since widening [`SEEDS`]
/// means taking a longer prefix — **`0.682` as the worst rate any prefix
/// `0..n ≥ 32` shows** (at `n = 233`). `0.60` sits below all of them with room,
/// so widening the seed set can no longer flip this gate.
///
/// It is deliberately *below* [`HEADLINE_RATE`]: beating the ablation is a
/// weaker claim than beating TPE, because the ablation is itself a competent
/// step-size-adapting evolution strategy (it beats random search on `0.977` of
/// 512 seeds). The covariance buys a consistent but modest edge over it — mean
/// ratio `2.28` / `1.95` / `1.66` over the three sweeps — and the honest gate
/// says so rather than borrowing the headline's confidence.
const ABLATION_RATE: f64 = 0.60;

// ================================================================ small statistics

/// Asserts that `wins` out of `n` seeds is at least `min_rate`.
///
/// Stated as a *rate* and not a count so that widening the seed set cannot flip a
/// gate on its own.
fn assert_win_rate(wins: usize, n: usize, min_rate: f64, claim: &str) {
    let rate = wins as f64 / n as f64;
    assert!(
        rate >= min_rate,
        "{claim}: won {wins}/{n} = {rate:.3}, below the measured floor {min_rate:.2}"
    );
}

/// The number of seeds on which `a` is at least `factor` times better than `b`
/// (`a·factor ≤ b`, both being values to minimize).
///
/// `factor = 1.0` is a plain win; `1.5` is a clear one; `10.0` is an order of
/// magnitude. At `factor = 1.0` the comparison admits an exact tie, which two
/// stochastic searchers on a continuous objective never produce — and using the
/// one predicate everywhere is what lets
/// [`the_covariance_free_ablation_fails_the_headline_bar`] compare its number
/// against the headline's on equal terms.
fn wins(a: &[f64], b: &[f64], factor: f64) -> usize {
    a.iter().zip(b).filter(|(x, y)| **x * factor <= **y).count()
}

/// [`wins`] as a fraction of the seed set.
fn rate(a: &[f64], b: &[f64], factor: f64) -> f64 {
    wins(a, b, factor) as f64 / a.len() as f64
}

/// The best value each searcher reached, one entry per seed of [`SEEDS`].
fn bests(searcher: Searcher, landscape: &Landscape, budget: u64) -> Vec<f64> {
    SEEDS
        .map(|seed| {
            atune_bench::cmaes_bench::run(searcher, landscape, budget, seed)
                .unwrap()
                .best
        })
        .collect()
}

/// The number of seeds in [`SEEDS`].
fn seed_count() -> usize {
    SEEDS.count()
}

/// Asserts `a` beats `b` at least `min_rate` of the time, and reports the
/// aggregate either way.
fn assert_beats(a: &[f64], b: &[f64], min_rate: f64, claim: &str) {
    assert_win_rate(wins(a, b, 1.0), a.len(), min_rate, claim);
}

// ================================================ 1. the classic continuous problems

/// **The baseline claim.** On a smooth 5-D bowl CMA-ES beats uniform random
/// search at a matched trial budget — on every measured seed, and by two orders
/// of magnitude on the aggregate.
///
/// Measured over 64 seeds: 64/64 outright, 64/64 by ≥10×, means `0.0331` against
/// `5.4328`. The honest counterpart is recorded here too: CMA-ES also beats TPE
/// on this surface (60/64), which is *not* true of every surface below.
#[test]
fn cmaes_beats_random_search_on_a_smooth_bowl() {
    let landscape = Landscape::try_new_with_sphere(5).unwrap();
    let cmaes = bests(Searcher::Cmaes, &landscape, SMOOTH_BUDGET);
    let random = bests(Searcher::Random, &landscape, SMOOTH_BUDGET);
    let tpe = bests(Searcher::Tpe, &landscape, SMOOTH_BUDGET);

    assert_beats(
        &cmaes,
        &random,
        0.95,
        "CMA-ES must beat random search on the sphere",
    );
    assert_win_rate(
        wins(&cmaes, &random, 10.0),
        seed_count(),
        0.90,
        "…and by an order of magnitude on nearly every seed",
    );
    assert!(
        support::mean(&cmaes) * 20.0 <= support::mean(&random),
        "sphere means: cmaes {:.4e} vs random {:.4e}",
        support::mean(&cmaes),
        support::mean(&random)
    );

    // The smooth bowl is also the surface where CMA-ES outruns the strong
    // learning baseline; asserted so that a regression there is visible.
    assert_beats(
        &cmaes,
        &tpe,
        0.75,
        "CMA-ES must also beat TPE on the smooth bowl",
    );
}

/// The same claim on **Rosenbrock**: a narrow curved valley whose descent
/// direction keeps turning, so progress needs a search distribution that tracks
/// it.
///
/// Measured over 64 seeds: CMA-ES beats random on 64/64 (59/64 by ≥10×), means
/// `3.35` against `255.2`. Against TPE the per-seed contest is a **coin flip**
/// (37/64, medians `2.98` / `3.35`) while the aggregate is a clear CMA-ES win
/// (means `3.35` / `13.75`) — TPE occasionally lands in a bad region and stays
/// there. Both halves are asserted in the direction the data supports: a floor on
/// the mean ratio, and only a *competitiveness* floor on the rate.
#[test]
fn cmaes_beats_random_search_on_rosenbrock() {
    let landscape = Landscape::try_new_with_rosenbrock(4).unwrap();
    let cmaes = bests(Searcher::Cmaes, &landscape, SMOOTH_BUDGET);
    let random = bests(Searcher::Random, &landscape, SMOOTH_BUDGET);
    let tpe = bests(Searcher::Tpe, &landscape, SMOOTH_BUDGET);

    assert_beats(
        &cmaes,
        &random,
        0.95,
        "CMA-ES must beat random search on Rosenbrock",
    );
    assert_win_rate(
        wins(&cmaes, &random, 10.0),
        seed_count(),
        0.80,
        "…and by an order of magnitude on most seeds",
    );
    assert!(
        support::mean(&cmaes) * 20.0 <= support::mean(&random),
        "rosenbrock means: cmaes {:.4e} vs random {:.4e}",
        support::mean(&cmaes),
        support::mean(&random)
    );

    // Against TPE: the aggregate is a real win, the per-seed contest is not.
    assert!(
        support::mean(&cmaes) * 1.5 <= support::mean(&tpe),
        "rosenbrock means: cmaes {:.4e} vs tpe {:.4e}",
        support::mean(&cmaes),
        support::mean(&tpe)
    );
    assert_beats(
        &cmaes,
        &tpe,
        0.40,
        "CMA-ES must stay competitive with TPE per-seed on Rosenbrock",
    );
}

/// The same claim on **Rastrigin** — and the first place CMA-ES loses.
///
/// It still beats random (61/64, means `10.03` against `22.24`), but a lattice of
/// local minima is exactly what a density model is good at and what a local-ish
/// ES at the default population size is not: **TPE beats CMA-ES on 45/64 seeds**.
/// Asserted in that direction on purpose — an oracle that only ever asserts its
/// subject winning is a fixture, not an oracle. (The textbook fix is a restart
/// strategy, IPOP/BIPOP; the sampler deliberately ships neither, so the honest
/// result is this one.)
#[test]
fn cmaes_beats_random_search_on_rastrigin_but_loses_to_tpe() {
    let landscape = Landscape::try_new_with_rastrigin(4).unwrap();
    let cmaes = bests(Searcher::Cmaes, &landscape, SMOOTH_BUDGET);
    let random = bests(Searcher::Random, &landscape, SMOOTH_BUDGET);
    let tpe = bests(Searcher::Tpe, &landscape, SMOOTH_BUDGET);

    assert_beats(
        &cmaes,
        &random,
        0.85,
        "CMA-ES must beat random search on Rastrigin",
    );
    assert_win_rate(
        wins(&cmaes, &random, 1.5),
        seed_count(),
        0.60,
        "…and clearly (≥1.5×) on most seeds",
    );
    assert!(
        support::mean(&cmaes) * 1.6 <= support::mean(&random),
        "rastrigin means: cmaes {:.4e} vs random {:.4e}",
        support::mean(&cmaes),
        support::mean(&random)
    );

    // The honest half, asserted so it cannot quietly be dropped from the story.
    assert_beats(
        &tpe,
        &cmaes,
        0.55,
        "on Rastrigin TPE is the stronger searcher and this oracle says so",
    );
}

// ==================================== 2. the distinguishing test: rotated + ill-conditioned

/// The rotated ill-conditioned ellipsoid against **uniform random search**: the
/// easy half of the headline, and the one that is universal.
///
/// Measured over 64 seeds: 64/64 outright and 63/64 by ≥1.5×, means `312` against
/// `3362` (10.8×). Sobol — space-filling, but just as axis-aligned — is beaten
/// 64/64 too (means `312` / `4395`), which rules out "CMA-ES only wins because
/// random search wastes draws". (Sobol is in fact *worse* than random here: an
/// evenly spread net over an 8-D box is no help when the good region is a thin
/// rotated sliver.)
#[test]
fn cmaes_beats_random_search_on_a_rotated_ill_conditioned_ellipsoid() {
    let landscape = Landscape::try_new_with_rotated_ellipsoid(DIM, CONDITION).unwrap();
    let cmaes = bests(Searcher::Cmaes, &landscape, ELLIPSOID_BUDGET);
    let random = bests(Searcher::Random, &landscape, ELLIPSOID_BUDGET);
    let sobol = bests(Searcher::Sobol, &landscape, ELLIPSOID_BUDGET);

    assert_beats(
        &cmaes,
        &random,
        0.95,
        "CMA-ES must beat random search on the rotated ellipsoid",
    );
    assert_win_rate(
        wins(&cmaes, &random, 1.5),
        seed_count(),
        0.90,
        "…and clearly (≥1.5×)",
    );
    assert!(
        support::mean(&cmaes) * 5.0 <= support::mean(&random),
        "rotated ellipsoid means: cmaes {:.4e} vs random {:.4e}",
        support::mean(&cmaes),
        support::mean(&random)
    );
    assert_beats(
        &cmaes,
        &sobol,
        0.95,
        "…and the low-discrepancy sequence too — coverage is not the answer here",
    );
}

/// **THE HEADLINE.** On an 8-D ellipsoid with condition number `1e4` whose axes
/// are rotated off the coordinate frame, CMA-ES beats **TPE** — the strongest
/// axis-aligned searcher `atune` ships — at a matched trial budget.
///
/// This is the covariance earning its keep. TPE models each dimension with its
/// own 1-D density; on a rotated valley there is no coordinate along which the
/// good region is an interval, so per-dimension densities cannot describe it.
/// CMA-ES's off-diagonal terms can, and
/// [`the_covariance_learns_the_landscapes_geometry`] shows they actually do.
///
/// Measured: **28/32** (`0.875`) over the gate's seeds and **54/64** (`0.844`)
/// over the wide sweep, ≥1.5× on 27/32 and 50/64, means `312` against `832`
/// (2.7×). The gates are [`HEADLINE_RATE`] and [`HEADLINE_MEAN_RATIO`], and
/// [`the_covariance_free_ablation_fails_the_headline_bar`] verifies that a CMA-ES
/// with the covariance update deleted falls **below both of them** — so this test
/// is known to be capable of going red, not merely asserted to be.
#[test]
fn cmaes_beats_tpe_on_a_rotated_ill_conditioned_ellipsoid() {
    let landscape = Landscape::try_new_with_rotated_ellipsoid(DIM, CONDITION).unwrap();
    assert_eq!(landscape.condition(), CONDITION);
    assert!(landscape.rotation().is_some());
    // What the contest is *about*, asserted rather than left to the prose: one
    // searcher can represent a correlation between two parameters and the other
    // cannot.
    assert!(Searcher::Tpe.models_dimensions_independently());
    assert!(!Searcher::Cmaes.models_dimensions_independently());

    let cmaes = bests(Searcher::Cmaes, &landscape, ELLIPSOID_BUDGET);
    let tpe = bests(Searcher::Tpe, &landscape, ELLIPSOID_BUDGET);

    assert_beats(
        &cmaes,
        &tpe,
        HEADLINE_RATE,
        "CMA-ES must beat TPE when the ill-conditioned valley is rotated off the axes",
    );
    assert_win_rate(
        wins(&cmaes, &tpe, 1.5),
        seed_count(),
        0.55,
        "…and clearly (≥1.5×) on most seeds",
    );
    assert!(
        support::mean(&cmaes) * HEADLINE_MEAN_RATIO <= support::mean(&tpe),
        "rotated ellipsoid means: cmaes {:.4e} vs tpe {:.4e} (ratio {:.2}, floor {HEADLINE_MEAN_RATIO})",
        support::mean(&cmaes),
        support::mean(&tpe),
        support::mean(&tpe) / support::mean(&cmaes)
    );
    assert!(
        support::median(&cmaes) * 1.5 <= support::median(&tpe),
        "…and the medians: {:.4e} vs {:.4e}",
        support::median(&cmaes),
        support::median(&tpe)
    );
}

/// **The other side of the headline, and an honest TPE win.** Take the *same*
/// ellipsoid — same condition number, same dimension, same budget — and leave it
/// axis-aligned: TPE beats CMA-ES on **57 of 64** seeds (30/32 here), by 3.2× on
/// the mean.
///
/// Nothing about either searcher changed between this test and
/// [`cmaes_beats_tpe_on_a_rotated_ill_conditioned_ellipsoid`]; only the *frame*
/// did. That is what makes the headline a statement about covariance adaptation
/// rather than about ill-conditioning in general — an ill-conditioned but
/// **separable** problem is solvable coordinate by coordinate, and a
/// per-dimension density model does it better than CMA-ES at this budget.
///
/// The upper bound asserted here (`CMA-ES beats TPE on at most 35 %` of the
/// aligned fixture's seeds, measured `0.062` / `0.109`) is deliberately the
/// mirror of the headline's lower bound: together they say the win **flips** with
/// the rotation. For the record, CMA-ES is not *bad* on the aligned fixture — it
/// still beats random search 64/64 there, means `294` against `3618`.
#[test]
fn tpe_wins_when_the_same_ellipsoid_is_axis_aligned() {
    let landscape = Landscape::try_new_with_ellipsoid(DIM, CONDITION).unwrap();
    assert_eq!(landscape.condition(), CONDITION);
    assert!(landscape.rotation().is_none());

    let cmaes = bests(Searcher::Cmaes, &landscape, ELLIPSOID_BUDGET);
    let tpe = bests(Searcher::Tpe, &landscape, ELLIPSOID_BUDGET);

    assert_beats(
        &tpe,
        &cmaes,
        0.80,
        "on the axis-aligned ellipsoid TPE is the stronger searcher",
    );
    let cmaes_rate = rate(&cmaes, &tpe, 1.0);
    assert!(
        cmaes_rate <= 0.35,
        "the rotation must be what flips the result: CMA-ES already beats TPE on \
         {cmaes_rate:.3} of the axis-aligned fixture's seeds, so the rotated result \
         would not be evidence about the frame"
    );
    assert!(
        support::mean(&tpe) * 1.5 <= support::mean(&cmaes),
        "axis-aligned means: tpe {:.4e} vs cmaes {:.4e}",
        support::mean(&tpe),
        support::mean(&cmaes)
    );
}

// ============================================================ 3. the regression sentinel

/// **Sentinel, part 1.** Delete the covariance update — hold `C ≡ I`, keep the
/// population, the weights, the mean update, the cumulative step-size adaptation
/// and *the identical RNG stream*
/// ([`IsotropicEs`](atune_bench::isotropic_es::IsotropicEs)) — and the
/// ill-conditioned margin degrades: real CMA-ES beats the ablation on 27/32 seeds
/// here, 52/64 on the 64-seed sweep and **365/512 (`0.713`)** on a 512-seed one,
/// means `312` / `610` at 64 seeds and `357` / `595` at 512.
///
/// The floor is [`ABLATION_RATE`], and it is the one number in this file a
/// review found to be dishonest — see that constant for the full sweep and why
/// `0.70` was the wrong side of the measurement.
///
/// The comparison is **paired**: for a given `(study seed, trial number)` both
/// samplers draw the same `z ~ N(0, I)`, so the only moving part is `B·D`.
///
/// And the honest half, in the shape the DEHB sentinel established: the ablation
/// **still crushes random search** (64/64, 5.5× on the mean). Most of the margin
/// over uniform random is the evolution strategy itself — a moving mean and an
/// adaptive step size; the covariance is what buys the remaining ~2× and, in
/// part 2, the win over the strong axis-aligned baseline. Anyone who later reads
/// the headline as "the covariance is the whole story" is contradicted here.
#[test]
fn the_covariance_update_earns_the_ill_conditioned_margin() {
    let landscape = Landscape::try_new_with_rotated_ellipsoid(DIM, CONDITION).unwrap();
    let cmaes = bests(Searcher::Cmaes, &landscape, ELLIPSOID_BUDGET);
    let isotropic = bests(Searcher::IsotropicEs, &landscape, ELLIPSOID_BUDGET);
    let random = bests(Searcher::Random, &landscape, ELLIPSOID_BUDGET);

    assert_beats(
        &cmaes,
        &isotropic,
        ABLATION_RATE,
        "the full covariance must beat the C = I ablation on the rotated ellipsoid",
    );
    assert!(
        support::mean(&cmaes) * 1.5 <= support::mean(&isotropic),
        "rotated ellipsoid means: cmaes {:.4e} vs isotropic {:.4e} (ratio {:.2}; measured \
         2.28 over 0..32, 1.95 over 0..64, 1.66 over 0..512, worst prefix 1.63)",
        support::mean(&cmaes),
        support::mean(&isotropic),
        support::mean(&isotropic) / support::mean(&cmaes)
    );

    assert_beats(
        &isotropic,
        &random,
        0.95,
        "…and the honest half: the step-size-adapting ES alone still beats random",
    );
}

/// **Sentinel, part 2 — the one that proves the headline can fail.**
///
/// Swap CMA-ES for the covariance-free ablation and re-run the headline
/// comparison against TPE on the *same* fixture: the ablation clears neither bar.
/// Measured `15/32` (`0.469`), `33/64` (`0.516`) and `316/512` (`0.617`) against
/// the [`HEADLINE_RATE`] gate of `0.72`, with a mean ratio of `1.36` / `1.36` /
/// `1.46` against the [`HEADLINE_MEAN_RATIO`] gate of `1.8`. Because this test
/// asserts an **upper** bound, the honest statistic is the *largest* value any
/// prefix of the 512-seed sweep shows: `0.652` for the rate and `1.53` for the
/// mean ratio — both still comfortably under their gates, so the sentinel cannot
/// silently become vacuous as the seed set widens either.
///
/// So [`cmaes_beats_tpe_on_a_rotated_ill_conditioned_ellipsoid`] is not a claim
/// that any reasonable evolution strategy would pass: a CMA-ES whose covariance
/// update broke would turn it red on both of its bars. That is what makes the
/// headline an oracle rather than a description.
///
/// **Verified by doing it, not assumed.** Pointing
/// [`Searcher::Cmaes`](atune_bench::cmaes_bench::Searcher::Cmaes) at the ablation
/// and running this whole file turns **3 of the 11 tests red**, the headline
/// among them, with exactly the failure this test predicts:
///
/// ```text
/// CMA-ES must beat TPE when the ill-conditioned valley is rotated off the axes:
/// won 15/32 = 0.469, below the measured floor 0.72
/// ```
///
/// The other two reds are [`the_covariance_update_earns_the_ill_conditioned_margin`]
/// (which then compares the ablation with itself) and
/// [`the_same_seed_reproduces_the_whole_run`] (whose second driver, `run_cmaes`,
/// still builds the real sampler, so the two disagree). Everything else stays
/// green — including all three classic problems and the axis-aligned contrast,
/// which is the honest reading: **only the rotated fixture separates a full
/// covariance from an isotropic one**, and it is the only test that would catch a
/// covariance regression on quality alone.
#[test]
fn the_covariance_free_ablation_fails_the_headline_bar() {
    let landscape = Landscape::try_new_with_rotated_ellipsoid(DIM, CONDITION).unwrap();
    let isotropic = bests(Searcher::IsotropicEs, &landscape, ELLIPSOID_BUDGET);
    let tpe = bests(Searcher::Tpe, &landscape, ELLIPSOID_BUDGET);

    let ablation_rate = rate(&isotropic, &tpe, 1.0);
    assert!(
        ablation_rate < HEADLINE_RATE,
        "the sentinel must fail the headline win-rate bar, but the C = I ablation \
         beat TPE on {ablation_rate:.3} of seeds against the {HEADLINE_RATE:.2} gate — \
         the headline would then pass with a dead covariance update"
    );
    let ablation_ratio = support::mean(&tpe) / support::mean(&isotropic);
    assert!(
        ablation_ratio < HEADLINE_MEAN_RATIO,
        "…and the mean-ratio bar: the ablation reached {ablation_ratio:.2} against the \
         {HEADLINE_MEAN_RATIO:.2} gate"
    );
}

/// **The mechanism, not just the score.** After the budget, CMA-ES's covariance
/// carries markedly more variance along the ellipsoid's *flattest* axis than
/// along its *stiffest* one — in the rotated fixture that direction is a row of
/// `R`, not a coordinate, so an axis-aligned model could not represent it at all.
///
/// The Rayleigh quotient `uᵀCu/uᵀu` reads `1` for `C = I` whatever `u` is, so the
/// flat/steep ratio is exactly "how much more anisotropic than the initial
/// identity". Measured over 64 seeds on the rotated fixture: min `1.98`, median
/// `3.10`, max `8.45` (aligned: `1.99` / `3.05` / `6.40`), and **zero**
/// covariance resets on either — the degeneracy recovery documented on the
/// sampler never fires on a healthy search.
///
/// This is what turns "CMA-ES scored better" into "CMA-ES stretched its search
/// distribution along the landscape's flat axis", which is the claim the headline
/// actually rests on.
#[test]
fn the_covariance_learns_the_landscapes_geometry() {
    for landscape in [
        Landscape::try_new_with_rotated_ellipsoid(DIM, CONDITION).unwrap(),
        Landscape::try_new_with_ellipsoid(DIM, CONDITION).unwrap(),
    ] {
        let flat = landscape.flat_direction().unwrap();
        let steep = landscape.steep_direction().unwrap();
        let mut ratios = Vec::new();
        let mut anisotropic = 0_usize;
        // Half the seed set: this is a structural property, not a contest, and a
        // covariance run costs the same as any other.
        for seed in 0..16u64 {
            let (_, cmaes) =
                atune_bench::cmaes_bench::run_cmaes(&landscape, ELLIPSOID_BUDGET, seed).unwrap();
            assert_eq!(
                cmaes.covariance_resets().unwrap(),
                0,
                "{}: a healthy search must never need the degeneracy reset",
                landscape.name()
            );
            let covariance = cmaes
                .covariance()
                .unwrap()
                .expect("a completed CMA-ES run has covariance state");
            let ratio = atune_bench::cmaes_bench::rayleigh(&covariance, &flat)
                / atune_bench::cmaes_bench::rayleigh(&covariance, &steep);
            anisotropic += usize::from(ratio >= 1.5);
            ratios.push(ratio);
        }
        assert_win_rate(
            anisotropic,
            ratios.len(),
            0.95,
            &format!(
                "{}: the covariance must stretch along the flat axis",
                landscape.name()
            ),
        );
        assert!(
            support::median(&ratios) >= 2.0,
            "{}: median flat/steep variance ratio {:.2} is too close to isotropic",
            landscape.name(),
            support::median(&ratios)
        );
    }
}

// ============================================================== 4. the fixtures

/// The fixtures are what the headline says they are — a check that no future edit
/// can quietly make the distinguishing problem easy.
#[test]
fn the_fixtures_are_ill_conditioned_rotated_and_off_centre() {
    let rotated = Landscape::try_new_with_rotated_ellipsoid(DIM, CONDITION).unwrap();
    let aligned = Landscape::try_new_with_ellipsoid(DIM, CONDITION).unwrap();
    let sphere = Landscape::try_new_with_sphere(DIM).unwrap();

    // 1. The conditioning is real, and the rotation does not change it (an
    //    orthogonal change of basis preserves the spectrum) — which is what makes
    //    the pair a controlled experiment on the *frame*.
    assert_eq!(rotated.condition(), 1e4);
    assert_eq!(aligned.condition(), rotated.condition());
    assert_eq!(sphere.condition(), 1.0);

    // 2. The rotation is orthogonal and genuinely mixes the axes: no row of R is
    //    close to a coordinate direction, so no coordinate is a descent direction.
    let r = rotated.rotation().unwrap();
    for i in 0..DIM {
        for j in 0..DIM {
            let dot: f64 = (0..DIM).map(|k| r[k * DIM + i] * r[k * DIM + j]).sum();
            assert!((dot - f64::from(u8::from(i == j))).abs() < 1e-12);
        }
        let largest = (0..DIM).map(|j| r[i * DIM + j].abs()).fold(0.0, f64::max);
        assert!(
            largest < 0.9,
            "row {i} of R has a {largest:.3} component — the fixture is partly separable"
        );
    }
    // The flat axis, which is where the covariance has to point, is a genuine
    // mixture rather than a coordinate.
    let flat = rotated.flat_direction().unwrap();
    let spread = flat.iter().filter(|c| c.abs() > 0.15).count();
    assert!(
        spread >= 3,
        "the flat direction must involve several coordinates, got {flat:?}"
    );

    // 3. The optimum is off the centre of the box — i.e. off CMA-ES's initial
    //    mean, which sits at 0.5 in every unit coordinate. A centred optimum would
    //    hand it the answer before the first generation.
    for landscape in [&rotated, &aligned, &sphere] {
        for (i, u) in landscape.optimum_in_unit_space().iter().enumerate() {
            assert!(
                (u - 0.5).abs() > 0.05,
                "{}: coordinate {i} of the optimum sits at unit {u}, on the initial mean",
                landscape.name()
            );
            assert!(
                (0.05..=0.95).contains(u),
                "{}: coordinate {i} of the optimum is at unit {u}, too close to a bound",
                landscape.name()
            );
        }
    }
}

// ============================================================== 5. determinism

/// Single-worker CMA-ES with a fixed seed reproduces its **whole** run: the same
/// evaluated points in the same order, the same best-so-far curve, the same
/// learned distribution. A different seed moves it.
///
/// This is the honest promise for a stateful, history-dependent sampler
/// (`docs/concepts/determinism.md`) — not trial-number-indexed determinism, which
/// CMA-ES cannot have and does not claim. The state seam's *resume* determinism is
/// a separate, sharper acceptance test and lives with the sampler
/// (`crates/atune/tests/cmaes_state_seam.rs`).
#[test]
fn the_same_seed_reproduces_the_whole_run() {
    let landscape = Landscape::try_new_with_rotated_ellipsoid(DIM, CONDITION).unwrap();

    let a: RunReport = atune_bench::cmaes_bench::run(Searcher::Cmaes, &landscape, 80, 4).unwrap();
    let b: RunReport = atune_bench::cmaes_bench::run(Searcher::Cmaes, &landscape, 80, 4).unwrap();
    assert_eq!(a, b, "same seed must reproduce the whole CMA-ES run");

    let c = atune_bench::cmaes_bench::run(Searcher::Cmaes, &landscape, 80, 5).unwrap();
    assert_ne!(a.curve, c.curve, "a different study seed must move the run");

    // The learned distribution is reproduced too, not only the trace it produced.
    let (report_a, cmaes_a) = atune_bench::cmaes_bench::run_cmaes(&landscape, 80, 4).unwrap();
    let (report_b, cmaes_b) = atune_bench::cmaes_bench::run_cmaes(&landscape, 80, 4).unwrap();
    assert_eq!(report_a, report_b);
    assert_eq!(report_a.points, a.points, "both drivers must agree");
    assert_eq!(
        cmaes_a.mean().unwrap().expect("mean initialized"),
        cmaes_b.mean().unwrap().expect("mean initialized")
    );
    assert_eq!(
        cmaes_a.sigma().unwrap().expect("sigma initialized"),
        cmaes_b.sigma().unwrap().expect("sigma initialized")
    );
    assert_eq!(
        cmaes_a
            .covariance()
            .unwrap()
            .expect("covariance initialized"),
        cmaes_b
            .covariance()
            .unwrap()
            .expect("covariance initialized")
    );
    assert_eq!(cmaes_a.generation().unwrap(), cmaes_b.generation().unwrap());
    assert!(
        cmaes_a.generation().unwrap() >= 6,
        "the pinned run must cover several generations, got {}",
        cmaes_a.generation().unwrap()
    );
    assert_eq!(
        cmaes_a.driven().unwrap().len(),
        DIM,
        "every declared dimension must be CMA-ES-driven on these fixtures"
    );
}
