//! The NSGA-II oracle: **a multi-objective sampler is judged on its front**,
//! not on a best value.
//!
//! Every other oracle in this crate compares one number — the best objective
//! reached. A multi-objective study has none:
//! [`StudyView::best`](atune_core::study::StudyView::best) answers `None` on
//! purpose, because a Pareto front has no total order. So this file compares
//! fronts, along the three axes the multi-objective literature keeps separate
//! because a front can be good on one and bad on another:
//!
//! | Axis | Metric | What a failure looks like |
//! |---|---|---|
//! | coverage | [`MoReport::hypervolume`] | the front dominates little objective space |
//! | convergence | [`MoReport::inverted_generational_distance`], [`MoReport::tail_convergence`] | the front is *near* nothing that is actually optimal |
//! | diversity | [`MoReport::spread`] | one good point, cloned — the failure crowding distance exists to prevent |
//!
//! # The claims, and the measured numbers behind every threshold
//!
//! Fixtures: [`MoProblem::try_new_with_zdt1`] and [`MoProblem::try_new_with_zdt2`] at `n = 3`,
//! [`MoProblem::try_new_with_dtlz2`] at `n = 5` (three objectives) and
//! [`MoProblem::try_new_with_constr_ex`]; population [`POPULATION`] = 16; budget
//! [`BUDGET`] = 480 trials (30 generations), [`DTLZ2_BUDGET`] = 384 for the
//! costlier three-objective fixture. Every number below was measured over
//! **256 seeds** in `--release`; the gate runs [`SEEDS`] = `0..32`, and each
//! threshold sits below the *worst rate any prefix `0..n ≥ 32` shows* over that
//! sweep, so widening the seed set cannot flip a gate.
//!
//! | Claim | ZDT1 | ZDT2 | CONSTR | DTLZ2 |
//! |---|---|---|---|---|
//! | hypervolume beats random | **0.973** (worst prefix 0.938) | **0.980** (0.965) | **0.926** (0.853) | 0.098 — *loses* |
//! | IGD beats random | **0.922** (0.906) | **0.953** (0.930) | **0.863** (0.765) | 0.000 — *loses* |
//! | last-quarter convergence beats random | **1.000** (1.000) | **1.000** (1.000) | **1.000** (1.000) | **0.879** (0.874) |
//! | front is larger than random's | **0.996** (0.993) | **0.992** (0.992) | **1.000** (1.000) | 0.961 (0.914) |
//! | spread beats the crowding-blind ablation | **0.750** (0.690) | — | **0.875** (0.839) | — |
//! | hypervolume beats the ablation | **0.855** (0.806) | — | **0.949** (0.929) | — |
//!
//! Median ratios, for the size of the margin rather than its frequency:
//! hypervolume `1.80×` (ZDT1) and `5.49×` (ZDT2) of random's; IGD `4.06×` and
//! `4.35×` *better* than random's; last-quarter distance to the true front
//! `33×`, `44×`, `45×` better on ZDT1/ZDT2/CONSTR and `1.29×` on DTLZ2.
//!
//! The **per-seed** distributions behind the per-seed assertions, over the same
//! 256 seeds (the seed-sweep rule applies to a floor exactly as it does to a
//! rate — a floor sitting on the population minimum is the same latent
//! failure):
//!
//! | Quantity | min | median | asserted |
//! |---|---|---|---|
//! | ZDT1 front size | **5** (seed 144) | 72 | `≥ 4` per seed, `≥ 8` on [`FRONT_SIZE_RATE`] of seeds |
//! | CONSTR front size | 60 | 124 | the same two |
//! | DTLZ2 spread | **0.854** (seed 41) | 1.000 | `≥ 0.80` per seed, `≥ 0.90` on [`DTLZ2_SPREAD_RATE`] of seeds |
//! | DTLZ2 hypervolume | 0.156 | 0.516 | `> 0` per seed |
//! | DTLZ2 front size | 78 | 125 | `>` [`POPULATION`] per seed |
//! | CONSTR infeasible dominators | **9** (seed 133) | 52 | `> 0` per seed |
//! | CONSTR whole-run feasible rate | 0.713 | 0.838 | — (it is what makes the feasible-front claim structural) |
//!
//! # The honest results, recorded rather than hidden
//!
//! 1. **On the three-objective DTLZ2 at a gate-sized budget, uniform random
//!    search wins the front indicators.** Its archive front's hypervolume is
//!    `1.60×` NSGA-II's (median) and its IGD `1.70×` better. The reason is
//!    visible in the two runs: a study's reported front is the non-dominated set
//!    of *every trial ever evaluated*, so a scattered sample's staircase covers a
//!    3-D objective surface better than a 16-member population that is still
//!    converging — and 24 generations is not enough for a population to spread
//!    over a *surface* (a 2-D manifold needs `O(k²)` members where a curve needs
//!    `O(k)`). What NSGA-II does win there, and wins on every fixture, is the
//!    metric that describes the **searcher** rather than the archive: the last
//!    quarter of its trials sits `1.29×` closer to the true front. This mirrors
//!    the DEHB oracle's finding that full-budget TPE beats DEHB on cheap
//!    synthetic surfaces: the unflattering result is recorded and the gate
//!    asserts the property that *is* robust.
//! 2. **The spread of an archive front does not separate NSGA-II from random
//!    search** (0.535 on ZDT1, 0.453 on ZDT2) — uniform random search is
//!    extremely *diverse*; what it is not is *converged*. Diversity therefore
//!    earns its gate against the ablation
//!    ([`the_crowding_blind_ablation_loses_the_diversity_margin`]), where it is
//!    the only moving part, and against an absolute floor. Reading a
//!    NSGA-II-beats-random claim into a spread number would have been the easy
//!    dishonest move.
//! 3. **The crowding-blind ablation converges *faster*** — its last-quarter
//!    distance beats NSGA-II's on 0.617 (ZDT1) / 0.871 (CONSTR) of seeds. That is
//!    what deleting a diversity mechanism buys: a population free to pile into
//!    one attractive corner gets there sooner. It still loses every *joint*
//!    indicator (hypervolume, IGD), which is the point.
//! 4. **A hypervolume margin is a claim about a reference point until it is
//!    checked against another one.** The headline is asserted under both the
//!    literature's tight box ([`MoProblem::reference`]) and a generous one
//!    ([`MoProblem::wide_reference`]) on the ZDT fixtures — `0.961` and `0.988`
//!    under the wide reference. On CONSTR the wide-reference rate is `0.695`,
//!    because a box that generous is dominated by the feasible region both
//!    searchers reach (medians 40.03 against 39.09, a 2 % difference against the
//!    tight box's clean separation); that is a property of the reference rather
//!    than of the samplers, so it is recorded and not asserted.
//! 5. **[`Tpe`](atune_core::sampler::Tpe) on a multi-objective study is
//!    byte-identical to uniform random search** — it models one scalar objective
//!    and its `single_direction` guard returns `None` for two, so it falls
//!    through to the independent uniform draw. Asserted rather than assumed
//!    ([`tpe_is_uniform_random_search_on_a_multi_objective_study`]).
//!
//! # Reproducing a row
//!
//! Widen [`SEEDS`] to `0..256` and re-run in `--release` (the whole sweep is
//! about 75 s). The "worst prefix" statistic is `min over n ≥ 32 of rate(0..n)`,
//! which is what "widening [`SEEDS`] cannot flip this gate" has to mean.

#![expect(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    reason = "an integration test may unwrap and casts tiny counts"
)]

use atune_bench::nsga2_bench::{MoProblem, MoReport, MoSearcher, POPULATION};

mod support;

/// The seeds every quality claim is checked over.
///
/// A margin that holds for one seed is not a result, and neither is one that
/// holds for eight (`docs/project/contributing.md#numerical-validation`). Thresholds come from a
/// 256-seed sweep; the gate runs an eighth of it.
const SEEDS: std::ops::Range<u64> = 0..32;

/// The matched trial budget on the two-objective fixtures.
///
/// 480 trials is 30 generations at [`POPULATION`] = 16. Measured: a population
/// needs roughly 30 generations to *arrive* on these problems (its mean `g`
/// falls from 5.8 to about 1.1 over 30 generations and is still 3.7 at 20), and
/// every margin here is a statement about a population that has arrived. Below
/// 20 generations NSGA-II is still a random search with extra steps, and the
/// oracle would be measuring the budget rather than the algorithm.
const BUDGET: u64 = 480;

/// The matched trial budget on the three-objective fixture (24 generations).
///
/// Lower than [`BUDGET`] purely for runtime: DTLZ2 is the most expensive
/// fixture here (five parameters, three objectives, and a hypervolume that
/// switches to the `O(N² log N)` dimension sweep). The claim it carries — the
/// last-quarter convergence rate — measures 0.879 at this budget over 256 seeds
/// (worst prefix 0.874), so the shorter budget costs almost nothing.
const DTLZ2_BUDGET: u64 = 384;

/// The dimension of the two ZDT fixtures.
///
/// The canonical ZDT1/ZDT2 use `n = 30`, which the literature solves with a
/// population of 100 over 250 generations — 25 000 evaluations, three orders of
/// magnitude past what a unit-test gate can spend. `n = 3` keeps the problem's
/// *shape* exactly (one position variable `x₀` spanning the front, a distance
/// term `g` that must be driven to 1, a front that is convex for ZDT1 and
/// concave for ZDT2) at a budget the gate can afford, and the oracle states the
/// instance it measured rather than implying the canonical one.
const ZDT_DIM: usize = 3;

/// The dimension of the DTLZ2 fixture (three distance variables).
const DTLZ2_DIM: usize = 5;

/// The floor the hypervolume win-rate against random search must clear.
///
/// Measured `0.973` (ZDT1), `0.980` (ZDT2) and `0.926` (CONSTR) over 256 seeds,
/// with worst prefixes `0.938` / `0.965` / `0.853` — `0.80` sits below all
/// three with room.
const HV_RATE: f64 = 0.80;

/// The floor the IGD win-rate against random search must clear.
///
/// Measured `0.922` / `0.953` / `0.863`, worst prefixes `0.906` / `0.930` /
/// `0.765`. Also carries DTLZ2's last-quarter convergence rate, measured
/// `0.879` (worst prefix `0.874`).
const IGD_RATE: f64 = 0.70;

/// The floor the last-quarter convergence win-rate against random search must
/// clear.
///
/// Measured `1.000` on all three two-objective fixtures (256/256, every prefix).
/// Stated as a rate rather than as "always" precisely because a quality claim
/// is a distribution (`docs/project/contributing.md#numerical-validation`): the two-objective
/// fixtures happen to be unanimous over the seeds measured, and this is the
/// threshold that stays honest if a wider sweep finds the seed that is not. It
/// also floors the front-size win rate, measured `0.996` / `0.992` / `1.000`
/// (worst prefixes `0.993` / `0.992` / `1.000`).
const TAIL_RATE: f64 = 0.85;

/// The floor the spread win-rate against the **crowding-blind ablation** must
/// clear.
///
/// Measured `0.750` on ZDT1 (worst prefix `0.690`) and `0.875` on CONSTR (worst
/// prefix `0.839`). `0.62` sits below both. It is deliberately far below
/// [`HV_RATE`]: the ablation is not a weak searcher — it keeps elitism,
/// non-dominated sorting and every operator — so the margin crowding distance
/// buys over it is real but modest, and the gate says so rather than borrowing
/// the headline's confidence.
const ABLATION_SPREAD_RATE: f64 = 0.62;

/// The floor the hypervolume win-rate against the ablation must clear.
///
/// Measured `0.855` on ZDT1 (worst prefix `0.806`) and `0.949` on CONSTR (worst
/// prefix `0.929`).
const ABLATION_HV_RATE: f64 = 0.70;

/// The floor the fraction of seeds whose front spans at least
/// [`MIN_SPREAD`] of the true front's range must clear.
///
/// Measured on ZDT1: `0.938` of seeds reach `0.4` (worst prefix `0.925`), and
/// on CONSTR `0.988` (worst prefix `0.938`). This is the assertion a sampler
/// that finds one excellent point and clones it fails outright — such a front
/// scores exactly `0`, which `nsga2_bench`'s unit tests pin.
const SPREAD_FLOOR_RATE: f64 = 0.80;

/// The fraction of the true front's range a front must span to count for
/// [`SPREAD_FLOOR_RATE`].
///
/// Medians measured `0.877` (ZDT1) and `0.949` (CONSTR), so `0.4` is a floor,
/// not a target.
const MIN_SPREAD: f64 = 0.4;

/// The number of distinct trade-offs a two-objective front must offer on
/// [`FRONT_SIZE_RATE`] of seeds.
///
/// A rate rather than a per-seed universal because it *is* one: the front size
/// over 256 seeds has a long left tail — ZDT1 measures min **5** (seed 144,
/// well inside the `0..64` range this file's own "Reproducing a row"
/// instructions point a reader at), 1st percentile 15, median 72 — so the old
/// per-seed `smallest >= 8` was a gate a wider sweep turns red with no
/// regression (`docs/project/contributing.md#numerical-validation`). CONSTR's minimum is 60.
const RICH_FRONT: usize = 8;

/// The floor the fraction of seeds reaching [`RICH_FRONT`] trade-offs must
/// clear.
///
/// Measured `0.996` on ZDT1 (worst prefix `0.993`) and `1.000` on CONSTR.
const FRONT_SIZE_RATE: f64 = 0.90;

/// The number of trade-offs **every** seed must return.
///
/// Measured minimum `5` (ZDT1, seed 144) over 256 seeds, so `4` is a floor below
/// the population minimum rather than on it. It exists because the rate above
/// tolerates a thin front on a tenth of seeds and "a front of one point" must
/// still be a hard failure — that is the degenerate answer the whole diversity
/// axis exists to refuse.
const MIN_FRONT: usize = 4;

/// The fraction of the true front's range a **three-objective** front must span
/// on [`DTLZ2_SPREAD_RATE`] of seeds.
///
/// Measured over 256 seeds: median `1.000`, 1st percentile `0.941`, and
/// `0.992` of seeds reach `0.9` (worst prefix `0.976`).
const DTLZ2_SPREAD: f64 = 0.9;

/// The floor the [`DTLZ2_SPREAD`] rate must clear.
const DTLZ2_SPREAD_RATE: f64 = 0.90;

/// The spread **every** DTLZ2 seed must reach.
///
/// Measured minimum `0.854` (seed 41) over 256 seeds; seed 41 is inside `0..64`,
/// so the previous per-seed `> 0.9` was already red on the range this file tells
/// a reader to reproduce with (seed 182 is the second). `0.80` sits below the
/// measured minimum.
const DTLZ2_MIN_SPREAD: f64 = 0.80;

// ================================================================ small statistics

/// Asserts that `wins` out of `n` seeds is at least `min_rate`, reporting the
/// measured rate either way.
///
/// Stated as a *rate* and not a count so that widening the seed set cannot flip
/// a gate on its own (`docs/project/contributing.md#numerical-validation`).
fn assert_win_rate(wins: usize, n: usize, min_rate: f64, claim: &str) {
    let rate = wins as f64 / n as f64;
    assert!(
        rate >= min_rate,
        "{claim}: won {wins}/{n} = {rate:.3}, below the measured floor {min_rate:.2}"
    );
}

/// The number of seeds on which `a` is **larger** than `b` (a metric where more
/// is better, such as hypervolume or spread).
fn wins_higher(a: &[f64], b: &[f64]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x > y).count()
}

/// The number of seeds on which `a` is **smaller** than `b` (a metric where less
/// is better, such as a distance to the true front).
fn wins_lower(a: &[f64], b: &[f64]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x < y).count()
}

/// The number of seeds in [`SEEDS`].
fn seed_count() -> usize {
    SEEDS.count()
}

/// One report per seed of [`SEEDS`].
fn sweep(searcher: MoSearcher, problem: &MoProblem, budget: u64) -> Vec<MoReport> {
    SEEDS
        .map(|seed| {
            atune_bench::nsga2_bench::run_with_population(
                searcher, problem, budget, seed, POPULATION,
            )
            .unwrap()
        })
        .collect()
}

/// The hypervolume each report reached, against the problem's fixed reference.
fn hypervolumes(reports: &[MoReport], problem: &MoProblem) -> Vec<f64> {
    reports
        .iter()
        .map(|report| report.hypervolume(problem.reference()).unwrap())
        .collect()
}

/// The inverted generational distance each report reached.
fn igds(reports: &[MoReport], problem: &MoProblem) -> Vec<f64> {
    reports
        .iter()
        .map(|report| report.inverted_generational_distance(problem))
        .collect()
}

/// The last-quarter distance to the true front each report reached.
fn tails(reports: &[MoReport], problem: &MoProblem) -> Vec<f64> {
    reports
        .iter()
        .map(|report| report.tail_convergence(problem, 4))
        .collect()
}

/// The spread each report's front achieved.
fn spreads(reports: &[MoReport], problem: &MoProblem) -> Vec<f64> {
    reports
        .iter()
        .map(|report| report.spread(problem))
        .collect()
}

/// The size of each report's front, as a series.
fn sizes(reports: &[MoReport]) -> Vec<f64> {
    reports
        .iter()
        .map(|report| report.front_size() as f64)
        .collect()
}

/// Asserts the whole "beats random search" bundle on a two-objective fixture:
/// coverage, convergence, population convergence and front size.
///
/// Takes sweeps the caller has already run, so a test that needs the same two
/// sweeps for another claim pays for them once — the gate's wall time is the
/// slowest single test.
fn assert_beats_random(problem: &MoProblem, evolved: &[MoReport], random: &[MoReport]) {
    let n = seed_count();
    let name = problem.name();

    let (hv_e, hv_r) = (
        hypervolumes(evolved, problem),
        hypervolumes(random, problem),
    );
    assert_win_rate(
        wins_higher(&hv_e, &hv_r),
        n,
        HV_RATE,
        &format!("{name}: NSGA-II must cover more objective space than random search"),
    );
    assert!(
        support::median(&hv_e) > support::median(&hv_r),
        "{name}: the median hypervolume must be the larger one ({:.4} vs {:.4})",
        support::median(&hv_e),
        support::median(&hv_r)
    );

    let (igd_e, igd_r) = (igds(evolved, problem), igds(random, problem));
    assert_win_rate(
        wins_lower(&igd_e, &igd_r),
        n,
        IGD_RATE,
        &format!("{name}: NSGA-II's front must lie closer to the true front"),
    );

    let (tail_e, tail_r) = (tails(evolved, problem), tails(random, problem));
    assert_win_rate(
        wins_lower(&tail_e, &tail_r),
        n,
        TAIL_RATE,
        &format!("{name}: NSGA-II's last generation must sit closer to the true front"),
    );

    let (size_e, size_r) = (sizes(evolved), sizes(random));
    assert_win_rate(
        wins_higher(&size_e, &size_r),
        n,
        TAIL_RATE,
        &format!("{name}: NSGA-II must offer more trade-offs than random search"),
    );
}

/// Asserts that the hypervolume margin does not depend on **which** reference
/// point was chosen.
///
/// A hypervolume is only defined against a reference, so a margin measured under
/// one choice is a claim about that choice until it is checked under another.
/// [`MoProblem::reference`] is the literature's tight box (the true front's nadir
/// plus 10 %), under which a searcher that never reaches the front scores exactly
/// zero; [`MoProblem::wide_reference`] is far enough out that every evaluated
/// point encloses volume, so both searchers score and the comparison is a ratio
/// of two positive numbers.
///
/// Measured over 64 seeds under the **wide** reference: `0.969` (ZDT1) and
/// `1.000` (ZDT2). Applied to the two ZDT fixtures only, and deliberately not to
/// CONSTR, where it measures `0.688` — under a box that generous the two
/// searchers' fronts differ by 0.005 % (38.911 against 38.913), because the
/// volume is dominated by the wide feasible region both of them reach. That is a
/// property of the reference, not of the samplers, and it is recorded rather
/// than asserted.
fn assert_margin_survives_the_reference_choice(
    problem: &MoProblem,
    evolved: &[MoReport],
    random: &[MoReport],
) {
    let wide = problem.wide_reference();
    let hv_e: Vec<f64> = evolved
        .iter()
        .map(|report| report.hypervolume(&wide).unwrap())
        .collect();
    let hv_r: Vec<f64> = random
        .iter()
        .map(|report| report.hypervolume(&wide).unwrap())
        .collect();
    assert_win_rate(
        wins_higher(&hv_e, &hv_r),
        seed_count(),
        HV_RATE,
        &format!(
            "{}: the hypervolume margin must survive a generous reference point too",
            problem.name()
        ),
    );
}

// ============================================================ 1. the headline claim

/// **The headline.** On ZDT1 — the standard multi-objective benchmark, whose
/// true front is the analytic curve `f₂ = 1 − √f₁` — NSGA-II returns a front
/// that covers more objective space and lies closer to the true one than uniform
/// random search at a matched trial budget.
///
/// Measured over 64 seeds: hypervolume `0.953` of seeds (worst prefix `0.938`),
/// median `0.798` against `0.445` — a `1.70×` median ratio; IGD `0.938` (worst
/// prefix `0.906`), median `4.12×` closer; the last quarter of the run `64/64`,
/// median `38×` closer; front size `64/64` (median 79 trade-offs against 11).
#[test]
fn nsga2_beats_random_search_on_zdt1() {
    let problem = MoProblem::try_new_with_zdt1(ZDT_DIM).unwrap();
    let evolved = sweep(MoSearcher::Nsga2, &problem, BUDGET);
    let random = sweep(MoSearcher::Random, &problem, BUDGET);
    assert_beats_random(&problem, &evolved, &random);
    assert_margin_survives_the_reference_choice(&problem, &evolved, &random);
}

/// The same claim on **ZDT2**, whose front is **concave** — the case a
/// scalarizing searcher provably cannot cover, because no weighted sum of the
/// objectives has an optimum in the interior of a non-convex front. Only
/// dominance-based ranking reaches it, which is what NSGA-II is.
///
/// Measured over 64 seeds: hypervolume `0.969` (worst prefix `0.965`), median
/// ratio `5.30×`; IGD `0.938` (worst prefix `0.930`), median `4.98×` closer;
/// last quarter `64/64`, median `49×` closer.
///
/// The concavity is asserted structurally too: the middle of the true front lies
/// **below** the chord between its endpoints, so a convex-hull searcher would
/// have to skip it.
#[test]
fn nsga2_covers_the_concave_front_of_zdt2() {
    let problem = MoProblem::try_new_with_zdt2(ZDT_DIM).unwrap();

    // The fixture really is non-convex: a weighted sum `w·f` is minimized on the
    // *lower-left* convex hull of the front, so a front point lying strictly
    // **above** the chord joining the two extremes (0, 1) and (1, 0) — i.e. with
    // `f₁ + f₂ > 1` — is the unique optimum of no positive weighting at all.
    let midpoint = problem
        .true_front()
        .get(problem.true_front().len() / 2)
        .unwrap();
    assert!(
        midpoint[0] + midpoint[1] > 1.0,
        "ZDT2's front must be non-convex; its midpoint {midpoint:?} is on or below the chord, \
         which a weighted sum could reach"
    );

    let evolved = sweep(MoSearcher::Nsga2, &problem, BUDGET);
    let random = sweep(MoSearcher::Random, &problem, BUDGET);
    assert_beats_random(&problem, &evolved, &random);
    assert_margin_survives_the_reference_choice(&problem, &evolved, &random);
}

// ================================================================= 2. the diversity axis

/// **The front is spread, not clustered.** A sampler that finds one excellent
/// trade-off and clones it would score respectably on convergence and still be
/// useless — the user asked for the *set* of trade-offs. So the oracle asserts
/// that the reported front spans a large fraction of the true front's range in
/// **every** objective (the minimum over objectives, not the mean: a front that
/// spreads along one axis and collapses along another has not covered the
/// trade-off).
///
/// Measured over 256 seeds: `0.938` of ZDT1 runs and `0.988` of CONSTR runs span
/// at least [`MIN_SPREAD`] of the true range (worst prefixes `0.925` / `0.938`),
/// with medians `0.877` and `0.949`. A cloned front scores exactly `0` — pinned
/// by `nsga2_bench`'s unit tests, which is what makes this assertion able to
/// fail.
///
/// The front **size** is stated the same way, and had to be: it used to be the
/// per-seed universal `smallest >= 8`, and the minimum over 256 seeds is `5`
/// (ZDT1, seed 144). So the claim is now a rate at [`RICH_FRONT`] plus a hard
/// per-seed floor at [`MIN_FRONT`], which sits *below* the measured minimum
/// rather than on it (`docs/project/contributing.md#numerical-validation`). CONSTR's minimum is 60,
/// so the tail is a ZDT1 phenomenon: its front is a curve whose extremes a
/// 16-member population occasionally leaves thin.
///
/// The honest counterpart, recorded because a reader will assume otherwise:
/// **spread does not separate NSGA-II from random search** (`0.535` on ZDT1),
/// because a uniform sample is extremely diverse. It separates NSGA-II from the
/// crowding-blind ablation, which is the comparison in which diversity is the
/// only moving part.
#[test]
fn the_reported_front_is_spread_across_the_true_front() {
    for (problem, budget) in [
        (MoProblem::try_new_with_zdt1(ZDT_DIM).unwrap(), BUDGET),
        (MoProblem::try_new_with_constr_ex().unwrap(), BUDGET),
    ] {
        let evolved = sweep(MoSearcher::Nsga2, &problem, budget);
        let spread = spreads(&evolved, &problem);
        let wide = spread.iter().filter(|value| **value >= MIN_SPREAD).count();
        assert_win_rate(
            wide,
            seed_count(),
            SPREAD_FLOOR_RATE,
            &format!(
                "{}: the front must span at least {MIN_SPREAD} of the true front's range \
                 (median {:.3})",
                problem.name(),
                support::median(&spread)
            ),
        );
        // A front of one point cannot pass the rate above, but say it directly:
        // a run must return *several* distinct trade-offs, always, and a rich
        // front on all but a handful of seeds.
        let sizes: Vec<usize> = evolved.iter().map(MoReport::front_size).collect();
        let smallest = sizes.iter().copied().min().unwrap_or_default();
        assert!(
            smallest >= MIN_FRONT,
            "{}: even the worst seed must return several trade-offs, got {smallest}",
            problem.name()
        );
        assert_win_rate(
            sizes.iter().filter(|size| **size >= RICH_FRONT).count(),
            seed_count(),
            FRONT_SIZE_RATE,
            &format!(
                "{}: the front must offer at least {RICH_FRONT} trade-offs (smallest {smallest})",
                problem.name()
            ),
        );
    }
}

// ================================================================== 3. the sentinel

/// **The regression sentinel.** NSGA-II with **crowding distance deleted** —
/// same operators, same elitism, same RNG stream, one line different — loses the
/// diversity margin *and* the coverage that follows from it.
///
/// This is what makes the diversity axis a gate rather than a description. A
/// hypervolume-only oracle cannot see the difference reliably (0.875 / 0.953 of
/// seeds here, but the ablation still converges), and a spread-versus-random
/// gate would never fail because random search is diverse. Only the paired
/// ablation isolates the mechanism.
///
/// Measured over 64 seeds:
///
/// | | ZDT1 | CONSTR |
/// |---|---|---|
/// | spread beats the ablation | `0.734` (worst prefix `0.732`) | `0.906` (`0.861`) |
/// | median spread | `0.895` vs `0.655` | `0.957` vs `0.753` |
/// | hypervolume beats the ablation | `0.875` (`0.806`) | `0.953` (`0.949`) |
/// | IGD beats the ablation | `0.828` (`0.722`) | `0.938` (`0.932`) |
///
/// And the honest half: **the ablation converges faster.** Its last-quarter
/// distance to the true front beats NSGA-II's on `0.656` (ZDT1) and `0.844`
/// (CONSTR) of seeds — a population with no pressure to stay spread piles into
/// one attractive corner and gets there sooner. That is exactly the trade
/// crowding distance makes, and it is asserted here as a *property of the
/// ablation* rather than swept under the rug.
#[test]
fn the_crowding_blind_ablation_loses_the_diversity_margin() {
    assert_ablation_loses(&MoProblem::try_new_with_zdt1(ZDT_DIM).unwrap(), BUDGET);
}

/// The same sentinel on the **constrained** fixture, where the margin is widest:
/// spread `0.906` of seeds (worst prefix `0.861`), hypervolume `0.953`
/// (`0.949`), IGD `0.938` (`0.932`), medians `0.957` against `0.753`.
///
/// A separate test rather than a second loop iteration so the two fixtures run
/// on two cores; the gate's wall time is the slowest single test.
#[test]
fn the_crowding_blind_ablation_also_loses_on_the_constrained_front() {
    assert_ablation_loses(&MoProblem::try_new_with_constr_ex().unwrap(), BUDGET);
}

/// The sentinel comparison itself, over one fixture.
fn assert_ablation_loses(problem: &MoProblem, budget: u64) {
    let evolved = sweep(MoSearcher::Nsga2, problem, budget);
    let blind = sweep(MoSearcher::CrowdBlind, problem, budget);
    let n = seed_count();
    let name = problem.name();

    let (spread_e, spread_b) = (spreads(&evolved, problem), spreads(&blind, problem));
    assert_win_rate(
        wins_higher(&spread_e, &spread_b),
        n,
        ABLATION_SPREAD_RATE,
        &format!("{name}: crowding distance must buy a wider front"),
    );
    assert!(
        support::median(&spread_e) > support::median(&spread_b),
        "{name}: the median spread must be the crowded one ({:.3} vs {:.3})",
        support::median(&spread_e),
        support::median(&spread_b)
    );

    let (hv_e, hv_b) = (
        hypervolumes(&evolved, problem),
        hypervolumes(&blind, problem),
    );
    assert_win_rate(
        wins_higher(&hv_e, &hv_b),
        n,
        ABLATION_HV_RATE,
        &format!("{name}: the wider front must also cover more objective space"),
    );

    // The honest half: the ablation *converges* better, because it is free to
    // cluster. If this ever stopped being true the sentinel would have become
    // a strictly-worse searcher, and "NSGA-II beats it" would stop meaning
    // "crowding distance earns its place".
    //
    // Stated on the **median** rather than the mean: both samplers have a
    // heavy right tail (a seed whose population lands far from the front
    // costs an order of magnitude), and the ablation's is heavier, so its
    // mean is the *larger* of the two — 0.188 against 0.164 on ZDT1 over 64
    // seeds — while it wins the typical seed (0.054 against 0.081 median,
    // 0.656 of seeds). Asserting the mean here would have asserted the
    // opposite of the truth.
    let (tail_e, tail_b) = (tails(&evolved, problem), tails(&blind, problem));
    assert!(
        support::median(&tail_b) < support::median(&tail_e),
        "{name}: the crowding-blind ablation is expected to converge faster on the typical \
         seed (median last-quarter distance {:.4} vs {:.4}); if it no longer does, the \
         ablation is not measuring what this test claims",
        support::median(&tail_b),
        support::median(&tail_e)
    );
}

// ============================================================ 4. three objectives

/// **Three objectives are not two.** On DTLZ2 the front is a *surface* (the unit
/// sphere octant), crowding distance sums over one more axis, and the exact
/// hypervolume switches from the `O(N log N)` staircase sweep to the
/// `O(N² log N)` dimension sweep. This test drives all of that end to end.
///
/// What it asserts is the claim that survives at a gate-sized budget: the
/// **population** converges toward the front faster than uniform random search
/// (`0.879` of 256 seeds, worst prefix `0.874`, median `1.29×` closer), and the
/// study returns a large, fully-spread three-objective front.
///
/// What it deliberately does **not** assert, because it is not true here: that
/// NSGA-II's *archive front* beats random search's on hypervolume or IGD. It
/// does not — median `0.63×` the hypervolume and `1.70×` the IGD. A study's
/// reported front is the non-dominated set of every trial ever run, so a
/// scattered sample's staircase covers a 3-D surface better than a 16-member
/// population that is still converging; covering a 2-D manifold needs a
/// population that grows quadratically with resolution, and 24 generations of 16
/// individuals is not that. The honest result is recorded here rather than
/// replaced with a friendlier fixture (the DEHB oracle's precedent).
#[test]
fn a_three_objective_front_is_a_surface_and_the_population_converges() {
    let problem = MoProblem::try_new_with_dtlz2(DTLZ2_DIM).unwrap();
    assert_eq!(problem.n_objectives(), 3);

    let evolved = sweep(MoSearcher::Nsga2, &problem, DTLZ2_BUDGET);
    let random = sweep(MoSearcher::Random, &problem, DTLZ2_BUDGET);
    let n = seed_count();

    let (tail_e, tail_r) = (tails(&evolved, &problem), tails(&random, &problem));
    assert_win_rate(
        wins_lower(&tail_e, &tail_r),
        n,
        IGD_RATE,
        "dtlz2: NSGA-II's last generation must sit closer to the sphere than random search's",
    );
    assert!(
        support::mean(&tail_e) < support::mean(&tail_r),
        "dtlz2: the mean last-quarter distance must be NSGA-II's ({:.4} vs {:.4})",
        support::mean(&tail_e),
        support::mean(&tail_r)
    );

    // The three-objective machinery works: a real front, a positive exact
    // hypervolume against a 3-D reference, and a front that spans the octant.
    //
    // The first two are stated per seed because their measured distributions are
    // nowhere near the threshold (over 256 seeds the hypervolume's minimum is
    // `0.156` and the front size's is `78`, against a population of 16). The
    // spread is not: its minimum is `0.854` at seed 41 — *inside* the `0..64`
    // range this file tells a reader to reproduce with — so the per-seed
    // `> 0.9` it used to carry was a gate a wider sweep turns red with no
    // regression at all. It is a rate at `DTLZ2_SPREAD` plus a per-seed floor
    // below the measured minimum (`docs/project/contributing.md#numerical-validation`).
    let mut spread_wins = 0;
    for report in &evolved {
        let hv = report.hypervolume(problem.reference()).unwrap();
        assert!(hv > 0.0, "a three-objective hypervolume must be positive");
        assert!(
            report.front_size() > POPULATION,
            "the archive front should exceed the population, got {}",
            report.front_size()
        );
        let spread = report.spread(&problem);
        assert!(
            spread >= DTLZ2_MIN_SPREAD,
            "every front must span most of the octant, got {spread:.3}"
        );
        if spread >= DTLZ2_SPREAD {
            spread_wins += 1;
        }
    }
    assert_win_rate(
        spread_wins,
        n,
        DTLZ2_SPREAD_RATE,
        &format!(
            "dtlz2: the front must span at least {DTLZ2_SPREAD} of the octant (median {:.3})",
            support::median(&spreads(&evolved, &problem))
        ),
    );

    // …and the honest record: random search's archive front covers more here.
    let (hv_e, hv_r) = (
        hypervolumes(&evolved, &problem),
        hypervolumes(&random, &problem),
    );
    assert!(
        support::median(&hv_e) < support::median(&hv_r),
        "dtlz2: random search is expected to win the archive-front hypervolume at this budget \
         ({:.4} vs {:.4}); if NSGA-II now wins it, this test's documentation is stale and the \
         claim should be strengthened",
        support::median(&hv_e),
        support::median(&hv_r)
    );
}

// ================================================================== 5. constraints

/// **Feasibility first.** On Deb's CONSTR the *unconstrained* optimum is
/// illegal, so a constraint-blind sampler fills its population with points that
/// look better and are not allowed. NSGA-II ranks by
/// [`constrained_dominates`](atune_core::pareto::constrained_dominates), which
/// prefers any feasible solution to any infeasible one.
///
/// Four things are asserted, and the third is what makes the others mean
/// something:
///
/// 1. **every** member of the reported front is feasible, on every seed. This
///    one is *structural* rather than statistical, which is why it is still a
///    per-seed universal: `constrained_dominates` ranks any feasible solution
///    above any infeasible one, so a run that evaluated at least one feasible
///    point cannot report an infeasible front — and the whole-run feasible rate
///    measures a minimum of `0.713` over 256 seeds, so every run does;
/// 2. the population *becomes* feasible: the last quarter of NSGA-II's trials is
///    feasible `0.817` of the time (min `0.667` over 256 seeds) against random
///    search's `0.525` — the two ranges are **disjoint**, so the win rate is
///    `256/256`;
/// 3. the trap really bites: every run evaluates points that are infeasible
///    **and dominate a member of the returned front** on the raw objectives (min
///    **9** such points per run over 256 seeds, median 52). Without this the
///    first assertion would be vacuous — a problem whose constraint never
///    conflicts with the objectives cannot demonstrate feasibility-first
///    ranking;
/// 4. the feasible front still wins on coverage: hypervolume `0.926` of seeds
///    (worst prefix `0.853`), IGD `0.863` (worst prefix `0.765`), last-quarter
///    convergence `256/256` at a median `45×`.
///
/// The hypervolume *margin* on this fixture is modest — a median ratio of
/// `1.04×` — because the reference box is dominated by the wide feasible region
/// both searchers reach. The rate is the honest statement of it; the ratio is
/// recorded here so nobody reads `0.926` as a landslide.
#[test]
fn constraints_are_feasibility_first() {
    let problem = MoProblem::try_new_with_constr_ex().unwrap();
    let evolved = sweep(MoSearcher::Nsga2, &problem, BUDGET);
    let random = sweep(MoSearcher::Random, &problem, BUDGET);
    let n = seed_count();

    for (seed, report) in evolved.iter().enumerate() {
        // 1. the front the *study* reports — copied verbatim out of
        //    `Study::pareto_front`, not filtered by the bench — is feasible.
        assert!(
            report.front_size() > 0,
            "seed {seed}: a constrained run must still report a front"
        );
        assert!(
            report.front_is_feasible(),
            "seed {seed}: every member of the reported front must satisfy the constraints"
        );

        // 3. … and the temptation was real.
        assert!(
            report.infeasible_dominators() > 0,
            "seed {seed}: the constrained fixture must evaluate infeasible points that \
             dominate the returned front, or feasibility-first ranking is untested"
        );
    }

    // 2. the population is driven into the feasible region.
    let feasible_e: Vec<f64> = evolved
        .iter()
        .map(|report| report.tail_feasible_rate(4))
        .collect();
    let feasible_r: Vec<f64> = random
        .iter()
        .map(|report| report.tail_feasible_rate(4))
        .collect();
    assert_win_rate(
        wins_higher(&feasible_e, &feasible_r),
        n,
        TAIL_RATE,
        "constr-ex: NSGA-II's population must end up more feasible than a uniform sample",
    );
    // Measured median 0.817 over 256 seeds, minimum 0.667, so 0.7 is a floor on
    // the *median* with headroom (it is not a per-seed claim: the minimum sits
    // below it, which is exactly why it is stated on the median).
    assert!(
        support::median(&feasible_e) > 0.7,
        "constr-ex: most of NSGA-II's last quarter must be feasible, got {:.3}",
        support::median(&feasible_e)
    );

    // 4. and the feasible front still covers more of the objective space.
    assert_beats_random(&problem, &evolved, &random);
}

// ================================================================== 6. determinism

/// **Same seed, same front.** NSGA-II is population-based and therefore
/// history-dependent, so it does not get trial-number-indexed determinism
/// (`docs/concepts/determinism.md`) — but a single-worker run with a fixed
/// study seed is fully reproducible, and that is what a benchmark result rests
/// on.
///
/// Pinned three ways: two runs of the same `(searcher, problem, budget,
/// population, seed)` are equal *in every trial's objective vector*, a different
/// seed moves the run, and the hypervolume of seed 0 matches a recorded
/// constant. The last one is a trip-wire rather than an algorithm golden — the
/// exact goldens that pin NSGA-II's arithmetic live with the sampler — so if it
/// moves, the search trajectory moved, and that must be a deliberate change
/// rather than a surprise.
#[test]
fn a_front_is_reproducible_from_its_seed() {
    let problem = MoProblem::try_new_with_zdt1(ZDT_DIM).unwrap();
    let budget = 240;

    let first = atune_bench::nsga2_bench::run_with_population(
        MoSearcher::Nsga2,
        &problem,
        budget,
        7,
        POPULATION,
    )
    .unwrap();
    let again = atune_bench::nsga2_bench::run_with_population(
        MoSearcher::Nsga2,
        &problem,
        budget,
        7,
        POPULATION,
    )
    .unwrap();
    assert_eq!(first, again, "a run must be a pure function of its inputs");

    let other = atune_bench::nsga2_bench::run_with_population(
        MoSearcher::Nsga2,
        &problem,
        budget,
        8,
        POPULATION,
    )
    .unwrap();
    assert_ne!(
        first.values, other.values,
        "the study seed must move the search"
    );

    // The trip-wire. Recorded from this fixture at this budget; a change here
    // means the sampled trajectory changed.
    let pinned = atune_bench::nsga2_bench::run_with_population(
        MoSearcher::Nsga2,
        &problem,
        budget,
        0,
        POPULATION,
    )
    .unwrap();
    let hv = pinned.hypervolume(problem.reference()).unwrap();
    assert!(
        (hv - 0.254_497_571_312_685).abs() < 1e-12,
        "the pinned seed-0 hypervolume moved to {hv:.16}: the NSGA-II trajectory changed"
    );
}

// ========================================================== 7. the honest comparison

/// **TPE on a multi-objective study *is* uniform random search** — byte for
/// byte, not approximately.
///
/// [`Tpe`](atune_core::sampler::Tpe) models one scalar objective; its
/// `single_direction` guard answers `None` for a study with two directions
/// ("MOTPE is future work", its own source says), so every parameter falls
/// through to the independent uniform draw, which is exactly
/// [`Random`](atune_core::sampler::Random)'s. Recorded as an assertion rather
/// than as a remark because a reader comparing samplers will otherwise assume
/// atune's learning sampler learns something here — and because the day MOTPE
/// lands, this test is the one that notices.
#[test]
fn tpe_is_uniform_random_search_on_a_multi_objective_study() {
    let problem = MoProblem::try_new_with_zdt1(ZDT_DIM).unwrap();
    let tpe = atune_bench::nsga2_bench::run_with_population(
        MoSearcher::Tpe,
        &problem,
        120,
        3,
        POPULATION,
    )
    .unwrap();
    let random = atune_bench::nsga2_bench::run_with_population(
        MoSearcher::Random,
        &problem,
        120,
        3,
        POPULATION,
    )
    .unwrap();
    assert_eq!(
        tpe.values, random.values,
        "TPE must degenerate to the uniform draw on a multi-objective study"
    );
}
