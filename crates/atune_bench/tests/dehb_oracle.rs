//! The DEHB oracle: prove [`Dehb`](atune_core::sampler::Dehb) finds better
//! configurations **per resource unit** than random search — the way the
//! scheduler oracle proved the pruners and the PBT oracle proved PBT.
//!
//! DEHB is a *multi-fidelity* optimizer, so the only comparison that means
//! anything is at a **matched total resource budget**: it wins by evaluating far
//! more configurations at a fraction of the full budget each and paying full
//! price only for the survivors (`docs/extending/sampler.md`). Every
//! run below is capped by
//! [`Budget::with_fidelity_units`](atune_core::study::Budget::with_fidelity_units),
//! and every assertion first checks that the baseline was not handed *more*
//! units than DEHB.
//!
//! # How the claims are stated: aggregates and win-rates, never per-seed universals
//!
//! A stochastic searcher does not beat another on *every* seed, and an oracle
//! that says it does is not an oracle — it is a fixture pinned to the seeds it
//! happened to be written against. This file therefore states every quality claim
//! as either an **aggregate** (mean / median over the seed set) or a **win-rate**
//! over that set ([`assert_win_rate`]), the same shape as
//! `pbt_beats_the_best_fixed_hyperparameter_on_most_seeds` in
//! [`pbt_oracle`](../pbt_oracle/index.html). Structural properties — matched
//! budgets, the evaluation counts the schedule produces — stay hard per-seed
//! assertions, because those really are universal.
//!
//! Every threshold below is a **measured** rate with headroom, taken from a
//! 64-seed sweep (`seeds 0..64`, the committed gates run `0..32`), so widening
//! the seed set cannot turn the gate red on its own.
//!
//! | Claim | Measured over seeds `0..64` |
//! |---|---|
//! | DEHB beats **random search** at a matched unit budget, smooth bowl | **63/64 seeds** (`0.984`), and by ≥1.5× on the same 63. Means `0.2389` against `3.3079` (13.8×); medians `0.1533` against `3.0986` (20.2×). The one loss is seed 35. |
//! | …on the **multimodal** problem | **60/64** (`0.938`) outright, 58/64 (`0.906`) by ≥1.5×. Means `4.0593` against `13.4797` (3.3×); medians `3.1930` / `13.6459` (4.3×). Outright losses: seeds 18, 26, 52, 61 (4, matching 60/64). Two more miss only the ≥1.5× bar while still *winning* outright — seed 20 by 1.45× and seed 29 by 1.14× — which is what makes 58/64 clear wins rather than 60. |
//! | DEHB reaches random's final quality for **materially fewer units** | ≥1.8× fewer on **60/64** (`0.938`), ≥1.5× on 62/64; median saving `5.0×`. On seed 35 it never reaches it at all — which is the same seed it loses outright on, not a separate failure. |
//! | Replacing DE-bred configurations with **random ones on the identical ladder** loses the margin | **64/64**, every one by ≥1.5×; mean `3.9439` against DEHB's `0.2389` (16.5×) |
//! | **Crippling the DE** loses the margin | DEHB beats the crippled sampler on **57/64** (`0.891`); means `0.2389` against `0.7601`. And the honest half: the crippled sampler still beats random on 61/64 — the multi-fidelity *schedule* earns most of the margin and the DE adds ~3× on top. Which gate catches which breakage was **verified by running this file against a broken sampler**, not assumed: with the differential step dead (`F = 0`, reference `CR` — the harsher, more realistic breakage) **6 of the 9 tests go red**, the headline among them (its ≥1.5× bar is cleared on only `27/32 = 0.844`, against the `0.90` gate; `53/64 = 0.828` on the wide sweep, and the 64-seed mean `1.1436 × 4 > 3.3079` fails the mean gate too). The fully collapsed `F = 0, CR = 0` variant still *passes* the headline (verified; mean `0.7601` — the schedule alone carries it) and is caught by [`a_crippled_de_loses_the_margin_the_schedule_does_not`] instead. |
//! | DEHB beats a **full-fidelity TPE** | **does not hold, on either surface.** TPE wins 60/64 (`0.938`) on the smooth bowl (means `0.0281` against `0.2389`) *and* 46/64 on the multimodal one (means `2.2140` against `4.0593`) — DEHB takes 18/64 (`0.281`) there. An earlier eight-seed reading called the multimodal case "a coin flip" (4/8); the wider sweep says it is not. Asserted in that direction so nobody can read this oracle as "DEHB dominates". A cheap, smooth, noiseless surface where 160 exact full-budget evaluations fit in the budget is exactly the regime a model-based sampler owns; DEHB's slot is earned where a full-budget evaluation is an RL training run. |
//!
//! # Determinism honesty
//!
//! Every run is single-worker with a fixed study seed, so a whole DEHB
//! trajectory — schedule, populations, incumbent and unit curve — is
//! reproducible ([`the_same_seed_reproduces_the_whole_run`]). DEHB is stateful
//! and history-dependent, so that is single-worker determinism plus
//! replayability, never trial-number-indexed determinism
//! (`docs/concepts/determinism.md`). The objective uses `f64` transcendentals
//! only through the problems' own arithmetic, and the headline claims are
//! asserted as **margins and rates**, not as exact goldens, so a last-ULP wobble
//! cannot flake the gate.

#![expect(
    clippy::cast_precision_loss,
    reason = "an integration test casts tiny counts"
)]
#![allow(
    clippy::float_cmp,
    reason = "an integration test compares exact constants"
)]

use atune_bench::dehb_bench::{DeKnobs, MfReport, MultiFidelity};
use atune_bench::sampler::SamplerKind;

mod support;

/// The seeds every headline claim is checked over — a margin that only holds for
/// one seed is not a result (`docs/project/contributing.md#numerical-validation`), and neither is one
/// that only holds for eight.
const SEEDS: std::ops::Range<u64> = 0..32;

/// The seeds the (more expensive) wide-ladder cross-check runs over.
const WIDE_SEEDS: std::ops::Range<u64> = 0..16;

/// The matched resource budget, in fidelity units, for the three-rung ladder.
///
/// `1440 = 20 Hyperband cycles` of the `1 → 9` ladder (a cycle costs 72 units),
/// i.e. 160 full-budget evaluations' worth of compute. DEHB spends it on 400
/// evaluations; full-fidelity random search gets 160.
const BUDGET: u64 = 1440;

/// The matched budget for the four-rung `1 → 27` ladder (5 cycles of 405 units).
const WIDE_BUDGET: u64 = 2025;

/// Asserts that `wins` out of `n` seeds is at least `min_rate`.
///
/// The seed-robust replacement for a per-seed assertion. Stated as a *rate* and
/// not a count so that widening the seed set cannot flip a gate on its own —
/// which is exactly what a per-seed universal did.
fn assert_win_rate(wins: usize, n: usize, min_rate: f64, claim: &str) {
    let rate = wins as f64 / n as f64;
    assert!(
        rate >= min_rate,
        "{claim}: won {wins}/{n} = {rate:.3}, below the measured floor {min_rate:.2}"
    );
}

/// Asserts the baseline was not handed a bigger budget than DEHB — without this
/// every margin below would be meaningless.
fn assert_matched(dehb: &MfReport, baseline: &MfReport) {
    assert!(
        dehb.units_spent <= baseline.units_spent,
        "the budgets must be matched: dehb spent {} units, {} spent {}",
        dehb.units_spent,
        baseline.label,
        baseline.units_spent
    );
}

// ============================================ 1. the headline: better per unit

/// **The headline.** On a smooth 4-D bowl with a cheap-but-imperfect proxy, DEHB
/// finds a strictly better configuration than random search at the *same total
/// resource budget*, on the large majority of seeds and by an order of magnitude
/// on the aggregate.
///
/// The quality of a run is the **true** value of its incumbent — the best
/// configuration it evaluated at the full budget — so neither searcher can claim
/// a point it did not pay full price for.
///
/// Measured over 64 seeds: DEHB wins 63/64 outright and 63/64 by ≥1.5×; means
/// `0.2389` vs `3.3079`. The gates below are `0.90` and `4×`.
#[test]
fn dehb_beats_random_search_at_a_matched_unit_budget() {
    let problem = MultiFidelity::try_new_with_bowl().unwrap();
    let mut dehb_bests = Vec::new();
    let mut random_bests = Vec::new();
    let mut wins = 0_usize;
    let mut clear_wins = 0_usize;

    for seed in SEEDS {
        let dehb =
            atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), BUDGET, seed).unwrap();
        let random =
            atune_bench::dehb_bench::run_full_fidelity(&problem, SamplerKind::Random, BUDGET, seed)
                .unwrap();
        assert_matched(&dehb, &random);

        // The multi-fidelity shape is structural, so it IS asserted per seed:
        // the same units buy DEHB far more evaluations, three quarters of which
        // cost less than a full one.
        assert!(
            dehb.evaluations() >= 2 * random.evaluations(),
            "seed {seed}: DEHB evaluated {} configs to random's {} — the cheap rungs must buy more",
            dehb.evaluations(),
            random.evaluations()
        );
        assert!(
            dehb.evaluations_at(problem.max_fidelity()) * 3 <= dehb.evaluations(),
            "seed {seed}: {} of {} DEHB evaluations ran at the full budget — too few cheap ones",
            dehb.evaluations_at(problem.max_fidelity()),
            dehb.evaluations()
        );

        wins += usize::from(dehb.incumbent_true < random.incumbent_true);
        clear_wins += usize::from(dehb.incumbent_true * 1.5 <= random.incumbent_true);
        dehb_bests.push(dehb.incumbent_true);
        random_bests.push(random.incumbent_true);
    }

    let n = dehb_bests.len();
    assert_win_rate(
        wins,
        n,
        0.90,
        "DEHB must beat random search at a matched unit budget",
    );
    assert_win_rate(
        clear_wins,
        n,
        0.90,
        "…and clearly, by at least 1.5× on the incumbent",
    );

    let (dehb_mean, random_mean) = (support::mean(&dehb_bests), support::mean(&random_bests));
    assert!(
        dehb_mean * 4.0 <= random_mean,
        "over {n} seeds DEHB's mean incumbent {dehb_mean:.4} must be far below random's {random_mean:.4}"
    );
    let (dehb_median, random_median) =
        (support::median(&dehb_bests), support::median(&random_bests));
    assert!(
        dehb_median * 5.0 <= random_median,
        "…and the median too: {dehb_median:.4} against {random_median:.4}"
    );
}

/// The same claim on a **multimodal** surface (3-D Rastrigin), where a grid of
/// local minima sits inside the global bowl — the honest counterpart to the
/// smooth problem, and a visibly harder one: DEHB wins 60/64 outright and 58/64
/// by ≥1.5× (means `4.0593` vs `13.4797`).
#[test]
fn dehb_beats_random_search_on_a_multimodal_problem() {
    let problem = MultiFidelity::try_new_with_rugged().unwrap();
    let mut dehb_bests = Vec::new();
    let mut random_bests = Vec::new();
    let mut wins = 0_usize;
    let mut clear_wins = 0_usize;

    for seed in SEEDS {
        let dehb =
            atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), BUDGET, seed).unwrap();
        let random =
            atune_bench::dehb_bench::run_full_fidelity(&problem, SamplerKind::Random, BUDGET, seed)
                .unwrap();
        assert_matched(&dehb, &random);
        wins += usize::from(dehb.incumbent_true < random.incumbent_true);
        clear_wins += usize::from(dehb.incumbent_true * 1.5 <= random.incumbent_true);
        dehb_bests.push(dehb.incumbent_true);
        random_bests.push(random.incumbent_true);
    }

    let n = dehb_bests.len();
    assert_win_rate(
        wins,
        n,
        0.85,
        "DEHB must beat random on the multimodal problem on most seeds",
    );
    assert_win_rate(clear_wins, n, 0.80, "…and clearly (≥1.5×) on most of them");
    assert!(
        support::mean(&dehb_bests) * 2.5 <= support::mean(&random_bests),
        "multimodal: DEHB mean {:.4} vs random mean {:.4}",
        support::mean(&dehb_bests),
        support::mean(&random_bests)
    );
    assert!(
        support::median(&dehb_bests) * 3.0 <= support::median(&random_bests),
        "multimodal medians: {:.4} vs {:.4}",
        support::median(&dehb_bests),
        support::median(&random_bests)
    );
}

// ================================================ 2. the budget-efficiency claim

/// The other side of the same coin: DEHB reaches the quality a full-fidelity
/// search ends at **for materially fewer units**.
///
/// Random search spends its whole budget to arrive at its final incumbent; the
/// assertion reads off DEHB's unit curve the point at which it was *already*
/// that good. Measured over 64 seeds: ≥1.8× fewer units on 60/64 seeds, ≥1.5× on
/// 62/64, median saving 5.0×. On the one seed where DEHB loses outright (35) it
/// never reaches random's final quality at all — that counts as a lost seed here
/// rather than aborting the test, which is what makes the rate honest.
#[test]
fn dehb_matches_random_s_final_quality_for_a_fraction_of_the_units() {
    let problem = MultiFidelity::try_new_with_bowl().unwrap();
    let mut savings = Vec::new();
    let mut wins = 0_usize;
    let mut reached = 0_usize;

    for seed in SEEDS {
        let dehb =
            atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), BUDGET, seed).unwrap();
        let random =
            atune_bench::dehb_bench::run_full_fidelity(&problem, SamplerKind::Random, BUDGET, seed)
                .unwrap();
        assert_matched(&dehb, &random);

        // A seed where DEHB never reaches random's final quality is a *loss*, not
        // a crash: it contributes 0 to the saving series and to neither counter.
        let saving = dehb
            .units_to_reach(random.incumbent_true)
            .map_or(0.0, |units| random.units_spent as f64 / units as f64);
        reached += usize::from(saving > 0.0);
        wins += usize::from(saving >= 1.8);
        savings.push(saving);
    }

    let n = savings.len();
    assert_win_rate(
        reached,
        n,
        0.90,
        "DEHB must reach random's final quality within the budget on nearly every seed",
    );
    assert_win_rate(
        wins,
        n,
        0.85,
        "…and get there for at least 1.8× fewer units on most seeds",
    );
    assert!(
        support::median(&savings) >= 3.0,
        "the median unit saving must be substantial, got {:.2}×",
        support::median(&savings)
    );
}

/// The result is not an artefact of one ladder shape: the same claim holds on the
/// **four-rung** `1 → 27` ladder, where the cheapest evaluation costs a
/// twenty-seventh of a full one and a Hyperband cycle is 5.6× more expensive.
///
/// Measured over 32 seeds: DEHB wins 32/32 outright, 31/32 by ≥1.5×
/// (means `0.5766` vs `4.9361`).
#[test]
fn the_wide_ladder_reproduces_the_result() {
    let problem = MultiFidelity::try_new_with_wide_bowl().unwrap();
    assert_eq!(problem.fidelities().unwrap(), [1, 3, 9, 27]);

    let mut wins = 0_usize;
    let mut clear_wins = 0_usize;
    let mut n = 0_usize;
    for seed in WIDE_SEEDS {
        let dehb =
            atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), WIDE_BUDGET, seed).unwrap();
        let random = atune_bench::dehb_bench::run_full_fidelity(
            &problem,
            SamplerKind::Random,
            WIDE_BUDGET,
            seed,
        )
        .unwrap();
        assert_matched(&dehb, &random);
        wins += usize::from(dehb.incumbent_true < random.incumbent_true);
        clear_wins += usize::from(dehb.incumbent_true * 1.5 <= random.incumbent_true);
        n += 1;
    }
    assert_win_rate(wins, n, 0.90, "the wide ladder must reproduce the result");
    assert_win_rate(clear_wins, n, 0.85, "…by a clear margin on most seeds");
}

// ====================================================== 3. the regression sentinels

/// **Sentinel 1 — the configuration generator.** Replace DEHB's DE-bred
/// configurations with uniform-random ones while keeping the *identical* fidelity
/// schedule, and the margin collapses: the multi-fidelity ladder is worthless
/// unless the configurations spent on it were informed by what the cheap rungs
/// learned.
///
/// This is the assertion that catches a DEHB whose breeding has degenerated to
/// random draws. It is the strongest claim in the file — DE-bred beat
/// random-on-the-same-ladder by ≥1.5× on **64 of 64** measured seeds — and it is
/// still stated as a rate, because "64/64" is a measurement, not a theorem.
#[test]
fn random_configurations_on_the_same_ladder_lose_the_margin() {
    let problem = MultiFidelity::try_new_with_bowl().unwrap();
    let mut dehb_bests = Vec::new();
    let mut ladder_bests = Vec::new();
    let mut clear_wins = 0_usize;

    for seed in SEEDS {
        let dehb =
            atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), BUDGET, seed).unwrap();
        let ladder =
            atune_bench::dehb_bench::run_on_ladder(&problem, SamplerKind::Random, BUDGET, seed)
                .unwrap();
        assert_matched(&dehb, &ladder);
        assert_eq!(
            dehb.evaluations(),
            ladder.evaluations(),
            "seed {seed}: the ablation must run the identical schedule"
        );
        clear_wins += usize::from(dehb.incumbent_true * 1.5 <= ladder.incumbent_true);
        dehb_bests.push(dehb.incumbent_true);
        ladder_bests.push(ladder.incumbent_true);
    }

    assert_win_rate(
        clear_wins,
        dehb_bests.len(),
        0.95,
        "DE-bred configurations must beat random ones on the identical ladder",
    );
    assert!(
        support::mean(&dehb_bests) * 4.0 <= support::mean(&ladder_bests),
        "DE-bred mean {:.4} vs random-on-ladder mean {:.4}",
        support::mean(&dehb_bests),
        support::mean(&ladder_bests)
    );
}

/// **Sentinel 2 — the DE operators, and an honest decomposition.**
///
/// A DEHB whose differential evolution is crippled (`F = 0` collapses the mutant
/// onto one donor, `CR = 0` keeps the target's coordinates, so a child *is* the
/// individual it targeted) loses to the real one on 57 of 64 measured seeds and
/// on the mean (`0.2389` against `0.7601`) — so the assertion below does catch a
/// dead DE.
///
/// But it also records the honest half: the crippled sampler **still beats random
/// search** (61/64 seeds), because DEHB's promotion machinery keeps carrying good
/// cheap configurations up the ladder. The margin over random is therefore mostly
/// the *multi-fidelity schedule*, and the DE adds a further ~3× on top. Anyone who
/// later reads the headline as "the DE is the whole story" is contradicted here.
///
/// (Killing only the differential step — `F = 0` with the reference `CR` — is the
/// harsher breakage and is caught much more widely: running the whole file
/// against it turns **6 of the 9 tests** red, including
/// [`dehb_beats_random_search_at_a_matched_unit_budget`], whose ≥1.5× bar it
/// clears on only 27/32 seeds against a `0.90` gate. Verified by doing it, not
/// assumed.)
#[test]
fn a_crippled_de_loses_the_margin_the_schedule_does_not() {
    let problem = MultiFidelity::try_new_with_bowl().unwrap();
    let mut dehb_bests = Vec::new();
    let mut crippled_bests = Vec::new();
    let mut dehb_wins = 0_usize;
    let mut crippled_beats_random = 0_usize;

    for seed in SEEDS {
        let dehb =
            atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), BUDGET, seed).unwrap();
        let crippled = atune_bench::dehb_bench::run_dehb(
            &problem,
            DeKnobs::new_with_degenerate(),
            BUDGET,
            seed,
        )
        .unwrap();
        let random =
            atune_bench::dehb_bench::run_full_fidelity(&problem, SamplerKind::Random, BUDGET, seed)
                .unwrap();
        assert_matched(&dehb, &crippled);

        dehb_wins += usize::from(dehb.incumbent_true < crippled.incumbent_true);
        crippled_beats_random += usize::from(crippled.incumbent_true < random.incumbent_true);
        dehb_bests.push(dehb.incumbent_true);
        crippled_bests.push(crippled.incumbent_true);
    }

    let n = dehb_bests.len();
    assert_win_rate(
        dehb_wins,
        n,
        0.80,
        "the real DE must beat the crippled one on most seeds",
    );
    assert!(
        support::mean(&dehb_bests) * 2.0 <= support::mean(&crippled_bests),
        "the real DE's mean {:.4} must be well below the crippled one's {:.4}",
        support::mean(&dehb_bests),
        support::mean(&crippled_bests)
    );
    assert_win_rate(
        crippled_beats_random,
        n,
        0.85,
        "…and the honest half: the schedule alone still beats random",
    );
}

// ============================================================= 4. honesty checks

/// The measured limit of the claim: a **full-fidelity TPE** is the stronger
/// searcher on these cheap synthetic surfaces — on the smooth 4-D bowl decisively
/// (60/64 seeds, means `0.0281` vs `0.2389`) and on the multimodal one too
/// (DEHB takes 18/64, means `4.0593` vs `2.2140`).
///
/// Asserted in that direction on purpose. An earlier eight-seed reading of the
/// multimodal case (4/8) called it a coin flip; the wider sweep says it is not,
/// and the oracle now says what the data says. DEHB's slot in `atune` is earned
/// where a full-budget evaluation is an RL training run and only a handful fit in
/// the budget; claiming it dominates a strong model-based sampler on a cheap
/// synthetic surface would be false, and this test is what keeps the claim from
/// drifting there.
#[test]
fn a_full_fidelity_tpe_is_the_stronger_searcher_on_these_cheap_surfaces() {
    let bowl = MultiFidelity::try_new_with_bowl().unwrap();
    let mut tpe_wins = 0_usize;
    let mut dehb_bests = Vec::new();
    let mut tpe_bests = Vec::new();
    for seed in SEEDS {
        let dehb = atune_bench::dehb_bench::run_dehb(&bowl, DeKnobs::new(), BUDGET, seed).unwrap();
        let tpe = atune_bench::dehb_bench::run_full_fidelity(&bowl, SamplerKind::Tpe, BUDGET, seed)
            .unwrap();
        assert_matched(&dehb, &tpe);
        tpe_wins += usize::from(tpe.incumbent_true < dehb.incumbent_true);
        dehb_bests.push(dehb.incumbent_true);
        tpe_bests.push(tpe.incumbent_true);
    }
    let n = dehb_bests.len();
    assert_win_rate(
        tpe_wins,
        n,
        0.85,
        "on the smooth bowl full-fidelity TPE is the stronger searcher",
    );
    assert!(
        support::mean(&tpe_bests) < support::mean(&dehb_bests),
        "…on the mean too: tpe {:.4}, dehb {:.4}",
        support::mean(&tpe_bests),
        support::mean(&dehb_bests)
    );

    // On the multimodal surface DEHB stays *competitive* — it takes a real
    // minority of seeds rather than being shut out — but it does not win the
    // contest. The floor is asserted; no ceiling is, so DEHB getting better can
    // never turn this red.
    let rugged = MultiFidelity::try_new_with_rugged().unwrap();
    let mut dehb_wins = 0_usize;
    for seed in SEEDS {
        let dehb =
            atune_bench::dehb_bench::run_dehb(&rugged, DeKnobs::new(), BUDGET, seed).unwrap();
        let tpe =
            atune_bench::dehb_bench::run_full_fidelity(&rugged, SamplerKind::Tpe, BUDGET, seed)
                .unwrap();
        dehb_wins += usize::from(dehb.incumbent_true < tpe.incumbent_true);
    }
    assert_win_rate(
        dehb_wins,
        SEEDS.count(),
        0.15,
        "on the multimodal problem DEHB must stay competitive with full-fidelity TPE",
    );
}

/// The fixture is a *genuine* multi-fidelity problem and not one rigged so that
/// anything with a cheap rung wins.
///
/// - the cheap rungs really are cheap (a geometric `η = 3` ladder);
/// - the full-budget observation is **exact**, so the incumbent rule is fair;
/// - the cheap observation is informative but **not** a proxy for the answer:
///   among the best decile of configurations — the regime a search actually
///   spends its budget in — its rank correlation with the truth is ~0.67, so
///   the bottom rung cannot simply be read off.
#[test]
fn the_fixture_is_multi_fidelity_and_not_rigged() {
    let problem = MultiFidelity::try_new_with_bowl().unwrap();
    assert_eq!(problem.fidelities().unwrap(), [1, 3, 9]);
    assert_eq!(problem.min_fidelity(), 1);
    assert_eq!(problem.max_fidelity(), 9);

    // The proxy's error decays with the budget and is exactly zero at the top.
    assert_eq!(problem.decay(1), 1.0);
    assert!(problem.decay(3) < problem.decay(1));
    assert_eq!(problem.decay(9), 0.0);

    // The spend shape a multi-fidelity search has and a full-fidelity one cannot:
    // over a whole run most *evaluations* are cheap, while most *units* still go
    // to the full-budget rung — which is why the trial count and the unit count
    // tell opposite stories, and why only the unit count is a fair axis.
    let dehb = atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), BUDGET, 0).unwrap();
    assert_eq!(dehb.units_spent, BUDGET);
    assert!(
        dehb.units_at(9) * 2 > dehb.units_spent,
        "most units must go to the full budget: {} of {}",
        dehb.units_at(9),
        dehb.units_spent
    );
    assert!(
        dehb.evaluations_at(1) + dehb.evaluations_at(3) == 300
            && dehb.evaluations_at(9) == 100
            && dehb.evaluations() == 400,
        "three quarters of the evaluations must be cheap ones: {} at 1, {} at 3, {} at 9",
        dehb.evaluations_at(1),
        dehb.evaluations_at(3),
        dehb.evaluations_at(9)
    );

    let global = problem.rank_correlation(1, 500, 99);
    assert!(
        (0.80..=0.95).contains(&global),
        "the cheap rung must be informative but imperfect, Spearman = {global:.3}"
    );
    let top = problem.rank_correlation_top(1, 500, 99, 0.1);
    assert!(
        (0.45..=0.85).contains(&top),
        "among the best configurations the cheap rung must be genuinely unreliable, \
         Spearman = {top:.3}"
    );
    assert!(
        top < global,
        "the proxy must get *less* reliable as configurations get closer in truth \
         ({top:.3} vs {global:.3})"
    );

    // The multimodal fixture is a different surface, on the same ladder.
    let rugged = MultiFidelity::try_new_with_rugged().unwrap();
    assert_eq!(rugged.fidelities().unwrap(), [1, 3, 9]);
    assert_ne!(rugged.name(), problem.name());
}

// ============================================================== 5. determinism

/// Single-worker DEHB with a fixed seed reproduces its **whole** run: the same
/// schedule, the same evaluations, the same incumbent and the same unit curve.
/// A different seed moves it.
///
/// This is the honest promise for a stateful, history-dependent sampler
/// (`docs/concepts/determinism.md`) — not trial-number-indexed determinism.
#[test]
fn the_same_seed_reproduces_the_whole_run() {
    let problem = MultiFidelity::try_new_with_bowl().unwrap();
    let a = atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), 360, 4).unwrap();
    let b = atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), 360, 4).unwrap();
    assert_eq!(a, b, "same seed must reproduce the whole DEHB run");

    let c = atune_bench::dehb_bench::run_dehb(&problem, DeKnobs::new(), 360, 5).unwrap();
    assert_ne!(
        a.curve, c.curve,
        "a different study seed must move the trajectory"
    );
    // The *schedule* is seed-independent (the bracket cursor is), which is what
    // makes a matched-budget comparison across seeds meaningful.
    let fidelities_a: Vec<u64> = a.trials.iter().map(|t| t.fidelity).collect();
    let fidelities_c: Vec<u64> = c.trials.iter().map(|t| t.fidelity).collect();
    assert_eq!(fidelities_a, fidelities_c);
}
