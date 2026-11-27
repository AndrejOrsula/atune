//! Exact expected values and behavior tests for the NSGA-II sampler.
//!
//! Every operator constant below is derived **in the test body** from the
//! published formulas — never by calling the function under test
//! Where a random draw is involved the test
//! replays the *same* `ChaCha8Rng` stream (there is no closed form for `ChaCha`)
//! but applies the formula to it independently, which is what the CMA-ES expected value
//! does and what makes an equation error visible.
// Design provenance:
// `docs/project/contributing.md#numerical-validation`.

#![expect(clippy::float_cmp, reason = "tests compare exact constants")]

use super::variation::{self, GeneKind};
use super::{
    DEFAULT_CROSSOVER_ETA, DEFAULT_MUTATION_ETA, DEFAULT_POPULATION_SIZE, Individual,
    MAX_POPULATION_SIZE, MIN_POPULATION_SIZE, Nsga2, Nsga2State, Params,
};
use crate::error::Error;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::pareto::{self, Point};
use crate::sampler::genetic::{self, FitnessCache};
use crate::sampler::{Random, Sampler};
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::storage::StateBlob;
use crate::study::Direction::{self, Maximize, Minimize};
use crate::trial::{FrozenTrial, TrialMeta, TrialState};
use crate::view::StudyView;
use core::cmp;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::iter;

const STUDY: StudyId = StudyId::new(1);

/// A two-parameter continuous space on the unit square, where `from_unit` is
/// the identity — so a recorded parameter value **is** its genome coordinate and
/// an expected value can be read straight off the trial record.
fn unit_square() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap(),
    ])
    .unwrap()
}

fn view(space: &SpaceSchema, directions: Vec<Direction>) -> StudyView {
    StudyView::new(STUDY, directions, Some(space.clone()))
}

fn meta(number: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(100 + number), TrialNumber::new(number), 42)
}

/// A completed trial carrying `params` and `values`.
fn completed(number: u64, params: &Assignment, values: Vec<f64>) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(100 + number),
        TrialNumber::new(number),
        STUDY,
        0,
    );
    trial.state = TrialState::Complete;
    trial.params = params.clone();
    trial.values = Some(values);
    trial
}

fn expected_sbx_child(x1: f64, x2: f64, u: f64, eta: f64) -> f64 {
    let exponent = 1.0 / (eta + 1.0);
    let beta = if u <= 0.5 {
        (2.0 * u).powf(exponent)
    } else {
        (1.0 / (2.0 * (1.0 - u))).powf(exponent)
    };
    0.5 * ((1.0 + beta) * x1 + (1.0 - beta) * x2)
}

fn expected_polynomial_delta(u: f64, eta: f64) -> f64 {
    let exponent = 1.0 / (eta + 1.0);
    if u < 0.5 {
        (2.0 * u).powf(exponent) - 1.0
    } else {
        1.0 - (2.0 * (1.0 - u)).powf(exponent)
    }
}

// =========================================================================
// SBX — exact expected values
// =========================================================================

/// Simulated binary crossover, longhand from Deb & Agrawal (1995).
///
/// `β` and both children are recomputed in the test body for a spread of `u`
/// values that exercise **both** branches, then compared to [`sbx_child`] at
/// `1e-15`.
///
/// **Injected-error check** — fails when the `u ≤ 0.5` branch is swapped with
/// the `u > 0.5` one (the "wrong SBX beta branch" injection), when the exponent
/// is `1/(η−1)` instead of `1/(η+1)`, and when the `½` is dropped from the
/// child formula.
#[test]
fn sbx_is_the_hand_computed_child() {
    let eta = 20.0_f64;
    let (x1, x2) = (0.25_f64, 0.75_f64);

    for u in [0.0_f64, 0.1, 0.25, 0.5, 0.500_000_1, 0.75, 0.9, 0.999] {
        // The published definition, applied here and nowhere else.
        let expected = expected_sbx_child(x1, x2, u, eta);
        let got = variation::sbx_child(x1, x2, u, eta);
        assert!(
            (got - expected.clamp(0.0, 1.0)).abs() < 1e-15,
            "u = {u}: {got} != {expected}"
        );
    }

    // Two spot values worked out by hand, to catch an exponent that is right in
    // form but wrong in value.
    //   u = 0.5  → β = 1^(1/21) = 1     → c₁ = ½·(2·0.25 + 0·0.75) = 0.25 = x₁
    assert!((variation::sbx_child(x1, x2, 0.5, eta) - 0.25).abs() < 1e-15);
    //   u = 0    → β = 0                → c₁ = ½·(0.25 + 0.75) = 0.5, the midpoint
    assert!((variation::sbx_child(x1, x2, 0.0, eta) - 0.5).abs() < 1e-15);

    // `u ≤ 0.5` contracts (β ≤ 1: the child lies between the parents);
    // `u > 0.5` expands (β ≥ 1: it may leave the interval). This is the
    // property the branch split exists for, so it is asserted directly.
    let contracted = variation::sbx_child(x1, x2, 0.2, eta);
    assert!(
        (0.25..=0.75).contains(&contracted),
        "u < 0.5 must contract, got {contracted}"
    );
    let expanded = variation::sbx_child(x1, x2, 0.999_999_9, eta);
    assert!(
        expanded < 0.25,
        "u -> 1 must expand past the parents, got {expanded}"
    );

    // Identical parents give that parent back for every u — SBX has no
    // diversity to work with.
    for u in [0.0_f64, 0.3, 0.7, 0.99] {
        assert!((variation::sbx_child(0.4, 0.4, u, eta) - 0.4).abs() < 1e-15);
    }
    // A degenerate `u` cannot produce a NaN on a library path.
    assert!(variation::sbx_child(0.3, 0.8, 1.0, eta).is_finite());
    assert_eq!(variation::sbx_child(0.3, 0.8, 1.0, eta), 0.3);
}

/// The distribution index really controls the spread: a larger `η_c` pushes `β`
/// toward `1`, which places the child closer to **its own parent** `x₁`.
///
/// (Note which way this goes: `β → 1` gives `c₁ = ½·(2·x₁ + 0·x₂) = x₁`, not the
/// midpoint — the midpoint is what `β = 0`, i.e. `u = 0`, produces.)
#[test]
fn a_larger_crossover_eta_keeps_children_closer_to_their_parent() {
    let (x1, x2) = (0.2_f64, 0.8_f64);
    let tight = (variation::sbx_child(x1, x2, 0.2, 100.0) - x1).abs();
    let loose = (variation::sbx_child(x1, x2, 0.2, 2.0) - x1).abs();
    assert!(
        tight < loose,
        "eta 100 spread {tight} should be tighter than eta 2 spread {loose}"
    );
    // And β = 0 (u = 0) is exactly the parents' midpoint.
    assert!((variation::sbx_child(x1, x2, 0.0, 20.0) - 0.5).abs() < 1e-15);
}

// =========================================================================
// Polynomial mutation — exact expected values
// =========================================================================

/// Polynomial mutation, longhand from Deb & Goyal (1996).
///
/// **Injected-error check** — fails when the `u < 0.5` branch is swapped, when
/// the `−1` / `1 −` offsets are dropped (so `δ` stops being centred on zero),
/// and when the exponent is `1/(η−1)`.
#[test]
fn polynomial_mutation_is_the_hand_computed_delta() {
    let eta = 20.0_f64;

    for u in [0.0_f64, 0.1, 0.25, 0.4999, 0.5, 0.75, 0.9, 0.999] {
        let expected = expected_polynomial_delta(u, eta);
        assert!(
            (variation::polynomial_delta(u, eta) - expected).abs() < 1e-15,
            "u = {u}"
        );
    }

    // Hand-worked anchors.
    //   u = 0   → δ = 0^(1/21) − 1 = −1 (the largest possible downward jump)
    assert_eq!(variation::polynomial_delta(0.0, eta), -1.0);
    //   u = 0.5 → δ = 1 − 1^(1/21) = 0 (no perturbation at all)
    assert_eq!(variation::polynomial_delta(0.5, eta), 0.0);
    //   u → 1   → δ → 1
    assert_eq!(variation::polynomial_delta(1.0, eta), 1.0);

    // Symmetry about u = 0.5: δ(0.5+t) = −δ(0.5−t).
    for t in [0.1_f64, 0.2, 0.45] {
        let up = variation::polynomial_delta(0.5 + t, eta);
        let down = variation::polynomial_delta(0.5 - t, eta);
        assert!((up + down).abs() < 1e-15, "t = {t}: {up} vs {down}");
    }
    // δ never leaves [−1, 1].
    for u in [0.0_f64, 0.01, 0.3, 0.5, 0.7, 0.99, 1.0] {
        assert!((-1.0..=1.0).contains(&variation::polynomial_delta(u, eta)));
    }
}

// =========================================================================
// The operators driven by a real RNG stream
// =========================================================================

/// [`crossover`] and [`mutate`] against a **hand-rolled reference stream**: the
/// same `ChaCha8Rng`, the documented draw order, and the formulas applied
/// independently in the test body.
///
/// These expected values check the *composition* — which draw feeds which
/// formula — rather than the formulas alone.
///
/// **Injected-error check** — fails when the SBX branch is swapped, when the
/// mutation branch is swapped, when the mutation loop short-circuits its second
/// draw (the RNG stream then desynchronises, exactly the defect DEHB's
/// `crossover_bin` documents), and when a categorical gene is blended instead of
/// copied.
/// The documented crossover stream: one draw per gene, SBX for a numeric
/// gene and a swap coin for a categorical one.
fn reference_crossover(
    rng: &mut ChaCha8Rng,
    kinds: &[GeneKind],
    parent_a: &[f64],
    parent_b: &[f64],
    eta_c: f64,
    swap: f64,
) -> Vec<f64> {
    let mut expected: Vec<f64> = Vec::new();
    for (index, kind) in kinds.iter().enumerate() {
        let u = rng.random::<f64>();
        let (x1, x2) = (parent_a[index], parent_b[index]);
        expected.push(match kind {
            GeneKind::Numeric => expected_sbx_child(x1, x2, u, eta_c).clamp(0.0, 1.0),
            GeneKind::Categorical => {
                if u < swap {
                    x2
                } else {
                    x1
                }
            }
        });
    }
    expected
}

/// The documented mutation stream over `expected`.
fn reference_mutation(
    rng: &mut ChaCha8Rng,
    kinds: &[GeneKind],
    expected: &mut [f64],
    eta_m: f64,
    rate: f64,
) {
    // Mutation: exactly two draws per gene, whether or not the coin fires.
    for (index, kind) in kinds.iter().enumerate() {
        let coin = rng.random::<f64>();
        let u = rng.random::<f64>();
        if coin >= rate {
            continue;
        }
        let delta = expected_polynomial_delta(u, eta_m);
        expected[index] = match kind {
            GeneKind::Numeric => (expected[index] + delta).clamp(0.0, 1.0),
            GeneKind::Categorical => u,
        };
    }
}

#[test]
fn crossover_and_mutation_follow_the_documented_rng_stream() {
    let kinds = [
        GeneKind::Numeric,
        GeneKind::Categorical,
        GeneKind::Numeric,
        GeneKind::Categorical,
    ];
    let parent_a = [0.10, 0.20, 0.30, 0.40];
    let parent_b = [0.90, 0.80, 0.70, 0.60];
    let eta_c = DEFAULT_CROSSOVER_ETA;
    let eta_m = DEFAULT_MUTATION_ETA;
    let swap = 0.5_f64;
    let rate = 1.0 / 4.0;

    // ---- the reference, computed here from the documented stream ----------
    let mut reference_rng = ChaCha8Rng::seed_from_u64(20_260_721);
    let mut expected = reference_crossover(
        &mut reference_rng,
        &kinds,
        &parent_a,
        &parent_b,
        eta_c,
        swap,
    );
    reference_mutation(&mut reference_rng, &kinds, &mut expected, eta_m, rate);

    // ---- the production path ---------------------------------------------
    let mut rng = ChaCha8Rng::seed_from_u64(20_260_721);
    let mut child = variation::crossover(&parent_a, &parent_b, &kinds, eta_c, swap, &mut rng);
    variation::mutate(&mut child, &kinds, eta_m, rate, &mut rng);

    for (index, (got, want)) in child.iter().zip(&expected).enumerate() {
        assert!((got - want).abs() < 1e-15, "gene {index}: {got} != {want}");
    }

    // The stream position afterwards is a function of `d` alone: one draw per
    // gene for crossover plus two per gene for mutation.
    assert_eq!(
        rng.random::<u64>(),
        reference_rng.random::<u64>(),
        "crossover + mutation must consume exactly 3d draws"
    );
}

/// A categorical gene is copied whole from one parent, never blended.
#[test]
fn a_categorical_gene_is_never_blended() {
    let kinds = [GeneKind::Categorical; 8];
    let a = [0.1_f64; 8];
    let b = [0.9_f64; 8];
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let child = variation::crossover(&a, &b, &kinds, DEFAULT_CROSSOVER_ETA, 0.5, &mut rng);
    for gene in child {
        assert!(
            gene == 0.1 || gene == 0.9,
            "a categorical child must be one parent's value, got {gene}"
        );
    }

    // swap = 0 always keeps parent A; swap = 1 always takes parent B.
    let mut rng = ChaCha8Rng::seed_from_u64(6);
    assert_eq!(
        variation::crossover(&a, &b, &kinds, DEFAULT_CROSSOVER_ETA, 0.0, &mut rng),
        a.to_vec()
    );
    let mut rng = ChaCha8Rng::seed_from_u64(6);
    assert_eq!(
        variation::crossover(&a, &b, &kinds, DEFAULT_CROSSOVER_ETA, 1.0, &mut rng),
        b.to_vec()
    );
}

/// Mutation stays inside the unit hypercube and honours its rate.
#[test]
fn mutation_respects_its_rate_and_the_unit_bounds() {
    let kinds = [GeneKind::Numeric; 6];

    // rate 0: nothing changes, but the stream still advances by 2d.
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let mut child = vec![0.5; 6];
    variation::mutate(&mut child, &kinds, DEFAULT_MUTATION_ETA, 0.0, &mut rng);
    assert_eq!(child, vec![0.5; 6]);

    // rate 1: every gene moves (δ = 0 only at exactly u = 0.5, measure zero).
    let mut rng = ChaCha8Rng::seed_from_u64(12);
    let mut child = vec![0.5; 6];
    variation::mutate(&mut child, &kinds, DEFAULT_MUTATION_ETA, 1.0, &mut rng);
    assert!(child.iter().all(|gene| (0.0..=1.0).contains(gene)));
    assert!(child.iter().any(|gene| (*gene - 0.5).abs() > 0.0));

    // Extreme genes are clamped back in, never pushed out.
    let mut rng = ChaCha8Rng::seed_from_u64(13);
    let mut edges = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    variation::mutate(&mut edges, &kinds, DEFAULT_MUTATION_ETA, 1.0, &mut rng);
    assert!(edges.iter().all(|gene| (0.0..=1.0).contains(gene)));
}

/// A uniform initial individual is reproducible and inside the cube.
#[test]
fn a_random_unit_vector_is_reproducible_and_in_range() {
    let mut a = ChaCha8Rng::seed_from_u64(3);
    let mut b = ChaCha8Rng::seed_from_u64(3);
    let va = variation::random_unit_vector(&mut a, 5);
    assert_eq!(va, variation::random_unit_vector(&mut b, 5));
    assert!(va.iter().all(|gene| (0.0..1.0).contains(gene)));
}

// =========================================================================
// Selection
// =========================================================================

/// The crowded-comparison operator: rank first, crowding distance as the
/// tie-break.
///
/// The expected winner is re-derived in the test body by replaying the two
/// draws and applying the definition, over a population of five with a mix of
/// ranks and distances — so a flipped comparison shows up on some seed rather
/// than being masked by the draws landing on the same candidate (which they do,
/// legitimately: the tournament samples **with replacement**).
///
/// **Injected-error check** — fails when the rank comparison is flipped
/// (`rank_a > rank_b`), when the crowding tie-break is flipped, and when the
/// crowding tie-break is dropped altogether (which is Optuna's behaviour, and
/// what this deliberately improves on).
#[test]
fn the_tournament_prefers_lower_rank_then_larger_crowding() {
    let rank = [0_usize, 0, 1, 1, 2];
    let crowding = [f64::INFINITY, 0.4, 2.0, 0.1, 9.9];
    let n = rank.len();

    let mut distinct_draws = 0_u32;
    for seed in 0..256_u64 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let picked = variation::binary_tournament(&rank, &crowding, &mut rng).unwrap();

        // Replay the same two draws, then apply the definition independently.
        let mut reference = ChaCha8Rng::seed_from_u64(seed);
        let first = reference.random_range(0..n);
        let second = reference.random_range(0..n);
        if first != second {
            distinct_draws += 1;
        }
        let expected = if rank[first] != rank[second] {
            if rank[first] < rank[second] {
                first
            } else {
                second
            }
        } else if crowding[first] > crowding[second] {
            first
        } else {
            second
        };
        assert_eq!(picked, expected, "seed {seed}: draws {first}, {second}");
    }
    assert!(
        distinct_draws > 150,
        "the seeds must actually exercise distinct draws, got {distinct_draws}"
    );

    // A **complete tie** (equal rank, equal crowding) goes to the *second* draw,
    // which is what `crowded_better`'s strict `>` produces and what the operator
    // documents. Nothing pinned this before: the fixture above never ties two
    // *distinct* candidates, and a tie between a candidate and itself is
    // unobservable. It is not a corner case either — every front boundary scores
    // `∞` and a front of one or two is all boundary, so equal-rank
    // equal-distance pairs are the common case.
    let tied_rank = [0_usize, 0, 0, 0];
    let tied_crowding = [f64::INFINITY; 4];
    let mut observed_ties = 0_u32;
    for seed in 0..256_u64 {
        let mut reference = ChaCha8Rng::seed_from_u64(seed);
        let first = reference.random_range(0..4_usize);
        let second = reference.random_range(0..4_usize);
        if first == second {
            continue;
        }
        observed_ties += 1;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        assert_eq!(
            variation::binary_tournament(&tied_rank, &tied_crowding, &mut rng),
            Some(second),
            "seed {seed}: a complete tie must go to the second draw ({first} vs {second})"
        );
    }
    assert!(
        observed_ties > 150,
        "the tie fixture must actually draw distinct candidates, got {observed_ties}"
    );

    // An empty population selects nobody rather than panicking on `0..0`.
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    assert_eq!(variation::binary_tournament(&[], &[], &mut rng), None);

    // Exactly two `random_range` draws, whatever the outcome.
    let mut actual = ChaCha8Rng::seed_from_u64(77);
    let _ = variation::binary_tournament(&[0, 0, 0, 0], &[1.0, 1.0, 1.0, 1.0], &mut actual);
    let mut expected = ChaCha8Rng::seed_from_u64(77);
    let _ = expected.random_range(0..4_usize);
    let _ = expected.random_range(0..4_usize);
    assert_eq!(actual.random::<u64>(), expected.random::<u64>());
}

/// Crowding distance is measured **within each front**, never over the pooled
/// population — hand-calculated values from a population whose two answers differ.
///
/// Six points, minimise/minimise, in two fronts:
///
/// | index | f1 | f2 | front |
/// |---|---|---|---|
/// | 0 `A` | 0 | 10 | 0 |
/// | 1 `B` | 5 | 5 | 0 |
/// | 2 `C` | 10 | 0 | 0 |
/// | 3 `D` | 6 | 11 | 1 |
/// | 4 `F` | 8 | 8 | 1 |
/// | 5 `E` | 11 | 6 | 1 |
///
/// (`B` dominates all of `D`, `F`, `E`; within each triple the members are
/// mutual trade-offs.)
///
/// **Per front** — front 0's ranges are `10` in both objectives, so `A` and `C`
/// are boundaries (`∞`) and `B` scores `(10−0)/10 + (10−0)/10 = 2`. Front 1's
/// ranges are `5` in both, so `D` and `E` are boundaries and `F` scores
/// `(11−6)/5 + (11−6)/5 = 2`.
///
/// **Pooled** (what a global computation would give) — the ranges become `11`;
/// only `A`, `C`, `D`, `E` stay boundaries, and the two interior points score
/// `B = 6/11 + 6/11 = 12/11 ≈ 1.09` and `F = 4/11 + 4/11 = 8/11 ≈ 0.73`. Both
/// numbers differ from the per-front answer, which is what makes this test able
/// to tell the two apart.
///
/// **Injected-error check** — these values catch measuring crowding
/// over the pooled population instead of per front. That defect shipped in this
/// sampler's first draft and **every other test stayed green**, the failure mode
/// only an exact value check catches; it is caught here and nowhere else.
#[test]
fn crowding_is_measured_within_each_front_not_over_the_pool() {
    let values = [
        [0.0, 10.0],
        [5.0, 5.0],
        [10.0, 0.0],
        [6.0, 11.0],
        [8.0, 8.0],
        [11.0, 6.0],
    ];
    let points: Vec<Point<'_>> = values
        .iter()
        .map(|v| Point::new_with_unconstrained(v))
        .collect();
    let (ranks, crowding) = super::rank_and_crowd(&points, &[Minimize, Minimize]);

    assert_eq!(ranks, vec![0, 0, 0, 1, 1, 1]);

    // The per-front answer, re-derived above.
    let expected = [
        f64::INFINITY,
        (10.0 - 0.0) / 10.0 + (10.0 - 0.0) / 10.0,
        f64::INFINITY,
        f64::INFINITY,
        (11.0 - 6.0) / 5.0 + (11.0 - 6.0) / 5.0,
        f64::INFINITY,
    ];
    assert_eq!(expected[1], 2.0);
    assert_eq!(expected[4], 2.0);
    for (index, (got, want)) in crowding.iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-12 || (got.is_infinite() && want.is_infinite()),
            "crowding[{index}]: {got} != {want}"
        );
    }

    // …and the pooled answer, which this must *not* be.
    let pooled = pareto::crowding_distance(&points, &[0, 1, 2, 3, 4, 5], 2);
    assert!((pooled[1] - 12.0 / 11.0).abs() < 1e-12, "{}", pooled[1]);
    assert!((pooled[4] - 8.0 / 11.0).abs() < 1e-12, "{}", pooled[4]);
    assert!(
        (crowding[1] - pooled[1]).abs() > 0.5 && (crowding[4] - pooled[4]).abs() > 0.5,
        "the two computations must genuinely disagree for this test to bite"
    );
}

/// The whole breeding step checked against exact expected values: a **known** elite, the documented
/// RNG stream replayed by hand, and the child re-derived from the published
/// formulas — tournament selection, SBX and polynomial mutation composed.
///
/// These multi-step values check the sequence: they pin
/// not only each operator but *which* population statistic feeds selection and
/// *in what order* the draws are consumed.
///
/// **Injected-error check** — fails when crowding is measured over the pool
/// instead of per front, when either tournament comparison is flipped, when
/// either variation branch is swapped, and when the mutation loop
/// short-circuits its second draw.
#[test]
fn breeding_one_child_is_the_hand_worked_composition() {
    // A two-gene elite of four, with two fronts. Genome coordinates are chosen
    // distinct so a mis-selected parent changes the answer.
    let member = |g0: f64, g1: f64, f0: f64, f1: f64| Individual {
        genes: vec![g0, g1],
        values: vec![f0, f1],
        constraints: Vec::new(),
    };
    let state = Nsga2State {
        population_size: 4,
        dim: 2,
        n_objectives: 2,
        generation: 1,
        elite: vec![
            member(0.10, 0.90, 0.0, 10.0), // front 0, boundary
            member(0.30, 0.70, 5.0, 5.0),  // front 0, interior
            member(0.50, 0.50, 10.0, 0.0), // front 0, boundary
            member(0.70, 0.30, 8.0, 8.0),  // front 1, alone
        ],
        offspring: Vec::new(),
        pending: BTreeMap::new(),
    };
    let space = unit_square();
    let directions = [Minimize, Minimize];
    let params = Params {
        population_size: 4,
        crossover_eta: DEFAULT_CROSSOVER_ETA,
        mutation_eta: DEFAULT_MUTATION_ETA,
        swapping_prob: super::DEFAULT_SWAPPING_PROB,
        mutation_rate: None,
    };

    // ---- the reference, derived here ---------------------------------------
    // Fronts: {0, 1, 2} then {3}. Per-front crowding: 0 and 2 are boundaries
    // (∞), 1 scores (10−0)/10 + (10−0)/10 = 2, and 3 is alone in its front so it
    // is also ∞ (a front of one is all boundary).
    let ranks = [0_usize, 0, 0, 1];
    let crowding = [f64::INFINITY, 2.0, f64::INFINITY, f64::INFINITY];

    let mut reference = ChaCha8Rng::seed_from_u64(20_260_722);
    let pick = |rng: &mut ChaCha8Rng| {
        let a = rng.random_range(0..4_usize);
        let b = rng.random_range(0..4_usize);
        let better = match ranks[a].cmp(&ranks[b]) {
            cmp::Ordering::Less => true,
            cmp::Ordering::Greater => false,
            cmp::Ordering::Equal => crowding[a] > crowding[b],
        };
        if better { a } else { b }
    };
    let first = pick(&mut reference);
    let second = pick(&mut reference);
    let parent_a = state.elite[first].genes.clone();
    let parent_b = state.elite[second].genes.clone();

    let mut expected: Vec<f64> = Vec::new();
    for gene in 0..2_usize {
        let u = reference.random::<f64>();
        let child = expected_sbx_child(parent_a[gene], parent_b[gene], u, DEFAULT_CROSSOVER_ETA);
        expected.push(child.clamp(0.0, 1.0));
    }
    for gene in &mut expected {
        let coin = reference.random::<f64>();
        let u = reference.random::<f64>();
        if coin >= 0.5 {
            continue; // rate = 1/d = 1/2
        }
        let delta = expected_polynomial_delta(u, DEFAULT_MUTATION_ETA);
        *gene = (*gene + delta).clamp(0.0, 1.0);
    }

    // ---- the production path ------------------------------------------------
    let mut rng = ChaCha8Rng::seed_from_u64(20_260_722);
    let child = state.breed(
        &params,
        &space,
        &directions,
        &FitnessCache::default(),
        &mut rng,
    );

    assert_eq!(child.len(), 2);
    for (gene, (got, want)) in child.iter().zip(&expected).enumerate() {
        assert!((got - want).abs() < 1e-15, "gene {gene}: {got} != {want}");
    }
    // The stream position afterwards: 2 tournaments (4 draws) + d + 2d.
    assert_eq!(rng.random::<u64>(), reference.random::<u64>());
}

// =========================================================================
// Elitist survival — hand-calculated expected values
// =========================================================================

/// The survival step, worked out by hand on a pool the doc comment ranks
/// explicitly.
///
/// Population size 4. The elite (indices 0–3 of the pool) and the offspring
/// (indices 4–7), all minimise/minimise:
///
/// | pool | f1 | f2 | note |
/// |---|---|---|---|
/// | 0 | 4 | 4 | elite, mediocre |
/// | 1 | 5 | 5 | elite, worst |
/// | 2 | 0 | 9 | elite, extreme in f1 |
/// | 3 | 9 | 0 | elite, extreme in f2 |
/// | 4 | 1 | 8 | child |
/// | 5 | 2 | 7 | child |
/// | 6 | 3 | 6 | child |
/// | 7 | 8 | 8 | child, dominated by 0 |
///
/// Front 0 is the staircase `{2(0,9), 4(1,8), 5(2,7), 6(3,6), 0(4,4), 3(9,0)}`
/// — six mutually non-dominating points (each trades f1 against f2). That is
/// more than the population of 4, so the front is **truncated by crowding
/// distance**, computed over those six:
///
/// sorted by f1: `2(0,9), 4(1,8), 5(2,7), 6(3,6), 0(4,4), 3(9,0)`; ranges are
/// `f1: 9 − 0 = 9` and `f2: 9 − 0 = 9`. Boundaries `2` and `3` get `∞`.
/// Interior:
///
/// ```text
/// d(4) = (2−0)/9 + (9−7)/9 = 4/9  ≈ 0.4444
/// d(5) = (3−1)/9 + (8−6)/9 = 4/9  ≈ 0.4444
/// d(6) = (4−2)/9 + (7−4)/9 = 5/9  ≈ 0.5556
/// d(0) = (9−3)/9 + (6−0)/9 = 12/9 ≈ 1.3333
/// ```
///
/// Taking the four largest: `2(∞)`, `3(∞)`, `0(1.333)`, then `6(0.556)`. So the
/// survivors are pool indices `{0, 2, 3, 6}` and the generation counter
/// advances by one.
///
/// **Injected-error check** — fails when the truncation sorts by *increasing*
/// crowding distance (survivors become `{2, 3, 4, 5}` — the two ties would win
/// instead of `0` and `6`), when the infinite boundary values are omitted (`2`
/// and `3` drop out, collapsing the front's extremes), and when parents are not
/// pooled with the offspring (elitism lost).
#[test]
fn elitist_survival_is_the_hand_worked_truncation() {
    let individual = |f1: f64, f2: f64| Individual {
        genes: vec![f1 / 10.0, f2 / 10.0],
        values: vec![f1, f2],
        constraints: Vec::new(),
    };
    let mut state = Nsga2State {
        population_size: 4,
        dim: 2,
        n_objectives: 2,
        generation: 7,
        elite: vec![
            individual(4.0, 4.0),
            individual(5.0, 5.0),
            individual(0.0, 9.0),
            individual(9.0, 0.0),
        ],
        offspring: vec![
            individual(1.0, 8.0),
            individual(2.0, 7.0),
            individual(3.0, 6.0),
            individual(8.0, 8.0),
        ],
        pending: BTreeMap::new(),
    };

    state.survive(&[Minimize, Minimize]);

    let survivors: Vec<Vec<f64>> = state
        .elite
        .iter()
        .map(|member| member.values.clone())
        .collect();
    assert_eq!(
        survivors,
        vec![
            vec![4.0, 4.0], // pool 0
            vec![0.0, 9.0], // pool 2
            vec![9.0, 0.0], // pool 3
            vec![3.0, 6.0], // pool 6
        ],
        "the hand-worked survivors, in pool order"
    );
    assert_eq!(state.generation, 8);
    assert_eq!(state.offspring, [] as [Individual; 0]);
}

/// The splitting front's **tie-break direction**, pinned — the one operator the
/// expected values above cannot show.
///
/// `elitist_survival_is_the_hand_worked_truncation` never observes it: its
/// splitting front does tie (`d(4) = d(5) = 4/9`) but *both* tied members are cut,
/// so reversing the index tie-break leaves it green. This test puts a tie **at
/// the cut**, where the direction decides who lives, and asserts the exact
/// survivor set.
///
/// # Part 1 — a tie between an incumbent and a challenger
///
/// Population size 4, all minimise/minimise, the pool a five-point staircase in
/// which every member is non-dominated:
///
/// | pool | f1 | f2 | origin |
/// |---|---|---|---|
/// | 0 | 0 | 10 | elite |
/// | 1 | 2 | 8 | elite |
/// | 2 | 5 | 5 | child |
/// | 3 | 8 | 2 | child |
/// | 4 | 10 | 0 | child |
///
/// Both ranges are `10`, so the boundaries `0` and `4` score `∞` and the interior
/// scores, summed over the two objectives:
///
/// ```text
/// d(1) = (5−0)/10 + (5−0)/10  = 1.0
/// d(2) = (8−2)/10 + (8−2)/10  = 1.2
/// d(3) = (10−5)/10 + (10−5)/10 = 1.0
/// ```
///
/// Four survivors from five: `0(∞)`, `4(∞)`, `2(1.2)`, and then **a tie at 1.0
/// between pool 1 (an elite) and pool 3 (a child)**. The documented rule —
/// parents come first in the pool, so a tie resolves to the incumbent — makes the
/// survivors `{0, 1, 2, 4}`, and pool 3 is the one cut.
///
/// # Part 2 — a whole front of identical objective vectors
///
/// Four individuals with the *same* objectives are all mutually non-dominated and
/// all score crowding `0` (every objective's range across the front is zero, so
/// it carries no diversity information). The entire ordering is then the
/// tie-break, and a population of 2 keeps the two elite.
///
/// **Injected-error check** — reversing the index tie-break in `survive`
/// (`front.get(*b).cmp(&front.get(*a))`) turns part 1's survivors into
/// `{0, 2, 3, 4}` and part 2's into the two children. Verified: both assertions
/// fail under that injection, and every other test in the crate stays green.
#[test]
fn elitist_truncation_breaks_a_crowding_tie_toward_the_incumbent() {
    let individual = |f1: f64, f2: f64| Individual {
        genes: vec![f1 / 10.0, f2 / 10.0],
        values: vec![f1, f2],
        constraints: Vec::new(),
    };

    // The distances, re-derived here from the definition rather than from the
    // production function, so the tie is a fact of the fixture and not of the
    // code under test.
    let crowd = |left: f64, right: f64| (right - left) / 10.0 + (right - left) / 10.0;
    assert_eq!(crowd(0.0, 5.0), 1.0, "d(1)");
    assert_eq!(crowd(2.0, 8.0), 1.2, "d(2)");
    assert_eq!(crowd(5.0, 10.0), 1.0, "d(3)");

    let mut state = Nsga2State {
        population_size: 4,
        dim: 2,
        n_objectives: 2,
        generation: 0,
        elite: vec![individual(0.0, 10.0), individual(2.0, 8.0)],
        offspring: vec![
            individual(5.0, 5.0),
            individual(8.0, 2.0),
            individual(10.0, 0.0),
        ],
        pending: BTreeMap::new(),
    };
    state.survive(&[Minimize, Minimize]);
    let survivors: Vec<Vec<f64>> = state
        .elite
        .iter()
        .map(|member| member.values.clone())
        .collect();
    assert_eq!(
        survivors,
        vec![
            vec![0.0, 10.0], // pool 0, boundary
            vec![2.0, 8.0],  // pool 1, the incumbent of the 1.0 tie
            vec![5.0, 5.0],  // pool 2, the largest interior distance
            vec![10.0, 0.0], // pool 4, boundary
        ],
        "the 1.0 tie must resolve to the lower pool index (the incumbent parent)"
    );

    // Part 2: a front of four identical vectors — pure tie-break.
    let clone_of = |gene: f64| Individual {
        genes: vec![gene],
        values: vec![1.0, 1.0],
        constraints: Vec::new(),
    };
    let mut flat = Nsga2State {
        population_size: 2,
        dim: 1,
        n_objectives: 2,
        generation: 0,
        elite: vec![clone_of(0.1), clone_of(0.2)],
        offspring: vec![clone_of(0.3), clone_of(0.4)],
        pending: BTreeMap::new(),
    };
    flat.survive(&[Minimize, Minimize]);
    let genes: Vec<Vec<f64>> = flat
        .elite
        .iter()
        .map(|member| member.genes.clone())
        .collect();
    assert_eq!(
        genes,
        vec![vec![0.1], vec![0.2]],
        "with nothing to choose between them the two parents keep their places"
    );
}

/// **A `Maximize` direction really reaches the survival step.**
///
/// Nothing else pins it: replacing `directions` with `vec![Minimize; n]` inside
/// [`Nsga2State::survive`] leaves every other test in the crate, the
/// `multi_objective` integration test and the whole `atune_bench` release suite
/// green, because every one of their fixtures minimises everything.
///
/// The pool, with **objective 0 maximised** and objective 1 minimised:
///
/// | pool | f1 | f2 | origin |
/// |---|---|---|---|
/// | 0 | 10 | 0 | elite — best in *both* senses |
/// | 1 | 0 | 10 | elite — worst in both |
/// | 2 | 5 | 5 | child |
/// | 3 | 6 | 4 | child |
///
/// Under `[Maximize, Minimize]` the pool is a **chain**: `0` dominates
/// everything, `3` dominates `2` and `1`, `2` dominates `1`. The fronts are
/// therefore `[0], [3], [2], [1]` and a population of 2 keeps `{0, 3}`.
///
/// Under the all-`Minimize` reading the same four points are *mutually
/// non-dominated* (each trades f1 against f2), so they form one front, and
/// truncation by crowding keeps the two boundary points `{0, 1}` — a different
/// answer, which is what makes this test able to fail.
///
/// **Injected-error check** — verified to fail (survivors become
/// `[(10,0), (0,10)]`) when `survive` is passed an all-`Minimize` direction
/// vector.
#[test]
fn survival_ranks_a_maximized_objective_in_its_own_direction() {
    let individual = |f1: f64, f2: f64| Individual {
        genes: vec![f1 / 10.0, f2 / 10.0],
        values: vec![f1, f2],
        constraints: Vec::new(),
    };
    let pool = || Nsga2State {
        population_size: 2,
        dim: 2,
        n_objectives: 2,
        generation: 0,
        elite: vec![individual(10.0, 0.0), individual(0.0, 10.0)],
        offspring: vec![individual(5.0, 5.0), individual(6.0, 4.0)],
        pending: BTreeMap::new(),
    };
    let values = |state: &Nsga2State| -> Vec<Vec<f64>> {
        state
            .elite
            .iter()
            .map(|member| member.values.clone())
            .collect()
    };

    let mut mixed = pool();
    mixed.survive(&[Maximize, Minimize]);
    assert_eq!(
        values(&mixed),
        vec![vec![10.0, 0.0], vec![6.0, 4.0]],
        "maximising objective 0 makes the pool a chain, and the top two survive"
    );

    let mut minimised = pool();
    minimised.survive(&[Minimize, Minimize]);
    assert_eq!(
        values(&minimised),
        vec![vec![10.0, 0.0], vec![0.0, 10.0]],
        "minimising both makes one front, and the two boundary points survive"
    );
    assert_ne!(
        values(&mixed),
        values(&minimised),
        "the two readings must disagree, or this test cannot see the direction"
    );
}

/// Elitism proper: a parent better than every child survives the generation.
#[test]
fn elitism_keeps_a_parent_that_beats_every_child() {
    let individual = |f1: f64, f2: f64| Individual {
        genes: vec![0.5, 0.5],
        values: vec![f1, f2],
        constraints: Vec::new(),
    };
    let mut state = Nsga2State {
        population_size: 2,
        dim: 2,
        n_objectives: 2,
        generation: 0,
        elite: vec![individual(0.0, 0.0), individual(9.0, 9.0)],
        offspring: vec![individual(5.0, 5.0), individual(6.0, 6.0)],
        pending: BTreeMap::new(),
    };
    state.survive(&[Minimize, Minimize]);
    assert_eq!(state.elite.len(), 2);
    assert!(
        state
            .elite
            .iter()
            .any(|member| member.values == vec![0.0, 0.0]),
        "the dominating parent must survive"
    );
}

/// Survival is feasibility-first when constraints are in play.
#[test]
fn survival_prefers_feasible_individuals() {
    let member = |f1: f64, constraint: f64| Individual {
        genes: vec![0.5],
        values: vec![f1],
        constraints: vec![constraint],
    };
    let mut state = Nsga2State {
        population_size: 2,
        dim: 1,
        n_objectives: 1,
        generation: 0,
        // The two best objectives violate; the two worst are feasible.
        elite: vec![member(0.0, 5.0), member(1.0, 3.0)],
        offspring: vec![member(8.0, -1.0), member(9.0, -1.0)],
        pending: BTreeMap::new(),
    };
    state.survive(&[Minimize]);
    let survivors: Vec<f64> = state
        .elite
        .iter()
        .filter_map(|member| member.values.first().copied())
        .collect();
    assert_eq!(
        survivors,
        vec![8.0, 9.0],
        "feasibility outranks the objective"
    );
}

// =========================================================================
// The sampler as a whole
// =========================================================================

#[test]
fn construction_validates_the_population_size() {
    assert_eq!(Nsga2::new().population_size(), DEFAULT_POPULATION_SIZE);
    assert_eq!(Nsga2::default().population_size(), DEFAULT_POPULATION_SIZE);
    assert_eq!(Nsga2::new().crossover_eta(), DEFAULT_CROSSOVER_ETA);
    assert_eq!(Nsga2::new().mutation_eta(), DEFAULT_MUTATION_ETA);
    assert_eq!(Nsga2::new().generation(), 0);
    assert_eq!(Nsga2::new().elite_values(), [] as [Vec<f64>; 0]);

    Nsga2::try_new_with_population_size(MIN_POPULATION_SIZE).unwrap();
    Nsga2::try_new_with_population_size(MAX_POPULATION_SIZE).unwrap();
    for bad in [0, 1, MAX_POPULATION_SIZE + 1] {
        assert!(
            matches!(
                Nsga2::try_new_with_population_size(bad),
                Err(Error::InvalidSpace(_))
            ),
            "population {bad} must be refused"
        );
    }

    // Builder knobs clamp rather than poison the operators.
    let tuned = Nsga2::new()
        .with_crossover_eta(f64::NAN)
        .with_mutation_eta(-1.0)
        .with_swapping_prob(5.0)
        .with_mutation_rate(f64::INFINITY);
    assert_eq!(tuned.crossover_eta(), DEFAULT_CROSSOVER_ETA);
    assert_eq!(tuned.mutation_eta(), DEFAULT_MUTATION_ETA);
    assert_eq!(tuned.swapping_prob(), 1.0);
}

/// Gene kinds follow the distribution kind, not the value type.
#[test]
fn gene_kinds_split_numeric_from_categorical() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new(
            "a",
            Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "b",
            Distribution::try_new_with_stepped_int(0, 100, 5).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "c",
            Distribution::try_new_with_categorical_labels(["adam", "sgd"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("d", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        genetic::gene_kinds(&space),
        vec![
            GeneKind::Numeric,
            GeneKind::Numeric,
            GeneKind::Categorical,
            GeneKind::Categorical,
        ]
    );
}

/// Every sampled value lands on its declared support, for every distribution
/// kind — the property `from_unit` guarantees and this sampler relies on.
#[test]
fn every_sampled_value_is_in_its_support() {
    let space = SpaceSchema::try_new([
        ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "batch",
            Distribution::try_new_with_log_int(16, 512).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "steps",
            Distribution::try_new_with_stepped_int(0, 100, 7).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rms"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap();
    let view = view(&space, vec![Minimize, Maximize]);
    let sampler = Nsga2::try_new_with_population_size(4).unwrap();

    // Told back as they go, so the loop covers the *bred* path (generations 1+)
    // and not only the uniform initial population.
    for number in 0..20 {
        let assignment = sampler
            .sample_relative(&view, &meta(number), &space)
            .unwrap();
        assert_eq!(assignment.len(), space.len());
        for spec in &space {
            let value = assignment.get(spec.name()).unwrap();
            assert!(
                spec.distribution().contains(value),
                "{}={value} is outside {:?}",
                spec.name(),
                spec.distribution()
            );
        }
        #[expect(clippy::cast_precision_loss, reason = "a small test trial number")]
        let objectives = vec![number as f64, -(number as f64)];
        sampler
            .after_trial(&view, &completed(number, &assignment, objectives))
            .unwrap();
    }
    assert!(sampler.generation() >= 4, "the bred path really ran");
}

/// A define-by-run study (no declared space) falls through to the independent
/// uniform draw, and a drifted dimension falls back to `Random` rather than
/// mis-indexing the genome.
#[test]
fn a_spaceless_or_drifted_study_falls_back_cleanly() {
    let sampler = Nsga2::try_new_with_population_size(4).unwrap();
    let empty = StudyView::new(STUDY, vec![Minimize], None);
    assert!(sampler.infer_relative_space(&empty).unwrap().is_empty());
    assert!(
        sampler
            .sample_relative(&empty, &meta(0), &SpaceSchema::new())
            .unwrap()
            .is_empty()
    );

    // Establish dim = 2, then hand it a 1-parameter space.
    let two = unit_square();
    let view_two = view(&two, vec![Minimize, Minimize]);
    sampler.sample_relative(&view_two, &meta(0), &two).unwrap();

    let one = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let drifted = sampler
        .sample_relative(&view(&one, vec![Minimize, Minimize]), &meta(1), &one)
        .unwrap();
    assert_eq!(drifted.len(), 1);
    let expected = Random::new()
        .draw(meta(1).sampler_seed, "x", one.distribution("x").unwrap())
        .unwrap();
    assert_eq!(
        drifted.get("x"),
        Some(&expected),
        "a drifted dimension must fall back to exactly Random's draw"
    );
}

/// The evaluated-is-the-bred guard.
#[test]
fn the_bred_config_guard_rejects_a_template_trial() {
    let space = unit_square();
    let genes = vec![0.25, 0.75];
    let mut params = Assignment::new();
    params.insert("x", ParamValue::F64(0.25));
    params.insert("y", ParamValue::F64(0.75));
    assert!(genetic::evaluated_the_bred_config(&space, &params, &genes));

    // A template overrode one parameter: the trial did not evaluate the bred
    // point, so it must not be admitted.
    let mut overridden = params.clone();
    overridden.insert("x", ParamValue::F64(0.9));
    assert!(!genetic::evaluated_the_bred_config(
        &space,
        &overridden,
        &genes
    ));

    // A missing parameter, and a genome of the wrong length.
    let mut missing = Assignment::new();
    missing.insert("x", ParamValue::F64(0.25));
    assert!(!genetic::evaluated_the_bred_config(
        &space, &missing, &genes
    ));
    assert!(!genetic::evaluated_the_bred_config(
        &space,
        &params,
        &[0.25]
    ));
}

/// A trial whose parameters were fixed by a template must not be recorded as
/// the fitness of the genome the sampler bred — the interaction bug first found in DEHB,
/// checked end to end through the real seam.
#[test]
fn a_template_trial_never_poisons_the_population() {
    let space = unit_square();
    let view = view(&space, vec![Minimize, Minimize]);

    // Two trials whose parameters the loop's template chain overrode with a
    // warm start: nothing is admitted, so the generation never closes.
    let poisoned = Nsga2::try_new_with_population_size(2).unwrap();
    for number in 0..2_u64 {
        let bred = poisoned
            .sample_relative(&view, &meta(number), &space)
            .unwrap();
        let mut fixed = Assignment::new();
        fixed.insert("x", ParamValue::F64(0.999));
        fixed.insert("y", ParamValue::F64(0.001));
        assert_ne!(
            fixed.get("x"),
            bred.get("x"),
            "the template really overrode the bred draw"
        );
        poisoned
            .after_trial(&view, &completed(number, &fixed, vec![0.0, 0.0]))
            .unwrap();
    }
    assert_eq!(
        poisoned.generation(),
        0,
        "a template's objectives must not be recorded against the bred genome"
    );
    assert_eq!(poisoned.elite_values(), [] as [Vec<f64>; 0]);

    // The same two trials, evaluated at the points that *were* bred: both are
    // admitted and the generation closes — so the guard discriminates rather
    // than refusing everything.
    let clean = Nsga2::try_new_with_population_size(2).unwrap();
    for number in 0..2_u64 {
        let bred = clean.sample_relative(&view, &meta(number), &space).unwrap();
        clean
            .after_trial(&view, &completed(number, &bred, vec![0.0, 0.0]))
            .unwrap();
    }
    assert_eq!(clean.generation(), 1);
    assert_eq!(clean.elite_values().len(), 2);
}

/// A non-finite objective is refused at the source, so the state blob can never
/// carry a value that JSON turns into `null`.
#[test]
fn non_finite_objectives_and_constraints_are_not_admitted() {
    let space = unit_square();
    let view = view(&space, vec![Minimize, Minimize]);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let sampler = Nsga2::try_new_with_population_size(2).unwrap();
        let bred = sampler.sample_relative(&view, &meta(0), &space).unwrap();
        let trial = completed(0, &bred, vec![bad, 1.0]);
        sampler.after_trial(&view, &trial).unwrap();
        let blob = sampler.state().unwrap().unwrap();
        let text = serde_json::to_string(&blob.data).unwrap();
        assert!(
            !text.contains("null"),
            "a {bad} objective must not reach the blob: {text}"
        );
    }

    // The same for a constraint value.
    let sampler = Nsga2::try_new_with_population_size(2).unwrap();
    let bred = sampler.sample_relative(&view, &meta(0), &space).unwrap();
    let mut trial = completed(0, &bred, vec![1.0, 1.0]);
    trial.constraints = vec![f64::NAN];
    sampler.after_trial(&view, &trial).unwrap();
    let blob = sampler.state().unwrap().unwrap();
    assert!(!serde_json::to_string(&blob.data).unwrap().contains("null"));
}

/// A wrong-arity objective vector, a failed trial and a trial with no job are
/// all dropped rather than corrupting the population.
#[test]
fn only_well_formed_finished_trials_are_admitted() {
    let space = unit_square();
    let view = view(&space, vec![Minimize, Minimize]);
    let sampler = Nsga2::try_new_with_population_size(2).unwrap();
    let bred = sampler.sample_relative(&view, &meta(0), &space).unwrap();

    // Never asked for: no pending job, so nothing happens.
    let stranger = completed(99, &bred, vec![1.0, 1.0]);
    sampler.after_trial(&view, &stranger).unwrap();

    // Wrong arity: dropped.
    let mut trial = completed(0, &bred, vec![1.0]);
    sampler.after_trial(&view, &trial).unwrap();

    // The job was consumed even though nothing was admitted — no leak, which is
    // what keeps the re-serialized state blob bounded.
    let state: Nsga2State = sampler.state().unwrap().unwrap().decode().unwrap();
    assert!(state.pending.is_empty(), "the job must be released");
    assert!(state.offspring.is_empty(), "and nothing admitted");

    // Telling the same trial again with a well-formed value changes nothing:
    // its job is gone.
    trial.values = Some(vec![1.0, 1.0]);
    sampler.after_trial(&view, &trial).unwrap();
    let state: Nsga2State = sampler.state().unwrap().unwrap().decode().unwrap();
    assert_eq!(state.offspring, [] as [Individual; 0]);
    assert_eq!(sampler.generation(), 0);

    // A trial that never finished with a value (failed / still running) also
    // releases its job.
    let bred = sampler.sample_relative(&view, &meta(1), &space).unwrap();
    let mut failed = completed(1, &bred, vec![1.0, 1.0]);
    failed.state = TrialState::Failed;
    sampler.after_trial(&view, &failed).unwrap();
    let state: Nsga2State = sampler.state().unwrap().unwrap().decode().unwrap();
    assert!(state.pending.is_empty());
    assert_eq!(state.offspring, [] as [Individual; 0]);
}

/// Two generations of a real study, sampled deterministically from a fixed
/// seed: the same seed reproduces every genome bit for bit.
#[test]
fn sampling_is_deterministic_for_a_fixed_seed() {
    let space = unit_square();
    let view = view(&space, vec![Minimize, Minimize]);

    let run = || {
        let sampler = Nsga2::try_new_with_population_size(4).unwrap();
        let mut trace: Vec<Assignment> = Vec::new();
        for number in 0..12_u64 {
            let assignment = sampler
                .sample_relative(&view, &meta(number), &space)
                .unwrap();
            let trial = completed(
                number,
                &assignment,
                vec![
                    assignment.get("x").and_then(ParamValue::as_f64).unwrap(),
                    assignment.get("y").and_then(ParamValue::as_f64).unwrap(),
                ],
            );
            sampler.after_trial(&view, &trial).unwrap();
            trace.push(assignment);
        }
        (trace, sampler.generation(), sampler.elite_values())
    };

    let (first, generation, elite) = run();
    let (second, generation2, elite2) = run();
    assert_eq!(first, second, "same seed, same genomes");
    assert_eq!(generation, generation2);
    assert_eq!(elite, elite2);
    assert_eq!(generation, 3, "12 trials at population 4 = 3 generations");
    assert_eq!(elite.len(), 4);
}

// =========================================================================
// State persistence
// =========================================================================

/// A torn-down-and-resumed sampler continues **identically** — the
/// sampler-state seam's whole point, checked with a fresh instance.
#[test]
fn a_restored_sampler_continues_identically() {
    let space = unit_square();
    let view = view(&space, vec![Minimize, Minimize]);
    let evaluate = |assignment: &Assignment| {
        vec![
            assignment.get("x").and_then(ParamValue::as_f64).unwrap(),
            1.0 - assignment.get("y").and_then(ParamValue::as_f64).unwrap(),
        ]
    };

    // Reference: one sampler for all 16 trials.
    let reference = Nsga2::try_new_with_population_size(4).unwrap();
    let mut expected: Vec<Assignment> = Vec::new();
    for number in 0..16_u64 {
        let assignment = reference
            .sample_relative(&view, &meta(number), &space)
            .unwrap();
        let values = evaluate(&assignment);
        reference
            .after_trial(&view, &completed(number, &assignment, values))
            .unwrap();
        expected.push(assignment);
    }

    // Torn down after trial 7, resumed into a *fresh* sampler from the blob.
    let first = Nsga2::try_new_with_population_size(4).unwrap();
    let mut actual: Vec<Assignment> = Vec::new();
    for number in 0..8_u64 {
        let assignment = first.sample_relative(&view, &meta(number), &space).unwrap();
        let values = evaluate(&assignment);
        first
            .after_trial(&view, &completed(number, &assignment, values))
            .unwrap();
        actual.push(assignment);
    }
    let blob = first.state().unwrap().unwrap();
    drop(first);

    let resumed = Nsga2::try_new_with_population_size(4).unwrap();
    resumed.restore_state(&blob).unwrap();
    for number in 8..16_u64 {
        let assignment = resumed
            .sample_relative(&view, &meta(number), &space)
            .unwrap();
        let values = evaluate(&assignment);
        resumed
            .after_trial(&view, &completed(number, &assignment, values))
            .unwrap();
        actual.push(assignment);
    }

    assert_eq!(
        actual, expected,
        "a resumed study must reproduce the never-closed one bit for bit"
    );
    assert_eq!(resumed.generation(), reference.generation());
    assert_eq!(resumed.elite_values(), reference.elite_values());
}

/// A finite state encodes byte-identically to plain `serde_json` (the
/// non-finite refusal in `StateBlob::encode` changes no finite blob). The text is
/// pinned from the encoder as it was before that refusal existed.
#[test]
fn a_finite_state_encodes_byte_identically() {
    let space = unit_square();
    let view = view(&space, vec![Minimize, Minimize]);
    let sampler = Nsga2::try_new_with_population_size(4).unwrap();
    for number in 0..2_u64 {
        let assignment = sampler
            .sample_relative(&view, &meta(number), &space)
            .unwrap();
        let x = assignment.get("x").and_then(ParamValue::as_f64).unwrap();
        sampler
            .after_trial(&view, &completed(number, &assignment, vec![x, 1.0 - x]))
            .unwrap();
    }
    // One more in flight, so the pending map is part of the payload.
    let _ = sampler.sample_relative(&view, &meta(2), &space).unwrap();
    let blob = sampler.state().unwrap().unwrap();
    assert_eq!(
        blob.data,
        serde_json::to_value(&*sampler.state.lock().unwrap()).unwrap()
    );
    assert_eq!(
        serde_json::to_string(&blob.data).unwrap(),
        r#"{"dim":2,"elite":[],"generation":0,"n_objectives":2,"offspring":[{"genes":[0.799712466853452,0.7301790630903278],"values":[0.799712466853452,0.200287533146548]},{"genes":[0.8349476510315728,0.1190519359936073],"values":[0.8349476510315728,0.16505234896842724]}],"pending":{"2":[0.7111007719291881,0.9352655510029497]},"population_size":4}"#
    );
}

/// The state of a population-4 sampler after four completed trials, with an
/// elite to corrupt.
fn four_trial_state() -> StateBlob {
    let space = unit_square();
    let view = view(&space, vec![Minimize, Minimize]);
    let sampler = Nsga2::try_new_with_population_size(4).unwrap();
    for number in 0..4_u64 {
        let assignment = sampler
            .sample_relative(&view, &meta(number), &space)
            .unwrap();
        sampler
            .after_trial(&view, &completed(number, &assignment, vec![0.5, 0.5]))
            .unwrap();
    }
    sampler.state().unwrap().unwrap()
}

/// `restore_state` refuses a blob it cannot honestly adopt, with a typed error.
#[test]
fn restore_validates_the_blob_shape() {
    let good = four_trial_state();

    // A blob from another producer, or another version.
    let foreign = StateBlob::new("dehb", 2, good.data.clone());
    assert!(matches!(
        Nsga2::try_new_with_population_size(4)
            .unwrap()
            .restore_state(&foreign),
        Err(Error::Incompatible { ref param, .. }) if param == "sampler state"
    ));
    let future = StateBlob::new(good.kind.clone(), good.version + 1, good.data.clone());
    assert!(matches!(
        Nsga2::try_new_with_population_size(4)
            .unwrap()
            .restore_state(&future),
        Err(Error::Incompatible { .. })
    ));

    // A different population size is a different search.
    let err = Nsga2::try_new_with_population_size(8)
        .unwrap()
        .restore_state(&good)
        .unwrap_err();
    assert!(
        matches!(&err, Error::Sampler(message) if message.contains("population")),
        "got {err:?}"
    );

    // Hand-corrupted shapes: a short genome, an out-of-range gene, too many
    // elite, an over-long objective vector.
    let corrupt = |mutate: &dyn Fn(&mut Nsga2State)| {
        let mut state: Nsga2State = good.decode().unwrap();
        mutate(&mut state);
        let blob = StateBlob::encode("nsga2", 1, &state).unwrap();
        Nsga2::try_new_with_population_size(4)
            .unwrap()
            .restore_state(&blob)
            .unwrap_err()
    };

    assert!(matches!(
        corrupt(&|state| state.elite[0].genes.truncate(1)),
        Error::Sampler(_)
    ));
    assert!(matches!(
        corrupt(&|state| state.elite[0].genes[0] = 1.5),
        Error::Sampler(_)
    ));
    // A non-finite gene or objective is refused one layer earlier, by the blob:
    // see `a_non_finite_state_is_refused_by_encode_and_by_restore`.
    assert!(matches!(
        corrupt(&|state| state.elite[0].values.push(0.0)),
        Error::Sampler(_)
    ));
    assert!(matches!(
        corrupt(&|state| {
            let extra = state.elite[0].clone();
            state.elite.extend(iter::repeat_n(extra, 4));
        }),
        Error::Sampler(_)
    ));
    assert!(matches!(
        corrupt(&|state| {
            state.pending.insert(999, vec![0.5]);
        }),
        Error::Sampler(_)
    ));

    // A dimension of zero with individuals present is refused rather than
    // allocating from an unvalidated length (the CMA-ES `initialised: false`
    // trap, checked here up front).
    assert!(matches!(corrupt(&|state| state.dim = 0), Error::Sampler(_)));

    // …and the untouched blob still restores.
    Nsga2::try_new_with_population_size(4)
        .unwrap()
        .restore_state(&good)
        .unwrap();
}

/// A non-finite gene or objective never reaches a blob: `StateBlob::encode`
/// refuses it by pointer rather than writing the `null` `serde_json`
/// would. A blob that holds such a `null` anyway, hand-edited or from an older
/// encoder, is still refused by the decode — one layer before `validate`, as an
/// `Error::Storage` rather than an `Error::Sampler`.
#[test]
fn a_non_finite_state_is_refused_by_encode_and_by_restore() {
    let good = four_trial_state();
    for (pointer, in_genes) in [("/elite/0/genes/0", true), ("/elite/0/values/0", false)] {
        let mut state: Nsga2State = good.decode().unwrap();
        if in_genes {
            state.elite[0].genes[0] = f64::NAN;
        } else {
            state.elite[0].values[0] = f64::INFINITY;
        }
        let refused = StateBlob::encode("nsga2", 1, &state).unwrap_err();
        assert!(
            matches!(&refused, Error::Storage(message)
                if message.contains(&format!("non-finite float at {pointer};"))),
            "a non-finite float must be refused at {pointer}, got {refused:?}"
        );
        let mut nulled = good.clone();
        *nulled.data.pointer_mut(pointer).unwrap() = serde_json::Value::Null;
        let non_finite = Nsga2::try_new_with_population_size(4)
            .unwrap()
            .restore_state(&nulled)
            .unwrap_err();
        assert!(
            matches!(non_finite, Error::Storage(_)),
            "a null at {pointer} must be refused, got {non_finite:?}"
        );
    }
}

/// The pending-job map is bounded, so a caller that asks without telling cannot
/// grow the state blob without limit.
#[test]
fn the_pending_job_map_refuses_work_instead_of_forgetting_it() {
    let mut state = Nsga2State {
        population_size: 4,
        dim: 1,
        ..Nsga2State::default()
    };
    let cap = u64::try_from(super::MAX_PENDING_JOBS).unwrap();
    for number in 0..cap {
        // Every job below the cap is admitted.
        state.record_job(number, vec![0.5]).unwrap();
    }
    assert_eq!(state.pending.len(), super::MAX_PENDING_JOBS);

    let refused = state.record_job(cap, vec![0.5]).unwrap_err();
    assert!(
        matches!(refused, Error::Backpressure(_)),
        "the cap is typed backpressure, not silence: {refused:?}"
    );
    assert!(
        state.pending.contains_key(&0),
        "the oldest job must survive — losing it would orphan its trial's result"
    );

    // Re-recording a job already in flight is not new work, so it still fits.
    state.record_job(0, vec![0.25]).unwrap();

    // Draining one slot admits one more.
    assert!(state.take_job(0).is_some(), "job 0 was in flight");
    state.record_job(cap, vec![0.5]).unwrap();
}

/// A stateless-looking no-op that must stay one: reseeding never moves a draw.
#[test]
fn reseed_is_a_documented_no_op() {
    let space = unit_square();
    let view = view(&space, vec![Minimize, Minimize]);
    let sampler = Nsga2::try_new_with_population_size(4).unwrap();
    let before = sampler.sample_relative(&view, &meta(0), &space).unwrap();
    sampler.reseed(999);
    let after = sampler.sample_relative(&view, &meta(0), &space).unwrap();
    assert_eq!(before, after);
}

/// The breeding ranking is computed once per elite and reused by every child
/// bred from it: an unchanged elite (or an equal copy, as a restore produces)
/// hits, while a change to the directions, an objective, a constraint, the
/// member order, the membership or a closed generation recomputes. Every child
/// and the RNG position after it equal what an empty cache breeds, bit for bit.
#[test]
fn the_fitness_cache_reuses_an_unchanged_elite_and_recomputes_a_changed_one() {
    let member = |g0: f64, g1: f64, f0: f64, f1: f64| Individual {
        genes: vec![g0, g1],
        values: vec![f0, f1],
        constraints: Vec::new(),
    };
    let mut state = Nsga2State {
        population_size: 4,
        dim: 2,
        n_objectives: 2,
        generation: 1,
        elite: vec![
            member(0.10, 0.90, 0.0, 10.0),
            member(0.30, 0.70, 5.0, 5.0),
            member(0.50, 0.50, 10.0, 0.0),
            member(0.70, 0.30, 8.0, 8.0),
        ],
        offspring: Vec::new(),
        pending: BTreeMap::new(),
    };
    let space = unit_square();
    let params = Params::new();
    let cache = FitnessCache::default();
    let mut seed = 0_u64;
    let mut breed_both = |state: &Nsga2State, directions: &[Direction]| {
        for _ in 0..3 {
            seed += 1;
            let mut cached_rng = ChaCha8Rng::seed_from_u64(seed);
            let mut fresh_rng = ChaCha8Rng::seed_from_u64(seed);
            let cached = state.breed(&params, &space, directions, &cache, &mut cached_rng);
            let fresh = state.breed(
                &params,
                &space,
                directions,
                &FitnessCache::default(),
                &mut fresh_rng,
            );
            let bits = |child: &[f64]| child.iter().map(|gene| gene.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&cached), bits(&fresh), "seed {seed}");
            assert_eq!(cached_rng.random::<u64>(), fresh_rng.random::<u64>());
        }
        cache.computed()
    };
    let minimize = [Minimize, Minimize];

    assert_eq!(breed_both(&state, &minimize), 1);
    assert_eq!(breed_both(&state.clone(), &minimize), 1);
    assert_eq!(breed_both(&state, &[Minimize, Maximize]), 2);
    assert_eq!(breed_both(&state, &minimize), 3);
    state.elite[1].values[0] = 4.0;
    assert_eq!(breed_both(&state, &minimize), 4);
    state.elite[1].constraints = vec![1.0];
    assert_eq!(breed_both(&state, &minimize), 5);
    state.elite.swap(0, 3);
    assert_eq!(breed_both(&state, &minimize), 6);
    state.elite.pop();
    assert_eq!(breed_both(&state, &minimize), 7);
    state.offspring = vec![
        member(0.20, 0.20, 1.0, 1.0),
        member(0.40, 0.60, 2.0, 9.0),
        member(0.60, 0.40, 9.0, 2.0),
    ];
    state.survive(&minimize);
    assert_eq!(state.generation, 2);
    assert_eq!(breed_both(&state, &minimize), 8);
    assert_eq!(breed_both(&state, &minimize), 8);
}

/// **An abandoned reservation releases its job.** The study loop fails a
/// reservation whose claim broke after sampling without calling
/// `after_trial`, so the sampler learns of it only from the view: the next ask
/// drops the job of a trial the view reports failed, and only that one; a
/// trial still running keeps its job.
#[test]
fn a_job_the_view_reports_failed_is_released_at_the_next_ask() {
    let space = unit_square();
    let empty = view(&space, vec![Minimize, Minimize]);
    let with_trial_0 = |state: TrialState| {
        let mut view = view(&space, vec![Minimize, Minimize]);
        let mut trial = FrozenTrial::new(TrialId::new(100), TrialNumber::new(0), STUDY, 0);
        trial.state = state;
        view.upsert(trial);
        view
    };

    let running = Nsga2::try_new_with_population_size(2).unwrap();
    running.sample_relative(&empty, &meta(0), &space).unwrap();
    running
        .sample_relative(&with_trial_0(TrialState::Running), &meta(1), &space)
        .unwrap();
    assert_eq!(
        pending_jobs(&running),
        [0, 1],
        "a running trial keeps its job"
    );

    let abandoned = Nsga2::try_new_with_population_size(2).unwrap();
    abandoned.sample_relative(&empty, &meta(0), &space).unwrap();
    abandoned
        .sample_relative(&with_trial_0(TrialState::Failed), &meta(1), &space)
        .unwrap();
    assert_eq!(
        pending_jobs(&abandoned),
        [1],
        "the abandoned trial's job is released"
    );
}

/// Abandoned reservations cannot fill the bounded pending-job map: once the
/// view reports them failed, their jobs no longer count against
/// `MAX_PENDING_JOBS`, so the next ask is served instead of refused with
/// backpressure for the rest of the study.
#[test]
fn abandoned_reservations_cannot_exhaust_the_pending_job_map() {
    let space = unit_square();
    let sampler = Nsga2::try_new_with_population_size(2).unwrap();
    let cap = u64::try_from(super::MAX_PENDING_JOBS).unwrap();
    let mut failed = view(&space, vec![Minimize, Minimize]);
    {
        let mut state = sampler.state.lock().unwrap();
        state.dim = space.len();
        for number in 0..cap {
            state.record_job(number, vec![0.5; space.len()]).unwrap();
            let mut trial = FrozenTrial::new(
                TrialId::new(100 + number),
                TrialNumber::new(number),
                STUDY,
                0,
            );
            trial.state = TrialState::Failed;
            failed.upsert(trial);
        }
    }
    sampler
        .sample_relative(&failed, &meta(cap), &space)
        .expect("failed trials' jobs no longer hold the cap");
    assert_eq!(pending_jobs(&sampler), [cap]);
}

/// The trial numbers of the jobs `sampler`'s persisted state holds in flight.
fn pending_jobs(sampler: &Nsga2) -> Vec<u64> {
    let state: Nsga2State = sampler.state().unwrap().unwrap().decode().unwrap();
    state.pending.keys().copied().collect()
}
