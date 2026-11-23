#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::{
    Aggregate, Pairing, ReplicateFan, ReplicateResult, SeedProtocol, TEST_REPLICATE_OFFSET,
};
use crate::error::Error;
use crate::seed;
use crate::seed::Stream;
use crate::storage::StateBlob;
use crate::study::Direction;
use crate::trial::Intermediate;

// ---- aggregates on hand-computed values --------------------------------

#[test]
fn a_finite_row_has_the_arity_and_only_finite_values() {
    assert!(super::is_finite_row(&[1.0, -2.0], 2));
    assert!(super::is_finite_row(&[], 0));
    assert!(!super::is_finite_row(&[1.0], 2), "too few values");
    assert!(
        !super::is_finite_row(&[1.0, 2.0, 3.0], 2),
        "too many values"
    );
    assert!(!super::is_finite_row(&[1.0, f64::NAN], 2), "NaN");
    assert!(!super::is_finite_row(&[f64::INFINITY, 1.0], 2), "infinity");
}

#[test]
fn mean_is_the_arithmetic_mean() {
    assert_eq!(Aggregate::Mean.apply(&[1.0, 2.0, 3.0, 4.0]).unwrap(), 2.5);
    assert_eq!(Aggregate::Mean.apply(&[5.0]).unwrap(), 5.0);
}

#[test]
fn median_handles_odd_and_even_counts() {
    // Odd: the middle after sorting (unsorted input on purpose).
    assert_eq!(Aggregate::Median.apply(&[3.0, 1.0, 2.0]).unwrap(), 2.0);
    // Even: the average of the two middle values.
    assert_eq!(Aggregate::Median.apply(&[4.0, 1.0, 3.0, 2.0]).unwrap(), 2.5);
    assert_eq!(Aggregate::Median.apply(&[7.0]).unwrap(), 7.0);
}

/// The small-`k` IQM trimming rule, pinned exactly.
#[test]
fn iqm_small_k_trimming_rule() {
    // k = 1..=3: nothing trimmed, IQM == mean.
    assert_eq!(Aggregate::Iqm.apply(&[10.0]).unwrap(), 10.0);
    assert_eq!(Aggregate::Iqm.apply(&[10.0, 20.0]).unwrap(), 15.0);
    assert_eq!(Aggregate::Iqm.apply(&[10.0, 20.0, 30.0]).unwrap(), 20.0);
    // k = 4: drop 1 from each end, average the 2 middle (100 and 3 dropped).
    assert_eq!(Aggregate::Iqm.apply(&[100.0, 2.0, 3.0, 1.0]).unwrap(), 2.5);
    // k = 8: drop 2 from each end, average the 4 middle. Sorted:
    // [1,2,3,4,5,6,7,100] -> drop 1,2 and 7,100 -> mean(3,4,5,6) = 4.5.
    assert_eq!(
        Aggregate::Iqm
            .apply(&[100.0, 1.0, 7.0, 3.0, 5.0, 2.0, 6.0, 4.0])
            .unwrap(),
        4.5
    );
}

#[test]
fn mean_minus_std_is_population_std() {
    // values [2, 4]: mean 3, population variance ((1)+(1))/2 = 1, std 1.
    assert_eq!(
        Aggregate::MeanMinusStd(1.0).apply(&[2.0, 4.0]).unwrap(),
        2.0
    );
    // lambda 0.5 -> 3 - 0.5*1 = 2.5.
    assert_eq!(
        Aggregate::MeanMinusStd(0.5).apply(&[2.0, 4.0]).unwrap(),
        2.5
    );
    // A single replicate has zero population std, so the result is the mean.
    assert_eq!(Aggregate::MeanMinusStd(9.0).apply(&[7.0]).unwrap(), 7.0);
}

#[test]
fn finite_aggregate_overflow_regressions() {
    assert_eq!(Aggregate::Mean.apply(&[1.0e308, 1.0e308]).unwrap(), 1.0e308);
    assert_eq!(Aggregate::Iqm.apply(&[1.0e308, 1.0e308]).unwrap(), 1.0e308);
    // k=4 trims the extremes, leaving two large finite middle values.
    assert_eq!(
        Aggregate::Iqm
            .apply(&[-1.0e308, 1.0e308, 1.0e308, 1.0e308])
            .unwrap(),
        1.0e308
    );
}

#[test]
fn mean_minus_std_handles_finite_spread_and_zero_kappa() {
    assert_eq!(
        Aggregate::MeanMinusStd(1.0)
            .apply(&[-1.0e200, 1.0e200])
            .unwrap(),
        -1.0e200
    );
    // A zero coefficient must not turn an otherwise finite mean into NaN.
    assert_eq!(
        Aggregate::MeanMinusStd(0.0)
            .apply(&[1.0e308, 1.0e308])
            .unwrap(),
        1.0e308
    );
}

#[test]
fn finite_mean_fallback_preserves_cancellation_residuals() {
    let large_cancellation = [f64::MAX, f64::MAX, 1.0, -f64::MAX, -f64::MAX];
    assert_eq!(Aggregate::Mean.apply(&large_cancellation).unwrap(), 0.2);
    assert_eq!(
        Aggregate::MeanMinusStd(0.0)
            .apply(&large_cancellation)
            .unwrap(),
        0.2
    );

    // The ordinary sum overflows, so this exercises the fallback; dividing
    // by f64::MAX first underflows the tiny residual to zero.
    let tiny_residual = [f64::MAX, f64::MAX, 1.0e-307, -f64::MAX, -f64::MAX];
    let expected = 1.0e-307 / 5.0;
    assert_eq!(Aggregate::Mean.apply(&tiny_residual).unwrap(), expected);
    assert_eq!(
        Aggregate::MeanMinusStd(0.0).apply(&tiny_residual).unwrap(),
        expected
    );
}

#[test]
fn exact_finite_mean_rounds_subnormal_and_normal_ties_to_even() {
    let min_subnormal = f64::from_bits(1);
    assert_eq!(
        super::aggregate::exact_finite_mean(&[min_subnormal, 0.0]),
        0.0
    );
    assert_eq!(
        super::aggregate::exact_finite_mean(&[min_subnormal, min_subnormal, min_subnormal, 0.0]),
        min_subnormal
    );
    assert_eq!(
        super::aggregate::exact_finite_mean(&[f64::from_bits(3), 0.0]),
        f64::from_bits(2),
        "1.5 subnormal ulps rounds to the even 2-ulp value"
    );
    assert_eq!(
        super::aggregate::exact_finite_mean(&[f64::from_bits(5), 0.0]),
        f64::from_bits(2),
        "2.5 subnormal ulps rounds to the even 2-ulp value"
    );

    let one = 1.0_f64.to_bits();
    assert_eq!(
        super::aggregate::exact_finite_mean(&[1.0, f64::from_bits(one + 1)]),
        1.0,
        "a normal halfway case rounds to the even lower significand"
    );
    assert_eq!(
        super::aggregate::exact_finite_mean(&[f64::from_bits(one + 1), f64::from_bits(one + 2)]),
        f64::from_bits(one + 2),
        "a normal halfway case rounds to the even upper significand"
    );
    assert_eq!(
        super::aggregate::exact_finite_mean(&[f64::MAX, f64::MAX]),
        f64::MAX
    );
}

#[test]
fn ordinary_aggregate_arithmetic_keeps_its_existing_bits() {
    let values = [1.25, -2.5, 4.75, 7.0, 3.5];
    let legacy_mean = values.iter().sum::<f64>() / 5.0;
    assert_eq!(
        Aggregate::Mean.apply(&values).unwrap().to_bits(),
        legacy_mean.to_bits()
    );

    let mut sorted = values;
    sorted.sort_by(f64::total_cmp);
    let legacy_iqm = sorted[1..4].iter().sum::<f64>() / 3.0;
    assert_eq!(
        Aggregate::Iqm.apply(&values).unwrap().to_bits(),
        legacy_iqm.to_bits()
    );

    let legacy_variance = values
        .iter()
        .map(|value| {
            let delta = value - legacy_mean;
            delta * delta
        })
        .sum::<f64>()
        / 5.0;
    let legacy_risk = legacy_mean - 0.25 * legacy_variance.sqrt();
    assert_eq!(
        Aggregate::MeanMinusStd(0.25)
            .apply(&values)
            .unwrap()
            .to_bits(),
        legacy_risk.to_bits()
    );
}

#[test]
fn non_finite_inputs_and_unrepresentable_risk_remain_non_finite() {
    assert!(
        Aggregate::Mean
            .apply(&[f64::INFINITY, f64::NEG_INFINITY])
            .unwrap()
            .is_nan()
    );
    assert_eq!(
        Aggregate::Mean.apply(&[f64::INFINITY, 1.0]).unwrap(),
        f64::INFINITY
    );
    assert!(
        Aggregate::MeanMinusStd(0.0)
            .apply(&[f64::INFINITY, 1.0])
            .unwrap()
            .is_nan()
    );

    // The exact risk-adjusted result is below -f64::MAX.
    assert_eq!(
        Aggregate::MeanMinusStd(3.0)
            .apply(&[-1.0e308, 1.0e308, 1.0e308])
            .unwrap(),
        f64::NEG_INFINITY
    );
}

#[test]
fn an_empty_aggregate_is_a_clean_error_not_a_panic() {
    for aggregate in [
        Aggregate::Mean,
        Aggregate::Median,
        Aggregate::Iqm,
        Aggregate::MeanMinusStd(1.0),
    ] {
        let _ = aggregate.apply(&[]).expect_err(&format!("{aggregate:?}"));
    }
}

#[test]
fn a_nan_replicate_propagates_and_never_panics() {
    // Mean of a set containing NaN is NaN — no panic, and best() ignores it.
    assert!(Aggregate::Mean.apply(&[1.0, f64::NAN]).unwrap().is_nan());
    // Median/IQM sort with total_cmp, so a NaN is ordered, not a panic.
    assert!(Aggregate::Median.apply(&[f64::NAN, 1.0]).unwrap().is_nan());
    assert!(!Aggregate::Median.apply(&[3.0, 1.0, 2.0]).unwrap().is_nan());
}

// ---- the CRN paired-vs-independent seed property -----------------------

/// Paired: replicate *j* draws the identical seed in two different trials;
/// independent: it does not. This is the whole point of common random
/// numbers, and the formulas are pinned to `seed_for`.
#[test]
fn paired_seeds_are_common_across_trials_independent_ones_are_not() {
    let study_seed = 42;
    let paired = SeedProtocol::new().with_pairing(Pairing::Paired);
    let independent = SeedProtocol::new().with_pairing(Pairing::Independent);

    for replicate in 0..4 {
        // Paired: trial 3 and trial 100 share replicate `j`'s seed.
        assert_eq!(
            paired.tune_seed(study_seed, 3, replicate),
            paired.tune_seed(study_seed, 100, replicate),
            "paired replicate {replicate} must be common across trials"
        );
        // …and it is exactly seed_for(study_seed, PAIRED_TRIAL_SLOT, Replicate(j)).
        assert_eq!(
            paired.tune_seed(study_seed, 3, replicate),
            seed::seed_for(
                study_seed,
                super::PAIRED_TRIAL_SLOT,
                Stream::Replicate(replicate)
            ),
        );

        // Independent: trial 3 and trial 100 differ.
        assert_ne!(
            independent.tune_seed(study_seed, 3, replicate),
            independent.tune_seed(study_seed, 100, replicate),
            "independent replicate {replicate} must differ across trials"
        );
        assert_eq!(
            independent.tune_seed(study_seed, 3, replicate),
            seed::seed_for(study_seed, 3, Stream::Replicate(replicate)),
        );
    }

    // Different replicates never collide within a trial.
    assert_ne!(
        paired.tune_seed(study_seed, 0, 0),
        paired.tune_seed(study_seed, 0, 1)
    );
}

/// The test seeds are disjoint from the tune seeds (they use the shifted
/// replicate stream), and paired test seeds are common across trials too.
#[test]
fn seeds_are_disjoint_from_tune_seeds() {
    let study_seed = 7;
    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_test_seeds(3)
        .with_pairing(Pairing::Paired);

    let tune: Vec<u64> = (0..3)
        .map(|j| protocol.tune_seed(study_seed, 5, j))
        .collect();
    let test: Vec<u64> = (0..3)
        .map(|j| protocol.test_seed(study_seed, 5, j))
        .collect();
    for seed in &test {
        assert!(!tune.contains(seed), "a test seed reused a tune seed");
    }
    assert_eq!(
        protocol.test_seed(study_seed, 5, 0),
        seed::seed_for(
            study_seed,
            super::PAIRED_TRIAL_SLOT,
            Stream::Replicate(TEST_REPLICATE_OFFSET)
        ),
    );
    // Paired test seeds are common across trials as well.
    assert_eq!(
        protocol.test_seed(study_seed, 5, 1),
        protocol.test_seed(study_seed, 999, 1),
    );
}

// ---- configuration -----------------------------------------------------

#[test]
fn single_seed_is_the_default_and_does_not_fan() {
    let single = SeedProtocol::new();
    assert!(!single.fans());
    assert_eq!(single.effective_tune_seeds(), 1);
    assert_eq!(single, SeedProtocol::default());
    // k = 0 is treated as a single seed, not an error.
    assert!(!SeedProtocol::new().with_tune_seeds(0).fans());
    assert_eq!(
        SeedProtocol::new()
            .with_tune_seeds(0)
            .effective_tune_seeds(),
        1
    );
    assert!(SeedProtocol::new().with_tune_seeds(2).fans());
}

// ---- multi-objective aggregation and the fan ---------------------------

#[test]
fn aggregate_columns_is_per_objective() {
    let rows = vec![vec![1.0, 10.0], vec![3.0, 30.0]];
    assert_eq!(
        super::aggregate_columns(&rows, Aggregate::Mean).unwrap(),
        vec![2.0, 20.0]
    );
    // Ragged rows are a clean error.
    let _ = super::aggregate_columns(&[vec![1.0], vec![1.0, 2.0]], Aggregate::Mean)
        .expect_err("ragged rows must be rejected");
    // A later row may be shorter or longer than the first; neither is trimmed.
    for ragged in [
        vec![vec![1.0, 2.0], vec![1.0]],
        vec![vec![1.0, 2.0], vec![1.0, 2.0, 3.0]],
    ] {
        let error = super::aggregate_columns(&ragged, Aggregate::Mean)
            .expect_err("ragged rows must be rejected");
        assert!(
            error.to_string().contains("expected 2"),
            "the error names the first row's width: {error}"
        );
    }
    let _ =
        super::aggregate_columns(&[], Aggregate::Mean).expect_err("empty columns must be rejected");
}

#[test]
fn a_fan_round_trips_through_a_state_blob_with_non_finite_values() {
    let fan = ReplicateFan::new_with_tune(vec![
        ReplicateResult::new(0, 111, vec![0.5, f64::NAN]),
        ReplicateResult {
            replicate: 1,
            seed: 222,
            values: vec![f64::INFINITY, f64::NEG_INFINITY],
            intermediates: vec![
                Intermediate {
                    step: 1,
                    values: vec![0.9],
                },
                Intermediate {
                    step: 2,
                    values: vec![f64::NAN],
                },
            ],
            constraints: vec![-1.5, 0.25],
        },
    ]);
    let blob = StateBlob::encode(super::FAN_BLOB_KIND, super::FAN_BLOB_VERSION, &fan).unwrap();
    let back: ReplicateFan = blob.decode().unwrap();
    let [first, second] = back.tune.as_slice() else {
        panic!("expected two replicate results");
    };
    assert!(first.values[1].is_nan(), "NaN survived the blob");
    assert_eq!(second.values[0], f64::INFINITY);
    assert_eq!(second.values[1], f64::NEG_INFINITY);
    assert!(second.intermediates[1].values[0].is_nan());
    // Per-replicate constraints ride the same blob and are omitted entirely
    // when a replicate recorded none.
    assert_eq!(first.constraints, [] as [f64; 0]);
    assert_eq!(second.constraints, vec![-1.5, 0.25]);
}

#[test]
fn replicate_intermediates_keep_the_step_values_tuple_shape() {
    let mut replicate = ReplicateResult::new(0, 111, vec![0.5]);
    replicate.intermediates = vec![
        Intermediate {
            step: 1,
            values: vec![0.9, 1.5],
        },
        Intermediate {
            step: 4,
            values: Vec::new(),
        },
    ];

    let encoded = serde_json::to_value(&replicate).unwrap();

    assert_eq!(
        encoded["intermediates"],
        serde_json::json!([[1, [0.9, 1.5]], [4, []]])
    );
    let decoded: ReplicateResult = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded.intermediates, replicate.intermediates);
}

/// A tune row with one objective, reports at `steps` and constraints.
fn tune_row(replicate: u32, steps: &[u64], constraints: Vec<f64>) -> ReplicateResult {
    let mut row = ReplicateResult::new(replicate, 100 + u64::from(replicate), vec![0.5]);
    row.intermediates = steps
        .iter()
        .map(|&step| Intermediate {
            step,
            values: vec![0.25],
        })
        .collect();
    row.constraints = constraints;
    row
}

/// The conflict message `validate_for_study` returns, or `None` when it passes.
fn fan_conflict(fan: &ReplicateFan, objective_arity: usize) -> Option<String> {
    match fan.validate_for_study(objective_arity) {
        Ok(()) => None,
        Err(Error::Conflict(message)) => Some(message),
        Err(other) => panic!("expected a conflict, got {other:?}"),
    }
}

#[test]
fn a_well_formed_fan_validates() {
    let fan = ReplicateFan::new_with_tune(vec![
        tune_row(0, &[1, 2], vec![-1.0]),
        tune_row(1, &[2, 1], vec![0.5]),
    ]);
    assert_eq!(fan_conflict(&fan, 1), None);
}

#[test]
fn fan_validation_names_each_shape_defect() {
    let aligned = || {
        vec![
            tune_row(0, &[1, 2], vec![-1.0]),
            tune_row(1, &[1, 2], vec![0.5]),
        ]
    };
    let mut wrong_report_arity = aligned();
    wrong_report_arity[1].intermediates[0].values = vec![0.25, 0.25];
    let mut non_finite_report = aligned();
    non_finite_report[0].intermediates[1].values = vec![f64::NAN];
    let mut wrong_value_arity = aligned();
    wrong_value_arity[1].values = vec![0.5, 0.5];
    let mut misaligned_steps = aligned();
    misaligned_steps[1].intermediates.pop();
    let mut wrong_constraint_arity = aligned();
    wrong_constraint_arity[1].constraints = vec![0.5, 0.5];
    let mut non_finite_constraint = aligned();
    non_finite_constraint[1].constraints = vec![f64::INFINITY];
    let cases = [
        (
            wrong_report_arity,
            "fan tune replicate 1 has an invalid intermediate shape",
        ),
        (
            non_finite_report,
            "fan tune replicate 0 has an invalid intermediate shape",
        ),
        (
            wrong_value_arity,
            "fan tune replicate 1 has 2 objective values; expected 1",
        ),
        (
            misaligned_steps,
            "fan tune replicates must report the same resource steps",
        ),
        (
            wrong_constraint_arity,
            "fan tune replicates must use the same constraint dimensions",
        ),
        (non_finite_constraint, "fan tune constraints must be finite"),
    ];
    for (tune, expected) in cases {
        let fan = ReplicateFan::new_with_tune(tune);
        assert_eq!(fan_conflict(&fan, 1).as_deref(), Some(expected));
    }
}

#[test]
fn fan_validation_refuses_an_objectiveless_study_and_an_empty_fan() {
    let fan = ReplicateFan::new_with_tune(vec![tune_row(0, &[1], Vec::new())]);
    assert_eq!(
        fan_conflict(&fan, 0).as_deref(),
        Some("a fan cannot attach to a study with no objectives")
    );
    assert_eq!(
        fan_conflict(&ReplicateFan::new_with_tune(Vec::new()), 1).as_deref(),
        Some("a replicate fan must contain tune or test rows")
    );
}

#[test]
fn overfit_gap_is_direction_aware() {
    // Maximize: tuning looked better (higher) than test -> positive overfit.
    // (Exactly-representable values so the equality is not a float trap.)
    assert_eq!(super::overfit_gap(Direction::Maximize, 0.75, 0.5), 0.25);
    // Minimize: tuning looked better (lower) than test -> positive overfit.
    assert_eq!(super::overfit_gap(Direction::Minimize, 0.5, 0.75), 0.25);
    // A config that held up (or improved) on test seeds has a non-positive gap.
    assert_eq!(super::overfit_gap(Direction::Maximize, 0.5, 0.75), -0.25);
}

#[test]
fn tune_aggregate_reads_the_first_objective_column() {
    let fan = ReplicateFan::new_with_tune(vec![
        ReplicateResult::new(0, 1, vec![2.0]),
        ReplicateResult::new(1, 2, vec![4.0]),
    ]);
    assert_eq!(fan.tune_aggregate(Aggregate::Mean).unwrap(), 3.0);
    let _ = fan
        .test_aggregate(Aggregate::Mean)
        .expect_err("no test yet");
}
