//! End-to-end tests for the multi-seed protocol (see
//! `docs/concepts/study-and-trial.md`): the CRN fan through the study loop, deterministic per-seed values, the
//! tune/test split re-ranking, the fan-free k=1 path, and the clean-not-panic
//! edge cases (k=0, no test seeds, a NaN replicate).

#![expect(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "an integration test may panic and compare exact constants"
)]

use atune_core::clock::ManualClock;
use atune_core::id::TrialNumber;
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::sampler::Grid;
use atune_core::scheduler::{Decision, FanReportMode, Scheduler};
use atune_core::seed_protocol::{Aggregate, Pairing, ReplicateFan, ReplicateResult, SeedProtocol};
use atune_core::space::{Assignment, Distribution, ParamSpec, Scale, SpaceSchema};
use atune_core::storage::{MemStorage, Storage};
use atune_core::study::{Budget, Direction, FinalReport, Study, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

mod support;

/// One trial's row of the per-seed trace: `(number, params, seeds, per-seed
/// values, aggregate)`.
type TraceRow = (u64, Vec<f64>, Vec<u64>, Vec<f64>, Vec<f64>);

/// A single-objective study over one float, driven by `protocol`, seed 42.
fn study(protocol: SeedProtocol, trials: u64) -> Study {
    Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials))
        .seed_protocol(protocol)
        .create(StudyConfig::new("multi-seed").with_seed(42))
        .unwrap()
}

/// A deterministic objective whose value depends on both the sampled `x` and the
/// replicate seed — so a fan's per-seed values genuinely differ by seed.
fn seed_dependent(ctx: &mut TrialCtx<'_>) -> atune_core::Result<Outcome> {
    let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
    let seed = ctx.replicate_seed();
    #[expect(clippy::cast_precision_loss, reason = "a small deterministic jitter")]
    let jitter = (seed % 1_000) as f64 / 1_000.0;
    Ok((x + jitter).into())
}

/// A k=3 CRN + IQM study runs deterministically and stores a full per-seed fan.
#[test]
fn a_k3_crn_iqm_study_is_deterministic_end_to_end() {
    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_pairing(Pairing::Paired)
        .with_aggregate(Aggregate::Iqm);

    // The whole per-seed trace of a run: per trial, its params, the k seeds, the
    // k per-seed values, and the aggregate the sampler saw.
    let trace = |s: &Study| -> Vec<TraceRow> {
        let view = s.view().unwrap();
        let mut trials: Vec<_> = view.all().cloned().collect();
        trials.sort_by_key(|t| t.number.get());
        trials
            .iter()
            .map(|t| {
                let fan = s.trial_fan(t.id).unwrap().unwrap();
                let seeds: Vec<u64> = fan.tune.iter().map(|r| r.seed).collect();
                let values: Vec<f64> = fan.tune.iter().map(|r| r.values[0]).collect();
                (
                    t.number.get(),
                    t.params.iter().map(|(_, v)| v.as_f64().unwrap()).collect(),
                    seeds,
                    values,
                    t.values.clone().unwrap(),
                )
            })
            .collect()
    };

    let a = study(protocol, 4);
    a.optimize(seed_dependent).unwrap();
    let ta = trace(&a);

    let b = study(protocol, 4);
    b.optimize(seed_dependent).unwrap();
    let tb = trace(&b);

    assert_eq!(
        ta, tb,
        "same seed => identical per-seed values and aggregate"
    );
    let [first_trial, _, _, _] = ta.as_slice() else {
        panic!("expected `ta` to have length 4, got {}", ta.len());
    };

    // Each trial fanned into exactly 3 replicates, and the trial-level value is
    // the IQM (for k=3, the plain mean) of the three per-seed values.
    for (_, _, seeds, values, aggregate) in &ta {
        assert_eq!(seeds.len(), 3, "k=3 replicates");
        assert_eq!(values.len(), 3);
        // The IQM for k=3 trims nothing and averages the sorted values; match
        // its exact summation order rather than trip over float addition.
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        let mean = sorted.iter().sum::<f64>() / 3.0;
        assert_eq!(
            aggregate,
            &vec![mean],
            "the sampler-visible value is the IQM"
        );
    }

    // Common random numbers: replicate j's seed is identical across all trials.
    for j in 0..3 {
        let seed0 = first_trial.2[j];
        for (_, _, seeds, _, _) in &ta {
            assert_eq!(seeds[j], seed0, "paired replicate {j} must share its seed");
        }
        // …and it is exactly the protocol's paired tune seed.
        assert_eq!(seed0, protocol.tune_seed(42, 0, u32::try_from(j).unwrap()));
    }

    // The per-seed values differ by seed (the fan is not three copies).
    assert!(
        ta.iter().any(|(_, _, _, values, _)| values[0] != values[1]),
        "different seeds must produce different per-seed values"
    );
}

/// k=1 (the default OFF) is the fan-free path: the objective runs exactly once
/// per trial, no fan is stored, and the result matches a study with no protocol.
#[test]
fn k1_is_byte_identical_to_a_non_multi_seed_study() {
    // Baseline: no protocol at all.
    let baseline = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(6))
        .create(StudyConfig::new("multi-seed").with_seed(42))
        .unwrap();
    let baseline_calls = Arc::new(AtomicUsize::new(0));
    let bc = Arc::clone(&baseline_calls);
    baseline
        .optimize(move |ctx| {
            bc.fetch_add(1, Ordering::SeqCst);
            seed_dependent(ctx)
        })
        .unwrap();

    // The explicit single-seed protocol.
    let single = study(SeedProtocol::new().with_tune_seeds(1), 6);
    let single_calls = Arc::new(AtomicUsize::new(0));
    let sc = Arc::clone(&single_calls);
    single
        .optimize(move |ctx| {
            sc.fetch_add(1, Ordering::SeqCst);
            seed_dependent(ctx)
        })
        .unwrap();

    // Same number of objective calls (one per trial, no fan overhead), and the
    // same trial-by-trial result.
    assert_eq!(baseline_calls.load(Ordering::SeqCst), 6);
    assert_eq!(single_calls.load(Ordering::SeqCst), 6);

    let params = |s: &Study| -> Vec<(Vec<f64>, Option<Vec<f64>>)> {
        let view = s.view().unwrap();
        let mut trials: Vec<_> = view.all().cloned().collect();
        trials.sort_by_key(|t| t.number.get());
        trials
            .iter()
            .map(|t| {
                (
                    t.params.iter().map(|(_, v)| v.as_f64().unwrap()).collect(),
                    t.values.clone(),
                )
            })
            .collect()
    };
    assert_eq!(params(&baseline), params(&single));

    // No fan blob was stored for a single-seed study.
    let view = single.view().unwrap();
    for trial in view.all() {
        assert!(
            single.trial_fan(trial.id).unwrap().is_none(),
            "a k=1 study stores no fan"
        );
        assert_eq!(trial.replicates, [] as [ReplicateResult; 0]);
    }
}

/// The tune/test split re-ranks: a configuration that overfits its tune seeds is
/// demoted on held-out test seeds, and the reported best is the test-ranked one.
#[test]
fn the_tune_test_split_reranks_the_overfit_configuration() {
    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_test_seeds(3)
        .with_pairing(Pairing::Paired)
        .with_aggregate(Aggregate::Mean);

    // Under paired seeds the test seeds are trial-independent; precompute their
    // values so the objective can tell "this is a test seed".
    let test_seed_values: Vec<u64> = (0..3).map(|j| protocol.test_seed(7, 0, j)).collect();

    // Two configurations, enumerated by a grid over c in {0, 1}.
    // Config 0 overfits: 10 on tune seeds, 0 on test seeds.
    // Config 1 is consistent: 5 everywhere.
    let objective = move |ctx: &mut TrialCtx<'_>| {
        let c = ctx.suggest_int("c", 0..=1, Scale::Linear)?;
        let is_test = test_seed_values.contains(&ctx.replicate_seed());
        let value = if c == 0 {
            if is_test { 0.0 } else { 10.0 }
        } else {
            5.0
        };
        Ok(Outcome::from(value))
    };

    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "c",
        Distribution::try_new_with_int(0, 1).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::new(Grid::try_new(space.clone()).unwrap()))
        .budget(Budget::new_with_trials(2))
        .seed_protocol(protocol)
        .create(
            StudyConfig::new("overfit")
                .with_seed(7)
                .with_directions([Direction::Maximize])
                .unwrap()
                .with_space(space),
        )
        .unwrap();

    study.optimize_with(&objective).unwrap();

    // Before re-evaluation, the sampler-visible best is the tune-ranked one:
    // config 0 (tune aggregate 10) beats config 1 (5).
    let tune_best = study.best_trial().unwrap().unwrap();
    assert_eq!(tune_best.number.get(), 0, "config 0 wins on tune seeds");
    assert_eq!(tune_best.single_objective_value(), Some(10.0));

    // The final stage re-ranks the top-2 on the disjoint test seeds.
    let report = study.reevaluate_with(&objective, 2).unwrap();
    assert_eq!(report.best, Some(TrialNumber::new(1)));
    assert!(
        report.best_changed_under_test(),
        "held-out seeds must move a different config to the top"
    );

    // The overfit gap is exposed: config 0 looked 10 better on tune than test.
    let overfit = report.entries.iter().find(|e| e.number.get() == 0).unwrap();
    assert_eq!(overfit.tune_value, 10.0);
    assert_eq!(overfit.test_value, 0.0);
    assert_eq!(overfit.overfit_gap, 10.0);

    // best_trial is deliberately left tune-ranked (the sampler's view is a
    // pure function of the tune aggregate); the honest answer is report.best.
    assert_eq!(study.best_trial().unwrap().unwrap().number.get(), 0);

    // The test replicates are stored on config 1's fan alongside its tune ones.
    let fan = study.trial_fan(tune_best.id).unwrap().unwrap();
    assert_eq!(fan.tune.len(), 3);
    assert_eq!(fan.test.len(), 3);
}

/// Held-out selection uses the same feasibility-first population as study
/// ranking: an attractive objective cannot make an infeasible configuration
/// enter the re-evaluation set ahead of a feasible one.
#[test]
fn reevaluation_does_not_select_an_infeasible_objective_winner() {
    let protocol = SeedProtocol::new().with_test_seeds(1);
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "c",
        Distribution::try_new_with_int(0, 1).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::new(Grid::try_new(space.clone()).unwrap()))
        .budget(Budget::new_with_trials(2))
        .seed_protocol(protocol)
        .create(
            StudyConfig::new("reevaluate-constraints")
                .with_seed(7)
                .with_space(space),
        )
        .unwrap();

    let objective = |ctx: &mut TrialCtx<'_>| {
        let c = ctx.suggest_int("c", 0..=1, Scale::Linear)?;
        // Trial 0 has the better objective but violates; trial 1 is feasible.
        ctx.record_constraints(if c == 0 { &[1.0] } else { &[-1.0] })?;
        Ok(if c == 0 { 0.0 } else { 10.0 }.into())
    };
    study.optimize(objective).unwrap();

    let report = study.reevaluate(objective, 1).unwrap();
    assert_eq!(
        report
            .entries
            .iter()
            .map(|entry| entry.number.get())
            .collect::<Vec<_>>(),
        vec![1],
        "feasible trial must be selected despite its worse objective"
    );
    assert_eq!(report.best, Some(TrialNumber::new(1)));
}

#[derive(Clone, Copy, Debug)]
enum HeldoutFault {
    Failure,
    Nan,
    Infinity,
    WrongArity,
}

fn heldout_test_outcome(
    c: i64,
    index: usize,
    fault: HeldoutFault,
    all_ineligible: bool,
) -> atune_core::Result<Outcome> {
    if index == 0 && (c == 0 || all_ineligible) {
        return match fault {
            HeldoutFault::Failure => Err(atune_core::Error::Conflict("held-out failure".into())),
            HeldoutFault::Nan => Ok(f64::NAN.into()),
            HeldoutFault::Infinity => Ok(f64::INFINITY.into()),
            HeldoutFault::WrongArity => Ok(vec![10.0, 11.0].into()),
        };
    }
    if c == 0 {
        return Ok(10.0.into());
    }
    Ok([1.0, 3.0, 5.0, 7.0][index].into())
}

/// Build a two-configuration held-out ranking where configuration 0 has a
/// robustly maskable bad replicate and configuration 1 has a valid aggregate.
fn heldout_eligibility_case(
    aggregate: Aggregate,
    fault: HeldoutFault,
    all_ineligible: bool,
) -> (Study, FinalReport) {
    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_test_seeds(4)
        .with_pairing(Pairing::Paired)
        .with_aggregate(aggregate);
    let test_seed_values: Vec<u64> = (0..4).map(|j| protocol.test_seed(7, 0, j)).collect();
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "c",
        Distribution::try_new_with_int(0, 1).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .sampler(Arc::new(Grid::try_new(space.clone()).unwrap()))
        .budget(Budget::new_with_trials(2))
        .seed_protocol(protocol)
        .create(
            StudyConfig::new("heldout-eligibility")
                .with_seed(7)
                .with_directions([Direction::Maximize])
                .unwrap()
                .with_space(space),
        )
        .unwrap();

    let objective = move |ctx: &mut TrialCtx<'_>| {
        let c = ctx.suggest_int("c", 0..=1, Scale::Linear)?;
        let test_index = test_seed_values
            .iter()
            .position(|seed| *seed == ctx.replicate_seed());
        if let Some(index) = test_index {
            return heldout_test_outcome(c, index, fault, all_ineligible);
        }

        Ok(if c == 0 { 10.0 } else { 5.0 }.into())
    };

    study.optimize_with(&objective).unwrap();
    let report = study.reevaluate_with(&objective, 2).unwrap();
    (study, report)
}

/// Held-out eligibility is checked before robust aggregation: every bad
/// replicate remains in the stored fan, but no Median/IQM result can certify
/// that candidate.
#[test]
fn robust_heldout_aggregates_require_all_finite_expected_arity_replicates() {
    for aggregate in [Aggregate::Median, Aggregate::Iqm] {
        for fault in [
            HeldoutFault::Failure,
            HeldoutFault::Nan,
            HeldoutFault::Infinity,
            HeldoutFault::WrongArity,
        ] {
            let (study, report) = heldout_eligibility_case(aggregate, fault, false);

            assert_eq!(
                report.best,
                Some(TrialNumber::new(1)),
                "{aggregate:?} must exclude {fault:?} from the test ranking"
            );
            assert_eq!(
                report
                    .entries
                    .iter()
                    .map(|entry| entry.number.get())
                    .collect::<Vec<_>>(),
                vec![0, 1],
                "held-out entries retain deterministic tune ranking"
            );
            let invalid = report
                .entries
                .iter()
                .find(|entry| entry.number.get() == 0)
                .unwrap();
            let valid = report
                .entries
                .iter()
                .find(|entry| entry.number.get() == 1)
                .unwrap();
            assert!(invalid.test_value.is_nan());
            assert_eq!(valid.test_value, 4.0, "valid {aggregate:?} aggregate");
            assert_eq!(invalid.tune_value, 10.0);
            assert_eq!(valid.tune_value, 5.0);
            assert_eq!(
                study.best_trial().unwrap().unwrap().number.get(),
                0,
                "held-out ranking must not change tune values"
            );

            let fan = study.trial_fan(invalid.trial).unwrap().unwrap();
            let [first_test, _, _, _] = fan.test.as_slice() else {
                panic!(
                    "all held-out replicates are persisted (expected length 4, got {})",
                    fan.test.len()
                );
            };
            assert_eq!(
                fan.test
                    .iter()
                    .map(|replicate| replicate.replicate)
                    .collect::<Vec<_>>(),
                vec![0, 1, 2, 3]
            );
            if matches!(fault, HeldoutFault::WrongArity) {
                assert_eq!(first_test.values, vec![10.0, 11.0]);
            }
        }
    }
}

/// A report with no eligible held-out candidate has no best, even though every
/// replicate row is retained for inspection.
#[test]
fn an_all_ineligible_heldout_report_has_no_best() {
    for aggregate in [Aggregate::Median, Aggregate::Iqm] {
        let (study, report) = heldout_eligibility_case(aggregate, HeldoutFault::Nan, true);

        assert_eq!(
            report.best, None,
            "{aggregate:?} must not pick an ineligible best"
        );
        assert_eq!(report.entries.len(), 2);
        assert!(report.entries.iter().all(|entry| entry.test_value.is_nan()));
        for entry in &report.entries {
            let fan = study.trial_fan(entry.trial).unwrap().unwrap();
            assert_eq!(fan.test.len(), 4);
        }
    }
}

/// k=0 is treated as a single seed (no fan), not an error or a panic.
#[test]
fn k0_runs_clean_as_a_single_seed() {
    let s = study(SeedProtocol::new().with_tune_seeds(0), 3);
    s.optimize(seed_dependent).unwrap();
    assert_eq!(s.trial_count().unwrap(), 3);
    let view = s.view().unwrap();
    for trial in view.all() {
        assert!(
            s.trial_fan(trial.id).unwrap().is_none(),
            "k=0 stores no fan"
        );
    }
}

/// Re-evaluating with no test seeds is a clean error, not a panic.
#[test]
fn reevaluate_without_test_seeds_is_an_error() {
    let s = study(SeedProtocol::new().with_tune_seeds(3), 2);
    s.optimize(seed_dependent).unwrap();
    let err = s.reevaluate(seed_dependent, 2).unwrap_err();
    assert!(matches!(err, atune_core::Error::Conflict(_)), "got {err:?}");
}

/// A NaN per-seed value is stored and aggregated cleanly — no panic — and the
/// NaN-aggregated trial simply never wins.
#[test]
fn a_nan_replicate_is_clean_not_a_panic() {
    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_aggregate(Aggregate::Mean);
    let s = study(protocol, 3);
    // Replicate 1 of every trial diverges to NaN.
    s.optimize(|ctx| {
        let _ = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
        let value = if ctx.replicate_index() == Some(1) {
            f64::NAN
        } else {
            1.0
        };
        Ok(Outcome::from(value))
    })
    .unwrap();

    let view = s.view().unwrap();
    let mut trials: Vec<_> = view.all().cloned().collect();
    trials.sort_by_key(|t| t.number.get());
    for trial in &trials {
        // The NaN survived into the stored fan, and the aggregate is NaN.
        let fan = s.trial_fan(trial.id).unwrap().unwrap();
        assert!(fan.tune[1].values[0].is_nan(), "the NaN replicate is kept");
        assert!(
            trial.values.as_ref().unwrap()[0].is_nan(),
            "the aggregate of a fan with a NaN is NaN"
        );
    }
    // A study whose every trial aggregated to NaN has no comparable best.
    assert!(s.best_trial().unwrap().is_none(), "NaN never wins");
}

/// A finite fan whose ordinary sum overflows still completes and stores both
/// its finite aggregate and the original per-seed observations.
#[test]
fn a_large_finite_fan_completes_with_finite_aggregate_and_raw_replicates() {
    let s = study(
        SeedProtocol::new()
            .with_tune_seeds(2)
            .with_aggregate(Aggregate::Mean),
        1,
    );
    s.optimize(|_| Ok(1.0e308.into())).unwrap();

    let trials: Vec<_> = s.view().unwrap().all().cloned().collect();
    let [trial] = trials.as_slice() else {
        panic!("expected `trials` to have length 1, got {}", trials.len());
    };
    assert_eq!(trial.state, TrialState::Complete);
    assert_eq!(trial.values.as_deref(), Some(&[1.0e308][..]));

    let fan = s.trial_fan(trial.id).unwrap().unwrap();
    assert_eq!(fan.tune.len(), 2);
    assert_eq!(
        fan.tune
            .iter()
            .map(|replicate| replicate.values[0])
            .collect::<Vec<_>>(),
        vec![1.0e308, 1.0e308],
        "the raw finite observations remain stored"
    );
}

/// The trial with the given per-study `number`, from a study's current view.
fn trial_by_number(study: &Study, number: u64) -> FrozenTrial {
    study
        .view()
        .unwrap()
        .all()
        .find(|t| t.number.get() == number)
        .cloned()
        .unwrap()
}

/// The stored replicate fan of the trial with the given `number`.
fn fan_of(study: &Study, number: u64) -> ReplicateFan {
    let trial = trial_by_number(study, number);
    study.trial_fan(trial.id).unwrap().unwrap()
}

/// The exact defect this fix addresses: the seed protocol is a **persisted study
/// property**, so a study created with a `--seeds 3 --aggregate iqm` fan and then
/// resumed by a *plain* builder (one that sets no protocol) keeps fanning k=3.
///
/// Before the fix the resumed builder's single-seed default won, so new trials
/// were fan-free raw draws while the old ones were 3-replicate IQM aggregates —
/// one study, two incompatible objective semantics. This asserts the stored
/// protocol wins: trials #2 and #3 (created on resume) get 3-replicate fans, not
/// raw draws.
#[test]
fn the_stored_protocol_wins_on_a_plain_resume() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());

    // Create with a k=3 CRN + IQM protocol and run the first two trials.
    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_pairing(Pairing::Paired)
        .with_aggregate(Aggregate::Iqm);
    let created = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .seed_protocol(protocol)
        .create(StudyConfig::new("resume-fan").with_seed(42))
        .unwrap();
    let id = created.id();
    created.optimize(seed_dependent).unwrap();
    for number in 0..2 {
        assert_eq!(
            fan_of(&created, number).tune.len(),
            3,
            "trial #{number} fanned k=3 on the create run"
        );
    }

    // Reopen with a PLAIN builder — no `.seed_protocol(..)` at all — and grow the
    // study to four trials. The stored protocol, not the plain default, must win.
    let resumed = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(4))
        .load(id)
        .unwrap();
    assert_eq!(
        resumed.seed_protocol(),
        protocol,
        "the resumed study restored the stored protocol, not the single-seed default"
    );
    resumed.optimize(seed_dependent).unwrap();
    assert_eq!(resumed.trial_count().unwrap(), 4);

    // The NEW trials #2 and #3 got 3-replicate IQM fans too — not fan-free raw
    // draws. Without the fix these would be k=1, mixing objectives in one study.
    for number in 2..4 {
        let fan = fan_of(&resumed, number);
        assert_eq!(
            fan.tune.len(),
            3,
            "resumed trial #{number} must still fan k=3"
        );
        // Its stored objective is the IQM (for k=3, the plain mean) of the three
        // per-seed values — the aggregate, never a single raw draw.
        let mut sorted: Vec<f64> = fan.tune.iter().map(|r| r.values[0]).collect();
        sorted.sort_by(f64::total_cmp);
        let iqm = sorted.iter().sum::<f64>() / 3.0;
        assert_eq!(
            trial_by_number(&resumed, number).values.unwrap(),
            vec![iqm],
            "the resumed trial's objective is the fan aggregate"
        );
    }
}

/// A non-default [`SeedProtocol`] round-trips through [`MemStorage`]: create with
/// it, read the config back, and it is byte-for-byte the same protocol.
#[test]
fn a_seed_protocol_round_trips_through_mem_storage() {
    let storage = MemStorage::new();
    let protocol = SeedProtocol::new()
        .with_tune_seeds(3)
        .with_test_seeds(2)
        .with_pairing(Pairing::Independent)
        .with_aggregate(Aggregate::Median);
    let cfg = StudyConfig::new("rt")
        .with_seed(1)
        .with_seed_protocol(protocol);
    let id = storage.create_study(cfg).unwrap();
    assert_eq!(storage.study_config(id).unwrap().seed_protocol(), protocol);
}

/// A non-default [`SeedProtocol`] survives a full **on-disk** write→reopen cycle
/// through `JournalStorage`: it is serialized into the create-study record and
/// read back on replay, no new storage op required.
#[cfg(feature = "system")]
#[test]
fn a_seed_protocol_round_trips_through_journal_storage() {
    use atune_core::storage::JournalStorage;

    // A fresh directory, so a leftover journal from an earlier run can never be
    // replayed into this one.
    let dir = support::TempDir::new("proto-rt");
    let path = dir.join("rt.jsonl");

    let protocol = SeedProtocol::new()
        .with_tune_seeds(5)
        .with_test_seeds(3)
        .with_pairing(Pairing::Paired)
        .with_aggregate(Aggregate::MeanMinusStd(0.25));
    // Write and drop the handle, so the reopen replays from disk, not a cache.
    let id = {
        let storage = JournalStorage::try_new(&path).unwrap();
        storage
            .create_study(
                StudyConfig::new("rt")
                    .with_seed(2)
                    .with_seed_protocol(protocol),
            )
            .unwrap()
    };
    let reopened = JournalStorage::try_new(&path).unwrap();
    assert_eq!(
        reopened.study_config(id).unwrap().seed_protocol(),
        protocol,
        "the protocol survived the journal write→reopen cycle"
    );
}

/// A `max_fidelity_units` budget counts a fan's *k* replicates.
///
/// Per-replicate reports live on the fan blob and never reach `storage.report`,
/// Previously `fidelity_used` read 0 for a fanned study and
/// the env-step cap — the first-class RL budget knob — was a silent no-op. A
/// fanned trial now records its total consumed fidelity (summed over
/// replicates) as one trial-level intermediate, so the cap fires. This pins
/// both the single-seed baseline and the fanned case.
#[test]
fn the_fidelity_budget_counts_a_whole_fan() {
    // Each replicate reports steps 1..=10, so it consumes 10 fidelity units;
    // the objective's value is its sampled x.
    fn reports_ten_steps(ctx: &mut TrialCtx<'_>) -> atune_core::Result<Outcome> {
        let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
        for step in 1..=10 {
            ctx.report(step, &[x])?;
        }
        Ok(x.into())
    }

    // Reports 10 steps, then fails at replicate 0 — a diverged RL run.
    fn reports_then_fails(ctx: &mut TrialCtx<'_>) -> atune_core::Result<Outcome> {
        let _x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
        for step in 1..=10 {
            ctx.report(step, &[0.0])?;
        }
        Err(atune_core::Error::Objective("diverged".into()))
    }

    let build = |protocol: SeedProtocol| -> Study {
        Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            // Generous trial cap; the fidelity cap must be what stops the loop.
            .budget(Budget::new_with_trials(50).with_fidelity_units(50))
            .seed_protocol(protocol)
            .create(StudyConfig::new("fidelity").with_seed(7))
            .unwrap()
    };

    // Single-seed: 10 units/trial → the 50-unit cap allows 5 trials
    // (after trial 4, used = 50 ≥ 50, so ask #5 stops).
    let single = build(SeedProtocol::new());
    single.optimize(reports_ten_steps).unwrap();
    assert_eq!(
        single.trial_count().unwrap(),
        5,
        "single-seed: 50 units / 10 per trial = 5 trials"
    );

    // k=3 fan: 30 units/trial → the same 50-unit cap allows only 2 trials
    // (after trial 1, used = 60 ≥ 50). Before the fix this ran all 50.
    let fanned = build(SeedProtocol::new().with_tune_seeds(3));
    fanned.optimize(reports_ten_steps).unwrap();
    assert_eq!(
        fanned.trial_count().unwrap(),
        2,
        "k=3 fan: 30 units/trial, so the 50-unit cap stops after 2 fanned trials"
    );

    // A fan that FAILS mid-way must still charge the steps its replicates ran
    // (a diverged RL run is normal). An earlier fix charged fidelity only on
    // the success path; a later fix charges it on the fail path too.
    // The objective reports 10 steps then fails at replicate 0, so the fan
    // early-returns having consumed 10 units. At a 25-unit cap that allows
    // exactly 3 failing fanned trials (ask 0/1/2 see used 0/10/20 < 25, ask 3
    // sees 30 ≥ 25 and stops). With no charge (the bug) fidelity stayed 0 and
    // the loop ran the full 50-trial budget.
    let failing = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(50).with_fidelity_units(25))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(3))
        .create(StudyConfig::new("fidelity-fail").with_seed(7))
        .unwrap();
    failing.optimize(reports_then_fails).unwrap();
    assert_eq!(
        failing.trial_count().unwrap(),
        3,
        "a failing k=3 fan still charges the 10 steps its first replicate ran, \
         so the 25-unit cap stops after 3, not the full 50-trial budget"
    );
}

struct ForkAtParentStep;

impl Scheduler for ForkAtParentStep {
    fn fan_report_mode(&self) -> FanReportMode {
        FanReportMode::AlignedAggregate
    }

    fn on_report(
        &self,
        _study: &StudyView,
        trial: &TrialMeta,
        step: u64,
        _values: &[f64],
    ) -> atune_core::Result<Decision> {
        if trial.number.get() == 0 && step == 10 {
            return Ok(Decision::Fork {
                parent: trial.id,
                mutation: Assignment::new(),
            });
        }
        Ok(Decision::Continue)
    }
}

#[test]
fn a_forked_two_replicate_fan_charges_each_replicate_from_its_parent_step() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2))
        .scheduler(Arc::new(ForkAtParentStep))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("fan-fork-ledger").with_seed(7))
        .unwrap();
    study
        .optimize(|ctx| {
            let (start, count) = ctx.parent_step().map_or((0, 10), |step| (step, 2));
            for progress in 1..=count {
                let step = start + progress;
                ctx.record_checkpoint(step, format!("step-{step}"))?;
                ctx.report(step, &[1.0])?;
            }
            Ok(1.0.into())
        })
        .unwrap();
    let view = study.view().unwrap();
    let child = view
        .all()
        .find(|trial| trial.parent.is_some())
        .expect("fork child")
        .id;
    let ledger = study.resource_ledger().unwrap();
    let entry = ledger
        .trials
        .iter()
        .find(|entry| entry.trial == child)
        .unwrap();
    assert_eq!(entry.trained, 4);
}

/// **A complete stored test set is reused; anything less is rerun.**
///
/// The held-out stage is the expensive part of an RL protocol. A second
/// `reevaluate` over the same candidates must rank from the stored replicates
/// without calling the objective, while a candidate whose stored set holds a
/// failed replicate (an interrupted run) is rerun in full.
#[test]
fn reevaluate_reuses_a_complete_stored_test_set_and_reruns_a_failed_one() {
    let protocol = SeedProtocol::new()
        .with_tune_seeds(2)
        .with_test_seeds(3)
        .with_pairing(Pairing::Paired)
        .with_aggregate(Aggregate::Mean);
    let study = study(protocol, 4);
    study.optimize(seed_dependent).unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    // The first held-out pass fails trial 0's last test replicate once.
    let fail_once = Arc::new(AtomicUsize::new(1));
    let counted = {
        let calls = Arc::clone(&calls);
        let fail_once = Arc::clone(&fail_once);
        move |ctx: &mut TrialCtx<'_>| {
            calls.fetch_add(1, Ordering::SeqCst);
            if ctx.meta().number.get() == 0
                && ctx.replicate_index() == Some(2)
                && fail_once.fetch_sub(1, Ordering::SeqCst) == 1
            {
                return Err(atune_core::Error::Objective("interrupted".into()));
            }
            seed_dependent(ctx)
        }
    };

    let first = study.reevaluate(&counted, 4).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 4 * 3);
    let zero = first
        .entries
        .iter()
        .find(|entry| entry.number.get() == 0)
        .unwrap();
    assert!(zero.test_value.is_nan(), "a failed replicate is ineligible");

    calls.store(0, Ordering::SeqCst);
    let second = study.reevaluate(&counted, 4).unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        3,
        "only the candidate with a failed stored replicate reruns"
    );
    let zero = second
        .entries
        .iter()
        .find(|entry| entry.number.get() == 0)
        .unwrap();
    assert!(zero.test_value.is_finite());
    for (a, b) in first.entries.iter().zip(&second.entries) {
        if a.number.get() != 0 {
            assert_eq!(a, b, "a reused set ranks exactly as it did");
        }
    }

    calls.store(0, Ordering::SeqCst);
    let third = study.reevaluate(&counted, 4).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0, "every set is now reusable");
    assert_eq!(third, second);
}
