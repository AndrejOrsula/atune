use super::GrowthReplay;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::space::growth::proposal::{self, Proposal};
use crate::space::growth::{GrowthReason, Open, Side, SpacePolicy};
use crate::space::{Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialState};
use std::cell::Cell;

pub(in crate::space::growth) const STUDY: StudyId = StudyId::new(1);

pub(in crate::space::growth) fn view(directions: Vec<Direction>) -> StudyView {
    StudyView::new(STUDY, directions, None)
}

pub(in crate::space::growth) fn complete(number: u64, values: Vec<f64>) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(1000 + number),
        TrialNumber::new(number),
        STUDY,
        0,
    );
    trial.state = TrialState::Complete;
    trial.values = Some(values);
    trial
}

// ---------------------------------------------------------- the replay

/// A completed trial recording one open parameter's value.
fn done(number: u64, objective: f64, name: &str, value: ParamValue) -> FrozenTrial {
    let mut trial = complete(number, vec![objective]);
    trial.params.insert(name, value);
    trial
}

/// A failed trial recording one open parameter's value.
fn failed(number: u64, name: &str, value: ParamValue) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(1000 + number),
        TrialNumber::new(number),
        STUDY,
        0,
    );
    trial.state = TrialState::Failed;
    trial.params.insert(name, value);
    trial
}

/// Sixteen minimizing trials whose four best crowd `x`'s upper bound —
/// the firing shape, one parameter, `uniform(0, 100, open=up)`.
fn pressed_view() -> (SpacePolicy, StudyView) {
    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up())
        .unwrap();
    let mut view = view(vec![Direction::Minimize]);
    for number in 0..16 {
        let value = if number < 4 { 99.5 } else { 50.0 };
        #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
        view.upsert(done(number, number as f64, "x", ParamValue::F64(value)));
    }
    (policy, view)
}

#[test]
fn a_pressed_bound_grows_by_the_factor_and_widen_reports_it() {
    let (policy, view) = pressed_view();
    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(&view);
    assert_eq!(
        replay.live("x"),
        Some(&Distribution::Float {
            low: 0.0,
            high: 200.0,
            log: false,
            step: None
        }),
        "span 100 doubles on the pressed side"
    );
    let [decision] = replay.decisions() else {
        panic!("expected one growth decision");
    };
    assert_eq!(decision.reason, GrowthReason::Crowding);
    assert_eq!(decision.side, Side::High);

    // widen() carries the live range into a declared schema, in
    // declaration order, and injects nothing that is already there.
    let schema = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 100.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let widened = super::widen(&policy, &view, schema).unwrap();
    assert_eq!(
        widened.distribution("x"),
        replay.live("x"),
        "the ask-time space is the replayed live range"
    );
}

#[test]
fn least_violating_prefix_can_drive_growth_before_feasibility() {
    let (policy, mut view) = pressed_view();
    let trials: Vec<FrozenTrial> = view.all().cloned().collect();
    for mut trial in trials {
        trial.constraints = if trial.number.get() < 4 {
            vec![1.0]
        } else {
            vec![2.0]
        };
        view.upsert(trial);
    }

    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(&view);
    assert_eq!(
        replay.live("x"),
        Some(&Distribution::Float {
            low: 0.0,
            high: 200.0,
            log: false,
            step: None
        }),
        "the least-violating constrained front supplies usable boundary evidence"
    );
}

/// Growth uses the same trial-number tie break as [`top_set`]. Equal
/// violations and reversed objectives must still select the first four
/// pressed configurations.
#[test]
fn replay_equal_infeasible_violations_break_ties_by_trial_number() {
    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up())
        .unwrap();
    let mut view = view(vec![Direction::Minimize]);
    for number in 0..16_u64 {
        let value = if number < 4 { 99.5 } else { 50.0 };
        let mut trial = done(
            number,
            f64::from(u32::try_from(15 - number).unwrap()),
            "x",
            ParamValue::F64(value),
        );
        trial.constraints = vec![1.0];
        view.upsert(trial);
    }

    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(&view);
    assert_eq!(
        replay.live("x"),
        Some(&Distribution::Float {
            low: 0.0,
            high: 200.0,
            log: false,
            step: None
        })
    );
}

/// A raw view's front may hold feasible candidates of two declared widths.
/// Each width ranks by objective, here a scramble of the trial number, so
/// ordering across widths by trial number made cycles and the from-scratch
/// sort panicked once the front passed 20 members. The total order ranks the wider
/// declaration first: the top set is the width-2 candidates' best, every one
/// pressing `x`'s upper bound, where the width-1 candidates sit at `x = 50`.
#[test]
fn a_ragged_width_front_ranks_the_wider_declaration_first() {
    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up())
        .unwrap();
    let mut view = view(vec![Direction::Minimize]);
    for number in 0..32_u32 {
        // Width 2 for numbers 2 and 3 modulo 4, width 1 for the rest; the
        // objective is `7n mod 32`, a permutation.
        let wide = number % 4 >= 2;
        let (value, constraints) = if wide {
            (99.5, vec![-1.0, -1.0])
        } else {
            (50.0, vec![-1.0])
        };
        let objective = f64::from(number * 7 % 32);
        let mut trial = done(number.into(), objective, "x", ParamValue::F64(value));
        trial.constraints = constraints;
        view.upsert(trial);
    }

    let widened = super::widen(&policy, &view, SpaceSchema::new()).unwrap();
    assert_eq!(
        widened.distribution("x"),
        Some(&Distribution::Float {
            low: 0.0,
            high: 200.0,
            log: false,
            step: None
        }),
        "the width-2 best press the upper bound"
    );
    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(&view);
    // The width-2 numbers whose `7n mod 32` is 1, 2, 5, 6, 9, 10, 13, 14;
    // 8 of 32.
    assert_eq!(
        replay.top_set(Direction::Minimize),
        [23, 14, 19, 10, 15, 6, 11, 2],
        "the wider declaration's best, by objective"
    );
}

#[test]
fn purity_and_stability_hold_and_warm_equals_cold_across_a_gap_fill() {
    let (policy, view) = pressed_view();

    // Purity: same view, same replay.
    let mut a = GrowthReplay::new(&policy, view.directions());
    a.advance(&view);
    let mut b = GrowthReplay::new(&policy, view.directions());
    b.advance(&view);
    assert_eq!(a, b, "same view => same state");

    // Stability + warm==cold: feed the same trials incrementally with a
    // GAP (trial 7 withheld past the watermark, then filled) — the warm
    // replay must reset and land exactly where the cold one does, and
    // the earlier decisions must be a prefix-stable record.
    let mut warm = GrowthReplay::new(&policy, view.directions());
    // Rebuild a view missing trial 7, advance, then fill the gap.
    let mut missing = StudyView::new(STUDY, vec![Direction::Minimize], None);
    for trial in view.all() {
        if trial.number.get() != 7 {
            missing.upsert(trial.clone());
        }
    }
    warm.advance(&missing);
    warm.advance(&view); // the full view: trial 7 arrives below the watermark
    let mut cold = GrowthReplay::new(&policy, view.directions());
    cold.advance(&view);
    assert_eq!(warm, cold, "gap-fill resets and re-lands exactly");
}

/// The replay watermark is inclusive, so the largest possible trial number
/// cannot overflow. A late gap still rebuilds the prefix, while a duplicate
/// terminal update is consumed once because the view is keyed by number.
#[test]
fn replay_handles_max_number_gaps_duplicates_and_rebuilds() {
    fn terminal(number: u64, objective: f64, value: f64) -> FrozenTrial {
        let mut trial = FrozenTrial::new(TrialId::new(number), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![objective]);
        trial.params.insert("x", ParamValue::F64(value));
        trial
    }

    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up())
        .unwrap();
    let mut view = view(vec![Direction::Minimize]);
    view.upsert(terminal(u64::MAX, 1.0, 50.0));
    view.upsert(terminal(2, 2.0, 50.0));

    let mut warm = GrowthReplay::new(&policy, view.directions());
    warm.advance(&view);
    assert_eq!(warm.watermark, Some(u64::MAX));
    assert_eq!(warm.completed, 2);

    // Trial 1 arrives below the inclusive watermark after 2 and MAX were
    // already consumed: this is a genuine sparse-prefix rebuild.
    view.upsert(terminal(1, 3.0, 50.0));
    warm.advance(&view);
    assert_eq!(warm.watermark, Some(u64::MAX));
    assert_eq!(warm.completed, 3);

    // Replacing an already-consumed terminal record must not count it twice.
    view.upsert(terminal(2, 2.0, 50.0));
    warm.advance(&view);
    assert_eq!(warm.completed, 3);
    assert_eq!(warm.consumed, 3);

    // An unfinished trial below the watermark is not a gap; its finish is.
    let mut late = terminal(3, 4.0, 50.0);
    late.state = TrialState::Running;
    view.upsert(late.clone());
    warm.advance(&view);
    assert_eq!((warm.completed, warm.consumed), (3, 3));
    late.state = TrialState::Complete;
    view.upsert(late);
    warm.advance(&view);
    assert_eq!((warm.completed, warm.consumed), (4, 4));

    let mut cold = GrowthReplay::new(&policy, view.directions());
    cold.advance(&view);
    assert_eq!(warm, cold, "a rebuilt warm replay equals a cold replay");
}

/// Advancing after every state change, with finishes out of number order,
/// unfinished (`Waiting`, `Running`, `Paused`) trials below the watermark,
/// replaced terminal records and late gap fills, lands on exactly the state
/// a cold replay of the same view reaches at every step.
#[test]
fn incremental_replay_equals_a_cold_rebuild_after_interleaved_finishes_and_gap_fills() {
    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up())
        .unwrap();
    let value_of = |number: u64| match number {
        0..=5 => 99.5,
        30..=34 => 150.0,
        _ => 50.0,
    };
    let mut view = view(vec![Direction::Minimize]);
    for number in 0..40 {
        let mut trial = FrozenTrial::new(
            TrialId::new(1000 + number),
            TrialNumber::new(number),
            STUDY,
            0,
        );
        trial.state = if number == 12 {
            TrialState::Waiting
        } else {
            TrialState::Running
        };
        trial.params.insert("x", ParamValue::F64(value_of(number)));
        view.upsert(trial);
    }
    let mut warm = GrowthReplay::new(&policy, view.directions());
    let mut check = |view: &StudyView| {
        warm.advance(view);
        let mut cold = GrowthReplay::new(&policy, view.directions());
        cold.advance(view);
        assert_eq!(warm, cold);
        warm.decisions().len()
    };
    check(&view);
    let finish = |number: u64| {
        if (30..=34).contains(&number) {
            failed(number, "x", ParamValue::F64(value_of(number)))
        } else {
            #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
            done(
                number,
                number as f64,
                "x",
                ParamValue::F64(value_of(number)),
            )
        }
    };
    for step in 0..40_u64 {
        let number = (step * 17) % 40;
        if number == 12 {
            continue;
        }
        if step == 5 {
            let mut paused = view.get(TrialNumber::new(3)).unwrap().clone();
            paused.state = TrialState::Paused;
            view.upsert(paused);
            check(&view);
        }
        view.upsert(finish(number));
        check(&view);
        view.upsert(finish(number));
        check(&view);
    }
    view.upsert(finish(12));
    let decisions = check(&view);
    assert!(decisions > 0, "the pressed bound grew at least once");
}

#[test]
fn the_no_growth_case_returns_the_input_schema_untouched() {
    // Interior optimum: nothing fires, and widen answers with the very
    // same schema value.
    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up())
        .unwrap();
    let mut view = view(vec![Direction::Minimize]);
    for number in 0..20 {
        #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
        view.upsert(done(number, number as f64, "x", ParamValue::F64(50.0)));
    }
    let schema = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 100.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let widened = super::widen(&policy, &view, schema.clone()).unwrap();
    assert_eq!(widened, schema, "no decision, no rebuild");
}

#[test]
fn a_define_by_run_policy_is_injected_into_an_empty_space() {
    let (policy, view) = pressed_view();
    let widened = super::widen(&policy, &view, SpaceSchema::new()).unwrap();
    assert_eq!(
        widened.distribution("x"),
        Some(&Distribution::Float {
            low: 0.0,
            high: 200.0,
            log: false,
            step: None
        }),
        "the policy is a partial declared space, injected live"
    );
}

#[test]
fn an_all_failed_band_rolls_back_and_freezes() {
    let (policy, view) = pressed_view();
    let mut grown = view;
    // Three distinct configurations in the added band (100, 200], every
    // one failed; enough completions after them to pass the cooldown.
    for (offset, value) in [(16, 150.0), (17, 160.0), (18, 170.0)] {
        grown.upsert(failed(offset, "x", ParamValue::F64(value)));
    }
    for number in 19..29 {
        #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
        grown.upsert(done(
            number,
            40.0 + number as f64,
            "x",
            ParamValue::F64(60.0),
        ));
    }
    let mut replay = GrowthReplay::new(&policy, grown.directions());
    replay.advance(&grown);
    assert_eq!(
        replay.braked("x", Side::High),
        Some(GrowthReason::VetoRolledBack),
        "three all-failed configurations give the range back"
    );
    assert_eq!(
        replay.live("x"),
        Some(&Distribution::Float {
            low: 0.0,
            high: 100.0,
            log: false,
            step: None
        }),
        "the bound returned to the band's inner edge"
    );

    // Advanced one finish at a time, the replay lands on the same state.
    let (_, mut incremental) = pressed_view();
    let mut warm = GrowthReplay::new(&policy, incremental.directions());
    warm.advance(&incremental);
    let post_warmup_trials = grown.all().filter(|trial| trial.number.get() >= 16);
    for trial in post_warmup_trials {
        incremental.upsert(trial.clone());
        warm.advance(&incremental);
    }
    assert_eq!(warm, replay);
}

#[test]
fn stepped_growth_keeps_every_recorded_grid_point_supported() {
    // Grid closure: int_step(0, 10, 3) supports {0, 3, 6, 9};
    // growth by whole steps keeps each supported after the move.
    let seed = Distribution::try_new_with_stepped_int(0, 10, 3).unwrap();
    let policy = SpacePolicy::new()
        .insert("k", Open::new(seed.clone()))
        .unwrap();
    let mut view = view(vec![Direction::Minimize]);
    for number in 0..16 {
        let value = if number < 4 { 9 } else { 3 };
        #[expect(clippy::cast_precision_loss, reason = "tiny test numbers")]
        view.upsert(done(number, number as f64, "k", ParamValue::I64(value)));
    }
    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(&view);
    let live = replay.live("k").expect("k is open").clone();
    assert_ne!(live, seed, "the pressed grid grew");
    for point in [0_i64, 3, 6, 9] {
        assert!(
            live.contains(&ParamValue::I64(point)),
            "{point} fell out of support after growth: {live:?}"
        );
    }
}

/// clamping a stepped side to its limit snaps to the seed's grid instead
/// of moving the anchor.
#[test]
fn stepped_limit_clamp_preserves_the_seed_grid() {
    let seed = Distribution::try_new_with_stepped_int(0, 10, 3).unwrap();
    let grown = Distribution::try_new_with_stepped_int(-6, 10, 3).unwrap();
    let clamped = proposal::clamp_to_limit(&grown, Side::Low, Some(-4.0)).unwrap();
    assert!(clamped.is_expansion_of(&seed), "{clamped:?} vs {seed:?}");
    for point in [0_i64, 3, 6, 9] {
        assert!(
            clamped.contains(&ParamValue::I64(point)),
            "{point}: {clamped:?}"
        );
    }
    assert_eq!(
        clamped,
        Distribution::try_new_with_stepped_int(-3, 9, 3).unwrap()
    );

    let grown = Distribution::try_new_with_stepped_int(0, 15, 3).unwrap();
    let clamped = proposal::clamp_to_limit(&grown, Side::High, Some(10.0)).unwrap();
    assert!(clamped.is_expansion_of(&seed), "{clamped:?} vs {seed:?}");
    assert_eq!(
        clamped,
        Distribution::try_new_with_stepped_int(0, 9, 3).unwrap()
    );
}

/// The float arm: a stepped float side snaps to the grid as an integer one
/// does, and the stored `high` stays a grid point.
#[test]
fn stepped_float_limit_clamp_preserves_the_seed_grid() {
    let seed = Distribution::try_new_with_stepped_float(0.0, 9.0, 3.0).unwrap();
    let grown = Distribution::try_new_with_stepped_float(-9.0, 9.0, 3.0).unwrap();
    let clamped = proposal::clamp_to_limit(&grown, Side::Low, Some(-4.0)).unwrap();
    assert_eq!(
        clamped,
        Distribution::try_new_with_stepped_float(-3.0, 9.0, 3.0).unwrap()
    );
    assert!(clamped.is_expansion_of(&seed), "{clamped:?} vs {seed:?}");
    for point in [0.0, 3.0, 6.0, 9.0] {
        assert!(
            clamped.contains(&ParamValue::F64(point)),
            "{point}: {clamped:?}"
        );
    }
    // A limit exactly on a grid point is attainable.
    let clamped = proposal::clamp_to_limit(&grown, Side::Low, Some(-6.0)).unwrap();
    assert_eq!(
        clamped,
        Distribution::try_new_with_stepped_float(-6.0, 9.0, 3.0).unwrap()
    );

    let grown = Distribution::try_new_with_stepped_float(0.0, 18.0, 3.0).unwrap();
    let clamped = proposal::clamp_to_limit(&grown, Side::High, Some(13.0)).unwrap();
    assert_eq!(
        clamped,
        Distribution::try_new_with_stepped_float(0.0, 12.0, 3.0).unwrap()
    );
    assert!(clamped.is_expansion_of(&seed), "{clamped:?} vs {seed:?}");
}

#[test]
fn float_limit_clamp_does_not_clamp_a_nan_bound() {
    let nan_low = Distribution::Float {
        low: f64::NAN,
        high: 10.0,
        log: false,
        step: None,
    };
    assert_eq!(
        proposal::clamp_to_limit(&nan_low, Side::Low, Some(0.0)),
        None
    );
    let nan_high = Distribution::Float {
        low: -10.0,
        high: f64::NAN,
        log: false,
        step: None,
    };
    assert_eq!(
        proposal::clamp_to_limit(&nan_high, Side::High, Some(0.0)),
        None
    );
    let finite = Distribution::Float {
        low: -10.0,
        high: 10.0,
        log: false,
        step: None,
    };
    assert_eq!(
        proposal::clamp_to_limit(&finite, Side::Low, Some(0.0)),
        Some(Distribution::Float {
            low: 0.0,
            high: 10.0,
            log: false,
            step: None,
        }),
        "a finite bound past the limit is clamped"
    );
    assert_eq!(
        proposal::clamp_to_limit(&finite, Side::High, Some(0.0)),
        Some(Distribution::Float {
            low: -10.0,
            high: 0.0,
            log: false,
            step: None,
        }),
        "a finite bound past the limit is clamped"
    );
}

/// When the last grid point inside the limit is the
/// current bound, the side freezes without counting an expansion.
#[test]
fn a_clamp_that_moves_nothing_freezes_without_an_expansion() {
    let seed = Distribution::try_new_with_stepped_int(0, 9, 3).unwrap();
    let policy = SpacePolicy::new()
        .insert("k", Open::new(seed.clone()).up().limit(..=10.0))
        .unwrap();
    let mut view = view(vec![Direction::Minimize]);
    for number in 0..16_u32 {
        let value = if number < 4 { 9 } else { 3 };
        view.upsert(done(
            number.into(),
            f64::from(number),
            "k",
            ParamValue::I64(value),
        ));
    }
    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(&view);
    assert_eq!(
        replay.live("k"),
        Some(&seed),
        "no grid point fits the limit"
    );
    assert_eq!(
        replay.braked("k", Side::High),
        Some(GrowthReason::LimitReached)
    );
    assert!(
        replay
            .decisions()
            .iter()
            .all(|decision| decision.live == seed),
        "no decision may record a moved bound: {:?}",
        replay.decisions()
    );
}

/// Every support shape's proposal is an expansion of its seed.
#[test]
fn every_growth_shape_preserves_its_seed_support() {
    let seeds = [
        Distribution::try_new_with_float(1.0, 2.0).unwrap(),
        Distribution::try_new_with_stepped_float(1.0, 2.0, 0.25).unwrap(),
        Distribution::try_new_with_log_float(1.0, 2.0).unwrap(),
        Distribution::try_new_with_int(1, 2).unwrap(),
        // Low enough above zero that one whole step fits before the sign
        // barrier; `(1, 7, 3)` brakes there without moving.
        Distribution::try_new_with_stepped_int(4, 10, 3).unwrap(),
        // A log int's low must stay a positive integer after dividing by the
        // ratio, so its seed starts where one whole decade fits below.
        Distribution::try_new_with_log_int(10, 100).unwrap(),
    ];
    for seed in seeds {
        for side in [Side::Low, Side::High] {
            let live = match proposal::propose(&seed, side, 2.0) {
                Proposal::Grow(live, _) | Proposal::AtSignBarrier(live) => live,
                Proposal::Brake(reason) => panic!("{seed:?} {side:?}: {reason:?}"),
            };
            assert!(
                live.is_expansion_of(&seed),
                "{seed:?} -> {live:?} ({side:?})"
            );
        }
    }
}

/// a stepped side with `0 < low < step` has no whole step above zero, so
/// it brakes at the sign barrier without counting an expansion.
#[test]
fn stepped_sign_barrier_without_a_new_point_brakes_without_growth() {
    let seed = Distribution::try_new_with_stepped_float(0.2, 1.2, 0.5).unwrap();
    assert_eq!(
        proposal::propose(&seed, Side::Low, 2.0),
        Proposal::Brake(GrowthReason::SignBarrier)
    );
}

/// an integer side keeps its sign as a float side does. A next
/// bound at or past zero lands on the last grid point short of it and freezes.
#[test]
fn an_integer_side_stops_at_the_sign_barrier() {
    let int = |low, high| Distribution::try_new_with_int(low, high).unwrap();
    let stepped =
        |low, high, step| Distribution::try_new_with_stepped_int(low, high, step).unwrap();
    // Crossing (3 - 7 = -4) and landing exactly on zero (5 - 5 = 0).
    assert_eq!(
        proposal::propose(&int(3, 10), Side::Low, 2.0),
        Proposal::AtSignBarrier(int(0, 10))
    );
    assert_eq!(
        proposal::propose(&int(5, 10), Side::Low, 2.0),
        Proposal::AtSignBarrier(int(0, 10))
    );
    assert_eq!(
        proposal::propose(&int(-10, -3), Side::High, 2.0),
        Proposal::AtSignBarrier(int(-10, 0))
    );
    // A stepped side keeps its grid: the last point at or short of zero.
    assert_eq!(
        proposal::propose(&stepped(4, 10, 3), Side::Low, 2.0),
        Proposal::AtSignBarrier(stepped(1, 10, 3))
    );
    assert_eq!(
        proposal::propose(&stepped(-10, -4, 3), Side::High, 2.0),
        Proposal::AtSignBarrier(stepped(-10, -1, 3))
    );
    // No grid point remains before zero, so freeze without moving.
    assert_eq!(
        proposal::propose(&stepped(1, 7, 3), Side::Low, 2.0),
        Proposal::Brake(GrowthReason::SignBarrier)
    );
    // A seed that already touches zero grows across it.
    assert!(matches!(
        proposal::propose(&int(0, 10), Side::Low, 2.0),
        Proposal::Grow(..)
    ));
}

/// a move that crosses zero stops at the sign barrier even when
/// its next bound would also overflow the type; before, the overflow braked
/// first with `NotRepresentable`.
#[test]
fn an_overflowing_move_across_zero_stops_at_the_sign_barrier() {
    let int = |low, high| Distribution::try_new_with_int(low, high).unwrap();
    let float = |low, high| Distribution::try_new_with_float(low, high).unwrap();
    assert_eq!(
        proposal::propose(&int(1, i64::MAX), Side::Low, 3.0),
        Proposal::AtSignBarrier(int(0, i64::MAX))
    );
    assert_eq!(
        proposal::propose(&int(i64::MIN, -1), Side::High, 3.0),
        Proposal::AtSignBarrier(int(i64::MIN, 0))
    );
    assert_eq!(
        proposal::propose(&float(1.0, f64::MAX), Side::Low, 3.0),
        Proposal::AtSignBarrier(float(0.0, f64::MAX))
    );
    assert_eq!(
        proposal::propose(&float(-f64::MAX, -1.0), Side::High, 3.0),
        Proposal::AtSignBarrier(float(-f64::MAX, 0.0))
    );
    // A side that does not cross zero still brakes on the overflow.
    assert_eq!(
        proposal::propose(&int(-1, i64::MAX), Side::High, 3.0),
        Proposal::Brake(GrowthReason::NotRepresentable)
    );
}

/// a float side whose next bound lands exactly on zero freezes there
/// instead of moving to zero unfrozen and crossing on its next step.
#[test]
fn a_float_side_landing_on_zero_freezes_there() {
    let float = |low, high| Distribution::try_new_with_float(low, high).unwrap();
    assert_eq!(
        proposal::propose(&float(2.0, 4.0), Side::Low, 2.0),
        Proposal::AtSignBarrier(float(0.0, 4.0))
    );
    assert_eq!(
        proposal::propose(&float(-4.0, -2.0), Side::High, 2.0),
        Proposal::AtSignBarrier(float(-4.0, 0.0))
    );
}

/// a declared limit short of zero binds before the sign barrier, so the
/// barrier move lands on the limit and freezes there.
#[test]
fn a_limit_short_of_zero_binds_before_the_sign_barrier() {
    let cases = [
        (
            Open::new_with_linear(1.0..=4.0).down().limit(0.5..),
            ParamValue::F64(1.01),
            ParamValue::F64(3.0),
            Distribution::try_new_with_float(0.5, 4.0).unwrap(),
        ),
        (
            Open::new(Distribution::try_new_with_int(3, 30).unwrap())
                .down()
                .limit(1.0..),
            ParamValue::I64(3),
            ParamValue::I64(20),
            Distribution::try_new_with_int(1, 30).unwrap(),
        ),
    ];
    for (open, pressed, rest, expected) in cases {
        let policy = SpacePolicy::new().insert("x", open).unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..16_u32 {
            let value = if number < 4 { pressed } else { rest };
            view.upsert(done(number.into(), number.into(), "x", value));
        }
        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);
        assert_eq!(replay.live("x"), Some(&expected), "{pressed:?}");
        assert_eq!(
            replay.decisions().last().map(|decision| decision.reason),
            Some(GrowthReason::LimitReached),
            "{pressed:?}: {:?}",
            replay.decisions()
        );
    }
}

#[test]
fn a_limit_is_attainable_and_freezes_at_the_ceiling() {
    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up().limit(..=150.0))
        .unwrap();
    let (_, view) = pressed_view();
    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(&view);
    assert_eq!(
        replay.live("x").and_then(|live| match live {
            Distribution::Float { high, .. } => Some(*high),
            _ => None,
        }),
        Some(150.0),
        "the overshooting proposal lands exactly on the limit"
    );
    assert_eq!(
        replay.braked("x", Side::High),
        Some(GrowthReason::LimitReached)
    );
}

/// the monotonicity property [`Distribution::is_expansion_of`] documents.
/// Any seed, grown any number of times on either side, with or without a
/// limit, stays an expansion of its seed, and every value the seed supported
/// stays supported. This samples shapes beyond the fixed seed list above.
mod expansion_property {
    use super::{Distribution, ParamValue, Proposal, Side, proposal};
    use proptest::arbitrary;
    use proptest::prelude::{Strategy, prop, prop_assert, prop_oneof, proptest};

    /// A seed with the raw bounds a limit is placed beyond, and the values it
    /// supports that growth must keep: bounds, a midpoint, every grid point.
    #[derive(Debug, Clone)]
    struct Case {
        seed: Distribution,
        low: f64,
        high: f64,
        log: bool,
        points: Vec<ParamValue>,
    }

    fn float_case(seed: Distribution, low: f64, high: f64, log: bool) -> Case {
        let middle = if log {
            (low * high).sqrt()
        } else {
            (low + high) / 2.0
        };
        Case {
            seed,
            low,
            high,
            log,
            points: vec![
                ParamValue::F64(low),
                ParamValue::F64(middle),
                ParamValue::F64(high),
            ],
        }
    }

    fn int_case(seed: Distribution, low: i32, high: i32, step: i32, log: bool) -> Case {
        let mut points = Vec::new();
        let mut point = low;
        while point <= high {
            points.push(ParamValue::I64(i64::from(point)));
            point += step;
        }
        Case {
            seed,
            low: f64::from(low),
            high: f64::from(high),
            log,
            points,
        }
    }

    fn cases() -> impl Strategy<Value = Case> {
        prop_oneof![
            (-100.0..100.0_f64, 0.1..50.0_f64).prop_filter_map("float", |(low, width)| {
                let high = low + width;
                let seed = Distribution::try_new_with_float(low, high).ok()?;
                Some(float_case(seed, low, high, false))
            }),
            (0.01..10.0_f64, 1.1..100.0_f64).prop_filter_map("log float", |(low, ratio)| {
                let high = low * ratio;
                let seed = Distribution::try_new_with_log_float(low, high).ok()?;
                Some(float_case(seed, low, high, true))
            }),
            (-40_i32..40, 1_u32..12, 1_u8..9).prop_filter_map(
                "stepped float",
                |(cell, cells, eighths)| {
                    let step = f64::from(eighths) * 0.125;
                    let low = f64::from(cell) * step;
                    let high = low + f64::from(cells) * step;
                    let seed = Distribution::try_new_with_stepped_float(low, high, step).ok()?;
                    let points: Vec<ParamValue> = (0..=cells)
                        .map(|index| ParamValue::F64(low + f64::from(index) * step))
                        .collect();
                    Some(Case {
                        seed,
                        low,
                        high,
                        log: false,
                        points,
                    })
                }
            ),
            (-100_i32..100, 1_i32..50).prop_filter_map("int", |(low, width)| {
                let seed = Distribution::try_new_with_int(low.into(), (low + width).into()).ok()?;
                Some(int_case(seed, low, low + width, 1, false))
            }),
            (-30_i32..30, 1_i32..10, 1_i32..7).prop_filter_map(
                "stepped int",
                |(cell, cells, step)| {
                    let (low, high) = (cell * step, (cell + cells) * step);
                    let seed = Distribution::try_new_with_stepped_int(
                        low.into(),
                        high.into(),
                        step.into(),
                    )
                    .ok()?;
                    Some(int_case(seed, low, high, step, false))
                }
            ),
            (1_i32..200, 2_i32..20).prop_filter_map("log int", |(low, ratio)| {
                let high = low * ratio;
                let seed = Distribution::try_new_with_log_int(low.into(), high.into()).ok()?;
                Some(int_case(seed, low, high, 1, true))
            }),
        ]
    }

    proptest! {
        #[test]
        fn growth_keeps_every_seed_value_supported(
            case in cases(),
            moves in prop::collection::vec((arbitrary::any::<bool>(), 1.1..4.0_f64), 1..8),
            beyond_low in prop::option::of(0.0..5.0_f64),
            beyond_high in prop::option::of(0.0..5.0_f64),
        ) {
            let width = case.high - case.low;
            let limit_low = beyond_low.map(|beyond| {
                if case.log { case.low / (1.0 + beyond) } else { case.low - beyond * width }
            });
            let limit_high = beyond_high.map(|beyond| {
                if case.log { case.high * (1.0 + beyond) } else { case.high + beyond * width }
            });
            let mut live = case.seed.clone();
            let (mut low_frozen, mut high_frozen) = (false, false);
            for (high_side, factor) in moves {
                let (side, limit, frozen) = if high_side {
                    (Side::High, limit_high, &mut high_frozen)
                } else {
                    (Side::Low, limit_low, &mut low_frozen)
                };
                if *frozen {
                    continue;
                }
                // The replay's sequence (`GrowthReplay::fire`): propose, clamp
                // to the limit, and freeze a capped, braked or barred side.
                match proposal::propose(&live, side, factor) {
                    Proposal::Grow(grown, _) => match proposal::clamp_to_limit(&grown, side, limit) {
                        Some(clamped) => {
                            live = clamped;
                            *frozen = true;
                        }
                        None => live = grown,
                    },
                    Proposal::AtSignBarrier(barred) => {
                        live = proposal::clamp_to_limit(&barred, side, limit).unwrap_or(barred);
                        *frozen = true;
                    }
                    Proposal::Brake(_) => *frozen = true,
                }
                prop_assert!(
                    live.is_expansion_of(&case.seed),
                    "{:?} -> {live:?} ({side:?}, factor {factor})",
                    case.seed
                );
                for point in &case.points {
                    prop_assert!(
                        live.contains(point),
                        "{point:?} of {:?} fell out of {live:?}",
                        case.seed
                    );
                }
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The top sets this thread's growth replays build, read by the
    /// regression test.
    pub(in crate::space::growth) static TOP_SETS: Cell<usize> =
        const { Cell::new(0) };
}

/// Once no side can decide (here the only open side froze at its limit), a
/// completed trial builds no top set, so a long study stops paying for one
/// per trial.
#[test]
fn a_replay_with_every_side_frozen_builds_no_top_set() {
    let policy = SpacePolicy::new()
        .insert("x", Open::new_with_linear(0.0..=100.0).up().limit(..=150.0))
        .unwrap();
    let (_, mut view) = pressed_view();
    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(&view);
    assert_eq!(
        replay.braked("x", Side::High),
        Some(GrowthReason::LimitReached)
    );
    let decided = replay.decisions().to_vec();

    for number in 16..48_u32 {
        view.upsert(done(
            number.into(),
            f64::from(number),
            "x",
            ParamValue::F64(149.0),
        ));
    }
    TOP_SETS.with(|built| built.set(0));
    replay.advance(&view);

    assert_eq!(TOP_SETS.with(Cell::get), 0);
    assert_eq!(replay.decisions(), decided.as_slice());
}

/// Replays sixteen trials with four best values pressing one bound, then
/// returns the ask-time distribution and its public growth decisions.
fn widened_after_boundary_pressure(
    seed: Distribution,
    open: Open,
    pressing_value: ParamValue,
    interior_value: ParamValue,
) -> (Distribution, Vec<super::GrowthDecision>) {
    let policy = SpacePolicy::new().insert("x", open).unwrap();
    let mut study = view(vec![Direction::Minimize]);
    for number in 0..16_u32 {
        let value = if number < 4 {
            pressing_value
        } else {
            interior_value
        };
        study.upsert(done(u64::from(number), f64::from(number), "x", value));
    }

    let mut replay = GrowthReplay::new(&policy, study.directions());
    replay.advance(&study);
    let decisions = replay.decisions().to_vec();
    let schema = SpaceSchema::try_new([ParamSpec::try_new("x", seed).unwrap()]).unwrap();
    let widened = super::widen(&policy, &study, schema).unwrap();
    (widened.distribution("x").unwrap().clone(), decisions)
}

/// Checks one hand-calculated expansion against its resulting distribution.
fn assert_growth_proposal(
    seed: Distribution,
    side: Side,
    factor: f64,
    expected: &Distribution,
    pressing_value: ParamValue,
    interior_value: ParamValue,
) {
    let open = Open::new(seed.clone()).factor(factor);
    let open = match side {
        Side::Low => open.down(),
        Side::High => open.up(),
    };
    let (actual, decisions) =
        widened_after_boundary_pressure(seed, open, pressing_value, interior_value);
    assert_eq!(&actual, expected);
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].side, side);
    assert_eq!(decisions[0].reason, GrowthReason::Crowding);
}

/// Linear float growth extends either bound by half the original span.
#[test]
fn linear_float_growth_extends_either_bound_by_half_the_span() {
    let low_seed = Distribution::try_new_with_float(-2.0, 6.0).unwrap();
    let (low, low_decisions) = widened_after_boundary_pressure(
        low_seed.clone(),
        Open::new(low_seed).down().factor(1.5),
        ParamValue::F64(-2.0),
        ParamValue::F64(2.0),
    );
    assert_eq!(low, Distribution::try_new_with_float(-6.0, 6.0).unwrap());
    assert_eq!(low_decisions.len(), 1);
    assert_eq!(low_decisions[0].side, Side::Low);
    assert_eq!(low_decisions[0].reason, GrowthReason::Crowding);

    let high_seed = Distribution::try_new_with_float(-2.0, 6.0).unwrap();
    let (high, high_decisions) = widened_after_boundary_pressure(
        high_seed.clone(),
        Open::new(high_seed).up().factor(1.5),
        ParamValue::F64(6.0),
        ParamValue::F64(2.0),
    );
    assert_eq!(high, Distribution::try_new_with_float(-2.0, 10.0).unwrap());
    assert_eq!(high_decisions.len(), 1);
    assert_eq!(high_decisions[0].side, Side::High);
    assert_eq!(high_decisions[0].reason, GrowthReason::Crowding);
}

/// Stepped float and integer growth rounds the added span to whole steps.
#[test]
fn stepped_linear_growth_rounds_out_to_whole_steps() {
    let float = Distribution::try_new_with_stepped_float(-2.0, 6.0, 2.0).unwrap();
    let (low, _) = widened_after_boundary_pressure(
        float.clone(),
        Open::new(float).down().factor(1.5),
        ParamValue::F64(-2.0),
        ParamValue::F64(2.0),
    );
    assert_eq!(
        low,
        Distribution::try_new_with_stepped_float(-6.0, 6.0, 2.0).unwrap()
    );
    let float = Distribution::try_new_with_stepped_float(-2.0, 6.0, 2.0).unwrap();
    let (high, _) = widened_after_boundary_pressure(
        float.clone(),
        Open::new(float).up().factor(1.5),
        ParamValue::F64(6.0),
        ParamValue::F64(2.0),
    );
    assert_eq!(
        high,
        Distribution::try_new_with_stepped_float(-2.0, 10.0, 2.0).unwrap()
    );

    let integer = Distribution::try_new_with_stepped_int(-9, 9, 3).unwrap();
    let (low, _) = widened_after_boundary_pressure(
        integer.clone(),
        Open::new(integer).down().factor(1.5),
        ParamValue::I64(-9),
        ParamValue::I64(0),
    );
    assert_eq!(
        low,
        Distribution::try_new_with_stepped_int(-18, 9, 3).unwrap()
    );
    let integer = Distribution::try_new_with_stepped_int(-9, 9, 3).unwrap();
    let (high, _) = widened_after_boundary_pressure(
        integer.clone(),
        Open::new(integer).up().factor(1.5),
        ParamValue::I64(9),
        ParamValue::I64(0),
    );
    assert_eq!(
        high,
        Distribution::try_new_with_stepped_int(-9, 18, 3).unwrap()
    );
}

/// Log float growth uses the range ratio raised to the added span factor.
#[test]
fn logarithmic_float_growth_uses_the_range_ratio() {
    let seed = Distribution::try_new_with_log_float(4.0, 16.0).unwrap();
    assert_growth_proposal(
        seed.clone(),
        Side::Low,
        1.5,
        &Distribution::try_new_with_log_float(2.0, 16.0).unwrap(),
        ParamValue::F64(4.0),
        ParamValue::F64(8.0),
    );
    assert_growth_proposal(
        seed.clone(),
        Side::High,
        1.5,
        &Distribution::try_new_with_log_float(4.0, 32.0).unwrap(),
        ParamValue::F64(16.0),
        ParamValue::F64(8.0),
    );
    // Integral exponent 2 uses two exact multiplications: 4^2 = 16.
    assert_growth_proposal(
        seed.clone(),
        Side::Low,
        3.0,
        &Distribution::try_new_with_log_float(0.25, 16.0).unwrap(),
        ParamValue::F64(4.0),
        ParamValue::F64(8.0),
    );
    assert_growth_proposal(
        seed,
        Side::High,
        3.0,
        &Distribution::try_new_with_log_float(4.0, 256.0).unwrap(),
        ParamValue::F64(16.0),
        ParamValue::F64(8.0),
    );
}

/// Log integer growth rounds low and high bounds in opposite directions.
#[test]
fn logarithmic_integer_growth_rounds_each_bound_outward() {
    let seed = Distribution::try_new_with_log_int(4, 16).unwrap();
    assert_growth_proposal(
        seed.clone(),
        Side::Low,
        1.5,
        &Distribution::try_new_with_log_int(2, 16).unwrap(),
        ParamValue::I64(4),
        ParamValue::I64(8),
    );
    assert_growth_proposal(
        seed,
        Side::High,
        1.5,
        &Distribution::try_new_with_log_int(4, 32).unwrap(),
        ParamValue::I64(16),
        ParamValue::I64(8),
    );
    assert_growth_proposal(
        Distribution::try_new_with_log_int(2, 4).unwrap(),
        Side::Low,
        2.0,
        &Distribution::try_new_with_log_int(1, 4).unwrap(),
        ParamValue::I64(2),
        ParamValue::I64(3),
    );
    // The next factor after one can round to the old edge; one integer step
    // still preserves movement on each side.
    let next_factor = f64::from_bits(1.0_f64.to_bits() + 1);
    assert_growth_proposal(
        Distribution::try_new_with_log_int(2, 3).unwrap(),
        Side::Low,
        next_factor,
        &Distribution::try_new_with_log_int(1, 3).unwrap(),
        ParamValue::I64(2),
        ParamValue::I64(3),
    );
    assert_growth_proposal(
        Distribution::try_new_with_log_int(2, 3).unwrap(),
        Side::High,
        next_factor,
        &Distribution::try_new_with_log_int(2, 4).unwrap(),
        ParamValue::I64(3),
        ParamValue::I64(2),
    );
}

/// A public replay that cannot represent its proposed bound keeps the seed.
#[test]
fn growth_brakes_when_linear_or_log_bounds_are_not_representable() {
    let cases = [
        (
            Distribution::try_new_with_float(-1e308, 1e308).unwrap(),
            2.0,
            1e308,
            0.0,
        ),
        (
            Distribution::try_new_with_float(1.0, 3.0).unwrap(),
            f64::MAX,
            3.0,
            2.0,
        ),
        (
            Distribution::try_new_with_float(1e308, 1.5e308).unwrap(),
            3.0,
            1.5e308,
            1.2e308,
        ),
        (
            Distribution::try_new_with_log_float(1e-308, 1e308).unwrap(),
            2.0,
            1e308,
            1.0,
        ),
        (
            Distribution::try_new_with_log_float(1.0, 2.0).unwrap(),
            f64::MAX,
            2.0,
            1.5,
        ),
    ];

    for (seed, factor, pressing_value, interior_value) in cases {
        let open = Open::new(seed.clone()).up().factor(factor);
        let (widened, decisions) = widened_after_boundary_pressure(
            seed.clone(),
            open,
            ParamValue::F64(pressing_value),
            ParamValue::F64(interior_value),
        );
        assert_eq!(widened, seed);
        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions[0].side, Side::High);
        assert_eq!(decisions[0].reason, GrowthReason::NotRepresentable);
    }
}

/// Legal limits stop stepped growth at an attainable grid point, with growth
/// controls proving that the replay still expands when the cap permits it.
#[test]
fn stepped_growth_stops_at_legal_limits_and_expands_without_a_reached_cap() {
    let high_seed = Distribution::try_new_with_stepped_float(0.0, 2.0, 2.0).unwrap();
    let (high, decisions) = widened_after_boundary_pressure(
        high_seed.clone(),
        Open::new(high_seed).up().limit(..=5.0),
        ParamValue::F64(2.0),
        ParamValue::F64(0.0),
    );
    assert_eq!(
        high,
        Distribution::try_new_with_stepped_float(0.0, 4.0, 2.0).unwrap()
    );
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].side, Side::High);
    assert_eq!(decisions[0].reason, GrowthReason::Crowding);

    let low_seed = Distribution::try_new_with_stepped_float(8.0, 10.0, 2.0).unwrap();
    let (low, _) = widened_after_boundary_pressure(
        low_seed.clone(),
        Open::new(low_seed).down().limit(5.0..),
        ParamValue::F64(8.0),
        ParamValue::F64(10.0),
    );
    assert_eq!(
        low,
        Distribution::try_new_with_stepped_float(6.0, 10.0, 2.0).unwrap()
    );

    let int_seed = Distribution::try_new_with_stepped_int(0, 3, 1).unwrap();
    let (int_high, _) = widened_after_boundary_pressure(
        int_seed.clone(),
        Open::new(int_seed).up().limit(..=5.0),
        ParamValue::I64(3),
        ParamValue::I64(1),
    );
    assert_eq!(
        int_high,
        Distribution::try_new_with_stepped_int(0, 5, 1).unwrap()
    );

    let int_seed = Distribution::try_new_with_stepped_int(8, 11, 1).unwrap();
    let (int_low, _) = widened_after_boundary_pressure(
        int_seed.clone(),
        Open::new(int_seed).down().limit(5.0..),
        ParamValue::I64(8),
        ParamValue::I64(10),
    );
    assert_eq!(
        int_low,
        Distribution::try_new_with_stepped_int(5, 11, 1).unwrap()
    );

    let control_seed = Distribution::try_new_with_stepped_float(0.0, 4.0, 2.0).unwrap();
    let (control, control_decisions) = widened_after_boundary_pressure(
        control_seed.clone(),
        Open::new(control_seed).up().limit(..=10.0),
        ParamValue::F64(4.0),
        ParamValue::F64(2.0),
    );
    assert_eq!(
        control,
        Distribution::try_new_with_stepped_float(0.0, 8.0, 2.0).unwrap()
    );
    assert_eq!(control_decisions.len(), 1);
    assert_eq!(control_decisions[0].reason, GrowthReason::Crowding);
}

#[cfg(test)]
thread_local! {
    /// The candidate comparisons this thread's growth replays made, read by
    /// the bounded-work regression test.
    pub(in crate::space::growth) static QUALITY_CMPS: Cell<usize> =
        const { Cell::new(0) };
}

/// A cold replay of a long study whose open side can decide after every
/// completed trial ranks each candidate into a bounded top set once, instead
/// of re-sorting the whole constraint front per trial: comparisons stay
/// linear in the trials, at most `ceil(log2(64 + 1)) = 7` per candidate, for
/// an unconstrained study and for one whose infeasible prefix gives way to a
/// feasible front.
#[test]
fn a_cold_replay_ranks_each_candidate_in_bounded_work() {
    const TRIALS: u32 = 2_000;
    let unconstrained = |_: u32| Vec::new();
    let constrained = |number: u32| match number {
        0..50 => vec![f64::from(100 - number)],
        _ if number.is_multiple_of(3) => vec![1.0],
        _ => vec![-1.0],
    };
    let shapes: [&dyn Fn(u32) -> Vec<f64>; 2] = [&unconstrained, &constrained];
    for constraints in shapes {
        let policy = SpacePolicy::new()
            .insert("x", Open::new_with_linear(0.0..=100.0).up())
            .unwrap();
        let mut view = view(vec![Direction::Minimize]);
        for number in 0..TRIALS {
            // A scrambled objective over an interior optimum: nothing crowds
            // the bound, so the side stays open and every decision point
            // builds a top set.
            let objective = f64::from((number * 7_919) % 2_003);
            let x = 20.0 + f64::from(number % 61);
            let mut trial = done(number.into(), objective, "x", ParamValue::F64(x));
            trial.constraints = constraints(number);
            view.upsert(trial);
        }

        TOP_SETS.with(|built| built.set(0));
        QUALITY_CMPS.with(|compared| compared.set(0));
        let mut replay = GrowthReplay::new(&policy, view.directions());
        replay.advance(&view);

        assert!(replay.decisions().is_empty(), "{:?}", replay.decisions());
        let trials = usize::try_from(TRIALS).unwrap();
        assert_eq!(
            TOP_SETS.with(Cell::get),
            trials - 15,
            "a top set at every decision point after the 16-trial warmup"
        );
        let compared = QUALITY_CMPS.with(Cell::get);
        // At least one comparison per member joining a non-empty head.
        assert!(
            (trials / 2..=7 * trials).contains(&compared),
            "{compared} comparisons for {trials} candidates"
        );
    }
}

/// The incremental top set matches [`top_set_oracle`] after every finish, for
/// either direction, with
/// finishes out of number order (gap fills that reset the replay), failed,
/// pruned and unfinished trials, `NaN` and infinite objectives, and
/// undeclared, satisfied, violated, overflowing, `NaN`, infinite and ragged
/// constraint vectors.
mod top_set_property {
    use super::super::{Candidate, GrowthReplay};
    use super::STUDY;
    use crate::pareto::{self, Point};
    use crate::space::ParamValue;
    use crate::space::growth::{Open, SpacePolicy, measurement};
    use crate::study::{Direction, StudyView};
    use crate::trial::TrialState;
    use core::ops::Range;
    use core::slice;
    use proptest::arbitrary;
    use proptest::prelude::{
        Just, ProptestConfig, Strategy, TestCaseError, prop, prop_assert_eq, prop_oneof, proptest,
    };

    /// Constraint values reaching every branch of the constraint layer.
    const CONSTRAINTS: [f64; 10] = [
        -1.0,
        -0.0,
        0.5,
        1.0,
        2.0,
        1e308,
        f64::MAX,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    /// Constraint values six times in seven satisfied.
    const FEASIBLE_MOSTLY: [f64; 7] = [
        -1.0,
        -0.0,
        f64::NEG_INFINITY,
        -1.0,
        -0.0,
        f64::NEG_INFINITY,
        0.5,
    ];

    /// Cases of the long-study property, each a few hundred replays.
    const LARGE_CASES: u32 = 32;

    /// Objectives with ties, signed zeros, infinities and `NaN`.
    const OBJECTIVES: [f64; 8] = [
        -1.0,
        -0.0,
        0.0,
        1.0,
        2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    /// The earlier top set: front `0` of the pairwise constrained sort under
    /// a neutral objective (equal to the replay's linear selection,
    /// `the_linear_selection_is_the_pairwise_front`), stably sorted through
    /// the canonical quality order and cut to the top-set size.
    fn top_set_oracle(candidates: &[Candidate], direction: Direction) -> Vec<usize> {
        let neutral = [0.0];
        let points: Vec<Point<'_>> = candidates
            .iter()
            .map(|candidate| Point::new(&neutral, &candidate.constraints))
            .collect();
        let mut order = pareto::pareto_front_indices(&points, &[Direction::Minimize]);
        order.sort_by(|&a, &b| {
            let (a, b) = (&candidates[a], &candidates[b]);
            pareto::quality_cmp(
                Point::new(slice::from_ref(&a.value), &a.constraints),
                a.number,
                Point::new(slice::from_ref(&b.value), &b.constraints),
                b.number,
                &[direction],
            )
        });
        order.truncate(measurement::top_set_size(order.len()));
        order
    }

    /// One generated trial: its state, objective, constraint row and value.
    #[derive(Debug, Clone)]
    struct Trial {
        state: TrialState,
        objective: f64,
        constraints: Vec<f64>,
        x: f64,
    }

    /// A study's trials, in number order, and the order they finish in:
    /// number order, or shuffled so most finishes fill a gap and reset.
    fn studies(
        trials: Range<usize>,
        constraints: &[f64],
    ) -> impl Strategy<Value = (Vec<Trial>, Vec<usize>)> {
        let state = prop::sample::select(vec![
            TrialState::Complete,
            TrialState::Complete,
            TrialState::Complete,
            TrialState::Complete,
            TrialState::Failed,
            TrialState::Pruned,
            TrialState::Running,
        ]);
        let row = prop::collection::vec(prop::sample::select(constraints.to_vec()), 2);
        // One declared width per study, declared by a study-wide share of its
        // rows (none, half, nearly all), or (`ragged`) each row its own width.
        (
            arbitrary::any::<bool>(),
            1_usize..=2,
            prop::sample::select(vec![0.0, 0.5, 0.95]),
        )
            .prop_flat_map(move |(ragged, width, share)| {
                let trial = (
                    state.clone(),
                    prop::sample::select(OBJECTIVES.to_vec()),
                    row.clone(),
                    prop::bool::weighted(share),
                    0_usize..=2,
                    prop::sample::select(vec![0.0, 50.0, 99.5]),
                );
                prop::collection::vec(trial, trials.clone()).prop_map(move |rows| {
                    rows.into_iter()
                        .map(|(state, objective, mut constraints, declared, own, x)| {
                            let len = match (ragged, declared) {
                                (true, _) => own,
                                (false, true) => width,
                                (false, false) => 0,
                            };
                            constraints.truncate(len);
                            Trial {
                                state,
                                objective,
                                constraints,
                                x,
                            }
                        })
                        .collect::<Vec<_>>()
                })
            })
            .prop_flat_map(|trials| {
                let in_order = (0..trials.len()).collect::<Vec<_>>();
                let order = prop_oneof![Just(in_order.clone()), Just(in_order).prop_shuffle()];
                (Just(trials), order)
            })
    }

    /// Finishes `trials` in `finishes` order, comparing the replay's top set
    /// with the oracle after every `every`-th finish and the last.
    fn check(
        trials: &[Trial],
        finishes: &[usize],
        maximize: bool,
        every: usize,
    ) -> Result<(), TestCaseError> {
        let direction = if maximize {
            Direction::Maximize
        } else {
            Direction::Minimize
        };
        let policy = SpacePolicy::new()
            .insert("x", Open::new_with_linear(0.0..=100.0))
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![direction], None);
        let mut replay = GrowthReplay::new(&policy, view.directions());
        for (step, &index) in finishes.iter().enumerate() {
            let generated = &trials[index];
            let mut trial =
                super::complete(u64::try_from(index).unwrap(), vec![generated.objective]);
            trial.state = generated.state;
            trial.constraints.clone_from(&generated.constraints);
            trial.params.insert("x", ParamValue::F64(generated.x));
            view.upsert(trial);
            replay.advance(&view);
            if step % every == 0 || step + 1 == finishes.len() {
                prop_assert_eq!(
                    replay.top_set(direction),
                    top_set_oracle(&replay.candidates, direction)
                );
            }
        }
        // A `NaN` constraint never equals itself, so compare the float-free
        // parts: the front and the decisions.
        let mut cold = GrowthReplay::new(&policy, view.directions());
        cold.advance(&view);
        prop_assert_eq!(&replay.front, &cold.front);
        prop_assert_eq!(replay.decisions(), cold.decisions());
        Ok(())
    }

    proptest! {
        #[test]
        fn the_incremental_top_set_is_the_sorted_front(
            (trials, finishes) in studies(0..48, &CONSTRAINTS),
            maximize in arbitrary::any::<bool>(),
        ) {
            check(&trials, &finishes, maximize, 1)?;
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(LARGE_CASES))]

        /// Mostly feasible studies long enough that a group outgrows the
        /// 64-member head it keeps.
        #[test]
        fn the_incremental_top_set_is_the_sorted_front_past_the_head(
            (trials, finishes) in studies(128..256, &FEASIBLE_MOSTLY),
            maximize in arbitrary::any::<bool>(),
        ) {
            check(&trials, &finishes, maximize, 8)?;
        }
    }
}
