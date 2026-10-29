use super::{GrowthReplay, widen};
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::space::growth::proposal::{Proposal, clamp_to_limit, propose};
use crate::space::growth::{GrowthReason, Open, Side, SpacePolicy};
use crate::space::{Distribution, ParamValue};
use crate::study::{Direction, StudyView};
use crate::trial::{FrozenTrial, TrialState};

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
    assert_eq!(replay.decisions().len(), 1);
    assert_eq!(replay.decisions()[0].reason, GrowthReason::Crowding);
    assert_eq!(replay.decisions()[0].side, Side::High);

    // widen() carries the live range into a declared schema, in
    // declaration order, and injects nothing that is already there.
    let schema = crate::space::SpaceSchema::try_new([crate::space::ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 100.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let widened = widen(&policy, &view, schema).unwrap();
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
    let schema = crate::space::SpaceSchema::try_new([crate::space::ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 100.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let widened = widen(&policy, &view, schema.clone()).unwrap();
    assert_eq!(widened, schema, "no decision, no rebuild");
}

#[test]
fn a_define_by_run_policy_is_injected_into_an_empty_space() {
    let (policy, view) = pressed_view();
    let widened = widen(&policy, &view, crate::space::SpaceSchema::new()).unwrap();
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
    for trial in grown.all().filter(|trial| trial.number.get() >= 16) {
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
    let clamped = clamp_to_limit(&grown, Side::Low, Some(-4.0)).unwrap();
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
    let clamped = clamp_to_limit(&grown, Side::High, Some(10.0)).unwrap();
    assert!(clamped.is_expansion_of(&seed), "{clamped:?} vs {seed:?}");
    assert_eq!(
        clamped,
        Distribution::try_new_with_stepped_int(0, 9, 3).unwrap()
    );
}

/// float arm: a stepped float side snaps to the grid as an integer one
/// does, and the stored `high` stays a grid point.
#[test]
fn stepped_float_limit_clamp_preserves_the_seed_grid() {
    let seed = Distribution::try_new_with_stepped_float(0.0, 9.0, 3.0).unwrap();
    let grown = Distribution::try_new_with_stepped_float(-9.0, 9.0, 3.0).unwrap();
    let clamped = clamp_to_limit(&grown, Side::Low, Some(-4.0)).unwrap();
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
    let clamped = clamp_to_limit(&grown, Side::Low, Some(-6.0)).unwrap();
    assert_eq!(
        clamped,
        Distribution::try_new_with_stepped_float(-6.0, 9.0, 3.0).unwrap()
    );

    let grown = Distribution::try_new_with_stepped_float(0.0, 18.0, 3.0).unwrap();
    let clamped = clamp_to_limit(&grown, Side::High, Some(13.0)).unwrap();
    assert_eq!(
        clamped,
        Distribution::try_new_with_stepped_float(0.0, 12.0, 3.0).unwrap()
    );
    assert!(clamped.is_expansion_of(&seed), "{clamped:?} vs {seed:?}");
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
        Distribution::try_new_with_stepped_int(1, 7, 3).unwrap(),
        // A log int's low must stay a positive integer after dividing by the
        // ratio, so its seed starts where one whole decade fits below.
        Distribution::try_new_with_log_int(10, 100).unwrap(),
    ];
    for seed in seeds {
        for side in [Side::Low, Side::High] {
            let live = match propose(&seed, side, 2.0) {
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
        propose(&seed, Side::Low, 2.0),
        Proposal::Brake(GrowthReason::SignBarrier)
    );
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
/// stays supported. The fixed seed list above missed; this samples shapes.
mod expansion_property {
    use super::{Distribution, ParamValue, Proposal, Side, clamp_to_limit, propose};
    use proptest::prelude::*;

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
                    let points = (0..=cells)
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
            moves in prop::collection::vec((any::<bool>(), 1.1..4.0_f64), 1..8),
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
                match propose(&live, side, factor) {
                    Proposal::Grow(grown, _) => match clamp_to_limit(&grown, side, limit) {
                        Some(clamped) => {
                            live = clamped;
                            *frozen = true;
                        }
                        None => live = grown,
                    },
                    Proposal::AtSignBarrier(barred) => {
                        live = barred;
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
    pub(in crate::space::growth) static TOP_SETS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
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

    assert_eq!(TOP_SETS.with(std::cell::Cell::get), 0);
    assert_eq!(replay.decisions(), decided.as_slice());
}
