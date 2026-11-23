#![expect(clippy::unwrap_used, reason = "integration test helpers may unwrap")]
//! The calibration sweep that follows the open-range benchmark: now that
//! automated growth exists, measure the **detection** constants against real
//! trajectories — the pressure threshold's margins, not the growth mechanics
//! (`open_range.rs` owns those).
//!
//! Method: run the *fixed* arm (no widening — the question is when the
//! detector would fire, not what growth does after) and, after every
//! completed trial, compute the `pressure` on each bound over the `top_set`,
//! plus whether the best trial sits in the band (the best-in-band conjunct,
//! measured through the same public `pressure` with a single-value slice).
//! Report, per `(problem, sampler)`, the medians over five seeds of:
//!
//! - **detect** — the first trial where the pressed side reaches
//!   `pressure >= 0.5` *and* the best trial is in the band (censored at the
//!   budget);
//! - **max misplaced** — the highest pressure the pressed side ever
//!   reaches (how far under/over the 0.5 threshold the signal actually
//!   runs);
//! - **max control** — the highest pressure *any* side of a
//!   correctly-bounded problem ever reaches (the false-fire margin).
//!
//! Assertions pin only the two facts the open-range arms already established
//! — `Tpe` detects every smooth misplaced arm, `Random` never does — plus
//! the control margin staying strictly under the threshold, which is what
//! makes 0.5 a *calibrated* value rather than a guess. Everything else is
//! printed evidence for a calibration pass: retuning a constant is a design
//! decision, not this file's.

use atune::atune_core::id::StudyId;
use atune::atune_core::space::{Distribution, ParamSpec, ParamValue, Side, SpaceSchema};
use atune::atune_core::study::{Direction, StudyView};
use atune::atune_core::trial::TrialState;
use atune_bench::harness;
use atune_bench::problem::Problem;
use atune_bench::sampler::SamplerKind;
use atune_core::space;
use std::slice;

const STUDY: StudyId = StudyId::new(0);
const BUDGET: usize = 150;
const SEEDS: [u64; 5] = [11, 23, 37, 53, 71];
/// The calibrated pressure threshold, restated here as the value under test.
const THRESHOLD: f64 = 0.5;

/// One run's detection record.
struct Trace {
    /// First trial where the pressed side fired (threshold + best-in-band),
    /// censored at the budget.
    detect: Option<u64>,
    /// Highest pressure the pressed side reached.
    max_pressed: f64,
    /// Highest pressure any side of any parameter reached.
    max_any: f64,
}

/// Runs the fixed arm and measures the detector after every trial.
fn run_trace(problem: &Problem, kind: SamplerKind, seed: u64, pressed: Option<Side>) -> Trace {
    let sampler = kind.build();
    let schema: SpaceSchema = problem.schema().unwrap();
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize], Some(schema.clone()));
    let mut trace = Trace {
        detect: None,
        max_pressed: 0.0,
        max_any: 0.0,
    };

    for n in 0..BUDGET {
        let number = n as u64;
        let params = harness::suggest(&*sampler, &view, seed, number).unwrap();
        let value = problem.eval(&params);
        harness::record(
            &mut view,
            &schema,
            number,
            params,
            TrialState::Complete,
            Some(value),
        );

        observe_trial_pressure(&view, &schema, pressed, number, &mut trace);
    }
    trace
}

fn observe_trial_pressure(
    view: &StudyView,
    schema: &SpaceSchema,
    pressed: Option<Side>,
    number: u64,
    trace: &mut Trace,
) {
    let top = space::top_set(view);
    if top.is_empty() {
        return;
    }
    let best_value = view.best().and_then(|trial| {
        trial
            .params
            .iter()
            .next()
            .map(|(name, value)| (name.clone(), *value))
    });
    for spec in schema {
        let values: Vec<ParamValue> = top
            .iter()
            .filter_map(|trial| trial.params.get(spec.name()).copied())
            .collect();
        if !values.is_empty() {
            observe_spec_pressure(
                spec,
                &values,
                top.len(),
                best_value.as_ref(),
                pressed,
                number,
                trace,
            );
        }
    }
}

fn observe_spec_pressure(
    spec: &ParamSpec,
    values: &[ParamValue],
    top_len: usize,
    best_value: Option<&(String, ParamValue)>,
    pressed: Option<Side>,
    number: u64,
    trace: &mut Trace,
) {
    for side in [Side::Low, Side::High] {
        let Ok(crowding) = space::pressure(spec.distribution(), side, values, top_len) else {
            continue;
        };
        trace.max_any = trace.max_any.max(crowding);
        if pressed == Some(side) {
            trace.max_pressed = trace.max_pressed.max(crowding);
            detect_pressed_side(spec, side, crowding, best_value, number, trace);
        }
    }
}

fn detect_pressed_side(
    spec: &ParamSpec,
    side: Side,
    crowding: f64,
    best_value: Option<&(String, ParamValue)>,
    number: u64,
    trace: &mut Trace,
) {
    if trace.detect.is_none() && crowding >= THRESHOLD {
        // The detector's second conjunct: the best trial
        // itself sits in the band — measured through the same
        // public surface, as the pressure of a one-value
        // slice.
        let best_in_band = best_value
            .filter(|(name, _)| name == spec.name())
            .map(|(_, value)| {
                space::pressure(spec.distribution(), side, slice::from_ref(value), 1).unwrap_or(0.0)
            })
            .is_some_and(|pressure| pressure >= 1.0);
        if best_in_band {
            trace.detect = Some(number);
        }
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

#[test]
fn a_nan_pressure_does_not_fire_the_detector() {
    let spec =
        ParamSpec::try_new("x", Distribution::try_new_with_float(0.0, 1.0).unwrap()).unwrap();
    let best_value = ("x".to_owned(), ParamValue::F64(1.0));
    let mut trace = Trace {
        detect: None,
        max_pressed: 0.0,
        max_any: 0.0,
    };

    detect_pressed_side(
        &spec,
        Side::High,
        f64::NAN,
        Some(&best_value),
        0,
        &mut trace,
    );

    assert_eq!(trace.detect, None);
}

#[test]
fn the_pressure_threshold_has_measured_margins() {
    // (problem, the side growth would need — `None` for a control).
    let arms: [(Problem, Option<Side>); 6] = [
        (Problem::new_with_sphere(2), None),
        (
            Problem::new_with_sphere(2).with_offsets(vec![8.0, 8.0]),
            Some(Side::High),
        ),
        (Problem::new_with_log_sphere_centered(1, 1e-3, 1e3), None),
        (
            Problem::new_with_log_sphere_displaced(1, 1e-4, 1e-1),
            Some(Side::High),
        ),
        (Problem::new_with_rastrigin(2), None),
        (
            Problem::new_with_rastrigin(2).with_offsets(vec![8.0, 8.0]),
            Some(Side::High),
        ),
    ];
    let samplers = [SamplerKind::Tpe, SamplerKind::Random];

    eprintln!(
        "{:<18} {:<8} {:>8} {:>14} {:>12}  arm",
        "problem", "sampler", "detect", "max misplaced", "max control"
    );
    for (problem, pressed) in &arms {
        for kind in samplers {
            let traces: Vec<Trace> = SEEDS
                .iter()
                .map(|&seed| run_trace(problem, kind, seed, *pressed))
                .collect();
            #[expect(
                clippy::cast_precision_loss,
                reason = "trial numbers are far within f64's exact-integer range"
            )]
            let full_budget = BUDGET as f64;
            #[expect(
                clippy::cast_precision_loss,
                reason = "trial numbers are far within f64's exact-integer range"
            )]
            let detect = median(
                traces
                    .iter()
                    .map(|t| t.detect.map_or(full_budget, |n| n as f64))
                    .collect(),
            );
            let max_pressed = median(traces.iter().map(|t| t.max_pressed).collect());
            let max_any = median(traces.iter().map(|t| t.max_any).collect());
            let arm = if pressed.is_some() {
                "misplaced"
            } else {
                "control"
            };
            let detect_text = if detect >= full_budget * 0.999 {
                "never".to_owned()
            } else {
                format!("{detect:.0}")
            };
            eprintln!(
                "{:<18} {:<8} {:>8} {:>14.3} {:>12.3}  {arm}",
                problem.name(),
                kind.label(),
                detect_text,
                max_pressed,
                max_any,
            );

            let rastrigin = problem.name().starts_with("rastrigin");
            match (pressed, kind) {
                (Some(_), SamplerKind::Tpe) if !rastrigin => {
                    // The established fact: Tpe concentrates its best trials
                    // against a wrong bound, and the detector fires.
                    assert!(
                        traces.iter().all(|t| t.detect.is_some()),
                        "{}: Tpe must detect the pressed bound on every seed",
                        problem.name(),
                    );
                }
                (Some(_), SamplerKind::Random) => {
                    // The calibration datum, quantified: under uniform sampling the
                    // pressed side never reaches the threshold at all.
                    assert!(
                        traces.iter().all(|t| t.max_pressed < THRESHOLD),
                        "{}: Random reached pressure {:.3} — the calibration datum \
                         (never detects) no longer holds",
                        problem.name(),
                        traces
                            .iter()
                            .map(|t| t.max_pressed)
                            .fold(f64::NAN, f64::max),
                    );
                }
                (None, _) if !rastrigin => {
                    // The margin that makes 0.5 calibrated: a correctly
                    // bounded smooth problem never crosses it on any side.
                    assert!(
                        traces.iter().all(|t| t.max_any < THRESHOLD),
                        "{} / {}: a control side reached pressure {:.3} — the \
                         false-fire margin is gone",
                        problem.name(),
                        kind.label(),
                        traces.iter().map(|t| t.max_any).fold(f64::NAN, f64::max),
                    );
                }
                _ => {}
            }
        }
    }
}
