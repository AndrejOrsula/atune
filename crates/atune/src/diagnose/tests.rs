//! Every test builds a study (a [`StudyView`] populated by hand, exactly as
//! `atune_core`'s own test suites do) whose *history* makes a rule fire, then
//! drives it through the one public entry point, [`Diagnosis::compute`] — not
//! by calling a rule function directly with hand-made inputs. A rule that
//! only fires against synthetic inputs is the defect this file exists to
//! catch.
//!
//! One exception, by design: the `variable_params` tests below exercise that
//! shared iterator directly, on a hand-built `SpaceSchema` with no trials at
//! all. It is shared infrastructure the rules iterate through, not a rule
//! itself, and the property it has to demonstrate — a *hypothetical* rule
//! with no `StudyView` history to construct yet inherits the guard — cannot
//! be shown any other way.

#![expect(
    clippy::unreachable,
    clippy::cast_precision_loss,
    reason = "tests may panic (unreachable! included) and compare test-derived floats exactly"
)]
#![allow(
    clippy::float_cmp,
    reason = "tests compare test-derived floats exactly"
)]

use super::{Diagnosis, Finding, Fix, INERT_THRESHOLD, MIN_TRIALS_FOR_INERT, Rule, Unchecked};
use crate::auto_sampler;
use crate::auto_sampler::SamplerChoice;
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::space::{
    Distribution, ParamSpec, ParamValue, Scale, Side, SpacePolicy, SpaceSchema,
};
use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, TrialState};
use std::collections::BTreeMap;

const STUDY: StudyId = StudyId::new(1);

// ------------------------------------------------------------------ helpers

/// A completed trial recording `objective` and each `(name, value, dist)`.
fn complete(
    number: u64,
    objective: Vec<f64>,
    params: &[(&str, ParamValue, Distribution)],
) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(1000 + number),
        TrialNumber::new(number),
        STUDY,
        0,
    );
    trial.state = TrialState::Complete;
    trial.values = Some(objective);
    for (name, value, dist) in params {
        trial.params.insert(*name, *value);
        trial.distributions.insert((*name).to_owned(), dist.clone());
    }
    trial
}

/// A view over `trials`, positioned as if freshly synced.
fn view_of(directions: Vec<Direction>, trials: Vec<FrozenTrial>) -> StudyView {
    let mut view = StudyView::new(STUDY, directions, None);
    for trial in trials {
        view.upsert(trial);
    }
    view
}

fn find<'a>(
    diagnosis: &'a Diagnosis,
    parameter: &str,
    matches: impl Fn(&Rule) -> bool,
) -> Option<&'a Finding> {
    diagnosis
        .findings
        .iter()
        .find(|finding| finding.parameter.as_deref() == Some(parameter) && matches(&finding.rule))
}

/// A study-owned diagnosis consumes the hydrated snapshot, while the raw view
/// entry point remains available for compatibility.
#[test]
fn snapshot_diagnosis_uses_the_hydrated_population() {
    let study = Study::builder()
        .budget(Budget::new_with_trials(8))
        .create(StudyConfig::new("snapshot-diagnosis"))
        .unwrap();
    study
        .optimize(|ctx| {
            let x = ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear)?;
            ctx.record_constraints(&[-1.0])?;
            Ok(x.into())
        })
        .unwrap();

    let snapshot = study.snapshot().unwrap();
    let from_snapshot = Diagnosis::compute_snapshot(&snapshot, None);
    let from_compatibility_view =
        Diagnosis::compute_with_policy(snapshot.view(), None, snapshot.policies());
    assert_eq!(from_snapshot, from_compatibility_view);
    assert_eq!(from_snapshot.completed, 8);
}

// ---------------------------------------------------------- insufficient data

/// Below the trial floor, `atune doctor` says so instead of guessing from
/// noise — no rule is even evaluated.
#[test]
fn insufficient_data_below_the_trial_floor() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let trials: Vec<FrozenTrial> = (0..5)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[("x", ParamValue::F64(0.5), dist.clone())],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert_eq!(diagnosis.completed, 5);
    assert!(diagnosis.insufficient_data);
    assert_eq!(diagnosis.findings, [] as [Finding; 0]);
    assert_eq!(diagnosis.unchecked, [] as [Unchecked; 0]);
}

// -------------------------------------------------------------- empty study

/// A diagnoser that always finds something is useless: a well-specified,
/// correctly-sampled study with a genuinely important, interior parameter
/// gets no findings at all, even though every rule had enough data to fire.
#[test]
fn empty_diagnosis_when_nothing_is_wrong() {
    let dist = Distribution::try_new_with_float(-10.0, 10.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..40 {
        let x = -10.0 + (i as f64) * (20.0 / 39.0);
        let objective = x * x; // minimized by x near 0 -- interior, and x matters
        trials.push(complete(
            i,
            vec![objective],
            &[("x", ParamValue::F64(x), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    // The configured sampler must match what `auto_sampler_choice` picks for
    // this exact realised shape, whichever optional samplers happen to be
    // compiled in -- computed the same way `diagnose` computes it internally,
    // rather than hard-coding a specific `SamplerChoice`.
    let mut expected_space = SpaceSchema::new();
    expected_space.declare("x", dist).unwrap();
    let configured = auto_sampler::auto_sampler_choice(
        &expected_space,
        &Budget::new_with_trials(40),
        &[Direction::Minimize],
        &SpacePolicy::new(),
    )
    .unwrap();

    let diagnosis = Diagnosis::compute(&view, Some(configured));
    assert_eq!(diagnosis.completed, 40);
    assert!(!diagnosis.insufficient_data);
    assert!(
        diagnosis.findings.is_empty(),
        "expected no findings, got {:#?}",
        diagnosis.findings
    );
    assert_eq!(
        diagnosis.unchecked,
        [] as [Unchecked; 0],
        "every rule ran, so this is a real all-clear"
    );

    // Without the sampler, the same study's silence is not an all-clear for
    // the two sampler rules, and the diagnosis says so.
    let blind = Diagnosis::compute(&view, None);
    assert!(blind.findings.is_empty(), "{:#?}", blind.findings);
    let kinds: Vec<&str> = blind.unchecked.iter().map(|check| check.kind).collect();
    assert_eq!(kinds, ["SamplerMismatch", "BudgetStarved"]);
}

/// Below `Inert`'s own trial floor the rule did not run, and the diagnosis
/// names it with the count it needs, ahead of the sampler rules.
#[test]
fn inert_below_its_floor_is_reported_unchecked() {
    let dist = Distribution::try_new_with_float(-10.0, 10.0).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..16)
        .map(|i| {
            let x = -10.0 + f64::from(u32::try_from(i).unwrap()) * (20.0 / 15.0);
            complete(i, vec![x * x], &[("x", ParamValue::F64(x), dist.clone())])
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);
    let diagnosis = Diagnosis::compute(&view, None);
    assert!(!diagnosis.insufficient_data);
    assert_eq!(
        diagnosis.unchecked.first(),
        Some(&Unchecked {
            kind: "Inert",
            reason: format!("needs at least {MIN_TRIALS_FOR_INERT} completed trials (16 so far)"),
        })
    );
    assert_eq!(diagnosis.unchecked.len(), 3);
}

// ------------------------------------------------------------ variable_params

/// The choke point itself, tested directly rather than
/// through one of the value-level rules -- see the file-level doc comment for
/// why.
/// `boundary_pressure`, `interior`, `scale_mismatch` and `inert` all iterate
/// `variable_params(space)` instead of `space` directly, specifically so
/// that the policy-aware `GrowthStopped` rule inherits the pinned/single-valued
/// exclusion by construction: it only has to be written against
/// `variable_params` to get the guard for free, with no
/// `is_pinned`/`has_no_variation` check of its own to remember -- and,
/// on the evidence of three separate reviews each finding this guard
/// missing from a different rule, "remember to write it" is exactly the
/// discipline that does not hold up.
///
/// Simulates that rule's own iteration body without duplicating its full
/// implementation: a plain `for spec in variable_params(&space)` with no
/// guard written anywhere in the loop, over a hand-built space containing
/// one of each shape `has_no_variation` must catch -- a pinned continuous
/// float (`is_pinned`, not `is_single_valued`: see that function's own doc)
/// and a single-choice categorical (`is_single_valued`, not `is_pinned`:
/// `Cat` has no `low`/`high` to compare) -- alongside one ordinary
/// parameter that must survive the filter.
#[test]
fn a_new_rule_written_against_variable_params_inherits_the_guard_for_free() {
    let mut space = SpaceSchema::new();
    space
        .declare(
            "pinned",
            Distribution::try_new_with_float(0.95, 0.95).unwrap(),
        )
        .unwrap();
    space
        .declare(
            "single_choice",
            Distribution::try_new_with_categorical_labels(["only"]).unwrap(),
        )
        .unwrap();
    space
        .declare(
            "variable",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap();

    // The hypothetical new rule's entire body, guard-free by construction.
    let seen: Vec<&str> = super::rules::variable_params(&space)
        .map(ParamSpec::name)
        .collect();

    assert_eq!(
        seen,
        ["variable"],
        "a pinned float and a single-choice categorical must both be excluded from any rule that iterates `variable_params`, with no guard written in the rule itself"
    );
}

// ----------------------------------------------------------- BoundaryPressure

/// The top set crowds the upper bound, and the best trial is one of the
/// crowding trials: `BoundaryPressure` fires on `Side::High`. This fixture
/// also proves the `Interior` suppression correction: the same
/// values trivially satisfy `Interior`'s concentration test too (they are
/// all equal), so if the suppression were missing, `findings.len()` would be
/// 2, not 1.
#[test]
fn boundary_pressure_fires_when_the_top_set_crowds_the_upper_bound() {
    let dist = Distribution::try_new_with_float(0.0, 100.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..16 {
        let objective = f64::from(u32::try_from(i).unwrap());
        // The 4 best (lowest-objective) trials all sit at 99, deep in the
        // outer 2% band; the rest are irrelevant, interior values.
        let lr = if i < 4 { 99.0 } else { 50.0 };
        trials.push(complete(
            i,
            vec![objective],
            &[("lr", ParamValue::F64(lr), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(!diagnosis.insufficient_data);
    assert_eq!(
        diagnosis.findings.len(),
        1,
        "exactly the boundary-pressure finding -- Interior must be suppressed for the same \
         parameter, got {:#?}",
        diagnosis.findings
    );
    let finding = find(&diagnosis, "lr", |rule| {
        matches!(rule, Rule::BoundaryPressure { .. })
    })
    .expect("BoundaryPressure should have fired for `lr`");
    match finding.rule {
        Rule::BoundaryPressure { side, pressure } => {
            assert_eq!(side, Side::High);
            assert_eq!(pressure, 1.0);
        }
        _ => unreachable!(),
    }
    assert_eq!(
        finding.fix.param_line.as_deref(),
        Some("lr=uniform(0, 200)"),
        "the paste-ready fix doubles the span on the crowded side (the finding's Try line)"
    );
}

/// The multi-objective branch has no "best trial" condition: pressure
/// alone is the guard, so a constrained-Pareto-front top set that crowds a
/// bound fires even though `StudyView::best` is always `None` here.
#[test]
fn boundary_pressure_fires_for_a_multi_objective_study_without_a_best_trial() {
    let dist = Distribution::try_new_with_float(0.0, 100.0).unwrap();
    let mut trials = Vec::new();
    // A Pareto front along the two objectives; every front member records
    // `lr` deep in the upper band, so pressure(High) = 1.0 over the whole
    // (small, unpadded) front-only top set.
    for i in 0_u64..10 {
        let objective = vec![
            f64::from(u32::try_from(i).unwrap()),
            10.0 - f64::from(u32::try_from(i).unwrap()),
        ];
        trials.push(complete(
            i,
            objective,
            &[("lr", ParamValue::F64(99.0), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize, Direction::Minimize], trials);
    assert!(view.best().is_none(), "no total order on a Pareto front");

    let diagnosis = Diagnosis::compute(&view, None);
    let finding = find(&diagnosis, "lr", |rule| {
        matches!(rule, Rule::BoundaryPressure { .. })
    });
    assert!(
        finding.is_some(),
        "expected a boundary-pressure finding, got {:#?}",
        diagnosis.findings
    );
}

/// A pinned parameter must never fire
/// `BoundaryPressure` at all -- upstream band membership answers "in band"
/// on *both* sides for `low == high`
/// (`continuous_membership`/`int_membership` short-circuit `v <= low` and
/// `v >= high`, and both hold when they are equal), so without the
/// `is_pinned` guard this fixture would draw two self-contradicting
/// findings ("widen the lower bound" and "widen the upper bound" for the
/// same already-fixed value) -- and the `Inert` fix's own worked example
/// (`--param 'gae_lambda=0.95'`) is exactly how a pin gets
/// created in practice, so this closes a loop the module could otherwise
/// draw against its own advice.
///
/// Uses `Distribution::try_new_with_float(0.95, 0.95)` deliberately, not an
/// `int(5, 5)`: this is the case `Distribution::is_single_valued` does
/// *not* catch (`cardinality()` is architecturally `None` for any
/// continuous float, pinned or not), which is why the guard is `is_pinned`
/// and not a reuse of `inert`'s existing check.
///
/// `Interior` independently needed the same guard (fixed alongside this
/// test's own history, not at the same time it was written): a pinned
/// parameter's recorded values are all identical, which trivially satisfies
/// `fits_factor_of_two_window` (a single repeated value is its own
/// factor-of-2 window), so round 1's `is_pinned` guard on
/// `boundary_pressure` alone only *relocated* the pinned-parameter advice
/// to a "narrow the range to the single point it already is" `Interior`
/// finding rather than removing it — the third appearance of the same
/// feedback loop in this module (`boundary_pressure`, then `inert`, then
/// `interior`). `interior` now shares `has_no_variation` too, so this
/// fixture draws no finding of any kind.
#[test]
fn boundary_pressure_never_fires_for_a_pinned_parameter() {
    let pinned = Distribution::try_new_with_float(0.95, 0.95).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..8)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[("gae_lambda", ParamValue::F64(0.95), pinned.clone())],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        diagnosis.findings.is_empty(),
        "a pinned parameter must draw no finding at all (BoundaryPressure, Interior, or otherwise), got {:#?}",
        diagnosis.findings
    );
}

// ------------------------------------------------------------------- Interior

/// No boundary pressure, and the top set is concentrated inside one
/// factor-of-2 window: `Interior` fires and reports that window.
#[test]
fn interior_fires_on_a_concentrated_top_set_with_no_boundary_pressure() {
    let dist = Distribution::try_new_with_float(0.0, 100.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..10 {
        let objective = f64::from(u32::try_from(i).unwrap());
        // The 4 best trials cluster in [40, 55] -- interior, and within one
        // factor-of-2 window (55 / 40 < 2).
        let width = match i {
            0 => 40.0,
            1 => 45.0,
            2 => 50.0,
            3 => 55.0,
            _ => 20.0,
        };
        trials.push(complete(
            i,
            vec![objective],
            &[("width", ParamValue::F64(width), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    let finding = find(&diagnosis, "width", |rule| {
        matches!(rule, Rule::Interior { .. })
    })
    .unwrap_or_else(|| {
        panic!(
            "expected an Interior finding, got {:#?}",
            diagnosis.findings
        )
    });
    match &finding.rule {
        Rule::Interior { low, high } => {
            assert_eq!(*low, ParamValue::F64(40.0));
            assert_eq!(*high, ParamValue::F64(55.0));
        }
        _ => unreachable!(),
    }
    assert_eq!(
        finding.fix.param_line.as_deref(),
        Some("--param 'width=uniform(40, 55)'")
    );
    assert!(
        find(&diagnosis, "width", |rule| matches!(
            rule,
            Rule::BoundaryPressure { .. }
        ))
        .is_none(),
        "this fixture must not also crowd a bound"
    );
}

/// `interior` needs the same `has_no_variation` guard
/// `boundary_pressure` and `inert` already have, and for
/// the same reason -- a pinned parameter's recorded values are all
/// identical, which trivially satisfies `fits_factor_of_two_window` (a
/// single repeated value is its own factor-of-2 window: `extremes` returns
/// `(v, v)`, and `v / v <= 2.0` always holds). Round 1's `is_pinned` guard on
/// `boundary_pressure` stopped this parameter shape from drawing a
/// contradictory pair of `BoundaryPressure` findings, but that only
/// *relocated* the advice: without `interior`'s own guard, this fixture
/// would instead report "`gae_lambda`'s top trials all land within a factor of
/// 2 of each other (9.500e-1..9.500e-1); the declared range (0.95) may be
/// wider than this parameter needs", with `--param 'gae_lambda=0.95'` as the
/// fix -- narrowing the range to the exact single point it already is. This
/// is the third time the same feedback loop has surfaced in this module.
#[test]
fn interior_never_fires_for_a_pinned_parameter() {
    let pinned = Distribution::try_new_with_float(0.95, 0.95).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..8)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[("gae_lambda", ParamValue::F64(0.95), pinned.clone())],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        find(&diagnosis, "gae_lambda", |rule| matches!(
            rule,
            Rule::Interior { .. }
        ))
        .is_none(),
        "a pinned parameter must never draw an Interior finding -- the narrower range it would suggest is the exact point the parameter already is -- got {:#?}",
        diagnosis.findings
    );
    assert!(
        diagnosis.findings.is_empty(),
        "a pinned parameter must draw no finding of any kind, got {:#?}",
        diagnosis.findings
    );
}

/// A conditional (define-by-run) parameter that
/// only one top-set trial ever recorded must not fire `Interior` on the
/// strength of that one observation, however trivially "concentrated" a
/// single value is (`fits_factor_of_two_window` reads a lone value as its
/// own factor-of-2 window). `enough_evidence` requires at least half the
/// top set to have recorded it -- 1 of 8 does not qualify.
#[test]
fn interior_requires_at_least_half_the_top_set_to_have_recorded_the_parameter() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..32 {
        let objective = f64::from(u32::try_from(i).unwrap());
        // Top set (best 8 of 32) is trials 0..=7; only trial 0 ever suggests
        // `dropout`, at a single value that would trivially "fit" any
        // factor-of-2 window on its own.
        let params: Vec<(&str, ParamValue, Distribution)> = if i == 0 {
            vec![("dropout", ParamValue::F64(0.4), dist.clone())]
        } else {
            Vec::new()
        };
        trials.push(complete(i, vec![objective], &params));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        diagnosis.findings.is_empty(),
        "a parameter 1 of 8 top-set trials recorded must not earn any finding, got {:#?}",
        diagnosis.findings
    );
}

#[test]
fn one_member_top_set_does_not_trigger_interior() {
    let dist = Distribution::try_new_with_float(0.0, 100.0).unwrap();
    let trial = complete(0, vec![1.0], &[("x", ParamValue::F64(50.0), dist)]);
    let view = view_of(vec![Direction::Minimize], vec![trial]);
    let diagnosis = Diagnosis::compute(&view, Some(SamplerChoice::Random));
    assert!(
        find(&diagnosis, "x", |rule| matches!(
            rule,
            Rule::Interior { .. }
        ))
        .is_none(),
        "one observation must not establish a concentrated top set: {:#?}",
        diagnosis.findings
    );
}

// ---------------------------------------------------------------- ScaleMismatch

/// The top set spans more than 2 decades on a declared-linear parameter:
/// `ScaleMismatch` advises `linear -> log`.
///
/// This fixture also demonstrates a co-firing finding: three of
/// the four top-set values (`0.001, 0.01, 1.0`) sit inside the *linear* 2%
/// low band of `float(0.0001, 100.0)` (edge at `0.0001 + 0.02 * 99.9999 ~=
/// 2.0`), including the best trial, so `BoundaryPressure{Low}` fires
/// alongside `ScaleMismatch` -- an artifact of measuring a log-shaped
/// parameter on its declared linear scale, which is exactly what
/// `ScaleMismatch` itself is reporting. The controller's ruling on that
/// finding was not to change the rule (`pressure` is defined on the
/// declared coordinate; suppressing it would need its own justification) but
/// to make the test assert the *complete* set of findings rather than
/// silently tolerating the extra one, so a future change that removes or
/// adds a finding here shows up as a failure.
#[test]
fn scale_mismatch_advises_log_when_the_top_set_spans_decades() {
    let dist = Distribution::try_new_with_float(0.0001, 100.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..10 {
        let objective = f64::from(u32::try_from(i).unwrap());
        let lr = match i {
            0 => 0.001,
            1 => 0.01,
            2 => 1.0,
            3 => 50.0,
            _ => 10.0,
        };
        trials.push(complete(
            i,
            vec![objective],
            &[("lr", ParamValue::F64(lr), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert_eq!(
        diagnosis.findings.len(),
        2,
        "expected exactly ScaleMismatch(to_log) and BoundaryPressure(Low) for `lr`, got {:#?}",
        diagnosis.findings
    );
    let scale = find(&diagnosis, "lr", |rule| {
        matches!(rule, Rule::ScaleMismatch { to_log: true })
    })
    .unwrap_or_else(|| {
        panic!(
            "expected a linear-to-log finding, got {:#?}",
            diagnosis.findings
        )
    });
    assert_eq!(
        scale.fix.param_line.as_deref(),
        Some("--param 'lr=loguniform(0.0001, 100)'")
    );
    let boundary = find(&diagnosis, "lr", |rule| {
        matches!(rule, Rule::BoundaryPressure { .. })
    })
    .unwrap_or_else(|| {
        panic!(
            "expected the co-firing BoundaryPressure(Low) finding this fixture is known to produce, got {:#?}",
            diagnosis.findings
        )
    });
    match boundary.rule {
        Rule::BoundaryPressure { side, pressure } => {
            assert_eq!(side, Side::Low);
            assert_eq!(pressure, 0.75);
        }
        _ => unreachable!(),
    }
}

/// A declared-log parameter whose top set clusters within one factor-of-2
/// window, despite a range wide enough to justify the log scale in the
/// abstract: `ScaleMismatch` advises `log -> linear`.
///
/// `log_to_linear`'s predicate is a strict superset of `Interior`'s own
/// concentration test, so before the `run`
/// reordering fix this fixture also fired `Interior`, advising
/// `--param 'lr=loguniform(90, 105)'` alongside `ScaleMismatch`'s
/// `--param 'lr=uniform(1, 10000)'` -- two mutually exclusive edits for the
/// same parameter. Asserting the complete set (not just finding the one
/// `ScaleMismatch` result) is what makes a regression back to co-firing show
/// up as a test failure instead of silently passing.
#[test]
fn scale_mismatch_advises_linear_when_a_wide_log_range_is_actually_narrow() {
    let dist = Distribution::try_new_with_log_float(1.0, 10000.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..10 {
        let objective = f64::from(u32::try_from(i).unwrap());
        let lr = match i {
            0 => 90.0,
            1 => 95.0,
            2 => 100.0,
            3 => 105.0,
            _ => 500.0,
        };
        trials.push(complete(
            i,
            vec![objective],
            &[("lr", ParamValue::F64(lr), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert_eq!(
        diagnosis.findings.len(),
        1,
        "expected exactly one finding (ScaleMismatch, with Interior suppressed), got {:#?}",
        diagnosis.findings
    );
    let finding = find(&diagnosis, "lr", |rule| {
        matches!(rule, Rule::ScaleMismatch { to_log: false })
    })
    .unwrap_or_else(|| {
        panic!(
            "expected a log-to-linear finding, got {:#?}",
            diagnosis.findings
        )
    });
    assert_eq!(
        finding.fix.param_line.as_deref(),
        Some("--param 'lr=uniform(1, 10000)'")
    );
}

/// Ten trials over a logarithmic integer `width` in `1..=high`, whose best
/// four sit inside a factor-of-two window.
fn narrow_top_set_on_a_log_int(high: i64) -> Diagnosis {
    let dist = Distribution::try_new_with_log_int(1, high).unwrap();
    let trials = (0_u32..10)
        .map(|i| {
            let width = match i {
                0 => 90,
                1 => 95,
                2 => 100,
                3 => 105,
                _ => 400,
            };
            complete(
                u64::from(i),
                vec![f64::from(i)],
                &[("width", ParamValue::I64(width), dist.clone())],
            )
        })
        .collect();
    Diagnosis::compute(&view_of(vec![Direction::Minimize], trials), None)
}

#[test]
fn scale_mismatch_advises_linear_on_a_wide_log_int_that_is_actually_narrow() {
    let diagnosis = narrow_top_set_on_a_log_int(10_000);
    let advised = find(&diagnosis, "width", |rule| {
        matches!(rule, Rule::ScaleMismatch { to_log: false })
    });
    assert!(advised.is_some(), "{:#?}", diagnosis.findings);
}

#[test]
fn scale_mismatch_keeps_a_log_int_declared_under_three_decades() {
    let diagnosis = narrow_top_set_on_a_log_int(999);
    let advised = find(&diagnosis, "width", |rule| {
        matches!(rule, Rule::ScaleMismatch { .. })
    });
    assert!(advised.is_none(), "{:#?}", diagnosis.findings);
}

#[test]
fn widened_log_int_multiplies_the_ratio_on_the_crowded_side() {
    let dist = Distribution::try_new_with_log_int(16, 64).unwrap();
    assert_eq!(
        super::rules::widened(&dist, Side::High),
        Some(Distribution::try_new_with_log_int(16, 256).unwrap())
    );
    assert_eq!(
        super::rules::widened(&dist, Side::Low),
        Some(Distribution::try_new_with_log_int(4, 64).unwrap())
    );
}

#[test]
fn widened_log_int_declines_a_low_bound_that_would_leave_the_positive_range() {
    let dist = Distribution::try_new_with_log_int(4, 64).unwrap();
    assert_eq!(super::rules::widened(&dist, Side::Low), None);
}

#[test]
fn widened_log_int_raises_the_high_bound_by_the_range_ratio() {
    let dist = Distribution::try_new_with_log_int(4, 64).unwrap();
    assert_eq!(
        super::rules::widened(&dist, Side::High),
        Some(Distribution::try_new_with_log_int(4, 1024).unwrap())
    );
}

#[test]
fn widened_log_int_moves_at_least_one_whole_value() {
    // Ratio 3 / 2 = 1.5: the low target floors to 1, one below 2 anyway;
    // the high target ceils to 5.
    let dist = Distribution::try_new_with_log_int(2, 3).unwrap();
    assert_eq!(
        super::rules::widened(&dist, Side::Low),
        Some(Distribution::try_new_with_log_int(1, 3).unwrap())
    );
    assert_eq!(
        super::rules::widened(&dist, Side::High),
        Some(Distribution::try_new_with_log_int(2, 5).unwrap())
    );
}

#[test]
fn widened_measures_the_span_from_a_non_zero_low_bound() {
    let float = Distribution::try_new_with_float(10.0, 30.0).unwrap();
    assert_eq!(
        super::rules::widened(&float, Side::High),
        Some(Distribution::try_new_with_float(10.0, 50.0).unwrap())
    );
    assert_eq!(
        super::rules::widened(&float, Side::Low),
        Some(Distribution::try_new_with_float(-10.0, 30.0).unwrap())
    );
    let int = Distribution::try_new_with_int(10, 30).unwrap();
    assert_eq!(
        super::rules::widened(&int, Side::High),
        Some(Distribution::try_new_with_int(10, 50).unwrap())
    );
    assert_eq!(
        super::rules::widened(&int, Side::Low),
        Some(Distribution::try_new_with_int(-10, 30).unwrap())
    );
}

#[test]
fn widened_declines_a_single_point_range_it_cannot_scale() {
    let float = Distribution::try_new_with_float(5.0, 5.0).unwrap();
    let log_float = Distribution::try_new_with_log_float(2.0, 2.0).unwrap();
    let log_int = Distribution::try_new_with_log_int(4, 4).unwrap();
    for dist in [float, log_float, log_int] {
        assert_eq!(super::rules::widened(&dist, Side::High), None, "{dist:?}");
        assert_eq!(super::rules::widened(&dist, Side::Low), None, "{dist:?}");
    }
}

#[test]
fn widened_moves_a_single_point_integer_range_by_one_step() {
    let int = Distribution::try_new_with_int(5, 5).unwrap();
    assert_eq!(
        super::rules::widened(&int, Side::High),
        Some(Distribution::try_new_with_int(5, 6).unwrap())
    );
    assert_eq!(
        super::rules::widened(&int, Side::Low),
        Some(Distribution::try_new_with_int(4, 5).unwrap())
    );
}

#[test]
fn a_linear_range_spans_decades_from_a_ratio_of_one_hundred() {
    let spans = super::rules::linear_spans_decades;
    let float = Distribution::try_new_with_float(1.0, 1e6).unwrap();
    let int = Distribution::try_new_with_int(1, 1_000_000).unwrap();
    for dist in [&float, &int] {
        assert!(spans(dist, 2.0, 200.0), "ratio exactly 100: {dist:?}");
        assert!(!spans(dist, 5.0, 50.0), "ratio 10: {dist:?}");
    }
}

#[test]
fn a_linear_range_that_reaches_zero_never_spans_decades() {
    let spans = super::rules::linear_spans_decades;
    let float = Distribution::try_new_with_float(0.0, 1e6).unwrap();
    let int = Distribution::try_new_with_int(0, 1_000_000).unwrap();
    assert!(!spans(&float, 1.0, 1000.0));
    assert!(!spans(&int, 1.0, 1000.0));
}

#[test]
fn a_logarithmic_range_never_spans_decades() {
    let spans = super::rules::linear_spans_decades;
    let float = Distribution::try_new_with_log_float(1.0, 1e6).unwrap();
    let int = Distribution::try_new_with_log_int(1, 1_000_000).unwrap();
    assert!(!spans(&float, 1.0, 1000.0));
    assert!(!spans(&int, 1.0, 1000.0));
}

/// A top set whose parameter values are `values`.
fn top_values(values: &[f64]) -> Vec<(ParamValue, f64)> {
    values
        .iter()
        .map(|&value| (ParamValue::F64(value), value))
        .collect()
}

#[test]
fn a_log_range_fits_a_narrow_window_from_three_declared_decades() {
    let fits = super::rules::log_fits_narrow_window;
    let narrow = top_values(&[90.0, 100.0, 180.0]);
    let float = Distribution::try_new_with_log_float(1.0, 1000.0).unwrap();
    let int = Distribution::try_new_with_log_int(1, 1000).unwrap();
    assert!(fits(&float, &narrow), "declared ratio exactly 1000");
    assert!(fits(&int, &narrow), "declared ratio exactly 1000");
    // Under three decades, even where the bounds' product passes 1000.
    let float = Distribution::try_new_with_log_float(10.0, 5000.0).unwrap();
    let int = Distribution::try_new_with_log_int(10, 5000).unwrap();
    assert!(!fits(&float, &narrow));
    assert!(!fits(&int, &narrow));
}

#[test]
fn a_log_range_with_a_wide_top_set_does_not_fit_a_narrow_window() {
    let fits = super::rules::log_fits_narrow_window;
    let wide = top_values(&[1.0, 10.0, 100.0]);
    let float = Distribution::try_new_with_log_float(1.0, 1e6).unwrap();
    let int = Distribution::try_new_with_log_int(1, 1_000_000).unwrap();
    assert!(!fits(&float, &wide));
    assert!(!fits(&int, &wide));
}

#[test]
fn a_linear_range_does_not_fit_a_narrow_log_window() {
    let fits = super::rules::log_fits_narrow_window;
    let narrow = top_values(&[90.0, 100.0]);
    let float = Distribution::try_new_with_float(1.0, 1e6).unwrap();
    assert!(!fits(&float, &narrow));
}

/// The stepped-support guard: a stepped float can never legally be
/// logarithmic (`validate` rejects it), so `ScaleMismatch` must not advise
/// `log` even though the top set otherwise qualifies.
#[test]
fn scale_mismatch_suppresses_log_advice_on_a_stepped_float() {
    let dist = Distribution::try_new_with_stepped_float(1.0, 1000.0, 1.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..10 {
        let objective = f64::from(u32::try_from(i).unwrap());
        let x = match i {
            0 => 2.0,
            1 => 5.0,
            2 => 500.0,
            3 => 900.0,
            _ => 300.0,
        };
        trials.push(complete(
            i,
            vec![objective],
            &[("x", ParamValue::F64(x), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        find(&diagnosis, "x", |rule| matches!(
            rule,
            Rule::ScaleMismatch { .. }
        ))
        .is_none(),
        "a stepped float must never be advised into `log`, got {:#?}",
        diagnosis.findings
    );
}

/// The stepped-support guard, integer case: a logarithmic int is forced
/// to step 1, so advising `log` on `int_step(.., 5)` would silently discard
/// the user's step. Suppressed even though the top set spans exactly the
/// qualifying ratio.
#[test]
fn scale_mismatch_suppresses_log_advice_on_a_stepped_int() {
    let dist = Distribution::try_new_with_stepped_int(5, 1000, 5).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..10 {
        let objective = f64::from(u32::try_from(i).unwrap());
        let x = match i {
            0 => 10,
            1 => 20,
            2 => 500,
            3 => 1000,
            _ => 300,
        };
        trials.push(complete(
            i,
            vec![objective],
            &[("x", ParamValue::I64(x), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        find(&diagnosis, "x", |rule| matches!(
            rule,
            Rule::ScaleMismatch { .. }
        ))
        .is_none(),
        "a step != 1 int must never be advised into `log`, got {:#?}",
        diagnosis.findings
    );
}

/// A conditional parameter only 2 of an
/// 8-member top set ever recorded must not fire `ScaleMismatch` on that
/// sample alone, however wide a ratio the two values happen to span
/// (`0.001` to `1.0` is a 1000x span, comfortably over the 100x linear-to-log
/// threshold). `enough_evidence` requires at least half the top set to have
/// recorded it -- 2 of 8 does not qualify. Also confirms `BoundaryPressure`
/// does not fire from the same two values (`0.001` sits in the low 2% band
/// of `float(0.0001, 10.0)`, but only 1 of the top-set's 8 members does, so
/// `pressure(Low) = 1 / 8 = 0.125 < 0.5`).
#[test]
fn scale_mismatch_requires_at_least_half_the_top_set_to_have_recorded_the_parameter() {
    let dist = Distribution::try_new_with_float(0.0001, 10.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..32 {
        let objective = f64::from(u32::try_from(i).unwrap());
        // Top set (best 8 of 32) is trials 0..=7; only trials 0 and 1 ever
        // suggest `lr`, spanning 1000x on their own.
        let params: Vec<(&str, ParamValue, Distribution)> = match i {
            0 => vec![("lr", ParamValue::F64(0.001), dist.clone())],
            1 => vec![("lr", ParamValue::F64(1.0), dist.clone())],
            _ => Vec::new(),
        };
        trials.push(complete(i, vec![objective], &params));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        diagnosis.findings.is_empty(),
        "a parameter 2 of 8 top-set trials recorded must not earn any finding, got {:#?}",
        diagnosis.findings
    );
}

// ---------------------------------------------------------------------- Inert

/// A parameter with importance below the threshold on the study's only
/// objective, over enough trials, is reported inert and fixed to a good
/// trial's value.
/// The inert test over per-objective importance maps: below the threshold on
/// every objective, reporting the largest.
#[test]
fn inert_needs_every_objective_below_the_threshold() {
    use super::rules;
    let map = |value: f64| BTreeMap::from([(String::from("x"), value)]);
    let low = INERT_THRESHOLD / 4.0;
    let lower = INERT_THRESHOLD / 8.0;
    assert_eq!(rules::inert_on_every_objective(&[], "x"), None);
    assert_eq!(rules::inert_on_every_objective(&[map(low)], "x"), Some(low));
    assert_eq!(
        rules::inert_on_every_objective(&[map(lower), map(low)], "x"),
        Some(low)
    );
    assert_eq!(
        rules::inert_on_every_objective(&[map(low), map(lower)], "x"),
        Some(low)
    );
    assert_eq!(
        rules::inert_on_every_objective(&[map(low), BTreeMap::new()], "x"),
        None
    );
    assert_eq!(
        rules::inert_on_every_objective(&[map(low), map(INERT_THRESHOLD)], "x"),
        None
    );
    assert_eq!(rules::inert_on_every_objective(&[map(0.0)], "y"), None);
}

#[test]
fn inert_fires_for_a_parameter_that_never_mattered() {
    let important_dist = Distribution::try_new_with_int(0, 31).unwrap();
    let noise_dist = Distribution::try_new_with_int(0, 31).unwrap();
    let mut trials = Vec::new();
    for i in 0_i64..32 {
        let objective = i as f64; // "important" drives the objective directly
        let noise = (i * 7) % 32; // a decorrelating permutation of the rank
        trials.push(complete(
            u64::try_from(i).unwrap(),
            vec![objective],
            &[
                ("important", ParamValue::I64(i), important_dist.clone()),
                ("noise", ParamValue::I64(noise), noise_dist.clone()),
            ],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);
    assert_eq!(
        view.completed().count(),
        usize::try_from(MIN_TRIALS_FOR_INERT).unwrap()
    );

    let diagnosis = Diagnosis::compute(&view, None);
    let finding = find(&diagnosis, "noise", |rule| {
        matches!(rule, Rule::Inert { .. })
    })
    .unwrap_or_else(|| {
        panic!(
            "expected `noise` to be inert, got {:#?}",
            diagnosis.findings
        )
    });
    match finding.rule {
        Rule::Inert { importance } => assert!(importance < INERT_THRESHOLD),
        _ => unreachable!(),
    }
    assert!(
        find(&diagnosis, "important", |rule| matches!(
            rule,
            Rule::Inert { .. }
        ))
        .is_none(),
        "the parameter that drives the objective must not be called inert"
    );
}

/// The importance rule's sharpest defence: a parameter some trials never suggested is
/// *absent* from `param_importances`'s output, not present with a low score.
/// Absence must never be read as inert, however unimportant the parameter
/// looks on the trials that did record it.
#[test]
fn inert_never_fires_for_a_parameter_absent_from_some_trials() {
    let important_dist = Distribution::try_new_with_int(0, 31).unwrap();
    let sometimes_dist = Distribution::try_new_with_int(0, 31).unwrap();
    let mut trials = Vec::new();
    for i in 0_i64..32 {
        let objective = i as f64;
        let mut params = vec![("important", ParamValue::I64(i), important_dist.clone())];
        if i % 2 == 0 {
            // Only every other trial ever suggests this one -- dropped by
            // `intersection`, not scored.
            params.push((
                "sometimes",
                ParamValue::I64((i * 7) % 32),
                sometimes_dist.clone(),
            ));
        }
        trials.push(complete(
            u64::try_from(i).unwrap(),
            vec![objective],
            &params,
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        find(&diagnosis, "sometimes", |rule| matches!(
            rule,
            Rule::Inert { .. }
        ))
        .is_none(),
        "a conditionally-suggested parameter must never be called inert on the strength of \
         absence, got {:#?}",
        diagnosis.findings
    );
}

/// Below the trial floor, `Inert` does not fire even for an importance that
/// would otherwise qualify -- importance over a handful of trials is noise.
#[test]
fn inert_requires_its_own_trial_floor() {
    let important_dist = Distribution::try_new_with_int(0, 9).unwrap();
    let noise_dist = Distribution::try_new_with_int(0, 9).unwrap();
    let mut trials = Vec::new();
    for i in 0_i64..10 {
        let objective = i as f64;
        let noise = (i * 3) % 10;
        trials.push(complete(
            u64::try_from(i).unwrap(),
            vec![objective],
            &[
                ("important", ParamValue::I64(i), important_dist.clone()),
                ("noise", ParamValue::I64(noise), noise_dist.clone()),
            ],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);
    assert!(view.completed().count() < usize::try_from(MIN_TRIALS_FOR_INERT).unwrap());

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        find(&diagnosis, "noise", |rule| matches!(
            rule,
            Rule::Inert { .. }
        ))
        .is_none(),
        "10 trials is below the 32-trial floor, so `Inert` must stay silent"
    );
}

/// `inert` must guard against a pinned parameter the same
/// way `boundary_pressure` does, and for the same underlying reason
/// (`Distribution::is_single_valued` cannot see a degenerate *continuous*
/// float -- `cardinality` is architecturally `None` whenever `step` is
/// `None`), but with a different consequence: without `is_pinned` in the
/// mix, `Inert` would report that a parameter which cannot vary at all is
/// unimportant, closing the same feedback loop the pinned-parameter guard
/// closed for `boundary_pressure` -- the module advises pinning a parameter,
/// then complains about the parameter it just told the user to pin.
///
/// `gae_lambda` is pinned via `Distribution::try_new_with_float(0.95, 0.95)` on every
/// trial, deliberately not an `int` (the case `is_single_valued` already
/// catches). 64 trials, not 32: a pinned continuous float's *computed*
/// PED-ANOVA importance is not exactly zero -- the top-set and region
/// densities are fit with different sample counts even though every value
/// is identical, so a bandwidth artifact leaves a small residual divergence
/// that only clears the `INERT_THRESHOLD` (`0.01`) floor once there are
/// enough trials (measured empirically: `0.030` at 8 trials, `0.015` at 32,
/// `0.009` at 64). Below `is_pinned`'s guard, a large enough study would
/// still call a pinned parameter inert on the strength of that residual,
/// which is exactly the false claim this test pins down.
///
/// `Interior` needed the identical guard (added alongside
/// this test): `gae_lambda`'s recorded values are all `0.95`, which
/// trivially satisfies `fits_factor_of_two_window`, so before `interior`
/// gained `has_no_variation` too this fixture also drew a "narrow the range
/// to the single point it already is" finding -- the pinned-parameter
/// advice relocated rather than removed, for the third time in this module.
/// The complete diagnosis is empty now.
#[test]
fn inert_never_fires_for_a_pinned_continuous_float() {
    let important = Distribution::try_new_with_int(0, 63).unwrap();
    let pinned = Distribution::try_new_with_float(0.95, 0.95).unwrap();
    let mut trials = Vec::new();
    for i in 0_i64..64 {
        trials.push(complete(
            u64::try_from(i).unwrap(),
            vec![i as f64],
            &[
                ("important", ParamValue::I64(i), important.clone()),
                ("gae_lambda", ParamValue::F64(0.95), pinned.clone()),
            ],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        diagnosis.findings.is_empty(),
        "a pinned parameter must draw no finding at all (Inert, Interior, or otherwise), and the parameter driving the objective must not be called inert either, got {:#?}",
        diagnosis.findings
    );
}

// --------------------------------------------------------------- SamplerMismatch

/// `Grid` is never the right pick for a continuous space (it cannot be
/// enumerated), regardless of which optional samplers are compiled in, so
/// configuring it is a robust, feature-independent mismatch fixture.
#[test]
fn sampler_mismatch_fires_when_the_configured_sampler_disagrees() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..10)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[("x", ParamValue::F64(0.5), dist.clone())],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, Some(SamplerChoice::Grid));
    let finding = diagnosis
        .findings
        .iter()
        .find(|f| matches!(f.rule, Rule::SamplerMismatch { .. }))
        .unwrap_or_else(|| {
            panic!(
                "expected a SamplerMismatch finding, got {:#?}",
                diagnosis.findings
            )
        });
    match &finding.rule {
        Rule::SamplerMismatch {
            configured,
            suggested,
        } => {
            assert_eq!(configured, "Grid");
            assert_ne!(suggested, "Grid");
        }
        _ => unreachable!(),
    }
    assert!(
        finding.parameter.is_none(),
        "a study-level finding names no single parameter"
    );
}

#[cfg(feature = "cmaes")]
#[test]
fn sampler_mismatch_does_not_treat_completed_trials_as_the_budget() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..10)
        .map(|i| {
            let value = f64::from(u32::try_from(i).unwrap());
            let names: Vec<_> = (0..12).map(|index| format!("x{index}")).collect();
            let params: Vec<_> = names
                .iter()
                .map(|name| (name.as_str(), ParamValue::F64(0.5), dist.clone()))
                .collect();
            complete(i, vec![value], &params)
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);
    let diagnosis = Diagnosis::compute(&view, Some(SamplerChoice::Tpe));
    assert!(
        diagnosis.findings.iter().any(|finding| matches!(
            finding.rule,
            Rule::SamplerMismatch { ref suggested, .. } if suggested == "Cmaes"
        )),
        "the recommendation must use the stable shape route, not the ten completed trials: {:#?}",
        diagnosis.findings
    );
}

/// When the caller does not know the configured sampler, `SamplerMismatch`
/// stays silent rather than guessing.
#[test]
fn sampler_mismatch_is_silent_without_a_known_sampler() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..10)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[("x", ParamValue::F64(0.5), dist.clone())],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, None);
    assert!(
        !diagnosis
            .findings
            .iter()
            .any(|f| matches!(f.rule, Rule::SamplerMismatch { .. })),
        "got {:#?}",
        diagnosis.findings
    );
}

// ---------------------------------------------------------------- BudgetStarved

/// A sampler with no history-fitting floor (`Random`) is never starved,
/// however few trials have completed.
#[test]
fn budget_starved_is_silent_for_a_stateless_sampler() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..8)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[("x", ParamValue::F64(0.5), dist.clone())],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, Some(SamplerChoice::Random));
    assert!(
        !diagnosis
            .findings
            .iter()
            .any(|f| matches!(f.rule, Rule::BudgetStarved { .. })),
        "got {:#?}",
        diagnosis.findings
    );
}

/// `Tpe` wants at least `MIN_TRIALS_TO_DIAGNOSE` trials (the same floor as
/// the global gate, so this rule can never fire below the gate) -- exactly
/// enough trials to clear the gate is exactly enough to satisfy `Tpe` too.
#[test]
fn budget_starved_is_silent_once_the_generic_floor_is_cleared() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..8)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[("x", ParamValue::F64(0.5), dist.clone())],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, Some(SamplerChoice::Tpe));
    assert!(
        !diagnosis
            .findings
            .iter()
            .any(|f| matches!(f.rule, Rule::BudgetStarved { .. })),
        "got {:#?}",
        diagnosis.findings
    );
}

// `BudgetStarved`'s generic floor (`MIN_MODEL_TRIALS = 8`, for `Tpe`,
// `Nsga2` and an unknown sampler) coincides exactly with the module's own
// `MIN_TRIALS_TO_DIAGNOSE` gate -- both are 8 -- so by the time any
// rule runs at all, `completed >= 8` already, and the generic floor can
// never be crossed (see `budget_starved_is_silent_once_the_generic_floor_is_cleared`
// above). `Random`/`Grid`/`Qmc` have no floor at all.
// The *only* way this finding can fire is a floor that scales past 8, which
// only `GpEi` (`dim * 4`) and `Cmaes` (`dim.saturating_mul(10).max(50)`)
// have -- so `Rule::BudgetStarved`, while an unconditional public variant
// (a feature-conditional JSON shape would make the wire format unstable),
// is reachable end to end only in a build with `gp` or `cmaes` compiled in.
// The single firing test was once
// `cfg(feature = "cmaes")` only, so `cargo test -p atune --features
// diagnose` never demonstrated the `GpEi` floor and a `gp`-only build was
// untested; the two tests below cover both floors, each gated on the
// feature its `SamplerChoice` variant needs to exist at all. Exercise both
// with `cargo test -p atune --all-features`.

/// `GpEi`'s floor scales with dimension (`dim * 4`) rather than the generic
/// 8 -- reachable end to end only when the `gp` feature is compiled in,
/// since `SamplerChoice::GpEi` only exists then. Uses 3 tuned parameters
/// (`dim = 3`, so `needed = 12`) because `dim = 1` would give `needed = 4`,
/// below the module's own 8-trial gate and therefore unreachable regardless
/// of the sampler -- the same overlap this whole comment block explains.
#[cfg(feature = "gp")]
#[test]
fn budget_starved_fires_below_a_dimension_scaled_floor_gpei() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..10)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[
                    ("x1", ParamValue::F64(0.5), dist.clone()),
                    ("x2", ParamValue::F64(0.5), dist.clone()),
                    ("x3", ParamValue::F64(0.5), dist.clone()),
                ],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, Some(SamplerChoice::GpEi));
    let finding = diagnosis
        .findings
        .iter()
        .find(|f| matches!(f.rule, Rule::BudgetStarved { .. }))
        .unwrap_or_else(|| {
            panic!(
                "expected a BudgetStarved finding, got {:#?}",
                diagnosis.findings
            )
        });
    match finding.rule {
        Rule::BudgetStarved { completed, needed } => {
            assert_eq!(completed, 10);
            assert_eq!(needed, 12); // dim = 3 -> 3 * 4 = 12
        }
        _ => unreachable!(),
    }
}

/// `Cmaes`'s floor scales with dimension (`dim * 10`, at least 50) rather
/// than the generic 8 -- reachable end to end only when the `cmaes` feature
/// is compiled in, since `SamplerChoice::Cmaes` only exists then.
#[cfg(feature = "cmaes")]
#[test]
fn budget_starved_fires_below_a_dimension_scaled_floor_cmaes() {
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    let trials: Vec<FrozenTrial> = (0_u64..40)
        .map(|i| {
            complete(
                i,
                vec![f64::from(u32::try_from(i).unwrap())],
                &[("x", ParamValue::F64(0.5), dist.clone())],
            )
        })
        .collect();
    let view = view_of(vec![Direction::Minimize], trials);

    let diagnosis = Diagnosis::compute(&view, Some(SamplerChoice::Cmaes));
    let finding = diagnosis
        .findings
        .iter()
        .find(|f| matches!(f.rule, Rule::BudgetStarved { .. }))
        .unwrap_or_else(|| {
            panic!(
                "expected a BudgetStarved finding, got {:#?}",
                diagnosis.findings
            )
        });
    match finding.rule {
        Rule::BudgetStarved { completed, needed } => {
            assert_eq!(completed, 40);
            assert_eq!(needed, 50); // dim = 1 -> max(1 * 10, 50) = 50
        }
        _ => unreachable!(),
    }
}

// -------------------------------------------------------------------- JSON

/// The `--format json` contract: every field a renderer needs
/// is present, self-describing, and camel-free (matching this crate's own
/// `snake_case` convention elsewhere).
#[test]
fn json_shape_is_stable() {
    let dist = Distribution::try_new_with_float(0.0, 100.0).unwrap();
    let mut trials = Vec::new();
    for i in 0_u64..16 {
        let objective = f64::from(u32::try_from(i).unwrap());
        let lr = if i < 4 { 99.0 } else { 50.0 };
        trials.push(complete(
            i,
            vec![objective],
            &[("lr", ParamValue::F64(lr), dist.clone())],
        ));
    }
    let view = view_of(vec![Direction::Minimize], trials);
    let diagnosis = Diagnosis::compute(&view, None);

    let json = serde_json::to_value(&diagnosis).unwrap();
    assert_eq!(json["completed"], 16);
    assert_eq!(json["insufficient_data"], false);
    let findings = json["findings"].as_array().unwrap();
    let [finding] = findings.as_slice() else {
        panic!("expected exactly one finding");
    };
    assert_eq!(finding["parameter"], "lr");
    assert!(finding["message"].as_str().unwrap().contains("lr"));
    assert_eq!(finding["rule"]["kind"], "BoundaryPressure");
    assert_eq!(finding["rule"]["side"], "High");
    assert_eq!(finding["rule"]["pressure"], 1.0);
    assert!(finding["fix"]["description"].is_string());
    assert_eq!(finding["fix"]["param_line"], "lr=uniform(0, 200)");
}

/// `Fix` and `Rule` are plain data even outside a `Finding` -- a sanity check
/// that both derive what the rest of the crate's serialized types do.
#[test]
fn fix_and_rule_serialize_standalone() {
    let fix = Fix {
        description: "example".to_owned(),
        param_line: Some("--param 'x=uniform(0, 1)'".to_owned()),
    };
    let json = serde_json::to_string(&fix).unwrap();
    assert!(json.contains("example"));

    let rule = Rule::BudgetStarved {
        completed: 3,
        needed: 8,
    };
    let json = serde_json::to_value(&rule).unwrap();
    assert_eq!(json["kind"], "BudgetStarved");
    assert_eq!(json["completed"], 3);
    assert_eq!(json["needed"], 8);
}

/// The doubled-range suggestion behind every `Try:` line (`rules::widened`):
/// one case per support shape, plus the refusals that keep it advice-safe.
#[test]
fn widened_doubles_the_span_in_the_right_coordinates() {
    let widen = |dist: &Distribution, side| super::rules::widened(dist, side).unwrap();

    // Linear float: the span doubles on the crowded side only.
    let lin = Distribution::try_new_with_float(0.0, 100.0).unwrap();
    assert_eq!(
        widen(&lin, Side::High),
        Distribution::try_new_with_float(0.0, 200.0).unwrap()
    );
    assert_eq!(
        widen(&lin, Side::Low),
        Distribution::try_new_with_float(-100.0, 100.0).unwrap()
    );

    // Log float: the *ratio* doubles, not the span (the big-step caveat).
    // Compared with a relative tolerance: the doubled bound is a product of
    // inexact decimals, so bit-exactness would pin `0.01 * 1000`'s rounding.
    let log = Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap();
    let close = |a: f64, b: f64| ((a - b) / b).abs() < 1e-12;
    match widen(&log, Side::High) {
        Distribution::Float {
            low,
            high,
            log: true,
            ..
        } => {
            assert_eq!(low, 1e-5);
            assert!(close(high, 1e1), "high = {high}");
        }
        other => panic!("unexpected shape {other:?}"),
    }
    match widen(&log, Side::Low) {
        Distribution::Float {
            low,
            high,
            log: true,
            ..
        } => {
            assert!(close(low, 1e-8), "low = {low}");
            assert_eq!(high, 1e-2);
        }
        other => panic!("unexpected shape {other:?}"),
    }

    // Stepped float: the delta is whole steps, so the grid keeps its anchor
    // (a fractional delta would re-anchor it under recorded values).
    let stepped = Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap();
    assert_eq!(
        widen(&stepped, Side::High),
        Distribution::try_new_with_stepped_float(0.0, 2.0, 0.25).unwrap()
    );
    assert_eq!(
        widen(&stepped, Side::Low),
        Distribution::try_new_with_stepped_float(-1.0, 1.0, 0.25).unwrap()
    );

    // Stepped int: `int_step(0, 10, 3)` supports {0, 3, 6, 9}; the delta is
    // a whole number of steps rounded away, so every supported value stays
    // supported after growth in either direction.
    let grid = Distribution::try_new_with_stepped_int(0, 10, 3).unwrap();
    let grown_low = widen(&grid, Side::Low);
    for v in [0_i64, 3, 6, 9] {
        assert!(
            grown_low.contains(&ParamValue::I64(v)),
            "{v} fell off the grid after a downward suggestion: {grown_low:?}"
        );
    }

    // Log int: ratio-doubled, rounded away, at least one whole step.
    let log_int = Distribution::try_new_with_log_int(1, 1000).unwrap();
    assert_eq!(
        widen(&log_int, Side::High),
        Distribution::try_new_with_log_int(1, 1_000_000).unwrap()
    );
    // A minimal log range still moves by at least one.
    let tight = Distribution::try_new_with_log_int(4, 5).unwrap();
    match widen(&tight, Side::High) {
        Distribution::Int { high, .. } => assert!(high >= 6, "high = {high}"),
        other => panic!("unexpected shape {other:?}"),
    }

    // Refusals: overflow near i64::MAX, and categorical/boolean supports.
    let huge = Distribution::try_new_with_int(i64::MAX - 8, i64::MAX).unwrap();
    assert!(super::rules::widened(&huge, Side::High).is_none());
    assert!(super::rules::widened(&Distribution::new_with_boolean(), Side::High).is_none());
}
