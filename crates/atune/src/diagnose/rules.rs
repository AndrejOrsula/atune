//! The diagnosis rules themselves, plus their shared helpers.
//!
//! Nothing here is public: [`run`] is the module's only seam to the rest of
//! `diagnose`, exercised end to end through [`super::Diagnosis::compute`] —
//! see `diagnose/tests.rs`.

use std::collections::{BTreeMap, BTreeSet};

use atune_core::space::{
    Distribution, GrowthReplay, ParamSpec, ParamValue, Scale, Side, SpacePolicy, SpaceSchema,
};
use atune_core::study::{Budget, StudyView};
use atune_core::trial::FrozenTrial;

use crate::auto_sampler::{MIN_MODEL_TRIALS, SamplerChoice};

use super::{Finding, Fix, INERT_THRESHOLD, MIN_TRIALS_FOR_INERT, Rule, Unchecked};
use crate::{auto_sampler, importance};
use atune_core::space;

/// Runs the diagnosis rules and returns every applicable finding, in a fixed
/// (rule group, then parameter name) order, plus the rules that could not be
/// evaluated. `GrowthStopped` is included only when the supplied policy and
/// replay identify a braked side.
///
/// `boundary_pressure` and `scale_mismatch` run before `interior` on purpose:
/// `interior` is suppressed for any parameter either of them already named
/// (`flagged`), which is what stops `Interior` from co-firing a conflicting
/// `--param` line alongside a `ScaleMismatch(log -> linear)` finding for the
/// same parameter — `log_to_linear`'s predicate is a strict superset
/// of `interior`'s concentration test, so without this the two would always
/// fire together.
pub(super) fn run(
    view: &StudyView,
    sampler: Option<SamplerChoice>,
    policy: &SpacePolicy,
) -> (Vec<Finding>, Vec<Unchecked>) {
    let space = super::diagnosis::realised_space(view);
    let top = space::top_set(view);
    // The growth rule replayed over this study: which sides moved,
    // which braked — `GrowthStopped`'s only source, and what stands
    // `BoundaryPressure` down on a braked side. Empty-policy studies build
    // an inert replay and diagnose exactly as before.
    let mut replay = GrowthReplay::new(policy, view.directions());
    replay.advance(view);

    let boundary = boundary_pressure(view, &space, &top, &replay);
    let scale = scale_mismatch(&space, &top);
    let flagged: BTreeSet<&str> = boundary
        .iter()
        .chain(scale.iter())
        .filter_map(|finding| finding.parameter.as_deref())
        .collect();
    let narrowing = interior(&space, &top, &flagged);

    let mut findings = boundary;
    let mut unchecked = Vec::new();
    findings.extend(scale);
    findings.extend(narrowing);
    let (inert, inert_unchecked) = inert(view, &space, &top);
    findings.extend(inert);
    unchecked.extend(inert_unchecked);
    findings.extend(sampler_mismatch(view, &space, sampler, policy));
    findings.extend(budget_starved(view, &space, sampler));
    if sampler.is_none() {
        // `BudgetStarved` falls back to the generic model floor, which never
        // exceeds `MIN_TRIALS_TO_DIAGNOSE`, so without a sampler neither rule
        // can fire on a diagnosed study.
        for kind in ["SamplerMismatch", "BudgetStarved"] {
            unchecked.push(Unchecked {
                kind,
                reason: "needs the study's configured sampler, which was not given".to_owned(),
            });
        }
    }
    findings.extend(growth_stopped(&space, policy, &replay));
    (findings, unchecked)
}

// --------------------------------------------------------------- projection

/// One parameter's recorded value from each top-set trial that recorded it —
/// skipping a trial that never suggested it, never padding for it (mirrors
/// `growth::pressure`'s own contract for `values`).
fn projected(top: &[&FrozenTrial], name: &str) -> Vec<ParamValue> {
    top.iter()
        .filter_map(|trial| trial.params.get(name).copied())
        .collect()
}

/// [`projected`], paired with each value's `f64` projection — for the two
/// rules ([`scale_mismatch`], [`interior`]) that compare numeric magnitudes.
/// `None` for a parameter whose current distribution is not numeric
/// (categorical or boolean have no scale or window to speak of).
fn numeric_projected(
    dist: &Distribution,
    top: &[&FrozenTrial],
    name: &str,
) -> Option<Vec<(ParamValue, f64)>> {
    if !matches!(dist, Distribution::Float { .. } | Distribution::Int { .. }) {
        return None;
    }
    Some(
        projected(top, name)
            .into_iter()
            .filter_map(|value| numeric_value(value).map(|f| (value, f)))
            .collect(),
    )
}

/// A `ParamValue`'s numeric projection, or `None` for a non-finite float, a
/// categorical or a boolean.
fn numeric_value(value: ParamValue) -> Option<f64> {
    match value {
        ParamValue::F64(v) if v.is_finite() => Some(v),
        #[expect(
            clippy::cast_precision_loss,
            reason = "parameter magnitudes in a real study are far below 2^53; this feeds a \
                      heuristic ratio test, not exact arithmetic"
        )]
        ParamValue::I64(v) => Some(v as f64),
        _ => None,
    }
}

/// The `(value, f64)` pair with the smallest and the largest projection, or
/// `None` for an empty slice.
fn extremes(values: &[(ParamValue, f64)]) -> Option<((ParamValue, f64), (ParamValue, f64))> {
    let mut iter = values.iter().copied();
    let first = iter.next()?;
    let (mut low, mut high) = (first, first);
    for item in iter {
        if item.1 < low.1 {
            low = item;
        }
        if item.1 > high.1 {
            high = item;
        }
    }
    Some((low, high))
}

/// `true` if every value is strictly positive and the whole set fits inside
/// one factor-of-2 window (`max / min <= 2.0`) — the window
/// [`scale_mismatch`]'s log-to-linear direction and [`interior`] both use.
fn fits_factor_of_two_window(values: &[(ParamValue, f64)]) -> bool {
    let Some((low, high)) = extremes(values) else {
        return false;
    };
    low.1 > 0.0 && high.1 / low.1 <= 2.0
}

/// `true` if at least half the top set recorded this parameter.
///
/// This is the same "weigh evidence against the top set, not the recorded
/// subset" principle `pressure`'s `top_set_len` argument enforces for
/// [`boundary_pressure`] — applied here for [`interior`] and
/// [`scale_mismatch`], the two rules that do not call `pressure` and so do
/// not get the guard for free. Without it, a conditional parameter one
/// top-set trial happened to record reads as "the top set is concentrated"
/// (trivially: one value is its own factor-of-2 window) or "the top set
/// spans decades" (two values can span any ratio), and the fix that follows
/// — pin to that one value, or flip the scale — is advice earned by a
/// sample of one or two, not by the top set as a whole.
fn enough_evidence(values_len: usize, top_len: usize) -> bool {
    values_len.saturating_mul(2) >= top_len
}

/// `true` if `dist` has no range at all (`low == high`) — a numeric
/// parameter pinned to one value, whether by `Distribution::try_new_with_float(x, x)`
/// (continuous, the DSL's bare-literal "fixed value" form) or a stepped/int
/// distribution with a single grid point.
///
/// Exact float equality is deliberate and safe here: `low`/`high` are
/// compared as the *stored* fields of one distribution, never as the result
/// of arithmetic on two different values, so there is no rounding to be
/// fooled by.
#[expect(
    clippy::float_cmp,
    reason = "comparing a distribution's own stored low/high fields for exact degeneracy, not \
              two independently computed floats"
)]
fn is_pinned(dist: &Distribution) -> bool {
    match dist {
        Distribution::Float { low, high, .. } => low == high,
        Distribution::Int { low, high, .. } => low == high,
        _ => false,
    }
}

/// `true` if `dist` has nothing to vary at all, by either predicate: a
/// degenerate continuous range ([`is_pinned`]) or a stepped float, an int,
/// or a categorical with exactly one grid point
/// ([`Distribution::is_single_valued`]).
///
/// Neither predicate is a superset of the other, so a rule that reaches
/// *every* parameter kind — as [`inert`] does, unlike [`boundary_pressure`]
/// and [`interior`]/[`scale_mismatch`], which only ever see `Float`/`Int`
/// (categoricals are rejected earlier: `band`/`pressure` refuse them with
/// `Error::Unsupported`, and `numeric_projected` filters them out directly)
/// — needs both:
///
/// - `is_pinned` catches `Distribution::Float { low: 0.95, high: 0.95, step:
///   None }`, which `is_single_valued` cannot see: `cardinality`'s `Float`
///   arm returns `None` whenever `step` is `None`, so a degenerate
///   *continuous* range is never "single-valued" by that definition — the
///   exact gap `boundary_pressure`'s own guard was written to close.
/// - `is_single_valued` catches a stepped float or an int pinned to one grid
///   point (both of which, once built through the real constructors, also
///   have `low == high` and so are already caught by `is_pinned` too — the
///   two predicates overlap there), **and** a categorical declared with
///   exactly one choice, which `is_pinned` can never see at all: `Cat` has
///   no `low`/`high` fields for it to compare.
///
/// Called through [`variable_params`], not inline in each rule — see that
/// function for why.
fn has_no_variation(dist: &Distribution) -> bool {
    is_pinned(dist) || dist.is_single_valued()
}

/// The parameters in `space` that have something to vary — the single choke
/// point for the "pinned or single-valued" exclusion, so it is structural
/// rather than a habit each rule's author has to remember.
///
/// This exists because the identical guard was independently missing from
/// three different rules across three separate reviews, each one
/// found only by looking at the *next* rule after the last was fixed:
/// [`boundary_pressure`] first (a pinned parameter answers "in band" on
/// both sides at once, drawing two self-contradicting findings), then
/// [`inert`] (a parameter that cannot vary was reported unimportant, the
/// same claim in a different rule), then [`interior`] (the same pinned
/// value trivially "fits" its own factor-of-2 window, so fixing the first
/// two only *relocated* the advice rather than removing it). A per-rule
/// inline check has nothing to fail when a new rule's author forgets to
/// write it — [`scale_mismatch`] never needed one for correctness (a pinned
/// parameter's ratio is exactly `1.0`, under every threshold this module
/// has), and yet it is exactly the rule an inline-check discipline would
/// have left unguarded if its thresholds ever moved.
///
/// **Every *value-level* rule — one that reads a parameter's own recorded
/// values, which today is [`boundary_pressure`], [`interior`],
/// [`scale_mismatch`] and [`inert`] — must iterate through
/// `variable_params(space)`, never through `space` directly.** That is the
/// one thing about this function worth remembering: `GrowthStopped` uses the
/// same filter, so every value-level rule inherits the guard by construction.
///
/// Deliberately **not** a filter on `space` itself: [`sampler_mismatch`] and
/// [`budget_starved`] read `space.len()` for the realised dimension count
/// fed to `auto_sampler_choice` and to the per-sampler trial floor, a
/// different concern from "does this parameter have a value worth
/// examining" — a pinned parameter is still a declared dimension for
/// sampler-selection purposes, and narrowing what `space.len()` counts is
/// not a decision this refactor makes.
pub(super) fn variable_params(space: &SpaceSchema) -> impl Iterator<Item = &ParamSpec> {
    space
        .iter()
        .filter(|spec| !has_no_variation(spec.distribution()))
}

// ---------------------------------------------------------- BoundaryPressure

/// `pressure(side) >= 0.5`, and — single-objective only — the best
/// trial sits in that band. Deliberately eager (no warmup, cooldown or freeze
/// clause): advice is cheaper than action, so it may fire before growth ever
/// would. See [`Rule::BoundaryPressure`] for why freeze suppression
/// specifically is not encoded here, and for why a pinned parameter (see
/// [`variable_params`], which this iterates through) must never reach this
/// rule at all.
fn boundary_pressure(
    view: &StudyView,
    space: &SpaceSchema,
    top: &[&FrozenTrial],
    replay: &GrowthReplay,
) -> Vec<Finding> {
    let multi_objective = view.directions().len() > 1;
    let mut findings = Vec::new();
    for spec in variable_params(space) {
        let name = spec.name();
        let dist = spec.distribution();
        let values = projected(top, name);
        if values.is_empty() {
            continue;
        }
        for side in [Side::Low, Side::High] {
            // A braked side stands down — `GrowthStopped` speaks for
            // it instead of this finding advising a widen the study already
            // proved it cannot or must not take.
            if replay.braked(name, side).is_some() {
                continue;
            }
            let Ok(crowding) = space::pressure(dist, side, &values, top.len()) else {
                continue;
            };
            if crowding < 0.5 {
                continue;
            }
            // Single-objective only: the best-ranked top-set member (`top`'s
            // first entry, since `best_quartile` sorts best-first) must sit
            // in this band too. A conditional parameter the best
            // trial never recorded cannot satisfy this, and correctly skips.
            if !multi_objective {
                let Some(value) = top
                    .first()
                    .and_then(|trial| trial.params.get(name).copied())
                else {
                    continue;
                };
                if !super::diagnosis::in_band(dist, side, value) {
                    continue;
                }
            }
            findings.push(boundary_pressure_finding(
                name,
                dist,
                side,
                crowding,
                top.len(),
                multi_objective,
            ));
        }
    }
    findings
}

fn boundary_pressure_finding(
    name: &str,
    dist: &Distribution,
    side: Side,
    crowding: f64,
    top_len: usize,
    multi_objective: bool,
) -> Finding {
    let side_word = match side {
        Side::Low => "lower",
        Side::High => "upper",
    };
    let best_clause = if multi_objective {
        String::new()
    } else {
        ", including the best trial".to_owned()
    };
    let param_line = widened(dist, side).map(|wider| format!("{name}={wider}"));
    let description = if param_line.is_some() {
        format!(
            "widen {name}'s {side_word} bound and re-run — the suggested range roughly \
             doubles the span on that side"
        )
    } else {
        format!(
            "widen {name}'s {side_word} bound — for example, roughly double the span on \
             that side — and re-run"
        )
    };
    Finding {
        parameter: Some(name.to_owned()),
        message: format!(
            "{name}'s {side_word} bound ({dist}) is crowded: {pct:.0}% of the top {top_len} \
             trial(s) sit in the outer band{best_clause}",
            pct = crowding * 100.0,
        ),
        fix: Fix {
            description,
            param_line,
        },
        rule: Rule::BoundaryPressure {
            side,
            pressure: crowding,
        },
    }
}

/// A concrete doubled-span replacement range for a crowded side, when one
/// can be computed safely — the paste-ready half of the boundary fix.
///
/// The span doubles on `side` in the parameter's **own** coordinates (linear
/// span or log ratio), a delta on a discrete support is a whole number of
/// steps rounded **away** from the range (a fractional delta would re-anchor
/// the step grid under every recorded value), and integer arithmetic runs in
/// `i128` with checked narrowing. Any overflow, non-finite intermediate or
/// constructor refusal yields `None`, and the prose advice stands alone.
///
/// This is fixed-×2 *advice*, never applied to the study. Live growth uses
/// policy-aware [`atune_core::space::widen`] (declared sides, `factor`,
/// `limit`, and the failure veto); this helper remains the explicit manual
/// replacement used by the doctor report.
pub(super) fn widened(dist: &Distribution, side: Side) -> Option<Distribution> {
    match *dist {
        Distribution::Float {
            low,
            high,
            log: false,
            step,
        } => widened_linear_float(low, high, step, side),
        Distribution::Float {
            low,
            high,
            log: true,
            ..
        } => widened_log_float(low, high, side),
        Distribution::Int {
            low,
            high,
            log: false,
            step,
        } => widened_linear_int(low, high, step, side),
        Distribution::Int {
            low,
            high,
            log: true,
            ..
        } => widened_log_int(low, high, side),
        // Categoricals and booleans cannot grow, and `band`/`pressure`
        // refuse them long before this point.
        Distribution::Cat { .. } | Distribution::Bool => None,
    }
}

/// [`widened`] for a linear float range, on its `step` grid when it has one.
fn widened_linear_float(
    low: f64,
    high: f64,
    step: Option<f64>,
    side: Side,
) -> Option<Distribution> {
    let span = high - low;
    let delta = match step {
        None => span,
        // Whole grid steps, rounded away from the range, at least one.
        Some(grid) => (span / grid).ceil().max(1.0) * grid,
    };
    if !delta.is_finite() || delta <= 0.0 {
        return None;
    }
    let (new_low, new_high) = match side {
        Side::Low => (low - delta, high),
        Side::High => (low, high + delta),
    };
    Distribution::try_new_with_float_options(new_low, new_high, Scale::Linear, step).ok()
}

/// The ratio a logarithmic range spans, when widening by it moves a bound.
fn log_ratio(low: f64, high: f64) -> Option<f64> {
    let ratio = high / low;
    (ratio.is_finite() && ratio > 1.0).then_some(ratio)
}

/// [`widened`] for a logarithmic float range: the ratio doubles in log space.
fn widened_log_float(low: f64, high: f64, side: Side) -> Option<Distribution> {
    let ratio = log_ratio(low, high)?;
    let (new_low, new_high) = match side {
        Side::Low => (low / ratio, high),
        Side::High => (low, high * ratio),
    };
    Distribution::try_new_with_float_options(new_low, new_high, Scale::Log, None).ok()
}

/// [`widened`] for a linear integer range, in whole `step`s.
fn widened_linear_int(low: i64, high: i64, step: i64, side: Side) -> Option<Distribution> {
    let span = i128::from(high) - i128::from(low);
    let grid = i128::from(step);
    // Ceil-divide so a partial step still moves a whole one; at
    // least one step even for a minimal span.
    let steps = (span + grid - 1).div_euclid(grid).max(1);
    let delta = steps.checked_mul(grid)?;
    let (new_low, new_high) = match side {
        Side::Low => (i128::from(low).checked_sub(delta)?, i128::from(high)),
        Side::High => (i128::from(low), i128::from(high).checked_add(delta)?),
    };
    Distribution::try_new_with_int_options(
        i64::try_from(new_low).ok()?,
        i64::try_from(new_high).ok()?,
        Scale::Linear,
        step,
    )
    .ok()
}

/// [`widened`] for a logarithmic integer range.
fn widened_log_int(low: i64, high: i64, side: Side) -> Option<Distribution> {
    // A log int always has step 1. The ratio math runs in `f64`, so
    // both endpoints must sit inside the exactly-representable
    // integer window; outside it, decline rather than round blindly.
    let low_f = exact_f64(low)?;
    let high_f = exact_f64(high)?;
    let ratio = log_ratio(low_f, high_f)?;
    let (new_low, new_high) = match side {
        Side::High => (low, raised_log_int(high, high_f * ratio)?),
        Side::Low => (lowered_log_int(low, low_f / ratio)?, high),
    };
    Distribution::try_new_with_int_options(new_low, new_high, Scale::Log, 1).ok()
}

/// A logarithmic integer range's raised bound: `target` rounded up, at
/// least one above `high`.
fn raised_log_int(high: i64, target: f64) -> Option<i64> {
    Some(exact_i64(target.ceil())?.max(high.checked_add(1)?))
}

/// A logarithmic integer range's lowered bound: `target` rounded down, at
/// least one below `low`, and `None` once it would leave the positive range.
fn lowered_log_int(low: i64, target: f64) -> Option<i64> {
    let target = target.floor();
    if target < 1.0 {
        return None;
    }
    Some(exact_i64(target)?.min(low.checked_sub(1)?))
}

/// `2^53`, the edge of the window where every integer has an exact `f64`.
const EXACT_F64_WINDOW: i64 = 1 << 53;

/// `i64 -> f64`, only when the value is exactly representable.
#[expect(
    clippy::cast_precision_loss,
    reason = "guarded: |v| <= 2^53 makes the conversion exact"
)]
fn exact_f64(v: i64) -> Option<f64> {
    (v.abs() <= EXACT_F64_WINDOW).then_some(v as f64)
}

/// `f64 -> i64`, only for a finite integral value inside the exact window —
/// the checked-conversion idiom `suggest_cat` established: never a bare cast.
#[expect(
    clippy::cast_possible_truncation,
    reason = "guarded: finite, integral, |v| <= 2^53"
)]
fn exact_i64(v: f64) -> Option<i64> {
    #[expect(clippy::cast_precision_loss, reason = "2^53 is exactly representable")]
    let window = EXACT_F64_WINDOW as f64;
    (v.is_finite() && v.fract() == 0.0 && v.abs() <= window).then_some(v as i64)
}

// -------------------------------------------------------------- GrowthStopped

/// Any [`GrowthReason`] other than `Crowding` reached for a side of a
/// policy-open parameter — which brake, reconstructed by **replay** (the
/// growth rule re-run over the trials in number order), never read from an
/// event stream.
///
fn growth_stopped(
    space: &SpaceSchema,
    policy: &SpacePolicy,
    replay: &GrowthReplay,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    for spec in variable_params(space) {
        let name = spec.name();
        if policy.get(name).is_none() {
            continue;
        }
        for side in [Side::Low, Side::High] {
            if let Some(reason) = replay.braked(name, side) {
                findings.push(Finding {
                    parameter: Some(name.to_owned()),
                    message: format!(
                        "{name}'s {} bound stopped growing: {reason:?}",
                        side_word(side)
                    ),
                    fix: Fix {
                        description: "raise the limit, or accept the discovered ceiling".to_owned(),
                        param_line: None,
                    },
                    rule: Rule::GrowthStopped { side, reason },
                });
            }
        }
    }
    findings
}

/// `"lower"` / `"upper"`, shared by the boundary and growth findings.
const fn side_word(side: Side) -> &'static str {
    match side {
        Side::Low => "lower",
        Side::High => "upper",
    }
}

// ------------------------------------------------------------------ Interior

/// Fires only when neither `boundary_pressure` nor
/// `scale_mismatch` already named this parameter (`flagged`, built in
/// [`run`] from both), at least half the top set recorded it
/// ([`enough_evidence`]), and its top-set values are concentrated inside one
/// factor-of-2 window — reusing exactly the window [`scale_mismatch`]
/// defines, so the concentration test cannot silently drift from it.
///
/// The `scale_mismatch` half of `flagged` exists because `log_to_linear`'s
/// firing predicate is a strict superset of this rule's own concentration
/// test: any top set narrow enough to flip a log parameter to linear is by
/// construction narrow enough to satisfy `Interior` too, so without the
/// suppression the two would always co-fire with contradictory `--param`
/// lines for the same parameter.
///
/// Iterates [`variable_params`], not `space` directly, so a pinned
/// parameter never reaches this rule at all -- its recorded values would
/// otherwise be all identical, which trivially satisfies
/// `fits_factor_of_two_window` (a single repeated value is its own
/// factor-of-2 window), so `Interior` would report "the top trials all land
/// within a factor of 2 of each other" for a range that is a single point,
/// with a fix advising narrowing the range to the value it already is.
fn interior(space: &SpaceSchema, top: &[&FrozenTrial], flagged: &BTreeSet<&str>) -> Vec<Finding> {
    let mut findings = Vec::new();
    for spec in variable_params(space) {
        let name = spec.name();
        if flagged.contains(name) {
            continue;
        }
        let dist = spec.distribution();
        let Some(values) = numeric_projected(dist, top, name) else {
            continue;
        };
        if !enough_evidence(values.len(), top.len()) || !fits_factor_of_two_window(&values) {
            continue;
        }
        let Some((low, high)) = extremes(&values) else {
            continue;
        };
        findings.push(interior_finding(name, dist, low, high));
    }
    findings
}

fn interior_finding(
    name: &str,
    dist: &Distribution,
    low: (ParamValue, f64),
    high: (ParamValue, f64),
) -> Finding {
    let narrowed = narrow_to(dist, low.0, high.0);
    let param_line = narrowed.map(|d| format!("--param '{name}={d}'"));
    Finding {
        parameter: Some(name.to_owned()),
        message: format!(
            "{name}'s top trials all land within a factor of 2 of each other ({lo:.3e}..{hi:.3e}); \
             the declared range ({dist}) may be wider than this parameter needs",
            lo = low.1,
            hi = high.1,
        ),
        fix: Fix {
            description: "narrow the range to where the good trials actually land; atune never \
                           does this automatically"
                .to_owned(),
            param_line,
        },
        rule: Rule::Interior {
            low: low.0,
            high: high.0,
        },
    }
}

/// A copy of `dist` narrowed to `[low, high]`, keeping the log flag and step
/// unchanged — `None` if the kinds do not match (should not happen: both come
/// from the same distribution) or the narrowed bounds do not validate.
fn narrow_to(dist: &Distribution, low: ParamValue, high: ParamValue) -> Option<Distribution> {
    match (dist, low, high) {
        (Distribution::Float { log, step, .. }, ParamValue::F64(low), ParamValue::F64(high)) => {
            Distribution::try_new_with_float_options(low, high, Scale::from_log(*log), *step).ok()
        }
        (Distribution::Int { log, step, .. }, ParamValue::I64(low), ParamValue::I64(high)) => {
            Distribution::try_new_with_int_options(low, high, Scale::from_log(*log), *step).ok()
        }
        _ => None,
    }
}

// -------------------------------------------------------------- ScaleMismatch

/// Linear-to-log when the top set spans at least 2 decades; log-to-
/// linear when the declared range spans at least 3 decades but the top set
/// fits inside one factor-of-2 window. Both directions need a strictly
/// positive top set and at least half the top set to have recorded the
/// parameter ([`enough_evidence`]) — without that, two recorded values are
/// enough to "span decades" and one is enough to "fit a window", earning a
/// scale-flip advice from a sample the top set mostly never took a position
/// on. The stepped-support guard suppresses linear-to-log when flipping
/// would silently change the distribution's step.
///
/// Iterates [`variable_params`] like the other value-level rules, though
/// this one does not strictly need the exclusion today: a pinned
/// parameter's ratio is exactly `1.0`, under both the `>= 100.0` and
/// `>= 1000.0` thresholds either direction checks. Joining anyway costs
/// nothing and is insurance against those thresholds ever being
/// recalibrated in a way that would otherwise reopen this same
/// defect a fourth time.
fn scale_mismatch(space: &SpaceSchema, top: &[&FrozenTrial]) -> Vec<Finding> {
    let mut findings = Vec::new();
    for spec in variable_params(space) {
        let name = spec.name();
        let dist = spec.distribution();
        let Some(values) = numeric_projected(dist, top, name) else {
            continue;
        };
        if !enough_evidence(values.len(), top.len()) {
            continue;
        }
        if let Some(finding) = scale_mismatch_for(name, dist, &values) {
            findings.push(finding);
        }
    }
    findings
}

fn scale_mismatch_for(
    name: &str,
    dist: &Distribution,
    values: &[(ParamValue, f64)],
) -> Option<Finding> {
    let (low, high) = extremes(values)?;
    if low.1 <= 0.0 {
        // Both directions need a strictly positive top set.
        return None;
    }
    let to_log = if linear_spans_decades(dist, low.1, high.1) {
        true
    } else if log_fits_narrow_window(dist, values) {
        false
    } else {
        return None;
    };
    Some(scale_mismatch_finding(name, dist, to_log, low.1, high.1))
}

/// Whether a linear `dist` holds a top set from `low` to `high` that spans
/// two decades, so a logarithmic scale would suit it. `low` must be positive.
pub(super) fn linear_spans_decades(dist: &Distribution, low: f64, high: f64) -> bool {
    match dist {
        // The stepped-support guard: a logarithmic float cannot be
        // stepped (`validate` rejects it), and a logarithmic int is forced to
        // step 1, silently discarding a real one — both are suppressed.
        Distribution::Float {
            log: false,
            low: declared_low,
            step,
            ..
        } => step.is_none() && *declared_low > 0.0 && high / low >= 100.0,
        Distribution::Int {
            log: false,
            low: declared_low,
            step,
            ..
        } => *step == 1 && *declared_low > 0 && high / low >= 100.0,
        _ => false,
    }
}

/// Whether a logarithmic `dist` declared over three decades holds a top set
/// inside a factor-of-two window, so a linear scale would suit it.
pub(super) fn log_fits_narrow_window(dist: &Distribution, values: &[(ParamValue, f64)]) -> bool {
    match dist {
        Distribution::Float {
            log: true,
            low: declared_low,
            high: declared_high,
            ..
        } => {
            *declared_low > 0.0
                && declared_high / declared_low >= 1000.0
                && fits_factor_of_two_window(values)
        }
        Distribution::Int {
            log: true,
            low: declared_low,
            high: declared_high,
            ..
        } => {
            let lo = int_to_f64(*declared_low);
            let hi = int_to_f64(*declared_high);
            lo > 0.0 && hi / lo >= 1000.0 && fits_factor_of_two_window(values)
        }
        _ => false,
    }
}

/// An `i64` bound's `f64` projection, for the decade-span ratio test.
/// Declared bounds of a real study are far below `2^53`, so this is a
/// heuristic-comparison cast, not exact arithmetic.
#[expect(
    clippy::cast_precision_loss,
    reason = "declared bounds of a real int_log parameter are far below 2^53; this feeds a \
              heuristic ratio test, not exact arithmetic"
)]
fn int_to_f64(v: i64) -> f64 {
    v as f64
}

fn scale_mismatch_finding(
    name: &str,
    dist: &Distribution,
    to_log: bool,
    low: f64,
    high: f64,
) -> Finding {
    let flipped = flip_scale(dist, to_log);
    let param_line = flipped.map(|d| format!("--param '{name}={d}'"));
    let message = if to_log {
        format!(
            "{name}'s top values span {decades:.1} decades on a linear scale ({low:.3e}..{high:.3e}); \
             a log scale fits it better",
            decades = (high / low).log10(),
        )
    } else {
        format!(
            "{name} is declared logarithmic, but its top values cluster within a factor of 2 \
             ({low:.3e}..{high:.3e}); a linear scale fits it better"
        )
    };
    Finding {
        parameter: Some(name.to_owned()),
        message,
        fix: Fix {
            description: "flip the scale; this can never be automated because changing it fails \
                           compatibility with the trials already recorded under the old scale"
                .to_owned(),
            param_line,
        },
        rule: Rule::ScaleMismatch { to_log },
    }
}

/// `dist` with its `log` flag set to `to_log`, same bounds and step
/// otherwise. `None` if the result does not validate (defensive: callers
/// already check the positivity/step preconditions that make this succeed).
fn flip_scale(dist: &Distribution, to_log: bool) -> Option<Distribution> {
    match dist {
        Distribution::Float { low, high, .. } => {
            Distribution::try_new_with_float_options(*low, *high, Scale::from_log(to_log), None)
                .ok()
        }
        Distribution::Int {
            low, high, step, ..
        } => {
            Distribution::try_new_with_int_options(*low, *high, Scale::from_log(to_log), *step).ok()
        }
        _ => None,
    }
}

// ------------------------------------------------------------------- Inert

/// PED-ANOVA importance below [`INERT_THRESHOLD`] on **every**
/// objective, over at least [`MIN_TRIALS_FOR_INERT`] completed trials.
///
/// Absence is never zero: a parameter `param_importances`
/// dropped (never suggested by some trial, or whose recorded distribution
/// drifted) is reported as importance-unavailable, never as inert — the
/// catastrophic false positive this rule must not produce. It evaluates the
/// recorded-distribution intersection supplied by `param_importances`; growth
/// does not turn a distribution mismatch into zero importance. The resulting
/// importance-unavailable path is the defence required here.
///
/// Iterates [`variable_params`] for a second, independent reason: this is
/// the one rule that reaches *every* parameter kind (PED-ANOVA scores
/// categoricals too, unlike the numeric-only rules above), so it is the one
/// place a single-choice categorical — `is_single_valued` but not
/// `is_pinned` — actually matters, on top of the pinned-numeric case every
/// value-level rule must exclude.
///
/// The second value says why the rule was not evaluated, if it was not: too
/// few completed trials, or an objective whose importances could not be
/// computed (no parameter can then be inert on every objective).
fn inert(
    view: &StudyView,
    space: &SpaceSchema,
    top: &[&FrozenTrial],
) -> (Vec<Finding>, Option<Unchecked>) {
    let completed = super::diagnosis::trial_count(view.completed().count());
    if completed < MIN_TRIALS_FOR_INERT {
        let reason =
            format!("needs at least {MIN_TRIALS_FOR_INERT} completed trials ({completed} so far)");
        return (
            Vec::new(),
            Some(Unchecked {
                kind: "Inert",
                reason,
            }),
        );
    }
    let (per_objective, unchecked) = importances_per_objective(view);
    let findings = variable_params(space)
        .filter_map(|spec| {
            let worst = inert_on_every_objective(&per_objective, spec.name())?;
            Some(inert_finding(spec.name(), spec.distribution(), worst, top))
        })
        .collect();
    (findings, unchecked)
}

/// Each objective's importances by parameter name, empty for an objective
/// whose importances could not be computed, and the [`Unchecked`] entry that
/// names those objectives.
fn importances_per_objective(view: &StudyView) -> (Vec<BTreeMap<String, f64>>, Option<Unchecked>) {
    let objectives = view.directions().len();
    let mut failed = Vec::new();
    let mut per_objective: Vec<BTreeMap<String, f64>> = Vec::with_capacity(objectives);
    for objective in 0..objectives {
        if let Ok(importances) = importance::param_importances(view, objective) {
            per_objective.push(
                importances
                    .into_iter()
                    .map(|entry| (entry.name, entry.importance))
                    .collect(),
            );
        } else {
            failed.push(objective.to_string());
            per_objective.push(BTreeMap::new());
        }
    }
    let unchecked = (!failed.is_empty()).then(|| Unchecked {
        kind: "Inert",
        reason: format!(
            "parameter importance could not be computed for objective {}",
            failed.join(", ")
        ),
    });
    (per_objective, unchecked)
}

/// The largest importance of `name` when it is below [`INERT_THRESHOLD`] on
/// every objective; `None` when there are no objectives, or some objective
/// lacks the parameter or scores it at or above the threshold.
pub(super) fn inert_on_every_objective(
    per_objective: &[BTreeMap<String, f64>],
    name: &str,
) -> Option<f64> {
    if per_objective.is_empty() {
        return None;
    }
    per_objective
        .iter()
        .try_fold(0.0_f64, |worst, map| match map.get(name) {
            Some(&value) if value < INERT_THRESHOLD => Some(worst.max(value)),
            _ => None,
        })
}

fn inert_finding(
    name: &str,
    dist: &Distribution,
    importance: f64,
    top: &[&FrozenTrial],
) -> Finding {
    let fixed = top.iter().find_map(|trial| trial.params.get(name).copied());
    let param_line = fixed
        .and_then(|value| render_fixed(dist, value))
        .map(|text| format!("--param '{name}={text}'"));
    Finding {
        parameter: Some(name.to_owned()),
        message: format!(
            "{name}'s PED-ANOVA importance is at most {importance:.4} on every objective — below \
             the {INERT_THRESHOLD} noise floor; it does not appear to affect the outcome"
        ),
        fix: Fix {
            description: "fix it to a value from one of the good trials and free that search \
                           dimension for the rest"
                .to_owned(),
            param_line,
        },
        rule: Rule::Inert { importance },
    }
}

/// The DSL's bare-literal ("fixed value") rendering of `value` under `dist`'s
/// kind, via `Distribution`'s own `Display` (`dsl.rs`) — so the text is
/// exactly what `dsl::parse` accepts, not a hand-rolled format. `None` for a
/// categorical or boolean, which have no such bare-literal form.
fn render_fixed(dist: &Distribution, value: ParamValue) -> Option<String> {
    match (dist, value) {
        (Distribution::Float { .. }, ParamValue::F64(v)) => Distribution::try_new_with_float(v, v)
            .ok()
            .map(|d| d.to_string()),
        (Distribution::Int { .. }, ParamValue::I64(v)) => Distribution::try_new_with_int(v, v)
            .ok()
            .map(|d| d.to_string()),
        _ => None,
    }
}

// ------------------------------------------------------------ SamplerMismatch

/// `auto_sampler_choice` on the realised shape with an unbounded budget,
/// compared against the study's configured sampler. `None` when the caller
/// does not know the configured sampler (see [`super::Diagnosis::compute`]).
fn sampler_mismatch(
    view: &StudyView,
    space: &SpaceSchema,
    configured: Option<SamplerChoice>,
    policy: &SpacePolicy,
) -> Option<Finding> {
    let configured = configured?;
    // A `StudyView` carries no configured `Budget` (it is runtime state, not
    // study-recorded data), so an unbounded budget keeps this shape-based
    // advice stable as trials complete. `BudgetStarved` separately
    // reports the observations the configured sampler still needs.
    let budget = Budget::new();
    // The policy rides along, so this finding can never
    // advise a sampler `create` would refuse. The one fallible arm —
    // multi-objective under a policy — cannot arise on a study that exists
    // (create refuses it), so an error here reads as "no suggestion".
    let suggested =
        auto_sampler::auto_sampler_choice(space, &budget, view.directions(), policy).ok()?;
    if configured == suggested {
        return None;
    }
    Some(Finding {
        parameter: None,
        message: format!(
            "this study is configured with {configured:?}, but {suggested:?} matches its \
             realised shape better"
        ),
        fix: Fix {
            description: format!("switch to the {suggested:?} sampler for the next run"),
            param_line: None,
        },
        rule: Rule::SamplerMismatch {
            configured: format!("{configured:?}"),
            suggested: format!("{suggested:?}"),
        },
    })
}

// -------------------------------------------------------------- BudgetStarved

/// Completed trials below what the configured sampler wants, reusing
/// `auto_sampler`'s own constants rather than inventing a parallel notion of
/// "enough". `None` when the caller does not know the configured sampler.
fn budget_starved(
    view: &StudyView,
    space: &SpaceSchema,
    configured: Option<SamplerChoice>,
) -> Option<Finding> {
    let completed = super::diagnosis::trial_count(view.completed().count());
    let needed = needed_trials(configured, space.len())?;
    if completed >= needed {
        return None;
    }
    Some(Finding {
        parameter: None,
        message: format!(
            "only {completed} trial(s) have completed; the configured sampler wants at least \
             {needed} before its model is trustworthy"
        ),
        fix: Fix {
            description: "run more trials, or reduce the number of tuned parameters".to_owned(),
            param_line: None,
        },
        rule: Rule::BudgetStarved { completed, needed },
    })
}

/// How many completed trials `configured` wants before its model is
/// trustworthy, or `None` if it has no such floor (`Random`, `Grid`, `Qmc` are
/// stateless space-filling designs, not history-fitted models) or is unknown.
#[allow(
    unused_variables,
    reason = "`dim` is read only by the gp/cmaes-specific arms below, so it is unused when \
              neither optional feature is compiled in"
)]
fn needed_trials(configured: Option<SamplerChoice>, dim: usize) -> Option<u64> {
    match configured {
        None => Some(MIN_MODEL_TRIALS),
        Some(SamplerChoice::Random | SamplerChoice::Grid | SamplerChoice::Qmc) => None,
        Some(SamplerChoice::Tpe | SamplerChoice::Nsga2) => Some(MIN_MODEL_TRIALS),
        #[cfg(feature = "gp")]
        Some(SamplerChoice::GpEi) => Some(super::diagnosis::trial_count(dim).saturating_mul(4)),
        #[cfg(feature = "cmaes")]
        Some(SamplerChoice::Cmaes) => Some(super::diagnosis::trial_count(
            auto_sampler::cmaes_min_budget(dim),
        )),
    }
}
