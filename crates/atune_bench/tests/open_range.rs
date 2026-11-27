#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test helpers may unwrap"
)]
//! The **benchmark arms** for open search spaces: does widening help at all,
//! and does *automated* growth match the manual loop it replaces?
//!
//! Three strategies at a matched trial budget, on the native harness (kurobako
//! owns its own domain, so this cannot run through the adapter):
//!
//! - **fixed** — spend the whole budget on the seed range;
//! - **manual loop** — the diagnose-and-widen user loop, automated exactly
//!   as a user would run it: every `ROUND` trials, hand the history to the
//!   real [`Diagnosis::compute`], take each boundary finding's paste-ready
//!   `Try:` line, parse it back through the real DSL, and continue on the
//!   widened range with the full history retained (the view-level equivalent
//!   of `transfer::seed_study`, which is what makes it a warm start rather
//!   than a restart);
//! - **policy** — the product path: the same seed range declared [`Open`] on
//!   both sides with every default knob, widened before *every* ask by the
//!   real [`GrowthReplay`]/[`widen_with`] engine over the same view — the
//!   cache path the study handle itself runs. Nobody checks a terminal,
//!   nobody pastes a `Try:` line: the strategy's entire point is that its
//!   intervention count is zero.
//!
//! All arms report the **gap to the known optimum** (`Problem::optimum`) and
//! the automated-growth decision's primary metric, **trials to reach `EPS`
//! of the optimum** (censored at the budget, compared as the cross-seed mean
//! — see `mean_hit` for why not the median): the manual loop can only react
//! at its round boundaries, so an automated rule that watches every ask
//! should get there at least as fast — that, not the final gap, is what the
//! go/no-go decision on automated growth judged.
//!
//! The falsifying outcomes were named in advance, and they are this file's
//! assertions: **no win on the misplaced arm, or a loss on the control arm,
//! is a red test** — the control's expected result is stronger than "small
//! loss": with no boundary finding (manual) and no crowding pressure
//! (policy), neither arm widens, so both trajectories are *identical* to the
//! fixed arm's, decision for decision. Rastrigin rows are printed but not
//! asserted: a multimodal objective at this budget measures the sampler as
//! much as the range, and the test reports trade-offs rather than passing on
//! one number.
//!
//! Samplers are `Tpe` (the `auto_sampler` default for this shape, stateless
//! by recomputation) and `Random` (if widening helps under `Random` too, the
//! win is attributable to the range, not to a model adapting to it) — the
//! designated pair; the refused samplers never appear. The first benchmark
//! run already recorded the calibration datum this file re-asserts on every
//! run: under `Random`, neither the doctor's boundary rule nor the growth
//! rule's crowding test ever fires (both need the *best* trials concentrated
//! against a bound, and uniform sampling does not produce that), so both
//! `Random` misplaced rows stay identical to fixed — evidence about
//! detection, not a loss.

use atune::auto_sampler::SamplerChoice;
use atune::diagnose::{Diagnosis, Rule};
use atune_bench::harness;
use atune_bench::problem::Problem;
use atune_bench::sampler::SamplerKind;
use atune_core::id::StudyId;
use atune_core::space::{
    Assignment, GrowthReason, GrowthReplay, Open, ParamSpec, SpacePolicy, SpaceSchema, dsl,
};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::TrialState;
use atune_core::{Error, Result, space};
use std::env;

const STUDY: StudyId = StudyId::new(0);
const BUDGET: usize = 150;
const ROUND: usize = 25;
const SEEDS: [u64; 5] = [11, 23, 37, 53, 71];
/// "Solved": gap to the known optimum at or under this. One threshold for
/// every asserted (sphere-shaped) row; rastrigin rows are printed only.
const EPS: f64 = 0.5;

/// How one arm decides when (and whether) to move a bound.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Strategy {
    /// The whole budget on the seed range.
    Fixed,
    /// The manual user loop: `atune doctor` every `ROUND` trials, paste every
    /// boundary `Try:` line.
    Manual,
    /// The product path: the seed declared `Open` (both sides, default knobs),
    /// the growth rule replayed before every ask.
    Policy,
}

/// One completed observation, with the schema it was drawn under — kept so a
/// widened view can be rebuilt with every trial's *original* recorded
/// distribution, exactly as storage would replay it.
struct Observation {
    number: u64,
    params: Assignment,
    value: f64,
    schema: SpaceSchema,
}

/// Rebuilds the study view a sampler and the doctor read: the current
/// (possibly widened) declared space, plus every past observation under the
/// distribution it was actually drawn from.
fn view_of(schema: &SpaceSchema, history: &[Observation]) -> StudyView {
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize], Some(schema.clone()));
    for obs in history {
        harness::record(
            &mut view,
            &obs.schema,
            obs.number,
            obs.params.clone(),
            TrialState::Complete,
            Some(obs.value),
        );
    }
    view
}

/// Applies every boundary finding's `Try:` line to `schema`, through the same
/// public surfaces a user pastes through: the finding's rendered `--param`
/// spec, parsed by the real DSL. Returns the widened schema and how many
/// bounds moved.
fn apply_boundary_findings(
    schema: &SpaceSchema,
    diagnosis: &Diagnosis,
) -> Result<(SpaceSchema, usize)> {
    let mut widened: Vec<(String, String)> = Vec::new();
    for finding in &diagnosis.findings {
        match &finding.rule {
            Rule::BoundaryPressure { .. } => (),
            Rule::GrowthStopped { .. }
            | Rule::ScaleMismatch { .. }
            | Rule::Inert { .. }
            | Rule::Interior { .. }
            | Rule::SamplerMismatch { .. }
            | Rule::BudgetStarved { .. } => continue,
            _ => return Err(Error::Unsupported("unsupported diagnosis rule".into())),
        }
        let Some(param_line) = &finding.fix.param_line else {
            continue;
        };
        let (name, spec) = param_line
            .split_once('=')
            .expect("a Try line is `name=spec`");
        widened.push((name.to_owned(), spec.to_owned()));
    }
    if widened.is_empty() {
        return Ok((schema.clone(), 0));
    }
    let moved = widened.len();
    let specs: Vec<ParamSpec> = schema
        .iter()
        .map(|spec| {
            let replacement = widened
                .iter()
                .find(|(name, _)| name == spec.name())
                .map(|(_, text)| dsl::parse(text).expect("a Try line re-parses"));
            ParamSpec::try_new(
                spec.name().to_owned(),
                replacement.unwrap_or_else(|| spec.distribution().clone()),
            )
            .unwrap()
        })
        .collect();
    Ok((SpaceSchema::try_new(specs).unwrap(), moved))
}

/// Every parameter of `declared` opened on both sides with the default
/// knobs and no limit — the "the seed is a guess everywhere" declaration the
/// C arm runs under.
fn open_everything(declared: &SpaceSchema) -> SpacePolicy {
    let mut policy = SpacePolicy::new();
    for spec in declared {
        policy = policy
            .insert(
                spec.name().to_owned(),
                Open::new(spec.distribution().clone()),
            )
            .unwrap();
    }
    policy
}

/// One arm's run: final gap to the optimum, how many bound moves it made,
/// and the first trial number whose value came within [`EPS`] of the
/// optimum (`None`: censored at the budget).
struct RunOutcome {
    gap: f64,
    moved: usize,
    hit: Option<u64>,
}

/// Runs one arm under `strategy`.
fn run_arm(
    problem: &Problem,
    kind: SamplerKind,
    choice: SamplerChoice,
    seed: u64,
    strategy: Strategy,
) -> Result<RunOutcome> {
    let sampler = kind.build();
    let declared = problem.schema().unwrap();
    let policy = match strategy {
        Strategy::Policy => open_everything(&declared),
        Strategy::Fixed | Strategy::Manual => SpacePolicy::new(),
    };
    let mut replay = GrowthReplay::new(&policy, &[Direction::Minimize]);
    let mut schema = declared.clone();
    let mut history: Vec<Observation> = Vec::with_capacity(BUDGET);
    let mut view = view_of(&schema, &history);
    let mut best = f64::INFINITY;
    let mut moved_total = 0;
    let mut hit = None;

    for n in 0..BUDGET {
        apply_policy_growth_if_needed(
            strategy,
            &mut replay,
            &policy,
            &declared,
            &mut schema,
            &history,
            &mut view,
        );
        let number = n as u64;
        let params = harness::suggest(&*sampler, &view, seed, number).unwrap();
        let value = problem.eval(&params);
        harness::record(
            &mut view,
            &schema,
            number,
            params.clone(),
            TrialState::Complete,
            Some(value),
        );
        history.push(Observation {
            number,
            params,
            value,
            schema: schema.clone(),
        });
        update_best(value, number, problem.optimum(), &mut best, &mut hit);

        // The user checks in every ROUND trials, not after the last one —
        // there is no budget left to act on a final-round finding.
        if strategy == Strategy::Manual && (n + 1) % ROUND == 0 && n + 1 < BUDGET {
            apply_manual_growth(choice, &mut schema, &history, &mut view, &mut moved_total)?;
        }
    }

    if strategy == Strategy::Policy {
        moved_total = replay
            .decisions()
            .iter()
            .filter(|decision| matches!(decision.reason, GrowthReason::Crowding))
            .count();
    }
    Ok(RunOutcome {
        gap: best - problem.optimum(),
        moved: moved_total,
        hit,
    })
}

fn apply_policy_growth_if_needed(
    strategy: Strategy,
    replay: &mut GrowthReplay,
    policy: &SpacePolicy,
    declared: &SpaceSchema,
    schema: &mut SpaceSchema,
    history: &[Observation],
    view: &mut StudyView,
) {
    if strategy == Strategy::Policy {
        apply_policy_growth(replay, policy, declared, schema, history, view);
    }
}

fn apply_policy_growth(
    replay: &mut GrowthReplay,
    policy: &SpacePolicy,
    declared: &SpaceSchema,
    schema: &mut SpaceSchema,
    history: &[Observation],
    view: &mut StudyView,
) {
    // The product's cache path, verbatim: advance the replay
    // over whatever finished since the last ask, then rebuild the
    // live space from the *declared* seed. A moved bound must reach
    // the view the sampler reads, exactly as the manual arm's paste
    // does.
    replay.advance(view);
    let live = space::widen_with(replay, policy, declared.clone()).unwrap();
    if live != *schema {
        *schema = live;
        *view = view_of(schema, history);
    }
}

fn update_best(value: f64, number: u64, optimum: f64, best: &mut f64, hit: &mut Option<u64>) {
    if value < *best {
        *best = value;
    }
    if hit.is_none() && *best - optimum <= EPS {
        *hit = Some(number);
    }
}

fn apply_manual_growth(
    choice: SamplerChoice,
    schema: &mut SpaceSchema,
    history: &[Observation],
    view: &mut StudyView,
    moved_total: &mut usize,
) -> Result<()> {
    let diagnosis = Diagnosis::compute(view, Some(choice));
    let (wider, moved) = apply_boundary_findings(schema, &diagnosis)?;
    if moved > 0 {
        *schema = wider;
        *moved_total += moved;
        *view = view_of(schema, history);
    }
    Ok(())
}

/// Median over the (small, odd-length) per-seed results.
fn median(mut gaps: Vec<f64>) -> f64 {
    gaps.sort_by(f64::total_cmp);
    gaps[gaps.len() / 2]
}

/// Mean trials-to-threshold, censored runs counted at the full budget.
///
/// The mean, deliberately, where the gaps use the median: at five seeds the
/// median of near-tied runs flips on a 3-trial difference while burying a
/// 40-trial tail — and the tail is the phenomenon under test, since a
/// round-based loop that misses a finding pays a whole `ROUND` before its
/// next chance. Censoring at the budget keeps a never-solved run expensive
/// rather than invisible.
#[expect(
    clippy::cast_precision_loss,
    reason = "trial counts are far within f64's exact-integer range"
)]
fn mean_hit(hits: &[Option<u64>]) -> f64 {
    let total: u64 = hits.iter().map(|hit| hit.unwrap_or(BUDGET as u64)).sum();
    total as f64 / hits.len() as f64
}

/// One strategy's cross-seed summary.
struct ArmSummary {
    gap: f64,
    hit: f64,
    moved: usize,
    /// Bit-identical to the fixed arm on every seed, with zero bound moves.
    matches_fixed: bool,
}

/// All three strategies across every seed.
struct Comparison {
    fixed: ArmSummary,
    manual: ArmSummary,
    policy: ArmSummary,
}

fn summarize(runs: &[RunOutcome], fixed: &[RunOutcome]) -> ArmSummary {
    let matches_fixed = runs
        .iter()
        .zip(fixed)
        .all(|(run, base)| run.gap.to_bits() == base.gap.to_bits() && run.moved == 0);
    ArmSummary {
        gap: median(runs.iter().map(|run| run.gap).collect()),
        hit: mean_hit(&runs.iter().map(|run| run.hit).collect::<Vec<_>>()),
        moved: runs.iter().map(|run| run.moved).sum(),
        matches_fixed,
    }
}

fn compare(problem: &Problem, kind: SamplerKind, choice: SamplerChoice) -> Result<Comparison> {
    let arm = |strategy| -> Result<Vec<RunOutcome>> {
        SEEDS
            .iter()
            .map(|&seed| run_arm(problem, kind, choice, seed, strategy))
            .collect()
    };
    let fixed = arm(Strategy::Fixed)?;
    let manual = arm(Strategy::Manual)?;
    let policy = arm(Strategy::Policy)?;
    if env::var_os("ATUNE_BENCH_HITS").is_some() {
        let hits =
            |runs: &[RunOutcome]| -> Vec<Option<u64>> { runs.iter().map(|run| run.hit).collect() };
        eprintln!(
            "  per-seed hits {} / {}: manual {:?} policy {:?}",
            problem.name(),
            kind.label(),
            hits(&manual),
            hits(&policy),
        );
    }
    Ok(Comparison {
        manual: summarize(&manual, &fixed),
        policy: summarize(&policy, &fixed),
        fixed: summarize(&fixed, &fixed),
    })
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one table-driven walk over every (problem, sampler) arm with its assertions"
)]
fn automated_growth_matches_the_manual_loop_and_costs_nothing_on_control() {
    let arms: [(Problem, bool); 6] = [
        // (problem, optimum inside the seed box?)
        (Problem::new_with_sphere(2), true),
        (
            Problem::new_with_sphere(2).with_offsets(vec![8.0, 8.0]),
            false,
        ),
        (Problem::new_with_log_sphere_centered(1, 1e-3, 1e3), true),
        (Problem::new_with_log_sphere_displaced(1, 1e-4, 1e-1), false),
        (Problem::new_with_rastrigin(2), true),
        (
            Problem::new_with_rastrigin(2).with_offsets(vec![8.0, 8.0]),
            false,
        ),
    ];
    let samplers = [
        (SamplerKind::Tpe, SamplerChoice::Tpe),
        (SamplerKind::Random, SamplerChoice::Random),
    ];

    eprintln!(
        "{:<18} {:<8} {:>11} {:>11} {:>11} {:>9} {:>9} {:>6}  arm",
        "problem",
        "sampler",
        "fixed gap",
        "manual gap",
        "policy gap",
        "man hit",
        "pol hit",
        "moved"
    );
    for (problem, optimum_inside) in &arms {
        for (kind, choice) in samplers {
            let result = compare(problem, kind, choice).unwrap();
            let arm = if *optimum_inside {
                "control"
            } else {
                "misplaced"
            };
            eprintln!(
                "{:<18} {:<8} {:>11.4} {:>11.4} {:>11.4} {:>9.1} {:>9.1} {:>6}  {arm}",
                problem.name(),
                kind.label(),
                result.fixed.gap,
                result.manual.gap,
                result.policy.gap,
                result.manual.hit,
                result.policy.hit,
                result.policy.moved,
            );

            let rastrigin = problem.name().starts_with("rastrigin");
            if *optimum_inside {
                // Falsifier 2: a loss on the control arm. Expected
                // form here is the strong one — no finding fires (manual)
                // and no crowding pressure builds (policy), so no arm ever
                // diverges from fixed.
                assert!(
                    result.manual.matches_fixed,
                    "{} / {}: the manual control arm widened or diverged",
                    problem.name(),
                    kind.label(),
                );
                assert!(
                    result.policy.matches_fixed,
                    "{} / {}: the policy control arm grew ({} moves) or diverged — \
                     the growth rule found pressure where the optimum is interior",
                    problem.name(),
                    kind.label(),
                    result.policy.moved,
                );
            } else if matches!(kind, SamplerKind::Tpe) && !rastrigin {
                // Falsifier 1: no win on the misplaced arm, under the
                // sampler the doctor is calibrated around.
                assert!(
                    result.manual.moved > 0,
                    "{} / {}: the misplaced arm never widened — the doctor missed a \
                     pressed bound",
                    problem.name(),
                    kind.label(),
                );
                assert!(
                    result.manual.gap < result.fixed.gap,
                    "{} / {}: manual loop (median gap {:.4}) did not beat the fixed \
                     range (median gap {:.4})",
                    problem.name(),
                    kind.label(),
                    result.manual.gap,
                    result.fixed.gap,
                );
                // The automated-growth decision, as assertions. The
                // automated rule must engage unprompted, solve within the
                // budget, and get to the threshold at least as fast as the
                // round-based manual loop — trials-to-threshold, not final
                // gap, is the metric, and the intervention count that
                // motivates automated growth is structural: the policy arm
                // took zero doctor round-trips by construction.
                assert!(
                    result.policy.moved > 0,
                    "{} / {}: the policy arm never grew — the crowding rule missed a \
                     pressed bound the doctor caught",
                    problem.name(),
                    kind.label(),
                );
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "the budget is far within f64's exact-integer range"
                )]
                let full_budget = BUDGET as f64;
                assert!(
                    result.policy.hit < full_budget,
                    "{} / {}: the policy arm never came within {EPS} of the optimum",
                    problem.name(),
                    kind.label(),
                );
                assert!(
                    result.policy.hit <= result.manual.hit,
                    "{} / {}: automated growth needed {:.1} trials to the threshold on \
                     average — more than the manual loop's {:.1}",
                    problem.name(),
                    kind.label(),
                    result.policy.hit,
                    result.manual.hit,
                );
            } else {
                // The `Random` misplaced rows are attribution evidence, not a
                // win condition — and the first run of this file produced a genuine
                // calibration finding worth keeping in view: under `Random` in
                // 2-D neither detector may ever *fire* at all (the doctor's
                // `pressure >= 0.5` plus best-in-the-band, and the growth
                // rule's crowding test, both ask for a concentration uniform
                // sampling does not produce in the outer 2% of a coupled
                // objective), so the loops simply never engage and the arms
                // stay identical. That is a detection-calibration datum, not a
                // loss: neither arm may end up *worse* than fixed.
                assert!(
                    result.manual.gap <= result.fixed.gap,
                    "{} / {}: the manual loop (median gap {:.4}) ended worse than the \
                     fixed range (median gap {:.4})",
                    problem.name(),
                    kind.label(),
                    result.manual.gap,
                    result.fixed.gap,
                );
                assert!(
                    result.policy.gap <= result.fixed.gap,
                    "{} / {}: the policy arm (median gap {:.4}) ended worse than the \
                     fixed range (median gap {:.4})",
                    problem.name(),
                    kind.label(),
                    result.policy.gap,
                    result.fixed.gap,
                );
            }
        }
    }
}
