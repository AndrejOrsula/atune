//! Unit tests for the [`Pb2`](super::Pb2) scheduler's decision path: the
//! exploit/continue ranking (inherited from PBT), the GP-UCB explore step and its
//! warmup fallback, the scalar-only/frozen mutation contract, and single-worker
//! determinism. The exact TV-kernel/TV-GP/UCB numbers are pinned by the goldens in
//! [`kernel`](super::kernel) and [`gp`](super::gp); the beats-random-PBT ablation
//! lives in `atune_bench`'s `pb2_oracle`.

#![expect(
    clippy::cast_precision_loss,
    reason = "unit tests cast tiny counts to `f64`"
)]
#![allow(clippy::float_cmp, reason = "unit tests compare exact constants")]

use super::Pb2;
use crate::gp;
use crate::scheduler::{
    Decision, FanReportMode, PopulationReport, PopulationReportMode, RestartMode, Scheduler,
    TieBreak,
};
use atune_core::clock::ManualClock;
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::objective::{Outcome, TrialCtx};
use atune_core::seed_protocol::SeedProtocol;
use atune_core::space::{Distribution, ParamValue};
use atune_core::study::{Budget, Direction, Study, StudyConfig, StudyView};
use atune_core::trial::{FrozenTrial, Intermediate, TrialMeta, TrialState};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::Arc;

const STUDY: StudyId = StudyId::new(1);

/// A population member reporting `value` at `step` with a scalar `lr`, optionally
/// forked from `parent`.
fn member(number: u64, step: u64, value: f64, lr: f64, parent: Option<u64>) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(100 + number),
        TrialNumber::new(number),
        STUDY,
        0,
    );
    trial.state = TrialState::Complete;
    trial.intermediates = vec![Intermediate {
        step,
        values: vec![value],
    }];
    trial.params.insert("lr", ParamValue::F64(lr));
    trial.distributions.insert(
        "lr".into(),
        Distribution::try_new_with_float(1e-4, 1.0).unwrap(),
    );
    trial.parent = parent.map(|p| TrialId::new(100 + p));
    trial
}

fn view(direction: Direction) -> StudyView {
    StudyView::new(STUDY, vec![direction], None)
}

fn reporter(number: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(9), TrialNumber::new(number), 42)
}

/// A two-level lineage population: three roots at step 1 and three forked children
/// at step 2 (each with a distinct `lr`), so `collect_observations` finds several
/// `(t, θ) → y` improvement rows and the GP path activates. Values at step 2 span
/// `10..50` so the field is well-ordered.
fn lineage_population(direction: Direction) -> StudyView {
    lineage_population_at(direction, 1)
}

/// [`lineage_population`] with the roots at `root_step` and the children at
/// `root_step + 1`.
fn lineage_population_at(direction: Direction, root_step: u64) -> StudyView {
    let mut v = view(direction);
    // Roots at `root_step`.
    for (n, lr) in [(0_u64, 0.05), (1, 0.10), (2, 0.20)] {
        v.upsert(member(n, root_step, 5.0, lr, None));
    }
    // Children one step later, each forked from a root, distinct lr and value.
    for (n, (value, lr, parent)) in [
        (10.0, 0.04, 0_u64),
        (20.0, 0.08, 1),
        (30.0, 0.15, 2),
        (40.0, 0.30, 0),
    ]
    .into_iter()
    .enumerate()
    {
        v.upsert(member(3 + n as u64, root_step + 1, value, lr, Some(parent)));
    }
    v
}

// ---- the exploit / continue decision ---------------------------------------

/// An underperformer at the interval forks from a top performer with a scalar-only
/// mutation whose `lr` lies within the declared bounds.
#[test]
fn an_underperformer_forks_with_a_scalar_mutation() {
    let pb2 = Pb2::try_new(2).unwrap();
    let v = lineage_population(Direction::Minimize); // best = small value
    // Reporter value 99 at step 2 (worst of the field): must fork.
    let decision = pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap();
    let Decision::Fork { parent, mutation } = decision else {
        panic!("an interval-boundary underperformer must fork, got {decision:?}");
    };
    // The parent is one of the step-2 members (a real trial), never the reporter.
    assert_ne!(parent, TrialId::new(9));
    // Exactly the scalar `lr` is mutated, in-bounds.
    assert_eq!(mutation.len(), 1, "only the scalar lr is perturbed");
    let lr = mutation.get("lr").unwrap().as_f64().unwrap();
    assert!(
        (1e-4..=1.0).contains(&lr),
        "child lr {lr} within declared bounds"
    );
    assert!(lr.is_finite());
}

/// A configured restart carries the same donor and GP-UCB mutation as the
/// default fork; an invalid mode is rejected at report.
#[test]
fn a_configured_restart_replaces_the_fork_with_the_same_choice() {
    let v = lineage_population(Direction::Minimize);
    let Decision::Fork { parent, mutation } = Pb2::try_new(2)
        .unwrap()
        .on_report(&v, &reporter(9), 2, &[99.0])
        .unwrap()
    else {
        panic!("the default exploit is a fork");
    };
    let mode = RestartMode::try_new_with_shrink_perturb(0.6, 0.02).unwrap();
    let pb2 = Pb2::try_new(2).unwrap().with_restart(mode);
    assert_eq!(pb2.restart(), Some(mode));
    assert_eq!(
        pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap(),
        Decision::Restart {
            parent,
            mutation,
            mode,
        }
    );
    let invalid = Pb2::try_new(2)
        .unwrap()
        .with_restart(RestartMode::ShrinkPerturb {
            shrink: 2.0,
            noise: 0.0,
        });
    let _ = invalid.on_report(&v, &reporter(9), 2, &[99.0]).unwrap_err();
}

/// A report at or past the declared horizon never forks; an interior
/// boundary still does, and a zero horizon is rejected.
#[test]
fn a_terminal_report_is_recorded_but_never_forks() {
    let v = lineage_population(Direction::Minimize);
    assert!(matches!(
        Pb2::try_new(2)
            .unwrap()
            .on_report(&v, &reporter(9), 2, &[99.0])
            .unwrap(),
        Decision::Fork { .. }
    ));
    let terminal = Pb2::try_new(2).unwrap().with_horizon(2);
    assert_eq!(terminal.horizon(), Some(2));
    assert_eq!(
        terminal.on_report(&v, &reporter(9), 2, &[99.0]).unwrap(),
        Decision::Continue
    );
    let interior = Pb2::try_new(2).unwrap().with_horizon(4);
    assert_eq!(
        interior.on_report(&v, &reporter(9), 2, &[99.0]).unwrap(),
        Pb2::try_new(2)
            .unwrap()
            .on_report(&v, &reporter(9), 2, &[99.0])
            .unwrap()
    );

    let _ = Pb2::try_new(2)
        .unwrap()
        .with_horizon(0)
        .on_report(&v, &reporter(9), 2, &[99.0])
        .unwrap_err();
}

/// A report *past* the horizon never forks either: the terminal check is
/// `step >= horizon`, not an equality that only the horizon step itself meets.
/// At step 4 the same field forks without a horizon and under one past it
/// (`6`), and continues under every horizon at or before it.
#[test]
fn a_report_past_the_horizon_never_forks() {
    let v = lineage_population_at(Direction::Minimize, 3);
    let unbounded = Pb2::try_new(2)
        .unwrap()
        .on_report(&v, &reporter(9), 4, &[99.0])
        .unwrap();
    assert!(
        matches!(unbounded, Decision::Fork { .. }),
        "the step-4 underperformer must fork without a horizon, got {unbounded:?}"
    );
    for horizon in [1, 2, 3, 4] {
        assert_eq!(
            Pb2::try_new(2)
                .unwrap()
                .with_horizon(horizon)
                .on_report(&v, &reporter(9), 4, &[99.0])
                .unwrap(),
            Decision::Continue,
            "a step-4 report under horizon {horizon} is terminal"
        );
    }
    assert_eq!(
        Pb2::try_new(2)
            .unwrap()
            .with_horizon(6)
            .on_report(&v, &reporter(9), 4, &[99.0])
            .unwrap(),
        unbounded,
        "an interior step-4 report decides as if there were no horizon"
    );
}

/// A fully tied population never exploits under the strict default; the
/// seeded policy exploits about its bottom quantile, reproducibly, and
/// decides exactly as the strict one without ties.
#[test]
fn a_seeded_tie_break_lets_a_tied_population_exploit() {
    let mut tied = view(Direction::Maximize);
    for n in 0..9 {
        tied.upsert(member(n, 2, 0.0, 0.1 * (n as f64 + 1.0), None));
    }
    let strict = Pb2::try_new(2).unwrap();
    let seeded = Pb2::try_new(2).unwrap().with_tie_break(TieBreak::Seeded);
    assert_eq!(strict.tie_break(), TieBreak::Strict);
    assert_eq!(seeded.tie_break(), TieBreak::Seeded);
    assert!(matches!(
        seeded.on_report(&tied, &reporter(0), 2, &[0.0]).unwrap(),
        Decision::Fork { .. }
    ));
    let mut forks = 0;
    for number in 0..400 {
        let meta = reporter(number);
        assert_eq!(
            strict.on_report(&tied, &meta, 2, &[0.0]).unwrap(),
            Decision::Continue
        );
        let decision = seeded.on_report(&tied, &meta, 2, &[0.0]).unwrap();
        assert_eq!(decision, seeded.on_report(&tied, &meta, 2, &[0.0]).unwrap());
        if matches!(decision, Decision::Fork { .. }) {
            forks += 1;
        }
    }
    // n = 10: n_bottom = 2, so the expected exploit rate is 2/10.
    assert!(
        (50..=110).contains(&forks),
        "{forks}/400 tied reporters forked"
    );

    let v = lineage_population(Direction::Minimize);
    for value in [5.0, 25.0, 99.0] {
        for number in 0..16 {
            let meta = reporter(number);
            assert_eq!(
                seeded.on_report(&v, &meta, 2, &[value]).unwrap(),
                strict.on_report(&v, &meta, 2, &[value]).unwrap()
            );
        }
    }
}

#[test]
fn a_single_tie_is_ranked_by_a_seeded_draw() {
    let mut population = view(Direction::Minimize);
    for number in 0..7 {
        population.upsert(member(number, 2, number as f64, 0.1, None));
    }
    population.upsert(member(7, 2, 7.0, 0.1, None)); // reporter's one tie
    population.upsert(member(8, 2, 8.0, 0.1, None)); // one strictly worse

    let pb2 = Pb2::try_new(2).unwrap().with_tie_break(TieBreak::Seeded);
    let mut forks = 0;
    let mut continues = 0;
    for number in 0..100 {
        match pb2
            .on_report(&population, &reporter(number), 2, &[7.0])
            .unwrap()
        {
            Decision::Fork { .. } => forks += 1,
            Decision::Continue => continues += 1,
            other => panic!("unexpected PB2 decision: {other:?}"),
        }
    }
    assert!(
        forks > 0,
        "the tied rank must sometimes fall in the exploit quantile"
    );
    assert!(
        continues > 0,
        "the tied rank must sometimes remain above the exploit quantile"
    );
}

#[test]
fn a_non_tied_reporter_keeps_its_strict_rank() {
    let mut population = view(Direction::Minimize);
    for number in 0..9 {
        population.upsert(member(number, 2, number as f64, 0.1, None));
    }
    let pb2 = Pb2::try_new(2)
        .unwrap()
        .with_tie_break(TieBreak::Seeded)
        .with_gp_exploit(false);
    // Ten values including the reporter: 6.5 is rank 7, while 99 is among
    // the two worst. The top two donors have the fixed values 0 and 1.
    assert_eq!(
        pb2.on_report(&population, &reporter(0), 2, &[6.5]).unwrap(),
        Decision::Continue,
        "a no-tie draw contributes no rank above the reporter"
    );
    assert!(matches!(
        pb2.on_report(&population, &reporter(0), 2, &[99.0]).unwrap(),
        Decision::Fork { parent, .. }
            if parent == TrialId::new(100) || parent == TrialId::new(101)
    ));
}

/// A trial above the exploit quantile just continues.
#[test]
fn a_top_performer_continues() {
    let pb2 = Pb2::try_new(2).unwrap();
    let v = lineage_population(Direction::Minimize);
    assert_eq!(
        pb2.on_report(&v, &reporter(9), 2, &[1.0]).unwrap(),
        Decision::Continue,
        "the best value of the field does not exploit"
    );
}

/// Between intervals nothing is a decision point.
#[test]
fn between_intervals_is_never_a_decision_point() {
    let pb2 = Pb2::try_new(2).unwrap().with_gp_exploit(false);
    let v = lineage_population(Direction::Minimize);
    for step in [1, 3, 5] {
        assert_eq!(
            pb2.on_report(&v, &reporter(9), step, &[999.0]).unwrap(),
            Decision::Continue,
            "step {step} is not a multiple of the interval 2"
        );
    }
    assert!(matches!(
        pb2.on_report(&v, &reporter(9), 2, &[999.0]).unwrap(),
        Decision::Fork { .. }
    ));
    let mut zero_step_population = view(Direction::Minimize);
    for number in 0..9 {
        zero_step_population.upsert(member(number, 0, 10.0 + number as f64, 0.1, None));
    }
    assert_eq!(
        pb2.on_report(&zero_step_population, &reporter(9), 0, &[999.0])
            .unwrap(),
        Decision::Continue,
        "step 0 is the start line, not a decision point"
    );
}

#[test]
fn zero_quantile_disables_exploiting() {
    let v = lineage_population(Direction::Minimize);
    // At step 2 the four children plus reporter make five ranks. Positive
    // 0.2 quantiles select one worst reporter and the value-10 donor (id 103).
    let positive_quantiles = Pb2::try_new(2)
        .unwrap()
        .with_bottom_fraction(0.2)
        .with_top_fraction(0.2)
        .with_gp_exploit(false);
    assert!(matches!(
        positive_quantiles
            .on_report(&v, &reporter(9), 2, &[99.0])
            .unwrap(),
        Decision::Fork { parent, .. } if parent == TrialId::new(103)
    ));
    for pb2 in [
        Pb2::try_new(2)
            .unwrap()
            .with_bottom_fraction(0.0)
            .with_gp_exploit(false),
        Pb2::try_new(2)
            .unwrap()
            .with_top_fraction(0.0)
            .with_gp_exploit(false),
    ] {
        assert_eq!(
            pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap(),
            Decision::Continue,
            "a zero exploit or donor quantile disables the fork"
        );
    }
}

#[test]
fn zero_bottom_quantile_continues_for_a_diverged_reporter() {
    let mut population = view(Direction::Minimize);
    for number in 0..4 {
        population.upsert(member(number, 2, number as f64, 0.1, None));
    }
    let pb2 = Pb2::try_new(2)
        .unwrap()
        .with_bottom_fraction(0.0)
        .with_top_fraction(0.2)
        .with_gp_exploit(false);

    let positive_bottom = Pb2::try_new(2)
        .unwrap()
        .with_bottom_fraction(0.2)
        .with_top_fraction(0.2)
        .with_gp_exploit(false);
    // Four members plus reporter make five ranks, so each positive 0.2
    // quantile contains exactly one member. The sole top donor is id 100.
    assert!(matches!(
        positive_bottom
            .on_report(&population, &reporter(9), 2, &[f64::NAN])
            .unwrap(),
        Decision::Fork { parent, .. } if parent == TrialId::new(100)
    ));

    assert_eq!(
        pb2.on_report(&population, &reporter(9), 2, &[f64::NAN])
            .unwrap(),
        Decision::Continue,
        "a zero bottom quantile disables the exploit even for a diverged reporter"
    );
}

/// A diverged (NaN) reporter is always an underperformer and exploits.
#[test]
fn a_diverged_reporter_exploits() {
    let pb2 = Pb2::try_new(2).unwrap();
    let v = lineage_population(Direction::Minimize);
    assert!(matches!(
        pb2.on_report(&v, &reporter(9), 2, &[f64::NAN]).unwrap(),
        Decision::Fork { .. }
    ));
}

// ---- determinism -----------------------------------------------------------

/// The same view, reporter and step decide identically down to the **bits** of the
/// chosen `lr` — single-worker reproducibility, GP path included.
#[test]
fn the_decision_is_deterministic_to_the_bit() {
    let pb2 = Pb2::try_new(2).unwrap();
    let v = lineage_population(Direction::Minimize);
    let first = pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap();
    let second = pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap();
    assert_eq!(first, second, "same inputs → same fork parent and mutation");

    let bits = |d: &Decision| -> (u64, u64) {
        let Decision::Fork { parent, mutation } = d else {
            panic!("expected a fork");
        };
        (
            parent.get(),
            mutation.get("lr").unwrap().as_f64().unwrap().to_bits(),
        )
    };
    assert_eq!(
        bits(&first),
        bits(&second),
        "identical parent id and lr bits"
    );
}

/// THE MINIMIZE-ORIENTATION GUARD. A Maximize study on values
/// `v` and a Minimize study on `−v` describe the *same* optimization, so PB2 must
/// choose a **bit-identical** Fork: [`oriented`](super::oriented) folds both frames
/// into one higher-is-better space (making the improvement `y` invariant) and
/// `is_better` ranks the same trials, so the whole decision — parent and perturbed
/// `lr` — is frame-invariant. A flipped `oriented(_, Minimize)` (or a
/// `v_parent − v_child` slip) negates the GP's `y` targets under Minimize only,
/// moving the GP-UCB argmax and diverging the `lr` bits. Without this, a wrong
/// Minimize sign would steer PB2 toward *worsening* configs on every minimize study
/// while the whole gate — whose quality oracles all run Maximize — stayed green.
#[test]
fn the_minimize_frame_mirrors_maximize_to_the_bit() {
    // The same lineage both ways; the Minimize frame negates every reported value.
    let build = |direction: Direction| -> StudyView {
        let s = match direction {
            Direction::Maximize => 1.0,
            Direction::Minimize => -1.0,
        };
        let mut v = view(direction);
        for (n, lr) in [(0_u64, 0.05), (1, 0.10), (2, 0.20)] {
            v.upsert(member(n, 1, s * 5.0, lr, None));
        }
        for (n, (value, lr, parent)) in [
            (10.0, 0.04, 0_u64),
            (20.0, 0.08, 1),
            (30.0, 0.15, 2),
            (40.0, 0.30, 0),
        ]
        .into_iter()
        .enumerate()
        {
            v.upsert(member(3 + n as u64, 2, s * value, lr, Some(parent)));
        }
        v
    };
    let bits = |d: &Decision| -> (u64, u64) {
        let Decision::Fork { parent, mutation } = d else {
            panic!("expected a fork, got {d:?}");
        };
        (
            parent.get(),
            mutation.get("lr").unwrap().as_f64().unwrap().to_bits(),
        )
    };
    let pb2 = Pb2::try_new(2).unwrap();
    // The reporter is the worst of the field in each frame — `1.0` is the smallest
    // (worst for Maximize), `−1.0` the largest (worst for Minimize) — so both frames
    // exploit, and the frames are exact mirrors.
    let max = pb2
        .on_report(&build(Direction::Maximize), &reporter(9), 2, &[1.0])
        .unwrap();
    let min = pb2
        .on_report(&build(Direction::Minimize), &reporter(9), 2, &[-1.0])
        .unwrap();
    assert_eq!(
        bits(&max),
        bits(&min),
        "a Maximize study on v and a Minimize study on −v must fork identically; \
         a flipped Minimize orientation would diverge the lr bits"
    );
}

/// THE DEFAULT UCB-β SCHEDULE GOLDEN. `Pb2::try_new(n)` without an
/// explicit [`with_beta`](super::Pb2::with_beta) uses
/// [`auto_beta`](super::auto_beta) = `√(max(BETA_FLOOR, c₁·ln(c₂·N)))`
/// (`pb2.py`: `beta_t = c₁·ln(c₂·N); κ = √beta_t`, floored so `N < 2.5` never
/// yields `NaN`). The quality oracles all override β with a fixed `2.0`, so the
/// production-default schedule is otherwise unpinned — a swapped `c₁`/`c₂` or a
/// dropped `√` would ship green. Pinned here against independently hand-computed
/// values.
#[test]
fn auto_beta_matches_the_pb2_schedule() {
    let close = |got: f64, want: f64, what: &str| {
        assert!(
            (got - want).abs() <= 1e-12 + 1e-12 * want.abs(),
            "{what}: got {got:.17e}, want {want:.17e}"
        );
    };
    // √(0.2·ln(0.4·10)) = √(0.2·ln 4) = √0.277258872223978… (independent Python).
    close(
        super::auto_beta(10),
        0.526_553_769_546_831_9,
        "auto_beta(10)",
    );
    // √(0.2·ln(0.4·100)) = √(0.2·ln 40) = √0.737775890822787… (independent Python).
    close(
        super::auto_beta(100),
        0.858_938_816_693_475_2,
        "auto_beta(100)",
    );
    // 0.4·1 = 0.4, ln 0.4 < 0 ⇒ the BETA_FLOOR (0.01) floor ⇒ √0.01 = 0.1 exactly.
    close(super::auto_beta(1), 0.1, "auto_beta(1) floors");
    assert_eq!(
        super::BETA_FLOOR.sqrt(),
        super::auto_beta(1),
        "floor is √BETA_FLOOR"
    );
}

/// The GP-off control arm (`with_gp_exploit(false)`) still forks with a scalar
/// mutation, and is itself deterministic — the ablation's regression-bite is
/// reachable through the real decision path.
#[test]
fn the_gp_off_control_arm_forks_deterministically() {
    let pb2 = Pb2::try_new(2).unwrap().with_gp_exploit(false);
    assert!(!pb2.gp_exploit());
    let v = lineage_population(Direction::Minimize);
    let a = pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap();
    let b = pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap();
    assert_eq!(a, b);
    let Decision::Fork { mutation, .. } = a else {
        panic!("the control arm must still fork");
    };
    let lr = mutation.get("lr").unwrap().as_f64().unwrap();
    assert!((1e-4..=1.0).contains(&lr));
}

// ---- the mutation contract -------------------------------------------------

/// The fork mutation is scalar-only, so the loop's scalar-only fork guard always
/// accepts it — a categorical shape parameter is never perturbed.
#[test]
fn the_fork_mutation_is_scalar_only() {
    let pb2 = Pb2::try_new(2).unwrap();
    let mut v = view(Direction::Minimize);
    for n in 0..3 {
        v.upsert(member(n, 1, 5.0, 0.05 * (n as f64 + 1.0), None));
    }
    // Four children at step 2 so the quantile names someone (n = 5, n_bottom = 1).
    for (i, (value, parent)) in [(10.0, 0_u64), (20.0, 1), (30.0, 2), (40.0, 0)]
        .into_iter()
        .enumerate()
    {
        let mut m = member(
            3 + i as u64,
            2,
            value,
            0.04 * (i as f64 + 1.0),
            Some(parent),
        );
        // A shape parameter carried alongside the scalar.
        m.params.insert("opt", ParamValue::Cat(0));
        v.upsert(m);
    }
    let Decision::Fork { mutation, .. } = pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap()
    else {
        panic!("expected a fork");
    };
    for (name, value) in &mutation {
        assert!(
            matches!(value, ParamValue::F64(_) | ParamValue::I64(_)),
            "mutation of `{name}` must be scalar, got {value:?}"
        );
    }
    assert!(
        mutation.get("opt").is_none(),
        "a categorical is never perturbed"
    );
}

/// A frozen scalar is left out of the mutation entirely, so the child inherits the
/// parent's value verbatim.
#[test]
fn a_frozen_scalar_is_not_perturbed() {
    let pb2 = Pb2::try_new(2).unwrap().with_frozen(["lr"]);
    assert_eq!(pb2.frozen().collect::<Vec<_>>(), ["lr"]);
    let v = lineage_population(Direction::Minimize);
    let Decision::Fork { mutation, .. } = pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap()
    else {
        panic!("an underperformer must still fork");
    };
    assert!(
        mutation.get("lr").is_none(),
        "the only tunable axis is frozen, so the mutation is empty (a pure exploit)"
    );
}

// ---- FIRE-PBT variance-aware exploit ----------------------------------------

/// With the variance-aware exploit on, a reporter whose deficit relative to the
/// field's *mean* is within the field's fitness noise is left to continue rather
/// than forced to copy a possibly-lucky best — the FIRE-PBT critique, off by
/// default. A reporter that is genuinely, reliably worse still exploits.
#[test]
fn variance_aware_declines_a_within_noise_exploit() {
    // A field with one lucky outlier (40) over a low cluster (10, 12, 13):
    // members-only mean ≈ 18.75, std ≈ 12.3. A wide exploit fraction so a
    // near-cluster reporter still counts as an underperformer.
    let faithful = Pb2::try_new(2).unwrap().with_bottom_fraction(0.75);
    let cautious = Pb2::try_new(2)
        .unwrap()
        .with_bottom_fraction(0.75)
        .with_variance_aware(true);
    assert!(!faithful.variance_aware() && cautious.variance_aware());

    let mut v = view(Direction::Maximize); // best = large value
    for (n, (value, lr)) in [(10.0, 0.1), (12.0, 0.2), (13.0, 0.3), (40.0, 0.4)]
        .into_iter()
        .enumerate()
    {
        v.upsert(member(n as u64, 2, value, lr, None));
    }

    // Reporter 11: an underperformer (below three of four members), but only
    // ~0.6·std below the field mean — within the noise.
    let within = 11.0;
    assert!(
        matches!(
            faithful.on_report(&v, &reporter(9), 2, &[within]).unwrap(),
            Decision::Fork { .. }
        ),
        "faithful PB2 exploits any underperformer"
    );
    assert_eq!(
        cautious.on_report(&v, &reporter(9), 2, &[within]).unwrap(),
        Decision::Continue,
        "a within-noise deficit is not exploited under the FIRE-PBT guard"
    );

    // A reporter far below the field mean (deficit ≫ std) still exploits under the
    // guard — FIRE declines only within-noise deficits, not genuine ones.
    let genuine = -30.0;
    assert!(
        matches!(
            cautious.on_report(&v, &reporter(9), 2, &[genuine]).unwrap(),
            Decision::Fork { .. }
        ),
        "a reliably-worse reporter still exploits under the FIRE-PBT guard"
    );
}

// ---- degenerate cases (clean, never a panic) -------------------------------

/// A population too small for a quantile, an all-equal field, and an all-NaN field
/// all continue cleanly.
#[test]
fn degenerate_populations_continue_cleanly() {
    let pb2 = Pb2::try_new(2).unwrap();

    let empty = view(Direction::Minimize);
    assert_eq!(
        pb2.on_report(&empty, &reporter(0), 2, &[5.0]).unwrap(),
        Decision::Continue
    );

    let mut equal = view(Direction::Minimize);
    for n in 0..5 {
        equal.upsert(member(n, 2, 7.0, 0.1, None));
    }
    assert_eq!(
        pb2.on_report(&equal, &reporter(9), 2, &[7.0]).unwrap(),
        Decision::Continue,
        "an all-equal field prunes nobody"
    );

    let mut all_nan = view(Direction::Minimize);
    for n in 0..5 {
        all_nan.upsert(member(n, 2, f64::NAN, 0.1, None));
    }
    assert_eq!(
        pb2.on_report(&all_nan, &reporter(9), 2, &[f64::NAN])
            .unwrap(),
        Decision::Continue,
        "no finite top performer to exploit"
    );
}

/// A multi-objective study is never forked.
#[test]
fn multi_objective_is_never_forked() {
    let pb2 = Pb2::try_new(2).unwrap();
    let mut v = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
    for n in 0..5 {
        let mut m = member(n, 2, 9.0, 0.1, None);
        m.intermediates = vec![Intermediate {
            step: 2,
            values: vec![9.0, 9.0],
        }];
        v.upsert(m);
    }
    assert_eq!(
        pb2.on_report(&v, &reporter(9), 2, &[100.0, 100.0]).unwrap(),
        Decision::Continue
    );
}

// ---- config / builder -------------------------------------------------------

#[test]
fn a_zero_interval_is_rejected_and_config_is_exposed() {
    let _ = Pb2::try_new(0).expect_err("an interval of 0 gates before any run");
    let pb2 = Pb2::try_new(5)
        .unwrap()
        .with_bottom_fraction(2.0)
        .with_top_fraction(-1.0)
        .with_candidates(9000)
        .with_beta(1.5);
    assert_eq!(pb2.fan_report_mode(), FanReportMode::AlignedAggregate);
    assert_eq!(pb2.population_report_mode(), PopulationReportMode::Batched);
    assert_eq!(pb2.interval(), 5);
    assert_eq!(
        pb2.bottom_fraction(),
        1.0,
        "fractions are clamped to [0, 1]"
    );
    assert_eq!(pb2.top_fraction(), 0.0);
    assert_eq!(
        pb2.candidates(),
        super::MAX_CANDIDATES,
        "candidates clamped"
    );
    assert!(
        pb2.state().unwrap().is_none(),
        "PB2 recomputes from the view — no persistent state"
    );
}

#[test]
fn pb2_accepts_a_population_batch_and_returns_exploit_explore_decisions() {
    let scheduler = Pb2::try_new(2).unwrap().with_gp_exploit(false);
    let mut study = view(Direction::Minimize);
    let values = [10.0, 20.0, 30.0, 40.0, 99.0];
    let reports: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(number, value)| {
            let mut trial = member(number as u64, 2, *value, 0.1 * (number as f64 + 1.0), None);
            trial.state = TrialState::Running;
            let meta = trial.meta(42);
            study.upsert(trial);
            PopulationReport::new(meta, 2, vec![*value])
        })
        .collect();

    let decisions = scheduler.on_population_report(&study, &reports).unwrap();
    assert_eq!(decisions.len(), 5);
    for (index, decision) in decisions.iter().enumerate() {
        assert_eq!(decision.trial, reports[index].trial.id);
        if index == 4 {
            let Decision::Fork { parent, mutation } = &decision.decision else {
                panic!("the synthetic bottom member must exploit and explore");
            };
            assert_eq!(*parent, reports[0].trial.id);
            assert!(mutation.get("lr").is_some());
        } else {
            assert_eq!(decision.decision, Decision::Continue);
        }
    }
}

#[test]
fn invalid_pb2_configuration_is_rejected_at_report() {
    let view = view(Direction::Minimize);
    let trial = reporter(0);
    for pb2 in [
        Pb2::try_new(5).unwrap().with_bottom_fraction(f64::NAN),
        Pb2::try_new(5).unwrap().with_top_fraction(f64::INFINITY),
        Pb2::try_new(5).unwrap().with_beta(f64::NAN),
        Pb2::try_new(5).unwrap().with_beta(f64::INFINITY),
        Pb2::try_new(5).unwrap().with_beta(-1.0),
        Pb2::try_new(5).unwrap().with_objective(1),
    ] {
        let _ = pb2
            .on_report(&view, &trial, 5, &[0.5])
            .expect_err("invalid PB2 configuration must fail before scheduling");
    }

    let intentional = Pb2::try_new(5)
        .unwrap()
        .with_candidates(0)
        .with_refinement_rounds(usize::MAX);
    assert_eq!(intentional.candidates(), 1);
    assert_eq!(intentional.refinement_rounds, usize::MAX);
    intentional.on_report(&view, &trial, 5, &[0.5]).unwrap();
}

#[test]
fn pb2_executes_the_real_aligned_two_seed_report_path() {
    let study = Study::builder()
        .clock(Arc::new(ManualClock::new(0)))
        .scheduler(Arc::new(Pb2::try_new(100).unwrap()))
        .budget(Budget::new_with_trials(1))
        .seed_protocol(SeedProtocol::new().with_tune_seeds(2))
        .create(StudyConfig::new("pb2-fan"))
        .unwrap();
    study
        .optimize(|ctx: &mut TrialCtx<'_>| -> atune_core::Result<Outcome> {
            ctx.report(1, &[3.0])?;
            Ok(3.0.into())
        })
        .unwrap();

    let view = study.view().unwrap();
    let trial = view.all().next().unwrap();
    assert_eq!(trial.state, TrialState::Complete);
    assert_eq!(
        trial.intermediates,
        vec![
            Intermediate {
                step: 1,
                values: vec![3.0]
            },
            Intermediate {
                step: 2,
                values: vec![3.0]
            }
        ]
    );
    assert_eq!(study.trial_fan(trial.id).unwrap().unwrap().tune.len(), 2);
}

/// The GP warmup fallback: too few `(t, θ) → y` observations (a flat one-step
/// field) still forks — via the random perturbation, never a panic.
#[test]
fn a_field_with_no_improvements_falls_back_and_forks() {
    // All members report at the SAME step, so there is no cross-step improvement
    // to model — the GP has zero observations and PB2 falls back.
    let pb2 = Pb2::try_new(2).unwrap();
    let mut v = view(Direction::Minimize);
    for (n, (value, lr)) in [(10.0, 0.1), (20.0, 0.2), (30.0, 0.3), (40.0, 0.4)]
        .into_iter()
        .enumerate()
    {
        v.upsert(member(n as u64, 2, value, lr, None));
    }
    let Decision::Fork { mutation, .. } = pb2.on_report(&v, &reporter(9), 2, &[99.0]).unwrap()
    else {
        panic!("a warmup underperformer must still fork via the fallback");
    };
    let lr = mutation.get("lr").unwrap().as_f64().unwrap();
    assert!((1e-4..=1.0).contains(&lr));
}

/// Finite extreme improvements reach PB2's TV-GP fit. If normalization refuses
/// their unrepresentable variance, the scheduler follows its existing random
/// perturbation fallback exactly.
#[test]
fn extreme_finite_improvements_use_the_gp_fit_fallback() {
    let mut v = view(Direction::Minimize);
    for (n, lr) in [(0_u64, 0.05), (1, 0.10), (2, 0.20)] {
        v.upsert(member(n, 1, 0.0, lr, None));
    }
    for (n, (value, lr, parent)) in [
        (-1e308, 0.04, 0_u64),
        (1e308, 0.08, 1),
        (-1e308, 0.15, 2),
        (1e308, 0.30, 0),
    ]
    .into_iter()
    .enumerate()
    {
        v.upsert(member(3 + n as u64, 2, value, lr, Some(parent)));
    }

    let fitted_path = Pb2::try_new(2)
        .unwrap()
        .on_report(&v, &reporter(9), 2, &[f64::MAX])
        .unwrap();
    let random_path = Pb2::try_new(2)
        .unwrap()
        .with_gp_exploit(false)
        .on_report(&v, &reporter(9), 2, &[f64::MAX])
        .unwrap();
    assert_eq!(
        fitted_path, random_path,
        "an unrepresentable TV-GP fit uses the existing random perturbation"
    );
}

// ----: the opt-in model fixes -------------------------------------------

/// A trial reporting `reports` with a scalar `lr`, optionally forked from
/// `parent`.
fn trajectory(number: u64, reports: &[(u64, f64)], lr: f64, parent: Option<u64>) -> FrozenTrial {
    let mut trial = member(number, 0, 0.0, lr, parent);
    trial.intermediates = reports
        .iter()
        .map(|&(s, v)| Intermediate {
            step: s,
            values: vec![v],
        })
        .collect();
    trial
}

/// Four roots reporting every interval of 2 up to step 6 and three forked
/// children, so both the lineage rows (three) and the segment rows warm the GP.
fn segment_population() -> StudyView {
    let mut v = view(Direction::Maximize);
    for (n, lr, slope) in [
        (0_u64, 0.05, 1.0),
        (1, 0.2, 2.0),
        (2, 0.5, 3.0),
        (3, 0.8, 0.5),
    ] {
        let reports: Vec<(u64, f64)> = [2_u64, 4, 6]
            .iter()
            .map(|&s| (s, slope * s as f64))
            .collect();
        v.upsert(trajectory(n, &reports, lr, None));
    }
    v.upsert(trajectory(4, &[(6, 20.0)], 0.45, Some(2)));
    v.upsert(trajectory(5, &[(6, 9.0)], 0.25, Some(1)));
    v.upsert(trajectory(6, &[(6, 4.0)], 0.7, Some(3)));
    v
}

#[test]
fn d104_settings_off_match_the_default_decision() {
    let v = lineage_population(Direction::Minimize);
    let default = Pb2::try_new(2).unwrap();
    let explicit_off = Pb2::try_new(2)
        .unwrap()
        .with_estimated_noise(false)
        .with_round_time(false)
        .with_segments(false)
        .with_start_fitness(false)
        .with_sibling_diversity(false);
    assert_eq!(default, explicit_off);
    for number in 0..8 {
        assert_eq!(
            default
                .on_report(&v, &reporter(number), 2, &[99.0])
                .unwrap(),
            explicit_off
                .on_report(&v, &reporter(number), 2, &[99.0])
                .unwrap()
        );
    }
}

#[test]
fn d104_settings_are_exposed_and_validated() {
    let pb2 = Pb2::try_new(2).unwrap();
    assert!(!pb2.estimated_noise() && !pb2.round_time() && !pb2.segments());
    assert!(!pb2.start_fitness() && !pb2.sibling_diversity());
    assert_eq!(pb2.trust_region(), None);
    let on = pb2
        .clone()
        .with_estimated_noise(true)
        .with_round_time(true)
        .with_segments(true)
        .with_start_fitness(true)
        .with_sibling_diversity(true)
        .with_trust_region(0.2);
    assert!(on.estimated_noise() && on.round_time() && on.segments());
    assert!(on.start_fitness() && on.sibling_diversity());
    assert_eq!(on.trust_region(), Some(0.2));

    let v = segment_population();
    let error = pb2
        .clone()
        .with_start_fitness(true)
        .on_report(&v, &reporter(9), 6, &[-1.0])
        .unwrap_err();
    assert!(error.to_string().contains("with_segments"), "{error}");
    for radius in [0.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
        let _ = pb2
            .clone()
            .with_trust_region(radius)
            .on_report(&v, &reporter(9), 6, &[-1.0])
            .expect_err(&format!("trust region {radius} must be rejected"));
    }

    pb2.with_trust_region(1.0)
        .on_report(&v, &reporter(9), 6, &[-1.0])
        .unwrap();
}

#[test]
fn segments_read_every_interval_including_roots_and_fork_anchors() {
    let mut v = view(Direction::Maximize);
    v.upsert(trajectory(
        0,
        &[(2, 1.0), (3, 50.0), (4, 3.0), (6, 4.0)],
        0.1,
        None,
    ));
    v.upsert(trajectory(1, &[(6, 5.0), (8, 9.0)], 0.2, Some(0)));
    let axes = super::tunable_axes(v.all().next().unwrap(), &BTreeSet::default());
    let rows = super::collect_segments(&v, &axes, 0, Direction::Maximize, 2, false);
    let got: Vec<(f64, f64, f64)> = rows.iter().map(|o| (o.time, o.y, o.start)).collect();
    // Root: 2→4 and 4→6 (the step-3 report is off the interval grid). Child:
    // anchored on the parent's step-4 report, then 6→8.
    assert_eq!(
        got,
        vec![
            (4.0, 1.0, 1.0),
            (6.0, 0.5, 3.0),
            (6.0, 1.0, 3.0),
            (8.0, 2.0, 5.0)
        ]
    );

    let skipped = super::collect_segments(&v, &axes, 0, Direction::Maximize, 2, true);
    assert_eq!(
        skipped.len(),
        3,
        "a shrink-and-perturb start is not a measured anchor"
    );

    let minimized = super::collect_segments(&v, &axes, 0, Direction::Minimize, 2, false);
    assert_eq!(minimized[0].y, -1.0);
    assert_eq!(minimized[0].start, -1.0);

    let mut long = view(Direction::Maximize);
    let reports: Vec<(u64, f64)> = (1..=600).map(|s| (s, s as f64)).collect();
    long.upsert(trajectory(0, &reports, 0.1, None));
    let capped = super::collect_segments(&long, &axes, 0, Direction::Maximize, 1, false);
    assert_eq!(capped.len(), super::MAX_OBSERVATIONS);
    assert_eq!(capped[0].time, 600.0, "the newest rows are kept");
    assert_eq!(capped.last().unwrap().time, 89.0);
}

/// Parents keep training after a fork, so a parent's latest report can come
/// at or after its child's first. Each child's improvement is measured from
/// its parent's value at the fork (the parent's latest report before the
/// child's first, on the absolute step axis), never dropped or anchored to a
/// post-fork report; a child whose parent stopped at the fork keeps its row.
#[test]
fn lineage_observation_uses_parent_value_at_fork_when_parent_keeps_running() {
    let mut v = view(Direction::Maximize);
    // Parent 0 forks children 1 and 4 at step 2 and keeps running to step 6.
    v.upsert(trajectory(0, &[(2, 1.0), (6, 9.0)], 0.1, None));
    v.upsert(trajectory(1, &[(4, 5.0)], 0.2, Some(0)));
    // Parent 2 stops at its fork step 2; its child 3 reports at step 4.
    v.upsert(trajectory(2, &[(2, 2.0)], 0.3, None));
    v.upsert(trajectory(3, &[(4, 8.0)], 0.4, Some(2)));
    // Child 4 reports past its parent's last report.
    v.upsert(trajectory(4, &[(4, 3.0), (8, 7.0)], 0.5, Some(0)));
    let axes = super::tunable_axes(v.all().next().unwrap(), &BTreeSet::default());
    let rows = super::collect_observations(&v, &axes, 0, Direction::Maximize);
    let got: Vec<(f64, f64, f64)> = rows.iter().map(|o| (o.time, o.y, o.start)).collect();
    // Child 1: (5 - 1) / (4 - 2) from the parent's step-2 value. Child 3:
    // (8 - 2) / (4 - 2), as before. Child 4: (7 - 1) / (8 - 2).
    assert_eq!(got, vec![(4.0, 2.0, 1.0), (4.0, 3.0, 2.0), (8.0, 1.0, 1.0)]);

    let minimized = super::collect_observations(&v, &axes, 0, Direction::Minimize);
    let got: Vec<(f64, f64)> = minimized.iter().map(|o| (o.y, o.start)).collect();
    assert_eq!(got, vec![(-2.0, -1.0), (-3.0, -2.0), (-1.0, -1.0)]);
}

/// The default lineage path fits at most the newest window of improvement
/// rows, the one GP-EI and CARBS use, so a long study's decisions stop
/// growing. Newest is by report step, and among rows at one step the higher
/// trial numbers.
#[test]
fn lineage_observations_keep_the_newest_window() {
    let window = super::MAX_OBSERVATIONS;
    assert_eq!(window, gp::MAX_TRAIN, "GP-EI's window");
    let mut v = view(Direction::Maximize);
    v.upsert(trajectory(0, &[(1, 0.0)], 0.1, None));
    // Children 1..=601 fork from the root: two report at each step from 2 to
    // 301, and child 601 alone at step 302.
    for n in 1..=601_u64 {
        let step = 1 + n.div_ceil(2);
        v.upsert(trajectory(n, &[(step, n as f64)], 0.2, Some(0)));
    }
    let axes = super::tunable_axes(v.all().next().unwrap(), &BTreeSet::default());
    let rows = super::collect_observations(&v, &axes, 0, Direction::Maximize);
    assert_eq!(rows.len(), window, "{} rows fitted", rows.len());
    assert_eq!(rows[0].time, 302.0, "the newest row is kept first");
    // Child 601, then 255 full steps (301 down to 47), then one of the two
    // rows at step 46: child 90's, `(90 - 0) / (46 - 1)`, not child 89's.
    let last = rows.last().unwrap();
    assert_eq!((last.time, last.y), (46.0, 2.0));
}

#[test]
fn each_d104_setting_forks_deterministically_inside_the_space() {
    let v = segment_population();
    let base = Pb2::try_new(2).unwrap();
    let variants = [
        base.clone().with_estimated_noise(true),
        base.clone().with_round_time(true),
        base.clone().with_segments(true),
        base.clone().with_segments(true).with_start_fitness(true),
        base.clone().with_sibling_diversity(true),
        base.clone().with_trust_region(0.2),
        base.with_estimated_noise(true)
            .with_round_time(true)
            .with_segments(true)
            .with_start_fitness(true)
            .with_sibling_diversity(true)
            .with_trust_region(0.2),
    ];
    for pb2 in variants {
        let first = pb2.on_report(&v, &reporter(9), 6, &[-1.0]).unwrap();
        let again = pb2.on_report(&v, &reporter(9), 6, &[-1.0]).unwrap();
        assert_eq!(first, again, "{pb2:?} must be deterministic");
        let Decision::Fork { mutation, .. } = first else {
            panic!("{pb2:?}: the worst reporter must fork, got {first:?}");
        };
        let lr = mutation.get("lr").unwrap().as_f64().unwrap();
        assert!((1e-4..=1.0).contains(&lr), "{pb2:?}: lr {lr} in bounds");
    }
}

#[test]
fn a_trust_region_bounds_the_explore_step() {
    let v = segment_population();
    let lr_dist = Distribution::try_new_with_float(1e-4, 1.0).unwrap();
    for gp in [true, false] {
        let pb2 = Pb2::try_new(2)
            .unwrap()
            .with_gp_exploit(gp)
            .with_trust_region(0.05);
        for number in 0..24 {
            let Decision::Fork { parent, mutation } =
                pb2.on_report(&v, &reporter(number), 6, &[-1.0]).unwrap()
            else {
                panic!("the worst reporter must fork");
            };
            let parent_lr = v
                .all()
                .find(|t| t.id == parent)
                .unwrap()
                .params
                .get("lr")
                .copied()
                .unwrap();
            let from = lr_dist.to_unit(&parent_lr).unwrap();
            let to = lr_dist.to_unit(mutation.get("lr").unwrap()).unwrap();
            assert!(
                (to - from).abs() <= 0.05 + 1e-12,
                "gp={gp}: moved {} in unit space",
                (to - from).abs()
            );
        }
    }
}

/// A population on an integer axis where the donor's two perturbation targets
/// are 40 (already held by a member) and 60.
fn integer_batch() -> (StudyView, Vec<PopulationReport>) {
    integer_batch_seeded(42)
}

/// [`integer_batch`] with the members' seeds counted from `seed`.
fn integer_batch_seeded(seed: u64) -> (StudyView, Vec<PopulationReport>) {
    let mut study = view(Direction::Minimize);
    let reports: Vec<PopulationReport> =
        [(1.0, 50_i64), (2.0, 40), (3.0, 70), (8.0, 10), (9.0, 20)]
            .iter()
            .enumerate()
            .map(|(number, &(value, k))| {
                let mut trial = FrozenTrial::new(
                    TrialId::new(100 + number as u64),
                    TrialNumber::new(number as u64),
                    STUDY,
                    0,
                );
                trial.state = TrialState::Running;
                trial.intermediates = vec![Intermediate {
                    step: 2,
                    values: vec![value],
                }];
                trial.params.insert("k", ParamValue::I64(k));
                trial
                    .distributions
                    .insert("k".into(), Distribution::try_new_with_int(0, 100).unwrap());
                let meta = trial.meta(seed + number as u64);
                study.upsert(trial);
                PopulationReport::new(meta, 2, vec![value])
            })
            .collect();
    (study, reports)
}

#[test]
fn sibling_diversity_steers_away_from_held_configurations() {
    let (study, reports) = integer_batch();
    let pb2 = Pb2::try_new(2)
        .unwrap()
        .with_gp_exploit(false)
        .with_top_fraction(0.2)
        .with_bottom_fraction(0.4);
    let k_of = |decision: &Decision| match decision {
        Decision::Fork { mutation, .. } => mutation.get("k").unwrap().as_i64().unwrap(),
        other => panic!("expected a fork, got {other:?}"),
    };

    let diverse = pb2.clone().with_sibling_diversity(true);
    let batch = diverse.on_population_report(&study, &reports).unwrap();
    let first = k_of(&batch[3].decision);
    assert_eq!(first, 60, "40 is held by a member, so the free target wins");
    let second = k_of(&batch[4].decision);
    assert!(
        second == 40 || second == 60,
        "with both targets taken the best-ranked one is accepted"
    );
    // The single-report path sees the members, not the batch's proposals.
    let single = diverse
        .on_report(&study, &reports[3].trial, 2, &[8.0])
        .unwrap();
    assert_eq!(k_of(&single), 60);

    let plain = pb2.on_population_report(&study, &reports).unwrap();
    let first = k_of(&plain[3].decision);
    let second = k_of(&plain[4].decision);
    assert_ne!(
        second, first,
        "default batch proposals account for earlier proposals"
    );
    for decision in &plain[3..] {
        let k = k_of(&decision.decision);
        assert!(k == 40 || k == 60, "plain perturbation moves ±10, got {k}");
    }
}

/// Without sibling diversity a later proposal in a population batch still
/// avoids the members' configurations and the batch's earlier proposals while
/// a free target remains. The donor (k = 50) perturbs to 40, which a
/// member holds, or 60; whenever the first underperformer took 40, the second
/// must take 60. Proposals are seeded, so 32 seeds are tried, and the case
/// must come up in some of them.
#[test]
fn a_later_batch_proposal_takes_the_target_an_earlier_one_left() {
    let pb2 = Pb2::try_new(2)
        .unwrap()
        .with_gp_exploit(false)
        .with_top_fraction(0.2)
        .with_bottom_fraction(0.4);
    let k_of = |decision: &Decision| match decision {
        Decision::Fork { mutation, .. } => mutation.get("k").unwrap().as_i64().unwrap(),
        other => panic!("expected a fork, got {other:?}"),
    };
    let mut exercised = 0;
    for seed in 0..32 {
        let (study, reports) = integer_batch_seeded(seed);
        let batch = pb2.on_population_report(&study, &reports).unwrap();
        if k_of(&batch[3].decision) == 40 {
            exercised += 1;
            assert_eq!(
                k_of(&batch[4].decision),
                60,
                "seed {seed}: the second proposal repeated 40 while 60 was free"
            );
        }
    }
    assert!(exercised > 0, "no seed had the first proposal take 40");
}

/// A population batch fits the GP once for all its underperformers rather than
/// once each, because every decision of the batch reads the same observations
#[test]
fn a_population_batch_fits_the_gp_once() {
    let mut study = lineage_population(Direction::Minimize);
    let reports: Vec<_> = [90.0, 95.0, 99.0]
        .iter()
        .enumerate()
        .map(|(n, &value)| {
            let mut trial = member(20 + n as u64, 2, value, 0.5 + 0.1 * n as f64, None);
            trial.state = TrialState::Running;
            let meta = trial.meta(42 + n as u64);
            study.upsert(trial);
            PopulationReport::new(meta, 2, vec![value])
        })
        .collect();
    let pb2 = Pb2::try_new(2).unwrap().with_bottom_fraction(0.5);

    super::FITS.with(|fits| fits.set(0));
    let decisions = pb2.on_population_report(&study, &reports).unwrap();

    assert!(
        decisions
            .iter()
            .all(|decision| matches!(decision.decision, Decision::Fork { .. })),
        "{decisions:?}"
    );
    assert_eq!(super::FITS.with(Cell::get), 1);
}
