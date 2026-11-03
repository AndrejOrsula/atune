//! DEHB unit tests.
//!
//! The DE *operators* are tested on hand-computed vectors in [`super::de`]; what
//! is tested here is the sampler around them — the schedule, the per-fidelity
//! population flow, the validity of every generated configuration, the state
//! round-trip through the sampler-state seam, single-worker determinism, and the
//! degenerate cases.

#![allow(clippy::float_cmp, reason = "tests compare exact constants")]

use super::sampler::STATE_VERSION;
use super::state::{DehbState, MIN_DONORS, MIN_POP_SIZE, Schedule, ScheduleCursor};
use super::{Dehb, MAX_TOTAL_POP_SIZE};
use super::{sampler, state};
use crate::clock::ManualClock;
use crate::error::Result;
use crate::id::{StudyId, TrialId, TrialNumber};
use crate::objective::{Outcome, TrialCtx};
use crate::sampler::Sampler;
use crate::scheduler::HyperbandPruner;
use crate::space::{Assignment, Distribution, ParamSpec, ParamValue, SpaceSchema};
use crate::storage::{MemStorage, StateBlob, Storage};
use crate::study::{Budget, Direction, Study, StudyConfig};
use crate::trial::{FrozenTrial, TrialMeta, TrialState, TrialTemplate};
use crate::view::StudyView;
use std::sync::Arc;

// ---- helpers ------------------------------------------------------------

/// A two-parameter continuous space — the workhorse for the loop tests.
fn bowl_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new("x", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
        ParamSpec::try_new("y", Distribution::try_new_with_float(-5.0, 5.0).unwrap()).unwrap(),
    ])
    .unwrap()
}

/// A space covering **every** distribution kind, including the awkward ones:
/// log-scaled float, log-scaled int, stepped float, stepped int, categorical and
/// boolean. Used to prove every bred config lands in its declared support.
fn mixed_space() -> SpaceSchema {
    SpaceSchema::try_new([
        ParamSpec::try_new(
            "lr",
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "plain",
            Distribution::try_new_with_float(-2.0, 7.5).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "stepped",
            Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "hidden",
            Distribution::try_new_with_log_int(16, 512).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("epochs", Distribution::try_new_with_int(1, 16).unwrap()).unwrap(),
        ParamSpec::try_new(
            "stepped_int",
            Distribution::try_new_with_stepped_int(0, 100, 7).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new(
            "opt",
            Distribution::try_new_with_categorical_labels(["adam", "sgd", "rmsprop"]).unwrap(),
        )
        .unwrap(),
        ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
    ])
    .unwrap()
}

/// A bare view for direct (loop-free) sampler calls.
fn view(space: Option<SpaceSchema>) -> StudyView {
    StudyView::new(StudyId::new(1), vec![Direction::Minimize], space)
}

/// Trial metadata for trial `n` under study seed `seed`.
fn meta(n: u64, seed: u64) -> TrialMeta {
    TrialMeta::new_with_study_seed(TrialId::new(100 + n), TrialNumber::new(n), seed)
}

/// A finished trial record for trial `n` carrying `params` and `value`.
///
/// The `params` matter: selection verifies that the trial **evaluated the
/// configuration the job bred**, so a record whose parameters are empty (or
/// somebody else's) has its job dropped rather than selected — which is exactly
/// the template-poisoning fix, and exactly what would make a lazy test vacuous.
fn finished(n: u64, params: Assignment, value: f64) -> FrozenTrial {
    let mut trial = FrozenTrial::new(
        TrialId::new(100 + n),
        TrialNumber::new(n),
        StudyId::new(1),
        0,
    );
    trial.state = TrialState::Complete;
    trial.params = params;
    trial.values = Some(vec![value]);
    trial
}

/// Tells trial `n`'s objective value back to the sampler, with the parameters it
/// actually bred — one ordinary ask/tell round.
fn tell(dehb: &Dehb, v: &StudyView, n: u64, params: Assignment, value: f64) {
    dehb.after_trial(v, &finished(n, params, value)).unwrap();
}

/// Samples trial `n` and immediately tells `value` back; returns the assignment.
fn round(
    dehb: &Dehb,
    v: &StudyView,
    space: &SpaceSchema,
    n: u64,
    seed: u64,
    value: f64,
) -> Assignment {
    let assignment = dehb.sample_relative(v, &meta(n, seed), space).unwrap();
    tell(dehb, v, n, assignment.clone(), value);
    assignment
}

// ---- the schedule -------------------------------------------------------

/// The fidelity ladder is the geometric rungs plus the finish line, and it
/// reuses `RungLadder`'s validation.
#[test]
fn the_fidelity_ladder_is_the_rungs_plus_the_finish_line() {
    let dehb = Dehb::try_new(1, 27).unwrap();
    assert_eq!(dehb.fidelities(), [1, 3, 9, 27]);
    assert_eq!(dehb.min_fidelity(), 1);
    assert_eq!(dehb.max_fidelity(), 27);
    assert_eq!(dehb.reduction_factor(), 3);

    // eta = 2 over a shorter range.
    let dehb2 = Dehb::try_new_with_eta(2, 16, 2).unwrap();
    assert_eq!(dehb2.fidelities(), [2, 4, 8, 16]);

    // A nonsense ladder is refused, not clamped — RungLadder's contract.
    let _ = Dehb::try_new(0, 10).expect_err("a fidelity of 0 is nonsense");
    let _ = Dehb::try_new(10, 5).expect_err("max below min");
    let _ = Dehb::try_new_with_eta(1, 10, 1).expect_err("eta 1 never grows");
}

#[test]
fn target_fidelity_returns_a_typed_error_for_poisoned_state() {
    let dehb = Dehb::try_new(1, 9).unwrap();

    std::thread::scope(|scope| {
        let join = scope.spawn(|| {
            let _state = dehb.state.lock().unwrap();
            panic!("poison the DEHB state for this regression test");
        });
        assert!(
            join.join().is_err(),
            "the test worker must panic under lock"
        );
    });

    assert!(matches!(
        dehb.target_fidelity(0),
        Err(crate::error::Error::Sampler(message))
            if message == "dehb state lock was poisoned"
    ));
}

/// The Hyperband bracket schedule: bracket 0 is the full ladder with the most
/// configurations, the last bracket is one config at the top fidelity.
#[test]
fn the_bracket_schedule_is_standard_hyperband() {
    // n_fid = 3, eta = 3.
    let (indices0, ns0) = state::bracket_schedule(3, 3, 0);
    assert_eq!(indices0, [0, 1, 2], "bracket 0 spans the whole ladder");
    // s = 2, n0 = floor(3/3) * 3^2 = 9 -> [9, 3, 1]
    assert_eq!(ns0, [9, 3, 1]);

    let (indices1, ns1) = state::bracket_schedule(3, 3, 1);
    assert_eq!(indices1, [1, 2], "bracket 1 starts one rung up");
    // s = 1, n0 = floor(3/2) * 3 = 3 -> [3, 1]
    assert_eq!(ns1, [3, 1]);

    let (indices2, ns2) = state::bracket_schedule(3, 3, 2);
    assert_eq!(indices2, [2], "the last bracket is the top fidelity only");
    // s = 0, n0 = floor(3/1) * 3^0 = 3 -> [3]: the no-early-stopping bracket
    // runs three configurations straight at the maximum fidelity.
    assert_eq!(ns2, [3]);

    // The cycle repeats.
    assert_eq!(
        state::bracket_schedule(3, 3, 3),
        state::bracket_schedule(3, 3, 0)
    );
}

/// Population sizes are the per-fidelity maximum across a Hyperband cycle, and
/// the **total** across every fidelity is capped so no allocation is unbounded.
#[test]
fn population_sizes_are_the_cycle_maximum_and_the_total_is_capped() {
    // 1..27 at eta = 3 is a FOUR-fidelity ladder: [1, 3, 9, 27].
    let schedule = Schedule::try_new(1, 27, 3).unwrap();
    assert_eq!(schedule.n_fid(), 4);
    // Bracket 0 = [27, 9, 3, 1] over fidelities 0..3; bracket 1 = [9, 3, 1] over
    // 1..3; bracket 2 = [6, 2] over 2..3; bracket 3 = [4] at fidelity 3. Each
    // fidelity's population is its maximum across the cycle — the cap is far
    // above all of them, so a sane ladder is untouched by it.
    assert_eq!(schedule.pop_size(0), 27);
    assert_eq!(schedule.pop_size(1), 9);
    assert_eq!(schedule.pop_size(2), 6);
    assert_eq!(schedule.pop_size(3), 4);

    // The bound that matters is on the WHOLE population: `Schedule` keeps one
    // subpopulation per fidelity, so a per-subpopulation cap would still let the
    // state grow as `n_fid × cap × dim`.
    let total = |s: &Schedule| (0..s.n_fid()).map(|i| s.pop_size(i)).sum::<usize>();
    assert_eq!(total(&schedule), 46);

    // A realistic *wide* RL ladder: 1k → 10M env steps at eta = 3 is ten
    // fidelities. Before the total cap this asked for 4312 individuals.
    let rl = Schedule::try_new(1_000, 10_000_000, 3).unwrap();
    assert_eq!(rl.n_fid(), 10);
    assert!(
        total(&rl) <= MAX_TOTAL_POP_SIZE,
        "a ten-rung RL ladder must stay inside the total cap, got {}",
        total(&rl)
    );
    assert!(
        rl.pop_size(0) >= MIN_POP_SIZE,
        "…and every fidelity must still hold a workable population, got {}",
        rl.pop_size(0)
    );

    // A pathological ladder (eta = 2 up to a huge maximum) must not demand an
    // unbounded population either, and building it does not panic or hang.
    let wide = Schedule::try_new(1, u64::MAX, 2).unwrap();
    assert!(wide.n_fid() > 10, "the ladder really is wide");
    assert!(
        total(&wide) <= MAX_TOTAL_POP_SIZE.max(wide.n_fid() * MIN_POP_SIZE),
        "total population {} exceeds the bound",
        total(&wide)
    );
    for i in 0..wide.n_fid() {
        assert!(
            (1..=state::pop_cap(wide.n_fid())).contains(&wide.pop_size(i)),
            "fidelity {i} population {} is outside [1, {}]",
            wide.pop_size(i),
            state::pop_cap(wide.n_fid())
        );
    }
}

/// The realistic wide RL ladder that motivated the total cap: the persisted state
/// blob stays small enough to re-serialize after every trial.
///
/// `1k → 10M` env steps over eight parameters used to build 4312 individuals and
/// a 679 KiB blob, written to storage after **every** trial end.
#[test]
fn a_wide_rl_ladder_keeps_the_state_blob_small() {
    let space = mixed_space(); // eight parameters, every distribution kind
    let dehb = Dehb::try_new_with_eta(1_000, 10_000_000, 3).unwrap();
    let v = view(Some(space.clone()));
    for n in 0..40_u64 {
        let _ = dehb.sample_relative(&v, &meta(n, 17), &space).unwrap();
    }

    let individuals: usize = {
        let state = dehb.state.lock().unwrap();
        state.subpops.iter().map(|p| p.vectors.len()).sum()
    };
    assert!(
        individuals <= MAX_TOTAL_POP_SIZE,
        "the whole population must be bounded, got {individuals} individuals"
    );

    let blob = dehb.state().unwrap().unwrap();
    let bytes = serde_json::to_string(&blob).unwrap().len();
    assert!(
        bytes < 128 * 1024,
        "the persisted blob must stay small; {individuals} individuals × {} dims = {bytes} bytes",
        space.len()
    );
}

// ---- generated configurations are always valid --------------------------

/// Every bred configuration lies in its declared support, for **every**
/// distribution kind — log, stepped, categorical, boolean included.
///
/// This is the property the unit-space design buys: DE works in `[0, 1]^d` and
/// `from_unit` is what lands it on a legal point of the support.
#[test]
fn every_generated_config_is_inside_its_declared_support() {
    let space = mixed_space();
    let dehb = Dehb::try_new(1, 27).unwrap();
    let v = view(Some(space.clone()));

    for n in 0..120_u64 {
        let m = meta(n, 4242);
        let assignment = dehb.sample_relative(&v, &m, &space).unwrap();
        assert_eq!(
            assignment.len(),
            space.len(),
            "every declared parameter must be bound"
        );
        for spec in &space {
            let value = assignment
                .get(spec.name())
                .unwrap_or_else(|| panic!("`{}` unbound at trial {n}", spec.name()));
            assert!(
                spec.distribution().contains(value),
                "trial {n}: `{}` = {value:?} is outside {:?}",
                spec.name(),
                spec.distribution()
            );
        }
        // Feed a value back so the populations actually evolve (and the DE path,
        // not just the initial population, is exercised).
        tell(
            &dehb,
            &v,
            n,
            assignment,
            f64::from(u32::try_from(n % 17).unwrap()),
        );
    }
}

/// A one-dimensional space is clean: crossover's forced `j_rand` is the single
/// dimension, so the child is always the mutant there.
#[test]
fn a_one_dimensional_space_is_clean() {
    let space = SpaceSchema::try_new([ParamSpec::try_new(
        "x",
        Distribution::try_new_with_float(0.0, 1.0).unwrap(),
    )
    .unwrap()])
    .unwrap();
    let dehb = Dehb::try_new(1, 9).unwrap();
    let v = view(Some(space.clone()));
    for n in 0..40_u64 {
        let assignment = dehb.sample_relative(&v, &meta(n, 5), &space).unwrap();
        let value = assignment.get("x").unwrap();
        assert!(space.distribution("x").unwrap().contains(value));
    }
}

/// A single-fidelity ladder (`min == max`) is **refused**, not accepted as
/// "plain DE".
///
/// It used to be accepted, and a test claimed it degenerated to plain DE — but
/// with one fidelity the sole subpopulation holds one individual which is also
/// always the target, so `donor_pool` empties and all three rand/1 donors are
/// fresh uniform vectors. That is random search wearing a DE hat; the constructor
/// now says so. The measurement that motivated this is asserted below: on the old
/// code every one of 30 breedings had zero real donors.
#[test]
fn a_single_fidelity_ladder_is_refused_not_silently_random_search() {
    let err = Dehb::try_new(5, 5).unwrap_err();
    assert!(
        matches!(err, crate::error::Error::InvalidSpace(_)),
        "a single-budget ladder must be an InvalidSpace error, got {err:?}"
    );
    assert!(
        format!("{err}").contains("min_fidelity"),
        "the message must name what is wrong: {err}"
    );
    let _ = Dehb::try_new_with_eta(5, 5, 2).expect_err("…for every eta");

    // The smallest ladder that IS multi-fidelity still works: two budgets.
    let dehb = Dehb::try_new(5, 15).unwrap();
    assert_eq!(dehb.fidelities(), [5, 15]);
    // And its lower fidelity holds a real population, so rand/1 has genuine
    // donors to draw from once anything has been evaluated.
    let space = bowl_space();
    let v = view(Some(space.clone()));
    for n in 0..8_u64 {
        let assignment = dehb.sample_relative(&v, &meta(n, 1), &space).unwrap();
        for spec in &space {
            assert!(
                spec.distribution()
                    .contains(assignment.get(spec.name()).unwrap())
            );
        }
        tell(
            &dehb,
            &v,
            n,
            assignment,
            f64::from(u32::try_from(n).unwrap()),
        );
    }
    let state = dehb.state.lock().unwrap();
    assert!(
        state.subpops[0].vectors.len() > 1,
        "the entry fidelity holds a real population, not the single individual — which is \
         also always the target — that a one-budget ladder leaves, got {}",
        state.subpops[0].vectors.len()
    );
    assert!(
        state.subpops[0]
            .fitness
            .iter()
            .filter(|f| f.is_some())
            .count()
            >= MIN_DONORS,
        "…and they get evaluated, so a higher rung's donor pool is drawn from real survivors \
         rather than being filled entirely with fresh uniform vectors"
    );
}

/// A tiny population (fewer members than rand/1's three donors) is filled with
/// fresh uniform vectors instead of panicking — the "population under 4" case.
#[test]
fn an_under_filled_population_is_filled_not_a_panic() {
    // The top fidelity's population is size 1, so its donor pool starts empty
    // and must be filled to three before a rand/1 mutation is possible.
    let dehb = Dehb::try_new(1, 3).unwrap(); // fidelities [1, 3]
    let space = bowl_space();
    let v = view(Some(space.clone()));
    {
        let state = dehb.state.lock().unwrap();
        assert!(!state.initialised, "nothing sampled yet");
    }
    for n in 0..25_u64 {
        let assignment = dehb.sample_relative(&v, &meta(n, 9), &space).unwrap();
        assert_eq!(assignment.len(), 2);
        for spec in &space {
            assert!(
                spec.distribution()
                    .contains(assignment.get(spec.name()).unwrap())
            );
        }
    }
    let state = dehb.state.lock().unwrap();
    assert!(state.initialised);
    assert!(
        state.subpops.iter().any(|p| p.vectors.len() < 4),
        "the test needs at least one subpopulation smaller than rand/1's donor count"
    );
}

// ---- the per-fidelity population flow -----------------------------------

/// DE selection replaces a slot exactly when the child is at least as good, and
/// a **non-finite** child (`NaN` or `±∞`) never wins.
#[test]
fn selection_accepts_equals_and_refuses_every_non_finite_loss() {
    assert!(
        sampler::should_replace(None, 1.0),
        "an unevaluated slot always yields"
    );
    assert!(sampler::should_replace(Some(1.0), 0.5), "better wins");
    assert!(
        sampler::should_replace(Some(1.0), 1.0),
        "equal wins — it keeps the population moving across plateaus"
    );
    assert!(!sampler::should_replace(Some(1.0), 1.5), "worse loses");
    assert!(
        !sampler::should_replace(Some(1.0), f64::NAN),
        "a diverged child loses"
    );
    assert!(
        !sampler::should_replace(None, f64::NAN),
        "…even against an empty slot"
    );
    // ±inf is the standard report of a diverged/infeasible configuration, and it
    // cannot be persisted in the JSON state blob (`StateBlob::encode` refuses a
    // non-finite float). It is refused rather than stored.
    assert!(
        !sampler::should_replace(Some(1.0), f64::INFINITY),
        "an infinite loss loses"
    );
    assert!(
        !sampler::should_replace(None, f64::INFINITY),
        "…even against an empty slot"
    );
    assert!(
        !sampler::should_replace(Some(1.0), f64::NEG_INFINITY),
        "and a −inf loss cannot win either, however good it looks"
    );
}

/// The cross-budget flow: a higher fidelity's population is grown from the
/// fidelity below it.
///
/// Drives the sampler through enough jobs to fill the bottom fidelity, then
/// checks that (a) the bottom population really was evaluated, and (b) every
/// individual the higher fidelity holds came from below — either by promotion
/// (an exact copy of a lower survivor) or by DE breeding whose donors were the
/// lower fidelity's survivors.
#[test]
fn a_higher_budget_population_is_grown_from_the_one_below() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 9).unwrap(); // fidelities [1, 3, 9]
    let v = view(Some(space.clone()));

    // Bracket 0 of a 3-fidelity ladder allocates 9 configs at fidelity 0, then 3
    // at fidelity 1, then 1 at fidelity 2. Drive the first 9 jobs (fidelity 0)
    // and tell each a distinct objective so the bottom population is evaluated.
    let mut fidelity_of_trial = Vec::new();
    for n in 0..9_u64 {
        let assignment = dehb.sample_relative(&v, &meta(n, 77), &space).unwrap();
        fidelity_of_trial.push(dehb.target_fidelity(n).unwrap().unwrap());
        // Descending losses, so trial 0 is the worst and trial 8 the best.
        tell(
            &dehb,
            &v,
            n,
            assignment,
            f64::from(u32::try_from(9 - n).unwrap()),
        );
    }
    assert!(
        fidelity_of_trial.iter().all(|&f| f == 1),
        "bracket 0 fills the lowest fidelity first, got {fidelity_of_trial:?}"
    );

    // Snapshot the evaluated bottom population.
    let bottom: Vec<Vec<f64>> = {
        let state = dehb.state.lock().unwrap();
        assert!(
            state.subpops[0].fitness.iter().any(Option::is_some),
            "the bottom population must have been evaluated"
        );
        state
            .evaluated_sorted(0)
            .into_iter()
            .map(|(_, v)| v.to_vec())
            .collect()
    };
    assert_ne!(bottom, [] as [Vec<f64>; 0]);

    // The next jobs step up to fidelity 1 (value 3) — the promotion rung.
    let promoted_vectors: Vec<Vec<f64>> = (9..12_u64)
        .map(|n| {
            let _ = dehb.sample_relative(&v, &meta(n, 77), &space).unwrap();
            let fidelity = dehb.target_fidelity(n).unwrap().unwrap();
            assert_eq!(fidelity, 3, "trial {n} must step up to the second budget");
            let state = dehb.state.lock().unwrap();
            state.trial_jobs[&n].vector.clone()
        })
        .collect();

    // In the first Hyperband cycle a non-entry rung PROMOTES: each config is an
    // exact copy of an evaluated lower-fidelity individual, best first.
    assert_eq!(
        promoted_vectors[0], bottom[0],
        "the first promotion is the best survivor of the budget below"
    );
    for (i, vector) in promoted_vectors.iter().enumerate() {
        assert!(
            bottom.iter().any(|b| b == vector),
            "promotion {i} must be an exact lower-fidelity survivor"
        );
    }
    // Promotions are distinct (the "not already held" rule keeps diversity).
    assert_ne!(promoted_vectors[0], promoted_vectors[1]);
}

/// Once past the first Hyperband cycle, a rung breeds by DE instead of
/// promoting — the child is generally *not* a verbatim copy of a lower survivor.
#[test]
fn later_cycles_breed_instead_of_promoting() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 9).unwrap();
    let v = view(Some(space.clone()));

    // Drive well past the first cycle (bracket 0 = 13 jobs, 1 = 4, 2 = 1) and
    // feed values back so populations are evaluated.
    let mut bred_outside_population = 0_usize;
    for n in 0..90_u64 {
        let assignment = dehb.sample_relative(&v, &meta(n, 31), &space).unwrap();
        let (fidelity_index, vector) = {
            let state = dehb.state.lock().unwrap();
            let job = &state.trial_jobs[&n];
            (job.fidelity, job.vector.clone())
        };
        if fidelity_index > 0 {
            let state = dehb.state.lock().unwrap();
            let held_below = state.subpops[fidelity_index - 1].vectors.contains(&vector);
            if !held_below {
                bred_outside_population += 1;
            }
        }
        tell(
            &dehb,
            &v,
            n,
            assignment,
            f64::from(u32::try_from(n % 13).unwrap()),
        );
    }
    assert!(
        bred_outside_population > 0,
        "after the first cycle, higher budgets must breed novel configs, not just copy"
    );
}

// ---- in-flight promotions ------------------------------------------------

/// Drives bracket 0 of a `[1, 3, 9]` ladder to its promoting rung with exactly
/// one bottom survivor evaluated: trials 0..9 are asked at the bottom fidelity,
/// only trial 0 is told back, and trial 9 — the promoting rung's first job — is
/// asked and left in flight. Returns the survivor trial 9 promoted and the
/// assignment it was given.
fn one_promotion_in_flight(
    dehb: &Dehb,
    v: &StudyView,
    space: &SpaceSchema,
) -> (Vec<f64>, Assignment) {
    let first = dehb.sample_relative(v, &meta(0, 7), space).unwrap();
    tell(dehb, v, 0, first, 1.0);
    for n in 1..9_u64 {
        let _ = dehb.sample_relative(v, &meta(n, 7), space).unwrap();
    }
    let promoted = dehb.sample_relative(v, &meta(9, 7), space).unwrap();
    let state = dehb.state.lock().unwrap();
    let evaluated: Vec<Vec<f64>> = state
        .evaluated_sorted(0)
        .into_iter()
        .map(|(_, vector)| vector.to_vec())
        .collect();
    assert_eq!(
        evaluated.len(),
        1,
        "exactly one bottom survivor is evaluated"
    );
    let job = &state.trial_jobs[&9];
    assert_eq!(job.fidelity, 1, "trial 9 is the promoting rung's first job");
    assert_eq!(job.vector, evaluated[0], "…and it promotes that survivor");
    (job.vector.clone(), promoted)
}

/// The vector trial `n`'s pending job carries.
fn job_vector(dehb: &Dehb, n: u64) -> Vec<f64> {
    dehb.state.lock().unwrap().trial_jobs[&n].vector.clone()
}

/// **An in-flight promotion is never issued twice.** Two asks at a promoting
/// rung before either reports: the promotion queue runs dry after the first and
/// refills from the bottom, whose only survivor is the one the first ask took.
/// Checking only the rung's population (which the first promotion has not
/// entered yet) handed the same vector out again, so the rung evaluated one
/// configuration twice.
#[test]
fn two_asks_at_a_promoting_rung_never_issue_the_same_vector() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 9).unwrap();
    let v = view(Some(space.clone()));
    let (survivor, _) = one_promotion_in_flight(&dehb, &v, &space);

    let _ = dehb.sample_relative(&v, &meta(10, 7), &space).unwrap();
    assert_eq!(
        dehb.target_fidelity(10).unwrap(),
        Some(3),
        "trial 10 asks the same rung"
    );
    assert_ne!(
        job_vector(&dehb, 10),
        survivor,
        "the in-flight promotion must not be issued a second time"
    );
}

/// **The reservation lives exactly as long as the job.** Once the promoted
/// trial finishes without its configuration entering the rung — failed, pruned
/// without a value, diverged, or a template whose evaluated point was not the
/// bred one — the survivor is free to be promoted again; once it does enter the
/// rung, the population itself keeps it out.
#[test]
fn a_promotion_reservation_is_released_when_its_trial_finishes() {
    /// A named way to finish the promoted trial, given its assignment.
    type Finish = (&'static str, fn(Assignment) -> FrozenTrial);
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let finishes: [Finish; 4] = [
        ("failed", |params| {
            let mut trial = finished(9, params, 0.0);
            trial.state = TrialState::Failed;
            trial.values = None;
            trial
        }),
        ("pruned", |params| {
            let mut trial = finished(9, params, 0.0);
            trial.state = TrialState::Pruned;
            trial.values = None;
            trial
        }),
        ("diverged", |params| finished(9, params, f64::NAN)),
        ("template", |_| finished(9, Assignment::new(), 0.0)),
    ];
    for (what, finish) in finishes {
        let dehb = Dehb::try_new(1, 9).unwrap();
        let (survivor, promoted) = one_promotion_in_flight(&dehb, &v, &space);
        let _ = dehb.sample_relative(&v, &meta(10, 7), &space).unwrap();
        assert_ne!(job_vector(&dehb, 10), survivor, "{what}: still reserved");

        dehb.after_trial(&v, &finish(promoted)).unwrap();
        assert!(
            dehb.target_fidelity(9).unwrap().is_none(),
            "{what}: the finished trial's job is consumed"
        );
        let _ = dehb.sample_relative(&v, &meta(11, 7), &space).unwrap();
        assert_eq!(
            job_vector(&dehb, 11),
            survivor,
            "{what}: the released survivor is promotable again"
        );
    }

    // A promotion that wins its slot is held by the rung, which keeps it out.
    let dehb = Dehb::try_new(1, 9).unwrap();
    let (survivor, promoted) = one_promotion_in_flight(&dehb, &v, &space);
    let _ = dehb.sample_relative(&v, &meta(10, 7), &space).unwrap();
    tell(&dehb, &v, 9, promoted, 0.5);
    assert!(
        dehb.state.lock().unwrap().subpops[1]
            .vectors
            .contains(&survivor),
        "the completed promotion entered the rung"
    );
    let _ = dehb.sample_relative(&v, &meta(11, 7), &space).unwrap();
    assert_ne!(job_vector(&dehb, 11), survivor, "held, so not re-issued");
}

/// **An abandoned reservation releases its promotion.** The study loop fails
/// a reservation whose claim broke after sampling without calling
/// `after_trial`, so the sampler only learns of it from the view: the next ask
/// drops the job of a trial the view reports failed — and only that one; a
/// trial still running keeps its reservation.
#[test]
fn a_job_the_view_reports_failed_is_released_at_the_next_ask() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let with_trial_9 = |state: TrialState| {
        let mut view = view(Some(space.clone()));
        let mut trial =
            FrozenTrial::new(TrialId::new(109), TrialNumber::new(9), StudyId::new(1), 0);
        trial.state = state;
        view.upsert(trial);
        view
    };

    let running = Dehb::try_new(1, 9).unwrap();
    let (survivor, _) = one_promotion_in_flight(&running, &v, &space);
    let _ = running
        .sample_relative(&with_trial_9(TrialState::Running), &meta(10, 7), &space)
        .unwrap();
    assert_eq!(
        running.target_fidelity(9).unwrap(),
        Some(3),
        "a running trial keeps its job"
    );
    assert_ne!(job_vector(&running, 10), survivor);

    let abandoned = Dehb::try_new(1, 9).unwrap();
    let (survivor, _) = one_promotion_in_flight(&abandoned, &v, &space);
    let _ = abandoned
        .sample_relative(&with_trial_9(TrialState::Failed), &meta(10, 7), &space)
        .unwrap();
    assert!(
        abandoned.target_fidelity(9).unwrap().is_none(),
        "the abandoned trial's job is released"
    );
    assert_eq!(
        job_vector(&abandoned, 10),
        survivor,
        "…and so is the promotion it reserved"
    );
}

/// **The reservation survives a restore.** It is derived from the persisted
/// pending-job map, so a sampler restored between the two asks refuses the
/// in-flight promotion exactly as the uninterrupted one does.
#[test]
fn a_restore_between_two_asks_keeps_the_promotion_reserved() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let dehb = Dehb::try_new(1, 9).unwrap();
    let (survivor, _) = one_promotion_in_flight(&dehb, &v, &space);
    let blob = dehb.state().unwrap().unwrap();

    let resumed = Dehb::try_new(1, 9).unwrap();
    resumed.restore_state(&blob).unwrap();
    let _ = resumed.sample_relative(&v, &meta(10, 7), &space).unwrap();
    assert_ne!(
        job_vector(&resumed, 10),
        survivor,
        "the restored sampler must not re-issue the in-flight promotion"
    );

    let _ = dehb.sample_relative(&v, &meta(10, 7), &space).unwrap();
    assert_eq!(
        *dehb.state.lock().unwrap(),
        *resumed.state.lock().unwrap(),
        "the restored sampler continues identically"
    );
}

/// A job orphaned by a mid-flight teardown (asked, never told, and the state
/// then restored from an earlier persist) is ignored on the way back in — the
/// populations stay consistent, which is the claim the module docs make about
/// resuming off a trial boundary.
#[test]
fn an_orphaned_job_does_not_corrupt_a_restored_population() {
    let space = bowl_space();
    let v = view(Some(space.clone()));

    let dehb = Dehb::try_new(1, 9).unwrap();
    // Two jobs asked and told: a clean trial boundary, so this is what a
    // persist would have captured.
    for n in 0..2_u64 {
        let _ = round(
            &dehb,
            &v,
            &space,
            n,
            5,
            1.0 + f64::from(u32::try_from(n).unwrap()),
        );
    }
    let boundary_blob = dehb.state().unwrap().unwrap();

    // Now a third job is asked but never told — the teardown window.
    let _ = dehb.sample_relative(&v, &meta(2, 5), &space).unwrap();
    assert!(
        dehb.target_fidelity(2).unwrap().is_some(),
        "an in-flight job exposes its target budget"
    );

    // The resumed handle restores the last *boundary* state, which never knew
    // about job 2. Telling that orphan back must be a clean no-op.
    let resumed = Dehb::try_new(1, 9).unwrap();
    resumed.restore_state(&boundary_blob).unwrap();
    let before = resumed.state.lock().unwrap().clone();
    assert!(
        resumed.target_fidelity(2).unwrap().is_none(),
        "the restored handle has no record of the orphaned job"
    );
    let orphan = finished(2, Assignment::new(), -1e9);
    resumed.after_trial(&v, &orphan).unwrap();
    assert_eq!(
        before,
        *resumed.state.lock().unwrap(),
        "an orphaned job must not be selected into the restored populations"
    );
}

/// Selection is keyed by the *job*, so an unknown trial (one this sampler never
/// bred a config for — an enqueued or forked child) is ignored, not mis-applied.
#[test]
fn an_unknown_trial_leaves_the_populations_untouched() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 9).unwrap();
    let v = view(Some(space.clone()));
    let _ = dehb.sample_relative(&v, &meta(0, 3), &space).unwrap();
    let before = dehb.state.lock().unwrap().clone();

    let stranger = finished(9_999, Assignment::new(), -1e9);
    dehb.after_trial(&v, &stranger).unwrap();

    assert_eq!(
        before,
        *dehb.state.lock().unwrap(),
        "a trial with no DEHB job must not touch the populations"
    );
}

/// **A template trial never enters the population.**
///
/// The study loop calls `sample_relative` for *every* trial, including one built
/// from a [`TrialTemplate`] (enqueued, retried or forked) — so DEHB records a job
/// and breeds a vector that the loop then discards in favour of the template's
/// fixed values. Writing that trial's loss onto the bred vector would store a
/// fitness for a configuration nobody evaluated, and then breed donors from it.
///
/// The reproduction: an enqueued template pinned at the optimum reports a
/// spectacular `0.0`, which must **not** become the bred vector's fitness.
#[test]
fn a_template_trial_is_dropped_instead_of_poisoning_the_population() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 9).unwrap();
    let v = view(Some(space.clone()));

    // Trial 0: an enqueued `TrialTemplate::new_with_fixed_params({x: 0, y: 0})` — the optimum.
    // DEHB still breeds a vector for it (the loop always samples).
    let bred = dehb.sample_relative(&v, &meta(0, 3), &space).unwrap();
    let template = TrialTemplate::new_with_fixed_params(fixed_point(&space, 0.5));
    assert_ne!(
        template.fixed, bred,
        "the template must differ from the bred draw for this test to bite"
    );
    let before = dehb.state.lock().unwrap().clone();

    // …and it reports the optimum's objective, 0.0.
    dehb.after_trial(&v, &finished(0, template.fixed, 0.0))
        .unwrap();

    let after = dehb.state.lock().unwrap().clone();
    assert_eq!(
        after.subpops, before.subpops,
        "a template trial's loss must not land on the bred vector"
    );
    assert!(
        after.trial_jobs.is_empty(),
        "…and its job is still released, not leaked"
    );

    // The control: an ordinary DEHB-bred trial *does* enter the population.
    let assignment = dehb.sample_relative(&v, &meta(1, 3), &space).unwrap();
    let before = dehb.state.lock().unwrap().clone();
    tell(&dehb, &v, 1, assignment, 0.0);
    let after = dehb.state.lock().unwrap().clone();
    assert_ne!(
        after.subpops, before.subpops,
        "a genuine DEHB-bred trial must still be selected on"
    );

    // A *partial* override is caught too: a retry or a fork that pins one
    // parameter and lets the other be bred is not the bred point either.
    let assignment = dehb.sample_relative(&v, &meta(2, 3), &space).unwrap();
    let mut tampered = assignment.clone();
    tampered.insert("x", ParamValue::F64(0.0));
    assert_ne!(tampered, assignment, "the tamper must actually change x");
    let before = dehb.state.lock().unwrap().clone();
    dehb.after_trial(&v, &finished(2, tampered, -1e9)).unwrap();
    let after = dehb.state.lock().unwrap().clone();
    assert_eq!(
        after.subpops, before.subpops,
        "one drifted parameter is enough to drop the job"
    );
    assert!(after.trial_jobs.is_empty(), "…and the job is released");

    // So is a record that lost a declared parameter entirely.
    let assignment = dehb.sample_relative(&v, &meta(3, 3), &space).unwrap();
    let mut missing = Assignment::new();
    missing.insert("x", *assignment.get("x").unwrap());
    let before = dehb.state.lock().unwrap().clone();
    dehb.after_trial(&v, &finished(3, missing, -1e9)).unwrap();
    assert_eq!(
        dehb.state.lock().unwrap().subpops,
        before.subpops,
        "a record missing a declared parameter cannot be the bred point"
    );
}

/// Every declared parameter pinned to the same unit coordinate — the "fixed
/// template" the poisoning test enqueues.
fn fixed_point(space: &SpaceSchema, unit: f64) -> Assignment {
    let mut params = Assignment::new();
    for spec in space {
        params.insert(spec.name(), spec.distribution().from_unit(unit).unwrap());
    }
    params
}

// ---- the sampler seam ---------------------------------------------------

#[test]
fn the_relative_space_is_the_declared_one_and_independent_falls_back_to_uniform() {
    let dehb = Dehb::try_new(1, 9).unwrap();
    let space = bowl_space();

    let declared = view(Some(space.clone()));
    assert_eq!(dehb.infer_relative_space(&declared).unwrap(), space);

    // Define-by-run (no declared space): the relative space is empty, so every
    // parameter routes through the independent uniform fallback.
    let dynamic = view(None);
    assert!(dehb.infer_relative_space(&dynamic).unwrap().is_empty());
    let m = meta(4, 12);
    let dist = Distribution::try_new_with_float(0.0, 1.0).unwrap();
    assert_eq!(
        dehb.sample_independent(&dynamic, &m, "x", &dist).unwrap(),
        crate::sampler::Random::new()
            .draw(m.sampler_seed, "x", &dist)
            .unwrap(),
        "the fallback must be bit-identical to Random's draw"
    );
    // An empty relative space yields an empty assignment rather than an error.
    assert!(
        dehb.sample_relative(&dynamic, &m, &SpaceSchema::new())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn the_de_knobs_are_validated_and_readable() {
    let dehb = Dehb::try_new(1, 9)
        .unwrap()
        .with_mutation_factor(0.7)
        .with_crossover_prob(0.9)
        .with_boundary_fix(super::de::BoundaryFix::Reflect);
    assert_eq!(dehb.mutation_factor(), 0.7);
    assert_eq!(dehb.crossover_prob(), 0.9);

    // Nonsense knobs are repaired rather than propagated into the arithmetic.
    let repaired = Dehb::try_new(1, 9)
        .unwrap()
        .with_mutation_factor(-3.0)
        .with_crossover_prob(4.0);
    assert_eq!(repaired.mutation_factor(), 0.0);
    assert_eq!(repaired.crossover_prob(), 1.0);
    let nan = Dehb::try_new(1, 9)
        .unwrap()
        .with_mutation_factor(f64::NAN)
        .with_crossover_prob(f64::NAN);
    assert_eq!(nan.mutation_factor(), super::DEFAULT_MUTATION_FACTOR);
    assert_eq!(nan.crossover_prob(), super::DEFAULT_CROSSOVER_PROB);
}

/// Multi-objective studies get configurations but no informed selection — DEHB
/// ranks one objective, and it never guesses which. The pending job is still
/// **released**, so a multi-objective study does not leak one per trial.
#[test]
fn a_multi_objective_study_is_never_selected_on_but_still_releases_its_jobs() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 9).unwrap();
    let multi = StudyView::new(
        StudyId::new(1),
        vec![Direction::Minimize, Direction::Maximize],
        Some(space.clone()),
    );

    for n in 0..20_u64 {
        let assignment = dehb.sample_relative(&multi, &meta(n, 3), &space).unwrap();
        let before = dehb.state.lock().unwrap().subpops.clone();
        let mut trial = finished(n, assignment, 1.0);
        trial.values = Some(vec![1.0, 2.0]);
        dehb.after_trial(&multi, &trial).unwrap();
        assert_eq!(
            before,
            dehb.state.lock().unwrap().subpops,
            "a two-objective trial must not be selected on"
        );
    }

    assert!(
        dehb.state.lock().unwrap().trial_jobs.is_empty(),
        "a multi-objective study must not leak a pending job per trial"
    );
}

/// **Failed trials do not leak jobs.** A trial with no single objective value —
/// which is every `Failed` trial — used to return before the job was consumed, so
/// `trial_jobs` grew for the life of the study and the state blob the loop
/// re-serializes after every trial end grew with it.
#[test]
fn failing_trials_do_not_leak_pending_jobs() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 9).unwrap();
    let v = view(Some(space.clone()));

    for n in 0..60_u64 {
        let assignment = dehb.sample_relative(&v, &meta(n, 21), &space).unwrap();
        let mut trial = finished(n, assignment, 0.0);
        trial.state = TrialState::Failed;
        trial.values = None; // what storage records for a failure
        dehb.after_trial(&v, &trial).unwrap();
        assert!(
            dehb.target_fidelity(n).unwrap().is_none(),
            "trial {n} has finished, so it no longer reports a target fidelity"
        );
    }

    let state = dehb.state.lock().unwrap();
    assert!(
        state.trial_jobs.is_empty(),
        "60 failing trials must leave no pending job, got {}",
        state.trial_jobs.len()
    );
    assert!(
        state
            .subpops
            .iter()
            .all(|p| p.fitness.iter().all(Option::is_none)),
        "…and a failure never becomes a fitness"
    );
}

// ---- state: persist, restore, reopen ------------------------------------

/// The state blob is typed, versioned, and carries no non-finite float (which
/// would round-trip as JSON `null` — the `StateBlob` trap).
#[test]
fn the_state_blob_is_typed_versioned_and_json_safe() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 27).unwrap();
    let v = view(Some(space.clone()));
    for n in 0..12_u64 {
        let _ = dehb.sample_relative(&v, &meta(n, 8), &space).unwrap();
    }
    let blob = dehb.state().unwrap().expect("DEHB is stateful");
    assert!(blob.is("dehb", STATE_VERSION));

    // No non-finite number anywhere in the payload: the coordinates are all in
    // [0, 1] and an unevaluated fitness is `null` by being `Option::None`.
    let json = serde_json::to_string(&blob).unwrap();
    assert!(!json.contains("NaN"), "no NaN in the state blob");
    assert!(!json.contains("Infinity"), "no infinity in the state blob");
    // And it survives a full serialize/parse cycle unchanged.
    let back: StateBlob = serde_json::from_str(&json).unwrap();
    assert_eq!(back, blob);
}

/// A blob from another producer (or another version) is refused, not decoded
/// into garbage.
#[test]
fn restoring_a_foreign_blob_is_an_error() {
    let dehb = Dehb::try_new(1, 9).unwrap();
    let foreign = StateBlob::new("cmaes", 1, serde_json::json!({}));
    assert!(matches!(
        dehb.restore_state(&foreign),
        Err(crate::error::Error::Incompatible { .. })
    ));
    let wrong_version = StateBlob::new("dehb", 99, serde_json::json!({}));
    assert!(matches!(
        dehb.restore_state(&wrong_version),
        Err(crate::error::Error::Incompatible { .. })
    ));
    // A v1 blob predates the ladder identity, so it is refused by the version
    // gate rather than adopted with an unknown shape.
    let v1 = StateBlob::new("dehb", 1, serde_json::json!({}));
    assert!(matches!(
        dehb.restore_state(&v1),
        Err(crate::error::Error::Incompatible { .. })
    ));
}

fn initialized_dehb_blob() -> StateBlob {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let dehb = Dehb::try_new(1, 9).unwrap();
    let _ = dehb.sample_relative(&v, &meta(0, 404), &space).unwrap();
    dehb.state().unwrap().unwrap()
}

fn assert_bad_restore_is_atomic(blob: &StateBlob) {
    let live = Dehb::try_new(1, 9).unwrap();
    let valid = initialized_dehb_blob();
    live.restore_state(&valid).unwrap();
    let before = live.state().unwrap().unwrap();
    let error = live.restore_state(blob).unwrap_err();
    assert!(
        matches!(error, crate::error::Error::Sampler(_)),
        "malformed same-ladder state must be a sampler error: {error:?}"
    );
    assert_eq!(live.state().unwrap().unwrap(), before);
}

fn assert_decode_error_is_atomic(blob: &StateBlob) {
    let live = Dehb::try_new(1, 9).unwrap();
    let valid = initialized_dehb_blob();
    live.restore_state(&valid).unwrap();
    let before = live.state().unwrap().unwrap();
    assert!(live.restore_state(blob).is_err());
    assert_eq!(live.state().unwrap().unwrap(), before);
}

#[test]
fn restoring_same_ladder_state_with_empty_subpopulations_is_atomic() {
    let mut bad = initialized_dehb_blob();
    bad.data["subpops"] = serde_json::json!([]);
    assert_bad_restore_is_atomic(&bad);
}

#[test]
fn restoring_same_ladder_state_with_short_parent_counters_is_atomic() {
    let mut bad = initialized_dehb_blob();
    bad.data["parent_counter"] = serde_json::json!([]);
    assert_bad_restore_is_atomic(&bad);
}

#[test]
fn restoring_same_ladder_state_with_invalid_cursor_is_atomic() {
    let mut bad = initialized_dehb_blob();
    bad.data["cursor"]["rung"] = serde_json::json!(usize::MAX);
    bad.data["cursor"]["config"] = serde_json::json!(usize::MAX);
    assert_bad_restore_is_atomic(&bad);
}

#[test]
fn restoring_same_ladder_state_with_exhausted_max_iteration_cursor_is_atomic() {
    let mut bad = initialized_dehb_blob();
    bad.data["cursor"]["iteration"] = serde_json::json!(u64::MAX);
    bad.data["cursor"]["rung"] = serde_json::json!(2);
    bad.data["cursor"]["config"] = serde_json::json!(0);
    assert_bad_restore_is_atomic(&bad);
}

#[test]
fn exhausted_cursor_advance_is_a_typed_error_without_partial_mutation() {
    let space = bowl_space();
    let v = view(Some(space.clone()));
    let dehb = Dehb::try_new(1, 9).unwrap();
    let _ = dehb.sample_relative(&v, &meta(0, 404), &space).unwrap();
    {
        let mut state = dehb.state.lock().unwrap();
        state.cursor = ScheduleCursor {
            iteration: u64::MAX,
            rung: 2,
            config: 0,
        };
    }
    let before = dehb.state.lock().unwrap().clone();
    let result = dehb.sample_relative(&v, &meta(1, 404), &space);
    assert!(matches!(result, Err(crate::error::Error::Sampler(_))));
    assert_eq!(*dehb.state.lock().unwrap(), before);
}

#[test]
fn restoring_same_ladder_state_with_invalid_pending_job_is_atomic() {
    let mut bad = initialized_dehb_blob();
    bad.data["trial_jobs"]["0"] = serde_json::json!({
        "fidelity": 999,
        "slot": 999,
        "vector": []
    });
    assert_bad_restore_is_atomic(&bad);
}

#[test]
fn restoring_same_ladder_state_with_bad_population_values_is_atomic() {
    let mut out_of_range = initialized_dehb_blob();
    out_of_range.data["subpops"][0]["vectors"][0][0] = serde_json::json!(1.01);
    assert_bad_restore_is_atomic(&out_of_range);

    let mut wrong_dimension = initialized_dehb_blob();
    wrong_dimension.data["subpops"][0]["vectors"][0] = serde_json::json!([0.5]);
    assert_bad_restore_is_atomic(&wrong_dimension);

    let mut short_fitness = initialized_dehb_blob();
    short_fitness.data["subpops"][0]["fitness"] = serde_json::json!([]);
    assert_bad_restore_is_atomic(&short_fitness);

    let mut counter_out_of_range = initialized_dehb_blob();
    counter_out_of_range.data["parent_counter"][0] = serde_json::json!(usize::MAX);
    assert_bad_restore_is_atomic(&counter_out_of_range);

    let mut malformed_job_vector = initialized_dehb_blob();
    malformed_job_vector.data["trial_jobs"]["0"]["vector"] = serde_json::json!([0.5]);
    assert_bad_restore_is_atomic(&malformed_job_vector);
}

#[test]
fn restoring_state_with_a_non_number_vector_coordinate_is_atomic() {
    // JSON has no representation for NaN or infinity. A null in an f64 vector
    // is therefore a decode-time rejection and must also leave live state alone.
    let mut malformed = initialized_dehb_blob();
    malformed.data["subpops"][0]["vectors"][0][0] = serde_json::Value::Null;
    assert_decode_error_is_atomic(&malformed);
}

#[test]
fn valid_default_and_live_states_restore_at_schedule_boundaries() {
    let fresh = Dehb::try_new(1, 9).unwrap();
    let fresh_blob = fresh.state().unwrap().unwrap();
    let fresh_resume = Dehb::try_new(1, 9).unwrap();
    fresh_resume.restore_state(&fresh_blob).unwrap();
    assert_eq!(fresh_resume.state().unwrap().unwrap(), fresh_blob);

    let space = bowl_space();
    let v = view(Some(space.clone()));
    let original = Dehb::try_new(1, 9).unwrap();
    for n in 0..36_u64 {
        let value = f64::from(u32::try_from(n).unwrap());
        let _ = round(&original, &v, &space, n, 404, value);
        let blob = original.state().unwrap().unwrap();
        let resumed = Dehb::try_new(1, 9).unwrap();
        resumed
            .restore_state(&blob)
            .unwrap_or_else(|error| panic!("writer state at trial {n} rejected: {error:?}"));
        assert_eq!(resumed.state().unwrap().unwrap(), blob);
    }
}

/// **Restoring into a different fidelity ladder is a clean error, never a panic.**
///
/// Everything shaped `n_fid` — the subpopulations, the parent counters, the
/// promotion queues — belongs to the ladder that saved it. A `Dehb::try_new(1, 9)`
/// state (three fidelities) inside a `Dehb::try_new(1, 27)` sampler (four) used to be
/// accepted and then indexed out of bounds on the *next* ask, inside
/// `sample_relative`. Now the restore itself refuses it, and the sampler that
/// refused it still works.
#[test]
fn restoring_a_state_from_another_ladder_is_an_error_not_a_panic() {
    let space = bowl_space();
    let v = view(Some(space.clone()));

    // A real, populated three-fidelity state.
    let narrow = Dehb::try_new(1, 9).unwrap();
    for n in 0..6_u64 {
        let _ = round(
            &narrow,
            &v,
            &space,
            n,
            404,
            f64::from(u32::try_from(n).unwrap()),
        );
    }
    let blob = narrow.state().unwrap().unwrap();

    // The exact reproduction: resume it into a four-fidelity ladder.
    let wide = Dehb::try_new(1, 27).unwrap();
    let err = wide.restore_state(&blob).unwrap_err();
    assert!(
        matches!(err, crate::error::Error::Sampler(_)),
        "a ladder mismatch must be a typed sampler error, got {err:?}"
    );
    let message = format!("{err}");
    assert!(
        message.contains("different fidelity ladder"),
        "the message must say what is wrong: {message}"
    );

    // And the refusing sampler is still usable — the failed restore left it
    // untouched, so the ask that used to panic simply samples.
    for n in 6..20_u64 {
        let assignment = wide.sample_relative(&v, &meta(n, 404), &space).unwrap();
        assert_eq!(assignment.len(), space.len());
    }

    // The reduction factor is part of the identity too, not just the endpoints.
    let same_ends_other_eta = Dehb::try_new_with_eta(1, 9, 2).unwrap();
    let _ = same_ends_other_eta
        .restore_state(&blob)
        .expect_err("a different eta is a different ladder");

    // A **matched** ladder still restores and continues identically — the
    // rejection must not be a blanket refusal.
    let resumed = Dehb::try_new(1, 9).unwrap();
    resumed.restore_state(&blob).unwrap();
    assert_eq!(
        narrow.sample_relative(&v, &meta(6, 404), &space).unwrap(),
        resumed.sample_relative(&v, &meta(6, 404), &space).unwrap(),
        "a matched-ladder resume continues with the identical next configuration"
    );

    // Belt and braces (the no-panic rule): even a state whose *shape* does not fit
    // the schedule — which `restore_state` no longer lets anyone build, so this
    // stands in for a future format drift — makes the ask path return an error
    // rather than index out of bounds.
    let drifted = Dehb::try_new(1, 27).unwrap();
    let _ = drifted.sample_relative(&v, &meta(0, 404), &space).unwrap();
    {
        let mut state = drifted.state.lock().unwrap();
        state.subpops.clear();
        state.parent_counter.clear();
    }
    let err = drifted
        .sample_relative(&v, &meta(1, 404), &space)
        .unwrap_err();
    assert!(
        format!("{err}").contains("does not fit its schedule"),
        "a state that outgrew its schedule must be a clean error: {err}"
    );
}

/// **A non-finite loss never becomes a fitness**, and the state it leaves behind
/// round-trips through JSON unchanged.
///
/// `±∞` is the standard report of a diverged or infeasible configuration (a
/// blown-up RL run reports exactly that). Stored as `Some(inf)` it would make
/// every later state snapshot fail, since `StateBlob::encode` refuses a
/// non-finite float rather than write the JSON `null` that would read back
/// as `None` and silently turn an *evaluated* individual into an unevaluated one.
/// The assertion is on the **decoded state**, not on a substring of the JSON.
#[test]
fn an_infinite_loss_is_refused_and_the_state_round_trips() {
    let space = bowl_space();
    let dehb = Dehb::try_new(1, 9).unwrap();
    let v = view(Some(space.clone()));

    // A few honest trials first, so there are real fitnesses to preserve.
    for n in 0..4_u64 {
        let _ = round(
            &dehb,
            &v,
            &space,
            n,
            77,
            1.0 + f64::from(u32::try_from(n).unwrap()),
        );
    }
    let before = dehb.state.lock().unwrap().clone();
    assert!(
        before
            .subpops
            .iter()
            .any(|p| p.fitness.iter().any(Option::is_some)),
        "the test needs an evaluated population to preserve"
    );

    // Now four diverged trials: +inf, -inf, and both again through a maximizing
    // study (where the loss is the negation).
    let maximize = StudyView::new(
        StudyId::new(1),
        vec![Direction::Maximize],
        Some(space.clone()),
    );
    for (n, (study, value)) in [
        (&v, f64::INFINITY),
        (&v, f64::NEG_INFINITY),
        (&maximize, f64::INFINITY),
        (&maximize, f64::NEG_INFINITY),
    ]
    .into_iter()
    .enumerate()
    {
        let n = 4 + n as u64;
        let assignment = dehb.sample_relative(study, &meta(n, 77), &space).unwrap();
        dehb.after_trial(study, &finished(n, assignment, value))
            .unwrap();
    }

    let after = dehb.state.lock().unwrap().clone();
    assert_eq!(
        after.subpops, before.subpops,
        "no individual may be replaced by a non-finite loss"
    );
    assert!(
        after.trial_jobs.is_empty(),
        "…and the diverged trials' jobs are still released"
    );
    assert!(
        after
            .subpops
            .iter()
            .flat_map(|p| &p.fitness)
            .all(|f| f.is_none_or(f64::is_finite)),
        "every stored fitness must be finite"
    );

    // The decode → encode round-trip is stable: what storage would write is what
    // it would read back, so no fitness changes meaning across a reopen.
    let blob = dehb.state().unwrap().unwrap();
    let text = serde_json::to_string(&blob).unwrap();
    let parsed: StateBlob = serde_json::from_str(&text).unwrap();
    let decoded: DehbState = parsed.decode().unwrap();
    assert_eq!(decoded, after, "the decoded state is the live state");
    let re_encoded = StateBlob::encode("dehb", STATE_VERSION, &decoded).unwrap();
    assert_eq!(re_encoded, blob, "decode → encode must be a fixed point");
}

/// State round-trip reproduces the **next** configuration exactly.
///
/// Two samplers are driven identically; one then has its state serialized into a
/// fresh instance. Both must breed the same next config, bit for bit — the
/// float-exactness guaranteed by the journal path, exercised through the
/// sampler-state seam.
#[test]
fn a_restored_sampler_breeds_the_identical_next_config() {
    let space = mixed_space();
    let v = view(Some(space.clone()));

    let original = Dehb::try_new(1, 27).unwrap();
    for n in 0..20_u64 {
        let _ = round(
            &original,
            &v,
            &space,
            n,
            4242,
            f64::from(u32::try_from(n % 7).unwrap()).mul_add(0.517_3, -1.25),
        );
    }

    // Persist and restore into a *fresh* instance — state must travel as data.
    let blob = original.state().unwrap().unwrap();
    // Round-trip through JSON text, exactly as storage does.
    let text = serde_json::to_string(&blob).unwrap();
    let parsed: StateBlob = serde_json::from_str(&text).unwrap();
    let resumed = Dehb::try_new(1, 27).unwrap();
    resumed.restore_state(&parsed).unwrap();

    let next_original = original
        .sample_relative(&v, &meta(20, 4242), &space)
        .unwrap();
    let next_resumed = resumed
        .sample_relative(&v, &meta(20, 4242), &space)
        .unwrap();
    assert_eq!(
        next_original, next_resumed,
        "a restored DEHB must continue with the identical next configuration"
    );

    // And the whole populations agree bit for bit.
    assert_eq!(
        *original.state.lock().unwrap(),
        *resumed.state.lock().unwrap()
    );
}

// ---- through the real study loop ----------------------------------------

/// A minimizing bowl, reported at the ladder's rung steps so a paired
/// Hyperband scheduler has decision points.
fn bowl(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let x = ctx
        .suggest("x", &Distribution::try_new_with_float(-5.0, 5.0)?)?
        .as_f64()
        .unwrap();
    let y = ctx
        .suggest("y", &Distribution::try_new_with_float(-5.0, 5.0)?)?
        .as_f64()
        .unwrap();
    let value = x.mul_add(x, y * y);
    for step in [1_u64, 3, 9] {
        ctx.report(step, &[value])?;
    }
    Ok(value.into())
}

/// Every trial's `(x, y)` in trial-number order.
fn collect_xy(study: &Study) -> Vec<(f64, f64)> {
    study
        .view()
        .unwrap()
        .all()
        .map(|trial| {
            (
                trial.params.get("x").and_then(ParamValue::as_f64).unwrap(),
                trial.params.get("y").and_then(ParamValue::as_f64).unwrap(),
            )
        })
        .collect()
}

/// Builds a DEHB study over `storage` with the given budget.
fn dehb_study(storage: Arc<dyn Storage>, trials: u64) -> Study {
    Study::builder()
        .storage(storage)
        .sampler(Arc::new(Dehb::try_new(1, 27).unwrap()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(trials))
        .create(
            StudyConfig::new("dehb")
                .with_seed(2026)
                .with_space(bowl_space()),
        )
        .unwrap()
}

/// **Selection survives the loop's suggest-priority chain.**
///
/// A *single-valued* declared parameter is assigned by the loop with
/// `sole_value(dist)` rather than with the sampler's draw (priority step 3), and
/// a define-by-run `suggest` of the *identical* distribution reuses the relative
/// draw. Selection re-derives the evaluated point from the record, so if either
/// path disagreed with `from_unit` by so much as one ULP, DEHB would drop every
/// job and silently stop learning. Driven through the **real loop**, on a space
/// that pins two of its four parameters.
#[test]
fn a_single_valued_parameter_does_not_silently_stop_selection() {
    let pinned_int = Distribution::try_new_with_int(3, 3).unwrap();
    let pinned_cat = Distribution::try_new_with_categorical_labels(["adam"]).unwrap();
    let x = Distribution::try_new_with_float(-5.0, 5.0).unwrap();
    let steps = Distribution::try_new_with_log_int(16, 512).unwrap();
    let space = SpaceSchema::try_new([
        ParamSpec::try_new("pinned", pinned_int.clone()).unwrap(),
        ParamSpec::try_new("only", pinned_cat.clone()).unwrap(),
        ParamSpec::try_new("x", x.clone()).unwrap(),
        ParamSpec::try_new("hidden", steps.clone()).unwrap(),
    ])
    .unwrap();

    let dehb = Arc::new(Dehb::try_new(1, 27).unwrap());
    let study = Study::builder()
        .storage(Arc::new(MemStorage::new()))
        .sampler(Arc::clone(&dehb) as Arc<dyn Sampler>)
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(24))
        .create(
            StudyConfig::new("dehb-pinned")
                .with_seed(7)
                .with_space(space),
        )
        .unwrap();
    study
        .optimize(move |ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
            let value = ctx.suggest("x", &x)?.as_f64().unwrap();
            let _ = ctx.suggest("pinned", &pinned_int)?;
            let _ = ctx.suggest("only", &pinned_cat)?;
            let _ = ctx.suggest("hidden", &steps)?;
            Ok((value * value).into())
        })
        .unwrap();

    let state = dehb.state.lock().unwrap();
    let evaluated = state
        .subpops
        .iter()
        .flat_map(|p| &p.fitness)
        .filter(|f| f.is_some())
        .count();
    assert!(
        evaluated >= 12,
        "a space with pinned parameters must still feed DE selection; only {evaluated} of 24 \
         trials landed a fitness"
    );
    assert!(
        state.trial_jobs.is_empty(),
        "…and every job was released at trial end"
    );
}

/// End to end through the real loop: DEHB drives a study, every recorded
/// parameter is in support, and the run is reproducible single-worker.
#[test]
fn dehb_runs_through_the_loop_and_is_deterministic_single_worker() {
    let first = {
        let study = dehb_study(Arc::new(MemStorage::new()), 24);
        study.optimize(bowl).unwrap();
        // Every recorded value is in its declared support.
        let space = bowl_space();
        for trial in study.view().unwrap().all() {
            for spec in &space {
                let value = trial.params.get(spec.name()).unwrap();
                assert!(spec.distribution().contains(value));
            }
        }
        collect_xy(&study)
    };
    let second = {
        let study = dehb_study(Arc::new(MemStorage::new()), 24);
        study.optimize(bowl).unwrap();
        collect_xy(&study)
    };
    assert_eq!(first.len(), 24);
    assert_eq!(
        first, second,
        "single-worker DEHB with a fixed seed is reproducible"
    );
    // The sampler is genuinely evolving: not every trial is the same point.
    assert!(
        first.iter().any(|p| *p != first[0]),
        "DEHB must not collapse to one configuration"
    );
}

/// The reopen oracle (the study loop's stateful-sampler test, applied to a real
/// stateful sampler): a study torn down half-way and resumed through storage —
/// with a **fresh** `Dehb` instance, so the state can only travel through the
/// sampler-state seam — reproduces exactly what a never-closed study would have sampled.
#[test]
fn a_reopened_dehb_study_continues_identically() {
    const HALF: usize = 12;

    // The never-closed reference.
    let reference = {
        let study = dehb_study(Arc::new(MemStorage::new()), 2 * HALF as u64);
        study.optimize(bowl).unwrap();
        collect_xy(&study)
    };
    assert_eq!(reference.len(), 2 * HALF);

    // One shared backend, two handles, two independent sampler instances.
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let id = {
        let study = dehb_study(Arc::clone(&storage), HALF as u64);
        study.optimize(bowl).unwrap();
        study.id()
    };
    let resumed_study = Study::builder()
        .storage(Arc::clone(&storage))
        .sampler(Arc::new(Dehb::try_new(1, 27).unwrap()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(2 * HALF as u64))
        .load(id)
        .unwrap();
    resumed_study.optimize(bowl).unwrap();
    let resumed = collect_xy(&resumed_study);

    // The test only bites if DEHB's state really changes what it samples: the
    // second half must differ from the first, so a lost restore would show up.
    assert_ne!(
        reference[..HALF],
        reference[HALF..],
        "the stateful sampler must be non-constant for the test to bite"
    );
    assert_eq!(
        resumed, reference,
        "a resumed DEHB study must reproduce the never-closed configurations exactly"
    );
}

/// DEHB paired with the Hyperband scheduler over the same ladder — the intended
/// deployment. The pairing runs cleanly and the multi-fidelity gating fires.
#[test]
fn dehb_pairs_with_the_hyperband_scheduler() {
    let study = Study::builder()
        .storage(Arc::new(MemStorage::new()))
        .sampler(Arc::new(Dehb::try_new(1, 27).unwrap()))
        .scheduler(Arc::new(HyperbandPruner::try_new(1, 27, 3).unwrap()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(40))
        .create(
            StudyConfig::new("dehb-hyperband")
                .with_seed(11)
                .with_space(bowl_space()),
        )
        .unwrap();
    study.optimize(bowl).unwrap();

    let view = study.view().unwrap();
    let states: Vec<TrialState> = view.all().map(|t| t.state).collect();
    assert_eq!(states.len(), 40);
    assert!(
        states
            .iter()
            .all(|s| matches!(s, TrialState::Complete | TrialState::Pruned)),
        "every trial ends cleanly under the pairing, got {states:?}"
    );
    assert!(
        states.contains(&TrialState::Pruned),
        "the paired Hyperband scheduler must gate at least one trial"
    );
    // A pruned trial still fed DE selection with its adopted last intermediate,
    // so the best value found is finite and real.
    let best = study.best_trial().unwrap().unwrap();
    assert!(best.single_objective_value().unwrap().is_finite());
}
