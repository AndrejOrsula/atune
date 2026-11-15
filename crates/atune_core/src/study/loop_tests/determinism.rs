//! Determinism: the trial-number-to-assignment map and resumed sampler state replay exactly.

use super::support;
use crate::clock::ManualClock;
use crate::error::Result;
use crate::objective::{Outcome, TrialCtx};
use crate::sampler::Sampler;
#[cfg(feature = "system")]
use crate::space::Scale;
use crate::space::{Assignment, Distribution, ParamValue, SpaceSchema};
use crate::storage::{MemStorage, StateBlob, Storage};
use crate::study::{Budget, Study, StudyConfig, StudyView};
#[cfg(feature = "system")]
use crate::test_support::TempDir;
use crate::trial::{FrozenTrial, TrialMeta};
#[cfg(feature = "system")]
use std::sync::Barrier;
use std::sync::{Arc, Mutex};

// ------------------------------------------------------- the headline promise

/// **The determinism guarantee**: a multithreaded
/// study evaluates exactly the configuration set a single-threaded one does.
/// The assertion is the whole trial-number-to-assignment map, not the best
/// value — a matching optimum could be luck.
#[cfg(feature = "system")]
#[test]
fn parallel_and_sequential_studies_agree_on_every_assignment() {
    let run = |threads: usize| {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(32))
            .parallelism(threads)
            .create(
                StudyConfig::new("rastrigin")
                    .with_seed(20_260_720)
                    .with_space(support::rastrigin_space()),
            )
            .unwrap();
        study.optimize(support::rastrigin).unwrap();
        support::assignments(&study)
    };

    let sequential = run(1);
    let parallel = run(4);

    assert_eq!(sequential.len(), 32, "the trial budget is spent exactly");
    assert_eq!(
        sequential, parallel,
        "trial n must get the same parameters however many workers ran"
    );
    assert!(
        sequential.values().any(|params| *params != sequential[&0]),
        "and the study actually explored, rather than repeating one point"
    );
}

/// The same promise without threads, so that the property is pinned on every
/// target — including `wasm32-unknown-unknown`, where the test above cannot
/// build: two runs of one seed produce the same assignments.
#[test]
fn the_same_seed_replays_the_same_assignments() {
    let run = || {
        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(8))
            .create(
                StudyConfig::new("rastrigin")
                    .with_seed(20_260_720)
                    .with_space(support::rastrigin_space()),
            )
            .unwrap();
        study.optimize(support::rastrigin).unwrap();
        support::assignments(&study)
    };
    let first = run();
    assert_eq!(first.len(), 8);
    assert_eq!(first, run());
}

/// The same promise for a **define-by-run** study whose bounds widen mid-run.
///
/// Regression test for the sharpest determinism hole the early loop had. With no declared
/// space the relative space is
/// [`intersection_space`](crate::sampler::Random) over the *completed* trials,
/// so under `parallelism(4)` it is empty for the first four trials and
/// populated afterwards. Step 4 of the priority chain used to accept the
/// ask-time draw whenever the requested support merely *contained* it — and
/// numeric bound drift is compatible — so from trial 4 on the value depended on
/// whether the inferred space existed yet, i.e. on thread interleaving. The
/// assertion is the whole trial-number-to-assignment map on 4 threads against
/// 1.
#[cfg(feature = "system")]
#[test]
fn a_define_by_run_space_that_widens_is_still_number_deterministic() {
    let run = |threads: usize| {
        // Under parallelism the first `threads` trials are held open together,
        // so their asks provably all happen before any of them completes: that
        // is the window in which the inferred space is empty for one run and
        // populated for another, and therefore the window the bug lived in.
        let barrier = (threads > 1).then(|| Barrier::new(threads));
        let overlapping = u64::try_from(threads).unwrap();

        let study = Study::builder()
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(16))
            .parallelism(threads)
            // No `with_space`: the relative space is inferred from history.
            .create(StudyConfig::new("widening").with_seed(20_260_720))
            .unwrap();
        study
            .optimize(|ctx: &mut TrialCtx<'_>| -> Result<Outcome> {
                let number = ctx.meta().number.get();
                if let Some(barrier) = &barrier
                    && number < overlapping
                {
                    barrier.wait();
                }
                // Trial 0 records `x` over `[-1, 1]`; every later trial asks
                // for `[-10, 10]`. So from trial 1 on the inferred space — when
                // there is one — declares a support that is *compatible with*
                // but not *equal to* the one being asked for.
                let bound = if number == 0 { 1.0 } else { 10.0 };
                let x = ctx.suggest_f64("x", -bound..=bound, Scale::Linear)?;
                Ok(x.into())
            })
            .unwrap();
        support::assignments(&study)
    };

    let sequential = run(1);
    assert_eq!(sequential.len(), 16);
    assert_eq!(
        sequential,
        run(4),
        "a widened define-by-run parameter must not depend on thread interleaving"
    );
    // Repeated, so the equality above cannot be one lucky interleaving.
    assert_eq!(sequential, run(4));
    assert_eq!(sequential, run(8), "the worker count is not an input");
}

// =========================================================================
// Sampler/scheduler STATE PERSISTENCE
//
// The acceptance oracle stateful samplers such as CMA-ES rely on: a study torn
// down and resumed must reproduce, bit for bit, what a never-closed study would
// sample next (`docs/concepts/determinism.md`). Proven with a deliberately
// *stateful* sampler whose next draw is a pure function of internal state that
// cannot be recomputed from the StudyView — over both MemStorage and (behind
// `system`) a JournalStorage reopened from disk, so the journal's
// float-exactness path is exercised through a state blob carrying floats.
// =========================================================================

/// How many trials each half of the resume test runs.
const COUNTER_N: usize = 6;

/// State that cannot be recomputed from history: a step counter and a running
/// sum of objective values, both floats (so the journal round-trip is under
/// test).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
struct CounterState {
    counter: f64,
    running_sum: f64,
}

/// The CMA-ES stand-in: its next draw depends on state advanced at ask time
/// (the counter) and at trial end (the running sum), neither derivable from the
/// [`StudyView`]. If the state seam fails to persist or restore it — or a
/// journal reopen drifts the float sum by even one ULP — the resumed study
/// diverges from the never-closed one and the test catches it.
struct CounterSampler {
    state: Mutex<CounterState>,
    dist: Distribution,
}

impl CounterSampler {
    fn new() -> Self {
        Self {
            state: Mutex::new(CounterState {
                counter: 0.0,
                running_sum: 0.0,
            }),
            dist: support::dist_x(),
        }
    }
}

impl Sampler for CounterSampler {
    fn infer_relative_space(&self, _study: &StudyView) -> Result<SpaceSchema> {
        Ok(support::counter_space())
    }

    fn sample_relative(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        space: &SpaceSchema,
    ) -> Result<Assignment> {
        let mut state = self.state.lock().unwrap();
        // A value derived from BOTH counter and running sum — a wrong (or
        // float-drifted) state produces a different draw.
        let u = (state.counter * 0.013_7 + state.running_sum * 0.031).rem_euclid(1.0);
        let value = self.dist.from_unit(u)?;
        state.counter += 1.0;
        let mut assignment = Assignment::new();
        for spec in space {
            assignment.insert(spec.name(), value);
        }
        Ok(assignment)
    }

    fn sample_independent(
        &self,
        _study: &StudyView,
        _trial: &TrialMeta,
        _name: &str,
        dist: &Distribution,
    ) -> Result<ParamValue> {
        // Never reached: the objective asks for the exact declared distribution,
        // so the ask-time relative draw is replayed (step 4 of the chain).
        dist.from_unit(0.5)
    }

    fn after_trial(&self, _study: &StudyView, trial: &FrozenTrial) -> Result<()> {
        if let Some(value) = trial.single_objective_value() {
            self.state.lock().unwrap().running_sum += value;
        }
        Ok(())
    }

    fn state(&self) -> Result<Option<StateBlob>> {
        let state = *self.state.lock().unwrap();
        Ok(Some(StateBlob::encode("test.counter", 1, &state)?))
    }

    fn restore_state(&self, blob: &StateBlob) -> Result<()> {
        *self.state.lock().unwrap() = blob.decode()?;
        Ok(())
    }

    fn reseed(&self, _seed: u64) {}
}

/// The objective under test: suggest `x` under the exact declared distribution
/// and return it, so the running sum accumulates the drawn values.
fn counter_objective(ctx: &mut TrialCtx<'_>) -> Result<Outcome> {
    let value = ctx.suggest("x", &support::dist_x())?.as_f64().unwrap();
    Ok(value.into())
}

/// Each trial's `x`, in trial-number order.
fn collect_x(study: &Study) -> Vec<f64> {
    study
        .view()
        .unwrap()
        .all()
        .map(|trial| trial.params.get("x").unwrap().as_f64().unwrap())
        .collect()
}

/// A never-closed reference run of `trials` trials in one handle.
fn counter_reference(trials: usize) -> Vec<f64> {
    let study = Study::builder()
        .storage(Arc::new(MemStorage::new()))
        .sampler(Arc::new(CounterSampler::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(u64::try_from(trials).unwrap()))
        .create(
            StudyConfig::new("counter")
                .with_seed(7)
                .with_space(support::counter_space()),
        )
        .unwrap();
    study.optimize(counter_objective).unwrap();
    collect_x(&study)
}

#[test]
fn a_stateful_sampler_resumes_with_identical_state_over_memstorage() {
    let reference = counter_reference(2 * COUNTER_N);

    // One shared backend; two handles with independent (fresh) sampler
    // instances — the resume must carry state through storage, not the object.
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    let id = {
        let study = Study::builder()
            .storage(Arc::clone(&storage))
            .sampler(Arc::new(CounterSampler::new()))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(u64::try_from(COUNTER_N).unwrap()))
            .create(
                StudyConfig::new("counter")
                    .with_seed(7)
                    .with_space(support::counter_space()),
            )
            .unwrap();
        study.optimize(counter_objective).unwrap();
        study.id()
    };
    let study = Study::builder()
        .storage(Arc::clone(&storage))
        .sampler(Arc::new(CounterSampler::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(
            u64::try_from(2 * COUNTER_N).unwrap(),
        ))
        .load(id)
        .unwrap();
    study.optimize(counter_objective).unwrap();
    let resumed = collect_x(&study);

    // The sampler is genuinely stateful: the second half differs from the first,
    // so a broken restore (state reset to zero) would reproduce the *first* half
    // and diverge from the reference — which is exactly what this catches.
    assert_ne!(
        reference[..COUNTER_N],
        reference[COUNTER_N..],
        "the stateful sampler must be non-constant for the test to bite"
    );
    assert_eq!(
        resumed, reference,
        "a resumed study must reproduce the never-closed draws exactly"
    );
}

#[cfg(feature = "system")]
#[test]
fn a_stateful_sampler_resumes_over_a_journal_with_float_exact_state() {
    use crate::storage::JournalStorage;

    let reference = counter_reference(2 * COUNTER_N);

    let dir = TempDir::new("parallel-state");
    let path = dir.join("study.atj");

    // First handle: create + run half, persisting sampler state to the journal,
    // then drop everything so the reopen must read state back from disk.
    let id = {
        let storage: Arc<dyn Storage> = Arc::new(JournalStorage::try_new(&path).unwrap());
        let study = Study::builder()
            .storage(storage)
            .sampler(Arc::new(CounterSampler::new()))
            .clock(Arc::new(ManualClock::new(0)))
            .budget(Budget::new_with_trials(u64::try_from(COUNTER_N).unwrap()))
            .create(
                StudyConfig::new("counter")
                    .with_seed(7)
                    .with_space(support::counter_space()),
            )
            .unwrap();
        study.optimize(counter_objective).unwrap();
        study.id()
    };

    // Reopen from disk (replay): the persisted state — including its float
    // running-sum — must round-trip exactly for the resumed draws to match.
    let storage: Arc<dyn Storage> = Arc::new(JournalStorage::try_new(&path).unwrap());
    let study = Study::builder()
        .storage(storage)
        .sampler(Arc::new(CounterSampler::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::new_with_trials(
            u64::try_from(2 * COUNTER_N).unwrap(),
        ))
        .load(id)
        .unwrap();
    study.optimize(counter_objective).unwrap();
    let resumed = collect_x(&study);

    assert_ne!(
        reference[..COUNTER_N],
        reference[COUNTER_N..],
        "the stateful sampler must be non-constant for the test to bite"
    );
    assert_eq!(
        resumed, reference,
        "state restored from a reopened journal must reproduce the exact draws, floats included"
    );
}
