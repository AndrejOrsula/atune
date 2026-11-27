//! Trial-record conformance checks: numbering, the state machine, parameters,
//! intermediate values, and objectives.

use super::support;
#[cfg(doc)]
use crate::error::Error;
use crate::id::TrialId;
use crate::space::{Assignment, Distribution, ParamValue};
use crate::storage::{Cursor, ParamWrite, Storage, SyncPage};
use crate::trial::{Intermediate, TrialState, TrialTemplate};
#[cfg(all(feature = "system", not(target_family = "wasm")))]
use std::thread;

// =========================================================================
// trial numbering
// =========================================================================

/// Trial numbers are contiguous from 0 within a study, and identifiers are
/// unique.
///
/// This is the determinism key: [seeds are derived from the
/// *number*](https://andrejorsula.github.io/atune/latest/concepts/determinism/),
/// so a gap or a duplicate would silently
/// change which configurations a study evaluates.
pub fn check_contiguous_trial_numbers(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_contiguous_trial_numbers";
    const COUNT: u64 = 64;
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "numbering");

    let mut ids = Vec::new();
    for expected in 0..COUNT {
        let record = support::expect_ok(
            CHECK,
            "create_trial must succeed",
            storage.create_trial(study, None),
        );
        support::expect_true(
            CHECK,
            "the n-th trial of a study must have number n - 1",
            record.number.get() == expected,
            &format!("call {expected} returned number {}", record.number.get()),
        );
        support::expect_true(
            CHECK,
            "a freshly created trial starts in TrialState::Waiting",
            record.state == TrialState::Waiting,
            &format!("{:?}", record.state),
        );
        support::expect_true(
            CHECK,
            "create_trial must report the study it created the trial in",
            record.study == study,
            &format!("{}", record.study),
        );
        ids.push(record.id);

        let frozen = support::expect_ok(
            CHECK,
            "get_trial must find a trial that was just created",
            storage.get_trial(record.id),
        );
        support::expect_true(
            CHECK,
            "get_trial must agree with create_trial about identity and ordinal",
            frozen.id == record.id
                && frozen.number == record.number
                && frozen.state == record.state,
            &format!("{frozen:?} vs {record:?}"),
        );
    }

    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    support::expect_true(
        CHECK,
        "trial identifiers must be unique",
        sorted.len() == ids.len(),
        &format!("{} identifiers collapsed to {}", ids.len(), sorted.len()),
    );
}

/// `create_trial` **honours** its [`TrialTemplate`] instead of discarding it.
///
/// Enqueued trials (a user's fixed configuration) and forks (PBT's lineage)
/// both arrive as a template, and a backend that quietly dropped one would
/// evaluate a different configuration than the caller asked for — silently,
/// and only for the callers that use the feature. So: every fixed parameter
/// lands, with exactly the value written; the parent reference round-trips; and
/// the trial is in every other respect a normal fresh trial.
pub fn check_create_trial_honours_the_template(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_create_trial_honours_the_template";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "templates");

    // A first, ordinary trial — both to be a fork parent and to pin that the
    // templated trial gets the *next* number rather than a special one.
    let parent = support::new_trial(CHECK, storage.as_ref(), study);

    let mut fixed = Assignment::new();
    fixed.insert("lr", ParamValue::F64(0.125));
    fixed.insert("layers", ParamValue::I64(7));
    let template = TrialTemplate {
        fixed: fixed.clone(),
        parent: Some(parent),
    };

    let record = support::expect_ok(
        CHECK,
        "create_trial must accept a template",
        storage.create_trial(study, Some(template)),
    );
    support::expect_true(
        CHECK,
        "a templated trial takes the next contiguous number like any other",
        record.number.get() == 1,
        &format!(
            "second trial of the study has number {}",
            record.number.get()
        ),
    );
    support::expect_true(
        CHECK,
        "a templated trial still starts in TrialState::Waiting",
        record.state == TrialState::Waiting,
        &format!("{:?}", record.state),
    );

    let frozen = support::expect_ok(
        CHECK,
        "get_trial must succeed",
        storage.get_trial(record.id),
    );
    for (name, value) in [
        ("lr", ParamValue::F64(0.125)),
        ("layers", ParamValue::I64(7)),
    ] {
        support::expect_true(
            CHECK,
            "every fixed parameter of the template is present, with exactly the value written",
            frozen.params.get(name) == Some(&value),
            &format!(
                "wrote {name} = {value:?}, storage reports {:?}",
                frozen.params.get(name)
            ),
        );
    }
    support::expect_true(
        CHECK,
        "a template contributes no distributions — those are unknown until sampling",
        frozen.distributions.is_empty(),
        &format!("{:?}", frozen.distributions),
    );
    support::expect_true(
        CHECK,
        "TrialTemplate::parent round-trips onto FrozenTrial::parent (PBT lineage)",
        frozen.parent == Some(parent),
        &format!("forked {parent}, storage reports {:?}", frozen.parent),
    );
    support::expect_true(
        CHECK,
        "a templated trial is otherwise fresh: no values, no reports, no error",
        frozen.values.is_none() && frozen.intermediates.is_empty() && frozen.error.is_none(),
        &format!("{frozen:?}"),
    );

    // The template is also visible to a reader that never called `get_trial`.
    let SyncPage { deltas, .. } = support::expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );
    let synced = deltas.iter().find(|delta| delta.trial.id == record.id);
    support::expect_true(
        CHECK,
        "the templated trial's parameters and parent are visible through sync too",
        synced
            .is_some_and(|delta| delta.trial.params == fixed && delta.trial.parent == Some(parent)),
        &format!("{synced:?}"),
    );

    // An empty template and `None` are the same request.
    let plain = support::expect_ok(
        CHECK,
        "an empty template must be accepted",
        storage.create_trial(study, Some(TrialTemplate::default())),
    );
    let plain = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(plain.id));
    support::expect_true(
        CHECK,
        "an empty template fixes nothing and forks nothing",
        plain.params.is_empty() && plain.parent.is_none(),
        &format!("{:?} / {:?}", plain.params, plain.parent),
    );
}

/// Numbering is per study: two studies both start at 0 and never interleave.
pub fn check_trial_numbers_are_per_study(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_trial_numbers_are_per_study";
    let storage = new_storage();
    let a = support::single_objective(CHECK, storage.as_ref(), "a");
    let b = support::single_objective(CHECK, storage.as_ref(), "b");

    let mut in_a = Vec::new();
    let mut in_b = Vec::new();
    for _ in 0..5 {
        in_a.push(
            support::expect_ok(
                CHECK,
                "create_trial in study a",
                storage.create_trial(a, None),
            )
            .number
            .get(),
        );
        in_b.push(
            support::expect_ok(
                CHECK,
                "create_trial in study b",
                storage.create_trial(b, None),
            )
            .number
            .get(),
        );
    }
    support::expect_true(
        CHECK,
        "each study numbers its own trials contiguously from 0",
        in_a == [0, 1, 2, 3, 4] && in_b == [0, 1, 2, 3, 4],
        &format!("study a: {in_a:?}, study b: {in_b:?}"),
    );

    let SyncPage { deltas, .. } =
        support::expect_ok(CHECK, "sync must succeed", storage.sync(a, Cursor::BEGIN));
    support::expect_true(
        CHECK,
        "a study's sync must not leak another study's trials",
        deltas.len() == 5 && deltas.iter().all(|delta| delta.trial.study == a),
        &format!(
            "{} deltas, studies {:?}",
            deltas.len(),
            deltas.iter().map(|d| d.trial.study).collect::<Vec<_>>()
        ),
    );
}

/// Concurrent `create_trial` calls yield every number exactly once: no gaps,
/// no duplicates.
///
/// Compiles to a no-op without threads (see the [module docs](super)).
pub fn check_race_free_trial_numbering(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    {
        use std::sync::{Arc, Barrier};

        const CHECK: &str = "check_race_free_trial_numbering";
        const THREADS: usize = 8;
        const PER_THREAD: usize = 16;

        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = support::single_objective(CHECK, storage.as_ref(), "race");
        let barrier = Arc::new(Barrier::new(THREADS));

        let mut handles = Vec::new();
        for _ in 0..THREADS {
            let storage = Arc::clone(&storage);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                // A barrier, not a sleep: every thread is released at once and
                // the check stays fast and non-flaky.
                barrier.wait();
                let mut mine = Vec::with_capacity(PER_THREAD);
                for _ in 0..PER_THREAD {
                    match storage.create_trial(study, None) {
                        Ok(record) => mine.push(record.number.get()),
                        Err(err) => {
                            panic!("[{CHECK}] concurrent create_trial must not fail: {err:?}")
                        }
                    }
                }
                mine
            }));
        }

        let mut observed: Vec<u64> = Vec::new();
        for handle in handles {
            observed.extend(handle.join().unwrap_or_else(|_| {
                support::fail(
                    CHECK,
                    "a worker creating trials must not panic",
                    "worker thread panicked",
                )
            }));
        }
        observed.sort_unstable();

        let expected: Vec<u64> = (0..(THREADS * PER_THREAD) as u64).collect();
        support::expect_true(
            CHECK,
            "N threads creating M trials each must observe every number in 0..N*M exactly once",
            observed == expected,
            &format!(
                "{} numbers, {} distinct, first mismatch at {:?}",
                observed.len(),
                {
                    let mut d = observed.clone();
                    d.dedup();
                    d.len()
                },
                observed
                    .iter()
                    .zip(expected.iter())
                    .position(|(a, b)| a != b)
            ),
        );
    }
    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    {
        let _ = new_storage;
    }
}

// =========================================================================
// state machine
// =========================================================================

/// The full 6x6 transition matrix agrees with
/// [`TrialState::can_transition_to`], and terminal states admit nothing.
pub fn check_transition_matrix(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_transition_matrix";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "matrix");

    for from in support::ALL_STATES {
        for to in support::ALL_STATES {
            let trial = support::trial_in(CHECK, storage.as_ref(), study, from);
            let got = storage.try_transition(trial, from, to);
            if from.can_transition_to(to) {
                let won = support::expect_ok(
                    CHECK,
                    "a legal transition from the trial's current state must succeed",
                    got,
                );
                support::expect_true(
                    CHECK,
                    "a legal, uncontended transition must return Ok(true)",
                    won,
                    &format!("{from:?} -> {to:?} returned Ok(false)"),
                );
                let now =
                    support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial))
                        .state;
                support::expect_true(
                    CHECK,
                    "after a won transition the trial is in the target state",
                    now == to,
                    &format!("{from:?} -> {to:?} left the trial in {now:?}"),
                );
            } else {
                support::expect_err(
                    CHECK,
                    &format!(
                        "the illegal transition {from:?} -> {to:?} must be rejected, not silently applied"
                    ),
                    got,
                );
                let now =
                    support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial))
                        .state;
                support::expect_true(
                    CHECK,
                    "a rejected transition must leave the trial untouched",
                    now == from,
                    &format!("{from:?} -> {to:?} was rejected but the trial is now {now:?}"),
                );
            }
        }
    }
}

/// Losing a race is `Ok(false)`, never an error — including when the winner
/// has already driven the trial into a terminal state.
pub fn check_lost_transitions_are_ok_false(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_lost_transitions_are_ok_false";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "races");

    let running = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    let lost = support::expect_ok(
        CHECK,
        "a stale `from` must not be an error",
        storage.try_transition(running, TrialState::Waiting, TrialState::Running),
    );
    support::expect_true(
        CHECK,
        "try_transition returns Ok(false) when the trial is not in `from`",
        !lost,
        "a transition from a state the trial is not in returned Ok(true)",
    );

    let complete = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Complete);
    for (from, to) in [
        (TrialState::Running, TrialState::Complete),
        (TrialState::Waiting, TrialState::Failed),
        (TrialState::Running, TrialState::Pruned),
    ] {
        let lost = support::expect_ok(
            CHECK,
            "a race lost against a worker that finished the trial must not be an error",
            storage.try_transition(complete, from, to),
        );
        support::expect_true(
            CHECK,
            "a race lost against a finished trial is Ok(false)",
            !lost,
            &format!("{from:?} -> {to:?} on a Complete trial returned Ok(true)"),
        );
    }

    // The state check comes *before* the legality check: a caller whose `from`
    // is stale has lost a race, whatever it asked for.
    let waiting = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Waiting);
    let lost = support::expect_ok(
        CHECK,
        "a stale `from` is a lost race even when the requested transition could never be legal",
        storage.try_transition(waiting, TrialState::Complete, TrialState::Running),
    );
    support::expect_true(
        CHECK,
        "the current-state check precedes the legality check",
        !lost,
        "expected Ok(false)",
    );
    let now = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(waiting)).state;
    support::expect_true(
        CHECK,
        "a lost race must not modify the trial",
        now == TrialState::Waiting,
        &format!("{now:?}"),
    );
}

/// Under concurrent `try_transition` on the same trial, exactly one caller
/// wins and nobody errors.
///
/// Compiles to a no-op without threads (see the [module docs](super)).
pub fn check_exactly_one_thread_wins_a_transition(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    {
        use std::sync::{Arc, Barrier};

        const CHECK: &str = "check_exactly_one_thread_wins_a_transition";
        const THREADS: usize = 8;
        const ROUNDS: usize = 16;

        let storage: Arc<dyn Storage> = Arc::from(new_storage());
        let study = support::single_objective(CHECK, storage.as_ref(), "one-winner");

        for round in 0..ROUNDS {
            let trial = support::new_trial(CHECK, storage.as_ref(), study);
            let barrier = Arc::new(Barrier::new(THREADS));
            let mut handles = Vec::new();
            for _ in 0..THREADS {
                let storage = Arc::clone(&storage);
                let barrier = Arc::clone(&barrier);
                handles.push(thread::spawn(move || {
                    barrier.wait();
                    storage.try_transition(trial, TrialState::Waiting, TrialState::Running)
                }));
            }

            let mut winners = 0_usize;
            for handle in handles {
                let outcome = handle.join().unwrap_or_else(|_| {
                    support::fail(
                        CHECK,
                        "a contending worker must not panic",
                        "worker thread panicked",
                    )
                });
                match outcome {
                    Ok(true) => winners += 1,
                    Ok(false) => {}
                    Err(err) => support::fail(
                        CHECK,
                        "losing a try_transition race must never be an error",
                        &format!("round {round}: Err({err:?})"),
                    ),
                }
            }
            support::expect_true(
                CHECK,
                "exactly one concurrent try_transition may win",
                winners == 1,
                &format!("round {round}: {winners} of {THREADS} callers won"),
            );
            let now =
                support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial)).state;
            support::expect_true(
                CHECK,
                "the winner's transition is the one that took effect",
                now == TrialState::Running,
                &format!("round {round}: trial is {now:?}"),
            );
        }
    }
    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    {
        let _ = new_storage;
    }
}

/// Finished trials are immutable: every write against `Complete`, `Pruned` or
/// `Failed` is an [`Error::Conflict`], and the record is left alone.
pub fn check_finished_trials_are_immutable(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_finished_trials_are_immutable";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "immutable");

    for state in [TrialState::Complete, TrialState::Pruned, TrialState::Failed] {
        let trial = support::trial_in(CHECK, storage.as_ref(), study, state);
        let before = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));

        support::expect_conflict(
            CHECK,
            &format!("write_params against a {state:?} trial"),
            storage.write_params(trial, &[support::float_param("lr", 0.0, 1.0, 0.5)]),
        );
        support::expect_conflict(
            CHECK,
            &format!("report against a {state:?} trial"),
            storage.report(trial, 1, &[0.5]),
        );
        support::expect_conflict(
            CHECK,
            &format!("set_values against a {state:?} trial"),
            storage.set_values(trial, &[0.5]),
        );
        support::expect_conflict(
            CHECK,
            &format!("heartbeat against a {state:?} trial"),
            storage.heartbeat(trial, 1_234),
        );
        support::expect_conflict(
            CHECK,
            &format!("set_error against a {state:?} trial"),
            storage.set_error(trial, "after the fact"),
        );

        let after = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
        support::expect_true(
            CHECK,
            "a rejected write must not alter a finished trial",
            after == before,
            &format!("{state:?} trial changed from {before:?} to {after:?}"),
        );
    }
}

// =========================================================================
// parameters
// =========================================================================

/// `write_params` is all-or-nothing: a batch containing one rejected entry
/// writes none of them.
pub fn check_write_params_is_atomic(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_write_params_is_atomic";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "atomic");

    let first = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    support::expect_ok(
        CHECK,
        "a well-formed batch must be accepted",
        storage.write_params(
            first,
            &[
                support::float_param("lr", 0.0, 1.0, 0.5),
                support::cat_param("opt", &["adam", "sgd"], 0),
            ],
        ),
    );
    let written = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(first));
    support::expect_true(
        CHECK,
        "an accepted batch writes every entry, with its distribution",
        written.params.len() == 2
            && written.params.get("lr") == Some(&ParamValue::F64(0.5))
            && written.params.get("opt") == Some(&ParamValue::Cat(0))
            && written.distributions.len() == 2,
        &format!("{:?} / {:?}", written.params, written.distributions),
    );

    // "lr" is now recorded study-wide as a float; writing it as a categorical
    // is incompatible, and the *good* entry in front of it must not survive.
    let second = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    let param = support::expect_incompatible(
        CHECK,
        "an incompatible entry rejects the whole batch",
        storage.write_params(
            second,
            &[
                support::float_param("fresh", 0.0, 1.0, 0.25),
                support::cat_param("lr", &["a", "b"], 1),
            ],
        ),
    );
    support::expect_true(
        CHECK,
        "the rejection must name the offending parameter",
        param == "lr",
        &format!("Error::Incompatible named `{param}`"),
    );

    let untouched = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(second));
    support::expect_true(
        CHECK,
        "a rejected batch writes nothing at all — not even the entries before the failure",
        untouched.params.is_empty() && untouched.distributions.is_empty(),
        &format!("{:?} / {:?}", untouched.params, untouched.distributions),
    );
}

/// The compatibility check is study-wide and directional: numeric bound drift
/// is accepted, a changed categorical choice set (or kind, or log flag) is
/// [`Error::Incompatible`].
pub fn check_distribution_compatibility_gate(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_distribution_compatibility_gate";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "compatibility");
    let other = support::single_objective(CHECK, storage.as_ref(), "unrelated");

    let first = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    support::expect_ok(
        CHECK,
        "the first write of a parameter records its distribution",
        storage.write_params(
            first,
            &[
                support::float_param("lr", 0.0, 1.0, 0.5),
                support::cat_param("opt", &["adam", "sgd"], 0),
            ],
        ),
    );

    // ---- accepted: numeric bounds may drive between trials ------------------
    let second = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    support::expect_ok(
        CHECK,
        "numeric bound drift must be accepted (a define-by-run space may widen)",
        storage.write_params(second, &[support::float_param("lr", -10.0, 10.0, -5.0)]),
    );
    let drifted = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(second));
    support::expect_true(
        CHECK,
        "the widened distribution is recorded on the trial that used it",
        drifted.distributions.get("lr")
            == Some(&Distribution::try_new_with_float(-10.0, 10.0).unwrap()),
        &format!("{:?}", drifted.distributions.get("lr")),
    );

    // ---- rejected: choice set, kind, scale ---------------------------------
    let third = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    for (invariant, batch) in [
        (
            "a changed categorical choice set must be rejected",
            vec![support::cat_param("opt", &["adam", "sgd", "rmsprop"], 2)],
        ),
        (
            "a reordered categorical choice set must be rejected (indices would change meaning)",
            vec![support::cat_param("opt", &["sgd", "adam"], 0)],
        ),
        (
            "a changed distribution kind must be rejected",
            vec![ParamWrite {
                name: "lr".to_owned(),
                distribution: Distribution::try_new_with_int(0, 10).unwrap(),
                value: ParamValue::I64(3),
            }],
        ),
        (
            "a flipped log scale must be rejected",
            vec![ParamWrite {
                name: "lr".to_owned(),
                distribution: Distribution::try_new_with_log_float(0.1, 1.0).unwrap(),
                value: ParamValue::F64(0.5),
            }],
        ),
    ] {
        support::expect_incompatible(CHECK, invariant, storage.write_params(third, &batch));
    }
    let untouched = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(third));
    support::expect_true(
        CHECK,
        "a rejected incompatible write leaves the trial empty",
        untouched.params.is_empty(),
        &format!("{:?}", untouched.params),
    );

    // ---- compatibility checks are per study -------------------------------
    let elsewhere = support::trial_in(CHECK, storage.as_ref(), other, TrialState::Running);
    support::expect_ok(
        CHECK,
        "compatibility checks must apply only within one study",
        storage.write_params(elsewhere, &[support::cat_param("opt", &["p", "q", "r"], 2)]),
    );
}

// =========================================================================
// intermediate values and objectives
// =========================================================================

/// Intermediate reports are kept in acceptance order and keyed by step: a
/// repeated step **overwrites** rather than appending a second entry.
pub fn check_intermediate_values_are_ordered_and_keyed_by_step(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    const CHECK: &str = "check_intermediate_values_are_ordered_and_keyed_by_step";
    let entry = |step, values: &[f64]| Intermediate::from((step, values.to_vec()));
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "reports");
    let trial = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);

    for (step, value) in [(10_u64, 0.9_f64), (20, 0.8), (30, 0.7)] {
        support::expect_ok(
            CHECK,
            "report must be accepted on a running trial",
            storage.report(trial, step, &[value]),
        );
    }
    let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "reports are retained in the order they were accepted",
        frozen.intermediates == vec![entry(10, &[0.9]), entry(20, &[0.8]), entry(30, &[0.7])],
        &format!("{:?}", frozen.intermediates),
    );

    // Re-reporting a step overwrites in place: the vector does not grow and
    // the earlier steps do not move.
    support::expect_ok(
        CHECK,
        "re-reporting an existing step must be accepted",
        storage.report(trial, 20, &[0.1]),
    );
    let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a repeated step overwrites its entry instead of duplicating it",
        frozen.intermediates == vec![entry(10, &[0.9]), entry(20, &[0.1]), entry(30, &[0.7])],
        &format!("{:?}", frozen.intermediates),
    );
    support::expect_true(
        CHECK,
        "last intermediate matches the last entry in acceptance order",
        frozen.last_intermediate() == Some(&entry(30, &[0.7])),
        &format!("{:?}", frozen.last_intermediate()),
    );

    // A never-seen step still appends, even when it is numerically earlier:
    // the vector is acceptance-ordered, not step-sorted.
    support::expect_ok(
        CHECK,
        "a new step must be appended",
        storage.report(trial, 5, &[0.6]),
    );
    let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a new step is appended in acceptance order",
        frozen.intermediates.len() == 4 && frozen.intermediates.last() == Some(&entry(5, &[0.6])),
        &format!("{:?}", frozen.intermediates),
    );

    // Multi-objective reports are a slice from day one.
    let multi = support::multi_objective(CHECK, storage.as_ref(), "multi-reports");
    let trial = support::trial_in(CHECK, storage.as_ref(), multi, TrialState::Running);
    support::expect_ok(
        CHECK,
        "a multi-objective report must be accepted",
        storage.report(trial, 1, &[0.5, 1.5]),
    );
    let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "reported values are stored verbatim, however many there are",
        frozen.intermediates == vec![entry(1, &[0.5, 1.5])],
        &format!("{:?}", frozen.intermediates),
    );
}

/// A pruned trial's objective value is its last intermediate value — the rule
/// successive-halving schedulers depend on — end to end through storage.
pub fn check_pruned_trials_adopt_their_last_intermediate(
    new_storage: &dyn Fn() -> Box<dyn Storage>,
) {
    const CHECK: &str = "check_pruned_trials_adopt_their_last_intermediate";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "pruning");

    let trial = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    support::expect_ok(
        CHECK,
        "report must be accepted",
        storage.report(trial, 1, &[0.9]),
    );
    support::expect_ok(
        CHECK,
        "report must be accepted",
        storage.report(trial, 2, &[0.4]),
    );
    let won = support::expect_ok(
        CHECK,
        "Running -> Pruned must be legal",
        storage.try_transition(trial, TrialState::Running, TrialState::Pruned),
    );
    support::expect_true(
        CHECK,
        "Running -> Pruned must win",
        won,
        "returned Ok(false)",
    );

    let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a pruned trial's objective value is its last intermediate value",
        frozen.objective_value() == Some(&[0.4][..]),
        &format!(
            "{:?} (intermediates {:?})",
            frozen.objective_value(),
            frozen.intermediates
        ),
    );

    // An explicitly recorded value wins over the intermediate.
    let trial = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    support::expect_ok(
        CHECK,
        "report must be accepted",
        storage.report(trial, 1, &[0.9]),
    );
    support::expect_ok(
        CHECK,
        "set_values must be accepted on a running trial",
        storage.set_values(trial, &[0.25]),
    );
    support::expect_ok(
        CHECK,
        "Running -> Pruned must be legal",
        storage.try_transition(trial, TrialState::Running, TrialState::Pruned),
    );
    let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a recorded value takes precedence over the last intermediate",
        frozen.objective_value() == Some(&[0.25][..]),
        &format!("{:?}", frozen.objective_value()),
    );

    // And a completed trial reports what was set, durably, before the state
    // moved — which is the order the trait mandates.
    let trial = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    support::expect_ok(
        CHECK,
        "set_values must be accepted",
        storage.set_values(trial, &[1.5]),
    );
    support::expect_ok(
        CHECK,
        "Running -> Complete must be legal",
        storage.try_transition(trial, TrialState::Running, TrialState::Complete),
    );
    let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a completed trial reports the values recorded before it finished",
        frozen.objective_value() == Some(&[1.5][..]),
        &format!("{:?}", frozen.objective_value()),
    );
}

/// `set_values` accepts exactly as many values as the study declares
/// directions.
pub fn check_set_values_matches_the_direction_count(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_set_values_matches_the_direction_count";
    let storage = new_storage();

    let single = support::single_objective(CHECK, storage.as_ref(), "single");
    let trial = support::trial_in(CHECK, storage.as_ref(), single, TrialState::Running);
    support::expect_err(
        CHECK,
        "a single-objective study must reject two values",
        storage.set_values(trial, &[1.0, 2.0]),
    );
    support::expect_err(
        CHECK,
        "a single-objective study must reject an empty value list",
        storage.set_values(trial, &[]),
    );
    support::expect_ok(
        CHECK,
        "a single-objective study accepts one value",
        storage.set_values(trial, &[1.0]),
    );

    let multi = support::multi_objective(CHECK, storage.as_ref(), "multi");
    let trial = support::trial_in(CHECK, storage.as_ref(), multi, TrialState::Running);
    support::expect_err(
        CHECK,
        "a two-objective study must reject one value",
        storage.set_values(trial, &[1.0]),
    );
    support::expect_err(
        CHECK,
        "a two-objective study must reject three values",
        storage.set_values(trial, &[1.0, 2.0, 3.0]),
    );
    support::expect_ok(
        CHECK,
        "a two-objective study accepts two values",
        storage.set_values(trial, &[1.0, 2.0]),
    );
    let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "set_values stores the values verbatim",
        frozen.values == Some(vec![1.0, 2.0]),
        &format!("{:?}", frozen.values),
    );
}

/// A failed trial's **error text survives**: `set_error` records it on an
/// unfinished trial, and it is still there after the trial is failed.
///
/// The model's rule is that failed trials are invisible to samplers but their
/// record, parameters *and error text* survive. Since finished trials are
/// immutable, the only order that can uphold
/// it is *write the message, then transition* — so that is the order this check
/// walks, and it is the one the study loop uses.
pub fn check_error_text_survives_onto_a_failed_trial(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_error_text_survives_onto_a_failed_trial";
    /// A message with awkward content, to pin "verbatim".
    const MESSAGE: &str = "panic in objective: \"x\" ✗ \n\tat step 3";

    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "errors");

    let trial = support::trial_in(CHECK, storage.as_ref(), study, TrialState::Running);
    let fresh = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a trial has no error until one is recorded",
        fresh.error.is_none(),
        &format!("{:?}", fresh.error),
    );

    let SyncPage { cursor: before, .. } = support::expect_ok(
        CHECK,
        "sync must succeed",
        storage.sync(study, Cursor::BEGIN),
    );
    support::expect_ok(
        CHECK,
        "set_error must be accepted on an unfinished trial",
        storage.set_error(trial, MESSAGE),
    );
    let stored = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "set_error stores the message verbatim",
        stored.error.as_deref() == Some(MESSAGE),
        &format!("wrote {MESSAGE:?}, read {:?}", stored.error),
    );

    // The next latest-snapshot sync includes the changed trial and its error.
    let SyncPage { deltas, .. } =
        support::expect_ok(CHECK, "sync must succeed", storage.sync(study, before));
    support::expect_true(
        CHECK,
        "set_error marks the trial changed and its latest snapshot carries the message",
        deltas.len() == 1
            && deltas.first().is_some_and(|delta| {
                delta.trial.id == trial && delta.trial.error.as_deref() == Some(MESSAGE)
            }),
        &format!("{deltas:?}"),
    );

    // A second call replaces rather than appends.
    support::expect_ok(
        CHECK,
        "set_error must be repeatable",
        storage.set_error(trial, "the second attempt also failed"),
    );
    let replaced = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a later set_error replaces the message rather than appending to it",
        replaced.error.as_deref() == Some("the second attempt also failed"),
        &format!("{:?}", replaced.error),
    );

    // …and it survives the transition into the terminal state.
    let won = support::expect_ok(
        CHECK,
        "Running -> Failed must be legal",
        storage.try_transition(trial, TrialState::Running, TrialState::Failed),
    );
    support::expect_true(
        CHECK,
        "Running -> Failed must win",
        won,
        "returned Ok(false)",
    );
    let failed = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a failed trial keeps its error text",
        failed.state == TrialState::Failed
            && failed.error.as_deref() == Some("the second attempt also failed"),
        &format!("{:?} / {:?}", failed.state, failed.error),
    );

    // Immutability applies to this write like to every other.
    for state in [TrialState::Complete, TrialState::Pruned, TrialState::Failed] {
        let finished = support::trial_in(CHECK, storage.as_ref(), study, state);
        support::expect_conflict(
            CHECK,
            &format!("set_error against a {state:?} trial"),
            storage.set_error(finished, "too late"),
        );
    }
    support::expect_not_found(
        CHECK,
        "set_error on an unknown trial",
        storage.set_error(TrialId::new(u64::MAX), "ghost"),
    );
}

/// `heartbeat` stores the caller's timestamp verbatim; storage never reads a
/// clock of its own.
pub fn check_heartbeat_records_the_supplied_timestamp(new_storage: &dyn Fn() -> Box<dyn Storage>) {
    const CHECK: &str = "check_heartbeat_records_the_supplied_timestamp";
    let storage = new_storage();
    let study = support::single_objective(CHECK, storage.as_ref(), "heartbeats");

    let trial = support::new_trial(CHECK, storage.as_ref(), study);
    let fresh = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
    support::expect_true(
        CHECK,
        "a trial has no heartbeat until one is recorded",
        fresh.heartbeat_millis.is_none(),
        &format!("{:?}", fresh.heartbeat_millis),
    );

    for stamp in [0_u64, 1, 1_700_000_000_000, u64::MAX] {
        support::expect_ok(
            CHECK,
            "heartbeat must be accepted on an unfinished trial",
            storage.heartbeat(trial, stamp),
        );
        let frozen = support::expect_ok(CHECK, "get_trial must succeed", storage.get_trial(trial));
        support::expect_true(
            CHECK,
            "heartbeat stores the caller-supplied timestamp verbatim",
            frozen.heartbeat_millis == Some(stamp),
            &format!("wrote {stamp}, read {:?}", frozen.heartbeat_millis),
        );
    }

    // Heartbeats are legal in every non-terminal state.
    for state in [TrialState::Running, TrialState::Paused] {
        let trial = support::trial_in(CHECK, storage.as_ref(), study, state);
        support::expect_ok(
            CHECK,
            &format!("heartbeat must be accepted on a {state:?} trial"),
            storage.heartbeat(trial, 42),
        );
    }
}
