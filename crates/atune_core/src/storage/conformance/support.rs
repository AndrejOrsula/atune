//! Shared fixtures and failure reporting for storage conformance checks.

use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::space::{Distribution, ParamValue};
use crate::storage::{ParamWrite, Storage};
use crate::study_data::StudyConfig;
use crate::trial::TrialState;
use core::fmt::Debug;
#[cfg(all(feature = "system", not(target_family = "wasm")))]
use std::panic;
#[cfg(all(feature = "system", not(target_family = "wasm")))]
use std::sync::Barrier;
#[cfg(all(feature = "system", not(target_family = "wasm")))]
use std::thread;

/// Every state, in a fixed order, for exhaustive matrix checks.
pub(super) const ALL_STATES: [TrialState; 6] = [
    TrialState::Waiting,
    TrialState::Running,
    TrialState::Paused,
    TrialState::Complete,
    TrialState::Pruned,
    TrialState::Failed,
];

// =========================================================================
// failure reporting
// =========================================================================

/// Aborts the current check, naming the invariant and what was seen instead.
pub(super) fn fail(check: &str, invariant: &str, observed: &str) -> ! {
    panic!(
        "storage conformance failure\n  check:     {check}\n  invariant: {invariant}\n  observed:  {observed}"
    );
}

pub(super) fn expect_ok<T>(check: &str, invariant: &str, got: Result<T>) -> T {
    match got {
        Ok(value) => value,
        Err(err) => fail(check, invariant, &format!("Err({err:?})")),
    }
}

pub(super) fn expect_not_found<T: Debug>(check: &str, invariant: &str, got: Result<T>) {
    match got {
        Err(Error::NotFound(_)) => {}
        other => fail(
            check,
            invariant,
            &format!("expected Error::NotFound, got {other:?}"),
        ),
    }
}

pub(super) fn expect_conflict<T: Debug>(check: &str, invariant: &str, got: Result<T>) {
    match got {
        Err(Error::Conflict(_)) => {}
        other => fail(
            check,
            invariant,
            &format!("expected Error::Conflict, got {other:?}"),
        ),
    }
}

pub(super) fn expect_incompatible<T: Debug>(
    check: &str,
    invariant: &str,
    got: Result<T>,
) -> String {
    match got {
        Err(Error::Incompatible { param, .. }) => param,
        other => fail(
            check,
            invariant,
            &format!("expected Error::Incompatible, got {other:?}"),
        ),
    }
}

pub(super) fn expect_err<T: Debug>(check: &str, invariant: &str, got: Result<T>) {
    if let Ok(value) = got {
        fail(
            check,
            invariant,
            &format!("expected an error, got Ok({value:?})"),
        );
    }
}

pub(super) fn expect_unsupported<T: Debug>(check: &str, invariant: &str, got: Result<T>) {
    match got {
        Err(Error::Unsupported(_)) => {}
        other => fail(
            check,
            invariant,
            &format!("expected Error::Unsupported, got {other:?}"),
        ),
    }
}

pub(super) fn expect_true(check: &str, invariant: &str, condition: bool, observed: &str) {
    if !condition {
        fail(check, invariant, observed);
    }
}

// =========================================================================
// shared fixtures
// =========================================================================

pub(super) fn single_objective(check: &str, storage: &dyn Storage, name: &str) -> StudyId {
    expect_ok(
        check,
        "create_study must accept a valid configuration",
        storage.create_study(StudyConfig::new(name).with_seed(7)),
    )
}

pub(super) fn multi_objective(check: &str, storage: &dyn Storage, name: &str) -> StudyId {
    let cfg = StudyConfig::new(name)
        .with_directions([Direction::Minimize, Direction::Maximize])
        .expect("two directions are valid");
    expect_ok(
        check,
        "create_study must accept a multi-objective configuration",
        storage.create_study(cfg),
    )
}

pub(super) fn new_trial(check: &str, storage: &dyn Storage, study: StudyId) -> TrialId {
    expect_ok(
        check,
        "create_trial must succeed",
        storage.create_trial(study, None),
    )
    .id
}

/// Creates a trial and walks it into `state` along a legal path.
pub(super) fn trial_in(
    check: &str,
    storage: &dyn Storage,
    study: StudyId,
    state: TrialState,
) -> TrialId {
    let trial = new_trial(check, storage, study);
    let path: &[TrialState] = match state {
        TrialState::Waiting => &[],
        TrialState::Running => &[TrialState::Running],
        TrialState::Paused => &[TrialState::Running, TrialState::Paused],
        TrialState::Complete => &[TrialState::Running, TrialState::Complete],
        TrialState::Pruned => &[TrialState::Running, TrialState::Pruned],
        TrialState::Failed => &[TrialState::Failed],
    };
    let mut current = TrialState::Waiting;
    for next in path {
        advance(check, storage, trial, current, *next);
        current = *next;
    }
    let observed = expect_ok(check, "get_trial must succeed", storage.get_trial(trial)).state;
    expect_true(
        check,
        "a trial driven along a legal path must end in the requested state",
        observed == state,
        &format!("wanted {state:?}, storage reports {observed:?}"),
    );
    trial
}

/// Moves an uncontended trial along one legal transition.
pub(super) fn advance(
    check: &str,
    storage: &dyn Storage,
    trial: TrialId,
    from: TrialState,
    to: TrialState,
) {
    let won = expect_ok(
        check,
        "a legal transition on an uncontended trial must succeed",
        storage.try_transition(trial, from, to),
    );
    expect_true(
        check,
        "a legal transition on an uncontended trial must return Ok(true)",
        won,
        &format!("{from:?} -> {to:?} returned Ok(false)"),
    );
}

pub(super) fn float_param(name: &str, low: f64, high: f64, value: f64) -> ParamWrite {
    ParamWrite {
        name: name.to_owned(),
        distribution: Distribution::try_new_with_float(low, high)
            .expect("valid float distribution"),
        value: ParamValue::F64(value),
    }
}

pub(super) fn cat_param(name: &str, labels: &[&str], index: u32) -> ParamWrite {
    ParamWrite {
        name: name.to_owned(),
        distribution: Distribution::try_new_with_categorical_labels(labels.iter().copied())
            .expect("valid categorical"),
        value: ParamValue::Cat(index),
    }
}

/// True when the concurrent checks have a thread implementation to use.
#[cfg(all(feature = "system", not(target_family = "wasm")))]
pub(super) const THREADED: bool = true;
/// True when the concurrent checks have a thread implementation to use.
#[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
pub(super) const THREADED: bool = false;

/// Opens `count` handles with `open` and runs `work` once on each.
///
/// With threads the calls start together behind a barrier, so the handles
/// genuinely contend; without them (see [`THREADED`]) they run one handle after
/// another, which still proves that each handle sees what the others
/// committed. A worker's panic is re-raised unchanged, so its report still
/// names the violated invariant.
pub(crate) fn on_every_handle<T: Send>(
    open: &dyn Fn() -> Box<dyn Storage>,
    count: usize,
    work: impl Fn(&dyn Storage) -> T + Sync,
) -> Vec<T> {
    let handles: Vec<Box<dyn Storage>> = (0..count).map(|_| open()).collect();
    #[cfg(all(feature = "system", not(target_family = "wasm")))]
    {
        let barrier = Barrier::new(count);
        thread::scope(|scope| {
            let workers: Vec<_> = handles
                .iter()
                .map(|handle| {
                    let (barrier, work) = (&barrier, &work);
                    scope.spawn(move || {
                        barrier.wait();
                        work(handle.as_ref())
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|payload| panic::resume_unwind(payload))
                })
                .collect()
        })
    }
    #[cfg(not(all(feature = "system", not(target_family = "wasm"))))]
    {
        handles.iter().map(|handle| work(handle.as_ref())).collect()
    }
}
