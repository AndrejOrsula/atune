//! Constraint declaration and storage compatibility regressions.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration assertions use explicit panics"
)]

use atune_core::clock::ManualClock;
use atune_core::pareto::constraint_scope;
use atune_core::storage::{MemStorage, Storage};
use atune_core::study::{Budget, Study, StudyConfig};
use std::sync::Arc;

fn empty_then_nonempty_and_objective_only(storage: &Arc<dyn Storage>, name: &str) {
    let study = Study::builder()
        .storage(Arc::clone(storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(2))
        .create(StudyConfig::new(name))
        .expect("create study");

    let mut ctx = study.ask().expect("ask first trial").expect("trial exists");
    let trial = ctx.meta().id;
    let scope = constraint_scope(study.id(), trial);
    assert_eq!(storage.get_state(scope.clone()).expect("read state"), None);

    ctx.record_constraints(&[])
        .expect("an empty vector is a no-op");
    assert_eq!(
        storage.get_state(scope.clone()).expect("read empty state"),
        None,
        "an empty constraint vector must not create canonical state"
    );

    ctx.record_constraints(&[1.0])
        .expect("a later non-empty vector declares constraints");
    assert!(
        storage
            .get_state(scope)
            .expect("read declared state")
            .is_some(),
        "the later non-empty vector must still be persisted"
    );
    study.tell(ctx, 1.0.into()).expect("finish first trial");
    assert_eq!(
        study.trial_constraints(trial).expect("read constraints"),
        Some(vec![1.0])
    );

    // Empty calls alone retain the ordinary objective-only behavior and write
    // no constraint side state for either trial.
    let objective_only = Study::builder()
        .storage(Arc::clone(storage))
        .clock(Arc::new(ManualClock::new(0)))
        .budget(Budget::trials(2))
        .create(StudyConfig::new(format!("{name}-objective-only")))
        .expect("create objective-only study");
    objective_only
        .optimize(|ctx| {
            ctx.record_constraints(&[])?;
            Ok(if ctx.meta().number.get() == 0 {
                1.0.into()
            } else {
                0.0.into()
            })
        })
        .expect("objective-only run");
    let view = objective_only.view().expect("read objective-only view");
    assert_eq!(
        objective_only
            .best_trial()
            .expect("rank objective-only study")
            .expect("best trial")
            .number
            .get(),
        1,
        "empty constraint calls must preserve plain objective ranking"
    );
    for trial in view.all() {
        assert_eq!(
            objective_only
                .trial_constraints(trial.id)
                .expect("read objective-only constraint state"),
            None,
            "empty calls must not turn an objective-only trial into a declaration"
        );
    }
}

#[test]
fn memory_empty_constraints_are_undeclared_and_later_declaration_works() {
    let storage: Arc<dyn Storage> = Arc::new(MemStorage::new());
    empty_then_nonempty_and_objective_only(&storage, "memory-constraints");
}

#[cfg(feature = "system")]
#[test]
fn journal_empty_constraints_are_undeclared_and_later_declaration_works() {
    let path = std::env::temp_dir().join(format!(
        "atune-empty-constraints-{}-{}.atj",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    let _ = std::fs::remove_file(&path);
    let storage: Arc<dyn Storage> =
        Arc::new(atune_core::storage::JournalStorage::open(&path).expect("open journal"));
    empty_then_nonempty_and_objective_only(&storage, "journal-constraints");
    let _ = std::fs::remove_file(path);
}
