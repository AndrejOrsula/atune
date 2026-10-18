//! Regression coverage for restoring stateless study components.

use std::sync::Arc;

use atune_core::error::Error;
use atune_core::storage::{MemStorage, Scope, StateBlob, Storage};
use atune_core::study::{Study, StudyConfig};

#[test]
/// A stateless study resumes normally when storage has no seam state.
fn stateless_study_loads_and_resumes_without_saved_seam_state() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .create(StudyConfig::new("stateless-resume"))
        .unwrap();
    let id = study.id();
    drop(study);

    let resumed = Study::builder().storage(storage).load(id).unwrap();
    let trial = resumed.ask().unwrap().expect("a fresh trial");
    resumed.tell(trial, 0.5.into()).unwrap();
}

#[test]
/// Loading rejects state persisted by a sampler no longer selected.
fn stateless_load_rejects_state_from_a_previous_stateful_sampler() {
    let storage = Arc::new(MemStorage::new());
    let study = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .create(StudyConfig::new("sampler-switch"))
        .unwrap();
    let id = study.id();
    storage
        .put_state(
            Scope::Sampler(id),
            StateBlob::new(
                "stateful-sampler",
                1,
                serde_json::json!({ "generation": 3 }),
            ),
        )
        .unwrap();
    drop(study);

    let result = Study::builder().storage(storage).load(id);
    assert!(matches!(result, Err(Error::Incompatible { .. })));
}
