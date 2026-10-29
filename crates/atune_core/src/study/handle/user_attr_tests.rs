use super::Study;
use crate::clock::ManualClock;
use crate::error::Error;
use crate::storage::MemStorage;
use crate::study::StudyConfig;
use std::sync::Arc;

#[test]
fn study_user_attrs_use_the_handle_and_survive_reload() {
    let storage = Arc::new(MemStorage::new());
    let first = Study::builder()
        .storage(Arc::<MemStorage>::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("study-user-attrs"))
        .unwrap();

    assert!(first.user_attrs().unwrap().is_empty());
    first
        .set_user_attr(
            "dataset",
            serde_json::json!({"sha": "abc", "folds": [1, 2]}),
        )
        .unwrap();
    assert_eq!(
        first.user_attrs().unwrap()["dataset"],
        serde_json::json!({"sha": "abc", "folds": [1, 2]})
    );
    assert!(matches!(
        first.set_user_attr("atune:generated", serde_json::json!(true)),
        Err(Error::Conflict(_))
    ));

    let id = first.id();
    drop(first);
    let second = Study::builder()
        .storage(storage)
        .clock(Arc::new(ManualClock::new(0)))
        .load(id)
        .unwrap();
    assert_eq!(
        second.user_attrs().unwrap()["dataset"],
        serde_json::json!({"sha": "abc", "folds": [1, 2]})
    );
}
