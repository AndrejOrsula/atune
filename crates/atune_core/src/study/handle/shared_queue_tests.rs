use super::Study;
use crate::clock::ManualClock;
use crate::error::Error;
use crate::space::{Assignment, Distribution, ParamValue};
use crate::storage::MemStorage;
use crate::study::StudyConfig;
use crate::trial::TrialTemplate;
use std::sync::Arc;

#[test]
fn a_loaded_handle_shares_the_source_queue_in_fifo_order() {
    let storage: Arc<dyn crate::storage::Storage> = Arc::new(MemStorage::new());
    let source = Study::builder()
        .storage(Arc::clone(&storage))
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("shared-queue"))
        .unwrap();

    for value in [0.125, 0.875] {
        let mut fixed = Assignment::new();
        fixed.insert("x".to_owned(), ParamValue::F64(value));
        source
            .enqueue(TrialTemplate::new_with_fixed_params(fixed))
            .unwrap();
    }

    let loaded = Study::builder()
        .storage(Arc::clone(&storage))
        .share_queue_from(&source)
        .load(source.id())
        .unwrap();
    assert!(
        Arc::ptr_eq(&source.queue, &loaded.queue),
        "compatible loaded handles must share one queue"
    );

    let mut values = Vec::new();
    while let Some(mut ctx) = loaded.ask().unwrap() {
        let value = ctx
            .suggest("x", &Distribution::try_new_with_float(0.0, 1.0).unwrap())
            .unwrap()
            .as_f64()
            .unwrap();
        loaded.tell(ctx, 0.0.into()).unwrap();
        values.push(value);
        if values.len() == 2 {
            break;
        }
    }
    assert_eq!(values, [0.125, 0.875]);
}

#[test]
fn sharing_rejects_create_and_incompatible_load_before_use() {
    let source_storage: Arc<dyn crate::storage::Storage> = Arc::new(MemStorage::new());
    let source = Study::builder()
        .storage(Arc::clone(&source_storage))
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("shared-queue-reject"))
        .unwrap();

    assert!(matches!(
        Study::builder()
            .share_queue_from(&source)
            .create(StudyConfig::new("must-not-create")),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        Study::builder()
            .share_finalization_runtime_from(&source)
            .create(StudyConfig::new("must-not-create-runtime")),
        Err(Error::Conflict(_))
    ));

    let other = Study::builder()
        .storage(Arc::clone(&source_storage))
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("other"))
        .unwrap();
    assert!(matches!(
        Study::builder().share_queue_from(&source).load(other.id()),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        Study::builder()
            .share_finalization_runtime_from(&source)
            .load(other.id()),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        Study::builder()
            .share_queue_from(&source)
            .storage(Arc::new(MemStorage::new()))
            .load(source.id()),
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        Study::builder()
            .share_finalization_runtime_from(&source)
            .storage(Arc::new(MemStorage::new()))
            .load(source.id()),
        Err(Error::Conflict(_))
    ));
}

#[test]
fn poisoned_operation_map_returns_storage_errors_for_begin_read_and_take() {
    let study = Study::builder()
        .storage(Arc::new(MemStorage::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("poisoned-operation-map"))
        .unwrap();

    std::thread::scope(|scope| {
        let poisoned = scope
            .spawn(|| {
                let _guard = study.operations.lock().unwrap();
                panic!("poison the operation map");
            })
            .join();
        assert!(poisoned.is_err());
    });

    let trial = crate::id::TrialId::new(1);
    let error = study
        .begin_trial_operation(trial, crate::telemetry::OperationId::NONE)
        .unwrap_err();
    assert!(matches!(error, Error::Storage(message) if message.contains("operation map")));
    let error = study.trial_operation(trial).unwrap_err();
    assert!(matches!(error, Error::Storage(message) if message.contains("operation map")));
    let error = study.end_trial_operation(trial).unwrap_err();
    assert!(matches!(error, Error::Storage(message) if message.contains("operation map")));
}

#[test]
fn poisoned_growth_cache_returns_a_storage_error() {
    let study = Study::builder()
        .storage(Arc::new(MemStorage::new()))
        .clock(Arc::new(ManualClock::new(0)))
        .create(StudyConfig::new("poisoned-growth-cache"))
        .unwrap();

    std::thread::scope(|scope| {
        let poisoned = scope
            .spawn(|| {
                let _guard = study.growth.lock().unwrap();
                panic!("poison the growth cache");
            })
            .join();
        assert!(poisoned.is_err());
    });

    let view = study.view().unwrap();
    let error = study
        .widened_space(
            &view,
            crate::space::SpaceSchema::new(),
            crate::telemetry::OperationId::NONE,
        )
        .unwrap_err();
    assert!(matches!(error, Error::Storage(message) if message.contains("growth cache")));
}
