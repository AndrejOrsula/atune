//! The template-queue guard: a failed ask never consumes an enqueued configuration.

use super::support;
use super::support::{
    FAULT_CREATE_TRIAL, FAULT_INFER_SPACE, FAULT_LOST_RACE, FAULT_NONE, FAULT_SAMPLE_RELATIVE,
    FAULT_WRITE_PARAMS, FaultySampler, FaultyStorage,
};
use crate::clock::ManualClock;
use crate::space::{Assignment, ParamValue, Scale};
use crate::study::{Study, StudyConfig};
use crate::trial::TrialTemplate;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

// ------------------------------------------------- the template-queue guard

/// A failed [`ask`](Study::ask) must not consume the template it took.
///
/// Regression test. `ask` popped the queue *before* creating the trial and
/// every later failure path returned without putting it back, so a user's
/// explicitly enqueued configuration was destroyed by a lost race, a backend
/// fault or an exhausted sampler — silently, and forever. Each reachable
/// failure stage is forced here in turn, and each time the very next successful
/// `ask` must still evaluate the enqueued configuration.
#[test]
fn a_failed_ask_returns_its_template_to_the_queue() {
    for (fault, stage) in [
        (FAULT_CREATE_TRIAL, "create_trial"),
        (FAULT_WRITE_PARAMS, "write_params"),
        (FAULT_LOST_RACE, "try_transition"),
        (FAULT_INFER_SPACE, "infer_relative_space"),
        (FAULT_SAMPLE_RELATIVE, "sample_relative"),
    ] {
        let switch = Arc::new(AtomicU8::new(FAULT_NONE));
        let study = Study::builder()
            .storage(Arc::new(FaultyStorage::new(&switch)))
            .sampler(Arc::new(FaultySampler::new(&switch)))
            .clock(Arc::new(ManualClock::new(0)))
            .create(
                StudyConfig::new("guarded")
                    .with_seed(89)
                    .with_space(support::one_param_space()),
            )
            .unwrap();

        let mut fixed = Assignment::new();
        fixed.insert("x", ParamValue::F64(0.125));
        study
            .enqueue(TrialTemplate::new_with_fixed_params(fixed))
            .unwrap();

        switch.store(fault, Ordering::SeqCst);
        let err = study
            .ask()
            .expect_err("the injected fault must surface")
            .to_string();
        assert!(!err.is_empty(), "{stage}");

        switch.store(FAULT_NONE, Ordering::SeqCst);
        let mut ctx = study
            .ask()
            .unwrap()
            .expect("the budget is unbounded, so a trial is always available");
        assert_eq!(
            ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap(),
            0.125,
            "{stage}: the enqueued configuration was lost by the failed ask"
        );
        study.tell(ctx, 0.125.into()).unwrap();
    }
}

/// Restoring a template must not reorder the queue.
#[test]
fn a_restored_template_keeps_its_place_in_the_queue() {
    let switch = Arc::new(AtomicU8::new(FAULT_NONE));
    let study = Study::builder()
        .storage(Arc::new(FaultyStorage::new(&switch)))
        .sampler(Arc::new(FaultySampler::new(&switch)))
        .clock(Arc::new(ManualClock::new(0)))
        .create(
            StudyConfig::new("ordered")
                .with_seed(97)
                .with_space(support::one_param_space()),
        )
        .unwrap();

    for value in [0.125_f64, 0.375, 0.625] {
        let mut fixed = Assignment::new();
        fixed.insert("x", ParamValue::F64(value));
        study
            .enqueue(TrialTemplate::new_with_fixed_params(fixed))
            .unwrap();
    }

    switch.store(FAULT_LOST_RACE, Ordering::SeqCst);
    let _ = study.ask().expect_err("lost queue race must fail the ask");
    switch.store(FAULT_NONE, Ordering::SeqCst);

    let mut served = Vec::new();
    for _ in 0..3 {
        let mut ctx = study.ask().unwrap().unwrap();
        served.push(ctx.suggest_f64("x", 0.0..=1.0, Scale::Linear).unwrap());
        study.tell(ctx, 1.0.into()).unwrap();
    }
    assert_eq!(
        served,
        vec![0.125, 0.375, 0.625],
        "FIFO order survives a restore"
    );
}
