//! Worker scheduling regressions, exercised without a browser or threads.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::{Pace, Session};
use crate::belief::{self, Belief, ModelMap, Prediction};
use crate::controller::{Controller, RunConfig, SamplerChoice, SchedulerChoice};
use crate::heatmap::Field;
use crate::model_job::{self, ModelKey, ModelReply, ModelRequest, ModelService};
use crate::problem::Problem;
use core::mem;
use egui::RawInput;

#[derive(Debug, Default)]
struct FakeState {
    requests: Vec<ModelRequest>,
    replies: Vec<ModelReply>,
    failed: bool,
    send_failed: bool,
}

#[derive(Debug)]
struct Fake(Rc<RefCell<FakeState>>);

impl ModelService for Fake {
    fn request(&mut self, request: ModelRequest) -> Result<(), String> {
        let mut state = self.0.borrow_mut();
        if state.send_failed {
            return Err("send failed".into());
        }
        state.requests.push(request);
        Ok(())
    }

    fn poll(&mut self) -> Result<Vec<ModelReply>, String> {
        let mut state = self.0.borrow_mut();
        if state.failed {
            Err("worker failed".into())
        } else {
            Ok(mem::take(&mut state.replies))
        }
    }
}

fn session(points: usize) -> Session {
    let config = RunConfig::new_with_demo(
        Problem::Rastrigin,
        SamplerChoice::Random,
        SchedulerChoice::None,
    )
    .with_budget(150);
    let mut controller = Controller::try_new(config).unwrap();
    controller.start();
    for _ in 0..points {
        assert!(controller.tick());
    }
    Session::new(controller, Pace::Max, false)
}

fn attach(session: &mut Session) -> Rc<RefCell<FakeState>> {
    let state = Rc::new(RefCell::new(FakeState::default()));
    session.set_model_service(Box::new(Fake(Rc::clone(&state))));
    state
}

fn reply(session: &Session, key: ModelKey) -> ModelReply {
    let data = belief::training_data(&session.controller);
    ModelReply::Fit {
        key,
        raster: model_job::fit(
            key.map,
            model_job::size(data.inputs.len()),
            &data.inputs,
            &data.targets,
        )
        .map(|(_, raster)| raster),
    }
}

#[test]
fn worker_samples_match_each_inline_slice_bit_for_bit() {
    assert_eq!(model_job::size(128), 64);
    assert_eq!(model_job::size(129), 48);
    let ctx = egui::Context::default();
    for points in [20, 129] {
        let mut session = session(points);
        let data = belief::training_data(&session.controller);
        for map in [ModelMap::Mean, ModelMap::Deviation, ModelMap::Improvement] {
            session.view.map = map;
            let (belief, raster) =
                model_job::fit(map, model_job::size(points), &data.inputs, &data.targets).unwrap();
            assert_eq!(raster.points, points);
            let calls = Cell::new(0);
            let clock = || {
                calls.set(calls.get() + 1);
                f64::from(calls.get())
            };
            for rows in 1..raster.size {
                assert!(session.refresh_model(&ctx, &clock));
                let job = &session.model.job.as_ref().unwrap().1;
                assert_eq!(job.values.len(), rows * raster.size);
                for (inline, worker) in job.values.iter().zip(&raster.values) {
                    assert_eq!(inline.to_bits(), worker.to_bits());
                }
                let unit = [0.123, 0.789];
                let actual = model_job::hover(&belief, unit);
                let expected = job.belief.predict(unit);
                assert_eq!(
                    (actual.mean.to_bits(), actual.deviation.to_bits()),
                    (expected.mean.to_bits(), expected.deviation.to_bits())
                );
            }
            // Include the final row, which refresh_model consumes into a texture.
            let job = &session.model.job.as_ref().unwrap().1;
            let row = Field::row(job.size, job.size - 1, |unit| job.belief.sample(map, unit));
            for (inline, worker) in row
                .into_iter()
                .zip(&raster.values[(raster.size - 1) * raster.size..])
            {
                assert_eq!(inline.to_bits(), worker.to_bits());
            }
            assert!(!session.refresh_model(&ctx, &clock));
            assert_eq!(session.model_points(), Some(points));
        }
    }
}

#[test]
fn worker_discards_stale_completed_map_and_generation_replies() {
    let ctx = egui::Context::default();
    let mut session = session(10);
    let fake = attach(&mut session);
    session.refresh_model(&ctx, &|| 0.0);
    let old = session.model.in_flight.unwrap();
    assert!(session.controller.tick());
    for _ in 0..3 {
        session.refresh_model(&ctx, &|| 0.0);
    }
    assert_eq!(fake.borrow().requests.len(), 1, "one map request in flight");
    fake.borrow_mut().replies.push(reply(&session, old));
    session.refresh_model(&ctx, &|| 0.0);
    assert_eq!(session.model_points(), None, "completed count changed");
    let second = session.model.in_flight.unwrap();
    assert_eq!(second.completed, 11);
    session.view.map = ModelMap::Deviation;
    fake.borrow_mut().replies.push(reply(&session, second));
    session.refresh_model(&ctx, &|| 0.0);
    assert_eq!(session.model_points(), None, "map changed");
    let third = session.model.in_flight.unwrap();
    session.controller.reset().unwrap();
    fake.borrow_mut().replies.push(reply(&session, third));
    session.refresh_model(&ctx, &|| 0.0);
    assert_eq!(
        session.model_points(),
        Some(0),
        "old generation cannot appear"
    );
    assert!(session.model.picture.is_none());
    assert!(session.model.in_flight.is_none());
    assert_eq!(fake.borrow().requests.len(), 3);
}

#[test]
fn hover_coalesces_to_latest_pointer_and_requires_exact_key_and_unit() {
    let ctx = egui::Context::default();
    let mut session = session(10);
    let fake = attach(&mut session);
    session.refresh_model(&ctx, &|| 0.0);
    let key = session.model.in_flight.unwrap();
    fake.borrow_mut().replies.push(reply(&session, key));
    session.refresh_model(&ctx, &|| 0.0);
    assert_eq!(session.model_points(), Some(10));
    assert!(session.model.picture.as_ref().unwrap().belief.is_none());
    let first = [0.2, 0.3];
    let skipped = [0.4, 0.5];
    let latest = [0.6, 0.7];
    assert_eq!(session.model_prediction(first), None);
    assert_eq!(session.model_prediction(skipped), None);
    assert_eq!(session.model_prediction(latest), None);
    assert_eq!(fake.borrow().requests.len(), 2, "one hover in flight");
    fake.borrow_mut().replies.push(ModelReply::Hover {
        key,
        unit: first,
        prediction: Some(Prediction {
            mean: 1.0,
            deviation: 2.0,
        }),
    });
    session.refresh_model(&ctx, &|| 0.0);
    assert_eq!(
        session.model_prediction(latest),
        None,
        "old pointer answer cannot show"
    );
    assert!(
        matches!(fake.borrow().requests.last(), Some(ModelRequest::Hover { unit, .. }) if unit.map(f64::to_bits) == latest.map(f64::to_bits))
    );
    fake.borrow_mut().replies.push(ModelReply::Hover {
        key,
        unit: latest,
        prediction: Some(Prediction {
            mean: 3.0,
            deviation: 4.0,
        }),
    });
    session.refresh_model(&ctx, &|| 0.0);
    assert_eq!(
        session.model_prediction(latest),
        Some(Prediction {
            mean: 3.0,
            deviation: 4.0,
        })
    );
    assert_eq!(fake.borrow().requests.len(), 3, "cached exact answer");
    session.view.map = ModelMap::Improvement;
    session.refresh_model(&ctx, &|| 0.0);
    assert_eq!(
        session.model_prediction(latest),
        None,
        "old model answer cannot show"
    );
}

#[test]
fn worker_poll_and_send_failures_resume_the_inline_path() {
    let ctx = egui::Context::default();
    for send_failure in [false, true] {
        let mut session = session(10);
        let fake = attach(&mut session);
        if send_failure {
            fake.borrow_mut().send_failed = true;
        } else {
            session.refresh_model(&ctx, &|| 0.0);
            let key = session.model.in_flight.unwrap();
            fake.borrow_mut().replies.push(reply(&session, key));
            session.refresh_model(&ctx, &|| 0.0);
            assert_eq!(session.model_points(), Some(10));
            fake.borrow_mut().failed = true;
        }
        assert!(!session.refresh_model(&ctx, &|| 0.0));
        assert_eq!(session.model_source(), "inline");
        assert_eq!(session.model_points(), Some(10));
        assert!(session.model.picture.as_ref().unwrap().belief.is_some());
        assert!(session.model_prediction([0.4, 0.6]).is_some());
    }
}

#[test]
fn pure_job_refuses_missing_or_mismatched_pairs() {
    assert!(model_job::fit(ModelMap::Mean, 64, &[], &[]).is_none());
    assert!(Belief::new_with_training_data(&vec![vec![0.0, 0.0]; 3], &[1.0, 2.0]).is_none());
    assert!(model_job::fit(ModelMap::Mean, 0, &[], &[]).is_none());
}

#[test]
fn inline_refresh_keeps_a_partial_job_when_the_slice_ends() {
    let ctx = egui::Context::default();
    let mut session = session(20);
    let calls = Cell::new(0);
    let clock = || {
        let count: u32 = calls.get() + 1;
        calls.set(count);
        if count == 1 { 0.0 } else { 1.0 }
    };
    assert!(session.refresh_model(&ctx, &clock));
    let job = session
        .model
        .job
        .as_ref()
        .expect("the caller retains the unfinished job");
    assert_eq!(job.1.values.len(), job.1.size, "one row remains sampled");
}

#[test]
fn worker_failure_is_observed_while_the_map_is_off() {
    let ctx = egui::Context::default();
    let mut session = session(10);
    let fake = attach(&mut session);
    session.view.map = ModelMap::Off;
    fake.borrow_mut().failed = true;
    crate::run_headless(&ctx, RawInput::default(), |ui| {
        session.show(ui);
    });
    assert_eq!(session.model_source(), "inline");
    assert_eq!(session.model_points(), None);
    assert!(session.model.job.is_none());
    assert!(fake.borrow().requests.is_empty());
}
