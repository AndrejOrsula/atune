//! Keeping the session's cached presentation state in step with the run: the
//! observation the chart reads, the function heatmap (sampled cell by cell
//! for a learner), and the worker model map or its sliced inline fallback.

use atune_core::id::TrialNumber;
use atune_gui::StudyObservation;

use super::{
    Colors, LANDSCAPE_SLICE, LEARNER_LANDSCAPE, LandscapeJob, MODEL_SLICE, ModelJob, ModelKey,
    ModelState, Observed, Session, paint,
};
use crate::belief;
use crate::belief::{Belief, ModelMap, Prediction};
use crate::controller::{Controller, TrialOutcome};
use crate::heatmap::{self, Field, Ramp, Sampling};
use crate::model_job::{self, ModelRaster, ModelReply, ModelRequest};
use crate::problem::Problem;

impl Session {
    /// Keeps the chart's observation on the controller's latest snapshot. A
    /// revision folds in only the trials its records name (each transaction
    /// records the one trial it ran), so it costs its delta, not the study
    /// a new generation is a new study and is observed from scratch.
    pub(super) fn refresh_observation(&mut self) {
        let controller = &self.controller;
        let (generation, revision) = (controller.generation(), controller.revision());
        let Some(snapshot) = controller.snapshot() else {
            self.observation = None;
            return;
        };
        let records = controller.records();
        if let Some(observed) = &mut self.observation
            && observed.generation == generation
            && let Some(new) = records.get(observed.records..)
        {
            if observed.revision != revision {
                let changed = new.iter().map(|record| TrialNumber::new(record.number));
                observed.observation.update(snapshot, changed);
                observed.revision = revision;
                observed.records = records.len();
            }
            return;
        }
        let config = controller.config();
        let observation = StudyObservation::new(
            config.problem.name().to_owned(),
            format!(
                "{} · {} · seed {}",
                config.sampler.label(),
                config.scheduler.label(),
                config.seed
            ),
            snapshot,
        );
        self.observation = Some(Observed {
            generation,
            revision,
            records: records.len(),
            observation,
        });
    }

    /// Builds the function's heatmap texture and contours once per function.
    /// A learner's heatmap is sampled cell by cell within [`LANDSCAPE_SLICE`]
    /// of `clock`, its partial picture uploaded each frame, and kept for the
    /// process once done. Returns whether cells remain.
    pub(super) fn refresh_function_map(
        &mut self,
        ctx: &egui::Context,
        clock: &dyn Fn() -> f64,
        palette: Colors,
    ) -> bool {
        let problem = self.controller.config().problem.clone();
        if self
            .function_map
            .as_ref()
            .is_some_and(|map| map.problem == problem)
        {
            self.landscape = None;
            return false;
        }
        if !problem.is_learner() {
            self.landscape = None;
            self.function_map = heatmap::shaded(&problem, heatmap::grid(&problem))
                .map(|shaded| paint::function_map(ctx, &problem, &shaded));
            return false;
        }
        if let Some(shaded) = LEARNER_LANDSCAPE.get() {
            self.landscape = None;
            self.function_map = Some(paint::function_map(ctx, &problem, shaded));
            return false;
        }
        self.refresh_learner_map(ctx, clock, palette, &problem)
    }

    fn refresh_learner_map(
        &mut self,
        ctx: &egui::Context,
        clock: &dyn Fn() -> f64,
        palette: Colors,
        problem: &Problem,
    ) -> bool {
        self.function_map = None;
        if self
            .landscape
            .as_ref()
            .is_none_or(|job| job.sampling.problem() != problem)
        {
            self.landscape =
                Sampling::new(problem, heatmap::grid(problem)).map(|sampling| LandscapeJob {
                    sampling,
                    texture: None,
                    seconds: 0.0,
                });
        }
        let Some(job) = &mut self.landscape else {
            return false;
        };
        let start = clock();
        let mut now = start;
        while job.sampling.step() {
            now = clock();
            if now - start >= LANDSCAPE_SLICE {
                break;
            }
        }
        job.seconds += now - start;
        if job.sampling.done() == job.sampling.total() {
            self.landscape_seconds = Some(job.seconds);
            let Some(shaded) = self.landscape.take().and_then(|job| job.sampling.finish()) else {
                return false;
            };
            self.function_map = Some(paint::function_map(ctx, problem, &shaded));
            let _ = LEARNER_LANDSCAPE.set(shaded);
            return false;
        }
        if job
            .texture
            .as_ref()
            .is_none_or(|(done, _)| *done != job.sampling.done())
        {
            // Until every cell is known, shade on the problem's full range
            // (its best value to its ceiling) so colors do not shift as
            // cells arrive; cells not yet trained show the empty color.
            let partial = job.sampling.partial();
            let low = problem.shade(problem.optimum());
            let high = problem.shade(problem.ceiling());
            let mut raster = partial.colorize(low, high, Ramp::Value);
            let empty = palette.empty;
            for (pixel, value) in raster.pixels.iter_mut().zip(&partial.values) {
                if !value.is_finite() {
                    *pixel = [empty.r(), empty.g(), empty.b()];
                }
            }
            job.texture = Some((
                job.sampling.done(),
                paint::upload(ctx, "function-map", &raster),
            ));
        }
        true
    }

    /// Keeps the model map in step with the run: starts a job when the run
    /// has new completed trials (or a new map or generation), computes rows
    /// within the time slice, and swaps the finished picture in. Returns
    /// whether more work is pending.
    pub(super) fn refresh_model(&mut self, ctx: &egui::Context, clock: &dyn Fn() -> f64) -> bool {
        let want = self.current_model_key();
        if self.model_service.is_some() {
            self.refresh_worker_model(ctx, want);
            if self.model_service.is_some() {
                // Arrival wakes egui. Waiting for a worker needs no frame loop.
                return false;
            }
        }
        if want.map == ModelMap::Off {
            return false;
        }
        self.refresh_inline_model(ctx, clock, want)
    }

    fn current_model_key(&self) -> ModelKey {
        let completed = self
            .controller
            .records()
            .iter()
            .filter(|record| record.outcome == TrialOutcome::Complete)
            .count();
        ModelKey {
            generation: self.controller.generation(),
            completed,
            map: self.view.map,
        }
    }

    fn refresh_inline_model(
        &mut self,
        ctx: &egui::Context,
        clock: &dyn Fn() -> f64,
        want: ModelKey,
    ) -> bool {
        let map = want.map;
        prepare_inline_model(&mut self.model, &self.controller, want);
        let state = &mut self.model;
        let start = clock();
        advance_model_job(state, map, start, clock);
        if state
            .job
            .as_ref()
            .is_some_and(|(_, job)| job.values.len() == job.size * job.size)
        {
            self.finish_inline_model(ctx, map);
        }
        let state = &self.model;
        state.job.is_some() || state.shown != Some(want)
    }

    fn finish_inline_model(&mut self, ctx: &egui::Context, map: ModelMap) {
        let Some((key, job)) = self.model.job.take() else {
            return;
        };
        let function_range = self.function_map.as_ref().map(|function| function.range);
        let raster = ModelRaster {
            points: job.belief.points(),
            size: job.size,
            values: job.values,
        };
        let mut painted = paint::picture(
            ctx,
            &self.controller.config().problem,
            map,
            raster,
            function_range,
        );
        painted.belief = Some(job.belief);
        self.model.picture = Some(painted);
        self.model.shown = Some(key);
    }

    /// Failure drops the worker and its belief-free picture. The next inline
    /// refresh trains the current state through the original sliced path.
    fn model_fallback(&mut self) {
        self.model_service = None;
        self.model = ModelState::default();
    }

    fn refresh_worker_model(&mut self, ctx: &egui::Context, want: ModelKey) {
        let Some(service) = self.model_service.as_mut() else {
            return;
        };
        let Ok(replies) = service.poll() else {
            self.model_fallback();
            return;
        };
        self.handle_worker_replies(ctx, want, replies);
        if want.map == ModelMap::Off {
            self.model.shown = Some(want);
            self.model.picture = None;
            return;
        }
        if self.model.shown == Some(want) || self.model.in_flight.is_some() {
            return;
        }
        let data = belief::training_data(&self.controller);
        if data.inputs.len() < belief::MIN_POINTS {
            self.model.shown = Some(want);
            self.model.picture = None;
        } else {
            self.request_worker_fit(want, data);
        }
    }

    fn request_worker_fit(&mut self, want: ModelKey, data: belief::TrainingData) {
        let request = ModelRequest::Fit {
            key: want,
            inputs: data.inputs,
            targets: data.targets,
        };
        let result = self
            .model_service
            .as_mut()
            .map(|service| service.request(request));
        if result.is_some_and(|result| result.is_ok()) {
            self.model.in_flight = Some(want);
        } else {
            self.model_fallback();
        }
    }

    fn handle_worker_replies(
        &mut self,
        ctx: &egui::Context,
        want: ModelKey,
        replies: Vec<ModelReply>,
    ) {
        if self
            .model
            .shown
            .is_some_and(|key| key.generation != want.generation || key.map != want.map)
        {
            self.model.shown = None;
            self.model.picture = None;
            self.model.hover.answer = None;
        }
        for reply in replies {
            match reply {
                ModelReply::Fit { key, raster } => self.handle_fit_reply(ctx, want, key, raster),
                ModelReply::Hover {
                    key,
                    unit,
                    prediction,
                } => {
                    handle_hover_reply(&mut self.model, key, unit, prediction);
                }
            }
        }
    }

    fn handle_fit_reply(
        &mut self,
        ctx: &egui::Context,
        want: ModelKey,
        key: ModelKey,
        raster: Option<ModelRaster>,
    ) {
        if self.model.in_flight != Some(key) {
            return;
        }
        self.model.in_flight = None;
        if key != want {
            return;
        }
        self.model.picture = raster.map(|raster| {
            paint::picture(
                ctx,
                &self.controller.config().problem,
                key.map,
                raster,
                self.function_map.as_ref().map(|function| function.range),
            )
        });
        self.model.shown = Some(key);
        self.model.hover.answer = None;
    }

    pub(super) fn model_prediction(&mut self, unit: [f64; 2]) -> Option<Prediction> {
        let state = &mut self.model;
        let key = state.shown?;
        let picture = state.picture.as_ref()?;
        if let Some(belief) = &picture.belief {
            return Some(model_job::hover(belief, unit));
        }
        if let Some((shown, at, prediction)) = state.hover.answer
            && shown == key
            && at.map(f64::to_bits) == unit.map(f64::to_bits)
        {
            return Some(prediction);
        }
        if state.hover.pending.is_none()
            && state.in_flight.is_none()
            && let Some(service) = &mut self.model_service
        {
            if service.request(ModelRequest::Hover { key, unit }).is_ok() {
                state.hover.pending = Some((key, unit));
            } else {
                self.model_fallback();
            }
        }
        None
    }
}

fn prepare_inline_model(state: &mut ModelState, controller: &Controller, want: ModelKey) {
    let map = want.map;
    // A new run or map makes the old picture wrong, not just stale.
    if state
        .shown
        .is_some_and(|shown| shown.generation != want.generation || shown.map != map)
    {
        state.shown = None;
        state.picture = None;
    }
    if state
        .job
        .as_ref()
        .is_some_and(|(key, _)| key.generation != want.generation || key.map != map)
    {
        state.job = None;
    }
    if state.shown != Some(want) && state.job.is_none() {
        if let Some(belief) = Belief::new(controller) {
            let size = model_job::size(belief.points());
            state.job = Some((
                want,
                ModelJob {
                    belief,
                    size,
                    values: Vec::with_capacity(size * size),
                },
            ));
        } else {
            state.shown = Some(want);
            state.picture = None;
        }
    }
}

fn advance_model_job(state: &mut ModelState, map: ModelMap, start: f64, clock: &dyn Fn() -> f64) {
    if let Some((_, job)) = &mut state.job {
        while job.values.len() < job.size * job.size {
            let row = job.values.len() / job.size;
            let belief = &job.belief;
            job.values
                .extend(Field::row(job.size, row, |unit| belief.sample(map, unit)));
            if clock() - start >= MODEL_SLICE {
                break;
            }
        }
    }
}

fn handle_hover_reply(
    state: &mut ModelState,
    key: ModelKey,
    unit: [f64; 2],
    prediction: Option<Prediction>,
) {
    if state.hover.pending != Some((key, unit)) {
        return;
    }
    state.hover.pending = None;
    if state.shown == Some(key) {
        state.hover.answer = prediction.map(|prediction| (key, unit, prediction));
    }
}

#[cfg(test)]
mod tests {
    use super::{MODEL_SLICE, Session};
    use crate::belief::ModelMap;
    use crate::controller::{Controller, RunConfig, SamplerChoice, SchedulerChoice};
    use crate::model_job::{ModelReply, ModelRequest, ModelService};
    use crate::problem::Problem;
    use core::cell::Cell;
    use egui::{FullOutput, RawInput, Rect, Shape};
    use std::rc::Rc;

    #[derive(Debug)]
    struct CountingService(Rc<Cell<usize>>);

    impl ModelService for CountingService {
        fn request(&mut self, _request: ModelRequest) -> Result<(), String> {
            self.0.set(self.0.get() + 1);
            Ok(())
        }

        fn poll(&mut self) -> Result<Vec<ModelReply>, String> {
            Ok(Vec::new())
        }
    }

    fn session(points: usize) -> Session {
        let config = RunConfig::new_with_demo(
            Problem::Rastrigin,
            SamplerChoice::Random,
            SchedulerChoice::None,
        )
        .with_budget(16);
        let mut controller = Controller::try_new(config).unwrap();
        controller.start();
        for _ in 0..points {
            assert!(controller.tick());
        }
        Session::new(controller, super::super::Pace::Max, false)
    }

    fn frame(session: &mut Session, ctx: &egui::Context, clock: &dyn Fn() -> f64) -> FullOutput {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1232.0, 424.0),
            )),
            ..Default::default()
        };
        crate::run_headless(ctx, input, |ui| {
            session.show_timed(ui, clock);
        })
    }

    fn has_text(output: &FullOutput, expected: &str) -> bool {
        fn contains(shape: &Shape, expected: &str) -> bool {
            match shape {
                Shape::Text(text) => text.galley.text().contains(expected),
                Shape::Vec(shapes) => shapes.iter().any(|shape| contains(shape, expected)),
                _ => false,
            }
        }
        output
            .shapes
            .iter()
            .any(|clipped| contains(&clipped.shape, expected))
    }

    fn one_row_clock() -> impl Fn() -> f64 {
        let calls = Cell::new(0);
        move || {
            let call = calls.get();
            calls.set(call + 1);
            if call == 0 { 0.0 } else { MODEL_SLICE }
        }
    }

    #[test]
    fn the_model_appears_as_soon_as_three_trials_are_complete() {
        let mut session = session(3);
        let ctx = egui::Context::default();

        assert!(!session.refresh_model(&ctx, &|| 0.0));

        assert_eq!(session.model_points(), Some(3));
    }

    #[test]
    fn a_worker_fit_starts_when_three_trials_are_complete() {
        let mut session = session(3);
        let requests = Rc::new(Cell::new(0));
        session.set_model_service(Box::new(CountingService(Rc::clone(&requests))));

        assert!(!session.refresh_model(&egui::Context::default(), &|| 0.0));

        assert_eq!(requests.get(), 1);
    }

    #[test]
    fn an_empty_model_slice_uses_elapsed_time_from_its_start() {
        let mut session = session(3);
        let ctx = egui::Context::default();

        assert!(!session.refresh_model(&ctx, &|| 10.0));

        assert_eq!(session.model_points(), Some(3));
    }

    #[test]
    fn model_sampling_yields_when_elapsed_time_reaches_the_slice() {
        let mut session = session(3);
        let ctx = egui::Context::default();
        let calls = Cell::new(0);
        let clock = || {
            let call = calls.get();
            calls.set(call + 1);
            if call == 0 { 0.0 } else { MODEL_SLICE }
        };

        assert!(session.refresh_model(&ctx, &clock));
    }

    #[test]
    fn a_partial_model_job_reserves_the_full_raster() {
        let mut session = session(3);
        let ctx = egui::Context::default();

        assert!(session.refresh_model(&ctx, &one_row_clock()));

        assert_eq!(
            session
                .model
                .job
                .as_ref()
                .map(|(_, job)| job.values.capacity()),
            Some(4096)
        );
    }

    #[test]
    fn an_old_map_is_hidden_while_the_selected_map_is_fitting() {
        let mut session = session(3);
        let ctx = egui::Context::default();

        let output = frame(&mut session, &ctx, &|| 0.0);
        assert!(has_text(&output, "3 trials"));

        session.view.map = ModelMap::Deviation;
        let output = frame(&mut session, &ctx, &one_row_clock());

        assert!(!has_text(&output, "3 trials"));
    }

    #[test]
    fn an_old_run_map_is_hidden_while_the_new_run_is_fitting() {
        let mut session = session(3);
        let ctx = egui::Context::default();
        let output = frame(&mut session, &ctx, &|| 0.0);
        assert!(has_text(&output, "3 trials"));

        session.controller.reset().unwrap();
        session.controller.start();
        for _ in 0..3 {
            assert!(session.controller.tick());
        }
        let output = frame(&mut session, &ctx, &one_row_clock());

        assert!(!has_text(&output, "3 trials"));
    }

    #[test]
    fn a_partial_job_restarts_when_the_map_changes() {
        let mut session = session(3);
        let ctx = egui::Context::default();
        assert!(session.refresh_model(&ctx, &one_row_clock()));

        session.view.map = ModelMap::Deviation;
        assert!(!session.refresh_model(&ctx, &|| 0.0));

        assert_eq!(session.model_points(), Some(3));
    }

    #[test]
    fn a_partial_job_restarts_when_the_run_changes() {
        let mut session = session(3);
        let ctx = egui::Context::default();
        assert!(session.refresh_model(&ctx, &one_row_clock()));

        session.controller.reset().unwrap();
        session.controller.start();
        for _ in 0..3 {
            assert!(session.controller.tick());
        }
        assert!(!session.refresh_model(&ctx, &|| 0.0));

        assert_eq!(session.model_points(), Some(3));
    }
}
