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
use crate::controller::TrialOutcome;
use crate::heatmap::{self, Field, Ramp, Sampling};
use crate::model_job::{self, ModelRaster, ModelReply, ModelRequest};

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
        let problem = &self.controller.config().problem;
        if self
            .function_map
            .as_ref()
            .is_some_and(|map| &map.problem == problem)
        {
            self.landscape = None;
            return false;
        }
        if !problem.is_learner() {
            self.landscape = None;
            self.function_map = heatmap::shaded(problem, heatmap::grid(problem))
                .map(|shaded| paint::function_map(ctx, problem, &shaded));
            return false;
        }
        if let Some(shaded) = LEARNER_LANDSCAPE.get() {
            self.landscape = None;
            self.function_map = Some(paint::function_map(ctx, problem, shaded));
            return false;
        }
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
        let map = self.view.map;
        let completed = self
            .controller
            .records()
            .iter()
            .filter(|record| record.outcome == TrialOutcome::Complete)
            .count();
        let want = ModelKey {
            generation: self.controller.generation(),
            completed,
            map,
        };
        if self.model_service.is_some() {
            self.refresh_worker_model(ctx, want);
            if self.model_service.is_some() {
                // Arrival wakes egui. Waiting for a worker needs no frame loop.
                return false;
            }
        }
        if map == ModelMap::Off {
            return false;
        }
        let state = &mut self.model;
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
            if let Some(belief) = Belief::new(&self.controller) {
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
        let start = clock();
        if let Some((key, job)) = &mut state.job {
            while job.values.len() < job.size * job.size {
                let row = job.values.len() / job.size;
                let belief = &job.belief;
                job.values
                    .extend(Field::row(job.size, row, |unit| belief.sample(map, unit)));
                if clock() - start >= MODEL_SLICE {
                    break;
                }
            }
            if job.values.len() == job.size * job.size {
                let key = *key;
                let Some((_, job)) = state.job.take() else {
                    return false;
                };
                let function_range = self.function_map.as_ref().map(|f| f.range);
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
                state.picture = Some(painted);
                state.shown = Some(key);
            }
        }
        state.job.is_some() || state.shown != Some(want)
    }

    /// Failure drops the worker and its belief-free picture. The next inline
    /// refresh trains the current state through the original sliced path.
    fn model_fallback(&mut self) {
        self.model_service = None;
        self.model = ModelState::default();
    }

    fn refresh_worker_model(&mut self, ctx: &egui::Context, want: ModelKey) {
        let Some(service) = &mut self.model_service else {
            return;
        };
        let Ok(replies) = service.poll() else {
            self.model_fallback();
            return;
        };
        let state = &mut self.model;
        if state
            .shown
            .is_some_and(|key| key.generation != want.generation || key.map != want.map)
        {
            state.shown = None;
            state.picture = None;
            state.hover.answer = None;
        }
        for reply in replies {
            match reply {
                ModelReply::Fit { key, raster } => {
                    if state.in_flight != Some(key) {
                        continue;
                    }
                    state.in_flight = None;
                    if key != want {
                        continue;
                    }
                    state.picture = raster.map(|raster| {
                        paint::picture(
                            ctx,
                            &self.controller.config().problem,
                            key.map,
                            raster,
                            self.function_map.as_ref().map(|f| f.range),
                        )
                    });
                    state.shown = Some(key);
                    state.hover.answer = None;
                }
                ModelReply::Hover {
                    key,
                    unit,
                    prediction,
                } => {
                    if state.hover.pending != Some((key, unit)) {
                        continue;
                    }
                    state.hover.pending = None;
                    if state.shown == Some(key) {
                        state.hover.answer = prediction.map(|prediction| (key, unit, prediction));
                    }
                }
            }
        }
        if want.map == ModelMap::Off {
            state.shown = Some(want);
            state.picture = None;
            return;
        }
        if state.shown != Some(want) && state.in_flight.is_none() {
            let data = belief::training_data(&self.controller);
            if data.inputs.len() < belief::MIN_POINTS {
                state.shown = Some(want);
                state.picture = None;
            } else if service
                .request(ModelRequest::Fit {
                    key: want,
                    inputs: data.inputs,
                    targets: data.targets,
                })
                .is_ok()
            {
                state.in_flight = Some(want);
            } else {
                self.model_fallback();
            }
        }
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
