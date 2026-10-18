//! Keeping the session's cached presentation state in step with the run: the
//! observation the chart reads, the function heatmap (sampled cell by cell
//! for a learner), and the model map computed a slice per frame.

use atune_gui::StudyObservation;

use super::paint::{function_map, picture, upload};
use super::{
    Colors, LANDSCAPE_SLICE, LEARNER_LANDSCAPE, LandscapeJob, MODEL_SLICE, ModelJob, ModelKey,
    Session,
};
use crate::belief::Belief;
use crate::controller::TrialOutcome;
use crate::heatmap::{self, Field, Ramp, Sampling};

impl Session {
    pub(super) fn refresh_observation(&mut self) {
        let key = (self.controller.generation(), self.controller.revision());
        if self
            .observation
            .as_ref()
            .is_some_and(|(generation, revision, _)| (*generation, *revision) == key)
        {
            return;
        }
        let config = self.controller.config();
        self.observation = self.controller.snapshot().and_then(|snapshot| {
            StudyObservation::from_snapshot(
                config.problem.name(),
                format!(
                    "{} · {} · seed {}",
                    config.sampler.label(),
                    config.scheduler.label(),
                    config.seed
                ),
                snapshot,
            )
            .ok()
            .map(|observation| (key.0, key.1, observation))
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
                .map(|shaded| function_map(ctx, problem, shaded));
            return false;
        }
        if let Some(shaded) = LEARNER_LANDSCAPE.get() {
            self.landscape = None;
            self.function_map = Some(function_map(ctx, problem, shaded.clone()));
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
            let _ = LEARNER_LANDSCAPE.set(shaded.clone());
            self.function_map = Some(function_map(ctx, problem, shaded));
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
            job.texture = Some((job.sampling.done(), upload(ctx, "function-map", &raster)));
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
        let want: ModelKey = (self.controller.generation(), completed, map);
        let state = &mut self.model;
        // A new run or map makes the old picture wrong, not just stale.
        if state
            .shown
            .is_some_and(|(generation, _, shown)| generation != want.0 || shown != map)
        {
            state.shown = None;
            state.picture = None;
        }
        if state
            .job
            .as_ref()
            .is_some_and(|((generation, _, job_map), _)| *generation != want.0 || *job_map != map)
        {
            state.job = None;
        }
        if state.shown != Some(want) && state.job.is_none() {
            if let Some(belief) = Belief::fit(&self.controller) {
                let size = if belief.points() > 128 { 48 } else { 64 };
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
                state.picture = Some(picture(
                    ctx,
                    &self.controller.config().problem,
                    map,
                    job,
                    function_range,
                ));
                state.shown = Some(key);
            }
        }
        state.job.is_some() || state.shown != Some(want)
    }
}
