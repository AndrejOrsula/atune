//! The canvas side of the demo: frame pacing and egui painting.
//!
//! [`Session`] pairs the [`crate::controller::Controller`] with the presentation state a frame
//! needs (pace, view options, cached textures and observation, the model map
//! being computed) and the custom function with its brush. Its
//! [`Session::show`] paints into any `egui::Ui` and takes pointer input there,
//! so the full paint, hover and drawing paths run headless in tests; the
//! browser shell only forwards frames to it.
//!
//! The canvas holds up to three panels: the function's heatmap with the
//! trials, the model map of [`crate::belief`], and a chart. The model map is
//! fitted, sampled and read by a dedicated browser worker when available.
//! Native sessions, tests and the browser fallback fit synchronously and
//! sample a few rows per frame within a time slice.
//!
//! For `CartPole` the heatmap is itself expensive, one training run per
//! cell, so it is sampled a few cells per frame the same way and kept for the
//! rest of the process; its contour lines follow a lightly smoothed copy of
//! the cells, its colors the cells themselves. A fourth panel, a strip across
//! the canvas's bottom, replays the best completed trial's policy: the cart
//! and pole drawn from [`crate::cartpole::replay`] at a fixed 50 steps per
//! second of real time, looping after a one-second hold on the last step,
//! switching to a new best trial's policy as soon as there is one, and frozen
//! on the last step under reduced motion.

mod canvas;
#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod observation_tests;
mod paint;
mod refresh;
mod session;

use crate::model_job::ModelKey;
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) use canvas::gap_reference;
use session::{
    BEST, CMAES, Colors, FunctionMap, LEARNER_LANDSCAPE, LandscapeJob, MAP_LEFT, ModelJob,
    ModelPicture, ModelState, NEWEST, Observed, Replay, TITLE_HEIGHT, TPE_GOOD, UNIT_UV, tick,
};
pub use session::{
    Brush, LANDSCAPE_SLICE, LEARNER_SMOOTHING, MODEL_SLICE, POLICY_HEIGHT, POLICY_HOLD,
    POLICY_RATE, Pace, Painted, Panels, Session, View, apply_kit, canvas_font, compact,
    install_fonts, layout,
};
