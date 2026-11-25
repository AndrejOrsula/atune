//! The live atune browser demo.
//!
//! A seeded study tunes a real reinforcement learner in the page (the default
//! `cartpole` problem,: Augmented Random Search training a CartPole-v1
//! policy, one full training run per trial) or minimizes a 2-D test function
//! (Rastrigin, Ackley, Rosenbrock, Himmelblau, or a custom formula) at a chosen
//! pace while the page draws the sampled points over the problem's heatmap, a
//! model map, a chart of the run and, for cart-pole, the best policy balancing
//! the pole. Every catalog sampler runs under every scheduler from a
//! seed and budget the visitor sets; the page states facts about each run and
//! never ranks the samplers.
//!
//! - [`controller`] owns the study and runs at most one `ask`/train/`tell`
//!   transaction per call. It has no window, clock, or browser dependency, so
//!   host tests drive the exact sequence the browser replays.
//! - [`problem`], [`cartpole`], [`training`], [`heatmap`], [`formula`],
//!   [`landscape`], and [`belief`] have no window, clock, or browser
//!   dependency.
//! - [`app`] paints a [`Session`](app::Session) into any `egui::Ui`, with
//!   [`chart`]'s gap and parameter charts and `atune_gui`'s read-only history
//!   chart through [`StudyObservation`](atune_gui::StudyObservation).
//! - `web` (wasm only) wires the semantic DOM controls, the eframe canvas,
//!   visibility pausing, and the portfolio embed messages. It is started only
//!   by the `atune_showcase` binary.
//! - `page` (wasm, and host tests) holds the page's readable text and its
//!   query: the run and view a link asks for and the share link. `web` shows
//!   and reads them through the DOM, so host tests check them without a
//!   browser.

#[cfg(test)]
use egui::{FullOutput, RawInput, Ui};

pub mod app;
pub mod belief;
pub mod cartpole;
pub mod chart;
pub mod controller;
pub mod formula;
pub mod heatmap;
pub mod landscape;
pub mod model_job;
#[cfg(target_arch = "wasm32")]
pub mod model_worker;
#[cfg(any(target_arch = "wasm32", test))]
mod page;
pub mod problem;
pub mod training;
#[cfg(target_arch = "wasm32")]
pub mod web;

/// Runs one headless egui pass for a test and discards its texture updates.
///
/// No renderer consumes them (the font atlas, the maps' textures), and since
/// egui 0.36 dropping an unapplied `TexturesDelta` fails a debug assertion.
#[cfg(test)]
pub(crate) fn run_headless(
    ctx: &egui::Context,
    input: RawInput,
    run_ui: impl FnMut(&mut Ui),
) -> FullOutput {
    let mut output = ctx.run_ui(input, run_ui);
    output.textures_delta.clear();
    output
}
