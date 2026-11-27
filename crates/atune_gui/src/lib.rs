//! `atune_gui` provides a read-only study viewer and charts for atune.
//!
//! It uses atune's [`StudyReader`](atune_core::study::StudyReader) and
//! [`StudyView`](atune_core::study::StudyView) APIs. The crate has two entry
//! points:
//!
//! - [`run_native`] opens the bundled demo or a study loaded through the
//!   facade's [`open_storage_read_only`](atune::open_storage_read_only). It
//!   runs in an `eframe` desktop window on glow/OpenGL.
//! - `start_gallery`, compiled for `wasm32-unknown-unknown` and called by the
//!   `atune_gui_gallery` browser binary, shows the same app with bundled,
//!   deterministic studies on glow/WebGL2. The library registers no start hook,
//!   so linking it does not start another app. Its browser build uses
//!   `atune_core` and the facade's wasm-clean `importance` and `diagnose`
//!   features. It does not enable `system`, `faer`, or `rusqlite`, and has its
//!   own wasm build and test job in CI.
//!
//! The `geometry` module maps chart data to geometry with pure functions. Unit
//! tests cover those functions without a window or GPU, as with `atune report`
//! inline SVG and `atune top`'s `render_into`. The app shell maps the geometry
//! onto the screen. `egui` and `eframe` stay in this crate and do not reach
//! `atune_core`, following the contributing guide's browser-clean rule.
//!
//! Views include optimization history and running trials, per-seed bands,
//! parallel coordinates, PED-ANOVA parameter importance, the Pareto front, the
//! PBT lineage tree, slice plots, open-search-space bounds over time, and
//! sampler-independent findings. See the `geometry` submodules for the read
//! APIs behind each view.

mod app;
mod data;
mod demo;
mod derived;
mod findings;
mod geometry;
mod selection;

mod egui_charts;
mod observation;
mod startup;

pub use egui_charts::EguiChartsExt;
pub use observation::StudyObservation;

#[cfg(not(target_arch = "wasm32"))]
pub use startup::run_native;

#[cfg(target_arch = "wasm32")]
pub use startup::start_gallery;
