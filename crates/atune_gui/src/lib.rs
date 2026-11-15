//! `atune_gui` — an egui/eframe study-visualization GUI for atune.
//!
//! A **read-only rendering layer** over atune's existing
//! [`StudyReader`](atune_core::study::StudyReader) /
//! [`StudyView`](atune_core::study::StudyView)
//! APIs — one crate, two entry points:
//!
//! - **Native** ([`run_native`]): a desktop window
//!   ([`eframe::run_native`] on the glow/OpenGL backend) that opens the bundled
//!   demo, or a study loaded from a storage spec through the facade's
//!   [`open_storage_read_only`](atune::open_storage_read_only).
//! - **Wasm** (`start_gallery`, compiled only for `wasm32-unknown-unknown`
//!   and called by the `atune_gui_gallery` browser binary): the same app
//!   mounted in the browser on glow → WebGL2, reading the embedded
//!   deterministic fixture gallery. The library itself registers no start
//!  hook, so linking it never starts a second app. It depends on
//!   `atune_core` plus the facade's wasm-clean `importance` and `diagnose`
//!   features only — no `system`, no `faer`, no `rusqlite` — so it needs (and
//!   CI runs) its own wasm gate.
//!
//! Every chart's data→geometry is a **pure function** in the `geometry` module, unit
//! tested with no window and no GPU (the `atune report` inline-SVG and
//! `atune top` `render_into` precedent); the app shell only maps that geometry
//! onto the screen. `egui`/`eframe` are confined entirely to this crate and
//! never reach `atune_core`, keeping browser-specific dependencies out of the core.
//!
//! The views, in priority order: optimization history +
//! running trials; per-seed band curves (the unique multi-seed view); parallel
//! coordinates; PED-ANOVA parameter importance; the Pareto front; the PBT
//! lineage tree (the unique fork-genealogy view); slice plots;
//! open-search-space bounds over time; and sampler-independent findings. Each
//! maps to an existing read API — see the `geometry` submodules.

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
