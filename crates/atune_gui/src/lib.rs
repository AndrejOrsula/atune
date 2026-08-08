//! `atune_gui` — an egui/eframe study-visualization GUI for atune.
//!
//! A **read-only rendering layer** over atune's existing
//! [`Study`](atune_core::study::Study) / [`StudyView`](atune_core::study::StudyView)
//! APIs — one crate, two entry points:
//!
//! - **Native** ([`run_native`]): a desktop window
//!   ([`eframe::run_native`] on the glow/OpenGL backend) that opens the bundled
//!   demo, or a study loaded from a storage spec through the facade's
//!   [`open_storage`](atune::open_storage).
//! - **Wasm** (`start`, compiled only for `wasm32-unknown-unknown`): the same
//!   app mounted in the browser on glow → WebGL2, reading the embedded
//!   deterministic demo. It depends on `atune_core` plus the facade's
//!   wasm-clean `importance` feature only — no `system`, no `faer`, no
//!   `rusqlite` — so it needs (and CI runs) its own wasm gate.
//!
//! Every chart's data→geometry is a **pure function** in the `geometry` module, unit
//! tested with no window and no GPU (the `atune report` inline-SVG and
//! `atune top` `render_into` precedent); the app shell only maps that geometry
//! onto the screen. `egui`/`eframe` are confined entirely to this crate and
//! never reach `atune_core`.
//!
//! The views, in the ` priority order: optimization history +
//! running trials; per-seed band curves (the unique multi-seed view); parallel
//! coordinates; PED-ANOVA parameter importance; the Pareto front; the PBT
//! lineage tree (the unique fork-genealogy view); and slice plots. Each maps to
//! an existing read API — see the `geometry` submodules.

mod app;
mod data;
mod demo;
mod geometry;

/// Runs the native desktop viewer until the window is closed.
///
/// `spec` optionally names a study to load (an
/// [`open_storage`](atune::open_storage) spec — a journal/SQLite path or an
/// `atune://` server). `None` opens the bundled deterministic demo. An
/// explicitly supplied spec is authoritative: loading or analysis failure is
/// returned instead of being replaced with demo data.
///
/// # Errors
///
/// Returns the storage/analysis error for an explicitly requested study, or
/// [`eframe::Error`] if the windowing/GL backend cannot start.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_native(spec: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    let studies = studies_for_spec(spec)?;

    Ok(eframe::run_native(
        "atune study viewer",
        eframe::NativeOptions::default(),
        Box::new(|_cc| Ok(Box::new(app::GuiApp::new(studies)) as Box<dyn eframe::App>)),
    )?)
}

/// Resolves the native startup data without opening a window.
#[cfg(not(target_arch = "wasm32"))]
fn studies_for_spec(spec: Option<&str>) -> atune::Result<Vec<data::StudyData>> {
    match spec {
        Some(spec) => Ok(vec![data::StudyData::load(spec)?]),
        None => Ok(demo::demo_studies()),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::studies_for_spec;

    #[test]
    fn explicit_storage_failure_is_not_replaced_with_demo_data() {
        assert!(studies_for_spec(Some("unsupported.storage-kind")).is_err());
    }

    #[test]
    fn absent_storage_spec_keeps_demo_mode() {
        assert!(studies_for_spec(None).is_ok_and(|studies| !studies.is_empty()));
    }
}

/// The browser entry point: mounts the eframe app on the `#egui_canvas` element
/// and renders the embedded demo study. Trunk (or any loader) calls it on page
/// load.
#[cfg(target_arch = "wasm32")]
#[allow(
    clippy::expect_used,
    reason = "browser bring-up: a missing canvas or a failed GL start is unrecoverable and must surface loudly in the console"
)]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    use eframe::wasm_bindgen::JsCast as _;

    console_error_panic_hook::set_once();

    wasm_bindgen_futures::spawn_local(async {
        let canvas = web_sys::window()
            .expect("no window")
            .document()
            .expect("no document")
            .get_element_by_id("egui_canvas")
            .expect("missing #egui_canvas element")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#egui_canvas is not a canvas");

        eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|_cc| {
                    Ok(Box::new(app::GuiApp::new(demo::demo_studies())) as Box<dyn eframe::App>)
                }),
            )
            .await
            .expect("failed to start eframe");
    });
}
