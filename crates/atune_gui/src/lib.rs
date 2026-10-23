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
mod findings;
mod geometry;
mod selection;

/// A read-only observation of one study in the viewer's display model.
///
/// The seam other crates use to show a study they own without handing the
/// viewer any mutable optimizer state: build it from a hydrated
/// [`StudySnapshot`](atune_core::study::StudySnapshot), rebuild it whenever the
/// owner takes a new snapshot, and paint it with the viewer's own charts.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyObservation {
    data: data::StudyData,
}

impl StudyObservation {
    /// Builds the display model from one snapshot. `name` labels the study and
    /// `source` describes where the observation came from.
    ///
    /// # Errors
    ///
    /// An importance computation failure.
    pub fn from_snapshot(
        name: impl Into<String>,
        source: impl Into<String>,
        snapshot: &atune_core::study::StudySnapshot,
    ) -> atune::Result<Self> {
        Ok(Self {
            data: data::StudyData::from_snapshot(name.into(), source.into(), snapshot)?,
        })
    }

    /// The observed trials.
    #[must_use]
    pub fn view(&self) -> &atune_core::study::StudyView {
        &self.data.view
    }

    /// Paints the optimization-history chart (objective values and the
    /// best-so-far curve against trial number) into `rect`.
    pub fn paint_history(&self, ui: &egui::Ui, rect: egui::Rect) {
        app::paint_history(ui, rect, &self.data);
    }

    /// Paints the Pareto chart (every trial's two objective values, with the
    /// non-dominated front highlighted) into `rect`. A study without exactly
    /// two objectives shows a note instead.
    pub fn paint_pareto(&self, ui: &egui::Ui, rect: egui::Rect) {
        app::paint_pareto(ui, rect, &self.data);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn visual_capture_requested() -> bool {
    std::env::var_os("EFRAME_SCREENSHOT_TO").is_some()
}

#[cfg(not(target_arch = "wasm32"))]
fn native_frame_is_painted(completed_frames: u64) -> bool {
    completed_frames > 0
}

fn readiness_trial(selection: &selection::Selection) -> String {
    match selection.view {
        selection::ViewKind::Bands => selection.band_trial.to_string(),
        _ => "-".to_owned(),
    }
}

fn readiness_param(selection: &selection::Selection) -> String {
    match selection.view {
        selection::ViewKind::Slice | selection::ViewKind::Growth => selection.parameter.clone(),
        _ => "-".to_owned(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct NativeReadinessApp {
    inner: Box<dyn eframe::App>,
    view: String,
    study: usize,
    trial: String,
    param: String,
    announced: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl eframe::App for NativeReadinessApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.inner.ui(ui, frame);
        // egui increments this counter only after run_ui returns. Therefore
        // observing one completed frame proves that the app reached a paint
        // boundary; the harness still validates the resulting PNG contents.
        if !self.announced && native_frame_is_painted(ui.ctx().cumulative_frame_nr()) {
            eprintln!(
                "ATUNE_GUI_READY view={} study={} trial={} param={} frame=1",
                self.view, self.study, self.trial, self.param
            );
            self.announced = true;
        }
    }
}

/// Applies the viewer's widget look, then the settings needed by
/// deterministic visual evidence runs. Ordinary launches retain eframe's
/// existing theme, scale, and animation defaults.
fn configure_context(ctx: &egui::Context, visual_capture: bool) {
    keep_widget_look(ctx);
    if !visual_capture {
        return;
    }
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_pixels_per_point(1.0);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        style.animation_time = 0.0;
        style.scroll_animation = egui::style::ScrollAnimation::none();
    });
}

/// Keeps the sidebar's widgets as they were drawn before egui 0.37.
///
/// egui 0.37 made buttons roomier and corners rounder ("Some style tweaks:
/// roomier buttons and a larger corner radius", egui PRs 8617 and 8445): the
/// button padding grew from 4 x 1 to 8 x 2 points, the interaction height
/// from 18 to 20 points, widget corner radii from 2-3 to 4-6 points, and the
/// dark theme's buttons got darker fills and brighter text. These are the
/// egui 0.35 defaults, for both themes, so the native viewer and the browser
/// gallery keep their layout and their visual evidence.
fn keep_widget_look(ctx: &egui::Context) {
    use egui::{Color32, CornerRadius, Stroke};
    ctx.all_styles_mut(|style| {
        style.spacing.button_padding = egui::vec2(4.0, 1.0);
        style.spacing.interact_size = egui::vec2(40.0, 18.0);
        let widgets = &mut style.visuals.widgets;
        widgets.noninteractive.corner_radius = CornerRadius::same(2);
        widgets.inactive.corner_radius = CornerRadius::same(2);
        widgets.hovered.corner_radius = CornerRadius::same(3);
        widgets.active.corner_radius = CornerRadius::same(2);
        widgets.open.corner_radius = CornerRadius::same(2);
    });
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        let widgets = &mut style.visuals.widgets;
        widgets.inactive.weak_bg_fill = Color32::from_gray(60);
        widgets.inactive.fg_stroke = Stroke::new(1.0, Color32::from_gray(180));
        widgets.hovered.weak_bg_fill = Color32::from_gray(70);
        widgets.hovered.fg_stroke = Stroke::new(1.5, Color32::from_gray(240));
        widgets.active.weak_bg_fill = Color32::from_gray(55);
    });
}

/// Runs the native desktop viewer until the window is closed.
///
/// `spec` optionally names a study to load (an
/// [`open_storage_read_only`](atune::open_storage_read_only) spec — a local
/// journal/`SQLite` path or supported remote observer URL. `None` opens the
/// bundled deterministic demo. An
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
    let selection = selection::Selection::from_native_env(&studies)
        .map_err(|error| Box::new(error) as Box<dyn std::error::Error>)?
        .unwrap_or_default();
    let visual_capture = visual_capture_requested();

    let mut native_options = eframe::NativeOptions::default();
    if visual_capture {
        native_options.viewport = egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([1280.0, 800.0])
            .with_max_inner_size([1280.0, 800.0])
            .with_resizable(false)
            .with_app_id("atune-study-viewer-visual");
        native_options.persist_window = false;
        native_options.glow_options.vsync = false;
        native_options.dithering = false;
    }

    Ok(eframe::run_native(
        "atune study viewer",
        native_options,
        Box::new(move |cc| {
            configure_context(&cc.egui_ctx, visual_capture);
            let selected_view = selection.view.slug().to_owned();
            let selected_study = selection.study;
            let selected_trial = readiness_trial(&selection);
            let selected_param = readiness_param(&selection);
            let app = if selection == selection::Selection::default() {
                app::GuiApp::new(studies)
            } else {
                app::GuiApp::new_with_selection(studies, selection)
            };
            if visual_capture {
                Ok(Box::new(NativeReadinessApp {
                    inner: Box::new(app),
                    view: selected_view,
                    study: selected_study,
                    trial: selected_trial,
                    param: selected_param,
                    announced: false,
                }) as Box<dyn eframe::App>)
            } else {
                Ok(Box::new(app) as Box<dyn eframe::App>)
            }
        }),
    )?)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod native_readiness_tests {
    use super::native_frame_is_painted;

    #[test]
    fn readiness_requires_a_completed_frame() {
        assert!(!native_frame_is_painted(0));
        assert!(native_frame_is_painted(1));
    }
}

/// Resolves the native startup data without opening a window.
#[cfg(not(target_arch = "wasm32"))]
fn studies_for_spec(spec: Option<&str>) -> atune::Result<Vec<data::StudyData>> {
    match spec {
        Some(spec) => Ok(vec![data::StudyData::load(spec)?]),
        None if visual_capture_requested() => {
            if let Some(fixture) = std::env::var_os("ATUNE_GUI_VISUAL_FIXTURE") {
                let fixture = fixture.to_str().ok_or_else(|| {
                    atune_core::error::Error::Unsupported(
                        "ATUNE_GUI_VISUAL_FIXTURE is not valid UTF-8".to_owned(),
                    )
                })?;
                return demo::visual_edge_studies(fixture).ok_or_else(|| {
                    atune_core::error::Error::Unsupported(format!(
                        "unknown ATUNE_GUI_VISUAL_FIXTURE `{fixture}`"
                    ))
                });
            }
            Ok(demo::demo_studies())
        }
        None => Ok(demo::demo_studies()),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::studies_for_spec;

    #[test]
    fn explicit_storage_failure_is_not_replaced_with_demo_data() {
        studies_for_spec(Some("unsupported.storage-kind"))
            .expect_err("unsupported storage spec must fail");
    }

    #[test]
    fn missing_journal_is_not_created_by_the_read_loader() {
        let path = std::env::temp_dir().join(format!(
            "atune-gui-observer-missing-{}-{}.atj",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock")
                .as_nanos()
        ));
        let spec = path.to_str().expect("utf-8 temp path");
        studies_for_spec(Some(spec)).expect_err("missing journal must fail");
        assert!(
            !path.exists(),
            "GUI observer opening never creates a journal"
        );
    }

    #[test]
    fn absent_storage_spec_keeps_demo_mode() {
        assert!(studies_for_spec(None).is_ok_and(|studies| !studies.is_empty()));
    }
}

/// The fixture gallery's browser entry: mounts the eframe app on the
/// `#egui_canvas` element and renders the embedded deterministic studies.
///
/// Explicit, never a `#[wasm_bindgen(start)]` hook: the `atune_gui_gallery`
/// binary calls it from `main`, and any other crate linking this library keeps
/// its own single entry point.
///
/// # Panics
///
/// When the page has no `#egui_canvas` canvas or the renderer cannot start;
/// both are unrecoverable bring-up failures reported in the browser console.
#[cfg(target_arch = "wasm32")]
#[expect(
    clippy::expect_used,
    reason = "browser bring-up: a missing canvas or a failed GL start is unrecoverable and must surface loudly in the console"
)]
pub fn start_gallery() {
    use eframe::wasm_bindgen::JsCast as _;
    use eframe::wasm_bindgen::closure::Closure;

    console_error_panic_hook::set_once();
    // eframe emits renderer failures through `log`. Install its browser
    // bridge before starting WebRunner so those failures reach the captured
    // console. An existing logger is preserved: repeated startup returns a
    // SetLoggerError, which is deliberately consumed rather than panicking.
    let _ = eframe::WebLogger::init(log::LevelFilter::Debug);

    wasm_bindgen_futures::spawn_local(async {
        let canvas = web_sys::window()
            .expect("no window")
            .document()
            .expect("no document")
            .get_element_by_id("egui_canvas")
            .expect("missing #egui_canvas element")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#egui_canvas is not a canvas");

        let location = eframe::web::web_location();
        let studies = demo::demo_studies();
        let visual_capture = location
            .query_map
            .keys()
            .any(|key| matches!(key.as_str(), "view" | "study" | "trial" | "param"));
        let selection = match selection::Selection::from_map(&location.query_map, &studies) {
            Ok(selection) => selection.unwrap_or_default(),
            Err(error) => {
                let message = format!("invalid atune_gui selection: {error}");
                web_sys::console::error_1(&message.clone().into());
                // A malformed view/study/argument route is a rejected browser
                // input. Do not start a different (history) view and make the
                // requested URL look successful; leave a machine-readable
                // diagnostic on the canvas for the harness and browser tools.
                let _ = canvas.set_attribute("data-atune-selection-error", &message);
                return;
            }
        };
        let view_slug = selection.view.slug().to_owned();
        let study_index = selection.study.to_string();
        let trial = readiness_trial(&selection);
        let param = readiness_param(&selection);
        let mut web_options = eframe::WebOptions::default();
        if visual_capture {
            web_options.webgl_context_option = eframe::WebGlContextOption::WebGl2;
            web_options.dithering = false;
            web_options.max_fps = Some(60);
        }

        eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(move |cc| {
                    configure_context(&cc.egui_ctx, visual_capture);
                    Ok(
                        Box::new(app::GuiApp::new_with_selection(studies, selection))
                            as Box<dyn eframe::App>,
                    )
                }),
            )
            .await
            .expect("failed to start eframe");

        // Wait for two browser animation frames after the runner starts. The
        // first gives eframe's initial repaint a chance to reach WebGL; the
        // second publishes readiness only after that paint boundary.
        let ready = Closure::once_into_js(move || {
            let ready = Closure::once_into_js(move || {
                let _ = web_sys::window()
                    .and_then(|window| window.document())
                    .and_then(|document| document.get_element_by_id("egui_canvas"))
                    .and_then(|canvas| {
                        canvas.set_attribute("data-atune-ready", "true").ok()?;
                        canvas.set_attribute("data-atune-view", &view_slug).ok()?;
                        canvas
                            .set_attribute("data-atune-study", &study_index)
                            .ok()?;
                        canvas.set_attribute("data-atune-trial", &trial).ok()?;
                        canvas.set_attribute("data-atune-param", &param).ok()
                    });
            });
            web_sys::window()
                .expect("no window")
                .request_animation_frame(ready.unchecked_ref())
                .expect("failed to schedule readiness frame");
        });
        web_sys::window()
            .expect("no window")
            .request_animation_frame(ready.unchecked_ref())
            .expect("failed to schedule readiness frame");
    });
}

#[cfg(test)]
mod widget_look_tests {
    use super::configure_context;

    #[test]
    fn both_themes_keep_the_pre_0_37_widget_metrics() {
        let ctx = egui::Context::default();
        configure_context(&ctx, false);
        for theme in [egui::Theme::Dark, egui::Theme::Light] {
            let style = ctx.style_of(theme);
            assert_eq!(
                style.spacing.button_padding,
                egui::vec2(4.0, 1.0),
                "{theme:?}"
            );
            assert_eq!(
                style.spacing.interact_size,
                egui::vec2(40.0, 18.0),
                "{theme:?}"
            );
            let widgets = &style.visuals.widgets;
            assert_eq!(widgets.inactive.corner_radius, egui::CornerRadius::same(2));
            assert_eq!(widgets.hovered.corner_radius, egui::CornerRadius::same(3));
        }
        let dark = ctx.style_of(egui::Theme::Dark);
        assert_eq!(
            dark.visuals.widgets.inactive.weak_bg_fill,
            egui::Color32::from_gray(60)
        );
        let light = ctx.style_of(egui::Theme::Light);
        assert_eq!(
            light.visuals.widgets.inactive.weak_bg_fill,
            egui::Visuals::light().widgets.inactive.weak_bg_fill,
            "the light theme's fills did not change"
        );
    }
}
