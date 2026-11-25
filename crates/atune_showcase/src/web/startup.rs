//! Page startup and renderer initialization.

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::futures;
use web_sys::wasm_bindgen::JsCast;
use web_sys::wasm_bindgen::closure::Closure;
use web_sys::{Document, HtmlCanvasElement, Window};

use super::model::WorkerService;
use super::{Dom, Shared, ShowcaseApp, events, query};
use crate::app::{self, Pace, Session};
use crate::controller::Controller;
use eframe::{App, WebLogger, WebOptions, WebRunner};
use egui::Theme;
use log::LevelFilter;

/// Starts the browser showcase and reports asynchronous startup errors on the page.
pub fn start() {
    console_error_panic_hook::set_once();
    // An existing logger is kept; a repeated start's SetLoggerError is ignored.
    let _ = WebLogger::init(LevelFilter::Warn);
    futures::spawn_local(async {
        if let Err(message) = run().await {
            super::status::report_startup_error(&message);
        }
    });
}

async fn run() -> Result<(), String> {
    let window = web_sys::window().ok_or("no window")?;
    let document = window.document().ok_or("no document")?;
    let canvas: HtmlCanvasElement = element(&document, "atune_canvas")?;
    let dom = Rc::new(RefCell::new(Dom::try_new(&document)?));
    let egui_ctx: Shared<Option<egui::Context>> = Rc::new(RefCell::new(None));
    let session = new_session(&window, &dom, &egui_ctx)?;
    dom.borrow_mut().sync(&session.borrow());
    dom.borrow_mut()
        .set_controls_enabled(false, &session.borrow());
    start_renderer(canvas.clone(), &session, &dom, &egui_ctx).await?;
    wire_ready(&window, &document, &canvas, &dom, &egui_ctx)?;
    events::wire_controls(&document, &dom, &session, &egui_ctx)?;
    dom.borrow_mut()
        .set_controls_enabled(true, &session.borrow());
    Ok(())
}

fn new_session(
    window: &Window,
    dom: &Shared<Dom>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<Shared<Session>, String> {
    let request = query::requested(&window.location().search().unwrap_or_default());
    let reduced_motion = window
        .match_media("(prefers-reduced-motion: reduce)")
        .ok()
        .flatten()
        .is_some_and(|query| query.matches());
    // The fastest pace by default, reduced motion included: a run then
    // fills in within a few frames rather than animating trial by trial.
    let pace = request.pace.unwrap_or(Pace::Max);
    let controller = Controller::try_new(request.config).map_err(|error| error.to_string())?;
    let mut session = Session::new(controller, pace, reduced_motion);
    session.view = request.view;
    if let Some(message) = request.formula_problem {
        session.refuse(message);
    }
    if !request.problems.is_empty() {
        dom.borrow()
            .notice
            .replace(Some(request.problems.join(" ")));
    }
    if let Some(worker) = WorkerService::new(Rc::clone(egui_ctx)) {
        session.set_model_service(Box::new(worker));
    }
    Ok(Rc::new(RefCell::new(session)))
}

async fn start_renderer(
    canvas: HtmlCanvasElement,
    session: &Shared<Session>,
    dom: &Shared<Dom>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let app_session = Rc::clone(session);
    let app_dom = Rc::clone(dom);
    let app_ctx = Rc::clone(egui_ctx);
    WebRunner::new()
        .start(
            canvas.clone(),
            WebOptions::default(),
            Box::new(move |cc| {
                // Hover readings answer at once; the canvas has no other
                // tooltips to delay.
                cc.egui_ctx
                    .all_styles_mut(|style| style.interaction.tooltip_delay = 0.0);
                // The demo kit's colors, and its scheme rather than the
                // system's: `theme.js` also follows an embedding portfolio
                // page and a `#light` or `#dark` fragment.
                cc.egui_ctx
                    .style_mut_of(Theme::Dark, |style| app::apply_kit(style, Theme::Dark));
                cc.egui_ctx
                    .style_mut_of(Theme::Light, |style| app::apply_kit(style, Theme::Light));
                // The kit's Inter, as on the page's chrome.
                app::install_fonts(&cc.egui_ctx);
                super::frame::follow_kit_theme(&cc.egui_ctx);
                app_ctx.replace(Some(cc.egui_ctx.clone()));
                Ok(Box::new(ShowcaseApp {
                    session: app_session,
                    dom: app_dom,
                }) as Box<dyn App>)
            }),
        )
        .await
        .map_err(|error| format!("the renderer failed to start: {error:?}"))
}

fn wire_ready(
    window: &Window,
    document: &Document,
    canvas: &HtmlCanvasElement,
    dom: &Shared<Dom>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    super::frame::release_keyboard(window, canvas)?;
    let ready_dom = Rc::clone(dom);
    let ready_document = document.clone();
    let ready_canvas = canvas.clone();
    let ready_ctx = Rc::clone(egui_ctx);
    after_two_frames(window, move || {
        if !ready_dom.borrow().controls_enabled {
            return;
        }
        super::frame::release_focus(&ready_document, &ready_canvas);
        // The font the drawn frames' text used, for the browser check.
        if let Some(font) = ready_ctx.borrow().as_ref().and_then(app::canvas_font) {
            let _ = ready_canvas.set_attribute("data-canvas-font", &font);
        }
        let _ = ready_canvas.set_attribute("data-atune-ready", "true");
        super::status::post_to_parent(&[
            ("type", "wasm-demo-ready"),
            ("build", super::status::BUILD),
        ]);
    })?;

    Ok(())
}

pub(super) fn element<T: JsCast>(document: &Document, id: &str) -> Result<T, String> {
    document
        .get_element_by_id(id)
        .ok_or_else(|| format!("missing #{id}"))?
        .dyn_into::<T>()
        .map_err(|_| format!("#{id} has the wrong element type"))
}

pub(super) fn after_two_frames(
    window: &Window,
    then: impl FnOnce() + 'static,
) -> Result<(), String> {
    let window_inner = window.clone();
    let first = Closure::once_into_js(move || {
        let second = Closure::once_into_js(then);
        let _ = window_inner.request_animation_frame(second.unchecked_ref());
    });
    window
        .request_animation_frame(first.unchecked_ref())
        .map(|_| ())
        .map_err(|_| "could not schedule the readiness frame".to_owned())
}
