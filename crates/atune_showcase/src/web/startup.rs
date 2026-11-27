//! Page startup and renderer initialization.

use std::cell::RefCell;
use std::rc::Rc;

use eframe::{App, WebLogger, WebOptions, WebRunner};
use egui::Theme;
use js_sys::futures;
use log::LevelFilter;
use web_sys::wasm_bindgen::JsCast;
use web_sys::wasm_bindgen::closure::Closure;
use web_sys::{Document, Element, HtmlCanvasElement, Window};

use super::model::WorkerService;
use super::{Dom, Shared, ShowcaseApp, events, query};
use crate::app::{self, Session};
use crate::page::lifecycle;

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
    let (window, document, canvas) = browser_elements()?;
    render_page(&window, &document, canvas).await
}

fn browser_elements() -> Result<(Window, Document, HtmlCanvasElement), String> {
    let window = web_sys::window().ok_or("no window")?;
    window
        .document()
        .ok_or_else(|| "no document".to_owned())
        .and_then(|document| {
            elements(&document, [("atune_canvas", checked::<HtmlCanvasElement>)])
                .map(|[canvas]| (window, document, canvas.unchecked_into()))
        })
}

async fn render_page(
    window: &Window,
    document: &Document,
    canvas: HtmlCanvasElement,
) -> Result<(), String> {
    let BoundSession {
        dom,
        egui_ctx,
        session,
    } = bind_session(window, document)?;
    dom.borrow_mut().sync(&session.borrow());
    dom.borrow_mut()
        .set_controls_enabled(false, &session.borrow());
    start_renderer(canvas.clone(), &session, &dom, &egui_ctx)
        .await
        .and_then(|()| {
            lifecycle::activate(
                || wire_ready(window, document, &canvas, &dom, &egui_ctx),
                || events::wire_controls(document, &dom, &session, &egui_ctx),
                || {
                    dom.borrow_mut()
                        .set_controls_enabled(true, &session.borrow());
                },
            )
        })
}

struct BoundSession {
    dom: Shared<Dom>,
    egui_ctx: Shared<Option<egui::Context>>,
    session: Shared<Session>,
}

fn bind_session(window: &Window, document: &Document) -> Result<BoundSession, String> {
    let dom = Rc::new(RefCell::new(Dom::try_new(document)?));
    let egui_ctx: Shared<Option<egui::Context>> = Rc::new(RefCell::new(None));
    new_session(window, &dom, &egui_ctx).map(|session| BoundSession {
        dom,
        egui_ctx,
        session,
    })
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
    let (mut session, notice) = lifecycle::initial_session(request, reduced_motion)?;
    dom.borrow().notice.replace(notice);
    attach_worker(&mut session, egui_ctx);
    Ok(Rc::new(RefCell::new(session)))
}

fn attach_worker(session: &mut Session, egui_ctx: &Shared<Option<egui::Context>>) {
    if let Some(worker) = WorkerService::new(Rc::clone(egui_ctx)) {
        session.set_model_service(Box::new(worker));
    }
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
        mark_ready_if_enabled(&ready_dom, &ready_document, &ready_canvas, &ready_ctx);
    })
}

fn mark_ready_if_enabled(
    dom: &Shared<Dom>,
    document: &Document,
    canvas: &HtmlCanvasElement,
    ctx: &Shared<Option<egui::Context>>,
) {
    if dom.borrow().controls_enabled {
        mark_ready(document, canvas, ctx);
    }
}

fn mark_ready(
    document: &Document,
    canvas: &HtmlCanvasElement,
    ctx: &Shared<Option<egui::Context>>,
) {
    super::frame::release_focus(document, canvas);
    // The font the drawn frames' text used, for the browser check.
    if let Some(font) = ctx.borrow().as_ref().and_then(app::canvas_font) {
        let _ = canvas.set_attribute("data-canvas-font", &font);
    }
    let _ = canvas.set_attribute("data-atune-ready", "true");
    super::status::post_to_parent(&lifecycle::ready_fields());
}

pub(super) type ElementSpec = (&'static str, fn(Element) -> Option<Element>);

/// Verifies a DOM element's type while keeping its shared base representation.
pub(super) fn checked<T: JsCast>(element: Element) -> Option<Element> {
    element.has_type::<T>().then_some(element)
}

/// Applies the page's ordered lookup to the document.
pub(super) fn elements<const N: usize>(
    document: &Document,
    specs: [ElementSpec; N],
) -> Result<[Element; N], String> {
    lifecycle::required_elements(
        specs,
        |id| document.get_element_by_id(id),
        |check, element| check(element),
    )
}

fn after_two_frames(window: &Window, then: impl FnOnce() + 'static) -> Result<(), String> {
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
