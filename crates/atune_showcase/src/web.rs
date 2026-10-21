//! The browser shell (wasm only): DOM controls, the eframe canvas, and page
//! lifecycle.
//!
//! One [`Session`] drives everything. The semantic controls in `index.html`
//! mutate it between frames; each eframe frame advances it at its pace and
//! paints it; and [`Dom::sync`] copies its state into the readable text, the
//! stats, the formula field, the trial table, the share link, and the
//! machine-readable `data-*` attributes. The page pauses itself when hidden
//! and waits for an explicit Resume.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Duration;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    Document, Element, HtmlButtonElement, HtmlCanvasElement, HtmlInputElement, HtmlSelectElement,
    HtmlTextAreaElement,
};

use crate::app::{self, Pace, Session, View};
use crate::controller::Controller;
use crate::landscape::BrushKind;

mod dom;
mod events;
mod model;
mod query;
mod text;

use self::events::wire_controls;
use self::query::requested;

/// The id the portfolio embed expects in its `wasm-demo-*` messages.
const DEMO_ID: &str = "atune";
/// The build label sent with the portfolio ready message.
const BUILD: &str = concat!("atune ", env!("CARGO_PKG_VERSION"));
/// The largest seed the random-seed button draws, so drawn seeds stay short
/// enough to read and type.
const RANDOM_SEED_LIMIT: f64 = 1_000_000.0;

type Shared<T> = Rc<RefCell<T>>;

/// Starts the live demo on the page's `#atune_canvas`. Called once by the
/// `atune_showcase` binary's `main`.
pub fn start() {
    console_error_panic_hook::set_once();
    // An existing logger is kept; a repeated start's SetLoggerError is ignored.
    let _ = eframe::WebLogger::init(log::LevelFilter::Warn);
    wasm_bindgen_futures::spawn_local(async {
        if let Err(message) = run().await {
            report_startup_error(&message);
        }
    });
}

async fn run() -> Result<(), String> {
    let window = web_sys::window().ok_or("no window")?;
    let document = window.document().ok_or("no document")?;
    let canvas: HtmlCanvasElement = element(&document, "atune_canvas")?;
    let dom = Rc::new(RefCell::new(Dom::new(&document)?));

    let request = requested(&window.location().search().unwrap_or_default());
    let reduced_motion = window
        .match_media("(prefers-reduced-motion: reduce)")
        .ok()
        .flatten()
        .is_some_and(|query| query.matches());
    // The fastest pace by default, reduced motion included: a run then
    // fills in within a few frames rather than animating trial by trial.
    let pace = request.pace.unwrap_or(Pace::Max);
    let controller = Controller::new(request.config).map_err(|error| error.to_string())?;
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
    let session = Rc::new(RefCell::new(session));
    let egui_ctx: Shared<Option<egui::Context>> = Rc::new(RefCell::new(None));
    if let Some(worker) = model::WorkerService::new(Rc::clone(&egui_ctx)) {
        session.borrow_mut().set_model_service(Box::new(worker));
    }

    dom.borrow_mut().sync(&session.borrow());
    wire_controls(&document, &dom, &session, &egui_ctx)?;

    let app_session = Rc::clone(&session);
    let app_dom = Rc::clone(&dom);
    let app_ctx = Rc::clone(&egui_ctx);
    eframe::WebRunner::new()
        .start(
            canvas.clone(),
            eframe::WebOptions::default(),
            Box::new(move |cc| {
                // Hover readings answer at once; the canvas has no other
                // tooltips to delay.
                cc.egui_ctx
                    .all_styles_mut(|style| style.interaction.tooltip_delay = 0.0);
                // The demo kit's colors, and its scheme rather than the
                // system's: `theme.js` also follows an embedding portfolio
                // page and a `#light` or `#dark` fragment.
                cc.egui_ctx
                    .style_mut_of(egui::Theme::Dark, |style| app::apply_kit(style, true));
                cc.egui_ctx
                    .style_mut_of(egui::Theme::Light, |style| app::apply_kit(style, false));
                follow_kit_theme(&cc.egui_ctx);
                app_ctx.replace(Some(cc.egui_ctx.clone()));
                Ok(Box::new(ShowcaseApp {
                    session: app_session,
                    dom: app_dom,
                }) as Box<dyn eframe::App>)
            }),
        )
        .await
        .map_err(|error| format!("the renderer failed to start: {error:?}"))?;

    release_keyboard(&window, &canvas)?;
    after_two_frames(&window, move || {
        release_focus(&document, &canvas);
        let _ = canvas.set_attribute("data-atune-ready", "true");
        post_to_parent(&[("type", "wasm-demo-ready"), ("build", BUILD)]);
    })
}

/// The demo kit's scheme: `window.demoTheme()` from `theme.js`, or `None`
/// when the script is missing, which leaves egui on the system's.
fn kit_theme() -> Option<egui::Theme> {
    let window = web_sys::window()?;
    let scheme = js_sys::Reflect::get(&window, &"demoTheme".into())
        .ok()?
        .dyn_into::<js_sys::Function>()
        .ok()?
        .call0(&window)
        .ok()?
        .as_string()?;
    match scheme.as_str() {
        "dark" => Some(egui::Theme::Dark),
        "light" => Some(egui::Theme::Light),
        _ => None,
    }
}

/// Sets egui's theme to the kit's scheme now and on every `demo-theme`
/// event, which `theme.js` fires when the scheme changes.
fn follow_kit_theme(ctx: &egui::Context) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let apply = {
        let ctx = ctx.clone();
        move || {
            if let Some(theme) = kit_theme() {
                ctx.set_theme(theme);
                ctx.request_repaint();
            }
        }
    };
    apply();
    let on_theme = Closure::<dyn Fn()>::new(apply);
    if window
        .add_event_listener_with_callback("demo-theme", on_theme.as_ref().unchecked_ref())
        .is_ok()
    {
        on_theme.forget();
    }
}

/// eframe makes its canvas tabbable and swallows Tab while the canvas has
/// focus. This demo takes no keyboard input on the canvas (every control is a
/// DOM element), so the canvas leaves the tab order and Tab always moves focus
/// on: no keyboard trap. (`index.html` disables eframe's hidden text input as
/// it is inserted.)
fn release_keyboard(window: &web_sys::Window, canvas: &HtmlCanvasElement) -> Result<(), String> {
    canvas.set_tab_index(-1);
    let canvas = canvas.clone();
    let on_key = Closure::<dyn Fn(web_sys::Event)>::new(move |event: web_sys::Event| {
        let tab = event
            .dyn_ref::<web_sys::KeyboardEvent>()
            .is_some_and(|key| key.key() == "Tab");
        let on_canvas = event
            .target()
            .is_some_and(|target| JsValue::from(target) == JsValue::from(canvas.clone()));
        if tab && on_canvas {
            // Keep the event from eframe's canvas listener, which would
            // prevent the browser's focus move.
            event.stop_propagation();
        }
    });
    window
        .add_event_listener_with_callback_and_bool("keydown", on_key.as_ref().unchecked_ref(), true)
        .map_err(|_| "could not install the keyboard listener")?;
    on_key.forget();
    Ok(())
}

/// eframe's hidden text agent autofocuses on insertion and hands focus to the
/// canvas, where Space and the arrow keys stop scrolling the page. Nothing on
/// the canvas takes keyboard input, so give that startup focus back.
fn release_focus(document: &Document, canvas: &HtmlCanvasElement) {
    let Some(active) = document.active_element() else {
        return;
    };
    let is_canvas = JsValue::from(active.clone()) == JsValue::from(canvas.clone());
    let is_agent = active.tag_name() == "INPUT"
        && active
            .parent_element()
            .is_some_and(|parent| parent.tag_name() == "BODY");
    if (is_canvas || is_agent)
        && let Ok(element) = active.dyn_into::<web_sys::HtmlElement>()
    {
        let _ = element.blur();
    }
}

/// The browser's wall clock in seconds, for the frame's time slices.
fn clock() -> f64 {
    js_sys::Date::now() / 1000.0
}

struct ShowcaseApp {
    session: Shared<Session>,
    dom: Shared<Dom>,
}

impl eframe::App for ShowcaseApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = ui.input(|input| input.time);
        let mut session = self.session.borrow_mut();
        let wait = session.advance_timed(now, &clock);
        let busy = egui::CentralPanel::default()
            .show(ui, |ui| session.show_timed(ui, &clock))
            .inner;
        if let Some(wait) = wait {
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f64(wait));
        }
        if busy {
            ui.ctx().request_repaint();
        }
        self.dom.borrow_mut().sync(&session);
    }
}

/// The page's semantic controls and readable state, plus what has already
/// been written to them.
struct Dom {
    document: Document,
    root: Element,
    stage: Element,
    toggle: HtmlButtonElement,
    step: HtmlButtonElement,
    reset: HtmlButtonElement,
    problem: HtmlSelectElement,
    sampler: HtmlSelectElement,
    scheduler: HtmlSelectElement,
    budget: HtmlInputElement,
    seed: HtmlInputElement,
    random_seed: HtmlButtonElement,
    pace: HtmlInputElement,
    pace_label: Element,
    map: HtmlSelectElement,
    chart: HtmlSelectElement,
    contours: HtmlInputElement,
    custom: Element,
    formula: HtmlTextAreaElement,
    apply: HtmlButtonElement,
    brush: HtmlSelectElement,
    brush_size: HtmlSelectElement,
    formula_error: Element,
    formula_link: Element,
    run_error: Element,
    share: Element,
    copy: HtmlButtonElement,
    copy_status: Element,
    status: Element,
    summary: Element,
    problem_note: Element,
    sampler_note: Element,
    scheduler_note: Element,
    trial_note: Element,
    model_note: Element,
    stat_trials: Element,
    stat_best: Element,
    stat_gap_label: Element,
    stat_gap: Element,
    stat_events_chip: Element,
    stat_events_label: Element,
    stat_events: Element,
    progress: Element,
    canvas: Element,
    rows: Element,
    column_x: Element,
    column_y: Element,
    chart_params: Element,
    /// A sentence about the last seed or trial count that could not be used
    /// as given, shared with the handlers that set it.
    notice: Shared<Option<String>>,
    /// Whether a control has changed anything yet; until then the address
    /// bar keeps the URL the page was opened with.
    user_changed: bool,
    written_formula: Option<String>,
    written_attributes: HashMap<(&'static str, &'static str), String>,
    synced: Option<(u64, u64, u64)>,
    synced_generation: Option<u64>,
    synced_view: Option<(u64, u64, Pace, View, Option<BrushKind>)>,
    rendered: Vec<Element>,
    rendered_generation: u64,
    best_row: Option<usize>,
}

fn element<T: JsCast>(document: &Document, id: &str) -> Result<T, String> {
    document
        .get_element_by_id(id)
        .ok_or_else(|| format!("missing #{id}"))?
        .dyn_into::<T>()
        .map_err(|_| format!("#{id} has the wrong element type"))
}

fn after_two_frames(window: &web_sys::Window, then: impl FnOnce() + 'static) -> Result<(), String> {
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

/// Posts a protocol-1 `wasm-demo-*` message to the embedding page, if any.
fn post_to_parent(fields: &[(&str, &str)]) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let Ok(Some(parent)) = window.parent() else {
        return;
    };
    if JsValue::from(parent.clone()) == JsValue::from(window) {
        return;
    }
    let message = js_sys::Object::new();
    let set = |key: &str, value: JsValue| {
        let _ = js_sys::Reflect::set(&message, &key.into(), &value);
    };
    set("protocol", JsValue::from(1));
    set("id", DEMO_ID.into());
    for (key, value) in fields {
        set(key, (*value).into());
    }
    let _ = parent.post_message(&message, "*");
}

fn report_startup_error(message: &str) {
    web_sys::console::error_1(&format!("atune showcase failed to start: {message}").into());
    if let Some(status) = web_sys::window()
        .and_then(|window| window.document())
        .and_then(|document| document.get_element_by_id("atune-status"))
    {
        // The kit's wording; the cause is in the console line above.
        status.set_text_content(Some(
            "The atune demo is unavailable right now. Reload the page, or open it in a current browser with WebGL2 and WebAssembly enabled.",
        ));
    }
    post_to_parent(&[
        ("type", "wasm-demo-error"),
        ("build", BUILD),
        ("phase", "startup"),
        ("message", message),
    ]);
}
