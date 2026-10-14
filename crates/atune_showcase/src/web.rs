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
use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    Document, Element, HtmlButtonElement, HtmlCanvasElement, HtmlInputElement, HtmlSelectElement,
    HtmlTextAreaElement,
};

use crate::app::{self, Pace, Session, View, compact};
use crate::belief::{self, ModelMap};
use crate::chart::ChartKind;
use crate::controller::{
    Controller, MIN_BUDGET, PauseReason, RunConfig, SamplerChoice, SchedulerChoice, Status,
    TrialOrigin, TrialOutcome, TrialRecord, clamp_budget,
};
use crate::landscape::{self, BrushKind, BrushSize, Landscape};
use crate::problem::Problem;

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

/// What the page's query asked for, with a sentence for each value it could
/// not use.
struct Requested {
    config: RunConfig,
    pace: Option<Pace>,
    view: View,
    /// Why the link's formula was not used, for the formula panel.
    formula_problem: Option<String>,
    /// Why another value was not used as given, for the run panel.
    problems: Vec<String>,
}

/// Reads the run and view from the query keys the share link writes:
/// `function`, `f`, `sampler`, `scheduler`, `seed`, `trials`, `pace`, `map`,
/// `chart` and `contours`. Without a `function` key the page runs `CartPole`
/// every other key keeps its default from before. None of them is a gallery key (`view`, `study`,
/// `trial`, `param`), which `index.html` forwards to the gallery.
fn requested(search: &str) -> Requested {
    // `URLSearchParams` reads `+` as a space, as the form encoding that
    // shared links may use does; the page's own links escape it.
    let query = web_sys::UrlSearchParams::new_with_str(search).ok();
    let first = |key: &str| query.as_ref().and_then(|query| query.get(key));
    let mut problems = Vec::new();
    let mut formula_problem = None;
    let problem = match first("function").as_deref() {
        Some(Problem::CUSTOM_SLUG) => {
            let landscape = match first("f").as_deref().map(Landscape::parse) {
                None => Landscape::default_landscape(),
                Some(Ok(landscape)) => landscape,
                Some(Err(message)) => {
                    formula_problem = Some(format!("The link's formula was not used: {message}"));
                    Landscape::default_landscape()
                }
            };
            Problem::custom(landscape)
        }
        slug => known(
            "function",
            slug.map(str::to_owned),
            Problem::from_slug,
            &mut problems,
        )
        .unwrap_or(Problem::Cartpole),
    };
    let sampler = known(
        "sampler",
        first("sampler"),
        SamplerChoice::from_slug,
        &mut problems,
    )
    .unwrap_or(SamplerChoice::Tpe);
    let scheduler = known(
        "scheduler",
        first("scheduler"),
        SchedulerChoice::from_slug,
        &mut problems,
    )
    .unwrap_or(SchedulerChoice::None);
    let mut config = RunConfig::demo(problem, sampler, scheduler);
    if let Some(text) = first("seed") {
        match parse_seed(&text) {
            Some(seed) => config = config.with_seed(seed),
            None => problems.push(format!(
                "The link's seed {text:?} was not used: {}",
                seed_rule()
            )),
        }
    }
    if let Some(text) = first("trials") {
        match text.trim().parse::<u64>() {
            Ok(trials) => {
                config = config.with_budget(trials);
                if config.budget != trials {
                    problems.push(format!(
                        "The link asked for {trials} trials; a run takes at least {MIN_BUDGET}, so this one takes {}.",
                        config.budget
                    ));
                }
            }
            Err(_) => problems.push(format!(
                "The link's trial count {text:?} was not used: {}",
                budget_rule()
            )),
        }
    }
    let defaults = View::default();
    let view = View {
        map: known(
            "model map",
            first("map"),
            ModelMap::from_slug,
            &mut problems,
        )
        .unwrap_or(defaults.map),
        chart: known("chart", first("chart"), ChartKind::from_slug, &mut problems)
            .unwrap_or(defaults.chart),
        contours: first("contours").map_or(defaults.contours, |text| {
            !matches!(text.as_str(), "0" | "off" | "false" | "no")
        }),
    };
    let pace = known("speed", first("pace"), Pace::from_slug, &mut problems);
    Requested {
        config,
        pace,
        view,
        formula_problem,
        problems,
    }
}

/// Parses a query value with `parse`, adding a sentence to `problems` when a
/// value is present but not one the page offers.
fn known<T>(
    what: &str,
    text: Option<String>,
    parse: impl Fn(&str) -> Option<T>,
    problems: &mut Vec<String>,
) -> Option<T> {
    let text = text?;
    let parsed = parse(&text);
    if parsed.is_none() {
        problems.push(format!(
            "The link's {what} {text:?} was not used: the page offers no such {what}."
        ));
    }
    parsed
}

fn parse_seed(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

fn seed_rule() -> String {
    format!("a seed is a whole number from 0 to {}.", u64::MAX)
}

fn budget_rule() -> String {
    format!("a run takes a whole number of trials, at least {MIN_BUDGET}.")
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

fn wire_controls(
    document: &Document,
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = |action: Box<dyn Fn(&mut Session)>| handler(dom, session, egui_ctx, action);
    let notice = Rc::clone(&dom.borrow().notice);

    let toggle = act(Box::new(|session| {
        let controller = &mut session.controller;
        if controller.status() == &Status::Running {
            controller.pause(PauseReason::User);
        } else {
            controller.start();
        }
    }));
    listen(&dom.borrow().toggle, "click", toggle)?;
    let step = act(Box::new(|session| {
        session.controller.step();
    }));
    listen(&dom.borrow().step, "click", step)?;
    let reset = act(Box::new(|session| {
        if let Err(error) = session.controller.reset() {
            web_sys::console::error_1(&format!("reset failed: {error}").into());
        }
    }));
    listen(&dom.borrow().reset, "click", reset)?;

    // Any of the three run selects resets the run to the combination they
    // show together; the custom choice runs the session's custom function.
    for select in [
        dom.borrow().problem.clone(),
        dom.borrow().sampler.clone(),
        dom.borrow().scheduler.clone(),
    ] {
        let (problem, sampler, scheduler) = {
            let dom = dom.borrow();
            (
                dom.problem.clone(),
                dom.sampler.clone(),
                dom.scheduler.clone(),
            )
        };
        let reconfigure = act(Box::new(move |session| {
            let slug = problem.value();
            let chosen = if slug == Problem::CUSTOM_SLUG {
                Some(Problem::Custom(Arc::clone(session.custom())))
            } else {
                Problem::from_slug(&slug)
            };
            let (Some(problem), Some(sampler), Some(scheduler)) = (
                chosen,
                SamplerChoice::from_slug(&sampler.value()),
                SchedulerChoice::from_slug(&scheduler.value()),
            ) else {
                return;
            };
            if let Err(error) = session.controller.reconfigure(problem, sampler, scheduler) {
                web_sys::console::error_1(&format!("switching the run failed: {error}").into());
            }
        }));
        listen(&select, "change", reconfigure)?;
    }
    wire_run(dom, session, egui_ctx, &notice)?;
    wire_view(dom, session, egui_ctx)?;
    wire_custom(dom, session, egui_ctx)?;
    wire_share(dom)?;

    let hidden_document = document.clone();
    let hidden = act(Box::new(move |session| {
        if hidden_document.visibility_state() == web_sys::VisibilityState::Hidden {
            session.controller.pause(PauseReason::Hidden);
        }
    }));
    listen(document, "visibilitychange", hidden)
}

/// The trial budget and seed fields and the random-seed button. A committed
/// change restarts the run with it; a value that cannot be used puts the
/// field back and says why.
fn wire_run(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
    notice: &Shared<Option<String>>,
) -> Result<(), String> {
    let act = |action: Box<dyn Fn(&mut Session)>| handler(dom, session, egui_ctx, action);
    let restart = |session: &mut Session, config: RunConfig| {
        if let Err(error) = session.controller.apply(config) {
            web_sys::console::error_1(&format!("restarting the run failed: {error}").into());
        }
    };

    let (budget_input, budget_notice) = (dom.borrow().budget.clone(), Rc::clone(notice));
    let budget = act(Box::new(move |session| {
        let current = session.controller.config().clone();
        let text = budget_input.value();
        let message = match text.trim().parse::<u64>() {
            Ok(trials) => {
                let clamped = clamp_budget(trials);
                if clamped != current.budget {
                    restart(session, current.with_budget(trials));
                }
                (clamped != trials).then(|| {
                    format!(
                        "A run takes at least {MIN_BUDGET} trials, so {trials} became {clamped}."
                    )
                })
            }
            Err(_) => Some(format!("{text:?} was not used: {}", budget_rule())),
        };
        budget_input.set_value(&session.controller.config().budget.to_string());
        budget_notice.replace(message);
    }));
    listen(&dom.borrow().budget, "change", budget)?;

    let (seed_input, seed_notice) = (dom.borrow().seed.clone(), Rc::clone(notice));
    let seed = act(Box::new(move |session| {
        let current = session.controller.config().clone();
        let text = seed_input.value();
        let message = match parse_seed(&text) {
            Some(seed) => {
                if seed != current.seed {
                    restart(session, current.with_seed(seed));
                }
                None
            }
            None => Some(format!("{text:?} was not used: {}", seed_rule())),
        };
        seed_input.set_value(&session.controller.config().seed.to_string());
        seed_notice.replace(message);
    }));
    listen(&dom.borrow().seed, "change", seed)?;

    let (random_input, random_notice) = (dom.borrow().seed.clone(), Rc::clone(notice));
    let random = act(Box::new(move |session| {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Math.random() is in [0, 1), so the product is a whole number below the limit"
        )]
        let seed = (js_sys::Math::random() * RANDOM_SEED_LIMIT).floor() as u64;
        let current = session.controller.config().clone();
        restart(session, current.with_seed(seed));
        random_input.set_value(&session.controller.config().seed.to_string());
        random_notice.replace(None);
    }));
    listen(&dom.borrow().random_seed, "click", random)
}

/// The speed slider and the view controls; none of them resets the run.
fn wire_view(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = |action: Box<dyn Fn(&mut Session)>| handler(dom, session, egui_ctx, action);
    let pace_input = dom.borrow().pace.clone();
    let pace = act(Box::new(move |session| {
        if let Some(pace) = pace_input
            .value()
            .parse::<usize>()
            .ok()
            .and_then(|index| Pace::ALL.get(index))
        {
            session.pace = *pace;
        }
    }));
    listen(&dom.borrow().pace, "input", pace)?;
    let map_select = dom.borrow().map.clone();
    let map = act(Box::new(move |session| {
        if let Some(map) = ModelMap::from_slug(&map_select.value()) {
            session.view.map = map;
        }
    }));
    listen(&dom.borrow().map, "change", map)?;
    let chart_select = dom.borrow().chart.clone();
    let chart = act(Box::new(move |session| {
        if let Some(chart) = ChartKind::from_slug(&chart_select.value()) {
            session.view.chart = chart;
        }
    }));
    listen(&dom.borrow().chart, "change", chart)?;
    let contours_box = dom.borrow().contours.clone();
    let contours = act(Box::new(move |session| {
        session.view.contours = contours_box.checked();
    }));
    listen(&dom.borrow().contours, "change", contours)
}

/// The copy button: writes the share link's absolute URL to the clipboard
/// and says whether that worked.
fn wire_share(dom: &Shared<Dom>) -> Result<(), String> {
    let (link, status) = {
        let dom = dom.borrow();
        (dom.share.clone(), dom.copy_status.clone())
    };
    listen(&dom.borrow().copy, "click", move || {
        let url = link
            .dyn_ref::<web_sys::HtmlAnchorElement>()
            .map(web_sys::HtmlAnchorElement::href)
            .unwrap_or_default();
        let status = status.clone();
        let Some(navigator) = web_sys::window().map(|window| window.navigator()) else {
            return;
        };
        // `navigator.clipboard` is missing outside secure contexts.
        let has_clipboard = js_sys::Reflect::get(&navigator, &"clipboard".into())
            .is_ok_and(|clipboard| !clipboard.is_undefined());
        if !has_clipboard {
            status.set_text_content(Some(
                "This page cannot write to the clipboard; copy the link instead.",
            ));
            return;
        }
        let promise = navigator.clipboard().write_text(&url);
        wasm_bindgen_futures::spawn_local(async move {
            let text = match wasm_bindgen_futures::JsFuture::from(promise).await {
                Ok(_) => "Link copied.",
                Err(_) => "The browser refused the clipboard; copy the link instead.",
            };
            status.set_text_content(Some(text));
        });
    })
}

/// Wraps `action` as a control handler. Every handler mutates the session
/// between frames, then refreshes the DOM and asks for a frame. Stale work
/// cannot run after a Reset: the frame loop advances only a Running
/// controller, and Reset leaves it Ready.
fn handler(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
    action: Box<dyn Fn(&mut Session)>,
) -> impl Fn() + 'static {
    let dom = Rc::clone(dom);
    let session = Rc::clone(session);
    let egui_ctx = Rc::clone(egui_ctx);
    move || {
        action(&mut session.borrow_mut());
        let mut dom = dom.borrow_mut();
        dom.user_changed = true;
        dom.sync(&session.borrow());
        if let Some(ctx) = egui_ctx.borrow().as_ref() {
            ctx.request_repaint();
        }
    }
}

/// The custom function's panel: Apply (or Ctrl+Enter in the field) and the
/// brush selects.
fn wire_custom(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = |action: Box<dyn Fn(&mut Session)>| handler(dom, session, egui_ctx, action);
    // Apply compiles the field and runs it as the custom function; a formula
    // that does not compile leaves the run and the field as they are.
    let formula = dom.borrow().formula.clone();
    let apply = act(Box::new(move |session| {
        match Landscape::parse(&formula.value()) {
            Ok(landscape) => {
                if let Err(error) = session.set_custom(landscape) {
                    web_sys::console::error_1(&format!("switching the run failed: {error}").into());
                }
            }
            Err(message) => session.refuse(message),
        }
    }));
    let apply = Rc::new(apply);
    let on_click = Rc::clone(&apply);
    listen(&dom.borrow().apply, "click", move || on_click())?;
    // Ctrl+Enter (or Cmd+Enter) in the field applies too.
    let on_key = Closure::<dyn Fn(web_sys::Event)>::new(move |event: web_sys::Event| {
        if let Some(key) = event.dyn_ref::<web_sys::KeyboardEvent>()
            && key.key() == "Enter"
            && (key.ctrl_key() || key.meta_key())
        {
            event.prevent_default();
            apply();
        }
    });
    dom.borrow()
        .formula
        .add_event_listener_with_callback("keydown", on_key.as_ref().unchecked_ref())
        .map_err(|_| "could not listen for keydown")?;
    on_key.forget();

    let brush_select = dom.borrow().brush.clone();
    let brush = act(Box::new(move |session| {
        session.brush.kind = BrushKind::from_slug(&brush_select.value());
    }));
    listen(&dom.borrow().brush, "change", brush)?;
    let size_select = dom.borrow().brush_size.clone();
    let size = act(Box::new(move |session| {
        if let Some(size) = BrushSize::from_slug(&size_select.value()) {
            session.brush.size = size;
        }
    }));
    listen(&dom.borrow().brush_size, "change", size)
}

fn listen(
    target: &web_sys::EventTarget,
    event: &str,
    handler: impl Fn() + 'static,
) -> Result<(), String> {
    let closure = Closure::<dyn Fn()>::new(handler);
    target
        .add_event_listener_with_callback(event, closure.as_ref().unchecked_ref())
        .map_err(|_| format!("could not listen for {event}"))?;
    // The controls live as long as the page.
    closure.forget();
    Ok(())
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
    synced_view: Option<(u64, u64, Pace, View)>,
    rendered: Vec<Element>,
    rendered_generation: u64,
    best_row: Option<usize>,
}

impl Dom {
    fn new(document: &Document) -> Result<Self, String> {
        Ok(Self {
            document: document.clone(),
            root: element(document, "atune-showcase")?,
            stage: element(document, "atune-stage")?,
            toggle: element(document, "atune-toggle")?,
            step: element(document, "atune-step")?,
            reset: element(document, "atune-reset")?,
            problem: element(document, "atune-function")?,
            sampler: element(document, "atune-sampler")?,
            scheduler: element(document, "atune-scheduler")?,
            budget: element(document, "atune-budget")?,
            seed: element(document, "atune-seed")?,
            random_seed: element(document, "atune-random-seed")?,
            pace: element(document, "atune-pace")?,
            pace_label: element(document, "atune-pace-label")?,
            map: element(document, "atune-map")?,
            chart: element(document, "atune-chart")?,
            contours: element(document, "atune-contours")?,
            custom: element(document, "atune-custom")?,
            formula: element(document, "atune-formula")?,
            apply: element(document, "atune-apply")?,
            brush: element(document, "atune-brush")?,
            brush_size: element(document, "atune-brush-size")?,
            formula_error: element(document, "atune-formula-error")?,
            formula_link: element(document, "atune-formula-link")?,
            run_error: element(document, "atune-run-error")?,
            share: element(document, "atune-share")?,
            copy: element(document, "atune-copy")?,
            copy_status: element(document, "atune-copy-status")?,
            status: element(document, "atune-status")?,
            summary: element(document, "atune-summary")?,
            problem_note: element(document, "atune-function-note")?,
            sampler_note: element(document, "atune-sampler-note")?,
            scheduler_note: element(document, "atune-scheduler-note")?,
            trial_note: element(document, "atune-trial-note")?,
            model_note: element(document, "atune-model-note")?,
            stat_trials: element(document, "atune-stat-trials")?,
            stat_best: element(document, "atune-stat-best")?,
            stat_gap_label: element(document, "atune-stat-gap-label")?,
            stat_gap: element(document, "atune-stat-gap")?,
            stat_events_chip: element(document, "atune-stat-events-chip")?,
            stat_events_label: element(document, "atune-stat-events-label")?,
            stat_events: element(document, "atune-stat-events")?,
            progress: element(document, "atune-progress")?,
            canvas: element(document, "atune_canvas")?,
            rows: element(document, "atune-trials")?,
            column_x: element(document, "atune-column-x")?,
            column_y: element(document, "atune-column-y")?,
            chart_params: element(document, "atune-chart-params")?,
            notice: Rc::new(RefCell::new(None)),
            user_changed: false,
            written_formula: None,
            written_attributes: HashMap::new(),
            synced: None,
            synced_generation: None,
            synced_view: None,
            rendered: Vec::new(),
            rendered_generation: 0,
            best_row: None,
        })
    }

    /// Sets `name` on the root (`target` "root"), the stage ("stage") or the
    /// canvas ("canvas") unless it already holds `value`.
    fn attribute(&mut self, target: &'static str, name: &'static str, value: String) {
        if self.written_attributes.get(&(target, name)) == Some(&value) {
            return;
        }
        let node = match target {
            "stage" => &self.stage,
            "canvas" => &self.canvas,
            _ => &self.root,
        };
        let _ = node.set_attribute(name, &value);
        self.written_attributes.insert((target, name), value);
    }

    /// Copies the session into the page: the run state when the controller
    /// changed, so the live region announces only real changes, and the view
    /// state (painted geometry, model progress) every frame, writing only
    /// what differs.
    fn sync(&mut self, session: &Session) {
        let controller = &session.controller;
        if self.synced_generation != Some(controller.generation()) {
            self.synced_generation = Some(controller.generation());
            self.sync_inputs(controller);
        }
        let key = (
            controller.generation(),
            controller.revision(),
            session.edits(),
        );
        if self.synced != Some(key) {
            self.synced = Some(key);
            self.sync_run(session);
        }
        self.sync_view(session);
    }

    /// Writes the run's configuration into the controls. Runs only when the
    /// run itself changes, so it never overwrites a field being typed in.
    fn sync_inputs(&self, controller: &Controller) {
        let config = controller.config();
        self.problem.set_value(config.problem.slug());
        self.sampler.set_value(config.sampler.slug());
        self.scheduler.set_value(config.scheduler.slug());
        self.budget.set_value(&config.budget.to_string());
        self.seed.set_value(&config.seed.to_string());
        let _ = self
            .progress
            .set_attribute("max", &config.budget.to_string());
        // The table keeps its `x` and `y` columns; for CartPole the
        // headers and the chart option also say what the parameters are.
        let [column_x, column_y, chart] = match config.problem.bounds() {
            [bx, by] if config.problem.is_learner() => [
                format!("x: {}", bx.label),
                format!("y: {}", by.label),
                "log10 step size and noise".to_owned(),
            ],
            _ => ["x".to_owned(), "y".to_owned(), "x and y".to_owned()],
        };
        self.column_x.set_text_content(Some(&column_x));
        self.column_y.set_text_content(Some(&column_y));
        self.chart_params.set_text_content(Some(&chart));
    }

    fn sync_run(&mut self, session: &Session) {
        self.sync_custom(session);
        let controller = &session.controller;
        let config = controller.config();
        let done = controller.records().len();
        let status = controller.status();

        let (label, toggle_enabled) = match status {
            Status::Ready => ("Start", true),
            Status::Running => ("Pause", true),
            Status::Paused(_) => ("Resume", true),
            Status::Done => ("Done", false),
            Status::Failed(_) => ("Stopped", false),
        };
        self.toggle.set_text_content(Some(label));
        self.toggle.set_disabled(!toggle_enabled);
        self.step
            .set_disabled(!matches!(status, Status::Ready | Status::Paused(_)));
        self.reset
            .set_disabled(status == &Status::Ready && done == 0);
        let problem = &config.problem;
        let note = if problem.landscape().is_some() || problem.is_learner() {
            problem.description().into_owned()
        } else {
            format!("{} {}.", problem.description(), problem.formula())
        };
        self.problem_note.set_text_content(Some(&note));
        self.sampler_note
            .set_text_content(Some(&config.sampler_note()));
        self.scheduler_note
            .set_text_content(Some(&config.scheduler_note()));
        self.trial_note.set_text_content(Some(&config.trial_note()));

        // The running sentence has no trial count, so the live region speaks
        // on state changes and manual steps, not on every trial.
        let text = status_sentence(controller);
        if self.status.text_content().as_deref() != Some(text.as_str()) {
            self.status.set_text_content(Some(&text));
        }
        self.summary
            .set_text_content(Some(&summary_sentence(controller)));
        self.sync_stats(controller);
        self.sync_rows(controller);

        let attrs = [
            ("data-state", status.slug().to_owned()),
            ("data-run", config.key()),
            ("data-function", config.problem.slug().to_owned()),
            ("data-sampler", config.sampler.slug().to_owned()),
            ("data-scheduler", config.scheduler.slug().to_owned()),
            ("data-seed", config.seed.to_string()),
            ("data-budget", config.budget.to_string()),
            ("data-trials", done.to_string()),
            ("data-generation", controller.generation().to_string()),
            (
                "data-digest",
                format!("{:016x}", controller.sequence_digest()),
            ),
            (
                "data-best",
                controller
                    .best()
                    .map_or_else(String::new, |best| format!("{:?}", best.value)),
            ),
        ];
        for (name, value) in attrs {
            self.attribute("root", name, value);
        }
    }

    /// The stat chips and the progress bar.
    fn sync_stats(&self, controller: &Controller) {
        let config = controller.config();
        let problem = &config.problem;
        let created = controller.trials_created();
        self.stat_trials
            .set_text_content(Some(&format!("{created} / {}", config.budget)));
        let _ = self.progress.set_attribute("value", &created.to_string());
        let best = controller.best();
        self.stat_best.set_text_content(Some(
            &best.map_or_else(|| "—".to_owned(), |best| compact(best.value)),
        ));
        self.stat_gap_label
            .set_text_content(Some(if problem.is_learner() {
                "Gap to lower bound"
            } else if problem.optimum_is_known() {
                "Gap to minimum"
            } else {
                "Gap to grid minimum"
            }));
        self.stat_gap.set_text_content(Some(&best.map_or_else(
            || "—".to_owned(),
            |best| compact(best.value - problem.optimum()),
        )));
        let records = controller.records();
        let count =
            |keep: &dyn Fn(&TrialRecord) -> bool| records.iter().filter(|r| keep(r)).count();
        let events = match config.scheduler {
            SchedulerChoice::None => None,
            SchedulerChoice::Pbt | SchedulerChoice::Pb2 => Some((
                "Forks",
                count(&|r| matches!(r.origin, TrialOrigin::Fork { .. })),
            )),
            SchedulerChoice::FreezeThaw => Some((
                "Pauses",
                count(&|r| matches!(r.outcome, TrialOutcome::Paused { .. })),
            )),
            _ => Some((
                "Pruned",
                count(&|r| matches!(r.outcome, TrialOutcome::Pruned { .. })),
            )),
        };
        match events {
            Some((label, n)) => {
                let _ = self.stat_events_chip.remove_attribute("hidden");
                self.stat_events_label.set_text_content(Some(label));
                self.stat_events.set_text_content(Some(&n.to_string()));
            }
            None => {
                let _ = self.stat_events_chip.set_attribute("hidden", "");
            }
        }
    }

    /// Everything that follows the view, the pace and the painted frame: the
    /// controls' state, the model note, the canvas description, the share
    /// link, and the geometry attributes the browser check reads.
    fn sync_view(&mut self, session: &Session) {
        let controller = &session.controller;
        let view = session.view;
        let key = (controller.generation(), session.edits(), session.pace, view);
        if self.synced_view != Some(key) {
            self.synced_view = Some(key);
            let config = controller.config();
            if let Some(index) = Pace::ALL.iter().position(|pace| *pace == session.pace) {
                self.pace.set_value(&index.to_string());
            }
            let _ = self
                .pace
                .set_attribute("aria-valuetext", session.pace.label());
            self.pace_label.set_text_content(Some(session.pace.label()));
            self.map.set_value(view.map.slug());
            self.chart.set_value(view.chart.slug());
            self.contours.set_checked(view.contours);
            self.model_note
                .set_text_content(Some(&model_note(config, view.map)));
            let label = canvas_label(session);
            self.attribute("canvas", "aria-label", label);
            self.attribute("root", "data-pace", session.pace.slug().to_owned());
            self.attribute("root", "data-map", view.map.slug().to_owned());
            self.attribute("root", "data-chart", view.chart.slug().to_owned());
            self.attribute("root", "data-contours", u8::from(view.contours).to_string());
            self.attribute("stage", "data-map", view.map.slug().to_owned());
            self.attribute("stage", "data-function", config.problem.slug().to_owned());
            let link = share_query(session);
            let _ = self.share.set_attribute("href", &link);
            let _ = self.formula_link.set_attribute("href", &link);
            self.copy_status.set_text_content(None);
            if self.user_changed
                && let Some(history) = web_sys::window().and_then(|window| window.history().ok())
            {
                let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&link));
            }
        }
        let notice = self.notice.borrow().clone().unwrap_or_default();
        if self.run_error.text_content().unwrap_or_default() != notice {
            self.run_error.set_text_content(Some(&notice));
        }
        let painted = *session.painted();
        let rect = |rect: Option<egui::Rect>| {
            rect.map_or_else(String::new, |r| {
                format!(
                    "{:.1},{:.1},{:.1},{:.1}",
                    r.left(),
                    r.top(),
                    r.width(),
                    r.height()
                )
            })
        };
        self.attribute("root", "data-plot", rect(painted.function));
        self.attribute("root", "data-model-plot", rect(painted.model));
        self.attribute("root", "data-chart-plot", rect(painted.chart));
        self.attribute("root", "data-policy-plot", rect(painted.policy));
        self.attribute(
            "root",
            "data-landscape-ms",
            session
                .landscape_seconds()
                .map_or_else(String::new, |seconds| format!("{:.0}", seconds * 1000.0)),
        );
        self.attribute(
            "root",
            "data-landscape",
            session.landscape_progress().map_or_else(
                || "ready".to_owned(),
                |(done, total)| format!("{done}/{total}"),
            ),
        );
        self.attribute(
            "root",
            "data-model-points",
            session
                .model_points()
                .map_or_else(String::new, |points| points.to_string()),
        );
    }

    /// Shows the formula panel for the custom function, writes the field only
    /// when the custom function itself changed (so unapplied typing survives
    /// a refusal), and refreshes the error line.
    fn sync_custom(&mut self, session: &Session) {
        let config = session.controller.config();
        let custom = config.problem.landscape().is_some();
        if custom {
            let _ = self.custom.remove_attribute("hidden");
        } else {
            let _ = self.custom.set_attribute("hidden", "");
        }
        let source = session.custom().source();
        if self.written_formula.as_deref() != Some(source) {
            self.formula.set_value(source);
            self.written_formula = Some(source.to_owned());
        }
        let notice = session.notice().unwrap_or_default();
        self.formula_error.set_text_content(Some(notice));
        let _ = self.formula.set_attribute(
            "aria-invalid",
            if notice.is_empty() { "false" } else { "true" },
        );
    }

    fn sync_rows(&mut self, controller: &Controller) {
        if self.rendered_generation != controller.generation() {
            self.rows.set_text_content(None);
            self.rendered.clear();
            self.best_row = None;
            self.rendered_generation = controller.generation();
        }
        for record in &controller.records()[self.rendered.len().min(controller.records().len())..] {
            let Ok(row) = self.document.create_element("tr") else {
                return;
            };
            for text in row_cells(record) {
                if let Ok(cell) = self.document.create_element("td") {
                    cell.set_text_content(Some(&text));
                    let _ = row.append_child(&cell);
                }
            }
            // Newest first, so the latest trial is visible without scrolling.
            let _ = self.rows.prepend_with_node_1(&row);
            self.rendered.push(row);
        }
        // A resumed trial has a second row, so match the best by its row.
        let best = controller.best().and_then(|best| {
            controller
                .records()
                .iter()
                .position(|record| core::ptr::eq(record, best))
        });
        if best != self.best_row {
            if let Some(old) = self.best_row.and_then(|index| self.rendered.get(index)) {
                let _ = old.class_list().remove_1("best");
            }
            if let Some(new) = best.and_then(|index| self.rendered.get(index)) {
                let _ = new.class_list().add_1("best");
            }
            self.best_row = best;
        }
    }
}

/// The page's query for the current run and view: every key [`requested`]
/// reads, so the link reopens exactly this page.
fn share_query(session: &Session) -> String {
    let config = session.controller.config();
    let formula = if config.problem.landscape().is_some() {
        format!(
            "&f={}",
            String::from(js_sys::encode_uri_component(session.custom().source()))
        )
    } else {
        String::new()
    };
    format!(
        "?function={}{formula}&sampler={}&scheduler={}&seed={}&trials={}&pace={}&map={}&chart={}&contours={}",
        config.problem.slug(),
        config.sampler.slug(),
        config.scheduler.slug(),
        config.seed,
        config.budget,
        session.pace.slug(),
        session.view.map.slug(),
        session.view.chart.slug(),
        u8::from(session.view.contours),
    )
}

/// The canvas's text alternative for what it currently shows.
fn canvas_label(session: &Session) -> String {
    let config = session.controller.config();
    let problem = &config.problem;
    let function = if problem.landscape().is_some() {
        "your custom function".to_owned()
    } else if problem.is_learner() {
        format!(
            "the {} landscape, each cell the value of one full training run,",
            problem.label()
        )
    } else {
        format!("the {} function", problem.label())
    };
    let model = match session.view.map {
        ModelMap::Off => String::new(),
        ModelMap::Mean => {
            ", a map of the values a Gaussian process fitted to the trials predicts".to_owned()
        }
        ModelMap::Deviation => ", a map of that model's uncertainty".to_owned(),
        ModelMap::Improvement => ", a map of that model's expected improvement".to_owned(),
    };
    let chart = match session.view.chart {
        ChartKind::Values if config.sampler.has_cost() => {
            "a chart of each trial's value against its cost with the Pareto front"
        }
        ChartKind::Values => "a chart of each trial's value with the best value so far",
        ChartKind::Gap => "a log-scale chart of each trial's gap to the minimum",
        ChartKind::Params if problem.is_learner() => {
            "a chart of each trial's log10 step size and log10 noise"
        }
        ChartKind::Params => "a chart of each trial's x and y",
    };
    let policy = if problem.is_learner() {
        ", and an animation of the best completed trial's policy balancing the pole"
    } else {
        ""
    };
    let drawing = if problem.landscape().is_some() && session.brush.kind.is_some() {
        " With drawing on, a click or drag on the heatmap adds valleys or hills to the formula."
    } else {
        ""
    };
    format!(
        "Heatmap of {function} with the sampled points{model}, and {chart}{policy}. The same values are listed in the trial table below.{drawing}"
    )
}

/// What the model map and the sampler overlays show for this run.
fn model_note(config: &RunConfig, map: ModelMap) -> String {
    let sampler = config.sampler.label();
    let mut note = match map {
        ModelMap::Off => "The model map is off.".to_owned(),
        _ if config.sampler == SamplerChoice::GpEi => format!(
            "The model map is the Gaussian process GP-EI fits to the completed trials: once {} have completed, GP-EI proposes each next point from it.",
            belief::GP_WARMUP
        ),
        _ => format!(
            "The model map fits atune's Gaussian process, the model behind GP-EI, to this run's completed trials. {sampler} does not use it; the map shows what that model infers from {sampler}'s points."
        ),
    };
    note.push_str(match map {
        ModelMap::Off => "",
        ModelMap::Mean => {
            if config.problem.is_learner() {
                " It shows the predicted value in the heatmap's colors; the diamond marks the predicted lowest point."
            } else {
                " It shows the predicted value in the colors of f(x, y); the diamond marks the predicted lowest point."
            }
        }
        ModelMap::Deviation => {
            " It shows the model's standard deviation, which is largest far from every trial."
        }
        ModelMap::Improvement => {
            " It shows the expected improvement over the lowest completed value, on a log scale; the diamond marks its highest point."
        }
    });
    if map != ModelMap::Off && config.sampler.has_cost() {
        note.push_str(" For CARBS the model fits the value, not the cost.");
    }
    if config.sampler == SamplerChoice::Tpe {
        if config.scheduler == SchedulerChoice::None {
            let _ = write!(
                note,
                " Gold rings mark TPE's good set, the min(⌈n/{}⌉, {}) lowest values its density l(x) is fitted to, from trial {} on.",
                belief::TPE_SPLIT_DIVISOR,
                belief::TPE_SPLIT_CAP,
                belief::TPE_STARTUP + 1
            );
        } else {
            note.push_str(
                " TPE's good set is drawn only without a scheduler, when every trial completes.",
            );
        }
    }
    if config.sampler == SamplerChoice::Cmaes {
        note.push_str(
            " Pink ellipses trace CMA-ES's search distribution one (solid) and two (dashed) standard deviations around its mean (the pink dot).",
        );
    }
    note
}

/// One trial table row, matching the native binary's `--trials` line.
fn row_cells(record: &TrialRecord) -> Vec<String> {
    let mut cells = vec![record.number.to_string()];
    cells.extend(record.params.iter().map(|value| format!("{value:.4}")));
    cells.push(format!("{:.4}", record.value));
    cells.push(
        record
            .best_so_far
            .map_or_else(|| "—".to_owned(), |best| format!("{best:.4}")),
    );
    cells.push(record.outcome_text());
    cells.push(record.sampler_seed.to_string());
    cells
}

fn status_sentence(controller: &Controller) -> String {
    let config = controller.config();
    let done = controller.trials_created();
    let sampler = format!(
        "{} on {} with {}",
        config.sampler.label(),
        config.problem.label(),
        match config.scheduler {
            SchedulerChoice::None => "no scheduler".to_owned(),
            scheduler => scheduler.label().to_owned(),
        }
    );
    match controller.status() {
        Status::Ready => format!(
            "Ready: {sampler}, seed {}, {} trials. Press Start or Step.",
            config.seed, config.budget
        ),
        Status::Running => format!("Running {sampler}."),
        Status::Paused(PauseReason::User) => {
            format!("Paused after {done} of {} trials.", config.budget)
        }
        Status::Paused(PauseReason::Hidden) => format!(
            "Paused after {done} of {} trials because the page was hidden. Press Resume to continue.",
            config.budget
        ),
        Status::Done => format!(
            "Done: {sampler} ran {done} trials. {}",
            best_sentence(controller)
        ),
        Status::Failed(message) => format!("Stopped after {done} trials: {message}"),
    }
}

fn summary_sentence(controller: &Controller) -> String {
    let config = controller.config();
    format!(
        "Trials: {} of {}. {}",
        controller.trials_created(),
        config.budget,
        best_sentence(controller)
    )
}

fn best_sentence(controller: &Controller) -> String {
    let problem = &controller.config().problem;
    let minimum = match problem.minimizers() {
        [[x, y]] if problem.optimum_is_known() => format!("at ({x}, {y})"),
        [[x, y]] => format!(
            "at ({}, {}) (the white cross)",
            landscape::short(*x),
            landscape::short(*y)
        ),
        all => format!("at {} points (the white crosses)", all.len()),
    };
    let reference = if problem.is_learner() {
        format!(
            "{} is a lower bound: it would mean balancing the pole for all {} steps from the first epoch on.",
            problem.optimum(),
            crate::cartpole::MAX_STEPS
        )
    } else if problem.optimum_is_known() {
        format!("The global minimum is {} {minimum}.", problem.optimum())
    } else {
        format!(
            "The lowest point of the {n} × {n} grid is {} {minimum}.",
            landscape::short(problem.optimum()),
            n = landscape::SCAN
        )
    };
    controller.best().map_or_else(
        || "No completed trials yet.".to_owned(),
        |best| {
            let at = problem
                .bounds()
                .iter()
                .zip(&best.params)
                .map(|(bound, value)| format!("{} = {value:.4}", bound.label))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Lowest completed value so far: {:.4} (trial {}, {at}). {reference}",
                best.value, best.number
            )
        },
    )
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
