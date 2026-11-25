//! Wiring the page's semantic controls to the session: the run, view,
//! share, and custom-function controls and their event listeners.

use std::rc::Rc;
use std::sync::Arc;

use js_sys::{Math, Reflect};
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use web_sys::{Document, console};

use super::{Dom, RANDOM_SEED_LIMIT, Shared};
use crate::app::{Pace, Session};
use crate::belief::ModelMap;
use crate::chart::ChartKind;
use crate::controller::{
    self, MIN_BUDGET, PauseReason, RunConfig, SamplerChoice, SchedulerChoice, Status,
};
use crate::landscape::{BrushKind, BrushSize, Landscape};
use crate::problem::Problem;
use wasm_bindgen_futures::JsFuture;
use web_sys::{EventTarget, HtmlAnchorElement, KeyboardEvent, VisibilityState};

pub(super) fn wire_controls(
    document: &Document,
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let notice = Rc::clone(&dom.borrow().notice);
    wire_control_buttons(dom, session, egui_ctx)?;
    wire_run_selects(dom, session, egui_ctx)?;
    wire_run(dom, session, egui_ctx, &notice)?;
    wire_view(dom, session, egui_ctx)?;
    wire_custom(dom, session, egui_ctx)?;
    wire_share(dom)?;
    wire_visibility(document, dom, session, egui_ctx)
}

fn wire_control_buttons(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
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
            console::error_1(&format!("reset failed: {error}").into());
        }
    }));
    listen(&dom.borrow().reset, "click", reset)?;
    Ok(())
}

fn wire_run_selects(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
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
                console::error_1(&format!("switching the run failed: {error}").into());
            }
        }));
        listen(&select, "change", reconfigure)?;
    }
    Ok(())
}

fn wire_visibility(
    document: &Document,
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
    let hidden_document = document.clone();
    let hidden = act(Box::new(move |session| {
        if hidden_document.visibility_state() == VisibilityState::Hidden {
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
    wire_budget(dom, session, egui_ctx, notice)?;
    wire_seed(dom, session, egui_ctx, notice)?;
    wire_random_seed(dom, session, egui_ctx, notice)
}

fn wire_budget(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
    notice: &Shared<Option<String>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
    let (budget_input, budget_notice) = (dom.borrow().budget.clone(), Rc::clone(notice));
    let budget = act(Box::new(move |session| {
        let current = session.controller.config().clone();
        let text = budget_input.value();
        let message = match text.trim().parse::<u64>() {
            Ok(trials) => {
                let clamped = controller::clamp_budget(trials);
                if clamped != current.budget {
                    restart(session, current.with_budget(trials));
                }
                (clamped != trials).then(|| {
                    format!(
                        "A run takes at least {MIN_BUDGET} trials, so {trials} became {clamped}."
                    )
                })
            }
            Err(_) => Some(format!(
                "{text:?} was not used: {}",
                super::query::budget_rule()
            )),
        };
        budget_input.set_value(&session.controller.config().budget.to_string());
        budget_notice.replace(message);
    }));
    listen(&dom.borrow().budget, "change", budget)
}

fn wire_seed(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
    notice: &Shared<Option<String>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
    let (seed_input, seed_notice) = (dom.borrow().seed.clone(), Rc::clone(notice));
    let seed = act(Box::new(move |session| {
        let current = session.controller.config().clone();
        let text = seed_input.value();
        let message = match super::query::parse_seed(&text) {
            Some(seed) => {
                if seed != current.seed {
                    restart(session, current.with_seed(seed));
                }
                None
            }
            None => Some(format!(
                "{text:?} was not used: {}",
                super::query::seed_rule()
            )),
        };
        seed_input.set_value(&session.controller.config().seed.to_string());
        seed_notice.replace(message);
    }));
    listen(&dom.borrow().seed, "change", seed)
}

fn wire_random_seed(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
    notice: &Shared<Option<String>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
    let (random_input, random_notice) = (dom.borrow().seed.clone(), Rc::clone(notice));
    let random = act(Box::new(move |session| {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Math.random() is in [0, 1), so the product is a whole number below the limit"
        )]
        let seed = (Math::random() * RANDOM_SEED_LIMIT).floor() as u64;
        let current = session.controller.config().clone();
        restart(session, current.with_seed(seed));
        random_input.set_value(&session.controller.config().seed.to_string());
        random_notice.replace(None);
    }));
    listen(&dom.borrow().random_seed, "click", random)
}

fn restart(session: &mut Session, config: RunConfig) {
    if let Err(error) = session.controller.apply(config) {
        console::error_1(&format!("restarting the run failed: {error}").into());
    }
}

/// The speed slider and the view controls; none of them resets the run.
fn wire_view(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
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
    let (link, status, copy) = {
        let dom = dom.borrow();
        (dom.share.clone(), dom.copy_status.clone(), dom.copy.clone())
    };
    let controls = Rc::clone(dom);
    listen(&copy, "click", move || {
        let dom_ref = controls.borrow();
        if !dom_ref.controls_enabled || dom_ref.root.has_attribute("data-atune-startup-failed") {
            return;
        }
        drop(dom_ref);
        let url = link
            .dyn_ref::<HtmlAnchorElement>()
            .map(HtmlAnchorElement::href)
            .unwrap_or_default();
        let status = status.clone();
        let Some(navigator) = web_sys::window().map(|window| window.navigator()) else {
            return;
        };
        // `navigator.clipboard` is missing outside secure contexts.
        let has_clipboard = Reflect::get(&navigator, &"clipboard".into())
            .is_ok_and(|clipboard| !clipboard.is_undefined());
        if !has_clipboard {
            status.set_text_content(Some(
                "This page cannot write to the clipboard; copy the link instead.",
            ));
            return;
        }
        let promise = navigator.clipboard().write_text(&url);
        wasm_bindgen_futures::spawn_local(async move {
            let text = match JsFuture::from(promise).await {
                Ok(_) => "Link copied.",
                Err(_) => "The browser refused the clipboard; copy the link instead.",
            };
            status.set_text_content(Some(text));
        });
    })
}

/// A control's effect on the session, run between frames.
type Action = Box<dyn Fn(&mut Session)>;

/// A boxed control handler, ready to attach to a DOM event.
type Handler = Box<dyn Fn() + 'static>;

/// Wraps `action` as a control handler. Every handler mutates the session
/// between frames, then refreshes the DOM and asks for a frame. Stale work
/// cannot run after a Reset: the frame loop advances only a Running
/// controller, and Reset leaves it Ready.
fn handler(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
    action: Action,
) -> impl Fn() + 'static {
    let dom = Rc::clone(dom);
    let session = Rc::clone(session);
    let egui_ctx = Rc::clone(egui_ctx);
    move || {
        let dom_ref = dom.borrow();
        if !dom_ref.controls_enabled || dom_ref.root.has_attribute("data-atune-startup-failed") {
            return;
        }
        drop(dom_ref);
        action(&mut session.borrow_mut());
        let mut dom = dom.borrow_mut();
        dom.user_changed = true;
        dom.sync(&session.borrow());
        if let Some(ctx) = egui_ctx.borrow().as_ref() {
            ctx.request_repaint();
        }
    }
}

fn action_factory<'a>(
    dom: &'a Shared<Dom>,
    session: &'a Shared<Session>,
    egui_ctx: &'a Shared<Option<egui::Context>>,
) -> impl Fn(Action) -> Handler + 'a {
    move |action| Box::new(handler(dom, session, egui_ctx, action))
}

/// The custom function's panel: Apply (or Ctrl+Enter in the field) and the
/// brush selects.
fn wire_custom(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    wire_formula(dom, session, egui_ctx)?;
    wire_brush(dom, session, egui_ctx)
}

fn wire_formula(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
    // Apply compiles the field and runs it as the custom function; a formula
    // that does not compile leaves the run and the field as they are.
    let formula = dom.borrow().formula.clone();
    let apply = act(Box::new(move |session| {
        match Landscape::parse(&formula.value()) {
            Ok(landscape) => {
                if let Err(error) = session.set_custom(landscape) {
                    console::error_1(&format!("switching the run failed: {error}").into());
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
        if let Some(key) = event.dyn_ref::<KeyboardEvent>()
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
    Ok(())
}

fn wire_brush(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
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

fn listen(target: &EventTarget, event: &str, handler: impl Fn() + 'static) -> Result<(), String> {
    let closure = Closure::<dyn Fn()>::new(handler);
    target
        .add_event_listener_with_callback(event, closure.as_ref().unchecked_ref())
        .map_err(|_| format!("could not listen for {event}"))?;
    // The controls live as long as the page.
    closure.forget();
    Ok(())
}
