//! Wiring the page's semantic controls to the session: the run, view,
//! share, and custom-function controls and their event listeners.

use std::rc::Rc;

use js_sys::futures::{self, JsFuture};
use js_sys::{Math, Reflect};
use web_sys::wasm_bindgen::JsCast;
use web_sys::wasm_bindgen::closure::Closure;
use web_sys::{
    Document, Element, Event, EventTarget, HtmlAnchorElement, HtmlInputElement, KeyboardEvent,
    Navigator, VisibilityState, console,
};

use super::{Dom, Shared};
use crate::app::Session;
use crate::landscape::BrushKind;
use crate::page::controls;

pub(super) fn wire_controls(
    document: &Document,
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let notice = Rc::clone(&dom.borrow().notice);
    wire_control_buttons(dom, session, egui_ctx)
        .and_then(|()| wire_run_selects(dom, session, egui_ctx))
        .and_then(|()| wire_run(dom, session, egui_ctx, &notice))
        .and_then(|()| wire_view(dom, session, egui_ctx))
        .and_then(|()| wire_custom(dom, session, egui_ctx))
        .and_then(|()| wire_share(dom))
        .and_then(|()| wire_visibility(document, dom, session, egui_ctx))
}

fn wire_control_buttons(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
    let toggle = act(Box::new(controls::toggle));
    let step = act(Box::new(|session| {
        session.controller.step();
    }));
    let reset = act(Box::new(|session| {
        report(session.controller.reset(), "reset");
    }));
    listen(&dom.borrow().toggle, "click", toggle)
        .and_then(|()| listen(&dom.borrow().step, "click", step))
        .and_then(|()| listen(&dom.borrow().reset, "click", reset))
}

fn wire_run_selects(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
    // Any of the three run selects resets the run to the combination they
    // show together; the custom choice runs the session's custom function.
    [
        dom.borrow().problem.clone(),
        dom.borrow().sampler.clone(),
        dom.borrow().scheduler.clone(),
    ]
    .iter()
    .try_for_each(|select| {
        let (problem, sampler, scheduler) = {
            let dom = dom.borrow();
            (
                dom.problem.clone(),
                dom.sampler.clone(),
                dom.scheduler.clone(),
            )
        };
        let reconfigure = act(Box::new(move |session| {
            report(
                controls::reconfigure(
                    session,
                    &problem.value(),
                    &sampler.value(),
                    &scheduler.value(),
                ),
                "switching the run",
            );
        }));
        listen(select, "change", reconfigure)
    })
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
        controls::visibility(
            session,
            hidden_document.visibility_state() == VisibilityState::Hidden,
        );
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
    let (budget, seed) = {
        let dom = dom.borrow();
        (dom.budget.clone(), dom.seed.clone())
    };
    wire_number(
        dom,
        session,
        egui_ctx,
        notice,
        &budget,
        controls::budget,
        |session| session.controller.config().budget.to_string(),
    )
    .and_then(|()| {
        wire_number(
            dom,
            session,
            egui_ctx,
            notice,
            &seed,
            controls::seed,
            |session| session.controller.config().seed.to_string(),
        )
    })
    .and_then(|()| wire_random_seed(dom, session, egui_ctx, notice))
}

/// Wires a number field whose committed change restarts the run: `apply`
/// reads the field's text, and the field then shows the value the run uses.
fn wire_number(
    dom: &Shared<Dom>,
    session: &Shared<Session>,
    egui_ctx: &Shared<Option<egui::Context>>,
    notice: &Shared<Option<String>>,
    field: &HtmlInputElement,
    apply: FieldChange,
    shown: fn(&Session) -> String,
) -> Result<(), String> {
    let act = action_factory(dom, session, egui_ctx);
    let (input, field_notice) = (field.clone(), Rc::clone(notice));
    let change = act(Box::new(move |session| {
        let (result, message) = apply(session, &input.value());
        report(result, "restarting the run");
        input.set_value(&shown(session));
        field_notice.replace(message);
    }));
    listen(field, "change", change)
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
        report(
            controls::random_seed(session, Math::random()),
            "restarting the run",
        );
        random_input.set_value(&session.controller.config().seed.to_string());
        random_notice.replace(None);
    }));
    listen(&dom.borrow().random_seed, "click", random)
}

/// Logs an error applying a control's change to the run.
fn report(result: atune::Result<()>, action: &str) {
    if let Err(error) = result {
        console::error_1(&format!("{action} failed: {error}").into());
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
        controls::pace(session, &pace_input.value());
    }));
    let map_select = dom.borrow().map.clone();
    let map = act(Box::new(move |session| {
        controls::map(session, &map_select.value());
    }));
    let chart_select = dom.borrow().chart.clone();
    let chart = act(Box::new(move |session| {
        controls::chart(session, &chart_select.value());
    }));
    let contours_box = dom.borrow().contours.clone();
    let contours = act(Box::new(move |session| {
        session.view.contours = contours_box.checked();
    }));
    listen(&dom.borrow().pace, "input", pace)
        .and_then(|()| listen(&dom.borrow().map, "change", map))
        .and_then(|()| listen(&dom.borrow().chart, "change", chart))
        .and_then(|()| listen(&dom.borrow().contours, "change", contours))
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
        if controls.borrow().accepts_controls() {
            let url = link
                .dyn_ref::<HtmlAnchorElement>()
                .map(HtmlAnchorElement::href)
                .unwrap_or_default();
            copy_link(&url, &status);
        }
    })
}

fn copy_link(url: &str, status: &Element) {
    if let Some(window) = web_sys::window() {
        write_clipboard(&window.navigator(), url, status);
    }
}

fn write_clipboard(navigator: &Navigator, url: &str, status: &Element) {
    // `navigator.clipboard` is missing outside secure contexts.
    let has_clipboard = Reflect::get(navigator, &"clipboard".into())
        .is_ok_and(|clipboard| !clipboard.is_undefined());
    if !has_clipboard {
        status.set_text_content(Some(controls::NO_CLIPBOARD));
        return;
    }
    let status = status.clone();
    let promise = navigator.clipboard().write_text(url);
    futures::spawn_local(async move {
        let written = JsFuture::from(promise).await;
        status.set_text_content(Some(controls::clipboard_result(&written)));
    });
}

/// A number field's effect on the session: the outcome and the field's notice.
type FieldChange = fn(&mut Session, &str) -> (atune::Result<()>, Option<String>);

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
        if !dom.borrow().accepts_controls() {
            return;
        }
        action(&mut session.borrow_mut());
        let mut dom = dom.borrow_mut();
        dom.user_changed = true;
        dom.sync(&session.borrow());
        super::model::wake(&egui_ctx);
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
    let apply = Rc::new(act(Box::new(move |session| {
        report(
            controls::apply_formula(session, &formula.value()),
            "switching the run",
        );
    })));
    let on_click = Rc::clone(&apply);
    listen(&dom.borrow().apply, "click", move || on_click())
        .and_then(|()| listen_formula_shortcut(dom, apply))
}

fn listen_formula_shortcut(dom: &Shared<Dom>, apply: Rc<Handler>) -> Result<(), String> {
    // Ctrl+Enter (or Cmd+Enter) in the field applies too.
    let on_key = Closure::<dyn Fn(Event)>::new(move |event| apply_shortcut(&event, &apply));
    dom.borrow()
        .formula
        .add_event_listener_with_callback("keydown", on_key.as_ref().unchecked_ref())
        .map_err(|_| "could not listen for keydown")?;
    on_key.forget();
    Ok(())
}

fn apply_shortcut(event: &Event, apply: &Handler) {
    if event.dyn_ref::<KeyboardEvent>().is_some_and(|key| {
        controls::formula_shortcut(&key.key(), || key.ctrl_key(), || key.meta_key())
    }) {
        event.prevent_default();
        apply();
    }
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
    let size_select = dom.borrow().brush_size.clone();
    let size = act(Box::new(move |session| {
        controls::size(session, &size_select.value());
    }));
    listen(&dom.borrow().brush, "change", brush)
        .and_then(|()| listen(&dom.borrow().brush_size, "change", size))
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
