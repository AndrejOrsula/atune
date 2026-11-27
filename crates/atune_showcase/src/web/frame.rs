//! Frame rendering, kit theme changes, and canvas keyboard handling.

use eframe::App;
use egui::{CentralPanel, Theme, Ui};
use js_sys::{Date, Function, Reflect};
use web_sys::wasm_bindgen::closure::Closure;
use web_sys::wasm_bindgen::{JsCast, JsValue};
use web_sys::{Document, Event, HtmlCanvasElement, KeyboardEvent, Window};

use super::{Dom, Shared};
use crate::app::Session;
use crate::page::lifecycle;

/// The demo kit's scheme: `window.demoTheme()` from `theme.js`, or `None`
/// when the script is missing, which leaves egui on the system's.
fn kit_theme(window: &Window) -> Option<Theme> {
    Reflect::get(window, &"demoTheme".into())
        .ok()
        .and_then(|value| value.dyn_into::<Function>().ok())
        .and_then(|function| function.call0(window).ok())
        .and_then(|scheme| scheme.as_string())
        .and_then(|scheme| lifecycle::theme(&scheme))
}

/// Sets egui's theme to the kit's scheme now and on every `demo-theme`
/// event, which `theme.js` fires when the scheme changes.
pub(super) fn follow_kit_theme(ctx: &egui::Context) {
    if let Some(window) = web_sys::window() {
        listen_for_theme(&window, ctx);
    }
}

fn listen_for_theme(window: &Window, ctx: &egui::Context) {
    apply_theme(ctx);
    let ctx = ctx.clone();
    let on_theme = Closure::<dyn Fn()>::new(move || apply_theme(&ctx));
    if window
        .add_event_listener_with_callback("demo-theme", on_theme.as_ref().unchecked_ref())
        .is_ok()
    {
        on_theme.forget();
    }
}

fn apply_theme(ctx: &egui::Context) {
    if let Some(theme) = web_sys::window().as_ref().and_then(kit_theme) {
        ctx.set_theme(theme);
        ctx.request_repaint();
    }
}

/// eframe makes its canvas tabbable and swallows Tab while the canvas has
/// focus. This demo takes no keyboard input on the canvas (every control is a
/// DOM element), so the canvas leaves the tab order and Tab always moves focus
/// on: no keyboard trap. (`index.html` disables eframe's hidden text input as
/// it is inserted.)
pub(super) fn release_keyboard(window: &Window, canvas: &HtmlCanvasElement) -> Result<(), String> {
    canvas.set_tab_index(-1);
    let canvas = canvas.clone();
    let on_key = Closure::<dyn Fn(Event)>::new(move |event: Event| release_tab(&event, &canvas));
    window
        .add_event_listener_with_callback_and_bool("keydown", on_key.as_ref().unchecked_ref(), true)
        .map_err(|_| "could not install the keyboard listener")?;
    on_key.forget();
    Ok(())
}

fn release_tab(event: &Event, canvas: &HtmlCanvasElement) {
    let key = event.dyn_ref::<KeyboardEvent>().map(KeyboardEvent::key);
    let on_canvas = event
        .target()
        .is_some_and(|target| JsValue::from(target) == JsValue::from(canvas.clone()));
    if lifecycle::release_tab(key.as_deref(), on_canvas) {
        // Keep the event from the canvas listener that prevents focus moves.
        event.stop_propagation();
    }
}

/// eframe hands focus to its canvas whenever its app holds focus, and there
/// Space and the arrow keys stop scrolling the page. Nothing on the canvas
/// takes keyboard input, so give startup focus back. (eframe 0.37 inserts its
/// hidden text agent beside the canvas, and `index.html` disables it as it
/// is inserted, so only the canvas can hold that focus.)
pub(super) fn release_focus(document: &Document, canvas: &HtmlCanvasElement) {
    let canvas_focused = document
        .active_element()
        .is_some_and(|active| JsValue::from(active) == JsValue::from(canvas.clone()));
    if canvas_focused {
        let _ = canvas.blur();
    }
}

/// The browser's wall clock in seconds, for the frame's time slices.
fn clock() -> f64 {
    lifecycle::wall_seconds(Date::now())
}

pub(super) struct ShowcaseApp {
    pub(super) session: Shared<Session>,
    pub(super) dom: Shared<Dom>,
}

impl App for ShowcaseApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let now = ui.input(|input| input.time);
        let mut session = self.session.borrow_mut();
        let wait = session.advance_timed(now, &clock);
        let busy = CentralPanel::default()
            .show(ui, |ui| session.show_timed(ui, &clock))
            .inner;
        lifecycle::repaint(
            wait,
            busy,
            |delay| ui.ctx().request_repaint_after(delay),
            || ui.ctx().request_repaint(),
        );
        self.dom.borrow_mut().sync(&session);
    }
}
