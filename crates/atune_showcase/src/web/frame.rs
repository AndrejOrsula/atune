//! Frame rendering, kit theme changes, and canvas keyboard handling.

use std::time::Duration;

use js_sys::Reflect;
use web_sys::wasm_bindgen::closure::Closure;
use web_sys::wasm_bindgen::{JsCast, JsValue};
use web_sys::{Document, HtmlCanvasElement};

use super::{Dom, Shared};
use crate::app::Session;
use eframe::App;
use egui::{CentralPanel, Theme, Ui};
use js_sys::{Date, Function};
use web_sys::{HtmlElement, KeyboardEvent, Window};

/// The demo kit's scheme: `window.demoTheme()` from `theme.js`, or `None`
/// when the script is missing, which leaves egui on the system's.
fn kit_theme() -> Option<Theme> {
    let window = web_sys::window()?;
    let scheme = Reflect::get(&window, &"demoTheme".into())
        .ok()?
        .dyn_into::<Function>()
        .ok()?
        .call0(&window)
        .ok()?
        .as_string()?;
    match scheme.as_str() {
        "dark" => Some(Theme::Dark),
        "light" => Some(Theme::Light),
        _ => None,
    }
}

/// Sets egui's theme to the kit's scheme now and on every `demo-theme`
/// event, which `theme.js` fires when the scheme changes.
pub(super) fn follow_kit_theme(ctx: &egui::Context) {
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
pub(super) fn release_keyboard(window: &Window, canvas: &HtmlCanvasElement) -> Result<(), String> {
    canvas.set_tab_index(-1);
    let canvas = canvas.clone();
    let on_key = Closure::<dyn Fn(web_sys::Event)>::new(move |event: web_sys::Event| {
        let tab = event
            .dyn_ref::<KeyboardEvent>()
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
pub(super) fn release_focus(document: &Document, canvas: &HtmlCanvasElement) {
    let Some(active) = document.active_element() else {
        return;
    };
    let is_canvas = JsValue::from(active.clone()) == JsValue::from(canvas.clone());
    let is_agent = active.tag_name() == "INPUT"
        && active
            .parent_element()
            .is_some_and(|parent| parent.tag_name() == "BODY");
    if (is_canvas || is_agent)
        && let Ok(element) = active.dyn_into::<HtmlElement>()
    {
        let _ = element.blur();
    }
}

/// The browser's wall clock in seconds, for the frame's time slices.
fn clock() -> f64 {
    Date::now() / 1000.0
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
