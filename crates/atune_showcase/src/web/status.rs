//! Embedding-page ready and startup-error protocol.

use js_sys::{Object, Reflect};
use web_sys::console;
use web_sys::wasm_bindgen::JsValue;

/// The id the portfolio embed expects in its `wasm-demo-*` messages.
pub(super) const DEMO_ID: &str = "atune";
/// The build label sent with the portfolio ready message.
pub(super) const BUILD: &str = concat!("atune ", env!("CARGO_PKG_VERSION"));

/// Posts a protocol-1 `wasm-demo-*` message to the embedding page, if any.
pub(super) fn post_to_parent(fields: &[(&str, &str)]) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let Ok(Some(parent)) = window.parent() else {
        return;
    };
    if JsValue::from(parent.clone()) == JsValue::from(window) {
        return;
    }
    let message = Object::new();
    let set = |key: &str, value: JsValue| {
        let _ = Reflect::set(&message, &key.into(), &value);
    };
    set("protocol", JsValue::from(1));
    set("id", DEMO_ID.into());
    for (key, value) in fields {
        set(key, (*value).into());
    }
    let _ = parent.post_message(&message, "*");
}

pub(super) fn report_startup_error(message: &str) {
    console::error_1(&format!("atune showcase failed to start: {message}").into());
    if let Some(document) = web_sys::window().and_then(|window| window.document()) {
        if let Some(root) = document.get_element_by_id("atune-showcase") {
            let _ = root.set_attribute("data-atune-startup-failed", "true");
        }
        for id in [
            "atune-toggle",
            "atune-step",
            "atune-reset",
            "atune-function",
            "atune-sampler",
            "atune-scheduler",
            "atune-budget",
            "atune-seed",
            "atune-random-seed",
            "atune-pace",
            "atune-map",
            "atune-chart",
            "atune-contours",
            "atune-formula",
            "atune-apply",
            "atune-brush",
            "atune-brush-size",
            "atune-copy",
        ] {
            if let Some(control) = document.get_element_by_id(id) {
                let _ = control.set_attribute("disabled", "");
            }
        }
        if let Some(status) = document.get_element_by_id("atune-status") {
            // The kit's wording; the cause is in the console line above.
            status.set_text_content(Some(
                "The atune demo is unavailable right now. Reload the page, or open it in a current browser with WebGL2 and WebAssembly enabled.",
            ));
        }
    }
    post_to_parent(&[
        ("type", "wasm-demo-error"),
        ("build", BUILD),
        ("phase", "startup"),
        ("message", message),
    ]);
}
