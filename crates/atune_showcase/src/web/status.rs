//! Browser operations for the portfolio embed and startup failures.

use js_sys::{Object, Reflect};
use web_sys::wasm_bindgen::JsValue;
use web_sys::{Document, Window, console};

use crate::page::lifecycle::{self, DEMO_ID, PROTOCOL, STARTUP_NOTICE};

fn embedding_parent(window: &Window) -> Option<Window> {
    let parent = window.parent().ok().flatten();
    lifecycle::embedding_parent(window, parent)
}

/// Posts a protocol-1 `wasm-demo-*` message to the embedding page, if any.
pub(super) fn post_to_parent(fields: &[(&str, &str)]) {
    if let Some(parent) = web_sys::window().as_ref().and_then(embedding_parent) {
        let _ = parent.post_message(&message(fields), "*");
    }
}

fn message(fields: &[(&str, &str)]) -> JsValue {
    let message = Object::new();
    let set = |key: &str, value: JsValue| {
        let _ = Reflect::set(&message, &key.into(), &value);
    };
    set("protocol", JsValue::from(PROTOCOL));
    set("id", DEMO_ID.into());
    for (key, value) in fields {
        set(key, (*value).into());
    }
    message.into()
}

pub(super) fn report_startup_error(message: &str) {
    console::error_1(&format!("atune showcase failed to start: {message}").into());
    if let Some(document) = web_sys::window().and_then(|window| window.document()) {
        show_failure(&document);
    }
    post_to_parent(&lifecycle::startup_error_fields(message));
}

fn show_failure(document: &Document) {
    lifecycle::failure_attributes().for_each(|(id, name, value)| {
        set_attribute(document, id, name, value);
    });
    if let Some(status) = document.get_element_by_id("atune-status") {
        status.set_text_content(Some(STARTUP_NOTICE));
    }
}

fn set_attribute(document: &Document, id: &str, name: &str, value: &str) {
    if let Some(element) = document.get_element_by_id(id) {
        let _ = element.set_attribute(name, value);
    }
}
