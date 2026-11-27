//! Browser-worker entry and JavaScript message fields.

use js_sys::{Float64Array, Object, Reflect};
use web_sys::wasm_bindgen::closure::Closure;
use web_sys::wasm_bindgen::{JsCast, JsValue};
use web_sys::{DedicatedWorkerGlobalScope, MessageEvent};

use crate::page::worker::{self, Fields};

/// A worker message backed by a JavaScript object.
pub(crate) struct Message(pub(crate) JsValue);

impl Default for Message {
    fn default() -> Self {
        Self(Object::new().into())
    }
}

impl Fields for Message {
    type Error = JsValue;

    fn invalid() -> Self::Error {
        "invalid model worker message".into()
    }

    fn string(&self, name: &str) -> Result<String, Self::Error> {
        Reflect::get(&self.0, &name.into())?
            .as_string()
            .ok_or_else(Self::invalid)
    }

    fn array(&self, name: &str) -> Result<Vec<f64>, Self::Error> {
        Reflect::get(&self.0, &name.into())
            .and_then(JsCast::dyn_into::<Float64Array>)
            .map(|values| values.to_vec())
    }

    fn has(&self, name: &str) -> Result<bool, Self::Error> {
        Reflect::get(&self.0, &name.into()).map(|value| !value.is_undefined())
    }

    fn set_string(&mut self, name: &str, value: &str) -> Result<(), Self::Error> {
        Reflect::set(&self.0, &name.into(), &value.into()).map(|_| ())
    }

    fn set_array(&mut self, name: &str, values: &[f64]) -> Result<(), Self::Error> {
        Reflect::set(&self.0, &name.into(), &Float64Array::from(values)).map(|_| ())
    }
}

fn install_handler(scope: &DedicatedWorkerGlobalScope) {
    let sender = scope.clone();
    let mut latest = None;
    let handler = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
        if let Ok(message) = worker::handle(&Message(event.data()), &mut latest) {
            let _ = sender.post_message(&message.0);
        }
    });
    scope.set_onmessage(Some(handler.as_ref().unchecked_ref()));
    handler.forget();
}

/// Installs the dedicated worker's handler, then announces readiness.
///
/// # Errors
/// Returns an error outside a dedicated worker or if readiness cannot be sent.
pub fn run() -> Result<(), JsValue> {
    let scope = js_sys::global().dyn_into::<DedicatedWorkerGlobalScope>()?;
    install_handler(&scope);
    worker::ready::<Message>().and_then(|message| scope.post_message(&message.0))
}
