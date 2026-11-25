//! Browser-worker entry and plain-object protocol with `Float64Array` samples.

use js_sys::{Float64Array, Object, Reflect};
use web_sys::wasm_bindgen::closure::Closure;
use web_sys::wasm_bindgen::{JsCast, JsValue};
use web_sys::{DedicatedWorkerGlobalScope, MessageEvent};

use crate::belief::{Belief, ModelMap, Prediction};
use crate::model_job::{self, ModelKey, ModelRaster, ModelReply, ModelRequest};

fn set(object: &Object, name: &str, value: &JsValue) -> Result<(), JsValue> {
    Reflect::set(object, &name.into(), value).map(|_| ())
}

fn get(object: &JsValue, name: &str) -> Result<JsValue, JsValue> {
    Reflect::get(object, &name.into())
}

fn string(object: &JsValue, name: &str) -> Result<String, JsValue> {
    get(object, name)?.as_string().ok_or_else(invalid)
}

fn invalid() -> JsValue {
    "invalid model worker message".into()
}

pub(crate) fn kind(object: &JsValue) -> Result<String, JsValue> {
    string(object, "kind")
}

fn object(kind: &str) -> Result<Object, JsValue> {
    let object = Object::new();
    set(&object, "kind", &kind.into())?;
    Ok(object)
}

fn set_key(object: &Object, key: ModelKey) -> Result<(), JsValue> {
    // Strings preserve all generation/count bits across JavaScript's numbers.
    set(object, "generation", &key.generation.to_string().into())?;
    set(object, "completed", &key.completed.to_string().into())?;
    set(object, "map", &key.map.slug().into())
}

fn key(object: &JsValue) -> Result<ModelKey, JsValue> {
    Ok(ModelKey {
        generation: string(object, "generation")?
            .parse::<u64>()
            .map_err(|_| invalid())?,
        completed: string(object, "completed")?
            .parse::<usize>()
            .map_err(|_| invalid())?,
        map: ModelMap::from_slug(&string(object, "map")?).ok_or_else(invalid)?,
    })
}

fn set_array(object: &Object, name: &str, values: &[f64]) -> Result<(), JsValue> {
    set(object, name, &Float64Array::from(values))
}

fn array(object: &JsValue, name: &str) -> Result<Vec<f64>, JsValue> {
    Ok(get(object, name)?.dyn_into::<Float64Array>()?.to_vec())
}

fn unit(object: &JsValue) -> Result<[f64; 2], JsValue> {
    array(object, "unit")?.try_into().map_err(|_| invalid())
}

pub(crate) fn encode_request(request: ModelRequest) -> Result<JsValue, JsValue> {
    let message = match request {
        ModelRequest::Fit {
            key,
            inputs,
            targets,
        } => encode_fit_request(key, inputs, &targets)?,
        ModelRequest::Hover { key, unit } => encode_hover_request(key, unit)?,
    };
    Ok(message.into())
}

fn encode_fit_request(
    key: ModelKey,
    inputs: Vec<Vec<f64>>,
    targets: &[f64],
) -> Result<Object, JsValue> {
    let message = object("fit")?;
    set_key(&message, key)?;
    let flat: Vec<f64> = inputs.into_iter().flatten().collect();
    set_array(&message, "inputs", &flat)?;
    set_array(&message, "targets", targets)?;
    Ok(message)
}

fn encode_hover_request(key: ModelKey, unit: [f64; 2]) -> Result<Object, JsValue> {
    let message = object("hover")?;
    set_key(&message, key)?;
    set_array(&message, "unit", &unit)?;
    Ok(message)
}

fn decode_request(message: &JsValue) -> Result<ModelRequest, JsValue> {
    let key = key(message)?;
    match kind(message)?.as_str() {
        "fit" => {
            ModelRequest::fit_from_flat(key, &array(message, "inputs")?, array(message, "targets")?)
                .ok_or_else(invalid)
        }
        "hover" => Ok(ModelRequest::Hover {
            key,
            unit: unit(message)?,
        }),
        _ => Err(invalid()),
    }
}

fn encode_reply(reply: ModelReply) -> Result<JsValue, JsValue> {
    let message = match reply {
        ModelReply::Fit { key, raster } => encode_fit_reply(key, raster)?,
        ModelReply::Hover {
            key,
            unit,
            prediction,
        } => encode_hover_reply(key, unit, prediction)?,
    };
    Ok(message.into())
}

fn encode_fit_reply(key: ModelKey, raster: Option<ModelRaster>) -> Result<Object, JsValue> {
    let message = object("fit")?;
    set_key(&message, key)?;
    if let Some(raster) = raster {
        set(&message, "points", &raster.points.to_string().into())?;
        set_array(&message, "values", &raster.values)?;
    }
    Ok(message)
}

fn encode_hover_reply(
    key: ModelKey,
    unit: [f64; 2],
    prediction: Option<Prediction>,
) -> Result<Object, JsValue> {
    let message = object("hover")?;
    set_key(&message, key)?;
    set_array(&message, "unit", &unit)?;
    if let Some(prediction) = prediction {
        set_array(
            &message,
            "prediction",
            &[prediction.mean, prediction.deviation],
        )?;
    }
    Ok(message)
}

pub(crate) fn decode_reply(message: &JsValue) -> Result<ModelReply, JsValue> {
    let key = key(message)?;
    match kind(message)?.as_str() {
        "fit" => decode_fit_reply(message, key),
        "hover" => decode_hover_reply(message, key),
        _ => Err(invalid()),
    }
}

fn decode_fit_reply(message: &JsValue, key: ModelKey) -> Result<ModelReply, JsValue> {
    let raster = if get(message, "points")?.is_undefined() {
        None
    } else {
        let points: usize = string(message, "points")?.parse().map_err(|_| invalid())?;
        let size = model_job::size(points);
        let values = array(message, "values")?;
        if values.len() != size * size {
            return Err(invalid());
        }
        Some(ModelRaster {
            points,
            size,
            values,
        })
    };
    Ok(ModelReply::Fit { key, raster })
}

fn decode_hover_reply(message: &JsValue, key: ModelKey) -> Result<ModelReply, JsValue> {
    let prediction = if get(message, "prediction")?.is_undefined() {
        None
    } else {
        let [mean, sd]: [f64; 2] = array(message, "prediction")?
            .try_into()
            .map_err(|_| invalid())?;
        Some(Prediction {
            mean,
            deviation: sd,
        })
    };
    Ok(ModelReply::Hover {
        key,
        unit: unit(message)?,
        prediction,
    })
}

fn execute(request: ModelRequest, latest: &mut Option<(ModelKey, Belief)>) -> ModelReply {
    match request {
        ModelRequest::Fit {
            key,
            inputs,
            targets,
        } => {
            let fitted = model_job::fit(key.map, model_job::size(inputs.len()), &inputs, &targets);
            let raster = fitted.map(|(belief, raster)| {
                *latest = Some((key, belief));
                raster
            });
            if raster.is_none() {
                *latest = None;
            }
            ModelReply::Fit { key, raster }
        }
        ModelRequest::Hover { key, unit } => {
            let prediction = latest
                .as_ref()
                .filter(|(shown, _)| *shown == key)
                .map(|(_, belief)| model_job::hover(belief, unit));
            ModelReply::Hover {
                key,
                unit,
                prediction,
            }
        }
    }
}

/// Installs the dedicated worker's handler, then announces readiness.
///
/// # Errors
/// Returns an error outside a dedicated worker or if readiness cannot be sent.
pub fn run() -> Result<(), JsValue> {
    let scope = js_sys::global().dyn_into::<DedicatedWorkerGlobalScope>()?;
    let sender = scope.clone();
    let mut latest = None;
    let handler = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
        let reply = decode_request(&event.data())
            .map(|request| execute(request, &mut latest))
            .and_then(encode_reply);
        let message = reply.or_else(|_| object("error").map(JsValue::from));
        if let Ok(message) = message {
            let _ = sender.post_message(&message);
        }
    });
    scope.set_onmessage(Some(handler.as_ref().unchecked_ref()));
    handler.forget();
    scope.post_message(&object("ready")?.into())
}
