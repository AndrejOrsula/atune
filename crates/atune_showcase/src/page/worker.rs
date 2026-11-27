//! The model worker's messages, execution, and client-side readiness queue.

use std::mem;
use std::str::FromStr;

use crate::belief::{Belief, ModelMap, Prediction};
use crate::model_job::{self, ModelKey, ModelRaster, ModelReply, ModelRequest};

/// Plain-object fields used by both ends of the model worker connection.
pub(crate) trait Fields: Default {
    type Error;

    fn invalid() -> Self::Error;
    fn string(&self, name: &str) -> Result<String, Self::Error>;
    fn array(&self, name: &str) -> Result<Vec<f64>, Self::Error>;
    fn has(&self, name: &str) -> Result<bool, Self::Error>;
    fn set_string(&mut self, name: &str, value: &str) -> Result<(), Self::Error>;
    fn set_array(&mut self, name: &str, values: &[f64]) -> Result<(), Self::Error>;
}

fn object<M: Fields>(kind: &str) -> Result<M, M::Error> {
    let mut message = M::default();
    message.set_string("kind", kind)?;
    Ok(message)
}

/// Announces that the worker has installed its handler.
pub(crate) fn ready<M: Fields>() -> Result<M, M::Error> {
    object("ready")
}

fn with_key<M: Fields>(kind: &str, key: ModelKey) -> Result<M, M::Error> {
    let mut message: M = object(kind)?;
    // Strings preserve all generation and count bits across JavaScript's numbers.
    message.set_string("generation", &key.generation.to_string())?;
    message.set_string("completed", &key.completed.to_string())?;
    message.set_string("map", key.map.slug())?;
    Ok(message)
}

fn number<M: Fields, N: FromStr>(message: &M, field: &str) -> Result<N, M::Error> {
    message.string(field)?.parse().map_err(|_| M::invalid())
}

fn key<M: Fields>(message: &M) -> Result<ModelKey, M::Error> {
    Ok(ModelKey {
        generation: number(message, "generation")?,
        completed: number(message, "completed")?,
        map: ModelMap::from_slug(&message.string("map")?).ok_or_else(M::invalid)?,
    })
}

fn key_and_kind<M: Fields>(message: &M) -> Result<(ModelKey, String), M::Error> {
    Ok((key(message)?, message.string("kind")?))
}

fn pair<M: Fields>(message: &M, field: &str) -> Result<[f64; 2], M::Error> {
    message.array(field)?.try_into().map_err(|_| M::invalid())
}

/// Writes a fit or hover request using the browser's field layout.
pub(crate) fn encode_request<M: Fields>(request: ModelRequest) -> Result<M, M::Error> {
    match request {
        ModelRequest::Fit {
            key,
            inputs,
            targets,
        } => {
            let mut message: M = with_key("fit", key)?;
            let flat: Vec<f64> = inputs.into_iter().flatten().collect();
            message.set_array("inputs", &flat)?;
            message.set_array("targets", &targets)?;
            Ok(message)
        }
        ModelRequest::Hover { key, unit } => with_unit(key, unit),
    }
}

fn with_unit<M: Fields>(key: ModelKey, unit: [f64; 2]) -> Result<M, M::Error> {
    let mut message: M = with_key("hover", key)?;
    message.set_array("unit", &unit)?;
    Ok(message)
}

fn decode_request<M: Fields>(message: &M) -> Result<ModelRequest, M::Error> {
    let (key, kind) = key_and_kind(message)?;
    match kind.as_str() {
        "fit" => decode_fit_request(message, key),
        "hover" => Ok(ModelRequest::Hover {
            key,
            unit: pair(message, "unit")?,
        }),
        _ => Err(M::invalid()),
    }
}

fn decode_fit_request<M: Fields>(message: &M, key: ModelKey) -> Result<ModelRequest, M::Error> {
    ModelRequest::fit_from_flat(key, &message.array("inputs")?, message.array("targets")?)
        .ok_or_else(M::invalid)
}

fn encode_reply<M: Fields>(reply: ModelReply) -> Result<M, M::Error> {
    match reply {
        ModelReply::Fit { key, raster } => encode_fit_reply(key, raster),
        ModelReply::Hover {
            key,
            unit,
            prediction,
        } => encode_hover_reply(key, unit, prediction),
    }
}

fn encode_fit_reply<M: Fields>(key: ModelKey, raster: Option<ModelRaster>) -> Result<M, M::Error> {
    let mut message: M = with_key("fit", key)?;
    if let Some(raster) = raster {
        message.set_string("points", &raster.points.to_string())?;
        message.set_array("values", &raster.values)?;
    }
    Ok(message)
}

fn encode_hover_reply<M: Fields>(
    key: ModelKey,
    unit: [f64; 2],
    prediction: Option<Prediction>,
) -> Result<M, M::Error> {
    let mut message: M = with_unit(key, unit)?;
    if let Some(prediction) = prediction {
        message.set_array("prediction", &[prediction.mean, prediction.deviation])?;
    }
    Ok(message)
}

fn decode_reply<M: Fields>(message: &M) -> Result<ModelReply, M::Error> {
    let (key, kind) = key_and_kind(message)?;
    match kind.as_str() {
        "fit" => Ok(ModelReply::Fit {
            key,
            raster: decode_raster(message)?,
        }),
        "hover" => decode_hover_reply(message, key),
        _ => Err(M::invalid()),
    }
}

fn decode_raster<M: Fields>(message: &M) -> Result<Option<ModelRaster>, M::Error> {
    if !message.has("points")? {
        return Ok(None);
    }
    let points = number(message, "points")?;
    let size = model_job::size(points);
    let values = message.array("values")?;
    if values.len() != size * size {
        return Err(M::invalid());
    }
    Ok(Some(ModelRaster {
        points,
        size,
        values,
    }))
}

fn decode_hover_reply<M: Fields>(message: &M, key: ModelKey) -> Result<ModelReply, M::Error> {
    let prediction = if message.has("prediction")? {
        let [mean, deviation] = pair(message, "prediction")?;
        Some(Prediction { mean, deviation })
    } else {
        None
    };
    Ok(ModelReply::Hover {
        key,
        unit: pair(message, "unit")?,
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

/// Answers one worker message, keeping the latest fit for subsequent hover requests.
pub(crate) fn handle<M: Fields>(
    message: &M,
    latest: &mut Option<(ModelKey, Belief)>,
) -> Result<M, M::Error> {
    decode_request(message)
        .map(|request| execute(request, latest))
        .and_then(encode_reply)
        .or_else(|_| object("error"))
}

/// Queues outgoing work until readiness and retains replies until the canvas polls.
#[derive(Default)]
pub(crate) struct Inbox<M> {
    ready: bool,
    failed: bool,
    queued: Vec<M>,
    replies: Vec<ModelReply>,
}

impl<M: Fields> Inbox<M> {
    /// Processes a worker message, flushing queued requests in order on readiness.
    pub(crate) fn receive(&mut self, message: &M, send: impl FnMut(&M) -> Result<(), M::Error>) {
        match message.string("kind").as_deref() {
            Ok("ready") => self.flush(send),
            Ok("error") | Err(_) => self.fail(),
            _ => match decode_reply(message) {
                Ok(reply) => self.replies.push(reply),
                Err(_) => self.fail(),
            },
        }
    }

    fn flush(&mut self, mut send: impl FnMut(&M) -> Result<(), M::Error>) {
        self.ready = true;
        for queued in mem::take(&mut self.queued) {
            if send(&queued).is_err() {
                self.fail();
                break;
            }
        }
    }

    /// Permanently marks the service unavailable.
    pub(crate) fn fail(&mut self) {
        self.failed = true;
    }

    /// Sends an encoded request or holds it until the worker is ready.
    ///
    /// The caller encodes first, so that encoding, which runs JavaScript
    /// property setters in the browser, never runs while the inbox is
    /// borrowed.
    pub(crate) fn request(
        &mut self,
        message: Result<M, M::Error>,
        send: impl FnOnce(&M) -> Result<(), M::Error>,
    ) -> Result<(), String> {
        let message = message.map_err(|_| "model request encoding failed")?;
        if self.failed {
            return Err("model worker unavailable".into());
        }
        if self.ready {
            send(&message).map_err(|_| "model worker send failed".into())
        } else {
            self.queued.push(message);
            Ok(())
        }
    }

    /// Returns all pending replies, or the service failure.
    pub(crate) fn poll(&mut self) -> Result<Vec<ModelReply>, String> {
        if self.failed {
            Err("model worker failed".into())
        } else {
            Ok(mem::take(&mut self.replies))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{
        Fields, Inbox, decode_reply, decode_request, encode_reply, encode_request, handle, ready,
    };
    use crate::belief::{ModelMap, Prediction};
    use crate::model_job::{self, ModelKey, ModelRaster, ModelReply, ModelRequest};

    #[derive(Debug, PartialEq)]
    enum Value {
        Text(String),
        Array(Vec<f64>),
    }

    #[derive(Debug, Default, PartialEq)]
    struct Message(BTreeMap<String, Value>);

    impl Fields for Message {
        type Error = &'static str;

        fn invalid() -> Self::Error {
            "invalid model worker message"
        }

        fn string(&self, name: &str) -> Result<String, Self::Error> {
            match self.0.get(name) {
                Some(Value::Text(value)) => Ok(value.clone()),
                _ => Err(Self::invalid()),
            }
        }

        fn array(&self, name: &str) -> Result<Vec<f64>, Self::Error> {
            match self.0.get(name) {
                Some(Value::Array(values)) => Ok(values.clone()),
                _ => Err(Self::invalid()),
            }
        }

        fn has(&self, name: &str) -> Result<bool, Self::Error> {
            Ok(self.0.contains_key(name))
        }

        fn set_string(&mut self, name: &str, value: &str) -> Result<(), Self::Error> {
            self.0
                .insert(name.to_owned(), Value::Text(value.to_owned()));
            Ok(())
        }

        fn set_array(&mut self, name: &str, values: &[f64]) -> Result<(), Self::Error> {
            self.0
                .insert(name.to_owned(), Value::Array(values.to_vec()));
            Ok(())
        }
    }

    const KEY: ModelKey = ModelKey {
        generation: u64::MAX,
        completed: 300,
        map: ModelMap::Mean,
    };

    fn message(kind: &str) -> Message {
        let mut message = Message::default();
        for (name, value) in [
            ("kind", kind),
            ("generation", "18446744073709551615"),
            ("completed", "300"),
            ("map", "mean"),
        ] {
            message.set_string(name, value).unwrap();
        }
        message
    }

    /// Requests keep their key strings and flat typed arrays.
    #[test]
    fn request_round_trips() {
        let encoded: Message = encode_request(ModelRequest::Fit {
            key: KEY,
            inputs: vec![vec![0.1, 0.2], vec![0.3, 0.4]],
            targets: vec![1.0, 2.0],
        })
        .unwrap();
        let mut expected = message("fit");
        expected.set_array("inputs", &[0.1, 0.2, 0.3, 0.4]).unwrap();
        expected.set_array("targets", &[1.0, 2.0]).unwrap();
        assert_eq!(encoded, expected);
        let ModelRequest::Fit {
            key,
            inputs,
            targets,
        } = decode_request(&encoded).unwrap()
        else {
            panic!("expected fit");
        };
        assert_eq!(key, KEY);
        assert_eq!(inputs, [vec![0.1, 0.2], vec![0.3, 0.4]]);
        assert_eq!(targets, [1.0, 2.0]);

        let encoded: Message = encode_request(ModelRequest::Hover {
            key: KEY,
            unit: [0.5, 0.7],
        })
        .unwrap();
        let mut expected = message("hover");
        expected.set_array("unit", &[0.5, 0.7]).unwrap();
        assert_eq!(encoded, expected);
        let ModelRequest::Hover { key, unit } = decode_request(&encoded).unwrap() else {
            panic!("expected hover");
        };
        assert_eq!(key, KEY);
        assert_eq!(
            unit.map(f64::to_bits),
            [0.5_f64.to_bits(), 0.7_f64.to_bits()]
        );
    }

    /// Optional payloads are absent from the message when the model has no answer.
    #[test]
    fn reply_round_trips() {
        for raster in [
            None,
            Some(ModelRaster {
                points: 129,
                size: 48,
                values: vec![-0.25; 2304],
            }),
        ] {
            let encoded: Message = encode_reply(ModelReply::Fit {
                key: KEY,
                raster: raster.clone(),
            })
            .unwrap();
            let mut expected = message("fit");
            if raster.is_some() {
                expected.set_string("points", "129").unwrap();
                expected.set_array("values", &vec![-0.25; 2304]).unwrap();
            }
            assert_eq!(encoded, expected);
            let ModelReply::Fit {
                key,
                raster: decoded,
            } = decode_reply(&encoded).unwrap()
            else {
                panic!("expected fit");
            };
            assert_eq!(key, KEY);
            assert_eq!(decoded, raster);
        }
        for prediction in [
            None,
            Some(Prediction {
                mean: -2.5,
                deviation: 0.6,
            }),
        ] {
            let encoded: Message = encode_reply(ModelReply::Hover {
                key: KEY,
                unit: [0.5, 0.7],
                prediction,
            })
            .unwrap();
            let mut expected = message("hover");
            expected.set_array("unit", &[0.5, 0.7]).unwrap();
            if prediction.is_some() {
                expected.set_array("prediction", &[-2.5, 0.6]).unwrap();
            }
            assert_eq!(encoded, expected);
            let ModelReply::Hover {
                key,
                unit,
                prediction: decoded,
            } = decode_reply(&encoded).unwrap()
            else {
                panic!("expected hover");
            };
            assert_eq!(key, KEY);
            assert_eq!(
                unit.map(f64::to_bits),
                [0.5_f64.to_bits(), 0.7_f64.to_bits()]
            );
            assert_eq!(
                decoded.map(|p| (p.mean, p.deviation)),
                prediction.map(|p| (p.mean, p.deviation))
            );
        }
    }

    /// Invalid fields fail decoding on both sides of the worker boundary.
    #[test]
    fn malformed_messages_are_refused() {
        for (field, value) in [
            ("kind", "?"),
            ("generation", "-1"),
            ("completed", "x"),
            ("map", "?"),
        ] {
            let mut malformed = message("hover");
            malformed.set_array("unit", &[0.1, 0.2]).unwrap();
            malformed.set_string(field, value).unwrap();
            assert_eq!(
                decode_request(&malformed).unwrap_err(),
                Message::invalid(),
                "{field}"
            );
            assert_eq!(
                decode_reply(&malformed).unwrap_err(),
                Message::invalid(),
                "{field}"
            );
        }
        for field in ["generation", "completed", "map", "kind", "unit"] {
            let mut missing = message("hover");
            missing.set_array("unit", &[0.1, 0.2]).unwrap();
            missing.0.remove(field);
            assert_eq!(
                decode_request(&missing).unwrap_err(),
                Message::invalid(),
                "{field}"
            );
            assert_eq!(
                decode_reply(&missing).unwrap_err(),
                Message::invalid(),
                "{field}"
            );
        }
        for field in ["kind", "generation", "completed", "map"] {
            let mut wrong_type = message("hover");
            wrong_type.set_array("unit", &[0.1, 0.2]).unwrap();
            wrong_type.set_array(field, &[1.0]).unwrap();
            assert_eq!(
                decode_request(&wrong_type).unwrap_err(),
                Message::invalid(),
                "{field}"
            );
            assert_eq!(
                decode_reply(&wrong_type).unwrap_err(),
                Message::invalid(),
                "{field}"
            );
        }
    }

    /// Wrong array types or lengths and invalid raster counts are refused.
    #[test]
    fn malformed_payloads_are_refused() {
        let mut hover = message("hover");
        hover.set_array("unit", &[0.1]).unwrap();
        assert_eq!(decode_request(&hover).unwrap_err(), Message::invalid());
        assert_eq!(decode_reply(&hover).unwrap_err(), Message::invalid());
        hover.set_string("unit", "wrong type").unwrap();
        assert_eq!(decode_request(&hover).unwrap_err(), Message::invalid());
        assert_eq!(decode_reply(&hover).unwrap_err(), Message::invalid());
        hover.set_array("unit", &[0.1, 0.2]).unwrap();
        hover.set_array("prediction", &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(decode_reply(&hover).unwrap_err(), Message::invalid());
        hover.set_string("prediction", "wrong type").unwrap();
        assert_eq!(decode_reply(&hover).unwrap_err(), Message::invalid());

        for field in ["inputs", "targets"] {
            let mut missing = message("fit");
            missing.set_array("inputs", &[0.1, 0.2]).unwrap();
            missing.set_array("targets", &[2.0]).unwrap();
            missing.0.remove(field);
            assert_eq!(
                decode_request(&missing).unwrap_err(),
                Message::invalid(),
                "{field}"
            );
            missing.set_string(field, "wrong type").unwrap();
            assert_eq!(
                decode_request(&missing).unwrap_err(),
                Message::invalid(),
                "{field}"
            );
        }
        let mut fit = message("fit");
        fit.set_array("inputs", &[0.1]).unwrap();
        fit.set_array("targets", &[2.0]).unwrap();
        assert_eq!(decode_request(&fit).unwrap_err(), Message::invalid());
        fit.set_array("inputs", &[0.1, f64::NAN]).unwrap();
        assert_eq!(decode_request(&fit).unwrap_err(), Message::invalid());
        fit.set_string("inputs", "wrong type").unwrap();
        assert_eq!(decode_request(&fit).unwrap_err(), Message::invalid());
        fit.set_string("points", "x").unwrap();
        assert_eq!(decode_reply(&fit).unwrap_err(), Message::invalid());
        fit.set_string("points", "128").unwrap();
        assert_eq!(decode_reply(&fit).unwrap_err(), Message::invalid());
        fit.set_string("values", "wrong type").unwrap();
        assert_eq!(decode_reply(&fit).unwrap_err(), Message::invalid());
        fit.set_array("values", &vec![0.0; 4095]).unwrap();
        assert_eq!(decode_reply(&fit).unwrap_err(), Message::invalid());
        fit.set_array("values", &vec![0.0; 4097]).unwrap();
        assert_eq!(decode_reply(&fit).unwrap_err(), Message::invalid());
        fit.set_array("values", &vec![0.0; 4096]).unwrap();
        assert!(matches!(
            decode_reply(&fit),
            Ok(ModelReply::Fit {
                raster: Some(ModelRaster { size: 64, .. }),
                ..
            })
        ));
    }

    /// A successful fit owns hover for its key until the next fit, even a failed one.
    #[test]
    fn worker_executes_jobs_and_announces_errors() {
        let mut model = None;
        let readiness: Message = ready().unwrap();
        assert_eq!(
            readiness.0,
            BTreeMap::from([("kind".to_owned(), Value::Text("ready".to_owned()))])
        );
        let bad = handle(&Message::default(), &mut model).unwrap();
        assert_eq!(
            bad.0,
            BTreeMap::from([("kind".to_owned(), Value::Text("error".to_owned()))])
        );

        let inputs = vec![vec![0.1, 0.2], vec![0.3, 0.4], vec![0.8, 0.6]];
        let targets = vec![1.0, 2.0, 0.0];
        let (_, expected) =
            model_job::fit(KEY.map, model_job::size(inputs.len()), &inputs, &targets).unwrap();
        let fit: Message = encode_request(ModelRequest::Fit {
            key: KEY,
            inputs,
            targets,
        })
        .unwrap();
        let fitted = handle(&fit, &mut model).unwrap();
        assert_eq!(fitted.string("points").unwrap(), "3");
        assert_eq!(expected.values.len(), 4096);
        // The worker sends the fitted raster's samples, bit for bit.
        let values = fitted.array("values").unwrap();
        assert!(values.iter().any(|value| *value != 0.0));
        assert_eq!(
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let hover: Message = encode_request(ModelRequest::Hover {
            key: KEY,
            unit: [0.1, 0.2],
        })
        .unwrap();
        let reading = handle(&hover, &mut model)
            .unwrap()
            .array("prediction")
            .unwrap();
        assert!((reading[0] - 1.0).abs() < 0.01, "{reading:?}");
        assert!((0.0..0.01).contains(&reading[1]), "{reading:?}");
        let stale: Message = encode_request(ModelRequest::Hover {
            key: ModelKey {
                completed: 301,
                ..KEY
            },
            unit: [0.1, 0.2],
        })
        .unwrap();
        assert!(
            !handle(&stale, &mut model)
                .unwrap()
                .has("prediction")
                .unwrap()
        );

        let fit: Message = encode_request(ModelRequest::Fit {
            key: KEY,
            inputs: Vec::new(),
            targets: Vec::new(),
        })
        .unwrap();
        assert_eq!(handle(&fit, &mut model).unwrap(), message("fit"));
        assert!(
            !handle(&hover, &mut model)
                .unwrap()
                .has("prediction")
                .unwrap()
        );
    }

    /// Readiness flushes in order, polling drains replies, and failures are permanent.
    #[test]
    fn inbox_handles_ready_replies_and_failure() {
        let mut inbox = Inbox::<Message>::default();
        let mut sent = Vec::new();
        let hover = || ModelRequest::Hover {
            key: KEY,
            unit: [0.1, 0.2],
        };
        inbox
            .request(encode_request(hover()), |_| {
                panic!("must queue until ready")
            })
            .unwrap();
        inbox
            .request(
                encode_request(ModelRequest::Fit {
                    key: KEY,
                    inputs: vec![],
                    targets: vec![],
                }),
                |_| panic!("must queue until ready"),
            )
            .unwrap();
        let ready = ready::<Message>().unwrap();
        inbox.receive(&ready, |msg| {
            sent.push(msg.string("kind").unwrap());
            Ok(())
        });
        inbox
            .request(encode_request(hover()), |msg| {
                sent.push(msg.string("kind").unwrap());
                Ok(())
            })
            .unwrap();
        assert_eq!(sent, ["hover", "fit", "hover"]);
        let reply: Message = encode_reply(ModelReply::Fit {
            key: KEY,
            raster: None,
        })
        .unwrap();
        inbox.receive(&reply, |_| panic!("reply must not send"));
        assert!(matches!(
            inbox.poll().unwrap().as_slice(),
            [ModelReply::Fit {
                key: KEY,
                raster: None
            }]
        ));
        assert!(inbox.poll().unwrap().is_empty());
        assert_eq!(
            inbox
                .request(encode_request(hover()), |_| Err("send error"))
                .unwrap_err(),
            "model worker send failed"
        );
        assert!(inbox.poll().unwrap().is_empty());
        inbox.fail();
        inbox.receive(&ready, |_| panic!("nothing queued"));
        assert_eq!(
            inbox
                .request(encode_request(hover()), |_| panic!("unavailable"))
                .unwrap_err(),
            "model worker unavailable"
        );
        assert_eq!(inbox.poll().unwrap_err(), "model worker failed");
    }

    /// An encoding failure is reported first, sends nothing, and leaves the inbox usable.
    #[test]
    fn inbox_reports_an_encoding_failure_before_its_state() {
        let mut inbox = Inbox::<Message>::default();
        assert_eq!(
            inbox
                .request(Err(Message::invalid()), |_| panic!("nothing to send"))
                .unwrap_err(),
            "model request encoding failed"
        );
        assert!(inbox.poll().unwrap().is_empty());
        inbox.fail();
        assert_eq!(
            inbox
                .request(Err(Message::invalid()), |_| panic!("nothing to send"))
                .unwrap_err(),
            "model request encoding failed"
        );
    }

    /// The first failed queue send stops the flush and leaves the inbox failed.
    #[test]
    fn inbox_stops_after_a_failed_flush_or_bad_message() {
        let mut inbox = Inbox::<Message>::default();
        for x in [0.1, 0.2] {
            inbox
                .request(
                    encode_request(ModelRequest::Hover {
                        key: KEY,
                        unit: [x, 0.3],
                    }),
                    |_| panic!("must queue"),
                )
                .unwrap();
        }
        let mut sent = Vec::new();
        inbox.receive(&ready::<Message>().unwrap(), |msg| {
            sent.push(msg.array("unit").unwrap());
            Err("send error")
        });
        assert_eq!(sent, [vec![0.1, 0.3]]);
        assert_eq!(inbox.poll().unwrap_err(), "model worker failed");

        let bad = handle(&Message::default(), &mut None).unwrap();
        for message in [bad, Message::default(), message("unrecognized")] {
            let mut inbox = Inbox::<Message>::default();
            inbox.receive(&message, |_| panic!("no message to send"));
            assert_eq!(inbox.poll().unwrap_err(), "model worker failed");
        }
    }
}
