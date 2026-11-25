//! Worker lifetime, readiness queue, and repaint notifications.

use std::cell::RefCell;
use std::fmt::{Debug, Formatter};
use std::rc::Rc;
use std::{fmt, mem};

use web_sys::wasm_bindgen::closure::Closure;
use web_sys::wasm_bindgen::{JsCast, JsValue};
use web_sys::{Event, MessageEvent, Worker, WorkerOptions, WorkerType};

use super::Shared;
use crate::model_job::{ModelReply, ModelRequest, ModelService};
use crate::model_worker;

#[derive(Default)]
struct Inbox {
    ready: bool,
    failed: bool,
    queued: Vec<JsValue>,
    replies: Vec<ModelReply>,
}

pub(super) struct WorkerService {
    worker: Worker,
    inbox: Shared<Inbox>,
    _message: Closure<dyn FnMut(MessageEvent)>,
    _error: Closure<dyn FnMut(Event)>,
}

impl Debug for WorkerService {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerService").finish_non_exhaustive()
    }
}

fn wake(context: &Shared<Option<egui::Context>>) {
    if let Some(context) = context.borrow().as_ref() {
        context.request_repaint();
    }
}

impl WorkerService {
    pub(super) fn new(context: Shared<Option<egui::Context>>) -> Option<Self> {
        // Trunk workers keep the binary name, without a content hash. A
        // relative URL also works under a versioned /demo/ public URL.
        let options = WorkerOptions::new();
        options.set_type(WorkerType::Module);
        let worker = Worker::new_with_options("./atune_showcase_model_loader.js", &options).ok()?;
        let inbox = Rc::new(RefCell::new(Inbox::default()));
        let messages = Rc::clone(&inbox);
        let sender = worker.clone();
        let message_context = Rc::clone(&context);
        let message = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
            let mut inbox = messages.borrow_mut();
            let data = event.data();
            match model_worker::kind(&data).as_deref() {
                Ok("ready") => {
                    inbox.ready = true;
                    for queued in mem::take(&mut inbox.queued) {
                        if sender.post_message(&queued).is_err() {
                            inbox.failed = true;
                            break;
                        }
                    }
                }
                Ok("error") | Err(_) => inbox.failed = true,
                _ => match model_worker::decode_reply(&data) {
                    Ok(reply) => inbox.replies.push(reply),
                    Err(_) => inbox.failed = true,
                },
            }
            wake(&message_context);
        });
        let errors = Rc::clone(&inbox);
        let error = Closure::<dyn FnMut(Event)>::new(move |event: Event| {
            // Suppress the browser's default console error; the canvas recovers.
            event.prevent_default();
            errors.borrow_mut().failed = true;
            wake(&context);
        });
        worker.set_onmessage(Some(message.as_ref().unchecked_ref()));
        worker.set_onerror(Some(error.as_ref().unchecked_ref()));
        worker.set_onmessageerror(Some(error.as_ref().unchecked_ref()));
        Some(Self {
            worker,
            inbox,
            _message: message,
            _error: error,
        })
    }
}

impl ModelService for WorkerService {
    fn request(&mut self, request: ModelRequest) -> Result<(), String> {
        let message =
            model_worker::encode_request(request).map_err(|_| "model request encoding failed")?;
        let mut inbox = self.inbox.borrow_mut();
        if inbox.failed {
            return Err("model worker unavailable".into());
        }
        if inbox.ready {
            self.worker
                .post_message(&message)
                .map_err(|_| "model worker send failed".into())
        } else {
            inbox.queued.push(message);
            Ok(())
        }
    }

    fn poll(&mut self) -> Result<Vec<ModelReply>, String> {
        let mut inbox = self.inbox.borrow_mut();
        if inbox.failed {
            Err("model worker failed".into())
        } else {
            Ok(mem::take(&mut inbox.replies))
        }
    }
}

impl Drop for WorkerService {
    fn drop(&mut self) {
        self.worker.set_onmessage(None);
        self.worker.set_onerror(None);
        self.worker.set_onmessageerror(None);
        self.worker.terminate();
    }
}
