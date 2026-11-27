//! Browser worker lifetime and repaint notifications.

use std::cell::RefCell;
use std::fmt::{self, Debug, Formatter};
use std::rc::Rc;

use web_sys::wasm_bindgen::JsCast;
use web_sys::wasm_bindgen::closure::Closure;
use web_sys::{Event, MessageEvent, Worker, WorkerOptions, WorkerType};

use super::Shared;
use crate::model_job::{ModelReply, ModelRequest, ModelService};
use crate::model_worker::Message;
use crate::page::worker::{self, Inbox};

pub(super) struct WorkerService {
    worker: Worker,
    inbox: Shared<Inbox<Message>>,
    _message: Closure<dyn FnMut(MessageEvent)>,
    _error: Closure<dyn FnMut(Event)>,
}

impl Debug for WorkerService {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerService").finish_non_exhaustive()
    }
}

pub(super) fn wake(context: &Shared<Option<egui::Context>>) {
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
        let inbox = Rc::new(RefCell::new(Inbox::<Message>::default()));
        let messages = Rc::clone(&inbox);
        let sender = worker.clone();
        let message_context = Rc::clone(&context);
        let message = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
            let mut inbox = messages.borrow_mut();
            inbox.receive(&Message(event.data()), |queued| {
                sender.post_message(&queued.0)
            });
            wake(&message_context);
        });
        let errors = Rc::clone(&inbox);
        let error = Closure::<dyn FnMut(Event)>::new(move |event: Event| {
            // Suppress the browser's default console error; the canvas recovers.
            event.prevent_default();
            errors.borrow_mut().fail();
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
        // Encode before borrowing: a property setter that dispatches a worker
        // error synchronously must find the inbox free.
        let message = worker::encode_request(request);
        self.inbox
            .borrow_mut()
            .request(message, |message| self.worker.post_message(&message.0))
    }

    fn poll(&mut self) -> Result<Vec<ModelReply>, String> {
        self.inbox.borrow_mut().poll()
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
