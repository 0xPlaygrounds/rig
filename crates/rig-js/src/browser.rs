//! The browser's workers: each run gets a hidden `<iframe>` sandboxed to
//! `allow-scripts` alone, so its origin is opaque, with a CSP that allows
//! no network, and inside it a dedicated Worker that runs
//! [`WORKER_BOOTSTRAP`]. The host talks to it over a `MessageChannel` it
//! hands the iframe once it loaded; removing the iframe kills the worker.

use std::time::Duration;

use futures::StreamExt;
use futures::channel::mpsc::{UnboundedReceiver, unbounded};
use js_sys::{Array, Promise};
use rig_core::wasm_compat::WasmBoxedFuture;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{HtmlIFrameElement, MessageChannel, MessageEvent, MessagePort};

use crate::{JsWorker, SpawnWorker, WORKER_BOOTSTRAP, WorkerError};

/// What the iframe may do: run its inline relay, `eval` (the program is
/// compiled with the `AsyncFunction` constructor) and `blob:` workers, and
/// nothing else, no network above all. Its worker inherits it.
const CSP: &str = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; \
    worker-src blob:; connect-src 'none'";

/// The iframe's script: starts the worker and relays its messages.
const RELAY: &str = include_str!("sandbox_relay.js");

/// Starts a sandboxed iframe and worker per run.
pub(crate) struct SandboxedWorkers;

impl SpawnWorker for SandboxedWorkers {
    fn spawn(&self) -> Result<Box<dyn JsWorker>, WorkerError> {
        SandboxedWorker::start()
            .map(|worker| Box::new(worker) as Box<dyn JsWorker>)
            .map_err(|error| WorkerError::Start(describe(&error)))
    }
}

/// One run's iframe, its worker, and the host's end of their channel.
struct SandboxedWorker {
    iframe: Option<HtmlIFrameElement>,
    port: MessagePort,
    received: UnboundedReceiver<String>,
    _on_message: Closure<dyn FnMut(MessageEvent)>,
    _on_load: Closure<dyn FnMut()>,
}

impl SandboxedWorker {
    fn start() -> Result<Self, JsValue> {
        let document = web_sys::window()
            .and_then(|window| window.document())
            .ok_or_else(|| JsValue::from_str("no document"))?;
        let body = document
            .body()
            .ok_or_else(|| JsValue::from_str("the document has no body"))?;
        let iframe: HtmlIFrameElement = document.create_element("iframe")?.dyn_into()?;
        iframe.set_attribute("sandbox", "allow-scripts")?;
        iframe.set_attribute("hidden", "")?;
        iframe.set_srcdoc(&format!(
            "<!doctype html><meta http-equiv=\"Content-Security-Policy\" content=\"{CSP}\">\
             <script>{RELAY}</script>"
        ));
        let channel = MessageChannel::new()?;
        let port = channel.port1();
        let (sender, received) = unbounded();
        let on_message = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
            if let Some(text) = event.data().as_string() {
                sender.unbounded_send(text).ok();
            }
        });
        port.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        let theirs = channel.port2();
        let loaded = iframe.clone();
        let on_load = Closure::<dyn FnMut()>::new(move || {
            if let Some(window) = loaded.content_window() {
                let source = JsValue::from_str(WORKER_BOOTSTRAP);
                window
                    .post_message_with_transfer(&source, "*", &Array::of1(&theirs))
                    .ok();
            }
        });
        iframe.set_onload(Some(on_load.as_ref().unchecked_ref()));
        body.append_child(&iframe)?;
        Ok(Self {
            iframe: Some(iframe),
            port,
            received,
            _on_message: on_message,
            _on_load: on_load,
        })
    }
}

impl JsWorker for SandboxedWorker {
    fn post(&mut self, message: String) -> Result<(), WorkerError> {
        if self.iframe.is_none() {
            return Err(WorkerError::Gone);
        }
        self.port
            .post_message(&JsValue::from_str(&message))
            .map_err(|_| WorkerError::Gone)
    }

    fn next(&mut self) -> WasmBoxedFuture<'_, Option<String>> {
        Box::pin(self.received.next())
    }

    fn sleep(&self, duration: Duration) -> WasmBoxedFuture<'static, ()> {
        let millis = i32::try_from(duration.as_millis()).unwrap_or(i32::MAX);
        let timer = Promise::new(&mut |resolve, _| {
            if let Some(window) = web_sys::window() {
                window
                    .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, millis)
                    .ok();
            }
        });
        Box::pin(async move {
            JsFuture::from(timer).await.ok();
        })
    }

    fn terminate(&mut self) {
        let Some(iframe) = self.iframe.take() else {
            return;
        };
        self.port.set_onmessage(None);
        self.port.close();
        iframe.set_onload(None);
        // Its document goes, and with it the worker.
        iframe.remove();
        self.received.close();
    }
}

impl Drop for SandboxedWorker {
    fn drop(&mut self) {
        self.terminate();
    }
}

/// A JavaScript error as text.
fn describe(error: &JsValue) -> String {
    error
        .as_string()
        .or_else(|| {
            error
                .dyn_ref::<js_sys::Error>()
                .map(|error| String::from(error.message()))
        })
        .unwrap_or_else(|| format!("{error:?}"))
}
