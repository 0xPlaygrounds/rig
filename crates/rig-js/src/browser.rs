//! The browser's workers: each run gets a hidden `<iframe>` sandboxed to
//! `allow-scripts` alone, so its origin is opaque, with a CSP that allows
//! no network, and inside it a dedicated Worker that runs
//! [`WORKER_BOOTSTRAP`]. The host talks to it over a `MessageChannel` it
//! hands the iframe once it loaded; removing the iframe kills the worker.

use std::time::Duration;

use async_channel::{Receiver, TrySendError};
use futures::channel::oneshot;
use js_sys::Array;
use rig_core::wasm_compat::WasmBoxedFuture;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use web_sys::{HtmlIFrameElement, MessageChannel, MessageEvent, MessagePort, Window};

use crate::bridge::Limits;
use crate::{JsWorker, SpawnWorker, WORKER_BOOTSTRAP, WorkerError};

/// What the iframe may do: run its inline relay, `eval` (the program is
/// compiled with the `AsyncFunction` constructor) and `blob:` workers, and
/// nothing else, no network above all. Its worker inherits it.
const CSP: &str = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; \
    worker-src blob:; connect-src 'none'";

/// The iframe's script: starts the worker and relays its messages.
const RELAY: &str = include_str!("sandbox_relay.js");

/// Messages from the worker waiting for the host. The host reads each as it
/// comes, so only a worker that floods it fills this; the run then ends.
const QUEUED: usize = 128;

/// Starts a sandboxed iframe and worker per run.
pub(crate) struct SandboxedWorkers;

impl SpawnWorker for SandboxedWorkers {
    fn spawn(&self, limits: &Limits) -> Result<Box<dyn JsWorker>, WorkerError> {
        SandboxedWorker::start(limits.max_message_bytes)
            .map(|worker| Box::new(worker) as Box<dyn JsWorker>)
            .map_err(|error| WorkerError::Start(describe(&error)))
    }
}

/// One run's iframe, its worker, and the host's end of their channel.
struct SandboxedWorker {
    iframe: Option<HtmlIFrameElement>,
    port: MessagePort,
    received: Receiver<String>,
    _on_message: Closure<dyn FnMut(MessageEvent)>,
    _on_load: Closure<dyn FnMut()>,
}

impl SandboxedWorker {
    /// Starts a run's iframe and worker. A message over `max_message_bytes`,
    /// or one more than the queue holds, closes the channel, which ends the
    /// run, rather than be kept.
    fn start(max_message_bytes: usize) -> Result<Self, JsValue> {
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
        let (sender, received) = async_channel::bounded(QUEUED);
        let on_message = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
            let Some(text) = event.data().as_string() else {
                return;
            };
            if text.len() > max_message_bytes
                || matches!(sender.try_send(text), Err(TrySendError::Full(_)))
            {
                sender.close();
            }
        });
        port.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        let theirs = channel.port2();
        let loaded = iframe.clone();
        let on_load = Closure::<dyn FnMut()>::new(move || {
            // The port goes once: a reload of the iframe gets nothing.
            loaded.set_onload(None);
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
        Box::pin(async move { self.received.recv().await.ok() })
    }

    fn sleep(&self, duration: Duration) -> Result<WasmBoxedFuture<'static, ()>, WorkerError> {
        let window =
            web_sys::window().ok_or_else(|| WorkerError::Start("no window to time".to_owned()))?;
        let millis = i32::try_from(duration.as_millis()).unwrap_or(i32::MAX);
        let (fire, fired) = oneshot::channel();
        let mut fire = Some(fire);
        let on_timeout = Closure::<dyn FnMut()>::new(move || {
            if let Some(fire) = fire.take() {
                fire.send(()).ok();
            }
        });
        let handle = window
            .set_timeout_with_callback_and_timeout_and_arguments_0(
                on_timeout.as_ref().unchecked_ref(),
                millis,
            )
            .map_err(|error| WorkerError::Start(describe(&error)))?;
        let timer = Timer {
            window,
            handle,
            _on_timeout: on_timeout,
        };
        Ok(Box::pin(async move {
            let _timer = timer;
            fired.await.ok();
        }))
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

/// A `setTimeout` timer whose handle and JS closure are both released on drop,
/// avoiding any unsettled `JsFuture` callback cycle when cleared early.
struct Timer {
    window: Window,
    handle: i32,
    _on_timeout: Closure<dyn FnMut()>,
}

impl Drop for Timer {
    fn drop(&mut self) {
        self.window.clear_timeout_with_handle(self.handle);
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
