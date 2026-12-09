use std::cell::RefCell;

use rig_ecs::tasks::Wake;
use wasm_bindgen::prelude::*;

use super::BrowserAgent;

fn wake() {
    if let (Some(window), Ok(event)) = (web_sys::window(), web_sys::Event::new("rig-agent-wake")) {
        let _ = window.dispatch_event(&event);
    }
}

thread_local! {
    static AGENT: RefCell<Option<BrowserAgent>> = const { RefCell::new(None) };
}

fn js_error(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

fn with_agent<T>(f: impl FnOnce(&mut BrowserAgent) -> T) -> Result<T, JsValue> {
    AGENT.with(|slot| {
        let mut slot = slot.try_borrow_mut().map_err(js_error)?;
        slot.as_mut()
            .map(f)
            .ok_or_else(|| js_error("Agent is not initialized"))
    })
}

#[wasm_bindgen]
pub fn init() -> Result<(), JsValue> {
    AGENT.with(|slot| {
        let mut slot = slot.try_borrow_mut().map_err(js_error)?;
        if slot.is_none() {
            *slot = Some(BrowserAgent::new(Wake::new(wake)).map_err(js_error)?);
        }
        Ok(())
    })
}

#[wasm_bindgen]
pub fn send(input: &str) -> Result<String, JsValue> {
    with_agent(|agent| agent.step(Some(input)))?.map_err(js_error)
}

#[wasm_bindgen]
pub fn stop() -> Result<String, JsValue> {
    with_agent(BrowserAgent::stop)?.map_err(js_error)
}

#[wasm_bindgen]
pub fn tick() -> Result<String, JsValue> {
    with_agent(|agent| agent.step(None))?.map_err(js_error)
}

fn read_agent<T>(f: impl FnOnce(&BrowserAgent) -> T) -> Option<T> {
    AGENT.with(|slot| slot.try_borrow().ok()?.as_ref().map(f))
}

#[wasm_bindgen]
pub fn is_busy() -> bool {
    read_agent(BrowserAgent::is_busy).unwrap_or_default()
}

#[wasm_bindgen]
pub fn notes_json() -> String {
    read_agent(BrowserAgent::notes_json)
        .and_then(Result::ok)
        .unwrap_or_else(|| "{}".into())
}
