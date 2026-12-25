#![allow(
    dead_code,
    reason = "shared helpers used selectively across test suites"
)]

use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rig_harness::rig_core::completion::Effort;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};
use tokio::sync::mpsc;

use crate::bridge::harness::{Event, Part, Prompt};

#[allow(unused_macros)]
macro_rules! need {
    ($expr:expr $(,)?) => {
        $crate::bridge::test_support::need!($expr, "expected Some for `{}`", stringify!($expr))
    };
    ($expr:expr, $($arg:tt)+) => {{
        let value = $expr;
        assert!(value.is_some(), $($arg)+);
        let Some(value) = value else { return };
        value
    }};
}

#[allow(unused_macros)]
macro_rules! need_ok {
    ($expr:expr $(,)?) => {
        $crate::bridge::test_support::need_ok!(
            $expr,
            format_args!("expected Ok for `{}`", stringify!($expr))
        )
    };
    ($expr:expr, $msg:expr) => {{
        let result = $expr;
        assert!(result.is_ok(), "{}: {:?}", $msg, result.as_ref().err());
        let Ok(value) = result else { return };
        value
    }};
}

#[allow(unused_imports)]
pub(crate) use {need, need_ok};

pub(crate) fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) struct TempDir(PathBuf);

impl TempDir {
    pub(crate) fn new(prefix: &str) -> Self {
        Self(std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4().simple())))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn jsonrpc_notify(method: &str, params: Value) -> Value {
    json!({ "method": method, "params": params })
}

pub(crate) fn jsonrpc_ok(id: &Value, result: Value) -> Value {
    json!({ "id": id, "result": result })
}

pub(crate) fn jsonrpc_err(id: &Value, code: i64, message: &str) -> Value {
    json!({ "id": id, "error": { "code": code, "message": message } })
}

pub(crate) fn sent<'a>(received: &'a [Value], method: &str) -> Vec<&'a Value> {
    received
        .iter()
        .filter(|message| message.get("method").and_then(Value::as_str) == Some(method))
        .collect()
}

pub(crate) fn reply_for(received: &[Value], id: u64) -> Value {
    received
        .iter()
        .find(|m| m.get("method").is_none() && m.get("id").and_then(Value::as_u64) == Some(id))
        .cloned()
        .unwrap_or_default()
}

pub(crate) fn drain_events(rx: &mut mpsc::UnboundedReceiver<Event>) -> Vec<Event> {
    std::iter::from_fn(|| rx.try_recv().ok()).collect()
}

pub(crate) fn prompt_text(text: &str) -> Prompt {
    prompt_with_effort(text, None)
}

pub(crate) fn prompt_with_effort(text: &str, effort: Option<Effort>) -> Prompt {
    Prompt {
        parts: vec![Part::text(text)],
        effort,
    }
}

pub(crate) fn duplex_jsonrpc_server(
    stream: DuplexStream,
    received: Arc<Mutex<Vec<Value>>>,
    noise: bool,
    mut responder: impl FnMut(&Value) -> Option<Vec<Value>> + Send + 'static,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let (reader, mut writer) = tokio::io::split(stream);
        let mut lines = BufReader::new(reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            lock_or_recover(&received).push(msg.clone());
            let Some(out) = responder(&msg) else {
                return;
            };
            for mut item in out {
                let encoded = if noise {
                    if let Some(obj) = item.as_object_mut() {
                        obj.entry("jsonrpc".to_owned()).or_insert("2.0".into());
                    }
                    format!("not json\n{item}\n")
                } else {
                    format!("{item}\n")
                };
                if writer.write_all(encoded.as_bytes()).await.is_err() {
                    return;
                }
            }
        }
    })
}
