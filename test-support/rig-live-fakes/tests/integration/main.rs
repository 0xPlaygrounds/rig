//! Each protocol's fake played against a plain socket client, and the engine's
//! strictness and clock.

mod engine;
mod gemini;
mod gpt_live;
mod http;
mod phone;
mod realtime;

use std::fmt::Display;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use rig_live_fakes::Frame;
use serde_json::Value;
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

/// Fails with `what` unless `ok`.
pub fn ensure(
    ok: bool,
    what: impl Display,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if ok {
        Ok(())
    } else {
        Err(what.to_string().into())
    }
}

/// Guards a step that a broken fake would leave hanging.
pub async fn within<F: Future>(
    future: F,
) -> Result<F::Output, Box<dyn std::error::Error + Send + Sync>> {
    tokio::time::timeout(Duration::from_secs(10), future)
        .await
        .map_err(|_| "timed out".into())
}

pub async fn connect(
    url: &str,
) -> Result<WebSocketStream<MaybeTlsStream<TcpStream>>, Box<dyn std::error::Error + Send + Sync>> {
    Ok(within(tokio_tungstenite::connect_async(url)).await??.0)
}

/// The next message of a socket, with whether it came in a binary frame.
pub async fn next(
    ws: &mut WebSocketStream<MaybeTlsStream<TcpStream>>,
) -> Result<(Value, bool), Box<dyn std::error::Error + Send + Sync>> {
    loop {
        match within(ws.next()).await?.ok_or("socket ended")?? {
            Message::Text(text) => return Ok((serde_json::from_str(text.as_str())?, false)),
            Message::Binary(bytes) => return Ok((serde_json::from_slice(&bytes)?, true)),
            Message::Close(frame) => return Err(format!("closed: {frame:?}").into()),
            _ => {}
        }
    }
}

pub async fn send(
    ws: &mut WebSocketStream<MaybeTlsStream<TcpStream>>,
    value: Value,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    Ok(ws.send(Message::text(value.to_string())).await?)
}

/// The `type`, `event` or top-level key of each recorded frame, in order.
pub fn kinds(frames: &[Frame]) -> Vec<String> {
    frames
        .iter()
        .map(|frame| {
            let value = &frame.value;
            ["type", "event", "method"]
                .iter()
                .find_map(|key| value.get(key).and_then(Value::as_str))
                .map(str::to_owned)
                .or_else(|| value.as_object().and_then(|o| o.keys().next().cloned()))
                .unwrap_or_default()
        })
        .collect()
}

/// The value at a JSON pointer, or null.
pub fn at(value: &Value, pointer: &str) -> Value {
    value.pointer(pointer).cloned().unwrap_or(Value::Null)
}
