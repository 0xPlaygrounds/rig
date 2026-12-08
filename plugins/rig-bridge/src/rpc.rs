//! Line-delimited JSON-RPC framing and short-lived probes shared by harnesses.

use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

use rig_harness::rig_tools::process::Process;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::sync::mpsc;

use crate::harness::{Event, LossyLines};

/// Why a request failed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RpcError {
    /// The program is gone.
    Closed,
    /// The program answered with an error.
    Refused { code: i64, message: String },
}

impl fmt::Display for RpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed => f.write_str("the program exited"),
            Self::Refused { code, message } => write!(f, "{message} ({code})"),
        }
    }
}

impl From<RpcError> for String {
    fn from(why: RpcError) -> Self {
        why.to_string()
    }
}

/// What a response says: its result, or how the program refused. An
/// `error` that is null is none.
pub(crate) fn parse_response(message: &Value) -> Result<Value, RpcError> {
    let Some(error) = message.get("error").filter(|error| !error.is_null()) else {
        return Ok(message.get("result").cloned().unwrap_or(Value::Null));
    };
    let code = error.get("code").and_then(Value::as_i64);
    let message = error.get("message").and_then(Value::as_str);
    Err(RpcError::Refused {
        code: code.unwrap_or_default(),
        message: message.unwrap_or("the request failed").to_owned(),
    })
}

/// What an incoming message is.
pub(crate) enum Incoming<'a> {
    /// A response, to the request with this id.
    Answer(Option<u64>),
    /// A request of the program's, to answer under `id`.
    Asked {
        id: &'a Value,
        method: &'a str,
        params: &'a Value,
    },
    /// A notification.
    Told { method: &'a str, params: &'a Value },
}

/// Tells a response, a request and a notification apart.
pub(crate) fn incoming(message: &Value) -> Incoming<'_> {
    let Some(method) = message.get("method").and_then(Value::as_str) else {
        return Incoming::Answer(message.get("id").and_then(Value::as_u64));
    };
    let params = message.get("params").unwrap_or(&Value::Null);
    match message.get("id").filter(|id| !id.is_null()) {
        Some(id) => Incoming::Asked { id, method, params },
        None => Incoming::Told { method, params },
    }
}

/// Newline-delimited JSON transport over a child process's stdio pipes.
pub(crate) struct Transport<R, W> {
    lines: LossyLines<R>,
    writer: W,
    next_id: u64,
}

impl<R: AsyncRead + Unpin, W: AsyncWrite + Unpin> Transport<R, W> {
    pub(crate) fn new(reader: R, writer: W) -> Self {
        Self {
            lines: LossyLines::new(reader),
            writer,
            next_id: 0,
        }
    }

    /// Writes `message` as one newline-terminated JSON line.
    pub(crate) async fn write(&mut self, message: &Value) -> Result<(), RpcError> {
        let mut line = message.to_string();
        line.push('\n');
        let written = self.writer.write_all(line.as_bytes()).await;
        written.map_err(|_| RpcError::Closed)
    }

    /// Writes a JSON-RPC request and returns its allocated id.
    pub(crate) async fn send_request(
        &mut self,
        method: &str,
        params: Value,
        include_version: bool,
    ) -> Result<u64, RpcError> {
        self.next_id = self.next_id.saturating_add(1);
        let id = self.next_id;
        let envelope = if include_version {
            json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
        } else {
            json!({ "id": id, "method": method, "params": params })
        };
        self.write(&envelope).await?;
        Ok(id)
    }

    /// Writes a JSON-RPC reply for `id`, inserting `id` (and `jsonrpc: "2.0"`
    /// when `include_version` is set) into `answer`.
    pub(crate) async fn reply(
        &mut self,
        id: &Value,
        mut answer: Value,
        include_version: bool,
    ) -> Result<(), RpcError> {
        if let Some(obj) = answer.as_object_mut() {
            if include_version {
                obj.insert("jsonrpc".to_owned(), "2.0".into());
            }
            obj.insert("id".to_owned(), id.clone());
        }
        self.write(&answer).await
    }

    /// Reads the next JSON object line, skipping non-JSON lines. Cancel-safe
    /// for use in `tokio::select!`.
    pub(crate) async fn next_object(&mut self) -> Result<Value, RpcError> {
        loop {
            let line = self.lines.next_line().await.ok_or(RpcError::Closed)?;
            if let Ok(message) = serde_json::from_str::<Value>(&line)
                && message.is_object()
            {
                return Ok(message);
            }
        }
    }
}

/// What differs between the programs a [`Wire`] talks to.
pub(crate) trait RpcCodec: Default {
    /// Whether each message carries `jsonrpc: "2.0"`.
    const VERSIONED: bool;

    /// The answer to a request of the program's.
    fn decide(&self, method: &str, params: &Value) -> Value;

    /// The events a notification stands for.
    fn step(&mut self, method: &str, params: &Value) -> Vec<Event>;
}

/// The client's end of a connection: JSON lines, each request answered
/// under its id. The program's own requests carry a method and ids of
/// their own numbering, and `codec` reads what it says.
pub(crate) struct Wire<R, W, C> {
    transport: Transport<R, W>,
    pub(crate) events: mpsc::UnboundedSender<Event>,
    pub(crate) codec: C,
}

impl<R: AsyncRead + Unpin, W: AsyncWrite + Unpin, C: RpcCodec> Wire<R, W, C> {
    pub(crate) fn new(reader: R, writer: W, events: mpsc::UnboundedSender<Event>) -> Self {
        Self {
            transport: Transport::new(reader, writer),
            events,
            codec: C::default(),
        }
    }

    /// Writes `message` as one line.
    pub(crate) async fn write(&mut self, message: &Value) -> Result<(), RpcError> {
        self.transport.write(message).await
    }

    /// Reads the next JSON object. Cancel-safe for use in `tokio::select!`.
    pub(crate) async fn next_message(&mut self) -> Result<Value, RpcError> {
        self.transport.next_object().await
    }

    /// Handles one incoming message: a request of the program's is
    /// answered and a notification reported. Whether it answers `awaiting`.
    pub(crate) async fn handle(
        &mut self,
        message: &Value,
        awaiting: Option<u64>,
    ) -> Result<bool, RpcError> {
        match incoming(message) {
            Incoming::Answer(id) => return Ok(awaiting.is_some() && id == awaiting),
            Incoming::Asked { id, method, params } => {
                let answer = self.codec.decide(method, params);
                self.transport.reply(id, answer, C::VERSIONED).await?;
            }
            Incoming::Told { method, params } => {
                for event in self.codec.step(method, params) {
                    let _ = self.events.send(event);
                }
            }
        }
        Ok(false)
    }

    /// Sends a request and waits for its result, handling what the program
    /// sends meanwhile.
    pub(crate) async fn request(&mut self, method: &str, params: Value) -> Result<Value, RpcError> {
        let id = self.transport.send_request(method, params, C::VERSIONED);
        let id = id.await?;
        loop {
            let message = self.transport.next_object().await?;
            if self.handle(&message, Some(id)).await? {
                return parse_response(&message);
            }
        }
    }
}

/// Standard JSON-RPC `-32601` error for an unhandled server request method.
pub(crate) fn method_not_found(method: &str) -> Value {
    json!({ "error": { "code": -32601, "message": format!("no method `{method}`") } })
}

/// Parses a positive JSON integer into `u32` (used for context window sizes).
pub(crate) fn positive_u32(value: Option<&Value>) -> Option<u32> {
    value
        .and_then(Value::as_u64)
        .filter(|tokens| *tokens > 0)
        .and_then(|tokens| u32::try_from(tokens).ok())
}

/// Starts `command`, sends `requests` as NDJSON, and returns the first stdout
/// JSON object matching `predicate` within `timeout`.
pub(crate) fn probe(
    mut command: Command,
    requests: Vec<Value>,
    timeout: Duration,
    predicate: impl Fn(&Value) -> bool + Send + 'static,
) -> Result<Value, &'static str> {
    command
        .env("MISE_OFFLINE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut process = Process::start_with_stdio(command).map_err(|_| "could not start program")?;
    let (Some(mut stdin), Some(stdout)) = (process.take_stdin(), process.take_stdout()) else {
        return Err("missing stdio pipes");
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        for req in requests {
            if writeln!(stdin, "{req}").is_err() {
                return;
            }
        }
        if stdin.flush().is_err() {
            return;
        }
        for line in BufReader::new(stdout).split(b'\n').map_while(Result::ok) {
            if let Ok(msg) = serde_json::from_slice::<Value>(&line)
                && predicate(&msg)
            {
                let _ = tx.send(msg);
                return;
            }
        }
    });
    let response = rx.recv_timeout(timeout).ok();
    drop(process);
    let _ = reader.join();
    response.ok_or("timed out")
}

#[cfg(test)]
mod tests;
