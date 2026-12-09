//! The messages between the host and the worker that runs a program, each
//! one JSON text tagged by `type`. The host sends [`HostToWorker`]; the
//! worker sends [`WorkerToHost`], which the host reads as untrusted input
//! ([`Bridge`](crate::bridge::Bridge) checks every one).
//!
//! ```
//! use rig_js::protocol::WorkerToHost;
//!
//! let ready: Result<WorkerToHost, _> = serde_json::from_str(r#"{"type":"ready"}"#);
//! assert_eq!(ready.ok(), Some(WorkerToHost::Ready));
//! ```

use serde::{Deserialize, Serialize};

/// What the host sends the worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum HostToWorker {
    /// Runs `code` once, the worker being [`WorkerToHost::Ready`], with
    /// `tools` callable as `tools.<name>(args)`. `timeout_ms` is the wall
    /// clock time the host gives it; the host enforces it.
    Exec {
        code: String,
        tools: Vec<String>,
        timeout_ms: u64,
    },
    /// The answer to the tool call `id`.
    ToolReply { id: u64, result: ToolReply },
    /// Stop now: the host is about to kill the worker.
    Terminate,
}

/// How a tool call the worker made ended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToolReply {
    /// The tool's text output.
    Ok { text: String },
    /// Why the call failed: the tool's error output, or the host's refusal.
    Error { message: String },
}

/// What the worker sends the host.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkerToHost {
    /// The worker started and waits for [`HostToWorker::Exec`].
    Ready,
    /// Calls the tool `name` with `args`. `id` is the call's correlation
    /// id: the first call is 1, and each one is greater than the last.
    CallTool {
        id: u64,
        name: String,
        args: serde_json::Value,
    },
    /// A line the program logged.
    Log { text: String },
    /// The program ended: returned `value` when `ok`, threw `error`
    /// otherwise.
    Done {
        ok: bool,
        value: Option<String>,
        error: Option<String>,
    },
}

#[cfg(test)]
mod tests;
