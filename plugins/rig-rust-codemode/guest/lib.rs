//! Calls the Rig tools of the agent running this program, through the
//! socket `run_rust` names in `RIG_TOOL_SOCKET`: one JSON line out
//! (`{"name": ..., "args": ...}`), one back (`{"ok": ..., "text": ...}`).

use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;

pub use serde_json::{self, json};

/// Why a tool call failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolError {
    /// The tool ran, or was refused, and answered with this error.
    Failed(String),
    /// The call could not be made or answered: why.
    Unreachable(String),
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed(why) | Self::Unreachable(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for ToolError {}

/// Calls the Rig tool `name` with `args`, any value that serializes to a
/// JSON object (such as `json!({"path": "src/main.rs"})`), as the agent
/// that runs this program, through the same gates as its own calls, and
/// returns the tool's text. It blocks until the tool answers (in async
/// code, call it from `spawn_blocking`); calls from several threads run at
/// once.
pub fn call_tool(name: &str, args: impl serde::Serialize) -> Result<String, ToolError> {
    let unreachable =
        |what: &str, error: &dyn fmt::Display| ToolError::Unreachable(format!("{what}: {error}"));
    let args = serde_json::to_value(args).map_err(|error| unreachable("bad arguments", &error))?;
    if !args.is_object() {
        return Err(ToolError::Unreachable(
            "the arguments must be a JSON object".to_owned(),
        ));
    }
    let socket = std::env::var_os("RIG_TOOL_SOCKET").ok_or_else(|| {
        ToolError::Unreachable("this program was not started by Rig's run_rust".to_owned())
    })?;
    let mut stream =
        UnixStream::connect(socket).map_err(|error| unreachable("cannot reach Rig", &error))?;
    let mut request = json!({ "name": name, "args": args }).to_string();
    request.push('\n');
    stream
        .write_all(request.as_bytes())
        .map_err(|error| unreachable("lost Rig", &error))?;
    let mut reply = String::new();
    let read = BufReader::new(stream)
        .read_line(&mut reply)
        .map_err(|error| unreachable("lost Rig", &error))?;
    if read == 0 {
        return Err(ToolError::Unreachable(
            "Rig closed the call without an answer: the run_rust call ended".to_owned(),
        ));
    }
    let reply: serde_json::Value = serde_json::from_str(&reply)
        .map_err(|error| unreachable("a bad answer from Rig", &error))?;
    match (reply["ok"].as_bool(), reply["text"].as_str()) {
        (Some(true), Some(text)) => Ok(text.to_owned()),
        (Some(false), Some(text)) => Err(ToolError::Failed(text.to_owned())),
        _ => Err(ToolError::Unreachable(format!(
            "a bad answer from Rig: {reply}"
        ))),
    }
}

/// A final report with a handle local to this run.
pub struct Report {
    handle: String,
    pub text: String,
}

/// Settings for one or more joined tasks. Omitted fields use the host's defaults.
/// The requested model can differ from the one that answers after quota fallback.
#[derive(Clone, Copy, Default)]
pub struct Worker<'a> {
    /// A catalog `vendor/model`.
    pub model: Option<&'a str>,
    /// Reasoning effort, where supported.
    pub effort: Option<&'a str>,
    /// A subset of the parent's tools. `Some(&[])` keeps only the implicit
    /// communication tools (`message` and `wait` when available).
    pub tools: Option<&'a [&'a str]>,
}

impl Worker<'_> {
    fn request(self, description: &str, prompt: &str) -> serde_json::Value {
        let mut args = json!({"description": description, "prompt": prompt, "join": true});
        if let Some(model) = self.model {
            args["model"] = json!(model);
        }
        if let Some(effort) = self.effort {
            args["effort"] = json!(effort);
        }
        if let Some(tools) = self.tools {
            args["tools"] = json!(tools);
        }
        args
    }

    /// Wait for the worker's final answer through the ordinary `task` gates.
    pub fn delegate(self, description: &str, prompt: &str) -> Result<String, ToolError> {
        call_tool("task", self.request(description, prompt))
    }

    /// Declare which earlier reports informed this task, without forwarding
    /// their text. An empty slice starts a chain. Handles belong to this run.
    pub fn report(
        self,
        description: &str,
        prompt: &str,
        inputs: &[&Report],
    ) -> Result<Report, ToolError> {
        let mut args = self.request(description, prompt);
        args["public_inputs"] = inputs.iter().map(|input| json!(input.handle)).collect();
        let answer = call_tool("task", args)?;
        let invalid = || ToolError::Unreachable("missing report handle".into());
        let reply: serde_json::Value = serde_json::from_str(&answer).map_err(|_| invalid())?;
        Ok(Report {
            handle: reply["handle"].as_str().ok_or_else(invalid)?.to_owned(),
            text: reply["text"].as_str().ok_or_else(invalid)?.to_owned(),
        })
    }
}

/// Start a native subagent and block for its final report, not its first turn.
/// Requires `task`. The parent also receives the normal report. A failed or
/// intercepted report returns an error. Dropping the guest does not undo work.
pub fn delegate(description: &str, prompt: &str) -> Result<String, ToolError> {
    Worker::default().delegate(description, prompt)
}

/// Like [`delegate`], requesting a `vendor/model` for this worker.
pub fn delegate_on(model: &str, description: &str, prompt: &str) -> Result<String, ToolError> {
    Worker {
        model: Some(model),
        ..Worker::default()
    }
    .delegate(description, prompt)
}

/// Like [`Worker::report`] with the worker defaults.
pub fn delegate_with_inputs(
    description: &str,
    prompt: &str,
    inputs: &[&Report],
) -> Result<Report, ToolError> {
    Worker::default().report(description, prompt, inputs)
}

/// Delegate a small fixed set of independent tasks concurrently, one thread
/// per (description, prompt). Wait for every result in input order. A failed
/// worker does not discard another worker's answer. For large inputs, submit
/// bounded batches rather than launching a thread for every item.
pub fn delegate_all<const N: usize>(tasks: [(&str, &str); N]) -> [Result<String, ToolError>; N] {
    parallel(tasks, |(description, prompt)| delegate(description, prompt))
}

/// Map a small batch of inputs to concurrent Rig calls, one thread per item.
/// The function may borrow local evidence. Results stay in input order;
/// failure to start a thread or a panic fails only that item. No retries.
pub fn parallel<T: Send, R: Send, const N: usize>(
    inputs: [T; N],
    call: impl Fn(T) -> Result<R, ToolError> + Sync,
) -> [Result<R, ToolError>; N] {
    let call = &call;
    std::thread::scope(|scope| {
        let handles = inputs.map(|input| {
            std::thread::Builder::new()
                .spawn_scoped(scope, move || call(input))
                .map_err(|error| ToolError::Unreachable(error.to_string()))
        });
        handles.map(|handle| {
            handle?
                .join()
                .unwrap_or_else(|_| Err(ToolError::Unreachable("delegation thread stopped".into())))
        })
    })
}
