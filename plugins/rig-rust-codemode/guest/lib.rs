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
    let unreachable = |what: &str, error: &dyn fmt::Display| {
        ToolError::Unreachable(format!("{what}: {error}"))
    };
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
        _ => Err(ToolError::Unreachable(format!("a bad answer from Rig: {reply}"))),
    }
}
