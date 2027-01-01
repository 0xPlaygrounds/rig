//! Trusted transcript for one target, independent of the editable page.
//!
//! ```
//! use rig_nodes_session::terminal::Transcript;
//! let _ = Transcript::from_events(&[])?;
//! # Ok::<(), std::io::Error>(())
//! ```

use rig_nodes_transport::{Event, Op, Target};
use serde::Deserialize;
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Waiting,
    Approved,
    Refused,
    Done,
    Uncertain,
}

#[derive(Debug)]
pub struct Invocation {
    pub call: String,
    pub tool: String,
    pub arguments_json: String,
    pub status: Status,
    pending: Option<String>,
}

impl Invocation {
    /// The complete approval prompt. JSON quoting keeps control characters inert.
    pub fn display(&self, target: &Target) -> String {
        serde_json::json!({"target":target, "call":self.call, "tool":self.tool, "arguments_json":self.arguments_json}).to_string()
    }

    /// One command for this exact challenge. Retain the returned value for retries.
    pub fn approve(&self) -> Option<Op> {
        Some(Op::Approve {
            id: uuid::Uuid::new_v4().to_string(),
            pending: self.pending.clone()?,
        })
    }
}

#[derive(Debug)]
pub enum Line {
    User(String),
    Assistant(String),
    Tool(String),
}

#[derive(Default, Debug)]
pub struct Transcript {
    pub entries: Vec<Line>,
    pub calls: Vec<Invocation>,
    pub busy: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Details {
    #[serde(rename = "title")]
    _title: Option<String>,
    #[serde(rename = "body")]
    _body: Option<String>,
    call: String,
    tool: String,
    arguments_json: String,
    pending: Option<String>,
    status: Option<String>,
    output: Option<String>,
}

impl Transcript {
    /// Decode a full snapshot. Reject gaps and unrecognized call evidence.
    pub fn from_events(events: &[Event]) -> io::Result<Self> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "inconsistent transcript");
        let mut view = Self::default();
        for (at, event) in events.iter().enumerate() {
            if event.seq != at as u64 + 1 {
                return Err(invalid());
            }
            match event.kind.as_str() {
                "prompt" if !view.busy => {
                    view.busy = true;
                    view.entries.push(Line::User(event.text.clone()));
                }
                "approval" if view.busy => {
                    let details: Details = serde_json::from_str(&event.text)?;
                    let decoded =
                        serde_json::from_str::<serde_json::Value>(&details.arguments_json)?;
                    if !decoded.is_object()
                        || serde_json::to_string(&decoded)? != details.arguments_json
                    {
                        return Err(invalid());
                    }
                    let pending = details
                        .pending
                        .filter(|token| !token.is_empty())
                        .ok_or_else(invalid)?;
                    view.calls.push(Invocation {
                        call: details.call,
                        tool: details.tool,
                        arguments_json: details.arguments_json,
                        status: Status::Waiting,
                        pending: Some(pending),
                    });
                }
                "approved" => {
                    let call = view
                        .calls
                        .iter_mut()
                        .find(|c| c.pending.as_ref() == Some(&event.text))
                        .ok_or_else(invalid)?;
                    call.pending = None;
                    call.status = Status::Approved;
                }
                "tool_result" => {
                    let details: Details = serde_json::from_str(&event.text)?;
                    let status = match details.status.as_deref() {
                        Some("done") => Status::Done,
                        Some("uncertain") => Status::Uncertain,
                        Some("refused") => Status::Refused,
                        _ => return Err(invalid()),
                    };
                    let matching = view.calls.iter_mut().rev().find(|c| {
                        c.call == details.call
                            && c.tool == details.tool
                            && c.arguments_json == details.arguments_json
                            && (c.status == Status::Approved
                                || (c.status == Status::Waiting && status == Status::Refused))
                    });
                    if let Some(call) = matching {
                        call.pending = None;
                        call.status = status;
                    } else if status == Status::Refused {
                        view.calls.push(Invocation {
                            call: details.call,
                            tool: details.tool,
                            arguments_json: details.arguments_json,
                            status,
                            pending: None,
                        });
                    } else {
                        return Err(invalid());
                    }
                    view.entries
                        .push(Line::Tool(details.output.ok_or_else(invalid)?));
                }
                "answer" | "failed" | "cancelled" | "uncertain" if view.busy => {
                    if event.kind == "answer" {
                        view.entries.push(Line::Assistant(event.text.clone()));
                    }
                    view.busy = false;
                    for call in &mut view.calls {
                        if matches!(call.status, Status::Waiting | Status::Approved) {
                            call.pending = None;
                            call.status = Status::Uncertain;
                        }
                    }
                }
                "cancelling" => {}
                _ => return Err(invalid()),
            }
        }
        Ok(view)
    }
}

impl Transcript {
    /// Write a terminal frame. Keep the approval token out of the display.
    /// Text and arguments are JSON quoted, including control characters.
    pub fn draw(&self, target: &Target, mut terminal: impl io::Write) -> io::Result<()> {
        writeln!(terminal, "Target {}", serde_json::to_string(target)?)?;
        for line in &self.entries {
            let (role, text) = match line {
                Line::Assistant(text) => ("Agent", text),
                Line::User(text) => ("User", text),
                Line::Tool(text) => ("Tool", text),
            };
            writeln!(terminal, "{role} {}", serde_json::to_string(text)?)?;
        }
        for call in &self.calls {
            writeln!(terminal, "{:?} {}", call.status, call.display(target))?;
        }
        Ok(())
    }
}
