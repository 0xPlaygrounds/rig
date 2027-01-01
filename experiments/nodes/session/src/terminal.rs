//! Trusted transcript for one target, independent of the editable page.
//!
//! ```
//! use rig_nodes_session::terminal::Transcript;
//! let _ = Transcript::from_events(&[])?;
//! # Ok::<(), std::io::Error>(())
//! ```

use crate::CallEnd;
use rig_nodes_transport::{Event, Op, Target};
use serde::Deserialize;
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Waiting,
    /// Allowed, and not started yet.
    Approved,
    Running,
    /// It never ran.
    Refused,
    Done,
    /// The tool says that it failed.
    Failed,
    /// It started, and nobody knows what came of it.
    Uncertain,
}

#[derive(Debug)]
pub struct Invocation {
    pub call: String,
    pub tool: String,
    pub arguments_json: String,
    pub status: Status,
    pending: Option<String>,
    /// What its later events name it by.
    run: Option<String>,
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
    /// What the session itself says.
    Notice(String),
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
    run: Option<String>,
    status: Option<CallEnd>,
    output: Option<String>,
}

impl Details {
    /// Reads them. The arguments must be one object, written as the owner does.
    fn read(text: &str) -> io::Result<Self> {
        let details: Self = serde_json::from_str(text)?;
        let decoded = serde_json::from_str::<serde_json::Value>(&details.arguments_json)?;
        if !decoded.is_object() || serde_json::to_string(&decoded)? != details.arguments_json {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(details)
    }

    fn call(self, status: Status) -> Invocation {
        Invocation {
            call: self.call,
            tool: self.tool,
            arguments_json: self.arguments_json,
            status,
            run: self.run.or_else(|| self.pending.clone()),
            pending: self.pending,
        }
    }
}

impl Transcript {
    /// The call `run` names, with the arguments of the latest event about it.
    fn run(&mut self, details: &Details) -> Option<&mut Invocation> {
        let run = details.run.as_ref()?;
        let mut calls = self.calls.iter_mut();
        let call = calls.find(|call| call.run.as_ref() == Some(run))?;
        call.arguments_json.clone_from(&details.arguments_json);
        call.pending = None;
        Some(call)
    }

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
                    let details = Details::read(&event.text)?;
                    if details.pending.as_ref().is_none_or(String::is_empty) {
                        return Err(invalid());
                    }
                    view.calls.push(details.call(Status::Waiting));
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
                "started" if view.busy => {
                    let details = Details::read(&event.text)?;
                    if details.run.is_none() {
                        return Err(invalid());
                    }
                    match view.run(&details) {
                        Some(call) => call.status = Status::Running,
                        None => view.calls.push(details.call(Status::Running)),
                    }
                }
                "tool_result" if view.busy => {
                    let mut details = Details::read(&event.text)?;
                    let status = match details.status.ok_or_else(invalid)? {
                        CallEnd::Done => Status::Done,
                        CallEnd::Failed => Status::Failed,
                        CallEnd::Refused => Status::Refused,
                        CallEnd::Uncertain => Status::Uncertain,
                    };
                    let output = details.output.take().ok_or_else(invalid)?;
                    match view.run(&details) {
                        Some(call) if call.status == Status::Running => call.status = status,
                        Some(call) if status == Status::Refused => call.status = status,
                        // What was never recorded as started never ran.
                        None if status == Status::Refused => {
                            view.calls.push(details.call(status));
                        }
                        _ => return Err(invalid()),
                    }
                    view.entries.push(Line::Tool(output));
                }
                "answer" | "failed" | "cancelled" | "uncertain" if view.busy => {
                    if event.kind == "answer" {
                        view.entries.push(Line::Assistant(event.text.clone()));
                    }
                    if event.kind == "uncertain" {
                        let text = "The session restarted and this turn ended here. Calls shown \
                                    as uncertain may have partly run.";
                        view.entries.push(Line::Notice(text.to_owned()));
                    }
                    view.busy = false;
                    for call in &mut view.calls {
                        call.pending = None;
                        call.status = match call.status {
                            // Its start would be recorded.
                            Status::Waiting | Status::Approved => Status::Refused,
                            Status::Running => Status::Uncertain,
                            over => over,
                        };
                    }
                }
                "cancelling" => {}
                "repaired" => {
                    let text = "The last record was cut off when the session ended, and was \
                                dropped. Nothing had acted on it.";
                    view.entries.push(Line::Notice(text.to_owned()));
                }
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
                Line::Notice(text) => ("Notice", text),
            };
            writeln!(terminal, "{role} {}", serde_json::to_string(text)?)?;
        }
        for call in &self.calls {
            writeln!(terminal, "{:?} {}", call.status, call.display(target))?;
        }
        Ok(())
    }
}
