//! The host side of a run: [`Bridge`] reads every message the worker sends
//! as untrusted input and enforces the run's [`Limits`] in Rust, and
//! [`drive`] runs one program to its end, calling its tools through the
//! [`Harness`] of the `run_js` call. The bridge holds no browser handle, so
//! it runs and is tested natively too.
//!
//! ```
//! use rig_js::bridge::{Action, Bridge, Limits};
//! use rig_js::protocol::HostToWorker;
//!
//! let bridge = Bridge::new(Limits::default(), "return 1".to_owned(), vec!["read".to_owned()]);
//! let mut bridge = bridge.ok();
//! let actions = bridge.as_mut().map(|bridge| bridge.on_message(r#"{"type":"ready"}"#));
//! assert!(matches!(
//!     actions.as_deref(),
//!     Some([Action::Post(HostToWorker::Exec { .. })])
//! ));
//! ```

use std::collections::BTreeSet;
use std::time::Duration;

use futures::channel::oneshot;
use futures::stream::FuturesUnordered;
use futures::{FutureExt, StreamExt};
use rig_core::tool::{ToolExecutionError, ToolResult};
use rig_ecs::agent::AgentId;
use rig_ecs::harness::Harness;
use serde_json::Value;

use crate::protocol::{HostToWorker, ToolReply, WorkerToHost};
use crate::{JsWorker, RUN_JS};

/// The bounds a program runs within, all enforced by the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Bytes of the program's source.
    pub max_code_bytes: usize,
    /// Tool calls over the whole run.
    pub max_calls: u32,
    /// Tool calls waiting for their answer at once.
    pub max_in_flight: usize,
    /// Bytes kept of what the program logged, and of its result.
    pub max_output_bytes: usize,
    /// Bytes of one message from the worker.
    pub max_message_bytes: usize,
    /// Wall clock time from the worker's start to the program's end,
    /// waits on tools included.
    pub timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_code_bytes: 64 * 1024,
            max_calls: 1000,
            max_in_flight: 32,
            max_output_bytes: 64 * 1024,
            max_message_bytes: 1024 * 1024,
            timeout: Duration::from_secs(60),
        }
    }
}

/// A program longer than [`Limits::max_code_bytes`]; it never runs.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the program is {bytes} bytes, over the {max} byte limit")]
pub struct CodeTooLarge {
    /// Its length.
    pub bytes: usize,
    /// The limit.
    pub max: usize,
}

/// A message from the worker that breaks the protocol. The run ends on
/// the first one: the worker is not trusted to recover.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Violation {
    /// Longer than [`Limits::max_message_bytes`].
    #[error("a message of {bytes} bytes is over the {max} byte limit")]
    TooLarge { bytes: usize, max: usize },
    /// Not one of [`WorkerToHost`]'s messages.
    #[error("a message could not be read: {0}")]
    Malformed(String),
    /// A message other than `ready` before it.
    #[error("the worker sent a message before it was ready")]
    NotReady,
    /// A second `ready`.
    #[error("the worker said it was ready twice")]
    ReadyTwice,
    /// A tool call id that does not follow the last one: forged, reused or
    /// out of order.
    #[error("tool call id {id} does not follow {last}")]
    IdOutOfOrder { id: u64, last: u64 },
    /// `done` with a value and an error, or neither for a failure.
    #[error("the worker ended with a contradictory result")]
    ContradictoryDone,
}

/// How a run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ended {
    /// The program returned this text.
    Returned(String),
    /// The program threw, or did not compile, with this message.
    Threw(String),
    /// The worker broke the protocol.
    Broke(Violation),
    /// It ran past [`Limits::timeout`].
    TimedOut,
    /// Its `run_js` call ended first, as Esc ends it.
    Cancelled,
    /// The worker went away without ending the program.
    WorkerLost,
}

/// What the host does next for the run.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Send this message to the worker.
    Post(HostToWorker),
    /// Call the tool `name` with `args`, then answer with
    /// [`Bridge::on_reply`] for `id`.
    CallTool { id: u64, name: String, args: Value },
    /// The run ended: kill the worker and answer with [`Bridge::result`].
    End(Ended),
}

/// Where a run is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The worker has not said it is ready.
    Booting,
    /// The program runs.
    Running,
    /// The run ended; every later message is ignored.
    Ended,
}

/// One run's protocol state: which messages may come, the tool calls it
/// made and waits for, and what it logged.
#[derive(Debug)]
pub struct Bridge {
    limits: Limits,
    code: String,
    tools: Vec<String>,
    phase: Phase,
    last_id: u64,
    calls: u32,
    in_flight: BTreeSet<u64>,
    logged: String,
    cut: bool,
}

impl Bridge {
    /// A run of `code` that may call `tools`, `run_js` left out of them.
    /// Refused when `code` is over [`Limits::max_code_bytes`].
    pub fn new(limits: Limits, code: String, tools: Vec<String>) -> Result<Self, CodeTooLarge> {
        if code.len() > limits.max_code_bytes {
            return Err(CodeTooLarge {
                bytes: code.len(),
                max: limits.max_code_bytes,
            });
        }
        let tools = tools.into_iter().filter(|tool| tool != RUN_JS).collect();
        Ok(Self {
            limits,
            code,
            tools,
            phase: Phase::Booting,
            last_id: 0,
            calls: 0,
            in_flight: BTreeSet::new(),
            logged: String::new(),
            cut: false,
        })
    }

    /// The limits it enforces.
    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    /// Whether the run ended.
    pub fn is_ended(&self) -> bool {
        self.phase == Phase::Ended
    }

    /// How many tool calls wait for their answer.
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// What to do about the worker's message `raw`. Nothing once the run
    /// ended.
    pub fn on_message(&mut self, raw: &str) -> Vec<Action> {
        if self.phase == Phase::Ended {
            return Vec::new();
        }
        match self.read(raw) {
            Ok(actions) => actions,
            Err(violation) => self.end(Ended::Broke(violation)),
        }
    }

    /// The answer to the tool call `id`, for the worker. Nothing for a call
    /// that does not wait, or once the run ended.
    pub fn on_reply(&mut self, id: u64, reply: ToolReply) -> Vec<Action> {
        if self.phase != Phase::Running || !self.in_flight.remove(&id) {
            return Vec::new();
        }
        vec![Action::Post(HostToWorker::ToolReply { id, result: reply })]
    }

    /// Ends the run for `why`; nothing when it ended already.
    pub fn end(&mut self, why: Ended) -> Vec<Action> {
        if self.phase == Phase::Ended {
            return Vec::new();
        }
        self.phase = Phase::Ended;
        self.in_flight.clear();
        vec![Action::End(why)]
    }

    /// The `run_js` call's result for a run that ended `ended`: what it
    /// logged, then its value or why it failed, each within
    /// [`Limits::max_output_bytes`].
    pub fn result(&self, ended: &Ended) -> ToolResult {
        let most = self.limits.max_output_bytes;
        let mut text = String::new();
        if !self.logged.is_empty() {
            text.push_str("Logged:\n");
            text.push_str(&self.logged);
            if self.cut {
                text.push_str(&format!("\n[log cut at {most} bytes]"));
            }
            text.push_str("\n\n");
        }
        let why = match ended {
            Ended::Returned(value) if value.is_empty() => {
                text.push_str("The program ended without a result.");
                return ToolResult::success(text.into());
            }
            Ended::Returned(value) => {
                text.push_str(&capped(value, most));
                return ToolResult::success(text.into());
            }
            Ended::Threw(error) => format!("The program failed:\n{}", capped(error, most)),
            Ended::Broke(violation) => {
                format!("The program was stopped: its worker broke the protocol: {violation}.")
            }
            Ended::TimedOut => format!(
                "The program was stopped: it ran for more than {} ms, waits on tools included.",
                self.limits.timeout.as_millis()
            ),
            Ended::Cancelled => "The program was cancelled.".to_owned(),
            Ended::WorkerLost => "The program's worker stopped without a result.".to_owned(),
        };
        text.push_str(&why);
        failure(text)
    }

    fn read(&mut self, raw: &str) -> Result<Vec<Action>, Violation> {
        let max = self.limits.max_message_bytes;
        if raw.len() > max {
            return Err(Violation::TooLarge {
                bytes: raw.len(),
                max,
            });
        }
        let message: WorkerToHost =
            serde_json::from_str(raw).map_err(|error| Violation::Malformed(error.to_string()))?;
        match (self.phase, message) {
            (Phase::Booting, WorkerToHost::Ready) => {
                self.phase = Phase::Running;
                let exec = HostToWorker::Exec {
                    code: std::mem::take(&mut self.code),
                    tools: self.tools.clone(),
                    timeout_ms: u64::try_from(self.limits.timeout.as_millis()).unwrap_or(u64::MAX),
                };
                Ok(vec![Action::Post(exec)])
            }
            (Phase::Booting, _) => Err(Violation::NotReady),
            (_, WorkerToHost::Ready) => Err(Violation::ReadyTwice),
            (_, WorkerToHost::CallTool { id, name, args }) => self.call(id, name, args),
            (_, WorkerToHost::Log { text }) => {
                self.log(&text);
                Ok(Vec::new())
            }
            (_, WorkerToHost::Done { ok, value, error }) => {
                let ended = match (ok, value, error) {
                    (true, value, None) => Ended::Returned(value.unwrap_or_default()),
                    (false, None, Some(error)) => Ended::Threw(error),
                    _ => return Err(Violation::ContradictoryDone),
                };
                Ok(self.end(ended))
            }
        }
    }

    /// The tool call `id`: made, or refused to the program, which can
    /// catch that.
    fn call(&mut self, id: u64, name: String, args: Value) -> Result<Vec<Action>, Violation> {
        if id != self.last_id.saturating_add(1) {
            return Err(Violation::IdOutOfOrder {
                id,
                last: self.last_id,
            });
        }
        self.last_id = id;
        let refused = if self.calls >= self.limits.max_calls {
            Some(format!(
                "too many tool calls: {} at most",
                self.limits.max_calls
            ))
        } else if name == RUN_JS {
            Some(format!("a program cannot call {RUN_JS}"))
        } else if !self.tools.contains(&name) {
            Some(format!("`{name}` is not one of your tools"))
        } else if self.in_flight.len() >= self.limits.max_in_flight {
            Some(format!(
                "too many tool calls at once: {} at most; await some first",
                self.limits.max_in_flight
            ))
        } else {
            None
        };
        if let Some(message) = refused {
            let result = ToolReply::Error { message };
            return Ok(vec![Action::Post(HostToWorker::ToolReply { id, result })]);
        }
        self.calls += 1;
        self.in_flight.insert(id);
        Ok(vec![Action::CallTool { id, name, args }])
    }

    /// Keeps `text` as one more logged line, within
    /// [`Limits::max_output_bytes`].
    fn log(&mut self, text: &str) {
        if self.cut {
            return;
        }
        let separator = if self.logged.is_empty() { "" } else { "\n" };
        let line = format!("{separator}{text}");
        let room = self
            .limits
            .max_output_bytes
            .saturating_sub(self.logged.len());
        if line.len() <= room {
            self.logged.push_str(&line);
            return;
        }
        let kept = line.get(..line.floor_char_boundary(room));
        self.logged.push_str(kept.unwrap_or_default());
        self.cut = true;
    }
}

/// `text` cut to `most` bytes on a character boundary, with a note when it
/// was cut.
fn capped(text: &str, most: usize) -> String {
    if text.len() <= most {
        return text.to_owned();
    }
    let kept = text
        .get(..text.floor_char_boundary(most))
        .unwrap_or_default();
    format!("{kept}\n[cut at {most} bytes]")
}

/// The result of a call that failed, saying `why`.
pub(crate) fn failure(why: String) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(why))
}

/// Runs the program `bridge` holds on `worker` to its end and answers with
/// its result. Its tool calls go through `harness`, the `run_js` call's
/// own ([`Harness::within`]), as the agent `agent`, so they are children
/// of that call and end with it. It stops at [`Limits::timeout`], when
/// `cancelled` resolves (its sender dropped, as the call's entity goes),
/// or on the worker's first protocol violation, and then kills the worker.
pub async fn drive(
    mut worker: Box<dyn JsWorker>,
    mut bridge: Bridge,
    harness: Harness,
    agent: AgentId,
    cancelled: oneshot::Receiver<()>,
) -> ToolResult {
    let ended = pump(worker.as_mut(), &mut bridge, &harness, &agent, cancelled).await;
    if let Ok(text) = serde_json::to_string(&HostToWorker::Terminate) {
        worker.post(text).ok();
    }
    worker.terminate();
    bridge.result(&ended)
}

/// Passes messages between the worker, the bridge and the harness until
/// the run ends.
async fn pump(
    worker: &mut dyn JsWorker,
    bridge: &mut Bridge,
    harness: &Harness,
    agent: &AgentId,
    cancelled: oneshot::Receiver<()>,
) -> Ended {
    let mut cancelled = cancelled.fuse();
    let mut deadline = worker.sleep(bridge.limits().timeout).fuse();
    let mut calls = FuturesUnordered::new();
    loop {
        let actions = {
            let mut next = worker.next().fuse();
            futures::select_biased! {
                _ = cancelled => bridge.end(Ended::Cancelled),
                () = deadline => bridge.end(Ended::TimedOut),
                (id, reply) = calls.select_next_some() => bridge.on_reply(id, reply),
                message = next => match message {
                    Some(raw) => bridge.on_message(&raw),
                    None => bridge.end(Ended::WorkerLost),
                },
            }
        };
        for action in actions {
            match action {
                Action::Post(message) => {
                    let posted = serde_json::to_string(&message)
                        .ok()
                        .is_some_and(|text| worker.post(text).is_ok());
                    if !posted {
                        bridge.end(Ended::WorkerLost);
                        return Ended::WorkerLost;
                    }
                }
                Action::CallTool { id, name, args } => {
                    calls.push(call_tool(harness, agent.clone(), id, name, args));
                }
                Action::End(ended) => return ended,
            }
        }
    }
}

/// Makes the tool call `id` through `harness` and returns its answer for
/// the worker: the tool's text output, or why it failed.
async fn call_tool(
    harness: &Harness,
    agent: AgentId,
    id: u64,
    name: String,
    args: Value,
) -> (u64, ToolReply) {
    let reply = match harness.call_tool(agent, &name, args).await {
        Ok(result) => {
            let text = result
                .output()
                .as_content()
                .iter()
                .map(|item| item.to_text("[image]"))
                .collect::<Vec<_>>()
                .join("\n");
            if result.is_success() {
                ToolReply::Ok { text }
            } else {
                ToolReply::Error { message: text }
            }
        }
        Err(error) => ToolReply::Error {
            message: error.to_string(),
        },
    };
    (id, reply)
}

#[cfg(test)]
mod tests;
