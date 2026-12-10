//! The host side of a run: [`Bridge`] reads every message the worker sends
//! as untrusted input and enforces the run's [`Limits`] in Rust, and
//! [`drive`] runs one program to its end, calling its tools through the
//! [`AgentCaller`] of the `run_js` call. The bridge holds no browser handle, so
//! it runs and is tested natively too.
//!
//! ```
//! use rig_js_codemode::bridge::{Action, Bridge, Limits};
//! use rig_js_codemode::protocol::HostToWorker;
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
use rig_core::wasm_compat::WasmBoxedFuture;
use rig_ecs::agent::AgentId;
use rig_ecs::caller::AgentCaller;
use serde_json::Value;
use web_time::Instant;

use crate::JsWorker;
use crate::protocol::{HostToWorker, ToolReply, WorkerToHost};

/// The bounds a program runs within, all enforced by the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Bytes of the program's source.
    pub max_code_bytes: usize,
    /// Tool calls over the whole run.
    pub max_calls: u32,
    /// Tool calls waiting for their answer at once.
    pub max_in_flight: usize,
    /// Bytes of the call's whole output: what the program logged, and its
    /// value or why it failed.
    pub max_output_bytes: usize,
    /// Bytes of one message from the worker.
    pub max_message_bytes: usize,
    /// Wall clock time from the worker's start to the program's end,
    /// waits on tools included.
    pub timeout: Duration,
    /// Wall clock time allowed for the sandbox iframe and worker to send
    /// `ready`, clamped to [`Self::timeout`].
    pub boot_timeout: Duration,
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
            boot_timeout: Duration::from_secs(5),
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
    /// A message other than `ready`, or a failed `done`, before `ready`.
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
    /// The program threw or did not compile, or its worker did not start,
    /// with this message.
    Threw(String),
    /// The worker broke the protocol.
    Broke(Violation),
    /// The sandbox iframe and worker did not send `ready` within
    /// [`Limits::boot_timeout`].
    BootTimedOut,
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
}

impl Bridge {
    /// A run of `code` that may call `tools`. Refused when `code` is over
    /// [`Limits::max_code_bytes`].
    pub fn new(limits: Limits, code: String, tools: Vec<String>) -> Result<Self, CodeTooLarge> {
        if code.len() > limits.max_code_bytes {
            return Err(CodeTooLarge {
                bytes: code.len(),
                max: limits.max_code_bytes,
            });
        }
        Ok(Self {
            limits,
            code,
            tools: tools.into_iter().collect(),
            phase: Phase::Booting,
            last_id: 0,
            calls: 0,
            in_flight: BTreeSet::new(),
            logged: String::new(),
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
    /// logged, then its value or why it failed, all within
    /// [`Limits::max_output_bytes`]. The log gives way first.
    pub fn result(&self, ended: &Ended) -> ToolResult {
        let most = self.limits.max_output_bytes;
        let (ok, outcome) = match ended {
            Ended::Returned(value) if value.is_empty() => {
                (true, "The program ended without a result.".to_owned())
            }
            Ended::Returned(value) => (true, value.clone()),
            Ended::Threw(error) => (false, format!("The program failed:\n{error}")),
            Ended::Broke(violation) => (
                false,
                format!("The program was stopped: its worker broke the protocol: {violation}."),
            ),
            Ended::BootTimedOut => (
                false,
                format!(
                    "The JavaScript sandbox worker did not start within {} ms \
                     (check the sandbox URL and CSP).",
                    self.limits
                        .boot_timeout
                        .min(self.limits.timeout)
                        .as_millis()
                ),
            ),
            Ended::TimedOut => (
                false,
                format!(
                    "The program was stopped: it ran for more than {} ms, waits on tools \
                     included.",
                    self.limits.timeout.as_millis()
                ),
            ),
            Ended::Cancelled => (false, "The program was cancelled.".to_owned()),
            Ended::WorkerLost => (
                false,
                "The program's worker stopped without a result.".to_owned(),
            ),
        };
        let outcome = capped(&outcome, most, most);
        let mut text = String::new();
        if !self.logged.is_empty() {
            let room = most.saturating_sub(outcome.len() + "\n\n".len());
            let logged = capped(&format!("Logged:\n{}", self.logged), room, most);
            if !logged.is_empty() {
                text.push_str(&logged);
                text.push_str("\n\n");
            }
        }
        text.push_str(&outcome);
        if ok {
            ToolResult::success(text.into())
        } else {
            failure(text)
        }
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
                };
                Ok(vec![Action::Post(exec)])
            }
            // The worker did not start; the sandbox's relay says why.
            (
                Phase::Booting,
                WorkerToHost::Done {
                    ok: false,
                    value: None,
                    error: Some(error),
                },
            ) => Ok(self.end(Ended::Threw(error))),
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
        if self.last_id.checked_add(1) != Some(id) {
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

    /// Keeps `text` as one more logged line, up to
    /// [`Limits::max_output_bytes`] in all: more could never be shown.
    fn log(&mut self, text: &str) {
        let most = self.limits.max_output_bytes;
        if self.logged.len() >= most {
            return;
        }
        if !self.logged.is_empty() {
            self.logged.push('\n');
        }
        let room = most.saturating_sub(self.logged.len());
        let kept = text.get(..text.floor_char_boundary(room));
        self.logged.push_str(kept.unwrap_or_default());
    }
}

/// `text` within `room` bytes, cut on a character boundary and ended with a
/// note of the `limit` when it was cut; the note too is left out when there
/// is no room for it.
fn capped(text: &str, room: usize, limit: usize) -> String {
    if text.len() <= room {
        return text.to_owned();
    }
    let note = format!("\n[cut at max_output_bytes = {limit}]");
    let keep = |most: usize| {
        text.get(..text.floor_char_boundary(most))
            .unwrap_or_default()
    };
    match room.checked_sub(note.len()) {
        Some(most) => format!("{}{note}", keep(most)),
        None => keep(room).to_owned(),
    }
}

/// The result of a call that failed, saying `why`.
pub(crate) fn failure(why: String) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(why))
}

/// The result of a call that failed, saying `why`, bounded to
/// `max_output_bytes`.
pub(crate) fn failure_within(why: &str, max_output_bytes: usize) -> ToolResult {
    failure(capped(why, max_output_bytes, max_output_bytes))
}

/// Runs the program `bridge` holds on `worker` to its end and answers with
/// its result. Its tool calls go through `caller`, the `run_js` call's
/// own ([`AgentCaller::within`]), as the agent `agent`, so they are children
/// of that call and end with it. It stops at [`Limits::timeout`], when
/// `cancelled` resolves (its sender dropped, as the call's entity goes),
/// or on the worker's first protocol violation, and then kills the worker.
/// It does not run when the worker cannot set its timer.
pub async fn drive(
    mut worker: Box<dyn JsWorker>,
    mut bridge: Bridge,
    caller: AgentCaller,
    agent: AgentId,
    cancelled: oneshot::Receiver<()>,
) -> ToolResult {
    let started = Instant::now();
    let ended = match boot_and_pump(
        worker.as_mut(),
        &mut bridge,
        (&caller, &agent),
        cancelled,
        started,
    )
    .await
    {
        Ok(ended) => ended,
        Err(error) => {
            worker.terminate();
            return failure_within(
                &format!("The program did not run: {error}."),
                bridge.limits().max_output_bytes,
            );
        }
    };
    if let Ok(text) = serde_json::to_string(&HostToWorker::Terminate) {
        worker.post(text).ok();
    }
    worker.terminate();
    bridge.result(&ended)
}

async fn boot_and_pump(
    worker: &mut dyn JsWorker,
    bridge: &mut Bridge,
    (caller, agent): (&AgentCaller, &AgentId),
    cancelled: oneshot::Receiver<()>,
    started: Instant,
) -> Result<Ended, crate::WorkerError> {
    let boot_limit = bridge.limits().boot_timeout.min(bridge.limits().timeout);
    let boot_deadline = worker.sleep(boot_limit)?;
    let mut cancelled = cancelled.fuse();
    {
        let mut boot_deadline = boot_deadline.fuse();
        while bridge.phase == Phase::Booting {
            enum BootEvent {
                Cancelled,
                TimedOut,
                Message(Option<String>),
            }
            let event = {
                let mut next = worker.next().fuse();
                futures::select_biased! {
                    _ = cancelled => BootEvent::Cancelled,
                    () = boot_deadline => BootEvent::TimedOut,
                    message = next => BootEvent::Message(message),
                }
            };
            let actions = match event {
                BootEvent::Cancelled => bridge.end(Ended::Cancelled),
                BootEvent::TimedOut => bridge.end(Ended::BootTimedOut),
                _ if started.elapsed() >= boot_limit => bridge.end(Ended::BootTimedOut),
                BootEvent::Message(Some(raw)) => bridge.on_message(&raw),
                BootEvent::Message(None) => bridge.end(Ended::WorkerLost),
            };
            for action in actions {
                match action {
                    Action::Post(message) => {
                        let posted = serde_json::to_string(&message)
                            .ok()
                            .is_some_and(|text| worker.post(text).is_ok());
                        if !posted {
                            bridge.end(Ended::WorkerLost);
                            return Ok(Ended::WorkerLost);
                        }
                    }
                    Action::CallTool { .. } => {}
                    Action::End(ended) => return Ok(ended),
                }
            }
        }
    }
    let remaining = bridge.limits().timeout.saturating_sub(started.elapsed());
    let deadline = worker.sleep(remaining)?;
    Ok(pump(
        worker,
        bridge,
        (caller, agent),
        cancelled,
        deadline,
        started,
    )
    .await)
}

/// Passes messages between the worker, the bridge and the caller until
/// the run ends. Past its timeout it accepts no late completion and starts
/// no more work, though the `deadline` timer fires late.
async fn pump(
    worker: &mut dyn JsWorker,
    bridge: &mut Bridge,
    (caller, agent): (&AgentCaller, &AgentId),
    mut cancelled: futures::future::Fuse<oneshot::Receiver<()>>,
    deadline: WasmBoxedFuture<'static, ()>,
    started: Instant,
) -> Ended {
    enum Event {
        Cancelled,
        TimedOut,
        Reply(u64, crate::protocol::ToolReply),
        Message(Option<String>),
    }

    let mut deadline = deadline.fuse();
    let mut calls = FuturesUnordered::new();
    loop {
        let event = {
            let mut next = worker.next().fuse();
            futures::select_biased! {
                _ = cancelled => Event::Cancelled,
                () = deadline => Event::TimedOut,
                (id, reply) = calls.select_next_some() => Event::Reply(id, reply),
                message = next => Event::Message(message),
            }
        };
        let actions = match event {
            Event::Cancelled => bridge.end(Ended::Cancelled),
            Event::TimedOut => bridge.end(Ended::TimedOut),
            _ if started.elapsed() >= bridge.limits().timeout => bridge.end(Ended::TimedOut),
            Event::Reply(id, reply) => bridge.on_reply(id, reply),
            Event::Message(Some(raw)) => bridge.on_message(&raw),
            Event::Message(None) => bridge.end(Ended::WorkerLost),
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
                    calls.push(call_tool(caller, agent.clone(), id, name, args));
                }
                Action::End(ended) => return ended,
            }
        }
    }
}

/// Makes the tool call `id` through `caller` and returns its answer for
/// the worker: the tool's text output, or why it failed.
async fn call_tool(
    caller: &AgentCaller,
    agent: AgentId,
    id: u64,
    name: String,
    args: Value,
) -> (u64, ToolReply) {
    let reply = match caller.call_tool(agent, &name, args).await {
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
