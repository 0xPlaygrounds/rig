//! Claude Code as a model: `claude --print` with streamed JSON in and out,
//! one process for a whole conversation. Every built-in tool, settings
//! file, hook, skill, command, memory and MCP server of the user's is left
//! out; the process sees the system prompt and the tools Rig gives it.
//!
//! Claude Code saves the conversation under a session id, which a later
//! process is started on to go on from it, and ends a turn when asked on
//! its input.
//!
//! Each line of input carries an id, and Claude Code says under that id
//! when it holds the line and when its model starts on it. A line written
//! while a turn runs is given to the model in that turn, after the tool
//! results it waits for.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use rig_harness::prelude::Processes;
use rig_harness::rig_core::ProviderResponseError;
use rig_harness::rig_core::completion::{FinishReason, Usage};
use rig_harness::rig_core::error::{ErrorKind, ErrorReport};
use rig_harness::rig_core::http_client::StatusCode;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::sync::oneshot;

use crate::harness::{
    Event, Harness, Launch, Listed, LossyLines, Part, Running, ToolChannel, blocks, effort_wire,
    failure, listed_reasoning, normalized, note, parse_effort, provider_failure, spawn_driver,
    stop_reason,
};

#[cfg(test)]
mod tests;

/// The MCP server name Rig's tools are under: the model sees a tool as
/// `mcp__rig__<name>`.
const SERVER: &str = "rig";

/// How long Claude Code waits for a tool, in milliseconds: Rig's tools set
/// their own limits, and a person may take a while to approve one.
const TOOL_TIMEOUT_MS: &str = "86400000";

/// Variables a child `claude` must not inherit: those that say this process
/// runs inside Claude Code, and those that would make it answer with an API
/// key or another provider instead of its own sign-in.
pub(crate) const INHERITED: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_SSE_PORT",
    "CLAUDE_ENV_FILE",
];

/// Use the same sign-in and isolation for discovery and inference.
fn configure(command: &mut Command, dir: &Path, fast: bool) {
    let settings = json!({
        "disableAllHooks": true,
        "autoMemoryEnabled": false,
        "includeGitInstructions": false,
        "fastMode": fast,
        "claudeMdExcludes": ["**/CLAUDE.md", "**/AGENTS.md", "**/.claude/rules/**"],
    });
    command
        .current_dir(dir)
        .args(["--print", "--verbose"])
        .args(["--input-format", "stream-json"])
        .args(["--output-format", "stream-json"])
        .args(["--setting-sources", ""])
        .args(["--settings", &settings.to_string()])
        .arg("--disable-slash-commands")
        .env("ENABLE_CLAUDEAI_MCP_SERVERS", "0")
        .env("DISABLE_AUTO_COMPACT", "1")
        .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
        .env("CLAUDE_CODE_AUTO_CONNECT_IDE", "0");
    for name in INHERITED {
        command.env_remove(name);
    }
}

/// Ask for the model picker without sending a user turn or saving a session.
pub(crate) fn discover_models(
    processes: &Processes,
    program: &Path,
    scratch_root: &Path,
    timeout: Duration,
) -> Vec<Listed> {
    let Ok(dir) = crate::saved::SessionDir::create(scratch_root) else {
        return Vec::new();
    };
    let mut command = processes.launcher().command(program);
    configure(&mut command, dir.path(), false);
    command.args([
        "--tools",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
    ]);
    let request = json!({
        "type": "control_request",
        "request_id": "models",
        "request": { "subtype": "initialize" },
    });
    crate::rpc::probe(command, vec![request], timeout, |msg| {
        msg.get("type").and_then(Value::as_str) == Some("control_response")
            && msg.pointer("/response/request_id").and_then(Value::as_str) == Some("models")
    })
    .ok()
    .and_then(|msg| msg.get("response").map(models_from_init))
    .unwrap_or_default()
}

fn models_from_init(response: &Value) -> Vec<Listed> {
    let Some(models) = response
        .pointer("/response/models")
        .and_then(Value::as_array)
        .filter(|_| response.get("subtype").and_then(Value::as_str) == Some("success"))
    else {
        return Vec::new();
    };
    // Aliases like `default` and `opus` can resolve to the same model.
    // Collect the effort levels even when only one entry reports them.
    let mut by_id = std::collections::BTreeMap::new();
    for model in models {
        let Some(id) = model
            .get("resolvedModel")
            .and_then(Value::as_str)
            .or_else(|| model.get("value").and_then(Value::as_str))
        else {
            continue;
        };
        let Some(suffix) = id.strip_prefix("claude-") else {
            continue;
        };
        if suffix.is_empty()
            || !suffix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'))
        {
            continue;
        }
        let (levels, fast) = by_id.entry(id).or_insert_with(|| (Vec::new(), false));
        *fast |= model.get("supportsFastMode").and_then(Value::as_bool) == Some(true);
        if model.get("supportsEffort").and_then(Value::as_bool) != Some(false)
            && let Some(values) = model.get("supportedEffortLevels").and_then(Value::as_array)
        {
            for level in values.iter().filter_map(|v| parse_effort(v.as_str()?)) {
                if !levels.contains(&level) {
                    levels.push(level);
                }
            }
        }
    }
    by_id
        .into_iter()
        .map(|(id, (levels, fast))| Listed {
            reasoning: listed_reasoning(levels, None),
            fast,
            ..Listed::id(id.to_owned())
        })
        .collect()
}

/// Claude Code.
pub(crate) struct Claude;

impl Harness for Claude {
    fn note(&self, project: Option<&Path>) -> String {
        note(&format!("mcp__{SERVER}__read"), "", Some(project))
    }

    fn start(&self, launch: Launch<'_>) -> Result<Running, String> {
        let mut command = launch.command;
        let dir = launch.dir;
        let (entry, calls) = launch.mcp.open(launch.tools.clone())?;
        let system_file = dir.join("system.md");
        let mcp_file = dir.join("mcp.json");
        let servers = json!({ "mcpServers": { SERVER: {
            "type": "http",
            "url": entry.url(),
            "headers": { "Authorization": format!("Bearer {}", entry.token()) },
        } } });
        std::fs::write(&system_file, launch.system)
            .and_then(|()| std::fs::write(&mcp_file, servers.to_string()))
            .map_err(|why| format!("could not write the session's files: {why}"))?;
        configure(&mut command, dir, launch.fast);
        command
            .arg("--include-partial-messages")
            .args(["--model", launch.model])
            .arg("--system-prompt-file")
            .arg(&system_file)
            .args(["--tools", ""])
            .arg("--mcp-config")
            .arg(&mcp_file)
            .arg("--strict-mcp-config")
            // Without it newer models send their reasoning as empty text.
            .args(["--thinking-display", "summarized"])
            // Nothing is left to ask about but Rig's tools, which Rig gates.
            .args(["--permission-mode", "bypassPermissions"])
            .env("MCP_TOOL_TIMEOUT", TOOL_TIMEOUT_MS)
            .env("MAX_MCP_OUTPUT_TOKENS", "1000000");
        if let Some(effort) = launch.effort {
            command.args(["--effort", effort_wire(effort, true)]);
        }
        match launch.resume {
            Some(session) => command.args(["--resume", session]),
            None => command.args(["--session-id", &uuid::Uuid::new_v4().to_string()]),
        };
        let tools = ToolChannel::mcp(entry, calls, true);
        let fast = launch.fast;
        spawn_driver(None, command, tools, |ends| async move {
            let mut stdin = ends.stdin;
            let mut reader = Reader {
                fast,
                ..Reader::default()
            };
            let mut lines = LossyLines::new(ends.stdout);
            let mut controls = ends.controls;
            let mut answering = false;
            // The line that asks the program to stop its turn: the turn's
            // end is the stop's once the program has answered it.
            let interrupts = |reader: &mut Reader| {
                let id = uuid::Uuid::new_v4().to_string();
                reader.stop = StopState::Requested(id.clone());
                let request = json!({ "subtype": "interrupt" });
                let line =
                    json!({ "type": "control_request", "request_id": id, "request": request });
                format!("{line}\n")
            };
            loop {
                // A prompt is taken before a stop, which may be the one for it.
                let line = tokio::select! {
                    biased;
                    prompt = controls.prompts.recv() => {
                        let Some(prompt) = prompt else {
                            return Ok(());
                        };
                        answering = true;
                        reader.stop = StopState::Idle;
                        let id = uuid::Uuid::new_v4().to_string();
                        let mut line = user_message(&prompt.parts, &id, false).to_string();
                        line.push('\n');
                        if controls.advance() {
                            line.push_str(&interrupts(&mut reader));
                        }
                        line
                    }
                    Some(steer) = controls.steers.recv() => {
                        // A program that does not say when it holds a line
                        // cannot say whether its turn took this one.
                        if !reader.reports {
                            let why = "this Claude Code does not report its input".to_owned();
                            let _ = steer.taken.send(Err(why));
                            continue;
                        }
                        let id = uuid::Uuid::new_v4().to_string();
                        let mut line = user_message(&steer.parts, &id, true).to_string();
                        line.push('\n');
                        reader.offered.insert(id, steer.taken);
                        line
                    }
                    Some(stop) = controls.stops.recv() => {
                        if !controls.stop(stop) || !answering {
                            continue;
                        }
                        // Whether the program drops a line it holds or
                        // answers it later is not known: the session ends
                        // with the message unread, and the conversation
                        // goes on written out, the message in it.
                        if !reader.held.is_empty() || !reader.offered.is_empty() {
                            let unread = "it was stopped with a message of the user's unread";
                            let unread = ErrorReport::new(ErrorKind::Cancelled, unread);
                            let _ = ends.events.send(Event::Done(Err(unread)));
                            continue;
                        }
                        interrupts(&mut reader)
                    }
                    line = lines.next_line() => match line {
                        Some(line) => {
                            for event in reader.read(&line) {
                                answering &= !matches!(event, Event::Done(_) | Event::Stopped);
                                if ends.events.send(event).is_err() {
                                    return Ok(());
                                }
                            }
                            continue;
                        }
                        None => break,
                    }
                };
                if stdin.write_all(line.as_bytes()).await.is_err() {
                    break;
                }
            }
            Err(failure("claude exited"))
        })
    }
}

/// A prompt as one line of streamed input, under `id`. One for the turn in
/// progress waits for the tool calls in flight and is read with their
/// results.
fn user_message(prompt: &[Part], id: &str, steers: bool) -> Value {
    let content = blocks(prompt, |mime, data| {
        json!({
            "type": "image",
            "source": { "type": "base64", "media_type": mime, "data": data },
        })
    });
    let mut line = json!({
        "type": "user",
        "message": { "role": "user", "content": content },
        "uuid": id,
    });
    if let (true, Some(line)) = (steers, line.as_object_mut()) {
        line.insert("priority".to_owned(), "next".into());
    }
    line
}

/// Interrupt handshake state for the running Claude Code turn.
#[derive(Default)]
enum StopState {
    #[default]
    Idle,
    /// Sent an `interrupt` control request with this id; awaiting ack.
    Requested(String),
    /// The program acknowledged the interrupt; the next error result is [`Event::Stopped`].
    Stopping,
}

/// Turns the lines of streamed output into events.
#[derive(Default)]
struct Reader {
    /// The ids of the API messages whose content arrived as stream events.
    streamed: HashSet<String>,
    /// The input side of the open API message's usage.
    input: Counted,
    /// Whether the program says what becomes of each line it is sent.
    reports: bool,
    /// Who waits to hear that the program holds a line, by the line's id.
    offered: HashMap<String, oneshot::Sender<Result<(), String>>>,
    /// The lines the program holds and its model has not started on.
    held: HashSet<String>,
    /// How the turn ended while the program held a line: the reply's end,
    /// unless the program starts on that line.
    ended: Option<Result<FinishReason, ErrorReport>>,
    /// The id the program last said it saves the session under.
    session: Option<String>,
    /// Fast mode was asked for, and whether it is on is not said yet.
    fast: bool,
    /// Interrupt handshake state for the active turn.
    stop: StopState,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Line {
    System {
        #[serde(default)]
        session_id: Option<String>,
    },
    StreamEvent {
        event: Stream,
    },
    Assistant {
        message: Whole,
    },
    CommandLifecycle {
        command_uuid: String,
        state: String,
    },
    ControlResponse {
        #[serde(default)]
        response: Value,
    },
    Result {
        #[serde(default)]
        is_error: bool,
        #[serde(default)]
        stop_reason: Option<String>,
        #[serde(default)]
        result: Option<String>,
        #[serde(default)]
        errors: Vec<String>,
        #[serde(default)]
        fast_mode_state: Option<String>,
        #[serde(default)]
        fast_mode_disabled_reason: Option<String>,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Stream {
    MessageStart {
        message: Started,
    },
    ContentBlockDelta {
        delta: Delta,
    },
    MessageDelta {
        #[serde(default)]
        usage: Counted,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct Started {
    id: String,
    #[serde(default)]
    usage: Counted,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Delta {
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: String },
    #[serde(other)]
    Other,
}

/// A complete API message, as Claude Code repeats it after its stream.
#[derive(Deserialize)]
struct Whole {
    id: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    content: Vec<Block>,
    #[serde(default)]
    usage: Counted,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    #[serde(other)]
    Other,
}

/// The counters of an API message. A later report leaves out what an
/// earlier one said.
#[derive(Deserialize, Default, Clone, Copy)]
struct Counted {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens_details: Details,
}

#[derive(Deserialize, Default, Clone, Copy)]
struct Details {
    thinking_tokens: Option<u64>,
}

impl Counted {
    /// Merge partial reports before including cached input in the total.
    fn usage(self, earlier: Self) -> Usage {
        let mut usage = Usage::new();
        usage.input_tokens = self.input_tokens.or(earlier.input_tokens);
        usage.output_tokens = self.output_tokens.or(earlier.output_tokens);
        usage.cached_input_tokens = self
            .cache_read_input_tokens
            .or(earlier.cache_read_input_tokens);
        usage.cache_creation_input_tokens = self
            .cache_creation_input_tokens
            .or(earlier.cache_creation_input_tokens);
        usage.reasoning_tokens = self
            .output_tokens_details
            .thinking_tokens
            .or(earlier.output_tokens_details.thinking_tokens);
        normalized(usage, true)
    }
}

/// The model name of a message Claude Code wrote itself, such as a quota
/// notice. Its text is in the result that follows, which classifies it.
const SYNTHETIC: &str = "<synthetic>";

/// The failure an error result reported, `why`. Claude Code writes a
/// provider's error reply as `API Error: <status> <body>`, read as that
/// reply. Else the result is in its own words: an overflow stays as words
/// say it, a sign-in notice is rejected credentials
/// (`authentication_error`), and a usage limit is a spent quota
/// (`quota_exceeded`), which waiting does not refill within a turn.
/// Anything else classifies nothing.
pub(crate) fn result_failure(why: String) -> ErrorReport {
    let reply = why.strip_prefix("API Error: ").and_then(|rest| {
        let status = rest.get(..3)?.parse::<u16>().ok()?;
        let status = StatusCode::from_u16(status).ok()?;
        let body = rest.get(3..)?;
        let body = (body.is_empty() || body.starts_with(' ')).then(|| body.trim())?;
        Some(ProviderResponseError::new(status, body))
    });
    if let Some(reply) = reply {
        return provider_failure(why, reply);
    }
    let report = failure(why);
    let said = report.message.to_lowercase();
    let says = |words: &[&str]| words.iter().any(|word| said.contains(word));
    if report.is_context_overflow() {
        report
    } else if says(&["invalid api key", "not logged in", "/login"]) {
        report.with_code("authentication_error")
    } else if [
        "you've hit your weekly limit",
        "you've hit your session limit",
        "you've hit your usage limit",
        "you've reached your usage limit",
        "you are out of usage",
        "you're out of usage",
        "credit balance is too low",
        "insufficient credits",
    ]
    .iter()
    .any(|prefix| {
        said.trim()
            .strip_prefix(prefix)
            .is_some_and(|tail| matches!(tail, "" | ".") || tail.starts_with(" · resets "))
    }) {
        report.with_code("quota_exceeded")
    } else {
        report
    }
}

impl Reader {
    /// The events one line of output stands for. A line that is not a
    /// known message says nothing.
    fn read(&mut self, line: &str) -> Vec<Event> {
        let Ok(line) = serde_json::from_str::<Line>(line) else {
            return Vec::new();
        };
        match line {
            Line::StreamEvent { event } => match event {
                Stream::MessageStart { message } => {
                    self.streamed.insert(message.id);
                    self.input = message.usage;
                    vec![Event::Began]
                }
                Stream::ContentBlockDelta { delta } => match delta {
                    Delta::Text { text } if !text.is_empty() => vec![Event::Text(text)],
                    Delta::Thinking { thinking } if !thinking.is_empty() => {
                        vec![Event::Reasoning(thinking)]
                    }
                    _ => Vec::new(),
                },
                Stream::MessageDelta { usage } => {
                    vec![Event::Usage(usage.usage(self.input))]
                }
                Stream::Other => Vec::new(),
            },
            // A message that was not streamed: Claude Code's retry of a
            // stalled stream arrives whole.
            Line::Assistant { message }
                if message.model != SYNTHETIC && self.streamed.insert(message.id.clone()) =>
            {
                let mut events: Vec<Event> = message
                    .content
                    .into_iter()
                    .filter_map(|block| match block {
                        Block::Text { text } if !text.is_empty() => Some(Event::Text(text)),
                        Block::Thinking { thinking } if !thinking.is_empty() => {
                            Some(Event::Reasoning(thinking))
                        }
                        _ => None,
                    })
                    .collect();
                events.push(Event::Usage(message.usage.usage(Counted::default())));
                events
            }
            Line::Assistant { .. } | Line::Other => Vec::new(),
            Line::ControlResponse { response } => {
                let answers = response.get("request_id").and_then(Value::as_str);
                let stops = response.get("subtype").and_then(Value::as_str) == Some("success");
                if stops
                    && matches!(&self.stop, StopState::Requested(id) if Some(id.as_str()) == answers)
                {
                    self.stop = StopState::Stopping;
                }
                Vec::new()
            }
            Line::System { session_id } => {
                if session_id.is_none() || session_id == self.session {
                    return Vec::new();
                }
                self.session.clone_from(&session_id);
                session_id.map(Event::Saved).into_iter().collect()
            }
            Line::CommandLifecycle {
                command_uuid,
                state,
            } => {
                self.reports = true;
                let (held, started) = (state == "queued", state == "started");
                if held {
                    self.held.insert(command_uuid.clone());
                } else {
                    self.held.remove(&command_uuid);
                }
                if let Some(taken) = self.offered.remove(&command_uuid) {
                    let _ = taken.send(match held || started {
                        true => Ok(()),
                        false => Err(format!("Claude Code {state} the message unread")),
                    });
                }
                // The program answers a line its turn did not get to as a
                // turn of its own, at once: the reply goes on into that one.
                // A line it drops instead leaves the reply ended.
                match self.ended.take() {
                    Some(_) if started => Vec::new(),
                    Some(done) if self.held.is_empty() => vec![Event::Done(done)],
                    ended => {
                        self.ended = ended;
                        Vec::new()
                    }
                }
            }
            Line::Result {
                is_error,
                stop_reason: reason,
                result,
                errors,
                fast_mode_state,
                fast_mode_disabled_reason,
            } => {
                let mut events = Vec::new();
                // Only here: a turn starts out as `on` whatever comes of it.
                if let Some(state) = fast_mode_state
                    && std::mem::take(&mut self.fast)
                    && state != "on"
                {
                    let why = fast_mode_disabled_reason.unwrap_or(state);
                    events.push(Event::Slow(format!(
                        "answers at standard speed, since Claude Code has fast mode off ({why}). On a \
                         subscription it is paid from usage credits: https://claude.ai/settings/usage"
                    )));
                }
                self.streamed.clear();
                self.input = Counted::default();
                if is_error {
                    // The program goes on with nothing of a turn that failed
                    // or was stopped: a line it held then is not waited for.
                    self.held.clear();
                    self.ended = None;
                    for (_, taken) in self.offered.drain() {
                        let _ = taken.send(Err("the turn ended first".to_owned()));
                    }
                }
                let stopping = matches!(std::mem::take(&mut self.stop), StopState::Stopping);
                if is_error && stopping {
                    events.push(Event::Stopped);
                    return events;
                }
                let done = if is_error {
                    let why = result.unwrap_or_else(|| errors.join("; "));
                    Err(match why.is_empty() {
                        true => failure("Claude Code reported an error"),
                        false => result_failure(why),
                    })
                } else {
                    stop_reason(reason.as_deref())
                };
                if done.is_ok() && !self.held.is_empty() {
                    self.ended = Some(done);
                    return events;
                }
                events.push(Event::Done(done));
                events
            }
        }
    }
}
