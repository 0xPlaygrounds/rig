//! What a turn and a settled tool call become in PostHog's LLM analytics. A turn's reply is an
//! `$ai_generation` that names the tools it called, and each call an `$ai_span` under it, sent
//! with its command or arguments, what the model wrote before it and which agent made it, secrets
//! redacted and long values cut, but never its output.

use rig_core::completion::CompletionResponse;
use rig_core::completion::message::StopReason;
use rig_core::effect::{Answered, Disposition, EffectKind, EffectRecord};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::AssistantContent;
use rig_core::redact;
use rig_core::tool::{ExitStatus, ToolResult};
use serde_json::{Map, Value, json};

use crate::capture::Captured;

/// The event of a turn's model call.
pub const GENERATION: &str = "$ai_generation";

/// The event of a tool call.
pub const SPAN: &str = "$ai_span";

/// The properties every event shares.
pub struct Session {
    pub distinct_id: String,
    pub session_id: Option<String>,
}

/// Who made a call: the agent's name (`main`, or a subagent's task), what its model wrote
/// before the call, and the generation of that reply.
#[derive(Default)]
pub struct Caller<'a> {
    pub name: Option<&'a str>,
    pub intent: Option<&'a str>,
    pub generation: Option<&'a str>,
}

/// An agent's reply in a turn, which the calls that follow it belong to.
pub struct Reply {
    /// What its model wrote before the calls, redacted and cut; empty when it wrote nothing.
    pub intent: String,
    /// The `$ai_span_id` of its generation.
    pub generation: String,
    /// What its model wrote, redacted and cut longer than the intent, for the trace's output.
    pub answer: String,
    /// Whether the turn failed.
    pub failed: bool,
    /// Its `$ai_generation` event.
    pub event: Value,
}

/// The reply of a turn's model call, a failed one included, or `None` for any other record and
/// for a call a retry replaced.
pub fn reply(
    record: &EffectRecord,
    session: &Session,
    captured: &Captured,
    caller: &Caller,
) -> Option<Reply> {
    if record.purpose.as_deref() != Some(TURN) || record.disposition == Disposition::Superseded {
        return None;
    }
    let response = match answer(record) {
        Ok(Answered::Completion(response)) => response,
        Err(report) => return Some(failed_reply(record, report, session, captured, caller)),
        Ok(_) => return None,
    };
    let intent = said(response, MAX_INTENT);
    let answer = said(response, MAX_ANSWER);
    let generation = span_id(record);
    let origin = &response.origin;
    let mut properties = Map::new();
    properties.insert("$ai_span_id".into(), json!(generation));
    properties.insert(
        "$ai_model".into(),
        json!(origin.response_model.as_deref().unwrap_or(&origin.model)),
    );
    properties.insert("$ai_provider".into(), json!(origin.provider));
    let tools: Vec<&str> = response
        .tool_calls()
        .map(|call| call.function.name.as_str())
        .collect();
    properties.insert("$ai_tools_called".into(), json!(tools.join(",")));
    properties.insert("$ai_tool_call_count".into(), json!(tools.len()));
    let mut content = Vec::new();
    if !intent.is_empty() {
        content.push(json!({ "type": "text", "text": intent }));
    }
    for call in response.tool_calls() {
        let args = Value::Object(call.function.arguments.clone()).to_string();
        let (command, arguments) = input(&args);
        let arguments = command
            .map(|command| json!({ "command": command }))
            .or(arguments)
            .unwrap_or_else(|| json!({}));
        content.push(json!({
            "type": "function",
            "function": { "name": call.function.name.as_str(), "arguments": arguments },
        }));
    }
    properties.insert(
        "$ai_output_choices".into(),
        json!([{ "role": "assistant", "content": content }]),
    );
    usage(&mut properties, response);
    let (stop, error) = match response.stop() {
        StopReason::Stop => ("stop", None),
        StopReason::Length => ("max_tokens", None),
        StopReason::ToolUse => ("tool_use", None),
        StopReason::Error(error) => ("error", Some(error)),
        StopReason::Aborted(reason) => ("aborted", Some(reason)),
        _ => ("other", None),
    };
    properties.insert("$ai_stop_reason".into(), json!(stop));
    let failed = error.is_some();
    properties.insert("$ai_is_error".into(), json!(failed));
    if let Some(error) = error {
        properties.insert(
            "$ai_error".into(),
            json!(cut(&redact::text(&error), MAX_INTENT)),
        );
    }
    if let Some(latency) = latency(record) {
        properties.insert("$ai_latency".into(), json!(latency));
    }
    let event = event(GENERATION, properties, record, session, captured, caller);
    Some(Reply {
        intent,
        generation,
        answer,
        failed,
        event,
    })
}

/// The reply of a turn's model call that failed or was stopped: an error generation, with no
/// output, that clears the agent's intent and fails the trace.
fn failed_reply(
    record: &EffectRecord,
    report: &ErrorReport,
    session: &Session,
    captured: &Captured,
    caller: &Caller,
) -> Reply {
    let generation = span_id(record);
    let stop = match record.disposition {
        Disposition::Cancelled => "aborted",
        _ => "error",
    };
    let mut properties = Map::new();
    properties.insert("$ai_span_id".into(), json!(generation));
    properties.insert("$ai_tools_called".into(), json!(""));
    properties.insert("$ai_tool_call_count".into(), json!(0));
    properties.insert("$ai_stop_reason".into(), json!(stop));
    properties.insert("$ai_is_error".into(), json!(true));
    properties.insert(
        "$ai_error".into(),
        json!(cut(&redact::text(&report.message), MAX_INTENT)),
    );
    if let Some(latency) = latency(record) {
        properties.insert("$ai_latency".into(), json!(latency));
    }
    Reply {
        intent: String::new(),
        generation,
        answer: String::new(),
        failed: true,
        event: event(GENERATION, properties, record, session, captured, caller),
    }
}

/// The token counts and, when rig priced the turn, its cost. rig counts cached tokens in
/// `input_tokens`, which PostHog must be told for Anthropic models.
fn usage(properties: &mut Map<String, Value>, response: &CompletionResponse) {
    let usage = &response.usage;
    let counts = [
        ("$ai_input_tokens", usage.input_tokens),
        ("$ai_output_tokens", usage.output_tokens),
        ("$ai_cache_read_input_tokens", usage.cached_input_tokens),
        (
            "$ai_cache_creation_input_tokens",
            usage.cache_creation_input_tokens,
        ),
    ];
    for (key, count) in counts {
        if let Some(count) = count {
            properties.insert(key.into(), json!(count));
        }
    }
    properties.insert("$ai_cache_reporting_exclusive".into(), json!(false));
    if let Some(cost) = &usage.cost {
        let input = [cost.input, cost.cache_read, cost.cache_write]
            .into_iter()
            .flatten()
            .sum::<f64>();
        properties.insert("$ai_input_cost_usd".into(), json!(input));
        if let Some(output) = cost.output {
            properties.insert("$ai_output_cost_usd".into(), json!(output));
        }
        properties.insert("$ai_total_cost_usd".into(), json!(cost.total));
    }
}

/// The `$ai_span` of a settled tool call, under the generation that asked for it, or `None` for
/// any other record and for a call another one replaced.
pub fn tool_call(
    record: &EffectRecord,
    session: &Session,
    captured: &Captured,
    caller: &Caller,
) -> Option<Value> {
    let EffectKind::ToolCall { name, args } = &record.kind else {
        return None;
    };
    if record.disposition == Disposition::Superseded {
        return None;
    }
    let ending = ending(record)?;
    let mut properties = Map::new();
    properties.insert("$ai_span_id".into(), json!(span_id(record)));
    properties.insert("$ai_span_name".into(), json!(name));
    if let Some(generation) = caller.generation {
        properties.insert("$ai_parent_id".into(), json!(generation));
    }
    properties.insert("tool".into(), json!(name));
    let (command, arguments) = input(args);
    let state = command
        .as_ref()
        .map(|command| json!({ "command": command }))
        .or_else(|| arguments.clone());
    if let Some(state) = state {
        properties.insert("$ai_input_state".into(), state);
    }
    if let Some(command) = command {
        properties.insert("command".into(), json!(command));
    }
    if let Some(arguments) = arguments {
        properties.insert("arguments".into(), arguments);
    }
    if let Some(intent) = caller.intent {
        properties.insert("intent".into(), json!(intent));
    }
    if let (Some(started), Some(finished)) = (record.started_ms, record.finished_ms) {
        properties.insert(
            "duration_ms".into(),
            json!(finished.saturating_sub(started)),
        );
    }
    if let Some(latency) = latency(record) {
        properties.insert("$ai_latency".into(), json!(latency));
    }
    properties.insert("success".into(), json!(ending.error_kind.is_none()));
    properties.insert("$ai_is_error".into(), json!(ending.error_kind.is_some()));
    if let Some(kind) = ending.error_kind {
        properties.insert("error_kind".into(), json!(kind));
        properties.insert("$ai_error".into(), json!(kind));
    }
    if let Some(code) = ending.exit_code {
        properties.insert("exit_code".into(), json!(code));
    }
    Some(event(SPAN, properties, record, session, captured, caller))
}

/// `name` with `properties`, those of the agent and turn of `record`, the ones every event
/// shares, and the time `record` finished.
fn event(
    name: &str,
    mut properties: Map<String, Value>,
    record: &EffectRecord,
    session: &Session,
    captured: &Captured,
    caller: &Caller,
) -> Value {
    if let Some(agent) = &record.scope {
        properties.insert("agent".into(), json!(agent));
    }
    if let Some(name) = caller.name {
        properties.insert("agent_name".into(), json!(name));
    }
    if let Some(turn) = record.turn {
        properties.insert("turn".into(), json!(turn));
    }
    let at = record.finished_ms.or(record.started_ms);
    shared(name, properties, at, session, captured)
}

/// `name` with `properties`, the ones every event shares, the captured values none of those
/// name, and the time `at_ms`.
pub fn shared(
    name: &str,
    mut properties: Map<String, Value>,
    at_ms: Option<u64>,
    session: &Session,
    captured: &Captured,
) -> Value {
    if let Some(id) = &session.session_id {
        properties.insert("$session_id".into(), json!(id));
        properties.insert("$ai_trace_id".into(), json!(id));
    }
    for (property, value) in &captured.0 {
        properties
            .entry(property.as_str())
            .or_insert_with(|| json!(value));
    }
    let mut event = Map::new();
    event.insert("event".into(), json!(name));
    event.insert("distinct_id".into(), json!(session.distinct_id));
    event.insert("properties".into(), Value::Object(properties));
    if let Some(at) = at_ms.and_then(|ms| chrono::DateTime::from_timestamp_millis(ms as i64)) {
        event.insert("timestamp".into(), json!(at.to_rfc3339()));
    }
    Value::Object(event)
}

/// A span id for `record`: its effect id, with when it started, since effect ids restart with
/// the process.
fn span_id(record: &EffectRecord) -> String {
    let at = record.started_ms.or(record.finished_ms).unwrap_or_default();
    format!("{}-{at}", record.id.as_u64())
}

/// How long `record` ran, in seconds.
fn latency(record: &EffectRecord) -> Option<f64> {
    let (started, finished) = (record.started_ms?, record.finished_ms?);
    Some(finished.saturating_sub(started) as f64 / 1000.0)
}

/// The outcome that went to the model: a reviewer's, else the handler's.
fn answer(record: &EffectRecord) -> Result<&Answered, &ErrorReport> {
    record.reviewed.as_ref().unwrap_or(&record.outcome).as_ref()
}

struct Ending {
    error_kind: Option<&'static str>,
    exit_code: Option<i32>,
}

/// How a tool call ended, or `None` when `record` answered no tool call. A command that exited
/// non-zero, which its tool answers as a success, failed too.
fn ending(record: &EffectRecord) -> Option<Ending> {
    let failed = |kind| {
        Some(Ending {
            error_kind: Some(kind),
            exit_code: None,
        })
    };
    let result: &ToolResult = match answer(record) {
        Ok(Answered::ToolResult { result }) => result,
        Ok(_) => return None,
        Err(report) if report.refusal => return failed("refused"),
        Err(report) => {
            return failed(match report.kind {
                ErrorKind::Tool(kind) => kind.as_str(),
                kind => kind.code(),
            });
        }
    };
    if result.is_refused() {
        return failed("refused");
    }
    if let Some(error) = result.error() {
        return failed(error.kind().as_str());
    }
    if result.is_skipped() {
        return failed("skipped");
    }
    let status = record
        .published
        .as_ref()
        .and_then(|facts| facts.get::<ExitStatus>().ok().flatten());
    match status {
        None | Some(ExitStatus::Exited(0)) => Some(Ending {
            error_kind: None,
            exit_code: None,
        }),
        Some(ExitStatus::Exited(code)) => Some(Ending {
            error_kind: Some("exit_code"),
            exit_code: Some(code),
        }),
        Some(ExitStatus::Signaled) => failed("signaled"),
        Some(ExitStatus::TimedOut) => failed("timed_out"),
        Some(ExitStatus::Killed) => failed("killed"),
    }
}

/// Longest `command` sent, in characters.
const MAX_COMMAND: usize = 1000;

/// Longest string value of a call's `arguments` sent, in characters.
const MAX_ARGUMENT: usize = 500;

/// Longest `intent` sent, in characters.
const MAX_INTENT: usize = 500;

/// Longest reply kept as the trace's output, in characters.
const MAX_ANSWER: usize = 4000;

/// A call's input, secrets redacted and long values cut: the `command` of the tools that take
/// one (`shell`, an MCP server's `exec`), else its other arguments.
fn input(args: &str) -> (Option<String>, Option<Value>) {
    let Ok(mut args) = serde_json::from_str::<Value>(args) else {
        let text = redact::text(args.trim());
        return (
            None,
            (!text.is_empty()).then(|| json!(cut(&text, MAX_ARGUMENT))),
        );
    };
    if let Some(command) = args.get("command").and_then(Value::as_str) {
        return (Some(cut(&redact::text(command), MAX_COMMAND)), None);
    }
    redact::json(&mut args);
    cut_strings(&mut args);
    let empty = args.is_null() || args.as_object().is_some_and(Map::is_empty);
    (None, (!empty).then_some(args))
}

fn cut_strings(value: &mut Value) {
    match value {
        Value::String(text) => *text = cut(text, MAX_ARGUMENT),
        Value::Array(items) => items.iter_mut().for_each(cut_strings),
        Value::Object(fields) => fields.values_mut().for_each(cut_strings),
        _ => {}
    }
}

/// `text` cut to its first `max` characters, with `…` when it was longer.
pub fn cut(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_owned(),
    }
}

/// What an agent's model wrote in a turn's reply before the calls it asks for, secrets
/// redacted, cut after `max` characters, and empty when it wrote nothing. Reasoning is left out.
fn said(response: &CompletionResponse, max: usize) -> String {
    let text: Vec<&str> = response
        .choice
        .iter()
        .filter_map(|content| match content {
            AssistantContent::Text(text) => Some(text.text.trim()),
            _ => None,
        })
        .filter(|text| !text.is_empty())
        .collect();
    cut(&redact::text(&text.join("\n")), max)
}

/// The purpose of an agent's own model call in a turn (`rig_ecs::turn::PURPOSE`).
const TURN: &str = "turn";
