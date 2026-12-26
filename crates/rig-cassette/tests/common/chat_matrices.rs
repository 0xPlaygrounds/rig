//! Shared runners and wire-byte assertions for the Chat Completions
//! terminal-metadata, history-roundtrip, and streaming-logprobs matrices.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use futures::StreamExt as _;
use rig::DynModel;
use rig::completion::{CompletionRequest, Message};
use rig::message::{AssistantContent, ToolResultContent, UserContent};
use rig::operation::Completion;
use rig::streaming::{Item, StreamEvent};
use serde_json::{Value, json};

use crate::support::assert_matches_recorded_document;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Transport {
    Blocking,
    Streaming,
}

// ---------------------------------------------------------------------------
// Shared fixture helpers
// ---------------------------------------------------------------------------

pub(crate) fn recorded_finish_reason(
    provider: &str,
    scenario: &str,
    transport: Transport,
) -> Value {
    match transport {
        Transport::Blocking => {
            crate::cassettes::recorded_json_response(provider, scenario)["choices"][0]
                ["finish_reason"]
                .clone()
        }
        Transport::Streaming => crate::cassettes::recorded_sse_json_frames(provider, scenario)
            .into_iter()
            .filter_map(|chunk| {
                chunk["choices"]
                    .as_array()?
                    .iter()
                    .find(|choice| choice["index"].as_u64() == Some(0))?
                    .get("finish_reason")
                    .filter(|reason| !reason.is_null())
                    .cloned()
            })
            .next_back()
            .unwrap_or(Value::Null),
    }
}

pub(crate) fn last_chunk_field(chunks: &[Value], field: &str) -> Value {
    chunks
        .iter()
        .filter_map(|chunk| chunk.get(field))
        .next_back()
        .cloned()
        .unwrap_or(Value::Null)
}

pub(crate) fn recorded_envelope(chunks: &[Value]) -> Value {
    let mut accumulated = serde_json::Map::new();
    for chunk in chunks {
        let fields = chunk
            .as_object()
            .expect("recorded SSE frame should be an object");
        for (key, value) in fields {
            if ["obfuscation", "p"].contains(&key.as_str())
                || (value.is_null() && accumulated.contains_key(key))
            {
                continue;
            }
            let value = if key == "object" {
                json!("chat.completion")
            } else {
                value.clone()
            };
            accumulated.insert(key.clone(), value);
        }
    }
    Value::Object(accumulated)
}

pub(crate) fn content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

pub(crate) fn assert_openrouter_upstream(provider: &str, scenario: &str, transport: Transport) {
    let request = crate::cassettes::recorded_json_request(provider, scenario);
    assert_eq!(
        request["provider"]["order"],
        json!(["OpenAI"]),
        "{scenario}"
    );
    assert_eq!(request["provider"]["allow_fallbacks"], false, "{scenario}");
    let routed = match transport {
        Transport::Blocking => {
            crate::cassettes::recorded_json_response(provider, scenario)["provider"].clone()
        }
        Transport::Streaming => last_chunk_field(
            &crate::cassettes::recorded_sse_json_frames(provider, scenario),
            "provider",
        ),
    };
    assert_eq!(routed, "OpenAI", "{scenario}: recorded upstream");
}

// ---------------------------------------------------------------------------
// 1. Terminal metadata matrix
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Limit {
    Roomy,
    Tiny,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetadataShape {
    PlainOne,
    PlainTwo,
    Tool,
}

/// One row of a terminal metadata matrix.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MetadataCell {
    pub(crate) transport: Transport,
    pub(crate) model: &'static str,
    pub(crate) shape: MetadataShape,
}

pub(crate) fn metadata_cell(
    transport: Transport,
    model: &'static str,
    shape: MetadataShape,
) -> MetadataCell {
    MetadataCell {
        transport,
        model,
        shape,
    }
}

#[derive(Debug)]
pub(crate) struct MetadataObservation {
    pub(crate) raw: Value,
}

pub(crate) struct MetadataExpect<'a> {
    pub(crate) provider: &'a str,
    pub(crate) model: &'a str,
    pub(crate) max_tokens: u64,
    pub(crate) transport: Transport,
    pub(crate) shape: MetadataShape,
    pub(crate) expected_finish: &'a str,
    pub(crate) tool_choice: &'a str,
    pub(crate) emits_two_choices_for_n2: bool,
    pub(crate) check_usage_service_tier: bool,
    pub(crate) check_top_service_tier: bool,
    pub(crate) check_system_fingerprint: bool,
    pub(crate) check_openrouter_provider: bool,
}

pub(crate) async fn run_metadata_cell(
    model: impl Into<DynModel<Completion>>,
    request: CompletionRequest,
    transport: Transport,
    observed: Arc<Mutex<Option<MetadataObservation>>>,
) -> Result<()> {
    let model: DynModel<Completion> = model.into();
    let raw = match transport {
        Transport::Blocking => model.call(request).await?.raw,
        Transport::Streaming => {
            let mut stream = model.stream(request)?;
            while let Some(item) = stream.next().await {
                item?;
            }
            stream
                .finish()
                .await
                .context("raw stream should carry a terminal response")?
                .raw
        }
    };
    *observed.lock().expect("observation mutex poisoned") = Some(MetadataObservation { raw });
    Ok(())
}

fn assert_scrubbed_optional_string(scenario: &str, field: &str, actual: &Value, wire: &Value) {
    assert_eq!(
        actual.is_null(),
        wire.is_null(),
        "{scenario}: {field} nullability"
    );
    if !actual.is_null() {
        assert!(
            actual.as_str().is_some_and(|v| !v.is_empty())
                && wire.as_str().is_some_and(|v| !v.is_empty()),
            "{scenario}: {field} should be non-empty on both live and scrubbed sides"
        );
    }
}

pub(crate) fn assert_metadata_cell(
    scenario: &str,
    expect: &MetadataExpect<'_>,
    observed: Arc<Mutex<Option<MetadataObservation>>>,
) {
    let request = crate::cassettes::recorded_json_request(expect.provider, scenario);
    match expect.shape {
        MetadataShape::PlainOne => {
            assert!(request.get("n").is_none(), "{scenario}: n should be absent");
            assert!(request.get("tools").is_none(), "{scenario}: no tools");
        }
        MetadataShape::PlainTwo => {
            assert_eq!(request["n"], 2, "{scenario}");
            assert!(request.get("tools").is_none(), "{scenario}: no tools");
        }
        MetadataShape::Tool => {
            assert_eq!(request["tool_choice"], expect.tool_choice, "{scenario}");
            assert_eq!(
                request["tools"].as_array().map(Vec::len),
                Some(1),
                "{scenario}"
            );
        }
    }
    assert_eq!(request["model"], expect.model, "{scenario}");
    assert_eq!(request["max_tokens"], expect.max_tokens, "{scenario}");
    match expect.transport {
        Transport::Blocking => assert!(request.get("stream").is_none(), "{scenario}"),
        Transport::Streaming => assert_eq!(request["stream"], true, "{scenario}"),
    }
    if expect.check_openrouter_provider {
        assert_openrouter_upstream(expect.provider, scenario, expect.transport);
    }

    let expected_finish = json!(expect.expected_finish);
    assert_eq!(
        recorded_finish_reason(expect.provider, scenario, expect.transport),
        expected_finish,
        "{scenario}: recorded limit premise"
    );

    let observation = observed
        .lock()
        .expect("observation mutex poisoned")
        .take()
        .expect("test body should save an observation");

    let assert_usage = |actual: &Value, wire: &Value| {
        for field in ["completion_tokens", "prompt_tokens", "total_tokens"] {
            assert_eq!(actual[field], wire[field], "{scenario}: usage.{field}");
        }
        assert_eq!(
            actual["prompt_tokens_details"]["cached_tokens"],
            wire["prompt_tokens_details"]["cached_tokens"],
            "{scenario}: cached prompt tokens"
        );
        if expect.check_usage_service_tier {
            assert_eq!(
                actual["service_tier"], wire["service_tier"],
                "{scenario}: service tier"
            );
        }
    };

    match expect.transport {
        Transport::Blocking => {
            let response = crate::cassettes::recorded_json_response(expect.provider, scenario);
            let expected_choices =
                if expect.emits_two_choices_for_n2 && expect.shape == MetadataShape::PlainTwo {
                    2
                } else {
                    1
                };
            assert_eq!(
                response["choices"].as_array().map(Vec::len),
                Some(expected_choices)
            );
            assert!(
                observation.raw["id"]
                    .as_str()
                    .is_some_and(|id| !id.is_empty())
                    && response["id"].as_str().is_some_and(|id| !id.is_empty()),
                "{scenario}: both the native response and fixture retain an id"
            );
            assert_eq!(
                observation.raw["model"], response["model"],
                "{scenario}: model"
            );
            assert_usage(&observation.raw["usage"], &response["usage"]);
            if expect.check_openrouter_provider {
                assert_eq!(
                    observation.raw["provider"], response["provider"],
                    "{scenario}: routed provider"
                );
            }
            if expect.check_top_service_tier {
                assert_eq!(
                    observation.raw["service_tier"], response["service_tier"],
                    "{scenario}: blocking service tier"
                );
            }
            if expect.check_system_fingerprint {
                assert_scrubbed_optional_string(
                    scenario,
                    "blocking system fingerprint",
                    &observation.raw["system_fingerprint"],
                    &response["system_fingerprint"],
                );
            }
            assert_eq!(
                observation.raw["choices"][0]["finish_reason"], expected_finish,
                "{scenario}: terminal reason"
            );
        }
        Transport::Streaming => {
            let chunks = crate::cassettes::recorded_sse_json_frames(expect.provider, scenario);
            let indexes: BTreeSet<_> = chunks
                .iter()
                .flat_map(|c| c["choices"].as_array().into_iter().flatten())
                .filter_map(|c| c["index"].as_u64())
                .collect();
            let expected_indexes =
                if expect.emits_two_choices_for_n2 && expect.shape == MetadataShape::PlainTwo {
                    BTreeSet::from([0, 1])
                } else {
                    BTreeSet::from([0])
                };
            assert_eq!(indexes, expected_indexes, "{scenario}: candidate premise");

            let response_id = chunks
                .iter()
                .filter_map(|c| c["id"].as_str())
                .next_back()
                .map(str::to_owned);
            let response_model = chunks
                .iter()
                .filter_map(|c| c["model"].as_str())
                .next_back()
                .map(str::to_owned);
            let usage = chunks
                .iter()
                .filter_map(|c| c.get("usage"))
                .rfind(|u| !u.is_null())
                .cloned()
                .unwrap_or_else(|| json!({}));
            assert!(
                observation.raw["id"]
                    .as_str()
                    .is_some_and(|id| !id.is_empty())
                    && response_id.as_deref().is_some_and(|id| !id.is_empty()),
                "{scenario}: both the rebuilt document and fixture retain an id"
            );
            assert_eq!(
                observation.raw["model"],
                json!(response_model),
                "{scenario}: model"
            );
            assert_usage(&observation.raw["usage"], &usage);
            assert_matches_recorded_document(
                &observation.raw,
                &recorded_envelope(&chunks),
                &["choices", "usage"],
                &format!("{scenario}: every top-level SSE field"),
            );
            if expect.check_openrouter_provider {
                assert_eq!(
                    observation.raw["provider"],
                    last_chunk_field(&chunks, "provider"),
                    "{scenario}: routed provider"
                );
            }
            if expect.check_top_service_tier {
                assert_eq!(
                    observation.raw["service_tier"],
                    last_chunk_field(&chunks, "service_tier"),
                    "{scenario}: streaming service tier"
                );
            }
            if expect.check_system_fingerprint {
                assert_scrubbed_optional_string(
                    scenario,
                    "streaming system fingerprint",
                    &observation.raw["system_fingerprint"],
                    &last_chunk_field(&chunks, "system_fingerprint"),
                );
            }
            assert_eq!(
                observation.raw["choices"][0]["finish_reason"], expected_finish,
                "{scenario}: terminal reason"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. History roundtrip matrix
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Surface {
    Raw,
    Normalized,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HistoryShape {
    Text,
    SingleTool,
    ParallelTool,
}

/// One row of a history roundtrip matrix.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HistoryCell {
    pub(crate) transport: Transport,
    pub(crate) model: &'static str,
    pub(crate) surface: Surface,
    pub(crate) shape: HistoryShape,
}

pub(crate) fn history_cell(
    transport: Transport,
    model: &'static str,
    surface: Surface,
    shape: HistoryShape,
) -> HistoryCell {
    HistoryCell {
        transport,
        model,
        surface,
        shape,
    }
}

#[derive(Debug)]
pub(crate) struct HistoryObservation {
    pub(crate) text: String,
    pub(crate) saw_terminal: bool,
}

pub(crate) fn history_prompt(shape: HistoryShape) -> &'static str {
    match shape {
        HistoryShape::Text => "Reply with exactly the marker from the prior conversation.",
        HistoryShape::SingleTool => "Reply with exactly the value returned by lookup_marker.",
        HistoryShape::ParallelTool => {
            "Reply with exactly the alpha and beta tool results joined by one hyphen, in call order."
        }
    }
}

pub(crate) fn history_expected_text(shape: HistoryShape) -> &'static str {
    match shape {
        HistoryShape::Text => "lantern-42",
        HistoryShape::SingleTool => "azimuth-47",
        HistoryShape::ParallelTool => "red-blue",
    }
}

pub(crate) fn history_messages(shape: HistoryShape) -> Vec<Message> {
    match shape {
        HistoryShape::Text => vec![
            Message::User {
                content: vec![UserContent::text(
                    "Unicode context: café 東京. The marker is exactly: lantern-42.",
                )],
            },
            Message::Assistant(rig::message::AssistantMessage::new(vec![
                AssistantContent::text("lantern-42"),
            ])),
        ],
        HistoryShape::SingleTool => vec![
            Message::Assistant(rig::message::AssistantMessage::new(vec![
                AssistantContent::tool_call(
                    "call_history_single",
                    rig_core::message::ToolName::new("lookup_marker").expect("tool name"),
                    json!({ "key": "harbor" }),
                ),
            ])),
            Message::User {
                content: vec![UserContent::tool_result(
                    rig_core::message::CallId::from_wire("call_history_single"),
                    rig_core::message::ToolName::new("lookup_marker").expect("tool name"),
                    vec![ToolResultContent::text("azimuth-47")],
                )],
            },
        ],
        HistoryShape::ParallelTool => vec![
            Message::Assistant(rig::message::AssistantMessage::new(vec![
                AssistantContent::tool_call(
                    "call_history_alpha",
                    rig_core::message::ToolName::new("alpha").expect("tool name"),
                    json!({ "slot": 1 }),
                ),
                AssistantContent::tool_call(
                    "call_history_beta",
                    rig_core::message::ToolName::new("beta").expect("tool name"),
                    json!({ "slot": 2 }),
                ),
            ])),
            Message::User {
                content: vec![
                    UserContent::tool_result(
                        rig_core::message::CallId::from_wire("call_history_alpha"),
                        rig_core::message::ToolName::new("alpha").expect("tool name"),
                        vec![ToolResultContent::text("red")],
                    ),
                    UserContent::tool_result(
                        rig_core::message::CallId::from_wire("call_history_beta"),
                        rig_core::message::ToolName::new("beta").expect("tool name"),
                        vec![ToolResultContent::text("blue")],
                    ),
                ],
            },
        ],
    }
}

pub(crate) fn build_history_request(shape: HistoryShape, declare_tools: bool) -> CompletionRequest {
    let mut builder = CompletionRequest::new(history_prompt(shape)).max_tokens(24);
    let history = history_messages(shape);
    if declare_tools {
        let mut names = Vec::new();
        for message in &history {
            if let Message::Assistant(turn) = message {
                for call in turn.tool_calls() {
                    if !names.contains(&call.function.name) {
                        names.push(call.function.name.clone());
                    }
                }
            }
        }
        for name in names {
            builder = builder.tool(rig::completion::ToolDefinition::new(
                name,
                "Look up a stored value.",
                json!({"type": "object", "properties": {}}),
            ));
        }
    }
    for message in history {
        builder = builder.message(message);
    }
    builder
}

pub(crate) async fn run_history_cell(
    model: impl Into<DynModel<Completion>>,
    request: CompletionRequest,
    transport: Transport,
    surface: Surface,
    observed: Arc<Mutex<Option<HistoryObservation>>>,
) -> Result<()> {
    let model: DynModel<Completion> = model.into();
    let observation = match (transport, surface) {
        (Transport::Blocking, Surface::Raw) => {
            let response = model.call(request).await?;
            HistoryObservation {
                text: content_text(&response.raw["choices"][0]["message"]["content"]),
                saw_terminal: true,
            }
        }
        (Transport::Blocking, Surface::Normalized) => {
            let response = model.call(request).await?;
            let text = response
                .choice
                .iter()
                .filter_map(|c| match c {
                    AssistantContent::Text(t) => Some(t.text.as_str()),
                    _ => None,
                })
                .collect();
            HistoryObservation {
                text,
                saw_terminal: true,
            }
        }
        (Transport::Streaming, Surface::Raw | Surface::Normalized) => {
            let mut stream = model.stream(request)?;
            let mut text = String::new();
            while let Some(item) = stream.next().await {
                if let Item::Event(StreamEvent::Text { text: delta, .. }) = item? {
                    text.push_str(&delta);
                }
            }
            stream.finish().await?;
            HistoryObservation {
                text,
                saw_terminal: true,
            }
        }
    };
    *observed.lock().expect("observation mutex poisoned") = Some(observation);
    Ok(())
}

pub(crate) fn assert_history_cell(
    provider: &str,
    scenario: &str,
    model: &str,
    transport: Transport,
    shape: HistoryShape,
    contains_match: bool,
    check_openrouter: bool,
    observed: Arc<Mutex<Option<HistoryObservation>>>,
) {
    let request = crate::cassettes::recorded_json_request(provider, scenario);
    assert_eq!(request["model"], model, "{scenario}: model");
    assert_eq!(request["max_tokens"], 24, "{scenario}: output cap");
    assert_eq!(
        request["stream"].as_bool().unwrap_or(false),
        transport == Transport::Streaming,
        "{scenario}: transport"
    );
    assert_eq!(
        request.get("tools").is_some(),
        shape != HistoryShape::Text,
        "{scenario}: a tool history declares its tools"
    );
    if check_openrouter {
        assert_openrouter_upstream(provider, scenario, transport);
    }

    let messages = request["messages"]
        .as_array()
        .expect("recorded request messages");
    match shape {
        HistoryShape::Text => {
            assert_eq!(messages.len(), 3, "{scenario}: text history length");
            assert_eq!(messages[0]["role"], "user", "{scenario}");
            assert!(
                content_text(&messages[0]["content"]).contains("café 東京"),
                "{scenario}"
            );
            assert_eq!(messages[1]["role"], "assistant", "{scenario}");
            assert_eq!(content_text(&messages[1]["content"]), "lantern-42");
        }
        HistoryShape::SingleTool => {
            assert_eq!(messages.len(), 3, "{scenario}: single-tool history length");
            assert_eq!(messages[0]["role"], "assistant", "{scenario}");
            let calls = messages[0]["tool_calls"]
                .as_array()
                .expect("assistant tool calls");
            assert_eq!(calls.len(), 1, "{scenario}");
            assert_eq!(calls[0]["function"]["name"], "lookup_marker", "{scenario}");
            assert_eq!(
                serde_json::from_str::<Value>(
                    calls[0]["function"]["arguments"].as_str().expect("args")
                )
                .expect("args JSON"),
                json!({ "key": "harbor" }),
                "{scenario}"
            );
            assert_eq!(messages[1]["role"], "tool", "{scenario}");
            assert_eq!(messages[1]["tool_call_id"], calls[0]["id"], "{scenario}");
            assert_eq!(content_text(&messages[1]["content"]), "azimuth-47");
        }
        HistoryShape::ParallelTool => {
            assert_eq!(messages.len(), 4, "{scenario}: parallel history length");
            assert_eq!(messages[0]["role"], "assistant", "{scenario}");
            let calls = messages[0]["tool_calls"]
                .as_array()
                .expect("assistant tool calls");
            assert_eq!(calls.len(), 2, "{scenario}");
            assert_eq!(calls[0]["function"]["name"], "alpha", "{scenario}");
            assert_eq!(calls[1]["function"]["name"], "beta", "{scenario}");
            for (index, (name, slot, result)) in [("alpha", 1, "red"), ("beta", 2, "blue")]
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    serde_json::from_str::<Value>(
                        calls[index]["function"]["arguments"]
                            .as_str()
                            .expect("args")
                    )
                    .expect("args JSON"),
                    json!({ "slot": slot }),
                    "{scenario}: {name} arguments"
                );
                assert_eq!(messages[index + 1]["role"], "tool", "{scenario}");
                assert_eq!(
                    messages[index + 1]["tool_call_id"],
                    calls[index]["id"],
                    "{scenario}: {name}"
                );
                assert_eq!(
                    content_text(&messages[index + 1]["content"]),
                    result,
                    "{scenario}: {name}"
                );
            }
        }
    }
    assert_eq!(
        messages.last().expect("current prompt")["role"],
        "user",
        "{scenario}"
    );
    assert_eq!(
        content_text(&messages.last().expect("current prompt")["content"]),
        history_prompt(shape),
        "{scenario}"
    );

    let wire_text = match transport {
        Transport::Blocking => content_text(
            &crate::cassettes::recorded_json_response(provider, scenario)["choices"][0]["message"]
                ["content"],
        ),
        Transport::Streaming => crate::cassettes::recorded_sse_json_frames(provider, scenario)
            .iter()
            .flat_map(|c| c["choices"].as_array().into_iter().flatten())
            .filter(|c| c["index"].as_u64() == Some(0))
            .map(|c| content_text(&c["delta"]["content"]))
            .collect(),
    };
    if contains_match {
        assert!(
            wire_text.contains(history_expected_text(shape)),
            "{scenario}: expected historical value in {wire_text:?}"
        );
    } else {
        assert_eq!(wire_text.trim(), history_expected_text(shape), "{scenario}");
    }

    let observation = observed
        .lock()
        .expect("observation mutex poisoned")
        .take()
        .expect("test body should save an observation");
    assert!(observation.saw_terminal, "{scenario}: terminal observed");
    assert_eq!(observation.text, wire_text, "{scenario}: surface text");
}

// ---------------------------------------------------------------------------
// 3. Streaming logprobs matrix
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Termination {
    Stop,
    Length,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Top {
    Absent,
    Zero,
    Two,
}

/// One row of a streaming logprobs matrix.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LogprobsCell {
    pub(crate) transport: Transport,
    pub(crate) model: &'static str,
    pub(crate) termination: Termination,
    pub(crate) top: Top,
}

pub(crate) fn logprobs_cell(
    transport: Transport,
    model: &'static str,
    termination: Termination,
    top: Top,
) -> LogprobsCell {
    LogprobsCell {
        transport,
        model,
        termination,
        top,
    }
}

#[derive(Debug)]
pub(crate) struct LogprobsObservation {
    pub(crate) logprobs: Value,
    pub(crate) finish_reason: Value,
}

pub(crate) async fn run_logprobs_cell(
    model: impl Into<DynModel<Completion>>,
    request: CompletionRequest,
    transport: Transport,
    observed: Arc<Mutex<Option<LogprobsObservation>>>,
) -> Result<()> {
    let model: DynModel<Completion> = model.into();
    let observation = match transport {
        Transport::Blocking => {
            let response = model.call(request).await?;
            let choice = response.raw["choices"]
                .as_array()
                .and_then(|choices| choices.first())
                .context("blocking response should carry a choice")?;
            LogprobsObservation {
                logprobs: choice["logprobs"].clone(),
                finish_reason: choice["finish_reason"].clone(),
            }
        }
        Transport::Streaming => {
            let mut stream = model.stream(request)?;
            while let Some(item) = stream.next().await {
                item?;
            }
            let terminal = stream
                .finish()
                .await
                .context("raw stream should carry a terminal response")?;
            let choice = &terminal.raw["choices"][0];
            LogprobsObservation {
                logprobs: choice["logprobs"].clone(),
                finish_reason: choice["finish_reason"].clone(),
            }
        }
    };
    *observed.lock().expect("observation mutex poisoned") = Some(observation);
    Ok(())
}

fn merge_json(existing: &mut Value, incoming: Value) {
    match (existing, incoming) {
        (Value::Object(existing), Value::Object(incoming)) => {
            for (key, incoming) in incoming {
                match existing.get_mut(&key) {
                    Some(existing) => merge_json(existing, incoming),
                    None => {
                        existing.insert(key, incoming);
                    }
                }
            }
        }
        (Value::Array(existing), Value::Array(mut incoming)) => existing.append(&mut incoming),
        (existing, incoming) => *existing = incoming,
    }
}

pub(crate) fn assert_logprobs_cell(
    provider: &str,
    scenario: &str,
    transport: Transport,
    termination: Termination,
    top: Top,
    observed: Arc<Mutex<Option<LogprobsObservation>>>,
) {
    let request = crate::cassettes::recorded_json_request(provider, scenario);
    assert_eq!(request["logprobs"], true, "{scenario}: request premise");
    match top {
        Top::Absent => assert!(
            request.get("top_logprobs").is_none(),
            "{scenario}: top_logprobs absent"
        ),
        Top::Zero => assert_eq!(request["top_logprobs"], 0, "{scenario}"),
        Top::Two => assert_eq!(request["top_logprobs"], 2, "{scenario}"),
    }
    match transport {
        Transport::Blocking => assert!(request.get("stream").is_none(), "{scenario}"),
        Transport::Streaming => assert_eq!(request["stream"], true, "{scenario}"),
    }

    let expected_logprobs = match transport {
        Transport::Blocking => {
            crate::cassettes::recorded_json_response(provider, scenario)["choices"][0]["logprobs"]
                .clone()
        }
        Transport::Streaming => {
            let mut accumulated = Value::Null;
            for chunk in crate::cassettes::recorded_sse_json_frames(provider, scenario) {
                let Some(choice) = chunk["choices"]
                    .as_array()
                    .and_then(|cs| cs.iter().find(|c| c["index"].as_u64() == Some(0)))
                else {
                    continue;
                };
                let logprobs = &choice["logprobs"];
                if logprobs.is_null() {
                    continue;
                }
                if accumulated.is_null() {
                    accumulated = logprobs.clone();
                } else {
                    merge_json(&mut accumulated, logprobs.clone());
                }
            }
            accumulated
        }
    };
    assert!(
        expected_logprobs.is_object(),
        "{scenario}: recorded response must exercise logprobs"
    );
    let token_count: usize = expected_logprobs
        .as_object()
        .expect("checked object")
        .values()
        .filter_map(Value::as_array)
        .map(Vec::len)
        .sum();
    assert!(token_count > 0, "{scenario}: premise must contain tokens");

    let expected_finish = match termination {
        Termination::Stop => json!("stop"),
        Termination::Length => json!("length"),
    };
    assert_eq!(
        recorded_finish_reason(provider, scenario, transport),
        expected_finish,
        "{scenario}: recorded termination premise"
    );

    let observation = observed
        .lock()
        .expect("observation mutex poisoned")
        .take()
        .expect("test body should save an observation");
    assert_eq!(
        observation.logprobs, expected_logprobs,
        "{scenario}: native response logprobs"
    );
    assert_eq!(
        observation.finish_reason, expected_finish,
        "{scenario}: terminal reason"
    );
}

// ---------------------------------------------------------------------------
// 4. Tool truncation matrix helpers
// ---------------------------------------------------------------------------

pub(crate) const TRUNCATION_PREAMBLE: &str = "Call file_report exactly once. Copy the entire user incident verbatim into the required summary argument. Do not answer in prose.";
pub(crate) const TRUNCATION_PROMPT: &str = "The cache warmer raced the artifact uploader, the retry storm saturated the queue, three regions were drained by hand, dashboards lagged nine minutes, and rollback took forty minutes.";

pub(crate) fn file_report_tool_definition() -> rig::completion::ToolDefinition {
    rig::completion::ToolDefinition {
        name: rig_core::message::ToolName::new("file_report").expect("tool name"),
        description: "File an incident report".to_owned(),
        parameters: json!({
            "type": "object",
            "properties": { "summary": { "type": "string" } },
            "required": ["summary"]
        }),
        annotations: Default::default(),
        strict: None,
        provenance: None,
    }
}

pub(crate) fn assert_recorded_truncated_tool_stream(
    provider: &str,
    scenario: &str,
    model: &str,
    max_tokens: u64,
    tool_choice: &str,
    expect_empty_args: bool,
) {
    let request = crate::cassettes::recorded_json_request(provider, scenario);
    assert_eq!(request["model"], model, "{scenario}: model");
    assert_eq!(request["max_tokens"], max_tokens, "{scenario}: cap");
    assert!(request.get("max_completion_tokens").is_none(), "{scenario}");
    assert_eq!(
        request["tool_choice"], tool_choice,
        "{scenario}: forced tool"
    );
    assert_eq!(
        request["tools"].as_array().map(Vec::len),
        Some(1),
        "{scenario}"
    );
    assert!(request["stream"].as_bool().unwrap_or(false), "{scenario}");

    let mut finish = String::new();
    let mut arguments = Vec::<String>::new();
    for chunk in crate::cassettes::recorded_sse_json_frames(provider, scenario) {
        for choice in chunk["choices"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|c| c["index"].as_u64() == Some(0))
        {
            if let Some(reason) = choice["finish_reason"].as_str() {
                finish = reason.to_owned();
            }
            for call in choice["delta"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
            {
                let index = call["index"].as_u64().unwrap_or(0) as usize;
                if arguments.len() <= index {
                    arguments.resize(index + 1, String::new());
                }
                if let Some(fragment) = call["function"]["arguments"].as_str() {
                    arguments[index].push_str(fragment);
                }
            }
        }
    }
    assert_eq!(arguments.len(), 1, "{scenario}: exactly one wire call");
    assert_eq!(finish, "length", "{scenario}: truncation premise");
    assert_eq!(
        arguments[0].is_empty(),
        expect_empty_args,
        "{scenario}: empty boundary premise"
    );
    assert!(
        serde_json::from_str::<Value>(&arguments[0]).is_err(),
        "{scenario}: partial JSON premise"
    );
}

// ---------------------------------------------------------------------------
// 5. Chat refusal fixture helpers
// ---------------------------------------------------------------------------

pub(crate) fn recorded_nonempty_response_bodies(provider: &str, scenario: &str) -> Vec<String> {
    crate::cassettes::recorded_interaction_bodies(provider, scenario)
        .into_iter()
        .map(|(_, response)| response)
        .filter(|response| !response.is_empty())
        .collect()
}

pub(crate) fn recorded_chat_refusals(provider: &str, scenario: &str) -> Vec<String> {
    recorded_nonempty_response_bodies(provider, scenario)
        .iter()
        .filter_map(|body| serde_json::from_str::<Value>(body).ok())
        .filter_map(|body| {
            Some(
                body.get("choices")?
                    .as_array()?
                    .iter()
                    .filter_map(|choice| {
                        choice
                            .get("message")?
                            .get("refusal")?
                            .as_str()
                            .filter(|r| !r.is_empty())
                            .map(ToOwned::to_owned)
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .flatten()
        .collect()
}

pub(crate) fn assert_recorded_chat_refusal(provider: &str, scenario: &str) {
    assert!(
        !recorded_chat_refusals(provider, scenario).is_empty(),
        "cassette {scenario} no longer records a top-level `message.refusal`"
    );
}

pub(crate) fn recorded_chat_deltas(provider: &str, scenario: &str) -> Vec<Value> {
    recorded_nonempty_response_bodies(provider, scenario)
        .iter()
        .flat_map(|body| body.lines())
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim)
        .filter(|data| !data.is_empty() && *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .filter_map(|chunk| {
            Some(
                chunk
                    .get("choices")?
                    .as_array()?
                    .iter()
                    .filter_map(|choice| choice.get("delta").cloned())
                    .collect::<Vec<_>>(),
            )
        })
        .flatten()
        .collect()
}

pub(crate) fn assert_recorded_chat_refusal_stream(provider: &str, scenario: &str) {
    let deltas = recorded_chat_deltas(provider, scenario);
    assert!(
        deltas.iter().any(|d| d
            .get("refusal")
            .and_then(Value::as_str)
            .is_some_and(|r| !r.is_empty())),
        "cassette {scenario} no longer records a non-empty `delta.refusal`"
    );
    assert!(
        !deltas.iter().any(|d| d
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(|c| !c.is_empty())),
        "cassette {scenario} records `delta.content` too"
    );
}
