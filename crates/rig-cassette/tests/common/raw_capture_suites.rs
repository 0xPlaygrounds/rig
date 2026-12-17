//! Shared request builders, fixture premises, and assertions for raw-capture matrices.

use rig::completion::{CompletionRequest, CompletionResponse, FinishReason, ToolDefinition};
use rig::message::ToolChoice;
use serde_json::{Value, json};

use crate::cassettes::{
    CassetteMode, recorded_interaction_bodies, recorded_json_turn, recorded_response_header,
    recorded_sse_json_frames,
};
use crate::provider_support::sse_json_frames;
use crate::raw_capture::{
    assert_contracted_request_id, assert_no_request_id, assert_normalized_lacks, chat, responses,
};
use crate::support::{
    assert_matches_recorded_document, assert_wire_value_matches, normalized_without_raw,
};

pub fn pong_request(max_tokens: u64) -> CompletionRequest {
    CompletionRequest::new("Reply with exactly the single word: pong").max_tokens(max_tokens)
}

pub fn single_word_pong_request(max_tokens: u64) -> CompletionRequest {
    CompletionRequest::new("Reply with the single word: pong").max_tokens(max_tokens)
}

pub fn captured_word_request(max_tokens: u64) -> CompletionRequest {
    CompletionRequest::new("Reply with exactly this one word and nothing else: captured")
        .temperature(0.0)
        .max_tokens(max_tokens)
}

pub fn streamed_word_request(max_tokens: u64) -> CompletionRequest {
    CompletionRequest::new("Reply with exactly this one word and nothing else: streamed")
        .temperature(0.0)
        .max_tokens(max_tokens)
}

pub fn ping_tool() -> ToolDefinition {
    ToolDefinition {
        name: rig_core::message::ToolName::new("ping").expect("tool name"),
        description: "Matrix tool ping".to_owned(),
        parameters: json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        annotations: Default::default(),
        strict: None,
        provenance: None,
    }
}

pub fn ping_tool_request() -> CompletionRequest {
    CompletionRequest::new("Call ping exactly once with no arguments.")
        .tool(ping_tool())
        .tool_choice(ToolChoice::Required)
        .temperature(0.0)
        .max_tokens(64)
}

pub fn weather_tool() -> ToolDefinition {
    ToolDefinition {
        name: rig_core::message::ToolName::new("get_weather").expect("tool name"),
        description: "Get the current weather for a city.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
        annotations: Default::default(),
        strict: None,
        provenance: None,
    }
}

pub fn assert_single_interaction(provider: &str, scenario: &str) {
    assert_eq!(
        recorded_interaction_bodies(provider, scenario).len(),
        1,
        "{scenario}: expected one recorded interaction"
    );
}

pub fn recorded_json_bodies(provider: &str, scenario: &str) -> Vec<Value> {
    recorded_interaction_bodies(provider, scenario)
        .into_iter()
        .map(|(_, response)| {
            serde_json::from_str(&response)
                .unwrap_or_else(|err| panic!("{scenario}: recorded response should be JSON: {err}"))
        })
        .collect()
}

pub fn recorded_responses_completed_frame(
    provider: &str,
    scenario: &str,
    require_envelope: bool,
) -> Value {
    assert_single_interaction(provider, scenario);
    let frames = recorded_sse_json_frames(provider, scenario);
    let terminal = frames
        .iter()
        .rev()
        .find(|frame| frame.get("type").and_then(Value::as_str) == Some("response.completed"))
        .unwrap_or_else(|| panic!("{scenario}: recorded stream must end with response.completed"));
    let response = terminal["response"].clone();
    assert!(
        response.pointer("/usage/total_tokens").is_some(),
        "{scenario}: terminal response must report usage"
    );
    if require_envelope {
        assert_eq!(
            response.get("object").and_then(Value::as_str),
            Some("response"),
            "{scenario}: terminal response must be a Responses envelope"
        );
        assert_eq!(
            response.get("status").and_then(Value::as_str),
            Some("completed"),
            "{scenario}: terminal response must be completed"
        );
    }
    response
}

pub fn recorded_responses_completed_frames(provider: &str, scenario: &str) -> Vec<Value> {
    recorded_interaction_bodies(provider, scenario)
        .into_iter()
        .map(|(_, body)| {
            let terminal = sse_json_frames(&body)
                .into_iter()
                .rev()
                .find(|frame| {
                    frame.get("type").and_then(Value::as_str) == Some("response.completed")
                })
                .unwrap_or_else(|| {
                    panic!("{scenario}: each interaction must end with response.completed")
                });
            let response = terminal["response"].clone();
            assert!(
                response.pointer("/usage/total_tokens").is_some(),
                "{scenario}: terminal response must report usage"
            );
            response
        })
        .collect()
}

pub fn assert_recorded_chat_body(body: &Value, scenario: &str, require_fingerprint: bool) {
    assert!(
        body.get("choices").is_some_and(Value::is_array),
        "{scenario}: recorded body must be a chat-completions response"
    );
    assert!(
        body.get("usage").is_some_and(Value::is_object),
        "{scenario}: recorded body must report usage"
    );
    assert!(
        body.get("id").and_then(Value::as_str).is_some(),
        "{scenario}: recorded body must carry a response id"
    );
    if require_fingerprint {
        assert!(
            body.get("system_fingerprint")
                .and_then(Value::as_str)
                .is_some(),
            "{scenario}: recorded body must carry `system_fingerprint`"
        );
    }
}

pub fn assert_recorded_responses_body(body: &Value, scenario: &str) {
    assert_eq!(
        body.get("object").and_then(Value::as_str),
        Some("response"),
        "{scenario}: recorded body must be a Responses envelope"
    );
    assert_eq!(
        body.get("status").and_then(Value::as_str),
        Some("completed"),
        "{scenario}: recorded turn must be completed"
    );
    assert!(
        body.get("id").and_then(Value::as_str).is_some(),
        "{scenario}: recorded body must carry a response id"
    );
    assert!(
        body.pointer("/usage/total_tokens").is_some(),
        "{scenario}: recorded body must report usage"
    );
}

pub fn assert_is_reply_document(raw: &Value, body: &Value, scenario: &str) {
    let keys = |value: &Value| -> Vec<String> {
        let mut keys: Vec<String> = value
            .as_object()
            .unwrap_or_else(|| panic!("{scenario}: reply document must be a JSON object"))
            .keys()
            .cloned()
            .collect();
        keys.sort();
        keys
    };
    assert_eq!(
        keys(raw),
        keys(body),
        "{scenario}: raw must carry the reply document's top-level keys"
    );
}

pub fn wire_message_id(envelope: &Value) -> Option<String> {
    envelope["output"]
        .as_array()?
        .iter()
        .find(|item| item["type"] == "message")
        .and_then(|message| message["id"].as_str())
        .map(str::to_owned)
}

pub fn assert_response_id_prefix_in_record(response: &CompletionResponse, prefix: &str) {
    if matches!(CassetteMode::current(), CassetteMode::Record) {
        assert!(
            response
                .response_id()
                .is_some_and(|id| id.starts_with(prefix)),
            "response id should start with {prefix}, got {:?}",
            response.response_id()
        );
    }
}

pub fn assert_chat_raw_exposes_envelope(
    provider: &str,
    scenario: &str,
    response: CompletionResponse,
) {
    let (_, body) = recorded_json_turn(provider, scenario);
    assert_eq!(body["object"], "chat.completion", "{scenario}: premise");
    assert_normalized_lacks(
        &normalized_without_raw(response.clone()),
        &["object", "created"],
    );
    assert_eq!(response.raw.get("object"), body.get("object"));
    assert_wire_value_matches(&response.raw, &body, "created");
    assert!(
        response.raw["created"].is_u64(),
        "{}",
        Value::clone(&response.raw)
    );
}

pub fn assert_chat_stream_terminal_reproduces_usage(
    provider: &str,
    scenario: &str,
    text: &str,
    terminal: &CompletionResponse,
) {
    assert!(!text.trim().is_empty(), "the stream carried text");
    let frame = chat::recorded_sole_usage_frame(provider, scenario);
    chat::assert_terminal_reproduces_frame(terminal, provider, &frame, scenario);
    assert_no_request_id(terminal.provider_request_id.as_deref(), provider);
}

pub fn assert_responses_raw_exposes_envelope(
    response: CompletionResponse,
    recorded: &Value,
    wire_fields: &[&str],
    scenario: &str,
) {
    assert_normalized_lacks(
        &normalized_without_raw(response.clone()),
        &["object", "status", "created_at"],
    );
    let raw = &response.raw;
    for field in ["object", "status", "model"] {
        assert_eq!(
            raw.get(field),
            recorded.get(field),
            "{scenario}: raw.{field} must equal recorded wire value"
        );
    }
    for field in wire_fields {
        assert_wire_value_matches(raw, recorded, field);
    }
    assert_eq!(raw["status"], "completed");
    assert_eq!(raw["object"], "response");
}

pub fn assert_responses_stream_round_trips(
    terminal: &CompletionResponse,
    recorded: &Value,
    expect_no_request_id: bool,
) {
    let typed = responses::assert_terminal_round_trips(terminal);
    assert!(
        typed["usage"].is_object(),
        "the Responses terminal carries usage"
    );
    if expect_no_request_id {
        assert_eq!(terminal.provider_request_id, None);
    }
    assert_eq!(
        terminal.raw["usage"]["total_tokens"], recorded["usage"]["total_tokens"],
        "raw usage must be the terminal frame's usage"
    );
}

pub fn assert_responses_stream_exposes_status(
    terminal: CompletionResponse,
    recorded: &Value,
    assert_round_trips: bool,
) {
    assert_normalized_lacks(&normalized_without_raw(terminal.clone()), &["status"]);
    let raw = &terminal.raw;
    assert_eq!(recorded["status"], Value::String("completed".to_string()));
    assert_eq!(raw["status"], recorded["status"]);
    assert_eq!(raw["usage"], recorded["usage"]);
    assert_eq!(raw["status"], "completed");
    if assert_round_trips {
        let typed = responses::assert_terminal_round_trips(&terminal);
        assert_eq!(typed["status"], "completed");
    }
}

pub fn assert_recorded_parity_with_request_id(
    provider: &str,
    header: &str,
    scenario: &str,
    response: &CompletionResponse,
    is_chat: bool,
) {
    let typed = &response.raw;
    if is_chat {
        chat::assert_native_matches_normalized(response, typed, "the chat route's own body");
        assert_eq!(response.finish_reason(), Some(FinishReason::Stop));
    } else {
        responses::assert_native_matches_normalized(
            response,
            typed,
            "the Responses route's own body",
        );
    }
    assert_eq!(response.provider(), provider);
    assert_eq!(
        typed["id"].as_str(),
        response.identity().response_id.as_deref()
    );
    let bodies = recorded_json_bodies(provider, scenario);
    assert_eq!(bodies.len(), 1, "{scenario}: expected one recorded turn");
    assert_contracted_request_id(
        response.identity().provider_request_id.as_deref(),
        recorded_response_header(provider, scenario, 0, header).as_deref(),
        header,
    );
    assert_matches_recorded_document(
        &response.raw,
        &bodies[0],
        &[],
        "`raw` is the recorded reply body, verbatim",
    );
}

pub fn assert_transport_id_is_header_only(scenario: &str, response: &CompletionResponse) {
    assert!(
        response.provider_request_id.is_some(),
        "{scenario}: response reports the transport id"
    );
    assert!(
        response.raw.get("provider_request_id").is_none(),
        "{scenario}: transport id is a header, so reply document has none"
    );
}

pub fn collect_json_strings<'a>(value: &'a Value, out: &mut Vec<&'a str>) {
    match value {
        Value::String(text) => out.push(text.as_str()),
        Value::Array(items) => items
            .iter()
            .for_each(|item| collect_json_strings(item, out)),
        Value::Object(fields) => {
            for (key, field) in fields {
                out.push(key.as_str());
                collect_json_strings(field, out);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

pub fn json_contains_string(value: &Value, needle: &str) -> bool {
    let mut strings = Vec::new();
    collect_json_strings(value, &mut strings);
    strings.contains(&needle)
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResponseSeen {
    pub streaming: bool,
    pub tool_call: bool,
    pub identity: rig::completion::ResponseIdentity,
    pub raw: Value,
}

#[derive(Clone, Default)]
pub struct RawProbe {
    completion_responses: std::sync::Arc<std::sync::Mutex<Vec<ResponseSeen>>>,
    turns: std::sync::Arc<std::sync::Mutex<Vec<(rig::completion::ResponseIdentity, Value)>>>,
}

impl RawProbe {
    pub fn response_events(&self) -> Vec<ResponseSeen> {
        self.completion_responses.lock().expect("probe").clone()
    }
    pub fn completion_raws(&self) -> Vec<Value> {
        self.response_events().into_iter().map(|s| s.raw).collect()
    }
    pub fn turns(&self) -> Vec<(rig::completion::ResponseIdentity, Value)> {
        self.turns.lock().expect("probe").clone()
    }
    pub fn turn_raws(&self) -> Vec<Value> {
        self.turns().into_iter().map(|(_, raw)| raw).collect()
    }
}

impl rig::agent::AgentHook for RawProbe {
    async fn on_outcome(
        &self,
        ctx: &rig::agent::HookContext,
        event: rig::agent::OutcomeEvent<'_>,
    ) -> rig::agent::OutcomeAction {
        let Some(response) = event.completion() else {
            return rig::agent::OutcomeAction::proceed();
        };
        self.completion_responses
            .lock()
            .expect("probe")
            .push(ResponseSeen {
                streaming: ctx.is_streaming(),
                tool_call: response
                    .choice
                    .iter()
                    .any(|c| matches!(c, rig::message::AssistantContent::ToolCall(_))),
                identity: response.identity(),
                raw: response.raw.clone(),
            });
        rig::agent::OutcomeAction::proceed()
    }

    async fn on_model_turn_finished(
        &self,
        _ctx: &rig::agent::HookContext,
        event: rig::agent::ModelTurnFinished<'_>,
    ) -> rig::agent::HookAction<rig::agent::RetryRequest> {
        self.turns
            .lock()
            .expect("probe")
            .push((event.identity.clone(), event.raw.clone()));
        rig::agent::HookAction::Continue
    }
}

#[derive(Default)]
pub struct StreamedAgentRun {
    pub calls: Vec<rig::agent::CompletionCall>,
    pub stream_calls: Vec<Value>,
    pub output: Option<String>,
}

pub async fn drain_agent_raw_stream(
    mut stream: rig::wasm_compat::WasmBoxedStream<
        'static,
        Result<rig::agent::MultiTurnStreamItem, rig::completion::PromptError>,
    >,
) -> StreamedAgentRun {
    use futures::StreamExt as _;
    let mut run = StreamedAgentRun::default();
    let mut final_response = None;
    while let Some(item) = stream.next().await {
        match item.expect("stream item should succeed") {
            rig::agent::MultiTurnStreamItem::CompletionCall(call) => {
                run.stream_calls.push(call.raw.clone());
                run.calls.push(call);
            }
            rig::agent::MultiTurnStreamItem::FinalResponse(response) => {
                final_response = Some(response);
            }
            _ => {}
        }
    }
    if let Some(response) = final_response {
        run.output = Some(response.output());
        run.calls = response.completion_calls;
    }
    run
}
